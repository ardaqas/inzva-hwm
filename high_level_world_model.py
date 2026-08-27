"""
High-level world model for the HWM project (plan01.md, step 5).

Freezes step 2's low-level Encoder and step 4's ActionEncoder, and trains a
small residual MLP predictor over waypoint latents conditioned on macro
actions: z_end_pred = z_start + MLP(z_start, macro). Mirrors the low-level
Predictor's architecture (world_model.py) but operates on the coarser
(start, end) waypoint hops already produced by step 1's
PushTWaypointDataset -- built with this stage in mind (see its docstring).
No VICReg/collapse-prevention term is needed here: the target latents come
from the already-well-formed, frozen step-2 encoder space, not from a
representation being learned jointly.

--- Epoch budget (raised 2026-08-20) ---
The original 30-epoch default never converged: val_mse was still descending
monotonically when training stopped. That matters more than it sounds,
because this predictor's error is what the hierarchical planner's subgoals
are made of -- at val_mse 0.1844 the per-subgoal squared-L2 error is
~0.1844*64 = 11.8, against a measured median subgoal-to-agent gap of ~20.7,
so over half of each subgoal's displacement was model noise (see reports.md
2026-08-20). Default raised to 150 with best-val checkpointing, to find out
how much of that error is undertraining versus the one-shot-MLP capacity
limit that would need an architecture change to fix.

Run directly to train and checkpoint:
    python3 high_level_world_model.py [--epochs N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from action_encoder import ActionEncoder
from pusht_data import PushTEpisodes, PushTWaypointDataset, make_episode_split, set_seed
from world_model import Encoder

CHECKPOINT_DIR = Path("checkpoints")
LOW_LEVEL_CKPT = CHECKPOINT_DIR / "world_model.pt"
ACTION_ENCODER_CKPT = CHECKPOINT_DIR / "action_encoder.pt"
HIGH_LEVEL_CKPT = CHECKPOINT_DIR / "high_level_world_model.pt"
HIDDEN_DIM = 128


class HighLevelPredictor(nn.Module):
    """(z_start, macro_action) -> z_end_pred.

    Same residual-MLP shape as the low-level Predictor (world_model.py), but
    conditioned on a macro action instead of a primitive one, and trained to
    jump a whole (variable-length, k in [5,15]) waypoint chunk in one step
    instead of a single timestep.
    """

    def __init__(self, latent_dim: int, macro_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + macro_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, macro: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, macro], dim=-1))


def load_frozen_low_level(path: Path = LOW_LEVEL_CKPT) -> tuple[Encoder, int]:
    assert path.exists(), f"{path} not found -- run `python3 world_model.py` first (step 2)"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    encoder = Encoder(ckpt["latent_dim"])
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, ckpt["latent_dim"]


def load_frozen_action_encoder(path: Path = ACTION_ENCODER_CKPT) -> tuple[ActionEncoder, int]:
    assert path.exists(), f"{path} not found -- run `python3 action_encoder.py` first (step 4)"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    encoder = ActionEncoder(ckpt["macro_dim"], ckpt["hidden_dim"])
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, ckpt["macro_dim"]


def load_high_level_predictor(path: Path = HIGH_LEVEL_CKPT) -> tuple[HighLevelPredictor, int, int]:
    """For step 6: loads the trained high-level predictor only -- planning
    searches macro actions directly, never needs the ActionEncoder at all.
    """
    assert path.exists(), f"{path} not found -- run `python3 high_level_world_model.py` first (step 5)"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    predictor = HighLevelPredictor(ckpt["latent_dim"], ckpt["macro_dim"], ckpt["hidden_dim"])
    predictor.load_state_dict(ckpt["predictor"])
    predictor.eval()
    return predictor, ckpt["latent_dim"], ckpt["macro_dim"]


def load_macro_stats(path: Path = ACTION_ENCODER_CKPT) -> tuple[np.ndarray, np.ndarray]:
    """Empirical macro-code mean/std saved by step 4 (action_encoder.py),
    used by step 6 to seed high-level CEM's sampling distribution -- same
    idea as cem_planner.py's init_std being derived from measured action
    deltas rather than guessed.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mean = ckpt["macro_mean"]
    std = ckpt["macro_std"]
    mean = mean.numpy() if torch.is_tensor(mean) else np.asarray(mean)
    std = std.numpy() if torch.is_tensor(std) else np.asarray(std)
    return mean.astype(np.float32), std.astype(np.float32)


def _run_epoch(low_encoder, action_encoder, predictor, loader, device, optim=None):
    train = optim is not None
    predictor.train(train)
    total_loss, total_baseline, n = 0.0, 0.0, 0
    for batch in loader:
        start_image = batch["start_image"].to(device)
        end_image = batch["end_image"].to(device)
        start_state = batch["start_state"].to(device)
        actions = batch["actions"].to(device)
        lengths = batch["length"].to(device)
        with torch.no_grad():
            z_start = low_encoder(start_image)
            z_end = low_encoder(end_image)
            macro = action_encoder(actions, start_state, lengths)
        with torch.set_grad_enabled(train):
            z_end_pred = predictor(z_start, macro)
            loss = F.mse_loss(z_end_pred, z_end)
        if train:
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            baseline = F.mse_loss(z_start, z_end)  # "predict no motion" reference
        total_loss += loss.item()
        total_baseline += baseline.item()
        n += 1
    return total_loss / n, total_baseline / n


@torch.no_grad()
def _macro_conditioning_smoke_test(low_encoder, action_encoder, predictor, val_loader, device):
    """Checks the high-level predictor is actually conditioning on the macro
    action, not just applying a fixed z_start-only offset -- mirrors step 4's
    own-vs-shuffled-vs-zero macro check on the action decoder.
    """
    batch = next(iter(val_loader))
    start_image = batch["start_image"].to(device)
    end_image = batch["end_image"].to(device)
    start_state = batch["start_state"].to(device)
    actions = batch["actions"].to(device)
    lengths = batch["length"].to(device)

    z_start = low_encoder(start_image)
    z_end = low_encoder(end_image)
    macro = action_encoder(actions, start_state, lengths)

    own_mse = F.mse_loss(predictor(z_start, macro), z_end).item()
    shuffled_macro = macro[torch.randperm(macro.shape[0])]
    shuf_mse = F.mse_loss(predictor(z_start, shuffled_macro), z_end).item()
    zero_mse = F.mse_loss(predictor(z_start, torch.zeros_like(macro)), z_end).item()
    no_motion_mse = F.mse_loss(z_start, z_end).item()

    print(
        f"macro-conditioning smoke test: own={own_mse:.4f} shuffled={shuf_mse:.4f} "
        f"zero-macro={zero_mse:.4f} no-motion={no_motion_mse:.4f}"
    )
    assert own_mse < 0.7 * shuf_mse, (
        f"predictor isn't conditioning on the matching macro action: {own_mse:.4f} vs shuffled {shuf_mse:.4f}"
    )
    print("high_level_world_model.py smoke test passed.")
    return own_mse, shuf_mse, zero_mse, no_motion_mse


def main(epochs: int = 150, batch_size: int = 64, seed: int = 0):
    gen = set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  seed: {seed}")

    low_encoder, latent_dim = load_frozen_low_level()
    action_encoder, macro_dim = load_frozen_action_encoder()
    low_encoder.to(device)
    action_encoder.to(device)

    episodes = PushTEpisodes()
    train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    train_ds = PushTWaypointDataset(episodes, train_ids, k_min=5, k_max=15, candidate_stride=5, seed=0)
    val_ds = PushTWaypointDataset(episodes, val_ids, k_min=5, k_max=15, candidate_stride=5, seed=0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"train chunks={len(train_ds)} val chunks={len(val_ds)} batches/epoch={len(train_loader)}")

    predictor = HighLevelPredictor(latent_dim, macro_dim).to(device)
    optim = torch.optim.Adam(predictor.parameters(), lr=1e-3)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    # Checkpoint on best val_mse, not unconditionally every epoch. At the old
    # 30-epoch default val_mse was still descending monotonically, so "last
    # epoch" and "best epoch" coincided and saving every epoch was harmless.
    # Training long enough to actually converge makes overfitting reachable,
    # and an unconditional save would then leave a *worse* late epoch on disk
    # than one already seen.
    best_val, best_epoch = float("inf"), 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_mse, train_base = _run_epoch(low_encoder, action_encoder, predictor, train_loader, device, optim)
        val_mse, val_base = _run_epoch(low_encoder, action_encoder, predictor, val_loader, device, optim=None)
        dt = time.time() - t0
        improved = val_mse < best_val
        print(
            f"epoch {epoch:3d} ({dt:4.1f}s) "
            f"train_mse={train_mse:.4f} (no-motion baseline={train_base:.4f}) "
            f"val_mse={val_mse:.4f} (no-motion baseline={val_base:.4f})"
            + ("  <- best, checkpointed" if improved else ""),
            flush=True,
        )
        if improved:
            best_val, best_epoch = val_mse, epoch
            torch.save(
                {
                    "predictor": predictor.state_dict(),
                    "latent_dim": latent_dim,
                    "macro_dim": macro_dim,
                    "hidden_dim": HIDDEN_DIM,
                    "epoch": epoch,
                },
                HIGH_LEVEL_CKPT,
            )
    print(f"Saved checkpoint to {HIGH_LEVEL_CKPT} (best epoch {best_epoch}, val_mse={best_val:.4f})")

    # Validate what's actually on disk, not the final-epoch weights still in
    # memory -- those differ whenever the best epoch wasn't the last one.
    predictor.load_state_dict(torch.load(HIGH_LEVEL_CKPT, map_location=device, weights_only=False)["predictor"])
    _macro_conditioning_smoke_test(low_encoder, action_encoder, predictor, val_loader, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
