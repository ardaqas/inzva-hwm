"""
Low-level world model for the HWM project (plan01.md, step 2).

Widened from-scratch CNN encoder + recurrent (GRU) dynamics predictor,
trained jointly from scratch via multi-step latent rollout prediction with
VICReg-style variance/covariance regularization to prevent representation
collapse (no momentum/target encoder or stop-gradient needed).

--- Scale-up (added 2026-08-17, see plans.md #1) ---
The original encoder (~210K params) and predictor (~30K params, a
single-step Markov MLP: z_{t+1}=z_t+MLP(z_t,a_t)) were both far below the
paper's backbones, and the single-step MLP in particular has no mechanism
to represent state that only exists across a short history (e.g. "am I
currently in contact with the block"). This version widens the encoder
(more channels, one extra conv block) and replaces the MLP predictor with a
small GRU: z_{t+1} = z_t + readout(h_t), where h_t is a recurrent hidden
state updated from (z_t, a_t, h_{t-1}) at every rollout step, so the
predictor actually accumulates context instead of being purely Markovian.

--- Auxiliary block-pose head (added 2026-08-15) ---
Diagnosis from the eval conversation: nothing in the original objective ever
supervises block pose. The real lerobot/pusht dataset's low-dim
`observation.state` is agent (x,y) only (see pusht_data.py), and block
motion is a sparse, contact-only fraction of frames, so a from-scratch
encoder trained with pure self-supervised rollout + VICReg has every
incentive to encode mostly agent position -- functionally solving PushT like
a maze, indifferent to whether the T actually got pushed.

generate_synthetic_pusht_episodes.py closes that gap: it drives the real
simulator with a contact-biased random policy and logs true block_pos /
block_angle at every frame. This file adds a small BlockPoseHead trained to
regress that ground truth from the encoder's own latent (z_target), which
directly forces block pose into the representation. It's fully backward
compatible: if no synthetic data is found, training falls back to exactly
the original real-data-only behavior with the aux loss term contributing
zero.

--- Rollout block-pose supervision (added 2026-08-19) ---
The BlockPoseHead above only ever supervised z_target (the encoder's own
still-frame latent), so the Predictor never got a direct gradient tying an
action to a block-pose outcome -- only indirect pressure via whole-latent
MSE (`inv`). `compute_loss` now reuses the same BlockPoseHead on z_pred too
(shifted one frame: z_pred[:, t] predicts z_target[:, t+1]), without
detaching, so gradient flows back through the Predictor. `aux` is now
`aux_still + aux_roll`; both are logged separately. `_eval_block_pose_rollout`
mirrors `_eval_block_pose` but reads the head off a real multi-step Predictor
rollout instead of encoder(images), to check the gap actually closed rather
than just trusting the loss.

Run directly to train and checkpoint:
    python3 world_model.py
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from pusht_data import PushTEpisodes, PushTWindowDataset, make_episode_split, set_seed

try:
    from generate_synthetic_pusht_episodes import SyntheticPushTEpisodes
    _HAS_SYNTHETIC_MODULE = True
except ImportError:
    _HAS_SYNTHETIC_MODULE = False

CHECKPOINT_DIR = Path("checkpoints")
LATENT_DIM = 64
ACTION_DIM = 2
HIDDEN_DIM = 384  # predictor GRU hidden size (widened from the old 128-unit MLP hidden size)
PREDICTOR_NUM_LAYERS = 2
INV_COEFF, VAR_COEFF, COV_COEFF = 25.0, 25.0, 1.0
AUX_COEFF = 5.0  # weight on the block-pose auxiliary regression loss
BLOCK_POS_SCALE = 512.0  # PushT canvas is 512x512; fixed-scale normalization


class Encoder(nn.Module):
    """4x stride-2 downsample (96 -> 6) plus one extra stride-1 refinement
    block, widened to 32-64-128-256-256 channels (~1.6M params, vs. the
    original 16-32-64-64 / ~210K). Same 6x6 spatial bottleneck as before, so
    only the channel widths and depth changed, not the receptive field.
    """

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(16, 128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.GroupNorm(16, 256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, stride=1, padding=1), nn.GroupNorm(16, 256), nn.ReLU(),
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(256 * 6 * 6, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., 3, 96, 96) -> (..., latent_dim)
        leading_shape = x.shape[:-3]
        x = x.reshape(-1, *x.shape[-3:])
        feat = self.net(x).flatten(1)
        feat = self.dropout(feat)
        z = self.fc(feat)
        return z.reshape(*leading_shape, -1)


class Predictor(nn.Module):
    """Recurrent dynamics: z_{t+1} = z_t + readout(h_t), h_t = GRU(z_t, a_t, h_{t-1}).

    Replaces the old single-step Markov MLP (z_{t+1}=z_t+MLP(z_t,a_t)), which
    had no way to represent state that only exists across a short history
    (e.g. "currently in contact"). The GRU hidden state accumulates that
    context across the rollout instead of being recomputed from scratch at
    every step. Stateful across calls: callers pass `hidden` explicitly and
    thread the returned value into the next call (`hidden=None` on the first
    step of a rollout starts from a learned initial state).
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = PREDICTOR_NUM_LAYERS,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(latent_dim + action_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.h0 = nn.Parameter(torch.zeros(num_layers, 1, hidden_dim))

    def init_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        return self.h0.expand(self.num_layers, batch_size, self.hidden_dim).contiguous().to(device)

    def forward(
        self, z: torch.Tensor, a: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """z: (B,D), a: (B,A), hidden: (num_layers,B,H) or None -> (z_next (B,D), hidden_next (num_layers,B,H))."""
        if hidden is None:
            hidden = self.init_hidden(z.shape[0], device=z.device)
        x = torch.cat([z, a], dim=-1).unsqueeze(1)  # (B,1,D+A)
        out, hidden_next = self.gru(x, hidden)
        delta = self.readout(out.squeeze(1))
        return z + delta, hidden_next


class BlockPoseHead(nn.Module):
    """z -> (block_x/512, block_y/512, sin(block_angle), cos(block_angle)).

    Predicts sin/cos rather than the raw angle to avoid the +-pi wraparound
    discontinuity. Deliberately small and applied directly to the encoder's
    own per-frame latent (z_target), not through the predictor -- the goal
    is to shape what the encoder represents, not the dynamics model.
    """

    def __init__(self, latent_dim: int = LATENT_DIM, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class WindowDatasetWithBlockLabel(PushTWindowDataset):
    """PushTWindowDataset + per-frame block_pos/block_angle, when available.

    Works for both real PushTEpisodes (no block ground truth -> zeros +
    has_block_label=0, identical effect to the original dataset for loss
    purposes) and SyntheticPushTEpisodes (real ground truth ->
    has_block_label=1), so the two can be concatenated into one DataLoader
    and trained on with mixed batches.
    """

    def __getitem__(self, i):
        sample = super().__getitem__(i)
        h = self.window_len
        block_pos = getattr(self.episodes, "block_pos", None)
        block_angle = getattr(self.episodes, "block_angle", None)
        if block_pos is not None and block_angle is not None:
            ep_idx, start = self.index[i]
            frm, _ = self.episodes.episode_bounds[ep_idx]
            g0 = frm + start
            bp = block_pos[g0 : g0 + h] / BLOCK_POS_SCALE
            ba = block_angle[g0 : g0 + h]
            sample["block_pos"] = torch.from_numpy(bp.astype(np.float32))
            sample["block_sincos"] = torch.from_numpy(
                np.stack([np.sin(ba), np.cos(ba)], axis=-1).astype(np.float32)
            )
            sample["has_block_label"] = torch.ones(h, dtype=torch.float32)
        else:
            sample["block_pos"] = torch.zeros(h, 2, dtype=torch.float32)
            sample["block_sincos"] = torch.zeros(h, 2, dtype=torch.float32)
            sample["has_block_label"] = torch.zeros(h, dtype=torch.float32)
        return sample


def variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.mean(F.relu(gamma - std))


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off_diag = cov - torch.diag(torch.diagonal(cov))
    return (off_diag ** 2).sum() / d


def rollout(encoder: Encoder, predictor: Predictor, images: torch.Tensor, actions: torch.Tensor):
    """images: (B,H,3,96,96), actions: (B,H-1,2) -> z_pred (B,H-1,D), z_target (B,H,D)."""
    z_target = encoder(images)
    z = z_target[:, 0]
    hidden = None
    preds = []
    for t in range(actions.shape[1]):
        z, hidden = predictor(z, actions[:, t], hidden)
        preds.append(z)
    z_pred = torch.stack(preds, dim=1)
    return z_pred, z_target


def compute_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    block_pose_head: "BlockPoseHead | None" = None,
    block_pos: torch.Tensor | None = None,
    block_sincos: torch.Tensor | None = None,
    has_block_label: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    inv = F.mse_loss(z_pred, z_target[:, 1:])
    z_flat = z_target.reshape(-1, z_target.shape[-1])
    var = variance_loss(z_flat)
    cov = covariance_loss(z_flat)

    if block_pose_head is not None and has_block_label is not None and has_block_label.sum() > 0:
        target = torch.cat([block_pos, block_sincos], dim=-1)  # (B,H,4)

        # Still-frame term: encoder's own per-frame latent vs. true block pose.
        pred_still = block_pose_head(z_target)  # (B,H,4)
        per_frame_se_still = ((pred_still - target) ** 2).sum(dim=-1)  # (B,H)
        aux_still = (per_frame_se_still * has_block_label).sum() / has_block_label.sum().clamp(min=1.0)

        # Rollout term: same head, reused (not a second instance) on the
        # Predictor's imagined z_pred (not detached, so this is a direct
        # action->block-pose-outcome gradient into the dynamics model), shifted
        # one frame since z_pred[:, t] predicts z_target[:, t+1].
        target_roll = target[:, 1:]
        has_block_label_roll = has_block_label[:, 1:]
        pred_roll = block_pose_head(z_pred)  # (B,H-1,4)
        per_frame_se_roll = ((pred_roll - target_roll) ** 2).sum(dim=-1)  # (B,H-1)
        aux_roll = (per_frame_se_roll * has_block_label_roll).sum() / has_block_label_roll.sum().clamp(min=1.0)
    else:
        aux_still = torch.zeros((), device=z_target.device)
        aux_roll = torch.zeros((), device=z_target.device)

    aux = aux_still + aux_roll

    total = INV_COEFF * inv + VAR_COEFF * var + COV_COEFF * cov + AUX_COEFF * aux
    std = z_flat.std(dim=0).mean()
    stats = {
        "total": total.item(), "inv": inv.item(), "var": var.item(),
        "cov": cov.item(), "aux": aux.item(), "aux_still": aux_still.item(),
        "aux_roll": aux_roll.item(), "std": std.item(),
    }
    return total, stats


def _run_epoch(encoder, predictor, block_pose_head, loader, device, optim=None):
    train = optim is not None
    encoder.train(train)
    predictor.train(train)
    block_pose_head.train(train)
    totals = {
        "total": 0.0, "inv": 0.0, "var": 0.0, "cov": 0.0,
        "aux": 0.0, "aux_still": 0.0, "aux_roll": 0.0, "std": 0.0,
    }
    n = 0
    for batch in loader:
        images = batch["image"].to(device)
        actions = batch["action"].to(device)
        block_pos = batch["block_pos"].to(device)
        block_sincos = batch["block_sincos"].to(device)
        has_block_label = batch["has_block_label"].to(device)
        with torch.set_grad_enabled(train):
            z_pred, z_target = rollout(encoder, predictor, images, actions)
            loss, stats = compute_loss(
                z_pred, z_target, block_pose_head, block_pos, block_sincos, has_block_label
            )
        if train:
            optim.zero_grad()
            loss.backward()
            optim.step()
        for k in totals:
            totals[k] += stats[k]
        n += 1
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def _eval_block_pose(encoder, block_pose_head, loader, device) -> dict:
    """Held-out, physically-interpretable diagnostic: how well does the
    encoder's own latent let us recover true block pose? Only meaningful on
    a loader built from synthetic (labeled) data.
    """
    encoder.eval()
    block_pose_head.eval()
    pos_err_px, angle_err_deg, n = 0.0, 0.0, 0
    for batch in loader:
        images = batch["image"].to(device)
        block_pos = batch["block_pos"].to(device) * BLOCK_POS_SCALE
        block_angle_true = torch.atan2(batch["block_sincos"][..., 0], batch["block_sincos"][..., 1]).to(device)
        z = encoder(images)
        pred = block_pose_head(z)
        pred_pos = pred[..., :2] * BLOCK_POS_SCALE
        pred_angle = torch.atan2(pred[..., 2], pred[..., 3])
        pos_err = torch.linalg.norm(pred_pos - block_pos, dim=-1)
        angle_err = (pred_angle - block_angle_true + torch.pi) % (2 * torch.pi) - torch.pi
        pos_err_px += pos_err.sum().item()
        angle_err_deg += angle_err.abs().sum().item() * 180 / np.pi
        n += pos_err.numel()
    if n == 0:
        return {"block_pos_err_px": float("nan"), "block_angle_err_deg": float("nan")}
    return {"block_pos_err_px": pos_err_px / n, "block_angle_err_deg": angle_err_deg / n}


@torch.no_grad()
def _eval_block_pose_rollout(encoder, predictor, block_pose_head, loader, device) -> dict:
    """Rollout counterpart to _eval_block_pose: instead of reading block_pose_head
    off encoder(images) directly, imagines forward through the real multi-step
    Predictor (same `rollout()` used in training) and reads block_pose_head off
    z_pred at each step, compared against the true block pose one frame ahead.
    This is the number that actually reflects whether aux_roll closed the
    "crystal ball" gap -- aux_roll going down is only useful if this also does.
    """
    encoder.eval()
    predictor.eval()
    block_pose_head.eval()
    pos_err_px, angle_err_deg, n = 0.0, 0.0, 0
    for batch in loader:
        images = batch["image"].to(device)
        actions = batch["action"].to(device)
        block_pos = batch["block_pos"][:, 1:].to(device) * BLOCK_POS_SCALE
        block_angle_true = torch.atan2(
            batch["block_sincos"][..., 0], batch["block_sincos"][..., 1]
        )[:, 1:].to(device)
        z_pred, _ = rollout(encoder, predictor, images, actions)
        pred = block_pose_head(z_pred)
        pred_pos = pred[..., :2] * BLOCK_POS_SCALE
        pred_angle = torch.atan2(pred[..., 2], pred[..., 3])
        pos_err = torch.linalg.norm(pred_pos - block_pos, dim=-1)
        angle_err = (pred_angle - block_angle_true + torch.pi) % (2 * torch.pi) - torch.pi
        pos_err_px += pos_err.sum().item()
        angle_err_deg += angle_err.abs().sum().item() * 180 / np.pi
        n += pos_err.numel()
    if n == 0:
        return {"block_pos_err_px": float("nan"), "block_angle_err_deg": float("nan")}
    return {"block_pos_err_px": pos_err_px / n, "block_angle_err_deg": angle_err_deg / n}


def main(epochs: int = 50, batch_size: int = 64, synthetic_dir: str | None = "synthetic_pusht",
         seed: int = 0):
    gen = set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  seed: {seed}")
    episodes = PushTEpisodes()
    train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    train_ds = WindowDatasetWithBlockLabel(episodes, train_ids, window_len=16, stride=4)
    val_ds = WindowDatasetWithBlockLabel(episodes, val_ids, window_len=16, stride=4)

    synthetic_val_loader = None
    if synthetic_dir and _HAS_SYNTHETIC_MODULE and (Path(synthetic_dir) / "episodes.npz").exists():
        synth = SyntheticPushTEpisodes(synthetic_dir, stats=episodes.stats)
        synth_train_ids, synth_val_ids = make_episode_split(synth.num_episodes, val_fraction=0.1, seed=0)
        synth_train_ds = WindowDatasetWithBlockLabel(synth, synth_train_ids, window_len=16, stride=4)
        synth_val_ds = WindowDatasetWithBlockLabel(synth, synth_val_ids, window_len=16, stride=4)
        train_ds = ConcatDataset([train_ds, synth_train_ds])
        synthetic_val_loader = DataLoader(synth_val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        print(
            f"Loaded synthetic data from {synthetic_dir}/: "
            f"{len(synth_train_ds)} train windows, {len(synth_val_ds)} val windows (block-labeled)"
        )
    else:
        print(f"No synthetic data found at {synthetic_dir}/ -- training on real data only "
              f"(aux loss will be a no-op, identical to the original run)")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(0),
    )
    print(f"train windows={len(train_ds)} val windows={len(val_ds)} batches/epoch={len(train_loader)}")

    encoder = Encoder().to(device)
    predictor = Predictor().to(device)
    block_pose_head = BlockPoseHead().to(device)
    n_enc = sum(p.numel() for p in encoder.parameters())
    n_pred = sum(p.numel() for p in predictor.parameters())
    print(f"encoder params={n_enc:,} predictor params={n_pred:,} (GRU hidden_dim={HIDDEN_DIM}, num_layers={PREDICTOR_NUM_LAYERS})")
    optim = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()) + list(block_pose_head.parameters()), lr=1e-3
    )

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / "world_model.pt"
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_stats = _run_epoch(encoder, predictor, block_pose_head, train_loader, device, optim)
        val_stats = _run_epoch(encoder, predictor, block_pose_head, val_loader, device, optim=None)
        dt = time.time() - t0
        log = (
            f"epoch {epoch:3d} ({dt:4.1f}s) "
            f"train: total={train_stats['total']:.3f} inv={train_stats['inv']:.4f} "
            f"var={train_stats['var']:.4f} cov={train_stats['cov']:.4f} aux={train_stats['aux']:.4f} "
            f"(still={train_stats['aux_still']:.4f} roll={train_stats['aux_roll']:.4f}) "
            f"std={train_stats['std']:.3f} | val: total={val_stats['total']:.3f} inv={val_stats['inv']:.4f} "
            f"var={val_stats['var']:.4f} cov={val_stats['cov']:.4f} aux={val_stats['aux']:.4f} "
            f"(still={val_stats['aux_still']:.4f} roll={val_stats['aux_roll']:.4f}) "
            f"std={val_stats['std']:.3f}"
        )
        if synthetic_val_loader is not None:
            block_diag = _eval_block_pose(encoder, block_pose_head, synthetic_val_loader, device)
            block_roll_diag = _eval_block_pose_rollout(
                encoder, predictor, block_pose_head, synthetic_val_loader, device
            )
            log += (
                f" | block(val,synthetic): pos_err={block_diag['block_pos_err_px']:.1f}px "
                f"angle_err={block_diag['block_angle_err_deg']:.1f}deg"
                f" | block_rollout(val,synthetic): pos_err={block_roll_diag['block_pos_err_px']:.1f}px "
                f"angle_err={block_roll_diag['block_angle_err_deg']:.1f}deg"
            )
        print(log, flush=True)
        torch.save(
            {
                "encoder": encoder.state_dict(),
                "predictor": predictor.state_dict(),
                "block_pose_head": block_pose_head.state_dict(),
                "latent_dim": LATENT_DIM,
                "action_dim": ACTION_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": PREDICTOR_NUM_LAYERS,
                "epoch": epoch,
            },
            ckpt_path,
        )
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
