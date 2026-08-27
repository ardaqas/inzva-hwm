"""
Action encoder for the HWM project (plan01.md, step 4).

Compresses a variable-length primitive-action chunk (up to k_max steps,
zero-padded + masked) into a small fixed-size macro-action vector via a GRU
encoder/decoder trained end-to-end as a masked-reconstruction autoencoder.
Only the encoder is kept for step 5 (high-level world model) / step 6
(hierarchical planner) -- the decoder exists purely to give the encoder a
training signal and is discarded afterward.

Built on top of step 1's `PushTWaypointDataset` (variable-length chunks with
zero-padded actions + mask + start_state), which was sized for exactly this.

Run directly to train, checkpoint, and smoke-test:
    python3 action_encoder.py
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader

from pusht_data import PushTEpisodes, PushTWaypointDataset, make_episode_split, set_seed

CHECKPOINT_DIR = Path("checkpoints")
STATE_DIM = 2
ACTION_DIM = 2
MACRO_DIM = 4
HIDDEN_DIM = 64
K_MAX = 15


class ActionEncoder(nn.Module):
    """(actions, start_state, lengths) -> macro action in (-1,1)^macro_dim.

    Actions are absolute agent-position targets (see cem_planner.py), not
    deltas, so start_state is concatenated at every step to give the GRU a
    frame of reference -- otherwise the same physical motion starting from
    two different positions would look like two unrelated action sequences.
    """

    def __init__(self, macro_dim: int = MACRO_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.gru = nn.GRU(input_size=ACTION_DIM + STATE_DIM, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, macro_dim)

    def forward(self, actions: torch.Tensor, start_state: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # actions: (B,k_max,2), start_state: (B,2), lengths: (B,)
        state_rep = start_state.unsqueeze(1).expand(-1, actions.shape[1], -1)
        x = torch.cat([actions, state_rep], dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        return torch.tanh(self.fc(h_n.squeeze(0)))


class ActionDecoder(nn.Module):
    """(macro_action, start_state) -> reconstructed (k_max,2) action sequence.

    Generated open-loop from the initial hidden state: the only per-step
    input is a positional scalar t/k_max, never the real actions, so the
    macro code -- not leaked access to ground truth -- has to carry the
    reconstruction.
    """

    def __init__(self, macro_dim: int = MACRO_DIM, hidden_dim: int = HIDDEN_DIM, k_max: int = K_MAX):
        super().__init__()
        self.k_max = k_max
        self.init_fc = nn.Linear(macro_dim + STATE_DIM, hidden_dim)
        self.cell = nn.GRUCell(input_size=1, hidden_size=hidden_dim)
        self.out_fc = nn.Linear(hidden_dim, ACTION_DIM)

    def forward(self, macro: torch.Tensor, start_state: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.init_fc(torch.cat([macro, start_state], dim=-1)))
        outputs = []
        for t in range(self.k_max):
            step = torch.full((macro.shape[0], 1), t / self.k_max, device=macro.device)
            h = self.cell(step, h)
            outputs.append(self.out_fc(h))
        return torch.stack(outputs, dim=1)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    err = ((pred - target) ** 2) * mask.unsqueeze(-1)
    return err.sum() / (mask.sum() * pred.shape[-1])


def _run_epoch(encoder, decoder, loader, device, optim=None):
    train = optim is not None
    encoder.train(train)
    decoder.train(train)
    total, n = 0.0, 0
    for batch in loader:
        actions = batch["actions"].to(device)
        mask = batch["action_mask"].to(device)
        start_state = batch["start_state"].to(device)
        lengths = batch["length"].to(device)
        with torch.set_grad_enabled(train):
            macro = encoder(actions, start_state, lengths)
            recon = decoder(macro, start_state)
            loss = masked_mse(recon, actions, mask)
        if train:
            optim.zero_grad()
            loss.backward()
            optim.step()
        total += loss.item()
        n += 1
    return total / n


@torch.no_grad()
def _macro_stats_and_smoke_test(encoder, decoder, val_loader, device):
    """Computes empirical macro-code mean/std (needed to seed step-6 CEM
    sampling bounds, mirroring how cem_planner.py's init_std was derived from
    measured action deltas rather than guessed), and checks the macro code is
    doing real work: reconstruction from a sample's own macro code should beat
    both a shuffled-macro control and a zero-macro (state-only) baseline.
    """
    encoder.eval()
    decoder.eval()

    all_macros = []
    for batch in val_loader:
        m = encoder(batch["actions"].to(device), batch["start_state"].to(device), batch["length"].to(device))
        all_macros.append(m.cpu())
    all_macros = torch.cat(all_macros, dim=0)
    macro_mean = all_macros.mean(dim=0)
    macro_std = all_macros.std(dim=0)
    print(f"val macro stats: mean={macro_mean.tolist()} std={macro_std.tolist()}")

    batch = next(iter(val_loader))
    actions = batch["actions"].to(device)
    mask = batch["action_mask"].to(device)
    start_state = batch["start_state"].to(device)
    lengths = batch["length"].to(device)
    macro = encoder(actions, start_state, lengths)

    own_mse = masked_mse(decoder(macro, start_state), actions, mask).item()
    shuffled_macro = macro[torch.randperm(macro.shape[0])]
    shuf_mse = masked_mse(decoder(shuffled_macro, start_state), actions, mask).item()
    zero_mse = masked_mse(decoder(torch.zeros_like(macro), start_state), actions, mask).item()
    print(f"own-macro recon mse={own_mse:.4f}  shuffled-macro mse={shuf_mse:.4f}  zero-macro mse={zero_mse:.4f}")

    assert own_mse < 0.5 * shuf_mse, (
        f"macro code isn't carrying chunk-specific info vs a shuffled control: {own_mse:.4f} vs {shuf_mse:.4f}"
    )
    assert own_mse < 0.5 * zero_mse, (
        f"macro code isn't beating a state-only (zero-macro) baseline: {own_mse:.4f} vs {zero_mse:.4f}"
    )
    print("action_encoder.py smoke test passed.")
    return macro_mean, macro_std


def main(epochs: int = 30, batch_size: int = 64, seed: int = 0):
    gen = set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  seed: {seed}")
    episodes = PushTEpisodes()
    train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    train_ds = PushTWaypointDataset(episodes, train_ids, k_min=5, k_max=K_MAX, candidate_stride=5, seed=0)
    val_ds = PushTWaypointDataset(episodes, val_ids, k_min=5, k_max=K_MAX, candidate_stride=5, seed=0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"train chunks={len(train_ds)} val chunks={len(val_ds)} batches/epoch={len(train_loader)}")

    encoder = ActionEncoder().to(device)
    decoder = ActionDecoder().to(device)
    optim = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / "action_encoder.pt"
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = _run_epoch(encoder, decoder, train_loader, device, optim)
        val_loss = _run_epoch(encoder, decoder, val_loader, device, optim=None)
        dt = time.time() - t0
        print(f"epoch {epoch:3d} ({dt:4.1f}s) train_mse={train_loss:.4f} val_mse={val_loss:.4f}", flush=True)
        torch.save(
            {
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "macro_dim": MACRO_DIM,
                "hidden_dim": HIDDEN_DIM,
                "k_max": K_MAX,
                "epoch": epoch,
            },
            ckpt_path,
        )

    macro_mean, macro_std = _macro_stats_and_smoke_test(encoder, decoder, val_loader, device)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "macro_dim": MACRO_DIM,
            "hidden_dim": HIDDEN_DIM,
            "k_max": K_MAX,
            "epoch": epochs,
            "macro_mean": macro_mean,
            "macro_std": macro_std,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
