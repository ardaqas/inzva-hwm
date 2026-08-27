"""
PushT data pipeline for the HWM project (plan01.md, step 1).

Turns the raw lerobot/pusht download (./pusht_raw/) into a cached frame array
plus two PyTorch datasets: short fixed-length windows (for the low-level
world model) and variable-length waypoint chunks (for the action encoder /
high-level world model).

Run directly to build the frame cache and smoke-test the whole pipeline:
    python3 pusht_data.py
"""

import json
import random
import time
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path("pusht_raw")
CACHE_DIR = Path("cache")
FRAME_SHAPE = (96, 96, 3)  # (H, W, C)


def _video_path(root: Path) -> Path:
    return root / "videos/observation.image/chunk-000/file-000.mp4"


def build_or_load_frame_cache(
    root: Path = ROOT, cache_dir: Path = CACHE_DIR, force_rebuild: bool = False
) -> np.memmap:
    """Decode the shared PushT video once into a memmapped (N,96,96,3) uint8 RGB array.

    Video frame index N is verified to equal data-parquet row N exactly, so a
    single sequential decode pass aligns 1:1 with row order.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = cache_dir / "pusht_frames_uint8.dat"
    meta_path = cache_dir / "pusht_frames_meta.json"
    video_path = _video_path(root)

    info = json.loads((root / "meta/info.json").read_text())
    num_frames = info["total_frames"]
    h, w, c = FRAME_SHAPE
    video_stat = video_path.stat()

    if not force_rebuild and data_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if (
            meta.get("num_frames") == num_frames
            and meta.get("shape") == [h, w, c]
            and meta.get("video_size") == video_stat.st_size
            and meta.get("video_mtime") == video_stat.st_mtime
        ):
            return np.memmap(data_path, dtype=np.uint8, mode="r", shape=(num_frames, h, w, c))

    print(f"Building frame cache at {data_path} ({num_frames} frames)...")
    t0 = time.time()
    frames = np.memmap(data_path, dtype=np.uint8, mode="w+", shape=(num_frames, h, w, c))

    reader = imageio.get_reader(str(video_path))
    for i, frame in enumerate(reader):
        if i >= num_frames:
            break
        frames[i] = frame

    if i < num_frames - 1:
        raise RuntimeError(f"Video ended early at frame {i}/{num_frames}")

    frames.flush()
    meta_path.write_text(
        json.dumps(
            {
                "num_frames": num_frames,
                "shape": [h, w, c],
                "video_size": video_stat.st_size,
                "video_mtime": video_stat.st_mtime,
            }
        )
    )
    print(f"Built frame cache in {time.time() - t0:.1f}s")
    return np.memmap(data_path, dtype=np.uint8, mode="r", shape=(num_frames, h, w, c))


def load_stats(root: Path = ROOT) -> dict:
    stats = json.loads((root / "meta/stats.json").read_text())
    return {
        "state_mean": np.array(stats["observation.state"]["mean"], dtype=np.float32),
        "state_std": np.array(stats["observation.state"]["std"], dtype=np.float32),
        "action_mean": np.array(stats["action"]["mean"], dtype=np.float32),
        "action_std": np.array(stats["action"]["std"], dtype=np.float32),
    }


def normalize_state(x: np.ndarray, stats: dict) -> np.ndarray:
    return (x - stats["state_mean"]) / stats["state_std"]


def unnormalize_state(x: np.ndarray, stats: dict) -> np.ndarray:
    return x * stats["state_std"] + stats["state_mean"]


def normalize_action(x: np.ndarray, stats: dict) -> np.ndarray:
    return (x - stats["action_mean"]) / stats["action_std"]


def unnormalize_action(x: np.ndarray, stats: dict) -> np.ndarray:
    return x * stats["action_std"] + stats["action_mean"]


def _image_chw_float(frame_uint8: np.ndarray) -> np.ndarray:
    """(H,W,3) uint8 -> (3,H,W) float32 in [0,1]."""
    return frame_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0


class PushTEpisodes:
    """Shared container: parquet + frame cache, parsed/opened once."""

    def __init__(self, root: Path = ROOT, cache_dir: Path = CACHE_DIR, force_rebuild_cache: bool = False):
        self.root = Path(root)
        self.frames = build_or_load_frame_cache(self.root, cache_dir, force_rebuild_cache)

        episodes_df = pd.read_parquet(self.root / "meta/episodes/chunk-000/file-000.parquet")
        data_df = pd.read_parquet(self.root / "data/chunk-000/file-000.parquet")

        self.episode_bounds = list(
            zip(
                episodes_df["dataset_from_index"].to_numpy(dtype=np.int64).tolist(),
                episodes_df["dataset_to_index"].to_numpy(dtype=np.int64).tolist(),
            )
        )
        self.episode_lengths = np.array([to - frm for frm, to in self.episode_bounds], dtype=np.int64)
        self.num_episodes = len(self.episode_bounds)

        self.state = np.stack(data_df["observation.state"].to_numpy()).astype(np.float32)
        self.action = np.stack(data_df["action"].to_numpy()).astype(np.float32)
        self.reward = data_df["next.reward"].to_numpy(dtype=np.float32)
        self.done = data_df["next.done"].to_numpy(dtype=bool)
        self.success = data_df["next.success"].to_numpy(dtype=bool)

        self.stats = load_stats(self.root)

    def get_episode(self, idx: int) -> dict:
        frm, to = self.episode_bounds[idx]
        return {
            "image": np.asarray(self.frames[frm:to]),
            "state": self.state[frm:to],
            "action": self.action[frm:to],
            "reward": self.reward[frm:to],
            "done": self.done[frm:to],
            "success": self.success[frm:to],
            "length": to - frm,
        }


def set_seed(seed: int = 0):
    """Seed every RNG that affects training, so a rerun reproduces a checkpoint.

    The episode split and the waypoint-chunk sampler were already seeded via
    `np.random.default_rng(...)`, but weight initialisation and DataLoader
    shuffle order run off torch's *global* RNG, which nothing was seeding --
    so two runs of world_model.py produced different checkpoints from identical
    data. Returns a seeded generator to hand to DataLoader(generator=...).

    Note: this makes CPU training reproducible. On CUDA, cuDNN may still pick
    non-deterministic kernels; add torch.use_deterministic_algorithms(True)
    if you need bit-exact GPU reruns (it is slower, so it is not on by default).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


def make_episode_split(num_episodes: int, val_fraction: float = 0.1, seed: int = 0):
    """Episode-level train/val split (avoids temporal leakage between adjacent frames)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_episodes)
    n_val = int(round(num_episodes * val_fraction))
    val_ids = sorted(perm[:n_val].tolist())
    train_ids = sorted(perm[n_val:].tolist())
    return train_ids, val_ids


class PushTWindowDataset(Dataset):
    """Short fixed-length (image, state, action) windows for the low-level world model.

    action[t] transitions state[t] -> state[t+1] (verified empirically), so a
    window of H images/states carries H-1 actions.
    """

    def __init__(self, episodes: PushTEpisodes, episode_ids, window_len: int = 16, stride: int = 4):
        self.episodes = episodes
        self.window_len = window_len
        self.index = []
        for ep_idx in episode_ids:
            length = int(episodes.episode_lengths[ep_idx])
            last_start = length - window_len
            for start in range(0, last_start + 1, stride):
                self.index.append((ep_idx, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep_idx, start = self.index[i]
        frm, _ = self.episodes.episode_bounds[ep_idx]
        h = self.window_len
        g0 = frm + start

        images_u8 = np.asarray(self.episodes.frames[g0 : g0 + h])
        images = np.stack([_image_chw_float(f) for f in images_u8])

        state = normalize_state(self.episodes.state[g0 : g0 + h], self.episodes.stats)
        action = normalize_action(self.episodes.action[g0 : g0 + h - 1], self.episodes.stats)

        return {
            "image": torch.from_numpy(images),
            "state": torch.from_numpy(state),
            "action": torch.from_numpy(action),
            "episode_index": ep_idx,
            "start_frame": start,
        }


class PushTWaypointDataset(Dataset):
    """Variable-length primitive-action chunks between randomly sampled waypoints.

    PushT has no semantic waypoints, so chunk length k ~ Uniform[k_min, k_max]
    is drawn once per candidate at construction time (seeded, deterministic),
    to feed the step-4 action encoder with genuinely variable-length chunks.
    """

    def __init__(
        self,
        episodes: PushTEpisodes,
        episode_ids,
        k_min: int = 5,
        k_max: int = 15,
        candidate_stride: int = 5,
        seed: int = 0,
    ):
        self.episodes = episodes
        self.k_max = k_max
        rng = np.random.default_rng(seed)
        self.index = []  # (episode_idx, start_frame, k)
        for ep_idx in episode_ids:
            length = int(episodes.episode_lengths[ep_idx])
            max_start = length - 1 - k_min
            for start in range(0, max_start + 1, candidate_stride):
                max_k = min(k_max, length - 1 - start)
                k = int(rng.integers(k_min, max_k + 1))
                self.index.append((ep_idx, start, k))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep_idx, start, k = self.index[i]
        frm, _ = self.episodes.episode_bounds[ep_idx]
        stats = self.episodes.stats
        g_start, g_end = frm + start, frm + start + k

        start_image = _image_chw_float(np.asarray(self.episodes.frames[g_start]))
        end_image = _image_chw_float(np.asarray(self.episodes.frames[g_end]))
        start_state = normalize_state(self.episodes.state[g_start], stats)
        end_state = normalize_state(self.episodes.state[g_end], stats)

        actions = np.zeros((self.k_max, 2), dtype=np.float32)
        actions[:k] = normalize_action(self.episodes.action[g_start:g_end], stats)
        mask = np.zeros((self.k_max,), dtype=np.float32)
        mask[:k] = 1.0

        return {
            "start_image": torch.from_numpy(start_image),
            "start_state": torch.from_numpy(start_state),
            "end_image": torch.from_numpy(end_image),
            "end_state": torch.from_numpy(end_state),
            "actions": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(mask),
            "length": k,
            "episode_index": ep_idx,
            "start_frame": start,
            "end_frame": start + k,
        }


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    t0 = time.time()
    episodes = PushTEpisodes()
    print(f"Loaded PushTEpisodes in {time.time() - t0:.1f}s")

    assert episodes.num_episodes == 206, episodes.num_episodes
    assert int(episodes.episode_lengths.sum()) == 25650, int(episodes.episode_lengths.sum())
    print(f"num_episodes={episodes.num_episodes} total_frames={int(episodes.episode_lengths.sum())}")

    # Spot-check cache correctness: sequentially decode a fresh prefix of the
    # video and compare against the cached memmap at a few random offsets.
    targets = sorted(rng.choice(2000, size=5, replace=False).tolist())
    reader = imageio.get_reader(str(_video_path(episodes.root)))
    target_set = set(targets)
    decoded = {}
    for i, frame in enumerate(reader):
        if i in target_set:
            decoded[i] = frame
        if len(decoded) >= len(target_set):
            break

    for idx in targets:
        assert np.array_equal(decoded[idx], np.asarray(episodes.frames[idx])), f"cache mismatch at frame {idx}"
    print(f"Frame cache spot-check OK ({len(targets)}/{len(targets)} frames match fresh decode)")

    train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids) | set(val_ids) == set(range(episodes.num_episodes))
    print(f"train episodes={len(train_ids)} val episodes={len(val_ids)}")

    window_ds = PushTWindowDataset(episodes, train_ids, window_len=16, stride=4)
    waypoint_ds = PushTWaypointDataset(episodes, train_ids, k_min=5, k_max=15, candidate_stride=5, seed=0)
    print(f"window_ds len={len(window_ds)} waypoint_ds len={len(waypoint_ds)}")

    for i in rng.choice(len(window_ds), size=5, replace=False):
        sample = window_ds[int(i)]
        assert sample["image"].shape == (16, 3, 96, 96)
        assert sample["state"].shape == (16, 2)
        assert sample["action"].shape == (15, 2)
        assert sample["image"].min() >= 0.0 and sample["image"].max() <= 1.0
        assert not torch.isnan(sample["image"]).any()
        assert not torch.isnan(sample["state"]).any()
        assert not torch.isnan(sample["action"]).any()
    print("Window dataset sample checks OK")

    for i in rng.choice(len(waypoint_ds), size=5, replace=False):
        sample = waypoint_ds[int(i)]
        assert sample["start_image"].shape == (3, 96, 96)
        assert sample["actions"].shape == (15, 2)
        assert sample["action_mask"].shape == (15,)
        k = sample["length"]
        assert sample["action_mask"].sum().item() == k
        assert torch.all(sample["actions"][k:] == 0)
    print("Waypoint dataset sample checks OK")

    idxs = rng.choice(len(window_ds), size=200, replace=False)
    states = torch.stack([window_ds[int(i)]["state"] for i in idxs])
    actions = torch.stack([window_ds[int(i)]["action"] for i in idxs])
    print(f"normalized state mean={states.mean(dim=(0, 1)).tolist()} std={states.std(dim=(0, 1)).tolist()}")
    print(f"normalized action mean={actions.mean(dim=(0, 1)).tolist()} std={actions.std(dim=(0, 1)).tolist()}")

    for nw in (0, 2):
        loader = DataLoader(window_ds, batch_size=8, shuffle=True, num_workers=nw)
        batch = next(iter(loader))
        print(f"DataLoader(num_workers={nw}) batch image shape={tuple(batch['image'].shape)}")

    print("All step-1 smoke tests passed.")
