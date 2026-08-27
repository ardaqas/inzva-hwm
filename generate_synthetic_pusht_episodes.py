"""
Synthetic PushT episode generator for the HWM project.

Motivation: the 185-episode lerobot/pusht demo set (a) is small, (b) has
contact/pushing events only sparsely -- human demonstrators push efficiently,
so most frames are "agent moving through free space" -- and (c) never
exposes ground-truth block pose anywhere in its low-dim `observation.state`
(which is agent (x,y) only, see pusht_data.py); block_pos/block_angle only
ever exist inside the live simulator, via read_true_state(). Since we
control the simulator directly here, we get both of these for free:

  1. Arbitrarily more data, generated cheaply (no human teleop needed).
  2. Full ground truth (agent, block_pos, block_angle) logged at *every*
     step, enabling a real auxiliary block-pose supervision loss on the
     encoder in world_model.py -- not just implicit signal buried in pixels.

Policy: a "contact-biased random walk" with a sustained-push mode. Most of
the time the PD-controller target point is resampled near the block (random
angle/radius around its *current* position, so the agent approaches and
pushes through from varied directions); the rest of the time it's a fully
free-space random target, for background/negative diversity. This
deliberately over-represents contact events relative to the human demo data
-- exactly what a CEM planner needs, since planning searches actions far off
the expert-demonstration manifold.

On top of that: whenever the block is observed to actually move between two
consecutive steps (a proxy for "the agent is currently in contact and
pushing"), the policy stops resampling targets on the normal cadence and
instead holds the push direction fixed -- the target is kept a short
distance ahead of the block along the direction it just moved -- for a
sustained run of steps before reverting to normal retargeting. Without this,
the near-block retargeting above produces mostly brief incidental "bumps"
(a new random target every 3-8 steps, regardless of whether contact just
started) rather than the sustained, directed pushing needed to actually
relocate/reorient the block.

Output layout mirrors pusht_data.py's real-data cache so the two can be
loaded side by side or concatenated:
    <out_dir>/frames_uint8.dat        memmapped (N,96,96,3) uint8 RGB
    <out_dir>/episodes.npz            action, agent_pos, block_pos,
                                       block_angle, episode_bounds (all
                                       aligned to the frame cache's rows)

Run directly:
    python3 generate_synthetic_pusht_episodes.py --episodes 300 --steps 75
"""

import argparse
import time
from pathlib import Path

import numpy as np

# Deliberately deferred into generate_episode()/main() rather than imported at
# module level: eval_planner_sim.py pulls in cem_planner.py, which imports
# world_model.py -- and world_model.py imports *this* module (optionally, to
# get SyntheticPushTEpisodes). A module-level import here would make that a
# real circular import; world_model.py's `except ImportError` swallows the
# failure silently, so instead of an error you'd just get the aux block-pose
# loss quietly turned into a no-op. Deferring the import until it's actually
# needed (i.e. not by world_model.py, which only touches SyntheticPushTEpisodes)
# avoids the cycle entirely.

ACTION_LOW = np.array([0.0, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([512.0, 512.0], dtype=np.float32)
CONTACT_DISP_THRESHOLD = 0.5  # px of block movement between steps counted as "in contact"


def contact_biased_target(rng: np.random.Generator, block_pos: np.ndarray, near_prob: float = 0.7,
                           radius_range: tuple = (20.0, 130.0)) -> np.ndarray:
    """Sample a PD-controller target: usually near the block (bias toward
    contact/pushing), sometimes free-space random (background diversity).
    """
    if rng.random() < near_prob:
        angle = rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(*radius_range)
        target = block_pos + radius * np.array([np.cos(angle), np.sin(angle)])
    else:
        target = rng.uniform(0.0, 512.0, size=2)
    return np.clip(target, ACTION_LOW, ACTION_HIGH).astype(np.float32)


def generate_episode(env, rng: np.random.Generator, steps: int, retarget_every: tuple = (3, 8),
                      push_duration_range: tuple = (8, 20), push_radius_range: tuple = (30.0, 90.0),
                      push_dir_jitter: float = 0.3):
    from eval_planner_sim import read_true_state, sample_start_state

    start_state = sample_start_state(rng)
    obs, _info = env.reset(options={"reset_to_state": start_state})

    images = np.empty((steps, 96, 96, 3), dtype=np.uint8)
    actions = np.empty((steps, 2), dtype=np.float32)
    agent_pos = np.empty((steps, 2), dtype=np.float64)
    block_pos = np.empty((steps, 2), dtype=np.float64)
    block_angle = np.empty((steps,), dtype=np.float64)

    target = None
    next_retarget = 0
    prev_block_pos = None
    push_steps_left = 0
    push_dir = None
    for t in range(steps):
        true_state = read_true_state(env)
        cur_block_pos = true_state["block_pos"]
        moved = prev_block_pos is not None and (
            np.linalg.norm(cur_block_pos - prev_block_pos) > CONTACT_DISP_THRESHOLD
        )

        if push_steps_left > 0:
            # mid-push: keep leading the block in the same direction instead
            # of resampling, so contact is sustained rather than a one-step bump
            push_steps_left -= 1
            target = cur_block_pos + push_dir * rng.uniform(*push_radius_range)
        elif moved and target is not None:
            # contact just detected -- start a sustained push in the
            # direction the block is already moving
            raw_dir = cur_block_pos - prev_block_pos
            angle = np.arctan2(raw_dir[1], raw_dir[0]) + rng.normal(0, push_dir_jitter)
            push_dir = np.array([np.cos(angle), np.sin(angle)])
            push_steps_left = int(rng.integers(*push_duration_range))
            target = cur_block_pos + push_dir * rng.uniform(*push_radius_range)
        elif target is None or t >= next_retarget:
            target = contact_biased_target(rng, cur_block_pos)
            next_retarget = t + int(rng.integers(*retarget_every))
        # small per-step jitter so consecutive actions aren't bit-identical
        jitter = rng.normal(0, 3.0, size=2).astype(np.float32)
        action = np.clip(target + jitter, ACTION_LOW, ACTION_HIGH).astype(np.float32)

        images[t] = obs
        actions[t] = action
        agent_pos[t] = true_state["agent"]
        block_pos[t] = cur_block_pos
        block_angle[t] = true_state["block_angle"]

        prev_block_pos = cur_block_pos
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            # keep the episode fixed-length for simplicity: reset and
            # continue accumulating frames under a fresh start state
            start_state = sample_start_state(rng)
            obs, _info = env.reset(options={"reset_to_state": start_state})
            target = None
            prev_block_pos = None
            push_steps_left = 0

    return {
        "images": images, "action": actions, "agent_pos": agent_pos,
        "block_pos": block_pos, "block_angle": block_angle,
    }


class SyntheticPushTEpisodes:
    """Loader for generator output. Duck-type compatible with the fields
    PushTWindowDataset/PushTWaypointDataset (pusht_data.py) actually read
    (.frames, .state, .action, .episode_bounds, .episode_lengths,
    .num_episodes, .stats), plus block_pos/block_angle which real
    PushTEpisodes doesn't have -- check with hasattr(episodes, "block_pos")
    before relying on it, e.g. when writing the auxiliary block-pose loss.
    """

    def __init__(self, out_dir: Path, stats: dict):
        out_dir = Path(out_dir)
        meta = np.load(out_dir / "episodes.npz")
        n = meta["action"].shape[0]
        self.frames = np.memmap(out_dir / "frames_uint8.dat", dtype=np.uint8, mode="r", shape=(n, 96, 96, 3))
        self.action = meta["action"]
        self.state = meta["agent_pos"].astype(np.float32)  # agent-only, matches real data's "state"
        self.block_pos = meta["block_pos"]
        self.block_angle = meta["block_angle"]
        bounds = meta["episode_bounds"]
        self.episode_bounds = list(map(tuple, bounds.tolist()))
        self.episode_lengths = np.array([to - frm for frm, to in self.episode_bounds], dtype=np.int64)
        self.num_episodes = len(self.episode_bounds)
        self.stats = stats  # pass in the real dataset's stats to keep normalization aligned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--out-dir", type=str, default="synthetic_pusht")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from eval_planner_sim import make_env

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = make_env()

    total = args.episodes * args.steps
    frames = np.memmap(out_dir / "frames_uint8.dat", dtype=np.uint8, mode="w+", shape=(total, 96, 96, 3))
    all_action = np.empty((total, 2), dtype=np.float32)
    all_agent = np.empty((total, 2), dtype=np.float64)
    all_block_pos = np.empty((total, 2), dtype=np.float64)
    all_block_angle = np.empty((total,), dtype=np.float64)
    bounds = []

    t0 = time.time()
    cursor = 0
    for ep in range(args.episodes):
        ep_data = generate_episode(env, rng, args.steps)
        n = args.steps
        frames[cursor:cursor + n] = ep_data["images"]
        all_action[cursor:cursor + n] = ep_data["action"]
        all_agent[cursor:cursor + n] = ep_data["agent_pos"]
        all_block_pos[cursor:cursor + n] = ep_data["block_pos"]
        all_block_angle[cursor:cursor + n] = ep_data["block_angle"]
        bounds.append((cursor, cursor + n))
        cursor += n
        if (ep + 1) % 20 == 0:
            dt = time.time() - t0
            print(f"episode {ep + 1}/{args.episodes} ({dt:.1f}s, {dt / (ep + 1):.2f}s/ep)", flush=True)

    frames.flush()
    np.savez(
        out_dir / "episodes.npz",
        action=all_action, agent_pos=all_agent,
        block_pos=all_block_pos, block_angle=all_block_angle,
        episode_bounds=np.array(bounds, dtype=np.int64),
    )
    env.close()

    # quick sanity check: contact rate should be much higher than the human
    # demo set's -- fraction of steps where the block moved meaningfully
    # relative to the previous step
    disp = np.linalg.norm(np.diff(all_block_pos, axis=0), axis=1)
    contact_frac = float((disp > CONTACT_DISP_THRESHOLD).mean())
    print(f"\nGenerated {total} frames across {args.episodes} episodes -> {out_dir}/")
    print(f"contact-frame fraction (block moved >{CONTACT_DISP_THRESHOLD}px vs prev step): {contact_frac:.1%}")
    print("(compare this against the real lerobot/pusht dataset's rate before trusting the bias worked)")


if __name__ == "__main__":
    main()
