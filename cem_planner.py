"""
Flat CEM planner over primitive 2D actions for the HWM project (plan01.md, step 3).

Given a start image and a goal image, searches for a sequence of primitive
actions that drives the trained low-level world model's latent rollout from
the start latent to the goal latent, using the Cross-Entropy Method. Built on
top of step 2's `Encoder`/`Predictor` (checkpoints/world_model.pt).

No decoder exists in this project, so "does the plan work" can only be judged
in latent space here; grounded verification against real physics lives in
eval_planner_sim.py.

Run directly for a fast, offline (no-simulator) smoke test:
    python3 cem_planner.py
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pusht_data import PushTEpisodes, _image_chw_float, make_episode_split, normalize_action
from world_model import BlockPoseHead, Encoder, Predictor

CHECKPOINT_PATH = Path("checkpoints/world_model.pt")
ACTION_LOW = np.array([0.0, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([512.0, 512.0], dtype=np.float32)
W_BLOCK_DEFAULT = 5.0  # matches world_model.py's AUX_COEFF scale on the block-pose aux loss


@dataclass
class CEMConfig:
    horizon: int = 8
    population: int = 256
    elite_frac: float = 0.1
    iterations: int = 6
    init_std: float = 40.0  # raw px; ~p99 of real single-step action deltas, not stats["action_std"] (~100px,
    # which reflects dataset-wide variation across episodes, not step-to-step motion)
    min_std: float = 2.0  # raw px floor, prevents premature collapse
    w_final: float = 1.0
    w_traj: float = 0.2
    w_block: float = W_BLOCK_DEFAULT  # only applied when a block_pose_head is actually passed to cem_plan
    seed: int | None = None


def load_world_model(path: Path = CHECKPOINT_PATH) -> tuple[Encoder, Predictor]:
    assert path.exists(), f"{path} not found — run `python3 world_model.py` first (step 2)"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    encoder = Encoder(ckpt["latent_dim"])
    predictor = Predictor(ckpt["latent_dim"], ckpt["action_dim"], ckpt["hidden_dim"], ckpt["num_layers"])
    encoder.load_state_dict(ckpt["encoder"])
    predictor.load_state_dict(ckpt["predictor"])
    encoder.eval()
    predictor.eval()
    return encoder, predictor


def load_block_pose_head(path: Path = CHECKPOINT_PATH) -> BlockPoseHead | None:
    """Loads the auxiliary block-pose readout head trained alongside the encoder
    (world_model.py's BlockPoseHead), if the checkpoint has one.

    Lets rollout_costs score candidate plans by predicted block pose instead of
    only raw full-latent distance, which is dominated by agent position (moves
    every frame) over block position (moves only on contact) -- see reports.md
    2026-08-17. Returns None for checkpoints without the head, in which case
    rollout_costs' block term is a no-op (fully backward compatible).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "block_pose_head" not in ckpt:
        return None
    head = BlockPoseHead(ckpt["latent_dim"])
    head.load_state_dict(ckpt["block_pose_head"])
    head.eval()
    return head


@torch.no_grad()
def encode_image(encoder: Encoder, image_uint8_hw3: np.ndarray) -> torch.Tensor:
    """(96,96,3) uint8 RGB -> (latent_dim,) latent."""
    x = torch.from_numpy(_image_chw_float(image_uint8_hw3)).unsqueeze(0)
    return encoder(x).squeeze(0)


@torch.no_grad()
def rollout_costs(
    predictor: Predictor,
    z0: torch.Tensor,
    actions_norm: torch.Tensor,
    z_goal: torch.Tensor,
    w_final: float,
    w_traj: float,
    block_pose_head: BlockPoseHead | None = None,
    w_block: float = W_BLOCK_DEFAULT,
) -> torch.Tensor:
    """z0: (D,), actions_norm: (pop,H,2) normalized, z_goal: (D,) -> costs (pop,).

    When block_pose_head is given, adds a second term computed on the head's
    (block_x, block_y, sin, cos) readout of each rolled-out latent vs. the same
    readout of z_goal, weighted by w_block. Raw full-latent MSE alone is
    dominated by agent position (moves every frame) over block position (moves
    only on contact), so a plan that matches agent position while ignoring the
    block can still score well on it -- this term makes "did the block get
    pushed to the right place" count explicitly instead of only implicitly.
    """
    pop = actions_norm.shape[0]
    z = z0.unsqueeze(0).expand(pop, -1).clone()
    hidden = None
    dists = []
    block_dists = [] if block_pose_head is not None else None
    block_goal = block_pose_head(z_goal.unsqueeze(0)) if block_pose_head is not None else None
    for t in range(actions_norm.shape[1]):
        z, hidden = predictor(z, actions_norm[:, t], hidden)
        dists.append(((z - z_goal) ** 2).sum(dim=-1))
        if block_pose_head is not None:
            block_pred = block_pose_head(z)
            block_dists.append(((block_pred - block_goal) ** 2).sum(dim=-1))
    dists = torch.stack(dists, dim=1)  # (pop, H)
    cost = w_final * dists[:, -1] + w_traj * dists.mean(dim=1)
    if block_pose_head is not None:
        block_dists = torch.stack(block_dists, dim=1)  # (pop, H)
        cost = cost + w_block * (w_final * block_dists[:, -1] + w_traj * block_dists.mean(dim=1))
    return cost


@torch.no_grad()
def cem_plan(
    predictor: Predictor,
    stats: dict,
    z_start: torch.Tensor,
    z_goal: torch.Tensor,
    cfg: CEMConfig,
    current_agent_pos: np.ndarray | None = None,
    block_pose_head: BlockPoseHead | None = None,
) -> dict:
    """Search for an H-step raw-pixel action sequence via CEM. Returns dict with
    actions (H,2) raw px, mean_actions (H,2) raw px, cost (float), history (list[float]).
    """
    rng = np.random.default_rng(cfg.seed)
    H = cfg.horizon
    init_center = (
        np.asarray(current_agent_pos, dtype=np.float32)
        if current_agent_pos is not None
        else stats["action_mean"]
    )
    mean = np.tile(init_center, (H, 1))
    std = np.full((H, 2), cfg.init_std, dtype=np.float32)
    n_elite = max(2, round(cfg.population * cfg.elite_frac))
    best_actions, best_cost, history = None, float("inf"), []

    for _ in range(cfg.iterations):
        noise = rng.standard_normal((cfg.population, H, 2)).astype(np.float32)
        candidates = np.clip(mean[None] + noise * std[None], ACTION_LOW, ACTION_HIGH)
        actions_norm = torch.from_numpy(normalize_action(candidates, stats).astype(np.float32))
        costs = rollout_costs(
            predictor, z_start, actions_norm, z_goal, cfg.w_final, cfg.w_traj,
            block_pose_head=block_pose_head, w_block=cfg.w_block,
        ).numpy()

        elite_idx = np.argsort(costs)[:n_elite]
        mean = candidates[elite_idx].mean(axis=0)
        std = np.maximum(candidates[elite_idx].std(axis=0), cfg.min_std)

        top_cost = float(costs[elite_idx[0]])
        history.append(top_cost)
        if top_cost < best_cost:
            best_cost, best_actions = top_cost, candidates[elite_idx[0]].copy()

    return {"actions": best_actions, "mean_actions": mean.copy(), "cost": best_cost, "history": history}


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    episodes = PushTEpisodes()
    train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    encoder, predictor = load_world_model()
    block_pose_head = load_block_pose_head()
    print(
        f"block_pose_head: {'loaded, rollout_costs will use it (w_block=' + str(W_BLOCK_DEFAULT) + ')' if block_pose_head else 'not found in checkpoint -- block term is a no-op'}"
    )
    stats = episodes.stats

    num_tasks = 10
    horizons = [5, 8, 12]
    results = []
    for task_i in range(num_tasks):
        H = horizons[task_i % len(horizons)]
        ep_idx = int(rng.choice(val_ids))
        length = int(episodes.episode_lengths[ep_idx])
        t0 = int(rng.integers(0, length - H))
        frm, _ = episodes.episode_bounds[ep_idx]
        g0 = frm + t0

        start_image = np.asarray(episodes.frames[g0])
        goal_image = np.asarray(episodes.frames[g0 + H])
        z_start = encode_image(encoder, start_image)
        z_goal = encode_image(encoder, goal_image)
        current_agent_pos = episodes.state[g0]
        expert_actions = episodes.action[g0 : g0 + H]

        cfg = CEMConfig(horizon=H, seed=task_i)
        t_plan = __import__("time").time()
        plan = cem_plan(
            predictor, stats, z_start, z_goal, cfg,
            current_agent_pos=current_agent_pos, block_pose_head=block_pose_head,
        )
        plan_dt = __import__("time").time() - t_plan

        random_actions = np.clip(
            current_agent_pos[None] + rng.normal(0, cfg.init_std, size=(H, 2)).cumsum(axis=0),
            ACTION_LOW,
            ACTION_HIGH,
        ).astype(np.float32)

        def final_dist(actions_raw: np.ndarray) -> float:
            # Deliberately block_pose_head=None here (raw full-latent distance only),
            # so this scoring function -- and the gates below that use it -- stay
            # apples-to-apples with the pre-block-cost numbers already validated in
            # reports.md, regardless of whether cem_plan's search above used the new
            # block-weighted cost to find the plan.
            actions_norm = torch.from_numpy(normalize_action(actions_raw, stats).astype(np.float32)).unsqueeze(0)
            costs = rollout_costs(predictor, z_start, actions_norm, z_goal, w_final=1.0, w_traj=0.0)
            return float(costs.item())

        cem_dist = final_dist(plan["actions"])
        random_dist = final_dist(random_actions)
        # NOT a ground-truth comparison: goal_image is literally frames[g0+H], so the
        # real expert_actions reach the true goal with zero error by construction.
        # expert_dist_under_model instead measures how far the *learned Predictor's*
        # own imagined rollout of those real actions drifts from z_goal -- i.e. the
        # model's compounding rollout error, not expert quality. CEM directly
        # minimizes that same imagined-rollout function, so it can legitimately score
        # lower here (by exploiting model blind spots) while being much worse than the
        # expert in real physics. See eval_planner_sim.py for the grounded comparison
        # (oracle vs cem_closed/open in real gym-pusht execution) -- that's the number
        # that actually answers "does CEM beat the expert," not this one.
        expert_dist_under_model = final_dist(expert_actions)
        action_mse = float(np.mean((plan["actions"] - expert_actions) ** 2))

        results.append(
            {
                "H": H,
                "cem_dist": cem_dist,
                "random_dist": random_dist,
                "expert_dist_under_model": expert_dist_under_model,
                "action_mse_vs_expert": action_mse,
                "plan_ms": plan_dt * 1000,
            }
        )
        print(
            f"task {task_i:2d} H={H:2d} plan={plan_dt * 1000:5.1f}ms "
            f"cem_dist={cem_dist:8.3f} random_dist={random_dist:8.3f} "
            f"expert_dist_under_model={expert_dist_under_model:8.3f} "
            f"action_mse_vs_expert={action_mse:8.1f}"
        )

    pairwise_wins = sum(1 for r in results if r["cem_dist"] < r["random_dist"])
    median_cem = float(np.median([r["cem_dist"] for r in results]))
    median_random = float(np.median([r["random_dist"] for r in results]))
    print(f"\nCEM beats random baseline on {pairwise_wins}/{num_tasks} tasks (paired).")
    print(f"median cem_dist={median_cem:.3f} median random_dist={median_random:.3f} ratio={median_cem / median_random:.3f}")
    assert pairwise_wins >= 8, f"expected CEM to beat random on >=8/{num_tasks} tasks, got {pairwise_wins}"
    assert median_cem < 0.5 * median_random, (
        f"expected CEM's median final-latent distance to be <50% of random's, "
        f"got {median_cem:.3f} vs {median_random:.3f}"
    )
    print("cem_planner.py offline smoke test passed.")
