"""
Hierarchical planner for the HWM project (plan01.md, step 6).

Top-down hierarchical MPC (paper Fig. 2): a high-level CEM searches
macro-action sequences with the step-5 HighLevelPredictor to reach the final
goal latent; the first predicted waypoint from the best macro plan becomes
the subgoal for a low-level CEM (step 3's cem_planner.py, unchanged) that
searches primitive actions to reach it. Both predictors share the same
64-dim latent space (step 2's frozen Encoder), so a high-level-predicted
subgoal latent can be handed directly to the low-level planner as its goal.

Run directly for a fast, offline (no-simulator) smoke test:
    python3 hierarchical_planner.py
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cem_planner import ACTION_HIGH, ACTION_LOW, CEMConfig, cem_plan, encode_image, load_world_model
from cem_planner import rollout_costs as low_level_rollout_costs
from high_level_world_model import load_high_level_predictor, load_macro_stats
from pusht_data import PushTEpisodes, make_episode_split, normalize_action


@dataclass
class HighLevelCEMConfig:
    horizon: int = 3  # number of macro-action hops
    population: int = 512
    elite_frac: float = 0.1
    iterations: int = 8
    min_std: float = 0.05  # macro codes live in tanh (-1,1); std floor prevents premature collapse
    w_final: float = 1.0
    w_traj: float = 0.2
    seed: int | None = None


@torch.no_grad()
def high_level_rollout(predictor, z0: torch.Tensor, macros: torch.Tensor) -> torch.Tensor:
    """z0: (D,), macros: (pop,H,macro_dim) -> latents (pop,H,D), one per macro hop."""
    pop = macros.shape[0]
    z = z0.unsqueeze(0).expand(pop, -1).clone()
    zs = []
    for t in range(macros.shape[1]):
        z = predictor(z, macros[:, t])
        zs.append(z)
    return torch.stack(zs, dim=1)


@torch.no_grad()
def high_level_cem_plan(
    predictor,
    macro_mean: np.ndarray,
    macro_std: np.ndarray,
    z_start: torch.Tensor,
    z_goal: torch.Tensor,
    cfg: HighLevelCEMConfig,
) -> dict:
    """Search for an H-hop macro-action sequence via CEM. Returns dict with
    macros (H,macro_dim), latents (H,D) (the imagined waypoint at each hop,
    i.e. z̃_1..z̃_H), cost (float), history (list[float]).
    """
    rng = np.random.default_rng(cfg.seed)
    H = cfg.horizon
    macro_dim = macro_mean.shape[0]
    mean = np.tile(macro_mean, (H, 1))
    std = np.tile(np.maximum(macro_std, cfg.min_std), (H, 1))
    n_elite = max(2, round(cfg.population * cfg.elite_frac))
    best_macros, best_cost, best_latents, history = None, float("inf"), None, []

    for _ in range(cfg.iterations):
        noise = rng.standard_normal((cfg.population, H, macro_dim)).astype(np.float32)
        candidates = np.clip(mean[None] + noise * std[None], -1.0, 1.0)
        latents = high_level_rollout(predictor, z_start, torch.from_numpy(candidates))  # (pop,H,D)
        dists = ((latents - z_goal) ** 2).sum(dim=-1)  # (pop,H)
        costs = (cfg.w_final * dists[:, -1] + cfg.w_traj * dists.mean(dim=1)).numpy()

        elite_idx = np.argsort(costs)[:n_elite]
        mean = candidates[elite_idx].mean(axis=0)
        std = np.maximum(candidates[elite_idx].std(axis=0), cfg.min_std)

        top_i = elite_idx[0]
        top_cost = float(costs[top_i])
        history.append(top_cost)
        if top_cost < best_cost:
            best_cost, best_macros, best_latents = top_cost, candidates[top_i].copy(), latents[top_i].clone()

    return {"macros": best_macros, "latents": best_latents, "cost": best_cost, "history": history}


@torch.no_grad()
def hierarchical_plan(
    low_encoder,
    low_predictor,
    high_predictor,
    macro_mean: np.ndarray,
    macro_std: np.ndarray,
    stats: dict,
    start_image: np.ndarray,
    goal_image: np.ndarray,
    high_cfg: HighLevelCEMConfig,
    low_cfg: CEMConfig,
    current_agent_pos: np.ndarray | None = None,
) -> dict:
    """Full hierarchical plan for one MPC step (paper Fig. 2): high-level
    macro plan to the goal, first predicted waypoint becomes the low-level
    subgoal, low-level plans primitive actions toward that subgoal.
    """
    z_start = encode_image(low_encoder, start_image)
    z_goal = encode_image(low_encoder, goal_image)

    high_plan = high_level_cem_plan(high_predictor, macro_mean, macro_std, z_start, z_goal, high_cfg)
    z_subgoal = high_plan["latents"][0]  # first predicted waypoint = low-level subgoal

    low_plan = cem_plan(low_predictor, stats, z_start, z_subgoal, low_cfg, current_agent_pos=current_agent_pos)

    return {
        "z_start": z_start,
        "z_goal": z_goal,
        "z_subgoal": z_subgoal,
        "high_level": high_plan,
        "low_level": low_plan,
    }


def _final_dist_low(low_predictor, stats: dict, z_start: torch.Tensor, actions_raw: np.ndarray, z_target: torch.Tensor) -> float:
    """Squared-L2 distance of the low-level model's own imagined final latent
    (after executing actions_raw) to z_target. Same formula cem_plan/CEM cost
    use internally; mirrors cem_planner.py's __main__ smoke-test helper.
    """
    actions_norm = torch.from_numpy(normalize_action(actions_raw, stats).astype(np.float32)).unsqueeze(0)
    costs = low_level_rollout_costs(low_predictor, z_start, actions_norm, z_target, w_final=1.0, w_traj=0.0)
    return float(costs.item())


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    episodes = PushTEpisodes()
    train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    low_encoder, low_predictor = load_world_model()
    high_predictor, latent_dim, macro_dim = load_high_level_predictor()
    macro_mean, macro_std = load_macro_stats()
    stats = episodes.stats
    print(f"latent_dim={latent_dim} macro_dim={macro_dim} macro_mean={macro_mean.tolist()} macro_std={macro_std.tolist()}")

    num_tasks = 9
    horizons = [20, 30, 40]  # primitive steps to goal; multiple macro hops each (avg hop ~10 steps)
    results = []
    for task_i in range(num_tasks):
        d = horizons[task_i % len(horizons)]
        ep_idx = int(rng.choice(val_ids))
        length = int(episodes.episode_lengths[ep_idx])
        d = min(d, length - 2)
        t0 = int(rng.integers(0, length - d))
        frm, _ = episodes.episode_bounds[ep_idx]
        g0 = frm + t0
        H = max(1, round(d / 10))

        start_image = np.asarray(episodes.frames[g0])
        goal_image = np.asarray(episodes.frames[g0 + d])
        current_agent_pos = episodes.state[g0]
        z_start = encode_image(low_encoder, start_image)
        z_goal = encode_image(low_encoder, goal_image)

        # --- Test A: high-level CEM vs a random (but realistically-scaled) macro baseline ---
        high_cfg = HighLevelCEMConfig(horizon=H, seed=task_i)
        high_plan = high_level_cem_plan(high_predictor, macro_mean, macro_std, z_start, z_goal, high_cfg)
        cem_high_dist = float(((high_plan["latents"][-1] - z_goal) ** 2).sum())

        rng_rand = np.random.default_rng(task_i + 10_000)
        random_macros = np.clip(
            macro_mean[None] + rng_rand.standard_normal((H, macro_dim)).astype(np.float32) * macro_std[None],
            -1.0,
            1.0,
        )
        random_latents = high_level_rollout(high_predictor, z_start, torch.from_numpy(random_macros).unsqueeze(0)).squeeze(0)
        random_high_dist = float(((random_latents[-1] - z_goal) ** 2).sum())

        # --- Test B: low-level CEM toward the high-level-provided subgoal (not the final goal) ---
        z_subgoal = high_plan["latents"][0]
        low_cfg = CEMConfig(horizon=10, seed=task_i)
        low_plan = cem_plan(low_predictor, stats, z_start, z_subgoal, low_cfg, current_agent_pos=current_agent_pos)
        cem_sub_dist = _final_dist_low(low_predictor, stats, z_start, low_plan["actions"], z_subgoal)

        random_actions = np.clip(
            current_agent_pos[None] + rng.normal(0, low_cfg.init_std, size=(low_cfg.horizon, 2)).cumsum(axis=0),
            ACTION_LOW,
            ACTION_HIGH,
        ).astype(np.float32)
        random_sub_dist = _final_dist_low(low_predictor, stats, z_start, random_actions, z_subgoal)

        # --- Preview only (not gated): full hierarchy's imagined final-goal distance vs a flat
        # CEM plan searching primitive actions directly over the full horizon d. Both scored in the
        # same shared 64-dim latent space, so the numbers are comparable even though the two plans
        # come from different predictors. Real grounded flat-vs-hierarchy comparison is step 7's job
        # (mirrors eval_planner_sim.py); this is just a cheap sanity preview.
        flat_cfg = CEMConfig(horizon=d, seed=task_i, population=256, iterations=6)
        flat_plan = cem_plan(low_predictor, stats, z_start, z_goal, flat_cfg, current_agent_pos=current_agent_pos)
        flat_final_dist = _final_dist_low(low_predictor, stats, z_start, flat_plan["actions"], z_goal)

        results.append(
            {
                "d": d,
                "H": H,
                "cem_high_dist": cem_high_dist,
                "random_high_dist": random_high_dist,
                "cem_sub_dist": cem_sub_dist,
                "random_sub_dist": random_sub_dist,
                "hierarchy_final_dist": cem_high_dist,
                "flat_final_dist": flat_final_dist,
            }
        )
        print(
            f"task {task_i} d={d:2d} H={H} | "
            f"high: cem={cem_high_dist:7.3f} random={random_high_dist:7.3f} | "
            f"low->subgoal: cem={cem_sub_dist:7.3f} random={random_sub_dist:7.3f} | "
            f"preview hierarchy_vs_flat: {cem_high_dist:7.3f} vs {flat_final_dist:7.3f}"
        )

    # Test A gate: high-level CEM should beat the random macro baseline.
    a_wins = sum(1 for r in results if r["cem_high_dist"] < r["random_high_dist"])
    a_med_cem = float(np.median([r["cem_high_dist"] for r in results]))
    a_med_rand = float(np.median([r["random_high_dist"] for r in results]))
    print(f"\n[Test A] high-level CEM beats random on {a_wins}/{num_tasks} tasks; median {a_med_cem:.3f} vs {a_med_rand:.3f}")
    assert a_wins >= round(0.6 * num_tasks), f"expected high-level CEM to beat random on >=60% of tasks, got {a_wins}/{num_tasks}"
    assert a_med_cem < 0.5 * a_med_rand, f"expected median high-level CEM dist < 50% of random's, got {a_med_cem:.3f} vs {a_med_rand:.3f}"

    # Test B gate: low-level CEM should beat random when targeting the high-level subgoal.
    b_wins = sum(1 for r in results if r["cem_sub_dist"] < r["random_sub_dist"])
    b_med_cem = float(np.median([r["cem_sub_dist"] for r in results]))
    b_med_rand = float(np.median([r["random_sub_dist"] for r in results]))
    print(f"[Test B] low-level CEM (toward subgoal) beats random on {b_wins}/{num_tasks} tasks; median {b_med_cem:.3f} vs {b_med_rand:.3f}")
    assert b_wins >= round(0.6 * num_tasks), f"expected low-level CEM to beat random on >=60% of tasks, got {b_wins}/{num_tasks}"
    assert b_med_cem < 0.5 * b_med_rand, f"expected median low-level CEM dist < 50% of random's, got {b_med_cem:.3f} vs {b_med_rand:.3f}"

    h_med = float(np.median([r["hierarchy_final_dist"] for r in results]))
    f_med = float(np.median([r["flat_final_dist"] for r in results]))
    print(f"[Preview, not gated] median hierarchy final dist={h_med:.3f} vs flat final dist={f_med:.3f} (full grounded comparison deferred to step 7)")

    print("hierarchical_planner.py smoke test passed.")
