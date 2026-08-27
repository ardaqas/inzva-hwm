"""
Grounded evaluation of flat vs. hierarchical planning for the HWM project
(plan01.md, step 7): "does hierarchy improve long-horizon performance while
keeping planning cheap?"

Same real gym-pusht harness as eval_planner_sim.py (step 3) -- same
simulator, action space, control rate, error metrics -- extended with the
hierarchical method (hierarchical_planner.py / step 5-6) and run at the long
horizons (d=20,30,40) where step 6's offline smoke test and
visualize_hierarchical_planner.py's grounded preview showed hierarchy's
advantage should appear.

Flat CEM baseline note: step 3's CEMConfig defaults (population=256,
iterations=6) were tuned for short horizons (5,8,12). A sanity check run
before this script was written found that at d=30/40 those defaults are
badly underpowered -- more CEM *iterations* in particular closes most of the
gap (population alone barely helps), and performance hasn't plateaued even
at population=1000/iterations=20:

    d=30: default(256,6)=10.44  (512,6)=9.74  (256,12)=4.69  (600,15)=2.97  (1000,20)=2.68
    d=40: default(256,6)=26.09  (512,6)=24.61  (256,12)=11.22  (600,15)=7.30  (1000,20)=4.65
    (median final-latent-distance-to-goal on 10 offline dataset tasks per horizon)

Reusing step 3's short-horizon-tuned defaults here would make the flat
baseline a strawman. This script uses population=600/iterations=15 for the
flat closed-loop planner -- a large, deliberate step up from step 3's
defaults (~3-4x error reduction over default at these horizons) without
paying for the diminishing extra return of population=1000/iterations=20
(mean plan time ~165-215ms vs ~275-365ms). The hierarchical planner keeps
its already-established config (hierarchical_planner.py step 6): high-level
CEM (population=512, iterations=8, horizon shrinking with macro hops
remaining) + low-level CEM (population=256, iterations=6, horizon<=10) --
unchanged, since low-level horizons in the hierarchy are always short
(<=10), the regime step 3 already validated as adequate.

Task distribution (changed 2026-08-20, reports.md entry #16). This script now
defaults to `task_mode="contact"`: the paper's Push-T protocol (HWM section 3.2),
where start and goal are drawn from the SAME trajectory d steps apart and the
segment is rejected unless the block actually moved. Reaching such a goal requires
reproducing that block motion, so the pusher must travel around the T first --
the non-greedy cost surface hierarchy is meant to handle.

The previous default (`task_mode="reach"`, eval_planner_sim.make_goal) replayed an
action snippet from an *unrelated* episode onto a random start state. Since PushT
actions are absolute target positions, that only repositioned the pusher: the block
moved on 3-6 of 15 tasks (median 0px), and the `hold_goal_pos` control below -- a
constant action, no model, no search -- scored 0.00px, beating both flat CEM
(~5.5px) and the hierarchical planner (~15px). Every hierarchical-vs-flat number
measured under that sampler (entries #3/#14) is therefore uninterpretable as a
statement about planning. "reach" is kept only to reproduce them.

Metrics: block_pos_err is primary. agent_err measures where the pusher parked and
is blind to the T entirely (entry #12), which is exactly what let the degenerate
task distribution go unnoticed for so long.

Run directly for a batch of long-horizon pushing tasks:
    python3 evaluate_hierarchical.py
    python3 evaluate_hierarchical.py --horizons 40 60 80 --num-tasks 30
    python3 evaluate_hierarchical.py --task-mode reach     # legacy, degenerate
"""

import time

import numpy as np

from cem_planner import CEMConfig, load_world_model
from eval_planner_sim import (
    build_task,
    load_contact_episodes,
    make_cem_closed_loop_action_fn,
    make_env,
    make_hold_goal_pos_action_fn,
    make_oracle_action_fn,
    make_random_walk_action_fn,
    read_true_state,
    run_trajectory,
    state_error,
)
from hierarchical_planner import HighLevelCEMConfig
from high_level_world_model import load_high_level_predictor, load_macro_stats
from pusht_data import PushTEpisodes, make_episode_split
from cem_planner import encode_image
from visualize_hierarchical_planner import make_hierarchical_closed_loop_action_fn

FLAT_LONG_HORIZON_CFG = dict(population=600, iterations=15)


def timed_trajectory(env, start_state, action_fn, k_goal):
    t0 = time.time()
    traj = run_trajectory(env, start_state, action_fn, k_goal, record=False)
    dt = time.time() - t0
    return traj, dt


def evaluate_task(
    env, low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats,
    episodes, val_ids, rng, k_goal, flat_cfg, high_cfg, low_cfg,
    task_mode="contact", contact_eps=None,
):
    start_state, goal = build_task(env, episodes, val_ids, rng, k_goal, task_mode, contact_eps)
    env.reset(options={"reset_to_state": start_state})
    start_block_pos = read_true_state(env)["block_pos"]
    z_goal = encode_image(low_encoder, goal["image"])
    block_travel = float(np.linalg.norm(goal["true_state"]["block_pos"] - start_block_pos))
    block_contact = block_travel > 5.0

    methods = {
        "oracle": make_oracle_action_fn(goal["actions"]),
        "cem_flat": make_cem_closed_loop_action_fn(low_encoder, low_predictor, stats, z_goal, flat_cfg, k_goal, rng),
        "hierarchical": make_hierarchical_closed_loop_action_fn(
            low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats, z_goal, high_cfg, low_cfg, k_goal, rng
        ),
        "random": make_random_walk_action_fn(rng),
        "hold_goal_pos": make_hold_goal_pos_action_fn(goal["true_state"]),
    }

    result = {}
    for name, action_fn in methods.items():
        traj, dt = timed_trajectory(env, start_state, action_fn, k_goal)
        err = state_error(traj["final_true_state"], goal["true_state"])
        z_final = encode_image(low_encoder, traj["final_image"])
        err["latent_dist"] = float(((z_final - z_goal) ** 2).sum().item())
        err["block_contact"] = block_contact
        err["block_travel"] = block_travel
        err["plan_time_s"] = dt
        result[name] = err
    return result


def main(num_tasks: int = 15, horizons=(20, 30, 40), seed: int = 0, task_mode: str = "contact"):
    env = make_env()
    episodes = PushTEpisodes()
    _train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    low_encoder, low_predictor = load_world_model()
    high_predictor, _latent_dim, _macro_dim = load_high_level_predictor()
    macro_mean, macro_std = load_macro_stats()
    stats = episodes.stats
    contact_eps = load_contact_episodes(stats) if task_mode == "contact" else None
    print(f"task_mode={task_mode}  num_tasks={num_tasks}  horizons={tuple(horizons)}  seed={seed}")

    methods = ["oracle", "cem_flat", "hierarchical", "random", "hold_goal_pos"]
    all_results = {(m, k): [] for m in methods for k in horizons}

    for k_goal in horizons:
        flat_cfg = CEMConfig(horizon=k_goal, **FLAT_LONG_HORIZON_CFG)
        high_cfg = HighLevelCEMConfig(horizon=max(1, round(k_goal / 10)))
        low_cfg = CEMConfig(horizon=min(10, k_goal))

        rng = np.random.default_rng(seed + k_goal)
        for task_i in range(num_tasks):
            t0 = time.time()
            res = evaluate_task(
                env, low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats,
                episodes, val_ids, rng, k_goal, flat_cfg, high_cfg, low_cfg,
                task_mode=task_mode, contact_eps=contact_eps,
            )
            for m in methods:
                all_results[(m, k_goal)].append(res[m])
            print(
                f"d={k_goal:2d} task={task_i:2d} ({time.time() - t0:5.1f}s) "
                f"[goal moves block {res['cem_flat']['block_travel']:5.1f}px] "
                f"block_err: flat={res['cem_flat']['block_pos_err']:6.1f}px "
                f"hier={res['hierarchical']['block_pos_err']:6.1f}px "
                f"hold={res['hold_goal_pos']['block_pos_err']:6.1f}px "
                f"rand={res['random']['block_pos_err']:6.1f}px",
                flush=True,
            )

    # block_err is listed first and is the primary metric: agent_err measures only
    # where the pusher parked and is blind to the T (reports.md entries #12/#16).
    print(
        f"\n{'method':14s} {'d':>3s} {'block_err':>10s} {'angle_err':>10s} "
        f"{'agent_err':>10s} {'latent_d':>10s} {'succ%':>6s} {'plan_ms':>9s}"
    )
    for k_goal in horizons:
        for m in methods:
            rows = all_results[(m, k_goal)]
            block_med = np.median([r["block_pos_err"] for r in rows])
            angle_med = np.median([r["block_angle_err_deg"] for r in rows])
            agent_med = np.median([r["agent_err"] for r in rows])
            latent_med = np.median([r["latent_dist"] for r in rows])
            plan_ms = np.mean([r["plan_time_s"] for r in rows]) * 1000
            succ = 100.0 * np.mean([(r["block_pos_err"] < 30.0 and r["block_angle_err_deg"] < 30.0) for r in rows])
            print(
                f"{m:14s} {k_goal:3d} {block_med:10.2f} {angle_med:10.2f} "
                f"{agent_med:10.2f} {latent_med:10.3f} {succ:5.0f}% {plan_ms:9.1f}"
            )
        travel = [r["block_travel"] for r in all_results[("oracle", k_goal)]]
        contact_rate = 100.0 * np.mean([r["block_contact"] for r in all_results[("oracle", k_goal)]])
        print(
            f"{'':14s} d={k_goal:2d}: goal moves the block a median of {np.median(travel):.1f}px; "
            f"contact on {contact_rate:.0f}% of tasks"
        )

    # DEGENERACY GUARD. Run before the head-to-head, because it decides whether the
    # head-to-head means anything at all: hold_goal_pos uses no model and no search, so
    # if it is competitive the tasks are pusher-repositioning, not pushing, and no
    # planner comparison drawn from them is interpretable (reports.md entry #16).
    print("\n--- degeneracy guard: planners vs. zero-model hold-goal-pos control ---")
    print(
        "    (scored on BLOCK error only: hold_goal_pos parks exactly at the goal pusher "
        "position, so it scores ~0px AGENT error by construction on every task, in every\n"
        "     mode. That is not a pass -- it is the reason agent_err cannot be the primary "
        "metric here.)"
    )
    task_dist_ok = True
    for k_goal in horizons:
        hold = np.array([r["block_pos_err"] for r in all_results[("hold_goal_pos", k_goal)]])
        flat = np.array([r["block_pos_err"] for r in all_results[("cem_flat", k_goal)]])
        hier = np.array([r["block_pos_err"] for r in all_results[("hierarchical", k_goal)]])
        best_planner_med = min(float(np.median(flat)), float(np.median(hier)))
        degenerate = float(np.median(hold)) <= best_planner_med
        # A success gate that a goal-blind random walk passes is not measuring success.
        rand_succ = 100.0 * np.mean(
            [(r["block_pos_err"] < 30.0 and r["block_angle_err_deg"] < 30.0)
             for r in all_results[("random", k_goal)]]
        )
        saturated = rand_succ >= 50.0
        task_dist_ok = task_dist_ok and not degenerate and not saturated
        print(
            f"d={k_goal:2d}: block_err med hold={np.median(hold):7.2f}px "
            f"flat={np.median(flat):7.2f}px hier={np.median(hier):7.2f}px | random succ%={rand_succ:3.0f}%"
            + ("   <-- DEGENERATE: control matches both planners" if degenerate else "")
            + ("   <-- SATURATED: random walk passes the succ% gate" if saturated else "")
            + ("   ok" if not (degenerate or saturated) else "")
        )

    print("\n--- flat vs hierarchical head-to-head (paired per task) ---")
    overall_pass = True
    for k_goal in horizons:
        flat_block = np.array([r["block_pos_err"] for r in all_results[("cem_flat", k_goal)]])
        hier_block = np.array([r["block_pos_err"] for r in all_results[("hierarchical", k_goal)]])
        rand_block = np.array([r["block_pos_err"] for r in all_results[("random", k_goal)]])
        flat_agent = np.array([r["agent_err"] for r in all_results[("cem_flat", k_goal)]])
        hier_agent = np.array([r["agent_err"] for r in all_results[("hierarchical", k_goal)]])
        flat_ms = np.mean([r["plan_time_s"] for r in all_results[("cem_flat", k_goal)]]) * 1000
        hier_ms = np.mean([r["plan_time_s"] for r in all_results[("hierarchical", k_goal)]]) * 1000

        hier_win_frac = float(np.mean(hier_block < flat_block))
        hier_med, flat_med, rand_med = np.median(hier_block), np.median(flat_block), np.median(rand_block)
        both_beat_random = hier_med < rand_med and flat_med < rand_med
        print(
            f"d={k_goal:2d}: hierarchical wins {int(round(hier_win_frac * num_tasks))}/{num_tasks} tasks on BLOCK error "
            f"(median block_err hier={hier_med:.1f}px flat={flat_med:.1f}px random={rand_med:.1f}px) "
            f"| median agent_err hier={np.median(hier_agent):.1f}px flat={np.median(flat_agent):.1f}px "
            f"| mean plan time hier={hier_ms:.0f}ms flat={flat_ms:.0f}ms "
            f"({'both beat random' if both_beat_random else 'NOTE: one method did not beat random'})"
        )
        overall_pass = overall_pass and both_beat_random

    print("\nSTEP 7 EVALUATION: sanity gate (both planners beat random on block error at every horizon) -> " + ("PASS" if overall_pass else "FAIL"))
    if not task_dist_ok:
        print(
            "WARNING: the degeneracy guard fired -- a zero-model control matched the planners, "
            "and/or a goal-blind random walk passes the success gate. Nothing above is a "
            "statement about planning quality. Check task_mode (see reports.md entry #16)."
        )
    print("(This is a sanity floor, not a hierarchy-wins gate -- see reports.md step 7 for the honest read on the hierarchical-vs-flat margin.)")
    env.close()
    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task-mode", choices=("contact", "reach"), default="contact",
        help="'contact' (default) = paper protocol, same-trajectory start/goal with required "
             "block movement; 'reach' = legacy sampler, degenerate, kept only to reproduce "
             "reports.md entries #3/#14",
    )
    parser.add_argument("--num-tasks", type=int, default=15)
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 30, 40])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(num_tasks=args.num_tasks, horizons=tuple(args.horizons), seed=args.seed, task_mode=args.task_mode)
