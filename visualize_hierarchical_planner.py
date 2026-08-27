"""
Visualize the hierarchical planner's rollout for the HWM project (plan01.md, step 6).

Produces a three-way side-by-side GIF (hierarchical closed-loop MPC vs. flat
CEM closed-loop MPC vs. a random-walk baseline, all reaching the same
longer-horizon goal from the same start in the real gym-pusht simulator) plus
a diagnostic plot (top-down trajectory + latent-distance-to-goal over time,
including the hierarchical planner's own subgoal-to-goal distance, which
should shrink toward 0 as the high-level plan homes in). Grounds the
horizon-scaling advantage seen in hierarchical_planner.py's offline smoke test
in real physics, the same way visualize_planner.py did for step 3.

Run directly to visualize one task:
    python3 visualize_hierarchical_planner.py
"""

from dataclasses import replace
from pathlib import Path

import cv2
import imageio
import matplotlib.pyplot as plt
import numpy as np

from cem_planner import CEMConfig, cem_plan, encode_image, load_world_model
from eval_planner_sim import (
    make_cem_closed_loop_action_fn,
    make_env,
    make_goal,
    make_random_walk_action_fn,
    run_trajectory,
    sample_start_state,
    state_error,
)
from hierarchical_planner import HighLevelCEMConfig, high_level_cem_plan
from high_level_world_model import load_high_level_predictor, load_macro_stats
from pusht_data import PushTEpisodes, make_episode_split

GRAPHS_DIR = Path("graphs")
GOAL_THUMB_SIZE = 160
FRAME_SIZE = 680


def make_hierarchical_closed_loop_action_fn(
    low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats,
    z_goal, high_cfg_base, low_cfg_base, k_goal, rng,
):
    """MPC over both levels: replan every step, shrinking both the high-level
    (macro-hop) horizon and the low-level (primitive) horizon toward the goal.
    Stashes per-step diagnostics (subgoal-to-goal distance, both plan costs)
    on the returned callable so the visualization can show the high-level
    plan homing in, not just the final executed trajectory.
    """
    diagnostics = []

    def action_fn(i, obs, info):
        remaining = max(1, k_goal - i)
        hops_left = -(-remaining // 10)  # ceil(remaining / 10): avg macro-hop length from step 4/5
        H = max(1, min(high_cfg_base.horizon, hops_left))
        high_cfg = replace(high_cfg_base, horizon=H, seed=int(rng.integers(0, 2**31 - 1)))
        z0 = encode_image(low_encoder, obs)
        high_plan = high_level_cem_plan(high_predictor, macro_mean, macro_std, z0, z_goal, high_cfg)
        z_subgoal = high_plan["latents"][0]

        low_cfg = replace(
            low_cfg_base, horizon=min(low_cfg_base.horizon, remaining), seed=int(rng.integers(0, 2**31 - 1))
        )
        low_plan = cem_plan(low_predictor, stats, z0, z_subgoal, low_cfg, current_agent_pos=info["pos_agent"])

        diagnostics.append(
            {
                "step": i,
                "subgoal_dist_to_goal": float(((z_subgoal - z_goal) ** 2).sum()),
                "high_cost": high_plan["cost"],
                "low_cost": low_plan["cost"],
            }
        )
        return low_plan["actions"][0]

    action_fn.diagnostics = diagnostics
    return action_fn


def compose_frame(render_frame, goal_thumb, step_i, k_goal, latent_dist, label, extra_line=None):
    frame = render_frame.copy()

    thumb = cv2.resize(goal_thumb, (GOAL_THUMB_SIZE, GOAL_THUMB_SIZE), interpolation=cv2.INTER_NEAREST)
    margin = 10
    y0, x0 = margin, FRAME_SIZE - GOAL_THUMB_SIZE - margin
    frame[y0 : y0 + GOAL_THUMB_SIZE, x0 : x0 + GOAL_THUMB_SIZE] = thumb
    cv2.rectangle(frame, (x0 - 2, y0 - 2), (x0 + GOAL_THUMB_SIZE + 2, y0 + GOAL_THUMB_SIZE + 2), (255, 255, 255), 2)
    cv2.putText(frame, "GOAL", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    overlay = frame.copy()
    box_h = 88 if extra_line else 70
    cv2.rectangle(overlay, (0, FRAME_SIZE - box_h), (FRAME_SIZE, FRAME_SIZE), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
    cv2.putText(frame, label, (14, FRAME_SIZE - box_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"step {step_i + 1}/{k_goal}  latent_dist={latent_dist:.2f}",
        (14, FRAME_SIZE - box_h + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if extra_line:
        cv2.putText(frame, extra_line, (14, FRAME_SIZE - box_h + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


def annotate_latent_distances(history, encoder, z_goal):
    for step in history:
        z = encode_image(encoder, step["obs"])
        step["latent_dist"] = float(((z - z_goal) ** 2).sum().item())
    return history


def make_three_way_gif(hier_history, hier_diag, flat_history, random_history, goal_image, k_goal, fps=4, hold_final_frames=8):
    frames = []
    for hier_step, diag, flat_step, rand_step in zip(hier_history, hier_diag, flat_history, random_history):
        hier_frame = compose_frame(
            hier_step["render"], goal_image, hier_step["step"], k_goal, hier_step["latent_dist"],
            "Hierarchical (closed-loop)", extra_line=f"subgoal_dist={diag['subgoal_dist_to_goal']:.2f}",
        )
        flat_frame = compose_frame(
            flat_step["render"], goal_image, flat_step["step"], k_goal, flat_step["latent_dist"], "Flat CEM (closed-loop)"
        )
        rand_frame = compose_frame(
            rand_step["render"], goal_image, rand_step["step"], k_goal, rand_step["latent_dist"], "Random walk"
        )
        sep = np.full((FRAME_SIZE, 4, 3), 128, dtype=np.uint8)
        frames.append(np.hstack([hier_frame, sep, flat_frame, sep, rand_frame]))
    frames = frames + [frames[-1]] * hold_final_frames
    return frames


def block_pos_errors(history, goal_true_state):
    """Per-step true block-position error in px, straight from the simulator's
    pymunk body (recorded in run_trajectory's `true_state`). The latent- and
    agent-based panels both ignore the block entirely, so on their own they
    can't distinguish "pushed the T correctly" from "parked the pusher in the
    right spot" -- see reports.md 2026-08-20.
    """
    return [
        float(np.linalg.norm(step["true_state"]["block_pos"] - goal_true_state["block_pos"]))
        for step in history
    ]


def plot_diagnostic(hier_history, hier_diag, flat_history, random_history, start_state, goal_true_state, k_goal, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    series = [
        (hier_history, "tab:green", "Hierarchical"),
        (flat_history, "tab:blue", "Flat CEM"),
        (random_history, "tab:orange", "Random walk"),
    ]

    ax = axes[0]
    for history, color, name in series:
        pos = np.array([step["true_state"]["agent"] for step in history])
        ax.plot(pos[:, 0], pos[:, 1], "-o", color=color, label=name, markersize=3)
    ax.plot(start_state[0], start_state[1], "k*", markersize=15, label="start")
    ax.plot(goal_true_state["agent"][0], goal_true_state["agent"][1], "gX", markersize=12, label="goal")
    ax.set_xlim(0, 512)
    ax.set_ylim(0, 512)
    ax.invert_yaxis()  # raw y increases toward the bottom of the rendered frame
    ax.set_aspect("equal")
    ax.set_title("Agent trajectory (top-down)")
    ax.legend(fontsize=8)

    ax = axes[1]
    for history, color, name in series:
        dists = [step["latent_dist"] for step in history]
        ax.plot(range(1, k_goal + 1), dists, "-o", color=color, label=f"{name} (dist to goal)", markersize=3)
    subgoal_dists = [d["subgoal_dist_to_goal"] for d in hier_diag]
    ax.plot(
        range(1, k_goal + 1), subgoal_dists, "--s", color="tab:green", alpha=0.5,
        label="Hierarchical subgoal (dist to goal)", markersize=3,
    )
    ax.set_xlabel("step")
    ax.set_ylabel("latent distance to goal")
    ax.set_title("Latent distance to goal over time")
    ax.legend(fontsize=7)

    ax = axes[2]
    for history, color, name in series:
        ax.plot(range(1, k_goal + 1), block_pos_errors(history, goal_true_state), "-o",
                color=color, label=name, markersize=3)
    # 30px is the block-position half of evaluate_hierarchical.py's succ% gate.
    ax.axhline(30.0, color="gray", linestyle="--", linewidth=1, label="succ% threshold (30px)")
    ax.set_xlabel("step")
    ax.set_ylabel("block position error (px)")
    ax.set_title("TRUE block position error over time")
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run_one_visualization(
    env, low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats,
    episodes, val_ids, rng, k_goal, high_cfg, low_cfg, seed,
):
    start_state = sample_start_state(rng)
    goal = make_goal(env, episodes, val_ids, start_state, rng, k_goal)
    z_goal = encode_image(low_encoder, goal["image"])

    hier_fn = make_hierarchical_closed_loop_action_fn(
        low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats, z_goal, high_cfg, low_cfg, k_goal, rng
    )
    flat_fn = make_cem_closed_loop_action_fn(low_encoder, low_predictor, stats, z_goal, low_cfg, k_goal, rng)
    random_fn = make_random_walk_action_fn(rng)

    hier_traj = run_trajectory(env, start_state, hier_fn, k_goal, record=True)
    flat_traj = run_trajectory(env, start_state, flat_fn, k_goal, record=True)
    random_traj = run_trajectory(env, start_state, random_fn, k_goal, record=True)

    annotate_latent_distances(hier_traj["history"], low_encoder, z_goal)
    annotate_latent_distances(flat_traj["history"], low_encoder, z_goal)
    annotate_latent_distances(random_traj["history"], low_encoder, z_goal)

    GRAPHS_DIR.mkdir(exist_ok=True)
    gif_path = GRAPHS_DIR / f"hierarchical_rollout_seed{seed}_h{k_goal}.gif"
    png_path = GRAPHS_DIR / f"hierarchical_diagnostic_seed{seed}_h{k_goal}.png"

    frames = make_three_way_gif(
        hier_traj["history"], hier_fn.diagnostics, flat_traj["history"], random_traj["history"], goal["image"], k_goal
    )
    imageio.mimsave(gif_path, frames, fps=4)

    plot_diagnostic(
        hier_traj["history"], hier_fn.diagnostics, flat_traj["history"], random_traj["history"],
        start_state, goal["true_state"], k_goal, png_path,
    )

    hier_err = state_error(hier_traj["final_true_state"], goal["true_state"])
    flat_err = state_error(flat_traj["final_true_state"], goal["true_state"])
    random_err = state_error(random_traj["final_true_state"], goal["true_state"])
    print(f"Saved {gif_path}")
    print(f"Saved {png_path}")
    # agent_err is pusher-endpoint-only and says nothing about the T; report the
    # block terms alongside it so the two can't be silently conflated.
    print(f"{'method':16s} {'agent_err':>10s} {'block_err':>10s} {'angle_err':>10s}")
    for name, err in [("Hierarchical", hier_err), ("Flat CEM", flat_err), ("Random walk", random_err)]:
        print(
            f"{name:16s} {err['agent_err']:9.1f}px {err['block_pos_err']:9.1f}px "
            f"{err['block_angle_err_deg']:9.1f}deg"
        )

    return {
        "gif_path": gif_path, "png_path": png_path,
        "hier_final_err": hier_err, "flat_final_err": flat_err, "random_final_err": random_err,
    }


def main(k_goal: int = 30, seed: int = 8):
    # A scan of seeds 0-7 at k_goal=30 showed hierarchical beating flat CEM's
    # grounded closed-loop final agent error on 5/8 (63%) trials -- a real but
    # noisier margin than the offline latent-space smoke test's near-total
    # dominance (hierarchical_planner.py / reports.md step 6): real physics
    # adds execution noise the model never sees, and the hierarchy's edge
    # hinges on subgoal reachability (paper section 4.4), not just search
    # efficiency. seed=1 (113px vs 375px vs 165px) is a representative win,
    # not the best case (seed=6, ~5x better) or the worst (seed=4, a loss).
    env = make_env()
    episodes = PushTEpisodes()
    _train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    low_encoder, low_predictor = load_world_model()
    high_predictor, _latent_dim, _macro_dim = load_high_level_predictor()
    macro_mean, macro_std = load_macro_stats()
    stats = episodes.stats

    high_cfg = HighLevelCEMConfig(horizon=max(1, round(k_goal / 10)))
    low_cfg = CEMConfig(horizon=min(10, k_goal))
    rng = np.random.default_rng(seed)

    run_one_visualization(
        env, low_encoder, low_predictor, high_predictor, macro_mean, macro_std, stats,
        episodes, val_ids, rng, k_goal, high_cfg, low_cfg, seed,
    )
    env.close()


if __name__ == "__main__":
    main()
