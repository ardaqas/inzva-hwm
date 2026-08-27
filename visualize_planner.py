"""
Visualize the flat CEM planner's rollout for the HWM project (plan01.md, step 3).

Produces a side-by-side GIF (CEM closed-loop MPC vs. a random-walk baseline,
reaching the same goal from the same start) plus a static diagnostic plot
(top-down trajectory path + latent-distance-to-goal over time), so the effect
demonstrated numerically in eval_planner_sim.py / reports.md can actually be seen.

The rendered episode is exactly `k_goal` steps long by construction -- that's
how many steps of the real expert snippet define the goal (see make_goal() in
eval_planner_sim.py), not a rendering limit. CEM's closed loop keeps
replanning correctly even past that (its horizon just floors at 1 once
`i >= k_goal`, see cem_planner.py's rollout_costs), so if you want to *watch*
what it does once it's near the goal (rather than trust that it converged),
pass --extra-steps to keep the GIF/plot running past k_goal on the same fixed
goal instead of cutting off at convergence.

Run directly to visualize one task:
    python3 visualize_planner.py [--k-goal 8] [--seed 47] [--extra-steps 0]
"""

import argparse
from pathlib import Path

import cv2
import imageio
import matplotlib.pyplot as plt
import numpy as np

from cem_planner import CEMConfig, encode_image, load_block_pose_head, load_world_model
from eval_planner_sim import (
    make_cem_closed_loop_action_fn,
    make_env,
    make_goal,
    make_random_walk_action_fn,
    run_trajectory,
    sample_start_state,
    state_error,
)
from pusht_data import PushTEpisodes, make_episode_split

GRAPHS_DIR = Path("graphs")
GOAL_THUMB_SIZE = 192
FRAME_SIZE = 680


def compose_frame(render_frame, goal_thumb, step_i, total_steps, k_goal, latent_dist, label):
    frame = render_frame.copy()

    thumb = cv2.resize(goal_thumb, (GOAL_THUMB_SIZE, GOAL_THUMB_SIZE), interpolation=cv2.INTER_NEAREST)
    margin = 12
    y0, x0 = margin, FRAME_SIZE - GOAL_THUMB_SIZE - margin
    frame[y0 : y0 + GOAL_THUMB_SIZE, x0 : x0 + GOAL_THUMB_SIZE] = thumb
    cv2.rectangle(
        frame, (x0 - 2, y0 - 2), (x0 + GOAL_THUMB_SIZE + 2, y0 + GOAL_THUMB_SIZE + 2), (255, 255, 255), 2
    )
    cv2.putText(frame, "GOAL", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, FRAME_SIZE - 70), (FRAME_SIZE, FRAME_SIZE), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
    cv2.putText(frame, label, (16, FRAME_SIZE - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    # step_i can exceed k_goal when --extra-steps keeps rendering past the
    # goal-snippet horizon (the goal itself, and CEM's replan schedule, are
    # still defined by k_goal -- only the render/execution length is longer).
    step_label = f"step {step_i + 1}/{total_steps}"
    if step_i >= k_goal:
        step_label += f" (+{step_i + 1 - k_goal} past goal horizon k_goal={k_goal})"
    cv2.putText(
        frame,
        f"{step_label}  latent_dist={latent_dist:.2f}",
        (16, FRAME_SIZE - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def annotate_latent_distances(history, encoder, z_goal):
    for step in history:
        z = encode_image(encoder, step["obs"])
        step["latent_dist"] = float(((z - z_goal) ** 2).sum().item())
    return history


def make_side_by_side_gif(cem_history, random_history, goal_image, k_goal, fps=4, hold_final_frames=6):
    total_steps = len(cem_history)
    frames = []
    for cem_step, rand_step in zip(cem_history, random_history):
        cem_frame = compose_frame(
            cem_step["render"], goal_image, cem_step["step"], total_steps, k_goal,
            cem_step["latent_dist"], "CEM (closed-loop)",
        )
        rand_frame = compose_frame(
            rand_step["render"], goal_image, rand_step["step"], total_steps, k_goal,
            rand_step["latent_dist"], "Random walk",
        )
        sep = np.full((FRAME_SIZE, 4, 3), 128, dtype=np.uint8)
        frames.append(np.hstack([cem_frame, sep, rand_frame]))
    frames = frames + [frames[-1]] * hold_final_frames
    return frames


def plot_diagnostic(cem_history, random_history, start_state, goal_true_state, k_goal, out_path):
    total_steps = len(cem_history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    for history, color, name in [(cem_history, "tab:blue", "CEM (closed-loop)"), (random_history, "tab:orange", "Random walk")]:
        pos = np.array([step["true_state"]["agent"] for step in history])
        ax.plot(pos[:, 0], pos[:, 1], "-o", color=color, label=name, markersize=4)
    ax.plot(start_state[0], start_state[1], "k*", markersize=15, label="start")
    ax.plot(goal_true_state["agent"][0], goal_true_state["agent"][1], "gX", markersize=12, label="goal")
    ax.set_xlim(0, 512)
    ax.set_ylim(0, 512)
    ax.invert_yaxis()  # raw y increases toward the bottom of the rendered frame
    ax.set_aspect("equal")
    ax.set_title("Agent trajectory (top-down)")
    ax.legend(fontsize=8)

    ax = axes[1]
    for history, color, name in [(cem_history, "tab:blue", "CEM (closed-loop)"), (random_history, "tab:orange", "Random walk")]:
        dists = [step["latent_dist"] for step in history]
        ax.plot(range(1, total_steps + 1), dists, "-o", color=color, label=name, markersize=4)
    if total_steps > k_goal:
        ax.axvline(k_goal, color="gray", linestyle="--", linewidth=1, label=f"k_goal={k_goal}")
    ax.set_xlabel("step")
    ax.set_ylabel("latent distance to goal")
    ax.set_title("Latent distance to goal over time")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run_one_visualization(
    env, encoder, predictor, stats, episodes, val_ids, rng, k_goal, cfg, seed,
    block_pose_head=None, extra_steps=0,
):
    """k_goal defines the goal itself (the real snippet make_goal() replays)
    and CEM's replan-horizon schedule -- unchanged regardless of extra_steps.
    extra_steps only extends how many steps get *executed and rendered* past
    that, on the same fixed z_goal, so convergence (or failure to converge)
    is actually visible instead of the GIF/plot just cutting off at k_goal.
    """
    run_steps = k_goal + extra_steps
    start_state = sample_start_state(rng)
    goal = make_goal(env, episodes, val_ids, start_state, rng, k_goal)
    z_goal = encode_image(encoder, goal["image"])

    cem_fn = make_cem_closed_loop_action_fn(
        encoder, predictor, stats, z_goal, cfg, k_goal, rng, block_pose_head=block_pose_head
    )
    random_fn = make_random_walk_action_fn(rng)

    cem_traj = run_trajectory(env, start_state, cem_fn, run_steps, record=True)
    random_traj = run_trajectory(env, start_state, random_fn, run_steps, record=True)

    annotate_latent_distances(cem_traj["history"], encoder, z_goal)
    annotate_latent_distances(random_traj["history"], encoder, z_goal)

    GRAPHS_DIR.mkdir(exist_ok=True)
    suffix = f"_h{k_goal}" + (f"_x{extra_steps}" if extra_steps else "")
    gif_path = GRAPHS_DIR / f"planner_rollout_seed{seed}{suffix}.gif"
    png_path = GRAPHS_DIR / f"planner_diagnostic_seed{seed}{suffix}.png"

    frames = make_side_by_side_gif(cem_traj["history"], random_traj["history"], goal["image"], k_goal)
    imageio.mimsave(gif_path, frames, fps=4)

    plot_diagnostic(cem_traj["history"], random_traj["history"], start_state, goal["true_state"], k_goal, png_path)

    cem_err = state_error(cem_traj["final_true_state"], goal["true_state"])
    random_err = state_error(random_traj["final_true_state"], goal["true_state"])
    print(f"Saved {gif_path}")
    print(f"Saved {png_path}")
    print(f"Rendered {run_steps} steps ({k_goal} to the goal snippet's horizon" + (f" + {extra_steps} extra" if extra_steps else "") + ")")
    print(f"CEM closed-loop final agent error:   {cem_err['agent_err']:.1f}px")
    print(f"Random walk final agent error:       {random_err['agent_err']:.1f}px")

    return {"gif_path": gif_path, "png_path": png_path, "cem_final_err": cem_err, "random_final_err": random_err}


def main(k_goal: int = 8, seed: int = 47, extra_steps: int = 0):
    # seed=2 gives a representative (not cherry-picked best-case) example: CEM's
    # final agent error comes out ~0.25x random's here, close to the median ratio
    # (~0.33-0.48 across horizons, N=40) documented in reports.md's step-3 section.
    # A quick scan of seeds 0-9 showed CEM winning on 8/10 (matching the ~70-90%
    # paired win rate already validated) -- seed=0 itself happens to be one of the
    # minority losses, which would be a misleading default for a demo.
    env = make_env()
    episodes = PushTEpisodes()
    _train_ids, val_ids = make_episode_split(episodes.num_episodes, val_fraction=0.1, seed=0)
    encoder, predictor = load_world_model()
    block_pose_head = load_block_pose_head()
    stats = episodes.stats
    cfg = CEMConfig()
    rng = np.random.default_rng(seed)

    run_one_visualization(
        env, encoder, predictor, stats, episodes, val_ids, rng, k_goal, cfg, seed,
        block_pose_head=block_pose_head, extra_steps=extra_steps,
    )
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-goal", type=int, default=8, help="steps in the goal snippet (also CEM's replan horizon)")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument(
        "--extra-steps", type=int, default=0,
        help="keep executing/rendering this many steps past k_goal on the same fixed goal, "
        "so you can watch what CEM does after it (allegedly) converges instead of the "
        "GIF/plot cutting off right at the goal-snippet horizon",
    )
    args = parser.parse_args()
    main(k_goal=args.k_goal, seed=args.seed, extra_steps=args.extra_steps)
