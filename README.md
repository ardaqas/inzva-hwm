# HWM-0.2 — Hierarchical World Models on Push-T

A from-scratch reimplementation of hierarchical world-model planning (DINO-WM
style) on the [Push-T](https://diffusion-policy.cs.columbia.edu/) task, built to
answer one question:

> **Does adding a hierarchy over a learned world model actually improve
> long-horizon planning, or does a flat planner do just as well?**

Everything is trained from scratch at 96×96 — no pretrained DINOv2 backbone —
so the whole pipeline fits on a single Colab GPU. Planning is CEM-based MPC in a
64-dim latent space, evaluated closed-loop in the real `gym-pusht` simulator.

> [!IMPORTANT]
> **Current status: the headline flat-vs-hierarchical comparison has not been
> measured yet.** The evaluation task distribution was found to be degenerate
> (see [reports.md](reports.md) entry #16, 2026-08-20): goals were being built by
> replaying an action snippet from an _unrelated_ episode, so the block never had
> to move and a two-line non-planner beat both planners at every horizon. That
> sampler is fixed (`--task-mode contact`) and guarded, but **every
> hierarchical-vs-flat number in entries #3/#11/#12/#14 was measured under the
> broken sampler and should be treated as void.** The re-measurement is the next
> run. Please don't cite numbers from this repo until that lands.

---

## Repository layout

The layout is deliberately flat: every script resolves data paths relative to the
current working directory (`Path("pusht_raw")`, `Path("cache")`,
`checkpoints/world_model.pt`), and the notebook writes these files out with
`%%writefile`. **Run everything from the repo root.**

### Pipeline (each step builds on the previous)

| #   | File                                                   | Role                                                                                                                                                                               |
| --- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | [pusht_data.py](pusht_data.py)                         | Turns the raw `lerobot/pusht` download into a cached frame array + two datasets: fixed-length windows (step 2) and variable-length waypoint chunks (steps 4–5)                     |
| 2   | [world_model.py](world_model.py)                       | Low-level world model — CNN encoder + GRU dynamics, trained jointly by multi-step latent rollout with VICReg-style anti-collapse regularisation, plus an auxiliary block-pose head |
| 3   | [cem_planner.py](cem_planner.py)                       | Flat CEM planner over primitive 2D actions in latent space                                                                                                                         |
| 4   | [action_encoder.py](action_encoder.py)                 | Compresses a variable-length primitive-action chunk into a fixed-size _macro-action_ (GRU autoencoder; only the encoder is kept)                                                   |
| 5   | [high_level_world_model.py](high_level_world_model.py) | Residual MLP predictor over waypoint latents conditioned on macro-actions, on top of the frozen step-2 encoder                                                                     |
| 6   | [hierarchical_planner.py](hierarchical_planner.py)     | Top-down hierarchical MPC: high-level CEM over macro-actions produces a subgoal latent, handed to the step-3 low-level CEM                                                         |
| 7   | [evaluate_hierarchical.py](evaluate_hierarchical.py)   | The actual experiment — grounded flat vs. hierarchical head-to-head at d=20/30/40                                                                                                  |

### Support

| File                                                                         | Role                                                                                                                                                                                                       |
| ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [generate_synthetic_pusht_episodes.py](generate_synthetic_pusht_episodes.py) | Contact-biased synthetic episode generator. Exists because the real 185-episode demo set is small, rarely contains contact, and **never exposes block pose** — its `observation.state` is agent (x,y) only |
| [eval_planner_sim.py](eval_planner_sim.py)                                   | Grounded closed-loop harness in real `gym-pusht` physics; owns the task samplers and the baseline controls                                                                                                 |
| [visualize_planner.py](visualize_planner.py)                                 | Flat planner: side-by-side GIF vs. random walk + diagnostic plot                                                                                                                                           |
| [visualize_hierarchical_planner.py](visualize_hierarchical_planner.py)       | Three-way GIF (hierarchical / flat / random) + subgoal-distance diagnostic                                                                                                                                 |
| [HWM_01.ipynb](HWM_01.ipynb)                                                 | Colab driver. Writes every `.py` above via `%%writefile` and runs the full pipeline end to end                                                                                                             |

### Documents

| File                         | Role                                                                                                                                                |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **[reports.md](reports.md)** | **The lab notebook — read this first.** Dated, numbered entries for every experiment, diagnosis, and dead end. This is where the real findings live |
| [plans.md](plans.md)         | The GPU scale-up plan: model capacity, contact-biased data, and the block-pose objective                                                            |
| [graphs/](graphs/)           | Rollout GIFs and diagnostic plots, referenced by name from `reports.md`                                                                             |
| [log_wm.txt](log_wm.txt)     | Raw training log for the Colab GRU-predictor runs, cited in entries #4/#6/#7                                                                        |

---

## Setup

Python 3.10 is what the results were produced on.

```bash
git clone <this-repo-url> && cd hwm-0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> The `pymunk<7` pin in [requirements.txt](requirements.txt) is load-bearing.
> pymunk 7 breaks `gym-pusht` and fails as an opaque `AttributeError: 'Space'
object has no attribute ...` in the middle of a rollout (reports.md entry #13).

### Getting the data and checkpoints

None of the large artifacts are in git — the synthetic dataset alone is 7.7 GB,
and one archive exceeds GitHub's 100 MB per-file limit. They live in Google
Drive instead. **Download and unzip all three into the repo root:**

<!-- ▼▼▼ TODO: paste the real Drive share links here ▼▼▼ -->

| Archive               | Unzips to          | Size                     | Link               |
| --------------------- | ------------------ | ------------------------ | ------------------ |
| `pusht_raw.zip`       | `pusht_raw/`       | 5.8 MB                   | _paste Drive link_ |
| `synthetic_pusht.zip` | `synthetic_pusht/` | 160 MB (7.7 GB unzipped) | _paste Drive link_ |
| `checkpoints.zip`     | `checkpoints/`     | 11 MB                    | _paste Drive link_ |

<!-- ▲▲▲ TODO ▲▲▲ -->

Verify you got the layout right:

```bash
ls pusht_raw/meta/info.json \
   synthetic_pusht/episodes.npz synthetic_pusht/frames_uint8.dat \
   checkpoints/world_model.pt

```

**Or rebuild everything from scratch** — no downloads except the public dataset:

```bash
# 1. raw dataset (MIT-licensed, from HuggingFace) -- needs `pip install huggingface_hub`
huggingface-cli download lerobot/pusht --repo-type dataset --local-dir pusht_raw

# 2. frame cache (~676 MB, derived from pusht_raw/)
python3 pusht_data.py

# 3. contact-biased synthetic episodes (hours of CPU; scales with --episodes)
python3 generate_synthetic_pusht_episodes.py --episodes 300 --steps 75
```

`cache/`, `synthetic_pusht/`, and `checkpoints/` are all gitignored and
regenerable — never commit them.

---

## Running the pipeline

Each stage writes a checkpoint the next stage loads, so run them in order.

```bash
python3 pusht_data.py                  # step 1 — build frame cache, smoke-test datasets
python3 world_model.py                 # step 2 — low-level WM      -> checkpoints/world_model.pt
python3 cem_planner.py                 # step 3 — offline planner smoke test
python3 action_encoder.py              # step 4 — macro-actions     -> checkpoints/action_encoder.pt
python3 high_level_world_model.py      # step 5 — high-level WM     -> checkpoints/high_level_world_model.pt
python3 hierarchical_planner.py        # step 6 — offline hierarchical smoke test
```

Every training script also takes keyword args via `main()`, and steps 5 and 7
expose a CLI:

```bash
python3 high_level_world_model.py --epochs 150 --batch-size 64
```

> [!WARNING]
> **Checkpoints must be trained as a set.** The architecture has changed before
> (the GRU/widened-encoder scale-up, 2026-08-17), and a stale `world_model.pt`
> paired with a fresh high-level checkpoint produces silently wrong results, not
> a crash — this cost real debugging time in reports.md entry #11. If you retrain
> step 2, retrain steps 4 and 5 too.

### Evaluation

```bash
# the main experiment
python3 evaluate_hierarchical.py --num-tasks 30

# push the horizon out — where the paper's effect should appear if it appears
# at all (DINO-WM's own Push-T gain is 84->89% at d=25 but 17->61% at d=75)
python3 evaluate_hierarchical.py --horizons 40 60 80 --num-tasks 30

# flat planner only
python3 eval_planner_sim.py --num-tasks 40
```

**Always read the degeneracy guard that prints before the results table.** It
fires when either the zero-model `hold_goal_pos` control matches both planners on
block error, or the goal-blind random walk clears the 50% success gate. If it
fires, nothing in that table is a statement about planning quality.

A few conventions that entry #16 established the hard way:

- `--task-mode contact` (the default) draws start and goal from the **same**
  trajectory `d` steps apart and rejects the segment unless the block actually
  moved, enforced on the _realised_ rollout rather than the recorded one.
  `--task-mode reach` is the old degenerate sampler, kept only so entries #3/#14
  stay reproducible. Don't measure on it.
- **`block_err` is the primary metric**, not `agent_err`. `hold_goal_pos` scores
  ~0 px agent error _by construction_ on every task; a metric a constant action
  aces cannot be the headline number.
- `hold_goal_pos` is a genuinely strong Push-T baseline even on real contact
  tasks. Any claim that planning adds value has to clear that control, not just
  random walk.

### Visualisations

```bash
python3 visualize_planner.py --k-goal 8 --seed 47
python3 visualize_hierarchical_planner.py
```

Both write GIFs and diagnostic plots into [graphs/](graphs/).

---

## Working on this together

- **[reports.md](reports.md) is append-only and dated.** Add a new numbered entry
  per finding rather than editing old ones — several entries exist specifically to
  correct earlier ones, and that trail is the most valuable thing in the repo.
- **Keep [HWM_01.ipynb](HWM_01.ipynb) in sync with the `.py` files.** The notebook
  generates them via `%%writefile`, so a change made only on disk silently
  diverges. Entry #16 ends with a full byte-for-byte audit of all 11 `%%writefile`
  cells — worth repeating after any edit.
- The notebook keeps its cell outputs committed, which makes results visible on
  GitHub but **will conflict if two people edit it at once.** Coordinate before
  touching it, or clear outputs on your branch before merging.

### Known gaps

- **`plan01.md` is missing.** All ten modules cite it (`"...for the HWM project
(plan01.md, step N)"`) as the source of the 7-step structure, but the file was
  never committed. The step table above reconstructs it from the docstrings; the
  original should be added if anyone still has it.
- The full re-measurement under the fixed task sampler — see the status note at
  the top.

---

## Credits

- Task, simulator, and dataset: [Push-T / Diffusion
  Policy](https://diffusion-policy.cs.columbia.edu/)
  ([paper](https://arxiv.org/abs/2303.04137v5)), via
  [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht) and
  [`gym-pusht`](https://github.com/huggingface/gym-pusht). Dataset is MIT-licensed.
- Method: DINO-WM / hierarchical world-model planning. This is an independent
  from-scratch reimplementation at reduced scale, not a fork.

Code in this repository is MIT-licensed — see [LICENSE](LICENSE).
