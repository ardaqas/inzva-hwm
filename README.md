# HWM-0.2 — Hierarchical World Models on Push-T

A from-scratch reimplementation of hierarchical world-model planning (DINO-WM
style) on the [Push-T](https://diffusion-policy.cs.columbia.edu/) task, built to
answer one question:

> **Does adding a hierarchy over a learned world model actually improve
> long-horizon planning, or does a flat planner do just as well?**

**How it works.** A CNN encoder and a GRU dynamics model are trained jointly from
scratch on 96×96 RGB frames — no pretrained DINOv2 backbone — producing a 64-dim
latent space with VICReg-style regularisation to prevent collapse. Planning is
CEM-based MPC in that latent space. The *hierarchy* adds a second level: an
action encoder compresses variable-length action chunks into fixed-size
macro-actions, a high-level model predicts waypoint latents from them, and a
high-level CEM searches macro-actions to produce a subgoal that the low-level CEM
then chases. Both levels share the same frozen latent space, so a predicted
subgoal latent can be handed straight down. Everything is evaluated closed-loop
in the real `gym-pusht` simulator — the same one that generated the training
data — so results are measured against true physics, not just self-consistent
latent distance.

The whole pipeline fits on a single Colab GPU.

> [!IMPORTANT]
> **Current status: the headline flat-vs-hierarchical comparison has not been
> measured yet.** The evaluation task distribution was found to be degenerate
> (see [reports.md](reports.md) entry #16): goals were built by replaying an
> action snippet from an *unrelated* episode, so the block never had to move and
> a two-line non-planner beat both planners at every horizon. That sampler is
> fixed (`--task-mode contact`) and guarded, but **every hierarchical-vs-flat
> number in entries #3/#11/#12/#14 was measured under the broken sampler and
> should be treated as void.** Please don't cite numbers from this repo until the
> re-measurement lands.

---

## Repository structure

```
hwm-0.2/
├── README.md                 you are here
├── requirements.txt          pinned deps (pymunk<7 is load-bearing)
├── reports.md            ★   the lab notebook — dated entries, read this first
├── plans.md                  GPU scale-up plan (capacity, contact data, block-pose objective)
├── HWM_01.ipynb              Colab driver; writes every .py below via %%writefile
│
├── pusht_data.py         (1) data pipeline + set_seed()
├── world_model.py        (2) low-level world model  — CNN encoder + GRU dynamics
├── cem_planner.py        (3) flat CEM planner
├── action_encoder.py     (4) macro-action autoencoder
├── high_level_world_model.py (5) high-level waypoint predictor
├── hierarchical_planner.py   (6) two-level MPC
├── evaluate_hierarchical.py  (7) THE EXPERIMENT — flat vs hierarchical
│
├── eval_planner_sim.py       grounded gym-pusht harness; owns task samplers + controls
├── generate_synthetic_pusht_episodes.py   contact-biased episode generator
├── visualize_planner.py                   flat: GIF + diagnostic plot
├── visualize_hierarchical_planner.py      3-way GIF + subgoal diagnostic
│
├── graphs/                   rollout GIFs + plots, cited by name from reports.md
├── log_wm.txt                raw training log, cited in entries #4/#6/#7
│
└── (gitignored, not in the repo — see "Getting the data" below)
    ├── pusht_raw/            raw lerobot/pusht download          7.4 MB
    ├── cache/                frame memmap built by pusht_data.py 676 MB
    ├── synthetic_pusht/      generated episodes                  7.7 GB
    └── checkpoints/          trained weights                      12 MB
```

The layout is deliberately flat: every script resolves paths relative to the
current working directory (`Path("pusht_raw")`, `checkpoints/world_model.pt`),
and the notebook writes these files to the root with `%%writefile`.
**Run everything from the repo root.**

### The seven steps

| # | File | Role |
|---|------|------|
| 1 | [pusht_data.py](pusht_data.py) | Raw `lerobot/pusht` → cached frame array + two datasets: fixed-length windows (step 2) and variable-length waypoint chunks (steps 4–5) |
| 2 | [world_model.py](world_model.py) | Low-level world model. CNN encoder + GRU dynamics trained jointly by multi-step latent rollout, VICReg-style anti-collapse, auxiliary block-pose head |
| 3 | [cem_planner.py](cem_planner.py) | Flat CEM planner over primitive 2D actions in latent space |
| 4 | [action_encoder.py](action_encoder.py) | Compresses a variable-length action chunk into a fixed-size macro-action (GRU autoencoder; only the encoder is kept) |
| 5 | [high_level_world_model.py](high_level_world_model.py) | Residual MLP over waypoint latents conditioned on macro-actions, on the frozen step-2 encoder |
| 6 | [hierarchical_planner.py](hierarchical_planner.py) | Top-down hierarchical MPC: high-level CEM → subgoal latent → low-level CEM |
| 7 | [evaluate_hierarchical.py](evaluate_hierarchical.py) | Grounded flat vs. hierarchical head-to-head at d=20/30/40 |

---

## Setup

```bash
git clone <this-repo-url> && cd hwm-0.2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Python 3.10.** The pipeline was developed and verified on 3.10.11.

<details>
<summary>Exact versions the current results were produced on</summary>

| package | version | | package | version |
|---|---|---|---|---|
| torch | 2.2.2 | | gymnasium | 1.3.0 |
| numpy | 1.26.4 | | gym-pusht | 0.1.6 |
| pandas | 2.2.3 | | pymunk | 6.11.1 |
| matplotlib | 3.10.3 | | pyarrow | 20.0.0 |
| imageio | 2.37.2 | | av | 17.1.0 |
| opencv-python | 4.11.0.86 | | | |

</details>

> [!WARNING]
> The `pymunk<7` pin is load-bearing. pymunk 7 breaks `gym-pusht` and fails as an
> opaque `AttributeError: 'Space' object has no attribute ...` in the middle of a
> rollout (reports.md entry #13). The notebook re-pins it before every cell that
> touches the simulator for the same reason.

### Getting the data and checkpoints

None of the large artifacts are in git — the synthetic dataset alone is 7.7 GB
and one archive exceeds GitHub's 100 MB per-file limit. They live in Google Drive.
**Download and unzip all three into the repo root:**

<!-- ▼▼▼ TODO: paste the real Drive share links here ▼▼▼ -->

| Archive | Unzips to | Size | Link |
|---------|-----------|------|------|
| `pusht_raw.zip` | `pusht_raw/` | 5.8 MB | _paste Drive link_ |
| `synthetic_pusht.zip` | `synthetic_pusht/` | 160 MB (7.7 GB unzipped) | _paste Drive link_ |
| `checkpoints.zip` | `checkpoints/` | 11 MB | _paste Drive link_ |

<!-- ▲▲▲ TODO ▲▲▲ -->

Verify the layout:

```bash
ls pusht_raw/meta/info.json \
   synthetic_pusht/episodes.npz synthetic_pusht/frames_uint8.dat \
   checkpoints/world_model.pt
```

**Or rebuild from scratch** — no downloads except the public dataset:

```bash
# 1. raw dataset (MIT-licensed) -- needs `pip install huggingface_hub`
huggingface-cli download lerobot/pusht --repo-type dataset --local-dir pusht_raw

# 2. frame cache (~676 MB, derived from pusht_raw/)
python3 pusht_data.py

# 3. contact-biased synthetic episodes (hours of CPU; scales with --episodes)
python3 generate_synthetic_pusht_episodes.py --episodes 300 --steps 75
```

`cache/`, `synthetic_pusht/`, and `checkpoints/` are gitignored and regenerable —
never commit them.

---

## Running the pipeline

Each stage writes a checkpoint the next one loads, so run them in order, from the
repo root. Steps 1, 3 and 6 are self-checking smoke tests that need no training.

```bash
python3 pusht_data.py                  # (1) build frame cache + smoke-test datasets
python3 world_model.py                 # (2) train low-level WM  -> checkpoints/world_model.pt
python3 cem_planner.py                 # (3) offline planner smoke test
python3 action_encoder.py              # (4) train macro-actions -> checkpoints/action_encoder.pt
python3 high_level_world_model.py      # (5) train high-level WM -> checkpoints/high_level_world_model.pt
python3 hierarchical_planner.py        # (6) offline hierarchical smoke test
```

All three training scripts accept `--epochs`, `--batch-size`, and `--seed`:

```bash
python3 world_model.py --epochs 50 --seed 0
python3 high_level_world_model.py --epochs 150
```

> [!WARNING]
> **Checkpoints must be trained as a set.** The architecture has changed before
> (the GRU/widened-encoder scale-up), and a stale `world_model.pt` paired with a
> fresh high-level checkpoint produces silently wrong results, not a crash — this
> cost real debugging time in reports.md entry #11. **If you retrain step 2,
> retrain steps 4 and 5 too.**

### Evaluation

```bash
python3 evaluate_hierarchical.py --num-tasks 30                      # the main experiment
python3 evaluate_hierarchical.py --horizons 40 60 80 --num-tasks 30  # long horizon
python3 eval_planner_sim.py --num-tasks 40                           # flat planner only
```

**Always read the degeneracy guard printed before the results table.** It fires
when either the zero-model `hold_goal_pos` control matches both planners on block
error, or the goal-blind random walk clears the 50% success gate. If it fires,
nothing in that table is a statement about planning quality.

Three conventions entry #16 established the hard way:

- `--task-mode contact` (default) draws start and goal from the **same**
  trajectory `d` steps apart and rejects the segment unless the block actually
  moved, enforced on the *realised* rollout rather than the recorded one.
  `--task-mode reach` is the old degenerate sampler, kept only so entries #3/#14
  stay reproducible. Don't measure on it.
- **`block_err` is the primary metric**, not `agent_err`. `hold_goal_pos` scores
  ~0 px agent error *by construction*; a metric a constant action aces cannot be
  the headline number.
- `hold_goal_pos` is a genuinely strong Push-T baseline even on real contact
  tasks. Any claim that planning adds value must clear that control, not just
  random walk.

### Visualisations

```bash
python3 visualize_planner.py --k-goal 8 --seed 47
python3 visualize_hierarchical_planner.py
```

Both write GIFs and diagnostic plots into [graphs/](graphs/).

---

## Reproducibility

Run the three smoke tests below to confirm your environment is correct before
trusting any result. Each one gates itself and prints a pass line.

```bash
python3 pusht_data.py            # -> "All step-1 smoke tests passed."
python3 cem_planner.py           # -> "cem_planner.py offline smoke test passed."
python3 hierarchical_planner.py  # -> "hierarchical_planner.py smoke test passed."
```

With the Drive checkpoints in place, these are the values to expect — they are
deterministic, so a mismatch means something in your environment differs:

| check | expected |
|---|---|
| `pusht_data.py` | `num_episodes=206  total_frames=25650`, split `185 train / 21 val`, `window_ds len=5175  waypoint_ds len=4531` |
| `cem_planner.py` | CEM beats random on **10/10** tasks; `median cem_dist=0.905  median random_dist=74.805  ratio=0.012` |
| `hierarchical_planner.py` | high-level CEM beats random **9/9**; low-level **9/9**; `latent_dim=64  macro_dim=4` |

**What is and isn't deterministic:**

- **Inference and evaluation are deterministic.** Planning, rollouts and task
  sampling all draw from explicitly seeded `np.random.default_rng(...)` streams.
  Two runs of `cem_planner.py` produce byte-identical metrics; only the reported
  `plan=…ms` wall-clock varies.
- **Training is reproducible on CPU as of the `set_seed()` change.** Weight
  initialisation and DataLoader shuffle order previously ran off torch's global
  RNG, which nothing seeded — so two runs on identical data produced different
  checkpoints. `pusht_data.set_seed(seed)` now seeds `random`, `numpy`, and torch
  (CPU + CUDA) and returns a generator for the training DataLoader. All three
  training scripts call it and expose `--seed` (default `0`).
- **GPU training is still not bit-exact.** cuDNN may select non-deterministic
  kernels. Add `torch.use_deterministic_algorithms(True)` if you need exact GPU
  reruns; it is slower, so it is off by default.
- **Checkpoints in Drive predate `set_seed()`** and cannot be reproduced by
  retraining. Checkpoints trained from here on can.

Harmless noise you can ignore: on interpreter shutdown, `imageio`/`pyav` prints
`Exception ignored in: <function LegacyReader.__del__>` with an `AttributeError:
'NoneType' object has no attribute 'write'`. It happens after the pass line, is a
teardown-ordering artifact in imageio, and does not affect results.

---

## Working on this together

- **[reports.md](reports.md) is append-only and dated.** Add a new numbered entry
  per finding rather than editing old ones — several entries exist specifically to
  correct earlier ones, and that trail is the most valuable thing in the repo.
- **Keep [HWM_01.ipynb](HWM_01.ipynb) in sync with the `.py` files.** The notebook
  generates all 11 modules via `%%writefile`, so a change made only on disk
  silently diverges. Audit after any edit:

  ```bash
  python3 - <<'EOF'
  import json, ast, nbformat
  nb = json.load(open('HWM_01.ipynb'))
  for i, c in enumerate(nb['cells']):
      s = ''.join(c['source'])
      if c['cell_type'] != 'code' or not s.startswith('%%writefile'): continue
      fn, body = s.split('\n', 1)[0].split()[-1], s.split('\n', 1)[1]
      ast.parse(body)
      print(f"cell {i:3d} {fn:38s} {'in sync' if body == open(fn).read() else 'DIVERGED'}")
  nbformat.validate(nbformat.read('HWM_01.ipynb', as_version=4))
  print("nbformat.validate: PASS")
  EOF
  ```

- The notebook keeps its cell outputs committed, which makes results visible on
  GitHub but **will conflict if two people edit it at once.** Coordinate before
  touching it, or clear outputs on your branch before merging.

### Known gaps

- **`plan01.md` is missing.** All ten modules cite it (`"...for the HWM project
  (plan01.md, step N)"`) as the source of the 7-step structure, but it was never
  committed. The step table above reconstructs it from the docstrings; the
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
