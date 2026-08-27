# HWM-0.2: Hierarchical Planning with Latent World Models (Inzva AI Projects)

> **A compute-efficient, from-scratch realization of Hierarchical World-Model Planning (HWM) on visual control tasks (Push-T and Diverse PointMaze).**

---

## 📌 1. Project Overview & Motivation

### The Big Picture: Why World Models?
Traditional robotic decision-making typically relies on either hardcoded rules (which break in complex visual environments) or end-to-end reinforcement learning / behavior cloning with massive foundation models (which require billions of parameters and immense compute). 

This project explores a biologically inspired alternative: **Model-Based Planning in Latent Imagination**. Instead of blindly executing actions in the physical environment, an agent uses a learned **"World Model"** to simulate the consequences of candidate actions in its head before executing the optimal trajectory in reality.

```
 [Raw Camera Image] ───► [Latent Encoder] ───► [World Model (Imagination)] ───► [CEM Trajectory Search]
 (27k noisy pixels)      (Compact 64D state)    (Forecasts: z_{t+1} = f(z_t, a_t)) (Picks best physical action)
```

---

## 🎯 2. Our Core Goal & Research Question

### The Overarching Goal
To prove that **Temporal Hierarchy in Shared Latent Space (HWM)** enables a lightweight, compute-efficient AI to solve long-horizon, non-greedy physical manipulation and navigation tasks **$2\text{--}4\times$ faster** than standard single-level (flat) planners while preventing compounding autoregressive drift.

### The Scientific Question We Are Answering
Published state-of-the-art hierarchical world models (such as Meta's HWM paper) rely on massive foundation models (DINOv2, V-JEPA 2) with 25M–75M+ parameter Vision Transformers trained on GPU clusters. 

We ask a fundamental question for resource-constrained robotics:
> **"Does temporal hierarchy still provide robust long-horizon reasoning and computational speedups when models are trained 100% from scratch with lightweight (~3M parameter) networks on consumer-grade hardware (Google Colab T4 / student RTX 3060/4090 GPUs)?"**

---

## 🔬 3. How We Differ from the Original Paper (HWM / DINO-WM)

| Dimension | **Original HWM Paper (arXiv:2604.03208)** | **Our Project (Inzva HWM)** |
| :--- | :--- | :--- |
| **Vision Backbone** | **Frozen Pretrained Foundation Model**<br>Meta's **DINOv2** (300M–1.3B parameters) or **V-JEPA 2** (ViT-Giant). The visual features already understand geometry, depth, and object boundaries before training. | **100% From Scratch (Zero Pretrained Weights)**<br>A lightweight custom 5-stage convolutional encoder (~1.6M parameters) mapping $96\times96\times3$ RGB frames into a 64-dimensional latent state $z$. |
| **Dynamics Predictor** | **Heavyweight Vision Transformers (ViT)**<br>• Low-Level: **25M parameters**<br>• High-Level: **75M parameters**<br>• Franka Robot: **~300M parameters** | **Lightweight Recurrent GRU & MLPs**<br>• Low-Level: 2-layer GRU (384 hidden units, **~1.6M parameters**)<br>• High-Level: 2-layer MLP/GRU (**~0.1M parameters**)<br>• **Total Budget: ~3M parameters ($25\times$ smaller!)** |
| **Data & Hardware Scale** | **18,500 trajectories** for Push-T; 130 hours of multi-robot videos trained across multi-node GPU clusters (A100/H100s). | **~200 human teleoperation demos** + contact-biased synthetic episodes trained entirely on a **free single Colab T4 GPU** or local RTX 3060/4090. |
| **Auxiliary Supervision** | None needed (DINOv2 naturally captures object shapes and boundaries). | **Auxiliary Heads (`BlockPoseHead` / `WallDecoderHead`)**<br>Introduced to fix *feature starvation* (preventing the small encoder from ignoring static blocks/walls while tracking moving agents). |
| **Action Space** | Transformer-based action chunk embeddings. | Recurrent **GRU Autoencoder** (`ActionEncoder` + `ActionDecoder`) compressing variable-length chunks ($k \in [5, 15]$) into 4D macro-actions. |

---

## 🧠 4. Foundational Concepts (Explained from Scratch)

### 1. Latent Space (Discarding Pixel Noise)
Raw $96 \times 96 \times 3$ images contain 27,648 values per frame. Lighting shifts, shadows, and camera noise make pixel-by-pixel comparisons useless. We train a CNN **Encoder** that compresses the image into **64 latent numbers** containing only task-relevant state: pusher $(x, y)$, block $(x, y)$, and orientation angle $\theta$.

### 2. The "Weather Forecast" Problem (Compounding Error)
A 1-step latent prediction $z_{t+1} = f(z_t, a_t)$ can achieve $98\%$ accuracy. However, to plan 40 steps ahead, the model must feed its own prediction into the next step. Like a 40-day weather forecast, small errors compound autoregressively until the imagined trajectory drifts into unphysical fantasy.

### 3. The "Greedy Trap" in Push-T
Push-T requires a pusher robot to maneuver a T-shaped block into a target slot without grasping.
* **Non-Greedy Nature**: To push the block upward or rotate it, the robot often has to **back away, travel around the block, and push from the side**.
* **Flat Planner Failure**: A single-level planner minimizing instantaneous goal distance sees backing away as "getting further from the goal" and gets stuck in greedy local minima.

### 4. The Temporal Hierarchy Solution (The "Google Maps" Strategy)
Instead of planning 50 individual primitive motor commands all at once:
1. **High-Level World Model ($F^{(2)}$)**: Searches over coarse **macro-actions** (compressed chunks of 5–15 steps) to place intermediate **subgoals / waypoints** (e.g., *"first move behind the block"*).
2. **Low-Level World Model ($F^{(1)}$)**: Uses fast, greedy Model Predictive Control (MPC) over short horizons ($h \le 10$) to execute primitive 2D actions toward the immediate subgoal.

```
 [Goal Image zg] 
       ▲
       │  (High-Level CEM over Macro-Actions: 3-4 coarse hops)
 [High-Level Model F^(2)] ──► Emits Subgoal z_subgoal
                                  │
                                  ▼  (Low-Level CEM over Primitive Actions: 10 steps)
                            [Low-Level Model F^(1)] ──► Physical Actions to Simulator
```

---

## ⚙️ 5. Repository Layout & Pipeline Architecture

```
inzva-hwm/
├── pusht_data.py                         # Step 1: Video decode, caching, and windowed dataset creation
├── generate_synthetic_pusht_episodes.py  # Step 1b: Contact-biased simulation generator for Push-T
├── world_model.py                        # Step 2: Low-level CNN Encoder + GRU Predictor + BlockPoseHead
├── cem_planner.py                        # Step 3: Flat CEM planner over primitive 2D actions
├── eval_planner_sim.py                   # Step 3b: Grounded closed-loop simulator evaluation harness
├── action_encoder.py                     # Step 4: GRU autoencoder for 4D macro-action compression
├── high_level_world_model.py             # Step 5: High-level macro-action dynamics predictor
├── hierarchical_planner.py               # Step 6: Top-down hierarchical MPC engine
├── evaluate_hierarchical.py              # Step 7: Grounded head-to-head evaluation (Flat vs. Hierarchy)
├── visualize_planner.py                  # Generates side-by-side GIFs & diagnostic plots (Flat)
├── visualize_hierarchical_planner.py     # Generates 3-way GIFs (Hierarchical vs. Flat vs. Random)
├── HWM_01.ipynb                          # Colab driver notebook running the entire pipeline end-to-end
├── reports.md                            # Complete lab notebook with dated experimental logs
└── plans.md                              # Scale-up roadmap and architecture documentation
```

---

## 📊 6. Current Experimental Findings & The Roadblock

### 1. The Good News
* **Computational Speedup**: Hierarchical planning is **$2\text{--}4\times$ faster** than flat CEM planning (mean latency ~80–120ms vs. ~250–360ms per step) due to searching a compact 4D macro space over fewer temporal hops.
* **Medium-Horizon Performance ($d \le 30$)**: Hierarchy consistently outperforms flat planners and baseline controls in guiding contact dynamics.

### 2. The Bottleneck at Long Horizons ($d = 40, 60, 80$)
On the hardest, longest horizons, flat CEM (when scaled up to population 600, iterations 15) remains competitive and occasionally matches or beats hierarchical planning.

### 3. The Diagnostic Fork: Problem A vs. Problem B
To solve this systematically, we isolate the failure modes:
* **Problem A (Prediction Drift / Invalid Subgoals)**: The high-level model was trained exclusively on 1-hop pairs without multi-step autoregressive rollout loss ($\mathcal{L}_{roll}$). Over 6+ macro hops, imagined subgoals drift outside the valid latent manifold (*"garbage in, garbage out"*).
* **Problem B (Subgoal Reachability / Action Space Mismatch)**: The high-level plan is globally sound, but the subgoal requires non-greedy maneuvers that the greedy short-horizon low-level planner cannot reach within 10 steps.

---

## 🗺️ 7. Strategic Two-Stage Roadmap

To isolate whether performance bottlenecks stem from **hierarchical dynamics** or **complex sliding/rotational contact physics**, we adopt a two-stage strategy:

```
  ┌────────────────────────────────────────┐       ┌────────────────────────────────────────┐
  │  Stage 1: Diverse Maze (PLDM Benchmark)│       │   Stage 2: Push-T / Robot Manipulation  │
  ├────────────────────────────────────────┤       ├────────────────────────────────────────┤
  │ • Model Size: ~54k to 182k parameters  │       │ • Apply multi-hop rollout loss (L_roll)│
  │ • Training Time: 3–5 epochs (<5 mins)  │ ────► │ • Variational macro-action priors (VAE)│
  │ • Isolates pure spatial hierarchy      │       │ • Connect BlockPoseHead to MPC loop    │
  │ • Paper Benchmark: 44% -> 83% success  │       │ • Final milestone demonstration        │
  └────────────────────────────────────────┘       └────────────────────────────────────────┘
```

---

## 🚀 8. Setup & Quickstart

### Environment Setup
Python 3.10 is recommended.

```bash
git clone https://github.com/your-org/inzva-hwm.git
cd inzva-hwm
python3 -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

> [!IMPORTANT]
> The `pymunk<7` pin in `requirements.txt` is **load-bearing**. Pymunk 7 breaks `gym-pusht` with internal spatial index errors.

### Running the End-to-End Push-T Pipeline

```bash
# 1. Prepare data & build frame cache
python3 pusht_data.py

# 2. Train low-level world model (CNN + GRU + VICReg + BlockPoseHead)
python3 world_model.py

# 3. Test flat CEM planner (offline smoke test & grounded simulator eval)
python3 cem_planner.py
python3 eval_planner_sim.py --task-mode contact

# 4. Train action encoder (compressing variable chunks into 4D macro vectors)
python3 action_encoder.py

# 5. Train high-level world model (waypoint dynamics over macro-actions)
python3 high_level_world_model.py --epochs 150

# 6. Test hierarchical planner
python3 hierarchical_planner.py

# 7. Run grounded head-to-head evaluation (Flat vs. Hierarchical)
python3 evaluate_hierarchical.py --horizons 20 30 40 --num-tasks 30
```

### Visualizations
```bash
# Generate side-by-side GIFs and trajectory diagnostic plots in graphs/
python3 visualize_planner.py --k-goal 8 --seed 47
python3 visualize_hierarchical_planner.py
```

---

## 👥 9. Team & Contributions

* **Arda Alpay** — Research & Architecture (High-level world modeling, multi-step rollout losses)
* **Başak Uran & Defne Erkan** — Simulation, Diagnostics & Evaluation Strategy
* **Oğuz Nurlu** — Action Space Regularization & Baseline Evaluations
* **Shayan Usman** — Application Engineering, Closed-Loop Integration & Web Visualizers

---

## 📜 10. References & Acknowledgments

1. **HWM Paper**: *Hierarchical Planning with Latent World Models* (Assran et al., arXiv:2604.03208, 2026).
2. **DINO-WM**: *World Models on Pre-trained Visual Features Enable Zero-Shot Planning* (Zhou et al., arXiv:2411.04983, 2024).
3. **PLDM**: *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models* (Sobal et al., arXiv:2502.14819, 2025).
4. **Push-T & Diffusion Policy**: *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (Chi et al., 2023), via [`gym-pusht`](https://github.com/huggingface/gym-pusht) and [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht).
