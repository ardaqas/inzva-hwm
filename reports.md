we will write every update here with dates to keep track of our experiments

1. 2026-08-15 — plans.md item #3 (sustained pushes) + item #2 (aux block-pose loss) validation, pre-Colab.

   - Refined `generate_synthetic_pusht_episodes.py`'s policy: once block displacement
     between consecutive steps exceeds 0.5px (contact), hold the PD-controller target
     a fixed distance ahead of the block along its current motion direction for 8-20
     steps before reverting to normal retargeting, instead of always resampling every
     3-8 steps regardless of contact state.
   - Effect (local, seed 0, 20 episodes x 75 steps, before vs after): contact-frame
     fraction 38.0% -> 70.2%. Consistent across seeds 1-3 too (68-74%). Qualitative
     check on one episode: contact now comes in runs of 10-30 consecutive frames
     instead of scattered single-step bumps.
   - Found and fixed a real circular import (world_model -> generate_synthetic_pusht_episodes
     -> eval_planner_sim -> cem_planner -> world_model) that world_model.py's
     `except ImportError` was silently swallowing -- would have quietly turned the aux
     block-pose loss into a no-op if these modules were ever imported directly instead
     of run via `python3 <file>.py`. Fixed by deferring the eval_planner_sim import
     inside generate_synthetic_pusht_episodes.py's functions. Confirmed the actual
     notebook usage pattern (`!python3 world_model.py` etc., always fresh __main__
     processes) was never actually affected by this bug -- caught it via a local test
     harness that imported world_model as a module instead.
   - Also caught and fixed: the notebook's `pymunk==6.5.2` pin (needed for the live
     gym-pusht simulator, reason undocumented) was only installed right before the
     grounded-eval section, but the new synthetic-data-generation section runs the
     same simulator earlier in the notebook. Moved the pin earlier so it's installed
     before first simulator use.
   - Go/no-go smoke test (plans.md's explicit gate before spending a full closed-loop
     eval run): 6 epochs, local CPU, real data (5175 windows) + a modest local-scale
     synthetic set (250 episodes x 100 steps, 71.0% contact fraction), isolated from
     the real checkpoints/. block_pos_err_px (val, synthetic): 78.5 -> 96.6 -> 71.3 ->
     55.1 -> 57.8 -> 43.4. block_angle_err_deg: 95.3 -> 90.8 -> 72.5 -> 76.5 -> 53.8 ->
     49.4. Noisy (small val set, 550 windows) but a clear downward trend on both --
     roughly 2x and 2x improvement respectively over 6 epochs. Train aux loss also
     monotonically decreasing (1.12 -> 0.68). Reads as a genuine PASS: the encoder is
     learning to represent block pose, not ignoring it.
   - Not yet run: the actual Colab-scale training (50 epochs, real + 2,500-episode
     synthetic set, GPU) -- the smoke test above is directional evidence the mechanism
     works, not a substitute for it. Architecture scale-up (plan item #1) still
     untouched, per plans.md's suggested order (data -> objective -> capacity).

2. 2026-08-17 — CEM planning-cost/dynamics diagnosis + behavior-cloned action prior
   (bc_policy.py), post-Colab (world_model.pt now epoch 36, trained on the sustained-push
   synthetic set from entry #1).

   - Trigger: closed-loop behavior still reads as "move the agent to a place," not
     "push the T," despite the encoder-side aux block-pose loss validating clean in
     entry #1. Went looking for where that gap actually lives.
   - Diagnosed, not yet fixed: `cem_planner.py`'s `rollout_costs` (line 79) scores every
     candidate plan via raw full-64-dim latent MSE to `z_goal`, with no block-pose
     weighting. Even with `BlockPoseHead` making the encoder represent block pose,
     nothing in the planner's cost prioritizes it over agent position, which likely
     dominates the latent's variance (moves every frame vs. block moving only on
     contact). Proposed fix: reuse `BlockPoseHead(z)` as an explicit weighted cost term,
     tuned against synthetic ground truth (real demo goals only give the head's own
     readout as a target, which would be circular) -- deferred in favor of the item
     below, not yet implemented.
   - Diagnosed, not yet fixed: `world_model.py`'s aux block-pose loss (`compute_loss`)
     only ever runs `block_pose_head` on `z_target` -- the encoder's own per-frame
     latent -- never on `z_pred`, the Predictor's imagined rollout output. So the aux
     loss has only ever shaped what the encoder represents in a still frame; the
     dynamics model has never gotten a direct gradient tying a specific action to a
     correct block-pose outcome, only indirect pressure via whole-latent MSE (`inv`)
     against `z_target`. Fix identified (mirror the aux term onto `z_pred`, ground
     truth already available per-frame via `WindowDatasetWithBlockLabel`, just needs
     `[:, 1:]` alignment) -- not yet implemented, superseded by the reframing below.
   - Reframing that changed direction: separated the dynamics model's job (physics --
     any contact-rich data teaches this, including synthetic's undirected policy) from
     the planner's job (strategy -- discovering which action sequence solves the task).
     `cem_plan`'s search (`cem_planner.py` lines 96-99) starts every planning step from
     a flat, isotropic-noise blob centered on current agent position -- no notion of
     "which direction produces a push" -- which is a more direct explanation for
     wandering-instead-of-pushing than dynamics-model accuracy alone. Expert demo
     *actions* (not block pose, which real data doesn't have) are the natural fix for
     this specific gap.
   - Implemented `bc_policy.py`: small MLP (`z -> normalized action`, mirrors
     `Predictor`'s capacity) trained via plain MSE behavior cloning on real expert
     (state, action) pairs only -- deliberately not mixed with `synthetic_pusht`'s
     undirected contact-seeking policy, to keep the "what does an expert do" signal
     clean. Uses the frozen `Encoder` from `checkpoints/world_model.pt`.
     - Training (real data only, CPU, 30 epochs, 5175 train / 539 val windows):
       val_mse 0.1593 -> 0.0348, monotonic.
     - Go/no-go smoke test: own-policy mse=0.0179 vs. shuffled-pairing control
       mse=1.5168 (85x) and constant-mean-action baseline mse=0.8824 (49x) -- clears
       both gates by a wide margin, policy is genuinely state-conditioned, not
       memorizing noise.
     - Saved `checkpoints/bc_policy.pt`, including a data-driven residual-std-in-px
       (not yet consumed anywhere -- offered as a future alternative to
       `cem_planner.py`'s fixed `init_std`).
   - Wired the BC policy into `cem_planner.py` as an optional warm start:
     `bc_warm_start()` autoregressively imagines the policy's actions through the
     trained `Predictor` for H steps (z -> policy -> action -> Predictor -> next z
     -> ...), and `cem_plan(..., bc_policy=...)` uses that H-step sequence as the
     search's initial mean instead of a flat tile of `current_agent_pos`. CEM's normal
     elite-resampling refinement is unchanged after iteration 0. Backward compatible --
     omitting `bc_policy` reproduces the exact old behavior. Extended the offline smoke
     test to report `cem_bc_dist`/`bc_only_dist` alongside the existing
     `cem_dist`/`random_dist` when `checkpoints/bc_policy.pt` is present (print-only for
     now, no hard assert -- no validated pass/fail threshold yet).
   - Offline smoke-test result (same 10-task battery as the existing
     `cem_dist`/`random_dist` check, real held-out demo (start,goal) pairs): BC-seeded
     CEM beat flat-init CEM's final-latent distance on 6/10 tasks (paired); median
     cem_dist 0.778 -> median cem_bc_dist 0.654 (~16% better). Raw `bc_only_dist` (BC's
     imagined rollout with zero CEM refinement) was much worse than `cem_dist` on 9/10
     tasks -- confirms the BC policy is working as a search-direction prior, not a
     standalone goal-directed policy (it never sees `z_goal`).
   - Caveat, unresolved: this smoke test still scores against the same full-64-dim-latent
     MSE cost flagged above as not block-pose-aware, so the result shows "search reaches
     the same goal-latent more reliably," not "the block gets pushed correctly." Not yet
     validated via grounded closed-loop eval (`eval_planner_sim.py` /
     `evaluate_hierarchical.py`) against true `block_pos`/`block_angle` in the live
     simulator -- that's the number that would actually confirm or deny this fixes the
     wandering problem.
   - Not yet done, in the order this conversation converged on: (1) grounded
     closed-loop eval of BC-seeded CEM vs. baseline with real block-pose success
     metrics; (2) block-pose-weighted CEM cost term (reuse `BlockPoseHead(z)`, validate
     the weight against synthetic ground truth, not circular real-demo readouts);
     (3) predictor-level block-pose aux supervision on `z_pred`. Architecture scale-up
     (plan item #1) still untouched.
   - **REVERTED** (same day): a follow-up multi-seed sweep (15 seeds, near-block start
     states, real gym-pusht simulator, no CEM at all -- just bc_policy.py driving the
     agent directly) showed the "contact then abandon" read above was too generous:
     12/15 seeds had *zero* contact for the entire 60-step rollout, only 1/15 showed
     real sustained engagement. Root cause: `bc_policy.py` trains via plain MSE over
     every real-data window uniformly, and since block contact is a small minority of
     frames in the real dataset (the same class-imbalance problem plans.md item #2
     diagnosed for the encoder), the loss is dominated by majority "repositioning,
     not pushing" behavior -- BC learned to imitate the average case, not the
     rare contact-seeking one. Given that, and given the smoke test's offline 6/10
     result was already a modest, not-yet-grounded signal (see caveat above), the BC
     approach was reverted rather than fixed in place: `bc_policy.py` and
     `visualize_bc_policy.py` deleted, `cem_planner.py`'s `bc_warm_start`/`bc_policy`
     param and `eval_planner_sim.py`'s `make_bc_action_fn`/`run_trajectory`'s `render`
     param removed, `checkpoints/bc_policy.pt` and the BC graphs deleted. Verified
     `cem_planner.py`'s offline smoke test reproduces its original pre-BC numbers
     exactly after the revert. If BC is revisited, the class-imbalance fix (reweight/
     oversample real-data windows near block contact) should land before re-measuring,
     not after -- this run spent a session cycle discovering that the naive version
     doesn't work.

3. 2026-08-17 (cont'd) — block-pose-weighted CEM cost term (item (2) from entry #2's
   "not yet done" list) + retraining/re-validating the hierarchy (steps 5-6-7)
   against the block-pose-aware encoder, instead of continuing to chase the flat
   planner.

   - Implemented the block-pose-weighted cost term flagged in entry #2:
     `cem_planner.py` gained `load_block_pose_head()` (loads `BlockPoseHead` from
     `world_model.pt`'s checkpoint if present) and `rollout_costs`/`cem_plan` gained
     an optional `block_pose_head` param. When supplied, `rollout_costs` adds a
     second term -- `BlockPoseHead(z_rollout)` vs. `BlockPoseHead(z_goal)` squared
     distance, weighted by `w_block` (default 5.0, matching `world_model.py`'s
     `AUX_COEFF`) -- on top of the existing raw full-64-dim-latent MSE. Fully
     backward compatible: omitting `block_pose_head` (default) reproduces the
     original cost exactly. `cem_planner.py`'s own offline smoke test now loads
     the head and threads it into its `cem_plan` call; the existing gates (10/10
     paired wins, median ratio 0.109) still pass, confirming the new term didn't
     regress plan quality where it's already good. **Not yet wired into**
     `eval_planner_sim.py`/`evaluate_hierarchical.py`'s closed-loop `action_fn`
     factories (deliberately -- see below, effort went to the hierarchy instead)
     and not yet weight-tuned against grounded block-pos/angle error (the
     "circular" caveat from entry #2 still applies: real-demo goals only give the
     head's own readout as a target).
   - Discovered a real staleness bug while checking on `hierarchical_planner.py`
     (steps 4-6, all already implemented as of 2026-08-15): `checkpoints/world_model.pt`
     was retrained 2026-08-16 01:28 (the block-pose-aware, sustained-push-data,
     epoch-36 run from entry #1), but `checkpoints/high_level_world_model.pt` was
     never retrained after that -- it's still the 2026-08-15 21:07 version, fit
     against the *old* low-level encoder's latent space. Since
     `high_level_world_model.py` freezes and encodes through whatever
     `checkpoints/world_model.pt` currently is, every hierarchical-planner run
     since entry #1's retrain has silently been feeding the new encoder's latents
     into a high-level predictor trained on the old encoder's geometry -- a
     mismatched pairing, not a apples-to-apples hierarchy.
   - Fix: retrained step 5 (`python3 high_level_world_model.py`, 30 epochs, CPU,
     ~2.5min) against the current `world_model.pt`. Converged cleanly: val_mse
     0.120 -> 0.0575 (no-motion baseline 0.168, so the predictor is doing real
     work, not just copying `z_start`); macro-conditioning smoke test passed
     (own=0.0405 vs shuffled=0.0831, vs zero-macro=0.1063). `action_encoder.pt`
     didn't need retraining -- it never touches the image encoder (GRU over raw
     actions + start_state only), so it's encoder-agnostic by construction.
   - Re-ran `hierarchical_planner.py`'s offline (latent-space-only) smoke test
     with the freshly-paired models: both gates pass, and the preview
     hierarchy-vs-flat comparison flipped from noisy/mixed to a clean sweep --
     hierarchy beats flat on 9/9 tasks, median final-latent-distance 1.19 vs 6.05
     (~5x better). This looked like confirmation of exactly the mechanism this
     conversation's second instruction predicted (Table 4-style: hierarchy fixes
     what flat search alone can't).
   - **Grounded check (step 7, `evaluate_hierarchical.py`, real gym-pusht physics,
     15 tasks x 3 horizons d=20/30/40) told a different, more important story**:
     ```
     method           d  agent_err   latent_d  succ%   plan_ms
     cem_flat        20       5.00      0.186    80%    1348.3
     hierarchical    20      61.84     18.311    80%     511.3
     cem_flat        30       4.44      0.156    67%    3073.3
     hierarchical    30      59.76     20.348    53%     934.8
     cem_flat        40       4.89      0.225    53%    5582.1
     hierarchical    40      83.51     20.790    67%    1408.5
     ```
     Flat CEM's grounded agent-position error is ~12-17x *lower* than hierarchical's
     at every horizon tested (median ~5px vs ~60-84px), despite hierarchical winning
     the offline latent-space comparison by ~5x and running 3-4x faster. Block-pose
     success rate (the metric that actually matters for "did it push the T") is
     mixed/noisy across horizons (80/80, 67/53, 53/67) with no consistent winner --
     at n=15 per horizon and most short-horizon goals involving little-to-no block
     contact (see `eval_planner_sim.py`'s own caveat on this), that's not a clean
     signal either way.
   - **Read: this is a latent-space-vs-grounded generalization gap, not proof the
     hierarchy mechanism is wrong.** The high-level predictor evidently found
     macro-action plans that drive its own imagined rollout very close to
     `z_goal` (hence the great offline numbers) without those plans corresponding
     to real action sequences that actually reach the goal position -- the same
     "exploiting model blind spots" failure mode `cem_planner.py`'s own docstring
     already warns about for the *low-level* planner, now showing up one level up.
     The most likely root cause is the one plans.md item #1 already flagged and
     never fixed: the high-level predictor is a single-shot MLP hop
     (`z_start, macro -> z_end` in one forward pass) asked to imagine up to 15
     steps of contact-rich physics at once, with no mechanism to represent
     intermediate structure -- exactly the failure mode plans.md predicted for an
     under-capacity, non-autoregressive high-level model. It doesn't help that
     `high_level_world_model.py`'s `PushTWaypointDataset` chunks are still sampled
     uniformly (plans.md item #2's second bullet, also never done) rather than
     biased toward genuine contact.
   - **Bottom line for next session**: don't read the offline smoke test alone as
     "hierarchy works" -- steps 5/6 being wired up and internally self-consistent
     is necessary but was not sufficient here; step 7 (grounded) is the actual
     gate, and it currently favors the flat planner on agent-position accuracy at
     these horizons. Priority for next time is plans.md item #1's high-level
     predictor upgrade (step-through/autoregressive over the macro-action chunk
     instead of one-shot MLP) plus item #2's contact-biased waypoint sampling for
     step 5's training data -- both still open, and this session's grounded numbers
     are now direct evidence for why they matter, not just an a priori architecture
     concern.
   - **Superseded within the same session**: `world_model.py` (step 2) was
     independently scaled up per plans.md item #1 -- widened CNN encoder
     (~210K -> ~1.6M params) and, more importantly, the predictor replaced with
     a 2-layer GRU (`z_{t+1} = z_t + readout(h_t)`, `hidden_dim=384`) instead of
     the single-step Markov MLP, so it now accumulates context across a rollout
     instead of recomputing from scratch every step. This makes every local
     checkpoint trained above (`world_model.pt` epoch 36, and by extension the
     `high_level_world_model.pt` retrained against it) **structurally
     incompatible** with the current code -- `load_world_model()` now requires a
     `num_layers` checkpoint key that old checkpoints don't have, so loading one
     raises `KeyError` rather than silently misloading. `cem_planner.py` was
     updated in lockstep: `rollout_costs`/`cem_plan` now thread the GRU's hidden
     state through each rollout step internally (callers unaffected -- the
     `hidden` state never crosses the `cem_plan`/`rollout_costs` boundary). Every
     other file (`hierarchical_planner.py`, `eval_planner_sim.py`,
     `evaluate_hierarchical.py`, both `visualize_*.py`) only ever reaches the
     low-level predictor through `cem_plan`, never calling it directly, so none
     of them needed changes -- verified by grepping every `predictor(` call site
     in the project. Practical upshot: this session's step-5/6/7 numbers above
     are now stale (measured against the pre-scale-up architecture) and will
     need to be re-measured after a full retrain on the new architecture; local
     CPU retraining of the widened model is why the next step is Colab, not a
     local rerun.
   - Synced `HWM-01.ipynb`'s `%%writefile` cells for `world_model.py`,
     `cem_planner.py`, and `generate_synthetic_pusht_episodes.py` (the last one
     had been out of sync since 2026-08-15's circular-import fix -- the notebook
     was still writing the pre-fix version, which would have silently turned the
     block-pose aux loss into a no-op on a fresh Colab run via `world_model.py`'s
     `except ImportError` swallowing it, with no error to notice). Also hardened
     the three training cells' checkpoint-skip logic: it used to be a bare
     `os.path.exists()` check, which (a) would crash on a pre-scale-up
     `checkpoints.zip` upload (missing `num_layers` etc. -- `KeyError` in a
     downstream cell instead of a clear retrain message) and (b) never caught
     the exact stale-pairing bug diagnosed above (high-level checkpoint present
     but fit to an older low-level encoder). Replaced with a
     `_checkpoint_is_current()` check per training cell that (1) validates the
     checkpoint has every key the current loader expects, and (2), for the
     high-level world model specifically, also checks it isn't older than
     `world_model.pt`/`action_encoder.pt` -- both failure modes now print a
     clear reason and retrain automatically instead of crashing or silently
     reusing a mismatched checkpoint. Verified with `nbformat.validate()` and by
     re-extracting every `%%writefile` cell and diffing + `ast.parse()`-ing it
     against the current on-disk file.

4. 2026-08-19 -- log_wm.txt diagnostics for the 40-epoch Colab GRU-predictor run
   (entry #3's scale-up): checkpoint sync check + val-loader shuffle fix.

   - Checkpoint sync check: `checkpoints/world_model.pt` on disk was still the
     pre-scale-up epoch-36 checkpoint (994KB, no `num_layers` key, dated
     2026-08-16) even though `log_wm.txt` showed a completed 40-epoch run of
     the new GRU-predictor architecture (encoder=1.57M, predictor=1.58M
     params; `Using device: cuda` -- this machine has no CUDA, confirming the
     run was Colab-side). Would have `KeyError`'d in `cem_planner.py`'s
     `load_world_model()` (`ckpt["num_layers"]`) on the next planning run.
     Just a copy-back-from-Colab step that hadn't happened yet, not a code
     bug -- fixed by copying the checkpoint in; verified it now loads with
     `epoch=40`, 12.6MB, matching param counts.
   - Diagnosed the odd train/val total-loss shape in `log_wm.txt` (train total
     smoothly -> ~2, val total noisy and rising to ~15-18): not overfitting.
     `variance_loss`/`covariance_loss` (`world_model.py`'s `compute_loss`) are
     computed per-batch on `z_flat`, i.e. they measure representation
     diversity *within whatever's in the current batch*, weighted 25x/1x into
     total. `val_loader` had `shuffle=False`, and `PushTWindowDataset`'s index
     is built episode-by-episode with `stride=4, window_len=16` (12/16 frames
     shared between adjacent windows) -- so every val batch was ~64
     heavily-overlapping crops of only 2-3 episodes, vs. train's shuffled
     batches drawing from ~185 episodes. That mechanically inflates var+cov
     for val regardless of encoder quality. Confirmed by elimination: val inv
     (0.0132 at epoch 40) and block pos_err/angle_err (steadily 57.6px/84deg
     -> ~15px/6deg over the 40 epochs) never showed a matching degradation --
     only the batch-composition-sensitive var/cov terms did. Aux is also
     always exactly 0 in val total (real `PushTEpisodes` has no block-pose
     ground truth, only the synthetic mix that feeds train does), so
     train/val totals were never strictly comparable to begin with, even
     before the shuffle issue.
   - Fix (`world_model.py`): `val_loader` now built with `shuffle=True` and a
     seeded `torch.Generator(seed=0)` (batch composition as diverse as
     train's, but still reproducible run-to-run). Also extended the
     per-epoch log line to print val `var`/`cov`/`aux` alongside `inv`/`std`
     (previously only `inv`/`std` were logged for val, which is exactly why
     the total's composition wasn't visible from the log alone) -- purely
     additive, both were already computed and returned by `_run_epoch`, just
     not printed. `synthetic_val_loader` (used only by `_eval_block_pose`,
     which sums over the whole loader with no batch-relative loss) was
     deliberately left `shuffle=False` -- order doesn't affect that metric.
   - Synced `HWM-01.ipynb`'s `%%writefile world_model.py` cell to match
     (training runs on Colab, so the notebook copy is what actually matters
     for the next run -- the exact same staleness pattern entry #3 already
     flagged once for this cell). Verified by re-extracting the cell body and
     diffing byte-for-byte against the on-disk file (identical) and
     `ast.parse()`-ing it.
   - Not done / still true: train and val total still aren't apples-to-apples
     even after this fix, since val's aux term is structurally always 0 (no
     synthetic-labeled data in the real val split). If a directly comparable
     val total is ever wanted, the synthetic val split would need mixing into
     `val_loader` the same way it's mixed into `train_loader` -- not done
     here, out of scope for a keep-it-simple pass and not currently blocking
     anything since `pos_err`/`angle_err`/`inv` are the metrics actually being
     watched.

5. 2026-08-19 (cont'd) -- wired `block_pose_head` into `eval_planner_sim.py` /
   `visualize_planner.py`; grounded contact-task comparison.

   - Trigger: visual check of `visualize_planner.py`'s closed-loop rollout showed
     the agent mostly repositioning itself without ever touching the T.
   - Diagnosed two separate causes, not one:
     1. `eval_planner_sim.py`'s `make_goal()` samples goal snippets blind to block
        contact -- at `k_goal=8` from a random start, most goals never involve
        contact at all (already flagged in the step-3 section). Confirmed directly
        on the existing `graphs/planner_rollout_seed53_h8.gif`/`.png`: both the
        agent's start and goal positions are far from the block, and the block
        never moves for either method. No planner change fixes this -- it's a
        property of the sampled task, not a planner failure.
     2. `cem_planner.py`'s block-pose-weighted cost term (`rollout_costs`'
        `block_pose_head` param, added in entry #3) was only ever exercised by
        `cem_planner.py`'s own `__main__` smoke test.
        `eval_planner_sim.py`'s `make_cem_closed_loop_action_fn`/
        `make_cem_open_loop_action_fn` (and therefore `visualize_planner.py`,
        which is built on them) called `cem_plan` without it, so the block term
        was a silent no-op on every grounded/visualized run -- exactly the "not
        yet wired into `eval_planner_sim.py`" gap entry #3 already named.
   - Fix: threaded `block_pose_head` through `eval_planner_sim.py`'s
     `make_cem_closed_loop_action_fn`, `make_cem_open_loop_action_fn`,
     `evaluate_task`, and `main()` (loads it via `load_block_pose_head()`), and
     through `visualize_planner.py`'s `run_one_visualization`/`main()` the same
     way. Backward compatible -- defaults to `None` everywhere, identical to prior
     behavior when omitted.
   - Verification on the existing demo task (seed=53, h=8): unchanged after the
     fix, confirming this specific task is a cause-1 case, not a cause-2 case --
     its goal snippet never involved block contact, so there was nothing for the
     new cost term to change.
   - Found 42/200 seeds (same `k_goal=8` sampling as `eval_planner_sim.py`) whose
     goal snippet moves the block >15px. Ran `cem_closed` on all 42, WITH vs
     WITHOUT `block_pose_head`, real gym-pusht physics:
     ```
                           agent_err_med  block_err_med  angle_err_med  succ%
     WITHOUT block cost         58.6px        29.3px        16.6deg     48%
     WITH block cost            28.0px        28.3px        12.4deg     50%
     ```
     Paired: the block cost improves `block_pos_err` on only 19/42 (45%) of
     contact tasks -- a real but weak/mixed effect, not a fix for the underlying
     wandering behavior. Agent-position error dropped substantially (58.6px ->
     28.0px) as a side effect, but block-position accuracy itself barely moved
     and win rate is below chance.
   - Read: wiring in the existing block-pose cost was necessary (it was a
     straight no-op bug before this) but is not sufficient on its own. Consistent
     with two already-flagged, still-open caveats: (a) `w_block=5.0` has never
     been tuned against grounded block-pos/angle error, only carried over from
     `world_model.py`'s `AUX_COEFF` by convention; (b) the block-pose aux loss
     only ever supervised the encoder's still-frame latent (`z_target`), never
     the Predictor's imagined rollout (`z_pred`) -- so the cost term CEM
     optimizes against during planning is scored through a predictor whose
     block-position predictions were never directly supervised, capping how much
     signal the term can provide regardless of weight tuning.
   - Saved a genuine contact demo for reference:
     `graphs/planner_rollout_seed13_h8.gif` / `planner_diagnostic_seed13_h8.png`
     (agent starts already in contact with the block; CEM converges cleanly,
     latent dist 97 -> ~1). `graphs/planner_rollout_seed53_h8.gif` (the script's
     hardcoded default seed) remains a non-contact case and should not be read as
     representative of contact behavior.
   - Not yet done: tune `w_block` against synthetic ground truth (real-demo goals
     only give the head's own readout as a target, which is circular -- flagged
     already in entry #2); mirror the block-pose aux loss onto `z_pred` (entry
     #2's original item (3), still open); bias `visualize_planner.py`'s goal
     sampling toward contact snippets (e.g. via `synthetic_pusht`) if a
     contact-representative default demo is wanted instead of ad hoc seed search.

6. 2026-08-19 (cont'd) -- closed entry #2/#5's last open item: mirrored the aux
   block-pose loss onto `z_pred` (the Predictor's imagined rollout), not just
   `z_target` (the still frame).

   - The gap: `compute_loss` only ever ran `block_pose_head` on `z_target`, so
     the dynamics model (`Predictor`) never got a direct gradient tying a
     specific action to a correct block-pose outcome -- only indirect pressure
     via whole-latent MSE (`inv`). Flagged in entry #2, re-flagged in entry #5,
     never implemented until now.
   - Fix (`world_model.py`, `compute_loss`): added a second term, `aux_roll`,
     that runs the *same* `block_pose_head` instance (no second head) on
     `z_pred` (not detached, so gradient flows back through the Predictor),
     compared against `block_pos[:, 1:]`/`block_sincos[:, 1:]`/
     `has_block_label[:, 1:]` -- the one-frame shift because `z_pred[:, t]`
     predicts `z_target[:, t+1]`. `aux` is now `aux_still + aux_roll`; both
     terms plus the original combined `aux` are all logged in `stats` (kept
     `aux` for backward compat with `total`'s composition). Masking is
     unchanged -- real-only batches (`has_block_label` all zero) still give
     `aux_roll = 0`, identical to the original real-data-only behavior.
   - Added `_eval_block_pose_rollout`, a diagnostic paralleling
     `_eval_block_pose` but reading `block_pose_head` off a real multi-step
     `Predictor` rollout (via the same `rollout()` used in training) instead of
     `encoder(images)` directly, compared against true block pose one frame
     ahead at each step -- the number that actually reflects whether `aux_roll`
     closed the gap, not just whether the loss went down. Wired into `main()`'s
     per-epoch log alongside the existing still-frame `block(val,synthetic)`
     diagnostic, printed as `block_rollout(val,synthetic)`.
   - Smoke test (isolated from `checkpoints/`, small subsets: 30 real + 30
     synthetic train episodes / 6 real + 8 synthetic val episodes, 8 epochs,
     local CPU, fresh from-scratch encoder/predictor/head): `aux_roll` decreased
     monotonically, 1.4991 -> 1.1476 -> 1.0824 -> 1.0647 -> 1.0494 -> 0.9963 ->
     0.9722 -> 0.9564, tracking `aux_still`'s decrease (1.4715 -> ... -> 0.9873)
     rather than fighting it. New rollout diagnostic `block_rollout(val,
     synthetic)` pos_err dropped 201.0px -> 74.8px over the same 8 epochs
     (still-frame `block(val,synthetic)` pos_err: 200.9px -> 101.0px) --
     directional evidence the rollout supervision is doing real work, not
     just adding a redundant loss term.
   - Stability check: ran a control (identical seed/data/model init, old
     still-frame-only loss, no `aux_roll` term at all) side by side. `inv`
     (train, control vs. fix): 0.1239->0.0944 vs. 0.0961->0.1110, both stable
     in the same ~0.09-0.13 band. `var`: 0.6462->0.2764 vs. 0.7954->0.2912,
     near-identical decreasing trend. `cov`: 0.8713->3.4010 vs.
     0.1328->3.1225 -- the rising `cov` trend (already flagged in entry #4 as
     batch-composition-sensitive, and expected here given this smoke test's
     tiny episode subset) shows up **with or without** the new term, at
     matching magnitude by epoch 8 -- confirming `aux_roll` isn't what's
     driving it. Read: the fix doesn't destabilize `inv`/`var`/`cov`.
   - Synced `HWM-01.ipynb`'s `%%writefile world_model.py` cell to match
     (training runs on Colab, so this is the copy that actually matters for
     the next run -- the same staleness pattern entries #3/#4 already flagged
     for this exact cell). Verified byte-for-byte against the on-disk file
     and `ast.parse()`-clean; `nbformat.validate()` passes.
   - Not yet done: full-scale validation (Colab, real epoch-40 dataset size)
     -- this was a local CPU go/no-go smoke test only, per the same gate
     pattern as entry #1. `checkpoints/world_model.pt` was not touched (smoke
     test used fresh from-scratch models in an isolated script, never wrote to
     `checkpoints/`), so the currently-checkpointed model still has no rollout
     block-pose supervision -- a real retrain is needed before this shows up
     in `cem_planner.py`'s block-pose-weighted cost term downstream. `w_block`
     retuning (entry #2/#5) is also still open.

7. 2026-08-19 (cont'd) -- entry #6's deferred item: full Colab-scale validation
   of the `aux_roll` fix (`log_wm.txt`, 50 epochs, GPU, full dataset: 65,925
   train / 539 val windows).

   - Checkpoint sync check (the exact failure mode entry #4 caught once
     already): `checkpoints/world_model.pt` on disk is fresh (2026-08-19
     18:46, 12.6MB), `epoch=50`, has all current keys including `num_layers`
     -- correctly synced this time, no fix needed.
   - `log_wm.txt` actually contains two runs back to back: lines 1-45 are the
     *old* pre-`aux_roll` 40-epoch run (no `still`/`roll` split, no
     `block_rollout` diagnostic -- this is the same run entry #4 already
     analyzed), lines 52-106 are the new 50-epoch run with the fix. Read only
     the second run below.
   - `aux_roll` converges cleanly at scale: train 0.9552 (epoch 1) -> 0.0416
     (epoch 50), tracking `aux_still`'s decline (0.9725 -> 0.0296) in lockstep
     rather than competing with it -- matches the local smoke test's read
     (entry #6) that the two terms cooperate, not fight.
   - `inv`/`var`/`cov` stayed stable through all 50 epochs, no destabilization
     at scale: `var` -> ~0.008 (std settles at ~1.03, essentially exactly the
     VICReg gamma=1 target), `cov` stabilizes in the 1.2-1.4 band from ~epoch
     20 onward instead of growing unbounded, `inv` settles to ~0.03 train /
     ~0.013-0.02 val with the same batch-composition noise on val already
     characterized in entry #4 (not new).
   - New `block_rollout(val,synthetic)` diagnostic is the actual confirmation
     the crystal-ball gap closed, not just that the loss went down: pos_err
     50.4px -> 20.5px (best ~18.8px around epoch 49), angle_err 47.2deg ->
     9.7deg (best ~9.3deg epoch 37) -- the Predictor's own imagined rollout,
     never supervised before this fix, now recovers block pose with real
     accuracy. Sits a bit above the still-frame `block(val,synthetic)`
     diagnostic at convergence (14.9px / 5.5deg) -- expected, rollout error
     compounds encoder+predictor error over up to 15 steps vs. still-frame
     testing the encoder alone, not a red flag.
   - Still-frame diagnostic itself wasn't hurt by adding the rollout term:
     51.1px -> 14.9px / 44.9deg -> 5.5deg, in the same range as the pre-fix
     run's epoch-40 numbers (16.4px / 5.7deg per entry #4) -- the still-frame
     supervision is doing the same job as before, the rollout term is
     additive, not a tradeoff.
   - Read: this is a genuine PASS at full scale, not just the small smoke
     test -- `aux_roll` decreases, doesn't destabilize the other loss terms,
     and (new information the smoke test's tiny val set couldn't show
     cleanly) the rollout diagnostic itself lands in a believably-converged
     ~19-20px / ~9-10deg range rather than plateauing early or blowing up.
   - Not yet done: this only checks that the *dynamics model* now represents
     block pose through rollout -- it doesn't yet tell us whether
     `cem_planner.py`'s block-pose-weighted cost term (which reads
     `block_pose_head` off exactly this kind of rollout during planning)
     actually plans better as a result. That's a grounded closed-loop
     question (`eval_planner_sim.py` / `evaluate_hierarchical.py`), same
     category of gap entry #5 already flagged for the cost term itself, and
     not run here. `w_block` retuning against this now-more-trustworthy
     rollout signal (entry #2/#5) is also still open, and arguably more
     worth doing now that the rollout head it would be tuned against is
     actually trained.

8. 2026-08-19 (cont'd) -- entry #7's remaining open question, answered:
   grounded closed-loop check of whether `cem_planner.py`'s block-pose-weighted
   CEM cost term plans measurably better against the new `aux_roll`-trained
   checkpoint than it did against the old one (entry #5).

   - Method: same as entry #5, run against the new checkpoint instead --
     scan 200 random-start tasks (`sample_start_state` + `make_goal`,
     `k_goal=8`, seed 0), keep only the ones where the goal snippet moves the
     block >15px (contact tasks), run `cem_closed` (`eval_planner_sim.py`'s
     `make_cem_closed_loop_action_fn`) WITH vs WITHOUT `block_pose_head`
     paired on each, real gym-pusht physics. Ad hoc script, not committed
     (same as entry #5's).
   - Couldn't get a strictly paired old-vs-new-checkpoint comparison: the
     pre-`aux_roll` checkpoint entry #5 tested against is gone (overwritten
     by the new upload), and the only backup on disk (`checkpoints.zip`,
     frozen 2026-08-15) predates the GRU-predictor scale-up entirely (no
     `num_layers` key, old MLP predictor) -- not a valid stand-in, since
     loading it would conflate the scale-up with the aux_roll fix. Comparison
     below is against entry #5's recorded numbers (same method, same
     thresholds, different specific sampled tasks -- 51/200 contact seeds
     found this time vs. 42/200 before, expected since neither scan script
     was saved byte-for-byte identical). Directional, not strictly paired
     across checkpoints; the WITH-vs-WITHOUT comparison *within* the new
     checkpoint's own 51-task set is the clean paired part.
   - Results:
     ```
                           agent_err_med  block_err_med  angle_err_med  succ%
     OLD ckpt, WITHOUT           58.6px        29.3px        16.6deg    48%
     OLD ckpt, WITH              28.0px        28.3px        12.4deg    50%
     NEW ckpt, WITHOUT           11.0px        24.0px         9.7deg    65%
     NEW ckpt, WITH               8.1px        23.0px         9.6deg    63%
     ```
     Paired win rate (block cost improves `block_pos_err`): old ckpt 19/42
     (45%), new ckpt 19/51 (37%) -- both below chance, new ckpt if anything
     slightly worse.
   - Read: **the aux_roll fix made the block_pose_head itself more accurate
     when read off rollout latents (entry #7's diagnostic), but that hasn't
     translated into the CEM block-pose cost term producing better plans.**
     Every metric improved substantially from old ckpt to new ckpt --
     including `agent_err_med` and `block_err_med` **WITHOUT** the block cost
     term at all (58.6->11.0px agent, 29.3->24.0px block) -- which means the
     improvement is coming from the retrained dynamics model being generally
     better (more epochs, wider training run, and/or the aux_roll fix's
     effect on the *shared* latent representation, not the explicit cost
     term), not from the block-weighted cost term specifically. The cost
     term's own marginal contribution (WITH vs WITHOUT, same checkpoint) is
     unchanged in character: modest agent_err improvement as a side effect
     (same pattern as entry #5 flagged), block_pos_err barely moves either
     way, and paired win rate stays below the 50% chance line on both
     checkpoints.
   - Plausible explanation, not yet verified: on the new checkpoint the raw
     full-latent CEM cost alone already reaches 65% block-success and 24px
     median block error -- close enough to what the block-weighted term
     achieves (23px, 63%) that there may just be little headroom left for an
     explicit block term to add on top of an already block-pose-aware latent,
     at the current `w_block=5.0` (never tuned, per entry #2/#5's open item).
     Untested alternative: a higher `w_block` might reveal a real effect that
     5.0 is too weak to show at this sample size -- not tried here.
   - Bottom line for next session: don't read entry #7's training-side PASS
     as implying the planner-side problem is fixed too -- it isn't, on this
     evidence. If block-pushing behavior is the actual goal, the next honest
     step is either (a) tune `w_block` properly against this new checkpoint
     (cheap, well-scoped, still open since entry #2) before concluding the
     cost term doesn't help, or (b) accept that CEM's raw-latent cost is
     already carrying most of the signal post-aux_roll-retrain and the
     explicit block term may not be worth its complexity -- neither decided
     here.

9. 2026-08-19 (cont'd) -- entry #8's option (a): grounded `w_block` sweep
   against the new checkpoint, to settle whether the cost term's weak showing
   was an undertuned weight (`w_block=5.0`, never validated, just carried over
   from `world_model.py`'s `AUX_COEFF` by convention since entry #3) or a real
   ceiling.

   - Not circular, confirmed before running: `eval_planner_sim.py`'s
     `state_error` scores against `read_true_state(env)` -- the real pymunk
     block position -- not `block_pose_head`'s own readout. The "circular"
     caveat in entries #2/#3/#5 was about a different, narrower situation
     (judging the head via its own prediction on real-demo goals that have no
     other ground truth); it doesn't apply to grounded-simulator tuning.
   - Method: same fixed 51-task contact set as entry #8 (identical scan,
     seed 0), same per-task CEM rng seed held fixed across every `w_block`
     value so the sweep is a fair paired comparison, not re-sampled noise.
     Swept `w_block` in {0, 1, 2, 5, 10, 20, 50, 100} -- two orders of
     magnitude around the untuned default, including 0 (= entry #8's
     WITHOUT case) as the reference row.
   - Results:
     ```
      w_block  agent_err_med  block_err_med  angle_err_med   succ%  win_vs_0
          0.0           11.0           24.0            9.7     65%        --
          1.0           11.3           22.0           10.5     69%       35%
          2.0            9.4           21.8           10.0     69%       35%
          5.0            8.1           23.0            9.6     63%       37%
         10.0           13.3           18.7            9.7     63%       31%
         20.0           11.1           21.1            7.3     67%       41%
         50.0           12.0           21.1            9.5     61%       37%
        100.0           13.3           21.1            7.3     69%       41%
     ```
   - Read: **no value in this range gives a robust win.** `win_vs_0` (fraction
     of contact tasks where `block_pos_err` improves over the no-block-cost
     baseline) stays in a tight 31-41% band across the entire two-orders-of-
     magnitude sweep, below the 50% chance line at *every single* weight
     tested, including 100 (20x the current default). `block_err_med` and
     `succ%` wobble within a range (18.7-24.0px, 61-69%) that reads as
     task-sampling noise (51 tasks, and `eval_planner_sim.py`'s own docstring
     already notes per-task difficulty varies a lot at these horizons) rather
     than a `w_block`-driven trend -- there's no monotonic direction in
     either direction as the weight increases 100x. The one metric that looks
     structured, `angle_err_med` dropping to ~7.3deg at `w_block` in {20, 100}
     vs ~9.5-10.5deg elsewhere, is intriguing but a single coincidence at two
     non-adjacent points in an otherwise-flat sweep is thin evidence for a
     real effect at n=51 -- flagged, not acted on.
   - Decision: **did not change `cem_planner.py`'s `W_BLOCK_DEFAULT` (stays
     5.0)** -- nothing in the sweep clears the bar for "this value is better,"
     and moving to a different untested-elsewhere value on the strength of
     noise would be worse than leaving the honest default in place.
   - This settles entry #8's open fork in favor of option (b): the
     block-pose-weighted CEM cost term's weak showing was not an artifact of
     an undertuned weight -- a 100x sweep found no weight that reliably beats
     disabling it. Combined with entry #8's finding that the *raw* latent
     cost's own numbers improved substantially post-`aux_roll`-retrain even
     with the term off, the more likely explanation is that the retrained
     encoder/predictor's shared latent already carries enough block-pose
     signal for the plain full-latent MSE cost to exploit it implicitly, at
     least at the `k_goal=8` horizon and contact-task distribution tested
     here -- leaving little for an explicit, separately-weighted term to add.
   - Not yet done: this was only tested at `k_goal=8` (single horizon, same
     as entries #5/#8) -- longer horizons (`k_goal=12`+, closer to
     `evaluate_hierarchical.py`'s d=20/30/40) might behave differently, since
     compounding rollout error grows with horizon and could change how much
     the explicit block term matters relative to the raw latent term. Also
     untested: whether the same null result holds for `hierarchical_planner.py`'s
     macro-action planner, which has its own separate block-pose-cost
     question never investigated.

10. 2026-08-20 -- diagnosed a suspected "CEM isn't replanning" bug (turned out
    not to be one) + a real, separate gap in `visualize_planner.py`.

    - Trigger: "CEM given a horizon of 4/6/8 moves toward a point and then
      stops" -- asked to determine whether (1) the receding-horizon/MPC loop
      is missing (plan once, never re-run CEM), or (2) CEM itself can't
      produce useful candidate plans. Diagnosis-only pass, no code changes
      yet at this stage per explicit instruction.
    - Traced every call site (`grep` across `cem_planner.py`,
      `eval_planner_sim.py`, `visualize_planner.py`, `evaluate_hierarchical.py`,
      `hierarchical_planner.py`, `visualize_hierarchical_planner.py`):
      `cem_planner.py`'s `cem_plan()` is single-shot by design, with zero loop
      of its own -- replanning is entirely the caller's responsibility.
      `eval_planner_sim.py`'s `make_cem_closed_loop_action_fn` is the only
      wrapper that replans (re-encodes the true current image and calls
      `cem_plan` fresh every step, shrinking horizon toward the goal); its
      sibling `make_cem_open_loop_action_fn` plans once and executes blind
      (used only as an intentional ablation inside `eval_planner_sim.py`'s
      own `evaluate_task`, not wired into any visualization). Every
      user-facing driver (`visualize_planner.py`, `evaluate_hierarchical.py`'s
      `cem_flat`, `visualize_hierarchical_planner.py`, and
      `hierarchical_planner.py`'s low-level replan) already uses the
      replanning wrapper.
    - Verified empirically, not just by reading the code: instrumented
      `make_cem_closed_loop_action_fn`'s exact logic to log per-step horizon,
      planned action magnitude, and CEM's iteration-by-iteration cost curve.
      Confirmed the horizon genuinely shrinks (8->7->6->...->1) and the
      resulting plan genuinely differs step to step (e.g. planned deltas
      88.96 -> 22.27 -> 25.12 -> 10.55 -> 7.26 -> 10.76 -> 4.01 -> 4.39px on
      one task) -- not a cached/stale plan repeating.
    - Ran 5 seeds through both closed-loop and a forced genuine open-loop
      (same tasks, same CEM seeds, only differing in whether replanning
      happens) for direct contrast. Closed-loop converged cleanly on 4/5
      (final `agent_err` 5-9px, latent distance dropping to ~0 within the
      first 2-3 of the short 4-8-step horizon and staying there -- exactly
      the "moves then stops" signature, but as *successful convergence*, not
      failure). Forced open-loop was clearly worse on every task closed-loop
      solved (agent_err 205px vs 5px, 44px vs 9px, 16px vs 6px, 122px vs
      8px) -- concrete evidence of what a genuinely missing MPC loop looks
      like, and confirmation it's not what the wired-up scripts do. One seed
      (of 5) failed to converge even with correct closed-loop replanning
      (latent distance stayed ~96-101 throughout) -- a real but minority
      case, flagged not chased further here.
    - Read at that point: neither hypothesis as originally framed -- the loop
      exists and works, and CEM successfully converges on most sampled
      tasks; "stops" was the expected signature of reaching the goal early
      within a short, fixed-length episode.
    - Follow-up from the user: **"I still only see 8 moves in the gifs and
      pngs"** -- this reframed the actual complaint. Root cause:
      `visualize_planner.py`'s episode length was hard-tied to `k_goal`
      (`run_trajectory(..., k_goal, record=True)`), and `main()` had zero CLI
      argument parsing -- `python3 visualize_planner.py` always ran exactly
      the hardcoded `k_goal=8`/`seed=47` regardless of what the user wanted
      to see, with no way to look past the point where CEM converges (which
      the diagnosis above showed happens well before the episode ends on
      most tasks).
    - Fix (`visualize_planner.py`, not `cem_planner.py` -- the planner itself
      was never the problem): added `--k-goal`/`--seed`/`--extra-steps` CLI
      args (matching `generate_synthetic_pusht_episodes.py`'s argparse
      convention). `extra_steps` keeps executing and rendering past `k_goal`
      on the same fixed goal (`run_steps = k_goal + extra_steps` passed to
      `run_trajectory`) while `k_goal` itself still defines the goal snippet
      and CEM's replan-horizon schedule unchanged -- `make_cem_closed_loop_action_fn`
      already floors its horizon at 1 once `i >= k_goal`, so no change was
      needed there. `compose_frame`'s step counter and `plot_diagnostic`'s
      x-axis/legend now show total rendered steps with a `k_goal` marker line,
      instead of a "step i/k_goal" label that would misleadingly read
      "step 15/8" once extended. Backward compatible: `extra_steps` defaults
      to 0, filenames keep their old `_h{k_goal}` form when it's 0 and only
      grow a `_x{extra_steps}` suffix otherwise, so the specific existing
      demo GIFs entry #5 references (`seed53_h8`, `seed13_h8`) are unaffected.
    - Verified: ran with `--extra-steps 8` on seed 47 -- GIF/plot now show 16
      real steps (confirmed via PIL frame count, not just trusting the save
      call), diagnostic plot's latent-distance curve visibly drops to ~0
      by step 7 and holds flat through step 16 past the new `k_goal=8`
      marker line -- directly visualizing the convergence-then-hold pattern
      found in the diagnosis above, instead of requiring it to be taken on
      faith from a cut-off plot. Re-ran with no args afterward to confirm
      the default (no flags) path still reproduces the original filenames
      and 8-step behavior exactly.
    - Not done: the one non-converging seed found during diagnosis wasn't
      investigated further (unclear yet whether it's a real CEM/cost/sampling
      gap on harder tasks, or just a hard/unlucky specific task) -- worth a
      closer look if "some tasks just don't converge" turns out to be common
      rather than a one-off at n=5.

11. 2026-08-20 (cont'd) -- **the stale high-level/low-level checkpoint pairing
    bug from entry #3 recurred**, silently, and broke the hierarchical planner
    completely. Diagnosed and fixed (step 5 retrain).

    - Symptom (user-reported, `graphs/hierarchical_diagnostic_seed13_h30.png`,
      seed=13 k_goal=30): flat CEM's latent distance-to-goal dropped normally
      (~85 -> ~38 over 30 steps), but hierarchical flatlined ~90-98,
      statistically indistinguishable from the random-walk baseline, agent
      barely leaving its start position. Critically, the *hierarchical
      planner's own proposed subgoal* was frequently farther from the true
      goal (~104-121) than the agent's current position already was (~90-105)
      -- i.e. the low level was faithfully chasing a target actively worse
      than standing still, which correctly localized the bug upstream of the
      low-level planner.
    - Root cause, confirmed: `checkpoints/world_model.pt` was replaced
      2026-08-19 18:46 by the aux_roll epoch-50 retrain (entry #7), but
      `checkpoints/high_level_world_model.pt` was still the 2026-08-17 20:55
      file, fit against the *previous* encoder's latent geometry. Since a
      from-scratch VICReg retrain produces an arbitrarily different latent
      coordinate system, the high-level MLP was operating in a foreign space.
      **This is the exact bug entry #3 already caught and fixed once** --
      it recurred because nothing prevents it (see below).
    - Why the entry-#3 guard didn't catch it: `_checkpoint_is_current()`
      exists **only in `HWM-01.ipynb`'s Colab training cells** (cells 43/52/54),
      not in any `.py` file. Local planning/eval runs reach the checkpoint
      through `high_level_world_model.py`'s `load_high_level_predictor()`,
      which does zero validation. The high-level checkpoint also stores no
      dependency fingerprint at all (`predictor`, `latent_dim`, `macro_dim`,
      `hidden_dim`, `epoch` -- nothing identifying the world model it was fit
      to), so a loader-side guard has nothing to check against even in
      principle.
    - Measured effect before the fix (scoring the on-disk high-level predictor
      against the *current* encoder's latents on the real val waypoint set --
      the same eval `high_level_world_model.py`'s own `_run_epoch` runs):
      ```
                                  BEFORE (stale)   AFTER (retrained)
        high-level val_mse            1.3620            0.1844
        no-motion baseline            0.6385            0.6385
        shuffled-macro mse            1.3684            0.5346
        zero-macro mse                0.8706            0.4721
      ```
      Before: 2.1x **worse** than simply predicting "nothing moves," and
      own-macro ~= shuffled-macro (1.3620 vs 1.3684), meaning macro
      conditioning carried literally zero information in the current latent
      space -- a zero macro even beat the true one. After: 3.5x better than
      no-motion, own-vs-shuffled ratio 0.34 (2.9x), real conditioning
      restored. (Absolute scale isn't comparable to entry #3's 0.0575/0.168
      because the new encoder's latent std is ~1.03 vs the old one's, which
      inflates every squared distance by ~3.8x; the *ratio* to the no-motion
      baseline, 0.29 now vs 0.34 then, is the apples-to-apples number and is
      slightly better.)
    - The high-level CEM search machinery itself was never broken -- worth
      recording, since it was the natural second suspect. Instrumented its
      internal best-cost history across 3 seeds on the symptomatic task: it
      decreased smoothly and consistently both before and after the fix, so
      sampling, `[-1,1]` clipping, macro_mean/macro_std seeding, and elite
      refitting are all wired correctly. It was faithfully optimizing a
      broken model. What changed is *what it converges to*, on the exact
      seed=13/k_goal=30 task (`dist(z_start, z_goal)` = 83.2 = the
      "do nothing" reference):
      ```
                                      BEFORE        AFTER
        CEM internal best cost      97 -> 90      27 -> 24
        imagined final-hop dist       ~73           ~15
        hop-1 subgoal dist to goal   88.6-92.8    70.1-73.3
        (do-nothing reference)        83.2          83.2
      ```
      Before, the subgoal handed to the low level was *worse than standing
      still* (88.6-92.8 > 83.2) -- exactly the user-identified pathology.
      After, it is genuinely closer (70.1-73.3 < 83.2).
    - Fix applied: retrained step 5 only -- `python3 high_level_world_model.py`
      (30 epochs, CPU, ~4.5 min). val_mse 0.4223 -> 0.1844 monotonically,
      no-motion baseline 0.6385; built-in macro-conditioning smoke test
      passed (own=0.1612 vs shuffled=0.4937 vs zero-macro=0.3709).
      `action_encoder.pt` deliberately NOT retrained -- it never touches the
      image encoder (GRU over raw actions + start_state only), so it's
      encoder-agnostic by construction, same reasoning as entry #3.
      Stale checkpoint backed up outside the repo before overwriting.
    - Grounded re-run of the user's exact diagnostic
      (`python3 visualize_hierarchical_planner.py`, defaults are already
      seed=13/k_goal=30; pre-fix PNG backed up first for comparison):
      hierarchical's latent-distance curve now genuinely descends
      (84 -> ~62, dipping to ~45 near step 27) and is clearly separated from
      random walk (which stays 84-93) instead of overlapping it; the subgoal
      trace now sits consistently *below* the agent's own distance-to-goal
      rather than above it. **The reported pathology is fixed.**
    - **Honest caveat -- this did NOT make hierarchy beat flat.** Same
      grounded run: hierarchical final agent error 86.5px vs flat CEM 27.0px
      (random walk 124.5px). Hierarchical's curve is also visibly noisy,
      oscillating back up to ~62 by step 30 after reaching ~45, with a
      correspondingly jagged subgoal trace -- suggesting subgoal instability
      between replans. So the fix restored the hierarchy from "broken,
      indistinguishable from random" to "works, still loses to flat," which
      is exactly where entry #3's grounded eval already left it (flat beat
      hierarchical ~12-17x on agent error there). The deeper
      hierarchy-underperforms-flat problem is pre-existing and untouched by
      this fix; entry #3's proposed causes (one-shot MLP high-level predictor
      asked to imagine 15 steps of contact physics in a single forward pass;
      uniformly-sampled rather than contact-biased waypoint chunks) remain
      the standing hypotheses and remain unaddressed.
    - Not done, deliberately (user asked for the immediate fix first): the
      durable guard. Recommended and still open -- store a fingerprint of
      `world_model.pt` (mtime+size, or a state-dict hash) inside the
      high-level checkpoint at save time, and have
      `load_high_level_predictor()` refuse loudly on mismatch, moving the
      guard out of the notebook and into the loader every consumer actually
      goes through. **This bug class has now cost three separate sessions
      (entries #3, #4, and this one); it will recur again on the next
      low-level retrain until the loader-side check exists.**
    - Also now stale as a result: every hierarchical number in entries #3 and
      #8 was measured either pre-scale-up or against the broken pairing.
      `evaluate_hierarchical.py`'s full grounded flat-vs-hierarchical table
      (15 tasks x d=20/30/40) has NOT been re-run against the freshly-paired
      models -- the single seed=13 task above is one data point, not a
      statistical result.

12. 2026-08-20 (cont'd) -- quantified WHY hierarchy still loses to flat after
    entry #11's pairing fix, refuted the obvious hypothesis, and applied the
    two cheapest fixes (longer high-level training + block-aware diagnostic).

    - **Refuted hypothesis: subgoal churn.** `make_hierarchical_closed_loop_action_fn`
      re-runs the high-level CEM from scratch with a fresh seed at every
      low-level step, executing only `low_plan["actions"][0]` before
      discarding the subgoal -- so "the low level is chasing a target that
      teleports away faster than it can approach" was the natural suspect
      (and would have been cheap to fix via subgoal commitment / a replan
      interval). Measured it directly on seed=13/k_goal=30:
      ```
        median subgoal churn per step   =  1.55   (how far the target moved)
        median agent progress per step  =  2.84   (how far the agent got)
        median gap to current subgoal   = 20.66
        churn/progress = 0.55x     churn/gap = 0.08x
      ```
      The subgoal moves *less* than the agent does, and each new subgoal is
      within 8% of the previous one. Subgoals are stable and consistent --
      **no churn, no thrashing.** The jagged subgoal trace in the diagnostic
      plot is largely a plotting artifact: these are *squared* distances, so
      a stable subgoal ~8.3 units from the goal shifting by ~1.2 units swings
      the plotted value between ~50 and ~91. Subgoal-commitment fixes are
      therefore ruled out, not deferred.
    - **Actual bottleneck, quantified: the subgoal is more than half model
      noise.** The high-level predictor's `val_mse=0.1844` is a per-element
      mean over 64 latent dims, so per-subgoal squared-L2 error is
      `0.1844 * 64 = 11.8` -- against a measured median subgoal-to-agent gap
      of `20.66`. **~57% of each subgoal's displacement is prediction error.**
      For scale, the low-level predictor's val `inv=0.0131` works out to
      `0.84`, about 14x tighter. The low level executes faithfully toward a
      target that is mostly noise, which explains both the inefficient-but-real
      progress (latent dist 84 -> 62 over 30 steps, vs flat CEM's 84 -> 37)
      and the imagination gap noted in entry #11 (high-level CEM believes it
      reaches 15 in three hops; grounded reality tops out ~45-62 -- classic
      model exploitation).
    - Fix 1 applied (`high_level_world_model.py`): **the 30-epoch default
      never converged** -- val_mse was still descending monotonically at the
      cutoff (`0.1994 -> 0.1996 -> 0.1925 -> 0.1886 -> 0.1897 -> 0.1844`).
      Default raised 30 -> 150 (both `main()`'s signature and the `--epochs`
      argparse default; the notebook's training cell invokes
      `!python3 high_level_world_model.py` with no arguments, so the default
      is what actually drives the Colab run). If val_mse reaches ~0.10, the
      subgoal error falls 11.8 -> 6.4, i.e. from 57% of the gap to ~31%.
      Deliberately a convergence experiment, not a claimed fix: it separates
      "undertrained" from "one-shot-MLP capacity limit," which is what
      decides whether entry #3's architecture change is actually necessary.
    - Fix 1b, **latent bug caught while raising the epoch count**: `main()`
      called `torch.save` unconditionally inside the epoch loop, so the LAST
      epoch always won. At 30 epochs with monotonic improvement, last == best
      and it was harmless; at 150 epochs overfitting becomes reachable and an
      unconditional save would leave a *worse* late epoch on disk than one
      already seen. Now checkpoints only on improved val_mse, prints
      `<- best, checkpointed` on those epochs, and reports the best epoch at
      the end. Related: `_macro_conditioning_smoke_test` ran against the
      final-epoch weights still in memory, which after this change are not
      necessarily the saved ones -- it now reloads the best checkpoint from
      disk first, so the smoke test validates the artifact that actually
      ships.
    - Fix 2 applied (`visualize_hierarchical_planner.py`): added a third
      diagnostic panel plotting **true block position error in px** over
      time for all three methods, with a dashed line at the 30px threshold
      that forms the block half of `evaluate_hierarchical.py`'s `succ%` gate,
      plus a summary table printing agent/block/angle error together instead
      of agent error alone. Motivated by the preceding discussion of what
      `agent_err` actually measures: it is
      `norm(final_agent_pos - goal_agent_pos)` -- pusher endpoint only,
      path-blind, and completely ignoring the T. Without this panel the two
      failure modes "pushed the block wrong" and "parked the pusher wrong"
      are indistinguishable in the visualization.
    - **Fix 2 immediately paid off -- and it complicates entry #11's read.**
      Regenerated seed=13/k_goal=30 with the new panel:
      ```
        method            agent_err   block_err   angle_err
        Hierarchical         86.5px     120.4px      2.1deg
        Flat CEM             27.0px     124.0px      4.4deg
        Random walk         124.5px     107.1px      8.9deg
      ```
      Block error starts ~121-124px and **never approaches the 30px success
      threshold for any method**; flat CEM's block-error curve is perfectly
      flat, i.e. it never touched the T at all. On the metric that actually
      corresponds to the task, random walk is nominally *best* (107.1px).
      So flat CEM's decisive-looking 27.0 vs 86.5 agent-error win on this
      task is a win at positioning the pusher, on a task where nobody solved
      the actual pushing problem. Same story on seed=8 (the file's default
      seed, changed by the user mid-session): block_err identical at 48.8px
      across all three methods, i.e. none of them moved the block at all.
      Both are the no-contact task category `eval_planner_sim.py`'s own
      docstring and entry #5 already warned about -- now visible at a glance
      rather than hidden behind an agent-position number.
    - Notebook sync (training runs on Colab, so this is the copy that
      matters): synced cells 23 (`high_level_world_model.py`) and 33
      (`visualize_hierarchical_planner.py`) for the above. **A full audit of
      every `%%writefile` cell against its on-disk file then found two more
      that were already stale and unrelated to this session's edits**: cell
      27 (`eval_planner_sim.py`, missing entry #5's `block_pose_head`
      threading) and cell 31 (`visualize_planner.py`, missing entry #10's
      `--extra-steps`/argparse work -- my own miss in that entry). All four
      synced; verified all 11 writefile cells now match disk byte-for-byte
      and `ast.parse()` clean, `nbformat.validate()` passes. Worth noting the
      audit-all-cells check took seconds and caught two silent regressions --
      it should be the default after any `.py` edit, not a per-file
      afterthought.
    - Not done / next: the 150-epoch run itself (user is running it on
      Colab). Once it lands, the read is straightforward -- if val_mse drops
      substantially below 0.1844 the bottleneck was undertraining; if it
      plateaus near 0.18 the one-shot MLP is genuinely capacity-limited and
      entry #3's autoregressive/step-through high-level predictor plus
      contact-biased `PushTWaypointDataset` sampling become the necessary
      next step. Also still open and now clearly more important than the
      flat-vs-hierarchical margin itself: **both diagnostic seeds tested here
      are no-block-contact tasks**, so neither planner is being asked to push
      anything -- `visualize_hierarchical_planner.py`/`eval_planner_sim.py`
      goal sampling should be biased toward contact snippets before much more
      is concluded from single-task visualizations (the same fix entry #5
      flagged for `visualize_planner.py` and never did).

13. 2026-08-20 (cont'd) -- Colab `AttributeError: 'Space' object has no
    attribute 'add_collision_handler'` in `evaluate_hierarchical.py`: the
    `pymunk<7` pin was real but scattered, and the one path that mattered
    had no pin at all.

    - Symptom: `evaluate_hierarchical.py` crashed on Colab inside
      `env.reset()` -> `PushTEnv._setup()` ->
      `self.space.add_collision_handler(0, 0)`. That API was **removed in
      pymunk 7**; `gym_pusht` still calls it, so any unpinned install (which
      resolves to 7.x) breaks every simulator-touching cell.
    - Root cause -- pin coverage audit across the notebook:
      ```
        cell  4  base dependency install                    NO PIN  -> installs 7.x
        cell 41  synthetic generation                       pin, but only inside the `else:` branch
        cell 47  eval_planner_sim.py                        pinned
        cell 49  visualize_planner.py                       NO PIN
        cell 58  visualize_hierarchical_planner.py          NO PIN
        cell 61  evaluate_hierarchical.py                   NO PIN   <- the crash
      ```
      So the pin only ever took effect if the user happened to run cell 41's
      generation branch or cell 47 first. **Entry #6's Google-Drive restore
      change made the failure path the default**: restoring
      `synthetic_pusht.zip` from Drive takes cell 41's `if _synth_ready:`
      branch, which skips the `else:` branch the pin was buried in. A user
      who restores data and jumps to the grounded-eval cells now never
      installs a compatible pymunk. Not caused by that change, but
      un-masked by it.
    - Fix: moved the pin into **cell 4, the base dependency install** -- the
      one cell every run executes -- as
      `!pip install -q av pyarrow gym-pusht imageio "pymunk<7"`, so coverage
      no longer depends on which downstream cells were run. Kept the range
      (`<7`) rather than the older exact `==6.5.2`, for the reason already
      documented in entry #3: an exact pin can silently fail to resolve when
      Colab's Python version moves and no matching wheel exists.
    - Also added a **loud verification** immediately after the install,
      because `!pip install` failures do not stop a cell -- the exact
      "fails open, silently" hazard this project already flagged once for
      this same pin. The check runs in a subprocess
      (`!python3 -c "import pymunk; ... assert ..."`), deliberately: every
      simulator cell is a `!python3 script.py` invocation, so a subprocess
      import is what actually matters, and the notebook kernel's own
      already-loaded modules are not representative. Verified the assertion
      both passes on a good version (6.11.1) and fails with a clear
      `FATAL: pymunk 7.0.1 installed, gym-pusht needs <7` on a simulated 7.x.
    - Left the pre-existing pins in cells 41/47 in place -- redundant now,
      but harmless (pip no-ops on an already-satisfied requirement) and
      defensive if someone runs a subset of cells.
    - **No runtime restart is needed to recover an already-broken session**:
      every simulator cell shells out via `!python3`, so a fresh subprocess
      picks up a downgraded pymunk from disk immediately. Running
      `!pip install -q "pymunk<7"` in the live session and re-running the
      failed cell is sufficient; the notebook fix is for subsequent runs.
    - Verified notebook still valid (`nbformat.validate()`) and all 11
      `%%writefile` cells still match their on-disk files byte-for-byte
      after the edit.

14. 2026-08-20 (cont'd) -- full grounded `evaluate_hierarchical.py` re-run
    (15 tasks x d=20/30/40) against the repaired pairing. Hierarchy improved
    2.7-5.9x; flat still wins on accuracy; and the `succ%` gate turned out to
    be measuring nothing.

    - This is the re-run entry #11 flagged as missing ("the single seed=13
      task above is one data point, not a statistical result").
    - **Hierarchical improved dramatically vs entry #3's stale-pairing run**,
      while flat stayed flat (as expected -- flat never touches the
      high-level model):
      ```
        d    hier median      flat median     hier/flat gap
        20   61.84 -> 22.60   5.00 -> 7.00    12.4x -> 3.2x
        30   59.76 -> 15.90   4.44 -> 5.10    13.5x -> 3.1x
        40   83.51 -> 14.20   4.89 -> 5.10    17.1x -> 2.8x
      ```
      So the pairing fix (entry #11) plus the longer high-level training
      (entry #12) moved the hierarchy from catastrophically broken to the
      same order of magnitude as flat. It still loses on accuracy: pooled
      over all 45 tasks, hierarchical wins 11/45 (24%), median 15.0px vs
      flat's 5.5px.
    - **Hierarchy's speed advantage is large and grows with horizon** --
      mean plan time 5.2x / 6.7x / 8.6x faster at d=20/30/40 (at d=40,
      6.9s vs 59s per task). Note flat's plan time also exploded ~11x
      vs entry #3 (1348/3073/5582ms -> 15284/33482/58947ms), because the
      low-level predictor is now a 2-layer GRU (1.58M params) instead of the
      old ~30K MLP, and flat CEM rolls it out `population x iterations x
      horizon` times per replan. So the hierarchy/flat tradeoff is now a
      real one (3x accuracy for 5-9x compute), not the strictly-dominated
      3-4x-speed-for-12-17x-error it was in entry #3.
    - **Most interesting finding: the two planners' catastrophic failures are
      perfectly disjoint.** Counting tasks with agent_err > 50px:
      ```
        flat fails:        6/45
        hierarchical fails: 10/45
        BOTH fail:          0/45     <-- zero overlap
        neither fails:     29/45
      ```
      A per-task oracle picking the better planner would score median 5.1px /
      **mean 7.9px with 0/45 catastrophic failures**, against flat's mean of
      32.0px (flat's mean is 6x its median -- it is dominated by a few
      spectacular failures like 289.9px and 326.5px). This is headroom, not
      an implementable method (choosing requires knowing the answer), but the
      disjointness is real signal: the two searches fail for different
      reasons. Plausible mechanism, untested -- flat CEM searches a
      `2 x d`-dimensional action space (80 dims at d=40) and its failures
      look like search/local-optimum failures, while the hierarchy searches
      only `H x macro_dim` = 16 dims and its failures look like high-level
      model-error failures. If that holds, a cheap selector (run the 8x-cheaper
      hierarchy first, fall back to flat when its achieved latent distance is
      poor) could plausibly beat both.
    - **The `succ%` column is not measuring task success and should not be
      quoted.** Random walk scores 80% / 53% / 67% at d=20/30/40 -- at d=20
      that ties flat CEM (80%) and beats hierarchical (73%), while random's
      median agent error is 193.7px. The gate is
      `block_pos_err < 30 and block_angle_err_deg < 30`, so on any task whose
      goal snippet never moved the block, the block sits at its start pose in
      both the goal rollout and the method rollout, block error is ~0, and
      **every method including random walk "succeeds" for free**. This is the
      no-contact task-distribution problem entries #5 and #12 flagged, now
      shown to fully dominate the headline block metric. Practical
      consequence: nothing in this table currently tells us whether any of
      this work improves actual T-pushing -- `agent_err` measures pusher
      placement only (see entry #12), and `succ%` is saturated by no-contact
      tasks.
    - Open, and now blocking a real conclusion: which high-level checkpoint
      produced these numbers is unrecorded here -- entry #12 raised the
      training default to 150 epochs specifically to separate "undertrained"
      from "one-shot-MLP capacity limit," and that question is answered by
      the run's final `val_mse` (vs the 0.1844 the 30-epoch local retrain
      reached), which was not captured alongside this eval output. Needed
      before deciding whether entry #3's autoregressive high-level predictor
      is actually necessary.
    - Next candidates, in rough value order: (1) contact-biased goal sampling
      in `eval_planner_sim.py`'s `make_goal` so `succ%` measures pushing
      rather than not-touching -- without this, no block-level claim can be
      made at all; (2) investigate the disjoint-failure structure and test a
      cheap hierarchy-first-with-flat-fallback selector; (3) the
      autoregressive high-level predictor, gated on the val_mse question
      above.

15. 2026-08-20 (cont'd) -- the 150-epoch high-level run (entry #12's fix 1)
    landed. It answers the undertrained-vs-capacity question, but not the way
    the question was framed: the model was badly undertrained AND is now
    **generalization-limited, not capacity-limited**.

    - Result: **val_mse 0.1844 -> 0.1066** (42% reduction), best epoch 146 of
      150, no-motion baseline 0.6385. So the old 30-epoch default was leaving
      a lot on the table -- entry #12's diagnosis was right that it never
      converged.
    - Effect on the actual bottleneck (entry #12's arithmetic): per-subgoal
      squared-L2 error `val_mse * 64` falls **11.80 -> 6.82**, against the
      measured median subgoal-to-agent gap of 20.66. So the fraction of each
      subgoal's displacement that is model noise drops **57% -> 33%**. Real
      improvement; still a third noise.
    - **It has now essentially converged.** Val improvement per 50 epochs:
      `ep 50->100: 0.1416 -> 0.1144` (delta 0.0272), `ep 100->150:
      0.1144 -> 0.1068` (delta 0.0076) -- 3.6x slower, heavily diminishing.
      Training longer again is not the lever.
    - **The interesting part: it is overfitting, not saturating.** The
      train/val gap widens monotonically -- `ep 20: 0.1757/0.2039 (1.16x)`,
      `ep 100: 0.0615/0.1144 (1.86x)`, `ep 146: 0.0489/0.1066 (2.18x)`. The
      one-shot MLP can fit the training set to 0.049, i.e. **more than 2x
      better than it generalizes**. That reframes entry #3's standing
      recommendation: the bottleneck is not raw predictor capacity (adding
      capacity to an overfitting model is the wrong direction), it is data
      quantity/diversity. An autoregressive high-level predictor may still be
      worth doing for other reasons, but it is no longer supported by *this*
      evidence.
    - Prime suspect, and a cheap test: the high-level model trains on **4531
      chunks vs the low-level model's 65,925 windows -- 14.5x less data**.
      `high_level_world_model.py` builds `PushTWaypointDataset(...,
      candidate_stride=5, seed=0)`, which (a) emits only one chunk per 5
      frames and (b) samples each chunk's length `k` **once at construction
      time**, so a given start frame is only ever seen at a single hop
      length. Dropping `candidate_stride` 5 -> 1 gives ~5x the chunks for
      free, and resampling `k` per epoch would add hop-length diversity at
      the same start positions. Both are small changes to existing code and
      directly target the measured overfitting gap -- these should be tried
      before any architecture change.
    - Best-checkpoint logic (entry #12's fix 1b) earned itself immediately:
      **best was epoch 146, not 150**, and val had already ticked back up to
      0.1068 by the final epoch. Under the old unconditional-save behavior the
      shipped artifact would have been the worse one.
    - Macro conditioning is much stronger than after the 30-epoch local
      retrain: `own=0.0879 shuffled=0.7767 zero-macro=0.6004
      no-motion=0.5230` -- own/shuffled ratio 0.11 (8.8x) versus 0.33 (3.1x)
      before. Note shuffled (0.7767) is now *worse than no-motion* (0.5230),
      i.e. applying the wrong macro actively hurts, which is what genuinely
      macro-conditioned dynamics should look like.
    - Incidental, worth recording: the run's header shows the notebook's
      `_checkpoint_is_current()` guard **firing correctly and for the right
      reason** -- "action_encoder.pt was (re)trained more recently -- stale
      encoder/macro-action pairing". So `action_encoder.pt` was retrained in
      that Colab session (entry #11 correctly said it *needn't* be retrained,
      but retraining it is harmless), which correctly invalidated the
      high-level checkpoint and forced this retrain. The guard that exists
      only in the notebook did its job; the loader-side guard entry #11 asked
      for is still missing.
    - Assumed but not confirmed: that entry #14's grounded eval used **this**
      150-epoch checkpoint. Notebook cell order is action_encoder (52) ->
      high_level (54) -> evaluate_hierarchical (61), so a top-to-bottom run
      implies yes, and entry #14's numbers should be attributed to
      val_mse=0.1066 rather than 0.1844. If the eval in fact ran before this
      training, entry #14 needs re-running.

16. 2026-08-20 (cont'd) -- **the evaluation task distribution was degenerate: it
    was never a pushing task, and a zero-model constant action beat both
    planners on it.** Diagnosed, fixed (paper-protocol task sampler), and a
    permanent guard added so it cannot recur silently.

    - Trigger (user): "high level planner never beats low level planner. when I
      check trajectories they are trying to accomplish same goal just getting
      agent one point to another. it is basically a low level task." Correct,
      and the measurement below is worse than that framing.
    - **The decisive measurement.** Using `eval_planner_sim.py`'s own sampler
      (`sample_start_state` + `make_goal`) with `evaluate_hierarchical.py`'s exact
      per-horizon seeds (`default_rng(seed + k_goal)`), n=15, scored one trivial
      control -- *set the action to the goal agent position and hold it for all d
      steps*, no world model, no search, no notion that a T exists:
      ```
                                  d=20     d=30     d=40
        hold-goal-pos (no model)  0.00px   0.00px   0.00px
        flat CEM     (entry #14)  7.00px   5.10px   5.10px
        hierarchical (entry #14) 22.60px  15.90px  14.20px
      ```
      Both planners are beaten by a two-line non-planner, at every horizon.
    - **Root cause.** Two facts compose badly. (1) PushT actions are *absolute
      target positions* (`ACTION_LOW/HIGH = [0,0]/[512,512]`), PD-controlled --
      not deltas. (2) `make_goal` reset to a *random* start state and then
      replayed an action snippet from an *unrelated* val episode. So the goal was
      produced by dragging the pusher along a foreign episode's path, with no
      relation to where the T sat in the current scene. Measured on those tasks:
      ```
        goal snippet moved the AGENT:  median 147-217 px
        goal snippet moved the BLOCK:  median   0.0 px  (>15px on only 3-6 of 15)
      ```
      The goal reduced to "put the pusher at position X". Since the commanded
      position is the PD controller's fixed point, holding it converges *exactly*
      -- hence 0.00px, deterministically, at every horizon.
    - **Why hierarchy provably could not win on it.** The paper's gains come from
      exactly two regimes (section 1): non-greedy tasks where the goal-matching
      cost is non-monotone, and long-horizon tasks where error compounds and
      search explodes. A point mass reaching a point in an empty plane is monotone
      in cost and, under position control, one step deep -- neither regime. There
      is nothing to decompose, and the hierarchy pays a real cost to try: entry
      #15 measured ~33% of each subgoal's displacement as high-level prediction
      error. Hierarchy losing was the *correct* outcome on this distribution.
    - **This retro-explains most of the open puzzles in this log**, all of which
      were being read as tuning or capacity problems:
      - entry #14 -- random walk scores 80%/53%/67% `succ%`, tying flat CEM at d=20
      - entry #12 -- block error identical across all three methods on both
        diagnostic seeds; flat CEM's block-error curve perfectly flat
      - entry #9 -- `w_block` sweep null across a 100x range, `win_vs_0` never
        above 41% at any weight
      - entries #5/#8 -- block-cost paired win rate stuck at 37-45%, below chance
      None of these were tuning failures. The block never had to move, so nothing
      reasoning about the block could show an effect at all.
    - **Fix 1 (`eval_planner_sim.py`): paper-protocol task sampler.** Added
      `sample_contact_task` + `build_task(task_mode=...)`. `task_mode="contact"`
      draws start and goal from the SAME trajectory d steps apart and rejects the
      segment unless the block moved -- HWM section 3.2's Push-T protocol.
      Reaching such a goal requires reproducing that block motion, which requires
      the pusher to travel around the T first, temporarily increasing distance to
      the goal pusher position: the non-greedy cost surface hierarchy exists for.
      Uses `synthetic_pusht` (via the existing `SyntheticPushTEpisodes` loader),
      because the real lerobot dataset's `observation.state` is agent-position-only
      (2-dim) -- there is no block pose in it, so a mid-episode start state cannot
      be reconstructed and reset to. Import is deferred, per the circular-import
      hazard documented at the top of `generate_synthetic_pusht_episodes.py`.
      `task_mode="reach"` preserves the old sampler exactly, so entries #3/#14
      stay reproducible; `make_goal`'s docstring now carries the warning.
    - **Fix 1b, caught during verification -- filtering on recorded displacement is
      not enough.** The first version rejected segments using the *recorded* block
      displacement in `episodes.npz`. That still admitted no-contact tasks (~33% at
      d=20: one sampled task's goal moved the block 3.9px despite a 15px filter).
      Cause: `reset_to_state` perturbs the block via gym_pusht `_set_state`'s
      CoM-rotation offset, and pushing is contact-sensitive enough that a few px
      turns a recorded hit into a miss. `build_task` now enforces the threshold on
      the **realised** rollout, keeping the array-only recorded check as a cheap
      pre-filter so most candidates are rejected before paying for a rollout.
      After the fix: contact on 100% of tasks, median realised block travel 102.8px
      (was: 0.0px median, 3-6/15 contact).
    - Goal reachability is exact and was verified, not assumed: `_replay_goal`
      defines the goal by forward-simulating from the *actual post-reset* state
      rather than reading a recorded state out of the dataset, so start and goal
      inherit the same reset drift and it cancels. Oracle replay scores **0.00px on
      every metric** in every run below, which is the check that this holds.
    - **Fix 2: `hold_goal_pos` is now a permanent control row** in both
      `eval_planner_sim.py` and `evaluate_hierarchical.py`. It costs one rollout
      and it is the check that would have caught this months ago.
    - **Fix 3: block error is now the primary metric** in
      `evaluate_hierarchical.py`'s tables (`block_err`/`angle_err` first,
      `agent_err` demoted). Entry #12 already established that `agent_err` is
      path-blind and ignores the T; entry #16's control shows it is worse than
      uninformative -- `hold_goal_pos` scores ~0px agent error **by construction**
      on every task in every mode, because it parks exactly at the goal pusher
      position. A metric a constant action aces cannot be the headline number.
    - **Fix 4: degeneracy guard** in `evaluate_hierarchical.py`, printed before the
      head-to-head because it decides whether the head-to-head means anything. It
      fires when either (a) the zero-model control matches or beats *both*
      planners on block error, or (b) the goal-blind random walk passes the
      `succ%` gate (>=50%), which is entry #14's saturation problem turned into an
      automatic check. On failure the summary prints an explicit warning that
      nothing in the table is a statement about planning quality.
    - Verified end to end locally, both scripts, both modes. Contact mode passes
      the guard (`random succ%=20%`, planners beat the control); legacy reach mode
      is correctly flagged (`random succ%=100%  <-- SATURATED`). Sample contact-mode
      run (n=5, d=20, seed 0, current checkpoints):
      ```
        method           d  block_err  angle_err  agent_err  succ%    plan_ms
        oracle          20       0.00       0.00       0.00   100%       76.2
        cem_flat        20      15.98       6.88       8.75    60%    18885.4
        hierarchical    20      28.80       8.57      57.85    60%     3173.0
        random          20      56.68      22.38     169.65    20%       77.3
        hold_goal_pos   20      17.53       5.35       0.00    80%       83.2
      ```
      `succ%` finally differentiates (random 20%, not entry #14's 80%).
    - **Do not over-read that table -- n=5, and it raises a new question rather
      than answering one.** `hold_goal_pos` is a genuinely strong PushT baseline
      even on real contact tasks: it beats the hierarchy on block error there, and
      in the `eval_planner_sim.py` contact run at H=8 (n=4) it beat flat CEM too
      (8.52px vs 22.50px), tripping the guard. Plausible mechanism, untested:
      driving straight to the goal pusher position sweeps the pusher along roughly
      the path that moved the T in the first place, so it gets the block partway
      for free. Any future claim that planning adds value has to clear this
      control, not just random walk.
    - Notebook synced (cells 27 and 29); full audit of all 11 `%%writefile` cells
      confirms byte-for-byte match with disk, `ast.parse()` clean, and
      `nbformat.validate()` passes. No other cells were stale this time.
    - **Not done -- the actual re-measurement.** Everything above is plumbing plus
      local n=4/n=5 smoke runs; the full grounded flat-vs-hierarchical table has
      NOT been re-run under the fixed task distribution. Every hierarchical-vs-flat
      number in this log (entries #3/#11/#12/#14) was measured under the degenerate
      sampler and should be treated as void, not as a baseline to compare against.
      Next run, on Colab:
      `python3 evaluate_hierarchical.py --num-tasks 30` (d=20/30/40 default, held
      fixed deliberately so the task distribution is the only variable changed
      vs. entry #14), then push the horizon out --
      `python3 evaluate_hierarchical.py --horizons 40 60 80 --num-tasks 30`.
      Synthetic episodes are 120 steps, so d up to ~100 is available. The long-d
      run is the one where the paper's effect should appear if it appears at all:
      DINO-WM's own Push-T gain is only 84%->89% at d=25 but 17%->61% at d=75, so
      flat tying or winning at d=20 is expected even on a correct task.

17. 2026-08-27 -- **repo prepared for publication; found and fixed that training
    was never reproducible.** Packaging work (README/LICENSE/requirements/
    .gitignore) plus one real code fix.

    - **The bug: no `torch.manual_seed()` anywhere.** The episode split
      (`make_episode_split(seed=0)`) and the waypoint-chunk sampler were both
      seeded, which made it *look* seeded, but weight initialisation and
      DataLoader shuffle order run off torch's **global** RNG -- and nothing
      seeded that. `world_model.py`, `action_encoder.py` and
      `high_level_world_model.py` all had zero `manual_seed` calls. Two runs on
      byte-identical data produced different checkpoints. The one exception was
      `world_model.py`'s *val* loader, which oddly did pass
      `generator=torch.Generator().manual_seed(0)` while the *train* loader did
      not.
    - Consequence for this log: no training run recorded in entries #1-#16 can be
      reproduced exactly, only re-run. Checkpoint-to-checkpoint comparisons
      across entries carry an unmeasured seed-variance term. This does not
      invalidate any conclusion here -- the effects diagnosed were far larger
      than plausible seed noise, and entry #16's degeneracy finding is a property
      of the task sampler, not of any checkpoint -- but it does mean "retrain and
      get the same numbers" was never actually available.
    - **Fix: `set_seed(seed)` in `pusht_data.py`** (step 1, the module all three
      training scripts already import). Seeds `random`, `numpy`, torch CPU and
      `torch.cuda.manual_seed_all`, and returns a `torch.Generator` for the
      training DataLoader. All three training scripts now call it and expose
      `--seed` (default 0); `world_model.py` and `action_encoder.py` gained an
      argparse block they previously lacked (`--epochs`/`--batch-size`/`--seed`).
    - Verified, with a control: `Encoder`, `Predictor` and `ActionEncoder` all
      produce bit-identical initial weights under `set_seed(0)` across two
      constructions, and seed 0 vs seed 1 differ -- so the test is not vacuous.
    - Not fixed: GPU training is still not bit-exact (cuDNN kernel selection).
      `torch.use_deterministic_algorithms(True)` is documented in the README as
      opt-in rather than enabled, since it costs throughput and the Colab runs
      are the throughput-bound ones.
    - **The Drive checkpoints predate this change and cannot be reproduced by
      retraining.** Checkpoints trained from here on can. Worth regenerating the
      set on the next full Colab run so the published checkpoints match a seed.
    - Notebook resynced: cells 15/17/21/23 rewritten from disk. Full audit of all
      11 `%%writefile` cells passes byte-for-byte, `ast.parse()` clean,
      `nbformat.validate()` PASS. Cell outputs preserved unchanged (37 outputs,
      1,190,124 bytes of embedded images -- identical before and after).
    - Regression check after the edits: `pusht_data.py` and `cem_planner.py`
      smoke tests both still pass, and `cem_planner.py` returns the same numbers
      as before the change (`median cem_dist=0.905`, `random_dist=74.805`,
      10/10 paired) -- the seeding touched training only, not inference.
    - Also confirmed while writing the README: **inference is already fully
      deterministic.** Two runs of `cem_planner.py` are byte-identical on every
      metric; only the reported `plan=..ms` wall-clock differs. Those expected
      values are now recorded in the README as an environment check.
    - Repo hygiene: 8.6 GB -> 3.8 MB tracked. `synthetic_pusht/` (7.7 GB),
      `cache/` (676 MB), `checkpoints/`, `pusht_raw/` and all three zips are
      gitignored -- `synthetic_pusht.zip` at 160 MB exceeds GitHub's 100 MB
      per-file limit and would have been rejected on push. `graphs/` and
      `log_wm.txt` are deliberately kept, since entries above cite both by name.
    - Open: **`plan01.md` is still missing.** All ten modules cite it as the
      source of the 7-step structure and it was never committed. The README's
      step table reconstructs it from the docstrings, but that is a
      reconstruction, not the original.
