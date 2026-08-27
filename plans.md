# GPU scale-up plan (post CPU→Colab move)

Context: the original "compute-friendly HWM adaptation" plan sized every
component for CPU training. Moving to Colab removes that constraint, and
three problems diagnosed in the CPU-era runs all point the same direction:
the low-level/high-level world models are ~100-300x smaller than the
paper's backbones, the encoder has never been given a reason to represent
the block, and the real demo data barely contains contact events. These
three action items are not independent fixes for three separate problems --
they're three angles on one underlying problem (the model has never really
had to learn "pushing"), so they're written up together and should land
together before the next evaluation run, or you won't be able to tell which
one moved the needle.

## 1. Scale up the model

**Current state vs. the paper**, for reference:

| component           | paper (DINO-WM, Push-T)                    | this project (CPU-era)                                               |
| ------------------- | ------------------------------------------ | -------------------------------------------------------------------- |
| encoder             | frozen DINOv2 (pretrained)                 | ~210K-param CNN, trained from scratch                                |
| low-level dynamics  | 25M-param causal ViT, has temporal context | ~30K-param MLP, single-step Markov (`z_{t+1}=z_t+MLP(z_t,a_t)`)      |
| high-level dynamics | 75M-param ViT, sequential over waypoints   | ~50K-param MLP, one feedforward hop for the _entire_ 5-15 step chunk |

**Reasoning:** capacity was never the only problem (see #2), but it's a real
one on top of it. A single-step Markov MLP with no context has no
mechanism to represent things like "am I currently in contact with the
block" -- that's state that only exists across a short history, not in one
instantaneous latent. And a one-shot MLP hop asking to predict the outcome
of up to 15 steps of contact-rich physics in a single forward pass is a
much harder function to fit than the paper's causal, step-by-step
prediction. Both of these are architecture problems, not just parameter-count
problems, so "scale up" here should mean _add the temporal structure the
architecture is missing_, not just widen the existing MLPs.

**Concrete action items:**

- Low-level predictor: replace the single-step MLP with something that
  conditions on a short window of context (e.g. a 1-2 layer GRU or a small
  causal transformer over the last 3-5 `(z, a)` pairs), sized to roughly
  1-3M params. This is the component most directly implicated by the
  latent_dist blowup we saw in the hierarchical eval.
- High-level predictor: replace the one-shot MLP hop with something that
  steps through the macro-action chunk (even a small GRU decoding
  intermediate latents autoregressively, not just the final waypoint),
  sized to roughly 2-5M params. This is the component that has to imagine
  the whole push maneuver in one shot right now -- the least paper-like
  part of the current design.
- Encoder: still an open question relative to #2 below -- widening/deepening
  the from-scratch CNN (more channels, 1-2 more conv blocks, ~2-5M params)
  is worth trying alongside the auxiliary block-pose loss, but don't treat
  it as a substitute for #2. A bigger encoder with the same objective can
  still happily ignore the block; the objective change is what forces the
  representation, capacity just determines how well it _can_ represent it
  once forced to.
- Deliberately **not** targeting the paper's 25M/75M scale outright -- that
  scale was chosen across a broader benchmark suite, not tuned
  specifically for 96x96 Push-T. Start at roughly 10-50x current size,
  confirm it's actually helping (loss curves, block-pose diagnostic,
  closed-loop success%), and only push further if you're still capacity-
  bound after that.
- Do this as its own ablation where possible -- scale up on top of the
  _current_ objective first, so you can see how much of the gain is "more
  capacity" vs. how much is "capacity + the fixes below," rather than
  changing everything in one run and losing attribution.

## 2. Actually teach it to push, not just move

**Reasoning (recap of the diagnosis):** the real `lerobot/pusht` dataset's
low-dim `observation.state` is agent (x,y) only -- block pose has never
been available as a training signal, only implicitly in pixels, and the
encoder had no incentive to prioritize it over the agent (which moves every
frame, vs. the block which only moves during sparse contact). The result
was functionally a maze-solver pointed at a scene with a block in it:
latent distance tracks "did the agent get to the right place," not "did
the block get pushed to the right place."

The fix isn't only about the encoder, though -- the same blind spot exists
one level up. `PushTWaypointDataset` (step 4, action encoder) and the
high-level world model (step 5) are both trained on chunks sampled
uniformly from the real demo episodes. If most chunks are "agent moving
through free space between pushes" rather than "agent mid-push," the
action encoder and high-level predictor inherit the exact same bias as the
low-level encoder, just one level up the hierarchy.

**Concrete action items:**

- Land the auxiliary block-pose head (already written, see
  `world_model.py`) -- this is the direct fix for the low-level encoder,
  and it's cheap now that synthetic data can supply the labels.
- Extend the same idea upward: when building `PushTWaypointDataset`-style
  chunks from synthetic data for the action encoder / high-level world
  model, weight or filter chunk sampling toward chunks that actually
  contain contact (measurable directly from the synthetic generator's
  logged `block_pos`/`block_angle`, e.g. displacement > some threshold
  between chunk start and end), rather than sampling uniformly at random
  like the current `candidate_stride`-based scheme does. Otherwise you fix
  the bias at the bottom of the hierarchy and reintroduce it at the top.
- Consider reweighting the low-level rollout loss itself (not just the aux
  loss) to upweight windows containing contact, using the same
  displacement signal -- right now every window counts equally, and
  non-contact windows are the large majority.
- After retraining, re-run the encoder-sensitivity check we discussed
  (same agent position, varying block pose -> do latents separate?) as a
  go/no-go gate before spending a full closed-loop eval run.

## 3. More synthetic data, biased toward pushing

**Reasoning:** `generate_synthetic_pusht_episodes.py` already does this in
principle (contact-biased retargeting, 70% near-block / 30% free-space),
but it's worth being more deliberate now that generation volume isn't the
constraint. Two refinements matter more than raw volume:

- **Sustained pushes, not just taps.** The current policy resamples a new
  near-block target every 3-8 steps regardless of what's happening. That
  produces a lot of brief incidental contact ("bumps") but not necessarily
  the sustained, directed pushing that's actually required to relocate and
  reorient the block to a specific target pose -- which is the thing the
  model actually needs to learn the cause-effect relationship for. Worth
  adding a second policy mode: once contact is detected (block displacement
  between consecutive steps exceeds a small threshold), keep the target
  moving a few more steps in roughly the same direction before reverting to
  random retargeting, so a meaningful fraction of the data is genuine
  multi-step push maneuvers rather than single-step taps.
- **Volume**: with Colab available, there's no strong reason to stay near
  parity with the real dataset's ~25.6K frames. Box2D simulation is cheap
  and CPU-bound (doesn't touch the GPU), so this scales with wall-clock and
  parallelism, not with your Colab GPU quota -- a few hundred thousand
  frames (e.g. 2,000-3,000 episodes x 100-150 steps) is realistic and gives
  the encoder/predictors much broader state-action coverage than 185
  human-teleop episodes ever could, which also helps with the "CEM
  searches actions off the expert-demonstration manifold" problem
  independent of the block-pose fix.
- Re-run the generator's built-in contact-fraction diagnostic after the
  sustained-push change and compare it against the real dataset's rate --
  confirm the bias direction changed, don't assume it.

## Suggested order

1. Regenerate synthetic data with the sustained-push refinement (#3).
2. Retrain the current-size world model with the auxiliary block-pose loss
   on that data (#2), confirm the block-pose diagnostic actually improves.
3. Only then scale up the architectures (#1), so any further gain (or lack
   of one) is attributable to capacity rather than getting tangled up with
   the objective/data fixes.
