# Which search lesson survives the next update?

**20 December 2026 · Keep V3 for live training.** Eight short runs compared four
ways to train move probabilities from the same search results. V4-B was the
only challenger with a positive average first-choice difference at 96 updates
for both sets of weights. Its uncertainty interval includes a loss, and it
made the model less accurate at assessing the position. This study measured
move quality on existing Stockfish labels. Playing strength remains untested.

## What changed

Suppose the model favors one move before search and search prefers another.
How much should the model change its mind? Let P be the model's new move
probabilities, A the stored pre-search probabilities, Q the stored move
evaluations (win minus loss), and T the stored Gumbel search distribution.

| Version | What it teaches | Policy objective |
| --- | --- | --- |
| V3 control | Copy search and also reward moves that score well while staying close to the original probabilities. | ½ CE(T, P) + ½ [KL(P ‖ A) − 10 (P − A) · Q] |
| V4-A | Copy search directly. | CE(T, P) |
| V4-B | Copy search and penalize probability left on moves search rated very unlikely. Both terms use the same target. | ½ CE(T, P) + ½ KL(P ‖ T) |
| V5 | Give extra weight to positions where search examined both alternatives and found a clear gap. | Weighted mean of V4-A, normalized within each microbatch |

For V5 I used double weight if both moves received at least 16 visits and
the search favorite led by at least 0.10 in Q, equivalent to five percentage
points of expected score. The comparison move is the original favorite, or
the original runner-up when search agrees. This proxy rewards both corrections
and confirmations. V5 versus V4-A isolates the effect of weighting.

All four used the V3 value target, with 25% game outcome, 25% current search
and 50% mean of the next eight searches from the mover's perspective. Terminal
results fill missing future moves. Auxiliary heads were off. The model shares
layers between move prediction and position evaluation, so the same value
loss can produce different value accuracy.

## Results after 96 updates

All entries are percentage-point differences from V3. Positive is better.
The first column measures the expected score of the single move the model
would pick without search. The other columns measure the expected score
when sampling a move, how much of that difference remains after fitting a
confidence-only change, and the reduction in absolute position evaluation
error. EMA is the moving average used for play.

| Weights | Challenger | First choice [95% interval] | Sampled move | After confidence adjustment | Value error reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| EMA | V4-A | −0.0109 [−0.0652, +0.0388] | −0.2101 | −0.0458 | +0.0040 |
| EMA | V4-B | +0.0547 [−0.0199, +0.1403] | +0.2269 | +0.0281 | −0.0219 |
| EMA | V5 | −0.0103 [−0.0656, +0.0407] | −0.2461 | −0.0534 | +0.0056 |
| Raw | V4-A | −0.0892 [−0.2115, +0.0268] | −0.6769 | −0.1773 | −0.0002 |
| Raw | V4-B | +0.0379 [−0.0775, +0.1579] | +0.5687 | +0.0871 | −0.1337 |
| Raw | V5 | −0.1371 [−0.2743, −0.0106] | −0.7939 | −0.2075 | −0.0098 |

**Why V4-B is interesting.** Its EMA first-choice difference went from
−0.0017 at step 48 to +0.0547 at step 96. Its raw difference went from
+0.0758 to +0.0379. At step 96, about 88% of the EMA sampled-move difference
disappears when a single temperature adjustment is allowed. The remaining
+0.0281 [ +0.0167, +0.0398 ] is small and positive. A temperature change
alone preserves move ordering. Even the residual can reflect changes among
lower-ranked moves.

**Why hold back.** V4-B's EMA value error increased by 0.0219
[0.0082, 0.0353] relative to V3. The gradient norm for the shared layers
and policy exceeded the limit of 2 on 192 of 192 updates for V4-B, compared
with 1 for V3, 5 for V4-A and 12 for V5. The value head was clipped separately.
Before considering a longer run, match V4-B's policy gradient magnitude to
V3's on a fixed training subset, freeze that multiplier, then check first
choice and value error again on independent data. This would test whether
the trade-off persists when the policy has comparable influence.

## Did the model keep better moves?

On each Stockfish position, compare the raw model's first choice with its
own starting choice. Count a gain when the new move scores strictly higher.
The table pools two runs on the same 3,520 positions, so each position
appears twice. A gain can survive with a different move. Counts ignore the
size of each gain or loss.

| Version | Better at 48 | Still better at 96 | Better at 96, including new gains | Worse at 96 |
| --- | ---: | ---: | ---: | ---: |
| V3 | 100 | 72 | 113 | 95 |
| V4-A | 122 | 93 | 140 | 149 |
| V4-B | 148 | 110 | 158 | 151 |
| V5 | 129 | 94 | 151 | 168 |

The challengers found more improvements and also introduced more mistakes.
V4-B retained 74% of early gains versus 72% for V3. This offers little
evidence that retention alone explains the plateau.

On a separate self-play sample, search overturned the original favorite in
2,711 well-supported positions and confirmed it in 3,319. V5 increased raw
agreement with corrections by 1.46 points and reduced agreement with
confirmations by 1.16 points from its start. V3 changed by −0.22 and −0.32.
The weighting pushed the model toward more corrections, but its EMA
first-choice difference versus plain CE was only +0.0006 [−0.0224, +0.0238].
Search agreement and independently scored move quality answer different questions.

In 358 of the 2,711 corrections, even the mathematical optimum of the V3
policy loss for that position alone would prefer a different move from
search. All four EMA runs averaged zero net change in agreement on this
subset at 96 updates. This small sample gives no clear evidence that the
conflict drives the plateau.

## Protocol and reproduction

- Start each run at archived V3 iteration 1751, optimizer step 73,600.
  Restore model, moving average, optimizer and schedule. Use learning rate
  0.00005 and EMA decay 0.995. The live run continued separately.
- Shuffle game IDs with seed 617. Exclude reference game and source IDs and
  matches to reference board states in replay's played positions. Use separate
  sources across the held sample (314 games, 26,743 positions) and the two
  training samples (1,482 games, 128,777 positions and 1,480 games, 125,373
  positions). Earlier V3 training may have seen this archived replay.
- Each arm sees identical batches within a sample. Shuffle twice with seed
  73 or 107, taking 192 microbatches per pass with up to 1,024 tokens each,
  four per update. Evaluate after each pass. The 768 updates across eight
  runs used a local RTX 5070 Ti. No new self-play or engine matches were
  generated for the comparison.
- Use the existing 200k Stockfish reference labels. Fit a temperature on
  separate games for each model relative to its own starting weights.
  Evaluate on 3,520 positions across 704 games. Average the two paired
  differences per position before resampling whole games 4,000 times.
  Intervals condition on these two training samples. They do not measure
  variation across future training runs. This reused benchmark and the
  multiple comparisons make the findings exploratory.

The [results JSON](preference-v4-study.json) records the run log at printed
precision. Each result is relative to its own starting weights. The paired
contrasts use predictions before rounding. Gradient arrays give the shared
and policy group first and the value group second, for the preceding 48
steps. The same gradients apply to raw and EMA. Retained and lost fields
use all evaluation positions as the denominator.

The [runner](../scripts/preference_v4.py) requires CUDA, the project environment,
SciPy, the local vocabulary, the archived checkpoint and replay under
`artifacts/preference-v3/long/backup-001751`, and the golden data under
`artifacts/eval/golden-v1-2026-10-18`. The study used the V3 runtime snapshot
with the training and evaluation code from `ff17f58`. From the repository root
with those artifacts available, choose an unused output path.

```bash
uv run --with scipy python scripts/preference_v4.py --out artifacts/preference-v4/repeat.json
```
