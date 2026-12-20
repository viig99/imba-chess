# Does adapting β improve what the model learns?

**20 December 2026 · [Paired results and gradient measurements](preference-v4c.json)**

Keep β = 10 in the live V3 run. For a longer comparison, prioritize fixed
15 against 10. The dynamic rule reached its target but showed no clear
first-choice improvement over fixed 15. It did preserve a little more
position accuracy in the raw model that generates games.

## Same search targets, three ways to weight move quality

All six runs began from the same V3 checkpoint at iteration 1751. Each
setting took 96 optimizer steps on each of the [two archived samples](preference-beta.md).
As in that sweep, the policy objective was half the sum of cross-entropy
against search, KL divergence from the generating model, and the negative
change in expected move quality multiplied by β. The V3 position loss,
optimizer and batch order stayed fixed. No live settings changed.

For V4-C, we chose one β per optimizer step from all policy-eligible
positions in its four microbatches. With old move probabilities A and
stored evaluations Q, form R = softmax(log A + β Q). We used bisection
to find the largest β in [0, 20] with mean KL(R ‖ A) at most 0.255 nats.
This budget describes the preferred distribution of the anchor and quality
terms alone. It does not constrain the actual network update. The search
target remained frozen, and no gradients flowed through the solver.

Across 192 dynamic updates, β had median **15.09** and 5th–95th percentiles
**12.98–17.79**. Two updates reached the cap. The mean KL was 0.25490.
The budget was calibrated on these samples using fixed 15, so the median
is expected. The comparison tests whether adapting around that level helps.

## Move scores at 96 updates

Each row compares the first setting with the second, in percentage points.
Positive favors the first. First choice is the Stockfish expected score of
the top move without search. Sampled is the model-weighted score across
legal moves. Adjusted removes the change explained by fitting a temperature
on separate games. Value is the reduction in absolute position score error.

| Weights | Comparison | First choice [95% interval] | Sampled | Adjusted | Value |
|---|---|---:|---:|---:|---:|
| Averaged | 15 vs 10 | +0.0346 [+0.0054, +0.0735] | +0.0451 | +0.0082 | −0.0026 |
| Averaged | Dynamic vs 10 | +0.0333 [+0.0020, +0.0725] | +0.0448 | +0.0082 | −0.0023 |
| Averaged | Dynamic vs 15 | −0.0012 [−0.0106, +0.0057] | −0.0003 | 0.0000 | +0.0003 |
| Raw | 15 vs 10 | +0.0242 [−0.0261, +0.0802] | +0.1247 | +0.0279 | −0.0138 |
| Raw | Dynamic vs 10 | +0.0234 [−0.0242, +0.0773] | +0.1374 | +0.0284 | −0.0086 |
| Raw | Dynamic vs 15 | −0.0008 [−0.0288, +0.0283] | +0.0128 | +0.0006 | +0.0052 |

- The averaged models at 15 and dynamic differed in first-choice score on
  five unique positions. Dynamic won four comparisons and lost one across
  both runs. The loss outweighed the four gains. Scores include move quality,
  so a different move of equal quality contributes zero.
- Dynamic improved raw value accuracy versus 15 by +0.0052 [+0.0021, +0.0081].
  The averaged difference was +0.0003 [−0.0001, +0.0007]. Raw weights generate
  the next self-play games. The averaged model is evaluated separately.
- Of the raw first-choice gains at 48 steps, 69/100 survived at 10, 74/108
  at 15 and 77/112 at dynamic. Each position is compared with its starting
  choice separately for each replay sample. All three retained about 69%.

We paired the two runs by position, averaged across seeds, then resampled
704 games containing 3,520 positions 4,000 times. Intervals are individual
and conditional on these two samples. The earlier sweep selected 15 on the
same data. The positive intervals versus 10 are not independent confirmation.
This study did not measure match strength or long-term learning.

## Which gradients pull against each other?

Every eighth update starting with update one, we differentiated the four
weighted terms separately at the same model weights and on the same forward
passes. We averaged each gradient across the four microbatches before
computing dot products. Only the 23,201,358 trainable parameters reached by
all four terms were included. On all 72 measurements, the relative norm
error between the sum and the ordinary shared gradient was under 0.0025%.

Mean gradient norms over 24 updates per setting, before clipping and StableAdamW:

| β | Copy search | Anchor | Move quality | Combined policy | Value | All terms | Clipped steps¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.767 | 0.235 | 0.728 | 1.005 | 0.630 | 1.231 | 1/192 |
| 15 | 0.840 | 0.278 | 1.062 | 1.254 | 0.630 | 1.444 | 6/192 |
| Dynamic | 0.842 | 0.278 | 1.057 | 1.252 | 0.630 | 1.441 | 4/192 |

¹ Clipping counts use the trainer's whole shared-plus-policy group on every
step. The norm columns above isolate shared parameters on the sampled steps.

Mean cosine similarity, with the number of negative measurements in parentheses.
A negative value indicates that following one gradient downhill would tend to
increase the other loss locally. Near zero indicates little directional overlap.

| Gradients | 10 | 15 | Dynamic |
|---|---:|---:|---:|
| Combined policy and value | +0.073 (4/24) | +0.062 (4/24) | +0.061 (6/24) |
| Copy search and move quality | −0.078 (19/24) | −0.111 (20/24) | −0.114 (20/24) |
| Anchor and move quality | −0.322 (24/24) | −0.438 (24/24) | −0.439 (24/24) |
| All terms and value | +0.568 (0/24) | +0.488 (0/24) | +0.488 (0/24) |

The full gradient aligned positively with the value gradient on every probe.
At 15, the policy gradient grew by about 25% while the mean value gradient
norm held steady. The old-preference penalty resisted change as designed.
More surprisingly, copying the search distribution and rewarding higher-scoring
moves often pulled slightly apart. Their aggregate effects still aligned with
the full gradient in every probe. These whole-model directions can hide
layer-specific conflicts, and optimizer moments change the actual step. They
do not identify a cause for the long plateau.

## Reproduce locally

Use the [same V3 runtime and local artifacts](preference-beta.md), CUDA,
and SciPy. Choose a new output directory for each run. The CUDA memory cap
is 34% for this diagnostic. The runner saves the unrounded per-step gradient
products in the results file and the paired score changes in the NPZ.

```bash
dir=artifacts/preference-v4c-repeat
CUDA_MPS_PIPE_DIRECTORY=/tmp/imba-pref-no-mps OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_CACHE_DISABLE=1 \
uv run --with scipy python scripts/preference_v4.py --v4c \
  --out "$dir/results.json" --paired "$dir/paired.npz"
uv run python scripts/preference_v4c_report.py "$dir"
```
