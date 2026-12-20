# How strongly should move quality influence learning?

**20 December 2026 · [Interactive curves](preference-beta.html) · [Results](preference-beta.json)**

**Test β = 15 against β = 10 on fresh data before changing live V3.** The
averaged model at 15 scored higher on first choices in both replay samples,
with a small cost to position accuracy. The observed advantage came from just
11 positions. No setting showed a clear first-choice gain once we accounted
for all nine comparisons.

## Paired results at 96 updates

All scores below are percentage points relative to the fresh V3 control
using averaged weights. Positive is better. First choice scores the move
ranked first without search. Sampled scores all legal moves weighted by their
probabilities. Adjusted removes the change achievable by rescaling the
starting logits on separate calibration games. Value measures the reduction
in absolute position score error. Clipping covers the shared layers and
policy over both samples.

| β | First choice | Sampled | Adjusted | Value | Clipped / 192 |
|---:|---:|---:|---:|---:|---:|
| −10 | −0.0376 | −0.3048 | −0.0672 | −0.0001 | 0 |
| 0 | −0.0321 | −0.1196 | −0.0248 | +0.0016 | 0 |
| 5 | +0.0003 | −0.0541 | −0.0108 | +0.0015 | 0 |
| 8 | +0.0001 | −0.0204 | −0.0042 | +0.0006 | 1 |
| 10 (V3) | 0 | 0 | 0 | 0 | 1 |
| 12 | +0.0069 | +0.0189 | +0.0037 | +0.0001 | 1 |
| **15** | **+0.0364** | **+0.0450** | **+0.0082** | **−0.0024** | **6** |
| 20 | +0.0205 | +0.0815 | +0.0139 | −0.0050 | 28 |
| 30 | +0.0426 | +0.1358 | +0.0203 | −0.0085 | 177 |
| Dynamic (V4-B) | +0.0547 | +0.2268 | +0.0281 | −0.0216 | 192 |

### What survived the second pass?

- **β = 15.** Relative to V3, the averaged first-choice difference rose
  from +0.0096 at step 48 to +0.0364 at 96. The raw difference fell from
  +0.0657 to +0.0242. The averaged model gained +0.0064 versus its own
  starting point, while V3 lost 0.0299. The two paired sample differences
  were +0.0499 and +0.0228. Across both samples, 10 position scores were
  higher and 3 lower than V3, covering 11 unique positions. One position
  contributed 34% of the net difference.
- **Retention.** Of the raw first-choice improvements after 48 steps,
  74/107 at β = 15 still beat their own starting score at step 96, compared
  with 68/100 at β = 10. A different move could preserve the gain. The
  averaged model had only six early improvements at 15 and five at 10,
  all retained. These counts give little evidence about long-term retention.
- **β = −10.** Reversing the extra incentive reduced adjusted sampled quality
  in both samples. Even β = 0 was worse than V3 on this measure. At 5 and 8,
  first choices were close to V3 while the sampled score still lagged.
- **Higher β.** Dynamic V4-B had the largest mean move score gains. Its
  averaged value accuracy improved by only +0.0042 from the start, compared
  with +0.0235 at 15 and +0.0259 at 10. Clipping became frequent between
  20 and 30. The comparison cannot tell us whether clipping caused the value gap.

## Why test β?

Each fixed setting minimized the same policy objective, with the same value
loss added. T is the stored search distribution, A the generating model's
original distribution, P the learner's distribution and Q the stored move
evaluations on a win-minus-loss scale.

```text
0.5 × CE(T, P) + 0.5 × [KL(P ‖ A) − β × sum((P − A) × Q)]
```

β changes the explicit move-quality incentive. At zero, both the search
target and the penalty for moving away from A remain. Dynamic V4-B uses
KL(P ‖ T) for the second term, equivalent up to a constant to setting
β to (50 + maximum visits) × 0.5 at each position.

On 2,711 well-supported self-play corrections, the number of positions
where the isolated optimum still disagreed with search fell from 2,260
at −10 to 1,011 at zero, 358 at 10, 233 at 15, 160 at 20 and 84 at 30.
These are mathematical optima, independent of how the trained model performed.
Call `hold_sets(hold, beta=...)` to inspect them. The JSON's training
diagnostic `conflict` always refers to the same 358 positions selected at 10.

## Protocol and uncertainty

The [earlier comparison](preference-v4-study.md) describes the archived V3
checkpoint at iteration 1751, game exclusions, value target, labels and
optimizer. Each of the ten settings used the same two replay samples,
128,777 and 125,373 positions per pass. Two passes of 48 updates each
gave 1,920 optimizer updates in total. Both controls ran again. The averaged
first-choice differences for V4-B versus V3 reproduced the earlier result
at printed precision. Raw results varied, so every comparison here uses
the controls run during this sweep.

The benchmark contains 3,520 Stockfish-labelled positions from 704 games.
We averaged paired differences across both samples per position, then
resampled whole games 4,000 times. The JSON and chart show individual
95% percentile intervals. For β = 15 the averaged first-choice interval
at step 96 was [+0.0064, +0.0757]. To check selection across nine settings,
we also used the same game draws for all nine differences. For each draw,
we took the maximum absolute deviation from the observed means divided by
each comparison's bootstrap standard deviation. The 95th percentile was
2.897. Applying that multiplier gave an approximate simultaneous interval
of [−0.0154, +0.0882] for 15. All nine intervals included zero. The check
covers this endpoint only. It cannot account for future training variation
or repeated use of this benchmark. No new engine matches were played.

## Reproduce

With the [same local artifacts and project environment](preference-v4-study.md),
choose unused output paths. The optional NPZ holds the group IDs and per-position
changes used for the paired comparisons. The run used direct CUDA on an RTX
5070 Ti with a 24% per-process memory cap.

```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/imba-pref-no-mps OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_CACHE_DISABLE=1 \
uv run --with scipy python scripts/preference_v4.py --beta-sweep \
  --out artifacts/preference-beta/repeat.json \
  --paired artifacts/preference-beta/repeat.npz
```
