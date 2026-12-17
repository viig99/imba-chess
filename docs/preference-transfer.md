# Preference Transfer V1

[Open the interactive lesson](preference-transfer.html) in a browser. It uses one recorded V2 position and the two short comparisons. Its three-logit gradient updates illustrate the losses. They do not simulate a full training run.

## Training objective

For each eligible position, let p be the frozen generating model's legal move distribution, q the learner's, T the Gumbel search target and Q the completed search values on the win-minus-loss scale. The policy loss is

```
0.5 * cross_entropy(T, q) + 0.5 * (KL(q || p) - 10 * sum((q - p) * Q))
```

Unvisited legal moves use the same mixed estimate as search, before scaling. Fast moves from decided games keep their value labels and receive no policy loss. The run disables surprise weighting and preserves the V2 value objectives, optimizer, learning rate, replay window and search configuration.

## Local continuation

The campaign needs the paused V2 run at iteration 1,251, the original corpus and monitor seeds, the project CUDA environment with its native extension, the labelled golden set and Stockfish. The checkpoint and evaluation datasets are local artifacts. Run from the repository root with the project environment active.

```bash
uv run --no-sync python scripts/preference_campaign.py
```

The first launch copies the trainer state at step 52,900, replay and stream into `artifacts/preference-v1/long/rl`. The source stays paused. Subsequent launches resume the copy. Use `touch artifacts/preference-v1/long/STOP` to pause between 25-iteration blocks. Move the marker aside before resuming. Do not launch another copy while the campaign is active.

The run ends at iteration 1,751. The following files live under `artifacts/preference-v1/long/`.

| Output | Schedule |
| --- | --- |
| `rl/metrics.jsonl` and `rl/state.json` | Training progress and latest restart point |
| `ema-*.pt` and `golden-*.json` | Starting EMA weights and a comparison every 25 iterations from 1,276 |
| `h2h-*.json` | 200 color-swapped pairs against EMA 1,251 every 100 iterations from 1,351, with limit adjudications recorded |
| `sf2600-001751/results.json` | 750 games against Stockfish at UCI Elo 2600, 40,000 nodes, with 512 simulations for V2 |

Each golden metric lists its mean and a 95% interval from resampling source games. Positive changes favor the candidate. Multiply by 100 for percentage points. The `absolute` metric measures expected move score under the whole distribution. The `residual` subtracts the score of the baseline after fitting its logit scale on separate positions. The `top1` metric scores only the most probable move. The `value_error_reduction` metric measures the decrease in absolute expected-score error. The matched games test whether these changes improve playing strength.
