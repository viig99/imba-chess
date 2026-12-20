# Fixed β = 15 continuation

This run continues the square transformer from the V3 iteration 2126
checkpoint through 2151. The [replay sweep](preference-beta.md) and
[gradient comparison](preference-v4c.md) motivated this trial. They leave
the effect on playing strength open.

Only the coefficient on the expected move-quality gain changes. With
generating probabilities A, student P, fixed search distribution T and
completed move scores Q, the policy loss on eligible positions is

```text
0.5 × (CE(T, P) + KL(P ‖ A) − 15 × sum((P − A) × Q))
```

The V3 position loss is unchanged. Earlier configs default to 10 and
retain their original checkpoint identifiers. The new configuration has
its own identifier and output directory.

## Run or resume

Use the project environment with CUDA and the training artifacts available
under the repository root. The initial transition expects the V3 campaign
to have a STOP marker at `artifacts/preference-v3/long/STOP` and to release
its lock at the 2126 collection boundary. It verifies the source checkpoint,
replay manifest and stream cursor before publishing the new branch. It
retains model weights, moving average, optimizer moments, scheduler, RNG
states, position counters, replay and the opening stream. The original
directory remains a separate resumption point.

```bash
uv run --no-sync python -u scripts/preference_beta15.py
```

The destination is `artifacts/preference-beta15/long`. Use its own `STOP`
file to request a pause between blocks. Check that the campaign is idle
before clearing that marker and repeating the command. Keep the V3
reference weights and the V2 Stockfish benchmark identity available.

## Evaluation schedule

- At 2136 and 2151, measure the averaged model against the starting EMA
  at 2126 on the existing Stockfish-labelled positions. The golden JSON
  stores score changes as fractions. Multiply by 100 for percentage points.
- At 2151, play 200 opening pairs against each EMA from 2126, 2051, 1951
  and 1601. Then run the existing 750-game SF2600 benchmark. These are
  scheduled evaluations. A single continuation cannot isolate the effect
  of β from extra training or different self-play games.
