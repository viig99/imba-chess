# imba-chess

Can a chess model keep a move it only found by looking ahead? Imba learns from human games, searches during self-play and trains on the differences between its first instinct and what it found.

[![White to move. Bishop or rook? Watch how the chess model learns.](docs/inside-imba.png)](Inside-Imba.mp4?raw=true)

**[Watch How the Chess Model Learns](Inside-Imba.mp4?raw=true)** · 2 min 52 s · 1440p at 60 fps with narration, captions and original music · [Text transcript with timestamps](docs/inside-imba.vtt) · [Earlier 38-second film](Inside-One-Move.mp4?raw=true)

## Results through December 19, 2026

**V3 improved position estimates against its starting checkpoint. We still haven't established that it plays stronger chess.** The latest completed position test is at 1926, the latest paired match at 1851 and the latest Stockfish match at 1751.

| Averaged checkpoint | Wins | Draws | Losses | Score vs SF2600 |
| --- | ---: | ---: | ---: | ---: |
| Square768 V2 · 128 | 386 | 195 | 169 | 64.47% |
| Square768 V2 · 1225 | 385 | 206 | 159 | 65.07% |
| Preference V2 · 1601 | 350 | 214 | 186 | 60.93% |
| Preference V3 · 1751 | 380 | 192 | 178 | 63.47% |

Each checkpoint played 750 games, half with each color. Imba used 512 Gumbel simulations per move against Stockfish set to Elo 2600 and 40,000 nodes. Draws count half. The change from 1601 to 1751 was **+2.53 percentage points** with an exploratory 95% interval of **−3.67 to +8.73** across 15 matched seed batches. The score at 1751 was 1.60 points below 1225. These are selected checkpoints across several training changes.

| V3 check | Result | 95% interval |
| --- | ---: | ---: |
| 1851 vs 1601, 400 games | 51.00% | 47.75 to 54.13% |
| 1851 vs 1751, 400 games | 51.63% | 48.50 to 54.75% |
| 1926 vs 1601, reduction in position error | +0.234 pp | +0.104 to +0.367 pp |
| 1926 vs 1601, change in first-choice score | +0.135 pp | −0.169 to +0.444 pp |

The matches reverse colors on 200 openings with 256 simulations per move. The position test uses independent Stockfish scores on 3,520 positions from 704 held-out games. We resample openings for matches and games for positions. All 13 V3 first-choice intervals through 1926 include zero. The position error reduction roughly offsets the 0.243-point increase seen in V2 from 1301 to 1601.

**Do better moves stick?** At 1751, Imba's first choice scored higher than at 1601 on 156 boards and lower on 165. Rechecking those 156 at 1926, it kept the same move on 92, found another improvement on 15, reverted to the original move on 48 and picked a worse alternative on one. Across all boards at 1926, there were 194 improvements and 190 regressions against 1601. Every positive difference counts, even a near-tie. This tracks changes in the averaged model and cannot tell us which changes search taught it.

[Snapshot data and interval methods](docs/preference-v3-1926.json) · [Evaluation protocol](.ael/evaluation/evaluation.k)

## One move explains preference transfer

In a self-play game at iteration 1717, White had two ways to take the pawn on g7.

| Move | Probability before search | Search estimate out of 100 |
| --- | ---: | ---: |
| Bishop takes g7 | 79.64% | 60.54 |
| Rook takes g7 with check | 12.21% | 96.62 |

The game went **36.Rxg7+ Bxg7 37.Qxg7#**. The bishop on h6 protects the queen. The only other legal reply, **36...Kxh6**, allows **37.Qh8#**. You can replay both from `5Q2/5ppk/p1p1p2B/3r3P/P2b4/5q2/1P3P2/K5R1 w - - 0 36`.

1. **Cross-entropy** teaches the model to copy the probabilities recommended by search. Here search puts almost all the weight on the rook.
2. **Preference transfer** also asks how much better the new probabilities would score under the same saved estimates. Moving ten percentage points from bishop to rook would add `0.10 × (96.62 − 60.54) = 3.61` points out of 100. That's an illustration for this position. The actual training update can be smaller or larger.
3. **A penalty for moving too far** from the original probabilities limits the influence of noisy estimates. The search scores stay fixed during this calculation. It trains the move predictor and shared layers. A separate loss teaches the model to evaluate a position.

V1 combines cross-entropy and the score-based term in equal parts. [The exact loss](.ael/training/training.k) uses win probability minus loss probability. V2 kept the move loss, disabled the three auxiliary value losses and split the main value target evenly between game result and current search. **V3 changes only that target** to 25% result, 25% current search and 50% average of the next eight searches. Each estimate is viewed from the original player's side. If play ends early, the result fills the remaining slots. Relative value loss stays off.

## What the model sees

**[Pre-training](config/imba_chess_square768_v2.toml)** uses standard Lichess games from January 2021 through June 2025, excluding bots. The minimum average rating is 2,000 and estimated time is at least three minutes. Sequences span up to 512 tokens, packed into batches of up to 16,384 tokens. Next-move cross-entropy gives a 2,800-rated player four times the weight of a 2,000-rated player. Engine annotations supervise loss, draw and win probabilities. A smaller objective predicts the log of remaining half-moves. At step 325,000 the model matched 53.31% of next moves and put 97.39% in its top ten on 100,000 July validation games.

**The square transformer** represents all 64 squares, including empty ones. Three layers with two heads each exchange information between 64-feature square tokens. Each head learns how much to favor a signed rank and file offset wherever it occurs. The film shows the actual bias tables from checkpoint 1751. Diagonals, straight lines and knight jumps appear in different heads. These weights show learned geometry, only one part of the attention calculation. Six 768-wide layers with 12 heads read the game history. Move scores include a direct interaction between origin and destination. Four learned queries pool information for the value prediction.

**[Post-training](config/self_play_preference_v3.toml)** starts one quarter of games from the initial board. The remaining quarters use human continuations after 1–30, 31–70 or 71–120 half-moves. Gumbel noise gives less likely moves a chance to enter a shortlist of up to 16. Search tests replies and repeatedly halves the field, normally spending 256 simulations. Fast 64-simulation turns in decided games train only position value. Each iteration adds about 640 games to a rolling window of 500,000 positions with a 2× reuse target.

## Picking up the study

The [AEL specification](.ael/system.k) records [research priorities](.ael/research/priorities.k) and the [campaign](.ael/self_play/collection.k). For the live run, read `artifacts/preference-v3/long/rl/state.json` first. Check for an active runner before launching another. A checkout includes the code and snapshot. Checkpoints, replay shards, stream state, the Lichess source, monitor seeds and golden labels are separate artifacts.

```sh
ael map
ael inspect decision.research_focus --full
ael inspect flow.preference_campaign --full
ael check --strict
uv run python scripts/build_static_move_vocab.py --config config/imba_chess_square768_v2.toml
uv run --extra dev python -m pytest -q tests/test_preference_v3.py
```

With the original CUDA environment and artifacts restored, [preference_v3.py](scripts/preference_v3.py) takes a V2 run paused at 1601 through 1751. [extend_preference_v3.py](scripts/extend_preference_v3.py) checks the 1751 benchmark, runs through 1951 and schedules another SF2600 match. Use `uv run --no-sync python scripts/extend_preference_v3.py` to resume the extension. A `STOP` file in the branch's `long` directory requests a pause between blocks. The next question is whether new first-choice improvements persist across updates and translate into repeated gains against recent opponents.
