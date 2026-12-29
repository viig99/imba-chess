# DRI-V2 · Learning from a change of favorite

The chess model predicts a move before it looks ahead. Search can discover a better one. **How much should that discovery change what the model will play next time?**

[DRI-V2 is the default self-play recipe](../config/self_play.toml). It keeps Preference Transfer with β = 15 and the V3 position target. It adds a single extra loss for a pair of moves. **Disagreement** selects the pair, **reliability** decides whether it qualifies, and **importance** sets its weight. The model's current odds determine how much work remains.

[![A real example of DRI-V2. The original actor prefers Ke8. Two reply checks support Kc8. The extra loss reaches zero at 2 to 1 odds for Kc8. The full objective also includes the base policy and position value.](dri-v2.svg)](dri-v2.svg)

[Open the vector diagram](dri-v2.svg) · [Training settings](#training-settings) · [Evidence](#why-use-it) · [Starting and resuming](#starting-and-resuming)

## One decision, two different questions

In [training game 2872 from the 2301 study](../.ael/evidence/dri-v2-2026-12-29.json), Black is in check after 59 half-moves. There are two legal replies. The original model assigns **91% to Ke8 and 9% to Kc8**. After looking ahead, the search distribution favors **Kc8**.

**Is Kc8 worth learning?** Force each candidate move on a separate copy of the same game history. Give the opponent a fresh search with 64 simulations and no exploration noise. Do that with two frozen models. Convert each result to Black's expected points, with one for a win and half for a draw.

| Model used for replies | Ke8 per 100 | Kc8 per 100 | Kc8 lead |
| --- | ---: | ---: | ---: |
| Checkpoint 2301 | 13.13 | 36.47 | +23.34 |
| Checkpoint 2276 | 11.78 | 38.01 | +26.23 |

The smaller lead is 23.34 points. Both estimates clear 5 points and the smaller one clears 10, so this pair gets full weight. A 7-point and a 12-point lead would give weight 0.7. A 4-point and a 25-point lead would give zero. The checkpoints share a training history, so they can agree and still be wrong.

**How much correction is left?** At the initial odds, Ke8 is about 10.1 times as likely as Kc8. The extra term asks for Kc8 to become twice as likely as Ke8. The missing log odds are approximately `ln(2 × 10.1) = 3.006`. The extra loss for this row starts at `0.25 × ½ × 3.006² ≈ 1.13`, falls to 0.060 at equal odds and reaches zero at 2 to 1. That leaves the base policy and position losses active. The target is a ratio between two moves, so on boards with more legal moves it implies no fixed absolute probability.

<details>
<summary>Replay the board</summary>

```text
3k2r1/p3n1pr/1p1Q3p/3pPP1q/2p5/P1P5/5P1P/1RB1R1K1 b - - 1 30
```

The original move is `d8e8`. Search recommends `d8c8`. The [example test](../tests/test_dri_v2.py) checks legality, the threshold and the initial change in the two move gradients.

</details>

## What the learner minimizes

Each supervised turn supplies the model with a board and its preceding moves. Human moves before takeover supply context. Only the self-play continuation provides training targets. Stockfish is used solely for evaluation in this stage.

### 1. Base policy over all legal moves

Let $p$ be the generating model's **clean** probabilities, $T$ the saved search distribution, $Q$ the completed move scores and $q$ the current learner probabilities. Each $Q$ is on a win-minus-loss scale. Unvisited moves receive the same mixed estimate used in Gumbel search. Only $q$ changes during learning.

$$
L_{\rm base}=\tfrac12\left[\underbrace{-\sum_i T_i\log q_i}_{\rm copy}+\underbrace{\sum_i q_i\log(q_i/p_i)}_{\rm anchor}-15\underbrace{\sum_i(q_i-p_i)Q_i}_{\rm gain}\right].
$$

- **Copy** the probabilities search assigns across the whole legal move list.
- **Anchor** the learner to the generating model. Concentrating probability on a previously unlikely move has a cost.
- **Gain** rewards putting more probability on moves with higher stored scores. The coefficient 15 scales this term alone.

### 2. Extra correction for one pair

The original favorite $A$ maximizes $p$. The proposed move $B$ maximizes $T$. The move played during exploration can differ from both. Ties use the first move in the stored legal order. These two identities and the reply scores stay frozen throughout replay.

For model $j$, let $s_j(m)$ be the expected score **for the original mover** after forcing $m$. The opponent is now on move, so use its improved-search loss probability plus half its draw probability. Use the exact score for a terminal child. If a visited reply checkmates the original mover, assign the move zero.

$$
g=\min_{j\in\{t,t-25\}}[s_j(B)-s_j(A)],\qquad
w=\mathbf{1}[g\geq 0.05]\min(1,g/0.10).
$$

The extra loss uses the current, unnormalized move scores $z_A,z_B$. Their difference is the log of the current odds for $A$ over $B$.

$$
h=\max(0,\log 2+z_A-z_B), \qquad
L_{\rm pair}=0.25\,w\,\frac{h^2}{2}.
$$

While the gap is positive, this term lowers $z_A$ and raises $z_B$ with equal gradient magnitudes of $0.25wh$ before averaging. It has no direct gradient on a third move or the value head. Shared parameters can still change other decisions. It offers **no guarantee against forgetting**.

A row gets zero extra weight on agreement, missing evidence, insufficient support, a fast turn, a duplicate exact history in the same collection phase, or a ply outside 16–478 inclusive. A saved pair with a different reply budget or lag is ineligible. Replay checks that the stored IDs still match both favorites and that all four scores are valid.

### 3. Position value

The main head predicts probabilities of loss, draw and win. Its target is **25% final outcome, 25% current improved search and 50% mean of the next eight improved searches**. All components use the original player's perspective. Swap loss and win for odd offsets. Once the game ends, fill the remaining slots with its result. The three auxiliary heads remain frozen and their loss weight is zero. There is no relative value loss.

For each microbatch the complete objective is

$$
L=\operatorname{mean}_{\rm policy}(L_{\rm base}+L_{\rm pair})
+\operatorname{mean}_{\rm continuation}\operatorname{CE}(Y_{\rm value},V).
$$

The policy mean includes **every policy-eligible turn**, including rows with zero extra weight. A batch with no eligible moves contributes zero policy loss. Fast turns in decided games still train the position value. The optimizer averages four microbatch losses per step and clips policy/shared and value-head gradients separately.

## Training settings

[Default configuration](../config/self_play.toml) · [β = 15 control](../config/self_play_preference_beta15.toml) · [October legacy configuration](../config/self_play_legacy.toml)

| Component | Default |
| --- | --- |
| Model | Square768 V2 with the checkpoint-compatible Aux3 layout |
| Starts | One quarter from the initial board and one quarter each from human prefixes of 1–30, 31–70 and 71–120 half-moves |
| Collection | 3 workers, 96 concurrent games in total, BF16 inference, carry games between phases, 640 completed training games per phase |
| Search | Gumbel, 256 simulations, up to 16 candidates, depth 32, value scale 0.5, no value rescaling |
| Decided games | After three consecutive root estimates agree on a winner at magnitude ≥ 0.98, use 64 simulations and up to 8 candidates, without noise. Other turns use full search. |
| Extra reply checks | Plies 16 through 478, two raw actors 25 iterations apart, 64 simulations per nonterminal child per actor, no noise |
| Pair correction | Minimum gap 0.05, full weight at 0.10, target odds 2, coefficient 0.25, squared shortfall |
| Replay | 500,000 continuation positions. Mix the fresh games with earlier games for a target of 2× the new position count. |
| Learner | StableAdamW, constant learning rate 0.00005, weight decay 0.01, gradient norm limit 2, four microbatches of up to 1,024 tokens, moving-average decay 0.995 |
| Value | Main weight 1, outcome/current/future weights 0.25/0.25/0.50, eight future half-moves, auxiliary weight 0 |

### What happens in a live run

1. The [collector](../src/imba_chess/self_play/collector.py) keeps the played move and its original search target. [Reply checks](../src/imba_chess/self_play/dri.py) use separate trees and random draws. Each turn is checked with its actual generating actor, including after a midgame weight refresh. The coordinator keeps only the first policy-eligible occurrence of an exact move history in a collection phase, in game completion order. The filter includes the human prefix. Two identical boards reached by different moves remain distinct.
2. Completed trajectories store the two move IDs, paired scores in `[proposed, original]` order, lag, budget, prior actor ID and evaluation count. The [replay loader](../src/imba_chess/self_play/dataset.py) reconstructs the weight. The [loss](../src/imba_chess/self_play/losses.py) recomputes the shortfall on every pass. No new search is needed during training.
3. Each completed collection phase saves the raw generating weights in `dri-actors/`. The [runner](../scripts/run_self_play.py) maintains a rolling history by content hash. Checkpoints retained for recovery can pin older snapshots. At the measured model size the active 25 snapshots alone use about 2.5 GiB. Keep this directory with the run.
4. **Warm-up lasts 25 iterations** on a new run or a switch from β = 15. Newly collected games use the base policy and V3 value loss until the exact prior actor exists. A switch at iteration 2601 would first check new turns at 2626. Previously stored β = 15 games continue contributing their original targets. Missing required snapshots or a digest mismatch on the selected reference stop the run.
5. In `metrics.jsonl`, check `dri_warmup_remaining` and `dri_actor`. During collection, `dri_checked` counts retained pairs with scores, `dri_supported` counts those passing both checks and `dri_neural_evaluations` counts reply evaluations on completed training games. During learning, `dri_supported_fraction` and `dri_active_fraction` use all eligible policy rows. An active pair still falls short of its target. `dri_loss` includes the 0.25 coefficient. These measures describe what the learner practiced.

## Why use it?

We chose DRI-V2 for its **paired game result**. The first-choice score fell slightly, and the external comparison remains uncertain.

| Final averaged players | DRI-V2 versus β = 15 | Conditional 95% interval |
| --- | ---: | ---: |
| Head-to-head, 256 simulations each, 2,400 games | 52.21% game score | 50.75% to 53.67% |
| First choice without model search, 667,034 held-out positions | −0.0212 percentage points | −0.0287 to −0.0136 |
| Score difference against SF2600, 1,500 games per method | +2.23 percentage points | −1.00 to +5.77 |

The [study record](../.ael/evidence/dri-v2-2026-12-29.json) covers two starts from one lineage, 2301 and 2451. From each start, three matched data orders used two passes over 5,632 games followed by 400 updates from 4,096 separate games. **158,190 of 422,992** proposed changes passed the gate. The checks used 107,703,477 additional neural evaluations, 30.23% of the gameplay evaluation count. This measures extra search work. Wall-clock overhead also depends on batching and hardware.

- **Head-to-head** gave 1,031 wins, 444 draws and 925 losses. The interval resamples 200 shared openings with both colors and all six comparisons together.
- **First choice** was the primary measure. Stockfish scored choices at 50,000 nodes. All six differences were negative. The interval resamples 12,170 held-out games within each window, keeping data orders together and weighting windows equally.
- **SF2600** used the first data order at each start. DRI-V2 scored 65.90% and β = 15 scored 63.67%. Both used 512 simulations against Stockfish 19 at 40,000 nodes. The gains were +4.33 points from 2301 and +0.13 from 2451. The interval resamples 15 matched batch indices.
- **Exploratory confidence check** gave DRI-V2 52.38% against a softened β = 15 player. Rescaling logits alone preserved that player's move order before search. This comparison leaves the mechanism of the game gain open.

The study generated its fixed replay with averaged models. Online collection uses raw models that change each iteration. Whether gains persist across new generations, recent opponents and equal compute budgets remains open. See the [AEL decision](../.ael/training/training.k), [research evidence](../.ael/research/evidence.k) and [campaign](../.ael/self_play/collection.k).

## Starting and resuming

Run from the repository root with the CUDA environment, native extension, vocabulary, monitor manifest, training stream access and a compatible Square768 checkpoint. Training artifacts are local. If you have only the supervised Square768 V2 checkpoint, [add the zeroed Aux3 readout](../scripts/add_auxiliary_value_head.py) once. Skip this step when `initial.pt` already exists.

```sh
uv run --no-sync python scripts/add_auxiliary_value_head.py \
  --checkpoint artifacts/square768_v2/supervised.pt \
  --output artifacts/square768_v2/initial.pt
```

This fresh run stops at 26, after the first phase with a lagged actor.

```sh
uv run --no-sync python scripts/run_self_play.py \
  --initialize artifacts/square768_v2/initial.pt \
  --output artifacts/dri-v2/rl --max-iterations 26
```

For an existing **DRI-V2** run, use `--resume` with the same output directory. For a paused **β = 15** run, explicitly supply `--config config/self_play_preference_beta15.toml` to keep that objective. To switch a β = 15 run, first ensure it is stopped at a fully checkpointed `collect` boundary, preserve a backup and check the stream and replay paths. The following command changes the chosen run **in place**. Set `RUN_DIR` to that run directory.

```sh
uv run --no-sync python scripts/run_self_play.py \
  --resume --output "$RUN_DIR" \
  --previous-config config/self_play_preference_beta15.toml
```

The migration preserves the optimizer, moving average, replay and stream cursor. Newly started runs and deliberate migrations use the new settings. Merely updating the checkout leaves existing state alone. Historical campaign wrappers select their own recipes and can stop at a `STOP` marker. The direct runner continues by default and handles SIGINT or SIGTERM for a graceful stop. Avoid running it concurrently with a campaign wrapper.

[Implementation tests](../tests/test_dri_v2.py) cover the study example, gradient signs and scale, worker ownership, warm-up, history rollover, migration and recovery. Run `uv run --no-sync python -m pytest -q tests/test_dri_v2.py` for the CPU checks and append `-m extended` for the CUDA comparison.
