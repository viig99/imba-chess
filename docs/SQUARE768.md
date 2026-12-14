# Square768 local campaign

The separate `SquareHSTUChessModel` runs three 64-wide two-head board layers and six 768-wide history layers. The global policy gets an additional history-conditioned source/destination score. It retains distinct logits for promotions. Both ordinary and cached inference use the same readout. Use `build_chess_model` with the supplied model configs. Existing v4 checkpoints and defaults remain unchanged.

From the repository root with the project environment and native extension installed, run

```bash
nice -n 10 bash scripts/run_square768.sh
```

The run needs the existing static UCI vocabulary, Hugging Face Lichess training stream, local validation corpus `artifacts/corpus/v4_val_no_bots_125k.parquet`, and the usual 4,096 self-play seeds. The final comparison uses `artifacts/checkpoints_keep/flatten53250_supervised_last_checkpoint.pt` and the archived `artifacts/transfer-2026-12-11/data.pt`. These local assets are excluded from Git. Run in an empty campaign directory for a new experiment. Repeating the command with existing artifacts resumes from the latest recovery files. The training loader starts a fresh stream on restart.

## Training and handoff

- Pretrain from scratch with the v4 data, Elo weighting, annotated Lichess WDL targets, moves-left loss, BF16 and StableAdamW. The 16,384-token cap and 25,000 steps per epoch preserve the nominal 409.6M tokens per epoch. Six data workers, two prefetched batches each, and three compiler workers leave CPU capacity for interactive use. The 69% CUDA allocator limit applies per process. It does not impose a global GPU utilization cap.
- Check the full validation split each epoch. The original flattened RL initialization measured 47.8382% top-1 and 95.3420% top-10 across 100,000 games with 7,607,425 tokens. Its cross-entropy was 1.658228. Only stop early and publish `artifacts/checkpoints_square768/matched.pt` when both accuracy thresholds are reached on that split. Training ends after at most 100 epochs. No match means no RL.
- Add three zeroed auxiliary value heads. Run 16 iterations of the existing Gumbel-256 recipe with 640 fresh games per iteration, three workers and 96 concurrent games. Self-play generates its own targets. The output lives under `artifacts/square768/rl`.
- Compare the original supervised player, the matched square player and its iteration-16 EMA on identical frozen self-play labels. Each gets a disposable copy, one pass of policy cross-entropy at 1e-5 on 257,452 training positions, and evaluation on 43,153 held-out positions before and after. The engine split is excluded. Read `artifacts/square768/transfer.json` for held-out KL reduction, top-move fixes and breaks. A larger KL reduction with higher net corrections would support better transfer. Account for different starting agreement. This single-seed diagnostic cannot establish sustained playing-strength gains.

The service log for the original local launch is `artifacts/square768/campaign.log`. The training wrapper also writes `artifacts/checkpoints_square768/train.log`. For a managed launch, use `systemctl --user status imba-square768` to check its state and `systemctl --user stop imba-square768` to stop it. A transient service does not auto-start after a reboot.
