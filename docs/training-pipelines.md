# Where the chess model spends its training time

**Self-play replay now uses Rust by default and has no Python backend switch.**
On an RTX 5070 Ti, the same mixed replay workload took 179 ms per optimizer
step, down from 260 ms. That saves 81 ms per update, or 31% of the time.
The network, search budget and training objectives stayed the same.

## Square attention on PyTorch 2.16

Each of the three square blocks projects query, key and value together.
Attention now reads three views of that GPU buffer directly. The last
dimension stays contiguous. This removes nine copies per encoder pass
without changing the weights or checkpoint format.

These matched RTX 5070 Ti runs compare the same Rust replay stack at
`99e515e` with just this layout change. The earlier loader timings below
come from a separate benchmark.

| Workload | With copies | Shared buffer |
|---|---:|---:|
| BF16 encoder, CUDA graph replay, 32 boards | 94.55 µs | 85.58 µs |
| BF16 encoder, CUDA graph replay, 1,024 boards | 997.58 µs | 902.90 µs |
| Supervised GPU step, 16,376 tokens | 133.63 ms | 130.73 ms |
| RL learner update including replay | 185.02 ms | 183.00 ms |
| Self-play neural evaluations per second | 87,732 | 87,866 |
| Self-play positions searched per second | 422.6 | 428.0 |
| Usable positions from completed games per second | 244.6 | 243.3 |

The supervised comparison reused one packed batch of 214 games and
measured 40 warm steps per layout across two runs each. GPU throughput
rose from 122,550 to 125,262 tokens per second. Peak allocated memory stayed
near 9.65 GiB. This excludes input stalls. The RL medians use ten
alternating three-update blocks per layout on the same 8,405 supervised
positions. The small learner gain varied across blocks.

Collection used actor 2451, three workers, 96 concurrent games and 256
full-search simulations. Each layout ran three 22-second windows after
warmup. Games crossing a window boundary affect completed counts. The
results show no clear overall collection gain. On the replay sample,
compiled BF16 legal-move and outcome probabilities matched exactly.
Floating-point intermediates and training trajectories can still differ.

The profiler showed that PyTorch already fused residual additions with
normalization. Sharing QKV storage reduced the 32-board encoder from 45
to 36 GPU operations. Caching the relative bias as well saved another
3.4 µs at 32 boards but cost 12.7 µs at 1,024. Adding a first-layer QKV
lookup to that combination changed the highest-probability legal move on
138 of the 8,405 replay positions. Neither cache is enabled.

## Supervised pretraining

The CPU prepares the next games while the GPU trains on an earlier batch.
The six workers below are processes. Each runs the same parsing and packing
steps on a different shard. Prefetch depth two means up to twelve outstanding
batches across the workers.

```mermaid
flowchart TD
    HF[("Hugging Face · Lichess monthly Parquet files")]
    HF --> D["CPU · Python + Arrow<br/>Select months, shard, filter Elo, bots and time control, shuffle"]
    subgraph W["6 DataLoader workers in parallel · each runs these steps in order"]
      P["CPU · python-chess<br/>Parse PGN and encode the board before each move"]
      E["CPU · Python<br/>Start token, previous move, played move, Elo and evaluation labels"]
      B["CPU · Python + PyTorch<br/>Pack whole games up to 16,384 tokens and calculate offsets"]
      P --> E --> B
    end
    D --> P
    B --> Q["CPU · PyTorch pinning thread<br/>Prefetch 2 batches per worker"]
    Q --> M["GPU · CUDA<br/>Copy inputs and build a causal mask that separates games"]
    M --> F["GPU · compiled PyTorch, BF16<br/>Forward pass and move, value and moves-left losses"]
    F --> G["GPU · autograd<br/>Backpropagate gradients"]
    G --> O["GPU · StableAdamW and gradient clipping<br/>CPU · scheduler advances"]
    classDef host fill:#e8f1fa,color:#16395d,stroke:#7597b5
    classDef device fill:#ece7fa,color:#3d2866,stroke:#9586b9
    class D,P,E,B,Q host
    class M,F,G,O device
```

**Local timing sample.** One CPU thread read a cached, prefiltered training
excerpt and built a 214-game batch of 16,376 tokens. The GPU repeated that
batch with a disposable Square768 V2 model. CPU times are means of five runs
and GPU times are means of twelve runs, both after warmup. The timers
synchronized CUDA at stage boundaries. The CPU run excludes network,
multiworker scheduling and pinning. We did not time live Hugging Face delivery.

| Stage | Mean per batch |
|---|---:|
| Local Parquet read and conversion, 320 source rows | 2.2 ms |
| Parse games, extract annotations and encode positions | 382.0 ms |
| Build events | 16.1 ms |
| Collate CPU tensors | 29.5 ms |
| **One CPU producer, total** | **429.9 ms** |
| Zero gradients and build attention mask | 2.1 ms |
| Model input transfer, forward and loss | 45.0 ms |
| Backward | 86.7 ms |
| Clip, update and schedule | 3.1 ms |
| **GPU training loop, total** | **137.0 ms** |

These totals measure separate stages that can overlap. They cannot establish
six-worker throughput. Pretraining still uses the original loader. The human
move supplies the policy label. A preceding Stockfish annotation supplies the
value label when available, here for 1,859 tokens. Game results are metadata.

Sources include [train.py](../scripts/train.py), [the dataset](../src/imba_chess/data/lichess_dataset.py),
[the event builder](../src/imba_chess/data/event_builder.py) and [Square768 V2](../config/imba_chess_square768_v2.toml).

## Self-play and reinforcement learning

The human game supplies a **starting position**. Search then produces new
moves, legal policies, actor priors, visits and value estimates. The learner
trains on the continuation, with the prefix as context.

The [DRI-V2 objective](dri-v2.md) adds a pair of move comparisons during
collection. On a change of favorite, the raw actor and its 25-iteration
predecessor each search both candidate continuations. Replay stores the
scores. The learner recomputes the gap between its current odds and the
target odds on each pass. The beta-15 timings below predate these checks.

```mermaid
flowchart TD
    HF[("Hugging Face · Lichess")]
    HF --> S["CPU · Python producer process<br/>Filter, shuffle blocks of 10,000 rows, prefetch 2 blocks"]
    S --> P["CPU · Python<br/>Choose a legal prefix and journal the launch"]
    subgraph C["Collection · 3 processes sharing one GPU · 32 concurrent games per process"]
      A["CPU · Python scheduler + Rust chess and Gumbel tree<br/>Select moves and gather leaves"]
      I["GPU · batched PyTorch inference<br/>Score roots and leaves"]
      A --> I --> A
      A -->|Eligible disagreement| D["DRI-V2 · two actors, two moves<br/>64 simulations per nonterminal child"]
      D -->|Frozen scores| A
    end
    P --> A
    A --> T["CPU · Python parent<br/>Completed games with terminal results"]
    T --> U["CPU · Python + Rust<br/>Prepare fresh games while collection continues"]
    T --> R[("CPU · PyArrow<br/>Rolling Parquet replay, 500,000 positions")]
    R --> L["CPU · Python + Arrow<br/>Read older games on demand"]
    L --> X["CPU · Rust<br/>Rebuild boards, legal IDs, quality and value labels"]
    U --> B
    X --> B["CPU · Rust + Python<br/>Pack sparse rows and boards, wrap buffers as tensors"]
    B --> F["GPU · compiled PyTorch<br/>Transfer, game mask, policy and value losses, backward"]
    F -->|Next microbatch until 4| B
    F -->|After 4| O["GPU · clip, StableAdamW and moving average<br/>CPU · scheduler and checkpoint state"]
    O -->|Next actor| A
    classDef host fill:#e8f1fa,color:#16395d,stroke:#7597b5
    classDef rust fill:#dff4ed,color:#124b3c,stroke:#62a28f
    classDef device fill:#ece7fa,color:#3d2866,stroke:#9586b9
    class S,P,T,L host
    class A,D,U,X,B rust
    class F,I,O device
```

Collection and learning alternate. The parent can prepare fresh games during
collection. During training it draws whole games in queue order. An older
game needs a disk read and reconstruction unless already prepared. The CPU
runs Rust on the caller thread without a new pool. The beta-15 run used one
PyTorch CPU thread per process. This setting does not limit all I/O threads.

### What changed

1. [ReplayEncoder](../native/imba_chess_native/src/replay.rs) caches a dense
   move-to-ID lookup. One Rust call walks a trajectory, generates legal moves,
   validates the played move and target coverage, and encodes the 64 squares
   and board metadata. It verifies the terminal result and draw reason.
2. Rust calculates policy surprise, fills unvisited move values and blends
   outcome and search estimates. For beta 15 and DRI-V2 the value target combines 25%
   outcome, 25% current improved search and 50% of the mean over the next
   eight plies, all from the mover's perspective.
3. Rust pads legal IDs, masks, policies, priors and completed Q rows in
   recorded order. PyTorch views the packed CPU buffers with `frombuffer`.
   This avoids rebuilding those tensors from nested lists. Rust still copies
   into the buffers and the model still transfers data to the GPU.
4. [Python](../src/imba_chess/self_play/dataset.py) keeps validation of saved
   records, sampling, scalar columns, optional auxiliary labels, weights and
   diagnostics. [The learner](../src/imba_chess/self_play/trainer.py) retains
   the same optimizer, accumulation and checkpoint behavior.

| Timed work | Previous | Rust replay |
|---|---:|---:|
| Reconstruct 64 decoded games | 265.1 ms | 35.4 ms |
| Pack eight microbatches | 48.1 ms | 17.9 ms |
| **Total CPU preparation** | **313.1 ms** | **54.0 ms** |
| **Compiled optimizer step including replay reads** | **260.0 ms** | **178.9 ms** |
| Supervised positions per second in training | 10,775 | 15,659 |

Each row reports an independent median. The CPU comparison used 7,576
context tokens. The compiled comparison used the beta-15 actor at iteration
2451, with 47 fresh games already prepared and 42 older games read from
replay. Each of six timed blocks per version used the same 89 games and
8,405 supervised positions over three updates. Four microbatches of up to
1,024 context tokens formed each update. The two implementations alternated
on a single disposable model after compilation and warmup. No experiment
checkpoint was updated. All output tensors and diagnostics matched exactly
over 774 batches covering 5,661 games and 499,967 supervised positions.

| Separate synchronized profile of one update | Mean over 12 steps |
|---|---:|
| CPU read and decode older games | 58.5 ms |
| CPU reconstruct older samples | 11.7 ms |
| CPU pack all samples and compute diagnostics | 11.3 ms |
| GPU transfers, mask, forward and loss | 35.1 ms |
| GPU backward | 57.7 ms |
| Gradient clipping, update and moving average | 6.1 ms |

The profile places extra synchronization barriers between stages. The
throughput comparison synchronizes at block boundaries. Stage times include
host dispatch and exclude small amounts of bookkeeping.

**Overall impact.** In the earlier beta-15 log, iteration 2450 spent 159.7 s
collecting 642 games and 12.3 s on 42 learner steps. At 81 ms saved per
update, that would save about 3.4 s per iteration, roughly 2% of those two
phases combined if collection stayed unchanged. This projection excludes
evaluation and checkpoint overhead. No full iteration or strength match
was run for this benchmark.

See [streaming](../src/imba_chess/self_play/streaming.py),
[the collection workers](../src/imba_chess/self_play/workers.py),
[the training driver](../scripts/run_self_play.py),
[the default DRI-V2 configuration](../config/self_play.toml) and
[the timed beta-15 configuration](../config/self_play_preference_beta15.toml).
