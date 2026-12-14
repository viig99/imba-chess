from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional, TypeVar

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

DEFAULT_CONFIG_PATH = Path("config/imba_chess_v4.toml")


@dataclass(frozen=True)
class DatasetConfig:
    min_avg_elo: int = 2000
    test_min_avg_elo: Optional[int] = None
    # Minimum estimated game duration (base + 40 * increment seconds); None disables.
    min_time_control_sec: Optional[int] = None
    split: str = "train"
    dataset_name: str = "Lichess/standard-chess-games"
    train_start_month: Optional[str] = None
    train_end_month: Optional[str] = None
    val_start_month: Optional[str] = None
    val_end_month: Optional[str] = None
    test_start_month: Optional[str] = None
    test_end_month: Optional[str] = None
    val_max_games: Optional[int] = None
    test_max_games: Optional[int] = None
    cache_dir: Optional[str] = None
    parquet_batch_size: int = 2048
    max_seq_len: Optional[int] = None
    shuffle_train_month_files_on_start: bool = False
    train_month_shuffle_seed: Optional[int] = None
    # Game-level shuffle buffer for the train stream; 0 disables.
    train_shuffle_buffer_size: int = 0
    # Replay a corpus materialized by scripts/materialize_corpus.py instead of
    # streaming from HuggingFace. Removes an ~8 minute per-run stall and makes
    # short experiments practical. TRAIN SPLIT ONLY -- it is a single captured
    # stream, so re-sharding it would slice a different sequence than sharding
    # slices upstream and would silently mis-align the (game_id, ply) keys that
    # join rollout/eval targets to training (see stream()).
    local_corpus_path: Optional[str] = None
    # Optional deterministic validation corpus materialized by
    # scripts/materialize_corpus.py. Validation runs with one loader process,
    # so unlike the train corpus this needs no worker-sharding protocol.
    val_local_corpus_path: Optional[str] = None


@dataclass(frozen=True)
class VocabConfig:
    path: str = "artifacts/move_vocab_static_uci.json"
    include_unk: bool = False


@dataclass(frozen=True)
class BoardStateConfig:
    en_passant: str = "legal"
    halfmove_max: int = 100
    halfmove_bucket_size: int = 2
    fullmove_max: int = 200
    fullmove_bucket_size: int = 2


@dataclass(frozen=True)
class DataloaderConfig:
    max_tokens_per_batch: int = 6144
    rank: Optional[int] = None
    world_size: Optional[int] = None
    num_workers: int = 0
    pin_memory: bool = False
    prefetch_factor: Optional[int] = None
    persistent_workers: bool = False


@dataclass(frozen=True)
class ModelConfig:
    model_dim: int = 384
    linear_hidden_dim: int = 128
    attention_dim: int = 128
    num_heads: int = 4
    num_layers: int = 6
    board_encoder_layers: int = 2
    board_encoder_heads: int = 4
    square_readout: bool = False
    square_relative_bias: bool = False
    square_value_queries: int = 0
    dropout: float = 0.1
    max_position_embeddings: int = 6144
    halfmove_vocab_size: int = 128
    fullmove_vocab_size: int = 128
    ignore_index: int = -100
    relative_attention_bias: str = "position"
    label_smoothing: float = 0.0
    elo_weight_min_elo: int = 2200
    elo_weight_max_elo: int = 2800
    elo_loss_weight_alpha: float = 1.0
    elo_loss_weight_strength: float = 0.0
    # Value head: side-to-move WDL trained ONLY on plies that carry a Lichess
    # Stockfish eval (stockfish_evals.winpercent_wdl). Enabling it turns on
    # [%eval] parsing for every split; unannotated plies have zero value weight.
    enable_value_head: bool = False
    enable_auxiliary_value_head: bool = False
    # Number of 3-way WDL readouts in the auxiliary head (one per TD horizon).
    auxiliary_value_heads: int = 1
    value_loss_weight: float = 0.15
    # Value readout depth/width. Defaults reproduce the original
    # single-hidden-layer head, so existing checkpoints keep loading.
    value_head_width: Optional[int] = None
    value_head_blocks: int = 0
    value_head_expansion: int = 2
    moves_left_loss_weight: float = 0.05


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    steps_per_epoch: int = 1_000_000
    eval_every_steps: int = 100_000
    log_every_steps: int = 100
    full_val_every_epochs: int = 1
    fast_val_max_games: int = 10_000
    max_lr: float = 1e-3
    lr_start_factor: float = 0.1
    lr_end_factor: float = 0.5
    onecycle_warmup_fraction_first_epoch: float = 0.1
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    seed: int = 42
    deterministic_eval: bool = True
    eval_num_workers: int = 0
    save_last_every_steps: int = 100_000
    last_checkpoint_keep: int = 1
    optimizer_triton: bool = True
    optimizer_kahan_sum: bool = True
    compile_model: bool = False
    device: str = "auto"
    dtype: str = "bfloat16"
    checkpoint_dir: str = "artifacts/checkpoints"
    checkpoint_keep: int = 3


@dataclass(frozen=True)
class EvalVsStockfishConfig:
    games: int = 1000
    max_plies: int = 512
    seed: int = 42
    stockfish_path: str = "/usr/bin/stockfish"
    stockfish_time_sec: Optional[float] = 0.05
    stockfish_nodes: Optional[int] = None
    stockfish_depth: Optional[int] = None
    stockfish_threads: int = 1
    stockfish_hash_mb: int = 64
    stockfish_limit_strength: bool = False
    stockfish_elo: Optional[int] = None
    ladder_elos: Optional[str] = "2400"
    ladder_games_per_segment: Optional[int] = None
    include_full_strength_segment: bool = False
    device: str = "auto"
    model_move_policy: str = "value_search_halving"
    search_lambda: float = 0.05
    search_budget: int = 2048
    search_top_m: int = 16
    halving_rounds: int = 0
    search_refutation_top_r: int = 4
    search_expand_top: int = 3
    search_max_depth: int = 4
    opening_random_plies: int = 0
    debug_trace_games: int = 0
    debug_trace_max_plies: int = 80
    debug_topk: int = 5
    save_games: bool = True
    save_games_dir: str = "artifacts/eval/games"
    # Games run concurrently via BatchScheduler, merging their root-eval/
    # search decode waves and sf_move engine calls into shared calls per
    # tick. 1 (default) is byte-identical in call sequence to the
    # pre-scheduler sequential driver.
    concurrent_games: int = 1

    def __post_init__(self):
        if self.model_move_policy not in ("gumbel", "value_search_halving", "policy", "policy_q",
                                         "puct", "puct_variance", "puct_v", "puct_rpo", "puct_variance_rpo"):
            raise ValueError("unsupported model_move_policy")


@dataclass(frozen=True)
class RepoConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    board_state: BoardStateConfig = field(default_factory=BoardStateConfig)
    vocab: VocabConfig = field(default_factory=VocabConfig)
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval_vs_stockfish: EvalVsStockfishConfig = field(
        default_factory=EvalVsStockfishConfig
    )


def load_repo_config(path: str | Path | None = None) -> RepoConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return RepoConfig()

    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)

    known_sections = {field.name for field in fields(RepoConfig)}
    unknown_sections = sorted(set(payload) - known_sections)
    if unknown_sections:
        raise ValueError(
            f"Unknown sections in {config_path}: {', '.join(unknown_sections)}"
        )

    return RepoConfig(
        dataset=_read_section(DatasetConfig, payload.get("dataset", {}), "dataset"),
        board_state=_read_section(
            BoardStateConfig, payload.get("board_state", {}), "board_state"
        ),
        vocab=_read_section(VocabConfig, payload.get("vocab", {}), "vocab"),
        dataloader=_read_section(
            DataloaderConfig, payload.get("dataloader", {}), "dataloader"
        ),
        model=_read_section(ModelConfig, payload.get("model", {}), "model"),
        training=_read_section(TrainingConfig, payload.get("training", {}), "training"),
        eval_vs_stockfish=_read_section(
            EvalVsStockfishConfig,
            payload.get("eval_vs_stockfish", {}),
            "eval_vs_stockfish",
        ),
    )


T = TypeVar("T")


def _read_section(section_type: type[T], raw: Any, section_name: str) -> T:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{section_name}] must be a table")

    allowed = {field.name for field in fields(section_type)}
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        unknown_csv = ", ".join(unknown)
        raise ValueError(f"Unknown keys in [{section_name}]: {unknown_csv}")

    return section_type(**dict(raw))
