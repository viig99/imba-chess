import ael
import ael.impl
import ael.ref

ael.Component("chess_core") {
    title = "Native chess rules"
    statement = "Maintains board state, encodes positions, generates legal moves and determines when a chess game ends."
    runtime = "Rust exposed through PyO3"
    forbids = [ael.Forbid(ref.component("native_search")) {reason = "Board rules must work without a search tree or neural evaluator."}]
}
impl.Bind(ref.component("chess_core")) {
    owns = [impl.glob("native/imba_chess_native/src/${name}.rs") for name in ["bitboard", "board", "board_builder", "board_state", "castle_rights", "chess_move", "enums", "terminal"]]
}

ael.Component("native_search") {
    title = "Native search kernel"
    statement = "Maintains Gumbel search trees and batches leaf requests and legal move projection for inference."
    runtime = "Rust exposed through PyO3"
    uses = [ref.component("chess_core")]
}
impl.Bind(ref.component("native_search")) {
    owns = [impl.glob("native/imba_chess_native/src/${name}.rs") for name in ["gumbel", "gumbel_tree", "leaf_eval", "move_projector"]]
}

ael.Component("native_extension") {
    title = "Native Python extension"
    statement = "Exports the native board and tree primitives through the Python extension used by the runtime."
    uses = [ref.component("chess_core"), ref.component("native_search")]
}
impl.Bind(ref.component("native_extension")) {
    owns = [impl.glob("native/imba_chess_native/src/lib.rs"), impl.glob("native/imba_chess_native/src/replay.rs")]
}

ael.Component("data") {
    uses = [ref.component("inference"), ref.component("runtime")]
    title = "Chess data and replay"
    statement = "Builds packed position histories from games and persists self-play samples for later training."
}
impl.Bind(ref.component("data")) {owns = [impl.glob("src/imba_chess/data/**")]}

ael.Component("model") {
    uses = [ref.component("data")]
    title = "Chess sequence models"
    statement = "Predicts move logits and outcome distributions from board positions and their causal game histories."
}
impl.Bind(ref.component("model")) {owns = [impl.glob("src/imba_chess/model/**")]}

ael.Component("inference") {
    uses = [ref.component("data"), ref.component("evaluation"), ref.component("model"), ref.component("search")]
    title = "Batched model inference"
    statement = "Evaluates root and leaf positions and manages grouped or tensor decode workspaces and history caches."
}
impl.Bind(ref.component("inference")) {
    owns = [impl.glob("src/imba_chess/eval/${name}.py") for name in ["batch_scheduler", "cozy_bridge", "decode_workspace", "inference_runtime", "merged_executors", "position_evaluator"]]
}

ael.Component("search") {
    uses = [ref.component("evaluation"), ref.component("inference")]
    title = "Move search"
    statement = "Spends a configurable inference budget on legal continuations and returns a played move and training targets."
}
impl.Bind(ref.component("search")) {
    owns = [impl.glob("src/imba_chess/eval/${name}.py") for name in ["gumbel_search", "puct_search", "search", "search_options", "search_study"]]
}

ael.Component("evaluation") {
    uses = [ref.component("data"), ref.component("inference"), ref.component("model")]
    title = "Strength evaluation"
    statement = "Measures playing strength with engine matches and diagnoses policy and value with fixed reference positions."
    satisfies = [ref.requirement("comparable_strength")]
}
impl.Bind(ref.component("evaluation")) {
    owns = [impl.glob("src/imba_chess/eval/${name}.py") for name in ["__init__", "engine_pool", "game_animation", "game_gif", "golden", "ignite_evaluator", "metrics"]]
}

ael.Component("self_play") {
    uses = [ref.component("data"), ref.component("inference"), ref.component("runtime"), ref.component("search")]
    title = "Self-play collection"
    statement = "Collects completed games under frozen actor weights and feeds labelled positions through a rolling replay window."
}
impl.Bind(ref.component("self_play")) {
    owns = [impl.glob("src/imba_chess/self_play/${name}.py") for name in ["__init__", "collector", "config", "dataset", "dri", "evaluation", "regret", "runtime", "seeds", "stockfish", "streaming", "workers"]]
}

ael.Component("training") {
    uses = [ref.component("data"), ref.component("model"), ref.component("self_play")]
    title = "Self-play learner"
    statement = "Updates policy and value heads from replay and maintains the evaluation EMA and optimizer state."
}
impl.Bind(ref.component("training")) {
    owns = [impl.glob("src/imba_chess/self_play/trainer.py"), impl.glob("src/imba_chess/self_play/losses.py"), impl.glob("src/imba_chess/optim.py")]
}

ael.Component("tooling") {
    uses = [ref.component("data"), ref.component("evaluation"), ref.component("inference"), ref.component("klent"), ref.component("model"), ref.component("runtime"), ref.component("search"), ref.component("self_play"), ref.component("training")]
    title = "Commands and campaigns"
    statement = "Connects the library to training, matches, benchmarks, research scripts and repeatable experiment campaigns."
}
impl.Bind(ref.component("tooling")) {owns = [impl.glob("scripts/**")]}

ael.Component("runtime") {
    title = "Shared runtime services"
    statement = "Loads config and supplies process shutdown and early stopping utilities used by training commands."
}
impl.Bind(ref.component("runtime")) {
    owns = [impl.glob("src/imba_chess/${name}.py") for name in ["__init__", "config", "plateau", "process"]]
}

ael.Component("klent") {
    uses = [ref.component("data"), ref.component("evaluation"), ref.component("inference"), ref.component("model"), ref.component("runtime"), ref.component("self_play"), ref.component("training")]
    title = "Alternative self-play learner"
    statement = "Provides a separate experimental learner and collector for KL-regularized policy updates and search-free studies."
}
impl.Bind(ref.component("klent")) {owns = [impl.glob("src/imba_chess/klent/**")]}

ael.Requirement("comparable_strength") {
    title = "Comparable playing strength"
    statement = "Researchers compare checkpoints with a controlled SF2600 match and disclose the match budget and outcome counts."
}
