import ael
import ael.impl
import ael.ref

ael.Requirement("square_aware_history") {
    title = "Square-aware history model"
    statement = "The model represents current board geometry and causal game history for both next-move prediction and outcome estimation."
}

ael.Interface("position_history") {
    title = "Position history input"
    statement = "The input carries the board before each move, its previous move and metadata in game-local causal order."
    mechanism = "format"
    description = "Structured square pieces, side to move, castling, en passant and clock buckets feed position events. Packed batches track game boundaries. The target remains a UCI move ID from the canonical static vocabulary."
}
impl.Bind(ref.interface("position_history")) {
    code = [impl.file("src/imba_chess/data/board_state.py"), impl.file("src/imba_chess/data/event_builder.py"), impl.file("src/imba_chess/data/packing.py")]
}

ael.Invariant("canonical_square_vocab") {
    title = "Canonical square vocabulary"
    statement = "Square readout uses the same canonical static UCI move IDs during training, search and checkpoint evaluation."
    scope = [ref.component("model").operation("build_square_model")]
}
impl.Bind(ref.invariant("canonical_square_vocab")) {
    verified_by = [impl.symbol("test_square768_handoff")]
    unverified = [impl.Gap {reason = "The handoff test checks vocabulary rejection and training/inference agreement. Exhaustive promotion coverage across decoders remains open."}]
}

ael.Operation(ref.component("model"), "build_square_model") {
    title = "Build Square768 V2"
    statement = "Builds a causal HSTU with square-level policy readout and optional geometric bias and spatial value pooling."
    description = "The V2 recipe uses three width-64 two-head board blocks and six width-768 twelve-head history blocks. The move head adds a history-conditioned 32-dimensional from-to interaction to the base logits, retaining distinct promotion logits. Board attention uses a learned 15 by 15 table per head for signed key-minus-query rank and file offsets. Four history-conditioned queries pool the 64 board squares, project the concatenation to width 768 and add it to the value input. The Aux3 variant exposes three WDL heads alongside the main WDL."
    errors = {incompatible_config = "Reject V2-specific options without square readout and reject a noncanonical move vocabulary."}
    satisfies = [ref.requirement("square_aware_history")]
    preserves = [ref.invariant("canonical_square_vocab")]
}
impl.Bind(ref.component("model").operation("build_square_model")) {
    code = [impl.symbol("build_chess_model"), impl.symbol("RelativeSquareBias"), impl.symbol("SquareHSTUV2::board_value_input"), impl.file("config/imba_chess_square768_v2.toml"), impl.file("config/imba_chess_square768_v2_aux3.toml")]
    verified_by = [impl.symbol("test_square768_v2"), impl.symbol("test_v2_tensor_search_agrees_with_grouped_decode")]
    unverified = [impl.Gap {reason = "Unit tests exercise geometry indexing, gradients, value handoff and CPU FP32 decode parity. They do not establish the independent contribution of either spatial change or exhaustive BF16 CUDA parity."}]
}

ael.Decision("square768_v2_geometry") {
    title = "Explicit board geometry"
    statement = "Square768 V2 keeps a compact board encoder and adds direct spatial paths for policy and value."
    rationale = "Move identities have natural origin and destination squares, and value can benefit from attending to different board regions depending on game history. The pre-Square persistent-square retrofit consumed substantially more compute and failed to establish a match advantage. The V2 design changes bias and pooling together."
    governs = [ref.component("model").operation("build_square_model"), ref.interface("position_history")]
    rejected_alternatives = {persistent_square_retrofit = "The tested retrofit reached about 30% of baseline training throughput, with no demonstrated equal-compute win."}
}
