import ael
import ael.impl
import ael.ref

ael.Measure("sf2600_score") {
    title = "SF2600 match score"
    statement = "The benchmark measures points earned per completed game against strength-limited Stockfish at a fixed protocol."
    unit = "percent"
    scope = [ref.component("tooling").operation("sf2600_match")]
    description = "Score is 100 times (wins + 0.5 draws) divided by games. Compare matched hardware-sensitive settings, runtime and search budget. The label SF2600 is the engine's UCI strength setting."
}

ael.Operation(ref.component("tooling"), "sf2600_match") {
    title = "Run SF2600 benchmark"
    statement = "Plays a resumable series of completed color-alternated games against Stockfish and aggregates wins, draws and losses."
    description = "The primary protocol plays 750 games in batches of 50 with eight concurrent games. It uses seed 1042 plus batch index, the standard start, zero opening random plies and a 512-ply limit. Imba uses CUDA FP32, TF32 off, Gumbel 512, top_m 16, depth 32, raw value scale 0.5 and zero root noise. Stockfish uses UCI_LimitStrength with UCI_Elo 2600, 40,000 nodes, 5-second cap, one thread and 64 MiB hash. The campaign invokes the explicit SF2600 wrapper. Model config evaluation defaults may describe a different protocol."
    effects = ["io", "blocking"]
    satisfies = [ref.requirement("comparable_strength")]
    errors = {protocol_mismatch = "Reject reuse of a batch after settings, runtime revision or a supplied search config hash changes.", incomplete = "Reject incomplete or capped batches before publishing the final aggregate. Progress remains separate from results.json."}
}
impl.Bind(ref.component("tooling").operation("sf2600_match")) {
    code = [impl.symbol("eval_arguments"), impl.symbol("_play_game", file="scripts/eval_vs_stockfish.py"), impl.symbol("_run_segment", file="scripts/eval_vs_stockfish.py")]
    verified_by = [
        impl.symbol("test_runner_resumes_real_ladder_results"),
        impl.symbol("test_runner_rejects_batches_from_old_runtime"),
        impl.symbol("test_runner_rejects_changed_search_file_on_resume"),
        impl.symbol("test_run_segment_scheduler_g1_aggregates_alternates_colors_and_reuses_engine"),
        impl.symbol("test_run_segment_scheduler_engine_exception_aborts_run"),
    ]
    unverified = [impl.Gap {reason = "The manifest records checkpoint and config paths without checkpoint byte digests or Stockfish binary identity. Matching manifests alone cannot establish identical inputs."}]
}

ael.Operation(ref.component("self_play"), "paired_checkpoint_match") {
    title = "Compare paired checkpoints"
    statement = "Plays both colors on held-out monitor starts and estimates uncertainty over opening pairs for checkpoint comparisons."
    description = "Seed and protocol identity are checked on resume. Recent Preference milestones use 200 pairs and explicitly report max-length adjudications as draws. Keep this convention separate from the primary SF2600 match."
    satisfies = [ref.requirement("sustained_self_improvement")]
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("self_play").operation("paired_checkpoint_match")) {
    code = [impl.symbol("evaluate_pair_checkpoints"), impl.symbol("paired_interval")]
    verified_by = [impl.symbol("test_paired_evaluation_gates"), impl.symbol("test_observe_only_screen_adjudicates_permanent_limits_as_draws"), impl.symbol("test_evaluation_interruption_remains_resumable")]
}

ael.Invariant("exact_golden_labels") {
    title = "Golden label perspective"
    statement = "Golden labels use the requested side's perspective and reject bounded or incomplete engine reports as reference targets."
    scope = [ref.component("evaluation").operation("score_golden_position")]
}
impl.Bind(ref.invariant("exact_golden_labels")) {
    verified_by = [impl.symbol("test_native_wdl_perspective_and_bound_rejection"), impl.symbol("test_analysis_does_not_keep_stale_bound_flags")]
}

ael.Operation(ref.component("evaluation"), "score_golden_position") {
    title = "Score golden positions"
    statement = "Uses exact Stockfish WDL labels to compare raw-network policy regret, move agreement and expected-score error."
    description = "Current Square768 diagnostics use held-out positions with 200k-node engine references and resample source games for intervals. Preference reports include a separately fitted logit-temperature control to distinguish higher confidence from changed move ordering. These measurements guide diagnosis and paired follow-up games."
    preserves = [ref.invariant("exact_golden_labels")]
    satisfies = [ref.requirement("learning_retention")]
}
impl.Bind(ref.component("evaluation").operation("score_golden_position")) {
    code = [impl.symbol("score_info"), impl.symbol("analyse_exact"), impl.file("scripts/preference_gate.py")]
    verified_by = [impl.symbol("test_temperature_control_removes_pure_scaling")]
}

ael.Decision("sf2600_strength_gate") {
    title = "SF2600 primary benchmark"
    statement = "Use the standardized SF2600 match as the primary playing-strength result for candidates in the current lineage."
    rationale = "Keep the opponent and simulation protocol fixed so differences are interpretable. Use paired checkpoint matches to resolve lineage changes and golden diagnostics to explain policy and WDL behavior. Report W/D/L, sample size and settings. UCI Elo is the opponent setting."
    governs = [ref.measure("sf2600_score"), ref.component("tooling").operation("sf2600_match"), ref.component("self_play").operation("paired_checkpoint_match"), ref.component("evaluation").operation("score_golden_position")]
}
