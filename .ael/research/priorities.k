import ael
import ael.impl
import ael.ref
import ext

ext.ResearchPriorities("research_focus") {
    title = "Current research focus"
    statement = "Keep the model, search and diverse collection as controls while investigating how better search becomes stronger play."
    as_of = "2026-12-17"
    rationale = "This is the team's confidence ranking, scoped by the latest experiments. Matched forced-move games show that search supplies useful corrections. Offline probes and the earlier training extension show weaker evidence that the learner retains those corrections through further updates or improves at SF2600."
    high_confidence = [
        "Model architecture. Square768 V2 is the working baseline. It has a verified supervised handoff and CPU decode parity, and two 750-game benchmarks near 65 percent against SF2600. The individual effect of each V2 spatial change remains open.",
        "Search discovers better moves. In supported positions, forced-choice games favor the search correction by 16.02 percentage points. Confidence is highest where both moves have enough visits and a clear value gap.",
        "Training diversity. Use the diverse stream and separate monitor starts as the collection baseline. Matched spread controls give little reason to make more diversity the main intervention for stalled transfer.",
    ]
    medium_confidence = [
        "Training pipeline and optimization. The current system can learn and resume. A pre-Square gain replicated over two trajectories, but more training failed to establish another gain. Exposure, optimizer behavior, checkpoint/EMA lag and multi-generation stability still need measurement.",
    ]
    low_confidence = [
        "Search-to-model transfer. Better teacher decisions can produce small offline changes and fail to carry through future EMA checkpoints or match play.",
        "Policy loss. Temperature explains most of one distribution-CE gap, and pure pair fitting can lose more good moves than it corrects. The actor-relative Preference objective remains a candidate.",
        "Value loss. Removing the auxiliary losses barely changed the offline scores. Absolute position error rose at the first online milestone, which cannot isolate the effect of that change. The right terminal/search mixture, role of auxiliary TD and calibrated relative sibling learning remain unresolved.",
    ]
    focus_order = [
        "1. Measure transfer end to end. Track held-out search corrections from frozen teacher through raw learner and EMA, after subsequent updates, then use matched checkpoint games and the standard SF2600 match to assess strength.",
        "2. Isolate the policy objective. Hold teacher, starts, exposure and budget fixed. Compare Preference policy against matched CE and a temperature-only control. Record corrected moves, lost confirmations, third-move switches and held-out ranking.",
        "3. Isolate value supervision. Match optimizer state and replay while varying main WDL targets or auxiliary terms. Measure absolute calibration and clear sibling ordering together before any match promotion.",
    ]
    governs = [
        ref.measure("square768_v2_sf2600"),
        ref.measure("search_forced_choices"),
        ref.measure("game_diversity_control"),
        ref.measure("pre_square_training_gain"),
        ref.measure("square768_policy_objectives"),
        ref.measure("preference_golden_transfer"),
        ref.measure("preference_v2_value_probe"),
        ref.measure("preference_v2_first_milestone"),
        ref.component("tooling").operation("probe_transfer"),
        ref.component("training").operation("learn_from_replay"),
        ref.component("search").operation("gumbel"),
        ref.component("self_play").operation("collect_game"),
        ref.component("model").operation("build_square_model"),
    ]
}

ael.Operation(ref.component("tooling"), "probe_transfer") {
    title = "Probe search transfer"
    statement = "Runs controlled replay comparisons to isolate changes in policy ranking, absolute WDL and sibling value ordering."
    description = "Freeze actor, replay split and source-game grouping. Compare matched runs at the same exposure and optimizer state. Use temperature-calibrated controls and track both corrected and lost moves. The V2 value probe trains on pairs with at least 16 visits per move. It evaluates the starting learner's two most probable legal moves using independent Stockfish scores, preserving mover perspective for child WDL. Average paired differences over seeds and resample whole games. The V2 probe report already expresses score changes in percentage points. Golden checkpoint reports store score changes as fractions, so multiply those by 100 once."
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("tooling").operation("probe_transfer")) {
    code = [impl.file("scripts/square768_transfer.py"), impl.file("scripts/preference_v2.py"), impl.file("scripts/preference_v2_report.py")]
    verified_by = [impl.symbol("test_transfer_game_boundaries_and_switch_counts"), impl.symbol("test_independent_siblings"), impl.symbol("test_opponent_sign_and_frozen_labels"), impl.symbol("test_gradient_routing"), impl.symbol("test_paired_bootstrap_uses_equal_training_seed_weights")]
    unverified = [impl.Gap {reason = "Short and offline probes do not validate transfer over subsequent training updates or against the primary SF2600 protocol."}]
}
