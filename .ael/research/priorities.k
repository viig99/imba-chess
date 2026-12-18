import ael
import ael.impl
import ael.ref
import ext

ael.Requirement("sustained_self_improvement") {
    title = "Sustained self-improvement"
    statement = "Researchers assess whether successive self-play generations keep gaining playing strength at a fixed search budget."
    description = "The goal is a repeatable cycle. Search finds better moves, training makes those choices persist on unseen positions, and the improved model enables stronger search in the next generation. Measure cumulative strength against the starting checkpoint and incremental strength against recent checkpoints. Report both colors on matched starts, the search budget, outcome counts and uncertainty over opening pairs."
}
impl.Bind(ref.requirement("sustained_self_improvement")) {
    unverified = [impl.Gap {reason = "V2 matches use fixed EMA 1301 and V3 matches use fixed EMA 1601. Neither schedule tests successive checkpoints directly or establishes repeated incremental gains."}]
}

ael.Requirement("search_knowledge_transfer") {
    title = "Search knowledge transfer"
    statement = "Researchers measure whether the learner adopts useful search corrections on held-out games while preserving previously correct choices."
    description = "Freeze the starting model and search targets. Separate positions where search corrects the model from those where it agrees. Count fixes, lost correct choices and switches to a third move. Check the direction and size of changes against independent move scores or matched continuations. Report first-choice quality alongside the full move distribution and a confidence-only control."
}
impl.Bind(ref.requirement("search_knowledge_transfer")) {
    unverified = [impl.Gap {reason = "Agreement with a fixed search target can reproduce a teacher error. The current probes do not independently validate every correction or third-move switch."}]
}

ael.Requirement("learning_retention") {
    title = "Learning retention"
    statement = "Researchers compare checkpoints on the same held-out positions to assess whether learned move preferences survive later training."
    description = "For each initially corrected position, track whether the move remains preferred or the learner reverts or selects another move. Follow the raw learner and its exponential moving average separately. Report retained fixes, lost fixes and newly introduced errors alongside absolute position error and accuracy on clearly separated move pairs."
}
impl.Bind(ref.requirement("learning_retention")) {
    unverified = [impl.Gap {reason = "Scheduled golden reports summarize averaged checkpoints. Aggregate scores can hide lost corrections offset by new ones. Tracking the same fixes through later raw and averaged checkpoints remains open."}]
}

ael.Decision("evidence_for_sustained_learning") {
    title = "Evidence for sustained learning"
    statement = "Require persistent improvements in held-out decisions and repeated gains in matched play before concluding that self-play keeps improving."
    rationale = "An earlier training extension gained against its starting model while later progress remained uncertain. V1 gained most of its distribution score early. Across 300 V2 iterations and the first 50 V3 iterations, gains against a temperature control did not yield clear gains in first-choice quality or matched play. The relative value probe also reduced average gap error while worsening estimates on clear choices. The evidence leaves the cause and the size of any remaining gains open."
    description = "Compare successive training windows at matched exposure and search cost. Check whether later search still finds useful corrections, whether the learner retains them, and whether those gains carry into play. Use the standard SF2600 match as the external strength check. Report inconclusive comparisons explicitly when uncertainty leaves both improvement and regression plausible."
    rejected_alternatives = {
        training_loss_alone = "Lower loss on replay can coexist with stagnant playing strength."
        confidence_alone = "Sharpening the same move ranking can improve the distribution score without changing the first choice."
        single_baseline_alone = "An early gain can keep every later checkpoint ahead of the starting model through a long plateau."
        aggregate_error_alone = "More accurate near-ties can conceal worse decisions on clearly separated moves."
    }
    motivated_by = [
        ref.requirement("sustained_self_improvement"),
        ref.requirement("search_knowledge_transfer"),
        ref.requirement("learning_retention"),
    ]
    governs = [
        ref.flow("preference_campaign"),
        ref.component("tooling").operation("probe_transfer"),
        ref.component("evaluation").operation("score_golden_position"),
        ref.component("self_play").operation("paired_checkpoint_match"),
        ref.component("tooling").operation("sf2600_match"),
        ref.measure("pre_square_training_gain"),
        ref.measure("preference_golden_transfer"),
        ref.measure("preference_v2_value_probe"),
        ref.measure("preference_v2_first_milestone"),
        ref.measure("preference_v2_online"),
        ref.measure("preference_v3_interim"),
        ref.measure("preference_paired_play"),
        ref.measure("preference_v2_sf2600"),
    ]
}

ext.ResearchPriorities("research_focus") {
    title = "Current research focus"
    statement = "Investigate how to sustain self-improvement across generations while holding the current model architecture, search and diverse collection fixed."
    motivated_by = [
        ref.requirement("sustained_self_improvement"),
        ref.requirement("search_knowledge_transfer"),
        ref.requirement("learning_retention"),
    ]
    as_of = "2026-12-18"
    rationale = "Search supplies useful corrections in supported positions. Preference Transfer has yet to demonstrate that repeated training turns those corrections into sustained improvements in move choice and playing strength. V2 paused at 1601. The V3 evidence through 1651 is preliminary. These results do not establish a permanent plateau or identify its cause."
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
        "Policy loss. Temperature explains most of one distribution-CE gap, and pure pair fitting can lose more good moves than it corrects. V2 and V3 kept the V1 policy fixed. Their results leave its effect versus matched cross-entropy unresolved.",
        "Value loss. The short auxiliary-removal probe barely changed the scores. V2 had higher position error at 1601. V3 reduced that error at 1626, but the gain disappeared at 1651. Neither comparison isolates the effect of the value target.",
    ]
    focus_order = [
        "1. Measure transfer end to end. Track held-out search corrections through the raw learner and EMA after subsequent updates. Compare playing strength against both the initial and recent checkpoints under the same search budget, then check external strength against SF2600.",
        "2. Isolate the policy objective. Hold teacher, starts, exposure and budget fixed. Compare Preference policy against matched CE and a temperature-only control. Record corrected moves, lost confirmations, third-move switches and held-out ranking.",
        "3. Isolate value supervision. Start from identical optimizer state and replay. Compare V2 and V3 with a control using 25% outcome and 75% current search to separate future information from reduced outcome weight. Measure position error, clear move ordering and matched strength before promotion.",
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
        ref.measure("preference_v2_online"),
        ref.measure("preference_v3_interim"),
        ref.measure("preference_paired_play"),
        ref.measure("preference_v2_sf2600"),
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
    satisfies = [ref.requirement("search_knowledge_transfer")]
}
impl.Bind(ref.component("tooling").operation("probe_transfer")) {
    code = [impl.file("scripts/square768_transfer.py"), impl.file("scripts/preference_v2.py"), impl.file("scripts/preference_v2_report.py")]
    verified_by = [impl.symbol("test_transfer_game_boundaries_and_switch_counts"), impl.symbol("test_independent_siblings"), impl.symbol("test_opponent_sign_and_frozen_labels"), impl.symbol("test_gradient_routing"), impl.symbol("test_paired_bootstrap_uses_equal_training_seed_weights")]
    unverified = [impl.Gap {reason = "Short and offline probes do not validate transfer over subsequent training updates or against the primary SF2600 protocol."}]
}
