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
    unverified = [impl.Gap {reason = "The fixed beta 15 branch compares 2151, 2301 and 2451 against 2126 and recent opponents. No repeated gain has been established. The 2451 result against 2301 favors the older checkpoint. A matched continuation at beta 10 is missing. The DRI-V2 comparison uses fixed replay and leaves repeated online gains open."}]
}

ael.Requirement("search_knowledge_transfer") {
    title = "Search knowledge transfer"
    statement = "Researchers measure whether the learner adopts useful search corrections on held-out games while preserving previously correct choices."
    description = "Freeze the starting model and search targets. Separate positions where search corrects the model from those where it agrees. Count fixes, lost correct choices and switches to a third move. Check the direction and size of changes against independent move scores or matched continuations. Report first-choice quality alongside the full move distribution and a confidence-only control."
}
impl.Bind(ref.requirement("search_knowledge_transfer")) {
    unverified = [impl.Gap {reason = "The later-game panel scores changed first choices independently. It cannot determine the best of all legal moves, establish long-run playing strength or show that each search label is reliable."}]
}

ael.Requirement("learning_retention") {
    title = "Learning retention"
    statement = "Researchers compare checkpoints on the same held-out positions to assess whether learned move preferences survive later training."
    description = "For each initially corrected position, track whether the move remains preferred or the learner reverts or selects another move. Follow the raw learner and its exponential moving average separately. Report retained fixes, lost fixes and newly introduced errors alongside absolute position error and accuracy on clearly separated move pairs."
}
impl.Bind(ref.requirement("learning_retention")) {
    unverified = [impl.Gap {reason = "Offline comparisons follow raw and averaged choices through 400 common updates. Historical EMA snapshots lack a matched copy that skipped the lessons. End-to-end retention of useful corrections through repeated live collection and training remains unresolved."}]
}

ael.Decision("evidence_for_sustained_learning") {
    title = "Evidence for sustained learning"
    statement = "Require persistent improvements in held-out decisions and repeated gains in matched play before concluding that self-play keeps improving."
    rationale = "V1 improved its distribution score early. V2 and V3 failed to show repeated first-choice and match gains. V3 recovered position accuracy but lost 49 of 156 earlier first-choice gains by 1926. At beta 15, the mean move score rose through 2451 while first-choice intervals against 2126 still included zero. Extra policy weight improved first choices on practiced boards. On later games gains from switches toward search were largely offset by losses from leaving other good choices. These results leave the cause and the size of remaining gains open. DRI-V2 improved the paired game score against beta 15 even as unaided first-choice scores fell slightly. Separate the two effects in future comparisons."
    description = "Compare successive training windows at matched exposure and search cost. Check whether later search still finds useful corrections, whether the learner retains them, and whether those gains carry into play. Use the standard SF2600 match as the external strength check. Report inconclusive comparisons explicitly when uncertainty leaves both improvement and regression plausible."
    rejected_alternatives = {
        training_loss_alone = "Lower loss on replay can coexist with stagnant playing strength."
        confidence_alone = "Sharpening the same move ranking can improve the distribution score without changing the first choice."
        single_baseline_alone = "An early gain can keep every later checkpoint ahead of the starting model through a long plateau."
        practice_adoption_alone = "Large gains on practiced boards can disappear on other games. Count retained corrections and losses of good moves separately."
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
        ref.measure("preference_v3_transfer"),
        ref.measure("preference_v3_strength"),
        ref.measure("preference_beta_selection"),
        ref.measure("preference_beta15_online"),
        ref.measure("preference_pair_ranking"),
        ref.measure("preference_retention"),
        ref.measure("preference_local_transfer"),
        ref.measure("preference_fresh_weighting"),
        ref.measure("preference_rate_exposure"),
        ref.measure("preference_decision_balance"),
        ref.measure("preference_dri_v2"),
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
    as_of = "2026-12-29"
    rationale = "Use DRI-V2 for new runs and retain V3 with fixed beta 15 as the matched control. The live beta 15 run paused at 2601. DRI-V2 scored 52.21% in paired play against that objective on frozen replay copies. It lost 0.0212 percentage points on unaided decisions. Check whether the benefit with search persists across new generations, and whether the extra computation is worthwhile."
    high_confidence = [
        "Model architecture. Square768 V2 is the working baseline. It has a verified supervised handoff and CPU decode parity, and two 750-game benchmarks near 65 percent against SF2600. The individual effect of each V2 spatial change remains open.",
        "Search discovers better moves. In supported positions, forced-choice games favor the search correction by 16.02 percentage points. Confidence is highest where both moves have enough visits and a clear value gap.",
        "Training diversity. Use the diverse stream and separate monitor starts as the collection baseline. Matched spread controls give little reason to make more diversity the main intervention for stalled transfer.",
    ]
    medium_confidence = [
        "Training pipeline and optimization. The learner can adopt and retain some corrections. Four passes beat one faster pass on practiced cases. At equal update count the distinct-game comparison remains inconclusive on separate games. Further gains across generations are uncertain.",
    ]
    low_confidence = [
        "Search-to-model transfer. Practice can improve related positions, yet it can also raise the same move on variants requiring opposite decisions. The effect on new games and later play remains uncertain.",
        "Policy loss. The new default has evidence for a paired-play gain on fixed replay. Its effect on unaided decisions was negative and the external comparison remains inconclusive. A change to the logits on a training example alone cannot establish transfer.",
        "Value loss. The short auxiliary-removal probe barely changed the scores. V2 had higher position error at 1601. V3 lowered that error by 0.234 percentage points at 1926 relative to 1601, roughly offsetting the V2 increase. The contribution of future search versus reduced outcome weight remains unresolved.",
    ]
    focus_order = [
        "1. Compare DRI-V2 with beta 15 over successive generations. Track the number of eligible, checked and supported pairs, active loss, cost per iteration and strength per unit of compute. Test both first choices without search and matched play with search. Report gains and regressions against fixed and recent checkpoints.",
        "2. Test whether the learner distinguishes similar positions requiring opposite choices, including close alternatives where most switches occur. Keep the search targets, data, optimizer state and budget matched. Replicate any gain on disjoint games. Before promotion compare against fixed and recent checkpoints in matched play, then check SF2600.",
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
        ref.measure("preference_v3_transfer"),
        ref.measure("preference_v3_strength"),
        ref.measure("preference_beta_selection"),
        ref.measure("preference_beta15_online"),
        ref.measure("preference_pair_ranking"),
        ref.measure("preference_retention"),
        ref.measure("preference_local_transfer"),
        ref.measure("preference_fresh_weighting"),
        ref.measure("preference_rate_exposure"),
        ref.measure("preference_decision_balance"),
        ref.measure("preference_dri_v2"),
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
    statement = "Runs controlled replay comparisons to separate move ranking, retention, position accuracy and value ordering."
    description = "Freeze actor, replay split and source-game grouping. Compare matched copies from the same optimizer state. Use temperature controls and count retained fixes, reversions, gains and losses from third moves. The V2 value probe requires at least 16 visits per move for training and scores the starting learner's two leading legal moves independently, preserving mover perspective for child WDL. Average paired differences over seeds and resample whole games. The beta 15 studies distinguish practiced boards, legal variants and disjoint games. Record raw and averaged choices immediately and after common follow-up updates. Compare the moves actually selected using Stockfish win probability plus half draw probability. Identical choices contribute zero. The V2 and later offline reports give changes in percentage points. Original golden reports store fractions, so multiply those by 100 once. The dated AEL snapshot already uses percentage points."
    effects = ["io", "blocking"]
    satisfies = [ref.requirement("search_knowledge_transfer"), ref.requirement("learning_retention")]
}
impl.Bind(ref.component("tooling").operation("probe_transfer")) {
    code = [impl.file("scripts/square768_transfer.py"), impl.file("scripts/preference_v2.py"), impl.file("scripts/preference_v2_report.py")]
    verified_by = [impl.symbol("test_transfer_game_boundaries_and_switch_counts"), impl.symbol("test_independent_siblings"), impl.symbol("test_opponent_sign_and_frozen_labels"), impl.symbol("test_gradient_routing"), impl.symbol("test_paired_bootstrap_uses_equal_training_seed_weights")]
    unverified = [impl.Gap {reason = "The bound verifiers cover the earlier probes. Later offline scripts, frozen inputs and fitted outputs are local. The dated snapshot records the protocols, estimates and source hashes. These comparisons cannot establish retention across live generations or strength against SF2600."}]
}
