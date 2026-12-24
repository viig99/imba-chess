import ael
import ael.impl
import ael.ref

ael.Operation(ref.component("tooling"), "supervised_pretraining") {
    title = "Pretrain chess models"
    statement = "Fits the policy to next moves and trains value on available engine labels from streamed Lichess games."
    description = "Use packed causal game events and fixed validation for comparison. BOS uses target -100. Engine value labels are masked when missing. The V2 run used config/imba_chess_square768_v2.toml and the explicit --plateau option. That option keeps the best policy-CE checkpoint and persists validation patience."
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("tooling").operation("supervised_pretraining")) {
    code = [impl.symbol("main", file="scripts/train.py"), impl.file("config/imba_chess_square768_v2.toml")]
    verified_by = [impl.symbol("test_event_builder_builds_bos_plus_plies"), impl.symbol("test_event_builder_masks_value_target_without_evals"), impl.symbol("test_collate_jagged_batch_shapes_and_offsets")]
}

ael.State(ref.component("training"), "learner_checkpoint") {
    title = "Learner checkpoint"
    statement = "Each full checkpoint records learner weights, EMA, optimizer, progress and replay references for an exact saved-state restart."
    form = "store"
    persistence = "disk"
}
impl.Bind(ref.component("training").state("learner_checkpoint")) {
    code = [impl.symbol("Stage2Trainer::checkpoint"), impl.symbol("Stage2Trainer::resume")]
    verified_by = [impl.symbol("test_trainer_overfit_and_exact_resume")]
}

ael.Operation(ref.component("training"), "learn_from_replay") {
    title = "Learn from replay"
    statement = "Updates the network from replay targets and writes the optimizer and EMA alongside the learner checkpoint."
    description = "Preference V2, V3 and the fixed beta 15 continuation use LR 5e-5, EMA .995, 500,000 replay positions, 640 fresh games per iteration, 2x reuse and accumulation of four 1,024-token microbatches. The parsed TOML is authoritative for numeric settings. Full restart loads checkpoint state. Transferring an optimizer on initial startup requires explicit --initialize-optimizer."
    calls = [ref.component("self_play").operation("rebuild_targets")]
    writes = [ref.component("training").state("learner_checkpoint")]
    preserves = [ref.invariant("disable_auxiliary_wdl")]
}
impl.Bind(ref.component("training").operation("learn_from_replay")) {
    code = [impl.symbol("Stage2Trainer::begin_phase"), impl.symbol("Stage2Trainer::train"), impl.symbol("self_play_loss")]
    verified_by = [impl.symbol("test_preference_loss"), impl.symbol("test_trainer_overfit_and_exact_resume"), impl.symbol("test_replay_applies_beta_only_to_quality")]
}

ael.Config(ref.component("training"), "auxiliary_value_weight") {
    title = "Auxiliary value weight"
    statement = "The auxiliary value weight controls whether auxiliary WDL contributes to the learner's total loss."
    description = "Preference V2, V3 and the fixed beta 15 continuation set this to zero and retain the existing Aux3 head weights in checkpoints. The three auxiliary discounts have no effect on the loss at zero weight."
}
impl.Bind(ref.component("training").config("auxiliary_value_weight")) {
    code = [impl.file("config/self_play_preference_v2.toml"), impl.file("config/self_play_preference_v3.toml"), impl.file("config/self_play_preference_beta15.toml"), impl.symbol("Stage2Trainer")]
}

ael.Operation(ref.component("tooling"), "fork_preference_v2") {
    title = "Fork Preference V2"
    statement = "Copies the paused V1 lineage and removes optimizer moments only for the frozen auxiliary head."
    description = "Verifies source iteration, phase, config and checkpoint agreement under the campaign lock. Copies stream and replay, rewrites destination checkpoint paths, and publishes the fork only after its state and checkpoint are ready."
    errors = {source_changed = "Reject a mismatched or active source run and reject config drift beyond auxiliary weight."}
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("tooling").operation("fork_preference_v2")) {
    code = [impl.symbol("fork", file="scripts/preference_campaign.py"), impl.symbol("drop_auxiliary_moments"), impl.file("config/self_play_preference_v2.toml")]
    verified_by = [impl.symbol("test_main_only_migration_preserves_moments_by_parameter")]
    unverified = [impl.Gap {reason = "The optimizer migration unit test checks moment selection and order, with full-run strength left to campaign matches."}]
}

ael.Decision("preference_transfer_policy") {
    title = "Actor-relative policy objective"
    statement = "Preference Transfer blends search-policy distillation with a conservative improvement term on eligible legal moves."
    description = "For generating actor p, learner q, search policy T and completed move values Q on the win-minus-loss scale, average 0.5 CE(T,q) + 0.5 [KL(q || p) - beta sum((q-p) Q)] over policy-eligible positions. Hold p, T and Q fixed. Fill unvisited Q from the same mixed estimate as Gumbel and disable surprise weighting. V1 through V3 use the default beta of 10. The continuation from V3 iteration 2126 sets preference_beta to 15, increasing only the reward for shifting probability toward higher-scored moves. Fast plies skip the policy loss. V3 and its continuation add main WDL cross-entropy with weight 1 over all supervised positions. The move-quality term trains the policy through shared features. The value head receives its direct supervision from WDL, with no relative or auxiliary loss."
    rationale = "The sampled search comparisons identify supported corrections, while policy-only pair fitting and unrestricted confidence changes can degrade other positions. The combined objective keeps the search distribution and anchors policy movement to the generating actor."
    governs = [ref.component("training").operation("learn_from_replay"), ref.component("self_play").operation("rebuild_targets")]
}

ael.Decision("preference_v2_main_wdl") {
    title = "Main WDL only"
    statement = "Preference V2 trains main WDL and preserves the policy objective, replay stream and active optimizer history."
    rationale = "Removing the three auxiliary losses simplifies training with little measured change. In the Dec 17 replay probe (two seeds, 96 updates, ema.main000_vs_v1), position error fell by 0.00340 percentage points [0.00171, 0.00509] and clear-pair gap error fell by 0.00217 [0.00052, 0.00384]. The full-distribution move score changed by +0.00047 [-0.00005, 0.00100]. The intervals resample games conditional on these seeds. This comparison leaves long-run strength and the role of auxiliary losses during pretraining open."
    rejected_alternatives = {relative_sibling_loss = "The tested relative loss reduced near-tie errors but increased clear-pair gap error and absolute position error even at one tenth of the original weight. Keep it disabled in this continuation."}
    governs = [ref.component("training").config("auxiliary_value_weight"), ref.component("tooling").operation("fork_preference_v2")]
}

ael.Invariant("disable_auxiliary_wdl") {
    title = "Auxiliary WDL disabled"
    statement = "At zero auxiliary weight, the learner skips auxiliary WDL loss and freezes any existing auxiliary head."
    scope = [ref.component("training").operation("learn_from_replay")]
    when = [ael.ConfigGate {config = ref.component("training").config("auxiliary_value_weight"), any_of = ["0"]}]
}
impl.Bind(ref.invariant("disable_auxiliary_wdl")) {
    verified_by = [impl.symbol("test_auxiliary_cross_entropy_hand_calculation"), impl.symbol("test_main_only_migration_preserves_moments_by_parameter")]
    unverified = [impl.Gap {reason = "The migration test manually freezes its fixture head. Direct coverage of the learner keeping that head unchanged through a training step and resume remains open."}]
}
