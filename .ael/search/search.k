import ael
import ael.impl
import ael.ref

ael.Requirement("search_improvement") {
    title = "Search policy improvement"
    statement = "The engine uses legal continuations and model estimates to improve move selection and produce self-play targets."
    description = "Measure playing strength with controlled matches. Measure target quality separately with repeated search, held-out engine labels and forced-choice games. A stronger search teacher can still be hard to learn from."
}

ael.Interface("root_search_result") {
    title = "Root search result"
    statement = "Search exposes the selected legal move, the improved policy and distinct outcome estimates for the root player."
    mechanism = "api"
    compatibility = "Gumbel root_wdl is the network estimate, search_wdl averages simulations, and improved_wdl weights per-action estimates by the improved policy. Keep these fields distinct."
    preserves = [ref.invariant("search_root_perspective")]
}
impl.Bind(ref.interface("root_search_result")) {code = [impl.symbol("GumbelResult")]}

ael.Invariant("search_root_perspective") {
    title = "Root player perspective"
    statement = "Gumbel returns root estimates in loss, draw, win order from the root side to move."
    scope = [ref.interface("root_search_result"), ref.component("search").operation("gumbel")]
}
impl.Bind(ref.invariant("search_root_perspective")) {
    verified_by = [impl.symbol("test_terminal_leaf_flips_from_opponent_loss_to_root_win"), impl.symbol("test_depth_reuse_and_signs")]
}

ael.Invariant("clean_soft_targets") {
    title = "Clean policy targets"
    statement = "Gumbel applies sampled root noise during move selection and uses clean legal priors to construct policy targets."
    scope = [ref.component("search").operation("gumbel")]
}
impl.Bind(ref.invariant("clean_soft_targets")) {verified_by = [impl.symbol("test_noise_not_added_to_target")]}

ael.Operation(ref.component("search"), "gumbel") {
    title = "Run Gumbel search"
    statement = "Runs sequential halving over root candidates and builds an improved policy from completed action values."
    description = "Completed Q fills unvisited legal actions using a mixed search estimate. Terminal revisits count toward the simulation budget and can complete without a model call. PUCT and value search remain available through search_options.py. The active Preference collection and primary SF2600 benchmark use Gumbel at different budgets."
    interface = ref.interface("root_search_result")
    satisfies = [ref.requirement("search_improvement")]
    preserves = [ref.invariant("search_root_perspective"), ref.invariant("clean_soft_targets")]
}
impl.Bind(ref.component("search").operation("gumbel")) {
    code = [impl.symbol("gumbel_stepwise"), impl.symbol("policy_wdl"), impl.symbol("raw_completed_q")]
    verified_by = [impl.symbol("test_exact_budgets"), impl.symbol("test_native_search_matches_independent_reference", file="tests/test_gumbel_reference.py")]
    unverified = [impl.Gap {reason = "The current recipe's effect on SF2600 strength needs full matches at that recipe and checkpoint."}]
}

ael.Operation(ref.component("native_search"), "advance_tree") {
    title = "Advance native tree"
    statement = "Traverses legal continuations with branch-local history, requests leaf evaluations and backs outcome estimates up the tree."
}
impl.Bind(ref.component("native_search").operation("advance_tree")) {
    code = [impl.symbol("GumbelTree::next_leaf"), impl.symbol("GumbelTree::finish")]
    verified_by = [impl.symbol("test_multidepth_matches_mctx"), impl.symbol("test_mate_and_terminal_revisits")]
}

ael.Operation(ref.component("inference"), "evaluate_search_batch") {
    title = "Evaluate search batches"
    statement = "Dispatches root and leaf requests through shared batching while preserving each request's model and history ownership."
    description = "Search runners reuse history KV cache entries. The decoder uses arena-backed tensor batches where supported and grouped executors otherwise."
}
impl.Bind(ref.component("inference").operation("evaluate_search_batch")) {
    code = [impl.symbol("InferenceRuntime::search_batch")]
    verified_by = [impl.symbol("test_shared_dispatch_preserves_search_results"), impl.symbol("test_leaf_cache_rejects_foreign_and_stale_owners")]
}

ael.Flow("gumbel_move") {
    title = "Search one move"
    statement = "Root inference and the native simulation loop combine to produce a move and replay-ready search outputs."
    mode = "pipeline"
    steps = [
        ael.Step(ref.component("inference").operation("evaluate_search_batch")) {action = "Encode the position history and obtain legal root logits and network WDL."},
        ref.component("native_search").operation("advance_tree"),
        ael.Step(ref.component("search").operation("gumbel")) {action = "Select the root action and export clean policy and value targets."},
    ]
}
