import ael
import ael.impl
import ael.ref

ael.Requirement("resumable_self_play") {
    title = "Resumable self-play"
    statement = "Researchers continue an interrupted self-play run with coherent replay, opening stream, optimizer and checkpoint state."
}

ael.State(ref.component("data"), "replay") {
    title = "Rolling game replay"
    statement = "The replay store retains completed game trajectories and exposes a manifest of published immutable Parquet shards."
    form = "store"
    persistence = "disk"
    description = "The orchestrator owns the writer lock. Checkpoint-pinned shards survive eviction. Recovery can discover durable orphan shards and deduplicate retained game IDs. A read-only view reads the published manifest without pinning its shards."
}
impl.Bind(ref.component("data").state("replay")) {
    code = [impl.symbol("SelfPlayStore")]
    verified_by = [
        impl.symbol("test_replay_recovery_dedup_eviction"),
        impl.symbol("test_garbage_collection_forgets_deleted_shards_but_keeps_pinned"),
        impl.symbol("test_read_only_replay_preserves_published_snapshot"),
    ]
}

ael.Invariant("fast_plies_value_only") {
    title = "Fast plies preserve value"
    statement = "In the active playout-cap recipe, fast decided-game plies retain value supervision with zero policy weight."
    scope = [ref.component("self_play").operation("collect_game"), ref.component("self_play").operation("rebuild_targets")]
}
impl.Bind(ref.invariant("fast_plies_value_only")) {
    verified_by = [impl.symbol("test_playout_cap_decided_games_use_the_fast_search_without_policy_targets")]
}

ael.Operation(ref.component("self_play"), "collect_game") {
    title = "Collect complete games"
    statement = "Runs games from streamed Lichess prefixes and writes policy and value inputs from completed trajectories."
    description = "Each actor segment carries its generating checkpoint identity when in-flight games cross refreshes. Use genuine terminal outcomes and discard interrupted, max-ply and context-limited games. Active Preference V2 uses three workers and 96 concurrent games with BF16 Gumbel, 256 full simulations and 64 fast simulations."
    calls = [ref.component("search").operation("gumbel")]
    preserves = [ref.invariant("fast_plies_value_only")]
}
impl.Bind(ref.component("self_play").operation("collect_game")) {
    code = [impl.symbol("play_game", file="src/imba_chess/self_play/collector.py"), impl.symbol("StreamingStarts")]
    verified_by = [
        impl.symbol("test_playout_cap_decided_games_use_the_fast_search_without_policy_targets"),
        impl.symbol("test_shared_filter_cursor_resume_and_buckets"),
    ]
}

ael.Operation(ref.component("self_play"), "rebuild_targets") {
    title = "Reconstruct replay targets"
    statement = "Rebuilds positions in game order and aligns legal moves, frozen actor priors, search targets and WDL labels."
    description = "For Preference V2, main WDL is an equal blend of the terminal result and improved-policy search WDL, in loss/draw/win order from the mover's perspective. Replay validates the final board and the alignment of actor priors and completed search values."
    preserves = [ref.invariant("fast_plies_value_only")]
}
impl.Bind(ref.component("self_play").operation("rebuild_targets")) {
    code = [impl.symbol("reconstruct", file="src/imba_chess/self_play/dataset.py")]
    verified_by = [impl.symbol("test_preference_replay_alignment")]
}

ael.Operation(ref.component("tooling"), "run_stage_two") {
    title = "Run self-play phases"
    statement = "Collects games, trains from published replay, evaluates checkpoints and advances the saved phase for the next iteration."
    description = "Fresh exposure comes first, followed by reused rows. Collection uses raw actor weights and monitoring uses EMA checkpoints. Stream state tracks the consumed prefix and config identity. Retrying a partially saved phase can repeat unsaved learning."
    effects = ["io", "blocking"]
    calls = [ref.component("self_play").operation("collect_game"), ref.component("training").operation("learn_from_replay")]
    satisfies = [ref.requirement("resumable_self_play")]
    errors = {incompatible_resume = "Reject an incompatible saved config or stream identity unless an explicit supported migration applies."}
}
impl.Bind(ref.component("tooling").operation("run_stage_two")) {
    code = [impl.symbol("main", file="scripts/run_self_play.py")]
    verified_by = [impl.symbol("test_runner_resumes_a_crash_before_the_first_full_save")]
}

ael.Flow("preference_campaign") {
    title = "Preference Transfer campaign"
    statement = "The current local campaign continues a paused Square768 V2 lineage with the Preference Transfer V2 recipe."
    description = "The V1 fork began at Square768 V2 iteration 1251. V2 forks V1 at 1301 and runs to 1751. Run uv run --no-sync python scripts/preference_campaign.py from the repository root with the source run, corpus, monitor seeds, labelled golden set, Stockfish and native CUDA environment available. A STOP marker in artifacts/preference-v2/long pauses between blocks. Read artifacts/preference-v2/long/rl/state.json for the live progress record. The local config and artifacts verify V2. The V3 recipe and its outcomes remain unverified. The first scheduled V2 golden comparison is 1326, and paired matches begin at 1351 against EMA 1301. The final stage runs a 750-game SF2600 benchmark."
    mode = "loop"
    steps = [
        ref.component("tooling").operation("fork_preference_v2"),
        ref.component("tooling").operation("run_stage_two"),
        "Every 25 iterations publish EMA and golden diagnostics, complete due pair matches each 100 iterations, and run SF2600 at 1751.",
    ]
    satisfies = [ref.requirement("resumable_self_play")]
}
impl.Bind(ref.flow("preference_campaign")) {
    code = [impl.symbol("campaign", file="scripts/preference_campaign.py")]
    verified_by = [impl.symbol("test_campaign_resumes_and_evaluates_before_advancing")]
}
