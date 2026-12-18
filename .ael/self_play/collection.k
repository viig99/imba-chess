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
    description = "V2 gives the terminal outcome and current improved-policy search equal weight. V3 uses 25% outcome, 25% current search and 50% mean search over the next eight half-moves. All distributions use loss/draw/win order for the current mover. Swap loss and win at odd offsets and fill slots at or beyond game end with the actual outcome for the original mover. Replay validates the final board and the alignment of actor priors and completed search values."
    preserves = [ref.invariant("fast_plies_value_only")]
}
impl.Bind(ref.component("self_play").operation("rebuild_targets")) {
    code = [impl.symbol("reconstruct", file="src/imba_chess/self_play/dataset.py")]
    verified_by = [impl.symbol("test_preference_replay_alignment")]
    unverified = [impl.Gap {reason = "The bound alignment test covers policy inputs. The local V3 tests check the future window and terminal perspective separately. Longer-term value accuracy remains open."}]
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
    statement = "The Preference Transfer campaign follows Square768 through V1, the paused V2 branch and the V3 multi-step value experiment."
    description = "V1 began at 1251. The V2 entry point scripts/preference_campaign.py forks at 1301 and normally runs to 1751 with SF2600 at the end. The local V2 branch paused at 1601 with artifacts/preference-v2/long/STOP. The V3 entry point scripts/preference_v3.py benchmarks the 1601 EMA before copying the full training state into artifacts/preference-v3/long/rl. Run the appropriate entry point from the repository root with uv run --no-sync python. Read each branch’s rl/state.json for live progress and place STOP in its long directory to pause between blocks. The standard V3 schedule ends with paired play at 1751. It does not automatically run another SF2600 match. The bound test covers the standalone V2 schedule. Local tests in tests/test_preference_v3.py exercise the V3 benchmark gate and resume schedule with simulated results."
    mode = "loop"
    steps = [
        ref.component("tooling").operation("fork_preference_v2"),
        ref.component("tooling").operation("run_stage_two"),
        "Publish V2 EMA and held-out diagnostics every 25 iterations against 1301. Pair against 1301 at 1351, 1451 and 1551 before the pause.",
        "After V2 releases its lock, verify the 1601 checkpoint and complete 750 SF2600 games on its EMA. Preserve the V2 source, optimizer, EMA, replay and stream cursor when starting V3.",
        "Publish V3 EMA and held-out diagnostics every 25 iterations against 1601. Play 400 games against EMA 1601 at 1651 and 1751.",
    ]
    satisfies = [ref.requirement("resumable_self_play")]
}
impl.Bind(ref.flow("preference_campaign")) {
    code = [impl.symbol("campaign", file="scripts/preference_campaign.py")]
    verified_by = [impl.symbol("test_campaign_resumes_and_evaluates_before_advancing")]
}
