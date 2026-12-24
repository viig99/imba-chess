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
    description = "Each actor segment carries its generating checkpoint identity when in-flight games cross refreshes. Use genuine terminal outcomes and discard interrupted, max-ply and context-limited games. Preference V2 and V3 use three workers and 96 concurrent games with BF16 Gumbel, 256 full simulations and 64 fast simulations."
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
    verified_by = [impl.symbol("test_preference_replay_alignment"), impl.symbol("test_v3_perspective_prefix_terminal_and_policy"), impl.symbol("test_future_window_excludes_current_and_ninth")]
    unverified = [impl.Gap {reason = "The tests verify the eight-step window, perspective, terminal padding and unchanged policy inputs. Longer-term accuracy under matched training remains open."}]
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
    statement = "The Preference Transfer campaign follows Square768 through V1, V2, V3 multi-step values and the fixed beta 15 policy change at 2126."
    mode = "loop"
    description = "Check the branch's long/rl/state.json, live processes, locks and STOP marker before any restart. Place STOP in the branch's long directory to pause between blocks. Resume only with a runner that covers the saved iteration and intended next boundary. Restore the original checkpoint, actor and best files, replay, stream, source data, artifacts/corpus/v4_self_play_seeds_4096.json, artifacts/eval/golden-v1-2026-10-18 labels and positions, and benchmark inputs and paths. See README.md for the vocabulary build. Training needs CUDA and the pinned Stockfish executable at /usr/bin/stockfish. Schedule tests simulate training and evaluation. They do not execute the full GPU campaign, verify the live process or certify later results."
    steps = [
        ref.component("tooling").operation("fork_preference_v2"),
        ref.component("tooling").operation("run_stage_two"),
        "V1 began at 1251. scripts/preference_campaign.py forked V2 at 1301. Publish V2 EMA and held-out diagnostics every 25 iterations against 1301. Pair against 1301 at 1351, 1451 and 1551 before the pause at 1601 with artifacts/preference-v2/long/STOP.",
        "After V2 releases its lock, verify the 1601 checkpoint and complete 750 SF2600 games on its EMA. Preserve the V2 source, optimizer, EMA, replay and stream cursor when starting V3.",
        "For 1601 through 1751 use uv run --no-sync python scripts/preference_v3.py from the root. Publish V3 EMA and held-out diagnostics every 25 iterations against 1601. Play 400 games against EMA 1601 at 1651 and 1751.",
        "scripts/extend_preference_v3.py checks or completes the 750-game SF2600 evaluation at 1751 before advancing to 1951. Continue diagnostics every 25 iterations. At 1851 play 400 games each against 1601 and 1751. At 1951 schedule 400 each against 1601, 1851 and 1751, followed by 750 SF2600 games. The local V3 extensions used .venv/preference-v3 and artifacts/preference-v3/long/continue_1951.py and continue_2151.py. V3 paused at 2126.",
        "scripts/preference_beta15.py forks from paused V3 at 2126 into artifacts/preference-beta15/long. Under the source locks verify STOP, collect phase, checkpoint, replay and stream identity. Copy the learner, optimizer, EMA, replay and cursor. Only preference_beta changes, from 10 to 15. Compare EMA at 2136 and 2151 with 2126. At 2151 schedule 400 games each against 2126, 2051, 1951 and 1601, then 750 SF2600 games.",
        "The published beta 15 runner ends at 2151. The local overnight_2301.py and continue_2451.py in artifacts/preference-beta15/long extended the schedule to 2301 and 2451. Each checkpoint played 400 games against 2126, 400 against the previous milestone and 750 against SF2600. The saved run is paused at 2451 in collect phase with STOP present. A further extension needs a new schedule. Keep the offline replay experiments separate from the live state.",
    ]
    satisfies = [ref.requirement("resumable_self_play")]
}
impl.Bind(ref.flow("preference_campaign")) {
    code = [
        impl.symbol("campaign", file="scripts/preference_campaign.py"),
        impl.file("scripts/preference_v3.py"),
        impl.symbol("prepare", file="scripts/preference_v3.py"),
        impl.symbol("stockfish", file="scripts/preference_v3.py"),
        impl.symbol("extend", file="scripts/extend_preference_v3.py"),
        impl.file("config/self_play_preference_v3.toml"),
        impl.symbol("prepare", file="scripts/preference_beta15.py"),
        impl.symbol("campaign", file="scripts/preference_beta15.py"),
        impl.file("config/self_play_preference_beta15.toml"),
    ]
    verified_by = [
        impl.symbol("test_campaign_resumes_and_evaluates_before_advancing"),
        impl.symbol("test_v3_changes_only_main_target"),
        impl.symbol("test_stockfish_gates_fork_and_preserves_state"),
        impl.symbol("test_reject_early_v2_stop"),
        impl.symbol("test_v3_resume_schedule"),
        impl.symbol("test_extension_schedule_and_stop"),
        impl.symbol("test_resume_with_preserved_benchmark_config"),
        impl.symbol("test_beta_config_is_the_only_change"),
        impl.symbol("test_beta_handoff"),
        impl.symbol("test_beta_rejects_early_transition"),
        impl.symbol("test_beta_schedule"),
    ]
}
