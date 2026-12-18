import ael
import ael.impl
import ael.ref

ael.Operation(ref.component("tooling"), "prepare_workspace") {
    title = "Prepare training workspace"
    statement = "Installs the pinned Python environment and native chess extension before preparing data and evaluation inputs."
    description = "Run uv sync --extra dev from the repository root. The Linux lock selects the CUDA PyTorch index and the project builds the local PyO3 extension. Keep run checkpoints, replay and caches in ignored artifacts/. On a fresh checkout run uv run --no-sync python scripts/build_static_move_vocab.py before tests to generate the canonical UCI vocabulary. Supply the selected Lichess stream or local corpus, monitor manifest and labelled golden set for full runs. Stockfish is a separate executable and the SF2600 wrapper accepts --stockfish as a path override."
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("tooling").operation("prepare_workspace")) {
    code = [impl.file("pyproject.toml"), impl.file("native/imba_chess_native/pyproject.toml"), impl.file("scripts/build_static_move_vocab.py"), impl.file("scripts/materialize_corpus.py"), impl.file("scripts/build_golden_set.py")]
}

ael.Operation(ref.component("tooling"), "restore_training_process") {
    title = "Restart training safely"
    statement = "Restarts interrupted pretraining or self-play commands from their respective published checkpoints with bounded failure retries."
    description = "For stage one use bash train_autorestart.sh --config <model.toml>. The wrapper finds the latest checkpoint in the configured training directory and stops on clean exit or repeated fast failures. For generic stage two use scripts/self_play_watchdog.sh with the run's resume arguments. The watchdog honors STOP, clean exit and halted state. For the Preference campaign rerun the campaign entry point so evaluation milestones and its lock remain in effect."
    effects = ["blocking", "io"]
    satisfies = [ref.requirement("resumable_self_play")]
}
impl.Bind(ref.component("tooling").operation("restore_training_process")) {
    code = [impl.file("train_autorestart.sh"), impl.file("scripts/self_play_watchdog.sh"), impl.file("scripts/preference_campaign.py")]
}

ael.Flow("restore_self_play") {
    title = "Recover self-play run"
    statement = "Resume from the published run state with its exact checkpoint, config, replay and seed stream."
    description = "Check state.json and the paired full trainer checkpoint. Keep the replay manifest, retained shards, stream cursor and seed settings together. A new phase may repeat work after the last durable save. Copying only actor weights starts a different training lineage."
    mode = "recovery"
    recovers = [ref.component("data").state("replay"), ref.component("training").state("learner_checkpoint")]
    steps = [ref.component("tooling").operation("restore_training_process"), ref.component("tooling").operation("run_stage_two")]
}

impl.Bind(ref.flow("restore_self_play")) {
    verified_by = [
        impl.symbol("test_real_producer_restart_preserves_next_block"),
        impl.symbol("test_continuation_takes_the_furthest_parent_and_rejects_other_corpora"),
    ]
}

ael.Operation(ref.component("tooling"), "sync_gpu_workspace") {
    title = "Sync GPU workspace"
    statement = "Syncs source to the remote GPU host and pulls a limited set of published monitoring artifacts."
    description = "From the repository root, use bash sync_remote.sh push to sync source or pull-self-play for the default remote run under artifacts/self_play. REMOTE and REMOTE_DIR select the host and checkout. Push respects ignore rules and uploads no datasets or checkpoints. Pull can prune older synced local checkpoints in the destination. Copy custom Preference run directories, including replay and stream, separately for full recovery. Setup's printed v4 command is a legacy entry point."
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("tooling").operation("sync_gpu_workspace")) {code = [impl.file("sync_remote.sh")]}

ael.Operation(ref.component("tooling"), "benchmark_collection") {
    title = "Benchmark collection throughput"
    statement = "Measures usable completed positions per wall hour under a matched checkpoint, search recipe and opening stream."
    description = "Use scripts/bench_collection.py with the same checkpoint, config, seed list and compile warm-up. Compare policy-eligible positions, completion and discard rates, drain time and memory before changing worker count, concurrency or tensor decode settings."
    effects = ["io", "blocking"]
}
impl.Bind(ref.component("tooling").operation("benchmark_collection")) {
    code = [impl.symbol("summarize_phase", file="scripts/bench_collection.py")]
}

ael.Decision("ael_system_of_record") {
    title = "AEL project record"
    statement = "Keep current project architecture, run procedures, decisions and relevant research findings in the AEL graph."
    rationale = "File contracts surface the active constraints and test evidence during implementation. Replacing superseded notes keeps historical recipes from being mistaken for current ones. Git carries tracked history and machine-generated outputs remain evidence for dated findings."
    description = "Start with ael map, inspect relevant decisions and flows, then use ael contract on files before editing. Update changed guarantees and evidence with the code. Run ael vet and ael check --strict, and run the relevant project tests separately. Keep only research that still informs the current system and record its date, protocol and uncertainty."
    governs = [ref.component("tooling")]
}
