#!/usr/bin/env bash
# Run from the repository root. Each stage has its own resumable state.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.69
export PYTHONUNBUFFERED=1
export PYTHON="${PYTHON:-.venv/bin/python}"
root=artifacts/square768
checkpoints=artifacts/checkpoints_square768
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9 || { echo 'Another square768 run holds the lock'; exit 1; }
if [[ ! -s "$checkpoints/matched.pt" ]]; then
    bash train_autorestart.sh --config config/imba_chess_square768.toml --match-validation config/square768_target.json
fi
[[ -s "$checkpoints/matched.pt" ]] || { echo 'Accuracy target pending. Leaving RL stopped.'; exit 1; }
if [[ ! -s "$root/initial.pt" ]]; then
    "$PYTHON" scripts/add_auxiliary_value_head.py --checkpoint "$checkpoints/matched.pt" \
        --model-config config/imba_chess_square768_aux3.toml --output "$root/initial.tmp"
    mv "$root/initial.tmp" "$root/initial.pt"
fi
if [[ ! -s "$root/rl/actor-000016.pt" ]]; then
    source_args=(--initialize "$root/initial.pt")
    if [[ -s "$root/rl/state.json" ]]; then source_args=(--resume); fi
    "$PYTHON" scripts/run_self_play.py --config config/self_play_square768.toml \
        "${source_args[@]}" --output "$root/rl" --collect-workers 3 --concurrent-games 96 \
        --save-every 1 --max-iterations 16
fi
[[ -s "$root/rl/actor-000016.pt" ]] || { echo 'RL stopped before the diagnostic checkpoint'; exit 1; }
"$PYTHON" scripts/square768_transfer.py
