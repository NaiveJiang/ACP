#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$ROOT/partymimic"
cd "$ROOT"

usage() {
    cat <<'EOF'
bash run_partymimic.sh install
bash run_partymimic.sh train LOG_DIR [PartyMimic training options]
bash run_partymimic.sh play CHECKPOINT [--motion_dir DIR | --motion FILE]
bash run_partymimic.sh evaluate CHECKPOINT [PartyMimic evaluation options]
bash run_partymimic.sh export CHECKPOINT OUTPUT.onnx
EOF
}

run=(uv run --project "$PROJECT" --python 3.11 --locked python)
case "${1:-}" in
    install)
        exec uv sync --project "$PROJECT" --python 3.11 --locked
        ;;
    train)
        shift
        log_dir="${1:?provide the training log directory}"
        shift
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
        exec "${run[@]}" -u -m partymimic.train --robot roban \
            --motion_dir "$ROOT/data/roban_lafan1_frax_s17_001" \
            --log_dir "$log_dir" "$@"
        ;;
    play|evaluate)
        mode="$1"
        shift
        checkpoint="${1:?provide a PartyMimic checkpoint}"
        shift
        flags=()
        if [[ "$mode" == play ]]; then
            flags+=(--viewer)
        fi
        exec "${run[@]}" -m partymimic.evaluate --robot roban \
            --run_dir "$(dirname -- "$checkpoint")" --ckpt "$checkpoint" "${flags[@]}" "$@"
        ;;
    export)
        shift
        output="${2:?provide the output ONNX path}"
        mkdir -p -- "$(dirname -- "$output")"
        exec "${run[@]}" "$PROJECT/tools/export_deploy_onnx.py" "$@"
        ;;
    ''|-h|--help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
