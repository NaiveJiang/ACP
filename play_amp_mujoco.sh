#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export ACP_ROBOT=roban PYTHONNOUSERSITE=1
if [[ -z "${ACP_ROBAN_DESCRIPTION:-}" && -d "$HOME/kuavo_amp_mjlab/src/mjlab/asset_zoo/robots/biped_s17_ver" ]]; then
    export ACP_ROBAN_DESCRIPTION="$HOME/kuavo_amp_mjlab/src/mjlab/asset_zoo/robots/biped_s17_ver"
fi
exec "${FOOTSTEP_PYTHON:-$ROOT/.venv_footstep/bin/python}" -m tools.amp_mujoco_panel "$@"
