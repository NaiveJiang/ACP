#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export ACP_ROBOT=roban
export ACP_ROBAN_DESCRIPTION="${ACP_ROBAN_DESCRIPTION:-$HOME/kuavo_amp_mjlab/src/mjlab/asset_zoo/robots/biped_s17_ver}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
exec "${FOOTSTEP_PYTHON:-$ROOT/.venv_footstep/bin/python}" -m supermimic.acp.footstep.train_continuous_motion \
  --base-lmm logs/roban_lmm_frax_s17_002/model \
  --codec logs/roban_lmm_frax_s17_002/codec \
  --upstream logs/motion_matching_upstream_roban_frax_001 "$@"
