#!/bin/bash
# Fail-closed submit wrapper (board 1065): dry-run, compare the planned GPU inference jobs with a
# required expectation, submit only on an exact match. See src/evalml/submit_guard.py.
#   tools/crps-improve/submit_guarded.sh --expect-inference N CONFIG.yaml [-- SNAKEMAKE_ARGS...]
#   tools/crps-improve/submit_guarded.sh --expect-inits run_id:init,... | @ids.txt CONFIG.yaml [-- ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH"
exec python -m evalml.submit_guard "$@"
