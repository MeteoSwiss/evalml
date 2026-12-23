#!/bin/bash
# Fail-closed submit wrapper (board 1065): dry-run, compare the planned GPU inference jobs with a
# required expectation, submit only on an exact match. See src/evalml/submit_guard.py.
#   tools/crps-improve/submit_guarded.sh --expect-inference N CONFIG.yaml [-- SNAKEMAKE_ARGS...]
#   tools/crps-improve/submit_guarded.sh --expect-inits run_id:init,... | @ids.txt CONFIG.yaml [-- ...]
# Before the dry-run it prints env_sha256 of every inference_venv in the config and refuses (rc 3) unless it equals
# the recorded venv_check.json; on a venv's first use pass --expect-env-sha256 SHA. For B batches add --gate.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH"
exec python -m evalml.submit_guard "$@"
