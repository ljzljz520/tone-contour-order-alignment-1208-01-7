#!/usr/bin/env bash
# Run the full acceptance contract pinned to exactly three CPU cores and a
# six-minute budget for the training stage. Requires taskset (util-linux).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

export TONELAB_EXPECT_CORES=3

if command -v taskset >/dev/null 2>&1; then
  echo "[run_acceptance] pinning to CPU cores 0,1,2"
  exec taskset -c 0,1,2 node tools/acceptance.mjs "$@"
else
  echo "[run_acceptance] taskset not found; running without core pinning"
  exec node tools/acceptance.mjs "$@"
fi
