#!/usr/bin/env bash
# Reproducible local checks; --smoke adds one real Beauty training epoch.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--smoke" ) ]]; then
    echo 'Usage: scripts/check_stage2.sh [--smoke]' >&2
    exit 2
fi
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" scripts/run_experiments.py --dry_run
"$PYTHON" main.py --data_name Beauty --do_eval --load_model FMLPRec-Beauty-4eval \
    --no_cuda --result_file results/checks/reference.json
if [[ "${1:-}" == "--smoke" ]]; then
    "$PYTHON" main.py --data_name Beauty --epochs 1 --no_cuda \
        --output_dir output/stage-2-check/Beauty --result_file results/checks/beauty_one_epoch.json
fi
