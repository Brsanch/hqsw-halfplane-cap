#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# A local development log may exist in a checkout, never in its index or archive.
if [[ -e .git ]]; then
    tracked_log=$(git ls-files -- AI_USAGE.md)
elif [[ -e AI_USAGE.md || -L AI_USAGE.md ]]; then
    tracked_log=AI_USAGE.md
else
    tracked_log=
fi
if [[ -n "$tracked_log" ]]; then
    echo "Refusing a release containing AI_USAGE.md" >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python="${HQSW_PYTHON:-python3}"
"$python" -B verify/verify_all.py
"$python" -B -m unittest discover -s tests -p 'test_*.py' -v
