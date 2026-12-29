#!/usr/bin/env bash
# Use within one local lease. Stdout is the report only.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TMPDIR:?set a private scratch directory for the local compiler}"
test -d "$TMPDIR"
python="${HQSW_PYTHON:-python3}"
"$python" -B -O -m unittest discover -s second -t . -p 'test_*.py' -v
"$python" -B -O -m second.check --threads "${HQSW_THREADS:-1}" "$@"
