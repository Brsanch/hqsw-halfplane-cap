#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== hqsw-halfplane-cap deterministic verification gate ==="
python3 "$REPO_ROOT/scripts/verify_all.py"
python3 "$REPO_ROOT/scripts/skeptic_part2_continuum_morse0.py" --check
python3 "$REPO_ROOT/scripts/check_part2_unconditional_morse0.py" --check

# Hygiene check: zero hardcoded local paths or agent chatter in public scripts/ and lean/
if grep -rnE --exclude=gate.sh --exclude-dir=__pycache__ '/Users/|/Volumes/|ClaudeCode|reslock|HANDOFF|!!|BREAKTHROUGH|Zero-Solver-Trust' "$REPO_ROOT/scripts/" "$REPO_ROOT/lean/HqswHalfplaneCap/" "$REPO_ROOT/lean/tail_lemma/HQSWTailLemma/"; then
  echo "FAIL: local path or agent chatter detected in public tree" >&2
  exit 1
fi

echo "=== GATE PASS ==="
