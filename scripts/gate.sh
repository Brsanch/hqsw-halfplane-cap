#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== hqsw-halfplane-cap deterministic verification gate ==="
python3 "$REPO_ROOT/scripts/verify_all.py"
python3 "$REPO_ROOT/scripts/skeptic_part2_continuum_morse0.py" --check

# Hygiene check: zero hardcoded local paths or agent chatter in scripts/
if grep -rnE --exclude=gate.sh '/Users/|/Volumes/|ClaudeCode|reslock|HANDOFF|!!|BREAKTHROUGH|Zero-Solver-Trust' "$REPO_ROOT/scripts/"; then
  echo "FAIL: local path or agent chatter detected in scripts/" >&2
  exit 1
fi

echo "=== GATE PASS ==="
