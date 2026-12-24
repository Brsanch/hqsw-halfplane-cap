#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python="${HQSW_PYTHON:-python3}"

echo "=== hqsw-halfplane-cap deterministic verification gate ==="
"$python" "$REPO_ROOT/scripts/archive_manifest.py"
"$python" -m unittest discover -s "$REPO_ROOT/scripts" -p 'test_*.py'
"$python" "$REPO_ROOT/scripts/verify_all.py"
"$python" "$REPO_ROOT/scripts/skeptic_part2_continuum_morse0.py" --check
"$python" "$REPO_ROOT/scripts/check_part2_unconditional_morse0.py" --check
"$python" "$REPO_ROOT/scripts/skeptic_part3_stageb.py"
echo "Historical LR nonlinear cross-check under (L1)-(L4)"
"$python" "$REPO_ROOT/scripts/skeptic_part3_nonlinear_blowup.py" --check

# Hygiene check: zero hardcoded local paths or agent chatter across public tree
"$python" - "$REPO_ROOT" <<'PY'
import re, sys
from pathlib import Path

root = Path(sys.argv[1])
patterns = [
    "/" + "Users/",
    "/" + "Volumes/",
    "Claude" + "Code",
    "res" + "lock",
    "HAND" + "OFF",
    "!!" ,
    "BREAK" + "THROUGH",
    "Zero-Solver-" + "Trust",
]
rx = re.compile("|".join(re.escape(p) for p in patterns))
scan_paths = [
    root / "README.md",
    root / "llms.txt",
    root / "CITATION.cff",
    root / "pyproject.toml",
    root / "lean" / "REDUCTION_STATUS.md",
    root / "paper" / "hqsw_halfplane_a025_cap.tex",
]
for sub in ("scripts", "lean/HqswHalfplaneCap", "lean/tail_lemma/HQSWTailLemma"):
    base = root / sub
    if base.exists():
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.name != "gate.sh":
                scan_paths.append(p)

hits = []
for p in scan_paths:
    if not p.exists():
        continue
    for lineno, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
        if rx.search(line):
            hits.append(f"{p.relative_to(root)}:{lineno}: {line}")

if hits:
    print("FAIL: local path or agent chatter detected in public tree:", file=sys.stderr)
    for h in hits:
        print(" ", h, file=sys.stderr)
    sys.exit(1)
PY

echo "=== GATE PASS ==="
