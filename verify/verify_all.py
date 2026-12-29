#!/usr/bin/env python3
"""Unified Zero-Producer-Import Standalone Verifier for HQSW alpha = 1/4
(Part I + Track 1 Dual-System Continuum + Track 2 Vertical Cross-Check + Part IIIb Nonlinear Blowup).

Verification scope (explicitly separated):
  1. Linear & spectral exact-rational layer (`verify_linear_closure.py`, stdlib only):
     - Re-proves from scratch all five six-point cardinal stencil-symbol inequalities,
       degree-7 depth-6 de Casteljau Bernstein interpolation bounds, and the 50-digit
       analytic diagonal-model phase Delta arg det S_0 on [0, 19].
     - Authenticates all three linear summary certificates against SHA256SUMS-linear.txt
       and hard-pinned SHA-256 digests from single-read byte buffers, and checks all
       Part-I Q5, dual-system Track-1, and Track-2 [0, 19] inequalities (zero epsilon).
  2. Cross-layer canonical binding:
     - Verifies exact byte-for-byte identity between `certs/track1_continuum_dual_cert.json`
       and `certs/upstream/track1_continuum_dual_cert.json`.
  3. Part-IIIb nonlinear blowup & 2D IFT layer (`verify_part3_track1.py`, stdlib + `mpmath.iv`):
     - Authenticates all 10 files (4 upstream certificates, 5 producer scripts, and the
       deterministic Part-IIIb certificate) against `certs/SHA256SUMS.txt` and hard-pinned
       digests from single-read byte buffers.
     - Independently recomputes all Hardy, Sobolev, Mellin-Schur, subcritical cutoff IBP,
       modulation Jacobian, Plancherel-Lyapunov coercivity, bootstrap, and 2D IFT bounds
       in certified 60-digit `mpmath.iv` directly on the fixed public binary64 parameter tuple.
     - With `--with-spot-checks` (enabled by default in `verify_all.py`), runs independent
       50-digit 5-panel center D_{2,w} <= -0.15 and D_{3,w} <= -0.35 spot checks with
       zero-epsilon pointwise lower-bound consistency against certified ball bounds.
  4. What this fast verifier does NOT re-execute:
     - Does not re-run the multi-hour C++/MPFR Track-1 or parallel Track-2 sweeps from source;
       Part IIIb can be regenerated directly from source via
       `python3 -B scripts/certify_part3_track1_nonlinear_blowup.py`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

if not __debug__:
    raise RuntimeError("verify_all.py must run without Python -O")

VERIFY_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERIFY_DIR.parent
if str(VERIFY_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFY_DIR))

import verify_linear_closure as vlc  # noqa: E402
import verify_part3_track1 as vp3  # noqa: E402


def verify_unified(
    repo_root: Path = REPO_ROOT,
    with_spot_checks: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    certs_dir = repo_root / "certs"
    upstream_dir = certs_dir / "upstream"
    scripts_dir = repo_root / "scripts"

    lin_rep = vlc.verify_all(certs_dir)

    top_dual = (certs_dir / "track1_continuum_dual_cert.json").read_bytes()
    up_dual = (upstream_dir / "track1_continuum_dual_cert.json").read_bytes()
    if top_dual != up_dual:
        raise ValueError("track1_continuum_dual_cert.json differs between certs/ and certs/upstream/")

    p1_wit = json.loads((certs_dir / "part1_a025_pointwise_witness.json").read_text(encoding="utf-8"))
    up_cap = json.loads((upstream_dir / "a025_multipanel_cap.json").read_text(encoding="utf-8"))
    if p1_wit.get("z_bar_p_lam0_exact") != up_cap.get("z_bar_exact", [])[-2:]:
        raise ValueError("part1_a025_pointwise_witness.json z_bar_p_lam0_exact differs from upstream a025_multipanel_cap.json")

    p3_rep = vp3.verify_all(
        certs_dir / "part3_track1_nonlinear_blowup_cert.json",
        upstream_dir,
        scripts_dir,
        certs_dir / "SHA256SUMS.txt",
        with_spot_checks=with_spot_checks,
    )

    return {
        "verdict": "UNIFIED_HQSW_A025_CONDITIONAL_VERIFIED_PASS",
        "conditional": True,
        "conditional_premises": p3_rep["conditional_premises"],
        "zero_producer_imports": True,
        "linear_and_spectral": lin_rep,
        "part3b_nonlinear_blowup": p3_rep,
        "elapsed_sec": time.time() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified zero-producer-import conditional verifier for HQSW alpha=1/4 (Parts I, Track 1/2, Part IIIb)."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--skip-spot-checks",
        action="store_true",
        help="Skip independent 50-dps 5-panel center D2/D3 spot checks (enabled by default).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON verification report.")
    args = parser.parse_args(argv)

    try:
        rep = verify_unified(args.repo_root, with_spot_checks=not args.skip_spot_checks)
    except Exception as exc:
        print(f"UNIFIED VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        fmt = vp3._fmt_dec_directed
        lin = rep["linear_and_spectral"]
        p3 = rep["part3b_nonlinear_blowup"]
        t2 = lin["track2_vertical_crosscheck"]
        print(f"UNIFIED HQSW alpha=1/4 CONDITIONAL VERIFICATION OK ({rep['elapsed_sec']:.2f}s, directed decimal display)")
        print("  Zero producer imports | 3/3 linear + 10/10 Part-IIIb files manifest- and hard-pin-authenticated")
        print(f"  Conditional premises ({len(rep['conditional_premises'])}/4 declared assumptions recognized — not proved by arithmetic replay):")
        for idx_p, prem in enumerate(rep["conditional_premises"], start=1):
            print(f"    [{idx_p}] {prem}")
        print(
            f"  Part I Q5: S(r_lo)<={fmt(Fraction(lin['part1_pointwise']['S_r_lo_nominal']), 6, upward=True)}, "
            f"S(r_hi)<={fmt(Fraction(lin['part1_pointwise']['S_r_hi_nominal']), 6, upward=True)} | "
            f"Track 2 [0,19]: {t2['total_edges']} edges, {t2['interior_spans']} spans, |mid-S0|<={fmt(Fraction(t2['cross_track_midpoint_diff_rad']), 3, upward=True, sci=True)} rad"
        )
        print(
            f"  Part IIIb C^4: D2_ball_ub<={fmt(Fraction(p3['D2_ball_ub']), 6, upward=True)} < -0.15, "
            f"neg_D2_ub<={fmt(Fraction(p3['neg_D2_max_ub']), 6, upward=True)}, "
            f"gamma_3_lb>={fmt(Fraction(p3['gamma_3_lb']), 6, upward=False)} > 0.34"
        )
        for sname in ("primary", "auxiliary"):
            ls = lin["track1_continuum_dual"][sname]
            ps = p3["systems"][sname]
            print(
                f"  [{sname:9s}] wind={ls['deflated_winding']}, counts={ls['undeflated_counts']}, codim={ps['codimension']}, "
                f"E_P in [{fmt(Fraction(ps['c_P_lb']), 6, upward=False)}, {fmt(Fraction(ls['energy_upper']), 2, upward=True)}], "
                f"delta_boot>={fmt(Fraction(ps['delta_boot']), 4, upward=False, sci=True)}, "
                f"delta_init_H4>={fmt(Fraction(ps['delta_init_H4']), 4, upward=False, sci=True)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
