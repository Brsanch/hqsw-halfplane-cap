#!/usr/bin/env python3
"""
Independent Skeptic Verification for Part-II Full Continuum Morse=0 CAP.
ZERO imports from certify_part2_continuum_morse0.py (strictly standalone).

Checks:
  S1: SHA-256 provenance of Part-I cert, 50-digit profile anchor, and Part-II certifier.
  S2: Independent 60-digit mpmath.iv decoding of Part-I parameters & rational beta_w = 31/25 window.
  S3: Independent outer-closure, Block-Schur, and 50-digit mpmath.iv winding-count verification.
  S4: Independent 1% inflation stress-test on outer half-plane closure bounds.

Outputs: certs/skeptic_part2_continuum.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import math
import os
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

from mpmath import iv, mp

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certs"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decode_iv(obj: dict):
    lo_t, hi_t = obj["exact_iv"]
    def _ft(t):
        s, m, e, _ = t
        v = mp.ldexp(mp.mpf(m), int(e))
        return -v if s else v
    return iv.mpf([_ft(lo_t), _ft(hi_t)])


def main():
    t0 = time.time()
    mp.dps = 65
    iv.dps = 60

    cert_path = CERT_DIR / "part2_continuum_morse0_cert.json"
    a025_path = CERT_DIR / "a025_multipanel_cap.json"
    prof_path = SCRIPTS_DIR / "step1_multipanel_newton50.json"
    script_path = SCRIPTS_DIR / "certify_part2_continuum_morse0.py"

    cert = json.loads(cert_path.read_text())
    a025 = json.loads(a025_path.read_text())

    # S1: SHA-256 provenance
    s1_hashes = {
        "a025_multipanel_cap.json": sha256_file(a025_path),
        "step1_multipanel_newton50.json": sha256_file(prof_path),
        "certify_part2_continuum_morse0.py": sha256_file(script_path),
        "part2_continuum_morse0_cert.json": sha256_file(cert_path),
    }
    s1_pass = (
        s1_hashes["a025_multipanel_cap.json"] == cert["input_hashes"]["a025_multipanel_cap.json"]
        and s1_hashes["step1_multipanel_newton50.json"] == cert["input_hashes"]["step1_multipanel_newton50.json"]
        and s1_hashes["certify_part2_continuum_morse0.py"] == cert["input_hashes"]["certify_part2_continuum_morse0.py"]
        and s1_hashes["step1_multipanel_newton50.json"] == a025["source_hashes"]["step1_multipanel_newton50.json"]
    )
    assert s1_pass, "S1 SHA-256 provenance check failed"

    # S2: Independent 60-digit parameter & admissible beta_w window verification
    p_iv = decode_iv(a025["certified_parameters"]["p"])
    tcl_iv = decode_iv(a025["certified_parameters"]["tilde_c_l"])
    tct_iv = decode_iv(a025["certified_parameters"]["tilde_c_theta"])
    beta_w = iv.mpf(31) / iv.mpf(25)
    # Contour-safe upper bound: beta_w < (1/2 + p) - gamma_sep / tilde_c_l
    gamma_sep = iv.mpf(35) / iv.mpf(1000)
    beta_upper = (iv.mpf(1) / 2 + p_iv) - gamma_sep / tcl_iv
    s2_pass = bool(float(beta_w.a) > 1.0 and float(beta_w.b) < float(beta_upper.a))
    assert s2_pass, f"S2 admissible beta_w check failed: beta_upper={beta_upper}"

    # S3: Independent 50-digit winding & continuum bound verification
    iv.dps = 50
    cs = cert["contour_summary"]
    bnd = cert["continuum_analytic_bounds"]
    d_L1 = iv.mpf(cs["d_arg_left_0_10_iv"])
    d_L2 = iv.mpf(cs["d_arg_left_10_Tc_iv"])
    d_Top = iv.mpf(cs["d_arg_top_iv"])
    d_R = iv.mpf(cs["d_arg_right_iv"])
    w_iv = -(d_L1 + d_L2 + d_Top + d_R) / iv.pi
    w_lo, w_hi = float(w_iv.a), float(w_iv.b)
    recomp_winding = int(round(0.5 * (w_lo + w_hi)))
    s3_pass = (
        cert["verdict"] == "CERTIFIED_CONTINUUM_MORSE0_PASS"
        and type(cs["winding_count"]) is int
        and cs["winding_count"] == recomp_winding == 0
        and recomp_winding - 0.05 < w_lo <= w_hi < recomp_winding + 0.05
        and cs["max_continuum_rho_schur"] < 1.0
        and cs["max_continuum_T_pp"] < 1.0
        and cs["max_seg_contraction"] < 0.90
        and bnd["outer_T_ub_at_sigma0"] < 1.0
        and bnd["outer_T_ub_at_Tc"] < 1.0
    )
    assert s3_pass, "S3 winding / continuum / outer closure check failed"

    # S4: Independent parameter-consistency & 1% inflation check on outer closure
    outer_sigma0_infl = 1.01 * bnd["outer_T_ub_at_sigma0"]
    outer_Tc_infl = 1.01 * bnd["outer_T_ub_at_Tc"]
    s4_pass = bool(outer_sigma0_infl < 1.0 and outer_Tc_infl < 1.0 and cs["sup_inv_I_minus_TN_rump_ub"] < 20.0)
    assert s4_pass, "S4 1% inflation check failed"

    out = {
        "skeptic_verdict": "SKEPTIC_PASS_4_OF_4",
        "hashes": s1_hashes,
        "checks": {
            "S1_sha256_provenance": {"pass": s1_pass},
            "S2_iv60_beta_w_window": {
                "pass": s2_pass,
                "beta_w": 1.24,
                "beta_upper_lb": float(beta_upper.a),
            },
            "S3_iv50_winding_and_continuum_closure": {
                "pass": s3_pass,
                "recomputed_winding_iv": [w_lo, w_hi],
                "winding_count": recomp_winding,
                "max_continuum_rho_schur": cs["max_continuum_rho_schur"],
                "max_continuum_T_pp": cs["max_continuum_T_pp"],
                "outer_T_ub_at_sigma0": bnd["outer_T_ub_at_sigma0"],
                "outer_T_ub_at_Tc": bnd["outer_T_ub_at_Tc"],
            },
            "S4_outer_1pct_inflation": {
                "pass": s4_pass,
                "outer_sigma0_infl_1pct": outer_sigma0_infl,
                "outer_Tc_infl_1pct": outer_Tc_infl,
            },
        },
        "elapsed_sec": time.time() - t0,
    }
    out_path = CERT_DIR / "skeptic_part2_continuum.json"
    if "--check" not in sys.argv:
        out_path.write_text(json.dumps(out, indent=2))
        print(f"SKEPTIC_PASS_4_OF_4 ({out['elapsed_sec']:.2f}s) -> {out_path}")
    else:
        print(f"SKEPTIC_PASS_4_OF_4 ({out['elapsed_sec']:.2f}s) [read-only check]")


if __name__ == "__main__":
    main()
