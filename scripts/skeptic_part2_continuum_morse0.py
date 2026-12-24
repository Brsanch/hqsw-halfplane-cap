#!/usr/bin/env python3
"""Replay the historical degree-27 hybrid diagnostic without importing its driver.

Check hashes, the weight window, recorded contour estimates and a one-percent
stress test. This replay cannot validate the underlying profile perturbation,
quadrature, continuum estimates or the resulting spectral claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from mpmath import iv, mp

from hqsw_interval import decode, hi, lo

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certs"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def diagnostic_scope():
    """Labels shared by the historical driver and its arithmetic report."""
    return {
        "mission": "Historical degree-27 hybrid diagnostic at alpha = 1/4",
        "tier": "diagnostic",
        "unverified_assumptions": [
            "The profile perturbation factors 100, 50 and 10 suffice throughout the rectangle.",
            "Ten times the order 32 versus 36 discrepancies at two frequencies covers quadrature error.",
            "The sampled dissipation and kernel norms, the K2 estimate 0.92 and the tail estimates suffice.",
            "Floating-point Cholesky and the power iteration factor 1.02 suffice for the inverse and segment estimates.",
        ],
    }


def require_hybrid_input(cert):
    scope = diagnostic_scope()
    fields = {"verdict", "alpha", "beta_w_exact", "gamma_sep", "input_hashes",
              "discretization", "continuum_analytic_bounds", "contour_summary", "elapsed_sec"}
    if (not isinstance(cert, dict) or cert.keys() != scope.keys() | fields
            or any(cert[k] != v for k, v in scope.items())
            or cert["verdict"] != "HYBRID_DIAGNOSTIC_PASS"):
        raise ValueError("Expected the historical hybrid diagnostic with all unverified assumptions")
    grid = cert["discretization"]
    if ((cert["alpha"], cert["beta_w_exact"], cert["gamma_sep"]) != ("1/4", "31/25", 0.035)
            or (grid["P"], grid["p_max"], grid["N"]) != (76, 27, 2128)):
        raise ValueError("Unexpected parameters for the degree-27 diagnostic")


def require_diagnostic_scope(cert, report):
    require_hybrid_input(cert)
    scope = diagnostic_scope()
    if (not isinstance(report, dict)
            or report.keys() != scope.keys() | {"skeptic_verdict", "hashes", "checks", "elapsed_sec"}
            or any(report[k] != v for k, v in scope.items())
            or report["skeptic_verdict"] != "HYBRID_DIAGNOSTIC_PASS_4_OF_4"):
        raise ValueError("Expected a diagnostic replay with all unverified assumptions")


def decode_iv(obj: dict):
    return decode(obj["exact_iv"])


def angle(pair):
    if (not isinstance(pair, list) or len(pair) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in pair)
            or pair[0] > pair[1]):
        raise ValueError("Expected two finite ordered argument endpoints")
    return iv.mpf(pair)


def main():
    if not __debug__:
        raise RuntimeError("The diagnostic requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the archived report without writing")
    args = parser.parse_args()
    t0 = time.time()
    mp.dps = 65
    iv.dps = 60

    cert_path = CERT_DIR / "part2_continuum_morse0_cert.json"
    a025_path = CERT_DIR / "a025_multipanel_cap.json"
    prof_path = SCRIPTS_DIR / "step1_multipanel_newton50.json"

    cert = json.loads(cert_path.read_text())
    require_hybrid_input(cert)
    a025 = json.loads(a025_path.read_text())

    # S1. Verify the complete set of recorded inputs.
    inputs = (a025_path, prof_path, SCRIPTS_DIR / "certify_part2_continuum_morse0.py",
              SCRIPTS_DIR / "hqsw_interval.py", Path(__file__).resolve())
    hashes = {p.name: sha256_file(p) for p in inputs}
    s1_hashes = {**hashes, cert_path.name: sha256_file(cert_path)}
    s1_pass = (hashes == cert["input_hashes"]
               and all(hashes[k] == a025["source_hashes"][k]
                       for k in (prof_path.name, "hqsw_interval.py")))
    assert s1_pass, "S1 SHA-256 provenance check failed"

    # S2. Recompute the admissible weight window from exact profile intervals.
    p_iv = decode_iv(a025["certified_parameters"]["p"])
    tcl_iv = decode_iv(a025["certified_parameters"]["tilde_c_l"])
    beta_w = iv.mpf(31) / iv.mpf(25)
    # Contour-safe upper bound: beta_w < (1/2 + p) - gamma_sep / tilde_c_l
    gamma_sep = iv.mpf(35) / iv.mpf(1000)
    beta_upper = (iv.mpf(1) / 2 + p_iv) - gamma_sep / tcl_iv
    s2_pass = bool(beta_w.a > 1 and beta_w.b < beta_upper.a)
    assert s2_pass, f"S2 admissible beta_w check failed: beta_upper={beta_upper}"

    # S3. Recompute the winding from four phase intervals and check the recorded inequalities.
    iv.dps = 50
    cs = cert["contour_summary"]
    bnd = cert["continuum_analytic_bounds"]
    d_L1 = angle(cs["d_arg_left_0_10_iv"])
    d_L2 = angle(cs["d_arg_left_10_Tc_iv"])
    d_Top = angle(cs["d_arg_top_iv"])
    d_R = angle(cs["d_arg_right_iv"])
    w_iv = -(d_L1 + d_L2 + d_Top + d_R) / iv.pi
    w_lo, w_hi = lo(w_iv), hi(w_iv)
    saved = angle(cs["winding_iv"])
    recomp_winding = int(round(0.5 * (w_lo + w_hi)))
    s3_pass = (
        type(cs["winding_count"]) is int
        and cs["winding_count"] == recomp_winding == 0
        and -0.05 < w_lo <= recomp_winding <= w_hi < 0.05
        and w_lo <= saved.a <= recomp_winding <= saved.b <= w_hi
        and cs["max_continuum_rho_schur"] < 1.0
        and cs["max_continuum_T_pp"] < 1.0
        and cs["max_seg_contraction"] < 0.90
        and bnd["outer_T_ub_at_sigma0"] < 1.0
        and bnd["outer_T_ub_at_Tc"] < 1.0
    )
    assert s3_pass, "S3 diagnostic winding or threshold check failed"

    # S4. Inflate the recorded exterior estimates by one percent.
    outer_sigma0_infl = 1.01 * bnd["outer_T_ub_at_sigma0"]
    outer_Tc_infl = 1.01 * bnd["outer_T_ub_at_Tc"]
    s4_pass = bool(outer_sigma0_infl < 1.0 and outer_Tc_infl < 1.0 and cs["sup_inv_I_minus_TN_rump_ub"] < 20.0)
    assert s4_pass, "S4 1% inflation check failed"

    out = {
        **diagnostic_scope(),
        "skeptic_verdict": "HYBRID_DIAGNOSTIC_PASS_4_OF_4",
        "hashes": s1_hashes,
        "checks": {
            "S1_sha256_provenance": {"pass": s1_pass},
            "S2_iv60_beta_w_window": {
                "pass": s2_pass,
                "beta_w": 1.24,
                "beta_upper_lb": lo(beta_upper),
            },
            "S3_iv50_winding_and_recorded_estimates": {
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
    if args.check:
        stored = json.loads(out_path.read_text())
        require_diagnostic_scope(cert, stored)
        # Keep JSON booleans distinct from numbers. Only the elapsed time can vary.
        stored["elapsed_sec"] = out["elapsed_sec"]
        if json.dumps(stored, sort_keys=True, allow_nan=False) != json.dumps(out, sort_keys=True, allow_nan=False):
            raise ValueError("Archived hybrid report differs from the diagnostic replay")
    else:
        out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"{out['skeptic_verdict']} · degree-27 historical arithmetic only, "
          "with unverified profile, quadrature and operator estimates.")


if __name__ == "__main__":
    main()
