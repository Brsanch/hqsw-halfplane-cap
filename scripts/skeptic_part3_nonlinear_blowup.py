#!/usr/bin/env python3
"""
50-Digit mpmath.iv Cross-Check Verifier for HQSW v3 Part-IIIb
(5-Panel C^4 Ball Cascade, Level-3 Dissipativity, Nonlinear Blowup Closure & 2D IFT).

Note on TCB: This script imports helper routines from `part3_c4_ball_5panel_iv` and
`certify_part3_nonlinear_blowup` to run independent 50-dps spot-checks on Panel 0..4
center regularity and algebraic cross-checks against the archived Part-IIIb certificate.
For strictly zero-import standalone verification of all archived certificates, run
`scripts/verify_all.py`.

Checks:
  1. Exact SHA-256 provenance of all upstream certificates and scripts.
  2. Lossless 50-dps mpmath.iv decoding & consistency of certified parameters and intervals.
  3. Algebraic re-verification of:
       - M_mod^{-1} / (1 - rho_ball_max) and det_T == -1
       - Weighted-L^2 coercivity c_P_lb = 1 / (2 * (neg_D2_max_ub + K_nl_op_ub + beta_lyap))
       - Subcritical x-dependent smooth-cutoff IBP absorption eps_3_cert & gamma_3_eff_lb > 0.15
       - Quadratic completion 2 * (gamma_3_eff_lb - beta_lin) - kappa * C_32_lin^2 > 0
       - Nonlinear bootstrap margin, modulation invertibility, finite-time blowup integral
       - Quantitative 2D IFT self-map, contraction, scaling distortion, and initial energy ball
  4. Strict scalar thresholds matching HQSW v3 Part-IIIb acceptance gate:
       gamma_3_lb > 0.34, margin_nl_lb > 0, mod_invert_ratio_ub < 0.5,
       blowup_int_ub < 0.25, ift_self_map_ratio_ub < 1.0, ift_contraction_ub < 0.5,
       init_energy_sqrt_over_delta_boot_ub < 1.0, codimension == 0,
       zero_magic_constants == True.
  5. Independent 50-dps iv spot checks on Panel 0..4 regularity, D_{3,w} <= -gamma_3 < -0.34,
     and analytic Hardy/Mellin/IBP constants (also runnable via --check-c4-only without
     requiring certs/part2_lyapunov_riesz_cert.json).
  6. Optional --check mode (used in gate.sh): validates both Part-IIIb certificate and
     archived skeptic_part3_nonlinear_blowup.json read-only without rewriting JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

if not __debug__:
    raise RuntimeError("skeptic_part3_nonlinear_blowup.py must run without Python -O")

from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CERT_DIR = REPO_ROOT / "certs"
sys.path.insert(0, str(SCRIPTS_DIR))

from hqsw_interval import decode, hi, lo, lower, upper
from part3_c4_ball_5panel_iv import (
    _gamma_iv_exact,
    eval_center_far_ybox,
    eval_center_fin_box,
    load_5panel_part1_data,
    sha256_file,
)
from certify_part3_nonlinear_blowup import (
    _extract_part2_fields,
    _require_strict_int,
    compute_analytic_nonlinear_constants_iv,
    compute_u3_ibp_bounds_iv,
    run_part3_closure,
)


def _check_iv_consistent(val_iv: iv.mpf, scalar_val: float, is_lb: bool, label: str):
    """Verify scalar JSON number sits cleanly outside/on the true side of exact_iv."""
    if is_lb:
        assert lo(val_iv) >= scalar_val - 1e-15, f"{label} lo={lo(val_iv)} < scalar={scalar_val}"
    else:
        assert hi(val_iv) <= scalar_val + 1e-15, f"{label} hi={hi(val_iv)} > scalar={scalar_val}"


def verify_c4_spot_checks(p1: dict, s1: dict, bw: iv.mpf) -> dict:
    """Independent 50-dps iv MVT & graded y-box spot checks on 5-panel center."""
    if isinstance(p1.get("source_hashes"), dict) and "step1_multipanel_newton50.json" in p1["source_hashes"]:
        assert p1["source_hashes"]["step1_multipanel_newton50.json"] == sha256_file(
            SCRIPTS_DIR / "step1_multipanel_newton50.json"
        ), "step1_multipanel_newton50.json SHA-256 mismatch vs a025_multipanel_cap.json!"

    data = load_5panel_part1_data(p1, s1)
    tct = data["tct_bar"]
    max_d3_spot = iv.mpf("-1e9")
    n_spot = [64, 64, 64, 96]
    for pm, pan in enumerate(data["fin_panels"]):
        ns = n_spot[pm]
        step = (pan["b"] - pan["a"]) / iv.mpf(ns)
        half = step / iv.mpf(2)
        for j in range(ns):
            xa = pan["a"] if j == 0 else (pan["a"] + iv.mpf(j) * step)
            xb_hi = pan["b"] if j + 1 == ns else (pan["a"] + iv.mpf(j + 1) * step)
            xm = (xa + xb_hi) / iv.mpf(2)
            xb = iv.mpf([lower(xa), upper(xb_hi)])
            f0m, th0m, th1m, th2m, _, _ = eval_center_fin_box(pan, xm)
            v0m = tct * th0m / th1m
            v1m = (tct * th1m - v0m * th2m) / th1m
            r2m = iv.mpf(1) + xm * xm
            D3m = tct - iv.mpf("2.5") * v1m + (bw + iv.mpf(1)) * (xm * xm / r2m) * (tct * f0m / th1m)

            f0, th0, th1, th2, th3, _ = eval_center_fin_box(pan, xb)
            inv1 = iv.mpf(1) / th1
            v0 = tct * th0 * inv1
            v1 = (tct * th1 - v0 * th2) * inv1
            v2 = (tct * th2 - iv.mpf(2) * v1 * th2 - v0 * th3) * inv1
            r2 = iv.mpf(1) + xb * xb
            d_qvx = ((iv.mpf(1) - xb * xb) / (r2 * r2)) * v0 + (xb / r2) * v1
            D3 = D3m + half * abs(-iv.mpf("2.5") * v2 + (bw + iv.mpf(1)) * d_qvx)
            if hi(D3) > hi(max_d3_spot):
                max_d3_spot = iv.mpf(hi(D3))

    for ya_b, yb_b, nb in [
        (iv.mpf(0), iv.mpf(1) / iv.mpf(256), 48),
        (iv.mpf(1) / iv.mpf(256), iv.mpf(1) / iv.mpf(32), 96),
        (iv.mpf(1) / iv.mpf(32), iv.mpf(1) / iv.mpf(4), 96),
        (iv.mpf(1) / iv.mpf(4), iv.mpf(1), 96),
    ]:
        wy = (yb_b - ya_b) / iv.mpf(nb)
        for j in range(nb):
            ya_pt = ya_b if j == 0 else (ya_b + iv.mpf(j) * wy)
            yb_pt = yb_b if j + 1 == nb else (ya_b + iv.mpf(j + 1) * wy)
            yb = iv.mpf([lower(ya_pt), upper(yb_pt)])
            ef = eval_center_far_ybox(data, yb, bw)
            if hi(ef["D3"]) > hi(max_d3_spot):
                max_d3_spot = iv.mpf(hi(ef["D3"]))

    assert hi(max_d3_spot) < -0.35, f"Independent center D3 max too high: {max_d3_spot}"

    # Verify Hardy Picone condition 2*bw - 1 in (0, 2]
    assert 0.0 < lo(iv.mpf(2) * bw - iv.mpf(1)) and hi(iv.mpf(2) * bw - iv.mpf(1)) <= 2.0

    # Verify independent IBP bounds at r0=3e-5 and r0=0.25
    ibp_lin = compute_u3_ibp_bounds_iv(iv.mpf(3) / iv.mpf(100000), iv.mpf(3) / iv.mpf(4), bw)
    ibp_nl = compute_u3_ibp_bounds_iv(iv.mpf(1) / iv.mpf(4), bw - iv.mpf("0.5"), bw)
    assert lo(ibp_lin["far_h2"]) > 0.0 and lo(ibp_nl["near_schur"]) > 0.0

    return {
        "center_D3_max_spot_ub": hi(max_d3_spot),
        "ibp_lin_near_schur_ub": hi(ibp_lin["near_schur"]),
        "ibp_lin_far_h2_ub": hi(ibp_lin["far_h2"]),
        "ibp_nl_near_schur_ub": hi(ibp_nl["near_schur"]),
        "ibp_nl_far_h2_ub": hi(ibp_nl["far_h2"]),
    }


def verify_full_certificate(cert_path: Path) -> dict:
    """Independently re-verify every invariant and SHA-256 provenance of Part-IIIb cert."""
    t0 = time.time()
    mp.dps = 55
    iv.dps = 50
    bw = iv.mpf(124) / iv.mpf(100)

    cert = json.loads(cert_path.read_text())

    p1_path = CERT_DIR / "a025_multipanel_cap.json"
    s1_path = SCRIPTS_DIR / "step1_multipanel_newton50.json"
    p2_path = CERT_DIR / "part2_lyapunov_riesz_cert.json"
    c4_py = SCRIPTS_DIR / "part3_c4_ball_5panel_iv.py"
    p3_py = SCRIPTS_DIR / "certify_part3_nonlinear_blowup.py"

    assert p1_path.exists() and s1_path.exists() and p2_path.exists()

    p1 = json.loads(p1_path.read_text())
    s1 = json.loads(s1_path.read_text())
    p2 = json.loads(p2_path.read_text())
    p2_data = _extract_part2_fields(p2)
    assert cert["conditional_on"] == p2_data["conditional_on"]

    # 1. Exact SHA-256 provenance verification
    expected_hashes = {
        "a025_multipanel_cap.json": sha256_file(p1_path),
        "step1_multipanel_newton50.json": sha256_file(s1_path),
        "part2_lyapunov_riesz_cert.json": sha256_file(p2_path),
        "part3_c4_ball_5panel_iv.py": sha256_file(c4_py),
        "certify_part3_nonlinear_blowup.py": sha256_file(p3_py),
    }
    assert cert.get("input_hashes") == expected_hashes, "SHA-256 input_hashes mismatch!"
    if isinstance(p1.get("source_hashes"), dict) and "step1_multipanel_newton50.json" in p1["source_hashes"]:
        assert p1["source_hashes"]["step1_multipanel_newton50.json"] == expected_hashes["step1_multipanel_newton50.json"]

    # 2. Required acceptance flags & scalar bounds
    assert cert["status"] == "PART3-5PANEL-NONLINEAR-BLOWUP-CONDITIONAL-PASS"
    assert cert["alpha"] == "1/4"
    assert abs(float(cert["beta_w"]) - 1.24) < 1e-12
    assert cert["iv_dps"] == 50
    assert cert["zero_magic_constants"] is True

    l3 = cert["level3_dissipativity"]
    ml = cert["modulation_and_lyapunov"]
    nl = cert["analytic_nonlinear_constants"]
    bs = cert["bootstrap_closure"]
    ift = cert["quantitative_2d_ift"]

    assert l3["gamma_3_lb"] > 0.34, f"gamma_3_lb <= 0.34: {l3['gamma_3_lb']}"
    assert bs["margin_nl_lb"] > 0.0, f"margin_nl_lb <= 0: {bs['margin_nl_lb']}"
    assert bs["mod_invert_ratio_ub"] < 0.5, f"mod_invert_ratio_ub >= 0.5: {bs['mod_invert_ratio_ub']}"
    assert bs["blowup_int_ub"] < 0.25, f"blowup_int_ub >= 0.25: {bs['blowup_int_ub']}"
    assert ift["ift_self_map_ratio_ub"] < 1.0, f"ift_self_map_ratio_ub >= 1: {ift['ift_self_map_ratio_ub']}"
    assert ift["ift_contraction_ub"] < 0.5, f"ift_contraction_ub >= 0.5: {ift['ift_contraction_ub']}"
    assert ift["init_energy_sqrt_over_delta_boot_ub"] < 1.0, (
        f"init_energy_sqrt_over_delta_boot_ub >= 1: {ift['init_energy_sqrt_over_delta_boot_ub']}"
    )
    recomp_n_unstable = _require_strict_int(p2_data["n_unstable_modes"], "p2_data.n_unstable_modes")
    recomp_n_mod = 2
    assert p2_data["gamma1_winding"] == 1 and p2_data["gamma0_winding"] == 1
    recomp_codim = recomp_n_unstable - recomp_n_mod
    assert _require_strict_int(bs["n_unstable_modes"], "bs.n_unstable_modes") == recomp_n_unstable
    assert _require_strict_int(bs["n_modulation_params"], "bs.n_modulation_params") == recomp_n_mod
    assert _require_strict_int(bs["codimension"], "bs.codimension") == recomp_codim == 0
    assert bs["finite_time_blowup_certified"] is True

    # 3. Lossless 50-dps iv algebraic re-verification
    gamma_3_iv = decode(l3["exact_iv"]["gamma_3_lb"])
    D3_ball_iv = decode(l3["exact_iv"]["D3_ball_ub"])
    neg_D2_iv = decode(l3["exact_iv"]["neg_D2_max_ub"])
    assert lo(gamma_3_iv) > 0.34 and hi(gamma_3_iv + D3_ball_iv) <= 1e-40
    _check_iv_consistent(gamma_3_iv, l3["gamma_3_lb"], is_lb=True, label="gamma_3_lb")
    _check_iv_consistent(neg_D2_iv, l3["neg_D2_max_ub"], is_lb=False, label="neg_D2_max_ub")

    tct_ball = decode(p1["certified_parameters"]["tilde_c_theta"]["exact_iv"])
    tcl_ball = decode(p1["certified_parameters"]["tilde_c_l"]["exact_iv"])
    det_T = tct_ball - iv.mpf("0.5") * tcl_ball
    # Part I sets tct = (tcl-2)/2, so det_T = -1 exactly for the true values; test containment, not a fixed width.
    assert lo(det_T) <= -1 <= hi(det_T)

    n1 = decode(ml["norm_eta1_pp_iv"]["exact_iv"])
    n0 = decode(ml["norm_eta0_pp_iv"]["exact_iv"])
    m_base = iv.sqrt((tct_ball / n1) ** 2 + (iv.mpf("0.5") / n0) ** 2 + (tcl_ball / n1) ** 2 + (iv.mpf(1) / n0) ** 2)
    m_full = m_base / (iv.mpf(1) - p2_data["rho_ball_max"])
    m_cert = decode(ml["exact_iv"]["M_mod_inv_norm_ub"])
    assert hi(m_full) <= hi(m_cert) + 1e-35
    assert hi(m_cert) <= ml["M_mod_inv_norm_ub"] + 1e-15

    c_P_recomp = iv.mpf(1) / (iv.mpf(2) * (neg_D2_iv + p2_data["K_nl_op_ub"] + p2_data["beta_lyap"]))
    c_P_cert = decode(ml["exact_iv"]["c_P_lb"])
    assert lo(c_P_cert) <= lo(c_P_recomp) + 1e-40 and lo(c_P_cert) > 0.0
    _check_iv_consistent(c_P_cert, ml["c_P_lb"], is_lb=True, label="c_P_lb")

    # 4. Independently recompute analytic nonlinear, bootstrap & IFT constants from primitive bounds
    alpha_iv = iv.mpf(1) / iv.mpf(4)
    C_hp_re = (
        (iv.mpf(2) ** (iv.mpf(2) * alpha_iv - iv.mpf(1)))
        * _gamma_iv_exact(iv.mpf(1) + alpha_iv)
        / (iv.pi * _gamma_iv_exact(iv.mpf(1) - alpha_iv))
    ) / alpha_iv
    lam0_ball = decode(p1["certified_parameters"]["lam0"]["exact_iv"])
    c4_re = {
        "p_ball": decode(p1["certified_parameters"]["p"]["exact_iv"]),
        "p_eff": iv.mpf(3) / iv.mpf(4),
        "tct_ball": tct_ball,
        "lam0_ball": lam0_ball,
        "C_hp_eff_ball": abs(tct_ball * lam0_ball * C_hp_re),
        "gamma_3_lb": gamma_3_iv,
        "sup_f_ub": iv.mpf(l3["sup_f_ub"]),
        "sup_v1_ub": iv.mpf(l3["sup_v1_ub"]),
        "sup_w1_v2_ub": iv.mpf(l3["sup_w1_v2_ub"]),
        "sup_w2_v3_ub": iv.mpf(l3["sup_w2_v3_ub"]),
        "sup_th1_p_ub": iv.mpf(l3["sup_th1_p_ub"]),
        "sup_th2_p_ub": iv.mpf(l3["sup_th2_p_ub"]),
        "sup_th3_p_ub": iv.mpf(l3["sup_th3_p_ub"]),
        "sup_th4_p_ub": iv.mpf(l3["sup_th4_p_ub"]),
    }
    nl_re = compute_analytic_nonlinear_constants_iv(c4_re, bw)
    assert hi(nl_re["eps_3_cert"]) <= nl["eps_3_cert_ub"] + 1e-12
    assert lo(nl_re["gamma_3_eff_lb"]) >= nl["gamma_3_eff_lb"] - 1e-12 and lo(nl_re["gamma_3_eff_lb"]) > 0.15
    assert hi(nl_re["C_32_lin"]) <= nl["C_32_lin_ub"] + 1e-6
    assert hi(nl_re["C_N2_max"]) <= nl["C_N2_max_ub"] + 1e-10
    assert hi(nl_re["C_U3_nl_near"]) <= nl["C_U3_nl_near_ub"] + 1e-10
    assert hi(nl_re["C_U3_nl_far"]) <= nl["C_U3_nl_far_ub"] + 1e-10

    h4w = ml["H4_weighted_norms"]
    n_th2_w2_iv = iv.mpf(h4w["n_th2_w2_ub"])
    n_xth1_pp_w2_iv = iv.mpf(h4w["n_xth1_pp_w2_ub"])
    n_th3_w3_iv = iv.mpf(h4w["n_th3_w3_ub"])
    n_xth1_ppp_w3_iv = iv.mpf(h4w["n_xth1_ppp_w3_ub"])
    n_th4_w4_iv = iv.mpf(h4w["n_th4_w4_ub"])

    psi_sum_iv = p2_data["psi_sum_riesz_ub"]
    C_dM_re = iv.mpf(2) * iv.sqrt(iv.mpf(2)) * psi_sum_iv
    C_mod_re = C_dM_re * m_cert * nl_re["C_N2_max"]
    P_s_re = iv.mpf(1) + psi_sum_iv
    C_R2_re = P_s_re * (nl_re["C_N2_max"] + iv.mpf(2) * C_mod_re)
    C_mod_vec_3 = n_th3_w3_iv if hi(n_th3_w3_iv) >= hi(n_xth1_ppp_w3_iv) else n_xth1_ppp_w3_iv
    C_N3_re = (
        (iv.mpf("4.5") + bw) * nl_re["C_U1_inf"]
        + iv.mpf(3) * nl_re["C_w1_U2_inf"]
        + (nl_re["C_U3_nl_near"] + nl_re["C_U3_nl_far"])
        + C_mod_re * C_mod_vec_3
        + (iv.mpf("5.5") + bw) * C_mod_re
    )
    assert hi(C_mod_re) <= nl["C_mod_ub"] + 1e-8
    assert hi(C_R2_re) <= nl["C_R2_quad_ub"] + 1e-8
    assert hi(C_N3_re) <= nl["C_N3_cub_ub"] + 1e-8

    kappa_iv = decode(bs["exact_iv"]["kappa"])
    delta_boot_iv = decode(bs["exact_iv"]["delta_boot"])
    margin_iv = decode(bs["exact_iv"]["margin_nl_lb"])
    mod_inv_iv = decode(bs["exact_iv"]["mod_invert_ratio_ub"])
    blow_iv = decode(bs["exact_iv"]["blowup_int_ub"])

    assert lo(margin_iv) > 0.0
    assert hi(mod_inv_iv) < 0.5
    assert hi(blow_iv) < 0.25

    beta_lin_iv = iv.mpf(3) / iv.mpf(4) * p2_data["beta_lyap"]
    beta_nl_iv = iv.mpf("0.5") * p2_data["beta_lyap"]
    beta_margin_re = beta_lin_iv - beta_nl_iv
    assert lo(iv.mpf(2) * (nl_re["gamma_3_eff_lb"] - beta_lin_iv) - kappa_iv * (nl_re["C_32_lin"] ** 2)) > 0.0

    S_re = iv.mpf(1) / iv.sqrt(c_P_cert) + iv.mpf(1) / iv.sqrt(kappa_iv)
    C_cub_re = iv.mpf(2) * p2_data["C_P_ub"] * (iv.mpf(1) / iv.sqrt(c_P_cert)) * C_R2_re * (S_re ** 2) + iv.mpf(2) * kappa_iv * C_N3_re * (S_re ** 3)
    margin_re = iv.mpf(2) * beta_margin_re - C_cub_re * delta_boot_iv
    assert lo(margin_re) >= lo(margin_iv) - 1e-12 and lo(margin_re) > 0.0
    assert hi(m_cert * C_dM_re * S_re * delta_boot_iv) < 0.5
    assert hi(C_mod_re * (S_re ** 2) * (delta_boot_iv ** 2) / (iv.mpf(2) * beta_nl_iv)) < 0.25

    r_a_iv = decode(ift["exact_iv"]["r_a"])
    d_init_iv = decode(ift["exact_iv"]["delta_init_H4"])
    C_J0_re = iv.mpf(4) * psi_sum_iv
    L_IFT_re = iv.mpf(8) * psi_sum_iv * (n_th2_w2_iv + n_xth1_pp_w2_iv + n_th3_w3_iv + n_xth1_ppp_w3_iv + n_th4_w4_iv + iv.mpf(1))
    C_shift_re = iv.mpf(4) * (n_th2_w2_iv + n_xth1_pp_w2_iv + n_th3_w3_iv + n_xth1_ppp_w3_iv + iv.mpf(1))
    assert hi(C_J0_re) <= ift["C_J0_ub"] + 1e-10
    assert hi(L_IFT_re) <= ift["L_IFT_ub"] + 1e-8
    assert hi(C_shift_re) <= ift["C_shift_ub"] + 1e-8
    assert hi(iv.exp((bw + iv.mpf("4.5")) * iv.sqrt(iv.mpf(2)) * r_a_iv)) < 1.01

    recomp_self_ratio = m_cert * (psi_sum_iv * d_init_iv + C_J0_re * d_init_iv * r_a_iv + iv.mpf("0.5") * L_IFT_re * (r_a_iv ** 2)) / r_a_iv
    recomp_contr = m_cert * (C_J0_re * d_init_iv + L_IFT_re * r_a_iv)
    recomp_init_ratio = iv.sqrt(p2_data["C_P_ub"] + kappa_iv) * (iv.mpf(2) * d_init_iv + C_shift_re * r_a_iv) / delta_boot_iv
    assert hi(recomp_self_ratio) < 1.0
    assert hi(recomp_contr) < 0.5
    assert hi(recomp_init_ratio) < 1.0
    assert hi(iv.mpf(5) * d_init_iv) <= 1.0

    # 5. Independent 5-panel center & analytic spot-check
    spot = verify_c4_spot_checks(p1, s1, bw)

    return {
        "conditional_on": p2_data["conditional_on"],
        "verdict": "SKEPTIC_PART3_NONLINEAR_BLOWUP_CONDITIONAL_PASS",
        "iv_dps": 50,
        "input_hashes_verified": expected_hashes,
        "spot_checks": spot,
        "reverified_inequalities": {
            "gamma_3_lb": lo(gamma_3_iv),
            "margin_nl_lb": lo(margin_iv),
            "mod_invert_ratio_ub": hi(mod_inv_iv),
            "blowup_int_ub": hi(blow_iv),
            "ift_self_map_ratio_ub": hi(recomp_self_ratio),
            "ift_contraction_ub": hi(recomp_contr),
            "init_energy_sqrt_over_delta_boot_ub": hi(recomp_init_ratio),
            "n_unstable_modes": recomp_n_unstable,
            "n_modulation_params": recomp_n_mod,
            "codimension": recomp_codim,
            "zero_magic_constants": True,
        },
        "elapsed_sec": time.time() - t0,
    }


def main():
    parser = argparse.ArgumentParser(description="50-dps iv Cross-Check Verifier for HQSW Part-IIIb")
    parser.add_argument(
        "--check-c4-only",
        action="store_true",
        help="Spot-check 5-panel C^4/D_{3,w} + analytic IBP/Hardy bounds without requiring Part-II cert",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only deterministic verification (validates cert + archived report without overwriting JSON)",
    )
    args = parser.parse_args()

    mp.dps = 55
    iv.dps = 50
    bw = iv.mpf(124) / iv.mpf(100)

    if args.check_c4_only:
        p1 = json.loads((CERT_DIR / "a025_multipanel_cap.json").read_text())
        s1 = json.loads((SCRIPTS_DIR / "step1_multipanel_newton50.json").read_text())
        spot = verify_c4_spot_checks(p1, s1, bw)
        c4_res = run_part3_closure(p1, s1, None, check_c4_only=True)
        assert c4_res["level3_dissipativity"]["gamma_3_lb"] > 0.34
        assert c4_res["analytic_nonlinear_constants"]["gamma_3_eff_lb"] > 0.15
        assert c4_res["zero_magic_constants"] is True
        print(f"[Skeptic Part-IIIb --check-c4-only] PASS (center_D3_spot={spot['center_D3_max_spot_ub']:.6f}, gamma_3_lb={c4_res['level3_dissipativity']['gamma_3_lb']:.6f})")
        return

    cert_path = CERT_DIR / "part3_nonlinear_blowup_cert.json"
    assert cert_path.exists(), f"Missing {cert_path}; run certify_part3_nonlinear_blowup.py first (or pass --check-c4-only)"
    report = verify_full_certificate(cert_path)
    out_path = CERT_DIR / "skeptic_part3_nonlinear_blowup.json"
    if args.check:
        assert out_path.exists(), f"Missing {out_path}"
        archived = json.loads(out_path.read_text())
        assert archived["conditional_on"] == report["conditional_on"]
        assert archived["verdict"] == "SKEPTIC_PART3_NONLINEAR_BLOWUP_CONDITIONAL_PASS"
        assert archived["input_hashes_verified"] == report["input_hashes_verified"]
        assert archived["reverified_inequalities"]["zero_magic_constants"] is True
        arch_rv = archived["reverified_inequalities"]
        rep_rv = report["reverified_inequalities"]
        assert _require_strict_int(arch_rv["n_unstable_modes"], "archived.n_unstable_modes") == rep_rv["n_unstable_modes"]
        assert _require_strict_int(arch_rv["n_modulation_params"], "archived.n_modulation_params") == rep_rv["n_modulation_params"]
        assert _require_strict_int(arch_rv["codimension"], "archived.codimension") == rep_rv["codimension"] == 0
        print(f"[Skeptic Part-IIIb --check] PASS in {report['elapsed_sec']:.2f}s [read-only check]")
    else:
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[Skeptic Part-IIIb FULL] PASS -> {out_path} in {report['elapsed_sec']:.2f}s")
    rv = report["reverified_inequalities"]
    print(
        f"  gamma_3_lb={rv['gamma_3_lb']:.6f} > 0.34, margin_nl_lb={rv['margin_nl_lb']:.3e} > 0, "
        f"mod_inv={rv['mod_invert_ratio_ub']:.3e} < 0.5, blowup_int={rv['blowup_int_ub']:.3e} < 0.25"
    )
    print(
        f"  ift_self_map={rv['ift_self_map_ratio_ub']:.3e} < 1, contr={rv['ift_contraction_ub']:.3e} < 0.5, "
        f"init_E_ratio={rv['init_energy_sqrt_over_delta_boot_ub']:.3e} < 1"
    )


if __name__ == "__main__":
    main()
