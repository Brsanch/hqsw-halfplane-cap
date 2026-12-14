#!/usr/bin/env python3
"""
HQSW v3 Part-IIIb — Nonlinear Dynamic-Rescaling Blowup Closure & Quantitative 2D IFT
at alpha = 1/4, beta_w = 1.24 (5-panel 50-digit mpmath.iv certification).

All conclusions using LR constants and the absolute unstable count
are conditional on the LR premises carried in the certificate.

Consumes:
  - certs/a025_multipanel_cap.json          (5-panel Part-I ball: centre z_bar_exact, radius radii_check.r_lo)
  - scripts/step1_multipanel_newton50.json  (panel layout and SHA-256 provenance only; the centre is z_bar_exact)
  - certs/part2_lyapunov_riesz_cert.json    (Part-IIIa Lyapunov C_P, K_nl, Riesz sum;
                                             optional under --check-c4-only)

Features:
  - Pure 50-digit mpmath.iv (no Python -O, zero magic constants, zero float64 grids).
  - Exact 5-panel C^4 ball cascade & Level-3 dissipativity gamma_3_lb > 0.34 via
    part3_c4_ball_5panel_iv.certify_profile_c4_and_d3_5panel_iv.
  - Subcritical x-dependent smooth-cutoff IBP absorption r_cut(x) = r_0*(1+x^2)^{1/2}
    with complete 4-region Hilbert-Schmidt Set B enclosure and zero point-evaluation
    boundary terms (shared helper between linear K_33 and nonlinear U_3 terms).
  - Weighted-L^2 semigroup coercivity lower bound c_P_lb, combined Lyapunov energy
    V_tot = E_P + kappa ||h_3||_2^2 closure, and quantitative 2D IFT on odd H^4_w
    initial data proving finite-time blowup (codimension = 0).

Outputs (full mode):
  - certs/part3_nonlinear_blowup_cert.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

if not __debug__:
    raise RuntimeError("certify_part3_nonlinear_blowup.py must run without Python -O")

from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CERT_DIR = REPO_ROOT / "certs"
sys.path.insert(0, str(SCRIPTS_DIR))

from hqsw_interval import decode, encode, hi, lo
from part3_c4_ball_5panel_iv import (
    K_mellin_iv,
    _gamma_iv_exact,
    _iv_lb_min,
    _iv_ub_max,
    certify_profile_c4_and_d3_5panel_iv,
    sha256_file,
)


def _decode_iv_ub(entry) -> iv.mpf:
    """Decode an upper-bound scalar or structured interval dict losslessly into iv.mpf."""
    if isinstance(entry, dict):
        if "exact_iv" in entry:
            return iv.mpf(hi(decode(entry["exact_iv"])))
        if "hi" in entry:
            return iv.mpf(repr(entry["hi"])) if isinstance(entry["hi"], float) else iv.mpf(str(entry["hi"]))
        if "value" in entry:
            return iv.mpf(str(entry["value"]))
    if isinstance(entry, float):
        return iv.mpf(entry)
    return iv.mpf(str(entry))


def _decode_iv_exact(entry) -> iv.mpf:
    """Decode a parameter/value cleanly into iv.mpf (exact binary64 if float)."""
    if isinstance(entry, dict):
        if "exact_iv" in entry:
            return decode(entry["exact_iv"])
        if "lo" in entry and "hi" in entry:
            lo_s = iv.mpf(entry["lo"]) if isinstance(entry["lo"], float) else iv.mpf(str(entry["lo"]))
            hi_s = iv.mpf(entry["hi"]) if isinstance(entry["hi"], float) else iv.mpf(str(entry["hi"]))
            return iv.mpf([lo(lo_s), hi(hi_s)])
    if isinstance(entry, float):
        return iv.mpf(entry)
    return iv.mpf(str(entry))


def _pack_iv(x_iv: iv.mpf) -> dict:
    """Pack an iv.mpf with lo, hi, and lossless exact_iv representation."""
    return {
        "lo": lo(x_iv),
        "hi": hi(x_iv),
        "exact_iv": list(encode(x_iv)),
    }


def _require_strict_int(val, label: str) -> int:
    """Require an exact Python int (rejecting bool, float, and str coercion)."""
    if type(val) is not int:
        raise TypeError(f"{label} must be an exact int, got {type(val).__name__}: {val!r}")
    return val


def _require_iv_pair(pair, label: str) -> tuple[float, float]:
    """Require a 2-element ordered interval [lo, hi] of finite real numbers (no bools)."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"{label} must be a 2-element [lo, hi] list, got {pair!r}")
    a, b = pair
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        raise TypeError(f"{label} endpoints must be real numbers, got {pair!r}")
    fa, fb = float(a), float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)) or fa > fb:
        raise ValueError(f"{label} must be finite and ordered lo <= hi, got {pair!r}")
    return fa, fb


def _extract_part2_fields(p2: dict) -> dict:
    """Extract and validate agreed Part-IIIa schema fields from part2_lyapunov_riesz_cert.json."""
    req = ("C_P_ub", "K_nl_op_ub", "psi_sum_riesz_ub", "rho_ball_max", "beta_lyap", "beta_w")
    missing = [k for k in req if k not in p2]
    if missing:
        raise KeyError(f"part2_lyapunov_riesz_cert.json missing required schema keys: {missing}")

    C_P_ub = _decode_iv_ub(p2["C_P_ub"])
    K_nl_op_ub = _decode_iv_ub(p2["K_nl_op_ub"])
    psi_sum_ub = _decode_iv_ub(p2["psi_sum_riesz_ub"])
    rho_ball_max = _decode_iv_ub(p2["rho_ball_max"])
    beta_lyap = _decode_iv_exact(p2["beta_lyap"])
    beta_w = _decode_iv_exact(p2["beta_w"])

    assert lo(C_P_ub) > 0.0 and hi(rho_ball_max) < 1.0, (
        f"Invalid Part-II constants: C_P_ub={C_P_ub}, rho_ball_max={rho_ball_max}"
    )
    assert lo(K_nl_op_ub) >= 0.0 and lo(psi_sum_ub) > 0.0
    assert abs(lo(beta_w) - 1.24) < 1e-12 and abs(hi(beta_w) - 1.24) < 1e-12, f"Unexpected beta_w: {beta_w}"
    assert lo(beta_lyap) > 0.0, f"beta_lyap <= 0: {beta_lyap}"

    plw = p2.get("plancherel_lyapunov_and_winding")
    rc = p2.get("riesz_circles")
    if not isinstance(plw, dict) or not isinstance(rc, dict):
        raise KeyError("part2_lyapunov_riesz_cert.json missing winding / riesz_circles blocks")
    if (p2["status"]!="PART2-LYAPUNOV-RIESZ-CONDITIONAL-PASS"
            or set(p2["conditional_on"])!={"lr_deflated_count_zero","lr_low_side_inflow","lr_auxiliary_bounds","lr_profile_transfer"}
            or not all(p2["conditional_on"].values())):
        raise ValueError("missing Lyapunov/Riesz premises")
    g_count = _require_strict_int(plw["global_halfplane_winding_count"], "global_halfplane_winding_count")
    g_lo, g_hi = _require_iv_pair(plw["global_halfplane_winding_iv"], "global_halfplane_winding_iv")
    assert g_count - 0.5 < g_lo <= g_hi < g_count + 0.5, (
        f"Global half-plane winding interval [{g_lo}, {g_hi}] inconsistent with count {g_count}"
    )
    g1 = rc["gamma1_circle"]
    g0 = rc["gamma0_circle"]
    w1_count = _require_strict_int(g1["certified_winding"], "gamma1_circle.certified_winding")
    w0_count = _require_strict_int(g0["certified_winding"], "gamma0_circle.certified_winding")
    w1_lo, w1_hi = _require_iv_pair(g1["winding_iv"], "gamma1_circle.winding_iv")
    w0_lo, w0_hi = _require_iv_pair(g0["winding_iv"], "gamma0_circle.winding_iv")
    assert w1_count - 0.5 < w1_lo <= w1_hi < w1_count + 0.5
    assert w0_count - 0.5 < w0_lo <= w0_hi < w0_count + 0.5
    assert g_count == w1_count + w0_count, (
        f"Unstable mode count mismatch: global={g_count} != gamma1({w1_count}) + gamma0({w0_count})"
    )

    return {
        "C_P_ub": C_P_ub,
        "K_nl_op_ub": K_nl_op_ub,
        "psi_sum_riesz_ub": psi_sum_ub,
        "rho_ball_max": rho_ball_max,
        "beta_lyap": beta_lyap,
        "beta_w": beta_w,
        "conditional_on": p2["conditional_on"],
        "n_unstable_modes": g_count,
        "gamma1_winding": w1_count,
        "gamma0_winding": w0_count,
    }


def compute_u3_ibp_bounds_iv(r0_val: iv.mpf, p_val: iv.mpf, bw: iv.mpf) -> dict:
    """
    Exact x-dependent smooth-cutoff IBP decomposition for w_3^{1/2}(x) (1+x^2)^{-p/2} d_x U_2[g](x).

    Uses a piecewise-linear radial cutoff chi(x, xi) = psi(|x - xi| / r_cut(x)) with
    r_cut(x) = r_0 * (1 + x^2)^{1/2} and transition on [r_cut(x)/2, r_cut(x)] (zero
    point-evaluation boundary terms; xi=0 boundary term vanishes by odd parity g(0)=0).
    Requires r_0 * sqrt(2) < 1/2 (so r_cut(x) < R_far(x) = 0.5 * max(1, x) globally)
    and 1/2 < p_val <= 1, bw in (1, 1.5).

    Returns exact upper bounds on:
      - near_schur: L^2(h_3) -> L^2 Schur bound for |x-xi| <= r_cut(x) after IBP onto g'
      - c_bdry:     L^2(h_2) -> L^2 Schur bound for (d_xi chi) * K_+
      - c_setA:     L^2(h_2) -> L^2 Schur bound for Set A: r_cut/2 <= |x-xi| <= 0.5*max(1, x)
      - b_sq:       complete 4-region Set B (|x-xi| >= 0.5*max(1, x)) Hilbert-Schmidt L^2 norm^2
      - far_h2:     total L^2(h_2) -> L^2 operator norm bound c_bdry + c_setA + sqrt(b_sq)
    """
    assert lo(p_val) > 0.5 and hi(p_val) <= 1.0 + 1e-12
    assert lo(bw) > 1.0 and hi(bw) < 1.5
    assert hi(r0_val * iv.sqrt(iv.mpf(2))) < 0.5, f"r_0={r0_val} overlaps Set B"

    s2 = iv.sqrt(iv.mpf(2))
    one_m_r0 = iv.mpf(1) - r0_val
    one_p_r0 = iv.mpf(1) + r0_val

    # 1. Local near-band Schur on |x-xi| <= r_cut(x): h_3 -> w_3(x)^{1/2} (1+x^2)^{-p/2} K_+(x,xi) w_3(xi)^{-1/2}
    row_near = iv.mpf(8) * iv.sqrt(r0_val) * (one_m_r0 ** (-(bw + iv.mpf(1))))
    col_near = iv.mpf(8) * iv.sqrt(r0_val) * (one_m_r0 ** (-(bw + p_val + iv.mpf("1.5"))))
    near_schur = iv.sqrt(row_near * col_near)

    # 2. Smooth-cutoff transition strip [r_cut(x)/2, r_cut(x)]: |d_xi chi| <= 2 / r_cut(x)
    row_bdry = iv.mpf(4) * s2 / iv.sqrt(r0_val) * (one_m_r0 ** (-bw))
    col_bdry = (
        iv.mpf(8)
        * s2
        / iv.sqrt(r0_val)
        * (one_p_r0 ** iv.mpf("1.5"))
        * (one_m_r0 ** (-(bw + iv.mpf(2) - p_val)))
    )
    c_bdry = iv.sqrt(row_bdry * col_bdry)

    # 3. Set A intermediate band r_cut(x)/2 <= |x-xi| <= 0.5 * max(1, x)
    row_A = (iv.mpf(2) ** bw) * iv.mpf(4) * s2 / iv.sqrt(r0_val)
    col_A = (iv.mpf(2) ** (bw + iv.mpf(1) - p_val)) * iv.mpf(8) / iv.sqrt(r0_val)
    c_setA = iv.sqrt(row_A * col_A)

    # 4. Complete 4-region Set B Hilbert-Schmidt bound (|x - xi| >= 0.5 * max(1, x))
    # B1_near: x in [0.5, 1], xi in [0, x - 0.5]: |d_x K_-| <= sqrt(2), area = 1/8, weight <= 2^{bw+1-p}
    B1_near = iv.mpf(2) ** (bw - iv.mpf(1) - p_val)
    # B1_far:  x >= 1, xi in [0, x/2]: |d_x K_-|^2 <= 72 xi^2 x^{-5}, int_0^{x/2} xi^{2-2*bw} dxi = (x/2)^{3-2*bw}/(3-2*bw)
    B1_far = iv.mpf(9) * (iv.mpf(2) ** (iv.mpf(3) * bw + iv.mpf(1) - p_val)) / ((iv.mpf(3) - iv.mpf(2) * bw) * (iv.mpf(2) * p_val - iv.mpf(1)))
    # B2_near: x in [0, 1], xi >= x + 0.5, split at xi = 1.5
    B2_near = (
        (iv.mpf(2) ** (bw + iv.mpf(3) - p_val)) * ((iv.mpf(5) / iv.mpf(4)) ** (-bw))
        + (iv.mpf(2) ** (bw + iv.mpf(1) - p_val)) * iv.mpf(27) * ((iv.mpf(3) / iv.mpf(2)) ** (-(iv.mpf(2) + iv.mpf(2) * bw))) / (iv.mpf(2) + iv.mpf(2) * bw)
    )
    # B2_far:  x >= 1, xi >= 1.5 * x
    B2_far = (
        (((iv.mpf(3) * iv.sqrt(iv.mpf(3)) + iv.mpf(1)) ** 2) / iv.mpf(4))
        * (iv.mpf(2) ** (bw + iv.mpf(1) - p_val))
        * ((iv.mpf(3) / iv.mpf(2)) ** (-(iv.mpf(2) + iv.mpf(2) * bw)))
        / ((iv.mpf(2) + iv.mpf(2) * bw) * (iv.mpf(2) * p_val - iv.mpf(1)))
    )
    b_sq = B1_near + B1_far + B2_near + B2_far
    c_setB = iv.sqrt(b_sq)

    return {
        "r0": r0_val,
        "p_val": p_val,
        "near_schur": iv.mpf(hi(near_schur)),
        "c_bdry": iv.mpf(hi(c_bdry)),
        "c_setA": iv.mpf(hi(c_setA)),
        "B1_near": iv.mpf(hi(B1_near)),
        "B1_far": iv.mpf(hi(B1_far)),
        "B2_near": iv.mpf(hi(B2_near)),
        "B2_far": iv.mpf(hi(B2_far)),
        "c_setB": iv.mpf(hi(c_setB)),
        "far_h2": iv.mpf(hi(c_bdry + c_setA + c_setB)),
    }


def compute_analytic_nonlinear_constants_iv(c4: dict, bw: iv.mpf) -> dict:
    """
    Compute ALL 50-dps iv Hardy, 1D weighted Sobolev, Mellin-Schur, subcritical IBP,
    and quadratic/cubic nonlinear operator constants from the 5-panel C^4 ball certificate.
    """
    C_hp_eff = c4["C_hp_eff_ball"]
    p_eff = c4["p_eff"]
    s2 = iv.sqrt(iv.mpf(2))

    # 1. Exact weighted Hardy (Picone weight, valid for 0.5 < bw <= 1.5) & eta' decay
    C_H1 = iv.mpf(2) / (iv.mpf(2) * bw - iv.mpf(1))
    I_bw = iv.sqrt(iv.pi) * _gamma_iv_exact(bw - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(bw))
    C_etap_inf = iv.sqrt(I_bw)
    C_etap_decay = iv.sqrt(iv.mpf(1) / (iv.mpf(2) * bw - iv.mpf(1)))
    C_etap_w = (iv.mpf(2) ** ((bw - iv.mpf("0.5")) / iv.mpf(2))) * _iv_ub_max(C_etap_inf, C_etap_decay)

    # 2. Exact 1D weighted Sobolev on F(x) = (1+x^2)^{(bw+0.5)/2} eta''(x)
    s_g = bw + iv.mpf("0.5")
    C_sob_2 = s2 * (iv.mpf("0.5") + iv.mpf("0.5") * s_g)
    C_sob_3 = s2 * iv.mpf("0.5")
    C_sob = _iv_ub_max(C_sob_2, C_sob_3)

    # 3. Pointwise bounds on U_1[eta'], U_0[eta]/x, (1+x^2)^{1/2} U_2[eta''], and L^2(w_2/r^2) norm of eta'
    I_riesz_etap = iv.gamma(iv.mpf("0.25")) * _gamma_iv_exact(bw / iv.mpf(2) - iv.mpf("0.5")) / _gamma_iv_exact(bw / iv.mpf(2) - iv.mpf("0.25"))
    C_U1_inf = C_hp_eff * C_etap_w * iv.mpf(2) * I_riesz_etap
    C_U0_over_x_inf = C_U1_inf

    I_riesz_g2 = iv.gamma(iv.mpf("0.25")) * _gamma_iv_exact(s_g / iv.mpf(2) - iv.mpf("0.25")) / _gamma_iv_exact(s_g / iv.mpf(2))
    c_far_1 = iv.mpf(2) * s2 * ((iv.mpf("1.25")) ** (iv.mpf(1) - s_g / iv.mpf(2))) / (iv.mpf(2) - s_g)
    c_far_2 = s2 * (iv.mpf(2) ** s_g) * (iv.mpf(4) + s2 * (iv.mpf(2) ** (iv.mpf("0.5") - s_g)) / (s_g - iv.mpf("0.5")))
    C_w1_U2_inf = C_hp_eff * C_sob * _iv_ub_max(s2 * I_riesz_g2, c_far_1 + c_far_2)

    C_etap_w2m1 = C_etap_inf * iv.sqrt(iv.mpf(2) ** (bw - iv.mpf(1))) + (iv.mpf(2) ** ((bw - iv.mpf(1)) / iv.mpf(2))) * C_H1

    # 4. Linearized Level-3 IBP with r_0 = 3e-5 and p_eff = 3/4
    r0_cut = iv.mpf(3) / iv.mpf(100000)
    ibp_lin = compute_u3_ibp_bounds_iv(r0_cut, p_eff, bw)
    eps_3_cert = iv.mpf(hi(C_hp_eff * c4["sup_th1_p_ub"] * ibp_lin["near_schur"]))
    gamma_3_eff_lb = c4["gamma_3_lb"] - eps_3_cert
    assert lo(gamma_3_eff_lb) > 0.15, f"gamma_3_eff_lb <= 0.15: {gamma_3_eff_lb}"
    C_K33_far_h2 = iv.mpf(hi(C_hp_eff * c4["sup_th1_p_ub"] * ibp_lin["far_h2"]))

    # 5. Weighted-Mellin L^2 bound for U_2[eta''] against (1+x^2)^{-(1+p_eff)/2}
    M_U2_hs = iv.sqrt(iv.mpf(8) / ((iv.mpf(2) + iv.mpf(2) * bw) * (iv.mpf(2) ** (iv.mpf(2) + iv.mpf(2) * bw))))
    M_U2_mellin = K_mellin_iv(bw + iv.mpf("1.5"))
    C_U2_L2_p = C_hp_eff * (iv.mpf(2) ** ((bw - iv.mpf("0.75")) / iv.mpf(2))) * (iv.mpf(4) + M_U2_hs + M_U2_mellin)

    a_m = iv.mpf(1) + p_eff - bw
    assert lo(a_m) > 0.5
    norm_L2_bw_mp = iv.sqrt(iv.sqrt(iv.pi) * _gamma_iv_exact(a_m - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(a_m)))

    # 6. Full h_2 -> h_3 Level-3 cross coupling C_{32,lin}
    C_32_lin = iv.mpf(hi(
        iv.mpf(3) * c4["sup_w1_v2_ub"]
        + c4["sup_w2_v3_ub"] * C_etap_w2m1
        + iv.mpf(3) * c4["sup_th2_p_ub"] * C_U2_L2_p
        + iv.mpf(3) * c4["sup_th3_p_ub"] * norm_L2_bw_mp * C_U1_inf
        + c4["sup_th4_p_ub"] * norm_L2_bw_mp * C_U0_over_x_inf
        + C_K33_far_h2
    ))

    # 7. Quadratic nonlinear N_2 bound and cubic U_3[eta]*eta' IBP bound
    C_N2_22 = iv.mpf(2) * C_U1_inf + C_w1_U2_inf * C_etap_w2m1
    C_N2_23 = C_U0_over_x_inf + C_w1_U2_inf * C_etap_w2m1
    C_N2_max = _iv_ub_max(C_N2_22, C_N2_23)

    r0_nl = iv.mpf(1) / iv.mpf(4)
    p_nl = bw - iv.mpf("0.5")
    ibp_nl = compute_u3_ibp_bounds_iv(r0_nl, p_nl, bw)
    C_U3_nl_near = iv.mpf(hi(C_hp_eff * C_etap_w * ibp_nl["near_schur"]))
    C_U3_nl_far = iv.mpf(hi(C_hp_eff * C_etap_w * ibp_nl["far_h2"]))

    return {
        "C_H1": C_H1,
        "C_etap_inf": C_etap_inf,
        "C_etap_decay": C_etap_decay,
        "C_etap_w": C_etap_w,
        "C_sob": C_sob,
        "C_U1_inf": C_U1_inf,
        "C_U0_over_x_inf": C_U0_over_x_inf,
        "C_w1_U2_inf": C_w1_U2_inf,
        "C_etap_w2m1": C_etap_w2m1,
        "r0_cut": r0_cut,
        "ibp_lin": ibp_lin,
        "eps_3_cert": eps_3_cert,
        "gamma_3_eff_lb": gamma_3_eff_lb,
        "C_K33_far_h2": C_K33_far_h2,
        "C_U2_L2_p": C_U2_L2_p,
        "norm_L2_bw_mp": norm_L2_bw_mp,
        "C_32_lin": C_32_lin,
        "C_N2_max": C_N2_max,
        "r0_nl": r0_nl,
        "p_nl": p_nl,
        "ibp_nl": ibp_nl,
        "C_U3_nl_near": C_U3_nl_near,
        "C_U3_nl_far": C_U3_nl_far,
    }


def run_part3_closure(p1: dict, s1: dict, p2_path: Path | None, check_c4_only: bool = False) -> dict:
    """Execute Part-IIIb 50-dps iv pipeline (either --check-c4-only or full blowup closure)."""
    t0 = time.time()
    mp.dps = 55
    iv.dps = 50
    bw = iv.mpf(124) / iv.mpf(100)

    if isinstance(p1.get("source_hashes"), dict) and "step1_multipanel_newton50.json" in p1["source_hashes"]:
        assert p1["source_hashes"]["step1_multipanel_newton50.json"] == sha256_file(SCRIPTS_DIR / "step1_multipanel_newton50.json"), (
            "step1_multipanel_newton50.json SHA-256 mismatch vs a025_multipanel_cap.json!"
        )

    c4 = certify_profile_c4_and_d3_5panel_iv(p1, s1, bw)
    nl = compute_analytic_nonlinear_constants_iv(c4, bw)

    base_out = {
        "alpha": "1/4",
        "beta_w": 1.24,
        "iv_dps": 50,
        "zero_magic_constants": True,
        "level3_dissipativity": {
            "D3_ball_ub": hi(c4["D3_ball_ub"]),
            "gamma_3_lb": lo(c4["gamma_3_lb"]),
            "d_D3w_ub": hi(c4["d_D3w_ub"]),
            "neg_D2_max_ub": hi(c4["neg_D2_max_ub"]),
            "sup_f_ub": hi(c4["sup_f_ub"]),
            "sup_v1_ub": hi(c4["sup_v1_ub"]),
            "sup_w1_v2_ub": hi(c4["sup_w1_v2_ub"]),
            "sup_w2_v3_ub": hi(c4["sup_w2_v3_ub"]),
            "sup_th1_p_ub": hi(c4["sup_th1_p_ub"]),
            "sup_th2_p_ub": hi(c4["sup_th2_p_ub"]),
            "sup_th3_p_ub": hi(c4["sup_th3_p_ub"]),
            "sup_th4_p_ub": hi(c4["sup_th4_p_ub"]),
            "exact_iv": {
                "gamma_3_lb": list(encode(c4["gamma_3_lb"])),
                "D3_ball_ub": list(encode(c4["D3_ball_ub"])),
                "neg_D2_max_ub": list(encode(c4["neg_D2_max_ub"])),
            },
        },
        "center_defects": {k: hi(v) for k, v in c4["center_defects"].items()},
        "ball_errors": {k: hi(v) for k, v in c4["ball_errors"].items()},
        "analytic_nonlinear_constants": {
            "r0_cut": hi(nl["r0_cut"]),
            "eps_3_cert_ub": hi(nl["eps_3_cert"]),
            "gamma_3_eff_lb": lo(nl["gamma_3_eff_lb"]),
            "C_loc_ibp_ub": hi(nl["ibp_lin"]["c_bdry"] + nl["ibp_lin"]["c_setA"]),
            "C_setB_ibp_ub": hi(nl["ibp_lin"]["c_setB"]),
            "C_K33_far_h2_ub": hi(nl["C_K33_far_h2"]),
            "C_U2_L2_p_ub": hi(nl["C_U2_L2_p"]),
            "norm_L2_bw_mp_ub": hi(nl["norm_L2_bw_mp"]),
            "C_32_lin_ub": hi(nl["C_32_lin"]),
            "C_N2_max_ub": hi(nl["C_N2_max"]),
            "r0_nl": hi(nl["r0_nl"]),
            "p_nl": hi(nl["p_nl"]),
            "C_U3_nl_near_ub": hi(nl["C_U3_nl_near"]),
            "C_U3_nl_far_ub": hi(nl["C_U3_nl_far"]),
        },
    }

    if check_c4_only:
        base_out["mode"] = "check-c4-only"
        base_out["status"] = "PART3-5PANEL-C4-LEVEL3-PASS"
        base_out["norm_eta1_pp_iv"] = _pack_iv(c4["n_eta1_pp"])
        base_out["norm_eta0_pp_iv"] = _pack_iv(c4["n_eta0_pp"])
        base_out["elapsed_sec"] = time.time() - t0
        return base_out

    assert p2_path is not None and p2_path.exists(), f"Missing Part-II cert: {p2_path}"
    p2_raw = json.loads(p2_path.read_text())
    p2_data = _extract_part2_fields(p2_raw)

    # 1. Exact 2x2 modulation Jacobian inverse ||M_mod^{-1}||_2 / (1 - rho_ball_max)
    tct_ball = c4["tct_ball"]
    tcl_ball = c4["tcl_ball"]
    det_T = tct_ball - iv.mpf("0.5") * tcl_ball
    # Part I sets tct = (tcl-2)/2, so det_T = -1 exactly for the true values; test containment, not a fixed width.
    assert lo(det_T) <= -1 <= hi(det_T), f"Unexpected det_T={det_T}"

    n1 = c4["n_eta1_pp"]
    n0 = c4["n_eta0_pp"]
    m_inv_00 = tct_ball / n1
    m_inv_01 = -iv.mpf("0.5") / n0
    m_inv_10 = tcl_ball / n1
    m_inv_11 = -iv.mpf(1) / n0
    M_mod_inv_base_ub = iv.sqrt(m_inv_00**2 + m_inv_01**2 + m_inv_10**2 + m_inv_11**2)

    rho_ball_max = p2_data["rho_ball_max"]
    psi_sum_ub = p2_data["psi_sum_riesz_ub"]
    M_mod_inv_norm_ub = M_mod_inv_base_ub / (iv.mpf(1) - rho_ball_max)

    # 2. Weighted-L^2 semigroup coercivity c_P^* on E_s^*
    K_op_ub = p2_data["K_nl_op_ub"]
    C_P_ub = p2_data["C_P_ub"]
    beta_lyap = p2_data["beta_lyap"]
    M_diss_ub = c4["neg_D2_max_ub"] + K_op_ub
    c_P_lb = iv.mpf(1) / (iv.mpf(2) * (M_diss_ub + beta_lyap))

    # 3. Modulation + cubic Level-3 nonlinear constants
    C_N2_max = nl["C_N2_max"]
    C_dM_mod = iv.sqrt(iv.mpf(2)) * psi_sum_ub * iv.mpf(2)
    C_mod = iv.mpf(2) * iv.sqrt(iv.mpf(2)) * M_mod_inv_norm_ub * psi_sum_ub * C_N2_max
    P_s_norm_ub = iv.mpf(1) + psi_sum_ub
    C_R2_quad = P_s_norm_ub * (C_N2_max + iv.mpf(2) * C_mod)

    C_mod_vec_3 = _iv_ub_max(c4["n_th3_w3_ub"], c4["n_xth1_ppp_w3_ub"])
    C_N3_cub = (
        (iv.mpf("3.5") + bw + iv.mpf(1)) * nl["C_U1_inf"]
        + iv.mpf(3) * nl["C_w1_U2_inf"]
        + (nl["C_U3_nl_near"] + nl["C_U3_nl_far"])
        + C_mod * C_mod_vec_3
        + (iv.mpf("5.5") + bw) * C_mod
    )

    # 4. Combined Plancherel-Lyapunov + Level-3 bootstrap closure
    beta_lin = iv.mpf(3) / iv.mpf(4) * beta_lyap  # 0.0225 when beta_lyap = 0.03
    beta_nl = iv.mpf("0.5") * beta_lyap            # 0.0150
    beta_margin = beta_lin - beta_nl               # 0.0075
    assert lo(nl["gamma_3_eff_lb"] - beta_lin) > 0.1

    # Kappa selected from exact square completion of -||h_2||^2 + 2 kappa C_32 ||h_2|| ||h_3|| - 2 kappa (gamma_3_eff - beta_lin) ||h_3||^2 <= 0
    kappa = iv.mpf("0.5") * (nl["gamma_3_eff_lb"] - beta_lin) / (nl["C_32_lin"] ** 2)
    assert lo(iv.mpf(2) * (nl["gamma_3_eff_lb"] - beta_lin) - kappa * (nl["C_32_lin"] ** 2)) > 0.0

    S_norm = iv.mpf(1) / iv.sqrt(c_P_lb) + iv.mpf(1) / iv.sqrt(kappa)
    C_cub_2 = iv.mpf(2) * C_P_ub * (iv.mpf(1) / iv.sqrt(c_P_lb)) * C_R2_quad * (S_norm ** 2)
    C_cub_3 = iv.mpf(2) * kappa * C_N3_cub * (S_norm ** 3)
    C_cub_tot = C_cub_2 + C_cub_3

    d1 = (iv.mpf(2) * beta_margin) / C_cub_tot
    d2 = iv.mpf("0.5") / (M_mod_inv_norm_ub * C_dM_mod * S_norm)
    d3 = iv.mpf("0.5") / S_norm
    d4 = iv.sqrt(iv.mpf("0.25") * iv.mpf(2) * beta_nl / (C_mod * (S_norm ** 2)))
    delta_boot = iv.mpf("0.5") * _iv_lb_min(d1, d2, d3, d4)

    margin_nl = iv.mpf(2) * beta_margin - C_cub_tot * delta_boot
    mod_invert_ratio = M_mod_inv_norm_ub * C_dM_mod * S_norm * delta_boot
    blowup_int = C_mod * (S_norm ** 2) * (delta_boot ** 2) / (iv.mpf(2) * beta_nl)
    assert lo(margin_nl) > 0.0, f"margin_nl <= 0: {margin_nl}"
    assert hi(mod_invert_ratio) < 0.5, f"mod_invert_ratio >= 0.5: {mod_invert_ratio}"
    assert hi(blowup_int) < 0.25, f"blowup_int >= 0.25: {blowup_int}"

    # 5. Quantitative 2D Implicit Function Theorem on odd H^4_weighted initial data
    C_J0 = iv.mpf(4) * psi_sum_ub
    L_IFT = iv.mpf(8) * psi_sum_ub * (
        c4["n_th2_w2_ub"] + c4["n_xth1_pp_w2_ub"] + c4["n_th3_w3_ub"] + c4["n_xth1_ppp_w3_ub"] + c4["n_th4_w4_ub"] + iv.mpf(1)
    )
    C_shift = iv.mpf(4) * (c4["n_th2_w2_ub"] + c4["n_xth1_pp_w2_ub"] + c4["n_th3_w3_ub"] + c4["n_xth1_ppp_w3_ub"] + iv.mpf(1))

    r_a = _iv_lb_min(
        iv.mpf("0.4") * delta_boot / (iv.sqrt(C_P_ub + kappa) * C_shift),
        iv.mpf("0.25") / (M_mod_inv_norm_ub * L_IFT),
        iv.mpf(1) / iv.mpf(10000),
    )
    # Scaling weight distortion bound e^{(bw + 4.5)*sqrt(2)*r_a} <= 1.01 verified explicitly:
    assert hi(iv.exp((bw + iv.mpf("4.5")) * iv.sqrt(iv.mpf(2)) * r_a)) < 1.01

    delta_init_H4 = _iv_lb_min(
        iv.mpf("0.4") * r_a / (M_mod_inv_norm_ub * psi_sum_ub),
        iv.mpf("0.2") * delta_boot / iv.sqrt(C_P_ub + kappa),
        iv.mpf("0.1") / (M_mod_inv_norm_ub * C_J0),
        iv.mpf(1) / iv.mpf(5),
    )
    assert hi(iv.mpf(5) * delta_init_H4) <= 1.0

    ift_self_map = M_mod_inv_norm_ub * (psi_sum_ub * delta_init_H4 + C_J0 * delta_init_H4 * r_a + iv.mpf("0.5") * L_IFT * (r_a ** 2))
    ift_contraction = M_mod_inv_norm_ub * (C_J0 * delta_init_H4 + L_IFT * r_a)
    # Hilbert H^4_w norm ||eta_0||_{H^4_w}^2 = ||w_2^{1/2} eta_0''||_2^2 + ||w_3^{1/2} eta_0'''||_2^2 + ||w_4^{1/2} eta_0^(4)||_2^2,
    # so after scaling distortion e^{(bw+4.5)sqrt(2)r_a} < 1.01, ||w_2^{1/2} S_{a,b} eta_0''||_2 + ||w_3^{1/2} S_{a,b} eta_0'''||_2 <= 1.01*sqrt(2)*delta < 2*delta.
    init_energy_sqrt_ub = iv.sqrt(C_P_ub + kappa) * (iv.mpf(2) * delta_init_H4 + C_shift * r_a)

    ift_self_map_ratio = ift_self_map / r_a
    init_energy_ratio = init_energy_sqrt_ub / delta_boot
    assert hi(ift_self_map_ratio) < 1.0, f"2D IFT self-map failed: {ift_self_map_ratio}"
    assert hi(ift_contraction) < 0.5, f"2D IFT contraction failed: {ift_contraction}"
    assert hi(init_energy_ratio) < 1.0, f"Initial energy ratio >= 1: {init_energy_ratio}"

    # Derive codimension from conditional half-plane unstable multiplicity minus the 2D invertible modulation rank
    n_unstable_modes = int(p2_data["n_unstable_modes"])
    assert p2_data["gamma1_winding"] == 1 and p2_data["gamma0_winding"] == 1
    n_modulation_params = 2  # (mu_theta, mu_ell) / (a, b), strictly invertible via det_T = -1 and M_mod_inv_norm_ub
    assert hi(M_mod_inv_norm_ub) < float("inf")
    codimension = n_unstable_modes - n_modulation_params
    assert codimension == 0, f"Non-zero codimension: n_unstable={n_unstable_modes}, n_mod={n_modulation_params}"

    base_out["status"] = "PART3-5PANEL-NONLINEAR-BLOWUP-CONDITIONAL-PASS"
    base_out["tier"] = "interval_cap_with_part2_auxiliaries"
    base_out["conditional_on"] = p2_data["conditional_on"]
    base_out["input_hashes"] = {
        "a025_multipanel_cap.json": sha256_file(CERT_DIR / "a025_multipanel_cap.json"),
        "step1_multipanel_newton50.json": sha256_file(SCRIPTS_DIR / "step1_multipanel_newton50.json"),
        "part2_lyapunov_riesz_cert.json": sha256_file(p2_path),
        "part3_c4_ball_5panel_iv.py": sha256_file(SCRIPTS_DIR / "part3_c4_ball_5panel_iv.py"),
        "certify_part3_nonlinear_blowup.py": sha256_file(Path(__file__)),
    }
    base_out["analytic_nonlinear_constants"]["C_mod_ub"] = hi(C_mod)
    base_out["analytic_nonlinear_constants"]["C_R2_quad_ub"] = hi(C_R2_quad)
    base_out["analytic_nonlinear_constants"]["C_N3_cub_ub"] = hi(C_N3_cub)
    base_out["analytic_nonlinear_constants"]["C_dM_mod_ub"] = hi(C_dM_mod)
    base_out["analytic_nonlinear_constants"]["P_s_norm_ub"] = hi(P_s_norm_ub)
    base_out["modulation_and_lyapunov"] = {
        "norm_eta1_pp_iv": _pack_iv(n1),
        "norm_eta0_pp_iv": _pack_iv(n0),
        "H4_weighted_norms": {
            "n_th2_w2_ub": hi(c4["n_th2_w2_ub"]),
            "n_xth1_pp_w2_ub": hi(c4["n_xth1_pp_w2_ub"]),
            "n_th3_w3_ub": hi(c4["n_th3_w3_ub"]),
            "n_xth1_ppp_w3_ub": hi(c4["n_xth1_ppp_w3_ub"]),
            "n_th4_w4_ub": hi(c4["n_th4_w4_ub"]),
        },
        "M_mod_inv_base_ub": hi(M_mod_inv_base_ub),
        "rho_ball_max": hi(rho_ball_max),
        "M_mod_inv_norm_ub": hi(M_mod_inv_norm_ub),
        "psi_sum_riesz_ub": hi(psi_sum_ub),
        "K_nl_op_ub": hi(K_op_ub),
        "c_P_lb": lo(c_P_lb),
        "C_P_ub": hi(C_P_ub),
        "beta_lyap": lo(beta_lyap),
        "exact_iv": {
            "M_mod_inv_norm_ub": list(encode(M_mod_inv_norm_ub)),
            "c_P_lb": list(encode(c_P_lb)),
        },
    }
    base_out["bootstrap_closure"] = {
        "kappa": lo(kappa),
        "beta_lin": lo(beta_lin),
        "beta_nl": lo(beta_nl),
        "beta_margin": lo(beta_margin),
        "S_norm_ub": hi(S_norm),
        "C_cub_tot_ub": hi(C_cub_tot),
        "delta_boot": lo(delta_boot),
        "margin_nl_lb": lo(margin_nl),
        "mod_invert_ratio_ub": hi(mod_invert_ratio),
        "blowup_int_ub": hi(blowup_int),
        "n_unstable_modes": n_unstable_modes,
        "n_modulation_params": n_modulation_params,
        "codimension": codimension,
        "finite_time_blowup_certified": True,
        "exact_iv": {
            "kappa": list(encode(kappa)),
            "delta_boot": list(encode(delta_boot)),
            "margin_nl_lb": list(encode(margin_nl)),
            "mod_invert_ratio_ub": list(encode(mod_invert_ratio)),
            "blowup_int_ub": list(encode(blowup_int)),
        },
    }
    base_out["quantitative_2d_ift"] = {
        "initial_data_space": "H^4_weighted (odd perturbations)",
        "C_J0_ub": hi(C_J0),
        "L_IFT_ub": hi(L_IFT),
        "C_shift_ub": hi(C_shift),
        "r_a": lo(r_a),
        "delta_init_H4": lo(delta_init_H4),
        "ift_self_map_ub": hi(ift_self_map),
        "ift_self_map_ratio_ub": hi(ift_self_map_ratio),
        "ift_contraction_ub": hi(ift_contraction),
        "init_energy_sqrt_ub": hi(init_energy_sqrt_ub),
        "init_energy_sqrt_over_delta_boot_ub": hi(init_energy_ratio),
        "exact_iv": {
            "r_a": list(encode(r_a)),
            "delta_init_H4": list(encode(delta_init_H4)),
            "ift_self_map_ratio_ub": list(encode(ift_self_map_ratio)),
            "ift_contraction_ub": list(encode(ift_contraction)),
            "init_energy_sqrt_over_delta_boot_ub": list(encode(init_energy_ratio)),
        },
    }
    base_out["elapsed_sec"] = time.time() - t0
    return base_out


def main():
    parser = argparse.ArgumentParser(description="HQSW v3 Part-IIIb Nonlinear Blowup & 2D IFT Certifier")
    parser.add_argument(
        "--check-c4-only",
        action="store_true",
        help="Verify 50-dps iv C^4 ball, Level-3 dissipativity, and analytic nonlinear constants without Part-II cert",
    )
    args = parser.parse_args()

    p1 = json.loads((CERT_DIR / "a025_multipanel_cap.json").read_text())
    s1 = json.loads((SCRIPTS_DIR / "step1_multipanel_newton50.json").read_text())
    p2_path = CERT_DIR / "part2_lyapunov_riesz_cert.json"

    res = run_part3_closure(p1, s1, p2_path, check_c4_only=args.check_c4_only)
    if args.check_c4_only:
        print(f"[Part-IIIb --check-c4-only] PASS in {res['elapsed_sec']:.2f}s")
        print(f"  gamma_3_lb         = {res['level3_dissipativity']['gamma_3_lb']:.6f} > 0.34")
        print(f"  gamma_3_eff_lb     = {res['analytic_nonlinear_constants']['gamma_3_eff_lb']:.6f} (eps_3={res['analytic_nonlinear_constants']['eps_3_cert_ub']:.5f})")
        print(f"  C_32_lin_ub        = {res['analytic_nonlinear_constants']['C_32_lin_ub']:.2f}")
        print(f"  C_N2_max_ub        = {res['analytic_nonlinear_constants']['C_N2_max_ub']:.2f}")
        print(f"  C_U3_nl_near + far = {res['analytic_nonlinear_constants']['C_U3_nl_near_ub']:.2f} + {res['analytic_nonlinear_constants']['C_U3_nl_far_ub']:.2f}")
        print(f"  ||eta1''||_w2      in [{res['norm_eta1_pp_iv']['lo']:.6f}, {res['norm_eta1_pp_iv']['hi']:.6f}]")
        print(f"  ||eta0''||_w2      in [{res['norm_eta0_pp_iv']['lo']:.6f}, {res['norm_eta0_pp_iv']['hi']:.6f}]")
    else:
        out_path = CERT_DIR / "part3_nonlinear_blowup_cert.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"[Part-IIIb FULL] CONDITIONAL PASS -> {out_path} in {res['elapsed_sec']:.2f}s")
        print(f"  gamma_3_lb      = {res['level3_dissipativity']['gamma_3_lb']:.6f}")
        print(f"  delta_boot      = {res['bootstrap_closure']['delta_boot']:.6e}")
        print(f"  margin_nl_lb    = {res['bootstrap_closure']['margin_nl_lb']:.6e} > 0")
        print(f"  mod_invert_ub   = {res['bootstrap_closure']['mod_invert_ratio_ub']:.6e} < 0.5")
        print(f"  blowup_int_ub   = {res['bootstrap_closure']['blowup_int_ub']:.6e} < 0.25")
        print(f"  delta_init_H4   = {res['quantitative_2d_ift']['delta_init_H4']:.6e}, r_a={res['quantitative_2d_ift']['r_a']:.6e}")
        print(f"  ift_self_map/ra = {res['quantitative_2d_ift']['ift_self_map_ratio_ub']:.6e} < 1.0, contr={res['quantitative_2d_ift']['ift_contraction_ub']:.6e} < 0.5")


if __name__ == "__main__":
    main()
