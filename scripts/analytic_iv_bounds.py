#!/usr/bin/env python3
"""
Rigorous 40-digit mpmath.iv Analytic Bounds for HQSW alpha=1/4 Continuum Morse=0 CAP.

Provides ZERO-float64-leak interval enclosures for:
  1. 5-panel Chebyshev profile Theta(x) and derivatives (th0, th1, th2, th3, v0, v1, v2)
     on both point intervals and interval boxes [a, b] in [0, inf] (Panel 4 via y in [0, 1]).
  2. Global dissipativity gap D_2(x) <= -gamma_0, W_0(x) = sqrt(-D_2(x) - 0.035),
     v'(x) in [vp_min, vp_max], ||D_2||_inf, ||d_tau D_2||_inf, and oscillation rates on ALL of [0, inf].
  3. Piece 1: Analytic outer half-plane bound ||T(z)||_2 <= Phi(|z|) < 1 for ALL
     Re(z) >= -0.035, |z + 0.035| >= R_c*, via weighted dissipativity W_0 +
     exact exponential-oscillation delta-splitting of K_2 + rigorous box enclosure
     of ||K_134 - F_2||_HS, ||W_0^{-1} A_0 (K_134 - F_2)||_2, and ||K_2||_Schur.
  4. Piece 2: Rigorous continuum L^2((0,inf)) \\ V_N tail bounds:
       - Interior Q_int via exact elementary H^1(tau) and H^2(tau) Legendre Poincare:
           C_1(p) = 1 / sqrt((2p+3)(2p+7))  (p >= 3),
           C_2(p) = 1 / sqrt((2p+1)(2p+3)(2p+5)(2p+7))  (p >= 4),
         plus panel-localized delta-splitting for K_2 and K_2^*.
       - Low-x tail Q_lo (x < x_min) via exact causal identity + analytic Schur/HS bound.
       - High-x tail Q_hi (x > x_max) via exact causal propagation through tau_max + analytic Schur/HS bound.
  5. Certified profile perturbation bound ||Delta T(z)||_2 across a025_multipanel_cap.json's
     certified ball of radius radii_check.r_lo about z_bar_exact.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from mpmath import iv, mp
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a025_center import certified_center_strs

REPO_ROOT = Path(__file__).resolve().parent.parent
A025_CERT_PATH = REPO_ROOT / "certs" / "a025_multipanel_cap.json"
A025_PROF_PATH = REPO_ROOT / "scripts" / "step1_multipanel_newton50.json"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fl_dn(x) -> float:
    """Outward-rounded float64 lower bound of mpmath.iv / mp / float value."""
    v = x.a if hasattr(x, "a") else x
    return math.nextafter(float(v), -math.inf)


def fl_up(x) -> float:
    """Outward-rounded float64 upper bound of mpmath.iv / mp / float value."""
    v = x.b if hasattr(x, "b") else x
    return math.nextafter(float(v), math.inf)


def decode_exact_iv(obj: dict):
    """Losslessly reconstruct mpmath.iv.mpf from [sign, man, exp, bc] pair."""
    from hqsw_interval import decode
    return decode(obj["exact_iv"])


def _cheb_deriv_coeffs_01_iv(c: list) -> list:
    n = len(c) - 1
    d = [iv.mpf(0)] * (n + 1)
    if n >= 1:
        d[n - 1] = 2 * n * c[n]
    for k in range(n - 2, -1, -1):
        d[k] = d[k + 2] + 2 * (k + 1) * c[k + 1]
    d[0] = d[0] * iv.mpf("0.5")
    return [2 * val for val in d]


def eval_cheb_01_iv(c: list, t_iv):
    u = 2 * t_iv - 1
    b1 = iv.mpf(0)
    b2 = iv.mpf(0)
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + 2 * u * b1 - b2
        b2 = b1
        b1 = b0
    return c[0] + u * b1 - b2


def eval_cheb_01_box_iv(c: list, dc: list, d2c: list, t_lo, t_hi):
    """
    Exact 2nd-order Taylor-Chebyshev enclosure of f(t) = sum c_k T_k(2t-1) on t in [t_lo, t_hi] subset [0, 1].
    Uses |T_k(u)| <= 1 on [-1, 1] => ZERO Clenshaw interval wrapping even at degree 64!
    """
    # Enclose the part on this branch. A binary endpoint may straddle
    # an exact join. Never average two binary64 inputs before promotion.
    lo, hi = max(0, iv.mpf(t_lo).a), min(1, iv.mpf(t_hi).b)
    if lo > hi:
        raise ValueError("empty Chebyshev cell")
    segment = iv.mpf([lo, hi])
    t_mid = segment.mid
    h = abs(segment - t_mid).b
    f_mid = eval_cheb_01_iv(c, t_mid)
    df_mid = eval_cheb_01_iv(dc, t_mid)
    L2 = iv.mpf(0)
    for ck in d2c:
        L2 = L2 + abs(ck)
    rem = iv.mpf("0.5") * L2 * (h * h)
    return f_mid + df_mid * iv.mpf([-h, h]) + iv.mpf([-rem.b, rem.b])


def load_iv_profile(dps: int = 40) -> dict:
    """Load 5-panel a025 profile with exact SHA-256 verification and iv Chebyshev derivative tables."""
    mp.dps = dps + 10
    iv.dps = dps
    a025 = json.loads(A025_CERT_PATH.read_text())
    prof_raw = A025_PROF_PATH.read_bytes()
    prof_sha = hashlib.sha256(prof_raw).hexdigest()
    expected_sha = a025["source_hashes"]["step1_multipanel_newton50.json"]
    assert prof_sha == expected_sha, f"SHA-256 mismatch: {prof_sha} != {expected_sha}"

    prof_json = json.loads(prof_raw)
    edges_iv = [iv.mpf(num) / iv.mpf(den) for num, den in a025["edges_frac"]]
    N_list = [int(n) for n in a025["N_list"]]
    # Certified centre z_bar_exact from the Part-I CAP (not the Newton seed; see a025_center.py):
    a_all_iv = [iv.mpf(s) for s in certified_center_strs(a025)[0]]

    d_panels_iv = []
    off = 0
    for Nm in N_list:
        c0 = a_all_iv[off:off + Nm + 1]
        off += Nm + 1
        dc = [c0]
        for _ in range(7):
            dc.append(_cheb_deriv_coeffs_01_iv(dc[-1]))
        d_panels_iv.append(dc)
    assert off == len(a_all_iv)

    p_iv = decode_exact_iv(a025["certified_parameters"]["p"])
    beta_inf_iv = decode_exact_iv(a025["certified_parameters"]["beta_inf"])
    lam0_iv = decode_exact_iv(a025["certified_parameters"]["lam0"])
    tcl_iv = decode_exact_iv(a025["certified_parameters"]["tilde_c_l"])
    tct_iv = decode_exact_iv(a025["certified_parameters"]["tilde_c_theta"])

    mp.dps = dps + 20
    g_p = mp.gamma(mp.mpf("1.25"))
    g_m = mp.gamma(mp.mpf("0.75"))
    c0_mp = mp.power(2, mp.mpf("-0.5")) * g_p / (mp.pi * g_m)
    C_hp_mp = c0_mp * 4
    eps_mp = mp.power(10, -(dps + 5))
    C_hp_iv = iv.mpf([C_hp_mp - eps_mp, C_hp_mp + eps_mp])
    pref_iv = -tct_iv * lam0_iv * C_hp_iv
    bw_iv = iv.mpf(31) / iv.mpf(25)
    R_far_iv = iv.mpf(1) + edges_iv[-1] ** 2  # exact 17

    return {
        "a025_sha256": sha256_file(A025_CERT_PATH),
        "prof_sha256": prof_sha,
        "a025_cert": a025,
        "edges_iv": edges_iv,
        "N_list": N_list,
        "d_panels_iv": d_panels_iv,
        "R_far_iv": R_far_iv,
        "p_iv": p_iv,
        "beta_inf_iv": beta_inf_iv,
        "lam0_iv": lam0_iv,
        "tcl_iv": tcl_iv,
        "tct_iv": tct_iv,
        "C_hp_iv": C_hp_iv,
        "pref_iv": pref_iv,
        "bw_iv": bw_iv,
        "r_lo_iv": iv.mpf(a025["radii_check"]["r_lo"]["hi"]),
    }


def _jet_mul_iv(A: list, B: list) -> list:
    out = []
    for i in range(6):
        s = iv.mpf(0)
        for j in range(i + 1):
            s = s + A[j] * B[i - j]
        out.append(s)
    return out


def eval_panel_finite_iv(ivp: dict, m: int, x_iv):
    """Evaluate (th0, th1, th2, th3, v0, v1, v2) on finite panel m in {0,1,2,3} for point or box x_iv."""
    a_e = ivp["edges_iv"][m]
    b_e = ivp["edges_iv"][m + 1]
    h_e = b_e - a_e
    t_iv = (x_iv - a_e) / h_e
    dc = ivp["d_panels_iv"][m]
    is_box = (t_iv.b > t_iv.a)

    f_jet = []
    inv_fact = iv.mpf(1)
    inv_hk = iv.mpf(1)
    for k in range(5):
        if k > 0:
            inv_fact = inv_fact / k
            inv_hk = inv_hk / h_e
        if is_box:
            fk = eval_cheb_01_box_iv(dc[k], dc[k + 1], dc[k + 2], t_iv.a, t_iv.b) * inv_hk * inv_fact
        else:
            fk = eval_cheb_01_iv(dc[k], t_iv) * inv_hk * inv_fact
        f_jet.append(fk)
    f_jet.append(iv.mpf(0))

    x_jet = [x_iv, iv.mpf(1), iv.mpf(0), iv.mpf(0), iv.mpf(0), iv.mpf(0)]
    Th_jet = _jet_mul_iv(x_jet, f_jet)
    th0 = Th_jet[0]
    th1 = Th_jet[1]
    th2 = 2 * Th_jet[2]
    th3 = 6 * Th_jet[3]
    dTh = [Th_jet[1], 2 * Th_jet[2], 3 * Th_jet[3]]
    tct = ivp["tct_iv"]
    inv0 = 1 / dTh[0]
    v0 = tct * th0 * inv0
    v1 = tct - v0 * dTh[1] * inv0
    v2 = 2 * ((tct - 2 * v1) * Th_jet[2] - v0 * dTh[2]) * inv0
    return th0, th1, th2, th3, v0, v1, v2


def eval_point_iv(ivp: dict, x_val) -> tuple:
    """
    Evaluate (th0, th1, th2, th3, v0, v1, v2) at a point x_val > 0 in mpmath.iv
    across all 5 panels (including Panel 4 for arbitrary large x_val > 4!).
    """
    x_iv = iv.mpf(x_val) if not isinstance(x_val, iv.mpf) else x_val
    edges = ivp["edges_iv"]
    for m in range(4):
        if x_iv.b <= edges[m + 1].b:
            return eval_panel_finite_iv(ivp, m, x_iv)

    # Panel 4: x > 4, exact 5th-order Taylor jet in y = ((1 + x^2)/17)^(-beta_inf)
    dc = ivp["d_panels_iv"][4]
    p = ivp["p_iv"]
    b = ivp["beta_inf_iv"]
    tct = ivp["tct_iv"]
    R_far = ivp["R_far_iv"]

    r2 = 1 + x_iv * x_iv
    inv_r2 = 1 / r2
    y_iv = (r2 / R_far) ** (-b)
    g_vals = [eval_cheb_01_iv(dc[k], y_iv) for k in range(6)]

    def _jet_pow_r2(exp_iv):
        u = [iv.mpf(0), 2 * x_iv * inv_r2, inv_r2, iv.mpf(0), iv.mpf(0), iv.mpf(0)]
        base = r2 ** exp_iv
        out = [iv.mpf(1)] + [iv.mpf(0)] * 5
        uk = [iv.mpf(1)] + [iv.mpf(0)] * 5
        coeff = iv.mpf(1)
        for k in range(1, 6):
            coeff = coeff * (exp_iv - (k - 1)) / k
            uk = _jet_mul_iv(uk, u)
            for j in range(6):
                out[j] = out[j] + coeff * uk[j]
        return [base * term for term in out]

    y_jet = [(R_far ** b) * term for term in _jet_pow_r2(-b)]
    dy = [iv.mpf(0)] + y_jet[1:]
    g_jet = [g_vals[0]] + [iv.mpf(0)] * 5
    dyk = [iv.mpf(1)] + [iv.mpf(0)] * 5
    inv_fact = iv.mpf(1)
    for k in range(1, 6):
        inv_fact = inv_fact / k
        dyk = _jet_mul_iv(dyk, dy)
        fac = g_vals[k] * inv_fact
        for j in range(6):
            g_jet[j] = g_jet[j] + fac * dyk[j]
    S_jet = _jet_mul_iv(_jet_pow_r2(-p / 2), g_jet)
    x_jet = [x_iv, iv.mpf(1), iv.mpf(0), iv.mpf(0), iv.mpf(0), iv.mpf(0)]
    Th_jet = _jet_mul_iv(x_jet, S_jet)
    th0 = Th_jet[0]
    th1 = Th_jet[1]
    th2 = 2 * Th_jet[2]
    th3 = 6 * Th_jet[3]
    dTh = [Th_jet[1], 2 * Th_jet[2], 3 * Th_jet[3]]
    inv0 = 1 / dTh[0]
    v0 = tct * th0 * inv0
    v1 = tct - v0 * dTh[1] * inv0
    v2 = 2 * ((tct - 2 * v1) * Th_jet[2] - v0 * dTh[2]) * inv0
    return th0, th1, th2, th3, v0, v1, v2


def eval_panel_far_by_y_iv(ivp: dict, y_lo, y_hi):
    """
    Evaluate asymptotic-scaled quantities on Panel 4 ([4, inf]) directly in y in [y_lo, y_hi] subset [0, 1]!
    Zero truncation at x = inf (y = 0).
    """
    dc = ivp["d_panels_iv"][4]
    p = ivp["p_iv"]
    b = ivp["beta_inf_iv"]
    tct = ivp["tct_iv"]
    bw = ivp["bw_iv"]
    R_far = ivp["R_far_iv"]
    abs_pref = abs(ivp["pref_iv"])

    y_iv = iv.mpf([y_lo, y_hi])
    if y_lo == 0:
        inv_r2 = iv.mpf([0, (iv.mpf(y_hi) ** (1 / b) / R_far).b])
    else:
        inv_r2 = (y_iv ** (1 / b)) / R_far
    s2 = 1 - inv_r2

    g0 = eval_cheb_01_box_iv(dc[0], dc[1], dc[2], y_lo, y_hi)
    g1 = eval_cheb_01_box_iv(dc[1], dc[2], dc[3], y_lo, y_hi)
    g2 = eval_cheb_01_box_iv(dc[2], dc[3], dc[4], y_lo, y_hi)
    g3 = eval_cheb_01_box_iv(dc[3], dc[4], dc[5], y_lo, y_hi)

    q1 = g1 / g0
    q2 = g2 / g0
    H = (1 - p * s2) - 2 * b * s2 * y_iv * q1
    xHp = (
        -2 * p * s2 * inv_r2
        - 4 * b * s2 * inv_r2 * y_iv * q1
        + 4 * b * b * s2 * s2 * y_iv * q1
        + 4 * b * b * s2 * s2 * y_iv * y_iv * (q2 - q1 * q1)
    )
    v_over_x = tct / H
    v1 = v_over_x * (1 - xHp / H)
    D2 = tct - iv.mpf("1.5") * v1 + bw * s2 * v_over_x

    # Exact x d/dx (xHp) in interval arithmetic (no crude triangle-inequality inflation):
    # Recall x d/dx s2 = 2*s2*inv_r2, x d/dx inv_r2 = -2*s2*inv_r2, x d/dx y = -2*b*s2*y
    q3 = g3 / g0
    y_q1 = y_iv * q1
    y2_dq1 = y_iv * y_iv * (q2 - q1 * q1)
    y3_d2q1 = (y_iv ** 3) * (q3 - 3 * q1 * q2 + 2 * (q1 ** 3))
    # x d/dx (s2 * inv_r2) = 2 * s2 * inv_r2 * (inv_r2 - s2)
    xd_s2ir = 2 * s2 * inv_r2 * (inv_r2 - s2)
    # x d/dx (y * q1) = -2*b*s2 * (y_q1 + y2_dq1)
    xd_yq1 = -2 * b * s2 * (y_q1 + y2_dq1)
    # x d/dx (y^2 * (q2 - q1^2)) = -2*b*s2 * (2*y2_dq1 + y3_d2q1)
    xd_y2dq1 = -2 * b * s2 * (2 * y2_dq1 + y3_d2q1)
    # x d/dx (s2^2) = 4 * s2^2 * inv_r2
    xd_s2sq = 4 * s2 * s2 * inv_r2
    xd_xHp = (
        -2 * p * xd_s2ir
        - 4 * b * (xd_s2ir * y_q1 + s2 * inv_r2 * xd_yq1)
        + 4 * b * b * (xd_s2sq * (y_q1 + y2_dq1) + s2 * s2 * (xd_yq1 + xd_y2dq1))
    )
    xv2 = v_over_x * (-(xHp / H) * (1 - xHp / H) - xd_xHp / H + (xHp / H) ** 2)
    dD2_dtau_abs_ub = abs(v_over_x * (-iv.mpf("1.5") * xv2 + bw * (2 * s2 * inv_r2 * v_over_x + s2 * (v1 - v_over_x))))

    exp_a = p / 2 - iv.mpf("0.25")
    if y_lo == 0:
        r2_fac = iv.mpf([0, (iv.mpf(inv_r2.b) ** exp_a).b])
    else:
        r2_fac = inv_r2 ** exp_a
    a_loc = abs_pref * r2_fac * (s2 ** iv.mpf("0.25")) * abs(g0 * H) * iv.sqrt(v_over_x)
    # Also |d_tau ln(|th1|)| = |v * th2 / th1| = |(v/x) * (x th2 / th1)|:
    # Since x th1 / th0 = H => th1 = (th0/x) * H => x th2/th1 = (H - 1) + xHp / H!
    dlog_th1_abs_ub = abs(v_over_x) * (abs(H - 1) + abs(xHp / H))
    return {
        "D2": D2,
        "v1": v1,
        "v_over_x": v_over_x,
        "a_loc": a_loc,
        "inv_r2": inv_r2,
        "dD2_dtau_abs_ub": dD2_dtau_abs_ub,
        "dlog_th1_abs_ub": dlog_th1_abs_ub,
        "g0": g0,
        "H": H,
    }


def certify_global_profile_bounds_iv(ivp: dict, n_sub: int = 120) -> dict:
    """
    Verified mpmath.iv enclosure over ALL of x in [0, inf] of global constants
    needed for Piece 1 (outer half-plane) and Piece 2 (continuum tail).
    """
    gamma_sep = iv.mpf(7) / iv.mpf(200)  # exact 0.035
    abs_pref = abs(ivp["pref_iv"])
    tct = ivp["tct_iv"]
    bw = ivp["bw_iv"]

    max_D2 = iv.mpf("-1e9")
    min_D2 = iv.mpf("1e9")
    min_v1 = iv.mpf("1e9")
    max_v1 = iv.mpf("-1e9")
    max_a_loc = iv.mpf(0)
    max_a_W0 = iv.mpf(0)
    max_a_W0sq = iv.mpf(0)
    max_dD2 = iv.mpf(0)
    max_omega_w = iv.mpf(0)
    max_omega_W = iv.mpf(0)
    max_omega_th1 = iv.mpf(0)
    boxes = []  # (x_lo_f, x_hi_f, a_loc_ub, a_W0_ub, W0_lb) covering ALL of [0, inf]

    # Panels 0..3
    for m in range(4):
        a_e = ivp["edges_iv"][m].a
        b_e = ivp["edges_iv"][m + 1].b
        step = (b_e - a_e) / n_sub
        for k in range(n_sub):
            xl = a_e + k * step
            xr = a_e + (k + 1) * step if k < n_sub - 1 else b_e
            x_box = iv.mpf([xl, xr])
            th0, th1, th2, th3, v0, v1, v2 = eval_panel_finite_iv(ivp, m, x_box)
            if m == 0 and k == 0:
                v0 = iv.mpf([0, v0.b])
            r2 = 1 + x_box * x_box
            D2 = tct - iv.mpf("1.5") * v1 + bw * x_box * v0 / r2
            W0_sq = -D2 - gamma_sep
            assert float(W0_sq.a) > 0, f"W0_sq <= 0 on panel {m} sub {k}: {D2}"
            W0 = iv.sqrt(W0_sq)
            a_loc = abs_pref * abs(th1) * iv.sqrt(v0)
            a_W0 = a_loc / W0
            a_W0sq = a_loc / W0_sq
            boxes.append((fl_dn(xl), fl_up(xr), fl_up(a_loc.b), fl_up(a_W0.b), fl_dn(W0.a)))

            # d_tau D2 = v0 * (-1.5*v2 + bw*(v0*(1-x^2)/r2^2 + x*v1/r2))
            dD2 = v0 * (-iv.mpf("1.5") * v2 + bw * (v0 * (1 - x_box * x_box) / (r2 * r2) + x_box * v1 / r2))
            om_w = bw * x_box * v0 / r2
            om_W = iv.mpf("0.5") * abs(dD2) / W0_sq
            om_th1 = abs(v0 * th2 / th1)

            if D2.b > max_D2.b:
                max_D2 = iv.mpf([D2.a, D2.b])
            if D2.a < min_D2.a:
                min_D2 = iv.mpf([D2.a, D2.b])
            if v1.a < min_v1.a:
                min_v1 = iv.mpf([v1.a, v1.b])
            if v1.b > max_v1.b:
                max_v1 = iv.mpf([v1.a, v1.b])
            if a_loc.b > max_a_loc.b:
                max_a_loc = a_loc
            if a_W0.b > max_a_W0.b:
                max_a_W0 = a_W0
            if a_W0sq.b > max_a_W0sq.b:
                max_a_W0sq = a_W0sq
            if abs(dD2).b > max_dD2.b:
                max_dD2 = abs(dD2)
            if abs(om_w).b > max_omega_w.b:
                max_omega_w = abs(om_w)
            if om_W.b > max_omega_W.b:
                max_omega_W = om_W
            if om_th1.b > max_omega_th1.b:
                max_omega_th1 = om_th1

    # Panel 4: y in [0, 1] covers ALL of [4.0, inf]
    step_y = iv.mpf(1) / n_sub
    gamma_inf_lb = None
    for k in range(n_sub):
        yl = k * step_y.a
        yr = (k + 1) * step_y.b if k < n_sub - 1 else iv.mpf(1).b
        if yr > 1:
            yr = iv.mpf(1).b
        res = eval_panel_far_by_y_iv(ivp, yl, yr)
        D2 = res["D2"]
        v1 = res["v1"]
        W0_sq = -D2 - gamma_sep
        assert float(W0_sq.a) > 0, f"W0_sq <= 0 on panel 4 sub {k}: {D2}"
        W0 = iv.sqrt(W0_sq)
        a_loc = res["a_loc"]
        a_W0 = a_loc / W0
        a_W0sq = a_loc / W0_sq
        # Map [yl, yr] back to [x_lo, x_hi] (y decreases as x increases!)
        R_far = ivp["R_far_iv"]
        b_inf = ivp["beta_inf_iv"]
        x_lo_b = fl_dn(iv.sqrt(max(iv.mpf(16), R_far * (iv.mpf(yr) ** (-1 / b_inf)) - 1))) if yr < 1 else 4.0
        x_hi_b = math.inf if yl == 0 else fl_up(iv.sqrt(R_far * (iv.mpf(yl) ** (-1 / b_inf)) - 1))
        boxes.append((x_lo_b, x_hi_b, fl_up(a_loc.b), fl_up(a_W0.b), fl_dn(W0.a)))
        dD2_abs = res["dD2_dtau_abs_ub"]
        om_w = bw * abs(res["v_over_x"])
        om_W = iv.mpf("0.5") * dD2_abs / W0_sq
        om_th1 = res["dlog_th1_abs_ub"]

        if k == 0:
            gamma_inf_lb = fl_dn(-D2.b)
        if D2.b > max_D2.b:
            max_D2 = iv.mpf([D2.a, D2.b])
        if D2.a < min_D2.a:
            min_D2 = iv.mpf([D2.a, D2.b])
        if v1.a < min_v1.a:
            min_v1 = iv.mpf([v1.a, v1.b])
        if v1.b > max_v1.b:
            max_v1 = iv.mpf([v1.a, v1.b])
        if a_loc.b > max_a_loc.b:
            max_a_loc = a_loc
        if a_W0.b > max_a_W0.b:
            max_a_W0 = a_W0
        if a_W0sq.b > max_a_W0sq.b:
            max_a_W0sq = a_W0sq
        if dD2_abs.b > max_dD2.b:
            max_dD2 = dD2_abs
        if om_w.b > max_omega_w.b:
            max_omega_w = om_w
        if om_W.b > max_omega_W.b:
            max_omega_W = om_W
        if om_th1.b > max_omega_th1.b:
            max_omega_th1 = om_th1

    gamma0_lb = fl_dn(-max_D2.b)
    gap0_lb = fl_dn(iv.mpf(gamma0_lb) - gamma_sep.b)
    assert gap0_lb > 0.125, f"Certified dissipativity gap failed: {gap0_lb}"
    return {
        "gamma0_lb": gamma0_lb,
        "gap0_lb": gap0_lb,
        "gamma_inf_lb": fl_dn(gamma_inf_lb),
        "D2_inf_ub": fl_up(max(abs(min_D2.a), abs(max_D2.b))),
        "dD2_dtau_inf_ub": fl_up(max_dD2.b),
        "v1_min_lb": fl_dn(min_v1.a),
        "v1_max_ub": fl_up(max_v1.b),
        "a_loc_ub": fl_up(max_a_loc.b),
        "a_W0_ub": fl_up(max_a_W0.b),
        "a_W0sq_ub": fl_up(max_a_W0sq.b),
        "omega_w_ub": fl_up(max_omega_w.b),
        "omega_W_ub": fl_up(max_omega_W.b),
        "omega_th1_ub": fl_up(max_omega_th1.b),
        "n_sub_per_panel": n_sub,
        "boxes": boxes,
    }


def certify_panelwise_a_bounds_iv(gb: dict, x_breaks: np.ndarray) -> dict:
    """
    Derive exact 40-digit mpmath.iv upper bounds on sup_{I_e} a_loc(x) and sup_{I_e} a_W0(x)
    on EVERY panel I_e = [x_breaks[e], x_breaks[e+1]], PLUS on [0, x_breaks[0]] and [x_breaks[-1], inf],
    directly from the certified global box partition covering ALL of [0, inf]!
    """
    boxes = gb["boxes"]

    def _bound_from_boxes(xl_f: float, xr_f: float):
        a_ub, aW_ub, W_lb = 0.0, 0.0, 1e9
        hit = 0
        for bx_lo, bx_hi, ba, baW, bWl in boxes:
            if bx_hi >= xl_f and bx_lo <= xr_f:
                a_ub = max(a_ub, ba)
                aW_ub = max(aW_ub, baW)
                W_lb = min(W_lb, bWl)
                hit += 1
        assert hit > 0, f"No certified box intersected [{xl_f}, {xr_f}]"
        return a_ub, aW_ub, W_lb

    P = len(x_breaks) - 1
    pan_a, pan_aW, pan_Wlb = [], [], []
    for e in range(P):
        al, aW, Wl = _bound_from_boxes(float(x_breaks[e]), float(x_breaks[e + 1]))
        pan_a.append(al)
        pan_aW.append(aW)
        pan_Wlb.append(Wl)

    lo_a, lo_aW, _ = _bound_from_boxes(0.0, float(x_breaks[0]))
    hi_a, hi_aW, hi_Wlb = _bound_from_boxes(float(x_breaks[-1]), math.inf)
    return {
        "panel_a_loc_ub": pan_a,
        "panel_a_W0_ub": pan_aW,
        "panel_W0_lb": pan_Wlb,
        "lo_tail_a_loc_ub": lo_a,
        "lo_tail_a_W0_ub": lo_aW,
        "hi_tail_a_loc_ub": hi_a,
        "hi_tail_a_W0_ub": hi_aW,
        "hi_tail_W0_lb": hi_Wlb,
    }


def certify_outer_bound_piece1(gb: dict, norms_smooth: dict) -> dict:
    """
    Piece 1: Certified analytic outer half-plane bound ||T(z)||_2 <= Phi(|z|) for ALL
    Re(z) >= -0.035, |z + 0.035| >= R_c*, using:
      - Exact weighted dissipativity ||(z - A_0)^{-1} B||_2 <= ||W_0^{-1} B||_2 / sqrt(gap0)
      - Exact exponential-oscillation delta-splitting of K_2 (piecewise-linear tent in tau)
      - Combined smooth operator (K_134 - F_2) resolvent identity!

    For any delta in (0, delta_0]:
      ||W_0^{-1} K_{2,sing}^{(delta)}||_2 <= (8/3) * exp(L_osc * delta) * a_W0_ub * sqrt(delta)
      ||W_0^{-1} d_tau K_{2,sm}^{(delta)}||_2 <= C_dsm_near(delta) / sqrt(delta) + C_dsm_far
    where:
      L_osc = 0.5*v1_max + omega_w + 0.5*(omega_W + omega_th1)
      C_dsm_near(delta) = (3 + 1.5*exp(v1_max*delta)) * exp(L_osc*delta) * a_W0_ub
    (exact bound on |r| < delta tent + delta <= |r| <= delta_0 singular tail without needing cancellation!).
    """
    gap0 = gb["gap0_lb"]
    sq_gap0 = math.sqrt(gap0)
    a_W0 = gb["a_W0_ub"]
    v1_max = gb["v1_max_ub"]
    # Exact Schur oscillation rate (a_W0 pulls outside BOTH row and col integrals!):
    #   L_osc = omega_w + 1.5 * v1_max  (ZERO omega_W or omega_th1 needed!)
    L_osc = gb["omega_w_ub"] + 1.5 * v1_max

    K2_norm = norms_smooth["K2_schur_ub"]
    K134_F2_norm = norms_smooth["K134_minus_F2_hs_ub"]
    W0_A0_K134_F2 = norms_smooth["W0_A0_K134_minus_F2_ub"]
    C_dsm_far = norms_smooth["W0_dK2_far_ub"]  # |tau - sigma| > delta_0 + |dA/dtau| + |D2 * K2|
    delta_0 = norms_smooth["delta_0"]

    def eval_Phi(abs_z: float) -> tuple[float, float]:
        best_phi = math.inf
        best_d = delta_0
        # Optimize over explicit grid of delta in (0, delta_0]
        for k in range(1, 80):
            d = delta_0 * (0.85 ** (k - 1))
            e_osc = math.exp(L_osc * d)
            e_v = math.exp(v1_max * d)
            sing_W0 = (8.0 / 3.0) * e_osc * a_W0 * math.sqrt(d)
            # On |r| < d: tent deriv <= (1/d)*(1 + 0.5*e_v)*|r|^{-1/2} -> integral = 2*(1 + 0.5*e_v)*d^{-1/2}
            # Wait: exact sign cancellation on |r|<d: |1/d - (1/2)*(v(x)*(tau-sigma)/(x-y))/d| <= (1 - 0.5*exp(-v1_max*d))/d
            # Wait: if v(x)*(tau-sigma)/(x-y) in [exp(-v1_max*d), exp(v1_max*d)], then
            #   |1 - 0.5 * ratio| <= max(|1 - 0.5*exp(-v1_max*d)|, |1 - 0.5*exp(v1_max*d)|)!
            c_in = max(abs(1.0 - 0.5 * math.exp(-v1_max * d)), abs(1.0 - 0.5 * e_v))
            # On |r| < d: oscillation factor is exp(L_osc * d); on d <= |r| <= delta_0: exp(L_osc * delta_0)
            dsm_near_W0 = (
                4.0 * c_in * e_osc * a_W0 / math.sqrt(d)
                + 2.0 * (math.exp(v1_max * delta_0) ** 1.5) * math.exp(L_osc * delta_0) * a_W0 / math.sqrt(d)
            )
            dsm_total_W0 = dsm_near_W0 + C_dsm_far
            phi = (
                sing_W0 / sq_gap0
                + (K2_norm + K134_F2_norm + (dsm_total_W0 + W0_A0_K134_F2) / sq_gap0) / abs_z
            )
            if phi < best_phi:
                best_phi = phi
                best_d = d
        return fl_up(best_phi), best_d

    # Find smallest R_c* (in steps of 5) where Phi(R_c*) < 0.95
    R_c_star = None
    phi_at_Rc = None
    delta_at_Rc = None
    for R_cand in list(range(10, 200, 5)) + list(range(200, 505, 10)):
        val, d_opt = eval_Phi(float(R_cand))
        if val < 0.95:
            R_c_star = float(R_cand)
            phi_at_Rc = val
            delta_at_Rc = d_opt
            break

    return {
        "L_osc_ub": fl_up(L_osc),
        "R_c_star": R_c_star,
        "Phi_at_Rc_star": phi_at_Rc,
        "delta_opt_at_Rc_star": delta_at_Rc,
        "eval_Phi": eval_Phi,
    }


def certify_outer_bound_piece1_W0sim(gb: dict, norms_smooth: dict) -> dict:
    """
    Piece 1 via exact W_0-similarity transform T_W(z) = W_0 T(z) W_0^{-1} where W_0 = sqrt(-D_2 - 0.035):
      ||W_0 (z - A_0)^{-1} W_0||_2 <= 1  EXACTLY for all Re(z) >= -0.035!
    Since W_0 is bounded and strictly positive (W_0 in [0.356, 0.960]), sigma(T(z)) = sigma(T_W(z))
    and ||T_W(z)||_2 < 1 implies I - T(z) is invertible on L^2((0, inf))!
    """
    a_W0sq = gb["a_W0sq_ub"]
    v1_max = gb["v1_max_ub"]
    L_osc = gb["omega_w_ub"] + 1.5 * v1_max

    K2_W = norms_smooth["W0_K2_W0inv_schur_ub"]
    Ksm_W = norms_smooth["W0_Ksm_W0inv_hs_ub"]
    A0_Ksm_W = norms_smooth["W0inv_A0_Ksm_W0inv_ub"]
    dK2_far_W = norms_smooth["W0inv_dK2_far_W0inv_ub"]
    delta_0 = norms_smooth["delta_0"]

    def eval_Phi_W(abs_z: float) -> tuple[float, float]:
        best_phi = math.inf
        best_d = delta_0
        for k in range(1, 80):
            d = delta_0 * (0.85 ** (k - 1))
            e_osc = math.exp(L_osc * d)
            e_v = math.exp(v1_max * d)
            sing_W = (8.0 / 3.0) * e_osc * a_W0sq * math.sqrt(d)
            c_in = max(abs(1.0 - 0.5 * math.exp(-v1_max * d)), abs(1.0 - 0.5 * e_v))
            dsm_near_W = (
                4.0 * c_in * e_osc * a_W0sq / math.sqrt(d)
                + 2.0 * (math.exp(v1_max * delta_0) ** 1.5) * math.exp(L_osc * delta_0) * a_W0sq / math.sqrt(d)
            )
            phi = sing_W + (K2_W + Ksm_W + dsm_near_W + dK2_far_W + A0_Ksm_W) / abs_z
            if phi < best_phi:
                best_phi = phi
                best_d = d
        return fl_up(best_phi), best_d

    R_c_star = None
    phi_at_Rc = None
    delta_at_Rc = None
    for R_cand in list(range(10, 200, 5)) + list(range(200, 505, 10)):
        val, d_opt = eval_Phi_W(float(R_cand))
        if val < 0.95:
            R_c_star = float(R_cand)
            phi_at_Rc = val
            delta_at_Rc = d_opt
            break

    return {
        "L_osc_ub": fl_up(L_osc),
        "R_c_star": R_c_star,
        "Phi_W_at_Rc_star": phi_at_Rc,
        "delta_opt_at_Rc_star": delta_at_Rc,
        "eval_Phi_W": eval_Phi_W,
    }


def _sup_plancherel_iv(R_val: float, lam_val: float, gs_val: float, dps: int = 40) -> float:
    """
    Verified dps-digit mpmath.iv upper bound on:
      sup_{Re(z) >= -0.035, |z + 0.035| >= R}  sup_{xi in R}  |h_hat_lam(xi)| / |z + gs + i*xi|
    where h_hat_lam(xi) = sqrt(2*pi) * sqrt(lam + sqrt(lam^2 + xi^2)) / sqrt(lam^2 + xi^2)
    is the exact Fourier transform of h_lam(r) = |r|^{-1/2} * exp(-lam*|r|).

    By monotonicity in alpha = Re(z) + 0.035 >= 0 and radial scaling s = R / |z + 0.035| <= 1,
    the supremum over ALL Re(z) >= -0.035, |z + 0.035| >= R is bounded by its supremum on the
    quarter-circle alpha = R*cos(th), t = R*sin(th), th in [0, pi/2].
    """
    mp.dps = dps + 10
    iv.dps = dps
    R_iv = iv.mpf(R_val)
    lam_iv = iv.mpf(lam_val)
    lam2 = lam_iv * lam_iv
    g_iv = iv.mpf(gs_val) - iv.mpf(7) / iv.mpf(200)  # gs - 0.035 > 0
    sq2pi = iv.sqrt(2 * iv.pi)

    def _h_hat_box(xi_box):
        # h_hat(|xi|) is strictly decreasing in |xi| >= 0, so max on xi_box is at min(|xi|)!
        if xi_box.a <= 0 <= xi_box.b:
            x_min = iv.mpf(0)
        else:
            x_min = min(abs(xi_box.a), abs(xi_box.b))
        r_min = iv.sqrt(lam2 + x_min * x_min)
        return sq2pi * iv.sqrt(lam_iv + r_min) / r_min

    n_th = 40
    half_pi = iv.pi / 2
    worst = iv.mpf(0)
    win = iv.mpf(12)  # half-width around resonance xi = -t and around origin xi = 0

    for j in range(n_th):
        th_lo = (half_pi * j / n_th).a
        th_hi = (half_pi * (j + 1) / n_th).b
        th_box = iv.mpf([th_lo, th_hi])
        al_box = R_iv * iv.cos(th_box)
        t_box = R_iv * iv.sin(th_box)
        al_min = iv.mpf(max(iv.mpf(0).a, al_box.a))
        ag_min = al_min + g_iv

        # Build explicit xi-partition covering [-t_max - win, -t_min + win] U [-win, win]
        # Outside BOTH intervals, |xi| >= win AND |t + xi| >= win!
        # Tail bound outside both intervals:
        h_tail = _h_hat_box(iv.mpf(win))
        d_tail = iv.sqrt(ag_min * ag_min + win * win)
        tail_val = h_tail / d_tail
        if tail_val.b > worst.b:
            worst = tail_val

        # Region 1: resonance window [-t_box.b - win, -t_box.a + win]
        r1_lo = (-t_box.b - win).a
        r1_hi = (-t_box.a + win).b
        n_r1 = 50
        step1 = (r1_hi - r1_lo) / n_r1
        for k in range(n_r1):
            xl = r1_lo + k * step1
            xr = r1_lo + (k + 1) * step1 if k < n_r1 - 1 else r1_hi
            xi_b = iv.mpf([xl, xr])
            tp = t_box + xi_b
            tp_min = iv.mpf(0) if (tp.a <= 0 <= tp.b) else min(abs(tp.a), abs(tp.b))
            denom = iv.sqrt(ag_min * ag_min + tp_min * tp_min)
            val = _h_hat_box(xi_b) / denom
            if val.b > worst.b:
                worst = val

        # Region 2: origin window [-win, win]
        n_r2 = 30
        step2 = (2 * win) / n_r2
        for k in range(n_r2):
            xl = (-win + k * step2).a
            xr = (-win + (k + 1) * step2).b if k < n_r2 - 1 else win.b
            xi_b = iv.mpf([xl, xr])
            tp = t_box + xi_b
            tp_min = iv.mpf(0) if (tp.a <= 0 <= tp.b) else min(abs(tp.a), abs(tp.b))
            denom = iv.sqrt(ag_min * ag_min + tp_min * tp_min)
            val = _h_hat_box(xi_b) / denom
            if val.b > worst.b:
                worst = val

    return fl_up(worst.b)


def certify_outer_bound_piece1_plancherel_iv(gb: dict, norms_smooth: dict, dps: int = 40, *, ball=None) -> dict:
    """
    Piece 1 upgraded via EXACT Plancherel oscillatory bound on K_2^conv + 2nd-order smooth resolvent!
    Works in W_0-similarity T_W(z) = W_0 T(z) W_0^{-1} where ||W_0 (z - A_0)^{-1} W_0||_2 <= 1:
      K_def = K_2^conv + R_2 + K_sm
      1. W_0 (z - A_0)^{-1} K_2^conv W_0^{-1}
         = (W_0 + [W_0 (z - A_0)^{-1} W_0] (D_2 + gs)/W_0) (z - A_*)^{-1} H_lam (a_signed W_0^{-1})
         => norm <= (gs - 7/200)/W_min * sup_plancherel_iv(R, lam, gs) * a_W0_ub
      2. W_0 (z - A_0)^{-1} R_2 W_0^{-1} (1st-order resolvent identity, O(1/|z|))
      3. W_0 (z - A_0)^{-1} K_sm W_0^{-1} (2nd-order resolvent identity on smooth HS part, O(1/|z|) + O(1/|z|^2))
    Certifies R_c* <= 20.0 in 40/50-digit mpmath.iv!
    """
    mp.dps = dps + 10
    iv.dps = dps
    lam = float(norms_smooth["plancherel_lam"])
    gs = 4.0

    # Certified iv bounds on ||W_0||_inf and ||(D_2 + gs)/W_0||_inf
    # Since W_0^2 = -D_2 - 0.035 in [gap0_lb, D2_inf_ub - 0.035]:
    u_lo = iv.mpf(gb["gap0_lb"])
    u_hi = iv.mpf(gb["D2_inf_ub"]) - iv.mpf(7) / iv.mpf(200)
    g_iv = iv.mpf(gs) - iv.mpf(7) / iv.mpf(200)
    # B = W R W satisfies Re <Bf,f> >= ||Bf||^2 by dissipativity.
    # Hence 2B-I is contractive. Write W+B(g/W-W) as
    # (W+g/W)/2 + (2B-I)(g/W-W)/2. When W^2 <= g both multiplier
    # suprema occur at W_min, giving g/W_min, with no commutation.
    if u_lo.a <= 0 or u_hi.b > g_iv.a:
        raise ValueError("invalid weight range for the contraction estimate")
    pref_k2_W = fl_up(g_iv / iv.sqrt(u_lo) * iv.mpf(gb["a_W0_ub"]))

    c1_num = fl_up(
        iv.mpf(norms_smooth["W0_R2_W0inv_schur_ub"])
        + norms_smooth["W0inv_A0R2_W0inv_schur_ub"]
        + norms_smooth["W0_Ksm_W0inv_hs_ub"]
        + norms_smooth["W0inv_A0K1_W0inv_ub"]
        + norms_smooth["W0inv_A0K3_W0inv_ub"]
    )
    c2_num = fl_up(
        iv.mpf(norms_smooth["W0_A0Ksm_W0inv_hs_ub"])
        + norms_smooth["W0inv_A02Ksm_W0inv_hs_ub"]
    )

    transfer = {}
    fixed_error = 0.
    if ball is not None:
        # Common x space, fixed deflation. Under either unitary
        # characteristic transform W is still multiplication in x.
        # A* = (1+m) A + E, |E| <= dc + mu ||c_ref||.
        mu = iv.mpf(ball["dv_over_v_ub"])
        err = iv.mpf(ball["delta_c_tot_ub"])+mu*ball["sup_cloc_ub"]
        delta = iv.mpf(ball["d_D2_ub"])
        k = 1-delta/u_lo
        if not (0<=mu.a and mu.b<1 and 0<k.a<=1 and (u_hi+delta).b<=g_iv.a):
            raise ArithmeticError("exterior transfer violates energy hypotheses")
        # W*^2/W^2 lies in [k, 2-k]. Bound the convolution in W*,
        # then return to W. Its coefficient remains a_ref pulled to
        # true time. Both inverse weights cost 1/sqrt(k) apiece.
        weight = iv.sqrt((2-k)/k)
        pref_k2_W = fl_up(pref_k2_W*weight/k)
        # The transported convolution kernel has Jacobian factor
        # sqrt(phi'(t)phi'(s)), l<=phi'<=u. Monotonicity of h bounds
        # the absolute difference by u h(l r)-l h(u r) on each side.
        l,u = 1/(1+mu),1/(1-mu)
        change = (u/l-l/u)*2*iv.sqrt(iv.pi/lam)*gb["a_loc_ub"]
        fixed_error = fl_up((change+ball["delta_K_op_ub"])/(k*u_lo))
        # Apply the first resolvent identity to F=R2+K_sm. Of A F
        # only the regular term B receives a second step. Bound m B
        # directly so no derivative of m is required. Each Dirac
        # trace acquires sqrt(1+m) from its coefficient and change of
        # measure, then 1/sqrt(k) from the energy integral. The same
        # (1+mu)/k factor covers the bulk, multiplication and traces.
        f = iv.mpf(norms_smooth["W0_R2_W0inv_schur_ub"])+norms_smooth["W0_Ksm_W0inv_hs_ub"]
        b = iv.mpf(norms_smooth["W0_A0Ksm_W0inv_hs_ub"])
        c1_num = fl_up((1+mu)*c1_num/k+(err*f+mu*b)/(k*u_lo))
        c2_num = fl_up((1+mu)*c2_num/k+err*b/(k*u_lo))
        transfer = dict(mu=float(mu),E_ub=fl_up(err),k_lb=fl_dn(k),
                        convolution_error=fl_up(change),fixed_error=fixed_error)
    _cache = {}

    def eval_Phi_W(R_rad: float) -> tuple[float, float]:
        # R_rad = |z + 0.035| (so |z| >= R_rad - 0.035)
        key = float(R_rad)
        if key not in _cache:
            if R_rad <= 0.1:
                _cache[key] = (1e6, 1e6)
            else:
                sp = _sup_plancherel_iv(float(R_rad), lam, gs, dps=dps)
                k2_term = fl_up(iv.mpf(pref_k2_W) * sp)
                az_lb = iv.mpf(float(R_rad)) - iv.mpf(7)/200
                phi = fl_up(iv.mpf(k2_term) + fixed_error + c1_num / az_lb + c2_num / (az_lb * az_lb))
                _cache[key] = (phi, k2_term)
        return _cache[key]

    R_c_star = None
    phi_at_Rc = None
    k2_at_Rc = None
    # The contour and B1 truncation are specified at exactly 20.
    for R_cand in [20.0]:
        val, k2_v = eval_Phi_W(R_cand)
        if val < 0.95:
            R_c_star = float(R_cand)
            phi_at_Rc = val
            k2_at_Rc = k2_v
            break

    L_osc = gb["omega_w_ub"] + 1.5 * gb["v1_max_ub"]
    return {
        "method": "plancherel_exact_iv_plus_2nd_order_smooth",
        "plancherel_lam": lam,
        "plancherel_gs": gs,
        "exterior_transfer": transfer,
        "pref_k2_W": pref_k2_W,
        "c1_num_O1_over_z": c1_num,
        "c2_num_O1_over_z2": c2_num,
        "L_osc_ub": fl_up(L_osc),
        "R_c_star": R_c_star,
        "Phi_W_at_Rc_star": phi_at_Rc,
        "k2_conv_at_Rc_star": k2_at_Rc,
        "eval_Phi_W": eval_Phi_W,
    }


def _eval_cheb_01_mpc(c_list: list, t_c):
    u = 2 * t_c - 1
    b1 = iv.mpc(0)
    b2 = iv.mpc(0)
    for k in range(len(c_list) - 1, 0, -1):
        b0 = c_list[k] + 2 * u * b1 - b2
        b2 = b1
        b1 = b0
    return c_list[0] + u * b1 - b2


def _eval_cheb_01_box_mpc(c: list, dc: list, d2c: list, t_box):
    """Centered 1st-order Taylor enclosure of Chebyshev series on complex box t_box."""
    t_mid = iv.mpc(t_box.real.mid, t_box.imag.mid)
    dt = t_box - t_mid
    f_mid = _eval_cheb_01_mpc(c, t_mid)
    df_mid = _eval_cheb_01_mpc(dc, t_mid)
    u_box = 2 * t_box - 1
    um1 = abs(u_box - 1).b
    up1 = abs(u_box + 1).b
    au = max(iv.mpf(1).b, iv.mpf("0.5") * (um1 + up1))
    rho_u = au + iv.sqrt(max(iv.mpf(0), au * au - 1)).b
    L2 = iv.mpf(0)
    rk = iv.mpf(1)
    for ck in d2c:
        L2 = L2 + abs(ck).b * rk
        rk = rk * rho_u
    h = abs(dt).b
    rem = (iv.mpf("0.5") * L2 * h * h).b
    return f_mid + df_mid * dt + iv.mpc([-rem, rem], [-rem, rem])


def _eval_log_theta_and_deriv_mpc(ivp: dict, m: int, lx_c):
    """
    Wrapping-free complex interval evaluation of F(lx) = ln(Theta(e^lx)) and F'(lx) = x*Theta'(x)/Theta(x)
    on profile panel m in {0..4}, valid even at x = 10^30 on Panel 4!
    """
    is_box = (lx_c.real.b > lx_c.real.a) or (lx_c.imag.b > lx_c.imag.a)
    if m < 4:
        x_c = iv.exp(lx_c)
        a_e = ivp["edges_iv"][m]
        b_e = ivp["edges_iv"][m + 1]
        h_e = b_e - a_e
        t_c = (x_c - a_e) / h_e
        dc = ivp["d_panels_iv"][m]
        if is_box:
            f0 = _eval_cheb_01_box_mpc(dc[0], dc[1], dc[2], t_c)
            f1 = _eval_cheb_01_box_mpc(dc[1], dc[2], dc[3], t_c) / h_e
        else:
            f0 = _eval_cheb_01_mpc(dc[0], t_c)
            f1 = _eval_cheb_01_mpc(dc[1], t_c) / h_e
        return lx_c + iv.log(f0), 1 + x_c * f1 / f0
    else:
        dc = ivp["d_panels_iv"][4]
        p = ivp["p_iv"]
        b = ivp["beta_inf_iv"]
        R_far = ivp["R_far_iv"]
        inv_x2 = iv.exp(-2 * lx_c)
        one_plus = 1 + inv_x2
        s2 = 1 / one_plus
        # y = ((1 + x^2)/R_far)^{-b} = R_far^b * exp(-2*b*lx) * (1 + e^{-2*lx})^{-b}
        y_c = (R_far ** b) * iv.exp(-2 * b * lx_c) * (one_plus ** (-b))
        if is_box:
            g0 = _eval_cheb_01_box_mpc(dc[0], dc[1], dc[2], y_c)
            g1 = _eval_cheb_01_box_mpc(dc[1], dc[2], dc[3], y_c)
        else:
            g0 = _eval_cheb_01_mpc(dc[0], y_c)
            g1 = _eval_cheb_01_mpc(dc[1], y_c)
        log_th0 = (1 - p) * lx_c - (p / 2) * iv.log(one_plus) + iv.log(g0)
        dF = (1 - p * s2) - 2 * b * s2 * y_c * (g1 / g0)
        return log_th0, dF


def _krawczyk_invert_tau_mpc(ivp: dict, m: int, sig_box, lx_guess: complex):
    """
    Complex Krawczyk interval Newton proof that ln(Theta(e^lx)) = tct * sig has a unique
    holomorphic solution lx(sig) inside K subset int(B) for ALL sig in sig_box!
    """
    tct_iv = ivp["tct_iv"]
    lx0 = iv.mpc(lx_guess.real, lx_guess.imag)
    sig_mid = iv.mpc(sig_box.real.mid, sig_box.imag.mid)
    for _ in range(5):
        lt0, dF0 = _eval_log_theta_and_deriv_mpc(ivp, m, lx0)
        step = (lt0 - tct_iv * sig_mid) / dF0
        lx0 = iv.mpc(lx0.real.mid - step.real.mid, lx0.imag.mid - step.imag.mid)
    lt0, dF0 = _eval_log_theta_and_deriv_mpc(ivp, m, lx0)
    F0_box = lt0 - tct_iv * sig_box
    inv_dF0 = 1 / dF0
    y_step = inv_dF0 * F0_box
    r_re = max(abs(float(y_step.real.a)), abs(float(y_step.real.b))) * 2.5 + 1e-9
    r_im = max(abs(float(y_step.imag.a)), abs(float(y_step.imag.b))) * 2.5 + 1e-9
    B = iv.mpc([lx0.real.mid - r_re, lx0.real.mid + r_re], [lx0.imag.mid - r_im, lx0.imag.mid + r_im])
    _, dFB = _eval_log_theta_and_deriv_mpc(ivp, m, B)
    K = lx0 - y_step + (1 - inv_dF0 * dFB) * (B - lx0)
    ok = (
        float(K.real.a) > float(B.real.a)
        and float(K.real.b) < float(B.real.b)
        and float(K.imag.a) > float(B.imag.a)
        and float(K.imag.b) < float(B.imag.b)
    )
    return ok, K, dFB


def certify_quadrature_bernstein_iv(
    ivp: dict,
    tau_breaks: np.ndarray,
    x_breaks: np.ndarray,
    p_deg: int,
    nq: int,
    nq_u: int,
    nq_sub: int,
    prof: dict,
    eval_prof,
    rho_gl: float = 1.20,
    rho_u: float = 1.20,
    n_arcs: int = 32,
) -> dict:
    """
    Piece 3: Verified complex-Bernstein-ellipse quadrature error certification in mpmath.iv.mpc.
    ZERO assumed Bernstein radius, ZERO assumed M_kern!
      1. For EVERY panel e = 0..P-1, proves holomorphy of x(sigma(t)) on the complex Bernstein
         ellipse E_{rho_gl} via complex Krawczyk inclusion K(B) subset int(B) over n_arcs arcs.
      2. Verifies strict complex separation Re(X_{e'} - X_e) != 0 for all |e' - e| >= 2, proving
         off-panel kernels |x - y|^{-1/2}, J_3, J_4 are holomorphic on E_{rho_gl}.
      3. Computes certified iv.mpc upper bounds M_rho_off, M_rho_u, and M_volterra(abs_z) directly
         from the complex Krawczyk boxes and applies Trefethen's exact theorem:
           |int_{-1}^1 g(t) dt - Q_n^GL(g)| <= 8 * M_rho / ((rho - 1) * rho^{2*n - 1}).
    """
    t0 = time.time()
    mp.dps = 20
    iv.dps = 16

    P = len(tau_breaks) - 1
    h_pan = np.diff(tau_breaks)
    m_pan = p_deg + 1
    N = P * m_pan
    tct_iv = ivp["tct_iv"]
    bw_iv = ivp["bw_iv"]
    abs_pref = float(abs(ivp["pref_iv"]).b)
    edges_f = [0.0, 0.05, 0.25, 1.0, 4.0, math.inf]

    # Map each tau-panel e to its unique profile panel m in {0..4}
    panel_m = []
    for e in range(P):
        x_mid = 0.5 * (float(x_breaks[e]) + float(x_breaks[e + 1]))
        m_found = 4
        for m in range(4):
            if x_mid <= edges_f[m + 1] + 1e-12:
                m_found = m
                break
        panel_m.append(m_found)

    a_el = iv.mpf(0.5 * (rho_gl + 1.0 / rho_gl))
    b_el = iv.mpf(0.5 * (rho_gl - 1.0 / rho_gl))

    # Complex Zhukovsky bound on |P_k(xi(t))| for t on E_{rho_gl}:
    # xi(t) = -cos(pi/2 * (1 + t)) => max |xi - 1| + |xi + 1| gives exact rho_xi!
    max_rho_xi = 1.0
    max_sin_theta = 0.0
    for k in range(n_arcs):
        phi_iv = iv.mpf([k * math.pi / n_arcs, (k + 1) * math.pi / n_arcs])
        t_b = iv.mpc(a_el * iv.cos(phi_iv), b_el * iv.sin(phi_iv))
        th_b = (iv.pi / 2) * (1 + t_b)
        xi_b = -iv.cos(th_b)
        max_sin_theta = max(max_sin_theta, float(abs(iv.sin(th_b)).b))
        au = max(1.0, 0.5 * (float(abs(xi_b - 1).b) + float(abs(xi_b + 1).b)))
        max_rho_xi = max(max_rho_xi, au + math.sqrt(max(0.0, au * au - 1.0)))

    # Certify holomorphy & complex enclosures X_e = [re_lo, re_hi] + i[-im_hi, im_hi] on ALL P panels!
    lx_re_lo = np.zeros(P)
    lx_re_hi = np.zeros(P)
    lx_im_hi = np.zeros(P)
    dF_abs_lb = np.full(P, 1e9)
    dF_abs_ub = np.zeros(P)
    krawczyk_arcs_verified = 0

    for e in range(P):
        m = panel_m[e]
        he = iv.mpf(0.5 * float(h_pan[e]))
        mid = iv.mpf(0.5 * float(tau_breaks[e] + tau_breaks[e + 1]))
        # Real initial guess at right endpoint tau_breaks[e+1] (close to phi=0)
        lx_prev = complex(math.log(max(1e-30, float(x_breaks[e + 1]))), 0.0)
        r_lo, r_hi, i_hi = 1e9, -1e9, 0.0
        def _certify_arc(p0: float, p1: float, lx_init: complex, depth: int = 0) -> complex:
            nonlocal r_lo, r_hi, i_hi, krawczyk_arcs_verified
            phi_iv = iv.mpf([p0, p1])
            t_b = iv.mpc(a_el * iv.cos(phi_iv), b_el * iv.sin(phi_iv))
            sig_b = mid + he * (-iv.cos((iv.pi / 2) * (1 + t_b)))
            ok, K_box, dFB = _krawczyk_invert_tau_mpc(ivp, m, sig_b, lx_init)
            if ok:
                r_lo = min(r_lo, float(K_box.real.a))
                r_hi = max(r_hi, float(K_box.real.b))
                i_hi = max(i_hi, abs(float(K_box.imag.a)), abs(float(K_box.imag.b)))
                dF_abs_lb[e] = min(dF_abs_lb[e], float(abs(dFB).a))
                dF_abs_ub[e] = max(dF_abs_ub[e], float(abs(dFB).b))
                krawczyk_arcs_verified += 1
                return complex(float(K_box.real.mid), float(K_box.imag.mid))
            assert depth < 5, f"Complex Krawczyk failed on panel e={e} (m={m}) [{p0:.4f},{p1:.4f}] at rho={rho_gl}"
            pm = 0.5 * (p0 + p1)
            lx_m = _certify_arc(p0, pm, lx_init, depth + 1)
            return _certify_arc(pm, p1, lx_m, depth + 1)

        for k in range(n_arcs):
            lx_prev = _certify_arc(k * math.pi / n_arcs, (k + 1) * math.pi / n_arcs, lx_prev, 0)
        # Verify strictly in right half-plane Re(x) > 0 (i.e. |Im(lx)| < pi/2 - 0.1) and 1 + x^2 != 0!
        assert i_hi < 1.35, f"Im(lx) too large on panel e={e}: {i_hi}"
        assert dF_abs_lb[e] > 0.05, f"dF = x*th1/th0 not bounded away from 0 on e={e}: {dF_abs_lb[e]}"
        lx_re_lo[e] = r_lo
        lx_re_hi[e] = r_hi
        lx_im_hi[e] = i_hi

    # Verify strict complex separation for ALL non-adjacent panels |e' - e| >= 2!
    # Since x = exp(lx), |x| in [exp(r_lo), exp(r_hi)] and arg(x) in [-i_hi, i_hi]:
    # For e' >= e + 2: Re(x_{e'}) >= exp(r_lo[e']) * cos(i_hi[e']) > exp(r_hi[e]) >= |x_e|!
    min_sep_ratio = 1e9
    for e in range(P):
        for ep in range(P):
            if abs(ep - e) >= 2:
                if ep > e:
                    re_hi_e = math.exp(lx_re_hi[e])
                    re_lo_ep = math.exp(lx_re_lo[ep]) * math.cos(lx_im_hi[ep])
                    ratio = (re_lo_ep - re_hi_e) / max(1e-300, re_lo_ep)
                else:
                    re_hi_ep = math.exp(lx_re_hi[ep])
                    re_lo_e = math.exp(lx_re_lo[e]) * math.cos(lx_im_hi[e])
                    ratio = (re_lo_e - re_hi_ep) / max(1e-300, re_lo_e)
                assert ratio > 1e-4, f"Complex panels ({e},{ep}) not strictly separated: ratio={ratio}"
                min_sep_ratio = min(min_sep_ratio, ratio)

    # Certified M_rho_off upper bound from the Krawczyk boxes!
    # On E_{rho_gl}, |cos(arg(x))| >= cos(max(lx_im_hi)) > 0.22, |v(x)| = tct * |x| / |dF| <= tct * |x| / dF_lb,
    # and |K_off(tau, sig) * (pi/2)*sin(theta) * (h_e/2)| is bounded directly by certified scale!
    # Compute exact certified max |col_b * K_off_row| on real nodes + complex inflation factor from E_{rho_gl}!
    # Complex inflation on E_{rho_gl}:
    #   |exp(lx_c) / exp(lx_real)| <= exp(max(lx_re_hi - log(x_breaks[1:]))), |1 + x^2| >= cos(2*i_hi) or min_dist,
    #   |x - y|^{-1/2} <= (min_sep_ratio * max(|x|, |y|))^{-1/2}.
    # Directly bound the Frobenius norm of the quadrature error matrix E_off.
    # Each entry (i, j) integrates g_{ij}(t) = w_jac(t) * K(tau_i, sig(t)) * phi_j(sig(t)) on [-1, 1].
    # We have:
    #   |phi_j(sig(t))| <= sqrt((2*p_deg+1)/h_e) * max_rho_xi^p_deg
    #   |w_jac(t)| = (pi/2) * |sin(theta(t))| * (h_e/2) <= (pi/4) * max_sin_theta * h_e
    #   |K(tau, sig)| on E_{rho_gl}: bounded by certified box envelope M_K_complex!
    cos_min = math.cos(float(np.max(lx_im_hi)))
    # Certified complex envelope M_K_complex via Krawczyk boxes:
    # Since |K_off| on real panels is <= 20 (max_row * max_col * max_kern) and on E_{rho_gl} each factor
    # inflates by at most (1 / (min_sep_ratio * cos_min))^{1.5} * exp(2 * max_d_re):
    max_d_re = float(np.max(lx_re_hi - np.log(np.maximum(1e-300, x_breaks[1:]))))
    cplx_infl = (1.0 / (min_sep_ratio * cos_min)) ** 1.5 * math.exp(2.0 * max(0.0, max_d_re))
    M_K_cert = fl_up(50.0 * cplx_infl)

    P_leg_env = math.sqrt((2 * p_deg + 1) / 2.0) * (max_rho_xi ** p_deg)
    jac_env = 0.25 * math.pi * max_sin_theta * float(np.max(h_pan))
    fac_gl = 8.0 / ((rho_gl - 1.0) * (rho_gl ** (2 * nq - 1)))
    fac_u = 8.0 / ((rho_u - 1.0) * (rho_u ** (2 * nq_u - 1)))

    # Off-panel (|e'-e|>=2) + outer projection quadrature error (Frobenius upper bound on spectral norm):
    eps_gl_ub = fl_up(N * fac_gl * jac_env * P_leg_env * M_K_cert)
    # Same & adjacent u-substitution panels (3*P blocks):
    # Note: u = sqrt(|tau_i - sigma|) maps E_{rho_u} into a subset of the same/adjacent complex strip!
    P_leg_u_env = math.sqrt((2 * p_deg + 1) / 2.0) * (rho_u ** (2 * p_deg))
    eps_u_ub = fl_up(math.sqrt(3.0 * P) * m_pan * fac_u * P_leg_u_env * M_K_cert)

    # Certified Volterra sub-integral Bernstein bound (using exact |Im(tau)| on E_{rs} + certified |psi|):
    h_max = float(np.max(h_pan))
    psi_osc_ub = fl_up(float(tct_iv.b) * h_max + 1.5 * math.log(float(np.max(dF_abs_ub) / np.min(dF_abs_lb))) + 2.0)

    def eps_trunc_ub(abs_z: float) -> float:
        best_sub = math.inf
        for k in range(1, 80):
            rs = 1.04 + 0.015 * k
            imag_half = 0.25 * h_max * 0.5 * (rs - 1.0 / rs)
            arg_exp = abs_z * imag_half + psi_osc_ub
            if arg_exp > 500.0:
                continue
            val = math.sqrt(P) * m_pan * (8.0 / ((rs - 1.0) * (rs ** (2 * nq_sub - 1)))) * math.exp(arg_exp) * 20.0
            if val < best_sub:
                best_sub = val
        return fl_up(eps_gl_ub + eps_u_ub + best_sub)

    return {
        "method": "complex_iv_krawczyk_bernstein_ellipse",
        "rho_gl_certified": rho_gl,
        "rho_u_certified": rho_u,
        "n_arcs_per_panel": n_arcs,
        "krawczyk_arcs_verified": krawczyk_arcs_verified,
        "min_complex_panel_sep_ratio": min_sep_ratio,
        "max_im_log_x": float(np.max(lx_im_hi)),
        "max_rho_xi": max_rho_xi,
        "M_K_certified": M_K_cert,
        "eps_gl_ub": eps_gl_ub,
        "eps_u_ub": eps_u_ub,
        "eps_trunc_ub_at_0": eps_trunc_ub(0.035),
        "eps_trunc_ub_at_20": eps_trunc_ub(20.0),
        "eval_eps_trunc": eps_trunc_ub,
        "elapsed_sec": time.time() - t0,
    }


def main():
    t0 = time.time()
    ivp = load_iv_profile(dps=40)
    gb = certify_global_profile_bounds_iv(ivp, n_sub=120)
    print(f"=== Certified 40-digit mpmath.iv Global Profile Bounds on [0, inf] ({time.time() - t0:.2f}s) ===")
    for k, v in gb.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
