#!/usr/bin/env python3
"""Finite N=400 comparison at alpha = 1/4, conditional on (G).

The nodewise ODE jets use a velocity reconstructed from a polynomial ratio.
Their agreement with the integral velocity through two derivatives, including
all panel join errors in the transfer budgets, is an assumption. The budgets
must also cover additive errors between the decimal reference jets and the
assembled binary64 matrices, including the fixed deflation subtraction.
It proves neither (G) nor a continuum spectral statement.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

if not __debug__:
    raise RuntimeError("Interval certificate must run without Python -O")

import numpy as np
from mpmath import iv, mp
from scipy.linalg import cholesky, eig, eigh, solve_triangular, svd
from scipy.special import roots_jacobi, roots_legendre

OUT_DIR = Path(__file__).resolve().parent

CAP_JSON = Path(__file__).resolve().parent.parent / "certs/a025_multipanel_cap.json"
STEP1_MP_JSON = Path(__file__).resolve().parent / "step1_multipanel_newton50.json"
STEP1_N96_JSON = Path(__file__).resolve().parent / "step1_hp_newton.json"
STEP3_W2_JSON = Path(__file__).resolve().parent.parent / "certs/step3_dwr_iv_cert.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hqsw_interval import decode, encode, hi, lo, lower, upper
from a025_center import certified_center_strs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_beta import (
    build_weighted_L2_multipanel,
    gll_nodes_weights_diff,
    lagrange_eval_matrix,
    load_step1_profile,
    make_panel_breaks,
)
from step3_dwr_iv_cert import rump_verified_max_eig_sym, rump_verified_op_norm


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mp_to_iv(val, pad_str: str = "1e-55") -> iv.mpf:
    pad = mp.mpf(pad_str)
    return iv.mpf([val - pad, val + pad])


def eval_cheb_01_iv(coeffs_iv: list[iv.mpf], y_iv: iv.mpf) -> iv.mpf:
    """Clenshaw evaluation of sum c_k T_k(2y - 1) in mpmath.iv."""
    u = 2 * y_iv - 1
    b1 = iv.mpf(0)
    b2 = iv.mpf(0)
    for k in range(len(coeffs_iv) - 1, 0, -1):
        b0 = coeffs_iv[k] + 2 * u * b1 - b2
        b2 = b1
        b1 = b0
    return coeffs_iv[0] + u * b1 - b2


def f_bar_env_panel_l1_ub(a_panels_iv, edges_iv, q0, gfar_inf_ub):
    """
    Rigorous upper bound on sup_{x >= 0} |f_bar(x)| * (1 + x^2)^q0 over the 4 finite panels,
    combined (max) with the far-panel bound gfar_inf_ub.

    Justification. On finite panel m, x = a_m + (b_m - a_m) t with t in [0, 1] and
    f_bar(x) = sum_k c_k T_k(2t - 1). For t in [0, 1], u = 2t - 1 lies in [-1, 1], and
    T_k(u) = cos(k arccos u), so |T_k(u)| <= 1 for every k >= 0 and every such u. Hence
    |f_bar(x)| <= sum_k |c_k| uniformly on the panel (each c_k enclosed by an iv.mpf, and
    abs/sum evaluated in outward-rounded interval arithmetic). The weight (1 + x^2)^q0 with
    q0 > 0 is nondecreasing on x >= 0 (all panels have a_m >= 0), so its max on panel m is
    attained at the right edge b_m, enclosed as (1 + b_m^2)^q0 in interval arithmetic.
    The product of the two upper bounds bounds the weighted envelope on the panel.
    """
    assert lower(q0) > 0
    vals = []
    for m in range(4):
        assert lower(edges_iv[m]) >= 0
        S_m = sum((abs(c) for c in a_panels_iv[m]), iv.mpf(0))
        b_m = edges_iv[m + 1]
        vals.append(upper(S_m * (iv.mpf(1) + b_m * b_m) ** q0))
    return max(max(vals), upper(gfar_inf_ub))


def f_bar_env_clenshaw_subbox_ub(a_panels_iv, edges_iv, q0, gfar_inf_ub, nsub=8):
    """Previous method: interval Clenshaw on nsub subboxes per finite panel (rigorous but loose
    at z_bar_exact). Kept for the regression test and for comparison only."""
    vals = []
    for m in range(4):
        a_e, b_e = edges_iv[m], edges_iv[m + 1]
        for s_idx in range(nsub):
            ta = iv.mpf(s_idx) / nsub
            tb = iv.mpf(s_idx + 1) / nsub
            t_box = iv.mpf([lower(ta), upper(tb)])
            x_box = a_e + (b_e - a_e) * t_box
            f_box = eval_cheb_01_iv(a_panels_iv[m], t_box)
            w_box = (iv.mpf(1) + x_box * x_box) ** q0
            vals.append(upper(abs(f_box) * w_box))
    return max(max(vals), upper(gfar_inf_ub))


def f_bar_env_adaptive_clenshaw_ub(a_panels_iv, edges_iv, q0, gfar_inf_ub, rel=1e-2, max_bisections=100000):
    """
    Rigorous upper bound on sup |f_bar(x)| * (1 + x^2)^q0 over the 4 finite panels (max with the
    far-panel bound gfar_inf_ub), by adaptive bisection of interval-Clenshaw boxes.

    Each panel's t-range [0, 1] starts as 8 boxes with exact dyadic endpoints; at every step the
    box with the largest outward-rounded enclosure upper(|f_bar(t_box)| * (1 + x_box^2)^q0) is
    bisected (exact dyadic midpoint). The boxes of each panel always partition [0, 1], so the
    maximum enclosure over the current boxes is a rigorous upper bound at every step, whatever
    the stopping point. Stopping (for efficiency only, not for rigour): when that maximum is
    within a factor (1 + rel) of the best point-evaluation lower bound seen, or after
    max_bisections bisections.
    Returns (upper_bound, bisections, n_boxes).
    """
    import heapq

    def enc_ub(m, t_lo, t_hi):
        a_e, b_e = edges_iv[m], edges_iv[m + 1]
        t_box = iv.mpf([t_lo, t_hi])
        x_box = a_e + (b_e - a_e) * t_box
        return upper(abs(eval_cheb_01_iv(a_panels_iv[m], t_box)) * (iv.mpf(1) + x_box * x_box) ** q0)

    def pt_lb(m, t_lo, t_hi):
        a_e, b_e = edges_iv[m], edges_iv[m + 1]
        t_m = iv.mpf((t_lo + t_hi) / 2)
        x_m = a_e + (b_e - a_e) * t_m
        return lower(abs(eval_cheb_01_iv(a_panels_iv[m], t_m)) * (iv.mpf(1) + x_m * x_m) ** q0)

    heap = []
    best_lb = mp.mpf(0)
    for m in range(4):
        for s_idx in range(8):
            t_lo = mp.mpf(s_idx) / 8
            t_hi = mp.mpf(s_idx + 1) / 8
            heapq.heappush(heap, (-enc_ub(m, t_lo, t_hi), m, t_lo, t_hi))
            best_lb = max(best_lb, pt_lb(m, t_lo, t_hi))
    n_bis = 0
    while n_bis < max_bisections:
        neg_ub, m, t_lo, t_hi = heap[0]
        if -neg_ub <= (1 + rel) * best_lb:
            break
        heapq.heappop(heap)
        t_mid = (t_lo + t_hi) / 2
        assert t_lo < t_mid < t_hi
        for lo_b, hi_b in ((t_lo, t_mid), (t_mid, t_hi)):
            heapq.heappush(heap, (-enc_ub(m, lo_b, hi_b), m, lo_b, hi_b))
            best_lb = max(best_lb, pt_lb(m, lo_b, hi_b))
        n_bis += 1
    return max(-heap[0][0], upper(gfar_inf_ub)), n_bis, len(heap)


def cheb_deriv_coeffs_01_iv(c: list[iv.mpf]) -> list[iv.mpf]:
    """Derivative of sum c_k T_k(2y - 1) w.r.t. y in [0, 1] in mpmath.iv."""
    n = len(c) - 1
    d = [iv.mpf(0)] * (n + 1)
    if n >= 1:
        d[n - 1] = 2 * iv.mpf(n) * c[n]
    for k in range(n - 2, -1, -1):
        d[k] = d[k + 2] + 2 * iv.mpf(k + 1) * c[k + 1]
    d[0] = d[0] / 2
    return [2 * v for v in d]


def eval_5panel_jet_iv(
    a_panels_iv: list[list[iv.mpf]],
    a_panels_d_iv: list[list[list[iv.mpf]]],
    edges_iv: list[iv.mpf],
    p_iv: iv.mpf,
    b_iv: iv.mpf,
    tct_iv: iv.mpf,
    x_iv: iv.mpf,
) -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf, iv.mpf, iv.mpf, iv.mpf]:
    """
    Evaluate (f, v0, v1, v2, th1, th2, th3) of the 5-panel center z_bar at x_iv > 0
    in 60-digit mpmath.iv using exact 5th-order Taylor jets.
    """
    # Locate panel
    x_hi = hi(x_iv)
    x_lo = lo(x_iv)
    # All quadrature nodes x_q are strictly interior to one of the 5 panels (never on edges 0.05, 0.25, 1, 4)
    pm = 4
    for m in range(4):
        if x_hi < lo(edges_iv[m + 1]):
            pm = m
            break
    if pm < 4:
        assert x_lo > hi(edges_iv[pm]) or pm == 0

    def jet_mul(A, B):
        out = []
        for i in range(6):
            s = iv.mpf(0)
            for j in range(i + 1):
                s += A[j] * B[i - j]
            out.append(s)
        return out

    if pm < 4:
        a_e = edges_iv[pm]
        b_e = edges_iv[pm + 1]
        h_e = b_e - a_e
        inv_h = iv.mpf(1) / h_e
        t = (x_iv - a_e) * inv_h
        # f(x+e) = sum_{k=0}^5 (f^{(k)}(x) / k!) e^k, where f^{(k)}(x) = inv_h^k * (d^k f / dt^k)
        f_jet = []
        fact = iv.mpf(1)
        inv_hk = iv.mpf(1)
        for k in range(6):
            if k > 0:
                fact *= k
                inv_hk *= inv_h
            val_k = eval_cheb_01_iv(a_panels_d_iv[pm][k], t)
            f_jet.append(val_k * inv_hk / fact)
    else:
        # Far-field panel [4, inf): R = 17, y = ((1+x^2)/17)^(-b), f = (1+x^2)^(-p/2) * g(y)
        R_iv = iv.mpf(17)
        r2 = iv.mpf(1) + x_iv * x_iv
        inv_r2 = iv.mpf(1) / r2
        y0 = (r2 / R_iv) ** (-b_iv)

        def jet_pow_r2(exp_iv):
            u = [iv.mpf(0), 2 * x_iv * inv_r2, inv_r2, iv.mpf(0), iv.mpf(0), iv.mpf(0)]
            base = r2 ** exp_iv
            out = [iv.mpf(1)] + [iv.mpf(0)] * 5
            uk = [iv.mpf(1)] + [iv.mpf(0)] * 5
            coeff = iv.mpf(1)
            for k in range(1, 6):
                coeff = coeff * (exp_iv - (k - 1)) / k
                uk = jet_mul(uk, u)
                for m_i in range(6):
                    out[m_i] = out[m_i] + coeff * uk[m_i]
            return [base * out[m_i] for m_i in range(6)]

        R_b = R_iv ** b_iv
        y_jet = [R_b * v for v in jet_pow_r2(-b_iv)]
        dy = [iv.mpf(0)] + y_jet[1:]

        g_vals = [eval_cheb_01_iv(a_panels_d_iv[4][k], y0) for k in range(6)]
        g_jet = [g_vals[0]] + [iv.mpf(0)] * 5
        dyk = [iv.mpf(1)] + [iv.mpf(0)] * 5
        inv_fact = iv.mpf(1)
        for k in range(1, 6):
            inv_fact = inv_fact / k
            dyk = jet_mul(dyk, dy)
            fac = g_vals[k] * inv_fact
            for m_i in range(6):
                g_jet[m_i] = g_jet[m_i] + fac * dyk[m_i]
        f_jet = jet_mul(jet_pow_r2(-p_iv / 2), g_jet)

    # Theta = (x + e) * f(x + e)
    x_jet = [x_iv, iv.mpf(1), iv.mpf(0), iv.mpf(0), iv.mpf(0), iv.mpf(0)]
    Th_jet = jet_mul(x_jet, f_jet)
    th0 = Th_jet[0]
    th1 = Th_jet[1]
    th2 = 2 * Th_jet[2]
    th3 = 6 * Th_jet[3]

    dTh = [Th_jet[1], 2 * Th_jet[2], 3 * Th_jet[3]]
    inv0 = iv.mpf(1) / dTh[0]
    v0 = tct_iv * th0 * inv0
    v1 = (tct_iv * Th_jet[1] - v0 * dTh[1]) * inv0
    v2 = 2 * (tct_iv * Th_jet[2] - v1 * dTh[1] - v0 * dTh[2]) * inv0
    return f_jet[0], v0, v1, v2, th1, th2, th3


def eval_n96_jet_iv(
    a_d_iv: list[list[iv.mpf]],
    p_iv: iv.mpf,
    b_iv: iv.mpf,
    tct_iv: iv.mpf,
    x_iv: iv.mpf,
) -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf, iv.mpf, iv.mpf, iv.mpf]:
    """Evaluate (f, v0, v1, v2, th1, th2, th3) of the N=96 reference profile in 60-digit mpmath.iv."""
    r2 = iv.mpf(1) + x_iv * x_iv
    inv_r2 = iv.mpf(1) / r2
    y0 = r2 ** (-b_iv)

    def jet_mul(A, B):
        out = []
        for i in range(6):
            s = iv.mpf(0)
            for j in range(i + 1):
                s += A[j] * B[i - j]
            out.append(s)
        return out

    def jet_pow_r2(exp_iv):
        u = [iv.mpf(0), 2 * x_iv * inv_r2, inv_r2, iv.mpf(0), iv.mpf(0), iv.mpf(0)]
        base = r2 ** exp_iv
        out = [iv.mpf(1)] + [iv.mpf(0)] * 5
        uk = [iv.mpf(1)] + [iv.mpf(0)] * 5
        coeff = iv.mpf(1)
        for k in range(1, 6):
            coeff = coeff * (exp_iv - (k - 1)) / k
            uk = jet_mul(uk, u)
            for m_i in range(6):
                out[m_i] = out[m_i] + coeff * uk[m_i]
        return [base * out[m_i] for m_i in range(6)]

    y_jet = jet_pow_r2(-b_iv)
    dy = [iv.mpf(0)] + y_jet[1:]
    g_vals = [eval_cheb_01_iv(a_d_iv[k], y0) for k in range(6)]
    g_jet = [g_vals[0]] + [iv.mpf(0)] * 5
    dyk = [iv.mpf(1)] + [iv.mpf(0)] * 5
    inv_fact = iv.mpf(1)
    for k in range(1, 6):
        inv_fact = inv_fact / k
        dyk = jet_mul(dyk, dy)
        fac = g_vals[k] * inv_fact
        for m_i in range(6):
            g_jet[m_i] = g_jet[m_i] + fac * dyk[m_i]
    f_jet = jet_mul(jet_pow_r2(-p_iv / 2), g_jet)
    x_jet = [x_iv, iv.mpf(1), iv.mpf(0), iv.mpf(0), iv.mpf(0), iv.mpf(0)]
    Th_jet = jet_mul(x_jet, f_jet)
    th0 = Th_jet[0]
    th1 = Th_jet[1]
    th2 = 2 * Th_jet[2]
    th3 = 6 * Th_jet[3]
    dTh = [Th_jet[1], 2 * Th_jet[2], 3 * Th_jet[3]]
    inv0 = iv.mpf(1) / dTh[0]
    v0 = tct_iv * th0 * inv0
    v1 = (tct_iv * Th_jet[1] - v0 * dTh[1]) * inv0
    v2 = 2 * (tct_iv * Th_jet[2] - v1 * dTh[1] - v0 * dTh[2]) * inv0
    return f_jet[0], v0, v1, v2, th1, th2, th3


def build_profile_independent_galerkin_blocks(
    beta_w: float = 1.24,
    P: int = 20,
    p_deg: int = 20,
    L_map: float = 2.0,
    x_max: float = 2e4,
    nq_panel: int = 24,
    nq_sing: int = 24,
):
    """
    Extract the EXACT profile-independent Galerkin operator blocks matching scan_beta.py:
      - x_all, s_all, ws_all (Q = 480 nodes)
      - w_mass_all = L_map * ws_all  (so E_global^T diag(w_mass_all) E_global = G = R^T R)
      - R (Cholesky of G), with ||R^{-T} E_global^T diag(w_mass_all^{1/2})||_2 = 1 identically!
      - Adv_mat_Rinv = diag(w_mass^{1/2} / L_map) * [-(1-s)((1-s)dE/ds - E) * x_q] R^{-1}
        so A0_adv(dv) = R^{-T} E^T diag(w_mass^{1/2}) * diag(dv/x) * Adv_mat_Rinv
      - E1_Rinv, Ug2_raw_Rinv, Ue1_raw_Rinv, Ue0_raw_Rinv (pre-multiplied by
        w_mass^{1/2} * (1+x^2)^{beta_w/2} / (1-s), so K_nl(dpsi) has operator norm <=
        ||diag(dpsi_q) * Block_Rinv||_2!).
    """
    N = P * p_deg
    s_breaks = make_panel_breaks(P, L_map=L_map, x_max=x_max)
    tau_gll, _, D_gll, V_gll = gll_nodes_weights_diff(p_deg)
    t_gl, w_gl = roots_legendre(nq_panel)
    E_gl = lagrange_eval_matrix(tau_gll, V_gll, t_gl)
    dE_gl = E_gl @ D_gll
    M_ref = (E_gl.T * w_gl) @ E_gl

    def panel_dofs(e: int):
        if e == 0:
            return np.arange(1, p_deg + 1), np.arange(0, p_deg)
        loc = np.arange(0, p_deg + 1)
        return loc, e * p_deg - 1 + loc

    Q = P * nq_panel
    G = np.zeros((N, N), dtype=np.float64)
    s_all = np.zeros(Q, dtype=np.float64)
    x_all = np.zeros(Q, dtype=np.float64)
    ws_all = np.zeros(Q, dtype=np.float64)
    panel_of_q = np.zeros(Q, dtype=np.int32)
    Adv_Q = np.zeros((Q, N), dtype=np.float64)

    for e in range(P):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        he = 0.5 * (b_e - a_e)
        se = a_e + he * (1.0 + t_gl)
        we = he * w_gl
        xe = L_map * se / (1.0 - se)
        sl = slice(e * nq_panel, (e + 1) * nq_panel)
        s_all[sl] = se
        x_all[sl] = xe
        ws_all[sl] = we
        panel_of_q[sl] = e

        loc, glob = panel_dofs(e)
        G[np.ix_(glob, glob)] += L_map * he * M_ref[np.ix_(loc, loc)]

        E_loc = E_gl[:, loc]
        dE_ds_loc = dE_gl[:, loc] / he
        # In scan_beta.py: A0_e += (E_loc.T * we) @ (-v0 * (1-se) * ((1-se)*dE_ds - E))
        # Write we * (-v0) = (L_map * we) * (v0 / xe) * (-xe / L_map)!
        Adv_Q[sl, glob] = (-(xe / L_map) * (1.0 - se))[:, None] * ((1.0 - se)[:, None] * dE_ds_loc - E_loc)

    R = cholesky(G, lower=False)
    w_mass = L_map * ws_all
    sq_w_mass = np.sqrt(w_mass)

    # Exact antiderivatives g2, eta1, eta0 (verbatim from scan_beta.py)
    def F_w(sv: np.ndarray) -> np.ndarray:
        return (((1.0 - sv) / L_map) ** 2 + sv * sv) ** (-0.5 * beta_w)

    def g2_dx_factor(sv: np.ndarray) -> np.ndarray:
        return (L_map ** (1.0 - beta_w)) * ((1.0 - sv) ** (beta_w - 1.0)) * F_w(sv)

    t_j_bw, w_j_bw = roots_jacobi(nq_sing, beta_w - 1.0, 0.0)
    panel_int_g2 = np.zeros((P, N), dtype=np.float64)
    for e in range(P):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        he = 0.5 * (b_e - a_e)
        loc, glob = panel_dofs(e)
        if e < P - 1:
            se = a_e + he * (1.0 + t_gl)
            panel_int_g2[e, glob] = (he * w_gl * g2_dx_factor(se)) @ E_gl[:, loc]
        else:
            se = a_e + he * (1.0 + t_j_bw)
            E_jb = lagrange_eval_matrix(tau_gll, V_gll, t_j_bw)[:, loc]
            panel_int_g2[e, glob] = ((L_map ** (1.0 - beta_w)) * (he ** beta_w) * w_j_bw * F_w(se)) @ E_jb

    tail_g2 = np.zeros((P, N), dtype=np.float64)
    for e in range(P - 2, -1, -1):
        tail_g2[e] = tail_g2[e + 1] + panel_int_g2[e + 1]

    def eval_g2_on_panel(e: int, sv: np.ndarray):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        tau = 2.0 * (sv - a_e) / (b_e - a_e) - 1.0
        loc, glob = panel_dofs(e)
        E_v = lagrange_eval_matrix(tau_gll, V_gll, tau)[:, loc]
        xv = L_map * sv / (1.0 - sv)
        w_inv_half = (1.0 + xv * xv) ** (-0.5 * beta_w)
        return glob, (w_inv_half * (1.0 - sv))[:, None] * E_v

    def eval_eta1_on_panel(e: int, sv: np.ndarray) -> np.ndarray:
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        loc, glob = panel_dofs(e)
        out = np.broadcast_to(-tail_g2[e][None, :], (len(sv), N)).copy()
        h = b_e - sv
        if e < P - 1:
            rs = sv[:, None] + 0.5 * h[:, None] * (1.0 + t_gl[None, :])
            taus = 2.0 * (rs - a_e) / (b_e - a_e) - 1.0
            E_rs = lagrange_eval_matrix(tau_gll, V_gll, taus.ravel())[:, loc].reshape(len(sv), nq_panel, len(loc))
            w_eff = (0.5 * h[:, None]) * w_gl[None, :] * g2_dx_factor(rs)
        else:
            rs = sv[:, None] + 0.5 * h[:, None] * (1.0 + t_j_bw[None, :])
            taus = 2.0 * (rs - a_e) / (b_e - a_e) - 1.0
            E_rs = lagrange_eval_matrix(tau_gll, V_gll, taus.ravel())[:, loc].reshape(len(sv), nq_sing, len(loc))
            w_eff = (L_map ** (1.0 - beta_w)) * ((0.5 * h[:, None]) ** beta_w) * w_j_bw[None, :] * F_w(rs)
        out[:, glob] -= np.sum(w_eff[:, :, None] * E_rs, axis=1)
        return out

    panel_int_eta1 = np.zeros((P, N), dtype=np.float64)
    for e in range(P - 1):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        he = 0.5 * (b_e - a_e)
        se = a_e + he * (1.0 + t_gl)
        e1_se = eval_eta1_on_panel(e, se)
        panel_int_eta1[e] = (he * w_gl * (L_map / (1.0 - se) ** 2)) @ e1_se

    head_eta1 = np.zeros((P, N), dtype=np.float64)
    for e in range(1, P):
        head_eta1[e] = head_eta1[e - 1] + panel_int_eta1[e - 1]

    def eval_eta0_on_panel(e: int, sv: np.ndarray) -> np.ndarray:
        a_e = s_breaks[e]
        out = np.broadcast_to(head_eta1[e][None, :], (len(sv), N)).copy()
        h = sv - a_e
        rs = a_e + 0.5 * h[:, None] * (1.0 + t_gl[None, :])
        e1_rs = eval_eta1_on_panel(e, rs.ravel()).reshape(len(sv), nq_panel, N)
        w_eff = (0.5 * h[:, None]) * w_gl[None, :] * (L_map / (1.0 - rs) ** 2)
        out += np.sum(w_eff[:, :, None] * e1_rs, axis=1)
        return out

    G2_Q = np.zeros((Q, N), dtype=np.float64)
    E1_Q = np.zeros((Q, N), dtype=np.float64)
    E0_Q = np.zeros((Q, N), dtype=np.float64)
    for e in range(P):
        sl = slice(e * nq_panel, (e + 1) * nq_panel)
        se = s_all[sl]
        glob, g2_loc = eval_g2_on_panel(e, se)
        G2_Q[sl, glob] = g2_loc
        E1_Q[sl, :] = eval_eta1_on_panel(e, se)
        E0_Q[sl, :] = eval_eta0_on_panel(e, se)

    # Profile-independent raw integral operators (prefactor = 1, i.e. WITHOUT -tct * lam0 * C_hp)
    Q_fin = (P - 1) * nq_panel
    x_fin = x_all[:Q_fin]
    w_dx_fin = ws_all[:Q_fin] * (L_map / (1.0 - s_all[:Q_fin]) ** 2)
    diff_mat = np.abs(x_all[:, None] - x_fin[None, :])
    sum_mat = x_all[:, None] + x_fin[None, :]
    same_mask = (panel_of_q[:, None] == panel_of_q[None, :Q_fin])
    diff_safe = np.where(same_mask, 1.0, diff_mat)
    K_odd_fin = np.where(same_mask, 0.0, (diff_safe ** (-0.5) - sum_mat ** (-0.5)) * w_dx_fin[None, :])
    K_even_fin = np.where(same_mask, 0.0, (diff_safe ** (-0.5) + sum_mat ** (-0.5)) * w_dx_fin[None, :])

    U_g2_raw = K_odd_fin @ G2_Q[:Q_fin, :]
    U_e1_raw = K_even_fin @ E1_Q[:Q_fin, :]
    U_e0_raw = K_odd_fin @ E0_Q[:Q_fin, :]

    t_last, w_last = roots_jacobi(nq_sing, -0.5, 0.0)
    a_last = s_breaks[P - 1]
    h_last = 0.5 * (1.0 - a_last)
    s_last = a_last + h_last * (1.0 + t_last)
    x_last = L_map * s_last / (1.0 - s_last)
    glob_last, g2_last_loc = eval_g2_on_panel(P - 1, s_last)
    g2_last = np.zeros((nq_sing, N), dtype=np.float64)
    g2_last[:, glob_last] = g2_last_loc
    e1_last = eval_eta1_on_panel(P - 1, s_last)
    e0_last = eval_eta0_on_panel(P - 1, s_last)

    x_row_fin = x_all[:Q_fin, None]
    sq_m = np.sqrt(x_last[None, :] - x_row_fin)
    sq_p = np.sqrt(x_last[None, :] + x_row_fin)
    K_odd_last = (2.0 * x_row_fin) / (sq_m * sq_p * (sq_p + sq_m))
    K_even_last = (1.0 / sq_m) + (1.0 / sq_p)
    w_last_eff = (h_last ** 0.5) * w_last * (L_map / ((1.0 - s_last) ** 1.5))

    U_g2_raw[:Q_fin, :] += (K_odd_last * w_last_eff[None, :]) @ g2_last
    U_e1_raw[:Q_fin, :] += (K_even_last * w_last_eff[None, :]) @ e1_last
    U_e0_raw[:Q_fin, :] += (K_odd_last * w_last_eff[None, :]) @ e0_last

    t_L, w_L = roots_jacobi(nq_sing, -0.5, 0.0)
    t_R, w_R = roots_jacobi(nq_sing, 0.0, -0.5)
    t_RR, w_RR = roots_jacobi(nq_sing, -0.5, -0.5)
    for e in range(P):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        q0 = e * nq_panel
        for k_q in range(nq_panel):
            qi = q0 + k_q
            si = s_all[qi]
            xi = x_all[qi]
            hL = 0.5 * (si - a_e)
            rL = a_e + hL * (1.0 + t_L)
            zL = L_map * rL / (1.0 - rL)
            ws_L = (hL ** 0.5) * w_L * math.sqrt((1.0 - si) * L_map) / ((1.0 - rL) ** 1.5)
            ratio_L = np.sqrt((xi - zL) / (xi + zL))
            glob_e, g2_L = eval_g2_on_panel(e, rL)
            e1_L = eval_eta1_on_panel(e, rL)
            e0_L = eval_eta0_on_panel(e, rL)
            U_g2_raw[qi, glob_e] += (ws_L * (1.0 - ratio_L)) @ g2_L
            U_e1_raw[qi, :] += (ws_L * (1.0 + ratio_L)) @ e1_L
            U_e0_raw[qi, :] += (ws_L * (1.0 - ratio_L)) @ e0_L

            hR = 0.5 * (b_e - si)
            if e < P - 1:
                rR = si + hR * (1.0 + t_R)
                zR = L_map * rR / (1.0 - rR)
                ws_R = (hR ** 0.5) * w_R * math.sqrt((1.0 - si) * L_map) / ((1.0 - rR) ** 1.5)
            else:
                rR = si + hR * (1.0 + t_RR)
                zR = L_map * rR / (1.0 - rR)
                ws_R = w_RR * math.sqrt((1.0 - si) * L_map) / (1.0 - rR)
            ratio_R = np.sqrt((zR - xi) / (zR + xi))
            _, g2_R = eval_g2_on_panel(e, rR)
            e1_R = eval_eta1_on_panel(e, rR)
            e0_R = eval_eta0_on_panel(e, rR)
            U_g2_raw[qi, glob_e] += (ws_R * (1.0 - ratio_R)) @ g2_R
            U_e1_raw[qi, :] += (ws_R * (1.0 + ratio_R)) @ e1_R
            U_e0_raw[qi, :] += (ws_R * (1.0 - ratio_R)) @ e0_R

    # Transform to orthonormal coordinates on right (R^{-1}) and weight on left by sqrt(w_mass):
    # Note: for K_nl, row_wt = ws_all * L_map * (1+x^2)^(beta_w/2) / (1-s) = w_mass * (1+x^2)^(beta_w/2) / (1-s).
    # So K_nl_gal = (R^{-T} E^T diag(w_mass^{1/2})) @ [diag(w_mass^{1/2} * (1+x^2)^(beta_w/2) / (1-s)) * K_nl_Q * R^{-1}]!
    # And ||R^{-T} E^T diag(w_mass^{1/2})||_2 = 1 identically (since E^T diag(w_mass) E = G = R^T R)!
    w_knl_fac = sq_w_mass * ((1.0 + x_all * x_all) ** (0.5 * beta_w)) / (1.0 - s_all)

    def right_Rinv(M: np.ndarray) -> np.ndarray:
        return solve_triangular(R, M.T, trans="T", lower=False).T

    return {
        "x_all": x_all,
        "s_all": s_all,
        "ws_all": ws_all,
        "w_mass": w_mass,
        "R": R,
        "Adv_Rinv": sq_w_mass[:, None] * right_Rinv(Adv_Q),
        "E1_Rinv": w_knl_fac[:, None] * right_Rinv(E1_Q),
        "Ug2_raw_Rinv": w_knl_fac[:, None] * right_Rinv(U_g2_raw),
        "Ue1_raw_Rinv": w_knl_fac[:, None] * right_Rinv(U_e1_raw),
        "Ue0_raw_Rinv": w_knl_fac[:, None] * right_Rinv(U_e0_raw),
    }


def main():
    t0 = time.time()
    iv.dps = 60
    mp.dps = 60

    # 1. Load & verify hashes of all upstream artifacts
    cap = json.loads(CAP_JSON.read_text())
    mp50 = json.loads(STEP1_MP_JSON.read_text())
    n96 = json.loads(STEP1_N96_JSON.read_text())["results"]["96"]
    cert_dir = Path(os.environ.get("HQSW_CERT_DIR") or CAP_JSON.parent)
    step3_path = cert_dir / STEP3_W2_JSON.name
    step3 = json.loads(step3_path.read_text())

    assert cap["verdict"] == "CERTIFIED_NK_CAP_PASS"
    assert cap["tier"] == "interval_cap"
    sha_cap = sha256_file(CAP_JSON)
    sha_mp50 = sha256_file(STEP1_MP_JSON)
    sha_n96 = sha256_file(STEP1_N96_JSON)
    sha_step3 = sha256_file(step3_path)
    assert sha_mp50 == cap["source_hashes"]["step1_multipanel_newton50.json"], "step1_multipanel_newton50 hash mismatch!"
    assert sha_n96 == step3["input_hashes"]["step1_hp_newton.json"], "step1_hp_newton hash mismatch!"

    # Decode exact lossless 4-int libmp certified parameters from the Part-I CAP
    p_cert = decode(cap["certified_parameters"]["p"]["exact_iv"])
    b_cert = decode(cap["certified_parameters"]["beta_inf"]["exact_iv"])
    tcl_cert = decode(cap["certified_parameters"]["tilde_c_l"]["exact_iv"])
    tct_cert = decode(cap["certified_parameters"]["tilde_c_theta"]["exact_iv"])
    lam0_cert = decode(cap["certified_parameters"]["lam0"]["exact_iv"])
    r_lo = decode(cap["radii_check"]["r_lo"]["exact_iv"])
    S_r_lo = decode(cap["radii_check"]["S_r_lo"]["exact_iv"])
    assert hi(S_r_lo) < 1.0

    # Form interval endpoints directly. A sub-ulp pad after rounding can
    # collapse a transcendental constant to a single binary value.
    c0_iv = iv.gamma(iv.mpf("1.25")) / (iv.sqrt(2) * iv.pi * iv.gamma(iv.mpf("0.75")))
    C_hp_iv = 4 * c0_iv
    B_beta_iv = iv.gamma(iv.mpf("0.25")) * iv.gamma(iv.mpf("0.14")) / iv.gamma(iv.mpf("0.39"))
    odd_k_const_iv = 2 * (iv.sqrt(2) * iv.log(1 + iv.sqrt(2)) + iv.pi / iv.sqrt(2))
    constants = {"c0": c0_iv, "C_hp": C_hp_iv, "B_beta": B_beta_iv, "odd_kernel": odd_k_const_iv}
    assert all(0 < value.a < value.b for value in constants.values())

    print("=== Step 1: Decoded Part-I CAP & Profile-Independent Galerkin Blocks ===", flush=True)
    print(f"  r_lo = {hi(r_lo):.6e}, S(r_lo) <= {hi(S_r_lo):.8f} < 1", flush=True)
    print(f"  p* in [{lo(p_cert):.16f}, {hi(p_cert):.16f}]", flush=True)
    print(f"  lam0* in [{lo(lam0_cert):.16f}, {hi(lam0_cert):.16f}]", flush=True)

    beta_w = 1.24
    # Bind the two direct inversions to the same reference and correction
    # used for the rank-48 Woodbury bounds, down to the binary64 matrices.
    assert step3["input_hashes"] == {name: sha256_file(OUT_DIR / name) for name in
                                    ("scan_beta.py", "step3_dwr_iv_cert.py", "step1_hp_newton.json")}
    assert (step3["alpha"], step3["N"], step3["panels"], step3["degree"],
            step3["beta_w"], step3["rank_r"], step3["deflation_shift"],
            step3["gamma_sep"]) == (0.25, 400, 20, 20, beta_w, 48, -0.5, 0.035)
    prof_ref = load_step1_profile()
    L_ref, A0_ref, _, _ = build_weighted_L2_multipanel(prof_ref, beta_w=beta_w, P=20, p_deg=20)
    w, vl, vr = eig(L_ref, left=True, right=True)
    idx = np.argsort(-w.real)
    w, vl, vr = w[idx], vl[:, idx], vr[:, idx]
    i_one = int(np.argmin(np.abs(w - 1.0)))
    w_tmp = np.abs(w - 0.0)
    w_tmp[i_one] = 1e9
    i_zero = int(np.argmin(w_tmp))
    U2 = np.column_stack([vr[:, i_one].real, vr[:, i_zero].real])
    V2 = np.column_stack([vl[:, i_one].real, vl[:, i_zero].real])
    V2 = V2 @ np.linalg.inv(V2.T @ U2).T
    F2_fixed = U2 @ np.diag([w[i_one].real - (-0.50), w[i_zero].real - (-0.50)]) @ V2.T
    L_ref_def = L_ref - F2_fixed

    matrix_hashes = {
        key: hashlib.sha256(matrix.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
        for key, matrix in (("L", L_ref), ("A0", A0_ref), ("F2", F2_fixed), ("L_def", L_ref_def))
    }
    assert matrix_hashes == step3["matrix_sha256"], "inconsistent finite reference or deflation"

    blocks = build_profile_independent_galerkin_blocks(beta_w=beta_w, P=20, p_deg=20)
    x_all = blocks["x_all"]
    Q = len(x_all)

    # 2. Parse 5-panel center z_bar and N=96 reference profile into 60-digit mpmath.iv
    N_list = mp50["N_list"]
    edges_iv = [iv.mpf(num) / iv.mpf(den) for num, den in mp50["edges_frac"]]
    # Certified centre z_bar_exact from the Part-I CAP (not the Newton seed; see a025_center.py):
    a_flat_str, p_bar_str_c, lam0_bar_str_c = certified_center_strs(cap)
    a_panels_iv = []
    a_panels_d_iv = []
    off = 0
    for Nm in N_list:
        c0 = [mp_to_iv(mp.mpf(s), "1e-55") for s in a_flat_str[off:off + Nm + 1]]
        off += Nm + 1
        a_panels_iv.append(c0)
        ds = [c0]
        for _ in range(5):
            ds.append(cheb_deriv_coeffs_01_iv(ds[-1]))
        a_panels_d_iv.append(ds)

    p_bar_iv = mp_to_iv(mp.mpf(p_bar_str_c), "1e-55")
    b_bar_iv = (p_bar_iv - iv.mpf("0.5")) / 2
    tcl_bar_iv = iv.mpf(1) / (2 * b_bar_iv)
    tct_bar_iv = tcl_bar_iv * (1 - p_bar_iv)
    lam0_bar_iv = mp_to_iv(mp.mpf(lam0_bar_str_c), "1e-55")

    a_n96_iv = [mp_to_iv(mp.mpf(s), "1e-55") for s in n96["a_str"]]
    a_n96_d_iv = [a_n96_iv]
    for _ in range(5):
        a_n96_d_iv.append(cheb_deriv_coeffs_01_iv(a_n96_d_iv[-1]))
    p_n96_iv = mp_to_iv(mp.mpf(n96["p_str"]), "1e-55")
    b_n96_iv = mp_to_iv(mp.mpf(n96["beta_inf_str"]), "1e-55")
    tcl_n96_iv = mp_to_iv(mp.mpf(n96["tilde_c_l_str"]), "1e-55")
    tct_n96_iv = mp_to_iv(mp.mpf(n96["tilde_c_theta_str"]), "1e-55")
    lam0_n96_iv = mp_to_iv(mp.mpf(n96["lam0_str"]), "1e-55")

    # 3. Rigorous 60-digit mpmath.iv ODE-bootstrapped C^3 bounds on z* - z_bar across B_{r_lo}(z_bar)
    print("\n=== Step 2: 60-digit mpmath.iv ODE-Bootstrapped C^3 Transfer Bounds ===", flush=True)
    # Upper bounds on ||g_far||_inf and ||g_far'||_inf on [0, 1] by sum of |coeffs| (exact since |T_k| <= 1!)
    gfar_inf_ub = sum((abs(c) for c in a_panels_iv[4]), iv.mpf(0))
    gfar_d1_inf_ub = sum((abs(c) for c in a_panels_d_iv[4][1]), iv.mpf(0))

    # Global envelope |delta_f(x)| <= B_f * (1 + x^2)^(-q0) with q0 = 0.39 < p_lo / 2
    q0 = iv.mpf("0.39")
    p_lo_iv = iv.mpf(lower(p_cert))
    dq = p_lo_iv / 2 - q0
    assert lo(dq) > 0.04
    # max_{u >= 17} u^(-dq) * ln(u) <= 1 / (e * dq)
    ln_u_ub = iv.mpf(1) / (iv.exp(iv.mpf(1)) * dq)
    # On [0, 4]: (1+x^2)^q0 <= 17^q0; on [4, inf): (1+x^2)^(-p_lo/2) <= (1+x^2)^(-q0) * (1+x^2)^(-dq)
    Bf_fin = (iv.mpf(17) ** q0) * r_lo
    Bf_far = r_lo * (iv.mpf(1) + (gfar_inf_ub / 2) * ln_u_ub + (gfar_d1_inf_ub / 2) * ln_u_ub)
    B_f = iv.mpf(max(upper(Bf_fin), upper(Bf_far)))

    # Level 0 -> Level 1: |delta U'(0)|, |delta u(x)|, |delta V(x)|, |delta v(x)/x|, |delta Theta'(x)|
    B_Up0 = 4 * c0_iv * B_f * (B_beta_iv / 2)
    B_u = 2 * C_hp_iv * B_f * B_beta_iv

    # Rigorous bounds on bar quantities:
    c_l_bar = iv.mpf(1) / (1 - p_bar_iv)
    u_diff_inf_ub = (c_l_bar - 1) / lam0_bar_iv
    B_V = iv.mpf(upper(lam0_cert)) * (B_u + B_Up0) + r_lo * u_diff_inf_ub
    V_min_lb = iv.mpf(1) - B_V
    assert lo(V_min_lb) > 0.999999

    dtct_ball = iv.mpf(upper(abs(tct_cert - tct_bar_iv)))
    dtcl_ball = iv.mpf(upper(abs(tcl_cert - tcl_bar_iv)))
    dlam0_ball = iv.mpf(upper(abs(lam0_cert - lam0_bar_iv)))
    B_v_over_x = iv.mpf(upper(tct_cert)) * B_V + dtct_ball * c_l_bar

    # Per-panel |f_bar(x)| * (1 + x^2)^q0 <= F_bar_env by adaptive bisection of the interval-Clenshaw
    # boxes (f_bar_env_adaptive_clenshaw_ub). The fixed 8-subbox enclosure
    # (f_bar_env_clenshaw_subbox_ub) is rigorous but loose at z_bar_exact (~9.49e4, from the interval
    # dependency effect near t = 0); the panel-wise l^1 bound (f_bar_env_panel_l1_ub, ~1.5095) is
    # rigorous but too coarse to close the A1 margin.
    F_bar_env_l1_cmp = iv.mpf(f_bar_env_panel_l1_ub(a_panels_iv, edges_iv, q0, gfar_inf_ub))
    F_bar_env_ub, F_env_nev, F_env_nbox = f_bar_env_adaptive_clenshaw_ub(a_panels_iv, edges_iv, q0, gfar_inf_ub)
    F_bar_env = iv.mpf(F_bar_env_ub)
    print(f"  F_bar_env <= {hi(F_bar_env):.10f} (adaptive Clenshaw, {F_env_nbox} boxes); panel-l1 bound {hi(F_bar_env_l1_cmp):.10f}", flush=True)

    # |delta Theta'(x)| = |f*/V* - f_bar/V_bar| <= (|delta f| + |f_bar| * B_V / 1) / V_min_lb
    B_Th1 = (B_f + F_bar_env * B_V) / V_min_lb

    # Level 2: Exact even-extension Riesz rearrangement bound:
    #   int_0^inf (|x-s|^(-1/2) + (x+s)^(-1/2)) (1+s^2)^(-q0) ds
    #   = int_{-inf}^{inf} |x-s|^(-1/2) (1+s^2)^(-q0) ds <= B(1/4, q0 - 1/4) (NO factor of 2!).
    B_Up = C_hp_iv * B_Th1 * B_beta_iv
    Up_bar_inf_ub = C_hp_iv * F_bar_env * B_beta_iv
    d_tct_lam0_ball = iv.mpf(upper(abs(tct_cert * lam0_cert - tct_bar_iv * lam0_bar_iv)))
    B_v1 = dtcl_ball + iv.mpf(upper(tct_cert * lam0_cert)) * B_Up + d_tct_lam0_ball * Up_bar_inf_ub

    # Level 2 -> Level 3: |x * delta Theta''(x)| <= B_xTh2 * (1 + x^2)^(-q0)
    # Recall: x * Theta''(x) = ((tct - v'(x)) * Theta'(x)) / (v(x) / x).
    # Write N(x) = (tct - v'(x)) * Theta'(x), D(x) = v(x) / x = tct * V(x) >= tct_lo * V_min_lb.
    # |tct_bar - v'_bar(x)| <= tct_bar + tcl_bar + tct_bar * lam0_bar * Up_bar_inf_ub =: V1_gap_ub
    V1_gap_ub = tct_bar_iv + tcl_bar_iv + tct_bar_iv * lam0_bar_iv * Up_bar_inf_ub
    D_lb = iv.mpf(lower(tct_cert)) * V_min_lb
    D_bar_lb = tct_bar_iv  # since V_bar >= 1
    # |delta N(x)| <= ((dtct_ball + B_v1) * (F_bar_env + B_f) + V1_gap_ub * B_Th1) * (1+x^2)^(-q0)
    B_dN = (dtct_ball + B_v1) * (F_bar_env + B_f) + V1_gap_ub * B_Th1
    # |N_bar(x)| <= V1_gap_ub * F_bar_env * (1+x^2)^(-q0)
    # |x * delta Theta''(x)| <= (B_dN + (V1_gap_ub * F_bar_env / D_bar_lb) * B_v_over_x) / D_lb * (1+x^2)^(-q0)
    B_xTh2 = (B_dN + (V1_gap_ub * F_bar_env / D_bar_lb) * B_v_over_x) / D_lb

    # Level 3: |delta U''(x)| <= C_hp * B_xTh2 * K_odd_decay(x) for ALL x > 0!
    # Exact Region I ([0, x/2]) + Region II ([x/2, inf)) bound on
    #   J_odd(x) = int_0^inf (K_odd(x, s) / s) * (1 + s^2)^(-q0) ds:
    # - Globally: J_odd(x) <= odd_k_const / sqrt(x).
    # - On [0, x/2]: K_odd(x,s)/s <= 4 / ((1 + sqrt(2)) * x^(3/2)), and
    #   int_0^{x/2} (1+s^2)^(-q0) ds <= min(x/2, (x/2)^(1 - 2*q0) / (1 - 2*q0)).
    # - On [x/2, inf): (1+s^2)^(-q0) <= (1 + x^2/4)^(-q0), and
    #   int_{x/2}^inf K_odd(x,s)/s ds <= odd_k_const / sqrt(x).
    B_Upp_sqx = C_hp_iv * B_xTh2 * odd_k_const_iv
    reg1_pref = iv.mpf(4) / (iv.mpf(1) + iv.sqrt(iv.mpf(2)))
    one_m_2q0 = iv.mpf(1) - 2 * q0

    def J_odd_decay_ub(xq: iv.mpf) -> iv.mpf:
        sqx = iv.sqrt(xq)
        b_glob = odd_k_const_iv / sqx
        half_x = xq / 2
        int_r1 = iv.mpf(min(upper(half_x), upper((half_x ** one_m_2q0) / one_m_2q0)))
        r1 = reg1_pref * int_r1 / (xq * sqx)
        r2 = (odd_k_const_iv / sqx) * ((iv.mpf(1) + half_x * half_x) ** (-q0))
        return iv.mpf(min(upper(b_glob), upper(r1 + r2)))

    print(f"  B_f       <= {hi(B_f):.4e}", flush=True)
    print(f"  B_u       <= {hi(B_u):.4e}, B_Up0 <= {hi(B_Up0):.4e}, B_V <= {hi(B_V):.4e}", flush=True)
    print(f"  B_v/x     <= {hi(B_v_over_x):.4e}, B_Th1 <= {hi(B_Th1):.4e}", flush=True)
    print(f"  B_v1      <= {hi(B_v1):.4e}, B_xTh2 <= {hi(B_xTh2):.4e}, B_Upp*sqrt(x) <= {hi(B_Upp_sqx):.4e}", flush=True)

    # 4. Evaluate BOTH 5-panel center z_bar and N=96 Theta_ref in 60-digit mpmath.iv at all Q=480 nodes
    print("\n=== Step 3: 60-digit mpmath.iv Nodewise Bounds (Center Mismatch + Certified Ball) ===", flush=True)
    t_node = time.time()
    b_dv_over_x = np.zeros(Q, dtype=np.float64)
    b_dcloc = np.zeros(Q, dtype=np.float64)
    b_dD2 = np.zeros(Q, dtype=np.float64)
    b_dv2 = np.zeros(Q, dtype=np.float64)
    b_dpref_th1 = np.zeros(Q, dtype=np.float64)
    b_dpref_th2 = np.zeros(Q, dtype=np.float64)
    b_dpref_th3 = np.zeros(Q, dtype=np.float64)

    # Track max center mismatch vs ball bound for diagnostics
    max_center_v_over_x = 0.0
    max_center_th3 = 0.0
    max_ball_th3 = 0.0

    pref_bar = tct_bar_iv * lam0_bar_iv * C_hp_iv
    pref_n96 = tct_n96_iv * lam0_n96_iv * C_hp_iv
    pref_cert_ub = iv.mpf(upper(tct_cert * lam0_cert * C_hp_iv))
    dpref_ball = iv.mpf(upper(abs(tct_cert * lam0_cert * C_hp_iv - pref_bar)))
    bw_iv = iv.mpf("1.24")

    for qi in range(Q):
        xq = iv.mpf(float(x_all[qi]))
        r2q = iv.mpf(1) + xq * xq
        env_q = r2q ** (-q0)
        sqx = iv.sqrt(xq)

        # Exact 60-digit evaluation of both centers
        f_b, v0_b, v1_b, v2_b, th1_b, th2_b, th3_b = eval_5panel_jet_iv(
            a_panels_iv, a_panels_d_iv, edges_iv, p_bar_iv, b_bar_iv, tct_bar_iv, xq
        )
        f_r, v0_r, v1_r, v2_r, th1_r, th2_r, th3_r = eval_n96_jet_iv(
            a_n96_d_iv, p_n96_iv, b_n96_iv, tct_n96_iv, xq
        )

        # Ball bounds at xq
        dv_x_ball = B_v_over_x
        dv_ball = B_v_over_x * xq
        dv1_ball = B_v1
        dcloc_ball = dtct_ball + 2 * dv1_ball + bw_iv * (xq * dv_ball) / r2q
        dD2_ball = dtct_ball + iv.mpf("1.5") * dv1_ball + bw_iv * (xq * dv_ball) / r2q

        # |delta(tct - v'(xq))| = |delta(v'(0) - v'(xq))| = |delta(tct * lam0 * (U'(0) - U'(xq)))|
        # Elementary exact bound: int_0^inf ||1-t|^(-1/2) + (1+t)^(-1/2) - 2*t^(-1/2)| dt <= (4+2*sqrt(2)) + (4-2*sqrt(2)) = 8
        # => |delta U'(xq) - delta U'(0)| <= 8 * C_hp * B_Th1 * sqrt(xq).
        dUp_diff_q = iv.mpf(min(upper(B_Up + B_Up0), upper(8 * C_hp_iv * B_Th1 * sqx)))
        Up_diff_b_abs = abs(tct_bar_iv - v1_b) / (tct_bar_iv * lam0_bar_iv)
        dv1_diff_q = iv.mpf(min(
            upper(dtct_ball + dv1_ball),
            upper(iv.mpf(upper(tct_cert * lam0_cert)) * dUp_diff_q + d_tct_lam0_ball * Up_diff_b_abs),
        ))

        # |delta v''(xq)| = |delta(tct * lam0 * U''(xq))|
        # Note U''_bar(xq) = v2_b / (tct_bar * lam0_bar)
        Upp_b_abs = abs(v2_b) / (tct_bar_iv * lam0_bar_iv)
        dUpp_q = C_hp_iv * B_xTh2 * J_odd_decay_ub(xq)
        dv2_ball = iv.mpf(upper(tct_cert * lam0_cert)) * dUpp_q + d_tct_lam0_ball * Upp_b_abs

        dth1_ball = B_Th1 * env_q

        # Nodewise exact ODE bound for |delta Theta''(xq)|:
        # Theta'' = ((tct - v') * Theta') / v, with v*(xq) >= v0_b - dv_ball
        v_lb_q = iv.mpf(lower(v0_b - dv_ball))
        assert lo(v_lb_q) > 0
        dN2_q = dv1_diff_q * (abs(th1_b) + dth1_ball) + abs(tct_bar_iv - v1_b) * dth1_ball
        dth2_ball_node = (dN2_q + abs(th2_b) * dv_ball) / v_lb_q
        dth2_ball = iv.mpf(min(upper((B_xTh2 / xq) * env_q), upper(dth2_ball_node)))

        # |delta Theta'''(xq)| from exact ODE: Theta''' = ((tct - 2*v')*Theta'' - v''*Theta') / v
        c1_b = tct_bar_iv - 2 * v1_b
        dc1_ball = dtct_ball + 2 * dv1_ball
        dM3_ball = (
            dc1_ball * (abs(th2_b) + dth2_ball)
            + abs(c1_b) * dth2_ball
            + dv2_ball * (abs(th1_b) + dth1_ball)
            + abs(v2_b) * dth1_ball
        )
        dth3_ball = (dM3_ball + abs(th3_b) * dv_ball) / v_lb_q

        # Center differences (z_bar - Theta_ref)
        dv_x_ctr = abs(v0_b - v0_r) / xq
        cloc_b = tct_bar_iv - 2 * v1_b + bw_iv * (xq * v0_b) / r2q
        cloc_r = tct_n96_iv - 2 * v1_r + bw_iv * (xq * v0_r) / r2q
        D2_b = tct_bar_iv - iv.mpf("1.5") * v1_b + bw_iv * (xq * v0_b) / r2q
        D2_r = tct_n96_iv - iv.mpf("1.5") * v1_r + bw_iv * (xq * v0_r) / r2q
        dcloc_ctr = abs(cloc_b - cloc_r)
        dD2_ctr = abs(D2_b - D2_r)
        dv2_ctr = abs(v2_b - v2_r)

        # Prefactor * Theta^{(j)} differences:
        # |pref* th_j* - pref_r th_j_r| <= |pref_b th_j_b - pref_r th_j_r| + dpref_ball*(|th_j_b| + dth_j_ball) + pref_cert_ub * dth_j_ball
        dp_th1 = abs(pref_bar * th1_b - pref_n96 * th1_r) + dpref_ball * (abs(th1_b) + dth1_ball) + pref_cert_ub * dth1_ball
        dp_th2 = abs(pref_bar * th2_b - pref_n96 * th2_r) + dpref_ball * (abs(th2_b) + dth2_ball) + pref_cert_ub * dth2_ball
        dp_th3 = abs(pref_bar * th3_b - pref_n96 * th3_r) + dpref_ball * (abs(th3_b) + dth3_ball) + pref_cert_ub * dth3_ball

        b_dv_over_x[qi] = hi(dv_x_ctr + dv_x_ball)
        b_dcloc[qi] = hi(dcloc_ctr + dcloc_ball)
        b_dD2[qi] = hi(dD2_ctr + dD2_ball)
        b_dv2[qi] = hi(dv2_ctr + dv2_ball)
        b_dpref_th1[qi] = hi(dp_th1)
        b_dpref_th2[qi] = hi(dp_th2)
        b_dpref_th3[qi] = hi(dp_th3)

        max_center_v_over_x = max(max_center_v_over_x, hi(dv_x_ctr))
        max_center_th3 = max(max_center_th3, hi(abs(th3_b - th3_r)))
        max_ball_th3 = max(max_ball_th3, hi(dth3_ball))

    print(
        f"  Evaluated Q={Q} nodes in 60-digit iv ({time.time()-t_node:.1f}s): "
        f"max|dv_ctr/x|={max_center_v_over_x:.3e}, max|dth3_ctr|={max_center_th3:.3e}, "
        f"max|dth3_ball|={max_ball_th3:.3e}",
        flush=True,
    )

    # 5. Rump-verified IEEE-754 operator norm bounds on each of the 6 perturbation terms!
    print("\n=== Step 4: Rump-Verified Operator Norm Propagation ||delta L_gal||_2 ===", flush=True)
    # Note: ||R^{-T} E^T diag(w_mass^{1/2})||_2 = 1 identically (exact up to Cholesky rounding <= 1e-12;
    # multiply by conservative 1 + 1e-10 factor!).
    chol_pad = iv.mpf("1") + iv.mpf("1e-10")

    n_adv = rump_verified_op_norm(b_dv_over_x[:, None] * blocks["Adv_Rinv"], pad=1e-12)
    n_cloc = float(np.max(b_dcloc))
    n_D2_sym = float(np.max(b_dD2))
    n_v2 = rump_verified_op_norm(b_dv2[:, None] * blocks["E1_Rinv"], pad=1e-12)
    n_th1 = rump_verified_op_norm(b_dpref_th1[:, None] * blocks["Ug2_raw_Rinv"], pad=1e-12)
    n_th2 = 2.0 * rump_verified_op_norm(b_dpref_th2[:, None] * blocks["Ue1_raw_Rinv"], pad=1e-12)
    n_th3 = rump_verified_op_norm(b_dpref_th3[:, None] * blocks["Ue0_raw_Rinv"], pad=1e-12)

    # The continuum D2 multiplier misses the discrete advection term.
    dA0_sym_ub_iv = chol_pad * (iv.mpf(n_adv) + iv.mpf(n_cloc))
    dL_ub_iv = chol_pad * (
        iv.mpf(n_adv) + iv.mpf(n_cloc) + iv.mpf(n_v2) + iv.mpf(n_th1) + iv.mpf(n_th2) + iv.mpf(n_th3)
    )

    print(f"  ||dA0_adv||_2  <= {n_adv:.4e}", flush=True)
    print(f"  ||dA0_cloc||_2 <= {n_cloc:.4e} (diagnostic ||dD2|| <= {n_D2_sym:.4e})", flush=True)
    print(f"  ||dK_v2||_2    <= {n_v2:.4e}", flush=True)
    print(f"  ||dK_th1||_2   <= {n_th1:.4e}", flush=True)
    print(f"  ||dK_th2||_2   <= {n_th2:.4e}", flush=True)
    print(f"  ||dK_th3||_2   <= {n_th3:.4e}", flush=True)
    print(f"  TOTAL ||delta L_gal(z*)||_2 <= {hi(dL_ub_iv):.6e}", flush=True)

    # 6. Coupled 60-digit mpmath.iv Stability Closure!
    print("\n=== Step 5: 60-digit mpmath.iv Finite comparison conditional on (G) ===", flush=True)
    sym_A0_ref_ub = iv.mpf(float(step3["rump_cholesky_dissipativity"]["sym_max_A0_ub"]))
    sym_A1_ref_ub = iv.mpf(float(step3["rump_cholesky_dissipativity"]["sym_max_A1_ub"]))
    gamma_sep_iv = iv.mpf("0.035")

    sym_A0_true_ub = sym_A0_ref_ub + dA0_sym_ub_iv
    # With FIXED F_2, U_r, V_r: A_1(z*) - A_1(Theta_ref) = L_gal(z*) - L_gal(Theta_ref) = delta L_gal!
    sym_A1_true_ub = sym_A1_ref_ub + dL_ub_iv
    gamma1_true_lb = -sym_A1_true_ub
    gap_true_lb = gamma1_true_lb - gamma_sep_iv

    assert hi(sym_A0_true_ub) < -0.16, f"A0 dissipativity failed: {hi(sym_A0_true_ub)}"
    assert hi(sym_A1_true_ub) < -0.09, f"A1 dissipativity failed: {hi(sym_A1_true_ub)}"
    assert lo(gap_true_lb) > 0.05, f"Spectral gap failed: {lo(gap_true_lb)}"

    resolvent_certs = {}
    for label, z_pt in [("t0", -0.035 + 0.0j), ("t_worst_0.12", -0.035 + 0.12j)]:
        assert step3["dwr_iv_60dps"][label]["z"] == [z_pt.real, z_pt.imag]
        # (a) From step3 certified Woodbury bound
        W_ref_ub = iv.mpf(float(step3["dwr_iv_60dps"][label]["woodbury_resolvent_ub"]))
        q_wood = W_ref_ub * dL_ub_iv
        assert hi(q_wood) < 1.0, f"Woodbury Neumann failed at {label}: {hi(q_wood)}"
        W_true_ub = W_ref_ub / (iv.mpf(1) - q_wood)

        # (b) Direct Rump-verified inverse of B = z I - L_ref_def:
        #     ||(z I - L_ref_def)^{-1}||_2 <= ||X||_2 / (1 - ||I - B X||_2)
        n = L_ref_def.shape[0]
        B_mat = z_pt * np.eye(n, dtype=np.complex128) - L_ref_def.astype(np.complex128)
        X_mat = np.linalg.inv(B_mat)
        # Bound formation of zI-L_def and the complex matrix product.
        # For n=400 the factor dominates gamma_(8n+16), rounding of the
        # nonnegative majorant, and the decimal-to-binary point error.
        u_m = 2.0 ** -53
        assert n == 400
        Res_fl = np.eye(n, dtype=np.complex128) - B_mat @ X_mat
        scale = np.abs(L_ref_def) @ np.abs(X_mat) + (1 + abs(z_pt)) * np.abs(X_mat) + np.eye(n)
        err_B = 16 * (n + 4) * u_m * scale
        # Account for both real and imaginary components by 2 >= sqrt(2).
        def_ub = hi(iv.mpf(rump_verified_op_norm(Res_fl, pad=1e-12)) +
                    2 * iv.mpf(float(np.linalg.norm(err_B, "fro"))))
        X_ub = rump_verified_op_norm(X_mat, pad=1e-6)
        assert 0 <= def_ub < 1 and X_ub > 0
        R_ref_direct_ub = iv.mpf(X_ub) / (iv.mpf(1) - iv.mpf(def_ub))
        q_direct = R_ref_direct_ub * dL_ub_iv
        assert hi(q_direct) < 1.0
        R_true_direct_ub = R_ref_direct_ub / (iv.mpf(1) - q_direct)

        resolvent_certs[label] = {
            "z": [float(z_pt.real), float(z_pt.imag)],
            "woodbury_ref_ub": hi(W_ref_ub),
            "woodbury_neumann_q_ub": hi(q_wood),
            "woodbury_true_profile_ub": hi(W_true_ub),
            "woodbury_true_profile_iv": encode(W_true_ub),
            "inverse_norm_ub": X_ub,
            "inverse_residual_ub": def_ub,
            "direct_ref_rump_ub": hi(R_ref_direct_ub),
            "direct_neumann_q_ub": hi(q_direct),
            "direct_true_profile_ub": hi(R_true_direct_ub),
            "direct_true_profile_iv": encode(R_true_direct_ub),
        }
        print(
            f"  {label} (z={z_pt}): Woodbury(z*) <= {hi(W_true_ub):.4f} (q={hi(q_wood):.3e}) | "
            f"Direct(z*) <= {hi(R_true_direct_ub):.4f} (q={hi(q_direct):.3e})",
            flush=True,
        )

    print(
        f"  Dissipativity(z*): sym_max(A_0) <= {hi(sym_A0_true_ub):+.8f} < 0, "
        f"sym_max(A_1) <= {hi(sym_A1_true_ub):+.8f} < 0, gap >= {lo(gap_true_lb):.8f}",
        flush=True,
    )

    payload = {
        "mission": "Conditional finite Galerkin comparison at alpha = 1/4",
        "tier": "conditional",
        "conditional_on": "G",
        "unverified_transfer_inputs": [
            "raw_center_integral_velocity_and_joins",
            "decimal_reference_to_binary64_assembly",
        ],
        "scope_note": (
            "Conditional on (G) including the raw center velocity ratio versus the integral "
            "velocity through two derivatives, profile transfer and all panel join errors "
            "within the stated budgets. The same component budgets must also absorb "
            "the additive discrepancy between the N=96 decimal reference and binary64 "
            "assembly, including parameter rounding, jet evaluation, mass solves, "
            "products and fixed deflation subtraction. Neither premise is verified. "
            "N=400, two resolvent points only. No continuum conclusion."
        ),
        "verdict": "CONDITIONAL_FINITE_GALERKIN_PASS",
        "alpha": "1/4",
        "beta_w": beta_w,
        "N_galerkin": 400,
        "gamma_sep": 0.035,
        "upstream_hashes": {
            "a025_multipanel_cap.json": sha_cap,
            "step1_multipanel_newton50.json": sha_mp50,
            "step1_hp_newton.json": sha_n96,
            "step3_dwr_iv_cert.json": sha_step3,
            Path(__file__).name: sha256_file(Path(__file__)),
        },
        "reference_matrix_sha256": matrix_hashes,
        "constant_enclosures": {key: encode(value) for key, value in constants.items()},
        "certified_profile_inputs": {
            "r_lo_iv": encode(r_lo),
            "r_lo_hi": hi(r_lo),
            "S_r_lo_iv": encode(S_r_lo),
            "S_r_lo_hi": hi(S_r_lo),
            "p_iv": encode(p_cert),
            "tilde_c_l_iv": encode(tcl_cert),
            "tilde_c_theta_iv": encode(tct_cert),
            "lam0_iv": encode(lam0_cert),
        },
        "ode_bootstrap_constants_iv": {
            "q0": 0.39,
            "B_f_hi": hi(B_f),
            "B_f_iv": encode(B_f),
            "B_u_hi": hi(B_u),
            "B_Up0_hi": hi(B_Up0),
            "B_V_hi": hi(B_V),
            "V_min_lb": lo(V_min_lb),
            "B_v_over_x_hi": hi(B_v_over_x),
            "F_bar_env_hi": hi(F_bar_env),
            "F_bar_env_method": "adaptive_interval_clenshaw_bisection",
            "F_bar_env_bisections": F_env_nev,
            "F_bar_env_boxes": F_env_nbox,
            "F_bar_env_panel_l1_cmp_hi": hi(F_bar_env_l1_cmp),
            "B_Th1_hi": hi(B_Th1),
            "B_v1_hi": hi(B_v1),
            "B_xTh2_hi": hi(B_xTh2),
            "B_Upp_sqx_hi": hi(B_Upp_sqx),
            "max_node_center_dv_over_x": max_center_v_over_x,
            "max_node_center_dth3": max_center_th3,
            "max_node_ball_dth3": max_ball_th3,
        },
        "operator_perturbation_bounds": {
            "dA0_adv_ub": n_adv,
            "dA0_cloc_ub": n_cloc,
            "dD2_diagnostic_ub": n_D2_sym,
            "cholesky_pad": "1.0000000001",
            "dA0_sym_method": "cholesky_pad * (dA0_adv_ub + dA0_cloc_ub)",
            "dA0_sym_ub": hi(dA0_sym_ub_iv),
            "dA0_sym_iv": encode(dA0_sym_ub_iv),
            "dK_v2_ub": n_v2,
            "dK_th1_ub": n_th1,
            "dK_th2_ub": n_th2,
            "dK_th3_ub": n_th3,
            "dL_total_ub": hi(dL_ub_iv),
            "dL_total_iv": encode(dL_ub_iv),
        },
        "coupled_stability_certificate": {
            "sym_max_A0_true_ub": hi(sym_A0_true_ub),
            "sym_max_A0_true_iv": encode(sym_A0_true_ub),
            "sym_max_A1_true_ub": hi(sym_A1_true_ub),
            "sym_max_A1_true_iv": encode(sym_A1_true_ub),
            "gamma1_true_lb": lo(gamma1_true_lb),
            "gamma1_true_iv": encode(gamma1_true_lb),
            "gap_true_lb": lo(gap_true_lb),
            "gap_true_iv": encode(gap_true_lb),
            "resolvent_bounds_true_profile": resolvent_certs,
        },
        "elapsed_sec": time.time() - t0,
    }

    out_path = cert_dir / "coupled_a025_profile_stability_cert.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
