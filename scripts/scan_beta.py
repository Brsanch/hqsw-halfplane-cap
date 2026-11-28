#!/usr/bin/env python3
"""
Gate-1 Probe: Weighted L^2((0, inf), w_2(x) dx) resolvent scan for HQSW half-plane
alpha = 0.25 twice-differentiated linearized operator L^(2) on g_2 = eta'',
with w_2(x) = (1 + x^2)^{beta_w} and rank-2 deflation of the {+1, 0} symmetry modes.

Tier: heuristic (float64 spectral discretization on heuristic 50-digit Step-1 profile).
Zero-trust: records tier, N, beta_w, and SHA-256 of inputs in every JSON output.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.linalg import cholesky, eig, eigh, solve_triangular, svd
from scipy.special import gamma as Gamma, roots_jacobi, roots_legendre

STEP1_JSON = Path(__file__).resolve().parent / "step1_hp_newton.json"
OUT_DIR = Path("probes/hqsw_weighted_l2")


# ---------------------------------------------------------------------------
# 1. Exact Step-1 Profile Evaluator (50-digit N=96 Chebyshev -> float64 exact derivs)
# ---------------------------------------------------------------------------

def load_step1_profile() -> dict:
    raw = STEP1_JSON.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)["results"]["96"]
    a = np.array([float(s) for s in data["a_str"]], dtype=np.float64)
    p = float(data["p_str"])
    beta_inf = float(data["beta_inf_str"])
    lam0 = float(data["lam0_str"])
    tcl = float(data["tilde_c_l_str"])
    tct = float(data["tilde_c_theta_str"])
    alpha = 0.25
    c0 = (2.0 ** (2.0 * alpha - 1.0)) * float(Gamma(1.0 + alpha)) / (math.pi * float(Gamma(1.0 - alpha)))
    C_hp = c0 / alpha
    return {
        "sha256": sha,
        "N": int(data["N"]),
        "alpha": alpha,
        "a": a,
        "p": p,
        "beta_inf": beta_inf,
        "lam0": lam0,
        "tcl": tcl,
        "tct": tct,
        "C_hp": C_hp,
    }


def _cheb_deriv_coeffs_01(c: np.ndarray) -> np.ndarray:
    """Derivative of sum c_k T_k(2y-1) with respect to y in [0, 1]."""
    n = len(c) - 1
    d = np.zeros(n + 1, dtype=np.float64)
    if n >= 1:
        d[n - 1] = 2.0 * n * c[n]
    for k in range(n - 2, -1, -1):
        d[k] = d[k + 2] + 2.0 * (k + 1) * c[k + 1]
    d[0] *= 0.5
    return 2.0 * d  # chain rule du/dy = 2


def _eval_cheb_01(c: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Clenshaw evaluation of sum c_k T_k(2y - 1)."""
    u = 2.0 * y - 1.0
    b1 = np.zeros_like(u)
    b2 = np.zeros_like(u)
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + 2.0 * u * b1 - b2
        b2 = b1
        b1 = b0
    return c[0] + u * b1 - b2


def make_profile_evaluator(prof: dict):
    """
    Returns exact analytic evaluator of (v0, v1, v2, th1, th2, th3) at arbitrary x >= 0,
    using the exact ODE v(x) = tct * Theta(x) / Theta'(x) and exact Chebyshev derivatives
    of g(y) from the 50-digit Step-1 solution (residual 1e-39).
    """
    a0 = prof["a"]
    a1 = _cheb_deriv_coeffs_01(a0)
    a2 = _cheb_deriv_coeffs_01(a1)
    a3 = _cheb_deriv_coeffs_01(a2)
    a4 = _cheb_deriv_coeffs_01(a3)
    a5 = _cheb_deriv_coeffs_01(a4)
    p = prof["p"]
    b = prof["beta_inf"]
    tct = prof["tct"]

    def eval_theta_derivs(x: np.ndarray):
        """Evaluate Theta and its first 3 derivatives (plus 4th, 5th for v'', v')."""
        x = np.asarray(x, dtype=np.float64)
        r2 = 1.0 + x * x
        inv_r2 = 1.0 / r2
        y = r2 ** (-b)

        g0 = _eval_cheb_01(a0, y)
        g1 = _eval_cheb_01(a1, y)
        g2 = _eval_cheb_01(a2, y)
        g3 = _eval_cheb_01(a3, y)
        g4 = _eval_cheb_01(a4, y)
        g5 = _eval_cheb_01(a5, y)

        # Let S(x) = (1 + x^2)^(-p/2) * g(y), Theta(x) = x * S(x).
        # Use exact automatic differentiation in 5th-order truncated Taylor jets at each x!
        # Even cleaner & zero algebra mistakes: jet of length 6 around x!
        # Jet of r2(x+e) = (1+x^2) + 2x e + e^2
        # Let's do exact 5th-order Taylor jet arithmetic vectorized over x!
        def jet_mul(A, B):
            out = [np.zeros_like(x) for _ in range(6)]
            for i in range(6):
                s = np.zeros_like(x)
                for j in range(i + 1):
                    s = s + A[j] * B[i - j]
                out[i] = s
            return out

        def jet_pow_r2(exp):
            # r2(x+e)^exp = r2^exp * (1 + u)^exp where u = (2x/r2) e + (1/r2) e^2
            u1 = 2.0 * x * inv_r2
            u2 = inv_r2
            # powers of u: u^k for k=0..5
            u = [np.zeros_like(x), u1, u2, np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)]
            base = r2 ** exp
            out = [np.zeros_like(x) for _ in range(6)]
            out[0] = np.ones_like(x)
            uk = [np.ones_like(x)] + [np.zeros_like(x)] * 5
            coeff = 1.0
            for k in range(1, 6):
                coeff *= (exp - (k - 1)) / k
                uk = jet_mul(uk, u)
                for m in range(6):
                    out[m] = out[m] + coeff * uk[m]
            return [base * out[m] for m in range(6)]

        # Jet of y = r2^(-b): dy = y_jet - y0
        y_jet = jet_pow_r2(-b)
        dy = [np.zeros_like(x), y_jet[1], y_jet[2], y_jet[3], y_jet[4], y_jet[5]]

        # Jet of g(y + dy) = sum_{k=0}^5 (g_k / k!) dy^k
        g_vals = [g0, g1, g2, g3, g4, g5]
        g_jet = [np.zeros_like(x) for _ in range(6)]
        g_jet[0] = g0.copy()
        dyk = [np.ones_like(x)] + [np.zeros_like(x)] * 5
        inv_fact = 1.0
        for k in range(1, 6):
            inv_fact /= k
            dyk = jet_mul(dyk, dy)
            fac = g_vals[k] * inv_fact
            for m in range(6):
                g_jet[m] = g_jet[m] + fac * dyk[m]

        # Jet of S = r2^(-p/2) * g
        S_jet = jet_mul(jet_pow_r2(-0.5 * p), g_jet)
        # Jet of Theta = (x + e) * S
        x_jet = [x, np.ones_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)]
        Th_jet = jet_mul(x_jet, S_jet)

        # Derivatives of Theta: Th^(k) = k! * Th_jet[k]
        th0 = Th_jet[0]
        th1 = Th_jet[1]
        th2 = 2.0 * Th_jet[2]
        th3 = 6.0 * Th_jet[3]

        # Jet of Theta' = sum_{k=0}^4 (k+1) Th_jet[k+1] e^k
        # Jet of v = tct * Th / Th': compute via jet division (up to order 2 -> v0, v1, v2)
        dTh = [Th_jet[1], 2.0 * Th_jet[2], 3.0 * Th_jet[3]]
        inv0 = 1.0 / dTh[0]
        v0 = tct * th0 * inv0
        # v0 * dTh[0] = tct * Th_jet[0]
        # v1 * dTh[0] + v0 * dTh[1] = tct * Th_jet[1]
        v1 = (tct * Th_jet[1] - v0 * dTh[1]) * inv0
        # (v2/2) * dTh[0] + v1 * dTh[1] + v0 * dTh[2] = tct * Th_jet[2]
        v2 = 2.0 * (tct * Th_jet[2] - v1 * dTh[1] - v0 * dTh[2]) * inv0
        return v0, v1, v2, th1, th2, th3

    return eval_theta_derivs


# ---------------------------------------------------------------------------
# 2. Multi-Panel C^0 GLL Spectral Element Discretization on L^2(w_2 dx)
# ---------------------------------------------------------------------------

def gll_nodes_weights_diff(p_deg: int):
    """Gauss-Lobatto-Legendre nodes in [-1, 1], weights, and diff matrix."""
    n = p_deg + 1
    if p_deg == 1:
        x = np.array([-1.0, 1.0])
    else:
        # Interior nodes are roots of P'_p(x) = (p+1)/2 * P_{p-1}^{(1,1)}(x)
        xi, _ = roots_jacobi(p_deg - 1, 1.0, 1.0)
        x = np.concatenate(([-1.0], xi, [1.0]))
    V = legvander(x, p_deg)
    # Weights: w_i = 2 / (p*(p+1) * P_p(x_i)^2)
    P_p = V[:, p_deg]
    w = 2.0 / (p_deg * (p_deg + 1) * P_p * P_p)
    # Barycentric diff matrix
    # Using exact Legendre derivative matrix via V
    dV = np.zeros_like(V)
    if p_deg >= 1:
        dV[:, 1] = 1.0
    for k in range(2, p_deg + 1):
        dV[:, k] = (2 * k - 1) * V[:, k - 1] + dV[:, k - 2]
    D = np.linalg.solve(V.T, dV.T).T
    return x, w, D, V


def lagrange_eval_matrix(nodes: np.ndarray, V_nodes: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Evaluate Lagrange basis at pts in [-1, 1]: returns shape (len(pts), len(nodes))."""
    p_deg = len(nodes) - 1
    V_pts = legvander(pts, p_deg)
    return np.linalg.solve(V_nodes.T, V_pts.T).T


def make_panel_breaks(P: int, L_map: float = 2.0, x_max: float = 2e4) -> np.ndarray:
    """
    Create P panels on s in [0, 1] (x = L_map * s / (1 - s)),
    geometrically graded in x from 0 to x_max, plus the final infinite panel [x_max, inf).
    """
    # P-1 finite panels covering [0, x_max], 1 infinite panel [x_max, inf)
    # Place x_1 = 0.15, x_{P-1} = x_max geometrically:
    xs = np.concatenate(([0.0], np.geomspace(0.15, x_max, P - 1)))
    s_breaks = xs / (L_map + xs)
    s_breaks = np.concatenate((s_breaks, [1.0]))
    return s_breaks


def build_weighted_L2_multipanel(
    prof: dict,
    beta_w: float,
    P: int = 20,
    p_deg: int = 20,
    L_map: float = 2.0,
    x_max: float = 2e4,
    nq_panel: int = 24,
    nq_sing: int = 24,
):
    """
    Build orthonormal Galerkin matrix of L^(2) on L^2((0, inf), w_2(x) dx),
    w_2(x) = (1 + x^2)^{beta_w}, using unitary conjugation h = w_2^{1/2} g_2 in L^2(0, inf)
    and h(x) = (1 - s) * tilde_h(s) with tilde_h in C^0 piecewise degree-p_deg on s in [0, 1],
    tilde_h(0) = 0. Total DOFs N = P * p_deg.

    Returns (L_gal, A0_gal, K_nl_gal, meta).
    """
    assert beta_w > 0.0, "Multi-panel h=(1-s)tilde_h requires beta_w > 0 for g_2 in L^1(inf)"
    N = P * p_deg
    s_breaks = make_panel_breaks(P, L_map=L_map, x_max=x_max)
    tau_gll, _, D_gll, V_gll = gll_nodes_weights_diff(p_deg)

    # Panel GL quadrature on [-1, 1]
    t_gl, w_gl = roots_legendre(nq_panel)
    E_gl = lagrange_eval_matrix(tau_gll, V_gll, t_gl)  # (nq_panel, p_deg+1)
    dE_gl = E_gl @ D_gll  # d/dtau at GL nodes

    # Assemble global mass matrix G = L_map * int_0^1 tilde_h_i(s) tilde_h_j(s) ds
    # and global quadrature coordinates & evaluation maps.
    # DOF indexing: panel e has local nodes 0..p_deg -> global index e*p_deg + m - 1 (skip global 0 = s=0).
    G = np.zeros((N, N), dtype=np.float64)
    A0_B = np.zeros((N, N), dtype=np.float64)

    eval_prof = make_profile_evaluator(prof)
    tct = prof["tct"]
    pref = -tct * prof["lam0"] * prof["C_hp"]

    # Local mass matrix on [-1, 1]: M_ref = E_gl^T diag(w_gl) E_gl
    M_ref = (E_gl.T * w_gl) @ E_gl

    # Store per-panel GL nodes in s and x, weights, and profile quantities
    Q = P * nq_panel
    s_all = np.zeros(Q, dtype=np.float64)
    x_all = np.zeros(Q, dtype=np.float64)
    ws_all = np.zeros(Q, dtype=np.float64)  # ds weights
    panel_of_q = np.zeros(Q, dtype=np.int32)

    # Also build global basis matrix at GL nodes (sparse-like, block-structured, stored dense for BLAS)
    # H_tilde[q, j] = tilde_h_j(s_q)
    # Actually we only need to map panel-local DOFs -> global DOFs!
    def panel_dofs(e: int):
        # Returns (local_indices, global_indices)
        if e == 0:
            loc = np.arange(1, p_deg + 1)
            glob = np.arange(0, p_deg)
        else:
            loc = np.arange(0, p_deg + 1)
            glob = e * p_deg - 1 + loc
        return loc, glob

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
        M_e = L_map * he * M_ref[np.ix_(loc, loc)]
        G[np.ix_(glob, glob)] += M_e

        # Local A_{0,w} on panel e:
        # <A_{0,w} h_j, h_i>_{L^2(dx)} = int [ -v(x) h_j'(x) + c_loc(x) h_j(x) ] h_i(x) dx
        # With h = (1-s) tilde_h, dx = L/(1-s)^2 ds:
        #   h_i(x) dx = L/(1-s) tilde_h_i(s) ds
        #   h_j'(x) = (1-s)^2/L * [ (1-s) d(tilde_h_j)/ds - tilde_h_j ]
        # So:
        #   -v(x) h_j'(x) h_i(x) dx = -v(x) (1-s) [ (1-s) (dtilde_h_j/ds) - tilde_h_j ] tilde_h_i ds
        #   c_loc(x) h_j(x) h_i(x) dx = L * c_loc(x) * tilde_h_j * tilde_h_i ds
        v0, v1, _, _, _, _ = eval_prof(xe)
        c_loc = tct - 2.0 * v1 + beta_w * (xe * v0) / (1.0 + xe * xe)

        E_loc = E_gl[:, loc]
        dE_ds_loc = dE_gl[:, loc] / he
        term_adv = -v0[:, None] * (1.0 - se)[:, None] * ((1.0 - se)[:, None] * dE_ds_loc - E_loc)
        term_loc = (L_map * c_loc)[:, None] * E_loc
        A0_e = (E_loc.T * we) @ (term_adv + term_loc)
        A0_B[np.ix_(glob, glob)] += A0_e

    # Cholesky factorization of mass matrix G = R^T R
    R = cholesky(G, lower=False)
    # A0_gal = R^{-T} A0_B R^{-1}
    A0_gal = solve_triangular(R, solve_triangular(R, A0_B, trans="T", lower=False).T, trans="T", lower=False).T

    # ------------------------------------------------------------------
    # Exact spectral antiderivatives eta'(s) and eta(s) on every panel!
    # ------------------------------------------------------------------
    # g_2(x) dx = (1 + x^2)^(-beta_w/2) * L / (1 - s) * tilde_h(s) ds
    #           = L^(1 - beta_w) * (1 - s)^(beta_w - 1) * F_w(s) * tilde_h(s) ds,
    # where F_w(s) = ((1 - s)^2 / L^2 + s^2)^(-beta_w/2) is smooth O(1) on [0, 1]!
    def F_w(sv: np.ndarray) -> np.ndarray:
        return (((1.0 - sv) / L_map) ** 2 + sv * sv) ** (-0.5 * beta_w)

    def g2_dx_factor(sv: np.ndarray) -> np.ndarray:
        """Factor such that g_2(x) dx = g2_dx_factor(s) * tilde_h(s) ds (without (1-s)^(beta_w-1) if needed)."""
        return (L_map ** (1.0 - beta_w)) * ((1.0 - sv) ** (beta_w - 1.0)) * F_w(sv)

    # On panel e, we want to evaluate eta1(s) = -int_s^1 g_2(x(r)) dx(r) for any s in [a_e, b_e]:
    #   eta1(s) = -int_s^{b_e} g_2 dx  -  sum_{e' > e} int_{a_{e'}}^{b_{e'}} g_2 dx.
    # For panel e < P-1: g2_dx_factor(r) is smooth on [a_e, b_e], so 24-pt GL on [s, b_e] is exact!
    # For panel e = P-1 (b_e = 1): factor (1-r)^(beta_w - 1) is integrated EXACTLY by GJ(beta_w - 1, 0)!
    t_j_bw, w_j_bw = roots_jacobi(nq_sing, beta_w - 1.0, 0.0)

    # 1) Total integral of g_2 dx over each panel e -> shape (P, N) (only panel e's DOFs are nonzero)
    panel_int_g2 = np.zeros((P, N), dtype=np.float64)
    for e in range(P):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        he = 0.5 * (b_e - a_e)
        loc, glob = panel_dofs(e)
        if e < P - 1:
            se = a_e + he * (1.0 + t_gl)
            fac = he * w_gl * g2_dx_factor(se)
            panel_int_g2[e, glob] = fac @ E_gl[:, loc]
        else:
            # [a_{P-1}, 1]: (1 - r)^(beta_w - 1) dr = he^beta_w * (1 - t)^(beta_w - 1) dt
            se = a_e + he * (1.0 + t_j_bw)
            E_jb = lagrange_eval_matrix(tau_gll, V_gll, t_j_bw)[:, loc]
            fac = (L_map ** (1.0 - beta_w)) * (he ** beta_w) * w_j_bw * F_w(se)
            panel_int_g2[e, glob] = fac @ E_jb

    # Cumulative tail integrals: tail_g2[e] = sum_{e' > e} panel_int_g2[e']
    tail_g2 = np.zeros((P, N), dtype=np.float64)
    for e in range(P - 2, -1, -1):
        tail_g2[e] = tail_g2[e + 1] + panel_int_g2[e + 1]

    def eval_g2_on_panel(e: int, sv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (glob_idx, g2(sv) on those DOFs) of shape (len(sv), len(glob))."""
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        tau = 2.0 * (sv - a_e) / (b_e - a_e) - 1.0
        loc, glob = panel_dofs(e)
        E_v = lagrange_eval_matrix(tau_gll, V_gll, tau)[:, loc]
        xv = L_map * sv / (1.0 - sv)
        w_inv_half = (1.0 + xv * xv) ** (-0.5 * beta_w)
        return glob, (w_inv_half * (1.0 - sv))[:, None] * E_v

    def eval_eta1_on_panel(e: int, sv: np.ndarray) -> np.ndarray:
        """Evaluate eta'(sv) for sv in panel e; returns dense (len(sv), N)."""
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        loc, glob = panel_dofs(e)
        out = np.broadcast_to(-tail_g2[e][None, :], (len(sv), N)).copy()
        h = b_e - sv  # (M,)
        if e < P - 1:
            # Integrate from sv to b_e with GL
            rs = sv[:, None] + 0.5 * h[:, None] * (1.0 + t_gl[None, :])  # (M, nq_panel)
            taus = 2.0 * (rs - a_e) / (b_e - a_e) - 1.0
            E_rs = lagrange_eval_matrix(tau_gll, V_gll, taus.ravel())[:, loc].reshape(len(sv), nq_panel, len(loc))
            w_eff = (0.5 * h[:, None]) * w_gl[None, :] * g2_dx_factor(rs)
            local_int = np.sum(w_eff[:, :, None] * E_rs, axis=1)
        else:
            # b_e = 1: integrate (1-r)^(beta_w - 1) from sv to 1 with GJ(beta_w - 1, 0)
            rs = sv[:, None] + 0.5 * h[:, None] * (1.0 + t_j_bw[None, :])
            taus = 2.0 * (rs - a_e) / (b_e - a_e) - 1.0
            E_rs = lagrange_eval_matrix(tau_gll, V_gll, taus.ravel())[:, loc].reshape(len(sv), nq_sing, len(loc))
            w_eff = (L_map ** (1.0 - beta_w)) * ((0.5 * h[:, None]) ** beta_w) * w_j_bw[None, :] * F_w(rs)
            local_int = np.sum(w_eff[:, :, None] * E_rs, axis=1)
        out[:, glob] -= local_int
        return out

    # 2) Exact cumulative integral of eta'(x) dx from 0 to a_e for eta(x) = int_0^x eta'(r) dx(r)!
    # Notice: on panel e < P-1, eta'(r) dx(r) = eta'(r) * L/(1-r)^2 dr is smooth!
    # On panel e = P-1, eta'(r) = O((1-r)^beta_w), so eta'(r) * L/(1-r)^2 = O((1-r)^(beta_w - 2)),
    # which is integrable iff beta_w > 1! (For beta_w <= 1, eta(x) diverges as x -> inf!)
    panel_int_eta1 = np.zeros((P, N), dtype=np.float64)
    for e in range(P - 1):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        he = 0.5 * (b_e - a_e)
        se = a_e + he * (1.0 + t_gl)
        e1_se = eval_eta1_on_panel(e, se)  # (nq_panel, N)
        w_dx = he * w_gl * (L_map / (1.0 - se) ** 2)
        panel_int_eta1[e] = w_dx @ e1_se

    head_eta1 = np.zeros((P, N), dtype=np.float64)
    for e in range(1, P):
        head_eta1[e] = head_eta1[e - 1] + panel_int_eta1[e - 1]

    def eval_eta0_on_panel(e: int, sv: np.ndarray) -> np.ndarray:
        """Evaluate eta(sv) for sv in panel e (sv < 1); returns dense (len(sv), N)."""
        a_e = s_breaks[e]
        out = np.broadcast_to(head_eta1[e][None, :], (len(sv), N)).copy()
        h = sv - a_e  # (M,)
        rs = a_e + 0.5 * h[:, None] * (1.0 + t_gl[None, :])  # (M, nq_panel)
        e1_rs = eval_eta1_on_panel(e, rs.ravel()).reshape(len(sv), nq_panel, N)
        w_eff = (0.5 * h[:, None]) * w_gl[None, :] * (L_map / (1.0 - rs) ** 2)
        out += np.sum(w_eff[:, :, None] * e1_rs, axis=1)
        return out

    # Precompute g2, eta1, eta0 at ALL Q = P * nq_panel GL nodes!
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

    # ------------------------------------------------------------------
    # Vectorized U[g2], U[eta1], U[eta0] at all Q nodes!
    # ------------------------------------------------------------------
    # Strategy:
    #   1) Off-panel (e' != e): smooth kernel! Use single BLAS dgemm over all Q nodes,
    #      EXCEPT for the last panel e' = P-1 where x -> inf needs GJ(-1/2, 0) for U[eta0]!
    #   2) Same-panel (e' == e): exact GJ(-1/2, 0) on [a_e, s_i] and GJ(0, -1/2) on [s_i, b_e]!
    #
    # First compute smooth off-panel contribution from panels e' = 0..P-2 via one dgemm!
    Q_fin = (P - 1) * nq_panel
    x_fin = x_all[:Q_fin]
    w_dx_fin = ws_all[:Q_fin] * (L_map / (1.0 - s_all[:Q_fin]) ** 2)

    # Kernel matrices (Q, Q_fin) with diagonal panel blocks zeroed out:
    diff_mat = np.abs(x_all[:, None] - x_fin[None, :])
    sum_mat = x_all[:, None] + x_fin[None, :]
    # Mask out same-panel entries (where e == e')
    same_mask = (panel_of_q[:, None] == panel_of_q[None, :Q_fin])
    diff_safe = np.where(same_mask, 1.0, diff_mat)
    K_odd_fin = np.where(same_mask, 0.0, (diff_safe ** (-0.5) - sum_mat ** (-0.5)) * w_dx_fin[None, :])
    K_even_fin = np.where(same_mask, 0.0, (diff_safe ** (-0.5) + sum_mat ** (-0.5)) * w_dx_fin[None, :])

    U_g2 = pref * (K_odd_fin @ G2_Q[:Q_fin, :])
    U_e1 = pref * (K_even_fin @ E1_Q[:Q_fin, :])
    U_e0 = pref * (K_odd_fin @ E0_Q[:Q_fin, :])

    # Off-panel contribution from the LAST panel e' = P-1 ([a_{P-1}, 1]) to all rows i with e(i) < P-1:
    # Use GJ(-0.5, 0.0) on [a_{P-1}, 1] (handles (1-s)^(-1/2) in U[eta0] AND is smooth for g2, eta1!).
    t_last, w_last = roots_jacobi(nq_sing, -0.5, 0.0)
    a_last = s_breaks[P - 1]
    h_last = 0.5 * (1.0 - a_last)
    s_last = a_last + h_last * (1.0 + t_last)
    x_last = L_map * s_last / (1.0 - s_last)
    # Weight: int_{a_last}^1 f(s) * (1-s)^(-0.5) ds = h_last^0.5 * sum w_last * f(s_last)
    # Since dx = L/(1-s)^2 ds, write K(x_i, x_last) * dx = [K(x_i, x_last) * L / (1-s_last)^1.5] * (1-s_last)^(-0.5) ds!
    glob_last, g2_last_loc = eval_g2_on_panel(P - 1, s_last)
    g2_last = np.zeros((nq_sing, N), dtype=np.float64)
    g2_last[:, glob_last] = g2_last_loc
    e1_last = eval_eta1_on_panel(P - 1, s_last)
    e0_last = eval_eta0_on_panel(P - 1, s_last)

    x_row_fin = x_all[:Q_fin, None]  # (Q_fin, 1)
    # K_odd = (x_last - x_i)^(-1/2) - (x_last + x_i)^(-1/2) = 2*x_i / [sqrt(x_last-x_i)*sqrt(x_last+x_i)*(sqrt(x_last+x_i)+sqrt(x_last-x_i))]
    sq_m = np.sqrt(x_last[None, :] - x_row_fin)
    sq_p = np.sqrt(x_last[None, :] + x_row_fin)
    K_odd_last = (2.0 * x_row_fin) / (sq_m * sq_p * (sq_p + sq_m))
    K_even_last = (1.0 / sq_m) + (1.0 / sq_p)
    w_last_eff = (h_last ** 0.5) * w_last * (L_map / ((1.0 - s_last) ** 1.5))

    U_g2[:Q_fin, :] += pref * ((K_odd_last * w_last_eff[None, :]) @ g2_last)
    U_e1[:Q_fin, :] += pref * ((K_even_last * w_last_eff[None, :]) @ e1_last)
    U_e0[:Q_fin, :] += pref * ((K_odd_last * w_last_eff[None, :]) @ e0_last)

    # Same-panel singular contributions (e' == e) for all panels e = 0..P-1:
    # For each row i in panel e:
    #   Left sub-interval [a_e, s_i]: (x_i - x(r))^(-1/2) dx = sqrt((1-s_i)*L) / (1-r)^(3/2) * (s_i - r)^(-1/2) dr
    #     -> exact with GJ(-0.5, 0.0) on [a_e, s_i]!
    #   Right sub-interval [s_i, b_e]:
    #     if e < P-1: (x(r) - x_i)^(-1/2) dx = sqrt((1-s_i)*L) / (1-r)^(3/2) * (r - s_i)^(-1/2) dr
    #       -> exact with GJ(0.0, -0.5) on [s_i, b_e]!
    #     if e == P-1 (b_e = 1): also has (1-r)^(-1/2) at r=1 for U[eta0]!
    #       -> exact with GJ(-0.5, -0.5) on [s_i, 1]!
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

            # Left: [a_e, si]
            hL = 0.5 * (si - a_e)
            rL = a_e + hL * (1.0 + t_L)
            zL = L_map * rL / (1.0 - rL)
            ws_L = (hL ** 0.5) * w_L * math.sqrt((1.0 - si) * L_map) / ((1.0 - rL) ** 1.5)
            ratio_L = np.sqrt((xi - zL) / (xi + zL))
            wL_odd = ws_L * (1.0 - ratio_L)
            wL_even = ws_L * (1.0 + ratio_L)

            glob_e, g2_L = eval_g2_on_panel(e, rL)
            e1_L = eval_eta1_on_panel(e, rL)
            e0_L = eval_eta0_on_panel(e, rL)

            U_g2[qi, glob_e] += pref * (wL_odd @ g2_L)
            U_e1[qi, :] += pref * (wL_even @ e1_L)
            U_e0[qi, :] += pref * (wL_odd @ e0_L)

            # Right: [si, b_e]
            hR = 0.5 * (b_e - si)
            if e < P - 1:
                rR = si + hR * (1.0 + t_R)
                zR = L_map * rR / (1.0 - rR)
                ws_R = (hR ** 0.5) * w_R * math.sqrt((1.0 - si) * L_map) / ((1.0 - rR) ** 1.5)
            else:
                # b_e = 1, weight (1-t)^(-0.5) (1+t)^(-0.5):
                # (r - si)^(-0.5) * (1 - r)^(-0.5) dr = (1+t)^(-0.5) (1-t)^(-0.5) dt (hR cancels!)
                rR = si + hR * (1.0 + t_RR)
                zR = L_map * rR / (1.0 - rR)
                ws_R = w_RR * math.sqrt((1.0 - si) * L_map) / (1.0 - rR)

            ratio_R = np.sqrt((zR - xi) / (zR + xi))
            wR_odd = ws_R * (1.0 - ratio_R)
            wR_even = ws_R * (1.0 + ratio_R)

            _, g2_R = eval_g2_on_panel(e, rR)
            e1_R = eval_eta1_on_panel(e, rR)
            e0_R = eval_eta0_on_panel(e, rR)

            U_g2[qi, glob_e] += pref * (wR_odd @ g2_R)
            U_e1[qi, :] += pref * (wR_even @ e1_R)
            U_e0[qi, :] += pref * (wR_odd @ e0_R)

    # Assemble K_nl in basis coordinates:
    # <w_2^{1/2} K_nl g_2, h_i>_{L^2(dx)} = int w_2^{1/2} (K_nl g_2)(x) * (1-s) tilde_h_i(s) * L/(1-s)^2 ds
    #   = int [L * (1+x^2)^(beta_w/2) / (1-s)] * (K_nl g_2)(x) * tilde_h_i(s) ds
    _, _, v2_all, th1_all, th2_all, th3_all = eval_prof(x_all)
    K_nl_Q = (
        -v2_all[:, None] * E1_Q
        - th1_all[:, None] * U_g2
        - 2.0 * th2_all[:, None] * U_e1
        - th3_all[:, None] * U_e0
    )
    row_wt = ws_all * L_map * ((1.0 + x_all * x_all) ** (0.5 * beta_w)) / (1.0 - s_all)

    K_nl_B = np.zeros((N, N), dtype=np.float64)
    for e in range(P):
        sl = slice(e * nq_panel, (e + 1) * nq_panel)
        loc, glob = panel_dofs(e)
        K_nl_B[glob, :] += (E_gl[:, loc].T * row_wt[sl]) @ K_nl_Q[sl, :]

    K_nl_gal = solve_triangular(R, solve_triangular(R, K_nl_B, trans="T", lower=False).T, trans="T", lower=False).T
    L_gal = A0_gal + K_nl_gal

    meta = {
        "N": N,
        "P": P,
        "p_deg": p_deg,
        "L_map": L_map,
        "x_max": x_max,
        "beta_w": beta_w,
        "cond_G": float(np.linalg.cond(G)),
    }
    return L_gal, A0_gal, K_nl_gal, meta


def analyze_operator(L_gal: np.ndarray, A0_gal: np.ndarray, gamma_sep: float = 0.035, mu_shift: float = -0.50):
    """
    Compute sym_max(A0), top eigenvalues, rank-2 deflation of {+1, 0} -> mu_shift,
    and undeflated + deflated resolvent norms along Re(z) = -gamma_sep.
    """
    n = L_gal.shape[0]
    sym_A0 = float(np.max(eigh(0.5 * (A0_gal + A0_gal.T), eigvals_only=True)))

    w, vl, vr = eig(L_gal, left=True, right=True)
    # Sort by decreasing real part
    idx = np.argsort(-w.real)
    w, vl, vr = w[idx], vl[:, idx], vr[:, idx]

    # Identify the two symmetry modes closest to +1.0 and 0.0!
    i_one = int(np.argmin(np.abs(w - 1.0)))
    w_tmp = np.abs(w - 0.0)
    w_tmp[i_one] = 1e9
    i_zero = int(np.argmin(w_tmp))

    lam_one = complex(w[i_one])
    lam_zero = complex(w[i_zero])

    # Build rank-2 deflation shifting {lam_one, lam_zero} -> mu_shift
    U2 = np.column_stack([vr[:, i_one].real, vr[:, i_zero].real])
    V2 = np.column_stack([vl[:, i_one].real, vl[:, i_zero].real])
    V2 = V2 @ np.linalg.inv(V2.T @ U2).T
    F2 = U2 @ np.diag([lam_one.real - mu_shift, lam_zero.real - mu_shift]) @ V2.T
    L_def = L_gal - F2

    w_def = np.linalg.eigvals(L_def)
    w_def = w_def[np.argsort(-w_def.real)]

    # Contour sweep along z = -gamma_sep + i*t, t in [0, 3.0] (plus dense near t = 0)
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 0.3, 16),
        np.linspace(0.3, 3.0, 28),
    ]))
    I_n = np.eye(n, dtype=np.complex128)

    def min_sv_at(M_mat, z):
        svals = svd(z * I_n - M_mat, compute_uv=False)
        return float(svals[-1])

    sv_un_t0 = min_sv_at(L_gal, -gamma_sep + 0j)
    sv_def_list = [min_sv_at(L_def, -gamma_sep + 1j * t) for t in ts]
    i_worst = int(np.argmin(sv_def_list))
    sv_def_min = sv_def_list[i_worst]
    t_worst = float(ts[i_worst])

    res_un_t0 = 1.0 / sv_un_t0
    res_def_t0 = 1.0 / sv_def_list[0]
    res_def_sup = 1.0 / sv_def_min

    # Check non-symmetry spectrum max Re
    non_sym = [w[k] for k in range(n) if k not in (i_one, i_zero)]
    non_sym.sort(key=lambda z: -z.real)

    return {
        "sym_max_A0": sym_A0,
        "lam_one": [float(lam_one.real), float(lam_one.imag)],
        "lam_zero": [float(lam_zero.real), float(lam_zero.imag)],
        "top6_eigs": [[float(z.real), float(z.imag)] for z in w[:6]],
        "top4_nonsym_eigs": [[float(z.real), float(z.imag)] for z in non_sym[:4]],
        "top4_deflated_eigs": [[float(z.real), float(z.imag)] for z in w_def[:4]],
        "gamma_sep": gamma_sep,
        "mu_shift": mu_shift,
        "undeflated_norm_t0": res_un_t0,
        "deflated_norm_t0": res_def_t0,
        "deflated_norm_sup": res_def_sup,
        "deflated_min_sv": sv_def_min,
        "deflated_worst_t": t_worst,
        "drop_t0": res_un_t0 / res_def_t0,
    }


def main():
    t_start = time.time()
    prof = load_step1_profile()
    beta_upper_ess = 0.5 + prof["p"]
    beta_upper_contour = 0.5 + prof["p"] - 0.035 / prof["tcl"]
    print(f"Loaded Step-1 N=96 profile (sha256={prof['sha256'][:16]}...)", flush=True)
    print(f"  p={prof['p']:.10f}, beta_inf={prof['beta_inf']:.10f}, tcl={prof['tcl']:.8f}, tct={prof['tct']:.8f}", flush=True)
    print(f"  Admissible beta_w range: (1.0, {beta_upper_ess:.6f}) [contour -0.035: (1.0, {beta_upper_contour:.6f})]", flush=True)

    # ~20 beta_w values: admissible range (1.0, 1.364) densified near predicted sweet spot [1.05, 1.32],
    # plus 2 diagnostic points below 1.0 (0.50, 0.90) to confirm inadmissibility blowup!
    betas = [
        0.50, 0.90,
        1.01, 1.03, 1.05, 1.08, 1.10, 1.12, 1.15, 1.18,
        1.20, 1.22, 1.24, 1.26, 1.28, 1.30, 1.32, 1.34, 1.35, 1.36,
    ]

    results = []
    P, p_deg = 20, 20  # N = 400
    print(f"\nScanning {len(betas)} beta_w values at N = {P*p_deg} (P={P}, p_deg={p_deg}):", flush=True)
    print(f"{'beta_w':>7} {'admis':>5} {'sym_A0':>9} {'lam_1':>10} {'lam_0':>10} {'Re_l2':>9} {'un_t0':>10} {'def_sup':>10} {'t*':>5} {'sec':>5}", flush=True)

    for bw in betas:
        tb = time.time()
        L_gal, A0_gal, _, meta = build_weighted_L2_multipanel(prof, beta_w=bw, P=P, p_deg=p_deg)
        info = analyze_operator(L_gal, A0_gal, gamma_sep=0.035, mu_shift=-0.50)
        elapsed = time.time() - tb
        admis = (1.0 < bw < beta_upper_contour)
        row = {
            "tier": "heuristic",
            "admissible": admis,
            "beta_w": bw,
            "gamma_equiv": (beta_upper_ess - bw) / (2.0 * prof["beta_inf"]),
            "D2_w_inf_theory": prof["tct"] + (bw - 1.5) * prof["tcl"],
            "meta": meta,
            "elapsed_sec": elapsed,
            **info,
        }
        results.append(row)
        print(
            f"{bw:7.3f} {'YES' if admis else 'no':>5} {info['sym_max_A0']:+9.5f} "
            f"{info['lam_one'][0]:+10.6f} {info['lam_zero'][0]:+10.6f} "
            f"{info['top4_nonsym_eigs'][0][0]:+9.5f} "
            f"{info['undeflated_norm_t0']:10.2f} {info['deflated_norm_sup']:10.2f} "
            f"{info['deflated_worst_t']:5.2f} {elapsed:5.1f}",
            flush=True,
        )

    admis_rows = [r for r in results if r["admissible"] and r["sym_max_A0"] < 0.0]
    best = min(admis_rows, key=lambda r: r["deflated_norm_sup"]) if admis_rows else None

    out = {
        "tier": "heuristic",
        "route_id": "hqsw-weighted-l2-morse0",
        "alpha": 0.25,
        "N": P * p_deg,
        "input_hashes": {
            "step1_hp_newton.json": prof["sha256"],
            "scan_beta.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "admissible_beta_w_range": [1.0, beta_upper_ess],
        "admissible_beta_w_contour_0035": [1.0, beta_upper_contour],
        "best_admissible": {
            "beta_w": best["beta_w"],
            "deflated_norm_sup": best["deflated_norm_sup"],
            "deflated_norm_t0": best["deflated_norm_t0"],
            "sym_max_A0": best["sym_max_A0"],
            "lam_one": best["lam_one"],
            "lam_zero": best["lam_zero"],
            "top4_nonsym_eigs": best["top4_nonsym_eigs"],
        } if best else None,
        "scan": results,
        "total_elapsed_sec": time.time() - t_start,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "scan_beta.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time() - t_start:.1f}s", flush=True)
    if best:
        print(f"BEST ADMISSIBLE: beta_w={best['beta_w']:.3f}, deflated_norm_sup={best['deflated_norm_sup']:.3f}, sym_max_A0={best['sym_max_A0']:+.6f}", flush=True)


if __name__ == "__main__":
    main()
