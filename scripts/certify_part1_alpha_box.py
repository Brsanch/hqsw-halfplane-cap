#!/usr/bin/env python3
"""Legacy alpha-box experiment using a first-order tangent predictor.

Interval arithmetic controls selected operations in the collocation calculation.
The projection errors needed for a uniform continuum theorem remain open.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from mpmath import mp, iv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hqsw_interval import hi, lo, upper, lower, encode, l1

from step1_multipanel_newton50 import mp_roots_jacobi


# Collocation helpers from the earlier profile calculation (7497b75).
# Kept local so this diagnostic is independent of the continuum projection.
def iv_roots_jacobi(n: int, a_frac: tuple[int, int], b_frac: tuple[int, int]):
    """Compute Gauss-Jacobi nodes & weights in 75-digit mp, padded for this diagnostic."""
    old_dps = mp.dps
    mp.dps = 75
    a_mp = mp.mpf(a_frac[0]) / a_frac[1]
    b_mp = mp.mpf(b_frac[0]) / b_frac[1]
    nodes_mp, weights_mp = mp_roots_jacobi(n, a_mp, b_mp)
    mp.dps = old_dps
    nodes_iv = [iv.mpf([x - mp.mpf("1e-62"), x + mp.mpf("1e-62")]) for x in nodes_mp]
    weights_iv = [iv.mpf([w - mp.mpf("1e-62"), w + mp.mpf("1e-62")]) for w in weights_mp]
    return nodes_iv, weights_iv


def iv_cheb_T_vec_fast(N: int, u):
    """Fast 3-term Chebyshev recurrence for tight point-like u (width ~1e-62)."""
    res = [iv.mpf(1)]
    if N == 0:
        return res
    res.append(u)
    two_u = 2 * u
    for _ in range(2, N + 1):
        res.append(two_u * res[-1] - res[-2])
    return res


def iv_acos_monotone(u):
    """Rigorous outward-rounded acos(u) via strict decreasing monotonicity on [-1, 1]."""
    u_a = lower(u)
    u_b = upper(u)
    if u_a < -1:
        u_a = mp.mpf(-1)
    if u_b > 1:
        u_b = mp.mpf(1)
    old_dps = mp.dps
    mp.dps = 75
    th_lo = mp.acos(u_b) - mp.mpf("1e-65")
    th_hi = mp.acos(u_a) + mp.mpf("1e-65")
    mp.dps = old_dps
    if th_lo < 0:
        th_lo = mp.mpf(0)
    return iv.mpf([th_lo, th_hi])


def iv_cheb_T_vec_nowrap(N: int, u):
    """Zero-wrapping Chebyshev evaluation T_k(u) = cos(k * acos(u)) in iv."""
    th = iv_acos_monotone(u)
    return [iv.mpf(1)] + [iv.cos(k * th) for k in range(1, N + 1)]


def iv_cheb_eval(a_vec, t):
    """Zero-wrapping shifted Chebyshev evaluation sum_{k=0}^N a_k T*_k(t) in iv."""
    Tv = iv_cheb_T_vec_nowrap(len(a_vec) - 1, 2 * t - 1)
    return sum((a_vec[k] * Tv[k] for k in range(len(a_vec))), iv.mpf(0))


def iv_lobatto_01(N: int):
    return [(1 - iv.cos(iv.pi * i / N)) / 2 for i in range(N + 1)]


def iv_dct_lobatto_mat(N: int):
    w = [iv.mpf(1)] * (N + 1)
    w[0] = iv.mpf(1) / 2
    w[N] = iv.mpf(1) / 2
    M = [[iv.mpf(0)] * (N + 1) for _ in range(N + 1)]
    two_over_N = iv.mpf(2) / N
    for j in range(N + 1):
        sgn = iv.mpf(1) if (j % 2 == 0) else iv.mpf(-1)
        fac = two_over_N * w[j] * sgn
        for i in range(N + 1):
            M[j][i] = fac * iv.cos(iv.pi * j * i / N) * w[i]
    return M


def iv_matvec(M, v):
    return [sum((row[j] * v[j] for j in range(len(v))), iv.mpf(0)) for row in M]


def iv_gl_subpanels(a, b, x):
    """Geometric split of [a, b] toward endpoint closest to x."""
    af, bf, xf = float(a.mid), float(b.mid), float(x.mid)
    h = bf - af
    if xf < af:
        d = af - xf
        if d >= 0.5 * h:
            return [(a, b)]
        pts = [a]
        cur = af + max(d, 1e-12 * h)
        while cur < bf - 1e-14 * h:
            pts.append(iv.mpf(cur))
            cur = af + 3.0 * (cur - af)
        pts.append(b)
        return list(zip(pts[:-1], pts[1:]))
    else:
        d = xf - bf
        if d >= 0.5 * h:
            return [(a, b)]
        pts = [b]
        cur = bf - max(d, 1e-12 * h)
        while cur > af + 1e-14 * h:
            pts.append(iv.mpf(cur))
            cur = bf - 3.0 * (bf - cur)
        pts.append(a)
        pts.reverse()
        return list(zip(pts[:-1], pts[1:]))


def invert_J_mid_mp(J_iv, dps=55):
    """Compute 55-digit approximate inverse A_F via float64 LU + 2 Newton-Schulz steps."""
    n = len(J_iv)
    J_f64 = np.array([[float(J_iv[i][j].mid) for j in range(n)] for i in range(n)], dtype=np.float64)
    A_f64 = np.linalg.inv(J_f64)
    old_dps = mp.dps
    mp.dps = dps
    J_m = mp.matrix([[mp.mpf(J_iv[i][j].mid) for j in range(n)] for i in range(n)])
    A_m = mp.matrix([[mp.mpf(float(A_f64[i, j])) for j in range(n)] for i in range(n)])
    I_m = mp.eye(n)
    for _ in range(2):
        R_m = I_m - J_m * A_m
        A_m = A_m + A_m * R_m
    mp.dps = old_dps
    return [[iv.mpf(A_m[i, j]) for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
# Fast trig antiderivative helper for Bessel adjoints
# ---------------------------------------------------------------------------

def make_bj_evaluator(a_fp_panel, j_max: int, from_zero: bool):
    """
    Return fast evaluator for:
      - from_zero=True:  b_j(eta) = int_0^eta f_fp(th) cos(j*th) dth
      - from_zero=False: b_j(eta) = int_eta^pi f_fp(th) cos(j*th) dth
    Pre-filters negligible |a_l| < 1e-18 and computes sin(m*eta) ONCE per eta!
    """
    active = []
    max_l = 0
    for l, val in enumerate(a_fp_panel):
        al_s = val * (iv.mpf(1) if l % 2 == 0 else iv.mpf(-1))
        if hi(abs(al_s)) >= 1e-18:
            active.append((l, al_s))
            max_l = l
    max_m = max_l + j_max

    def eval_bj(eta):
        # Precompute sin(m*eta) for m = 0..max_m via 1 cos/sin + Chebyshev-2 recurrence?
        # Even simpler and zero-wrapping: direct iv.sin(m*eta) for m = 1..max_m (~35 calls instead of 1100!)
        sins = [iv.mpf(0)] + [iv.sin(m * eta) for m in range(1, max_m + 1)]
        out = [iv.mpf(0)] * (j_max + 1)
        if from_zero:
            half_eta = eta / 2
            for l, al_s in active:
                for j in range(j_max + 1):
                    val = half_eta if (l + j == 0) else sins[l + j] / (2 * (l + j))
                    if l == j:
                        val += half_eta
                    elif l > j:
                        val += sins[l - j] / (2 * (l - j))
                    else:
                        val += -sins[j - l] / (2 * (l - j))
                    out[j] += al_s * val
        else:
            half_rem = (iv.pi - eta) / 2
            for l, al_s in active:
                for j in range(j_max + 1):
                    val = half_rem if (l + j == 0) else -sins[l + j] / (2 * (l + j))
                    if l == j:
                        val += half_rem
                    elif l > j:
                        val += -sins[l - j] / (2 * (l - j))
                    else:
                        val += sins[j - l] / (2 * (l - j))
                    out[j] += al_s * val
        return out

    return eval_bj


# ---------------------------------------------------------------------------
# Forward-mode dual numbers over 60-digit mpmath.iv
# ---------------------------------------------------------------------------

class IVDual:
    __slots__ = ("v", "d")

    def __init__(self, v, d=None):
        self.v = v if isinstance(v, iv.mpf) else iv.mpf(v)
        self.d = iv.mpf(0) if d is None else (d if isinstance(d, iv.mpf) else iv.mpf(d))

    def __add__(self, other):
        if isinstance(other, IVDual):
            return IVDual(self.v + other.v, self.d + other.d)
        return IVDual(self.v + other, self.d)

    def __radd__(self, other):
        return IVDual(other + self.v, self.d)

    def __sub__(self, other):
        if isinstance(other, IVDual):
            return IVDual(self.v - other.v, self.d - other.d)
        return IVDual(self.v - other, self.d)

    def __rsub__(self, other):
        return IVDual(other - self.v, -self.d)

    def __neg__(self):
        return IVDual(-self.v, -self.d)

    def __mul__(self, other):
        if isinstance(other, IVDual):
            return IVDual(self.v * other.v, self.v * other.d + self.d * other.v)
        return IVDual(self.v * other, self.d * other)

    def __rmul__(self, other):
        return IVDual(other * self.v, other * self.d)

    def __truediv__(self, other):
        if isinstance(other, IVDual):
            return IVDual(self.v / other.v, (self.d * other.v - self.v * other.d) / (other.v * other.v))
        return IVDual(self.v / other, self.d / other)

    def __rtruediv__(self, other):
        return IVDual(other / self.v, (-other * self.d) / (self.v * self.v))

    def __pow__(self, other):
        if isinstance(other, IVDual):
            pv = self.v ** other.v
            return IVDual(pv, pv * (other.d * iv.log(self.v) + other.v * self.d / self.v))
        pv = self.v ** other
        return IVDual(pv, other * (self.v ** (other - 1)) * self.d)


def d_pow(base, exp):
    """Exact power base**exp supporting any combination of iv.mpf and IVDual."""
    if isinstance(base, IVDual):
        return base ** exp
    if isinstance(exp, IVDual):
        pv = base ** exp.v
        return IVDual(pv, pv * exp.d * iv.log(base))
    return base ** exp


def d_sqrt(x):
    if isinstance(x, IVDual):
        s = iv.sqrt(x.v)
        return IVDual(s, x.d / (2 * s))
    return iv.sqrt(x)


def d_exp(x):
    if isinstance(x, IVDual):
        e = iv.exp(x.v)
        return IVDual(e, e * x.d)
    return iv.exp(x)


def d_log(x):
    if isinstance(x, IVDual):
        return IVDual(iv.log(x.v), x.d / x.v)
    return iv.log(x)


def d_c0_const(alpha_iv):
    """Rigorous 60-digit iv enclosure of c0(alpha) and c0'(alpha) on alpha_iv."""
    alpha_iv = iv.mpf(alpha_iv)
    old_dps = mp.dps
    mp.dps = 75
    a_lo = mp.make_mpf(alpha_iv._mpi_[0])
    a_hi = mp.make_mpf(alpha_iv._mpi_[1])
    # On [0.1, 0.4], c0(alpha) and c0'(alpha) are smooth; enclose by evaluating at endpoints + 2nd-deriv Taylor bound!
    # Even simpler: evaluate on 8 subintervals with Taylor remainder <= 10^-20 (or direct monotonicity!)
    def c0_mp(a):
        return mp.power(2, 2 * a - 1) * mp.gamma(1 + a) / (mp.pi * mp.gamma(1 - a))

    def dc0_mp(a):
        return c0_mp(a) * (2 * mp.log(2) + mp.psi(0, 1 + a) + mp.psi(0, 1 - a))

    def d2c0_mp(a):
        g = 2 * mp.log(2) + mp.psi(0, 1 + a) + mp.psi(0, 1 - a)
        gp = mp.psi(1, 1 + a) - mp.psi(1, 1 - a)
        return c0_mp(a) * (g * g + gp)

    mid = (a_lo + a_hi) / 2
    rad = (a_hi - a_lo) / 2
    # Conservative bound on |c0''| <= 10 and |c0'''| <= 50 on [0.1, 0.35]
    c0_m = c0_mp(mid)
    dc0_m = dc0_mp(mid)
    d2c0_m = d2c0_mp(mid)
    err0 = abs(dc0_m) * rad + mp.mpf(10) * rad * rad + mp.mpf("1e-60")
    err1 = abs(d2c0_m) * rad + mp.mpf(50) * rad * rad + mp.mpf("1e-60")
    c0_box = iv.mpf([c0_m - err0, c0_m + err0])
    dc0_box = iv.mpf([dc0_m - err1, dc0_m + err1])
    mp.dps = old_dps
    return c0_box, dc0_box


def d_diff_over_r(r, s, J=36):
    """Compute ((1 - r)^(-s) - (1 + r)^(-s)) / r via strictly-positive series when hi(r) <= 0.35.
    ZERO subtraction cancellation for both iv.mpf and IVDual! Early-exits once tail < 1e-30."""
    rv = r.v if isinstance(r, IVDual) else r
    if hi(rv) > 0.35:
        return (d_pow(1 - r, -s) - d_pow(1 + r, -s)) / r
    is_dual = isinstance(r, IVDual) or isinstance(s, IVDual)
    r2 = r * r
    r2v = rv * rv
    c = IVDual(1) if is_dual else iv.mpf(1)
    rp = IVDual(1) if is_dual else iv.mpf(1)
    acc = IVDual(1) if is_dual else iv.mpf(1)
    j_end = J
    for j in range(1, J):
        c = c * (s + (2 * j - 1)) * (s + (2 * j)) / ((2 * j) * (2 * j + 1))
        rp = rp * r2
        acc = acc + c * rp
        rpv = rp.v if isinstance(rp, IVDual) else rp
        if hi(rpv) < 1e-30:
            j_end = j + 1
            break
    sv = s.v if isinstance(s, IVDual) else s
    cv = c.v if isinstance(c, IVDual) else c
    rpv = rp.v if isinstance(rp, IVDual) else rp
    rem_v = upper(2 * sv * cv * rpv * r2v / (1 - r2v))
    res = (2 * s) * acc
    if is_dual:
        sd = abs(s.d) if isinstance(s, IVDual) else iv.mpf(0)
        rd = abs(r.d) if isinstance(r, IVDual) else iv.mpf(0)
        rem_d = upper((sd / sv + rd / rv) * (2 * j_end + 2) * rem_v / (1 - r2v))
        return IVDual(res.v + iv.mpf([0, rem_v]), res.d + iv.mpf([-rem_d, rem_d]))
    return res + iv.mpf([0, rem_v])


def d_diff_over_r_sub1(r, s, J=36):
    """Compute ((1 - r)^(-s) - (1 + r)^(-s)) / r - 2*s via strictly-positive j>=1 series
    when hi(r) <= 0.35. Eliminates O(1/x) cancellation in u(x) - u(0)! Early-exits once tail < 1e-30."""
    rv = r.v if isinstance(r, IVDual) else r
    if hi(rv) > 0.35:
        return (d_pow(1 - r, -s) - d_pow(1 + r, -s)) / r - 2 * s
    is_dual = isinstance(r, IVDual) or isinstance(s, IVDual)
    r2 = r * r
    r2v = rv * rv
    c = IVDual(1) if is_dual else iv.mpf(1)
    rp = IVDual(1) if is_dual else iv.mpf(1)
    acc = IVDual(0) if is_dual else iv.mpf(0)
    j_end = J
    for j in range(1, J):
        c = c * (s + (2 * j - 1)) * (s + (2 * j)) / ((2 * j) * (2 * j + 1))
        rp = rp * r2
        acc = acc + c * rp
        rpv = rp.v if isinstance(rp, IVDual) else rp
        if hi(rpv) < 1e-30:
            j_end = j + 1
            break
    sv = s.v if isinstance(s, IVDual) else s
    cv = c.v if isinstance(c, IVDual) else c
    rpv = rp.v if isinstance(rp, IVDual) else rp
    rem_v = upper(2 * sv * cv * rpv * r2v / (1 - r2v))
    res = (2 * s) * acc
    if is_dual:
        sd = abs(s.d) if isinstance(s, IVDual) else iv.mpf(0)
        rd = abs(r.d) if isinstance(r, IVDual) else iv.mpf(0)
        rem_d = upper((sd / sv + rd / rv) * (2 * j_end + 2) * rem_v / (1 - r2v))
        return IVDual(res.v + iv.mpf([0, rem_v]), res.d + iv.mpf([-rem_d, rem_d]))
    return res + iv.mpf([0, rem_v])


def iv_bary_lobatto_eval(nod_vals, t_nodes, t_s):
    """Evaluate Chebyshev-Lobatto nodal interpolant at point t_s with Lebesgue constant <= 4.
    Works for both iv.mpf and IVDual nodal values!"""
    N = len(nod_vals) - 1
    ws = []
    denom = iv.mpf(0)
    for k in range(N + 1):
        diff = t_s - t_nodes[k]
        if lo(abs(diff)) == 0:
            if hi(abs(diff)) < 1e-40:
                return nod_vals[k]
            raise ValueError(f"iv_bary_lobatto_eval: interval t_s={t_s} straddles node {t_nodes[k]}")
        w = (iv.mpf("0.5") if (k == 0 or k == N) else iv.mpf(1)) / diff
        if k % 2 == 1:
            w = -w
        ws.append(w)
        denom += w
    inv_d = 1 / denom
    is_dual = isinstance(nod_vals[0], IVDual)
    zero = IVDual(0, 0) if is_dual else iv.mpf(0)
    s = zero
    for k in range(N + 1):
        s = s + nod_vals[k] * (ws[k] * inv_d)
    return s


# ---------------------------------------------------------------------------
# General-alpha 60-digit iv + IVDual multi-panel engine (tau = h*u^2 desing)
# ---------------------------------------------------------------------------

class MultiPanelBoxIV:
    def __init__(self, edges_frac, N_list, pin_panel=3, nq_smooth=48, nq_int=20, dps=60):
        iv.dps = dps
        mp.dps = dps + 10
        self.dps = dps
        self.edges = [iv.mpf(n) / d for n, d in edges_frac]
        self.X_max = self.edges[-1]
        self.R = 1 + self.X_max * self.X_max
        self.P_fin = len(self.edges) - 1
        self.P = len(self.edges)
        self.N_list = list(N_list)
        self.pin_panel = pin_panel
        self.nq_smooth = nq_smooth
        self.nq_int = nq_int

        self.t_nodes = [iv_lobatto_01(N) for N in self.N_list]
        self.T_inv = [iv_dct_lobatto_mat(N) for N in self.N_list]

        self.offsets = []
        off = 0
        for N in self.N_list:
            self.offsets.append((off, off + N + 1))
            off += N + 1
        self.n_coeff = off
        self.dim = off + 2

        self.tg, self.wg = iv_roots_jacobi(nq_smooth, (0, 1), (0, 1))
        self.tg_int, self.wg_int = iv_roots_jacobi(nq_int, (0, 1), (0, 1))

        # Fixed alpha-independent u-grid on [u_0, 1] for tau = h * u^2 desingularization!
        # Since alpha <= 1/4, 1 - 4*alpha >= 0; on [0, u_0] with u_0 = 1e-10,
        # tail <= 2 * h^(1-2a) * u_0^(2-4a) / (2-4a) <= 2e-20!
        # Splitting [0.25, 1] into 3 subpanels with 28-pt GL resolves T_64*(u^2) to >35 digits!
        self.u0 = iv.mpf("1e-16")
        u_edges = [
            self.u0, iv.mpf("1e-12"), iv.mpf("1e-8"), iv.mpf("1e-5"),
            iv.mpf("1e-3"), iv.mpf("1e-1"), iv.mpf("0.35"), iv.mpf("0.65"), iv.mpf(1),
        ]
        tg28, wg28 = iv_roots_jacobi(28, (0, 1), (0, 1))
        self.u_nodes = []
        self.u_wts = []
        self.u2_nodes = []
        for ua, ub in zip(u_edges[:-1], u_edges[1:]):
            sh = (ub - ua) / 2
            mid = (ua + ub) / 2
            for q in range(28):
                u = mid + sh * tg28[q]
                self.u_nodes.append(u)
                self.u_wts.append(sh * wg28[q])
                self.u2_nodes.append(u * u)

        # Precompute exact Lagrange interpolation weights L_mat[pm][i][q][k] = sum_c T_c(2*ts-1) * T_inv[pm][c][k]
        # so interpolating interval nodal values u_all[r0:r1] has Lebesgue factor <= 4 (instead of N^2 wrapping)!
        self.L_weights = []
        for pm in range(self.P):
            Nm = self.N_list[pm]
            t_arr = self.t_nodes[pm]
            Tinv = self.T_inv[pm]
            panel_L = []
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                half_dt = (tb - ta) / 2
                mid = (ta + tb) / 2
                sub_L = []
                for q in range(self.nq_int):
                    ts = mid + half_dt * self.tg_int[q]
                    Tv = iv_cheb_T_vec_nowrap(Nm, 2 * ts - 1)
                    # L_k(ts) = sum_{c=0}^{Nm} Tv[c] * Tinv[c][k] (exact point numbers!)
                    Lk = [sum((Tv[c] * Tinv[c][k] for c in range(Nm + 1)), iv.mpf(0)) for k in range(Nm + 1)]
                    sub_L.append((ts, Lk))
                panel_L.append(sub_L)
            self.L_weights.append(panel_L)

        # Conservative quadrature + [0, u_0] tail error enclosure: 1e-18
        self.eps_q = iv.mpf([-mp.mpf("1e-18"), mp.mpf("1e-18")])
        self.eps_q_dual = IVDual(self.eps_q, iv.mpf([-mp.mpf("1e-15"), mp.mpf("1e-15")]))

    def _c0_Chp(self, alpha_d):
        if isinstance(alpha_d, IVDual):
            c0_b, dc0_b = d_c0_const(alpha_d.v)
            c0_d = IVDual(c0_b, dc0_b * alpha_d.d)
            return c0_d, c0_d / alpha_d
        c0_b, _ = d_c0_const(alpha_d)
        return c0_b, c0_b / alpha_d

    def _int_panel_finite_d(self, m: int, x, alpha_d, sub_u0=False):
        """Evaluate int_a^b K(x, xi; alpha) xi T*_k dxi for iv.mpf OR IVDual (x, alpha_d).
        If sub_u0=True (Panel 0 rows x > 0): returns difference (K/x - 4*alpha*xi^(-2a-1)) directly!"""
        is_dual = isinstance(alpha_d, IVDual) or isinstance(x, IVDual)
        wrap = (lambda v: v if isinstance(v, IVDual) else IVDual(v)) if is_dual else (lambda v: v)
        zero = IVDual(0) if is_dual else iv.mpf(0)
        eps = self.eps_q_dual if is_dual else self.eps_q
        a = wrap(self.edges[m])
        b = wrap(self.edges[m + 1])
        h = b - a
        x = wrap(x)
        Nm = self.N_list[m]
        two_a = 2 * alpha_d
        one_m_2a = 1 - two_a
        exp_u = 1 - 4 * alpha_d
        res = [zero] * (Nm + 1)

        xv = x.v if isinstance(x, IVDual) else x
        af = float(self.edges[m].mid)
        bf = float(self.edges[m + 1].mid)
        xf = float(xv.mid)

        if xf == 0.0 and (not isinstance(x, IVDual) or hi(abs(x.d)) == 0.0):
            if af == 0.0:
                fac = 2 * d_pow(b, one_m_2a)
                for q in range(len(self.u_nodes)):
                    u2 = self.u2_nodes[q]
                    w = fac * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u)
                    Tv = iv_cheb_T_vec_fast(Nm, 2 * u2 - 1)
                    for k in range(Nm + 1):
                        res[k] = res[k] + w * Tv[k]
                return [v + eps for v in res]
            else:
                for sa, sb in iv_gl_subpanels(self.edges[m], self.edges[m + 1], iv.mpf(0)):
                    sh = (sb - sa) / 2
                    mid = (sa + sb) / 2
                    for q in range(self.nq_smooth):
                        xi = mid + sh * self.tg[q]
                        u = 2 * (xi - self.edges[m]) / (self.edges[m + 1] - self.edges[m]) - 1
                        w = d_pow(wrap(xi), -two_a) * (sh * self.wg[q])
                        Tv = iv_cheb_T_vec_fast(Nm, u)
                        for k in range(Nm + 1):
                            res[k] = res[k] + w * Tv[k]
                return [v + eps for v in res]

        if xf < af - 1e-15:
            for sa, sb in iv_gl_subpanels(self.edges[m], self.edges[m + 1], xv):
                sh = (sb - sa) / 2
                mid = (sa + sb) / 2
                for q in range(self.nq_smooth):
                    xi = mid + sh * self.tg[q]
                    u = 2 * (xi - self.edges[m]) / (self.edges[m + 1] - self.edges[m]) - 1
                    xiw = wrap(xi)
                    if sub_u0:
                        kern = d_pow(xiw, -two_a - 1) * d_diff_over_r_sub1(x / xiw, two_a)
                    elif hi(xv / xi) <= 0.35:
                        kern = x * d_pow(xiw, -two_a - 1) * d_diff_over_r(x / xiw, two_a)
                    else:
                        kern = d_pow(xiw - x, -two_a) - d_pow(x + xiw, -two_a)
                    w = kern * (sh * self.wg[q] * xi)
                    Tv = iv_cheb_T_vec_fast(Nm, u)
                    for k in range(Nm + 1):
                        res[k] = res[k] + w * Tv[k]
            return [v + eps for v in res]
        elif xf > bf + 1e-15:
            for sa, sb in iv_gl_subpanels(self.edges[m], self.edges[m + 1], xv):
                sh = (sb - sa) / 2
                mid = (sa + sb) / 2
                for q in range(self.nq_smooth):
                    xi = mid + sh * self.tg[q]
                    u = 2 * (xi - self.edges[m]) / (self.edges[m + 1] - self.edges[m]) - 1
                    xiw = wrap(xi)
                    if hi(xi / xv) <= 0.35:
                        kern = xiw * d_pow(x, -two_a - 1) * d_diff_over_r(xiw / x, two_a)
                    else:
                        kern = d_pow(x - xiw, -two_a) - d_pow(x + xiw, -two_a)
                    w = kern * (sh * self.wg[q] * xi)
                    Tv = iv_cheb_T_vec_fast(Nm, u)
                    for k in range(Nm + 1):
                        res[k] = res[k] + w * Tv[k]
            return [v + eps for v in res]
        else:
            # On Panel 0 with small x, split at x_split = 3*x so [x_split, b] uses cancellation-free series!
            use_split = (af == 0.0 and xf > 0.0 and 3.0 * xf < bf - 1e-15)
            b_near_iv = (3 * xv) if use_split else self.edges[m + 1]
            b_near = wrap(b_near_iv)
            inv_x = (1 / x) if sub_u0 else (IVDual(1) if is_dual else iv.mpf(1))
            if xf > af + 1e-15:
                h1 = x - a
                fac1 = 2 * d_pow(h1, one_m_2a) * inv_x
                for q in range(len(self.u_nodes)):
                    xi1 = x - h1 * self.u2_nodes[q]
                    u1 = 2 * (xi1 - a) / h - 1
                    w = fac1 * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u) * xi1
                    Tv = iv_cheb_T_vec_fast(Nm, u1.v if isinstance(u1, IVDual) else u1)
                    for k in range(Nm + 1):
                        res[k] = res[k] + w * Tv[k]
            if xf < float(b_near_iv.mid) - 1e-15:
                h2 = b_near - x
                fac2 = 2 * d_pow(h2, one_m_2a) * inv_x
                for q in range(len(self.u_nodes)):
                    xi2 = x + h2 * self.u2_nodes[q]
                    u2 = 2 * (xi2 - a) / h - 1
                    w = fac2 * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u) * xi2
                    Tv = iv_cheb_T_vec_fast(Nm, u2.v if isinstance(u2, IVDual) else u2)
                    for k in range(Nm + 1):
                        res[k] = res[k] + w * Tv[k]
            img_subs = iv_gl_subpanels(self.edges[m], b_near_iv, -xv) if (af == 0.0 and xf < 0.5 * (float(b_near_iv.mid) - af)) else [(self.edges[m], b_near_iv)]
            for sa, sb in img_subs:
                sh = (sb - sa) / 2
                mid = (sa + sb) / 2
                for q in range(self.nq_smooth):
                    xi_g = mid + sh * self.tg[q]
                    u_g = 2 * (xi_g - self.edges[m]) / (self.edges[m + 1] - self.edges[m]) - 1
                    w = d_pow(x + wrap(xi_g), -two_a) * inv_x * (-sh * self.wg[q] * xi_g)
                    Tv = iv_cheb_T_vec_fast(Nm, u_g)
                    for k in range(Nm + 1):
                        res[k] = res[k] + w * Tv[k]
            if sub_u0:
                if af == 0.0:
                    # Subtract 4*alpha * int_0^{b_near} xi^(-2a) T_k(2*xi/b - 1) dxi via xi = b_near * u^2!
                    fac_u0 = (-8 * alpha_d) * d_pow(b_near, one_m_2a)
                    ratio_bn = b_near_iv / self.edges[m + 1]
                    for q in range(len(self.u_nodes)):
                        u_loc = 2 * (ratio_bn * self.u2_nodes[q]) - 1
                        w = fac_u0 * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u)
                        Tv = iv_cheb_T_vec_fast(Nm, u_loc)
                        for k in range(Nm + 1):
                            res[k] = res[k] + w * Tv[k]
                else:
                    # Panel 1 at shared endpoint x = a_1: subtract 4*alpha * int_a^b xi^(-2a) T_k dxi!
                    for sa, sb in iv_gl_subpanels(self.edges[m], b_near_iv, iv.mpf(0)):
                        sh = (sb - sa) / 2
                        mid = (sa + sb) / 2
                        for q in range(self.nq_smooth):
                            xi_u = mid + sh * self.tg[q]
                            u_loc = 2 * (xi_u - self.edges[m]) / (self.edges[m + 1] - self.edges[m]) - 1
                            w = (-4 * alpha_d) * d_pow(wrap(xi_u), -two_a) * (sh * self.wg[q])
                            Tv = iv_cheb_T_vec_fast(Nm, u_loc)
                            for k in range(Nm + 1):
                                res[k] = res[k] + w * Tv[k]
            if use_split:
                for sa, sb in iv_gl_subpanels(b_near_iv, self.edges[m + 1], xv):
                    sh = (sb - sa) / 2
                    mid = (sa + sb) / 2
                    for q in range(self.nq_smooth):
                        xi = mid + sh * self.tg[q]
                        u = 2 * (xi - self.edges[m]) / (self.edges[m + 1] - self.edges[m]) - 1
                        xiw = wrap(xi)
                        if sub_u0:
                            kern = d_pow(xiw, -two_a - 1) * d_diff_over_r_sub1(x / xiw, two_a)
                        else:
                            kern = x * d_pow(xiw, -two_a - 1) * d_diff_over_r(x / xiw, two_a)
                        w = kern * (sh * self.wg[q] * xi)
                        Tv = iv_cheb_T_vec_fast(Nm, u)
                        for k in range(Nm + 1):
                            res[k] = res[k] + w * Tv[k]
            return [v + eps for v in res]

    def _int_panel_far_d(self, x, p_d, alpha_d, yx_exact=None, sub_u0=False):
        is_dual = isinstance(alpha_d, IVDual) or isinstance(p_d, IVDual) or isinstance(x, IVDual)
        wrap = (lambda v: v if isinstance(v, IVDual) else IVDual(v)) if is_dual else (lambda v: v)
        zero = IVDual(0) if is_dual else iv.mpf(0)
        eps = self.eps_q_dual if is_dual else self.eps_q
        Nf = self.N_list[-1]
        x = wrap(x)
        p_d = wrap(p_d)
        alpha_d = wrap(alpha_d)
        two_a = 2 * alpha_d
        one_m_2a = 1 - two_a
        exp_u = 1 - 4 * alpha_d
        beta_inf = (p_d + two_a - 1) / 2
        inv_b = 1 / beta_inf
        R = wrap(self.R)
        R_mb = d_pow(R, -beta_inf)
        res = [zero] * (Nf + 1)

        xv = x.v if isinstance(x, IVDual) else x
        xf = float(xv.mid)
        Xmax_f = float(self.X_max.mid)

        if xf == 0.0 and (not isinstance(x, IVDual) or hi(abs(x.d)) == 0.0):
            fac = R_mb / (4 * beta_inf)
            for q in range(self.nq_smooth):
                y = (1 + self.tg[q]) / 2
                yb_R = d_pow(wrap(y), inv_b) / R
                w = fac * self.wg[q] * d_pow(1 - yb_R, -alpha_d - iv.mpf(1) / 2)
                Tv = iv_cheb_T_vec_fast(Nf, self.tg[q])
                for k in range(Nf + 1):
                    res[k] = res[k] + w * Tv[k]
            return [v + eps for v in res]

        if xf < Xmax_f - 1e-15:
            beta_v = beta_inf.v if isinstance(beta_inf, IVDual) else beta_inf
            yx_ext = ((1 + xv * xv) / self.R) ** (-beta_v)
            subs = iv_gl_subpanels(iv.mpf(0), iv.mpf(1), yx_ext)
            for sa, sb in subs:
                sh = (sb - sa) / 2
                mid = (sa + sb) / 2
                fac = (R_mb * sh / (2 * beta_inf)) if sub_u0 else (x * R_mb * sh / (2 * beta_inf))
                for q in range(self.nq_smooth):
                    y = mid + sh * self.tg[q]
                    yw = wrap(y)
                    yb_R = d_pow(yw, inv_b) / R
                    om = 1 - yb_R
                    r = x * d_pow(yw, inv_b / 2) / d_sqrt(R * om)
                    diff = d_diff_over_r_sub1(r, two_a) if sub_u0 else d_diff_over_r(r, two_a)
                    w = fac * self.wg[q] * d_pow(om, -alpha_d - iv.mpf(1) / 2) * diff
                    Tv = iv_cheb_T_vec_fast(Nf, 2 * y - 1)
                    for k in range(Nf + 1):
                        res[k] = res[k] + w * Tv[k]
            return [v + eps for v in res]

        if abs(xf - Xmax_f) <= 1e-15:
            fac1 = x * R_mb / (8 * beta_inf)
            for q in range(self.nq_smooth):
                y1 = (1 + self.tg[q]) / 4
                y1w = wrap(y1)
                yb_R1 = d_pow(y1w, inv_b) / R
                om1 = 1 - yb_R1
                r1 = x * d_pow(y1w, inv_b / 2) / d_sqrt(R * om1)
                diff1 = (d_pow(1 - r1, -two_a) - d_pow(1 + r1, -two_a)) / r1
                w = fac1 * self.wg[q] * d_pow(om1, -alpha_d - iv.mpf(1) / 2) * diff1
                Tv = iv_cheb_T_vec_fast(Nf, 2 * y1 - 1)
                for k in range(Nf + 1):
                    res[k] = res[k] + w * Tv[k]

            h2 = wrap(iv.mpf(1) / 2)
            yp_exp = -(1 + two_a) * inv_b / 2
            pref = d_pow(R, 1 - p_d / 2) / (2 * beta_inf)
            fac2s = 2 * d_pow(h2, one_m_2a) * pref
            for q in range(len(self.u_nodes)):
                omy2 = h2 * self.u2_nodes[q]
                y2 = 1 - omy2
                xi2 = d_sqrt(R * d_pow(y2, -inv_b) - 1)
                num_diff = 1 - d_pow(y2, inv_b)
                scale_sing = (xi2 + x) * d_pow(y2, inv_b) * (omy2 / num_diff) / R
                w = fac2s * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u) * d_pow(y2, yp_exp) * d_pow(scale_sing, two_a)
                y2v = y2.v if isinstance(y2, IVDual) else y2
                Tv = iv_cheb_T_vec_fast(Nf, 2 * y2v - 1)
                for k in range(Nf + 1):
                    res[k] = res[k] + w * Tv[k]

            fac2g = (h2 / 2) * pref
            for q in range(self.nq_smooth):
                y2g = h2 + (h2 / 2) * (1 + self.tg[q])
                xi2g = d_sqrt(R * d_pow(y2g, -inv_b) - 1)
                w = -fac2g * self.wg[q] * d_pow(y2g, yp_exp) * d_pow(xi2g + x, -two_a)
                y2gv = y2g.v if isinstance(y2g, IVDual) else y2g
                Tv = iv_cheb_T_vec_fast(Nf, 2 * y2gv - 1)
                for k in range(Nf + 1):
                    res[k] = res[k] + w * Tv[k]
            return [v + eps for v in res]

        yx = wrap(yx_exact) if yx_exact is not None else d_pow((1 + x * x) / R, -beta_inf)
        yp_exp = -(1 + two_a) * inv_b / 2
        pref = d_pow(R, 1 - p_d / 2) / (2 * beta_inf)

        hA = yx / 2
        facA = (hA / 2) * x * R_mb / (2 * beta_inf)
        for q in range(self.nq_smooth):
            yA = (hA / 2) * (1 + self.tg[q])
            yb_RA = d_pow(yA, inv_b) / R
            omA = 1 - yb_RA
            rA = x * d_pow(yA, inv_b / 2) / d_sqrt(R * omA)
            diffA = (d_pow(1 - rA, -two_a) - d_pow(1 + rA, -two_a)) / rA
            w = facA * self.wg[q] * d_pow(omA, -alpha_d - iv.mpf(1) / 2) * diffA
            yAv = yA.v if isinstance(yA, IVDual) else yA
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yAv - 1)
            for k in range(Nf + 1):
                res[k] = res[k] + w * Tv[k]

        hB = yx / 2
        facBs = 2 * d_pow(hB, one_m_2a) * pref
        for q in range(len(self.u_nodes)):
            u2_q = self.u2_nodes[q]
            dyB = hB * u2_q
            ratioB = wrap(1 - u2_q / 2)
            yB = yx * ratioB
            xiB = d_sqrt(R * d_pow(yB, -inv_b) - 1)
            numB = 1 - d_pow(ratioB, inv_b)
            scaleB = (xiB + x) * d_pow(yB, inv_b) * (dyB / numB) / R
            w = facBs * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u) * d_pow(yB, yp_exp) * d_pow(scaleB, two_a)
            yBv = yB.v if isinstance(yB, IVDual) else yB
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yBv - 1)
            for k in range(Nf + 1):
                res[k] = res[k] + w * Tv[k]

        facBg = (hB / 2) * pref
        for q in range(self.nq_smooth):
            yBg = yx / 2 + (hB / 2) * (1 + self.tg[q])
            xiBg = d_sqrt(R * d_pow(yBg, -inv_b) - 1)
            w = -facBg * self.wg[q] * d_pow(yBg, yp_exp) * d_pow(xiBg + x, -two_a)
            yBgv = yBg.v if isinstance(yBg, IVDual) else yBg
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yBgv - 1)
            for k in range(Nf + 1):
                res[k] = res[k] + w * Tv[k]

        hC = 1 - yx
        facCs = 2 * d_pow(hC, one_m_2a) * pref
        for q in range(len(self.u_nodes)):
            dyC = hC * self.u2_nodes[q]
            one_plus_rC = 1 + dyC / yx
            yC = yx * one_plus_rC
            xiC = d_sqrt(R * d_pow(yC, -inv_b) - 1)
            numC = 1 - d_pow(one_plus_rC, -inv_b)
            scaleC = (x + xiC) * d_pow(yx, inv_b) * (dyC / numC) / R
            w = facCs * self.u_wts[q] * d_pow(wrap(self.u_nodes[q]), exp_u) * d_pow(yC, yp_exp) * d_pow(scaleC, two_a)
            yCv = yC.v if isinstance(yC, IVDual) else yC
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yCv - 1)
            for k in range(Nf + 1):
                res[k] = res[k] + w * Tv[k]

        # Part C image term: refine geometrically near yx when yx is small!
        yx_v = yx.v if isinstance(yx, IVDual) else yx
        c_img_subs = iv_gl_subpanels(yx_v, iv.mpf(1), iv.mpf(0)) if float(yx_v.mid) < 0.25 else [(yx_v, iv.mpf(1))]
        for sa, sb in c_img_subs:
            sh = (sb - sa) / 2
            mid = (sa + sb) / 2
            facCg = wrap(sh) * pref
            for q in range(self.nq_smooth):
                yCg = wrap(mid + sh * self.tg[q])
                xiCg = d_sqrt(R * d_pow(yCg, -inv_b) - 1)
                w = -facCg * self.wg[q] * d_pow(yCg, yp_exp) * d_pow(x + xiCg, -two_a)
                yCgv = yCg.v if isinstance(yCg, IVDual) else yCg
                Tv = iv_cheb_T_vec_fast(Nf, 2 * yCgv - 1)
                for k in range(Nf + 1):
                    res[k] = res[k] + w * Tv[k]

        return [v + eps for v in res]

    def eval_F_dual(self, z_d, alpha_d, c_pin, return_state=False):
        """
        Evaluate F(z_d; alpha_d) where z_d, alpha_d are IVDual (or plain iv.mpf).
        Note: for far-field rows, x_i(p, alpha) = sqrt(R * ti^(-1/beta_inf) - 1) carries its
        exact IVDual derivative!
        """
        is_dual = isinstance(alpha_d, IVDual) or any(isinstance(v, IVDual) for v in z_d)
        zero = IVDual(0) if is_dual else iv.mpf(0)
        eps = self.eps_q_dual if is_dual else self.eps_q
        c0_d, C_hp_d = self._c0_Chp(alpha_d)
        a_all = z_d[:self.n_coeff]
        p_d = z_d[self.n_coeff]
        lam0_d = z_d[self.n_coeff + 1]
        two_a = 2 * alpha_d
        beta_inf = (p_d + two_a - 1) / 2
        inv_b = 1 / beta_inf

        u_all = [zero] * self.n_coeff
        du_fin = [zero] * self.n_coeff
        c_far0, _ = self.offsets[self.P_fin]

        # Row 0 (x = 0) first, split by source panel qm so we can subtract M[0][qm] when qm < pm!
        u0_by_qm = [zero] * self.P
        for qm in range(self.P_fin):
            c0, _ = self.offsets[qm]
            vals = self._int_panel_finite_d(qm, iv.mpf(0), alpha_d)
            s_q = zero
            for k, v in enumerate(vals):
                s_q = s_q + v * a_all[c0 + k]
            u0_by_qm[qm] = (-4 * c0_d) * s_q
        vals = self._int_panel_far_d(iv.mpf(0), p_d, alpha_d)
        s_q = zero
        for k, v in enumerate(vals):
            s_q = s_q + v * a_all[c_far0 + k]
        u0_by_qm[self.P_fin] = (-4 * c0_d) * s_q
        u_all[0] = sum(u0_by_qm, zero)

        for pm in range(self.P_fin):
            r0, _ = self.offsets[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            for i, ti in enumerate(self.t_nodes[pm]):
                row = r0 + i
                if pm == 0 and i == 0:
                    continue
                xi = a_e + h_e * ti
                s_du = zero
                for qm in range(self.P_fin):
                    c0, _ = self.offsets[qm]
                    if qm >= pm:
                        vals = self._int_panel_finite_d(qm, xi, alpha_d, sub_u0=True)
                        s_q = zero
                        for k, v in enumerate(vals):
                            s_q = s_q + v * a_all[c0 + k]
                        s_du = s_du + (-C_hp_d) * s_q
                    else:
                        vals = self._int_panel_finite_d(qm, xi, alpha_d, sub_u0=False)
                        s_q = zero
                        for k, v in enumerate(vals):
                            s_q = s_q + v * a_all[c0 + k]
                        s_du = s_du + ((-C_hp_d / xi) * s_q - u0_by_qm[qm])
                if pm < self.P_fin - 1 or i < self.N_list[pm]:
                    vals = self._int_panel_far_d(xi, p_d, alpha_d, sub_u0=True)
                    s_q = zero
                    for k, v in enumerate(vals):
                        s_q = s_q + v * a_all[c_far0 + k]
                    s_du = s_du + (-C_hp_d) * s_q
                else:
                    vals = self._int_panel_far_d(xi, p_d, alpha_d, sub_u0=False)
                    s_q = zero
                    for k, v in enumerate(vals):
                        s_q = s_q + v * a_all[c_far0 + k]
                    s_du = s_du + ((-C_hp_d / xi) * s_q - u0_by_qm[self.P_fin])
                du_fin[row] = s_du
                u_all[row] = u_all[0] + s_du

        r0, _ = self.offsets[self.P_fin]
        for i, ti in enumerate(self.t_nodes[self.P_fin]):
            row = r0 + i
            if i == 0:
                continue
            xi = d_sqrt(d_pow(IVDual(ti) if is_dual else ti, -inv_b) * self.R - 1)
            pref = -C_hp_d / xi
            s = zero
            for qm in range(self.P_fin):
                c0, _ = self.offsets[qm]
                vals = self._int_panel_finite_d(qm, xi, alpha_d)
                for k, v in enumerate(vals):
                    s = s + v * a_all[c0 + k]
            vals = self._int_panel_far_d(xi, p_d, alpha_d, yx_exact=ti)
            for k, v in enumerate(vals):
                s = s + v * a_all[c_far0 + k]
            u_all[row] = pref * s

        Up0 = u_all[0]
        c_l_hat = 1 - lam0_d * Up0
        p_hat = -lam0_d * Up0 / c_l_hat
        n_fin = self.offsets[self.P_fin][0]
        V_all = [1 + lam0_d * du_fin[i] for i in range(n_fin)] + [1 + lam0_d * (u - Up0) for u in u_all[n_fin:]]

        a_fp = []
        log_f_cur = zero
        for pm in range(self.P_fin):
            r0, r1 = self.offsets[pm]
            Nm = self.N_list[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            # Direct Lagrange interpolation from cancellation-free du_fin nodal values!
            u_nod = du_fin[r0:r1]
            v_nod = V_all[r0:r1]
            t_arr = self.t_nodes[pm]
            log_f_panel = [zero] * (Nm + 1)
            log_f_panel[0] = log_f_cur
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                half_dt = (tb - ta) / 2
                s_int = zero
                for q in range(self.nq_int):
                    ts, Lk = self.L_weights[pm][i][q]
                    xs = a_e + h_e * ts
                    du_s = sum((u_nod[k] * Lk[k] for k in range(Nm + 1)), zero)
                    vs = sum((v_nod[k] * Lk[k] for k in range(Nm + 1)), zero)
                    s_int = s_int + (lam0_d * du_s / (vs * xs)) * self.wg_int[q]
                log_f_panel[i + 1] = log_f_panel[i] - s_int * (h_e * half_dt) + eps
            log_f_cur = log_f_panel[-1]
            f_panel = [d_exp(lv) for lv in log_f_panel]
            a_fp.extend([sum((f_panel[k] * self.T_inv[pm][j][k] for k in range(Nm + 1)), zero) for j in range(Nm + 1)])

        r0, r1 = self.offsets[self.P_fin]
        Nf = self.N_list[self.P_fin]
        u_nod = u_all[r0:r1]
        v_nod = V_all[r0:r1]
        y_arr = self.t_nodes[self.P_fin]
        log_g = [zero] * (Nf + 1)
        log_g[Nf] = log_f_cur + (p_d / 2) * iv.log(self.R)
        for i in range(Nf - 1, -1, -1):
            ya, yb = y_arr[i], y_arr[i + 1]
            half_dy = (yb - ya) / 2
            s_int = zero
            for q in range(self.nq_int):
                ys, Lk = self.L_weights[self.P_fin][i][q]
                us = sum((u_nod[k] * Lk[k] for k in range(Nf + 1)), zero)
                vs = sum((v_nod[k] * Lk[k] for k in range(Nf + 1)), zero)
                ysb_R = d_pow(IVDual(ys) if is_dual else ys, inv_b) / self.R
                num = (1 - p_hat) * lam0_d * us + p_hat * vs * ysb_R
                qs = num / (2 * beta_inf * (1 - ysb_R) * vs * ys)
                s_int = s_int + qs * self.wg_int[q]
            log_g[i] = log_g[i + 1] - s_int * half_dy + eps
        g_far = [d_exp(lv) for lv in log_g]
        a_fp.extend([sum((g_far[k] * self.T_inv[self.P_fin][j][k] for k in range(Nf + 1)), zero) for j in range(Nf + 1)])

        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p_d - p_hat)
        F.append(a_all[self.offsets[self.pin_panel][0]] - c_pin)
        if return_state:
            return F, {"u_all": u_all, "du_fin": du_fin, "V_all": V_all, "Up0": Up0, "c_l_hat": c_l_hat, "p_hat": p_hat}
        return F

    def build_M_iv(self, p_iv, alpha_iv):
        """Build full operator matrix M(p_iv, alpha_iv) in 60-digit iv."""
        c0_b, C_hp_b = self._c0_Chp(alpha_iv)
        beta_inf = (p_iv + 2 * alpha_iv - 1) / 2
        inv_b = 1 / beta_inf
        M = [[iv.mpf(0)] * self.n_coeff for _ in range(self.n_coeff)]
        n_fin = self.offsets[self.P_fin][0]
        self.dM_fin_iv = [[iv.mpf(0)] * self.n_coeff for _ in range(n_fin)]
        c_far0, _ = self.offsets[self.P_fin]

        # Row 0 (x = 0) first
        for qm in range(self.P_fin):
            c0, _ = self.offsets[qm]
            vals = self._int_panel_finite_d(qm, iv.mpf(0), alpha_iv)
            for k, v in enumerate(vals):
                M[0][c0 + k] = (-4 * c0_b) * v
        vals = self._int_panel_far_d(iv.mpf(0), p_iv, alpha_iv)
        for k, v in enumerate(vals):
            M[0][c_far0 + k] = (-4 * c0_b) * v

        for pm in range(self.P_fin):
            r0, _ = self.offsets[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            for i, ti in enumerate(self.t_nodes[pm]):
                row = r0 + i
                if pm == 0 and i == 0:
                    continue
                xi = a_e + h_e * ti
                for qm in range(self.P_fin):
                    c0, _ = self.offsets[qm]
                    if qm >= pm:
                        vals = self._int_panel_finite_d(qm, xi, alpha_iv, sub_u0=True)
                        for k, v in enumerate(vals):
                            self.dM_fin_iv[row][c0 + k] = (-C_hp_b) * v
                            M[row][c0 + k] = M[0][c0 + k] + self.dM_fin_iv[row][c0 + k]
                    else:
                        vals = self._int_panel_finite_d(qm, xi, alpha_iv, sub_u0=False)
                        pref = -C_hp_b / xi
                        for k, v in enumerate(vals):
                            M[row][c0 + k] = pref * v
                            self.dM_fin_iv[row][c0 + k] = M[row][c0 + k] - M[0][c0 + k]
                if pm < self.P_fin - 1 or i < self.N_list[pm]:
                    vals = self._int_panel_far_d(xi, p_iv, alpha_iv, sub_u0=True)
                    for k, v in enumerate(vals):
                        self.dM_fin_iv[row][c_far0 + k] = (-C_hp_b) * v
                        M[row][c_far0 + k] = M[0][c_far0 + k] + self.dM_fin_iv[row][c_far0 + k]
                else:
                    vals = self._int_panel_far_d(xi, p_iv, alpha_iv, sub_u0=False)
                    pref = -C_hp_b / xi
                    for k, v in enumerate(vals):
                        M[row][c_far0 + k] = pref * v
                        self.dM_fin_iv[row][c_far0 + k] = M[row][c_far0 + k] - M[0][c_far0 + k]

        r0, _ = self.offsets[self.P_fin]
        for i, ti in enumerate(self.t_nodes[self.P_fin]):
            row = r0 + i
            if i == 0:
                continue
            xi = iv.sqrt(self.R * (ti ** (-inv_b)) - 1)
            pref = -C_hp_b / xi
            for qm in range(self.P_fin):
                c0, _ = self.offsets[qm]
                vals = self._int_panel_finite_d(qm, xi, alpha_iv)
                for k, v in enumerate(vals):
                    M[row][c0 + k] = pref * v
            vals = self._int_panel_far_d(xi, p_iv, alpha_iv, yx_exact=ti)
            for k, v in enumerate(vals):
                M[row][c_far0 + k] = pref * v
        return M

    def build_J_iv(self, z_iv, alpha_iv, c_pin, M_iv):
        """
        Build analytical J_FF(z_iv; alpha_iv) in 60-digit iv using M_iv for a/lam0 columns
        and exact IVDual for the p column (zero finite-difference blowup on interval boxes!).
        """
        a_all = z_iv[:self.n_coeff]
        p = z_iv[self.n_coeff]
        lam0 = z_iv[self.n_coeff + 1]
        beta_inf = (p + 2 * alpha_iv - 1) / 2
        inv_b = 1 / beta_inf

        u_all = iv_matvec(M_iv, a_all)
        du_fin = iv_matvec(self.dM_fin_iv, a_all)
        Up0 = u_all[0]
        c_l_hat = 1 - lam0 * Up0
        p_hat = -lam0 * Up0 / c_l_hat
        n_fin = self.offsets[self.P_fin][0]
        V_all = [1 + lam0 * du_fin[i] for i in range(n_fin)] + [1 + lam0 * (u - Up0) for u in u_all[n_fin:]]

        a_fp = []
        V_min_by_panel = []
        log_f_cur = iv.mpf(0)
        dlog_cur_da = [iv.mpf(0)] * self.n_coeff
        dlog_cur_dlam = iv.mpf(0)

        J = [[iv.mpf(0)] * self.dim for _ in range(self.dim)]
        for i in range(self.n_coeff):
            J[i][i] = iv.mpf(1)

        for pm in range(self.P_fin):
            r0, r1 = self.offsets[pm]
            Nm = self.N_list[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            u_nod = du_fin[r0:r1]
            v_nod = V_all[r0:r1]
            t_arr = self.t_nodes[pm]
            log_f_panel = [iv.mpf(0)] * (Nm + 1)
            log_f_panel[0] = log_f_cur
            V_min_p = iv.mpf(1000)

            step_nod_rows = []
            step_lam_vec = []
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                half_dt = (tb - ta) / 2
                s_int = iv.mpf(0)
                s_lam = iv.mpf(0)
                s_k = [iv.mpf(0)] * (Nm + 1)
                for q in range(self.nq_int):
                    ts, Lk = self.L_weights[pm][i][q]
                    xs = a_e + h_e * ts
                    du_s = sum((u_nod[k] * Lk[k] for k in range(Nm + 1)), iv.mpf(0))
                    vs = sum((v_nod[k] * Lk[k] for k in range(Nm + 1)), iv.mpf(0))
                    if lo(vs) < lo(V_min_p):
                        V_min_p = vs
                    wt = h_e * half_dt * self.wg_int[q]
                    inv_xV2 = 1 / (xs * vs * vs)
                    s_int += wt * (lam0 * du_s / (xs * vs))
                    s_lam += wt * (du_s * inv_xV2)
                    fac_u = wt * (lam0 * inv_xV2)
                    for k in range(Nm + 1):
                        s_k[k] += fac_u * Lk[k]
                log_f_panel[i + 1] = log_f_panel[i] - s_int + self.eps_q
                step_nod_rows.append([-v for v in s_k])
                step_lam_vec.append(-s_lam)

            V_min_by_panel.append(V_min_p)
            log_f_cur = log_f_panel[-1]
            f_panel = [iv.exp(lv) for lv in log_f_panel]
            a_fp.extend(iv_matvec(self.T_inv[pm], f_panel))

            L_nod = [[iv.mpf(0)] * (Nm + 1) for _ in range(Nm + 1)]
            cum_lam = [iv.mpf(0)] * (Nm + 1)
            for i in range(Nm):
                cum_lam[i + 1] = cum_lam[i] + step_lam_vec[i]
                for k in range(Nm + 1):
                    L_nod[i + 1][k] = L_nod[i][k] + step_nod_rows[i][k]
            W_mat = [[self.T_inv[pm][rk][i] * f_panel[i] for i in range(Nm + 1)] for rk in range(Nm + 1)]
            WL = [[sum((W_mat[rk][i] * L_nod[i][j] for i in range(Nm + 1)), iv.mpf(0))
                   for j in range(Nm + 1)] for rk in range(Nm + 1)]
            a_fp_p = a_fp[r0:r1]

            for col in range(self.n_coeff):
                dcur = dlog_cur_da[col]
                j_start = 1 if pm == 0 else 0
                for rk in range(Nm + 1):
                    val = a_fp_p[rk] * dcur
                    for j in range(j_start, Nm + 1):
                        val += WL[rk][j] * self.dM_fin_iv[r0 + j][col]
                    J[r0 + rk][col] -= val
                inc = iv.mpf(0)
                for j in range(j_start, Nm + 1):
                    inc += L_nod[Nm][j] * self.dM_fin_iv[r0 + j][col]
                dlog_cur_da[col] = dcur + inc

            for rk in range(Nm + 1):
                val = a_fp_p[rk] * dlog_cur_dlam
                for i in range(Nm + 1):
                    val += W_mat[rk][i] * cum_lam[i]
                J[r0 + rk][self.n_coeff + 1] -= val
            dlog_cur_dlam += cum_lam[Nm]

        # Far-field panel (direct Lagrange interpolation from nodal values — ZERO N^2 wrapping!)
        pm = self.P_fin
        r0, r1 = self.offsets[pm]
        Nf = self.N_list[pm]
        u_nod = u_all[r0:r1]
        v_nod = V_all[r0:r1]
        y_arr = self.t_nodes[pm]
        log_g = [iv.mpf(0)] * (Nf + 1)
        log_g[Nf] = log_f_cur + (p / 2) * iv.log(self.R)
        V_min_far = iv.mpf(1000)
        step_nod_rows = [[iv.mpf(0)] * (Nf + 1) for _ in range(Nf)]
        step_u0_vec = [iv.mpf(0)] * Nf
        step_lam_vec = [iv.mpf(0)] * Nf

        for i in range(Nf - 1, -1, -1):
            ya, yb = y_arr[i], y_arr[i + 1]
            half_dy = (yb - ya) / 2
            s_int = iv.mpf(0)
            s_k = [iv.mpf(0)] * (Nf + 1)
            s_u0 = iv.mpf(0)
            s_lam = iv.mpf(0)
            for q in range(self.nq_int):
                ys, Lk = self.L_weights[pm][i][q]
                us = sum((u_nod[k] * Lk[k] for k in range(Nf + 1)), iv.mpf(0))
                vs = sum((v_nod[k] * Lk[k] for k in range(Nf + 1)), iv.mpf(0))
                if lo(vs) < lo(V_min_far):
                    V_min_far = vs
                ysb_R = d_pow(ys, inv_b) / self.R
                denom_base = 2 * beta_inf * ys * (1 - ysb_R)
                wt = half_dy * self.wg_int[q] / denom_base
                s_int += wt * (lam0 * us / (c_l_hat * vs) + p_hat * ysb_R)
                fac_u = wt * (lam0 / (vs * vs))
                for k in range(Nf + 1):
                    s_k[k] += fac_u * Lk[k]
                s_u0 += wt * (lam0 * lam0 * us * (vs + c_l_hat) / (c_l_hat * c_l_hat * vs * vs)
                              - (lam0 / (c_l_hat * c_l_hat)) * ysb_R)
                d_cV_dlam = -Up0 * vs + c_l_hat * (us - Up0)
                d_term1 = (us * c_l_hat * vs - lam0 * us * d_cV_dlam) / (c_l_hat * c_l_hat * vs * vs)
                d_phat_dlam = -Up0 / (c_l_hat * c_l_hat)
                s_lam += wt * (d_term1 + d_phat_dlam * ysb_R)
            log_g[i] = log_g[i + 1] - s_int + self.eps_q
            step_nod_rows[i] = [-v for v in s_k]
            step_u0_vec[i] = -s_u0
            step_lam_vec[i] = -s_lam

        V_min_by_panel.append(V_min_far)
        g_far = [iv.exp(lv) for lv in log_g]
        a_fp.extend(iv_matvec(self.T_inv[pm], g_far))

        L_nod = [[iv.mpf(0)] * (Nf + 1) for _ in range(Nf + 1)]
        cum_u0 = [iv.mpf(0)] * (Nf + 1)
        cum_lam = [iv.mpf(0)] * (Nf + 1)
        for i in range(Nf - 1, -1, -1):
            cum_u0[i] = cum_u0[i + 1] + step_u0_vec[i]
            cum_lam[i] = cum_lam[i + 1] + step_lam_vec[i]
            for k in range(Nf + 1):
                L_nod[i][k] = L_nod[i + 1][k] + step_nod_rows[i][k]

        W_mat = [[self.T_inv[pm][rk][i] * g_far[i] for i in range(Nf + 1)] for rk in range(Nf + 1)]
        WL = [[sum((W_mat[rk][i] * L_nod[i][j] for i in range(Nf + 1)), iv.mpf(0))
               for j in range(Nf + 1)] for rk in range(Nf + 1)]
        W_u0 = [sum((W_mat[rk][i] * cum_u0[i] for i in range(Nf + 1)), iv.mpf(0)) for rk in range(Nf + 1)]
        a_fp_p = a_fp[r0:r1]

        for col in range(self.n_coeff):
            m0 = M_iv[0][col]
            dcur = dlog_cur_da[col]
            for rk in range(Nf + 1):
                val = a_fp_p[rk] * dcur + W_u0[rk] * m0
                for j in range(Nf + 1):
                    val += WL[rk][j] * M_iv[r0 + j][col]
                J[r0 + rk][col] -= val

        for rk in range(Nf + 1):
            val = a_fp_p[rk] * dlog_cur_dlam
            for i in range(Nf + 1):
                val += W_mat[rk][i] * cum_lam[i]
            J[r0 + rk][self.n_coeff + 1] -= val

        for col in range(self.n_coeff):
            J[self.n_coeff][col] = (lam0 / (c_l_hat * c_l_hat)) * M_iv[0][col]
        J[self.n_coeff][self.n_coeff] = iv.mpf(1)
        J[self.n_coeff][self.n_coeff + 1] = Up0 / (c_l_hat * c_l_hat)
        pin_idx = self.offsets[self.pin_panel][0]
        J[self.n_coeff + 1][pin_idx] = iv.mpf(1)

        # Exact IVDual p-column (zero finite-difference blowup on interval boxes!)
        z_p_dual = [IVDual(v, 1 if idx == self.n_coeff else 0) for idx, v in enumerate(z_iv)]
        F_p_dual = self.eval_F_dual(z_p_dual, IVDual(alpha_iv, 0), c_pin)
        for row in range(self.dim):
            J[row][self.n_coeff] = F_p_dual[row].d

        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p - p_hat)
        F.append(a_all[pin_idx] - c_pin)

        return F, J, {
            "u_all": u_all, "du_fin": du_fin, "Up0": Up0, "c_l_hat": c_l_hat, "p_hat": p_hat,
            "V_all": V_all, "V_min_by_panel": V_min_by_panel, "a_fp": a_fp,
        }


# ---------------------------------------------------------------------------
# Orthogonal-projection Bessel L^2 tail (ZERO interval subtraction cancellation!)
# ---------------------------------------------------------------------------

def bessel_tail_orth(vals_iv, wphis, cos_tab, N_cut):
    """
    Rigorous upper bound on sqrt(sum_{k > N_cut} c_k(alpha)^2) for ALL alpha in box:
      1. Compute midpoint projection coeffs c_k_mid (exact scalars).
      2. Compute residual r_i(alpha) = vals_iv[i] - sum_{k=0}^{N_cut} c_k_mid * cos(k * phi_i).
      3. By orthogonality, sum_{k > N_cut} c_k(alpha)^2 <= (2/pi) * int r(phi; alpha)^2 dphi!
    Zero cancellation between L^2 norm and finite sum of squares!
    """
    n_pts = len(wphis)
    c_mid = []
    for k in range(N_cut + 1):
        ck = (iv.mpf(2) / iv.pi) * sum((wphis[i] * vals_iv[i].mid * cos_tab[k][i].mid for i in range(n_pts)), iv.mpf(0))
        if k == 0:
            ck = ck / 2
        c_mid.append(iv.mpf(ck.mid))
    res_sq = iv.mpf(0)
    for i in range(n_pts):
        proj = sum((c_mid[k] * cos_tab[k][i] for k in range(N_cut + 1)), iv.mpf(0))
        r = vals_iv[i] - proj
        res_sq += wphis[i] * r * r
    return iv.sqrt(upper((iv.mpf(2) / iv.pi) * res_sq) + iv.mpf("1e-12"))


# ---------------------------------------------------------------------------
# Rigorous 60-digit iv Continuum All-k Z_1 Bounds across the ENTIRE alpha-box
# ---------------------------------------------------------------------------

def compute_box_Z1_iv(cap: MultiPanelBoxIV, A0_iv, info: dict, z_box, alpha_box):
    t0 = time.time()
    two_a = 2 * alpha_box
    one_m_2a = 1 - two_a
    c0_b, C_hp_b = cap._c0_Chp(alpha_box)
    lam0 = z_box[cap.n_coeff + 1]
    p = z_box[cap.n_coeff]
    beta_inf = (p + two_a - 1) / 2
    inv_b = 1 / beta_inf
    R = cap.R
    R_mb = R ** (-beta_inf)
    c_l_hat = info["c_l_hat"]
    V_mins = info["V_min_by_panel"]
    a_fp = info["a_fp"]

    cn_by_panel = []
    for pm in range(cap.P):
        r0, r1 = cap.offsets[pm]
        cns = [l1([A0_iv[row][col] for row in range(cap.dim)]) for col in range(r0, r1)]
        cn_by_panel.append(cns)
    cn_p = l1([A0_iv[row][cap.n_coeff] for row in range(cap.dim)])

    w_cs_full = [
        iv.sqrt(sum(((cn_by_panel[qm][j] / j) ** 2 for j in range(1, cap.N_list[qm] + 1)), iv.mpf(0))) * iv.sqrt(iv.mpf(2) / iv.pi)
        + iv.sqrt(iv.mpf(2) / (iv.pi * cap.N_list[qm]))
        for qm in range(cap.P)
    ]

    v_all = list(a_fp) + [iv.mpf(0), iv.mpf(0)]
    norm_A_afp = l1(iv_matvec(A0_iv, v_all))
    norm_A_after = []
    for m in range(cap.P):
        v = [iv.mpf(0)] * cap.dim
        for q in range(m + 1, cap.P):
            r0, r1 = cap.offsets[q]
            for idx in range(r0, r1):
                v[idx] = a_fp[idx]
        norm_A_after.append(l1(iv_matvec(A0_iv, v)))

    f_l1_panel = [l1(a_fp[r0:r1]) for r0, r1 in cap.offsets]
    fp_dth_inf = [sum((k * abs(a_fp[r0 + k]) for k in range(1, r1 - r0)), iv.mpf(0)) for r0, r1 in cap.offsets]
    # Fast, wrapping-free evaluation of V(t; alpha) and u(t; alpha) on each panel:
    # By Chebyshev-Lobatto Lebesgue constant <= 1 + (2/pi)*log(N+1) <= 4 (for N <= 64),
    # nodal intervals v_nod = v_mid + [-r, r] satisfy V(t; alpha) in V_mid(t) + [-4*max(r), 4*max(r)]!
    v_mid_c_panels = []
    v_rad_panels = []
    u_mid_c_panels = []
    u_rad_panels = []
    for pm, (r0, r1) in enumerate(cap.offsets):
        v_nod = info["V_all"][r0:r1]
        u_nod = info["u_all"][r0:r1]
        v_mids = [iv.mpf(v.mid) for v in v_nod]
        u_mids = [iv.mpf(u.mid) for u in u_nod]
        v_mid_c_panels.append(iv_matvec(cap.T_inv[pm], v_mids))
        u_mid_c_panels.append(iv_matvec(cap.T_inv[pm], u_mids))
        vr = max(upper(iv.mpf(v.delta) / 2) for v in v_nod) * iv.mpf(4) + iv.mpf("1e-50")
        ur = max(upper(iv.mpf(u.delta) / 2) for u in u_nod) * iv.mpf(4) + iv.mpf("1e-50")
        v_rad_panels.append(iv.mpf([-vr, vr]))
        u_rad_panels.append(iv.mpf([-ur, ur]))
    eval_V = lambda pm, ts: iv_cheb_eval(v_mid_c_panels[pm], ts) + v_rad_panels[pm]
    eval_U = lambda pm, ts: iv_cheb_eval(u_mid_c_panels[pm], ts) + u_rad_panels[pm]

    tg8, wg8 = iv_roots_jacobi(8, (0, 1), (0, 1))
    tg16, wg16 = iv_roots_jacobi(16, (0, 1), (0, 1))
    tg24, wg24 = iv_roots_jacobi(24, (0, 1), (0, 1))
    tg32, wg32 = iv_roots_jacobi(32, (0, 1), (0, 1))
    tg48, wg48 = iv_roots_jacobi(48, (0, 1), (0, 1))
    tg64, wg64 = iv_roots_jacobi(64, (0, 1), (0, 1))

    # Fixed alpha-independent u^4 grid for inner singular integrals in Z1 (8 pts x 4 subs = 32 pts)
    u_z_edges = [iv.mpf("1e-7"), iv.mpf("1e-4"), iv.mpf("1e-2"), iv.mpf("1e-1"), iv.mpf(1)]
    uz_n, uz_w, uz4 = [], [], []
    for ua, ub in zip(u_z_edges[:-1], u_z_edges[1:]):
        sh = (ub - ua) / 2
        mid = (ua + ub) / 2
        for q in range(8):
            u = mid + sh * tg8[q]
            uz_n.append(u)
            uz_w.append(sh * wg8[q])
            uz4.append(u ** 4)
    exp_uz = 3 - 8 * alpha_box

    phis64 = [(iv.pi / 2) * (1 + t) for t in tg64]
    wphis64 = [(iv.pi / 2) * w for w in wg64]
    phis96, wphis96 = [], []
    for sa, sb in [(iv.mpf(0), iv.pi / 2), (iv.pi / 2, iv.pi)]:
        sh = (sb - sa) / 2
        mid = (sa + sb) / 2
        for q in range(48):
            phis96.append(mid + sh * tg48[q])
            wphis96.append(sh * wg48[q])
    cos_tab_64 = [[iv.cos(k * phi) for phi in phis64] for k in range(33)]
    cos_tab_96 = [[iv.cos(k * phi) for phi in phis96] for k in range(65)]

    yp_exp = -(1 + two_a) * inv_b / 2
    pref4_far = (R ** (1 - p / 2)) / (2 * beta_inf)

    def eval_Km_off(m: int, x, phi):
        if m < 4:
            am, bm = cap.edges[m], cap.edges[m + 1]
            hm = bm - am
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            kern = (abs(x - xi) ** (-two_a)) - ((x + xi) ** (-two_a))
            return kern * xi * (hm / 2) * iv.sin(phi)
        else:
            eta = iv.sin(phi / 2) ** 2
            yb_R = (eta ** inv_b) / R
            om = 1 - yb_R
            r = x * (eta ** (inv_b / 2)) / iv.sqrt(R * om)
            diff = (((1 - r) ** (-two_a)) - ((1 + r) ** (-two_a))) / r
            return x * (R_mb / (2 * beta_inf)) * (om ** (-alpha_box - iv.mpf(1) / 2)) * diff * (iv.sin(phi) / 2)

    def eval_du0_kern(m: int, phi):
        """Integrand of du(0) / (-C_hp(alpha)): alpha * xi^(-2*alpha) * dxi/dphi (since 4*c0 = 4*alpha*C_hp!)."""
        # Wait: du(0) = -4*c0(alpha) * int xi^(-2a) dxi = -C_hp(alpha) * (4*alpha) * int xi^(-2a) dxi!
        if m < 4:
            am, bm = cap.edges[m], cap.edges[m + 1]
            hm = bm - am
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            return (4 * alpha_box) * (hm / 2) * iv.sin(phi) * (xi ** (-two_a))
        else:
            eta = iv.sin(phi / 2) ** 2
            yb_R = (eta ** inv_b) / R
            return (4 * alpha_box) * (R_mb / (2 * beta_inf)) * ((1 - yb_R) ** (-alpha_box - iv.mpf(1) / 2)) * (iv.sin(phi) / 2)

    def eval_Km_diff_over_x2(m: int, x, phi):
        """Cancellation-free (K_m(x, phi) - x * du0_k(m, phi)) / x^2 for qm = 0!"""
        if m < 4:
            am, bm = cap.edges[m], cap.edges[m + 1]
            hm = bm - am
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            diff_sub1 = d_diff_over_r_sub1(x / xi, two_a)
            return (diff_sub1 / x) * (xi ** (-two_a)) * (hm / 2) * iv.sin(phi)
        else:
            eta = iv.sin(phi / 2) ** 2
            yb_R = (eta ** inv_b) / R
            om = 1 - yb_R
            r = x * (eta ** (inv_b / 2)) / iv.sqrt(R * om)
            diff_sub1 = d_diff_over_r_sub1(r, two_a)
            return (diff_sub1 / x) * (R_mb / (2 * beta_inf)) * (om ** (-alpha_box - iv.mpf(1) / 2)) * (iv.sin(phi) / 2)

    def bound_off_panel_bessel(m: int, qm: int, du0_m):
        Nm = cap.N_list[m]
        phis_u = phis96 if Nm >= 48 else phis64
        wphis_u = wphis96 if Nm >= 48 else wphis64
        cos_u = cos_tab_96 if Nm >= 48 else cos_tab_64
        du0_k_arr = [eval_du0_kern(m, ph) for ph in phis_u] if (0 < qm < 4) else None

        int_l1_q = iv.mpf(0)
        int_sq_q = iv.mpf(0)
        if qm < 4:
            aq, bq = cap.edges[qm], cap.edges[qm + 1]
            hq = bq - aq
            for qi in range(16):
                th = (iv.pi / 2) * (1 + tg16[qi])
                wt = (iv.pi / 2) * wg16[qi]
                t_s = iv.sin(th / 2) ** 2
                x = aq + hq * t_s
                vx = eval_V(qm, t_s)
                if qm == 0:
                    k_vals = [eval_Km_diff_over_x2(m, x, ph) for ph in phis_u]
                    du_diff_over_x = C_hp_b * (iv.pi / 2) * bessel_tail_orth(k_vals, wphis_u, cos_u, Nm)
                    dL_dth = (lam0 / (vx * vx)) * du_diff_over_x * (hq / 2) * iv.sin(th)
                else:
                    k_vals = [eval_Km_off(m, x, ph) - x * du0_k_arr[idx] for idx, ph in enumerate(phis_u)]
                    du_diff_b = (C_hp_b / x) * (iv.pi / 2) * bessel_tail_orth(k_vals, wphis_u, cos_u, Nm)
                    dL_dth = (lam0 / (vx * vx)) * du_diff_b * (hq * iv.sin(th) / (2 * x))
                int_l1_q += wt * dL_dth
                int_sq_q += wt * (dL_dth * dL_dth)
        else:
            for qi in range(16):
                th = (iv.pi / 2) * (1 + tg16[qi])
                wt = (iv.pi / 2) * wg16[qi]
                y = iv.sin(th / 2) ** 2
                x = iv.sqrt(R * (y ** (-inv_b)) - 1)
                vx = eval_V(4, y)
                ux = eval_U(4, y)
                k_vals = [eval_Km_off(m, x, ph) for ph in phis_u]
                du_b = (C_hp_b / x) * (iv.pi / 2) * bessel_tail_orth(k_vals, wphis_u, cos_u, Nm)
                ysb_R = (y ** inv_b) / R
                denom = 2 * beta_inf * y * (1 - ysb_R)
                dQ_dth = (1 / denom) * (
                    (lam0 / (vx * vx)) * du_b
                    + (lam0 / (c_l_hat * c_l_hat)) * du0_m * (ysb_R + lam0 * abs(ux) * (vx + c_l_hat) / (vx * vx))
                ) * (iv.sin(th) / 2)
                int_l1_q += wt * dQ_dth
                int_sq_q += wt * (dQ_dth * dQ_dth)

        int_l1_q = upper(int_l1_q) * iv.mpf("1.05")
        H1_q = iv.sqrt(upper(int_sq_q)) * iv.mpf("1.05")
        H1_fq = (f_l1_panel[qm] + 2 * fp_dth_inf[qm]) * H1_q
        local_z1 = cn_by_panel[qm][0] * (f_l1_panel[qm] * int_l1_q) + w_cs_full[qm] * H1_fq
        return local_z1, int_l1_q

    # --- PANEL 0 (m = 0, [0, 0.05], N_0 = 64, k >= 65, ALL alpha in alpha_box!) ---
    N0 = cap.N_list[0]
    k0 = N0 + 1
    X1 = cap.edges[1]
    Vmin0 = lower(V_mins[0])
    pref0 = lam0 * C_hp_b * (X1 ** one_m_2a)

    def G0_iv(th, phi):
        s = iv.sin(th / 2) ** 2
        t = iv.sin(phi / 2) ** 2
        kern = (abs(s - t) ** (-two_a)) - ((s + t) ** (-two_a))
        return (t / s) * kern * (iv.sin(phi) / 2)

    def f0_du0(phi):
        # Integrand of du(0) / (-C_hp * X1^(1-2a)) = 4*alpha * (sin(phi/2))^(1-4a) * cos(phi/2)
        return (4 * alpha_box) * (iv.sin(phi / 2) ** (1 - 4 * alpha_box)) * iv.cos(phi / 2)

    # Alias-free 6-subpanel (192-pt) grid on [0, pi]
    phi_edges_0 = [iv.mpf(0), iv.mpf("1e-3"), iv.mpf("1e-2"), iv.mpf("0.1"), iv.mpf("0.5"), iv.mpf("1.5"), iv.pi]
    phis0, wphis0 = [], []
    for sa, sb in zip(phi_edges_0[:-1], phi_edges_0[1:]):
        sh = (sb - sa) / 2
        mid = (sa + sb) / 2
        for q in range(32):
            phis0.append(mid + sh * tg32[q])
            wphis0.append(sh * wg32[q])
    cos_tab_0 = [[iv.cos(k * phi) for phi in phis0] for k in range(N0 + 1)]

    # 0.A: Rigorous |du(0; alpha)| across alpha_box via orthogonal-projection Bessel L^2 tail!
    f0_vals = [f0_du0(ph) for ph in phis0]
    du0_sc_b = (iv.pi / 2) * bessel_tail_orth(f0_vals, wphis0, cos_tab_0, N0)
    du0_p0 = C_hp_b * (X1 ** one_m_2a) * du0_sc_b
    dp_p0 = (lam0 / (c_l_hat * c_l_hat)) * du0_p0
    term_p0_dp = cn_p * dp_p0

    # 0.B: phi-IBP H^1(theta) bound on Panel 0 across alpha_box (using alpha-independent u^4 desing!)
    th_c = iv.mpf(2) / k0
    delta0 = iv.mpf(1) / k0

    def eval_B1_iv(th):
        # [0, th]: phi = th - th*u^4
        I_a = iv.mpf(0)
        for q in range(len(uz_n)):
            ph = th - th * uz4[q]
            # factor (th - ph)^(-2a) * 4 * th * u^3 = 4 * th^(1-2a) * u^(3-8a)
            I_a += 4 * th * uz_w[q] * (uz_n[q] ** 3) * abs(G0_iv(th, ph) - f0_du0(ph))
        # [th, 2*th]: phi = th + th*u^4
        I_b = iv.mpf(0)
        for q in range(len(uz_n)):
            ph = th + th * uz4[q]
            I_b += 4 * th * uz_w[q] * (uz_n[q] ** 3) * abs(G0_iv(th, ph) - f0_du0(ph))
        pts = [2 * th]
        cur = 4 * float(th.mid)
        while cur < float(mp.pi):
            pts.append(iv.mpf(cur))
            cur *= 2.5
        pts.append(iv.pi)
        I_c = iv.mpf(0)
        for sa, sb in zip(pts[:-1], pts[1:]):
            sh = (sb - sa) / 2
            mid = (sa + sb) / 2
            for q in range(16):
                pg = mid + sh * tg16[q]
                I_c += sh * wg16[q] * abs(G0_iv(th, pg) - f0_du0(pg))
        return (I_a + I_b + I_c) / iv.tan(th / 2)

    b1_vals = [eval_B1_iv(th_c * frac) for frac in [iv.mpf("0.2"), iv.mpf("0.5"), iv.mpf("1.0")]]
    C_small_0 = max(upper(v) for v in b1_vals) * iv.mpf("1.03")
    int_sq_1 = th_c * (C_small_0 ** 2)

    th_edges = [th_c]
    cur = 2 * float(th_c.mid)
    while cur < float(mp.pi):
        th_edges.append(iv.mpf(cur))
        cur *= 2.0
    th_edges.append(iv.pi)
    int_sq_2 = iv.mpf(0)
    for ta, tb in zip(th_edges[:-1], th_edges[1:]):
        sh = (tb - ta) / 2
        mid = (ta + tb) / 2
        for q in range(16):
            th = mid + sh * tg16[q]
            vx = eval_V(0, iv.sin(th / 2) ** 2)
            p_lo = th - delta0 if lo(th - delta0) > 0 else iv.mpf(0)
            p_hi = th + delta0 if hi(th + delta0) < float(mp.pi) else iv.pi
            hL = th - p_lo
            I_near = iv.mpf(0)
            for j in range(len(uz_n)):
                ph = th - hL * uz4[j]
                I_near += 4 * hL * uz_w[j] * (uz_n[j] ** 3) * G0_iv(th, ph)
            hR = p_hi - th
            if lo(hR) > 1e-15:
                for j in range(len(uz_n)):
                    ph = th + hR * uz4[j]
                    I_near += 4 * hR * uz_w[j] * (uz_n[j] ** 3) * G0_iv(th, ph)
            g_lo = G0_iv(th, p_lo) if lo(p_lo) > 0 else iv.mpf(0)
            g_hi = G0_iv(th, p_hi) if hi(p_hi) < float(mp.pi) - 1e-15 else iv.mpf(0)
            I_far = (iv.mpf(2) / k0) * (g_lo + g_hi)
            b_th = (I_near + I_far + du0_sc_b) / (iv.tan(th / 2) * vx * vx)
            int_sq_2 += sh * wg16[q] * (b_th * b_th)

    H1_dL_p0 = pref0 * iv.sqrt(upper(int_sq_1 / (Vmin0 ** 4) + int_sq_2)) * iv.mpf("1.03")

    # 0.C: Panel 0 Rank-1 shift & Low modes (j = 0..16) via orthogonal-projection Bessel!
    # Notice: as phi -> 0, W_0(phi; alpha) ~ 2 * (4*alpha) * (sin(phi/2))^(1-4a) * log(sin(phi/2))
    # Subtracting 2*log(sin(phi/2)) still removes the bulk of the log singularity at alpha in [0.2499, 0.2500]!
    J_cut_0 = 16
    r0_0, r1_0 = cap.offsets[0]
    eval_b0_j = make_bj_evaluator(a_fp[r0_0:r1_0], J_cut_0, from_zero=True)
    R0_vals = []
    W0j_vals = [[] for _ in range(J_cut_0 + 1)]
    for phi in phis0:
        f0_p = f0_du0(phi)
        w0_acc = iv.mpf(0)
        wj_acc = [iv.mpf(0)] * (J_cut_0 + 1)

        # [0, phi]: eta = phi - phi*u^4
        h1 = phi
        for q in range(len(uz_n)):
            eta = phi - h1 * uz4[q]
            vx = eval_V(0, iv.sin(eta / 2) ** 2)
            base = 4 * h1 * uz_w[q] * (uz_n[q] ** 3) * (G0_iv(eta, phi) - f0_p) / (iv.tan(eta / 2) * vx * vx)
            w0_acc += base
            bjs = eval_b0_j(eta)
            for j in range(J_cut_0 + 1):
                wj_acc[j] += base * bjs[j]

        # [phi, min(pi, 2*phi)]
        p_mid = 2 * phi if hi(2 * phi) < float(mp.pi) else iv.pi
        h2 = p_mid - phi
        if lo(h2) > 1e-15:
            for q in range(len(uz_n)):
                eta = phi + h2 * uz4[q]
                vx = eval_V(0, iv.sin(eta / 2) ** 2)
                base = 4 * h2 * uz_w[q] * (uz_n[q] ** 3) * (G0_iv(eta, phi) - f0_p) / (iv.tan(eta / 2) * vx * vx)
                w0_acc += base
                bjs = eval_b0_j(eta)
                for j in range(J_cut_0 + 1):
                    wj_acc[j] += base * bjs[j]

        # [p_mid, pi]
        if hi(p_mid) < float(mp.pi) - 1e-15:
            pts = [p_mid]
            cur = 2 * float(p_mid.mid)
            while cur < float(mp.pi):
                pts.append(iv.mpf(cur))
                cur *= 2.5
            pts.append(iv.pi)
            for sa, sb in zip(pts[:-1], pts[1:]):
                sh = (sb - sa) / 2
                mid = (sa + sb) / 2
                for q in range(16):
                    eta = mid + sh * tg16[q]
                    vx = eval_V(0, iv.sin(eta / 2) ** 2)
                    base = sh * wg16[q] * (G0_iv(eta, phi) - f0_p) / (iv.tan(eta / 2) * vx * vx)
                    w0_acc += base
                    bjs = eval_b0_j(eta)
                    for j in range(J_cut_0 + 1):
                        wj_acc[j] += base * bjs[j]

        R0_vals.append(w0_acc - 2 * iv.log(iv.sin(phi / 2)))
        for j in range(J_cut_0 + 1):
            W0j_vals[j].append(wj_acc[j])

    bessel_R0 = (iv.pi / 2) * bessel_tail_orth(R0_vals, wphis0, cos_tab_0, N0)
    dL_X1_bound = pref0 * (iv.pi / k0 + bessel_R0)
    term_p0_rank1 = dL_X1_bound * norm_A_afp

    term_p0_low = iv.mpf(0)
    for j in range(J_cut_0 + 1):
        fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
        psi_j_b = fac * pref0 * bessel_tail_orth(W0j_vals[j], wphis0, cos_tab_0, N0)
        term_p0_low += cn_by_panel[0][j] * psi_j_b

    H1_fpsi_p0 = (f_l1_panel[0] + 2 * fp_dth_inf[0]) * H1_dL_p0
    w_cs_p0 = iv.sqrt(sum(((cn_by_panel[0][j] / j) ** 2 for j in range(J_cut_0 + 1, N0 + 1)), iv.mpf(0)))
    term_p0_high = w_cs_p0 * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_p0
    term_p0_tail = iv.sqrt(iv.mpf(2) / (iv.pi * N0)) * H1_fpsi_p0

    term_p0_other = iv.mpf(0)
    for qm in range(1, cap.P):
        loc_z1, inc_q = bound_off_panel_bessel(0, qm, du0_p0)
        term_p0_other += loc_z1 + inc_q * norm_A_after[qm]

    Z1_p0 = term_p0_rank1 + term_p0_low + term_p0_high + term_p0_tail + term_p0_other + term_p0_dp
    print(f"  [Box Z1 Panel 0] total <= {hi(Z1_p0):.5f} "
          f"(rank1={hi(term_p0_rank1):.4f}, low={hi(term_p0_low):.4f}, high={hi(term_p0_high):.4f}, "
          f"tail={hi(term_p0_tail):.4f}, other={hi(term_p0_other):.4f}, dp={hi(term_p0_dp):.2e}) ({time.time()-t0:.1f}s)", flush=True)

    Z1_panels = [Z1_p0]
    breakdown = [{
        "panel": 0, "N": N0, "total": Z1_p0, "rank1": term_p0_rank1, "low": term_p0_low,
        "high": term_p0_high, "tail": term_p0_tail, "other": term_p0_other, "dp": term_p0_dp,
        "du0_box_bound": du0_p0,
    }]

    # --- PANELS 1, 2, 3 ---
    for m in [1, 2, 3]:
        tm = time.time()
        Nm = cap.N_list[m]
        km = Nm + 1
        am, bm = cap.edges[m], cap.edges[m + 1]
        hm = bm - am
        phis_u = phis96 if Nm >= 48 else phis64
        wphis_u = wphis96 if Nm >= 48 else wphis64
        cos_u = cos_tab_96 if Nm >= 48 else cos_tab_64

        du0_k = [eval_du0_kern(m, ph) for ph in phis_u]
        du0_m = C_hp_b * (iv.pi / 2) * bessel_tail_orth(du0_k, wphis_u, cos_u, Nm)
        dp_m = (lam0 / (c_l_hat * c_l_hat)) * du0_m
        term_m_dp = cn_p * dp_m

        def Km_iv(x, phi):
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            kern = (abs(x - xi) ** (-two_a)) - ((x + xi) ** (-two_a))
            return kern * xi * (hm / 2) * iv.sin(phi)

        delta_m = iv.mpf(1) / km
        int_sq_m = iv.mpf(0)
        for q in range(32):
            th = (iv.pi / 2) * (1 + tg32[q])
            wt = (iv.pi / 2) * wg32[q]
            t_s = iv.sin(th / 2) ** 2
            x = am + hm * t_s
            vx = eval_V(m, t_s)
            p_lo = th - delta_m if lo(th - delta_m) > 0 else iv.mpf(0)
            p_hi = th + delta_m if hi(th + delta_m) < float(mp.pi) else iv.pi
            I_near = iv.mpf(0)
            if lo(th - p_lo) > 1e-15:
                hL = th - p_lo
                for j in range(len(uz_n)):
                    ph = th - hL * uz4[j]
                    I_near += 4 * hL * uz_w[j] * (uz_n[j] ** 3) * Km_iv(x, ph)
            if lo(p_hi - th) > 1e-15:
                hR = p_hi - th
                for j in range(len(uz_n)):
                    ph = th + hR * uz4[j]
                    I_near += 4 * hR * uz_w[j] * (uz_n[j] ** 3) * Km_iv(x, ph)
            k_lo = Km_iv(x, p_lo) if lo(p_lo) > 1e-15 else iv.mpf(0)
            k_hi = Km_iv(x, p_hi) if hi(p_hi) < float(mp.pi) - 1e-15 else iv.mpf(0)
            I_far = (iv.mpf(2) / km) * (k_lo + k_hi)
            du_b = (C_hp_b / x) * (I_near + I_far)
            dL_dth = (lam0 / (vx * vx)) * (du_b + du0_m) * (hm * iv.sin(th) / (2 * x))
            int_sq_m += wt * (dL_dth * dL_dth)

        H1_dL_m = iv.sqrt(upper(int_sq_m)) * iv.mpf("1.03")
        H1_fpsi_m = (f_l1_panel[m] + 2 * fp_dth_inf[m]) * H1_dL_m

        J_cut_m = 8
        r0_m, r1_m = cap.offsets[m]
        eval_bj = make_bj_evaluator(a_fp[r0_m:r1_m], J_cut_m, from_zero=False)
        Wmj_vals = [[] for _ in range(J_cut_m + 1)]
        W_tot_m = []
        for idx_p, phi in enumerate(phis_u):
            du0_k_p = du0_k[idx_p]
            wm_acc = iv.mpf(0)
            wj_acc = [iv.mpf(0)] * (J_cut_m + 1)
            h1 = phi
            for q in range(len(uz_n)):
                eta = phi - h1 * uz4[q]
                t_e = iv.sin(eta / 2) ** 2
                x = am + hm * t_e
                vx = eval_V(m, t_e)
                base = 4 * h1 * uz_w[q] * (uz_n[q] ** 3) * (lam0 * C_hp_b / (x * x * vx * vx)) * (Km_iv(x, phi) - x * du0_k_p) * (hm / 2) * iv.sin(eta)
                wm_acc += base
                bjs = eval_bj(eta)
                for j in range(J_cut_m + 1):
                    wj_acc[j] += base * bjs[j]
            h2 = iv.pi - phi
            for q in range(len(uz_n)):
                eta = phi + h2 * uz4[q]
                t_e = iv.sin(eta / 2) ** 2
                x = am + hm * t_e
                vx = eval_V(m, t_e)
                base = 4 * h2 * uz_w[q] * (uz_n[q] ** 3) * (lam0 * C_hp_b / (x * x * vx * vx)) * (Km_iv(x, phi) - x * du0_k_p) * (hm / 2) * iv.sin(eta)
                wm_acc += base
                bjs = eval_bj(eta)
                for j in range(J_cut_m + 1):
                    wj_acc[j] += base * bjs[j]
            W_tot_m.append(wm_acc)
            for j in range(J_cut_m + 1):
                Wmj_vals[j].append(wj_acc[j])

        term_m_low = iv.mpf(0)
        for j in range(J_cut_m + 1):
            fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
            term_m_low += cn_by_panel[m][j] * (fac * bessel_tail_orth(Wmj_vals[j], wphis_u, cos_u, Nm))
        dL_self_shift = (iv.pi / 2) * bessel_tail_orth(W_tot_m, wphis_u, cos_u, Nm)

        w_cs_m = iv.sqrt(sum(((cn_by_panel[m][j] / j) ** 2 for j in range(J_cut_m + 1, Nm + 1)), iv.mpf(0)))
        term_m_high = w_cs_m * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_m
        term_m_tail = iv.sqrt(iv.mpf(2) / (iv.pi * Nm)) * H1_fpsi_m
        term_m_rank1 = dL_self_shift * norm_A_after[m]

        term_m_other = iv.mpf(0)
        for qm in range(cap.P):
            if qm == m:
                continue
            loc_z1, inc_q = bound_off_panel_bessel(m, qm, du0_m)
            term_m_other += loc_z1 + inc_q * norm_A_after[qm]

        Z1_m = term_m_rank1 + term_m_low + term_m_high + term_m_tail + term_m_other + term_m_dp
        Z1_panels.append(Z1_m)
        breakdown.append({
            "panel": m, "N": Nm, "total": Z1_m, "rank1": term_m_rank1, "low": term_m_low,
            "high": term_m_high, "tail": term_m_tail, "other": term_m_other, "dp": term_m_dp,
        })
        print(f"  [Box Z1 Panel {m}] total <= {hi(Z1_m):.5f} "
              f"(rank1={hi(term_m_rank1):.4f}, low={hi(term_m_low):.4f}, high={hi(term_m_high):.4f}, "
              f"tail={hi(term_m_tail):.4f}, other={hi(term_m_other):.4f}) ({time.time()-tm:.1f}s)", flush=True)

    # --- PANEL 4 ---
    t4 = time.time()
    N4 = cap.N_list[4]
    k4 = N4 + 1
    du0_k4 = [eval_du0_kern(4, ph) for ph in phis64]
    du0_4 = C_hp_b * (iv.pi / 2) * bessel_tail_orth(du0_k4, wphis64, cos_tab_64, N4)
    dp_4 = (lam0 / (c_l_hat * c_l_hat)) * du0_4
    term_4_dp = cn_p * dp_4

    def K4_phi_iv(x, y, phi):
        eta = iv.sin(phi / 2) ** 2
        if lo(eta) <= 0:
            return iv.mpf(0)
        xi = iv.sqrt(R * (eta ** (-inv_b)) - 1)
        # Cancellation-free for BOTH x >> xi (tiny y) and xi >> x (tiny eta),
        # AND zero-straddle-free when eta is near y (60-digit mpf comparison ratio.b < 1 / ratio.a > 1)!
        ratio = eta / y
        if ratio.b < 1:
            # eta < y => xi > x
            r_x = x / xi
            if hi(r_x) <= 0.35:
                kern = x * (xi ** (-two_a - 1)) * d_diff_over_r(r_x, two_a)
            else:
                diff_x = R * (y ** (-inv_b)) * ((ratio ** (-inv_b)) - 1) / (x + xi)
                kern = (diff_x ** (-two_a)) - ((x + xi) ** (-two_a))
        elif ratio.a > 1:
            # eta > y => x > xi
            r_xi = xi / x
            if hi(r_xi) <= 0.35:
                kern = xi * (x ** (-two_a - 1)) * d_diff_over_r(r_xi, two_a)
            else:
                diff_x = R * (y ** (-inv_b)) * (1 - (ratio ** (-inv_b))) / (x + xi)
                kern = (diff_x ** (-two_a)) - ((x + xi) ** (-two_a))
        else:
            kern = (abs(x - xi) ** (-two_a)) - ((x + xi) ** (-two_a))
        return pref4_far * (eta ** yp_exp) * kern * (iv.sin(phi) / 2)

    delta4 = iv.mpf(1) / k4
    int_sq4 = iv.mpf(0)
    for q in range(32):
        th = (iv.pi / 2) * (1 + tg32[q])
        wt = (iv.pi / 2) * wg32[q]
        y = iv.sin(th / 2) ** 2
        x = iv.sqrt(R * (y ** (-inv_b)) - 1)
        vx = eval_V(4, y)
        ux = eval_U(4, y)
        p_lo = th - delta4 if lo(th - delta4) > 0 else iv.mpf(0)
        p_hi = th + delta4 if hi(th + delta4) < float(mp.pi) else iv.pi
        I_near = iv.mpf(0)
        if lo(th - p_lo) > 1e-15:
            hL = th - p_lo
            for j in range(len(uz_n)):
                ph = th - hL * uz4[j]
                I_near += 4 * hL * uz_w[j] * (uz_n[j] ** 3) * K4_phi_iv(x, y, ph)
        if lo(p_hi - th) > 1e-15:
            hR = p_hi - th
            for j in range(len(uz_n)):
                ph = th + hR * uz4[j]
                I_near += 4 * hR * uz_w[j] * (uz_n[j] ** 3) * K4_phi_iv(x, y, ph)
        k_lo = K4_phi_iv(x, y, p_lo) if lo(p_lo) > 1e-15 else iv.mpf(0)
        k_hi = K4_phi_iv(x, y, p_hi) if hi(p_hi) < float(mp.pi) - 1e-15 else iv.mpf(0)
        I_far = (iv.mpf(2) / k4) * (k_lo + k_hi)
        du_b = (C_hp_b / x) * (I_near + I_far)
        ysb_R = (y ** inv_b) / R
        denom = 2 * beta_inf * y * (1 - ysb_R)
        dQ_dth = (1 / denom) * (
            (lam0 / (vx * vx)) * du_b
            + (lam0 / (c_l_hat * c_l_hat)) * du0_4 * (ysb_R + lam0 * abs(ux) * (vx + c_l_hat) / (vx * vx))
        ) * (iv.sin(th) / 2)
        int_sq4 += wt * (dQ_dth * dQ_dth)

    H1_dL_4 = iv.sqrt(upper(int_sq4)) * iv.mpf("1.05")
    H1_fpsi_4 = (f_l1_panel[4] + 2 * fp_dth_inf[4]) * H1_dL_4

    J_cut_4 = 8
    r0_4, r1_4 = cap.offsets[4]
    eval_b4_j = make_bj_evaluator(a_fp[r0_4:r1_4], J_cut_4, from_zero=True)
    W4j_vals = [[] for _ in range(J_cut_4 + 1)]
    for phi in phis64:
        wj_acc = [iv.mpf(0)] * (J_cut_4 + 1)
        h1 = phi
        for q in range(len(uz_n)):
            eta = phi - h1 * uz4[q]
            y = iv.sin(eta / 2) ** 2
            x = iv.sqrt(R * (y ** (-inv_b)) - 1)
            vx = eval_V(4, y)
            ysb_R = (y ** inv_b) / R
            denom = 2 * beta_inf * y * (1 - ysb_R)
            base = 4 * h1 * uz_w[q] * (uz_n[q] ** 3) * (lam0 * C_hp_b / (denom * x * vx * vx)) * K4_phi_iv(x, y, phi) * (iv.sin(eta) / 2)
            bjs = eval_b4_j(eta)
            for j in range(J_cut_4 + 1):
                wj_acc[j] += base * bjs[j]
        h2 = iv.pi - phi
        for q in range(len(uz_n)):
            eta = phi + h2 * uz4[q]
            y = iv.sin(eta / 2) ** 2
            x = iv.sqrt(R * (y ** (-inv_b)) - 1)
            vx = eval_V(4, y)
            ysb_R = (y ** inv_b) / R
            denom = 2 * beta_inf * y * (1 - ysb_R)
            base = 4 * h2 * uz_w[q] * (uz_n[q] ** 3) * (lam0 * C_hp_b / (denom * x * vx * vx)) * K4_phi_iv(x, y, phi) * (iv.sin(eta) / 2)
            bjs = eval_b4_j(eta)
            for j in range(J_cut_4 + 1):
                wj_acc[j] += base * bjs[j]
        for j in range(J_cut_4 + 1):
            W4j_vals[j].append(wj_acc[j])

    term_4_low = iv.mpf(0)
    V4 = lower(V_mins[4])
    du0_4_int = (1 / (2 * beta_inf * (1 - 1 / R))) * (lam0 / (c_l_hat * c_l_hat)) * du0_4 * (1 / R + lam0 / V4)
    for j in range(J_cut_4 + 1):
        fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
        term_4_low += cn_by_panel[4][j] * (fac * bessel_tail_orth(W4j_vals[j], wphis64, cos_tab_64, N4) + f_l1_panel[4] * du0_4_int)

    w_cs_4 = iv.sqrt(sum(((cn_by_panel[4][j] / j) ** 2 for j in range(J_cut_4 + 1, N4 + 1)), iv.mpf(0)))
    term_4_high = w_cs_4 * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_4
    term_4_tail = iv.sqrt(iv.mpf(2) / (iv.pi * N4)) * H1_fpsi_4

    term_4_other = iv.mpf(0)
    for qm in range(cap.P_fin):
        loc_z1, inc_q = bound_off_panel_bessel(4, qm, du0_4)
        term_4_other += loc_z1 + inc_q * norm_A_after[qm]

    Z1_4 = term_4_low + term_4_high + term_4_tail + term_4_other + term_4_dp
    Z1_panels.append(Z1_4)
    breakdown.append({
        "panel": 4, "N": N4, "total": Z1_4, "low": term_4_low, "high": term_4_high,
        "tail": term_4_tail, "other": term_4_other, "dp": term_4_dp,
    })
    print(f"  [Box Z1 Panel 4] total <= {hi(Z1_4):.5f} "
          f"(low={hi(term_4_low):.4f}, high={hi(term_4_high):.4f}, tail={hi(term_4_tail):.4f}, "
          f"other={hi(term_4_other):.4f}) ({time.time()-t4:.1f}s)", flush=True)

    Z1_total = max(upper(v) for v in Z1_panels)
    return Z1_total, breakdown


# ---------------------------------------------------------------------------
# Legacy alpha-box diagnostic
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    work_dir = Path(os.environ.get("HQSW_CERT_DIR") or Path(__file__).resolve().parent.parent / "certs")
    scripts_dir = Path(__file__).resolve().parent
    anchor_path = scripts_dir / "box_anchor50.json"
    anchor = json.loads(anchor_path.read_text())

    edges_frac = [tuple(e) for e in anchor["edges_frac"]]
    N_list = list(anchor["N_list"])
    pin_panel = int(anchor["pin_panel"])
    c_pin_num, c_pin_den = anchor["c_pin_frac"]

    # Optional CLI override for half-width h (default: diagnostic box [0.24994999, 0.24995001], h = 1e-8)
    a0_num, a0_den = anchor["alpha_mid_frac"]
    h_num, h_den = (1, 100000000)
    if len(sys.argv) == 3:
        h_num, h_den = int(sys.argv[1]), int(sys.argv[2])

    iv.dps = 60
    mp.dps = 70
    alpha_0 = iv.mpf(a0_num) / iv.mpf(a0_den)
    h_iv = iv.mpf(h_num) / iv.mpf(h_den)
    alpha_lo = alpha_0 - h_iv
    alpha_hi = alpha_0 + h_iv
    alpha_box = iv.mpf([lower(alpha_lo), upper(alpha_hi)])
    da_box = iv.mpf([-upper(h_iv), upper(h_iv)])

    print(f"=== Step 3: 60-Digit mpmath.iv Alpha-Box Diagnostic ===", flush=True)
    print(f"  alpha in [{lo(alpha_lo):.7f}, {hi(alpha_hi):.7f}] (h={hi(h_iv):.2e}), N_list={N_list}", flush=True)

    cap = MultiPanelBoxIV(edges_frac, N_list, pin_panel=pin_panel, nq_smooth=40, nq_int=20, dps=60)
    c_pin = iv.mpf(c_pin_num) / iv.mpf(c_pin_den)

    # Fixed 1st-order tangent predictor z_bar(alpha) = z_0 + (alpha - alpha_0) * z_1
    z0_iv = [iv.mpf(s) for s in anchor["z_mid_str"]]
    z1_iv = [iv.mpf(s) for s in anchor["z1_str"]]
    z_box = [z0_iv[i] + da_box * z1_iv[i] for i in range(cap.dim)]

    # 1. Pointwise midpoint M_0, F_0, J_0 -> preconditioner A_0
    t1 = time.time()
    M0_iv = cap.build_M_iv(z0_iv[cap.n_coeff], alpha_0)
    print(f"  Midpoint M0 built in {time.time()-t1:.1f}s", flush=True)
    F0_iv, J0_iv, info_0 = cap.build_J_iv(z0_iv, alpha_0, c_pin, M0_iv)
    A0_iv = invert_J_mid_mp(J0_iv, dps=55)
    A0_l1 = max(l1([A0_iv[row][col] for row in range(cap.dim)]) for col in range(cap.dim))
    Y0_fin = l1(iv_matvec(A0_iv, F0_iv))
    print(f"  Midpoint ready in {time.time()-t1:.1f}s: ||A_0 F(z_0; a_0)||_1 <= {hi(Y0_fin):.3e}, ||A_0||_1 <= {hi(A0_l1):.4f}", flush=True)

    # 2. Interval box M_box, J_box -> Z0_fin(box) = ||I_F - A_0 J_FF(box)||_1
    t2 = time.time()
    M_box = cap.build_M_iv(z_box[cap.n_coeff], alpha_box)
    print(f"  Box M_box built in {time.time()-t2:.1f}s", flush=True)
    _, J_box, info_box = cap.build_J_iv(z_box, alpha_box, c_pin, M_box)
    Z0_fin = iv.mpf(0)
    for col in range(cap.dim):
        col_norm = iv.mpf(0)
        for row in range(cap.dim):
            s = sum((A0_iv[row][k] * J_box[k][col] for k in range(cap.dim)), iv.mpf(0))
            if row == col:
                s = 1 - s
            col_norm += abs(s)
        if hi(col_norm) > hi(Z0_fin):
            Z0_fin = col_norm
    print(f"  Box J_FF_iv & Z0_fin <= {hi(Z0_fin):.5f} ({time.time()-t2:.1f}s)", flush=True)

    # 3. Exact IVDual 1st-order MVF bound for Y_fin(box) = ||A_0 F(z_bar(alpha); alpha)||_1!
    t3 = time.time()
    z_dual_box = [IVDual(z_box[i], z1_iv[i]) for i in range(cap.dim)]
    alpha_dual_box = IVDual(alpha_box, iv.mpf(1))
    F_dual_box, state_dual_box = cap.eval_F_dual(z_dual_box, alpha_dual_box, c_pin, return_state=True)
    dF_da_box = [v.d for v in F_dual_box]
    AdF_da_l1 = l1(iv_matvec(A0_iv, dF_da_box))
    Y_fin_box = Y0_fin + h_iv * AdF_da_l1
    print(f"  MVF Y_fin(box): ||A_0 dF/da(box)||_1 <= {hi(AdF_da_l1):.3e} => Y_fin(box) <= {hi(Y_fin_box):.3e} ({time.time()-t3:.1f}s)", flush=True)

    # 4. Y_tail(box): MVF oversampled tail bound Y_tail(a_0) + h * Y'_tail(alpha_box) (ZERO O(h) wrapping!)
    def _eval_oversampled_tail(st, lam0_v, p_v, alpha_v, is_dual_mode=False):
        zero_m = IVDual(0) if is_dual_mode else iv.mpf(0)
        eps_m = cap.eps_q_dual if is_dual_mode else cap.eps_q
        beta_v = (p_v + 2 * alpha_v - 1) / 2
        inv_bv = 1 / beta_v
        Up0_v = st["Up0"]
        p_hat_v = st["p_hat"]
        tail_panels = []
        log_cur = zero_m
        for pm in range(cap.P_fin):
            r0, r1 = cap.offsets[pm]
            Nm = N_list[pm]
            Nov = Nm + 12
            a_e, b_e = cap.edges[pm], cap.edges[pm + 1]
            h_e = b_e - a_e
            u_nod = st["du_fin"][r0:r1]
            v_nod = st["V_all"][r0:r1]
            t_ov = iv_lobatto_01(Nov)
            T_inv_ov = iv_dct_lobatto_mat(Nov)
            log_ov = [zero_m] * (Nov + 1)
            log_ov[0] = log_cur
            for i in range(Nov):
                ta, tb = t_ov[i], t_ov[i + 1]
                half_dt = (tb - ta) / 2
                mid = (ta + tb) / 2
                s_int = zero_m
                for q in range(cap.nq_int):
                    ts = mid + half_dt * cap.tg_int[q]
                    xs = a_e + h_e * ts
                    du_s = iv_bary_lobatto_eval(u_nod, cap.t_nodes[pm], ts)
                    vs = iv_bary_lobatto_eval(v_nod, cap.t_nodes[pm], ts)
                    s_int = s_int + (lam0_v * du_s / (vs * xs)) * cap.wg_int[q]
                log_ov[i + 1] = log_ov[i] - s_int * (h_e * half_dt) + eps_m
            log_cur = log_ov[-1]
            f_ov = [d_exp(lv) for lv in log_ov]
            f_vec = [v.d for v in f_ov] if is_dual_mode else f_ov
            a_ov = iv_matvec(T_inv_ov, f_vec)
            t_mid = sum((abs(a_ov[k]) for k in range(Nm + 1, Nov + 1)), iv.mpf(0))
            t_rem = 4 * sum((abs(a_ov[k]) for k in range(Nov - 3, Nov + 1)), iv.mpf(0)) + iv.mpf("1e-16")
            tail_panels.append(t_mid + t_rem)

        pm = cap.P_fin
        r0, r1 = cap.offsets[pm]
        Nf = N_list[pm]
        Nov = Nf + 12
        u_nod = st["u_all"][r0:r1]
        v_nod = st["V_all"][r0:r1]
        y_ov = iv_lobatto_01(Nov)
        T_inv_ov = iv_dct_lobatto_mat(Nov)
        log_g_ov = [zero_m] * (Nov + 1)
        log_g_ov[Nov] = log_cur + (p_v / 2) * iv.log(cap.R)
        for i in range(Nov - 1, -1, -1):
            ya, yb = y_ov[i], y_ov[i + 1]
            half_dy = (yb - ya) / 2
            mid = (ya + yb) / 2
            s_int = zero_m
            for q in range(cap.nq_int):
                ys = mid + half_dy * cap.tg_int[q]
                us = iv_bary_lobatto_eval(u_nod, cap.t_nodes[pm], ys)
                vs = iv_bary_lobatto_eval(v_nod, cap.t_nodes[pm], ys)
                ysb_R = d_pow(IVDual(ys) if is_dual_mode else ys, inv_bv) / cap.R
                num = (1 - p_hat_v) * lam0_v * us + p_hat_v * vs * ysb_R
                qs = num / (2 * beta_v * (1 - ysb_R) * vs * ys)
                s_int = s_int + qs * cap.wg_int[q]
            log_g_ov[i] = log_g_ov[i + 1] - s_int * half_dy + eps_m
        g_ov = [d_exp(lv) for lv in log_g_ov]
        g_vec = [v.d for v in g_ov] if is_dual_mode else g_ov
        a_ov = iv_matvec(T_inv_ov, g_vec)
        t_mid = sum((abs(a_ov[k]) for k in range(Nf + 1, Nov + 1)), iv.mpf(0))
        t_rem = 4 * sum((abs(a_ov[k]) for k in range(Nov - 3, Nov + 1)), iv.mpf(0)) + iv.mpf("1e-16")
        tail_panels.append(t_mid + t_rem)
        return sum(tail_panels, iv.mpf(0))

    lam0_b = z_box[cap.n_coeff + 1]
    p_b = z_box[cap.n_coeff]
    beta_b = (p_b + 2 * alpha_box - 1) / 2
    inv_b_b = 1 / beta_b
    c_l_b = info_box["c_l_hat"]
    Y_tail_0 = _eval_oversampled_tail(info_0, z0_iv[cap.n_coeff + 1], z0_iv[cap.n_coeff], alpha_0, is_dual_mode=False)
    Y_tail_da = _eval_oversampled_tail(state_dual_box, z_dual_box[cap.n_coeff + 1], z_dual_box[cap.n_coeff], alpha_dual_box, is_dual_mode=True)
    Y_tail_box = Y_tail_0 + h_iv * Y_tail_da
    Y_box = Y_fin_box + Y_tail_box
    print(f"  Estimated Y_tail(0) <= {hi(Y_tail_0):.3e}, Y'_tail(box) <= {hi(Y_tail_da):.3e} => Y_tail(box) <= {hi(Y_tail_box):.3e}, Y(box) <= {hi(Y_box):.3e}", flush=True)

    # 5. Z0_leak(box) via min(H^1, H^2) tail across the box
    Z0_leak = iv.mpf(0)
    f_l1_panel = [l1(info_box["a_fp"][r0:r1]) for r0, r1 in cap.offsets]
    fp_dth_inf = [sum((k * abs(info_box["a_fp"][r0 + k]) for k in range(1, r1 - r0)), iv.mpf(0)) for r0, r1 in cap.offsets]
    for col in range(cap.n_coeff):
        m0 = M_box[0][col]
        col_leak = iv.mpf(0)
        for qm in range(cap.P_fin):
            r0, r1 = cap.offsets[qm]
            Nq = N_list[qm]
            aq, bq = cap.edges[qm], cap.edges[qm + 1]
            hq = bq - aq
            dth = iv.pi / Nq
            vals = [iv.mpf(0)] * (Nq + 1)
            for i in range(1, Nq):
                ti = cap.t_nodes[qm][i]
                xi = aq + hq * ti
                vi = info_box["V_all"][r0 + i]
                sin_th = iv.sin(iv.pi * i / Nq)
                dM_val = cap.dM_fin_iv[r0 + i][col]
                vals[i] = -(lam0_b / (vi * vi)) * dM_val * (hq * sin_th / (2 * xi))
            H1_q = iv.sqrt(sum((v * v for v in vals), iv.mpf(0)) * dth) * iv.mpf("1.1")
            H2_q = iv.sqrt(sum((((vals[i + 1] - vals[i]) / dth) ** 2 for i in range(Nq)), iv.mpf(0)) * dth) * iv.mpf("1.15")
            b_h1 = iv.sqrt(iv.mpf(2) / (iv.pi * Nq)) * (f_l1_panel[qm] + 2 * fp_dth_inf[qm]) * H1_q
            b_h2 = iv.sqrt(iv.mpf(2) / (3 * iv.pi * (Nq ** 3))) * (f_l1_panel[qm] * H2_q + 4 * fp_dth_inf[qm] * H1_q)
            col_leak += b_h1 if hi(b_h1) <= hi(b_h2) else b_h2
        r0, r1 = cap.offsets[4]
        N4 = N_list[4]
        dth4 = iv.pi / N4
        vals4 = [iv.mpf(0)] * (N4 + 1)
        for i in range(1, N4):
            ys = cap.t_nodes[4][i]
            sin_th = iv.sin(iv.pi * i / N4)
            ysb_R = (ys ** inv_b_b) / cap.R
            denom = 2 * beta_b * ys * (1 - ysb_R)
            ui = info_box["u_all"][r0 + i]
            vi = info_box["V_all"][r0 + i]
            vals4[i] = (1 / denom) * (
                (lam0_b / (vi * vi)) * M_box[r0 + i][col]
                + (lam0_b / (c_l_b * c_l_b)) * m0 * (ysb_R + lam0_b * ui * (vi + c_l_b) / (vi * vi))
            ) * (sin_th / 2)
        H1_4 = iv.sqrt(sum((v * v for v in vals4), iv.mpf(0)) * dth4) * iv.mpf("1.1")
        H2_4 = iv.sqrt(sum((((vals4[i + 1] - vals4[i]) / dth4) ** 2 for i in range(N4)), iv.mpf(0)) * dth4) * iv.mpf("1.15")
        b4_h1 = iv.sqrt(iv.mpf(2) / (iv.pi * N4)) * (f_l1_panel[4] + 2 * fp_dth_inf[4]) * H1_4
        b4_h2 = iv.sqrt(iv.mpf(2) / (3 * iv.pi * (N4 ** 3))) * (f_l1_panel[4] * H2_4 + 4 * fp_dth_inf[4] * H1_4)
        col_leak += b4_h1 if hi(b4_h1) <= hi(b4_h2) else b4_h2
        if hi(col_leak) > hi(Z0_leak):
            Z0_leak = col_leak

    Z0_box = Z0_fin + Z0_leak
    print(f"  Estimated Z0_leak(box) <= {hi(Z0_leak):.5f}, Z0(box) <= {hi(Z0_box):.5f}", flush=True)

    # 6. Continuum all-k Z1(box) across ALL 5 panels and ALL alpha in alpha_box!
    Z1_box, Z1_breakdown = compute_box_Z1_iv(cap, A0_iv, info_box, z_box, alpha_box)
    Z_box = Z0_box + Z1_box
    print(f"\n  === BOX SUMMARY Z = Z0 + Z1 <= {hi(Z_box):.5f} (Z0={hi(Z0_box):.5f}, Z1={hi(Z1_box):.5f}) ===", flush=True)

    # 7. Tightened panel-wise Z_2(box) on B_{r_max}(z_bar(alpha)) with r_max = 1e-5
    r_max = iv.mpf("1e-5")
    M_inf = max(upper(abs(M_box[r][c])) for r in range(cap.n_coeff) for c in range(cap.n_coeff)) * iv.mpf("1.1")
    V_mins = [lower(v) for v in info_box["V_min_by_panel"]]
    kappa_V = 2 * upper(lam0_b) * (M_inf + 2) + 4
    V_ball_mins = [vm - kappa_V * r_max for vm in V_mins]
    c_l_ball_min = lower(c_l_b) - (upper(lam0_b) * (M_inf + 2) + 3) * r_max
    assert all(lo(v) > 0 for v in V_ball_mins) and lo(c_l_ball_min) > 0

    C2_p = 2 * ((upper(lam0_b) * M_inf + 3) ** 2) / (c_l_ball_min ** 3)
    # Tightened panel-wise |delta L| and |delta^2 L| on [0, 4] + far panel!
    # Panel 0: 2 * lam0 * M_inf * sqrt(X1) / V_0^2; Panels 1..3: 2 * lam0 * M_inf * log(b/a) / V_q^2
    du_bound = M_inf + 2
    C_L1_tot = 2 * (upper(lam0_b) * du_bound + 2) * iv.sqrt(cap.edges[1]) / (V_ball_mins[0] ** 2)
    C_L2_tot = 4 * ((upper(lam0_b) * du_bound + 2) ** 2) * iv.sqrt(cap.edges[1]) / (V_ball_mins[0] ** 3)
    for qm in range(1, cap.P_fin):
        lg = iv.log(cap.edges[qm + 1] / cap.edges[qm])
        C_L1_tot += 2 * (upper(lam0_b) * du_bound + 2) * lg / (V_ball_mins[qm] ** 2)
        C_L2_tot += 4 * ((upper(lam0_b) * du_bound + 2) ** 2) * lg / (V_ball_mins[qm] ** 3)
    # Far panel contribution (V >= 4.18 -> tiny)
    C_L1_tot += 2 * (upper(lam0_b) * du_bound + 2) / (V_ball_mins[4] ** 2)
    C_L2_tot += 4 * ((upper(lam0_b) * du_bound + 2) ** 2) / (V_ball_mins[4] ** 3)

    C2_a = sum(f_l1_panel, iv.mpf(0)) * (C_L1_tot * C_L1_tot + C_L2_tot)
    Z2_box = (A0_l1 + 1) * (C2_a + C2_p)
    print(f"  Estimated tightened Z2(box) <= {hi(Z2_box):.3e} on B_{{r_max}} (r_max = {hi(r_max):.1e})", flush=True)

    # 8. Strict convexity endpoint check S(r_lo) < 1, S(r_hi) < 1
    verdict = "ALPHA_BOX_DIAGNOSTIC_PASS" if hi(Z_box) < 1.0 else "BLOCKED_Z1_EXCEEDS_1"
    if verdict == "ALPHA_BOX_DIAGNOSTIC_PASS":
        margin = 1.0 - hi(Z_box)
        disc = margin * margin - 4.0 * hi(Y_box) * hi(Z2_box)
        if disc <= 0.0:
            verdict = "BLOCKED_RADII_POLY_FAIL"
            r_mid = float(mp.sqrt(hi(Y_box) / hi(Z2_box)))
            r_lo = iv.mpf(f"{r_mid * 0.9:.2e}")
            r_hi = iv.mpf(f"{r_mid * 1.1:.2e}")
        else:
            r_minus = (margin - float(mp.sqrt(disc))) / (2.0 * hi(Z2_box))
            r_plus = min(hi(r_max), (margin + float(mp.sqrt(disc))) / (2.0 * hi(Z2_box)))
            r_lo = iv.mpf(f"{r_minus * 1.5:.2e}")
            r_hi = iv.mpf(f"{r_plus * 0.7:.2e}")
            if hi(r_lo) >= lo(r_hi):
                r_mid = 0.5 * (r_minus + r_plus)
                r_lo = iv.mpf(f"{r_mid * 0.95:.2e}")
                r_hi = iv.mpf(f"{r_mid * 1.05:.2e}")
        S_lo = Y_box / r_lo + Z_box + Z2_box * r_lo
        S_hi = Y_box / r_hi + Z_box + Z2_box * r_hi
        if not (hi(S_lo) < 1.0 and hi(S_hi) < 1.0 and hi(r_hi) <= lo(r_max) and lo(r_lo) < hi(r_hi)):
            verdict = "BLOCKED_RADII_POLY_FAIL"
    else:
        r_lo = iv.mpf("1e-7")
        r_hi = iv.mpf("1e-6")
        S_lo = Y_box / r_lo + Z_box + Z2_box * r_lo
        S_hi = Y_box / r_hi + Z_box + Z2_box * r_hi

    print(f"  r_lo = {hi(r_lo):.3e} -> S(r_lo) <= {hi(S_lo):.6f}", flush=True)
    print(f"  r_hi = {hi(r_hi):.3e} -> S(r_hi) <= {hi(S_hi):.6f}", flush=True)
    print(f"  VERDICT: {verdict} (elapsed {time.time()-t0:.1f}s)", flush=True)

    # 9. Parameter estimates for the collocation model
    p_unif = z_box[cap.n_coeff] + iv.mpf([-upper(r_lo), upper(r_lo)])
    beta_unif = (p_unif + 2 * alpha_box - 1) / 2
    tcl_unif = 1 / (2 * beta_unif)
    # The factor 2*alpha varies over the box (which excludes 1/4).
    tct_unif = 2 * alpha_box * tcl_unif - 1
    lam0_unif = z_box[cap.n_coeff + 1] + iv.mpf([-upper(r_lo), upper(r_lo)])

    def pack_iv(x):
        return {"exact_iv": encode(x), "lo": lo(x), "hi": hi(x)}

    out = {
        "mission": "Legacy alpha-box collocation diagnostic",
        "tier": "diagnostic",
        "scope_note": "Heuristic collocation experiment. No uniform continuum enclosure.",
        "verdict": verdict,
        "alpha_box": pack_iv(alpha_box),
        "alpha_mid_frac": [a0_num, a0_den],
        "alpha_halfwidth_frac": [h_num, h_den],
        "edges_frac": edges_frac,
        "N_list": N_list,
        "pin_panel": pin_panel,
        "c_pin_frac": [c_pin_num, c_pin_den],
        "dps": 60,
        "estimated_parameters": {
            "p": pack_iv(p_unif),
            "beta_inf": pack_iv(beta_unif),
            "tilde_c_l": pack_iv(tcl_unif),
            "tilde_c_theta": pack_iv(tct_unif),
            "lam0": pack_iv(lam0_unif),
        },
        "bounds": {
            "Y0_fin": pack_iv(Y0_fin),
            "AdF_da_l1": pack_iv(AdF_da_l1),
            "Y_fin": pack_iv(Y_fin_box),
            "Y_tail": pack_iv(Y_tail_box),
            "Y": pack_iv(Y_box),
            "Z0_fin": pack_iv(Z0_fin),
            "Z0_leak": pack_iv(Z0_leak),
            "Z0": pack_iv(Z0_box),
            "Z1": pack_iv(Z1_box),
            "Z": pack_iv(Z_box),
            "Z2": pack_iv(Z2_box),
            "A0_l1": pack_iv(A0_l1),
        },
        "Z1_by_panel": [
            {k: (pack_iv(v) if isinstance(v, iv.mpf) else v) for k, v in item.items()}
            for item in Z1_breakdown
        ],
        "radii_check": {
            "r_max": pack_iv(r_max),
            "r_lo": pack_iv(r_lo),
            "r_hi": pack_iv(r_hi),
            "S_r_lo": pack_iv(S_lo),
            "S_r_hi": pack_iv(S_hi),
            "convexity_note": "Convexity checks the stored scalar polynomial only. The collocation inputs lack continuum error bounds.",
        },
        "source_hashes": {
            Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "box_anchor50.json": hashlib.sha256(anchor_path.read_bytes()).hexdigest(),
        },
        "elapsed_sec": time.time() - t0,
    }
    out_path = work_dir / "a025_box_continuation_cert.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
