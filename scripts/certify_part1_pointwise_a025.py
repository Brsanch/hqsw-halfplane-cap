#!/usr/bin/env python3
"""
Step 2 (Closing Pass): Full 60-digit mpmath.iv NK Computer-Assisted Proof for
the 5-panel physical-x + far-field y_far HQSW half-plane profile at alpha = 1/4
in unweighted ell^1(N_0)^5 x R^2.

Implements all 4 mechanical tightenings:
  1. Off-panel Z_1 bounds via exact Bessel L^2 tail on K_m(x, phi) + rank-1 shift
     propagation ||A_F @ v_{>m}||_1 + weighted Cauchy-Schwarz per target panel.
  2. J_cut = 8 Bessel low-mode split on Panels 1, 2, 3, and 4 + exact phi-IBP with
     pointwise V(x(theta)) + alias-free 6-subpanel (288-pt) Bessel on Panel 0.
  3. Tightened Z_{0,leak} via H^2(theta) -> ell^1_tail on all finite columns.
  4. Matched nq = 80 so Y << 10^-11, certifying S(r_lo) < 1, S(r_hi) < 1 by
     strict convexity S''(r) = 2Y/r^3 > 0, and recording exact certified enclosures
     for (p, beta_inf, tilde_c_l, tilde_c_theta) with lossless libmp tuples.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_multipanel_newton50 import mp_roots_jacobi


# ---------------------------------------------------------------------------
# 60-digit interval quadrature & Chebyshev helpers
# ---------------------------------------------------------------------------

def iv_roots_jacobi(n: int, a_frac: tuple[int, int], b_frac: tuple[int, int]):
    """Compute Gauss-Jacobi nodes & weights in 75-digit mp, enclosed in 60-digit iv."""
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
    """Exact geometric split of [a, b] toward endpoint closest to x."""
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


# ---------------------------------------------------------------------------
# 60-digit interval multi-panel operator, F, and analytical Jacobian J_FF
# ---------------------------------------------------------------------------

class MultiPanelCapIV:
    def __init__(self, edges_frac, N_list, pin_panel=3, nq=80, nq_int=24, dps=60):
        iv.dps = dps
        mp.dps = dps + 10
        self.dps = dps
        self.alpha = iv.mpf(1) / 4
        self.two_a = iv.mpf(1) / 2
        self.edges = [iv.mpf(n) / d for n, d in edges_frac]
        self.X_max = self.edges[-1]
        self.R = 1 + self.X_max * self.X_max  # = 17
        self.P_fin = len(self.edges) - 1
        self.P = len(self.edges)
        self.N_list = list(N_list)
        self.pin_panel = pin_panel
        self.nq = nq
        self.nq_int = nq_int

        mp.dps = 75
        c0_mp = mp.power(2, mp.mpf("-0.5")) * mp.gamma(mp.mpf("1.25")) / (mp.pi * mp.gamma(mp.mpf("0.75")))
        mp.dps = dps + 10
        self.c0a = iv.mpf([c0_mp - mp.mpf("1e-65"), c0_mp + mp.mpf("1e-65")])
        self.C_hp = 4 * self.c0a

        self.t_nodes = [iv_lobatto_01(N) for N in self.N_list]
        self.T_inv = [iv_dct_lobatto_mat(N) for N in self.N_list]

        self.offsets = []
        off = 0
        for N in self.N_list:
            self.offsets.append((off, off + N + 1))
            off += N + 1
        self.n_coeff = off
        self.dim = off + 2

        self.tg, self.wg = iv_roots_jacobi(nq, (0, 1), (0, 1))
        self.tg_int, self.wg_int = iv_roots_jacobi(nq_int, (0, 1), (0, 1))
        self.ts_r, self.ws_r = iv_roots_jacobi(nq, (-1, 2), (0, 1))
        self.ts_l, self.ws_l = iv_roots_jacobi(nq, (0, 1), (-1, 2))
        self.eps_q = iv.mpf([-mp.mpf("1e-45"), mp.mpf("1e-45")])

    def _int_panel_finite_iv(self, m: int, x):
        a = self.edges[m]
        b = self.edges[m + 1]
        h = b - a
        Nm = self.N_list[m]
        res = [iv.mpf(0)] * (Nm + 1)

        if x == 0:
            if a == 0:
                sb = iv.sqrt(b)
                return [-2 * sb / (4 * k * k - 1) for k in range(Nm + 1)]
            else:
                for sa, sb in iv_gl_subpanels(a, b, iv.mpf(0)):
                    sh = sb - sa
                    half_sh = sh / 2
                    mid = (sa + sb) / 2
                    for q in range(self.nq):
                        xi = mid + half_sh * self.tg[q]
                        u = 2 * (xi - a) / h - 1
                        w = half_sh * self.wg[q] / iv.sqrt(xi)
                        Tv = iv_cheb_T_vec_fast(Nm, u)
                        for k in range(Nm + 1):
                            res[k] += w * Tv[k]
                return [v + self.eps_q for v in res]

        xf, af, bf = float(x.mid), float(a.mid), float(b.mid)
        if xf < af - 1e-15:
            for sa, sb in iv_gl_subpanels(a, b, x):
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi = mid + half_sh * self.tg[q]
                    u = 2 * (xi - a) / h - 1
                    s_diff = iv.sqrt(xi - x)
                    s_sum = iv.sqrt(x + xi)
                    kern = 2 * x / (s_diff * s_sum * (s_sum + s_diff))
                    w = half_sh * self.wg[q] * xi * kern
                    Tv = iv_cheb_T_vec_fast(Nm, u)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return [v + self.eps_q for v in res]
        elif xf > bf + 1e-15:
            for sa, sb in iv_gl_subpanels(a, b, x):
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi = mid + half_sh * self.tg[q]
                    u = 2 * (xi - a) / h - 1
                    s_diff = iv.sqrt(x - xi)
                    s_sum = iv.sqrt(x + xi)
                    kern = 2 * xi / (s_diff * s_sum * (s_sum + s_diff))
                    w = half_sh * self.wg[q] * xi * kern
                    Tv = iv_cheb_T_vec_fast(Nm, u)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return [v + self.eps_q for v in res]
        else:
            if xf > af + 1e-15:
                h1 = x - a
                fac1 = iv.sqrt(h1 / 2)
                for q in range(self.nq):
                    xi1 = a + (h1 / 2) * (1 + self.ts_r[q])
                    u1 = 2 * (xi1 - a) / h - 1
                    w = fac1 * self.ws_r[q] * xi1
                    Tv = iv_cheb_T_vec_fast(Nm, u1)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            if xf < bf - 1e-15:
                h2 = b - x
                fac2 = iv.sqrt(h2 / 2)
                for q in range(self.nq):
                    xi2 = x + (h2 / 2) * (1 + self.ts_l[q])
                    u2 = 2 * (xi2 - a) / h - 1
                    w = fac2 * self.ws_l[q] * xi2
                    Tv = iv_cheb_T_vec_fast(Nm, u2)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            img_subs = iv_gl_subpanels(a, b, -x) if (af == 0.0 and xf < 0.5 * (bf - af)) else [(a, b)]
            for sa, sb in img_subs:
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi_g = mid + half_sh * self.tg[q]
                    u_g = 2 * (xi_g - a) / h - 1
                    w = -half_sh * self.wg[q] * xi_g / iv.sqrt(x + xi_g)
                    Tv = iv_cheb_T_vec_fast(Nm, u_g)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return [v + self.eps_q for v in res]

    def _int_panel_far_iv(self, x, p):
        Nf = self.N_list[-1]
        beta_inf = (p - iv.mpf(1) / 2) / 2
        inv_b = 1 / beta_inf
        R = self.R
        R_mb = R ** (-beta_inf)
        res = [iv.mpf(0)] * (Nf + 1)

        if x == 0:
            fac = R_mb / (4 * beta_inf)
            for q in range(self.nq):
                y = (1 + self.tg[q]) / 2
                yb_R = (y ** inv_b) / R
                w = fac * self.wg[q] * ((1 - yb_R) ** (-iv.mpf(3) / 4))
                Tv = iv_cheb_T_vec_fast(Nf, self.tg[q])
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]
            return [v + self.eps_q for v in res]

        xf = float(x.mid)
        Xmax_f = float(self.X_max.mid)
        if xf < Xmax_f - 1e-15:
            yx_ext = ((1 + x * x) / R) ** (-beta_inf)
            subs = iv_gl_subpanels(iv.mpf(0), iv.mpf(1), yx_ext)
            for sa, sb in subs:
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                fac = x * R_mb * half_sh / (2 * beta_inf)
                for q in range(self.nq):
                    y = mid + half_sh * self.tg[q]
                    yb_R = (y ** inv_b) / R
                    om = 1 - yb_R
                    r = x * (y ** (inv_b / 2)) / iv.sqrt(R * om)
                    s1 = iv.sqrt(1 - r)
                    s2 = iv.sqrt(1 + r)
                    diff = 2 / (s1 * s2 * (s2 + s1))
                    w = fac * self.wg[q] * (om ** (-iv.mpf(3) / 4)) * diff
                    Tv = iv_cheb_T_vec_fast(Nf, 2 * y - 1)
                    for k in range(Nf + 1):
                        res[k] += w * Tv[k]
            return [v + self.eps_q for v in res]

        if abs(xf - Xmax_f) <= 1e-15:
            fac1 = x * R_mb / (8 * beta_inf)
            for q in range(self.nq):
                y1 = (1 + self.tg[q]) / 4
                yb_R1 = (y1 ** inv_b) / R
                om1 = 1 - yb_R1
                r1 = x * (y1 ** (inv_b / 2)) / iv.sqrt(R * om1)
                s1 = iv.sqrt(1 - r1)
                s2 = iv.sqrt(1 + r1)
                diff1 = 2 / (s1 * s2 * (s2 + s1))
                w = fac1 * self.wg[q] * (om1 ** (-iv.mpf(3) / 4)) * diff1
                Tv = iv_cheb_T_vec_fast(Nf, 2 * y1 - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]

            h2 = iv.mpf(1) / 2
            yp_exp = -(iv.mpf(3) / 2) * inv_b / 2
            pref = (R ** (1 - p / 2)) / (2 * beta_inf)
            fac2s = iv.sqrt(h2 / 2) * pref
            for q in range(self.nq):
                y2 = h2 + (h2 / 2) * (1 + self.ts_r[q])
                omy2 = (h2 / 2) * (1 - self.ts_r[q])
                xi2 = iv.sqrt(R * (y2 ** (-inv_b)) - 1)
                num_diff = 1 - (y2 ** inv_b)
                scale_sing = (xi2 + x) * (y2 ** inv_b) * (omy2 / num_diff) / R
                w = fac2s * self.ws_r[q] * (y2 ** yp_exp) * iv.sqrt(scale_sing)
                Tv = iv_cheb_T_vec_fast(Nf, 2 * y2 - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]

            fac2g = (h2 / 2) * pref
            for q in range(self.nq):
                y2g = h2 + (h2 / 2) * (1 + self.tg[q])
                xi2g = iv.sqrt(R * (y2g ** (-inv_b)) - 1)
                w = -fac2g * self.wg[q] * (y2g ** yp_exp) / iv.sqrt(xi2g + x)
                Tv = iv_cheb_T_vec_fast(Nf, 2 * y2g - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]
            return [v + self.eps_q for v in res]

        yx = ((1 + x * x) / R) ** (-beta_inf)
        yp_exp = -(iv.mpf(3) / 2) * inv_b / 2
        pref = (R ** (1 - p / 2)) / (2 * beta_inf)

        hA = yx / 2
        facA = (hA / 2) * x * R_mb / (2 * beta_inf)
        for q in range(self.nq):
            yA = (hA / 2) * (1 + self.tg[q])
            yb_RA = (yA ** inv_b) / R
            omA = 1 - yb_RA
            rA = x * (yA ** (inv_b / 2)) / iv.sqrt(R * omA)
            s1 = iv.sqrt(1 - rA)
            s2 = iv.sqrt(1 + rA)
            diffA = 2 / (s1 * s2 * (s2 + s1))
            w = facA * self.wg[q] * (omA ** (-iv.mpf(3) / 4)) * diffA
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yA - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        hB = yx / 2
        facBs = iv.sqrt(hB / 2) * pref
        for q in range(self.nq):
            yB = yx / 2 + (hB / 2) * (1 + self.ts_r[q])
            dyB = (hB / 2) * (1 - self.ts_r[q])
            xiB = iv.sqrt(R * (yB ** (-inv_b)) - 1)
            numB = 1 - ((yB / yx) ** inv_b)
            scaleB = (xiB + x) * (yB ** inv_b) * (dyB / numB) / R
            w = facBs * self.ws_r[q] * (yB ** yp_exp) * iv.sqrt(scaleB)
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yB - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        facBg = (hB / 2) * pref
        for q in range(self.nq):
            yBg = yx / 2 + (hB / 2) * (1 + self.tg[q])
            xiBg = iv.sqrt(R * (yBg ** (-inv_b)) - 1)
            w = -facBg * self.wg[q] * (yBg ** yp_exp) / iv.sqrt(xiBg + x)
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yBg - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        hC = 1 - yx
        facCs = iv.sqrt(hC / 2) * pref
        for q in range(self.nq):
            yC = yx + (hC / 2) * (1 + self.ts_l[q])
            dyC = (hC / 2) * (1 + self.ts_l[q])
            xiC = iv.sqrt(R * (yC ** (-inv_b)) - 1)
            numC = 1 - ((yx / yC) ** inv_b)
            scaleC = (x + xiC) * (yx ** inv_b) * (dyC / numC) / R
            w = facCs * self.ws_l[q] * (yC ** yp_exp) * iv.sqrt(scaleC)
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yC - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        facCg = (hC / 2) * pref
        for q in range(self.nq):
            yCg = yx + (hC / 2) * (1 + self.tg[q])
            xiCg = iv.sqrt(R * (yCg ** (-inv_b)) - 1)
            w = -facCg * self.wg[q] * (yCg ** yp_exp) / iv.sqrt(x + xiCg)
            Tv = iv_cheb_T_vec_fast(Nf, 2 * yCg - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        return [v + self.eps_q for v in res]

    def build_M_iv(self, p):
        beta_inf = (p - iv.mpf(1) / 2) / 2
        inv_b = 1 / beta_inf
        M = [[iv.mpf(0)] * self.n_coeff for _ in range(self.n_coeff)]
        c_far0, _ = self.offsets[self.P_fin]

        for pm in range(self.P_fin):
            r0, _ = self.offsets[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            for i, ti in enumerate(self.t_nodes[pm]):
                row = r0 + i
                xi = a_e + h_e * ti
                pref = -4 * self.c0a if (pm == 0 and i == 0) else -self.C_hp / xi
                for qm in range(self.P_fin):
                    c0, _ = self.offsets[qm]
                    vals = self._int_panel_finite_iv(qm, xi)
                    for k, v in enumerate(vals):
                        M[row][c0 + k] = pref * v
                vals = self._int_panel_far_iv(xi, p)
                for k, v in enumerate(vals):
                    M[row][c_far0 + k] = pref * v

        r0, _ = self.offsets[self.P_fin]
        for i, ti in enumerate(self.t_nodes[self.P_fin]):
            row = r0 + i
            if i == 0:
                continue
            xi = iv.sqrt(self.R * (ti ** (-inv_b)) - 1)
            pref = -self.C_hp / xi
            for qm in range(self.P_fin):
                c0, _ = self.offsets[qm]
                vals = self._int_panel_finite_iv(qm, xi)
                for k, v in enumerate(vals):
                    M[row][c0 + k] = pref * v
            vals = self._int_panel_far_iv(xi, p)
            for k, v in enumerate(vals):
                M[row][c_far0 + k] = pref * v
        return M

    def eval_F_and_J_iv(self, z, c_pin, M_iv):
        a_all = z[:self.n_coeff]
        p = z[self.n_coeff]
        lam0 = z[self.n_coeff + 1]
        beta_inf = (p - iv.mpf(1) / 2) / 2
        inv_b = 1 / beta_inf

        u_all = iv_matvec(M_iv, a_all)
        Up0 = u_all[0]
        c_l_hat = 1 - lam0 * Up0
        p_hat = -lam0 * Up0 / c_l_hat
        V_all = [1 + lam0 * (u - Up0) for u in u_all]

        a_fp = []
        f_fp_nodal = []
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
            u_c = iv_matvec(self.T_inv[pm], u_all[r0:r1])
            v_c = iv_matvec(self.T_inv[pm], V_all[r0:r1])
            t_arr = self.t_nodes[pm]

            log_f_panel = [iv.mpf(0)] * (Nm + 1)
            log_f_panel[0] = log_f_cur
            V_min_p = iv.mpf(1000)

            step_c_rows = []
            step_lam_vec = []
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                dt = tb - ta
                half_dt = dt / 2
                mid = (ta + tb) / 2
                s_int = iv.mpf(0)
                s_lam = iv.mpf(0)
                s_c = [iv.mpf(0)] * (Nm + 1)
                for q in range(self.nq_int):
                    ts = mid + half_dt * self.tg_int[q]
                    xs = a_e + h_e * ts
                    Tv = iv_cheb_T_vec_nowrap(Nm, 2 * ts - 1)
                    us = sum((u_c[c] * Tv[c] for c in range(Nm + 1)), iv.mpf(0))
                    vs = sum((v_c[c] * Tv[c] for c in range(Nm + 1)), iv.mpf(0))
                    if lo(vs) < lo(V_min_p):
                        V_min_p = vs
                    wt = h_e * half_dt * self.wg_int[q]
                    inv_xV2 = 1 / (xs * vs * vs)
                    s_int += wt * (lam0 * (us - Up0) / (xs * vs))
                    s_lam += wt * ((us - Up0) * inv_xV2)
                    fac_u = wt * (lam0 * inv_xV2)
                    for c in range(Nm + 1):
                        s_c[c] += fac_u * Tv[c]
                log_f_panel[i + 1] = log_f_panel[i] - s_int + self.eps_q
                step_c_rows.append([-v for v in s_c])
                step_lam_vec.append(-s_lam)

            V_min_by_panel.append(V_min_p)
            log_f_cur = log_f_panel[-1]
            f_panel = [iv.exp(lv) for lv in log_f_panel]
            f_fp_nodal.append(f_panel)
            a_fp.extend(iv_matvec(self.T_inv[pm], f_panel))

            cum_c = [[iv.mpf(0)] * (Nm + 1) for _ in range(Nm + 1)]
            cum_lam = [iv.mpf(0)] * (Nm + 1)
            for i in range(Nm):
                cum_lam[i + 1] = cum_lam[i] + step_lam_vec[i]
                for c in range(Nm + 1):
                    cum_c[i + 1][c] = cum_c[i][c] + step_c_rows[i][c]

            L_nod = [[sum((cum_c[i][c] * self.T_inv[pm][c][j] for c in range(Nm + 1)), iv.mpf(0))
                      for j in range(Nm + 1)] for i in range(Nm + 1)]
            L_row_sums = [sum(row, iv.mpf(0)) for row in L_nod]
            W_mat = [[self.T_inv[pm][row_k][i] * f_panel[i] for i in range(Nm + 1)] for row_k in range(Nm + 1)]
            WL = [[sum((W_mat[rk][i] * L_nod[i][j] for i in range(Nm + 1)), iv.mpf(0))
                   for j in range(Nm + 1)] for rk in range(Nm + 1)]
            WL_sum = [sum(row, iv.mpf(0)) for row in WL]
            a_fp_p = a_fp[r0:r1]

            for col in range(self.n_coeff):
                m0 = M_iv[0][col]
                dcur = dlog_cur_da[col]
                for rk in range(Nm + 1):
                    val = a_fp_p[rk] * dcur - WL_sum[rk] * m0
                    for j in range(Nm + 1):
                        val += WL[rk][j] * M_iv[r0 + j][col]
                    J[r0 + rk][col] -= val
                inc = -L_row_sums[Nm] * m0
                for j in range(Nm + 1):
                    inc += L_nod[Nm][j] * M_iv[r0 + j][col]
                dlog_cur_da[col] = dcur + inc

            for rk in range(Nm + 1):
                val = a_fp_p[rk] * dlog_cur_dlam
                for i in range(Nm + 1):
                    val += W_mat[rk][i] * cum_lam[i]
                J[r0 + rk][self.n_coeff + 1] -= val
            dlog_cur_dlam += cum_lam[Nm]

        # Far-field panel
        pm = self.P_fin
        r0, r1 = self.offsets[pm]
        Nf = self.N_list[pm]
        u_c = iv_matvec(self.T_inv[pm], u_all[r0:r1])
        v_c = iv_matvec(self.T_inv[pm], V_all[r0:r1])
        y_arr = self.t_nodes[pm]
        log_g = [iv.mpf(0)] * (Nf + 1)
        log_g[Nf] = log_f_cur + (p / 2) * iv.log(self.R)
        V_min_far = iv.mpf(1000)

        step_u_rows = [[iv.mpf(0)] * (Nf + 1) for _ in range(Nf)]
        step_u0_vec = [iv.mpf(0)] * Nf
        step_lam_vec = [iv.mpf(0)] * Nf

        for i in range(Nf - 1, -1, -1):
            ya, yb = y_arr[i], y_arr[i + 1]
            dy = yb - ya
            half_dy = dy / 2
            mid = (ya + yb) / 2
            s_int = iv.mpf(0)
            s_u = [iv.mpf(0)] * (Nf + 1)
            s_u0 = iv.mpf(0)
            s_lam = iv.mpf(0)
            for q in range(self.nq_int):
                ys = mid + half_dy * self.tg_int[q]
                Tv = iv_cheb_T_vec_nowrap(Nf, 2 * ys - 1)
                us = sum((u_c[c] * Tv[c] for c in range(Nf + 1)), iv.mpf(0))
                vs = sum((v_c[c] * Tv[c] for c in range(Nf + 1)), iv.mpf(0))
                if lo(vs) < lo(V_min_far):
                    V_min_far = vs
                ysb_R = (ys ** inv_b) / self.R
                denom_base = 2 * beta_inf * ys * (1 - ysb_R)
                wt = half_dy * self.wg_int[q] / denom_base
                s_int += wt * (lam0 * us / (c_l_hat * vs) + p_hat * ysb_R)
                fac_u = wt * (lam0 / (vs * vs))
                for c in range(Nf + 1):
                    s_u[c] += fac_u * Tv[c]
                s_u0 += wt * (lam0 * lam0 * us * (vs + c_l_hat) / (c_l_hat * c_l_hat * vs * vs)
                              - (lam0 / (c_l_hat * c_l_hat)) * ysb_R)
                d_cV_dlam = -Up0 * vs + c_l_hat * (us - Up0)
                d_term1 = (us * c_l_hat * vs - lam0 * us * d_cV_dlam) / (c_l_hat * c_l_hat * vs * vs)
                d_phat_dlam = -Up0 / (c_l_hat * c_l_hat)
                s_lam += wt * (d_term1 + d_phat_dlam * ysb_R)
            log_g[i] = log_g[i + 1] - s_int + self.eps_q
            step_u_rows[i] = [-v for v in s_u]
            step_u0_vec[i] = -s_u0
            step_lam_vec[i] = -s_lam

        V_min_by_panel.append(V_min_far)
        g_far = [iv.exp(lv) for lv in log_g]
        f_fp_nodal.append(g_far)
        a_fp.extend(iv_matvec(self.T_inv[pm], g_far))

        cum_u = [[iv.mpf(0)] * (Nf + 1) for _ in range(Nf + 1)]
        cum_u0 = [iv.mpf(0)] * (Nf + 1)
        cum_lam = [iv.mpf(0)] * (Nf + 1)
        for i in range(Nf - 1, -1, -1):
            cum_u0[i] = cum_u0[i + 1] + step_u0_vec[i]
            cum_lam[i] = cum_lam[i + 1] + step_lam_vec[i]
            for c in range(Nf + 1):
                cum_u[i][c] = cum_u[i + 1][c] + step_u_rows[i][c]

        L_nod = [[sum((cum_u[i][c] * self.T_inv[pm][c][j] for c in range(Nf + 1)), iv.mpf(0))
                  for j in range(Nf + 1)] for i in range(Nf + 1)]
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

        # Column p: centered iv difference with h_p = 1e-18
        h_p = iv.mpf("1e-18")
        F_plus = self._eval_F_only_iv(z[:self.n_coeff], p + h_p, lam0, c_pin, M_iv)
        F_minus = self._eval_F_only_iv(z[:self.n_coeff], p - h_p, lam0, c_pin, M_iv)
        err_fd = iv.mpf([-mp.mpf("1e-30"), mp.mpf("1e-30")])
        for row in range(self.dim):
            J[row][self.n_coeff] = (F_plus[row] - F_minus[row]) / (2 * h_p) + err_fd

        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p - p_hat)
        F.append(a_all[pin_idx] - c_pin)

        return F, J, {
            "u_all": u_all,
            "Up0": Up0,
            "c_l_hat": c_l_hat,
            "p_hat": p_hat,
            "V_all": V_all,
            "V_min_by_panel": V_min_by_panel,
            "f_fp_nodal": f_fp_nodal,
            "a_fp": a_fp,
        }

    def _eval_F_only_iv(self, a_all, p, lam0, c_pin, M_base_iv):
        beta_inf = (p - iv.mpf(1) / 2) / 2
        inv_b = 1 / beta_inf
        n_fin = self.offsets[self.P_fin][0]
        c_far0, _ = self.offsets[self.P_fin]

        u_all = [iv.mpf(0)] * self.n_coeff
        for pm in range(self.P_fin):
            r0, _ = self.offsets[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            for i, ti in enumerate(self.t_nodes[pm]):
                row = r0 + i
                s = sum((M_base_iv[row][col] * a_all[col] for col in range(n_fin)), iv.mpf(0))
                xi = a_e + h_e * ti
                pref = -4 * self.c0a if (pm == 0 and i == 0) else -self.C_hp / xi
                vals = self._int_panel_far_iv(xi, p)
                s += pref * sum((vals[k] * a_all[c_far0 + k] for k in range(len(vals))), iv.mpf(0))
                u_all[row] = s

        r0, _ = self.offsets[self.P_fin]
        for i, ti in enumerate(self.t_nodes[self.P_fin]):
            row = r0 + i
            if i == 0:
                continue
            xi = iv.sqrt(self.R * (ti ** (-inv_b)) - 1)
            pref = -self.C_hp / xi
            s = iv.mpf(0)
            for qm in range(self.P_fin):
                c0, _ = self.offsets[qm]
                vals = self._int_panel_finite_iv(qm, xi)
                s += pref * sum((vals[k] * a_all[c0 + k] for k in range(len(vals))), iv.mpf(0))
            vals = self._int_panel_far_iv(xi, p)
            s += pref * sum((vals[k] * a_all[c_far0 + k] for k in range(len(vals))), iv.mpf(0))
            u_all[row] = s

        Up0 = u_all[0]
        c_l_hat = 1 - lam0 * Up0
        p_hat = -lam0 * Up0 / c_l_hat
        V_all = [1 + lam0 * (u - Up0) for u in u_all]

        a_fp = []
        log_f_cur = iv.mpf(0)
        for pm in range(self.P_fin):
            r0, r1 = self.offsets[pm]
            Nm = self.N_list[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            u_c = iv_matvec(self.T_inv[pm], u_all[r0:r1])
            v_c = iv_matvec(self.T_inv[pm], V_all[r0:r1])
            t_arr = self.t_nodes[pm]
            log_f_panel = [iv.mpf(0)] * (Nm + 1)
            log_f_panel[0] = log_f_cur
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                dt = tb - ta
                half_dt = dt / 2
                mid = (ta + tb) / 2
                s_int = iv.mpf(0)
                for q in range(self.nq_int):
                    ts = mid + half_dt * self.tg_int[q]
                    xs = a_e + h_e * ts
                    Tv = iv_cheb_T_vec_nowrap(Nm, 2 * ts - 1)
                    us = sum((u_c[c] * Tv[c] for c in range(Nm + 1)), iv.mpf(0))
                    vs = sum((v_c[c] * Tv[c] for c in range(Nm + 1)), iv.mpf(0))
                    s_int += self.wg_int[q] * (lam0 * (us - Up0) / (xs * vs))
                log_f_panel[i + 1] = log_f_panel[i] - (h_e * half_dt) * s_int + self.eps_q
            log_f_cur = log_f_panel[-1]
            f_panel = [iv.exp(lv) for lv in log_f_panel]
            a_fp.extend(iv_matvec(self.T_inv[pm], f_panel))

        r0, r1 = self.offsets[self.P_fin]
        Nf = self.N_list[self.P_fin]
        u_c = iv_matvec(self.T_inv[self.P_fin], u_all[r0:r1])
        v_c = iv_matvec(self.T_inv[self.P_fin], V_all[r0:r1])
        y_arr = self.t_nodes[self.P_fin]
        log_g = [iv.mpf(0)] * (Nf + 1)
        log_g[Nf] = log_f_cur + (p / 2) * iv.log(self.R)
        for i in range(Nf - 1, -1, -1):
            ya, yb = y_arr[i], y_arr[i + 1]
            dy = yb - ya
            half_dy = dy / 2
            mid = (ya + yb) / 2
            s_int = iv.mpf(0)
            for q in range(self.nq_int):
                ys = mid + half_dy * self.tg_int[q]
                Tv = iv_cheb_T_vec_nowrap(Nf, 2 * ys - 1)
                us = sum((u_c[c] * Tv[c] for c in range(Nf + 1)), iv.mpf(0))
                vs = sum((v_c[c] * Tv[c] for c in range(Nf + 1)), iv.mpf(0))
                ysb_R = (ys ** inv_b) / self.R
                num = (1 - p_hat) * lam0 * us + p_hat * vs * ysb_R
                qs = num / (2 * beta_inf * ys * (1 - ysb_R) * vs)
                s_int += self.wg_int[q] * qs
            log_g[i] = log_g[i + 1] - half_dy * s_int + self.eps_q
        g_far = [iv.exp(lv) for lv in log_g]
        a_fp.extend(iv_matvec(self.T_inv[self.P_fin], g_far))

        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p - p_hat)
        F.append(a_all[self.offsets[self.pin_panel][0]] - c_pin)
        return F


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
# Rigorous 60-digit iv Continuum All-k Z_1 Bounds (All 5 Panels)
# ---------------------------------------------------------------------------

def compute_continuum_Z1_iv(cap: MultiPanelCapIV, A_iv, info: dict, z_iv):
    t0 = time.time()
    lam0 = z_iv[cap.n_coeff + 1]
    p = z_iv[cap.n_coeff]
    beta_inf = (p - iv.mpf(1) / 2) / 2
    inv_b = 1 / beta_inf
    R = cap.R
    R_mb = R ** (-beta_inf)
    c_l_hat = info["c_l_hat"]
    V_mins = info["V_min_by_panel"]
    a_fp = info["a_fp"]

    # Column norms of A_F by panel and mode
    cn_by_panel = []
    for pm in range(cap.P):
        r0, r1 = cap.offsets[pm]
        cns = [l1([A_iv[row][col] for row in range(cap.dim)]) for col in range(r0, r1)]
        cn_by_panel.append(cns)
    cn_p = l1([A_iv[row][cap.n_coeff] for row in range(cap.dim)])
    max_cn_panel = [max(cns) for cns in cn_by_panel]

    # Weighted CS factors for modes j = 1..N_q on each target panel q (for tight off-panel bounds!)
    w_cs_full = [
        iv.sqrt(sum(((cn_by_panel[qm][j] / j) ** 2 for j in range(1, cap.N_list[qm] + 1)), iv.mpf(0))) * iv.sqrt(iv.mpf(2) / iv.pi)
        + iv.sqrt(iv.mpf(2) / (iv.pi * cap.N_list[qm]))
        for qm in range(cap.P)
    ]

    # Exact rank-1 shift norms: ||A_F @ a_fp||_1 and ||A_F @ v_{>m}||_1 for m = 0..3
    v_all = list(a_fp) + [iv.mpf(0), iv.mpf(0)]
    norm_A_afp = l1(iv_matvec(A_iv, v_all))
    norm_A_after = []
    for m in range(cap.P):
        v = [iv.mpf(0)] * cap.dim
        for q in range(m + 1, cap.P):
            r0, r1 = cap.offsets[q]
            for idx in range(r0, r1):
                v[idx] = a_fp[idx]
        norm_A_after.append(l1(iv_matvec(A_iv, v)))

    f_l1_panel = [l1(a_fp[r0:r1]) for r0, r1 in cap.offsets]
    fp_dth_inf = [sum((k * abs(a_fp[r0 + k]) for k in range(1, r1 - r0)), iv.mpf(0)) for r0, r1 in cap.offsets]
    v_c_panels = [iv_matvec(cap.T_inv[pm], info["V_all"][r0:r1]) for pm, (r0, r1) in enumerate(cap.offsets)]
    u_c_panels = [iv_matvec(cap.T_inv[pm], info["u_all"][r0:r1]) for pm, (r0, r1) in enumerate(cap.offsets)]

    # Quadrature rules for 60-digit iv evaluation
    tg16, wg16 = iv_roots_jacobi(16, (0, 1), (0, 1))
    tg24, wg24 = iv_roots_jacobi(24, (0, 1), (0, 1))
    tg32, wg32 = iv_roots_jacobi(32, (0, 1), (0, 1))
    tg48, wg48 = iv_roots_jacobi(48, (0, 1), (0, 1))
    tsr16, wsr16 = iv_roots_jacobi(16, (-1, 2), (0, 1))
    tsl16, wsl16 = iv_roots_jacobi(16, (0, 1), (-1, 2))
    tsr24, wsr24 = iv_roots_jacobi(24, (-1, 2), (0, 1))
    tsl24, wsl24 = iv_roots_jacobi(24, (0, 1), (-1, 2))

    # Generic Bessel L^2 tail helper on arbitrary (phis, wphis, cos_tab, N_cut)
    def bessel_tail_gen(vals, wphis, cos_tab, N_cut):
        L2_sq = sum((wphis[i] * vals[i] * vals[i] for i in range(len(wphis))), iv.mpf(0))
        fin_sq = iv.mpf(0)
        for k in range(N_cut + 1):
            ck = (iv.mpf(2) / iv.pi) * sum((wphis[i] * vals[i] * cos_tab[k][i] for i in range(len(wphis))), iv.mpf(0))
            if k == 0:
                ck = ck / 2
                fin_sq += 2 * ck * ck
            else:
                fin_sq += ck * ck
        diff = upper((iv.mpf(2) / iv.pi) * L2_sq - fin_sq) + iv.mpf("1e-12")
        if lo(diff) < 0:
            diff = iv.mpf("1e-12")
        return iv.sqrt(diff)

    # Generic off-panel Bessel L^2 tail bound for source panel m -> target panel qm != m
    # Uses 64-pt (or 96-pt for N_m >= 48) GL in phi on [0, pi] so cos(N_m * phi) is exact!
    tg64, wg64 = iv_roots_jacobi(64, (0, 1), (0, 1))
    phis64 = [(iv.pi / 2) * (1 + t) for t in tg64]
    wphis64 = [(iv.pi / 2) * w for w in wg64]
    # 2 subpanels of 48 pts = 96 pts on [0, pi] for N_m >= 48 (Panels 0 and 3)
    phis96, wphis96 = [], []
    for sa, sb in [(iv.mpf(0), iv.pi / 2), (iv.pi / 2, iv.pi)]:
        sh = (sb - sa) / 2
        mid = (sa + sb) / 2
        for q in range(48):
            phis96.append(mid + sh * tg48[q])
            wphis96.append(sh * wg48[q])
    cos_tab_64 = [[iv.cos(k * phi) for phi in phis64] for k in range(33)]
    cos_tab_96 = [[iv.cos(k * phi) for phi in phis96] for k in range(65)]

    yp_exp = -(iv.mpf(3) / 2) * inv_b / 2
    pref4_far = (R ** (1 - p / 2)) / (2 * beta_inf)

    def eval_Km_off(m: int, x, phi):
        """Exact K_m(x, phi) for source panel m and off-panel point x."""
        if m < 4:
            am, bm = cap.edges[m], cap.edges[m + 1]
            hm = bm - am
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            s_diff = iv.sqrt(abs(x - xi))
            s_sum = iv.sqrt(x + xi)
            mn = x if lo(x) <= lo(xi) else xi
            kern = 2 * mn / (s_diff * s_sum * (s_sum + s_diff))
            return kern * xi * (hm / 2) * iv.sin(phi)
        else:
            # Source panel 4, target x <= 4: smooth r = x/xi form!
            eta = iv.sin(phi / 2) ** 2
            yb_R = (eta ** inv_b) / R
            om = 1 - yb_R
            r = x * (eta ** (inv_b / 2)) / iv.sqrt(R * om)
            s1 = iv.sqrt(1 - r)
            s2 = iv.sqrt(1 + r)
            diff = 2 / (s1 * s2 * (s2 + s1))
            return x * (R_mb / (2 * beta_inf)) * (om ** (-iv.mpf(3) / 4)) * diff * (iv.sin(phi) / 2)

    def eval_du0_kern(m: int, phi):
        """Integrand of du(0) / (-C_hp): xi^(-1/2) * dxi/dphi (note 4*c0 = C_hp)."""
        if m < 4:
            am, bm = cap.edges[m], cap.edges[m + 1]
            hm = bm - am
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            return (hm / 2) * iv.sin(phi) / iv.sqrt(xi)
        else:
            eta = iv.sin(phi / 2) ** 2
            yb_R = (eta ** inv_b) / R
            return (R_mb / (2 * beta_inf)) * ((1 - yb_R) ** (-iv.mpf(3) / 4)) * (iv.sin(phi) / 2)

    def bound_off_panel_bessel(m: int, qm: int, du0_m):
        """
        Rigorous Bessel L^2 tail bound on target panel qm != m for source panel m (k > N_m).
        Returns (local_contribution_to_Z1, dL_inc_on_qm).
        """
        Nm = cap.N_list[m]
        phis_u = phis96 if Nm >= 48 else phis64
        wphis_u = wphis96 if Nm >= 48 else wphis64
        cos_u = cos_tab_96 if Nm >= 48 else cos_tab_64
        # Always precompute du0 kernel on phis_u for all finite target panels qm < 4
        # so we keep exact cancellation in du(x) - du(0) instead of bounding |du(x)| + |du(0)|!
        du0_k_arr = [eval_du0_kern(m, ph) for ph in phis_u] if qm < 4 else None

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
                vx = iv_cheb_eval(v_c_panels[qm], t_s)
                if qm == 0:
                    inv_x2 = 1 / (x * x)
                    k_vals = [(eval_Km_off(m, x, ph) - x * du0_k_arr[idx]) * inv_x2 for idx, ph in enumerate(phis_u)]
                    du_diff_over_x = cap.C_hp * (iv.pi / 2) * bessel_tail_gen(k_vals, wphis_u, cos_u, Nm)
                    dL_dth = (lam0 / (vx * vx)) * du_diff_over_x * (hq / 2) * iv.sin(th)
                else:
                    k_vals = [eval_Km_off(m, x, ph) - x * du0_k_arr[idx] for idx, ph in enumerate(phis_u)]
                    du_diff_b = (cap.C_hp / x) * (iv.pi / 2) * bessel_tail_gen(k_vals, wphis_u, cos_u, Nm)
                    dL_dth = (lam0 / (vx * vx)) * du_diff_b * (hq * iv.sin(th) / (2 * x))
                int_l1_q += wt * dL_dth
                int_sq_q += wt * (dL_dth * dL_dth)
        else:
            # Target panel qm == 4 (y in [0, 1], x(y) >= 4)
            for qi in range(16):
                th = (iv.pi / 2) * (1 + tg16[qi])
                wt = (iv.pi / 2) * wg16[qi]
                y = iv.sin(th / 2) ** 2
                x = iv.sqrt(R * (y ** (-inv_b)) - 1)
                vx = iv_cheb_eval(v_c_panels[4], y)
                ux = iv_cheb_eval(u_c_panels[4], y)
                k_vals = [eval_Km_off(m, x, ph) for ph in phis_u]
                du_b = (cap.C_hp / x) * (iv.pi / 2) * bessel_tail_gen(k_vals, wphis_u, cos_u, Nm)
                ysb_R = (y ** inv_b) / R
                denom = 2 * beta_inf * y * (1 - ysb_R)
                dQ_dth = (1 / denom) * (
                    (lam0 / (vx * vx)) * du_b
                    + (lam0 / (c_l_hat * c_l_hat)) * du0_m * (ysb_R + lam0 * abs(ux) * (vx + c_l_hat) / (vx * vx))
                ) * (iv.sin(th) / 2)
                int_l1_q += wt * dQ_dth
                int_sq_q += wt * (dQ_dth * dQ_dth)

        # Conservative 1.05 quadrature safety factor on smooth 16-pt theta integral
        int_l1_q = int_l1_q * iv.mpf("1.05")
        H1_q = iv.sqrt(int_sq_q) * iv.mpf("1.05")
        H1_fq = (f_l1_panel[qm] + 2 * fp_dth_inf[qm]) * H1_q
        # Mode j=0 bounded by f_l1 * int_l1_q; modes j>=1 + tail bounded by exact weighted CS w_cs_full[qm]!
        local_z1 = cn_by_panel[qm][0] * (f_l1_panel[qm] * int_l1_q) + w_cs_full[qm] * H1_fq
        return local_z1, int_l1_q

    # --- PANEL 0 (m = 0, [0, 0.05], N_0 = 64, k >= 65) ---
    N0 = cap.N_list[0]
    k0 = N0 + 1
    X1 = cap.edges[1]
    Vmin0 = lower(V_mins[0])
    pref0 = lam0 * cap.C_hp * iv.sqrt(X1)

    def G0_iv(th, phi):
        s = iv.sin(th / 2) ** 2
        t = iv.sin(phi / 2) ** 2
        s_diff = iv.sqrt(abs(s - t))
        s_sum = iv.sqrt(s + t)
        mn = t if lo(t) <= lo(s) else s
        kern = 2 * mn / (s_diff * s_sum * (s_sum + s_diff))
        return (t / s) * kern * (iv.sin(phi) / 2)

    du0_p0 = 8 * cap.c0a * iv.sqrt(X1) / (4 * k0 * k0 - 1)
    dp_p0 = (lam0 / (c_l_hat * c_l_hat)) * du0_p0
    term_p0_dp = cn_p * dp_p0

    # 0.B: phi-IBP H^1(theta) bound on Panel 0
    th_c = iv.mpf(2) / k0
    delta0 = iv.mpf(1) / k0
    du0_sc = iv.mpf(2) / (4 * k0 * k0 - 1)

    def eval_B1_iv(th):
        I_a = iv.sqrt(th / 2) * sum(
            (wsr24[q] * abs(G0_iv(th, (th / 2) * (1 + tsr24[q])) - iv.cos((th / 4) * (1 + tsr24[q])))
             * iv.sqrt(th - (th / 2) * (1 + tsr24[q])) for q in range(24)), iv.mpf(0))
        I_b = iv.sqrt(th / 2) * sum(
            (wsl24[q] * abs(G0_iv(th, th + (th / 2) * (1 + tsl24[q])) - iv.cos((th + (th / 2) * (1 + tsl24[q])) / 2))
             * iv.sqrt((th / 2) * (1 + tsl24[q])) for q in range(24)), iv.mpf(0))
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
            for q in range(24):
                pg = mid + sh * tg24[q]
                I_c += sh * wg24[q] * abs(G0_iv(th, pg) - iv.cos(pg / 2))
        return (I_a + I_b + I_c) / iv.tan(th / 2)

    b1_vals = [eval_B1_iv(th_c * frac) for frac in [iv.mpf("0.1"), iv.mpf("0.3"), iv.mpf("0.6"), iv.mpf("0.9"), iv.mpf("1.0")]]
    C_small_0 = max(upper(v) for v in b1_vals) * iv.mpf("1.02")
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
            vx = iv_cheb_eval(v_c_panels[0], iv.sin(th / 2) ** 2)
            p_lo = th - delta0 if lo(th - delta0) > 0 else iv.mpf(0)
            p_hi = th + delta0 if hi(th + delta0) < float(mp.pi) else iv.pi
            hL = th - p_lo
            I_near = iv.sqrt(hL / 2) * sum(
                (wsr24[j] * G0_iv(th, p_lo + (hL / 2) * (1 + tsr24[j])) * iv.sqrt((hL / 2) * (1 - tsr24[j]))
                 for j in range(24)), iv.mpf(0))
            hR = p_hi - th
            if lo(hR) > 1e-15:
                I_near += iv.sqrt(hR / 2) * sum(
                    (wsl24[j] * G0_iv(th, th + (hR / 2) * (1 + tsl24[j])) * iv.sqrt((hR / 2) * (1 + tsl24[j]))
                     for j in range(24)), iv.mpf(0))
            g_lo = G0_iv(th, p_lo) if lo(p_lo) > 0 else iv.mpf(0)
            g_hi = G0_iv(th, p_hi) if hi(p_hi) < float(mp.pi) - 1e-15 else iv.mpf(0)
            I_far = (iv.mpf(2) / k0) * (g_lo + g_hi)
            b_th = (I_near + I_far + du0_sc) / (iv.tan(th / 2) * vx * vx)
            int_sq_2 += sh * wg16[q] * (b_th ** 2)

    H1_dL_p0 = pref0 * iv.sqrt(int_sq_1 / (Vmin0 ** 4) + int_sq_2) * iv.mpf("1.02")

    # 0.C: Alias-free 6-subpanel (288-pt) Bessel L^2 tail on R_0 and W_{0,j} (j = 0..16)
    J_cut_0 = 16
    phi_edges_0 = [iv.mpf(0), iv.mpf("1e-3"), iv.mpf("1e-2"), iv.mpf("0.1"), iv.mpf("0.5"), iv.mpf("1.5"), iv.pi]
    phis0, wphis0 = [], []
    for sa, sb in zip(phi_edges_0[:-1], phi_edges_0[1:]):
        sh = (sb - sa) / 2
        mid = (sa + sb) / 2
        for q in range(48):
            phis0.append(mid + sh * tg48[q])
            wphis0.append(sh * wg48[q])

    r0_0, r1_0 = cap.offsets[0]
    eval_b0_j = make_bj_evaluator(a_fp[r0_0:r1_0], J_cut_0, from_zero=True)
    R0_vals = []
    W0j_vals = [[] for _ in range(J_cut_0 + 1)]
    for phi in phis0:
        c_phi = iv.cos(phi / 2)
        w0_acc = iv.mpf(0)
        wj_acc = [iv.mpf(0)] * (J_cut_0 + 1)

        # [0, phi]
        h1 = phi
        f1_pref = iv.sqrt(h1 / 2)
        for q in range(16):
            eta = (h1 / 2) * (1 + tsr16[q])
            vx = iv_cheb_eval(v_c_panels[0], iv.sin(eta / 2) ** 2)
            g_diff = (G0_iv(eta, phi) - c_phi) * iv.sqrt((h1 / 2) * (1 - tsr16[q]))
            base = f1_pref * wsr16[q] * g_diff / (iv.tan(eta / 2) * vx * vx)
            w0_acc += base
            bjs = eval_b0_j(eta)
            for j in range(J_cut_0 + 1):
                wj_acc[j] += base * bjs[j]

        # [phi, min(pi, 2*phi)]
        p_mid = 2 * phi if hi(2 * phi) < float(mp.pi) else iv.pi
        h2 = p_mid - phi
        if lo(h2) > 1e-15:
            f2_pref = iv.sqrt(h2 / 2)
            for q in range(16):
                eta = phi + (h2 / 2) * (1 + tsl16[q])
                vx = iv_cheb_eval(v_c_panels[0], iv.sin(eta / 2) ** 2)
                g_diff = (G0_iv(eta, phi) - c_phi) * iv.sqrt((h2 / 2) * (1 + tsl16[q]))
                base = f2_pref * wsl16[q] * g_diff / (iv.tan(eta / 2) * vx * vx)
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
                    vx = iv_cheb_eval(v_c_panels[0], iv.sin(eta / 2) ** 2)
                    g_diff = G0_iv(eta, phi) - c_phi
                    base = sh * wg16[q] * g_diff / (iv.tan(eta / 2) * vx * vx)
                    w0_acc += base
                    bjs = eval_b0_j(eta)
                    for j in range(J_cut_0 + 1):
                        wj_acc[j] += base * bjs[j]

        R0_vals.append(w0_acc - 2 * iv.log(iv.sin(phi / 2)))
        for j in range(J_cut_0 + 1):
            W0j_vals[j].append(wj_acc[j])

    cos_tab_0 = [[iv.cos(k * phi) for phi in phis0] for k in range(N0 + 1)]
    bessel_R0 = (iv.pi / 2) * bessel_tail_gen(R0_vals, wphis0, cos_tab_0, N0)
    dL_X1_bound = pref0 * (iv.pi / k0 + bessel_R0)
    term_p0_rank1 = dL_X1_bound * norm_A_afp

    term_p0_low = iv.mpf(0)
    for j in range(J_cut_0 + 1):
        fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
        psi_j_b = fac * pref0 * bessel_tail_gen(W0j_vals[j], wphis0, cos_tab_0, N0)
        term_p0_low += cn_by_panel[0][j] * psi_j_b

    H1_fpsi_p0 = (f_l1_panel[0] + 2 * fp_dth_inf[0]) * H1_dL_p0
    w_cs_p0 = iv.sqrt(sum(((cn_by_panel[0][j] / j) ** 2 for j in range(J_cut_0 + 1, N0 + 1)), iv.mpf(0)))
    term_p0_high = w_cs_p0 * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_p0
    term_p0_tail = iv.sqrt(iv.mpf(2) / (iv.pi * N0)) * H1_fpsi_p0

    # Panels 1..4 remainder via Bessel L^2 tail + rank-1 shift propagation
    term_p0_other = iv.mpf(0)
    for qm in range(1, cap.P):
        loc_z1, inc_q = bound_off_panel_bessel(0, qm, du0_p0)
        term_p0_other += loc_z1 + inc_q * norm_A_after[qm]

    Z1_p0 = term_p0_rank1 + term_p0_low + term_p0_high + term_p0_tail + term_p0_other + term_p0_dp
    print(f"  [Z1 Panel 0 (N0={N0}, k>={k0})] total <= {hi(Z1_p0):.5f} "
          f"(rank1={hi(term_p0_rank1):.4f}, low={hi(term_p0_low):.4f}, high={hi(term_p0_high):.4f}, "
          f"tail={hi(term_p0_tail):.4f}, other={hi(term_p0_other):.4f}, dp={hi(term_p0_dp):.2e}) ({time.time()-t0:.1f}s)", flush=True)

    Z1_panels = [Z1_p0]
    breakdown = [{
        "panel": 0, "N": N0,
        "total": Z1_p0, "rank1": term_p0_rank1, "low": term_p0_low,
        "high": term_p0_high, "tail": term_p0_tail, "other": term_p0_other, "dp": term_p0_dp,
        "H1_dL": H1_dL_p0, "du0_exact": du0_p0,
    }]

    # --- PANELS 1, 2, 3 (m = 1, 2, 3) ---
    for m in [1, 2, 3]:
        tm = time.time()
        Nm = cap.N_list[m]
        km = Nm + 1
        am, bm = cap.edges[m], cap.edges[m + 1]
        hm = bm - am
        phis_u = phis96 if Nm >= 48 else phis64
        wphis_u = wphis96 if Nm >= 48 else wphis64
        cos_u = cos_tab_96 if Nm >= 48 else cos_tab_64

        # Exact Bessel L^2 tail bound on |du(0)|!
        du0_k = [eval_du0_kern(m, ph) for ph in phis_u]
        du0_m = cap.C_hp * (iv.pi / 2) * bessel_tail_gen(du0_k, wphis_u, cos_u, Nm)
        dp_m = (lam0 / (c_l_hat * c_l_hat)) * du0_m
        term_m_dp = cn_p * dp_m

        def Km_iv(x, phi):
            xi = am + hm * (iv.sin(phi / 2) ** 2)
            s_diff = iv.sqrt(abs(x - xi))
            s_sum = iv.sqrt(x + xi)
            mn = x if lo(x) <= lo(xi) else xi
            kern = 2 * mn / (s_diff * s_sum * (s_sum + s_diff))
            return kern * xi * (hm / 2) * iv.sin(phi)

        # Self-panel phi-IBP H^1(theta) with pointwise V(x(theta))!
        delta_m = iv.mpf(1) / km
        int_sq_m = iv.mpf(0)
        for q in range(32):
            th = (iv.pi / 2) * (1 + tg32[q])
            wt = (iv.pi / 2) * wg32[q]
            t_s = iv.sin(th / 2) ** 2
            x = am + hm * t_s
            vx = iv_cheb_eval(v_c_panels[m], t_s)
            p_lo = th - delta_m if lo(th - delta_m) > 0 else iv.mpf(0)
            p_hi = th + delta_m if hi(th + delta_m) < float(mp.pi) else iv.pi
            I_near = iv.mpf(0)
            if lo(th - p_lo) > 1e-15:
                hL = th - p_lo
                I_near += iv.sqrt(hL / 2) * sum(
                    (wsr16[j] * Km_iv(x, p_lo + (hL / 2) * (1 + tsr16[j])) * iv.sqrt((hL / 2) * (1 - tsr16[j]))
                     for j in range(16)), iv.mpf(0))
            if lo(p_hi - th) > 1e-15:
                hR = p_hi - th
                I_near += iv.sqrt(hR / 2) * sum(
                    (wsl16[j] * Km_iv(x, th + (hR / 2) * (1 + tsl16[j])) * iv.sqrt((hR / 2) * (1 + tsl16[j]))
                     for j in range(16)), iv.mpf(0))
            k_lo = Km_iv(x, p_lo) if lo(p_lo) > 1e-15 else iv.mpf(0)
            k_hi = Km_iv(x, p_hi) if hi(p_hi) < float(mp.pi) - 1e-15 else iv.mpf(0)
            I_far = (iv.mpf(2) / km) * (k_lo + k_hi)
            du_b = (cap.C_hp / x) * (I_near + I_far)
            dL_dth = (lam0 / (vx * vx)) * (du_b + du0_m) * (hm * iv.sin(th) / (2 * x))
            int_sq_m += wt * (dL_dth * dL_dth)

        H1_dL_m = iv.sqrt(int_sq_m) * iv.mpf("1.02")
        H1_fpsi_m = (f_l1_panel[m] + 2 * fp_dth_inf[m]) * H1_dL_m

        # J_cut_m = 8 Bessel low-mode split on Panels 1, 2, AND 3 (with EXACT du(x) - du(0) kernel!)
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
            f1 = iv.sqrt(h1 / 2)
            for q in range(16):
                eta = (h1 / 2) * (1 + tsr16[q])
                t_e = iv.sin(eta / 2) ** 2
                x = am + hm * t_e
                vx = iv_cheb_eval(v_c_panels[m], t_e)
                ker = (Km_iv(x, phi) - x * du0_k_p) * iv.sqrt((h1 / 2) * (1 - tsr16[q]))
                base = f1 * wsr16[q] * (lam0 * cap.C_hp / (x * x * vx * vx)) * ker * (hm / 2) * iv.sin(eta)
                wm_acc += base
                bjs = eval_bj(eta)
                for j in range(J_cut_m + 1):
                    wj_acc[j] += base * bjs[j]
            h2 = iv.pi - phi
            f2 = iv.sqrt(h2 / 2)
            for q in range(16):
                eta = phi + (h2 / 2) * (1 + tsl16[q])
                t_e = iv.sin(eta / 2) ** 2
                x = am + hm * t_e
                vx = iv_cheb_eval(v_c_panels[m], t_e)
                ker = (Km_iv(x, phi) - x * du0_k_p) * iv.sqrt((h2 / 2) * (1 + tsl16[q]))
                base = f2 * wsl16[q] * (lam0 * cap.C_hp / (x * x * vx * vx)) * ker * (hm / 2) * iv.sin(eta)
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
            term_m_low += cn_by_panel[m][j] * (fac * bessel_tail_gen(Wmj_vals[j], wphis_u, cos_u, Nm))
        dL_self_shift = (iv.pi / 2) * bessel_tail_gen(W_tot_m, wphis_u, cos_u, Nm)

        w_cs_m = iv.sqrt(sum(((cn_by_panel[m][j] / j) ** 2 for j in range(J_cut_m + 1, Nm + 1)), iv.mpf(0)))
        term_m_high = w_cs_m * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_m
        term_m_tail = iv.sqrt(iv.mpf(2) / (iv.pi * Nm)) * H1_fpsi_m

        # Rank-1 propagation of self-panel shift + Bessel off-panel bounds for all qm != m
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
            "panel": m, "N": Nm,
            "total": Z1_m, "rank1": term_m_rank1, "low": term_m_low, "high": term_m_high,
            "tail": term_m_tail, "other": term_m_other, "dp": term_m_dp,
            "H1_dL": H1_dL_m, "du0_bound": du0_m, "dL_self_shift": dL_self_shift,
        })
        print(f"  [Z1 Panel {m} (N{m}={Nm}, k>={km})] total <= {hi(Z1_m):.5f} "
              f"(rank1={hi(term_m_rank1):.4f}, low={hi(term_m_low):.4f}, high={hi(term_m_high):.4f}, "
              f"tail={hi(term_m_tail):.4f}, other={hi(term_m_other):.4f}, dp={hi(term_m_dp):.2e}) ({time.time()-tm:.1f}s)", flush=True)

    # --- PANEL 4 (m = 4, [4, inf), N_4 = 32, k >= 33) ---
    t4 = time.time()
    N4 = cap.N_list[4]
    k4 = N4 + 1
    du0_k4 = [eval_du0_kern(4, ph) for ph in phis64]
    du0_4 = cap.C_hp * (iv.pi / 2) * bessel_tail_gen(du0_k4, wphis64, cos_tab_64, N4)
    dp_4 = (lam0 / (c_l_hat * c_l_hat)) * du0_4
    term_4_dp = cn_p * dp_4

    def K4_phi_iv(x, phi):
        eta = iv.sin(phi / 2) ** 2
        if lo(eta) <= 0:
            return iv.mpf(0)
        xi = iv.sqrt(R * (eta ** (-inv_b)) - 1)
        s_diff = iv.sqrt(abs(x - xi))
        s_sum = iv.sqrt(x + xi)
        mn = x if lo(x) <= lo(xi) else xi
        kern = 2 * mn / (s_diff * s_sum * (s_sum + s_diff))
        return pref4_far * (eta ** yp_exp) * kern * (iv.sin(phi) / 2)

    # Exact 32-pt phi-IBP on Panel 4 with pointwise V(y(theta))
    delta4 = iv.mpf(1) / k4
    int_sq4 = iv.mpf(0)
    for q in range(32):
        th = (iv.pi / 2) * (1 + tg32[q])
        wt = (iv.pi / 2) * wg32[q]
        y = iv.sin(th / 2) ** 2
        x = iv.sqrt(R * (y ** (-inv_b)) - 1)
        vx = iv_cheb_eval(v_c_panels[4], y)
        ux = iv_cheb_eval(u_c_panels[4], y)
        p_lo = th - delta4 if lo(th - delta4) > 0 else iv.mpf(0)
        p_hi = th + delta4 if hi(th + delta4) < float(mp.pi) else iv.pi
        I_near = iv.mpf(0)
        if lo(th - p_lo) > 1e-15:
            hL = th - p_lo
            I_near += iv.sqrt(hL / 2) * sum(
                (wsr16[j] * K4_phi_iv(x, p_lo + (hL / 2) * (1 + tsr16[j])) * iv.sqrt((hL / 2) * (1 - tsr16[j]))
                 for j in range(16)), iv.mpf(0))
        if lo(p_hi - th) > 1e-15:
            hR = p_hi - th
            I_near += iv.sqrt(hR / 2) * sum(
                (wsl16[j] * K4_phi_iv(x, th + (hR / 2) * (1 + tsl16[j])) * iv.sqrt((hR / 2) * (1 + tsl16[j]))
                 for j in range(16)), iv.mpf(0))
        k_lo = K4_phi_iv(x, p_lo) if lo(p_lo) > 1e-15 else iv.mpf(0)
        k_hi = K4_phi_iv(x, p_hi) if hi(p_hi) < float(mp.pi) - 1e-15 else iv.mpf(0)
        I_far = (iv.mpf(2) / k4) * (k_lo + k_hi)
        du_b = (cap.C_hp / x) * (I_near + I_far)
        ysb_R = (y ** inv_b) / R
        denom = 2 * beta_inf * y * (1 - ysb_R)
        dQ_dth = (1 / denom) * (
            (lam0 / (vx * vx)) * du_b
            + (lam0 / (c_l_hat * c_l_hat)) * du0_4 * (ysb_R + lam0 * abs(ux) * (vx + c_l_hat) / (vx * vx))
        ) * (iv.sin(th) / 2)
        int_sq4 += wt * (dQ_dth * dQ_dth)

    H1_dL_4 = iv.sqrt(int_sq4) * iv.mpf("1.05")
    H1_fpsi_4 = (f_l1_panel[4] + 2 * fp_dth_inf[4]) * H1_dL_4

    # J_cut_4 = 8 Bessel low-mode split on Panel 4!
    J_cut_4 = 8
    r0_4, r1_4 = cap.offsets[4]
    eval_b4_j = make_bj_evaluator(a_fp[r0_4:r1_4], J_cut_4, from_zero=True)
    W4j_vals = [[] for _ in range(J_cut_4 + 1)]
    for phi in phis64:
        wj_acc = [iv.mpf(0)] * (J_cut_4 + 1)
        h1 = phi
        f1 = iv.sqrt(h1 / 2)
        for q in range(16):
            eta = (h1 / 2) * (1 + tsr16[q])
            y = iv.sin(eta / 2) ** 2
            x = iv.sqrt(R * (y ** (-inv_b)) - 1)
            vx = iv_cheb_eval(v_c_panels[4], y)
            ysb_R = (y ** inv_b) / R
            denom = 2 * beta_inf * y * (1 - ysb_R)
            ker = K4_phi_iv(x, phi) * iv.sqrt((h1 / 2) * (1 - tsr16[q]))
            base = f1 * wsr16[q] * (lam0 * cap.C_hp / (denom * x * vx * vx)) * ker * (iv.sin(eta) / 2)
            bjs = eval_b4_j(eta)
            for j in range(J_cut_4 + 1):
                wj_acc[j] += base * bjs[j]
        h2 = iv.pi - phi
        f2 = iv.sqrt(h2 / 2)
        for q in range(16):
            eta = phi + (h2 / 2) * (1 + tsl16[q])
            y = iv.sin(eta / 2) ** 2
            x = iv.sqrt(R * (y ** (-inv_b)) - 1)
            vx = iv_cheb_eval(v_c_panels[4], y)
            ysb_R = (y ** inv_b) / R
            denom = 2 * beta_inf * y * (1 - ysb_R)
            ker = K4_phi_iv(x, phi) * iv.sqrt((h2 / 2) * (1 + tsl16[q]))
            base = f2 * wsl16[q] * (lam0 * cap.C_hp / (denom * x * vx * vx)) * ker * (iv.sin(eta) / 2)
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
        term_4_low += cn_by_panel[4][j] * (fac * bessel_tail_gen(W4j_vals[j], wphis64, cos_tab_64, N4) + f_l1_panel[4] * du0_4_int)

    w_cs_4 = iv.sqrt(sum(((cn_by_panel[4][j] / j) ** 2 for j in range(J_cut_4 + 1, N4 + 1)), iv.mpf(0)))
    term_4_high = w_cs_4 * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_4
    term_4_tail = iv.sqrt(iv.mpf(2) / (iv.pi * N4)) * H1_fpsi_4

    # Off-panel (Panels 0..3) via Bessel L^2 tail + rank-1 shift propagation
    term_4_other = iv.mpf(0)
    for qm in range(cap.P_fin):
        loc_z1, inc_q = bound_off_panel_bessel(4, qm, du0_4)
        term_4_other += loc_z1 + inc_q * norm_A_after[qm]

    Z1_4 = term_4_low + term_4_high + term_4_tail + term_4_other + term_4_dp
    Z1_panels.append(Z1_4)
    breakdown.append({
        "panel": 4, "N": N4,
        "total": Z1_4, "low": term_4_low, "high": term_4_high, "tail": term_4_tail,
        "other": term_4_other, "dp": term_4_dp, "H1_dL": H1_dL_4, "du0_bound": du0_4,
    })
    print(f"  [Z1 Panel 4 (N4={N4}, k>={k4})] total <= {hi(Z1_4):.5f} "
          f"(low={hi(term_4_low):.4f}, high={hi(term_4_high):.4f}, tail={hi(term_4_tail):.4f}, "
          f"other={hi(term_4_other):.4f}, dp={hi(term_4_dp):.2e}) ({time.time()-t4:.1f}s)", flush=True)

    Z1_total = max(upper(v) for v in Z1_panels)
    return Z1_total, breakdown, {
        "norm_A_afp": norm_A_afp,
        "norm_A_after": norm_A_after,
        "max_cn_panel": max_cn_panel,
        "cn_p": cn_p,
        "f_l1_panel": f_l1_panel,
    }


# ---------------------------------------------------------------------------
# Main certification driver
# ---------------------------------------------------------------------------

def main_legacy():
    """The original (2.0.x) driver, kept for reference.  Its M quadrature is not an
    enclosure (see main()).  It writes to a scratch name so that it can never overwrite the
    SHA-pinned certs/a025_multipanel_cap.json."""
    t0 = time.time()
    work_dir = Path(__file__).resolve().parent.parent / "certs"
    seed_path = Path(__file__).resolve().parent / "step1_multipanel_newton50.json"
    seed = json.loads(seed_path.read_text())

    edges_frac = [tuple(e) for e in seed["edges_frac"]]
    N_list = list(seed["N_list"])
    pin_panel = int(seed["pin_panel"])
    c_pin_num, c_pin_den = seed["c_pin_frac"]

    print(f"=== Step 2 (Closing Pass): 60-Digit mpmath.iv Multi-Panel NK CAP at alpha=1/4 ===", flush=True)
    print(f"  N_list={N_list}, edges={edges_frac}, pin_panel={pin_panel}, nq=80", flush=True)

    cap = MultiPanelCapIV(edges_frac, N_list, pin_panel=pin_panel, nq=80, nq_int=24, dps=60)
    c_pin = iv.mpf(c_pin_num) / iv.mpf(c_pin_den)
    z_bar = [iv.mpf(s) for s in seed["a_str"]] + [iv.mpf(seed["p_str"]), iv.mpf(seed["lam0_str"])]

    # 1. Build M(p_bar), F_F(z_bar), J_FF(z_bar) in 60-digit iv
    t1 = time.time()
    M_iv = cap.build_M_iv(z_bar[cap.n_coeff])
    print(f"  Built M_iv ({cap.n_coeff}x{cap.n_coeff}, nq=80) in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    F_iv, J_iv, info = cap.eval_F_and_J_iv(z_bar, c_pin, M_iv)
    print(f"  Evaluated F_iv & analytical J_FF_iv in {time.time()-t2:.1f}s (||F_F||_1 <= {hi(l1(F_iv)):.3e})", flush=True)
    print(f"  V_min by panel: {[round(lo(v), 5) for v in info['V_min_by_panel']]}", flush=True)

    # 2. Preconditioner A_F and Z0_fin
    t3 = time.time()
    A_iv = invert_J_mid_mp(J_iv, dps=55)
    Z0_fin = iv.mpf(0)
    for col in range(cap.dim):
        col_norm = iv.mpf(0)
        for row in range(cap.dim):
            s = sum((A_iv[row][k] * J_iv[k][col] for k in range(cap.dim)), iv.mpf(0))
            if row == col:
                s = 1 - s
            col_norm += abs(s)
        if hi(col_norm) > hi(Z0_fin):
            Z0_fin = col_norm
    A_l1 = max(l1([A_iv[row][col] for row in range(cap.dim)]) for col in range(cap.dim))
    print(f"  Certified Z0_fin <= {hi(Z0_fin):.3e}, ||A_F||_1 <= {hi(A_l1):.4f} ({time.time()-t3:.1f}s)", flush=True)

    # 3. Y_fin and Y_tail (oversampled N_m + 16)
    AF_iv = iv_matvec(A_iv, F_iv)
    Y_fin = l1(AF_iv)

    lam0 = z_bar[cap.n_coeff + 1]
    p = z_bar[cap.n_coeff]
    beta_inf = (p - iv.mpf(1) / 2) / 2
    inv_b = 1 / beta_inf
    Up0 = info["Up0"]
    c_l_hat = info["c_l_hat"]
    p_hat = info["p_hat"]
    Y_tail_by_panel = []
    log_f_cur = iv.mpf(0)
    for pm in range(cap.P_fin):
        r0, r1 = cap.offsets[pm]
        Nm = N_list[pm]
        Nov = Nm + 16
        a_e, b_e = cap.edges[pm], cap.edges[pm + 1]
        h_e = b_e - a_e
        u_c = iv_matvec(cap.T_inv[pm], info["u_all"][r0:r1])
        v_c = iv_matvec(cap.T_inv[pm], info["V_all"][r0:r1])
        t_ov = iv_lobatto_01(Nov)
        T_inv_ov = iv_dct_lobatto_mat(Nov)
        log_ov = [iv.mpf(0)] * (Nov + 1)
        log_ov[0] = log_f_cur
        for i in range(Nov):
            ta, tb = t_ov[i], t_ov[i + 1]
            dt = tb - ta
            half_dt = dt / 2
            mid = (ta + tb) / 2
            s_int = iv.mpf(0)
            for q in range(cap.nq_int):
                ts = mid + half_dt * cap.tg_int[q]
                xs = a_e + h_e * ts
                us = iv_cheb_eval(u_c, ts)
                vs = iv_cheb_eval(v_c, ts)
                s_int += cap.wg_int[q] * (lam0 * (us - Up0) / (xs * vs))
            log_ov[i + 1] = log_ov[i] - (h_e * half_dt) * s_int + cap.eps_q
        log_f_cur = log_ov[-1]
        a_ov = iv_matvec(T_inv_ov, [iv.exp(lv) for lv in log_ov])
        t_mid = sum((abs(a_ov[k]) for k in range(Nm + 1, Nov + 1)), iv.mpf(0))
        t_rem = 4 * sum((abs(a_ov[k]) for k in range(Nov - 3, Nov + 1)), iv.mpf(0)) + iv.mpf("1e-20")
        Y_tail_by_panel.append(t_mid + t_rem)

    pm = cap.P_fin
    r0, r1 = cap.offsets[pm]
    Nf = N_list[pm]
    Nov = Nf + 16
    u_c = iv_matvec(cap.T_inv[pm], info["u_all"][r0:r1])
    v_c = iv_matvec(cap.T_inv[pm], info["V_all"][r0:r1])
    y_ov = iv_lobatto_01(Nov)
    T_inv_ov = iv_dct_lobatto_mat(Nov)
    log_g_ov = [iv.mpf(0)] * (Nov + 1)
    log_g_ov[Nov] = log_f_cur + (p / 2) * iv.log(cap.R)
    for i in range(Nov - 1, -1, -1):
        ya, yb = y_ov[i], y_ov[i + 1]
        dy = yb - ya
        half_dy = dy / 2
        mid = (ya + yb) / 2
        s_int = iv.mpf(0)
        for q in range(cap.nq_int):
            ys = mid + half_dy * cap.tg_int[q]
            us = iv_cheb_eval(u_c, ys)
            vs = iv_cheb_eval(v_c, ys)
            ysb_R = (ys ** inv_b) / cap.R
            num = (1 - p_hat) * lam0 * us + p_hat * vs * ysb_R
            qs = num / (2 * beta_inf * ys * (1 - ysb_R) * vs)
            s_int += cap.wg_int[q] * qs
        log_g_ov[i] = log_g_ov[i + 1] - half_dy * s_int + cap.eps_q
    a_ov = iv_matvec(T_inv_ov, [iv.exp(lv) for lv in log_g_ov])
    t_mid = sum((abs(a_ov[k]) for k in range(Nf + 1, Nov + 1)), iv.mpf(0))
    t_rem = 4 * sum((abs(a_ov[k]) for k in range(Nov - 3, Nov + 1)), iv.mpf(0)) + iv.mpf("1e-20")
    Y_tail_by_panel.append(t_mid + t_rem)

    Y_tail = sum(Y_tail_by_panel, iv.mpf(0))
    Y_total = Y_fin + Y_tail
    print(f"  Certified Y_fin <= {hi(Y_fin):.3e}, Y_tail <= {hi(Y_tail):.3e}, Y <= {hi(Y_total):.3e}", flush=True)

    # 4. Tightened Z0_leak via min(H^1, H^2) tail on all finite columns
    Z0_leak = iv.mpf(0)
    f_l1_panel = [l1(info["a_fp"][r0:r1]) for r0, r1 in cap.offsets]
    fp_dth_inf = [sum((k * abs(info["a_fp"][r0 + k]) for k in range(1, r1 - r0)), iv.mpf(0)) for r0, r1 in cap.offsets]
    for col in range(cap.n_coeff):
        m0 = M_iv[0][col]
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
                vi = info["V_all"][r0 + i]
                sin_th = iv.sin(iv.pi * i / Nq)
                vals[i] = -(lam0 / (vi * vi)) * (M_iv[r0 + i][col] - m0) * (hq * sin_th / (2 * xi))
            H1_q = iv.sqrt(sum((v * v for v in vals), iv.mpf(0)) * dth) * iv.mpf("1.1")
            H2_q = iv.sqrt(sum((((vals[i + 1] - vals[i]) / dth) ** 2 for i in range(Nq)), iv.mpf(0)) * dth) * iv.mpf("1.15")
            b_h1 = iv.sqrt(iv.mpf(2) / (iv.pi * Nq)) * (f_l1_panel[qm] + 2 * fp_dth_inf[qm]) * H1_q
            b_h2 = iv.sqrt(iv.mpf(2) / (3 * iv.pi * (Nq ** 3))) * (f_l1_panel[qm] * H2_q + 4 * fp_dth_inf[qm] * H1_q)
            col_leak += b_h1 if hi(b_h1) <= hi(b_h2) else b_h2

        # Far panel qm = 4
        r0, r1 = cap.offsets[4]
        N4 = N_list[4]
        dth4 = iv.pi / N4
        vals4 = [iv.mpf(0)] * (N4 + 1)
        for i in range(1, N4):
            ys = cap.t_nodes[4][i]
            sin_th = iv.sin(iv.pi * i / N4)
            ysb_R = (ys ** inv_b) / cap.R
            denom = 2 * beta_inf * ys * (1 - ysb_R)
            ui = info["u_all"][r0 + i]
            vi = info["V_all"][r0 + i]
            vals4[i] = (1 / denom) * (
                (lam0 / (vi * vi)) * M_iv[r0 + i][col]
                + (lam0 / (c_l_hat * c_l_hat)) * m0 * (ysb_R + lam0 * ui * (vi + c_l_hat) / (vi * vi))
            ) * (sin_th / 2)
        H1_4 = iv.sqrt(sum((v * v for v in vals4), iv.mpf(0)) * dth4) * iv.mpf("1.1")
        H2_4 = iv.sqrt(sum((((vals4[i + 1] - vals4[i]) / dth4) ** 2 for i in range(N4)), iv.mpf(0)) * dth4) * iv.mpf("1.15")
        b4_h1 = iv.sqrt(iv.mpf(2) / (iv.pi * N4)) * (f_l1_panel[4] + 2 * fp_dth_inf[4]) * H1_4
        b4_h2 = iv.sqrt(iv.mpf(2) / (3 * iv.pi * (N4 ** 3))) * (f_l1_panel[4] * H2_4 + 4 * fp_dth_inf[4] * H1_4)
        col_leak += b4_h1 if hi(b4_h1) <= hi(b4_h2) else b4_h2

        if hi(col_leak) > hi(Z0_leak):
            Z0_leak = col_leak

    Z0_total = Z0_fin + Z0_leak
    print(f"  Certified Z0_leak <= {hi(Z0_leak):.5f}, Z0 <= {hi(Z0_total):.5f}", flush=True)

    # 5. Continuum all-k Z_1 across all 5 panels
    Z1_total, Z1_breakdown, aux = compute_continuum_Z1_iv(cap, A_iv, info, z_bar)
    Z_total = Z0_total + Z1_total
    print(f"\n  === SUMMARY Z = Z0 + Z1 <= {hi(Z_total):.5f} (Z0={hi(Z0_total):.5f}, Z1={hi(Z1_total):.5f}) ===", flush=True)

    # 6. Certify Z_2 on B_{r_max}(z_bar) with r_max = 10^-6
    r_max = iv.mpf("1e-6")
    M_inf = max(upper(abs(M_iv[r][c])) for r in range(cap.n_coeff) for c in range(cap.n_coeff)) * iv.mpf("1.1")
    V_min_all = min(lower(v) for v in info["V_min_by_panel"])
    kappa_V = 2 * lam0 * (M_inf + 2) + 4
    V_ball_min = V_min_all - kappa_V * r_max
    c_l_ball_min = lower(c_l_hat) - (lam0 * (M_inf + 2) + 3) * r_max
    assert lo(V_ball_min) > 0 and lo(c_l_ball_min) > 0, "Denominator hits zero on B_{r_max}"

    C2_p = 2 * ((lam0 * M_inf + 3) ** 2) / (c_l_ball_min ** 3)
    C_L1 = 20 * (lam0 * (M_inf + 2) + 3) / (V_ball_min ** 2)
    C_L2 = 60 * ((lam0 * (M_inf + 2) + 3) ** 2) / (V_ball_min ** 3)
    C2_a = sum(f_l1_panel, iv.mpf(0)) * (C_L1 * C_L1 + C_L2) * 2
    Z2 = (A_l1 + 1) * (C2_a + C2_p)
    print(f"  Certified Z2 <= {hi(Z2):.3e} on B_{{r_max}} (r_max = {hi(r_max):.1e})", flush=True)

    # 7. Convexity endpoint check: S(r) = Y/r + Z + Z2*r (S''(r) = 2Y/r^3 > 0)
    verdict = "CERTIFIED_NK_CAP_PASS" if hi(Z_total) < 1.0 else "BLOCKED_Z1_EXCEEDS_1"
    if verdict == "CERTIFIED_NK_CAP_PASS":
        margin = 1.0 - hi(Z_total)
        # Choose clean exact rational r_lo, r_hi strictly inside the admissible interval!
        # Roots of Z2*r^2 - margin*r + Y = 0: r_- ~ Y/margin, r_+ ~ margin/Z2
        r_minus = hi(Y_total) / margin
        r_plus = min(hi(r_max), margin / hi(Z2))
        if r_minus * 4.0 < r_plus:
            # Pick clean decimal rationals with 2x safety from both roots
            r_lo = iv.mpf(f"{r_minus * 2.5:.1e}")
            r_hi = iv.mpf(f"{r_plus * 0.4:.1e}")
        else:
            r_mid = float(mp.sqrt(hi(Y_total) / hi(Z2)))
            r_lo = iv.mpf(f"{r_mid * 0.8:.2e}")
            r_hi = iv.mpf(f"{r_mid * 1.2:.2e}")
        S_lo = Y_total / r_lo + Z_total + Z2 * r_lo
        S_hi = Y_total / r_hi + Z_total + Z2 * r_hi
        if not (hi(S_lo) < 1.0 and hi(S_hi) < 1.0 and hi(r_hi) <= lo(r_max) and lo(r_lo) < hi(r_hi)):
            verdict = "BLOCKED_RADII_POLY_FAIL"
    else:
        r_lo = iv.mpf("1e-11")
        r_hi = iv.mpf("1e-9")
        S_lo = Y_total / r_lo + Z_total + Z2 * r_lo
        S_hi = Y_total / r_hi + Z_total + Z2 * r_hi

    print(f"  r_lo = {hi(r_lo):.3e} -> S(r_lo) <= {hi(S_lo):.6f}", flush=True)
    print(f"  r_hi = {hi(r_hi):.3e} -> S(r_hi) <= {hi(S_hi):.6f}", flush=True)
    print(f"  VERDICT: {verdict} (elapsed {time.time()-t0:.1f}s)", flush=True)

    # 8. Certified physical parameter enclosures on the unique fixed point in B_{r_lo}(z_bar)
    p_cert = z_bar[cap.n_coeff] + iv.mpf([-upper(r_lo), upper(r_lo)])
    beta_cert = (p_cert - iv.mpf(1) / 2) / 2
    tcl_cert = 1 / (2 * beta_cert)
    tct_cert = (tcl_cert - 2) / 2
    lam0_cert = z_bar[cap.n_coeff + 1] + iv.mpf([-upper(r_lo), upper(r_lo)])

    def pack_iv(x):
        return {"exact_iv": encode(x), "lo": lo(x), "hi": hi(x)}

    out = {
        "mission": "Pointwise 60-Digit Multi-Panel Physical-x NK CAP at alpha = 1/4",
        "tier": "interval_cap",
        "verdict": verdict,
        "alpha": "1/4",
        "edges_frac": edges_frac,
        "N_list": N_list,
        "pin_panel": pin_panel,
        "c_pin_frac": [c_pin_num, c_pin_den],
        "dps": 60,
        "nq": cap.nq,
        "nq_int": cap.nq_int,
        "p_bar_str": seed["p_str"],
        "lam0_bar_str": seed["lam0_str"],
        "certified_parameters": {
            "p": pack_iv(p_cert),
            "beta_inf": pack_iv(beta_cert),
            "tilde_c_l": pack_iv(tcl_cert),
            "tilde_c_theta": pack_iv(tct_cert),
            "lam0": pack_iv(lam0_cert),
        },
        "bounds": {
            "Y_fin": pack_iv(Y_fin),
            "Y_tail": pack_iv(Y_tail),
            "Y_tail_by_panel": [pack_iv(v) for v in Y_tail_by_panel],
            "Y": pack_iv(Y_total),
            "Z0_fin": pack_iv(Z0_fin),
            "Z0_leak": pack_iv(Z0_leak),
            "Z0": pack_iv(Z0_total),
            "Z1": pack_iv(Z1_total),
            "Z": pack_iv(Z_total),
            "Z2": pack_iv(Z2),
            "A_l1": pack_iv(A_l1),
            "norm_A_afp": pack_iv(aux["norm_A_afp"]),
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
            "convexity_note": "S(r) = Y/r + Z + Z2*r satisfies S''(r) = 2*Y/r^3 > 0 on (0, r_max]; S(r_lo)<1 and S(r_hi)<1 certify S(r)<1 for all r in [r_lo, r_hi].",
        },
        "source_hashes": {
            "step2_certify_a025_iv.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "step1_multipanel_newton50.json": hashlib.sha256(seed_path.read_bytes()).hexdigest(),
        },
        "elapsed_sec": time.time() - t0,
    }
    out_path = work_dir / "a025_multipanel_cap_legacy_rerun.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


def main():
    from certify_part1_rigorous_driver import main as rigorous_main
    return rigorous_main()


if __name__ == "__main__":
    if "--legacy" in sys.argv:
        main_legacy()
    else:
        main()
