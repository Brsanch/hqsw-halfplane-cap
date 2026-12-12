#!/usr/bin/env python3
"""
Step 1: 50-digit mpmath Newton solver for the 5-panel physical-x + far-field y_far
HQSW half-plane fixed-point map at alpha = 1/4.

Edges: [0, 0.05, 0.25, 1.0, 4.0], pin_panel = 3 ([1.0, 4.0]).
Uses exact finite-to-finite operator caching, cancellation-free kernels,
and float64-preconditioned quasi-Newton iteration in 50-digit mpmath.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.special import roots_jacobi, roots_legendre
from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multipanel_hp_ac import MultiPanelHPAc, seed_from_clean


# ---------------------------------------------------------------------------
# High-precision quadrature & Chebyshev helpers
# ---------------------------------------------------------------------------

def jacobi_P_and_dP(n: int, a, b, x):
    if n == 0:
        return mp.mpf(1), mp.mpf(0)
    p0 = mp.mpf(1)
    p1 = (a - b) / 2 + (a + b + 2) * x / 2
    if n == 1:
        return p1, (a + b + 2) / 2
    for k in range(1, n):
        k1 = k + 1
        ab = a + b
        c1 = 2 * k1 * (k1 + ab) * (2 * k + ab)
        c2 = (2 * k + ab + 1) * (a * a - b * b)
        c3 = (2 * k + ab) * (2 * k + ab + 1) * (2 * k + ab + 2)
        c4 = 2 * (k + a) * (k + b) * (2 * k + ab + 2)
        p2 = ((c2 + c3 * x) * p1 - c4 * p0) / c1
        p0, p1 = p1, p2
    d = 2 * n + a + b
    dp = (n * ((a - b) - d * x) * p1 + 2 * (n + a) * (n + b) * p0) / (d * (1 - x * x))
    return p1, dp


def mp_roots_jacobi(n: int, a, b):
    a = mp.mpf(a)
    b = mp.mpf(b)
    t_f64, _ = roots_jacobi(n, float(a), float(b))
    nodes = []
    weights = []
    pref = (
        mp.power(2, a + b + 1)
        * mp.gamma(n + a + 1)
        * mp.gamma(n + b + 1)
        / (mp.factorial(n) * mp.gamma(n + a + b + 1))
    )
    for t0 in t_f64:
        x = mp.mpf(float(t0))
        for _ in range(6):
            px, dpx = jacobi_P_and_dP(n, a, b, x)
            dx = px / dpx
            x -= dx
            if abs(dx) < mp.eps * 8:
                break
        _, dpx = jacobi_P_and_dP(n, a, b, x)
        w = pref / ((1 - x * x) * dpx * dpx)
        nodes.append(x)
        weights.append(w)
    return nodes, weights


def mp_cheb_T_vec(N: int, u):
    res = [mp.mpf(1)]
    if N == 0:
        return res
    res.append(u)
    two_u = 2 * u
    for _ in range(2, N + 1):
        res.append(two_u * res[-1] - res[-2])
    return res


def mp_lobatto_01(N: int):
    return [(1 - mp.cos(mp.pi * i / N)) / 2 for i in range(N + 1)]


def mp_dct_lobatto_mat(N: int):
    """Exact (N+1)x(N+1) matrix mapping nodal values on lobatto_01(N) to shifted Cheb coeffs."""
    w = [mp.mpf(1)] * (N + 1)
    w[0] = mp.mpf("0.5")
    w[N] = mp.mpf("0.5")
    M = [[mp.mpf(0)] * (N + 1) for _ in range(N + 1)]
    two_over_N = mp.mpf(2) / N
    for j in range(N + 1):
        sgn = mp.mpf(1) if (j % 2 == 0) else mp.mpf(-1)
        fac = two_over_N * w[j] * sgn
        for i in range(N + 1):
            M[j][i] = fac * mp.cos(mp.pi * j * i / N) * w[i]
    return M


def mp_matvec(M, v):
    return [sum(row[j] * v[j] for j in range(len(v))) for row in M]


def mp_cheb_eval(a_vec, t):
    u = 2 * t - 1
    two_u = 2 * u
    b1 = mp.mpf(0)
    b2 = mp.mpf(0)
    for k in range(len(a_vec) - 1, 0, -1):
        b0 = a_vec[k] + two_u * b1 - b2
        b2 = b1
        b1 = b0
    return a_vec[0] + u * b1 - b2


class MultiPanelHP50:
    def __init__(self, edges_frac: list[tuple[int, int]], N_list: list[int], pin_panel: int = 3,
                 nq: int = 64, nq_int: int = 24, dps: int = 55):
        mp.dps = dps
        self.dps = dps
        self.alpha = mp.mpf(1) / 4
        self.two_a = mp.mpf(1) / 2
        self.edges = [mp.mpf(num) / den for num, den in edges_frac]
        self.edges_f64 = [num / den for num, den in edges_frac]
        self.X_max = self.edges[-1]
        self.R = 1 + self.X_max * self.X_max
        self.P_fin = len(self.edges) - 1
        self.P = len(self.edges)
        self.N_list = list(N_list)
        self.pin_panel = pin_panel
        self.nq = nq
        self.nq_int = nq_int

        self.c0a = mp.power(2, 2 * self.alpha - 1) * mp.gamma(1 + self.alpha) / (mp.pi * mp.gamma(1 - self.alpha))
        self.C_hp = self.c0a / self.alpha  # = 4 * c0a

        self.t_nodes = [mp_lobatto_01(N) for N in self.N_list]
        self.T_inv = [mp_dct_lobatto_mat(N) for N in self.N_list]

        self.offsets = []
        off = 0
        for N in self.N_list:
            self.offsets.append((off, off + N + 1))
            off += N + 1
        self.n_coeff = off
        self.dim = off + 2

        # High-precision quadrature rules
        self.tg, self.wg = mp_roots_jacobi(nq, 0, 0)
        self.tg_int, self.wg_int = mp_roots_jacobi(nq_int, 0, 0)
        self.ts_r, self.ws_r = mp_roots_jacobi(nq, -self.two_a, 0)
        self.ts_l, self.ws_l = mp_roots_jacobi(nq, 0, -self.two_a)

        # Precompute Chebyshev polynomials at standard quadrature nodes for each N_m
        self.T_tg = {}
        self.T_ts_r = {}
        self.T_ts_l = {}
        for Nm in set(self.N_list):
            self.T_tg[Nm] = [mp_cheb_T_vec(Nm, t) for t in self.tg]
            self.T_ts_r[Nm] = [mp_cheb_T_vec(Nm, t) for t in self.ts_r]
            self.T_ts_l[Nm] = [mp_cheb_T_vec(Nm, t) for t in self.ts_l]

        # Precompute finite-to-finite operator block (independent of p!)
        self.M_fin_fin = None

    def _gl_subpanels(self, a, b, x):
        h = b - a
        if x < a:
            d = a - x
            if d >= h / 2:
                return [(a, b)]
            pts = [a]
            cur = a + max(d, h * mp.mpf("1e-12"))
            while cur < b - h * mp.mpf("1e-15"):
                pts.append(cur)
                cur = a + 3 * (cur - a)
            pts.append(b)
            return list(zip(pts[:-1], pts[1:]))
        else:
            d = x - b
            if d >= h / 2:
                return [(a, b)]
            pts = [b]
            cur = b - max(d, h * mp.mpf("1e-12"))
            while cur > a + h * mp.mpf("1e-15"):
                pts.append(cur)
                cur = b - 3 * (b - cur)
            pts.append(a)
            pts.reverse()
            return list(zip(pts[:-1], pts[1:]))

    def _int_panel_finite(self, m: int, x):
        a = self.edges[m]
        b = self.edges[m + 1]
        h = b - a
        Nm = self.N_list[m]
        res = [mp.mpf(0)] * (Nm + 1)

        if x == 0:
            if a == 0:
                # Exact closed form at alpha = 1/4: int_0^b xi^(-1/2) T*_k(xi/b) dxi = -2*sqrt(b)/(4k^2 - 1)
                sb = mp.sqrt(b)
                return [-2 * sb / (4 * k * k - 1) for k in range(Nm + 1)]
            else:
                for sa, sb in self._gl_subpanels(a, b, mp.mpf(0)):
                    sh = sb - sa
                    half_sh = sh / 2
                    mid = (sa + sb) / 2
                    for q in range(self.nq):
                        xi = mid + half_sh * self.tg[q]
                        u = 2 * (xi - a) / h - 1
                        w = half_sh * self.wg[q] / mp.sqrt(xi)
                        Tv = mp_cheb_T_vec(Nm, u)
                        for k in range(Nm + 1):
                            res[k] += w * Tv[k]
                return res

        if x < a:
            for sa, sb in self._gl_subpanels(a, b, x):
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi = mid + half_sh * self.tg[q]
                    u = 2 * (xi - a) / h - 1
                    s_diff = mp.sqrt(xi - x)
                    s_sum = mp.sqrt(x + xi)
                    kern = 2 * x / (s_diff * s_sum * (s_sum + s_diff))
                    w = half_sh * self.wg[q] * xi * kern
                    Tv = mp_cheb_T_vec(Nm, u)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return res
        elif x > b:
            for sa, sb in self._gl_subpanels(a, b, x):
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi = mid + half_sh * self.tg[q]
                    u = 2 * (xi - a) / h - 1
                    s_diff = mp.sqrt(x - xi)
                    s_sum = mp.sqrt(x + xi)
                    kern = 2 * xi / (s_diff * s_sum * (s_sum + s_diff))
                    w = half_sh * self.wg[q] * xi * kern
                    Tv = mp_cheb_T_vec(Nm, u)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return res
        else:
            # x in [a, b]: separate pure polynomial singular part (exact for Gauss-Jacobi!)
            # from smooth image part -(x + xi)^(-1/2) (exponentially accurate with GL + geometric split)
            if x > a:
                h1 = x - a
                fac1 = mp.sqrt(h1 / 2)
                for q in range(self.nq):
                    xi1 = a + (h1 / 2) * (1 + self.ts_r[q])
                    u1 = 2 * (xi1 - a) / h - 1
                    w = fac1 * self.ws_r[q] * xi1
                    Tv = mp_cheb_T_vec(Nm, u1)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            if x < b:
                h2 = b - x
                fac2 = mp.sqrt(h2 / 2)
                for q in range(self.nq):
                    xi2 = x + (h2 / 2) * (1 + self.ts_l[q])
                    u2 = 2 * (xi2 - a) / h - 1
                    w = fac2 * self.ws_l[q] * xi2
                    Tv = mp_cheb_T_vec(Nm, u2)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            # Smooth image term -(x + xi)^(-1/2) on [a, b]
            img_subs = self._gl_subpanels(a, b, -x) if (a == 0 and x < h / 2) else [(a, b)]
            for sa, sb in img_subs:
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi_g = mid + half_sh * self.tg[q]
                    u_g = 2 * (xi_g - a) / h - 1
                    w = -half_sh * self.wg[q] * xi_g / mp.sqrt(x + xi_g)
                    Tv = mp_cheb_T_vec(Nm, u_g)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return res

    def _int_panel_far(self, x, p):
        Nf = self.N_list[-1]
        beta_inf = (p + self.two_a - 1) / 2
        inv_b = 1 / beta_inf
        R = self.R
        R_mb = mp.power(R, -beta_inf)
        res = [mp.mpf(0)] * (Nf + 1)

        if x == 0:
            fac = R_mb / (4 * beta_inf)
            for q in range(self.nq):
                y = (1 + self.tg[q]) / 2
                yb_R = mp.power(y, inv_b) / R
                w = fac * self.wg[q] * mp.power(1 - yb_R, -self.alpha - mp.mpf("0.5"))
                Tv = self.T_tg[Nf][q]
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]
            return res

        if x < self.X_max:
            # Smooth on [0, 1], use r = x/xi cancellation-free form;
            # refine geometrically toward y = 1 when x is close to X_max!
            yx_ext = mp.power((1 + x * x) / R, -beta_inf)  # > 1 when x < X_max
            subs = self._gl_subpanels(mp.mpf(0), mp.mpf(1), yx_ext)
            for sa, sb in subs:
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                fac = x * R_mb * half_sh / (2 * beta_inf)
                for q in range(self.nq):
                    y = mid + half_sh * self.tg[q]
                    yb_R = mp.power(y, inv_b) / R
                    om = 1 - yb_R
                    r = x * mp.power(y, inv_b / 2) / mp.sqrt(R * om)
                    s1 = mp.sqrt(1 - r)
                    s2 = mp.sqrt(1 + r)
                    diff = 2 / (s1 * s2 * (s2 + s1))
                    w = fac * self.wg[q] * mp.power(om, -self.alpha - mp.mpf("0.5")) * diff
                    Tv = mp_cheb_T_vec(Nf, 2 * y - 1)
                    for k in range(Nf + 1):
                        res[k] += w * Tv[k]
            return res

        if x == self.X_max:
            # Split [0, 0.5] smooth + [0.5, 1] singular at y=1
            fac1 = x * R_mb / (8 * beta_inf)
            for q in range(self.nq):
                y1 = (1 + self.tg[q]) / 4
                yb_R1 = mp.power(y1, inv_b) / R
                om1 = 1 - yb_R1
                r1 = x * mp.power(y1, inv_b / 2) / mp.sqrt(R * om1)
                s1 = mp.sqrt(1 - r1)
                s2 = mp.sqrt(1 + r1)
                diff1 = 2 / (s1 * s2 * (s2 + s1))
                w = fac1 * self.wg[q] * mp.power(om1, -self.alpha - mp.mpf("0.5")) * diff1
                Tv = mp_cheb_T_vec(Nf, 2 * y1 - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]

            h2 = mp.mpf("0.5")
            yp_exp = -(1 + self.two_a) * inv_b / 2
            pref = mp.power(R, 1 - p / 2) / (2 * beta_inf)
            fac2s = mp.sqrt(h2 / 2) * pref
            for q in range(self.nq):
                y2 = mp.mpf("0.5") + (h2 / 2) * (1 + self.ts_r[q])
                omy2 = (h2 / 2) * (1 - self.ts_r[q])
                xi2 = mp.sqrt(R * mp.power(y2, -inv_b) - 1)
                num_diff = -mp.expm1(mp.log1p(-omy2) * inv_b)
                scale_sing = (xi2 + x) * mp.power(y2, inv_b) * (omy2 / num_diff) / R
                w = fac2s * self.ws_r[q] * mp.power(y2, yp_exp) * mp.sqrt(scale_sing)
                Tv = mp_cheb_T_vec(Nf, 2 * y2 - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]

            fac2g = (h2 / 2) * pref
            for q in range(self.nq):
                y2g = mp.mpf("0.5") + (h2 / 2) * (1 + self.tg[q])
                xi2g = mp.sqrt(R * mp.power(y2g, -inv_b) - 1)
                w = -fac2g * self.wg[q] * mp.power(y2g, yp_exp) / mp.sqrt(xi2g + x)
                Tv = mp_cheb_T_vec(Nf, 2 * y2g - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]
            return res

        # x > X_max: yx in (0, 1)
        yx = mp.power((1 + x * x) / R, -beta_inf)
        yp_exp = -(1 + self.two_a) * inv_b / 2
        pref = mp.power(R, 1 - p / 2) / (2 * beta_inf)

        # Part A: [0, yx/2]
        hA = yx / 2
        facA = (hA / 2) * x * R_mb / (2 * beta_inf)
        for q in range(self.nq):
            yA = (hA / 2) * (1 + self.tg[q])
            yb_RA = mp.power(yA, inv_b) / R
            omA = 1 - yb_RA
            rA = x * mp.power(yA, inv_b / 2) / mp.sqrt(R * omA)
            s1 = mp.sqrt(1 - rA)
            s2 = mp.sqrt(1 + rA)
            diffA = 2 / (s1 * s2 * (s2 + s1))
            w = facA * self.wg[q] * mp.power(omA, -self.alpha - mp.mpf("0.5")) * diffA
            Tv = mp_cheb_T_vec(Nf, 2 * yA - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        # Part B: [yx/2, yx]
        hB = yx / 2
        facBs = mp.sqrt(hB / 2) * pref
        for q in range(self.nq):
            yB = yx / 2 + (hB / 2) * (1 + self.ts_r[q])
            dyB = (hB / 2) * (1 - self.ts_r[q])
            xiB = mp.sqrt(R * mp.power(yB, -inv_b) - 1)
            numB = -mp.expm1(mp.log1p(-dyB / yx) * inv_b)
            scaleB = (xiB + x) * mp.power(yB, inv_b) * (dyB / numB) / R
            w = facBs * self.ws_r[q] * mp.power(yB, yp_exp) * mp.sqrt(scaleB)
            Tv = mp_cheb_T_vec(Nf, 2 * yB - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        facBg = (hB / 2) * pref
        for q in range(self.nq):
            yBg = yx / 2 + (hB / 2) * (1 + self.tg[q])
            xiBg = mp.sqrt(R * mp.power(yBg, -inv_b) - 1)
            w = -facBg * self.wg[q] * mp.power(yBg, yp_exp) / mp.sqrt(xiBg + x)
            Tv = mp_cheb_T_vec(Nf, 2 * yBg - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        # Part C: [yx, 1]
        hC = 1 - yx
        facCs = mp.sqrt(hC / 2) * pref
        for q in range(self.nq):
            yC = yx + (hC / 2) * (1 + self.ts_l[q])
            dyC = (hC / 2) * (1 + self.ts_l[q])
            xiC = mp.sqrt(R * mp.power(yC, -inv_b) - 1)
            numC = -mp.expm1(-mp.log1p(dyC / yx) * inv_b)
            scaleC = (x + xiC) * mp.power(yx, inv_b) * (dyC / numC) / R
            w = facCs * self.ws_l[q] * mp.power(yC, yp_exp) * mp.sqrt(scaleC)
            Tv = mp_cheb_T_vec(Nf, 2 * yC - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        facCg = (hC / 2) * pref
        for q in range(self.nq):
            yCg = yx + (hC / 2) * (1 + self.tg[q])
            xiCg = mp.sqrt(R * mp.power(yCg, -inv_b) - 1)
            w = -facCg * self.wg[q] * mp.power(yCg, yp_exp) / mp.sqrt(x + xiCg)
            Tv = mp_cheb_T_vec(Nf, 2 * yCg - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        return res

    def precompute_fin_fin(self):
        t0 = time.time()
        n_fin = self.offsets[self.P_fin][0]
        M_ff = [[mp.mpf(0)] * n_fin for _ in range(n_fin)]
        for pm in range(self.P_fin):
            r0, _ = self.offsets[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            for i, ti in enumerate(self.t_nodes[pm]):
                row = r0 + i
                xi = a_e + h_e * ti
                pref = -4 * self.c0a if xi == 0 else -self.C_hp / xi
                for qm in range(self.P_fin):
                    c0, c1 = self.offsets[qm]
                    vals = self._int_panel_finite(qm, xi)
                    for k, v in enumerate(vals):
                        M_ff[row][c0 + k] = pref * v
        self.M_fin_fin = M_ff
        print(f"  Precomputed finite-to-finite M block ({n_fin}x{n_fin}) in {time.time()-t0:.1f}s", flush=True)

    def build_M(self, p):
        if self.M_fin_fin is None:
            self.precompute_fin_fin()
        beta_inf = (p + self.two_a - 1) / 2
        inv_b = 1 / beta_inf
        n_fin = self.offsets[self.P_fin][0]
        M = [[mp.mpf(0)] * self.n_coeff for _ in range(self.n_coeff)]

        # Copy cached finite-to-finite block and compute finite-to-far columns
        c_far0, _ = self.offsets[self.P_fin]
        for pm in range(self.P_fin):
            r0, _ = self.offsets[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            for i, ti in enumerate(self.t_nodes[pm]):
                row = r0 + i
                for col in range(n_fin):
                    M[row][col] = self.M_fin_fin[row][col]
                xi = a_e + h_e * ti
                pref = -4 * self.c0a if xi == 0 else -self.C_hp / xi
                vals = self._int_panel_far(xi, p)
                for k, v in enumerate(vals):
                    M[row][c_far0 + k] = pref * v

        # Far-field rows (depend on p via xi)
        r0, _ = self.offsets[self.P_fin]
        for i, ti in enumerate(self.t_nodes[self.P_fin]):
            row = r0 + i
            if ti == 0:
                continue
            xi = mp.sqrt(self.R * mp.power(ti, -inv_b) - 1)
            pref = -self.C_hp / xi
            for qm in range(self.P_fin):
                c0, _ = self.offsets[qm]
                vals = self._int_panel_finite(qm, xi)
                for k, v in enumerate(vals):
                    M[row][c0 + k] = pref * v
            vals = self._int_panel_far(xi, p)
            for k, v in enumerate(vals):
                M[row][c_far0 + k] = pref * v

        return M

    def eval_F(self, z, c_pin, M_cached=None):
        a_all = z[:self.n_coeff]
        p = z[self.n_coeff]
        lam0 = z[self.n_coeff + 1]
        beta_inf = (p + self.two_a - 1) / 2
        inv_b = 1 / beta_inf

        M = self.build_M(p) if M_cached is None else M_cached
        u_all = mp_matvec(M, a_all)
        Up0 = u_all[0]
        c_l_hat = 1 - lam0 * Up0
        p_hat = -lam0 * Up0 / c_l_hat
        V_all = [1 + lam0 * (u - Up0) for u in u_all]

        a_fp = []
        log_f_cur = mp.mpf(0)
        for pm in range(self.P_fin):
            r0, r1 = self.offsets[pm]
            Nm = self.N_list[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            u_c = mp_matvec(self.T_inv[pm], u_all[r0:r1])
            v_c = mp_matvec(self.T_inv[pm], V_all[r0:r1])
            t_arr = self.t_nodes[pm]
            log_f_panel = [mp.mpf(0)] * (Nm + 1)
            log_f_panel[0] = log_f_cur
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                dt = tb - ta
                half_dt = dt / 2
                mid = (ta + tb) / 2
                s_int = mp.mpf(0)
                for q in range(self.nq_int):
                    ts = mid + half_dt * self.tg_int[q]
                    xs = a_e + h_e * ts
                    us = mp_cheb_eval(u_c, ts)
                    vs = mp_cheb_eval(v_c, ts)
                    s_int += self.wg_int[q] * (lam0 * (us - Up0) / (xs * vs))
                log_f_panel[i + 1] = log_f_panel[i] - (h_e * half_dt) * s_int
            log_f_cur = log_f_panel[-1]
            f_panel = [mp.exp(lv) for lv in log_f_panel]
            a_fp.extend(mp_matvec(self.T_inv[pm], f_panel))

        # Far-field panel
        r0, r1 = self.offsets[self.P_fin]
        Nf = self.N_list[self.P_fin]
        u_c = mp_matvec(self.T_inv[self.P_fin], u_all[r0:r1])
        v_c = mp_matvec(self.T_inv[self.P_fin], V_all[r0:r1])
        y_arr = self.t_nodes[self.P_fin]
        log_g = [mp.mpf(0)] * (Nf + 1)
        log_g[Nf] = log_f_cur + (p / 2) * mp.log(self.R)
        for i in range(Nf - 1, -1, -1):
            ya, yb = y_arr[i], y_arr[i + 1]
            dy = yb - ya
            half_dy = dy / 2
            mid = (ya + yb) / 2
            s_int = mp.mpf(0)
            for q in range(self.nq_int):
                ys = mid + half_dy * self.tg_int[q]
                us = mp_cheb_eval(u_c, ys)
                vs = mp_cheb_eval(v_c, ys)
                ysb_R = mp.power(ys, inv_b) / self.R
                num = (1 - p_hat) * lam0 * us + p_hat * vs * ysb_R
                qs = num / (2 * beta_inf * ys * (1 - ysb_R) * vs)
                s_int += self.wg_int[q] * qs
            log_g[i] = log_g[i + 1] - half_dy * s_int
        g_far = [mp.exp(lv) for lv in log_g]
        a_fp.extend(mp_matvec(self.T_inv[self.P_fin], g_far))

        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p - p_hat)
        pin_idx = self.offsets[self.pin_panel][0]
        F.append(a_all[pin_idx] - c_pin)
        return F


def _seed_from_cert_or_clean(mp_f64: MultiPanelHPAc):
    """Build float64 initial guess from certs/a025_multipanel_cap.json (zero-padding Panel 4 if needed)."""
    cap_path = Path(__file__).resolve().parent.parent / "certs" / "a025_multipanel_cap.json"
    if cap_path.exists():
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
        c_pin_num, c_pin_den = cap["c_pin_frac"]
        c_pin_f64 = c_pin_num / c_pin_den
        old_N = list(cap["N_list"])
        z_old = []
        for s, m, e in cap["z_bar_exact"]:
            val = float(m) * (2.0 ** int(e))
            z_old.append(-val if s else val)
        z_f64 = np.zeros(mp_f64.dim, dtype=np.float64)
        off_old = 0
        for pm in range(5):
            r0, _ = mp_f64.offsets[pm]
            n_copy = min(old_N[pm], mp_f64.N_list[pm]) + 1
            z_f64[r0:r0 + n_copy] = z_old[off_old:off_old + n_copy]
            off_old += old_N[pm] + 1
        z_f64[mp_f64.n_coeff] = z_old[off_old]
        z_f64[mp_f64.n_coeff + 1] = z_old[off_old + 1]
        return z_f64, c_pin_f64, int(c_pin_num), int(c_pin_den)
    z_f64, c_pin_f64, _ = seed_from_clean(mp_f64)
    c_pin_int = int(round(c_pin_f64 * 10**8))
    return z_f64, c_pin_int / 10**8, c_pin_int, 10**8


def main():
    t0 = time.time()
    edges_frac = [(0, 1), (1, 20), (1, 4), (1, 1), (4, 1)]
    edges_f64 = [num / den for num, den in edges_frac]
    N_list = [64, 32, 32, 48, 48]
    pin_panel = 3
    dps = 55

    print(f"=== Step 1: 50-digit Multi-Panel Newton Solve (N_list={N_list}, dps={dps}) ===", flush=True)

    # 1. Float64 seed & float64 inverse Jacobian preconditioner A_f64
    tf0 = time.time()
    mp_f64 = MultiPanelHPAc(0.25, edges_f64, N_list, pin_panel=pin_panel, nq=80, nq_int=24)
    z_f64, c_pin_f64, c_pin_int, c_pin_den = _seed_from_cert_or_clean(mp_f64)
    for _ in range(3):
        J_f64 = mp_f64.build_jacobian(z_f64, c_pin_f64)
        F_f64 = mp_f64.eval_F(z_f64, c_pin_f64)
        z_f64 = z_f64 - np.linalg.solve(J_f64, F_f64)
    J_f64 = mp_f64.build_jacobian(z_f64, c_pin_f64)
    A_f64 = np.linalg.inv(J_f64)
    print(f"  Float64 seed ready in {time.time()-tf0:.1f}s: p={z_f64[mp_f64.n_coeff]:.15f}, cond={np.linalg.cond(J_f64):.1f}, ||A||_1={np.max(np.sum(np.abs(A_f64), axis=0)):.2f}", flush=True)

    # 2. Initialize 50-digit solver
    solver = MultiPanelHP50(edges_frac, N_list, pin_panel=pin_panel, nq=80, nq_int=24, dps=dps)
    solver.precompute_fin_fin()

    # Exact rational c_pin preserved from certified seed
    c_pin = mp.mpf(c_pin_int) / mp.mpf(c_pin_den)
    print(f"  Exact rational c_pin = {c_pin_int} / {c_pin_den} = {mp.nstr(c_pin, 15)}", flush=True)

    z = [mp.mpf(float(v)) for v in z_f64]
    A_mp = [[mp.mpf(float(A_f64[i, j])) for j in range(solver.dim)] for i in range(solver.dim)]

    history = []
    for it in range(12):
        ti = time.time()
        F = solver.eval_F(z, c_pin)
        res_l1 = float(sum(abs(v) for v in F))
        res_inf = float(max(abs(v) for v in F))
        p_cur = z[solver.n_coeff]
        lam_cur = z[solver.n_coeff + 1]
        dt = time.time() - ti
        history.append({"iter": it, "res_l1": res_l1, "res_inf": res_inf, "sec": dt})
        print(f"  iter={it}: ||F||_1={res_l1:.3e}, ||F||_inf={res_inf:.3e}, p={mp.nstr(p_cur, 25)} ({dt:.1f}s)", flush=True)
        if res_l1 < 1e-44:
            break
        dz = mp_matvec(A_mp, F)
        z = [z[i] - dz[i] for i in range(solver.dim)]

    # Load step1_hp_newton.json reference p for comparison
    with open(Path(__file__).resolve().parent / "step1_hp_newton.json") as fh:
        p_ref = mp.mpf(json.load(fh)["results"]["96"]["p_str"])
    p_sol = z[solver.n_coeff]
    lam0_sol = z[solver.n_coeff + 1]
    beta_inf = (p_sol + mp.mpf("0.5") - 1) / 2
    tcl = 1 / (2 * beta_inf)

    print(f"\n  FINAL p      = {mp.nstr(p_sol, 45)}")
    print(f"  REF   p (96) = {mp.nstr(p_ref, 45)}")
    print(f"  |p - p_ref|  = {float(abs(p_sol - p_ref)):.3e}")
    print(f"  lam0         = {mp.nstr(lam0_sol, 45)}")
    print(f"  tilde_c_l    = {mp.nstr(tcl, 45)}")

    panel_tails = []
    for pm in range(solver.P):
        r0, r1 = solver.offsets[pm]
        ap = z[r0:r1]
        last4 = [float(abs(v)) for v in ap[-4:]]
        panel_tails.append(last4)
        print(f"  Panel {pm} (N={N_list[pm]}): last 4 |a_k| = {[f'{v:.2e}' for v in last4]}")

    out = {
        "tier": "heuristic",
        "alpha": "1/4",
        "edges_frac": edges_frac,
        "N_list": N_list,
        "pin_panel": pin_panel,
        "c_pin_frac": [c_pin_int, c_pin_den],
        "dps": dps,
        "nq": 80,
        "nq_int": 24,
        "res_l1": history[-1]["res_l1"],
        "res_inf": history[-1]["res_inf"],
        "p_str": mp.nstr(p_sol, 50),
        "lam0_str": mp.nstr(lam0_sol, 50),
        "beta_inf_str": mp.nstr(beta_inf, 50),
        "tilde_c_l_str": mp.nstr(tcl, 50),
        "abs_diff_p_vs_step1_n96": float(abs(p_sol - p_ref)),
        "a_str": [mp.nstr(v, 50) for v in z[:solver.n_coeff]],
        "panel_last4_abs": panel_tails,
        "history": history,
        "elapsed_sec": time.time() - t0,
    }
    out_path = Path(__file__).resolve().parent / "step1_multipanel_newton50.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
