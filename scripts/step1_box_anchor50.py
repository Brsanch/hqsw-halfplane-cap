#!/usr/bin/env python3
"""
Step 1 (Alpha-Box Continuation): 50-digit mpmath Newton solves at general alpha
on the 5-panel physical-x + far-field y_far map, generating the 1st-order tangent
predictor (z_0, z_1) at alpha_0 = 24995/100000 (midpoint of [2499/10000, 2500/10000])
plus exact endpoint verification anchors at alpha_lo = 2499/10000 and alpha_hi = 2500/10000.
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
from mpmath import mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step0_scaling_probe import MultiPanelHPAc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_multipanel_newton50 import (
    mp_roots_jacobi,
    mp_cheb_T_vec,
    mp_lobatto_01,
    mp_dct_lobatto_mat,
    mp_matvec,
    mp_cheb_eval,
)


class MultiPanelHP50Alpha:
    """General-alpha 50-digit mpmath solver for the 5-panel physical-x + far-field y_far map."""

    def __init__(self, alpha_frac: tuple[int, int], edges_frac, N_list, pin_panel=3,
                 nq=80, nq_int=24, dps=55):
        mp.dps = dps
        self.dps = dps
        self.alpha = mp.mpf(alpha_frac[0]) / mp.mpf(alpha_frac[1])
        self.two_a = 2 * self.alpha
        self.edges = [mp.mpf(n) / d for n, d in edges_frac]
        self.X_max = self.edges[-1]
        self.R = 1 + self.X_max * self.X_max
        self.P_fin = len(self.edges) - 1
        self.P = len(self.edges)
        self.N_list = list(N_list)
        self.pin_panel = pin_panel
        self.nq = nq
        self.nq_int = nq_int

        self.c0a = mp.power(2, 2 * self.alpha - 1) * mp.gamma(1 + self.alpha) / (mp.pi * mp.gamma(1 - self.alpha))
        self.C_hp = self.c0a / self.alpha

        self.t_nodes = [mp_lobatto_01(N) for N in self.N_list]
        self.T_inv = [mp_dct_lobatto_mat(N) for N in self.N_list]

        self.offsets = []
        off = 0
        for N in self.N_list:
            self.offsets.append((off, off + N + 1))
            off += N + 1
        self.n_coeff = off
        self.dim = off + 2

        self.tg, self.wg = mp_roots_jacobi(nq, 0, 0)
        self.tg_int, self.wg_int = mp_roots_jacobi(nq_int, 0, 0)
        self.ts_r, self.ws_r = mp_roots_jacobi(nq, -self.two_a, 0)
        self.ts_l, self.ws_l = mp_roots_jacobi(nq, 0, -self.two_a)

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
        two_a = self.two_a
        one_m_2a = 1 - two_a
        res = [mp.mpf(0)] * (Nm + 1)

        if x == 0:
            if a == 0:
                fac = mp.power(b / 2, one_m_2a)
                for q in range(self.nq):
                    w = fac * self.ws_l[q]
                    Tv = mp_cheb_T_vec(Nm, self.ts_l[q])
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
                return res
            else:
                for sa, sb in self._gl_subpanels(a, b, mp.mpf(0)):
                    sh = sb - sa
                    half_sh = sh / 2
                    mid = (sa + sb) / 2
                    for q in range(self.nq):
                        xi = mid + half_sh * self.tg[q]
                        u = 2 * (xi - a) / h - 1
                        w = half_sh * self.wg[q] * mp.power(xi, -two_a)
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
                    kern = mp.power(xi - x, -two_a) - mp.power(x + xi, -two_a)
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
                    kern = mp.power(x - xi, -two_a) - mp.power(x + xi, -two_a)
                    w = half_sh * self.wg[q] * xi * kern
                    Tv = mp_cheb_T_vec(Nm, u)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return res
        else:
            if x > a:
                h1 = x - a
                fac1 = mp.power(h1 / 2, one_m_2a)
                for q in range(self.nq):
                    xi1 = a + (h1 / 2) * (1 + self.ts_r[q])
                    u1 = 2 * (xi1 - a) / h - 1
                    w = fac1 * self.ws_r[q] * xi1
                    Tv = mp_cheb_T_vec(Nm, u1)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            if x < b:
                h2 = b - x
                fac2 = mp.power(h2 / 2, one_m_2a)
                for q in range(self.nq):
                    xi2 = x + (h2 / 2) * (1 + self.ts_l[q])
                    u2 = 2 * (xi2 - a) / h - 1
                    w = fac2 * self.ws_l[q] * xi2
                    Tv = mp_cheb_T_vec(Nm, u2)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            img_subs = self._gl_subpanels(a, b, -x) if (a == 0 and x < h / 2) else [(a, b)]
            for sa, sb in img_subs:
                sh = sb - sa
                half_sh = sh / 2
                mid = (sa + sb) / 2
                for q in range(self.nq):
                    xi_g = mid + half_sh * self.tg[q]
                    u_g = 2 * (xi_g - a) / h - 1
                    w = -half_sh * self.wg[q] * xi_g * mp.power(x + xi_g, -two_a)
                    Tv = mp_cheb_T_vec(Nm, u_g)
                    for k in range(Nm + 1):
                        res[k] += w * Tv[k]
            return res

    def _int_panel_far(self, x, p):
        Nf = self.N_list[-1]
        two_a = self.two_a
        one_m_2a = 1 - two_a
        beta_inf = (p + two_a - 1) / 2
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
                Tv = mp_cheb_T_vec(Nf, self.tg[q])
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]
            return res

        if x < self.X_max:
            yx_ext = mp.power((1 + x * x) / R, -beta_inf)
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
                    diff = mp.power(1 + r, -two_a) * mp.expm1(two_a * (mp.log1p(r) - mp.log1p(-r))) / r
                    w = fac * self.wg[q] * mp.power(om, -self.alpha - mp.mpf("0.5")) * diff
                    Tv = mp_cheb_T_vec(Nf, 2 * y - 1)
                    for k in range(Nf + 1):
                        res[k] += w * Tv[k]
            return res

        if x == self.X_max:
            fac1 = x * R_mb / (8 * beta_inf)
            for q in range(self.nq):
                y1 = (1 + self.tg[q]) / 4
                yb_R1 = mp.power(y1, inv_b) / R
                om1 = 1 - yb_R1
                r1 = x * mp.power(y1, inv_b / 2) / mp.sqrt(R * om1)
                diff1 = mp.power(1 + r1, -two_a) * mp.expm1(two_a * (mp.log1p(r1) - mp.log1p(-r1))) / r1
                w = fac1 * self.wg[q] * mp.power(om1, -self.alpha - mp.mpf("0.5")) * diff1
                Tv = mp_cheb_T_vec(Nf, 2 * y1 - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]

            h2 = mp.mpf("0.5")
            yp_exp = -(1 + two_a) * inv_b / 2
            pref = mp.power(R, 1 - p / 2) / (2 * beta_inf)
            fac2s = mp.power(h2 / 2, one_m_2a) * pref
            for q in range(self.nq):
                y2 = mp.mpf("0.5") + (h2 / 2) * (1 + self.ts_r[q])
                omy2 = (h2 / 2) * (1 - self.ts_r[q])
                xi2 = mp.sqrt(R * mp.power(y2, -inv_b) - 1)
                num_diff = -mp.expm1(mp.log1p(-omy2) * inv_b)
                scale_sing = (xi2 + x) * mp.power(y2, inv_b) * (omy2 / num_diff) / R
                w = fac2s * self.ws_r[q] * mp.power(y2, yp_exp) * mp.power(scale_sing, two_a)
                Tv = mp_cheb_T_vec(Nf, 2 * y2 - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]

            fac2g = (h2 / 2) * pref
            for q in range(self.nq):
                y2g = mp.mpf("0.5") + (h2 / 2) * (1 + self.tg[q])
                xi2g = mp.sqrt(R * mp.power(y2g, -inv_b) - 1)
                w = -fac2g * self.wg[q] * mp.power(y2g, yp_exp) * mp.power(xi2g + x, -two_a)
                Tv = mp_cheb_T_vec(Nf, 2 * y2g - 1)
                for k in range(Nf + 1):
                    res[k] += w * Tv[k]
            return res

        yx = mp.power((1 + x * x) / R, -beta_inf)
        yp_exp = -(1 + two_a) * inv_b / 2
        pref = mp.power(R, 1 - p / 2) / (2 * beta_inf)

        hA = yx / 2
        facA = (hA / 2) * x * R_mb / (2 * beta_inf)
        for q in range(self.nq):
            yA = (hA / 2) * (1 + self.tg[q])
            yb_RA = mp.power(yA, inv_b) / R
            omA = 1 - yb_RA
            rA = x * mp.power(yA, inv_b / 2) / mp.sqrt(R * omA)
            diffA = mp.power(1 + rA, -two_a) * mp.expm1(two_a * (mp.log1p(rA) - mp.log1p(-rA))) / rA
            w = facA * self.wg[q] * mp.power(omA, -self.alpha - mp.mpf("0.5")) * diffA
            Tv = mp_cheb_T_vec(Nf, 2 * yA - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        hB = yx / 2
        facBs = mp.power(hB / 2, one_m_2a) * pref
        for q in range(self.nq):
            yB = yx / 2 + (hB / 2) * (1 + self.ts_r[q])
            dyB = (hB / 2) * (1 - self.ts_r[q])
            xiB = mp.sqrt(R * mp.power(yB, -inv_b) - 1)
            numB = -mp.expm1(mp.log1p(-dyB / yx) * inv_b)
            scaleB = (xiB + x) * mp.power(yB, inv_b) * (dyB / numB) / R
            w = facBs * self.ws_r[q] * mp.power(yB, yp_exp) * mp.power(scaleB, two_a)
            Tv = mp_cheb_T_vec(Nf, 2 * yB - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        facBg = (hB / 2) * pref
        for q in range(self.nq):
            yBg = yx / 2 + (hB / 2) * (1 + self.tg[q])
            xiBg = mp.sqrt(R * mp.power(yBg, -inv_b) - 1)
            w = -facBg * self.wg[q] * mp.power(yBg, yp_exp) * mp.power(xiBg + x, -two_a)
            Tv = mp_cheb_T_vec(Nf, 2 * yBg - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        hC = 1 - yx
        facCs = mp.power(hC / 2, one_m_2a) * pref
        for q in range(self.nq):
            yC = yx + (hC / 2) * (1 + self.ts_l[q])
            dyC = (hC / 2) * (1 + self.ts_l[q])
            xiC = mp.sqrt(R * mp.power(yC, -inv_b) - 1)
            numC = -mp.expm1(-mp.log1p(dyC / yx) * inv_b)
            scaleC = (x + xiC) * mp.power(yx, inv_b) * (dyC / numC) / R
            w = facCs * self.ws_l[q] * mp.power(yC, yp_exp) * mp.power(scaleC, two_a)
            Tv = mp_cheb_T_vec(Nf, 2 * yC - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]

        facCg = (hC / 2) * pref
        for q in range(self.nq):
            yCg = yx + (hC / 2) * (1 + self.tg[q])
            xiCg = mp.sqrt(R * mp.power(yCg, -inv_b) - 1)
            w = -facCg * self.wg[q] * mp.power(yCg, yp_exp) * mp.power(x + xiCg, -two_a)
            Tv = mp_cheb_T_vec(Nf, 2 * yCg - 1)
            for k in range(Nf + 1):
                res[k] += w * Tv[k]
        return res

    def precompute_fin_fin(self):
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
                    c0, _ = self.offsets[qm]
                    vals = self._int_panel_finite(qm, xi)
                    for k, v in enumerate(vals):
                        M_ff[row][c0 + k] = pref * v
        self.M_fin_fin = M_ff

    def build_M(self, p):
        if self.M_fin_fin is None:
            self.precompute_fin_fin()
        beta_inf = (p + self.two_a - 1) / 2
        inv_b = 1 / beta_inf
        n_fin = self.offsets[self.P_fin][0]
        M = [[mp.mpf(0)] * self.n_coeff for _ in range(self.n_coeff)]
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
            a_fp.extend(mp_matvec(self.T_inv[pm], [mp.exp(lv) for lv in log_f_panel]))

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
        a_fp.extend(mp_matvec(self.T_inv[self.P_fin], [mp.exp(lv) for lv in log_g]))

        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p - p_hat)
        F.append(a_all[self.offsets[self.pin_panel][0]] - c_pin)
        return F


def solve_50(alpha_frac: tuple[int, int], edges_frac, N_list, c_pin_frac, z_seed_f64):
    t0 = time.time()
    alpha_f = alpha_frac[0] / alpha_frac[1]
    edges_f64 = [n / d for n, d in edges_frac]
    c_pin_f64 = c_pin_frac[0] / c_pin_frac[1]
    mp_f64 = MultiPanelHPAc(alpha_f, edges_f64, N_list, pin_panel=3, nq=80, nq_int=24)
    z_f = z_seed_f64.copy()
    for _ in range(3):
        J_f = mp_f64.build_jacobian(z_f, c_pin_f64)
        F_f = mp_f64.eval_F(z_f, c_pin_f64)
        z_f = z_f - np.linalg.solve(J_f, F_f)
    J_f = mp_f64.build_jacobian(z_f, c_pin_f64)
    A_f = np.linalg.inv(J_f)

    solver = MultiPanelHP50Alpha(alpha_frac, edges_frac, N_list, pin_panel=3, nq=80, nq_int=24, dps=55)
    solver.precompute_fin_fin()
    c_pin = mp.mpf(c_pin_frac[0]) / mp.mpf(c_pin_frac[1])
    z = [mp.mpf(float(v)) for v in z_f]
    A_mp = [[mp.mpf(float(A_f[i, j])) for j in range(solver.dim)] for i in range(solver.dim)]
    res_l1 = 1.0
    for it in range(10):
        F = solver.eval_F(z, c_pin)
        res_l1 = float(sum(abs(v) for v in F))
        if res_l1 < 1e-44:
            break
        dz = mp_matvec(A_mp, F)
        z = [z[i] - dz[i] for i in range(solver.dim)]
    print(f"  alpha={alpha_frac[0]}/{alpha_frac[1]}: ||F||_1={res_l1:.3e}, p={mp.nstr(z[-2], 25)} ({time.time()-t0:.1f}s)", flush=True)
    return z, res_l1


def main():
    t0 = time.time()
    work_dir = Path(__file__).resolve().parent.parent / "certs"
    seed_hi = json.loads((work_dir / "step1_multipanel_newton50.json").read_text())
    edges_frac = [tuple(e) for e in seed_hi["edges_frac"]]
    N_list = list(seed_hi["N_list"])
    c_pin_frac = tuple(seed_hi["c_pin_frac"])

    mp.dps = 55
    z_hi = [mp.mpf(s) for s in seed_hi["a_str"]] + [mp.mpf(seed_hi["p_str"]), mp.mpf(seed_hi["lam0_str"])]
    z_hi_f64 = np.array([float(v) for v in z_hi])

    # Box [2499/10000, 2500/10000] = [0.2499, 0.2500], midpoint alpha_0 = 24995/100000, h = 5e-5!
    print("=== Solving 50-digit anchors for box [2499/10000, 2500/10000] ===", flush=True)
    z_mid, res_mid = solve_50((24995, 100000), edges_frac, N_list, c_pin_frac, z_hi_f64)
    z_lo, res_lo = solve_50((2499, 10000), edges_frac, N_list, c_pin_frac, np.array([float(v) for v in z_mid]))

    h = mp.mpf(5) / mp.mpf(100000)
    z1 = [(z_hi[i] - z_lo[i]) / (2 * h) for i in range(len(z_mid))]

    out = {
        "tier": "heuristic",
        "box_frac": [[2499, 10000], [2500, 10000]],
        "alpha_mid_frac": [24995, 100000],
        "edges_frac": edges_frac,
        "N_list": N_list,
        "pin_panel": 3,
        "c_pin_frac": list(c_pin_frac),
        "res_l1_lo": res_lo,
        "res_l1_mid": res_mid,
        "res_l1_hi": seed_hi["res_l1"],
        "z_lo_str": [mp.nstr(v, 50) for v in z_lo],
        "z_mid_str": [mp.nstr(v, 50) for v in z_mid],
        "z_hi_str": [mp.nstr(v, 50) for v in z_hi],
        "z1_str": [mp.nstr(v, 50) for v in z1],
        "elapsed_sec": time.time() - t0,
    }
    out_path = work_dir / "box_anchor50.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path} ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
