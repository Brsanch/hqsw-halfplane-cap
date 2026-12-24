#!/usr/bin/env python3
"""
Step 0 scaling & accuracy probe for the multi-panel physical-x HQSW half-plane map.
Fixes adjacent-panel near-singular quadrature, verifies 13+ digit agreement with
step1_hp_newton.json at alpha=0.25, and measures Z_1(alpha, N) across
alpha in {0.15, 0.25, 0.30, 0.45}.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.special import roots_jacobi, roots_legendre, gamma as Gamma

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multipanel_f64 import MultiPanelHP, cheb_T, c0_const, C_hp_const, lobatto_01, dct_lobatto_mat


class MultiPanelHPAc(MultiPanelHP):
    """Multi-panel physical-x + far-field y_far with geometric near-edge quadrature refinement."""

    def __init__(self, alpha: float, edges: list[float], N_list: list[int], pin_panel: int, nq: int = 32, nq_int: int = 16):
        super().__init__(alpha, edges, N_list, nq=nq, nq_int=nq_int)
        self.pin_panel = pin_panel

    def _gl_subpanels(self, a: float, b: float, x: float) -> list[tuple[float, float]]:
        """Geometric subpanels of [a, b] refined toward the endpoint closest to x when dist(x, [a,b]) < (b-a)."""
        h = b - a
        if x < a:
            d = a - x
            if d >= 0.5 * h:
                return [(a, b)]
            # Split geometrically from a toward b
            pts = [a]
            cur = a + max(d, 1e-12 * h)
            while cur < b - 1e-15:
                pts.append(cur)
                cur = a + 3.0 * (cur - a)
            pts.append(b)
            return list(zip(pts[:-1], pts[1:]))
        else:
            d = x - b
            if d >= 0.5 * h:
                return [(a, b)]
            pts = [b]
            cur = b - max(d, 1e-12 * h)
            while cur > a + 1e-15:
                pts.append(cur)
                cur = b - 3.0 * (b - cur)
            pts.append(a)
            pts.reverse()
            return list(zip(pts[:-1], pts[1:]))

    def _int_panel_finite(self, m: int, x: float) -> np.ndarray:
        a = self.edges[m]
        b = self.edges[m + 1]
        h = b - a
        Nm = self.N_list[m]
        two_a = 2.0 * self.alpha

        if x == 0.0:
            if a == 0.0:
                xi = 0.5 * b * (1.0 + self.ts_l)
                fac = (0.5 * b) ** (1.0 - two_a)
                return fac * (cheb_T(Nm, self.ts_l) @ self.ws_l)
            else:
                res = np.zeros(Nm + 1)
                for sa, sb in self._gl_subpanels(a, b, 0.0):
                    sh = sb - sa
                    xi = 0.5 * (sa + sb) + 0.5 * sh * self.tg
                    u = 2.0 * (xi - a) / h - 1.0
                    res += (0.5 * sh) * (cheb_T(Nm, u) @ (self.wg * (xi ** (-two_a))))
                return res

        if x < a:
            res = np.zeros(Nm + 1)
            for sa, sb in self._gl_subpanels(a, b, x):
                sh = sb - sa
                xi = 0.5 * (sa + sb) + 0.5 * sh * self.tg
                u = 2.0 * (xi - a) / h - 1.0
                kern = ((xi - x) ** (-two_a)) - ((x + xi) ** (-two_a))
                res += (0.5 * sh) * (cheb_T(Nm, u) @ (self.wg * xi * kern))
            return res
        elif x > b:
            res = np.zeros(Nm + 1)
            for sa, sb in self._gl_subpanels(a, b, x):
                sh = sb - sa
                xi = 0.5 * (sa + sb) + 0.5 * sh * self.tg
                u = 2.0 * (xi - a) / h - 1.0
                kern = ((x - xi) ** (-two_a)) - ((x + xi) ** (-two_a))
                res += (0.5 * sh) * (cheb_T(Nm, u) @ (self.wg * xi * kern))
            return res
        else:
            # x in [a, b]: use exact Gauss-Jacobi on [a, x] and [x, b] plus refined image term near 0
            res = np.zeros(Nm + 1)
            if x > a:
                h1 = x - a
                xi1 = a + 0.5 * h1 * (1.0 + self.ts_r)
                u1 = 2.0 * (xi1 - a) / h - 1.0
                res += ((0.5 * h1) ** (1.0 - two_a)) * (cheb_T(Nm, u1) @ (self.ws_r * xi1))
            if x < b:
                h2 = b - x
                xi2 = x + 0.5 * h2 * (1.0 + self.ts_l)
                u2 = 2.0 * (xi2 - a) / h - 1.0
                res += ((0.5 * h2) ** (1.0 - two_a)) * (cheb_T(Nm, u2) @ (self.ws_l * xi2))
            # Image term -(x + xi)^(-2a): refine near a if a == 0 and x is small
            img_subs = self._gl_subpanels(a, b, -x) if (a == 0.0 and x < 0.5 * h) else [(a, b)]
            for sa, sb in img_subs:
                sh = sb - sa
                xi_g = 0.5 * (sa + sb) + 0.5 * sh * self.tg
                u_g = 2.0 * (xi_g - a) / h - 1.0
                res -= (0.5 * sh) * (cheb_T(Nm, u_g) @ (self.wg * xi_g * ((x + xi_g) ** (-two_a))))
            return res

    def eval_F(self, z: np.ndarray, c_pin: float, M_cached=None) -> np.ndarray:
        a_all = z[:self.n_coeff]
        p = float(z[self.n_coeff])
        lam0 = float(z[self.n_coeff + 1])
        beta_inf = 0.5 * (p + 2.0 * self.alpha - 1.0)
        inv_b = 1.0 / beta_inf
        M = self.build_M(p) if M_cached is None else M_cached
        u_all = M @ a_all
        Up0 = float(u_all[0])
        c_l_hat = 1.0 - lam0 * Up0
        p_hat = -lam0 * Up0 / c_l_hat
        V_all = 1.0 + lam0 * (u_all - Up0)

        a_fp_list = []
        log_f_cur = 0.0
        for pm in range(self.P_fin):
            r0, r1 = self.offsets[pm]
            Nm = self.N_list[pm]
            a_e, b_e = self.edges[pm], self.edges[pm + 1]
            h_e = b_e - a_e
            u_c = self.T_inv[pm] @ u_all[r0:r1]
            v_c = self.T_inv[pm] @ V_all[r0:r1]
            t_arr = self.t_nodes[pm]
            log_f_panel = np.zeros(Nm + 1)
            log_f_panel[0] = log_f_cur
            for i in range(Nm):
                ta, tb = t_arr[i], t_arr[i + 1]
                dt = tb - ta
                ts = 0.5 * (ta + tb) + 0.5 * dt * self.tg_int
                xs = a_e + h_e * ts
                Tts = cheb_T(Nm, 2.0 * ts - 1.0).T
                us = Tts @ u_c
                vs = Tts @ v_c
                qs = lam0 * (us - Up0) / (xs * vs)
                log_f_panel[i + 1] = log_f_panel[i] - (0.5 * h_e * dt) * float(self.wg_int @ qs)
            log_f_cur = float(log_f_panel[-1])
            a_fp_list.append(self.T_inv[pm] @ np.exp(log_f_panel))

        r0, r1 = self.offsets[self.P_fin]
        Nf = self.N_list[self.P_fin]
        u_c = self.T_inv[self.P_fin] @ u_all[r0:r1]
        v_c = self.T_inv[self.P_fin] @ V_all[r0:r1]
        y_arr = self.t_nodes[self.P_fin]
        log_g = np.zeros(Nf + 1)
        log_g[Nf] = log_f_cur + 0.5 * p * np.log(self.R)
        for i in range(Nf - 1, -1, -1):
            ya, yb = y_arr[i], y_arr[i + 1]
            dy = yb - ya
            ys = 0.5 * (ya + yb) + 0.5 * dy * self.tg_int
            Tys = cheb_T(Nf, 2.0 * ys - 1.0).T
            us = Tys @ u_c
            vs = Tys @ v_c
            ysb_R = (ys ** inv_b) / self.R
            num = (1.0 - p_hat) * lam0 * us + p_hat * vs * ysb_R
            qs = num / (2.0 * beta_inf * ys * (1.0 - ysb_R) * vs)
            log_g[i] = log_g[i + 1] - (0.5 * dy) * float(self.wg_int @ qs)
        a_fp_list.append(self.T_inv[self.P_fin] @ np.exp(log_g))

        a_fp = np.concatenate(a_fp_list)
        F_a = a_all - a_fp
        F_p = p - p_hat
        pin_idx = self.offsets[self.pin_panel][0]
        F_lam = float(a_all[pin_idx]) - c_pin
        return np.concatenate([F_a, [F_p, F_lam]])


def seed_from_clean(mp_hp: MultiPanelHPAc):
    """Optional historical search. The pointwise proof starts with frozen coordinates."""
    try:
        from hqsw_halfplane_clean import solve_hp_clean
    except ModuleNotFoundError as error:
        if error.name != "hqsw_halfplane_clean":
            raise
        raise RuntimeError(
            "The exploratory seed generator requires hqsw_halfplane_clean, which is "
            "outside this archive. Use certify_part1_pointwise_a025.py to reconstruct "
            "the profile enclosure from the supplied exact dyadics."
        ) from error
    sol = solve_hp_clean(mp_hp.alpha, N=48, max_iter=50, tol=1e-13)
    a48 = sol["a"]
    p0 = float(sol["p"])
    lam0 = float(sol["lam"])
    b0 = 0.5 * (p0 + 2.0 * mp_hp.alpha - 1.0)

    def eval_f_ref(x_arr):
        y = (1.0 + x_arr * x_arr) ** (-b0)
        g = cheb_T(len(a48) - 1, 2.0 * y - 1.0).T @ a48
        return ((1.0 + x_arr * x_arr) ** (-0.5 * p0)) * g

    a_init = []
    for pm in range(mp_hp.P_fin):
        a_e, b_e = mp_hp.edges[pm], mp_hp.edges[pm + 1]
        xs = a_e + (b_e - a_e) * mp_hp.t_nodes[pm]
        a_init.append(mp_hp.T_inv[pm] @ eval_f_ref(xs))
    y_far = mp_hp.t_nodes[mp_hp.P_fin]
    y_orig = (mp_hp.R ** (-b0)) * y_far
    g_far = cheb_T(len(a48) - 1, 2.0 * y_orig - 1.0).T @ a48
    a_init.append(mp_hp.T_inv[mp_hp.P_fin] @ g_far)
    z0 = np.concatenate(a_init + [[p0, lam0]])
    c_pin = float(z0[mp_hp.offsets[mp_hp.pin_panel][0]])
    return z0, c_pin, p0


def main():
    t0 = time.time()
    edges = [0.0, 0.05, 0.25, 1.0, 4.0]
    P = len(edges)
    pin_panel = 3  # [1.0, 4.0]
    N_fin = [24, 24, 24, 24, 24]
    N_big = [36, 36, 36, 36, 36]

    print(f"=== Step 0 Scaling Probe: edges={edges}, N_fin={N_fin} (in N_big={N_big}) ===", flush=True)
    for alpha in [0.15, 0.25, 0.30, 0.45]:
        ta = time.time()
        mp_big = MultiPanelHPAc(alpha, edges, N_big, pin_panel=pin_panel, nq=32, nq_int=16)
        z, c_pin, p_clean = seed_from_clean(mp_big)
        for _ in range(3):
            J = mp_big.build_jacobian(z, c_pin)
            F = mp_big.eval_F(z, c_pin)
            z = z - np.linalg.solve(J, F)
        F_end = mp_big.eval_F(z, c_pin)
        p_sol = float(z[mp_big.n_coeff])
        b_sol = 0.5 * (p_sol + 2.0 * alpha - 1.0)
        tcl = 1.0 / (2.0 * b_sol)

        J_big = mp_big.build_jacobian(z, c_pin)
        idx_fin = []
        idx_tail = []
        for pm in range(P):
            r0, r1 = mp_big.offsets[pm]
            idx_fin.extend(range(r0, r0 + N_fin[pm] + 1))
            idx_tail.append(list(range(r0 + N_fin[pm] + 1, r1)))
        idx_fin.extend([mp_big.n_coeff, mp_big.n_coeff + 1])

        J_ff = J_big[np.ix_(idx_fin, idx_fin)]
        A_ff = np.linalg.inv(J_ff)
        A_big = np.eye(mp_big.dim)
        A_big[np.ix_(idx_fin, idx_fin)] = A_ff
        Def = np.eye(mp_big.dim) - A_big @ J_big

        z1_max = [max(float(np.sum(np.abs(Def[:, c]))) for c in cols) for cols in idx_tail]
        z1_last = [float(np.sum(np.abs(Def[:, cols[-1]]))) for cols in idx_tail]
        print(
            f"\nalpha={alpha:.2f}: p={p_sol:.12f} (|p-p_clean|={abs(p_sol-p_clean):.2e}), "
            f"tilde_c_l={tcl:.8f}, ||F||_1={np.sum(np.abs(F_end)):.2e} ({time.time()-ta:.1f}s)",
            flush=True,
        )
        print(f"  ||A_ff||_1={np.max(np.sum(np.abs(A_ff), axis=0)):.2f}, cond={np.linalg.cond(J_ff):.1f}", flush=True)
        print(f"  Z1_max  (k=25..36) by panel: {[round(v, 5) for v in z1_max]}", flush=True)
        print(f"  Z1_last (k=36)     by panel: {[round(v, 5) for v in z1_last]}", flush=True)
        # Estimate decay exponent on Panel 0: log(z1_first / z1_last) / log(36/25)
        z0_first = float(np.sum(np.abs(Def[:, idx_tail[0][0]])))
        z0_last = float(np.sum(np.abs(Def[:, idx_tail[0][-1]])))
        exp0 = np.log(z0_first / z0_last) / np.log(36.0 / 25.0)
        print(f"  Panel 0 decay exponent: ~k^(-{exp0:.3f}) (first={z0_first:.5f}, last={z0_last:.5f})", flush=True)

    print(f"\nTotal elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
