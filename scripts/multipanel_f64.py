#!/usr/bin/env python3
"""
Fast float64 prototype of the multi-panel physical-x + far-field y_far
fixed-point map for the HQSW half-plane 1D focusing profile at alpha = 0.25.

Purpose:
  1. Verify exact agreement of p, beta_inf, tilde_c_l with step1_hp_newton.json.
  2. Measure heuristic unweighted ell^1(N_0) Z_1 tail column norms per panel
     (Panel 1 [0, X1], interior panels, and far-field panel [X_max, inf)).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.special import roots_jacobi, roots_legendre, gamma as Gamma


def c0_const(alpha: float) -> float:
    return (2.0 ** (2.0 * alpha - 1.0)) * Gamma(1.0 + alpha) / (np.pi * Gamma(1.0 - alpha))


def C_hp_const(alpha: float) -> float:
    return c0_const(alpha) / alpha


def cheb_T(K: int, u: np.ndarray) -> np.ndarray:
    """Return (K+1, len(u)) array of T_k(u)."""
    u = np.asarray(u, dtype=float)
    res = np.empty((K + 1, u.size), dtype=float)
    res[0] = 1.0
    if K >= 1:
        res[1] = u
        for k in range(2, K + 1):
            res[k] = 2.0 * u * res[k - 1] - res[k - 2]
    return res


def lobatto_01(N: int) -> np.ndarray:
    i = np.arange(N + 1)
    return 0.5 * (1.0 - np.cos(np.pi * i / N))


def dct_lobatto_mat(N: int) -> np.ndarray:
    """Matrix T_inv mapping nodal values at lobatto_01(N) to shifted Chebyshev coeffs a_0..a_N."""
    # y_i = (1 - cos(pi*i/N))/2 => u_i = 2*y_i - 1 = -cos(pi*i/N)
    # T_k(u_i) = (-1)^k cos(pi*i*k/N)
    j = np.arange(N + 1)
    w = np.ones(N + 1)
    w[0] = 0.5
    w[N] = 0.5
    sgn = (-1.0) ** j
    Cmat = np.cos(np.outer(j, j) * np.pi / N)
    M = (2.0 / N) * (w * sgn)[:, None] * Cmat * w[None, :]
    return M


class MultiPanelHP:
    def __init__(self, alpha: float, edges: list[float], N_list: list[int], nq: int = 48, nq_int: int = 16):
        """
        edges = [0.0, X1, X2, ..., X_max] (len P, so P-1 finite panels + 1 far-field panel).
        N_list = [N_1, ..., N_{P-1}, N_far] (len P).
        """
        assert edges[0] == 0.0
        assert len(N_list) == len(edges)
        self.alpha = float(alpha)
        self.edges = [float(x) for x in edges]
        self.X_max = self.edges[-1]
        self.R = 1.0 + self.X_max ** 2
        self.P_fin = len(edges) - 1
        self.P = len(edges)
        self.N_list = list(N_list)
        self.nq = nq
        self.nq_int = nq_int

        self.c0a = c0_const(self.alpha)
        self.C_hp = C_hp_const(self.alpha)

        self.t_nodes = [lobatto_01(N) for N in self.N_list]
        self.T_inv = [dct_lobatto_mat(N) for N in self.N_list]

        # Offsets in flattened coefficient vector
        self.offsets = []
        off = 0
        for N in self.N_list:
            self.offsets.append((off, off + N + 1))
            off += N + 1
        self.n_coeff = off
        self.dim = off + 2  # + p, lam0

        # Quadrature rules on [-1, 1]
        self.tg, self.wg = roots_legendre(nq)
        self.tg_int, self.wg_int = roots_legendre(nq_int)
        # (1 - t)^(-2*alpha) on [-1, 1]
        self.ts_r, self.ws_r = roots_jacobi(nq, -2.0 * self.alpha, 0.0)
        # (1 + t)^(-2*alpha) on [-1, 1]
        self.ts_l, self.ws_l = roots_jacobi(nq, 0.0, -2.0 * self.alpha)

    def _int_panel_finite(self, m: int, x: float) -> np.ndarray:
        """
        Compute row vector of length N_m+1 giving
          I_m(x; e_k) = int_{a}^{b} K(x, xi) * xi * T*_k((xi-a)/(b-a)) dxi
        where for x > 0: K(x, xi) = |x-xi|^(-2a) - (x+xi)^(-2a)
        and for x == 0: we return int_a^b xi^(-2a) T*_k((xi-a)/(b-a)) dxi  (for U'(0)!).
        """
        a = self.edges[m]
        b = self.edges[m + 1]
        h = b - a
        Nm = self.N_list[m]
        two_a = 2.0 * self.alpha

        if x == 0.0:
            if a == 0.0:
                # xi = b * (1 + t)/2, weight (1+t)^(-2a)
                xi = 0.5 * b * (1.0 + self.ts_l)
                u = self.ts_l  # 2*(xi/b) - 1 = t
                fac = (0.5 * b) ** (1.0 - two_a)
                return fac * (cheb_T(Nm, u) @ self.ws_l)
            else:
                xi = 0.5 * (a + b) + 0.5 * h * self.tg
                u = self.tg
                return (0.5 * h) * (cheb_T(Nm, u) @ (self.wg * (xi ** (-two_a))))

        # x > 0:
        if x <= a:
            if x == a:
                # Singularity at left endpoint xi = a: (xi - a)^(-2a)
                xi = a + 0.5 * h * (1.0 + self.ts_l)
                u = self.ts_l
                s1 = ((0.5 * h) ** (1.0 - two_a)) * (cheb_T(Nm, u) @ (self.ws_l * xi))
                xi_g = 0.5 * (a + b) + 0.5 * h * self.tg
                s2 = (0.5 * h) * (cheb_T(Nm, self.tg) @ (self.wg * xi_g * ((x + xi_g) ** (-two_a))))
                return s1 - s2
            else:
                # Smooth if x < a (split near a if close)
                xi = 0.5 * (a + b) + 0.5 * h * self.tg
                kern = ((xi - x) ** (-two_a)) - ((x + xi) ** (-two_a))
                return (0.5 * h) * (cheb_T(Nm, self.tg) @ (self.wg * xi * kern))
        elif x >= b:
            if x == b:
                # Singularity at right endpoint xi = b: (b - xi)^(-2a)
                xi = a + 0.5 * h * (1.0 + self.ts_r)
                u = self.ts_r
                s1 = ((0.5 * h) ** (1.0 - two_a)) * (cheb_T(Nm, u) @ (self.ws_r * xi))
                xi_g = 0.5 * (a + b) + 0.5 * h * self.tg
                s2 = (0.5 * h) * (cheb_T(Nm, self.tg) @ (self.wg * xi_g * ((x + xi_g) ** (-two_a))))
                return s1 - s2
            else:
                xi = 0.5 * (a + b) + 0.5 * h * self.tg
                kern = ((x - xi) ** (-two_a)) - ((x + xi) ** (-two_a))
                return (0.5 * h) * (cheb_T(Nm, self.tg) @ (self.wg * xi * kern))
        else:
            # Interior x in (a, b): split into [a, x] and [x, b]
            h1 = x - a
            xi1 = a + 0.5 * h1 * (1.0 + self.ts_r)
            u1 = 2.0 * (xi1 - a) / h - 1.0
            s1_sing = ((0.5 * h1) ** (1.0 - two_a)) * (cheb_T(Nm, u1) @ (self.ws_r * xi1))

            h2 = b - x
            xi2 = x + 0.5 * h2 * (1.0 + self.ts_l)
            u2 = 2.0 * (xi2 - a) / h - 1.0
            s2_sing = ((0.5 * h2) ** (1.0 - two_a)) * (cheb_T(Nm, u2) @ (self.ws_l * xi2))

            # Smooth image term -(x + xi)^(-2a) on [a, b]
            xi_g = 0.5 * (a + b) + 0.5 * h * self.tg
            s_img = (0.5 * h) * (cheb_T(Nm, self.tg) @ (self.wg * xi_g * ((x + xi_g) ** (-two_a))))
            return s1_sing + s2_sing - s_img

    def _int_panel_far(self, x: float, p: float) -> np.ndarray:
        """
        Far-field panel [X_max, inf) with y = ((1+xi^2)/R)^(-beta_inf) in [0, 1],
        f(xi) = (1+xi^2)^(-p/2) * sum_k a_k T*_k(y).
        Returns row vector of length N_far + 1 for:
          - if x == 0: int_{X_max}^inf xi^(-2a) (1+xi^2)^(-p/2) T*_k(y(xi)) dxi
          - if x > 0:  int_{X_max}^inf (|x-xi|^(-2a) - (x+xi)^(-2a)) xi (1+xi^2)^(-p/2) T*_k(y(xi)) dxi
        """
        Nf = self.N_list[-1]
        two_a = 2.0 * self.alpha
        beta_inf = 0.5 * (p + two_a - 1.0)
        inv_b = 1.0 / beta_inf
        R = self.R
        R_mb = R ** (-beta_inf)

        # Change of variable: 1 + xi^2 = R * y^(-1/b), xi = sqrt(R * y^(-1/b) - 1) = sqrt(R) * y^(-1/(2b)) * sqrt(1 - y^(1/b)/R)
        # xi dxi = -R / (2*b) * y^(-1 - 1/b) dy
        # (1+xi^2)^(-p/2) * xi^(-2a-1) * (xi dxi) = R^(-p/2 - a - 1/2 + 1) / (2*b) * y^((p+2a+1-2)/(2b) - 1) * (1 - y^(1/b)/R)^(-a-1/2) dy
        # Exponent of y is IDENTICALLY ZERO! Exponent of R is (1 - p - 2a)/2 = -beta_inf!
        if x == 0.0:
            y = 0.5 * (1.0 + self.tg)
            yb_R = (y ** inv_b) / R
            fac = 0.5 * (R_mb / (2.0 * beta_inf))
            wt = self.wg * ((1.0 - yb_R) ** (-self.alpha - 0.5))
            return fac * (cheb_T(Nf, self.tg) @ wt)

        # For x > 0:
        # xi * (1+xi^2)^(-p/2) dxi = R^(1 - p/2) / (2*b) * y^(p/(2b) - 1 - 1/b) dy
        # Note p/(2b) - 1 - 1/b = (p - 2b - 2)/(2b) = -(1 + 2a)/(2b)!
        # Let's check: p - 2b = 1 - 2a, so p - 2b - 2 = -1 - 2a! YES!
        # And as y -> 0 (xi -> inf): (|x-xi|^(-2a) - (x+xi)^(-2a)) ~ 4*a*x * xi^(-2a-1)
        # = 4*a*x * R^(-a-1/2) * y^((1+2a)/(2b)) * (1 - y^(1/b)/R)^(-a-1/2),
        # which cancels y^(-(1+2a)/(2b)) IDENTICALLY!
        if x <= self.X_max:
            if x == self.X_max:
                # Singularity at y = 1 (xi = X_max):
                # Split [0, 1] into [0, 0.5] (smooth) and [0.5, 1] (singularity at y=1)
                # On [0, 0.5]: use r = x / xi
                y1 = 0.25 * (1.0 + self.tg)
                yb_R1 = (y1 ** inv_b) / R
                om1 = 1.0 - yb_R1
                r1 = x * (y1 ** (0.5 * inv_b)) / np.sqrt(R * om1)
                diff1 = ((1.0 + r1) ** (-two_a)) * np.expm1(two_a * (np.log1p(r1) - np.log1p(-r1))) / r1
                # Note: (xi-x)^(-2a) - (xi+x)^(-2a) = xi^(-2a) * ((1-r)^(-2a) - (1+r)^(-2a)) = xi^(-2a) * r * diff1
                # = x * xi^(-2a-1) * diff1
                fac1 = 0.25 * x * (R_mb / (2.0 * beta_inf))
                I1 = fac1 * (cheb_T(Nf, 2.0 * y1 - 1.0) @ (self.wg * (om1 ** (-self.alpha - 0.5)) * diff1))

                # On [0.5, 1]: y = 0.5 + 0.25*(1 + t_s_r), 1 - y = 0.25*(1 - t_s_r)
                h2 = 0.5
                yp_exp = -(1.0 + two_a) * inv_b / 2.0
                y2 = 0.5 + 0.5 * h2 * (1.0 + self.ts_r)
                omy2 = 0.5 * h2 * (1.0 - self.ts_r)
                xi2 = np.sqrt(R * (y2 ** (-inv_b)) - 1.0)
                # xi2 - x = (xi2^2 - x^2)/(xi2 + x) = R*(y2^(-1/b) - 1)/(xi2 + x)
                #         = R * y2^(-1/b) * (1 - y2^(1/b)) / (xi2 + x)
                num_diff = -np.expm1(np.log1p(-omy2) * inv_b)
                scale_sing = (xi2 + x) * (y2 ** inv_b) * (omy2 / num_diff) / R
                fac2s = ((0.5 * h2) ** (1.0 - two_a)) * (R ** (1.0 - 0.5 * p)) / (2.0 * beta_inf)
                I2s = fac2s * (cheb_T(Nf, 2.0 * y2 - 1.0) @ (self.ws_r * (y2 ** yp_exp) * (scale_sing ** two_a)))

                y2g = 0.5 + 0.5 * h2 * (1.0 + self.tg)
                xi2g = np.sqrt(R * (y2g ** (-inv_b)) - 1.0)
                fac2g = (0.5 * h2) * (R ** (1.0 - 0.5 * p)) / (2.0 * beta_inf)
                I2g = fac2g * (cheb_T(Nf, 2.0 * y2g - 1.0) @ (self.wg * (y2g ** yp_exp) * ((xi2g + x) ** (-two_a))))
                return I1 + I2s - I2g
            else:
                # x < X_max: smooth on [0, 1]! Use r = x / xi form so y=0 is completely smooth!
                y = 0.5 * (1.0 + self.tg)
                yb_R = (y ** inv_b) / R
                om = 1.0 - yb_R
                r = x * (y ** (0.5 * inv_b)) / np.sqrt(R * om)
                diff = ((1.0 + r) ** (-two_a)) * np.expm1(two_a * (np.log1p(r) - np.log1p(-r))) / r
                fac = 0.5 * x * (R_mb / (2.0 * beta_inf))
                return fac * (cheb_T(Nf, self.tg) @ (self.wg * (om ** (-self.alpha - 0.5)) * diff))
        else:
            # x > X_max: y_x = ((1+x^2)/R)^(-beta_inf) in (0, 1)
            yx = ((1.0 + x * x) / R) ** (-beta_inf)
            yp_exp = -(1.0 + two_a) * inv_b / 2.0
            pref = (R ** (1.0 - 0.5 * p)) / (2.0 * beta_inf)

            # Part A: y in [0, yx/2] (smooth, use r = x/xi form)
            hA = 0.5 * yx
            yA = 0.5 * hA * (1.0 + self.tg)
            yb_RA = (yA ** inv_b) / R
            omA = 1.0 - yb_RA
            rA = x * (yA ** (0.5 * inv_b)) / np.sqrt(R * omA)
            diffA = ((1.0 + rA) ** (-two_a)) * np.expm1(two_a * (np.log1p(rA) - np.log1p(-rA))) / rA
            IA = (0.5 * hA) * x * (R_mb / (2.0 * beta_inf)) * (
                cheb_T(Nf, 2.0 * yA - 1.0) @ (self.wg * (omA ** (-self.alpha - 0.5)) * diffA)
            )

            # Part B: y in [yx/2, yx] (singularity at right endpoint y = yx, xi > x)
            hB = 0.5 * yx
            yB = 0.5 * yx + 0.5 * hB * (1.0 + self.ts_r)
            dyB = 0.5 * hB * (1.0 - self.ts_r)  # yx - yB
            xiB = np.sqrt(R * (yB ** (-inv_b)) - 1.0)
            # xiB^2 - x^2 = R * (yB^(-1/b) - yx^(-1/b)) = R * yB^(-1/b) * (1 - (yB/yx)^(1/b))
            numB = -np.expm1(np.log1p(-dyB / yx) * inv_b)
            scaleB = (xiB + x) * (yB ** inv_b) * (dyB / numB) / R
            IBs = ((0.5 * hB) ** (1.0 - two_a)) * pref * (
                cheb_T(Nf, 2.0 * yB - 1.0) @ (self.ws_r * (yB ** yp_exp) * (scaleB ** two_a))
            )
            yBg = 0.5 * yx + 0.5 * hB * (1.0 + self.tg)
            xiBg = np.sqrt(R * (yBg ** (-inv_b)) - 1.0)
            IBg = (0.5 * hB) * pref * (
                cheb_T(Nf, 2.0 * yBg - 1.0) @ (self.wg * (yBg ** yp_exp) * ((xiBg + x) ** (-two_a)))
            )

            # Part C: y in [yx, 1] (singularity at left endpoint y = yx, xi < x)
            hC = 1.0 - yx
            yC = yx + 0.5 * hC * (1.0 + self.ts_l)
            dyC = 0.5 * hC * (1.0 + self.ts_l)  # yC - yx
            xiC = np.sqrt(R * (yC ** (-inv_b)) - 1.0)
            # x^2 - xiC^2 = R * (yx^(-1/b) - yC^(-1/b)) = R * yx^(-1/b) * (1 - (yx/yC)^(1/b))
            numC = -np.expm1(-np.log1p(dyC / yx) * inv_b)
            scaleC = (x + xiC) * (yx ** inv_b) * (dyC / numC) / R
            ICs = ((0.5 * hC) ** (1.0 - two_a)) * pref * (
                cheb_T(Nf, 2.0 * yC - 1.0) @ (self.ws_l * (yC ** yp_exp) * (scaleC ** two_a))
            )
            yCg = yx + 0.5 * hC * (1.0 + self.tg)
            xiCg = np.sqrt(R * (yCg ** (-inv_b)) - 1.0)
            ICg = (0.5 * hC) * pref * (
                cheb_T(Nf, 2.0 * yCg - 1.0) @ (self.wg * (yCg ** yp_exp) * ((x + xiCg) ** (-two_a)))
            )

            return IA + (IBs - IBg) + (ICs - ICg)

    def build_M(self, p: float) -> np.ndarray:
        """
        Build full operator matrix M of shape (n_coeff, n_coeff) mapping
        all panel Chebyshev coeffs -> nodal values of u(x) = U(x)/x at all panel Lobatto nodes.
        """
        beta_inf = 0.5 * (p + 2.0 * self.alpha - 1.0)
        inv_b = 1.0 / beta_inf
        M = np.zeros((self.n_coeff, self.n_coeff))

        for pm in range(self.P):
            r0, r1 = self.offsets[pm]
            t_arr = self.t_nodes[pm]
            for i, ti in enumerate(t_arr):
                row = r0 + i
                if pm < self.P_fin:
                    a, b = self.edges[pm], self.edges[pm + 1]
                    xi = a + (b - a) * ti
                    is_inf = False
                else:
                    if ti == 0.0:
                        # x = inf => u(inf) = 0
                        continue
                    xi = np.sqrt(self.R * (ti ** (-inv_b)) - 1.0)
                    is_inf = False

                if xi == 0.0:
                    pref = -4.0 * self.c0a
                else:
                    pref = -self.C_hp / xi

                for qm in range(self.P_fin):
                    c0, c1 = self.offsets[qm]
                    M[row, c0:c1] = pref * self._int_panel_finite(qm, xi)
                c0, c1 = self.offsets[self.P_fin]
                M[row, c0:c1] = pref * self._int_panel_far(xi, p)

        return M

    def eval_F(self, z: np.ndarray, c_pin: float, M_cached=None) -> np.ndarray:
        """
        Evaluate F(a, p, lam0) = 0 on R^{n_coeff + 2}.
        Scale-pinning: a^{(0)}_0 - c_pin = 0 (ZERO tail coupling!).
        """
        a_all = z[:self.n_coeff]
        p = float(z[self.n_coeff])
        lam0 = float(z[self.n_coeff + 1])
        beta_inf = 0.5 * (p + 2.0 * self.alpha - 1.0)
        inv_b = 1.0 / beta_inf

        M = self.build_M(p) if M_cached is None else M_cached
        u_all = M @ a_all

        # U'(0) is at panel 0, node 0 (x = 0)
        Up0 = float(u_all[0])
        c_l_hat = 1.0 - lam0 * Up0
        p_hat = -lam0 * Up0 / c_l_hat

        V_all = 1.0 + lam0 * (u_all - Up0)

        # Integrate q_phys(s) = lam0*(u(s) - Up0) / (s * V(s)) across finite panels 0..P_fin-1
        a_fp_list = []
        log_f_cur = 0.0  # log f(0) = 0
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
            f_panel = np.exp(log_f_panel)
            a_fp_list.append(self.T_inv[pm] @ f_panel)

        # Far-field panel P_fin: y in [0, 1], g_far(1) = R^(p/2) * f(X_max)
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
        g_far = np.exp(log_g)
        a_fp_list.append(self.T_inv[self.P_fin] @ g_far)

        a_fp = np.concatenate(a_fp_list)
        F_a = a_all - a_fp
        F_p = p - p_hat
        F_lam = float(a_all[0]) - c_pin
        return np.concatenate([F_a, [F_p, F_lam]])

    def build_jacobian(self, z: np.ndarray, c_pin: float) -> np.ndarray:
        p = float(z[self.n_coeff])
        M_base = self.build_M(p)
        J = np.zeros((self.dim, self.dim))
        eps = 1e-7
        for k in range(self.n_coeff):
            dz = np.zeros(self.dim)
            dz[k] = eps
            fp = self.eval_F(z + dz, c_pin, M_cached=M_base)
            fm = self.eval_F(z - dz, c_pin, M_cached=M_base)
            J[:, k] = (fp - fm) / (2.0 * eps)
        # p column
        dz = np.zeros(self.dim)
        dz[self.n_coeff] = eps
        fp = self.eval_F(z + dz, c_pin, M_cached=None)
        fm = self.eval_F(z - dz, c_pin, M_cached=None)
        J[:, self.n_coeff] = (fp - fm) / (2.0 * eps)
        # lam0 column
        dz = np.zeros(self.dim)
        dz[self.n_coeff + 1] = eps
        fp = self.eval_F(z + dz, c_pin, M_cached=M_base)
        fm = self.eval_F(z - dz, c_pin, M_cached=M_base)
        J[:, self.n_coeff + 1] = (fp - fm) / (2.0 * eps)
        return J


def seed_from_step1(mp_hp: MultiPanelHP):
    """Initialize multi-panel vector from step1_hp_newton.json (heuristic seed)."""
    import json
    with open(Path(__file__).resolve().parent / "step1_hp_newton.json") as fh:
        d = json.load(fh)["results"]["96"]
    a96 = np.array([float(s) for s in d["a_str"]])
    p0 = float(d["p_str"])
    lam0 = float(d["lam0_str"])
    b0 = 0.5 * (p0 + 2.0 * mp_hp.alpha - 1.0)

    def eval_f_ref(x_arr):
        y = (1.0 + x_arr * x_arr) ** (-b0)
        g = cheb_T(len(a96) - 1, 2.0 * y - 1.0).T @ a96
        return ((1.0 + x_arr * x_arr) ** (-0.5 * p0)) * g

    a_init = []
    for pm in range(mp_hp.P_fin):
        a_e, b_e = mp_hp.edges[pm], mp_hp.edges[pm + 1]
        xs = a_e + (b_e - a_e) * mp_hp.t_nodes[pm]
        a_init.append(mp_hp.T_inv[pm] @ eval_f_ref(xs))

    # Far panel: y_far in [0, 1] -> y_orig = R^(-b0) * y_far
    y_far = mp_hp.t_nodes[mp_hp.P_fin]
    y_orig = (mp_hp.R ** (-b0)) * y_far
    g_far = cheb_T(len(a96) - 1, 2.0 * y_orig - 1.0).T @ a96
    a_init.append(mp_hp.T_inv[mp_hp.P_fin] @ g_far)

    z0 = np.concatenate(a_init + [[p0, lam0]])
    c_pin = float(z0[0])
    return z0, c_pin


def main():
    t0 = time.time()
    edges = [0.0, 1.0, 4.0]
    # Test N_fin inside N_big to measure Z_1 tail column norms per panel!
    N_fin = [24, 24, 24]
    N_big = [36, 36, 36]

    print(f"=== Multi-panel physical-x prototype: alpha=0.25, edges={edges}, N_big={N_big} ===", flush=True)
    mp_big = MultiPanelHP(0.25, edges, N_big, nq=48, nq_int=16)
    z, c_pin = seed_from_step1(mp_big)

    F0 = mp_big.eval_F(z, c_pin)
    print(f"  Initial seed residual: ||F||_1 = {np.sum(np.abs(F0)):.3e}, ||F||_inf = {np.max(np.abs(F0)):.3e}", flush=True)

    # 3 Newton iterations
    for it in range(3):
        J = mp_big.build_jacobian(z, c_pin)
        F = mp_big.eval_F(z, c_pin)
        dz = np.linalg.solve(J, F)
        z = z - dz
        F_new = mp_big.eval_F(z, c_pin)
        print(
            f"  Newton it={it+1}: ||F||_1={np.sum(np.abs(F_new)):.3e}, p={z[mp_big.n_coeff]:.15f}, lam0={z[mp_big.n_coeff+1]:.12f}",
            flush=True,
        )

    # Print last coeffs per panel
    for pm in range(mp_big.P):
        r0, r1 = mp_big.offsets[pm]
        ap = z[r0:r1]
        print(f"  Panel {pm}: |a_N|={abs(ap[-1]):.3e}, |a_{N_fin[pm]}|={abs(ap[N_fin[pm]]):.3e}", flush=True)

    # Compute Z_1 defect per panel in unweighted ell^1 (s=0) and weighted ell^1_s (s=1,2)
    J_big = mp_big.build_jacobian(z, c_pin)
    idx_fin = []
    idx_tail_by_panel = []
    for pm in range(mp_big.P):
        r0, r1 = mp_big.offsets[pm]
        idx_fin.extend(range(r0, r0 + N_fin[pm] + 1))
        idx_tail_by_panel.append(list(range(r0 + N_fin[pm] + 1, r1)))
    idx_fin.extend([mp_big.n_coeff, mp_big.n_coeff + 1])

    J_ff = J_big[np.ix_(idx_fin, idx_fin)]
    A_ff = np.linalg.inv(J_ff)
    A_big = np.eye(mp_big.dim)
    A_big[np.ix_(idx_fin, idx_fin)] = A_ff
    Def = np.eye(mp_big.dim) - A_big @ J_big

    print(f"\n  cond(J_ff) = {np.linalg.cond(J_ff):.2f}, ||A_ff||_1 = {np.max(np.sum(np.abs(A_ff), axis=0)):.3f}", flush=True)
    for pm in range(mp_big.P):
        cols = idx_tail_by_panel[pm]
        norms_s0 = [float(np.sum(np.abs(Def[:, c]))) for c in cols]
        print(
            f"  Panel {pm} tail (k={N_fin[pm]+1}..{N_big[pm]}): "
            f"unweighted l1 Z_1 first={norms_s0[0]:.5f}, max={max(norms_s0):.5f}, last={norms_s0[-1]:.5f}",
            flush=True,
        )
    print(f"Elapsed: {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
