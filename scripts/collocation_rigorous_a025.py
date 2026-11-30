#!/usr/bin/env python3
"""
Corrected alpha = 1/4 collocation map, evaluated in 60-digit mpmath interval arithmetic.

Differences from `MultiPanelCapIV.eval_F_and_J_iv` in certify_part1_pointwise_a025.py:

1. The nodal velocity matrix M is the rigorous Arb enclosure from rigorous_kernels_a025.py
   (loaded, not recomputed with the old 80-point rules), and the p-dependence of M is not
   approximated: the p column uses separate rigorous builds of M at p +- h.
2. The map is defined with the exact step integrals of the interpolated integrand.  Each
   step integral is evaluated with the composite Gauss-Legendre rule of rigorous_steps_a025
   plus a rigorous remainder pad (replacing the eps_q = 1e-45 pad, which had no derivation).
3. The far-panel p-hat term p_hat y^g / (R denom) is integrated in closed form,
   int_{y_i}^{y_{i+1}} = -(1/2) [log(1 - y^g / R)] (since g beta = 1).
4. At the removable singularities (1/x at x = 0 on panel 0, 1/y at y = 0 on the far
   panel) the per-mode integrands use T_c - T_c(-1): on every step of panel 0, and on far
   step 0.  This is exact: for every column the interpolant of delta-u takes the nodal value
   M[node 0][col] at that endpoint, which the old code subtracted (panel 0: the m0 term,
   which now vanishes because the c = 0 mode drops out) or which is 0 (far panel).  It makes
   every per-mode integrand analytic, so that its remainder can be bounded.
5. V_min is a rigorous lower bound of the interpolant p_V on each panel (range enclosure on
   512 subintervals), not the minimum over quadrature nodes.

What this map is: the collocation map with exact step integrals.  It is NOT the operator of
the paper (the Chebyshev projection of the exact ODE solution with exact u); the difference
(interpolation of u between nodes, interpolation versus projection of the output, and the
truncated tail) is not bounded here.  See the certificate's `gaps` list.
"""
from __future__ import annotations

import sys
from pathlib import Path

from mpmath import iv, mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certify_part1_pointwise_a025 import (  # noqa: E402
    MultiPanelCapIV, iv_cheb_T_vec_nowrap, iv_matvec,
)
from hqsw_interval import lo  # noqa: E402
import rigorous_steps_a025 as RS  # noqa: E402
from flint import arb, ctx  # noqa: E402


def _exact_mpf(me):
    """Exact mpf from an Arb (mantissa, exponent): built at a working precision that holds
    the whole mantissa, so no rounding happens (iv.mpf then keeps the endpoint exactly)."""
    from mpmath import mpf
    man, exp = int(me[0]), int(me[1])
    with mp.workprec(max(64, abs(man).bit_length() + 8)):
        return mpf((man, exp))


def arb2iv(v):
    """arb ball -> mpmath iv.mpf containing it (exact dyadic endpoints, no rounding)."""
    assert v.is_finite(), "non-finite ball"
    return iv.mpf([_exact_mpf(v.lower().mid().man_exp()), _exact_mpf(v.upper().mid().man_exp())])


def sym_pad(b):
    """[-b, b] as iv for an arb upper bound b >= 0 (exact endpoints)."""
    assert b.is_finite(), "non-finite pad"
    v = _exact_mpf(b.upper().mid().man_exp())
    return iv.mpf([-v, v])


class RigorousCollocationIV(MultiPanelCapIV):
    def __init__(self, edges_frac, N_list, pin_panel=3, dps=60, arb_prec=256):
        super().__init__(edges_frac, N_list, pin_panel=pin_panel, nq=80, nq_int=24, dps=dps)
        ctx.prec = arb_prec
        self.rules = RS.StepRules(self.N_list, self.P_fin)
        self.rule_iv = []
        for pm in range(self.P):
            per = []
            for i in range(self.N_list[pm]):
                per.append([(arb2iv(x), arb2iv(w)) for x, w in self.rules.nodes(pm, i)])
            self.rule_iv.append(per)
        self.y_far_arb = [RS.StepRules.lob(self.N_list[-1], i) for i in range(self.N_list[-1] + 1)]

    # -------------------------------------------------------------- helpers
    def M_from_rows(self, rows_iv):
        assert len(rows_iv) == self.n_coeff and all(len(r) == self.n_coeff for r in rows_iv)
        return rows_iv

    def _Lambda(self, i, inv_b):
        """int_{y_i}^{y_{i+1}} (y^g/R)/(2 beta y (1 - y^g/R)) dy = -(1/2)[log(1 - y^g/R)]."""
        ya, yb = self.t_nodes[self.P_fin][i], self.t_nodes[self.P_fin][i + 1]
        la = iv.mpf(0) if i == 0 else iv.log(1 - (ya ** inv_b) / self.R)
        lb = iv.log(1 - (yb ** inv_b) / self.R)
        return -(lb - la) / 2

    def _pads(self, pm, u_c, v_c, Up0, lam0, p, c_l, want_J):
        """Per-step remainder pads (iv intervals) for panel pm."""
        ua = [RS.iv2arb(c) for c in u_c]
        va = [RS.iv2arb(c) for c in v_c]
        U0a, l0a, pa, cla = RS.iv2arb(Up0), RS.iv2arb(lam0), RS.iv2arb(p), RS.iv2arb(c_l)
        out = []
        for i in range(self.N_list[pm]):
            if pm < self.P_fin:
                a_e, b_e = RS.iv2arb(self.edges[pm]), RS.iv2arb(self.edges[pm + 1])
                d = RS.finite_step_pads(pm, i, self.rules, ua, va, U0a, l0a, a_e, b_e - a_e,
                                        want_c=want_J)
            else:
                d = RS.far_step_pads(i, self.rules, ua, va, U0a, l0a, pa, cla, RS.iv2arb(self.R),
                                     want_c=want_J)
            out.append({k: ([sym_pad(x) for x in v] if isinstance(v, list) else sym_pad(v))
                        for k, v in d.items()})
        return out

    def V_lower_rig(self, v_c, n_sub=512):
        """Rigorous lower bound of p_V(t) = sum v_c T_c(2t-1) on [0, 1]."""
        va = [RS.iv2arb(c) for c in v_c]
        m = None
        for j in range(n_sub):
            t = arb(2 * j + 1, 1) / (2 * n_sub)         # ball covering [j/n, (j+1)/n]
            v = RS.clenshaw(va, 2 * t - 1).lower()
            m = v if (m is None or v < m) else m
        return arb2iv(m)

    # ------------------------------------------------------------ the map
    def eval_F_and_J_rig(self, z, c_pin, M_iv, F_only=False, pads=True):
        """F (and J without its p column) of the corrected collocation map.  The p column
        is filled by `p_column` from separate rigorous M builds at p +- h."""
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

        a_fp, f_fp_nodal, V_min_by_panel, pad_log = [], [], [], []
        log_f_cur = iv.mpf(0)
        dlog_cur_da = [iv.mpf(0)] * self.n_coeff
        dlog_cur_dlam = iv.mpf(0)
        J = None
        if not F_only:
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
            PADS = self._pads(pm, u_c, v_c, Up0, lam0, p, c_l_hat, want_J=not F_only) if pads else None
            if not F_only:
                V_min_by_panel.append(self.V_lower_rig(v_c))
            log_f_panel = [iv.mpf(0)] * (Nm + 1)
            log_f_panel[0] = log_f_cur
            step_c_rows, step_lam_vec = [], []
            for i in range(Nm):
                s_int = iv.mpf(0)
                s_lam = iv.mpf(0)
                s_c = [iv.mpf(0)] * (Nm + 1)
                for ts, w in self.rule_iv[pm][i]:
                    xs = a_e + h_e * ts
                    Tv = iv_cheb_T_vec_nowrap(Nm, 2 * ts - 1)
                    us = sum((u_c[c] * Tv[c] for c in range(Nm + 1)), iv.mpf(0))
                    vs = sum((v_c[c] * Tv[c] for c in range(Nm + 1)), iv.mpf(0))
                    wt = h_e * w
                    s_int += wt * (lam0 * (us - Up0) / (xs * vs))
                    if F_only:
                        continue
                    inv_xV2 = 1 / (xs * vs * vs)
                    s_lam += wt * ((us - Up0) * inv_xV2)
                    fac_u = wt * (lam0 * inv_xV2)
                    if pm == 0:
                        for c in range(Nm + 1):
                            s_c[c] += fac_u * (Tv[c] - (1 if c % 2 == 0 else -1))
                    else:
                        for c in range(Nm + 1):
                            s_c[c] += fac_u * Tv[c]
                if pads:
                    s_int += PADS[i]["int"]
                    if not F_only:
                        s_lam += PADS[i]["lam"]
                        s_c = [s + q for s, q in zip(s_c, PADS[i]["c"])]
                log_f_panel[i + 1] = log_f_panel[i] - s_int
                step_c_rows.append([-v for v in s_c])
                step_lam_vec.append(-s_lam)
            log_f_cur = log_f_panel[-1]
            f_panel = [iv.exp(lv) for lv in log_f_panel]
            f_fp_nodal.append(f_panel)
            a_fp.extend(iv_matvec(self.T_inv[pm], f_panel))
            if F_only:
                continue
            cum_c = [[iv.mpf(0)] * (Nm + 1) for _ in range(Nm + 1)]
            cum_lam = [iv.mpf(0)] * (Nm + 1)
            for i in range(Nm):
                cum_lam[i + 1] = cum_lam[i] + step_lam_vec[i]
                for c in range(Nm + 1):
                    cum_c[i + 1][c] = cum_c[i][c] + step_c_rows[i][c]
            L_nod = [[sum((cum_c[i][c] * self.T_inv[pm][c][j] for c in range(Nm + 1)), iv.mpf(0))
                      for j in range(Nm + 1)] for i in range(Nm + 1)]
            L_row_sums = [sum(row, iv.mpf(0)) for row in L_nod]
            W_mat = [[self.T_inv[pm][rk][i] * f_panel[i] for i in range(Nm + 1)] for rk in range(Nm + 1)]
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

        # ---------------------------------------------------------- far panel
        pm = self.P_fin
        r0, r1 = self.offsets[pm]
        Nf = self.N_list[pm]
        u_c = iv_matvec(self.T_inv[pm], u_all[r0:r1])
        v_c = iv_matvec(self.T_inv[pm], V_all[r0:r1])
        PADS = self._pads(pm, u_c, v_c, Up0, lam0, p, c_l_hat, want_J=not F_only) if pads else None
        if not F_only:
            V_min_by_panel.append(self.V_lower_rig(v_c))
        log_g = [iv.mpf(0)] * (Nf + 1)
        log_g[Nf] = log_f_cur + (p / 2) * iv.log(self.R)
        step_u_rows = [[iv.mpf(0)] * (Nf + 1) for _ in range(Nf)]
        step_u0_vec = [iv.mpf(0)] * Nf
        step_lam_vec = [iv.mpf(0)] * Nf
        d_phat_dlam = -Up0 / (c_l_hat * c_l_hat)
        for i in range(Nf - 1, -1, -1):
            s_int = iv.mpf(0)
            s_u = [iv.mpf(0)] * (Nf + 1)
            s_u0 = iv.mpf(0)
            s_lam = iv.mpf(0)
            for ys, w in self.rule_iv[pm][i]:
                Tv = iv_cheb_T_vec_nowrap(Nf, 2 * ys - 1)
                us = sum((u_c[c] * Tv[c] for c in range(Nf + 1)), iv.mpf(0))
                vs = sum((v_c[c] * Tv[c] for c in range(Nf + 1)), iv.mpf(0))
                ysb_R = (ys ** inv_b) / self.R
                denom = 2 * beta_inf * ys * (1 - ysb_R)
                wt = w / denom
                s_int += wt * (lam0 * us / (c_l_hat * vs))
                if F_only:
                    continue
                fac_u = wt * (lam0 / (vs * vs))
                if i == 0:
                    for c in range(Nf + 1):
                        s_u[c] += fac_u * (Tv[c] - (1 if c % 2 == 0 else -1))
                else:
                    for c in range(Nf + 1):
                        s_u[c] += fac_u * Tv[c]
                s_u0 += wt * (lam0 * lam0 * us * (vs + c_l_hat) / (c_l_hat * c_l_hat * vs * vs))
                d_cV_dlam = -Up0 * vs + c_l_hat * (us - Up0)
                s_lam += wt * ((us * c_l_hat * vs - lam0 * us * d_cV_dlam) / (c_l_hat * c_l_hat * vs * vs))
            Lam = self._Lambda(i, inv_b)
            s_int += p_hat * Lam
            if pads:
                s_int += PADS[i]["int"]
            if not F_only:
                s_u0 += -(lam0 / (c_l_hat * c_l_hat)) * Lam
                s_lam += d_phat_dlam * Lam
                if pads:
                    s_u0 += PADS[i]["u0"]
                    s_lam += PADS[i]["lam"]
                    s_u = [s + q for s, q in zip(s_u, PADS[i]["c"])]
            log_g[i] = log_g[i + 1] - s_int
            step_u_rows[i] = [-v for v in s_u]
            step_u0_vec[i] = -s_u0
            step_lam_vec[i] = -s_lam

        g_far = [iv.exp(lv) for lv in log_g]
        f_fp_nodal.append(g_far)
        a_fp.extend(iv_matvec(self.T_inv[pm], g_far))
        F = [a_all[i] - a_fp[i] for i in range(self.n_coeff)]
        F.append(p - p_hat)
        pin_idx = self.offsets[self.pin_panel][0]
        F.append(a_all[pin_idx] - c_pin)
        info = {"u_all": u_all, "Up0": Up0, "c_l_hat": c_l_hat, "p_hat": p_hat, "V_all": V_all,
                "V_min_by_panel": V_min_by_panel, "f_fp_nodal": f_fp_nodal, "a_fp": a_fp,
                "log_f_end": log_f_cur}
        if F_only:
            return F, None, info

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
        J[self.n_coeff][self.n_coeff + 1] = Up0 / (c_l_hat * c_l_hat)
        J[self.n_coeff + 1][pin_idx] = iv.mpf(1)
        return F, J, info

    def p_column(self, z, c_pin, M_plus, M_minus, p_plus, p_minus, pads=True):
        """Difference quotient (F(p+) - F(p-)) / (p+ - p-) with rigorous F at the exact p of each
        M build (p_plus, p_minus are intervals containing those decimals).  It encloses the
        quotient; its l^1 distance to dF/dp(p) is <= C2 h / 2 (h = (p+ - p-)/2, p = midpoint)
        if E6 holds with constant C2 on a ball of radius >= h; the caller adds that."""
        n = self.n_coeff
        zp = list(z)
        zm = list(z)
        zp[n] = p_plus
        zm[n] = p_minus
        Fp, _, _ = self.eval_F_and_J_rig(zp, c_pin, M_plus, F_only=True, pads=pads)
        Fm, _, _ = self.eval_F_and_J_rig(zm, c_pin, M_minus, F_only=True, pads=pads)
        den = p_plus - p_minus
        return [(a - b) / den for a, b in zip(Fp, Fm)], Fp, Fm
