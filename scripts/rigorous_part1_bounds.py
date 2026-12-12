#!/usr/bin/env python3
"""
Rigorous operator bounds for Steps 2, 3, and 4 of the HQSW alpha = 1/4 five-panel
self-similar profile certificate on unweighted ell^1(Idx):

  - Step 2 (E3 & E4):
      Exact Fubini projection of all 215 columns of DF(z_bar)|_{S x S} in J_mid +/- J_rad
      (with DualIV automatic differentiation for both the p and lam0 columns, complex
      Bernstein-ellipse + Cauchy p-disk quadrature remainders, and un-filtered closed-form
      trigonometric antiderivatives B_{q,r}^{+/-} +/- sqrt(pi)*||E_q||_{L^2}), plus all-column
      tailNorm_S(DF(z_bar) e_j) <= leak via ChebTail.fourier_tail_le and fourier_poincare_le.
  - Step 3 (E5):
      Cushion-free continuum all-k Z_1 across all 5 panels via polynomial-subtracted Bessel
      inequality enclosed by DualIV/BiDualIV Mean-Value and midpoint Taylor bounds, certified
      MVT trigonometric bin-hull tables on [0, pi], off-panel Fubini 1D Bessel projections,
      cancellation-free R_0(phi) representation on Panel 0, and contiguous real-box Darboux upper sums.
  - Step 4 (E6):
      Operator-derived BiDualIV second-derivative Lipschitz constant C_2 on closedBall(z_bar, r_max)
      covering all perturbation directions (a_0, ..., a_4, p, lam0) with exact fixed-eta and
      fixed-xi kernel bounds and analytic monotone endpoint bounds near 0.
"""
from __future__ import annotations

import math
import multiprocessing as mp_proc
import os
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from mpmath import iv, mp
from mpmath.libmp import from_int, mpi_add, mpi_mul
import numpy as np

_ZERO_MPI = (from_int(0), from_int(0))
_STEP2_SUB_WORKER_FN = None
_STEP3_P0_BOX_WORKER_FN = None


def _step2_pool_entry(idx: int):
    return _STEP2_SUB_WORKER_FN(idx)


def _step3_p0_pool_entry(idx: int):
    return _STEP3_P0_BOX_WORKER_FN(idx)

from rigorous_part1_velocity import (
    BiDualIV,
    DualIV,
    _build_gl_spectral_int_matrix,
    _diff_even_scalar_hi,
    _iv_mid_rad,
    bernstein_upper_half_boxes,
    bound_u_total_real_box_iv,
    c_cos,
    c_pow,
    c_sin,
    c_sqrt,
    cheb_T_vec_iv,
    eval_cheb_clenshaw_dual,
    eval_cheb_clenshaw_iv,
    eval_u_far_diff0_dual_p,
    eval_u_far_poly_dual_p,
    eval_u_total_iv,
    far_panel_basis_diff0_row_iv,
    far_panel_basis_row_iv,
    fin_panel_basis_row_dual,
    fin_panel_basis_row_iv,
    gl_rem_from_M,
    iv_gl_certified,
    joukowski_param,
)


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Trigonometric Antiderivatives B_{q,r}^{+/-}(vartheta)
# ---------------------------------------------------------------------------

_B_ANTIDERIV_TABLE_CACHE: dict[tuple, tuple[list[iv.mpf], list[list[tuple[int, iv.mpf]]]]] = {}


def _get_B_antideriv_table(p_cos_q: list[iv.mpf], r_max: int):
    key = (id(p_cos_q), len(p_cos_q), r_max, iv.prec)
    cached = _B_ANTIDERIV_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    Nov = len(p_cos_q) - 1
    max_m = Nov + r_max
    b0 = [iv.mpf(0)] * (r_max + 1)
    dense = [[iv.mpf(0)] * (max_m + 1) for _ in range(r_max + 1)]
    half = iv.mpf("0.5")
    inv_2m = [iv.mpf(0)] + [iv.mpf(1) / (2 * m) for m in range(1, max_m + 1)]
    for l, pl in enumerate(p_cos_q):
        if pl.a == 0 and pl.b == 0:
            continue
        for r in range(r_max + 1):
            m1 = l + r
            if m1 == 0:
                b0[r] += pl * half
            else:
                dense[r][m1] += pl * inv_2m[m1]
            m2 = abs(l - r)
            if m2 == 0:
                b0[r] += pl * half
            else:
                dense[r][m2] += pl * inv_2m[m2]
    sparse = [[(m, c) for m, c in enumerate(dense[r]) if m >= 1 and not (c.a == 0 and c.b == 0)] for r in range(r_max + 1)]
    res = (b0, sparse)
    _B_ANTIDERIV_TABLE_CACHE[key] = res
    return res


def eval_B_antideriv_iv(p_cos_q: list[iv.mpf], E_L2_q: iv.mpf, r_max: int,
                        eta: iv.mpf, from_zero: bool) -> list[iv.mpf]:
    """
    Rigorous enclosure of:
      - from_zero=True:   B_r^-(eta) = int_0^eta Phi_q(th) cos(r*th) dth  (r = 0..r_max)
      - from_zero=False:  B_r^+(eta) = int_eta^pi Phi_q(th) cos(r*th) dth (r = 0..r_max)
    using ALL modes l = 0..Nov of P_q(th) = sum_l p_{q,l} cos(l*th) plus exact Cauchy-Schwarz
    remainder |int E_q(th) cos(r*th) dth| <= sqrt(pi) * ||E_q||_{L^2(0,pi)}.
    """
    Nov = len(p_cos_q) - 1
    max_m = Nov + r_max
    b0, sparse = _get_B_antideriv_table(p_cos_q, r_max)
    s_arr = [iv.mpf(0)] * (max_m + 1)
    if (eta.b - eta.a) < mp.mpf("1e-10"):
        c1 = iv.cos(eta)
        s1 = iv.sin(eta)
        ck, sk = iv.mpf(1), iv.mpf(0)
        for m in range(1, max_m + 1):
            if m % 16 == 0:
                meth = m * eta
                ck = iv.cos(meth)
                sk = iv.sin(meth)
            else:
                ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
            s_arr[m] = sk
    else:
        for m in range(1, max_m + 1):
            s_arr[m] = iv.sin(m * eta)

    rem_e = (iv.sqrt(iv.pi) * E_L2_q).b
    pad_e = iv.mpf([-rem_e, rem_e])
    out = [iv.mpf(0)] * (r_max + 1)
    if from_zero:
        for r in range(r_max + 1):
            acc = b0[r] * eta
            for m, c in sparse[r]:
                acc += c * s_arr[m]
            out[r] = acc + pad_e
    else:
        rem_ang = iv.pi - eta
        for r in range(r_max + 1):
            acc = b0[r] * rem_ang
            for m, c in sparse[r]:
                acc -= c * s_arr[m]
            out[r] = acc + pad_e
    return out


# ---------------------------------------------------------------------------
# 2. Complex Basis Perturbation Envelope on Open-Panel Bernstein Ellipses
# ---------------------------------------------------------------------------

def _real_zero_collar_cpow(b_hi: iv.mpf, expo_c: iv.mpc) -> iv.mpc:
    """
    Rigorous enclosure of t^expo_c across all real t in [0, b_hi] (0 < b_hi <= 1) and complex
    expo_c with Re(expo_c) > 0: since |t^z| = t^{Re(z)} <= b_hi^{min Re(z)} on (0, b_hi] and
    0^z = 0, every value lies in [-r_max, r_max] + i*[-r_max, r_max].
    """
    if not (0 < b_hi.b <= 1 and expo_c.real.a > 0):
        raise AssertionError(f"_real_zero_collar_cpow invalid domain: b_hi={b_hi}, expo_c={expo_c}")
    rm = (iv.mpf(b_hi.b) ** iv.mpf(expo_c.real.a)).b
    return iv.mpc(iv.mpf([-rm, rm]), iv.mpf([-rm, rm]))


def _bound_w_columns_complex_open_panel(
    pm: int, th_c: iv.mpc, z_bar: list[iv.mpf], offsets: list[tuple[int, int]],
    N_list: list[int], edges: list[iv.mpf], C_hp: iv.mpf,
    Up0: iv.mpf, cl_hat: iv.mpf, p_hat: iv.mpf,
    du0_cols: list[iv.mpf], a_panels: list[list[iv.mpf]],
) -> list[iv.mpf]:
    """
    Return rigorous upper bounds [sup |w_{pm, j}(th_c)| for j in 0..dim-1] on a complex
    Bernstein-ellipse box th_c strictly inside open panel pm in {0..4}, including the
    p-column via Cauchy's inequality on |p_tilde - p_bar| <= dp_rad = 1e-2 and the lam0-column.
    """
    from rigorous_part1_velocity import (
        _bound_far_panel_complex_pieces,
        _bound_panel0_small_theta_complex,
        bound_u_total_complex_open_panel,
    )

    n_coeff = offsets[-1][1]
    dim = n_coeff + 2
    p_bar = z_bar[n_coeff]
    lam0 = z_bar[n_coeff + 1]
    R = iv.mpf(17)
    beta = (p_bar - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    ib_c = iv.mpc(ib)

    sh = c_sin(th_c * iv.mpf("0.5"))
    ch = c_cos(th_c * iv.mpf("0.5"))
    ts = sh * sh
    omts = ch * ch
    sin_th = c_sin(th_c)

    if pm == 0 and abs(th_c).b <= mp.mpf("0.65"):
        du_sqx_bar, cols_sqx = _bound_panel0_small_theta_complex(
            th_c, a_panels, p_bar, edges, C_hp, N_list, need_cols=True
        )
        assert cols_sqx is not None
        sq_x1 = iv.sqrt(edges[1])
        du_rad = (du_sqx_bar * sq_x1 * iv.mpf(abs(sh).b)).b
        vc_bar = 1 + lam0 * iv.mpc(iv.mpf([-du_rad, du_rad]), iv.mpf([-du_rad, du_rad]))
        if not (vc_bar.real.a > 0):
            raise AssertionError(f"Step 2 small-theta V fails Re > 0 on panel 0: {vc_bar}")
        ch_fac = sq_x1 * abs(ch)
        inv_v2 = iv.mpf(1) / (abs(vc_bar) ** 2)
        out = [iv.mpf(0)] * dim
        for col in range(n_coeff + 1):
            out[col] = iv.mpf((lam0 * inv_v2 * cols_sqx[col] * ch_fac).b)
        out[n_coeff + 1] = iv.mpf((inv_v2 * du_sqx_bar * ch_fac).b)
        lp_c_abs = iv.mpf(((lam0 * du_sqx_bar * ch_fac) / abs(vc_bar)).b)
        return out, lp_c_abs

    # Basis upper bounds |du_{m,k}(x(th_c))| for m=0..4, k=0..N_m:
    du_abs = [iv.mpf(0)] * n_coeff
    n_b = 16

    if pm < 4:
        uc_bar = bound_u_total_complex_open_panel(pm, th_c, a_panels, p_bar, edges, C_hp, Up0_known=Up0)
        aq, bq = edges[pm], edges[pm + 1]
        hq = bq - aq
        xc = aq + hq * ts
        vc_bar = 1 + lam0 * (uc_bar - Up0)
        if not (vc_bar.real.a > 0):
            raise AssertionError(f"Step 2 complex V fails Re > 0 on panel {pm}: {vc_bar}")
        pref_x_abs = abs(iv.mpc(-C_hp) / xc)

        for m in range(4):
            am, bm = edges[m], edges[m + 1]
            hm = bm - am
            Nm = N_list[m]
            c0, _ = offsets[m]
            if m > pm:
                # Real substitution xi in [am, bm] (|T_k| <= 1 for all k!) with d_L = Re(am - xc) > 0:
                d_L = iv.mpf((am - xc).real.a)
                if not (d_L.a > 0):
                    raise AssertionError(f"Expected Re(am - xc) > 0 for m={m} > pm={pm}, got {am - xc}")
                w0 = iv.sqrt(d_L)
                dw = hm / (iv.sqrt(d_L + hm) + w0)
                um_b = iv.mpf(0)
                for jb in range(n_b):
                    tau = iv.mpf([jb / n_b, (jb + 1) / n_b])
                    xi_r = am + dw * tau * (2 * w0 + dw * tau)
                    sdc = c_sqrt(xi_r - xc)
                    ssc = c_sqrt(xi_r + xc)
                    um_b += C_hp * ((4 * dw * xi_r) / (abs(ssc) * abs(sdc + ssc))) / n_b
                val_m = iv.mpf(um_b.b)
                for k in range(Nm + 1):
                    du_abs[c0 + k] = val_m
            elif m < pm:
                # Real substitution xi in [am, bm] (|T_k| <= 1 for all k!) with d_R = Re(xc - bm) > 0:
                d_R = iv.mpf((xc - bm).real.a)
                if not (d_R.a > 0):
                    raise AssertionError(f"Expected Re(xc - bm) > 0 for m={m} < pm={pm}, got {xc - bm}")
                w0 = iv.sqrt(d_R)
                dw = hm / (iv.sqrt(d_R + hm) + w0)
                um_b = iv.mpf(0)
                for jb in range(n_b):
                    tau = iv.mpf([jb / n_b, (jb + 1) / n_b])
                    xi_r = bm - dw * tau * (2 * w0 + dw * tau)
                    sdc = c_sqrt(xc - xi_r)
                    ssc = c_sqrt(xc + xi_r)
                    um_b += pref_x_abs * ((4 * dw * (xi_r ** 2)) / (abs(ssc) * abs(sdc + ssc))) / n_b
                val_m = iv.mpf(um_b.b)
                for k in range(Nm + 1):
                    du_abs[c0 + k] = val_m
            else:
                # m == pm: closed-form real image bound (|T_k| <= 1) + closed-form convex E_{J0} principal bound!
                xc_re = iv.mpf(xc.real.a)
                w0_i = iv.sqrt(xc_re + am)
                dw_i = hm / (iv.sqrt(xc_re + bm) + w0_i)
                img_const = 2 * dw_i * (am + w0_i * dw_i + (dw_i ** 2) / 3)
                sq_hq = iv.sqrt(hq)
                prin_const = (
                    2 * sq_hq * abs(sh) * (am + (iv.mpf(2) / 3) * hq * abs(ts))
                    + 2 * sq_hq * abs(ch) * (abs(xc) + (iv.mpf(1) / 3) * hq * abs(omts))
                )
                J0 = joukowski_param(2 * ts - 1)
                jp = iv.mpf(1)
                for k in range(Nm + 1):
                    du_abs[c0 + k] = iv.mpf((pref_x_abs * (img_const + prin_const * jp)).b)
                    jp = jp * J0

        # Far panel m = 4 basis modes on pm < 4 (eta is real in [0, 1], so |T_k(2*eta-1)| <= 1!):
        c4_0, _ = offsets[4]
        Nf = N_list[4]
        u4_mode_b = iv.mpf(0)
        pref4_lo = abs(C_hp * (R ** (-beta)) / (2 * beta))
        for jb in range(4):
            eb_iv = iv.mpf([jb / 8, (jb + 1) / 8])
            om = iv.mpf(1) - (eb_iv ** ib) / R
            rc = xc * iv.mpc((eb_iv ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om))
            s1, s2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
            u4_mode_b += pref4_lo * (om ** iv.mpf("-0.75")) * abs(2 / (s1 * s2 * (s1 + s2))) * iv.mpf("0.125")
        s_top = iv.mpf(1) / iv.sqrt(iv.mpf(2))
        pref4_hi = C_hp * ((R ** (iv.mpf(1) - p_bar * iv.mpf("0.5"))) / (2 * beta))
        for jb in range(n_b):
            sa, sb = s_top * jb / n_b, s_top * (jb + 1) / n_b
            sb_iv = iv.mpf([sa.a, sb.b])
            eta_b = iv.mpf(1) - sb_iv ** 2
            xi_hi = iv.sqrt(R * ((iv.mpf(1) - sb ** 2) ** (-ib)) - iv.mpf(1))
            Q4_lo = (R * ib) / (xi_hi + 4)
            s_over_sd_hi = iv.mpf(1) / iv.sqrt(Q4_lo)
            ss_sq_lo = abs(4 + xc)
            u4_mode_b += pref4_hi * (eta_b ** (-iv.mpf("0.75") * ib)) * ((4 * s_over_sd_hi) / ss_sq_lo) * (sb - sa)
        for k in range(Nf + 1):
            du_abs[c4_0 + k] = iv.mpf(u4_mode_b.b)

        # Assemble |w_{pm, j}(th_c)| for j = 0..n_coeff-1 and lam0, plus Cauchy p-disk for p:
        jac_abs = hq * abs(sin_th) * iv.mpf("0.5")
        xc_abs = abs(xc)
        v_abs = abs(vc_bar)
        fac_common = (lam0 * jac_abs) / (xc_abs * (v_abs ** 2))
        out = [iv.mpf(0)] * dim
        for col in range(n_coeff):
            out[col] = iv.mpf((fac_common * (du_abs[col] + abs(du0_cols[col]))).b)

        # lam0 column: d/dlam0 [ -lam0*(u - Up0)/(x*V) * dx/dth ] = -(u - Up0)/(x*V^2) * dx/dth
        w_lam = (abs(uc_bar - Up0) * jac_abs) / (xc_abs * (v_abs ** 2))
        out[n_coeff + 1] = iv.mpf(w_lam.b)

        # p column via Cauchy disk |p_tilde - p_bar| <= dp_rad = 1e-2 on u_4(xc; a4_bar, p_tilde):
        dp_rad = iv.mpf("1e-2")
        p_disk = iv.mpc(p_bar + iv.mpf([-dp_rad.b, dp_rad.b]), iv.mpf([-dp_rad.b, dp_rad.b]))
        beta_d = (p_disk - iv.mpf("0.5")) * iv.mpf("0.5")
        ib_d = 1 / beta_d
        a4_l1 = sum((abs(ck) for ck in a_panels[4]), iv.mpf(0))
        u4_p_sup = iv.mpf(0)
        pref_d_lo = (C_hp * abs(c_pow(iv.mpc(17), -beta_d))) / (2 * abs(beta_d))
        eta_c_subs = [
            (iv.mpf(0), iv.mpf(1) / 64),
            (iv.mpf(1) / 64, iv.mpf(1) / 8),
            (iv.mpf(1) / 8, iv.mpf(1) / 4),
            (iv.mpf(1) / 4, iv.mpf(3) / 8),
            (iv.mpf(3) / 8, iv.mpf(1) / 2),
        ]
        for ea_c, eb_c in eta_c_subs:
            eb_iv = iv.mpf([ea_c.a, eb_c.b])
            if ea_c.a == 0:
                ybr = _real_zero_collar_cpow(eb_c, ib_d) / 17
                omc = 1 - ybr
                rc = xc * _real_zero_collar_cpow(eb_c, ib_d * iv.mpf("0.5")) / c_sqrt(17 * omc)
            else:
                ybr = c_pow(iv.mpc(eb_iv), ib_d) / 17
                omc = 1 - ybr
                rc = xc * c_pow(iv.mpc(eb_iv), ib_d * iv.mpf("0.5")) / c_sqrt(17 * omc)
            s1, s2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
            u4_p_sup += pref_d_lo * abs(c_pow(omc, iv.mpf("-0.75"))) * (2 / (abs(s1) * abs(s2) * abs(s1 + s2))) * a4_l1 * (eb_c - ea_c)
        pref_d_hi = C_hp * (abs(c_pow(iv.mpc(17), 1 - p_disk * iv.mpf("0.5"))) / (2 * abs(beta_d)))
        for jb in range(n_b):
            sa, sb = s_top * jb / n_b, s_top * (jb + 1) / n_b
            sb_iv = iv.mpf([sa.a, sb.b])
            s2_iv = sb_iv ** 2
            eta_b = iv.mpf(1) - s2_iv
            if not (eta_b.a > mp.mpf("0.45")):
                raise AssertionError(f"Unexpected eta_b <= 0.45 on [1/2, 1]: {eta_b}")
            emib = c_pow(iv.mpc(eta_b), -ib_d)
            xic = c_sqrt(17 * emib - 1)
            w_l = -iv.log(eta_b)
            wl_u = iv.mpf([1, (-iv.log(1 - sb ** 2) / (sb ** 2)).b]) if jb == 0 else (w_l / s2_iv)
            acc_e = iv.mpc(0)
            for jt in range(4):
                t_b = iv.mpf([jt / 4, (jt + 1) / 4])
                acc_e += ib_d * iv.exp(ib_d * w_l * t_b) * iv.mpf("0.25")
            Q4_d = (17 * wl_u * acc_e) / (xic + 4)
            if not (Q4_d.real.a > 0):
                raise AssertionError(f"Expected Re(Q4_d) > 0 on [1/2, 1], got {Q4_d}")
            s_over_sd_d = iv.mpf(1) / iv.sqrt(iv.mpf(Q4_d.real.a))
            ss_d = c_sqrt(xic + xc)
            u4_p_sup += pref_d_hi * abs(c_pow(iv.mpc(eta_b), -iv.mpf("0.75") * ib_d)) * ((4 * s_over_sd_d) / (abs(ss_d) ** 2)) * a4_l1 * (sb - sa)
        du_dp_b = u4_p_sup / dp_rad + abs(du0_cols[n_coeff])
        out[n_coeff] = iv.mpf((fac_common * du_dp_b).b)
        lp_c_abs = iv.mpf(((lam0 * abs(uc_bar - Up0) * jac_abs) / (xc_abs * v_abs)).b)
        return out, lp_c_abs

    # Far panel pm == 4: yc = ts, yc^(-ib)-factored via _bound_far_panel_complex_pieces!
    yc = ts
    yib_c = c_pow(yc, ib_c)
    uc_bar, _, du_modes = _bound_far_panel_complex_pieces(yc, iv.mpc(p_bar), a_panels, edges, C_hp, need_modes=True)
    vc_bar = cl_hat + lam0 * uc_bar
    if not (vc_bar.real.a > 0):
        raise AssertionError(f"Step 2 complex far V fails Re > 0: {vc_bar}")
    assert du_modes is not None
    du_abs = du_modes

    yc_abs = abs(yc)
    v4_abs = abs(vc_bar)
    denom_4 = 2 * beta * yc_abs * abs(1 - yib_c / 17)
    sh_half = abs(sin_th) * iv.mpf("0.5")
    fac_u = (lam0 / (v4_abs ** 2)) * (sh_half / denom_4)
    fac_u0 = (lam0 / (cl_hat ** 2)) * (abs(yib_c) / 17 + (lam0 * abs(uc_bar) * abs(vc_bar + cl_hat)) / (v4_abs ** 2)) * (sh_half / denom_4)

    out = [iv.mpf(0)] * dim
    for col in range(n_coeff):
        out[col] = iv.mpf((fac_u * du_abs[col] + fac_u0 * abs(du0_cols[col])).b)

    # lam0 column on Panel 4:
    d_cV_dlam = (-Up0) * vc_bar + cl_hat * (uc_bar - Up0)
    d_t1_abs = (abs(uc_bar) * cl_hat * v4_abs + lam0 * abs(uc_bar) * abs(d_cV_dlam)) / ((cl_hat ** 2) * (v4_abs ** 2))
    d_phat_dlam = abs(-Up0) / (cl_hat ** 2)
    w_lam4 = (d_t1_abs + d_phat_dlam * (abs(yib_c) / 17)) * (sh_half / denom_4)
    out[n_coeff + 1] = iv.mpf(w_lam4.b)

    # p column on Panel 4 via Cauchy disk |p_tilde - p_bar| <= dp_rad (scaled by 1/(1 + |ln yc|) so yc^ib_d stays sector-bounded):
    ln_yc_mag = float(abs(iv.log(yc)).b)
    dp_rad = iv.mpf(min(1e-2, 0.02 / (1.0 + ln_yc_mag)))
    p_disk = iv.mpc(p_bar + iv.mpf([-dp_rad.b, dp_rad.b]), iv.mpf([-dp_rad.b, dp_rad.b]))
    beta_d = (p_disk - iv.mpf("0.5")) * iv.mpf("0.5")
    _, uc_d_rad, _ = _bound_far_panel_complex_pieces(yc, p_disk, a_panels, edges, C_hp, need_modes=False)
    a4_vec = a_panels[4]

    # Schwarz lemma on { |p - p_bar| <= r1_p } subset { |p - p_bar| <= r0_p } (with r1_p <= 0.1 * r0_p):
    r0_p = dp_rad
    u_diff_max = uc_d_rad + abs(uc_bar)
    lip_p_est = (u_diff_max / (r0_p * iv.mpf("0.5"))).b
    r1_val = min(
        mp.mpf(r0_p.a) * mp.mpf("0.1"),
        mp.mpf("1e-3"),
        (iv.mpf("0.25") * iv.mpf(vc_bar.real.a) / (lam0 * iv.mpf(lip_p_est + 5))).a,
    )
    r1_p = iv.mpf(r1_val)
    du_r1 = (r1_p / (r0_p - r1_p)) * u_diff_max
    du_r1_c = iv.mpc(iv.mpf([-du_r1.b, du_r1.b]), iv.mpf([-du_r1.b, du_r1.b]))
    uc_r1 = uc_bar + du_r1_c

    p_r1 = iv.mpc(p_bar + iv.mpf([-r1_p.b, r1_p.b]), iv.mpf([-r1_p.b, r1_p.b]))
    beta_r1 = (p_r1 - iv.mpf("0.5")) * iv.mpf("0.5")
    ib_r1 = 1 / beta_r1
    om_disk_box = iv.mpc(iv.mpf([16, 18]) / 17, iv.mpf([-1, 1]) / 17)
    u4_0_r0_sup = abs((-C_hp * c_pow(iv.mpc(17), -beta_d)) / (2 * beta_d)) * abs(c_pow(om_disk_box, iv.mpf("-0.75"))) * sum((abs(ck) for ck in a4_vec), iv.mpf(0))
    u_fin_0_sup = sum((2 * iv.sqrt(edges[m + 1]) * C_hp * sum((abs(ck) for ck in a_panels[m]), iv.mpf(0)) for m in range(4)), iv.mpf(0))
    u0_r0_sup = abs(Up0) + u_fin_0_sup + u4_0_r0_sup
    du0_r1 = (r1_p / (r0_p - r1_p)) * u0_r0_sup
    Up0_r1 = Up0 + iv.mpc(iv.mpf([-du0_r1.b, du0_r1.b]), iv.mpf([-du0_r1.b, du0_r1.b]))
    cl_r1 = 1 - lam0 * Up0_r1
    phat_r1 = (-lam0 * Up0_r1) / cl_r1
    vc_r1 = cl_r1 + lam0 * uc_r1
    if not (cl_r1.real.a > 0 and vc_r1.real.a > 0):
        raise AssertionError(f"Cauchy r1 disk hits V=0 on Panel 4: cl={cl_r1}, vc={vc_r1}")
    yib_r1 = c_pow(yc, ib_r1) / 17
    if not ((1 - yib_r1).real.a > 0):
        raise AssertionError("Cauchy r1 disk hits 1 - y^ib/17 = 0")
    phat_r1_abs = (lam0 * abs(Up0_r1)) / abs(cl_r1)
    q4_r1_abs = ((lam0 * (abs(uc_r1) / yc_abs) / (abs(cl_r1) * abs(vc_r1)) + phat_r1_abs * (abs(c_pow(yc, ib_r1 - 1)) / 17)) / (2 * abs(beta_r1) * abs(1 - yib_r1))) * sh_half
    out[n_coeff] = iv.mpf((q4_r1_abs / r1_p).b)
    yib_bar_r = yib_c / 17
    q4_bar_abs = ((lam0 * (abs(uc_bar) / yc_abs) / (cl_hat * v4_abs) + abs(p_hat) * (abs(c_pow(yc, ib_c - 1)) / 17)) / (2 * beta * abs(1 - yib_bar_r))) * sh_half
    lp_c_abs = iv.mpf(q4_bar_abs.b)
    return out, lp_c_abs


# ---------------------------------------------------------------------------
# 3. Step 2: Fubini Projection of DF(z_bar)|_{S x S} (E3) & All-Column leak (E4)
# ---------------------------------------------------------------------------

def compute_rigorous_J_and_leak_iv(
    z_bar: list[iv.mpf], edges: list[iv.mpf], N_list: list[int],
    pin_panel: int, C_hp: iv.mpf, step1_info: dict, dps_out: int = 60,
    c2_info: dict | None = None,
) -> dict:
    """
    Certify:
      - (E3) |(DF(z_bar) e_j)_i - J_mid[i][j]| <= J_rad[i][j] for all i, j in finS (215 x 215),
      - (E4) tailNorm_S(DF(z_bar) e_j) <= leak for ALL 215 columns j in finS (including p and lam0).
    """
    t0 = time.time()
    old_mp, old_iv = mp.dps, iv.dps
    iv.dps = 32
    mp.dps = 44

    offsets = []
    off = 0
    for Nm in N_list:
        offsets.append((off, off + Nm + 1))
        off += Nm + 1
    n_coeff = off
    dim = n_coeff + 2

    # Also prepare 58-digit tables for tiny-theta Panel 0 (th < 0.016, xs >= 7e-16) to prevent 1/xs cancellation!
    iv.dps = 58
    mp.dps = 70
    z_58 = [iv.mpf([v.a, v.b]) for v in z_bar]
    ap_58 = [z_58[r0:r1] for r0, r1 in offsets]
    p_58 = z_58[n_coeff]
    lam_58 = z_58[n_coeff + 1]
    edges_58 = [iv.mpf([e.a, e.b]) for e in edges]
    C_hp_58 = iv.mpf([C_hp.a, C_hp.b])
    Up0_58 = iv.mpf([step1_info["Up0"].a, step1_info["Up0"].b])
    Nf_4 = N_list[4]
    n_far_j = max(28, 40 if Nf_4 > 32 else 28)
    n_mc_j = max(18, (Nf_4 // 2) + 2)
    gl68_58 = {Nm: iv_gl_certified(Nm + 2, dps=58) for Nm in set(N_list[:4])}
    gl_far_58 = iv_gl_certified(n_far_j, dps=58)
    gl_mc_58 = iv_gl_certified(n_mc_j, dps=58)
    du0_58 = [iv.mpf(0)] * dim
    for m in range(4):
        c0, _ = offsets[m]
        for k, v in enumerate(fin_panel_basis_row_iv(m, iv.mpf(0), N_list[m], edges_58, gl68_58, C_hp_58)):
            du0_58[c0 + k] = v
    c4_0, _ = offsets[4]
    for k, v in enumerate(far_panel_basis_row_iv(None, iv.mpf(0), p_58, N_list[4], gl_far_58, gl_mc_58, C_hp_58, certify_rem=True)):
        du0_58[c4_0 + k] = v
    du0_58[n_coeff] = eval_u_far_poly_dual_p(None, iv.mpf(0), DualIV(p_58, iv.mpf(1)), ap_58[4], gl_far_58, gl_mc_58, C_hp_58, certify_rem=True).d

    iv.dps = 32
    mp.dps = 44
    z_loc = [iv.mpf([v.a, v.b]) for v in z_bar]
    a_panels = [z_loc[r0:r1] for r0, r1 in offsets]
    p_bar = z_loc[n_coeff]
    lam0 = z_loc[n_coeff + 1]
    edges_loc = [iv.mpf([e.a, e.b]) for e in edges]
    C_hp_loc = iv.mpf([C_hp.a, C_hp.b])
    R = iv.mpf(17)
    beta = (p_bar - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta

    gl68 = {Nm: iv_gl_certified(Nm + 2, dps=32) for Nm in set(N_list[:4])}
    gl38 = iv_gl_certified(38, dps=32)
    gl28 = iv_gl_certified(28, dps=32)
    gl18 = iv_gl_certified(18, dps=32)
    gl10 = iv_gl_certified(10, dps=32)
    gl_far = iv_gl_certified(n_far_j, dps=32)
    gl_mc = iv_gl_certified(n_mc_j, dps=32)

    Up0 = iv.mpf([step1_info["Up0"].a, step1_info["Up0"].b])
    cl_hat = iv.mpf([step1_info["c_l_hat"].a, step1_info["c_l_hat"].b])
    p_hat = iv.mpf([step1_info["p_hat"].a, step1_info["p_hat"].b])

    P_cos_panels = [[iv.mpf([v.a, v.b]) for v in pan] for pan in step1_info["P_cos_panels"]]
    E_L2_panels = [iv.mpf([0, v.b]) for v in step1_info["E_L2_panels"]]
    Ep_L2_panels = [iv.mpf([0, v.b]) for v in step1_info["Ep_L2_panels"]]
    Y_tail_by_panel = [iv.mpf([0, v.b]) for v in step1_info["Y_tail_by_panel"]]
    gl_by_n = {10: gl10, 18: gl18, 28: gl28, 38: gl38}
    s_mats = {n_g: _build_gl_spectral_int_matrix(xg_g, wg_g) for n_g, (xg_g, wg_g) in gl_by_n.items()}
    Phi_inf_panels = [iv.mpf([0, v.b]) for v in step1_info["Phi_inf_panels"]]
    Phip_inf_panels = [iv.mpf([0, v.b]) for v in step1_info["Phip_inf_panels"]]
    V_min_by_panel = [iv.mpf([v.a, v.b]) for v in step1_info["V_min_by_panel"]]
    u_ranges_zbar = [iv.mpf([v.a, v.b]) for v in step1_info["u_ranges_zbar"]]
    W4_range_zbar = iv.mpf([step1_info["W4_range_zbar"].a, step1_info["W4_range_zbar"].b])

    # Certified Phi_hat_{q, r}(z_bar) for r = 0..N_q (from f_mid/f_rad and z_bar):
    Phi_hat_S = []
    for pm, (r0, r1) in enumerate(offsets):
        pan_ph = []
        for idx in range(r0, r1):
            fm = iv.mpf([step1_info["f_mid"][idx].a, step1_info["f_mid"][idx].b])
            fr = iv.mpf([0, step1_info["f_rad"][idx].b])
            pan_ph.append(z_loc[idx] - (fm + iv.mpf([-fr.b, fr.b])))
        Phi_hat_S.append(pan_ph)

    # Certified du0_cols[j] = DU'_0(z_bar)[e_j] for all j in 0..dim-1:
    du0_cols = [iv.mpf([v.a, v.b]) for v in du0_58]

    # Initialize full 215 x 215 interval Jacobian J_iv = I - D(Phi_hat)
    J_iv = [[iv.mpf(0)] * dim for _ in range(dim)]
    for i in range(n_coeff):
        J_iv[i][i] = iv.mpf(1)

    # Scalar rows of DF(z_bar):
    # Row n_coeff: F_p(z) = p - (-lam0 * Up0 / (1 - lam0 * Up0)) => d(-p_hat)/dUp0 = lam0 / cl^2, d(-p_hat)/dlam0 = Up0 / cl^2
    fac_phat_u0 = lam0 / (cl_hat ** 2)
    for col in range(n_coeff):
        J_iv[n_coeff][col] = fac_phat_u0 * du0_cols[col]
    J_iv[n_coeff][n_coeff] = iv.mpf(1) + fac_phat_u0 * du0_cols[n_coeff]
    J_iv[n_coeff][n_coeff + 1] = Up0 / (cl_hat ** 2)

    # Row n_coeff + 1: F_pin(z) = a_{pin_panel, 0} - c_pin
    pin_idx = offsets[pin_panel][0]
    J_iv[n_coeff + 1][pin_idx] = iv.mpf(1)

    # Track panel-to-panel shift dL_cur[j] = delta L_{q, j}(0) for q=0..3, then delta L_{4, j}(pi)
    dL_cur = [iv.mpf(0)] * dim
    leak_cols = [iv.mpf(0)] * dim
    Nf_4 = N_list[4]

    # Obtain exact operator-derived global perturbation envelopes (from Step 4 at r_max=0 if not passed):
    env_info = c2_info if c2_info is not None else compute_rigorous_C2_iv(
        z_bar, edges, N_list, C_hp, step1_info, r_max_str="0", dps_out=32
    )
    dp0_1_sup = iv.mpf(env_info["dp0_1"].b)
    du_fin_1_sup = iv.mpf(env_info["du_fin_1"].b)
    sl_4_collar = iv.mpf(env_info["sl_4_collar"].b)

    from rigorous_part1_velocity import (
        _get_complex_far_eta_table,
        _get_far_dual_p_xlt3_table,
        _get_far_dual_p_ytarget_ab_table,
        _get_far_xlt3_table,
        _get_far_ytarget_ab_table,
    )
    _ = _get_far_xlt3_table(p_bar, Nf_4, gl_far, gl_mc, C_hp_loc)
    _ = _get_far_ytarget_ab_table(p_bar, gl_far, gl_mc)
    _ = _get_far_dual_p_xlt3_table(DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc)
    _ = _get_far_dual_p_ytarget_ab_table(DualIV(p_bar, iv.mpf(1)), gl_far)
    _ = _get_complex_far_eta_table(p_bar, a_panels[4], C_hp_loc)
    iv.dps = 58
    mp.dps = 70
    _ = _get_far_xlt3_table(p_58, Nf_4, gl_far_58, gl_mc_58, C_hp_58)
    _ = _get_far_dual_p_xlt3_table(DualIV(p_58, iv.mpf(1)), ap_58[4], gl_far_58, gl_mc_58, C_hp_58)
    iv.dps = 32
    mp.dps = 44

    n_workers = min(2, int(os.environ.get("HQSW_PART1_WORKERS", "2")))
    use_fork = (n_workers > 1) and ("fork" in mp_proc.get_all_start_methods())

    for pm in range(5):
        t_pan = time.time()
        r0_q, r1_q = offsets[pm]
        Nq = N_list[pm]
        subs = []
        if pm < 4:
            d_left = 28 if pm == 0 else 22
            d_right = 22
            for j in range(d_left, 8, -2):
                subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 2)), "1.9"))
            for j in range(8, 3, -1):
                subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1)), "2.2"))
            a_in = iv.mpf("0.125")
            b_in = iv.pi - iv.mpf("0.125")
            n_mid = 16  # even so k=8 hits pi/2 (y=1/2) exactly!
            for k in range(n_mid):
                subs.append((a_in + (b_in - a_in) * k / n_mid, a_in + (b_in - a_in) * (k + 1) / n_mid, "2.2"))
            for j in range(4, 9):
                subs.append((iv.pi - iv.mpf(2) ** (-(j - 1)), iv.pi - iv.mpf(2) ** (-j), "2.2"))
            for j in range(10, d_right + 1, 2):
                subs.append((iv.pi - iv.mpf(2) ** (-(j - 2)), iv.pi - iv.mpf(2) ** (-j), "1.9"))
        else:
            d_left = 21
            d_right = 21
            for j in range(d_left, 2, -1):
                subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1)), "1.65"))
            a_in = iv.mpf("0.25")
            b_in = iv.pi - iv.mpf("0.25")
            n_mid = 20  # even so k=10 hits pi/2 (y=1/2) exactly!
            for k in range(n_mid):
                subs.append((a_in + (b_in - a_in) * k / n_mid, a_in + (b_in - a_in) * (k + 1) / n_mid, "2.2"))
            for j in range(3, d_right + 1):
                subs.append((iv.pi - iv.mpf(2) ** (-(j - 1)), iv.pi - iv.mpf(2) ** (-j), "1.65"))

        if pm == 4:
            # Add (p/2)*ln(17) jump at theta = pi to p-column of dL_cur:
            dL_cur[n_coeff] = dL_cur[n_coeff] + iv.mpf("0.5") * iv.log(R)

        dL_start_q = list(dL_cur)
        int_w_q = [iv.mpf(0)] * dim
        int_w_sq_q = [iv.mpf(0)] * dim
        fubini_proj_q = [[iv.mpf(0)] * dim for _ in range(Nq + 1)]

        p_cos_q = P_cos_panels[pm]
        E_L2_q = E_L2_panels[pm]
        from_zero_B = (pm == 4)

        # Precompute panel-level Bernstein remainders for x <= 3.0 once per panel.
        rem4_panel_le3 = None
        rem_pd_panel_le3 = None
        rem4_diff0_ox2_p0 = None
        rem_pd_diff0_ox2_p0 = None
        if pm < 3:
            xbox_p = iv.mpf([edges_loc[pm].a, edges_loc[pm + 1].b])
            rem4_panel_le3 = far_panel_basis_row_iv(None, xbox_p, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
            rem_pd_panel_le3 = eval_u_far_poly_dual_p(None, xbox_p, DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
            if pm == 0:
                xbox_diff0 = iv.mpf([0, edges_loc[1].b])
                rem4_diff0_ox2_p0 = far_panel_basis_diff0_row_iv(
                    xbox_diff0, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem_over_x2=True
                )
                rem_pd_diff0_ox2_p0 = eval_u_far_diff0_dual_p(
                    xbox_diff0, DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc,
                    certify_rem=True, only_rem_over_x2=True,
                )
        elif pm == 3:
            xbox_p = iv.mpf([edges_loc[3].a, mp.mpf("3.0")])
            rem4_panel_le3 = far_panel_basis_row_iv(None, xbox_p, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
            rem_pd_panel_le3 = eval_u_far_poly_dual_p(None, xbox_p, DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)

        def _eval_step2_sub(idx_s: int):
            mp.dps = 44
            iv.dps = 32
            prec = iv.prec
            ta, tb, rho_str = subs[idx_s]
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            if rho_str == "1.65":
                if half.b <= (iv.mpf(2) ** (-13)).b:
                    xg_u, wg_u, n_gl_u = gl18[0], gl18[1], 18
                else:
                    xg_u, wg_u, n_gl_u = gl38[0], gl38[1], 38
            elif rho_str == "1.9":
                if half.b <= (iv.mpf(2) ** (-17)).b:
                    xg_u, wg_u, n_gl_u = gl18[0], gl18[1], 18
                else:
                    xg_u, wg_u, n_gl_u = gl28[0], gl28[1], 28
            else:
                if half.b <= (iv.mpf(2) ** (-19)).b:
                    xg_u, wg_u, n_gl_u = gl10[0], gl10[1], 10
                elif half.b <= (iv.mpf(2) ** (-8)).b:
                    xg_u, wg_u, n_gl_u = gl18[0], gl18[1], 18
                elif Nq >= 48:
                    xg_u, wg_u, n_gl_u = gl38[0], gl38[1], 38
                else:
                    xg_u, wg_u, n_gl_u = gl28[0], gl28[1], 28

            ts_a = iv.sin(ta * iv.mpf("0.5")) ** 2
            ts_b = iv.sin(tb * iv.mpf("0.5")) ** 2
            ts_box = iv.mpf([ts_a.a, ts_b.b])
            if pm < 4:
                aq, bq = edges_loc[pm], edges_loc[pm + 1]
                hq = bq - aq
                x_sub_box = aq + hq * ts_box
                if x_sub_box.b <= mp.mpf("3.0"):
                    rem4_vec = rem4_panel_le3
                    rem_pd_dual = rem_pd_panel_le3
                else:
                    rem4_vec = far_panel_basis_row_iv(None, x_sub_box, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
                    rem_pd_dual = eval_u_far_poly_dual_p(None, x_sub_box, DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
            else:
                rem4_vec = far_panel_basis_row_iv(ts_box, None, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
                rem_pd_dual = eval_u_far_poly_dual_p(ts_box, None, DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc, certify_rem=True, only_rem=True)
            u4_bar_rem = iv.mpf(max(sum((rem4_vec[k] * abs(a_panels[4][k]) for k in range(Nf_4 + 1)), iv.mpf(0)).b, rem_pd_dual.v.b))
            rem_p_d = rem_pd_dual.d.b

            loc_w_mpi = [_ZERO_MPI] * dim
            loc_wsq_mpi = [_ZERO_MPI] * dim
            loc_fub_mpi = [[_ZERO_MPI] * dim for _ in range(Nq + 1)]
            w_rows_mpi = []

            for xq, wq in zip(xg_u, wg_u):
                th = mid + half * xq
                wt_th = half * wq
                sh = iv.sin(th * iv.mpf("0.5"))
                ts = sh ** 2
                sin_th = iv.sin(th)
                B_vec = eval_B_antideriv_iv(p_cos_q, E_L2_q, Nq, th, from_zero=from_zero_B)
                B_mpi = [bv._mpi_ for bv in B_vec]

                w_row = [iv.mpf(0)] * dim
                if pm == 0 and th.b < mp.mpf("0.016"):
                    iv.dps = 58
                    mp.dps = 70
                    th_58 = iv.mpf([th.a, th.b])
                    hq_58 = edges_58[1]
                    xs_58 = hq_58 * (iv.sin(th_58 * iv.mpf("0.5")) ** 2)
                    xs2_58 = xs_58 ** 2
                    du_diff_58 = [iv.mpf(0)] * n_coeff
                    du_tot_58 = iv.mpf(0)
                    for m_src in range(4):
                        c0_s, _ = offsets[m_src]
                        rm_58 = fin_panel_basis_row_iv(m_src, xs_58, N_list[m_src], edges_58, gl68_58, C_hp_58)
                        for k_s, val_s in enumerate(rm_58):
                            dcol = val_s - du0_58[c0_s + k_s]
                            du_diff_58[c0_s + k_s] = dcol
                            du_tot_58 += dcol * ap_58[m_src][k_s]
                    r4_diff_58 = far_panel_basis_diff0_row_iv(
                        xs_58, p_58, Nf_4, gl_far_58, gl_mc_58, C_hp_58, certify_rem=False
                    )
                    for k_s in range(Nf_4 + 1):
                        r_pad_4 = (xs2_58 * iv.mpf(rem4_diff0_ox2_p0[k_s].b)).b
                        dcol_4 = r4_diff_58[k_s] + iv.mpf([-r_pad_4, r_pad_4])
                        du_diff_58[c4_0 + k_s] = dcol_4
                        du_tot_58 += dcol_4 * ap_58[4][k_s]
                    vs_58 = iv.mpf(1) + lam_58 * du_tot_58
                    jac_58 = hq_58 * iv.sin(th_58) * iv.mpf("0.5")
                    fac_58 = -(lam_58 / (xs_58 * (vs_58 ** 2))) * jac_58
                    w_58 = [fac_58 * du_diff_58[col] for col in range(n_coeff)]
                    u4_pd_diff_58 = eval_u_far_diff0_dual_p(
                        xs_58, DualIV(p_58, iv.mpf(1)), ap_58[4], gl_far_58, gl_mc_58, C_hp_58, certify_rem=False
                    )
                    r_pad_pd = (xs2_58 * iv.mpf(rem_pd_diff0_ox2_p0.d.b)).b
                    w_58.append(fac_58 * (u4_pd_diff_58.d + iv.mpf([-r_pad_pd, r_pad_pd])))
                    lam_d58 = DualIV(lam_58, iv.mpf(1))
                    v_ld58 = DualIV(1) + lam_d58 * du_tot_58
                    w_58.append((((lam_d58 * (-du_tot_58)) / (v_ld58 * xs_58)) * jac_58).d)
                    iv.dps = 32
                    mp.dps = 44
                    w_row = [iv.mpf([v.a, v.b]) for v in w_58]
                elif pm < 4:
                    aq, bq = edges_loc[pm], edges_loc[pm + 1]
                    hq = bq - aq
                    xs = aq + hq * ts
                    du_pt = [iv.mpf(0)] * n_coeff
                    u_tot = iv.mpf(0)
                    for m_src in range(4):
                        c0_s, _ = offsets[m_src]
                        rm = fin_panel_basis_row_iv(m_src, xs, N_list[m_src], edges_loc, gl68, C_hp_loc)
                        for k_s, val_s in enumerate(rm):
                            du_pt[c0_s + k_s] = val_s
                            u_tot += val_s * a_panels[m_src][k_s]
                    r4 = far_panel_basis_row_iv(None, xs, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=False)
                    for k_s in range(Nf_4 + 1):
                        val_4 = r4[k_s] + iv.mpf([-rem4_vec[k_s].b, rem4_vec[k_s].b])
                        du_pt[c4_0 + k_s] = val_4
                        u_tot += val_4 * a_panels[4][k_s]

                    vs = iv.mpf(1) + lam0 * (u_tot - Up0)
                    jac_th = hq * sin_th * iv.mpf("0.5")
                    fac_u = -(lam0 / (xs * (vs ** 2))) * jac_th
                    for col in range(n_coeff):
                        w_row[col] = fac_u * (du_pt[col] - du0_cols[col])

                    u4_pd = eval_u_far_poly_dual_p(None, xs, DualIV(p_bar, iv.mpf(1)), a_panels[4], gl_far, gl_mc, C_hp_loc, certify_rem=False)
                    du_dp = u4_pd.d + iv.mpf([-rem_p_d, rem_p_d])
                    w_row[n_coeff] = fac_u * (du_dp - du0_cols[n_coeff])

                    lam_d = DualIV(lam0, iv.mpf(1))
                    v_ld = DualIV(1) + lam_d * (u_tot - Up0)
                    q_ld = ((lam_d * (-(u_tot - Up0))) / (v_ld * xs)) * jac_th
                    w_row[n_coeff + 1] = q_ld.d
                else:
                    ys = ts
                    y_ib = ys ** ib
                    xs = iv.sqrt(R / y_ib - iv.mpf(1))
                    du_pt = [iv.mpf(0)] * n_coeff
                    u_tot = iv.mpf(0)
                    for m_src in range(4):
                        c0_s, _ = offsets[m_src]
                        rm = fin_panel_basis_row_iv(m_src, xs, N_list[m_src], edges_loc, gl68, C_hp_loc)
                        for k_s, val_s in enumerate(rm):
                            du_pt[c0_s + k_s] = val_s
                            u_tot += val_s * a_panels[m_src][k_s]
                    r4 = far_panel_basis_row_iv(ys, None, p_bar, Nf_4, gl_far, gl_mc, C_hp_loc, certify_rem=False)
                    for k_s in range(Nf_4 + 1):
                        val_4 = r4[k_s] + iv.mpf([-rem4_vec[k_s].b, rem4_vec[k_s].b])
                        du_pt[c4_0 + k_s] = val_4
                        u_tot += val_4 * a_panels[4][k_s]

                    vs = cl_hat + lam0 * u_tot
                    ysb_R = y_ib / R
                    denom = 2 * beta * ys * (iv.mpf(1) - ysb_R)
                    sh_h = sin_th * iv.mpf("0.5")
                    wt_d = sh_h / denom
                    fac_u4 = wt_d * (lam0 / (vs ** 2))
                    fac_u0_4 = wt_d * (lam0 / (cl_hat ** 2)) * (lam0 * u_tot * (vs + cl_hat) / (vs ** 2) - ysb_R)
                    for col in range(n_coeff):
                        w_row[col] = fac_u4 * du_pt[col] + fac_u0_4 * du0_cols[col]

                    p_d = DualIV(p_bar, iv.mpf(1))
                    beta_d = (p_d - iv.mpf("0.5")) * iv.mpf("0.5")
                    ib_d = beta_d.inv()
                    y_ib_d = DualIV(ys).pow_iv(ib_d)
                    x_d = (y_ib_d.inv() * R - iv.mpf(1)).sqrt()
                    u_fin_d = DualIV(0)
                    for m_src in range(4):
                        rm_d = fin_panel_basis_row_dual(m_src, x_d, N_list[m_src], edges_loc, gl68, C_hp_loc)
                        for k_s, ck_v in enumerate(a_panels[m_src]):
                            u_fin_d = u_fin_d + rm_d[k_s] * ck_v
                    u_far_d = eval_u_far_poly_dual_p(ys, None, p_d, a_panels[4], gl_far, gl_mc, C_hp_loc, certify_rem=False)
                    u_far_d = DualIV(u_far_d.v + iv.mpf([-u4_bar_rem.b, u4_bar_rem.b]), u_far_d.d + iv.mpf([-rem_p_d, rem_p_d]))
                    u_tot_d = u_fin_d + u_far_d
                    u0_d = DualIV(Up0, du0_cols[n_coeff])
                    cl_d = DualIV(1) - u0_d * lam0
                    phat_d = (u0_d * (-lam0)) / cl_d
                    v_d = cl_d + u_tot_d * lam0
                    ysb_R_d = y_ib_d / R
                    num_d = (u_tot_d * (lam0 / ys)) / (cl_d * v_d) + phat_d * (DualIV(ys).pow_iv(ib_d - iv.mpf(1)) / R)
                    den_d = beta_d * (DualIV(1) - ysb_R_d) * 2
                    q4_pd = (num_d / den_d) * sh_h
                    w_row[n_coeff] = q4_pd.d

                    lam_d = DualIV(lam0, iv.mpf(1))
                    cl_ld = DualIV(1) - lam_d * Up0
                    phat_ld = (lam_d * (-Up0)) / cl_ld
                    v_ld = cl_ld + lam_d * u_tot
                    num_ld = (lam_d * (u_tot / ys)) / (cl_ld * v_ld) + phat_ld * (ysb_R / ys)
                    q4_ld = (num_ld / (2 * beta * (iv.mpf(1) - ysb_R))) * sh_h
                    w_row[n_coeff + 1] = q4_ld.d

                w_rows_mpi.append([wv._mpi_ for wv in w_row])
                wt_m = wt_th._mpi_
                for col in range(dim):
                    wv = w_row[col]
                    wt_wv_m = mpi_mul(wt_m, wv._mpi_, prec)
                    loc_w_mpi[col] = mpi_add(loc_w_mpi[col], wt_wv_m, prec)
                    loc_wsq_mpi[col] = mpi_add(loc_wsq_mpi[col], (wt_th * (wv ** 2))._mpi_, prec)
                    for r in range(Nq + 1):
                        loc_fub_mpi[r][col] = mpi_add(loc_fub_mpi[r][col], mpi_mul(wt_wv_m, B_mpi[r], prec), prec)

            rho = iv.mpf(rho_str)
            n_ang_sub = 8 if (pm < 4 and half.b <= mp.mpf("0.065")) else (10 if (pm == 4 and half.b <= mp.mpf("0.07")) else 12)
            _, bnd_b = bernstein_upper_half_boxes(ta, tb, rho, n_ang=n_ang_sub, n_rad=1)
            M_lp_c = iv.mpf(0)
            Mw_cols = [iv.mpf(0)] * dim
            for zb in bnd_b:
                cands, lp_b = _bound_w_columns_complex_open_panel(
                    pm, zb, z_loc, offsets, N_list, edges_loc, C_hp_loc, Up0, cl_hat, p_hat, du0_cols, a_panels
                )
                if lp_b.b > M_lp_c.b:
                    M_lp_c = lp_b
                for col in range(dim):
                    if cands[col].b > Mw_cols[col].b:
                        Mw_cols[col] = cands[col]

            r_ell = half * iv.mpf("0.5") * (rho + iv.mpf(1) / rho)
            im_max = (half * iv.mpf("0.5") * (rho - iv.mpf(1) / rho)).b
            exp_im = iv.exp(iv.mpf(im_max))
            G_ell_est = Phi_inf_panels[pm] * iv.exp(r_ell * M_lp_c)
            B_ell_r = [iv.pi * Phi_inf_panels[pm] + r_ell * G_ell_est * (exp_im ** r) for r in range(Nq + 1)]

            for col in range(dim):
                mw = Mw_cols[col]
                rw1 = gl_rem_from_M(ta, tb, rho, n_gl_u, mw)
                loc_w_mpi[col] = mpi_add(loc_w_mpi[col], iv.mpf([-rw1.b, rw1.b])._mpi_, prec)
                rw2 = gl_rem_from_M(ta, tb, rho, n_gl_u, mw ** 2)
                loc_wsq_mpi[col] = mpi_add(loc_wsq_mpi[col], iv.mpf([0, rw2.b])._mpi_, prec)
                for r in range(Nq + 1):
                    rwb = gl_rem_from_M(ta, tb, rho, n_gl_u, mw * B_ell_r[r])
                    loc_fub_mpi[r][col] = mpi_add(loc_fub_mpi[r][col], iv.mpf([-rwb.b, rwb.b])._mpi_, prec)

            return (n_gl_u, loc_w_mpi, loc_wsq_mpi, loc_fub_mpi, w_rows_mpi, [mw._mpi_ for mw in Mw_cols])

        global _STEP2_SUB_WORKER_FN
        _STEP2_SUB_WORKER_FN = _eval_step2_sub
        if use_fork:
            with mp_proc.get_context("fork").Pool(n_workers) as pool:
                raw_s2 = pool.map(_step2_pool_entry, range(len(subs)))
        else:
            raw_s2 = [_eval_step2_sub(idx_s) for idx_s in range(len(subs))]

        iv.dps = 32
        mp.dps = 44
        prec = iv.prec
        sub_int_w = []
        for n_gl_u, loc_w_mpi, loc_wsq_mpi, loc_fub_mpi, _, _ in raw_s2:
            sub_w_row = [iv.make_mpf(loc_w_mpi[col]) for col in range(dim)]
            sub_int_w.append(sub_w_row)
            for col in range(dim):
                int_w_q[col] += sub_w_row[col]
                int_w_sq_q[col] += iv.make_mpf(loc_wsq_mpi[col]).b
                for r in range(Nq + 1):
                    fubini_proj_q[r][col] += iv.make_mpf(loc_fub_mpi[r][col])
        print(f"  [Step 2] Panel {pm} ({len(subs)} subs) integrated in {time.time() - t_pan:.1f}s", flush=True)

        # Add endpoint micro-collars [0, left_edge] and [pi - right_edge, pi] for all 215 columns:
        left_edge = subs[0][0]
        right_edge = iv.pi - subs[-1][1]
        B_sup_q = iv.pi * Phi_inf_panels[pm]
        rad_l_w_cols = [mp.mpf(0)] * dim
        rad_r_w_cols = [mp.mpf(0)] * dim
        w0_sup_cols = [iv.mpf(0)] * dim
        sl_0_cols = [iv.mpf(0)] * dim
        sl_pi_cols = [iv.mpf(0)] * dim
        for col in range(dim):
            if pm == 0:
                if col <= n_coeff:
                    w0_sup = (lam0 / (V_min_by_panel[0] ** 2)) * dp0_1_sup * iv.sqrt(edges_loc[1])
                else:
                    w0_sup = abs(u_ranges_zbar[0]) * iv.sqrt(edges_loc[1]) / (V_min_by_panel[0] ** 2)
                w0_sup_cols[col] = w0_sup
                rad_l_w = (w0_sup * left_edge).b
                int_w_sq_q[col] += ((w0_sup ** 2) * left_edge).b
                rad_l_B = (rad_l_w * B_sup_q).b
            elif pm < 4:
                aq, bq = edges_loc[pm], edges_loc[pm + 1]
                hq = bq - aq
                if col <= n_coeff:
                    sl_0 = (lam0 / (aq * (V_min_by_panel[pm] ** 2))) * (du_fin_1_sup + abs(du0_cols[col])) * (hq * iv.mpf("0.5"))
                else:
                    sl_0 = ((abs(u_ranges_zbar[pm]) + abs(Up0)) / (aq * (V_min_by_panel[pm] ** 2))) * (hq * iv.mpf("0.5"))
                sl_0_cols[col] = sl_0
                rad_l_w = (sl_0 * (left_edge ** 2) * iv.mpf("0.5")).b
                int_w_sq_q[col] += ((sl_0 ** 2) * (left_edge ** 3) / 3).b
                rad_l_B = (rad_l_w * B_sup_q).b
            else:
                sl_4 = sl_4_collar
                sl_0_cols[col] = sl_4
                rad_l_w = (sl_4 * (left_edge ** 2) * iv.mpf("0.5")).b
                int_w_sq_q[col] += ((sl_4 ** 2) * (left_edge ** 3) / 3).b
                rad_l_B = (sl_4 * Phi_inf_panels[4] * (left_edge ** 3) / 3).b

            # Right collar [pi - right_edge, pi]: |w_{pm,col}| <= sl_pi * (pi - th) on all panels!
            if pm == 0:
                if col <= n_coeff:
                    sl_pi = (lam0 * dp0_1_sup * iv.sqrt(edges_loc[1])) / (2 * (V_min_by_panel[0] ** 2))
                else:
                    sl_pi = (abs(u_ranges_zbar[0]) * iv.sqrt(edges_loc[1])) / (2 * (V_min_by_panel[0] ** 2))
            elif pm < 4:
                aq, bq = edges_loc[pm], edges_loc[pm + 1]
                hq = bq - aq
                x_pi_lo = aq + hq * (iv.sin((iv.pi - right_edge) * iv.mpf("0.5")) ** 2)
                if col <= n_coeff:
                    sl_pi = (lam0 / (x_pi_lo * (V_min_by_panel[pm] ** 2))) * (du_fin_1_sup + abs(du0_cols[col])) * (hq * iv.mpf("0.5"))
                else:
                    sl_pi = ((abs(u_ranges_zbar[pm]) + abs(Up0)) / (x_pi_lo * (V_min_by_panel[pm] ** 2))) * (hq * iv.mpf("0.5"))
            else:
                sl_pi = sl_4_collar
            sl_pi_cols[col] = sl_pi
            rad_r_w = (sl_pi * (right_edge ** 2) * iv.mpf("0.5")).b
            int_w_sq_q[col] += ((sl_pi ** 2) * (right_edge ** 3) / 3).b
            rad_r_B = (rad_r_w * B_sup_q).b

            rad_l_w_cols[col] = rad_l_w
            rad_r_w_cols[col] = rad_r_w
            tot_rad_w = rad_l_w + rad_r_w
            tot_rad_B = rad_l_B + rad_r_B
            int_w_q[col] += iv.mpf([-tot_rad_w, tot_rad_w])
            for r in range(Nq + 1):
                fubini_proj_q[r][col] += iv.mpf([-tot_rad_B, tot_rad_B])

        # Polynomial-subtracted continuum H^1 leak bound on Psi_{q,j}(th) = G_q(th)*I_{q,j}(th):
        # Split G_q = P_q + E_q (deg(P_q) = Nov = Nq + 20), fit concrete zero-width degree-Nov cosine
        # polynomial Q_{q,j} to tilde_Psi_{q,j} = P_q * I_{q,j}, and enclose ||(tilde_Psi_{q,j} - Q_{q,j})'||_{L^2(0,pi)}
        # via exact degree-(n_g - 1) GL Lagrange L^2 exactness + Bernstein remainder + endpoint collars.
        Nov = len(p_cos_q) - 1
        n_subs = len(subs)
        I_base_sub = [None] * n_subs
        if pm < 4:
            cur_I = [iv.mpf([-rad_l_w_cols[c], rad_l_w_cols[c]]) for c in range(dim)]
            for idx_s in range(n_subs):
                I_base_sub[idx_s] = cur_I
                sw = sub_int_w[idx_s]
                cur_I = [cur_I[c] + sw[c] for c in range(dim)]
            I_end_right = [cur_I[c] + iv.mpf([-rad_r_w_cols[c], rad_r_w_cols[c]]) for c in range(dim)]
            I_end_left = [iv.mpf([-rad_l_w_cols[c], rad_l_w_cols[c]]) for c in range(dim)]
        else:
            cur_I = [iv.mpf([-rad_r_w_cols[c], rad_r_w_cols[c]]) for c in range(dim)]
            for idx_s in range(n_subs - 1, -1, -1):
                I_base_sub[idx_s] = cur_I
                sw = sub_int_w[idx_s]
                cur_I = [cur_I[c] - sw[c] for c in range(dim)]
            I_end_left = [cur_I[c] + iv.mpf([-rad_l_w_cols[c], rad_l_w_cols[c]]) for c in range(dim)]
            I_end_right = [iv.mpf([-rad_r_w_cols[c], rad_r_w_cols[c]]) for c in range(dim)]

        tot_nodes = sum(raw_s2[idx_s][0] for idx_s in range(n_subs))
        psi_mid_f64 = np.zeros((tot_nodes, dim), dtype=np.float64)
        th_f64 = np.zeros(tot_nodes, dtype=np.float64)
        wt_f64 = np.zeros(tot_nodes, dtype=np.float64)
        psip_mpi_sub = [None] * n_subs
        Mw_iv_sub = [None] * n_subs
        node_cursor = 0

        for idx_s in range(n_subs):
            ta, tb, rho_str = subs[idx_s]
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            rho = iv.mpf(rho_str)
            n_g, _, _, _, w_rows_mpi, mw_mpi = raw_s2[idx_s]
            xg_u, wg_u = gl_by_n[n_g]
            S_from_left, S_from_right = s_mats[n_g]
            S_dir = S_from_left if pm < 4 else S_from_right
            S_scaled_mpi = [
                [((half * S_dir[m][l]) if pm < 4 else (-half * S_dir[m][l]))._mpi_ for l in range(n_g)]
                for m in range(n_g)
            ]
            mw_iv = [iv.make_mpf(m_t) for m_t in mw_mpi]
            Mw_iv_sub[idx_s] = mw_iv
            den_spec = (rho - iv.mpf(1)) * (rho ** (n_g - 1))
            spec_pads_mpi = []
            for col in range(dim):
                se = ((8 * half * mw_iv[col]) / den_spec).b
                spec_pads_mpi.append(iv.mpf([-se, se])._mpi_)

            base_mpi = [v._mpi_ for v in I_base_sub[idx_s]]
            psip_nodes = []
            for m in range(n_g):
                th_m = mid + half * xg_u[m]
                wt_m = half * wg_u[m]
                th_f64[node_cursor] = float(th_m.mid)
                wt_f64[node_cursor] = float(wt_m.mid)

                c1_m = iv.cos(th_m)
                s1_m = iv.sin(th_m)
                ck_m, sk_m = iv.mpf(1), iv.mpf(0)
                Pq_m = p_cos_q[0]
                Pqp_m = iv.mpf(0)
                for l_idx in range(1, Nov + 1):
                    if l_idx % 16 == 0:
                        lth = l_idx * th_m
                        ck_m, sk_m = iv.cos(lth), iv.sin(lth)
                    else:
                        ck_m, sk_m = ck_m * c1_m - sk_m * s1_m, sk_m * c1_m + ck_m * s1_m
                    Pq_m += p_cos_q[l_idx] * ck_m
                    Pqp_m -= (l_idx * p_cos_q[l_idx]) * sk_m
                Pq_mpi = Pq_m._mpi_
                Pqp_mpi = Pqp_m._mpi_
                Pq_f64 = float(Pq_m.mid)

                sm_row = S_scaled_mpi[m]
                wm_row = w_rows_mpi[m]
                psip_col_mpi = [_ZERO_MPI] * dim
                for col in range(dim):
                    acc_I = mpi_add(base_mpi[col], spec_pads_mpi[col], prec)
                    for l_g in range(n_g):
                        acc_I = mpi_add(acc_I, mpi_mul(sm_row[l_g], w_rows_mpi[l_g][col], prec), prec)
                    I_iv_mc = iv.make_mpf(acc_I)
                    psi_mid_f64[node_cursor, col] = Pq_f64 * float(I_iv_mc.mid)
                    psip_col_mpi[col] = mpi_add(
                        mpi_mul(Pqp_mpi, acc_I, prec),
                        mpi_mul(Pq_mpi, wm_row[col], prec),
                        prec,
                    )
                psip_nodes.append(psip_col_mpi)
                node_cursor += 1
            psip_mpi_sub[idx_s] = psip_nodes

        ks_grid = np.arange(Nov + 1, dtype=np.float64)[:, None]
        cos_w_mat = np.cos(ks_grid * th_f64[None, :]) * wt_f64[None, :]
        acc_q_f64 = cos_w_mat @ psi_mid_f64
        le_f64 = float(left_edge.mid)
        re_f64 = float(right_edge.mid)
        Pq_0_f64 = float(sum(p_cos_q, iv.mpf(0)).mid)
        Pq_pi_f64 = float(sum((p_cos_q[l] if l % 2 == 0 else -p_cos_q[l] for l in range(Nov + 1)), iv.mpf(0)).mid)
        psi_le_f64 = Pq_0_f64 * np.array([float(v.mid) for v in I_end_left], dtype=np.float64)
        psi_re_f64 = Pq_pi_f64 * np.array([float(v.mid) for v in I_end_right], dtype=np.float64)
        acc_q_f64[0, :] += le_f64 * psi_le_f64 + re_f64 * psi_re_f64
        for k_idx in range(1, Nov + 1):
            int_l_c = math.sin(k_idx * le_f64) / k_idx
            int_r_c = (math.sin(k_idx * re_f64) / k_idx) * (1.0 if k_idx % 2 == 0 else -1.0)
            acc_q_f64[k_idx, :] += int_l_c * psi_le_f64 + int_r_c * psi_re_f64
        acc_q_f64[0, :] *= (1.0 / math.pi)
        acc_q_f64[1:, :] *= (2.0 / math.pi)

        q_iv_cols = []
        q_mpi_pos_cols = []
        for col in range(dim):
            q_col = []
            q_m_pos = []
            for k_idx in range(Nov + 1):
                mv = mp.mpf(float(acc_q_f64[k_idx, col]))
                qv = iv.mpf([mv, mv])
                if qv.a != qv.b:
                    raise AssertionError("Non-zero-width dyadic coefficient in Q_{q,j}")
                q_col.append(qv)
                if k_idx >= 1:
                    q_m_pos.append(qv._mpi_)
            q_iv_cols.append(q_col)
            q_mpi_pos_cols.append(q_m_pos)

        err_p_sq_cols = [iv.mpf(0)] * dim
        sqrt8_iv = 4 * iv.sqrt(iv.mpf(2))
        for idx_s in range(n_subs):
            ta, tb, rho_str = subs[idx_s]
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            rho = iv.mpf(rho_str)
            n_g = raw_s2[idx_s][0]
            xg_u, wg_u = gl_by_n[n_g]
            mw_iv = Mw_iv_sub[idx_s]
            r_ell = half * iv.mpf("0.5") * (rho + iv.mpf(1) / rho)
            im_max = iv.mpf((half * iv.mpf("0.5") * (rho - iv.mpf(1) / rho)).b)
            cosh_vec = []
            for k_idx in range(Nov + 1):
                ek = iv.exp(k_idx * im_max)
                cosh_vec.append(iv.mpf("0.5") * (ek + iv.mpf(1) / ek))
            P_ell = sum((abs(p_cos_q[l_idx]) * cosh_vec[l_idx] for l_idx in range(Nov + 1)), iv.mpf(0))
            Pp_ell = sum((l_idx * abs(p_cos_q[l_idx]) * cosh_vec[l_idx] for l_idx in range(1, Nov + 1)), iv.mpf(0))
            rem_fac_l2 = (iv.sqrt(half) * sqrt8_iv) / ((rho - iv.mpf(1)) * (rho ** (n_g - 1)))

            neg_k_sin_nodes = []
            wt_nodes = []
            for m in range(n_g):
                th_m = mid + half * xg_u[m]
                wt_nodes.append(half * wg_u[m])
                c1_m = iv.cos(th_m)
                s1_m = iv.sin(th_m)
                ck_m, sk_m = iv.mpf(1), iv.mpf(0)
                nks_m = []
                for k_idx in range(1, Nov + 1):
                    if k_idx % 16 == 0:
                        kth = k_idx * th_m
                        ck_m, sk_m = iv.cos(kth), iv.sin(kth)
                    else:
                        ck_m, sk_m = ck_m * c1_m - sk_m * s1_m, sk_m * c1_m + ck_m * s1_m
                    nks_m.append((-k_idx * sk_m)._mpi_)
                neg_k_sin_nodes.append(nks_m)

            psip_nodes = psip_mpi_sub[idx_s]
            base_sub_iv = I_base_sub[idx_s]
            span_ell = half + r_ell
            k_cosh_pos = [k_idx * cosh_vec[k_idx] for k_idx in range(1, Nov + 1)]
            for col in range(dim):
                qm_pos = q_mpi_pos_cols[col]
                q_col = q_iv_cols[col]
                gl_sq = iv.mpf(0)
                for m in range(n_g):
                    nks_m = neg_k_sin_nodes[m]
                    qp_mpi = _ZERO_MPI
                    for idx_k in range(Nov):
                        qp_mpi = mpi_add(qp_mpi, mpi_mul(qm_pos[idx_k], nks_m[idx_k], prec), prec)
                    diff_iv = iv.make_mpf(psip_nodes[m][col]) - iv.make_mpf(qp_mpi)
                    gl_sq += wt_nodes[m] * (diff_iv ** 2)
                I_ell = abs(base_sub_iv[col]) + span_ell * mw_iv[col]
                M_psip = Pp_ell * I_ell + P_ell * mw_iv[col]
                M_qp = sum((abs(q_col[k_idx]) * k_cosh_pos[k_idx - 1] for k_idx in range(1, Nov + 1)), iv.mpf(0))
                l2_sub = iv.sqrt(iv.mpf([0, gl_sq.b])) + rem_fac_l2 * (M_psip + M_qp)
                err_p_sq_cols[col] += iv.mpf([0, (l2_sub ** 2).b])

        # Endpoint collar contributions to ||(tilde_Psi_{q,j} - Q_{q,j})'||_{L^2(0,pi)}^2:
        P_sup_q = sum((abs(c) for c in p_cos_q), iv.mpf(0))
        P_k2_q = sum(((l_idx * l_idx) * abs(p_cos_q[l_idx]) for l_idx in range(1, Nov + 1)), iv.mpf(0))
        E_inf_q = E_L2_q / iv.sqrt(iv.pi) + iv.sqrt(iv.pi) * Ep_L2_panels[pm]
        fac_h1_q = iv.sqrt(iv.mpf(2) / (iv.pi * Nq))
        fac_E_tail = fac_h1_q * (iv.sqrt(iv.pi) * Ep_L2_panels[pm] + E_inf_q)

        # Assemble J_iv rows on panel pm and propagate dL_cur & leak_cols!
        for col in range(dim):
            q_col = q_iv_cols[col]
            Q_k2_col = sum(((k_idx * k_idx) * abs(q_col[k_idx]) for k_idx in range(1, Nov + 1)), iv.mpf(0))
            if pm == 0:
                b_l0 = P_k2_q * left_edge * iv.mpf(rad_l_w_cols[col]) + P_sup_q * w0_sup_cols[col] + Q_k2_col * left_edge
                col_sq_l = left_edge * (b_l0 ** 2)
            elif pm < 4:
                s_lq = P_k2_q * iv.mpf(rad_l_w_cols[col]) + P_sup_q * sl_0_cols[col] + Q_k2_col
                col_sq_l = ((s_lq ** 2) * (left_edge ** 3)) / 3
            else:
                s_l4 = P_k2_q * abs(I_end_left[col]) + P_sup_q * sl_0_cols[col] + Q_k2_col
                col_sq_l = ((s_l4 ** 2) * (left_edge ** 3)) / 3

            I_R_sup = abs(I_end_right[col]) if pm < 4 else iv.mpf(rad_r_w_cols[col])
            s_rq = P_k2_q * I_R_sup + P_sup_q * sl_pi_cols[col] + Q_k2_col
            col_sq_r = ((s_rq ** 2) * (right_edge ** 3)) / 3
            tot_err_p_sq = err_p_sq_cols[col] + iv.mpf([0, col_sq_l.b]) + iv.mpf([0, col_sq_r.b])

            dL_0 = dL_start_q[col]
            for r in range(Nq + 1):
                sgn = iv.mpf(1) if r % 2 == 0 else iv.mpf(-1)
                cr_pi = iv.mpf(1) / iv.pi if r == 0 else iv.mpf(2) / iv.pi
                if pm < 4:
                    dphi_r = dL_0 * Phi_hat_S[pm][r] + (sgn * cr_pi) * fubini_proj_q[r][col]
                else:
                    dphi_r = dL_0 * Phi_hat_S[pm][r] - (sgn * cr_pi) * fubini_proj_q[r][col]
                J_iv[r0_q + r][col] -= dphi_r

            if pm < 4:
                dL_cur[col] = dL_0 + int_w_q[col]

            w_L2_col = iv.sqrt(iv.mpf([0, int_w_sq_q[col].b]))
            q_tail_mid = sum((abs(q_col[k_idx]) for k_idx in range(Nq + 1, Nov + 1)), iv.mpf(0))
            err_p_L2 = iv.sqrt(iv.mpf([0, tot_err_p_sq.b]))
            leak_psi_col = q_tail_mid + fac_h1_q * err_p_L2 + fac_E_tail * w_L2_col
            leak_cols[col] += abs(dL_0) * Y_tail_by_panel[pm] + leak_psi_col

    # Convert J_iv -> exact zero-width J_mid, J_rad and leak in dps_out:
    iv.dps = dps_out
    mp.dps = dps_out + 15
    J_mid = [[iv.mpf(0)] * dim for _ in range(dim)]
    J_rad = [[iv.mpf(0)] * dim for _ in range(dim)]
    max_jrad = mp.mpf(0)
    for i in range(dim):
        for j in range(dim):
            m_ij, r_ij = _iv_mid_rad(J_iv[i][j])
            if mp.mpf(r_ij.b) > max_jrad:
                max_jrad = mp.mpf(r_ij.b)
            J_mid[i][j] = m_ij
            J_rad[i][j] = r_ij

    leak_max_b = max(v.b for v in leak_cols)
    leak_iv = iv.mpf([leak_max_b, leak_max_b])
    leak_p_iv = iv.mpf([leak_cols[n_coeff].b, leak_cols[n_coeff].b])
    leak_lam_iv = iv.mpf([leak_cols[n_coeff + 1].b, leak_cols[n_coeff + 1].b])

    mp.dps, iv.dps = old_mp, old_iv
    return {
        "J_iv": J_iv,
        "J_mid": J_mid,
        "J_rad": J_rad,
        "max_J_rad": float(max_jrad),
        "leak": leak_iv,
        "leak_p_col": leak_p_iv,
        "leak_lam0_col": leak_lam_iv,
        "leak_by_col_max_coeff": float(max(v.b for v in leak_cols[:n_coeff])),
        "elapsed_step2": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# 4. Step 3: Cushion-Free Continuum All-k Z_1 Across All 5 Panels (E5)
# ---------------------------------------------------------------------------

def _bessel_tail_mvt_dual(
    eval_dual_fn, N_cut: int, n_boxes: int = 256,
    collar_left: iv.mpf | None = None, collar_sup_left: iv.mpf | None = None,
    collar_right: iv.mpf | None = None, collar_sup_right: iv.mpf | None = None,
    extra_L2_rad: iv.mpf | None = None,
    extra_int_sq: iv.mpf | None = None,
    grade_left: bool = False,
    grade_right: bool = False,
) -> iv.mpf:
    """
    Rigorous cushion-free upper bound on sqrt(sum_{k > N_cut} c_k(W)^2), c_k = (2/pi)*int_0^pi W(phi)*cos(k*phi) dphi.
    Supports optional dyadic endpoint grading (grade_left / grade_right) down to a0 / pi - b0 so adjacent
    off-panel kernels with small separation d_x >= 3e-6 are resolved smoothly without collar overestimation.
    """
    a0 = collar_left if collar_left is not None else iv.mpf(0)
    b0 = collar_right if collar_right is not None else iv.mpf(0)

    phi_boxes = []
    l_end = a0
    if grade_left:
        d_min_l = max(a0.b, mp.mpf(2) ** (-16))
        if d_min_l > a0.b:
            sp_0 = iv.mpf([d_min_l, d_min_l]) - a0
            for k in range(2):
                phi_boxes.append((a0 + sp_0 * k / 2, a0 + sp_0 * (k + 1) / 2))
            cur_l = iv.mpf([d_min_l, d_min_l])
        else:
            cur_l = a0
        while (2 * cur_l).b < mp.mpf("0.25"):
            nsub_l = 2 if cur_l.b < (mp.mpf(2) ** (-8)) else 4
            for k in range(nsub_l):
                phi_boxes.append((cur_l * (iv.mpf(1) + iv.mpf(k) / nsub_l), cur_l * (iv.mpf(1) + iv.mpf(k + 1) / nsub_l)))
            cur_l = 2 * cur_l
        for k in range(4):
            phi_boxes.append((cur_l + (iv.mpf("0.25") - cur_l) * k / 4, cur_l + (iv.mpf("0.25") - cur_l) * (k + 1) / 4))
        l_end = iv.mpf("0.25")

    r_boxes = []
    r_start = iv.pi - b0
    if grade_right:
        d_min_r = max(b0.b, mp.mpf(2) ** (-16))
        r_pts = []
        if d_min_r > b0.b:
            sp_r0 = iv.mpf([d_min_r, d_min_r]) - b0
            for k in range(2):
                r_boxes.append((iv.pi - iv.mpf([d_min_r, d_min_r]) + sp_r0 * k / 2, iv.pi - iv.mpf([d_min_r, d_min_r]) + sp_r0 * (k + 1) / 2))
            cur_r = iv.mpf([d_min_r, d_min_r])
        else:
            cur_r = b0
        r_pts.append(cur_r)
        while (2 * cur_r).b < mp.mpf("0.25"):
            cur_r = 2 * cur_r
            r_pts.append(cur_r)
        r_pts.append(iv.mpf("0.25"))
        graded_r = []
        for dhi, dlo in zip(reversed(r_pts[1:]), reversed(r_pts[:-1])):
            sp_d = dhi - dlo
            nsub_r = 2 if dhi.b <= (mp.mpf(2) ** (-8)) else 4
            for k in range(nsub_r):
                graded_r.append((iv.pi - dhi + sp_d * k / nsub_r, iv.pi - dhi + sp_d * (k + 1) / nsub_r))
        r_boxes = graded_r + r_boxes
        r_start = iv.pi - iv.mpf("0.25")

    span_mid = r_start - l_end
    for r in range(n_boxes):
        phi_boxes.append((l_end + span_mid * r / n_boxes, l_end + span_mid * (r + 1) / n_boxes))
    phi_boxes.extend(r_boxes)

    mids = [(pa + pb) * iv.mpf("0.5") for pa, pb in phi_boxes]
    dels = [(pb - pa) * iv.mpf("0.5") for pa, pb in phi_boxes]
    mid_vals = [eval_dual_fn(DualIV(m, iv.mpf(0))) for m in mids]

    # Concrete zero-width dyadic polynomial coefficients p_k (P(phi) = sum_{k=0}^{N_cut} p_k cos(k*phi))
    wts_m = [mp.mpf((2 * d).mid) for d in dels]
    mids_m = [mp.mpf(m.mid) for m in mids]
    p_coeffs = []
    for k in range(N_cut + 1):
        fac = (mp.mpf(1) / mp.pi) if k == 0 else (mp.mpf(2) / mp.pi)
        s = mp.mpf(0)
        for wt_i, m_i, mv in zip(wts_m, mids_m, mid_vals):
            s += wt_i * mp.mpf(mv.v.mid) * mp.cos(k * m_i)
        pk = fac * s
        p_coeffs.append(iv.mpf([pk, pk]))

    int_sq = iv.mpf(0)
    p_l1 = None
    if collar_left is not None and collar_sup_left is not None and collar_left.b > 0:
        p_l1 = sum((abs(pk) for pk in p_coeffs), iv.mpf(0))
        int_sq += (collar_left * ((collar_sup_left + p_l1) ** 2)).b
    if collar_right is not None and collar_sup_right is not None and collar_right.b > 0:
        if p_l1 is None:
            p_l1 = sum((abs(pk) for pk in p_coeffs), iv.mpf(0))
        int_sq += (collar_right * ((collar_sup_right + p_l1) ** 2)).b

    for r, (pa, pb) in enumerate(phi_boxes):
        m_iv = mids[r]
        del_r = dels[r]
        d2 = del_r ** 2
        d3_23 = (iv.mpf(2) / 3) * (del_r ** 3)
        phi_box = iv.mpf([pa.a, pb.b])
        w_mid = mid_vals[r].v
        w_box_d = eval_dual_fn(DualIV(phi_box, iv.mpf(1)))

        pm_v = p_coeffs[0]
        pp_box = iv.mpf(0)
        for k in range(1, N_cut + 1):
            pk = p_coeffs[k]
            pm_v += pk * iv.cos(k * m_iv)
            pp_box -= (k * pk) * iv.sin(k * phi_box)

        a_r = w_mid - pm_v
        D_r = w_box_d.d - pp_box
        b_mid_iv, eps_r = _iv_mid_rad(D_r)
        abs_a = iv.mpf(abs(a_r).b)
        abs_b = abs(b_mid_iv)

        sub_int = (
            2 * del_r * (abs_a ** 2)
            + d3_23 * (abs_b ** 2)
            + 2 * eps_r * (abs_a * d2 + abs_b * d3_23)
            + d3_23 * (eps_r ** 2)
        )
        int_sq += sub_int.b

    main_tail = iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, int_sq.b]))
    if extra_int_sq is not None and extra_int_sq.b > 0:
        main_tail += iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, extra_int_sq.b]))
    if extra_L2_rad is not None and extra_L2_rad.b > 0:
        main_tail += iv.sqrt(iv.mpf(2)) * iv.mpf([0, extra_L2_rad.b])
    return iv.mpf([0, main_tail.b])


def _iv_asin_full(xv: iv.mpf) -> iv.mpf:
    """Certified outward-rounded monotone arcsin([xa, xb]) on [0, 1] via IVT endpoint check on iv.sin."""
    xa = min(mp.mpf(1), max(mp.mpf(0), mp.mpf(xv.a)))
    xb = min(mp.mpf(1), max(mp.mpf(0), mp.mpf(xv.b)))
    eps = mp.power(10, -(iv.dps - 2))
    pi_half_hi = (iv.pi * iv.mpf("0.5")).b
    pi_half_lo = (iv.pi * iv.mpf("0.5")).a

    if xa == 0:
        lo_c = mp.mpf(0)
    elif xa >= mp.mpf(1):
        lo_c = pi_half_lo
    else:
        lo_c = max(mp.mpf(0), mp.asin(xa) - eps)
        if lo_c > 0 and not (iv.sin(iv.mpf([lo_c, lo_c])).b <= xa):
            lo_c = max(mp.mpf(0), lo_c - 1000 * eps)
            if lo_c > 0 and not (iv.sin(iv.mpf([lo_c, lo_c])).b <= xa):
                lo_c = mp.mpf(0)

    if xb >= mp.mpf(1):
        hi_c = pi_half_hi
    else:
        cand_hi = mp.asin(xb) + eps
        if cand_hi >= pi_half_lo:
            hi_c = pi_half_hi
        elif iv.sin(iv.mpf([cand_hi, cand_hi])).a >= xb:
            hi_c = cand_hi
        else:
            cand_hi2 = cand_hi + 1000 * eps
            if cand_hi2 >= pi_half_lo:
                hi_c = pi_half_hi
            elif iv.sin(iv.mpf([cand_hi2, cand_hi2])).a >= xb:
                hi_c = cand_hi2
            else:
                hi_c = pi_half_hi
    return iv.mpf([lo_c, hi_c])


def _sinc_half_dual(arg_d):
    """
    Exact monotone DualIV / BiDualIV enclosure of sinc(z) = sin(z) / z on z in [0, pi]:
      - sinc(z) = int_0^1 cos(s*z) ds is strictly decreasing on [0, pi];
      - sinc'(z) = -int_0^1 s*sin(s*z) ds is strictly decreasing on [0, 2.0]
        (since sinc''(z) < 0 on (0, 2.0815]), and smooth without small denominators on [1.5, pi];
      - sinc''(z) = -int_0^1 s^2*cos(s*z) ds in [-1/3, -1/3 + z^2/10] for z <= 1e-3 and smooth above 1e-3.
    """
    za = max(mp.mpf(0), arg_d.v.a)
    zb = max(mp.mpf(0), arg_d.v.b)
    if zb > iv.pi.b + mp.mpf("1e-10"):
        raise AssertionError(f"_sinc_half_dual argument exceeds pi: [{za}, {zb}]")

    def _pt(c_mp):
        c = iv.mpf([c_mp, c_mp])
        if c_mp == 0:
            return iv.mpf(1), iv.mpf(0)
        if c_mp <= mp.mpf("1e-4"):
            v = iv.mpf(1) - (c ** 2) / 6 + iv.mpf([0, ((c ** 4) / 120).b])
            dv = -c / 3 + iv.mpf([0, ((c ** 3) / 30).b])
            return v, dv
        sc, cc = iv.sin(c), iv.cos(c)
        return sc / c, (c * cc - sc) / (c ** 2)

    va, dva = _pt(za)
    vb, dvb = _pt(zb)
    v_iv = iv.mpf([vb.a, va.b])
    if zb <= mp.mpf("2.0"):
        dv_iv = iv.mpf([dvb.a, dva.b])
    elif za >= mp.mpf("1.5"):
        z_hi = iv.mpf([za, zb])
        dv_iv = (z_hi * iv.cos(z_hi) - iv.sin(z_hi)) / (z_hi ** 2)
    else:
        _, dv_mid = _pt(mp.mpf("1.5"))
        dv_lo = iv.mpf([dv_mid.a, dva.b])
        z_hi = iv.mpf([mp.mpf("1.5"), zb])
        dv_hi = (z_hi * iv.cos(z_hi) - iv.sin(z_hi)) / (z_hi ** 2)
        dv_iv = iv.mpf([min(dv_lo.a, dv_hi.a), max(dv_lo.b, dv_hi.b)])
    if isinstance(arg_d, BiDualIV):
        cut = mp.mpf("1e-3")
        if zb <= cut:
            zb_iv = iv.mpf([zb, zb])
            d2_iv = -iv.mpf(1) / 3 + iv.mpf([0, ((zb_iv ** 2) / 10).b])
        elif za >= cut:
            z_iv = iv.mpf([za, zb])
            d2_iv = ((iv.mpf(2) - z_iv ** 2) * iv.sin(z_iv) - 2 * z_iv * iv.cos(z_iv)) / (z_iv ** 3)
        else:
            d2_lo = -iv.mpf(1) / 3 + iv.mpf([0, (iv.mpf(cut) ** 2 / 10).b])
            z_hi = iv.mpf([cut, zb])
            d2_hi = ((iv.mpf(2) - z_hi ** 2) * iv.sin(z_hi) - 2 * z_hi * iv.cos(z_hi)) / (z_hi ** 3)
            d2_iv = iv.mpf([min(d2_lo.a, d2_hi.a), max(d2_lo.b, d2_hi.b)])
        return BiDualIV(v_iv, dv_iv * arg_d.d1, dv_iv * arg_d.d2, dv_iv * arg_d.d12 + d2_iv * arg_d.d1 * arg_d.d2)
    return DualIV(v_iv, dv_iv * arg_d.d)


def _pow_gt1_dual(x_d, expo: iv.mpf):
    """Exact monotone DualIV / BiDualIV of x^expo on x >= 0 (expo > 1 for DualIV, expo > 2 for BiDualIV)."""
    xv = iv.mpf([max(x_d.v.a, mp.mpf(0)), max(x_d.v.b, mp.mpf(0))])
    if isinstance(x_d, BiDualIV):
        if not (expo.a > 2):
            raise AssertionError(f"_pow_gt1_dual BiDualIV requires expo > 2, got {expo}")
        p0 = xv ** expo
        p1 = expo * (xv ** (expo - iv.mpf(1)))
        p2 = expo * (expo - iv.mpf(1)) * (xv ** (expo - iv.mpf(2)))
        return BiDualIV(p0, p1 * x_d.d1, p1 * x_d.d2, p1 * x_d.d12 + p2 * x_d.d1 * x_d.d2)
    if not (expo.a > 1):
        raise AssertionError(f"_pow_gt1_dual requires expo > 1, got {expo}")
    return DualIV(xv ** expo, (expo * (xv ** (expo - iv.mpf(1)))) * x_d.d)


def _pow_secant_dual(u_d: DualIV, gamma: iv.mpf, one_minus_u_d: DualIV | None = None) -> DualIV:
    """
    Exact monotone DualIV enclosure of g(u) = (1 - (1 - u)^gamma) / u for u in [0, 1] and gamma > 3:
      g(u)  = gamma * int_0^1 (1 - s*u)^(gamma - 1) ds  (strictly decreasing on [0, 1]),
      g'(u) = -gamma*(gamma-1) * int_0^1 s*(1 - s*u)^(gamma - 2) ds  (strictly increasing on [0, 1], since g'' > 0).
    """
    if not (gamma.a > 3):
        raise AssertionError(f"_pow_secant_dual requires gamma > 3, got {gamma}")
    ua = min(mp.mpf(1), max(mp.mpf(0), u_d.v.a))
    ub = min(mp.mpf(1), max(mp.mpf(0), u_d.v.b))
    g2 = gamma * (gamma - iv.mpf(1)) / 2
    g3 = g2 * (gamma - iv.mpf(2)) / 3
    g4 = g3 * (gamma - iv.mpf(3)) / 4

    def _pt(c_mp):
        c = iv.mpf([c_mp, c_mp])
        if c_mp == 0:
            return gamma, -g2
        if c_mp == 1:
            return iv.mpf(1), iv.mpf(-1)
        if c_mp <= mp.mpf("1e-4"):
            gv = gamma - g2 * c + g3 * (c ** 2) - iv.mpf([0, (g4 * (c ** 3)).b])
            gpv = -g2 + 2 * g3 * c - iv.mpf([0, (3 * g4 * (c ** 2)).b])
            return gv, gpv
        om = iv.mpf(1) - c
        om_g = om ** gamma
        return (iv.mpf(1) - om_g) / c, (gamma * c * (om ** (gamma - iv.mpf(1))) - (iv.mpf(1) - om_g)) / (c ** 2)

    ga, gpa = _pt(ua)
    gb, gpb = _pt(ub)
    return DualIV(iv.mpf([gb.a, ga.b]), iv.mpf([gpa.a, gpb.b]) * u_d.d)


def _make_phi_superboxes(a0_l: iv.mpf, a0_r: iv.mpf) -> list[tuple[iv.mpf, iv.mpf]]:
    """
    Dyadic-near-endpoints + uniform-interior partition of [a0_l, pi - a0_r] (with a0_l = a0_r = 2^-14)
    so pb / pa <= 2 near 0 and (pi - pa) / (pi - pb) <= 2 near pi.
    """
    boxes = []
    cur = a0_l
    q_cut = iv.mpf("0.25")
    while (2 * cur).b < q_cut.a:
        nxt = 2 * cur
        boxes.append((cur, nxt))
        cur = nxt
    boxes.append((cur, q_cut))
    r_start = iv.pi - q_cut
    for k in range(16):
        boxes.append((q_cut + (r_start - q_cut) * k / 16, q_cut + (r_start - q_cut) * (k + 1) / 16))
    r_pts = [a0_r]
    rc = a0_r
    while (2 * rc).b < q_cut.a:
        rc = 2 * rc
        r_pts.append(rc)
    r_pts.append(q_cut)
    for d_hi, d_lo in zip(reversed(r_pts[1:]), reversed(r_pts[:-1])):
        boxes.append((iv.pi - d_hi, iv.pi - d_lo))
    return boxes


def compute_rigorous_Z1_iv(
    z_bar: list[iv.mpf], edges: list[iv.mpf], N_list: list[int],
    C_hp: iv.mpf, A_S_mid: list[list[iv.mpf]], step1_info: dict, dps_out: int = 60,
    c2_info: dict | None = None,
) -> tuple[iv.mpf, list[dict], dict]:
    """
    Certify (E5): for every tail basis vector e_j (j not in finS),
      sum_{i in finS} |sum_{k in finS} A_S[i][k] * (DF(z_bar) e_j)_k|
      + tailNorm_S(e_j - DF(z_bar) e_j) <= Z_1,
    with zero unproved quadrature remainders and zero magic cushions.
    """
    t0 = time.time()
    old_mp, old_iv = mp.dps, iv.dps
    iv.dps = 28
    mp.dps = 40

    offsets = []
    off = 0
    for Nm in N_list:
        offsets.append((off, off + Nm + 1))
        off += Nm + 1
    n_coeff = off
    dim = n_coeff + 2

    z_loc = [iv.mpf([v.a, v.b]) for v in z_bar]
    a_panels = [z_loc[r0:r1] for r0, r1 in offsets]
    p_bar = z_loc[n_coeff]
    lam0 = z_loc[n_coeff + 1]
    edges_loc = [iv.mpf([e.a, e.b]) for e in edges]
    C_hp_loc = iv.mpf([C_hp.a, C_hp.b])
    c0a_loc = C_hp_loc * iv.mpf("0.25")
    R = iv.mpf(17)
    beta = (p_bar - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    R_mb = R ** (-beta)

    Up0 = iv.mpf([step1_info["Up0"].a, step1_info["Up0"].b])
    cl_hat = iv.mpf([step1_info["c_l_hat"].a, step1_info["c_l_hat"].b])
    V_mins = [iv.mpf([v.a, v.b]) for v in step1_info["V_min_by_panel"]]
    Phi_inf = [iv.mpf([0, v.b]) for v in step1_info["Phi_inf_panels"]]
    Phip_inf = [iv.mpf([0, v.b]) for v in step1_info["Phip_inf_panels"]]
    Phi_l1 = [iv.mpf([0, v.b]) for v in step1_info["Phi_l1_panels"]]
    P_cos_panels = [[iv.mpf([v.a, v.b]) for v in pan] for pan in step1_info["P_cos_panels"]]
    E_L2_panels = [iv.mpf([0, v.b]) for v in step1_info["E_L2_panels"]]
    Y_tail_by_panel = [iv.mpf([0, v.b]) for v in step1_info["Y_tail_by_panel"]]

    A_loc = [[iv.mpf([A_S_mid[i][j].a, A_S_mid[i][j].b]) for j in range(dim)] for i in range(dim)]

    # Column l1 norms of A_S by panel and mode:
    cn_by_panel = []
    for pm, (r0, r1) in enumerate(offsets):
        cn_by_panel.append([sum((abs(A_loc[row][col]) for row in range(dim)), iv.mpf(0)) for col in range(r0, r1)])
    cn_p = sum((abs(A_loc[row][n_coeff]) for row in range(dim)), iv.mpf(0))
    max_cn_panel = [max(cns, key=lambda x: x.b) for cns in cn_by_panel]

    w_cs_full = [
        iv.sqrt(sum(((cn_by_panel[qm][j] / j) ** 2 for j in range(1, N_list[qm] + 1)), iv.mpf(0))) * iv.sqrt(iv.mpf(2) / iv.pi)
        + iv.sqrt(iv.mpf(2) / (iv.pi * N_list[qm]))
        for qm in range(5)
    ]
    J_off_cuts = [10, 6, 4, 4, 0]
    w_cs_off = [
        iv.sqrt(sum(((cn_by_panel[qm][j] / j) ** 2 for j in range(J_off_cuts[qm] + 1, N_list[qm] + 1)), iv.mpf(0))) * iv.sqrt(iv.mpf(2) / iv.pi)
        + iv.sqrt(iv.mpf(2) / (iv.pi * N_list[qm]))
        for qm in range(5)
    ]

    # Exact continuum rank-1 shift norms:
    # - norm_A_afp (Panel 0 self-panel rank-1 shift): low modes 0 <= j <= J_self_max_by_pm[0] on Panel 0
    #   (where B_{0,j}^+ = (pi/c_j)*(-1)^j*Phi_hat_{0,j} - B_{0,j}^- is split) plus ALL modes & tails on Panels 1..4;
    # - norm_A_after[m] (qm < m, from_zero=False): ALL modes & tails on panels q > m;
    # - norm_A_ge[m] (qm > m, from_zero=True): low modes 0 <= j <= J_off_cuts[m] on panel m plus ALL modes & tails on q > m.
    J_self_max_by_pm = [26, 10, 8, 8, 8]
    Phi_hat_S_flat = []
    for idx in range(n_coeff):
        fm = iv.mpf([step1_info["f_mid"][idx].a, step1_info["f_mid"][idx].b])
        fr = iv.mpf([0, step1_info["f_rad"][idx].b])
        Phi_hat_S_flat.append(z_loc[idx] - (fm + iv.mpf([-fr.b, fr.b])))

    v_all_S = [iv.mpf(0)] * dim
    r0_0, _r1_0 = offsets[0]
    for j in range(J_self_max_by_pm[0] + 1):
        v_all_S[r0_0 + j] = Phi_hat_S_flat[r0_0 + j]
    for q in range(1, 5):
        r0_q, r1_q = offsets[q]
        for idx in range(r0_q, r1_q):
            v_all_S[idx] = Phi_hat_S_flat[idx]
    norm_A_afp = (
        sum((abs(sum((A_loc[row][col] * v_all_S[col] for col in range(dim)), iv.mpf(0))) for row in range(dim)), iv.mpf(0))
        + sum(Y_tail_by_panel[1:], iv.mpf(0))
    )
    norm_A_after = []
    norm_A_ge = []
    for m in range(5):
        v_gt = [iv.mpf(0)] * dim
        tail_gt = iv.mpf(0)
        for q in range(m + 1, 5):
            r0, r1 = offsets[q]
            for idx in range(r0, r1):
                v_gt[idx] = Phi_hat_S_flat[idx]
            tail_gt += Y_tail_by_panel[q]
        norm_q = sum((abs(sum((A_loc[row][col] * v_gt[col] for col in range(dim)), iv.mpf(0))) for row in range(dim)), iv.mpf(0)) + tail_gt
        norm_A_after.append(norm_q)

        v_ge = [iv.mpf(0)] * dim
        r0_m, _r1_m = offsets[m]
        for j in range(J_off_cuts[m] + 1):
            v_ge[r0_m + j] = Phi_hat_S_flat[r0_m + j]
        tail_ge = iv.mpf(0)
        for q in range(m + 1, 5):
            r0, r1 = offsets[q]
            for idx in range(r0, r1):
                v_ge[idx] = Phi_hat_S_flat[idx]
            tail_ge += Y_tail_by_panel[q]
        norm_ge_q = sum((abs(sum((A_loc[row][col] * v_ge[col] for col in range(dim)), iv.mpf(0))) for row in range(dim)), iv.mpf(0)) + tail_ge
        norm_A_ge.append(norm_ge_q)

    # Smooth certified cosine polynomials invV2_cos_panels[q](eta) for V_q(eta)^(-2)
    # (with sum_k invV2_cos_panels[0][k] == 1 identically on Panel 0), certified uniform error
    # eps_invV2_panels[q], and tight 64-box enclosures V_boxes_64 / u4_boxes_64 from Step 1:
    invV2_cos_panels = [[iv.mpf([v.a, v.b]) for v in pan] for pan in step1_info["invV2_cos_panels"]]
    eps_invV2_panels = [iv.mpf([0, v.b]) for v in step1_info["eps_invV2_panels"]]
    V_boxes_64 = [[iv.mpf([v.a, v.b]) for v in pan] for pan in step1_info["V_boxes_64"]]
    u4_boxes_64 = [iv.mpf([v.a, v.b]) for v in step1_info["u4_boxes_64"]]
    invV2_k_panels = [[k * vc_q[k] for k in range(len(vc_q))] for vc_q in invV2_cos_panels]
    invV2_k2_panels = [[(k * k) * vc_q[k] for k in range(len(vc_q))] for vc_q in invV2_cos_panels]

    # Precompute certified K_tab = 1536 MVT bin-hull tables on [0, pi] for invV2_cos_panels,
    # P_cos_panels, and B_poly_tables (eliminates multi-mode Fourier interval blowup on wide boxes):
    K_tab = 1536
    pi_hi_mp = mp.mpf(iv.pi.b)
    inv_pi_f = 1.0 / math.pi
    tab_lo_b = [mp.mpf((iv.pi * i / K_tab).a) for i in range(K_tab)]
    tab_hi_b = [mp.mpf((iv.pi * (i + 1) / K_tab).b) for i in range(K_tab)]
    tab_m_pts = []
    tab_rads = []
    tab_c1s = []
    tab_s1s = []
    for i in range(K_tab):
        b_tab_i = iv.mpf([tab_lo_b[i], tab_hi_b[i]])
        m_pt, rad_i = _iv_mid_rad(b_tab_i)
        tab_m_pts.append(m_pt)
        tab_rads.append(rad_i)
        tab_c1s.append(iv.cos(m_pt))
        tab_s1s.append(iv.sin(m_pt))

    def _tab_bin_range(eta_v: iv.mpf) -> tuple[int, int]:
        ea_mp = mp.mpf(eta_v.a)
        eb_mp = mp.mpf(eta_v.b)
        if ea_mp < -mp.mpf("1e-10") or eb_mp > pi_hi_mp + mp.mpf("1e-10"):
            raise AssertionError(f"Angle interval {eta_v} out of [0, pi]")
        a_cl = max(mp.mpf(0), min(pi_hi_mp, ea_mp))
        b_cl = max(a_cl, min(pi_hi_mp, eb_mp))
        i0 = max(0, min(K_tab - 1, int(float(a_cl) * inv_pi_f * K_tab)))
        while i0 > 0 and a_cl < tab_lo_b[i0]:
            i0 -= 1
        while i0 + 1 < K_tab and a_cl > tab_hi_b[i0]:
            i0 += 1
        i1 = max(i0, min(K_tab - 1, int(float(b_cl) * inv_pi_f * K_tab)))
        while i1 + 1 < K_tab and b_cl > tab_hi_b[i1]:
            i1 += 1
        while i1 > i0 and b_cl < tab_lo_b[i1]:
            i1 -= 1
        return i0, i1

    def _build_cos_poly_table(coeffs: list[iv.mpf]):
        n_c = len(coeffs) - 1
        kc = [k * coeffs[k] for k in range(n_c + 1)]
        k2c = [(k * k) * coeffs[k] for k in range(n_c + 1)]
        m3 = sum(((k ** 3) * abs(coeffs[k]) for k in range(1, n_c + 1)), iv.mpf(0))
        g0_lo, g0_hi = [], []
        g1_lo, g1_hi = [], []
        g2_lo, g2_hi = [], []
        g0_iv = []
        for i in range(K_tab):
            m_pt = tab_m_pts[i]
            rad_i = tab_rads[i]
            c1, s1 = tab_c1s[i], tab_s1s[i]
            ck, sk = iv.mpf(1), iv.mpf(0)
            v0 = coeffs[0]
            v1 = iv.mpf(0)
            v2 = iv.mpf(0)
            for k in range(1, n_c + 1):
                if k % 16 == 0:
                    ck, sk = iv.cos(k * m_pt), iv.sin(k * m_pt)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                v0 += coeffs[k] * ck
                v1 -= kc[k] * sk
                v2 -= k2c[k] * ck
            r2 = mp.mpf((rad_i * m3).b)
            b2 = v2 + iv.mpf([-r2, r2])
            r1 = mp.mpf((rad_i * abs(b2)).b)
            b1 = v1 + iv.mpf([-r1, r1])
            r0 = mp.mpf((rad_i * abs(b1)).b)
            b0 = v0 + iv.mpf([-r0, r0])
            g0_iv.append(b0)
            g0_lo.append(mp.mpf(b0.a))
            g0_hi.append(mp.mpf(b0.b))
            g1_lo.append(mp.mpf(b1.a))
            g1_hi.append(mp.mpf(b1.b))
            g2_lo.append(mp.mpf(b2.a))
            g2_hi.append(mp.mpf(b2.b))
        return (g0_lo, g0_hi, g1_lo, g1_hi, g2_lo, g2_hi, g0_iv)

    invV2_tabs = [_build_cos_poly_table(invV2_cos_panels[pm]) for pm in range(5)]
    P_cos_tabs = [_build_cos_poly_table(P_cos_panels[pm]) for pm in range(5)]

    def eval_invPV2_dual(pm: int, eta_d):
        vc_q = invV2_cos_panels[pm]
        eta_v = eta_d.v
        is_bd = isinstance(eta_d, BiDualIV)
        need_d = (not (eta_d.d1.a == 0 and eta_d.d1.b == 0 and eta_d.d2.a == 0 and eta_d.d2.b == 0 and eta_d.d12.a == 0 and eta_d.d12.b == 0)) if is_bd else (not (eta_d.d.a == 0 and eta_d.d.b == 0))
        if (eta_v.b - eta_v.a) < mp.mpf("1e-10"):
            n_v = len(vc_q) - 1
            pv_v = vc_q[0]
            dpv_v = iv.mpf(0)
            d2pv_v = iv.mpf(0)
            kvc_q = invV2_k_panels[pm]
            k2vc_q = invV2_k2_panels[pm]
            c1 = iv.cos(eta_v)
            s1 = iv.sin(eta_v)
            ck, sk = iv.mpf(1), iv.mpf(0)
            for k in range(1, n_v + 1):
                if k % 16 == 0:
                    keth = k * eta_v
                    ck = iv.cos(keth)
                    sk = iv.sin(keth)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                pv_v += vc_q[k] * ck
                if need_d:
                    dpv_v -= kvc_q[k] * sk
                    if is_bd:
                        d2pv_v -= k2vc_q[k] * ck
        else:
            i0, i1 = _tab_bin_range(eta_v)
            g0_lo, g0_hi, g1_lo, g1_hi, g2_lo, g2_hi, _ = invV2_tabs[pm]
            sl = slice(i0, i1 + 1)
            pv_v = iv.mpf([min(g0_lo[sl]), max(g0_hi[sl])])
            dpv_v = iv.mpf([min(g1_lo[sl]), max(g1_hi[sl])]) if need_d else iv.mpf(0)
            d2pv_v = iv.mpf([min(g2_lo[sl]), max(g2_hi[sl])]) if (need_d and is_bd) else iv.mpf(0)
        if is_bd:
            if not need_d:
                return BiDualIV(pv_v)
            return BiDualIV(pv_v, dpv_v * eta_d.d1, dpv_v * eta_d.d2, dpv_v * eta_d.d12 + d2pv_v * eta_d.d1 * eta_d.d2)
        return DualIV(pv_v, dpv_v * eta_d.d if need_d else iv.mpf(0))

    B_poly_tables = [
        _get_B_antideriv_table(P_cos_panels[pm], J_self_max_by_pm[pm])
        for pm in range(5)
    ]

    B_bin_tables = []
    for pm in range(5):
        j_max_pm = J_self_max_by_pm[pm]
        b0_pm, sparse_pm = B_poly_tables[pm]
        max_m_pm = len(P_cos_panels[pm]) - 1 + j_max_pm
        p_bins_pm = P_cos_tabs[pm][6]
        bm_lo_j = [[] for _ in range(j_max_pm + 1)]
        bm_hi_j = [[] for _ in range(j_max_pm + 1)]
        bp_lo_j = [[] for _ in range(j_max_pm + 1)]
        bp_hi_j = [[] for _ in range(j_max_pm + 1)]
        for i in range(K_tab):
            m_pt = tab_m_pts[i]
            rad_i = tab_rads[i]
            b_iv = iv.mpf([tab_lo_b[i], tab_hi_b[i]])
            c1, s1 = tab_c1s[i], tab_s1s[i]
            ck, sk = iv.mpf(1), iv.mpf(0)
            s_arr_i = [iv.mpf(0)] * (max_m_pm + 1)
            for m_k in range(1, max_m_pm + 1):
                if m_k % 16 == 0:
                    ck, sk = iv.cos(m_k * m_pt), iv.sin(m_k * m_pt)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                s_arr_i[m_k] = sk
            p_abs_i = abs(p_bins_pm[i])
            for j in range(j_max_pm + 1):
                acc_m = b0_pm[j] * m_pt
                for m_k, c_v in sparse_pm[j]:
                    acc_m += c_v * s_arr_i[m_k]
                cj_b = iv.mpf(1) if j == 0 else iv.cos(j * b_iv)
                rb_j = mp.mpf((rad_i * p_abs_i * abs(cj_b)).b)
                bm_box = acc_m + iv.mpf([-rb_j, rb_j])
                bp_box = b0_pm[j] * iv.pi - bm_box
                bm_lo_j[j].append(mp.mpf(bm_box.a))
                bm_hi_j[j].append(mp.mpf(bm_box.b))
                bp_lo_j[j].append(mp.mpf(bp_box.a))
                bp_hi_j[j].append(mp.mpf(bp_box.b))
        B_bin_tables.append((bm_lo_j, bm_hi_j, bp_lo_j, bp_hi_j))

    def eval_B_box_raw(pm: int, eta_v: iv.mpf, j_max: int, from_zero: bool) -> list[iv.mpf]:
        i0, i1 = _tab_bin_range(eta_v)
        sl = slice(i0, i1 + 1)
        bm_lo_j, bm_hi_j, bp_lo_j, bp_hi_j = B_bin_tables[pm]
        lo_src, hi_src = (bm_lo_j, bm_hi_j) if from_zero else (bp_lo_j, bp_hi_j)
        return [iv.mpf([min(lo_src[j][sl]), max(hi_src[j][sl])]) for j in range(j_max + 1)]

    def eval_B_poly_dual(pm: int, eta_d, j_max: int, from_zero: bool):
        """
        Exact DualIV / BiDualIV of B_j^-(eta) = int_0^eta P_q(th) cos(j*th) dth (from_zero=True)
        or B_j^+(eta) = int_eta^pi P_q(th) cos(j*th) dth (from_zero=False) wrt eta_d.
        """
        p_cos_q = P_cos_panels[pm]
        Nov = len(p_cos_q) - 1
        max_m = Nov + j_max
        b0, sparse = B_poly_tables[pm]
        eta_v = eta_d.v
        is_bd = isinstance(eta_d, BiDualIV)
        need_d = (not (eta_d.d1.a == 0 and eta_d.d1.b == 0 and eta_d.d2.a == 0 and eta_d.d2.b == 0 and eta_d.d12.a == 0 and eta_d.d12.b == 0)) if is_bd else (not (eta_d.d.a == 0 and eta_d.d.b == 0))
        zero_iv = iv.mpf(0)
        sgn_b = iv.mpf(1) if from_zero else iv.mpf(-1)
        if (eta_v.b - eta_v.a) < mp.mpf("1e-10"):
            s_arr = [iv.mpf(0)] * (max_m + 1)
            c_arr = [iv.mpf(1)] + [iv.mpf(0)] * Nov if need_d else None
            c1 = iv.cos(eta_v)
            s1 = iv.sin(eta_v)
            ck, sk = iv.mpf(1), iv.mpf(0)
            for m in range(1, max_m + 1):
                if m % 16 == 0:
                    meth = m * eta_v
                    ck = iv.cos(meth)
                    sk = iv.sin(meth)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                s_arr[m] = sk
                if need_d and m <= Nov:
                    c_arr[m] = ck
            p_val = iv.mpf(0)
            dp_val = iv.mpf(0)
            if need_d:
                p_val = p_cos_q[0]
                for l in range(1, Nov + 1):
                    p_val += p_cos_q[l] * c_arr[l]
                    if is_bd:
                        dp_val -= (l * p_cos_q[l]) * s_arr[l]
            out = []
            for j in range(j_max + 1):
                if from_zero:
                    acc = b0[j] * eta_v
                    for m, c in sparse[j]:
                        acc += c * s_arr[m]
                else:
                    acc = b0[j] * (iv.pi - eta_v)
                    for m, c in sparse[j]:
                        acc -= c * s_arr[m]
                if not need_d:
                    out.append(BiDualIV(acc) if is_bd else DualIV(acc, zero_iv))
                elif is_bd:
                    g1 = sgn_b * (p_val * c_arr[j])
                    g2 = sgn_b * (dp_val * c_arr[j] - (j * p_val) * s_arr[j])
                    out.append(BiDualIV(acc, g1 * eta_d.d1, g1 * eta_d.d2, g1 * eta_d.d12 + g2 * eta_d.d1 * eta_d.d2))
                else:
                    out.append(DualIV(acc, sgn_b * (p_val * c_arr[j]) * eta_d.d))
            return out
        else:
            i0, i1 = _tab_bin_range(eta_v)
            sl = slice(i0, i1 + 1)
            bm_lo_j, bm_hi_j, bp_lo_j, bp_hi_j = B_bin_tables[pm]
            lo_src, hi_src = (bm_lo_j, bm_hi_j) if from_zero else (bp_lo_j, bp_hi_j)
            p_val = iv.mpf(0)
            dp_val = iv.mpf(0)
            if need_d:
                p0_lo, p0_hi, p1_lo, p1_hi, _, _, _ = P_cos_tabs[pm]
                p_val = iv.mpf([min(p0_lo[sl]), max(p0_hi[sl])])
                if is_bd:
                    dp_val = iv.mpf([min(p1_lo[sl]), max(p1_hi[sl])])
            out = []
            for j in range(j_max + 1):
                acc = iv.mpf([min(lo_src[j][sl]), max(hi_src[j][sl])])
                if not need_d:
                    out.append(BiDualIV(acc) if is_bd else DualIV(acc, zero_iv))
                else:
                    cj = iv.mpf(1) if j == 0 else iv.cos(j * eta_v)
                    g1 = sgn_b * (p_val * cj)
                    if is_bd:
                        sj = iv.mpf(0) if j == 0 else iv.sin(j * eta_v)
                        g2 = sgn_b * (dp_val * cj - (j * p_val) * sj)
                        out.append(BiDualIV(acc, g1 * eta_d.d1, g1 * eta_d.d2, g1 * eta_d.d12 + g2 * eta_d.d1 * eta_d.d2))
                    else:
                        out.append(DualIV(acc, g1 * eta_d.d))
            return out

    # Helper: DualIV / BiDualIV of du0_kern, Km_off, Km_off_qm0, and Km_off_scaled_far
    def _lift_ad(val, cls):
        if isinstance(val, cls):
            return val
        if cls is BiDualIV and isinstance(val, DualIV):
            return BiDualIV(val.v, val.d, 0, 0)
        return cls(val)

    def eval_du0_kern_dual(m: int, phi_d):
        cls = BiDualIV if isinstance(phi_d, BiDualIV) else DualIV
        if m == 0:
            return (phi_d * iv.mpf("0.5")).cos() * iv.sqrt(edges_loc[1])
        elif m < 4:
            am, bm = edges_loc[m], edges_loc[m + 1]
            hm = bm - am
            sh = (phi_d * iv.mpf("0.5")).sin()
            xi = (sh * sh) * hm + am
            return (phi_d.sin() * (hm * iv.mpf("0.5"))) / xi.sqrt()
        else:
            sh = (phi_d * iv.mpf("0.5")).sin()
            eta = sh * sh
            yb_R = _pow_gt1_dual(eta, ib) / R
            return ((cls(1) - yb_R).pow_iv(iv.mpf("-0.75")) * phi_d.sin()) * (R_mb / (4 * beta))

    def eval_Km_off_dual(m: int, x_arg, phi_d):
        cls = BiDualIV if (isinstance(x_arg, BiDualIV) or isinstance(phi_d, BiDualIV)) else DualIV
        x_d = _lift_ad(x_arg, cls)
        phi_d = _lift_ad(phi_d, cls)
        if m == 0:
            x1 = edges_loc[1]
            sh = (phi_d * iv.mpf("0.5")).sin()
            xi = (sh * sh) * x1
            sd = (x_d - xi).sqrt()
            ss = (x_d + xi).sqrt()
            kern = (xi * 2) / (sd * ss * (sd + ss))
            return kern * xi * (phi_d.sin() * (x1 * iv.mpf("0.5")))
        elif m < 4:
            am, bm = edges_loc[m], edges_loc[m + 1]
            hm = bm - am
            sh = (phi_d * iv.mpf("0.5")).sin()
            xi = (sh * sh) * hm + am
            if x_d.v.b <= am.a:
                sd = (xi - x_d).sqrt()
                ss = (xi + x_d).sqrt()
                kern = (x_d * 2) / (sd * ss * (sd + ss))
            else:
                sd = (x_d - xi).sqrt()
                ss = (x_d + xi).sqrt()
                kern = (xi * 2) / (sd * ss * (sd + ss))
            return kern * xi * (phi_d.sin() * (hm * iv.mpf("0.5")))
        else:
            sh = (phi_d * iv.mpf("0.5")).sin()
            eta = sh * sh
            yb_R = _pow_gt1_dual(eta, ib) / R
            om = cls(1) - yb_R
            r = (_pow_gt1_dual(eta, ib * iv.mpf("0.5")) * x_d) / (om * R).sqrt()
            s1, s2 = (cls(1) - r).sqrt(), (cls(1) + r).sqrt()
            diff = cls(2) / (s1 * s2 * (s1 + s2))
            return om.pow_iv(iv.mpf("-0.75")) * diff * phi_d.sin() * (x_d * (R_mb / (4 * beta)))

    def eval_Km_off_qm0_dual(m: int, x_arg, phi_d):
        """
        Exact cancellation-free DualIV / BiDualIV of (Km_off(m, x, phi) - du0_kern(m, phi) * x) / x^2
        for any qm < m (0 <= x < a_m <= xi(phi), m in {1, 2, 3, 4}):
        Uses (1/W(r) - 1) / r^2 = (2 + 2*w + w^2) / (2 * (1 + w) * (1 + W) * W),
        where w = sqrt(1 - r^2) and W = w * sqrt((1 + w)/2), smooth down to x = 0.
        """
        cls = BiDualIV if (isinstance(x_arg, BiDualIV) or isinstance(phi_d, BiDualIV)) else DualIV
        D1, D2 = cls(1), cls(2)
        x_d = _lift_ad(x_arg, cls)
        phi_d = _lift_ad(phi_d, cls)
        du0_k = eval_du0_kern_dual(m, phi_d)
        if m < 4:
            am, bm = edges_loc[m], edges_loc[m + 1]
            hm = bm - am
            sh = (phi_d * iv.mpf("0.5")).sin()
            xi = (sh * sh) * hm + am
            r_d = x_d / xi
            om_r2 = D1 - r_d * r_d
            w_d = om_r2.sqrt()
            W_d = w_d * ((D1 + w_d) * iv.mpf("0.5")).sqrt()
            diff2 = (D2 + w_d * 2 + om_r2) / ((D1 + w_d) * (D1 + W_d) * W_d * 2)
            return du0_k * (x_d / (xi * xi)) * diff2
        else:
            sh = (phi_d * iv.mpf("0.5")).sin()
            eta = sh * sh
            eta_ib = _pow_gt1_dual(eta, ib)
            om = D1 - eta_ib / R
            r2_over_x2 = eta_ib / (om * R)
            r2 = r2_over_x2 * (x_d * x_d)
            om_r2 = D1 - r2
            w_d = om_r2.sqrt()
            W_d = w_d * ((D1 + w_d) * iv.mpf("0.5")).sqrt()
            diff2 = (D2 + w_d * 2 + om_r2) / ((D1 + w_d) * (D1 + W_d) * W_d * 2)
            return du0_k * x_d * r2_over_x2 * diff2

    def eval_Km_off_scaled_far_dual(m: int, x_arg, phi_d):
        """Exact scale-invariant x^(3/2) * Km_off(m, x, phi) for m < 4 and x > 4 (smooth as x -> +inf)."""
        cls = BiDualIV if (isinstance(x_arg, BiDualIV) or isinstance(phi_d, BiDualIV)) else DualIV
        D1 = cls(1)
        x_d = _lift_ad(x_arg, cls)
        phi_d = _lift_ad(phi_d, cls)
        am, bm = edges_loc[m], edges_loc[m + 1]
        hm = bm - am
        sh = (phi_d * iv.mpf("0.5")).sin()
        xi = (sh * sh) * hm + am
        rho = xi / x_d
        s1 = (D1 - rho).sqrt()
        s2 = (D1 + rho).sqrt()
        return ((xi * xi * 2) / (s1 * s2 * (s1 + s2))) * (phi_d.sin() * (hm * iv.mpf("0.5")))

    env_z1 = c2_info if c2_info is not None else compute_rigorous_C2_iv(
        z_bar, edges, N_list, C_hp, step1_info, r_max_str="0", dps_out=28
    )
    kp0_4_mode = iv.mpf(env_z1["K_p0_4_v"].b)
    umode_fin_sup = max(4 * C_hp_loc, iv.mpf(env_z1["K_fin_4_v"].b), key=lambda x: x.b)
    V4_max_zb = iv.mpf(max(vb.b for vb in V_boxes_64[4]))
    w4_zbar_sup = iv.mpf(abs(step1_info["W4_range_zbar"]).b)

    def _bt_off_with_xmvt(
        fn_x_phi, xb: iv.mpf, xc: iv.mpf, Nm: int, n_b_off: int,
        col_l: iv.mpf | None = None, sup_l: iv.mpf | None = None,
        col_r: iv.mpf | None = None, sup_r: iv.mpf | None = None,
        grade_left: bool = False, grade_right: bool = False,
    ) -> iv.mpf:
        """
        Decouple fixed midpoint xc in xb (zero O(dx) width in Bessel polynomial projection)
        from x-variation across xb via Minkowski + 1-IBP-in-phi Bessel inequality (using
        partial_x G(s, 0) = partial_x G(s, pi) = 0 for all off-panel kernels) + BiDualIV d^2 G / (dx dphi).
        """
        if not (col_l is None and col_r is None):
            raise AssertionError("_bt_off_with_xmvt requires col_l=None and col_r=None (1-IBP endpoint vanishing)")
        d_xh = (xb - xc).b
        d_xl = (xc - xb).b
        rx = d_xh if d_xh >= d_xl else d_xl
        if rx < iv.mpf(0):
            rx = iv.mpf(0)
        aL = iv.mpf(0)
        aR = iv.mpf(0)
        err_sq = iv.mpf(0)
        if col_l is not None and sup_l is not None and col_l.b > 0:
            err_sq += (aL * ((2 * sup_l) ** 2)).b
        if col_r is not None and sup_r is not None and col_r.b > 0:
            err_sq += (aR * ((2 * sup_r) ** 2)).b

        pmvt_boxes = []
        l_p = aL
        if grade_left:
            d0_l = max(aL.b, mp.mpf(2) ** (-16))
            if d0_l > aL.b:
                pmvt_boxes.append((aL, iv.mpf([d0_l, d0_l])))
                cur_p = iv.mpf([d0_l, d0_l])
            else:
                cur_p = aL
            while (2 * cur_p).b < mp.mpf("0.25"):
                pmvt_boxes.append((cur_p, 2 * cur_p))
                cur_p = 2 * cur_p
            pmvt_boxes.append((cur_p, iv.mpf("0.25")))
            l_p = iv.mpf("0.25")

        r_pmvt = []
        r_p = iv.pi - aR
        if grade_right:
            d0_r = max(aR.b, mp.mpf(2) ** (-16))
            if d0_r > aR.b:
                r_pmvt.append((iv.pi - iv.mpf([d0_r, d0_r]), iv.pi - aR))
                cur_pr = iv.mpf([d0_r, d0_r])
            else:
                cur_pr = aR
            r_pts_p = [cur_pr]
            while (2 * cur_pr).b < mp.mpf("0.25"):
                cur_pr = 2 * cur_pr
                r_pts_p.append(cur_pr)
            r_pts_p.append(iv.mpf("0.25"))
            r_pmvt = [(iv.pi - dhi, iv.pi - dlo) for dhi, dlo in zip(reversed(r_pts_p[1:]), reversed(r_pts_p[:-1]))] + r_pmvt
            r_p = iv.pi - iv.mpf("0.25")

        n_pmvt = 16
        dp_s = (r_p - l_p) / n_pmvt
        for js in range(n_pmvt):
            pmvt_boxes.append((l_p + dp_s * js, l_p + dp_s * (js + 1)))
        pmvt_boxes.extend(r_pmvt)

        rx_ibp = rx / (Nm + 1)
        x_bd = BiDualIV(xb, iv.mpf(1), iv.mpf(0), iv.mpf(0))
        for pa, pb in pmvt_boxes:
            d2f = fn_x_phi(x_bd, BiDualIV(iv.mpf([pa.a, pb.b]), iv.mpf(0), iv.mpf(1), iv.mpf(0))).d12
            err_sq += ((pb - pa) * ((rx_ibp * abs(d2f)) ** 2)).b
        return _bessel_tail_mvt_dual(
            lambda pd: fn_x_phi(DualIV(xc, iv.mpf(0)), pd),
            Nm, n_boxes=n_b_off,
            collar_left=col_l, collar_sup_left=sup_l,
            collar_right=col_r, collar_sup_right=sup_r,
            extra_int_sq=iv.mpf([0, err_sq.b]),
            grade_left=grade_left, grade_right=grade_right,
        )

    def _mid_err_bd(b: BiDualIV, hs: iv.mpf) -> mp.mpf:
        """
        Rigorous upper bound on sup_{phi in phi_box} |int_{tm-hs}^{tm+hs} g(phi, t) dt - 2*hs*g(phi, tm)|
        taking the minimum of three unconditional Taylor/MVT enclosures from a single BiDualIV evaluation b:
          e0 = 2 * hs * width(b.v)          (0th-order range enclosure),
          e1 = 0.5 * hs^2 * width(b.d1)     (1st-order centered MVT enclosure),
          e2 = (hs^3 / 3) * sup |b.d12|     (2nd-order midpoint Taylor enclosure).
        """
        e0 = (2 * hs * iv.mpf(max(mp.mpf(0), b.v.b - b.v.a))).b
        e1 = (iv.mpf("0.5") * (hs ** 2) * iv.mpf(max(mp.mpf(0), b.d1.b - b.d1.a))).b
        e2 = (((hs ** 3) / 3) * abs(b.d12)).b
        return min(e0, e1, e2)

    _var_box_trig_cache: dict = {}

    def _bessel_from_var_boxes(mids_arr, boxes_arr, phi_boxes_v, mids_v, dels_v, N_cut, a0_l, sup_l, a0_r, sup_r, bessel_in_rad, extra_unif_rad):
        cache_key = (id(phi_boxes_v), N_cut)
        cached_tr = _var_box_trig_cache.get(cache_key)
        if cached_tr is None:
            wts_mv = [mp.mpf((2 * d).mid) for d in dels_v]
            mids_mv = [mp.mpf(m.mid) for m in mids_v]
            cos_m_f = [[mp.cos(k * mv) for k in range(N_cut + 1)] for mv in mids_mv]
            cos_m_iv = []
            sin_m_iv = []
            cos_p_iv = []
            sin_p_iv = []
            rad_mr_iv = []
            for r, (pa, pb) in enumerate(phi_boxes_v):
                m_iv = mids_v[r]
                p_box = iv.mpf([pa.a, pb.b])
                d_pr = (p_box - m_iv).b
                d_pl = (m_iv - p_box).b
                rm_cand = d_pr if d_pr >= d_pl else d_pl
                rad_mr_iv.append(rm_cand if rm_cand >= iv.mpf(0) else iv.mpf(0))
                c1, s1 = iv.cos(m_iv), iv.sin(m_iv)
                ck, sk = iv.mpf(1), iv.mpf(0)
                cm_r = [iv.mpf(1)]
                sm_r = [iv.mpf(0)]
                cp_r = [iv.mpf(1)]
                sp_r = [iv.mpf(0)]
                for k in range(1, N_cut + 1):
                    if k % 16 == 0:
                        ck, sk = iv.cos(k * m_iv), iv.sin(k * m_iv)
                    else:
                        ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                    cm_r.append(ck)
                    sm_r.append(sk)
                    kp_b = k * p_box
                    cp_r.append(iv.cos(kp_b))
                    sp_r.append(iv.sin(kp_b))
                cos_m_iv.append(cm_r)
                sin_m_iv.append(sm_r)
                cos_p_iv.append(cp_r)
                sin_p_iv.append(sp_r)
            cached_tr = (wts_mv, cos_m_f, cos_m_iv, sin_m_iv, cos_p_iv, sin_p_iv, rad_mr_iv)
            _var_box_trig_cache[cache_key] = cached_tr
        wts_mv, cos_m_f, cos_m_iv, sin_m_iv, cos_p_iv, sin_p_iv, rad_mr_iv = cached_tr

        mid_vals_f = [mp.mpf(mv.v.mid) for mv in mids_arr]
        p_coeffs = []
        for k in range(N_cut + 1):
            fac = (mp.mpf(1) / mp.pi) if k == 0 else (mp.mpf(2) / mp.pi)
            s = sum((wts_mv[r] * mid_vals_f[r] * cos_m_f[r][k] for r in range(len(mids_arr))), mp.mpf(0))
            pk = fac * s
            p_coeffs.append(iv.mpf([pk, pk]))
        p_l1 = sum((abs(pk) for pk in p_coeffs), iv.mpf(0))
        int_sq = (a0_l * ((sup_l + p_l1) ** 2) + a0_r * ((sup_r + p_l1) ** 2)).b
        kp_arr = [k * p_coeffs[k] for k in range(N_cut + 1)]
        k2p_arr = [(k * k) * p_coeffs[k] for k in range(N_cut + 1)]
        for r in range(len(phi_boxes_v)):
            del_r = dels_v[r]
            d2 = del_r ** 2
            d3_23 = (iv.mpf(2) / 3) * (del_r ** 3)
            cm_r = cos_m_iv[r]
            sm_r = sin_m_iv[r]
            cp_r = cos_p_iv[r]
            sp_r = sin_p_iv[r]
            pm_v = p_coeffs[0]
            pp_mid = iv.mpf(0)
            pp_dir = iv.mpf(0)
            p2_box = iv.mpf(0)
            for k in range(1, N_cut + 1):
                pm_v += p_coeffs[k] * cm_r[k]
                pp_mid -= kp_arr[k] * sm_r[k]
                pp_dir -= kp_arr[k] * sp_r[k]
                p2_box -= k2p_arr[k] * cp_r[k]
            r_pp = (rad_mr_iv[r] * abs(p2_box)).b
            pp_mvt = pp_mid + iv.mpf([-r_pp, r_pp])
            pp_lo = max(pp_mvt.a, pp_dir.a)
            pp_hi = min(pp_mvt.b, pp_dir.b)
            pp_box = iv.mpf([pp_lo, pp_hi]) if pp_lo <= pp_hi else pp_mvt
            a_r = mids_arr[r].v - pm_v
            D_r = boxes_arr[r].d - pp_box
            b_mid_iv, eps_r = _iv_mid_rad(D_r)
            abs_a = iv.mpf(abs(a_r).b)
            abs_b = abs(b_mid_iv)
            int_sq += (2 * del_r * (abs_a ** 2) + d3_23 * (abs_b ** 2) + 2 * eps_r * (abs_a * d2 + abs_b * d3_23) + d3_23 * (eps_r ** 2)).b
        return iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, int_sq])) + bessel_in_rad + iv.sqrt(iv.mpf(2)) * iv.mpf([0, extra_unif_rad.b])

    def _bound_off_fubini_qm_lt_m(m: int, qm: int, H1_fq: iv.mpf) -> iv.mpf:
        """
        Exact Fubini + 1D Bessel L^2 tail bound for finite source panel m in {1, 2, 3}
        and target panel qm < m, eliminating the unweighted low-mode triangle sum on qm:
          - high modes j > J_off_cuts[qm] + tail j > N_{qm} bounded via w_cs_off[qm] * H1_fq;
          - rank-1 shift (norm_A_after[qm]) and low modes j = 0..J_off_cuts[qm] bounded via
            1D Bessel projections of W_{tot, m->qm}(phi) and W_{m->qm, j}(phi) using eta(t) = pi*(1 - t^2).
        """
        Nm = N_list[m]
        J_cut_q = J_off_cuts[qm]
        am, bm = edges_loc[m], edges_loc[m + 1]
        hm = bm - am
        aq, bq = edges_loc[qm], edges_loc[qm + 1]
        hq = bq - aq
        gap_xm = am - bq

        M_toff = 64 if qm == m - 1 else 40
        dt_off = iv.mpf(1) / (2 * M_toff)
        tmids_off = [(2 * s + 1) * dt_off for s in range(M_toff)]

        a0_off = iv.mpf(2) ** (-34)
        q_cut_o = iv.mpf(1) / 64
        n_unif_off = 200 if qm == m - 1 else 128
        phi_boxes_off = []
        cur_po = a0_off
        while (2 * cur_po).b < q_cut_o.a:
            nsub_po = 1 if cur_po.b < (mp.mpf(2) ** (-10)) else 4
            for k in range(nsub_po):
                phi_boxes_off.append((cur_po * (iv.mpf(1) + iv.mpf(k) / nsub_po), cur_po * (iv.mpf(1) + iv.mpf(k + 1) / nsub_po)))
            cur_po = 2 * cur_po
        for k in range(4):
            phi_boxes_off.append((cur_po + (q_cut_o - cur_po) * k / 4, cur_po + (q_cut_o - cur_po) * (k + 1) / 4))
        span_uo = iv.pi - 2 * q_cut_o
        for k in range(n_unif_off):
            phi_boxes_off.append((q_cut_o + span_uo * k / n_unif_off, q_cut_o + span_uo * (k + 1) / n_unif_off))
        r_pts_o = [a0_off]
        rc_o = a0_off
        while (2 * rc_o).b < q_cut_o.a:
            rc_o = 2 * rc_o
            r_pts_o.append(rc_o)
        r_pts_o.append(q_cut_o)
        for dhi, dlo in zip(reversed(r_pts_o[1:]), reversed(r_pts_o[:-1])):
            sp_do = dhi - dlo
            nsub_ro = 1 if dhi.b <= (mp.mpf(2) ** (-10)) else 4
            for k in range(nsub_ro):
                phi_boxes_off.append((iv.pi - dhi + sp_do * k / nsub_ro, iv.pi - dhi + sp_do * (k + 1) / nsub_ro))
        mids_off = [(pa + pb) * iv.mpf("0.5") for pa, pb in phi_boxes_off]
        dels_off = [(pb - pa) * iv.mpf("0.5") for pa, pb in phi_boxes_off]

        pref_off = lam0 * C_hp_loc * hq * iv.pi

        # Precompute phi-independent midpoint values along t in (0, 1):
        tmid_data = []
        for tm in tmids_off:
            pi_t2 = (tm ** 2) * iv.pi
            eta_s = iv.pi - pi_t2
            sh_e = iv.sin(eta_s * iv.mpf("0.5"))
            ch_e = iv.sin(pi_t2 * iv.mpf("0.5"))
            x_s = (sh_e ** 2) * hq + aq
            dx_eta_part = (ch_e ** 2) * hq + gap_xm
            inv_v2_s = eval_invPV2_dual(qm, DualIV(eta_s, iv.mpf(0))).v
            bjs_s = [bv.v for bv in eval_B_poly_dual(qm, DualIV(eta_s, iv.mpf(0)), J_cut_q, from_zero=False)]
            wt_s = pref_off * tm * iv.sin(pi_t2) * inv_v2_s * (2 * dt_off)
            tmid_data.append((x_s, dx_eta_part, wt_s, bjs_s))

        Wtot_o_mids, Wtot_o_boxes = [], []
        Woj_mids = [[] for _ in range(J_cut_q + 1)]
        Woj_boxes = [[] for _ in range(J_cut_q + 1)]
        D1_d, D2_d = DualIV(1), DualIV(2)
        for r, (pa, pb) in enumerate(phi_boxes_off):
            m_iv = mids_off[r]
            p_box = iv.mpf([pa.a, pb.b])
            for is_box, pd in [(False, DualIV(m_iv, iv.mpf(0))), (True, DualIV(p_box, iv.mpf(1)))]:
                du0_k = eval_du0_kern_dual(m, pd)
                sh_p = (pd * iv.mpf("0.5")).sin()
                sh_p2_hm = (sh_p * sh_p) * hm
                xi_p = sh_p2_hm + am
                inv_xi2 = (xi_p * xi_p).inv()
                wtot_a = DualIV(0)
                wj_a = [DualIV(0) for _ in range(J_cut_q + 1)]
                for x_s, dx_eta_part, wt_s, bjs_s in tmid_data:
                    dx_pos = sh_p2_hm + dx_eta_part
                    om_r2 = (dx_pos * (xi_p + x_s)) * inv_xi2
                    w_d = om_r2.sqrt()
                    W_d = w_d * ((D1_d + w_d) * iv.mpf("0.5")).sqrt()
                    diff2 = (D2_d + w_d * 2 + om_r2) / ((D1_d + w_d) * (D1_d + W_d) * W_d * 2)
                    b_val = (du0_k * diff2 * inv_xi2) * (x_s * wt_s)
                    wtot_a = wtot_a + b_val
                    for j in range(J_cut_q + 1):
                        wj_a[j] = wj_a[j] + b_val * bjs_s[j]
                if not is_box:
                    Wtot_o_mids.append(wtot_a)
                    for j in range(J_cut_q + 1):
                        Woj_mids[j].append(wj_a[j])
                else:
                    Wtot_o_boxes.append(wtot_a)
                    for j in range(J_cut_q + 1):
                        Woj_boxes[j].append(wj_a[j])

        # Inner t-quadrature remainder via BiDualIV wrt t over super-boxes of [a0_off, pi - a0_off]:
        sboxes_off = []
        cur_so = a0_off
        while (2 * cur_so).b < q_cut_o.a:
            sboxes_off.append((cur_so, 2 * cur_so))
            cur_so = 2 * cur_so
        sboxes_off.append((cur_so, q_cut_o))
        for ksb in range(40):
            sboxes_off.append((q_cut_o + span_uo * ksb / 40, q_cut_o + span_uo * (ksb + 1) / 40))
        for dhi, dlo in zip(reversed(r_pts_o[1:]), reversed(r_pts_o[:-1])):
            sboxes_off.append((iv.pi - dhi, iv.pi - dlo))

        D1_b, D2_b = BiDualIV(1), BiDualIV(2)
        t_bd_segs = []
        for s in range(M_toff):
            tb_s = iv.mpf([(2 * s * dt_off).a, (2 * (s + 1) * dt_off).b])
            td_v = BiDualIV(tb_s, iv.mpf(1), iv.mpf(1), iv.mpf(0))
            pi_t2 = (td_v * td_v) * iv.pi
            eta_bd = BiDualIV(iv.pi) - pi_t2
            sh_e = (eta_bd * iv.mpf("0.5")).sin()
            ch_e = (pi_t2 * iv.mpf("0.5")).sin()
            x_bd = (sh_e * sh_e) * hq + aq
            dx_eta_bd = (ch_e * ch_e) * hq + gap_xm
            inv_v2_bd = eval_invPV2_dual(qm, eta_bd)
            bjs_bd = eval_B_poly_dual(qm, eta_bd, J_cut_q, from_zero=False)
            fac_t_bd = (td_v * pi_t2.sin() * inv_v2_bd) * pref_off
            t_bd_segs.append((x_bd, dx_eta_bd, fac_t_bd, bjs_bd))

        l2_in_tot_o = iv.mpf(0)
        l2_in_wj_o = [iv.mpf(0) for _ in range(J_cut_q + 1)]
        for pa, pb in sboxes_off:
            pd_s = BiDualIV(iv.mpf([pa.a, pb.b]))
            du0_s = eval_du0_kern_dual(m, pd_s)
            sh_ps = (pd_s * iv.mpf("0.5")).sin()
            sh_ps2_hm = (sh_ps * sh_ps) * hm
            xi_ps = sh_ps2_hm + am
            inv_xips2 = (xi_ps * xi_ps).inv()
            rt_loc = iv.mpf(0)
            rw_loc_j = [iv.mpf(0) for _ in range(J_cut_q + 1)]
            for x_bd, dx_eta_bd, fac_t_bd, bjs_bd in t_bd_segs:
                dx_pos = dx_eta_bd + sh_ps2_hm
                om_r2 = (dx_pos * (x_bd + xi_ps)) * inv_xips2
                w_d = om_r2.sqrt()
                W_d = w_d * ((D1_b + w_d) * iv.mpf("0.5")).sqrt()
                diff2 = (D2_b + w_d * 2 + om_r2) / ((D1_b + w_d) * (D1_b + W_d) * W_d * 2)
                b_bd = x_bd * diff2 * fac_t_bd * (du0_s * inv_xips2)
                rt_loc += _mid_err_bd(b_bd, dt_off)
                for j in range(J_cut_q + 1):
                    rw_loc_j[j] += _mid_err_bd(b_bd * bjs_bd[j], dt_off)
            w_sb = pb - pa
            l2_in_tot_o += (w_sb * (rt_loc ** 2)).b
            for j in range(J_cut_q + 1):
                l2_in_wj_o[j] += (w_sb * (rw_loc_j[j] ** 2)).b

        bessel_in_tot_o = iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_tot_o.b]))
        bessel_in_wj_o = [iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_wj_o[j].b])) for j in range(J_cut_q + 1)]

        # Elementary uniform kernel integral bound M_{K, m->qm}:
        M_K_off = (5 * iv.pi * lam0 * C_hp_loc * hm * bq * iv.sqrt(hq * bq)) / (4 * iv.sqrt(iv.mpf(2)) * (am ** iv.mpf("2.5")))
        col_sup_tot_o = M_K_off / (V_mins[qm].a ** 2)
        invV2_sup_q = iv.mpf(1) / (V_mins[qm].a ** 2) + eps_invV2_panels[qm]
        unif_tot_o = M_K_off * eps_invV2_panels[qm]
        unif_wj_o = M_K_off * (iv.pi * Phi_inf[qm] * eps_invV2_panels[qm] + iv.sqrt(iv.pi) * E_L2_panels[qm] * invV2_sup_q)

        shift_off = (iv.pi * iv.mpf("0.5")) * _bessel_from_var_boxes(
            Wtot_o_mids, Wtot_o_boxes, phi_boxes_off, mids_off, dels_off, Nm,
            a0_off, col_sup_tot_o, a0_off, col_sup_tot_o, bessel_in_tot_o, unif_tot_o
        )
        low_fubini = iv.mpf(0)
        for j in range(J_cut_q + 1):
            fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
            bt_oj = _bessel_from_var_boxes(
                Woj_mids[j], Woj_boxes[j], phi_boxes_off, mids_off, dels_off, Nm,
                a0_off, col_sup_tot_o * iv.pi * Phi_inf[qm], a0_off, col_sup_tot_o * iv.pi * Phi_inf[qm],
                bessel_in_wj_o[j], unif_wj_o
            )
            low_fubini += cn_by_panel[qm][j] * (fac * bt_oj)

        return low_fubini + w_cs_off[qm] * H1_fq + shift_off * norm_A_after[qm]

    def bound_off_panel_bessel_rigorous(m: int, qm: int, du0_m: iv.mpf) -> iv.mpf:
        """
        Cushion-free off-panel Bessel L^2 tail bound on target panel qm != m for source panel m,
        including both local modes on panel qm and the rank-1 shift passed to subsequent panels.
        """
        Nm = N_list[m]
        J_cut_q = J_off_cuts[qm]
        int_l1_q = iv.mpf(0)
        int_b0_q = iv.mpf(0)
        int_bj_q = [iv.mpf(0) for _ in range(J_cut_q + 1)]
        int_sq_q = iv.mpf(0)
        is_adj_pair = (abs(qm - m) == 1)
        n_th_b = 64 if is_adj_pair else 32
        eps_j = iv.mpf(1) / 256  # strictly < pi/64 = 0.049087...

        for ks in range(n_th_b):
            ta = iv.pi * ks / n_th_b
            tb = iv.pi * (ks + 1) / n_th_b
            dth_s = tb - ta
            if n_th_b == 64:
                v_hull = V_boxes_64[qm][ks]
                ub_h_4 = u4_boxes_64[ks] if qm == 4 else None
            else:
                vb1, vb2 = V_boxes_64[qm][2 * ks], V_boxes_64[qm][2 * ks + 1]
                v_hull = iv.mpf([min(vb1.a, vb2.a), max(vb1.b, vb2.b)])
                if qm == 4:
                    ub1, ub2 = u4_boxes_64[2 * ks], u4_boxes_64[2 * ks + 1]
                    ub_h_4 = iv.mpf([min(ub1.a, ub2.a), max(ub1.b, ub2.b)])
                else:
                    ub_h_4 = None

            is_adj_0 = (ks == 0 and qm in (1, 2, 3) and m == qm - 1)
            is_adj_pi = (
                ks == n_th_b - 1
                and ((qm in (0, 1, 2) and m == qm + 1) or (qm == 3 and m == 4) or (qm == 4 and m == 3))
            )

            sub_list = []
            if is_adj_0:
                aq, bq = edges_loc[qm], edges_loc[qm + 1]
                K_adj = (lam0 / (v_hull.a ** 2)) * (umode_fin_sup + du0_m) * ((bq - aq) / (2 * aq))
                int_l1_q += (iv.mpf("0.5") * K_adj * (eps_j ** 2)).b
                col_b_val = (Phi_inf[qm] * K_adj * (eps_j ** 3) / 3).b
                int_b0_q += ((K_adj * (eps_j ** 3)) / (3 * iv.pi)).b
                for j in range(J_cut_q + 1):
                    int_bj_q[j] += col_b_val
                int_sq_q += ((K_adj ** 2) * (eps_j ** 3) / 3).b
                for jd in range(3):
                    sub_list.append((eps_j * (1 << jd), eps_j * (1 << (jd + 1))))
                lo_rem = eps_j * 8
                rem_span = tb - lo_rem
                for js in range(4):
                    sub_list.append((lo_rem + rem_span * js / 4, lo_rem + rem_span * (js + 1) / 4))
            elif is_adj_pi:
                if qm < 4:
                    aq, bq = edges_loc[qm], edges_loc[qm + 1]
                    x_pi_lo = aq + (bq - aq) * (iv.sin((iv.pi - eps_j) * iv.mpf("0.5")) ** 2)
                    K_adj = (lam0 / (v_hull.a ** 2)) * (umode_fin_sup + du0_m) * ((bq - aq) / (2 * x_pi_lo))
                else:
                    y_pi_lo = iv.sin((iv.pi - eps_j) * iv.mpf("0.5")) ** 2
                    w_m_pi = (4 * C_hp_loc) / y_pi_lo
                    du0_fac_pi = (iv.mpf(1) / R + lam0 * w4_zbar_sup * (v_hull.b + cl_hat) / (v_hull.a ** 2)) / y_pi_lo
                    K_adj = ((lam0 / (v_hull.a ** 2)) * w_m_pi + (lam0 / (cl_hat ** 2)) * du0_m * du0_fac_pi) / (2 * beta * (iv.mpf(1) - iv.mpf(1) / R)) * iv.mpf("0.5")
                int_l1_q += (iv.mpf("0.5") * K_adj * (eps_j ** 2)).b
                if qm < m:
                    col_b_pi = (Phi_inf[qm] * K_adj * (eps_j ** 3) / 3).b
                    int_b0_q += ((K_adj * (eps_j ** 3)) / (3 * iv.pi)).b
                    for j in range(J_cut_q + 1):
                        int_bj_q[j] += col_b_pi
                else:
                    int_b0_q += (iv.mpf("0.5") * K_adj * (eps_j ** 2)).b
                int_sq_q += ((K_adj ** 2) * (eps_j ** 3) / 3).b
                hi_rem = iv.pi - eps_j * 8
                rem_span = hi_rem - ta
                for js in range(4):
                    sub_list.append((ta + rem_span * js / 4, ta + rem_span * (js + 1) / 4))
                for jd in range(2, -1, -1):
                    sub_list.append((iv.pi - eps_j * (1 << (jd + 1)), iv.pi - eps_j * (1 << jd)))
            elif ks == 0 and qm == 4:
                eps_0 = dth_s * (iv.mpf(2) ** (-6))
                y_hi_t = iv.sin(eps_0 * iv.mpf("0.5")) ** 2
                r_t4 = 4 / iv.sqrt(R * (y_hi_t ** (-ib)) - iv.mpf(1))
                w_m_hi = (C_hp_loc * iv.mpf(64) / 3) * ((y_hi_t ** (iv.mpf("1.25") * ib - iv.mpf(1))) / ((R - (y_hi_t ** ib)) ** iv.mpf("1.25"))) * _diff_even_scalar_hi(r_t4)
                du0_fac_t = iv.mpf(1) / R + lam0 * w4_zbar_sup * (v_hull.b + cl_hat) / (v_hull.a ** 2)
                dL_tiny = ((lam0 / (v_hull.a ** 2)) * w_m_hi + (lam0 / (cl_hat ** 2)) * du0_m * du0_fac_t) / (2 * beta * (iv.mpf(1) - iv.mpf(1) / R)) * (eps_0 * iv.mpf("0.5"))
                int_l1_q += (eps_0 * dL_tiny).b
                int_b0_q += (eps_0 * dL_tiny).b
                int_sq_q += (eps_0 * (dL_tiny ** 2)).b
                for jd in range(6, 0, -1):
                    sub_list.append((dth_s * (iv.mpf(2) ** (-jd)), dth_s * (iv.mpf(2) ** (-(jd - 1)))))
            elif is_adj_pair and ks in (1, 2, n_th_b - 3, n_th_b - 2):
                for js in range(4):
                    sub_list.append((ta + dth_s * js / 4, ta + dth_s * (js + 1) / 4))
            else:
                sub_list.append((ta, tb))

            for sta, stb in sub_list:
                sth_b = iv.mpf([sta.a, stb.b])
                sdth = stb - sta
                th_mid_mp = mp.mpf(((sta + stb) * iv.mpf("0.5")).mid)
                th_mid_iv = iv.mpf([th_mid_mp, th_mid_mp])
                sts = iv.sin(sth_b * iv.mpf("0.5")) ** 2
                sts_c = iv.sin(th_mid_iv * iv.mpf("0.5")) ** 2

                if qm < 4:
                    aq, bq = edges_loc[qm], edges_loc[qm + 1]
                    hq = bq - aq
                    xb = aq + hq * sts
                    xc = aq + hq * sts_c
                    n_b_off = (96 if (ks <= 2 or ks >= n_th_b - 3) else 80) if is_adj_pair else 64
                    gr_l = (qm == m - 1 and m < 4) or (m == 4)
                    gr_r = (qm == m + 1) or (m == 4 and qm == 3)

                    if qm < m:
                        bt = _bt_off_with_xmvt(
                            lambda xd, pd, _m=m: eval_Km_off_qm0_dual(_m, xd, pd),
                            xb, xc, Nm, n_b_off, grade_left=gr_l, grade_right=gr_r,
                        )
                        du_over_x = C_hp_loc * (iv.pi * iv.mpf("0.5")) * bt
                        dL_b = (lam0 / (v_hull ** 2)) * du_over_x * (hq * iv.mpf("0.5")) * iv.sin(sth_b)
                    elif m == 0:
                        bt = _bt_off_with_xmvt(
                            lambda xd, pd: eval_Km_off_dual(0, xd, pd),
                            xb, xc, Nm, n_b_off, grade_right=gr_r,
                        )
                        du_b = (C_hp_loc / xb) * (iv.pi * iv.mpf("0.5")) * bt + du0_p0
                        dL_b = (lam0 / (v_hull ** 2)) * du_b * (hq * iv.sin(sth_b) / (2 * xb))
                    else:
                        bt = _bt_off_with_xmvt(
                            lambda xd, pd, _m=m: eval_Km_off_dual(_m, xd, pd) - eval_du0_kern_dual(_m, pd) * xd,
                            xb, xc, Nm, n_b_off, grade_left=gr_l, grade_right=gr_r,
                        )
                        du_b = (C_hp_loc / xb) * (iv.pi * iv.mpf("0.5")) * bt
                        dL_b = (lam0 / (v_hull ** 2)) * du_b * (hq * iv.sin(sth_b) / (2 * xb))
                else:
                    yb = sts
                    xb = iv.sqrt(R * (yb ** (-ib)) - iv.mpf(1))
                    xc = iv.sqrt(R * (sts_c ** (-ib)) - iv.mpf(1))
                    n_b_off = (96 if ks >= n_th_b - 3 else 80) if is_adj_pair else 64
                    gr_r = (m == 3)

                    bt_sc = _bt_off_with_xmvt(
                        lambda xd, pd, _m=m: eval_Km_off_scaled_far_dual(_m, xd, pd),
                        xb, xc, Nm, n_b_off, grade_right=gr_r,
                    )
                    ysb_R = (yb ** ib) / R
                    du_over_y = C_hp_loc * (iv.pi * iv.mpf("0.5")) * ((yb ** (iv.mpf("1.25") * ib - iv.mpf(1))) / ((R - (yb ** ib)) ** iv.mpf("1.25"))) * bt_sc
                    denom_4 = 2 * beta * (iv.mpf(1) - ysb_R)
                    dL_b = (iv.mpf(1) / denom_4) * (
                        (lam0 / (v_hull ** 2)) * du_over_y
                        + ((lam0 / (cl_hat ** 2)) * du0_m / yb) * (ysb_R + lam0 * abs(ub_h_4) * (v_hull + cl_hat) / (v_hull ** 2))
                    ) * (iv.sin(sth_b) * iv.mpf("0.5"))

                int_l1_q += (sdth * dL_b).b
                if qm < 4:
                    b_raw_j = eval_B_box_raw(qm, sth_b, J_cut_q, from_zero=(qm > m))
                    dist_max = (iv.pi - sta) if qm < m else stb
                    el2_rem = iv.sqrt(dist_max) * E_L2_panels[qm]
                    lin_cap = (dist_max * Phi_inf[qm]).b
                    wt_dL = sdth * dL_b
                    for j in range(J_cut_q + 1):
                        bj_sup = min(lin_cap, (abs(b_raw_j[j]) + el2_rem).b)
                        int_bj_q[j] += (wt_dL * bj_sup).b
                else:
                    int_b0_q += (sdth * dL_b).b
                int_sq_q += (sdth * (dL_b ** 2)).b

        H1_q = iv.sqrt(iv.mpf([0, int_sq_q.b]))
        H1_fq = (Phi_inf[qm] + 2 * Phip_inf[qm]) * H1_q
        if qm == 4:
            return cn_by_panel[4][0] * (Phi_inf[4] * iv.mpf([0, int_b0_q.b])) + w_cs_full[4] * H1_fq
        if m < 4 and qm < m:
            return _bound_off_fubini_qm_lt_m(m, qm, H1_fq)
        low_off_term = iv.mpf(0)
        for j in range(J_cut_q + 1):
            fac_pi = (iv.mpf(1) / iv.pi) if j == 0 else (iv.mpf(2) / iv.pi)
            low_off_term += cn_by_panel[qm][j] * fac_pi * iv.mpf([0, int_bj_q[j]])
        if qm < m:
            return low_off_term + w_cs_off[qm] * H1_fq + iv.mpf([0, int_l1_q.b]) * norm_A_after[qm]
        else:
            return low_off_term + w_cs_off[qm] * H1_fq + iv.mpf([0, int_l1_q.b]) * norm_A_ge[qm]

    # ---------------- PANEL 0 (m = 0, N0 = 64, k >= 65) ----------------
    N0 = N_list[0]
    k0 = N0 + 1
    X1 = edges_loc[1]
    Vmin0 = iv.mpf(V_mins[0].a)
    pref0 = lam0 * C_hp_loc * iv.sqrt(X1)

    du0_p0 = 8 * c0a_loc * iv.sqrt(X1) / (4 * k0 * k0 - 1)
    dp_p0 = (lam0 / (cl_hat ** 2)) * du0_p0
    term_p0_dp = cn_p * dp_p0

    # 0.B: Rigorous H^1(theta) phi-IBP bound on Panel 0 via contiguous real boxes (zero 1.02, zero 5-pt sampling!):
    th_c0 = iv.mpf(1) / 64
    dL0_collar_sup = (lam0 * 4 * C_hp_loc * iv.sqrt(X1)) / (Vmin0 ** 2)
    int_sq_p0 = (th_c0 * (dL0_collar_sup ** 2)).b

    delta0 = iv.mpf(1) / k0
    du0_sc = iv.mpf(2) / (4 * k0 * k0 - 1)
    # Cover [th_c0, pi] by 8 subintervals per dyadic octave on [1/64, 1/4] + 64 uniform boxes on [1/4, pi]:
    p0_th_boxes = []
    for jd in range(6, 2, -1):
        base_th0 = iv.mpf(2) ** (-jd)
        for js in range(8):
            p0_th_boxes.append((base_th0 * (iv.mpf(1) + iv.mpf(js) / 8), base_th0 * (iv.mpf(1) + iv.mpf(js + 1) / 8)))
    for k in range(64):
        p0_th_boxes.append((iv.mpf("0.25") + (iv.pi - iv.mpf("0.25")) * k / 64, iv.mpf("0.25") + (iv.pi - iv.mpf("0.25")) * (k + 1) / 64))

    def G0_sep_iv(th_sub: iv.mpf, left_side: bool) -> iv.mpf:
        phi_sub = (th_sub - delta0) if left_side else (th_sub + delta0)
        s = iv.sin(th_sub * iv.mpf("0.5")) ** 2
        t = iv.sin(phi_sub * iv.mpf("0.5")) ** 2
        ds = iv.sin(delta0 * iv.mpf("0.5")) * iv.sin(
            (th_sub - delta0 * iv.mpf("0.5")) if left_side else (th_sub + delta0 * iv.mpf("0.5"))
        )
        if not (ds.a > 0):
            raise AssertionError(f"G0_sep_iv non-positive separation ds={ds} on th_sub={th_sub}")
        sd = iv.sqrt(ds)
        ss = iv.sqrt(s + t)
        if left_side:
            r_ts = iv.mpf([max(mp.mpf(0), (t / s).a), min(mp.mpf(1), (t / s).b)])
            num_st = 2 * t * r_ts
        else:
            num_st = 2 * t
        return (num_st / (sd * ss * (sd + ss))) * (iv.sin(phi_sub) * iv.mpf("0.5"))

    def _sin_phi_over_2sqrt_sin_mid(th_b: iv.mpf, phi_b: iv.mpf, arg_h: iv.mpf, is_left: bool) -> iv.mpf:
        if th_b.a < mp.mpf("0.01"):
            ph_h = iv.mpf([max(mp.mpf(0), (phi_b * iv.mpf("0.5")).a), max(mp.mpf(0), (phi_b * iv.mpf("0.5")).b)])
            val = iv.cos(ph_h) * iv.sqrt(iv.sin(ph_h))
            return iv.mpf([0, max(mp.mpf(0), val.b)])
        if th_b.b > mp.mpf("2.95"):
            bp = (iv.pi - phi_b) * iv.mpf("0.5")
            bp_cl = iv.mpf([max(mp.mpf(0), bp.a), max(mp.mpf(0), bp.b)])
            val = iv.cos(bp_cl) * iv.sqrt(iv.sin(bp_cl))
            return iv.mpf([0, max(mp.mpf(0), val.b)])
        mid_ang = (th_b - arg_h) if is_left else (th_b + arg_h)
        sin_sum = iv.sin(mid_ang)
        if not (sin_sum.a > 0):
            raise AssertionError(f"_sin_phi_over_2sqrt_sin_mid non-positive sin_sum={sin_sum} on mid_ang={mid_ang}")
        val = (iv.sin(phi_b) * iv.mpf("0.5")) / iv.sqrt(sin_sum)
        return iv.mpf([max(mp.mpf(0), val.a), max(mp.mpf(0), val.b)])

    for ta, tb in p0_th_boxes:
        th_b = iv.mpf([ta.a, tb.b])
        i0 = max(0, int(mp.floor(mp.mpf(((ta / iv.pi) * 64).a))))
        i1 = min(63, int(mp.floor(mp.mpf(((tb / iv.pi) * 64).b))))
        vmin_loc = iv.mpf(min(V_boxes_64[0][ii].a for ii in range(i0, i1 + 1)))

        s_th = iv.sin(th_b * iv.mpf("0.5")) ** 2
        I_near = iv.mpf(0)
        n_u = 16
        for ju in range(n_u):
            ub = iv.mpf([ju / n_u, (ju + 1) / n_u])
            u2 = ub ** 2
            hL_b = iv.mpf([min(ta.a, delta0.a), min(tb.b, delta0.b)])
            phi_b = th_b - hL_b * u2
            phi_b = iv.mpf([max(phi_b.a, mp.mpf(0)), max(phi_b.b, mp.mpf(0))])
            t_ph = iv.sin(phi_b * iv.mpf("0.5")) ** 2
            r_ts = iv.mpf([max(mp.mpf(0), (t_ph / s_th).a), min(mp.mpf(1), (t_ph / s_th).b)])
            arg_h = hL_b * u2 * iv.mpf("0.5")
            sinc_h = _sinc_half_dual(DualIV(arg_h, iv.mpf(0))).v
            sp_rat = _sin_phi_over_2sqrt_sin_mid(th_b, phi_b, arg_h, True)
            ss = iv.sqrt(s_th + t_ph)
            sd = iv.sqrt(iv.mpf([0, max((s_th - t_ph).b, mp.mpf(0))]))
            integrand = r_ts * ((2 * t_ph * iv.sqrt(2 / sinc_h)) / (ss * (ss + sd))) * sp_rat * (2 * hL_b * ub)
            I_near += (integrand / n_u).b

        if ta.a < (iv.pi - iv.mpf("1e-12")).a:
            hR_b = iv.mpf([max(mp.mpf(0), min(delta0.a, (iv.pi - tb).a)), min(delta0.b, (iv.pi - ta).b)])
            if hR_b.b > 0:
                for ju in range(n_u):
                    ub = iv.mpf([ju / n_u, (ju + 1) / n_u])
                    u2 = ub ** 2
                    phi_b = th_b + hR_b * u2
                    phi_b = iv.mpf([min(phi_b.a, iv.pi.a), min(phi_b.b, iv.pi.b)])
                    t_ph = iv.sin(phi_b * iv.mpf("0.5")) ** 2
                    arg_h = hR_b * u2 * iv.mpf("0.5")
                    sinc_h = _sinc_half_dual(DualIV(arg_h, iv.mpf(0))).v
                    sp_rat = _sin_phi_over_2sqrt_sin_mid(th_b, phi_b, arg_h, False)
                    ss = iv.sqrt(s_th + t_ph)
                    sd = iv.sqrt(iv.mpf([0, max((t_ph - s_th).b, mp.mpf(0))]))
                    integrand = ((2 * t_ph * iv.sqrt(2 / sinc_h)) / (ss * (ss + sd))) * sp_rat * (2 * hR_b * ub)
                    I_near += (integrand / n_u).b

        g_lo = iv.mpf(0) if (tb - delta0).b <= 0 else G0_sep_iv(iv.mpf([max(ta.a, delta0.a), tb.b]), True)
        g_hi = iv.mpf(0) if (ta + delta0).a >= iv.pi.b else G0_sep_iv(iv.mpf([ta.a, min(tb.b, (iv.pi - delta0).b)]), False)
        I_far = (iv.mpf(2) / k0) * (iv.mpf(g_lo.b) + iv.mpf(g_hi.b))
        cot_half = iv.cos(th_b * iv.mpf("0.5")) / iv.sin(th_b * iv.mpf("0.5"))
        b_th = (iv.mpf(I_near) + I_far + du0_sc) * cot_half / (vmin_loc ** 2)
        int_sq_p0 += ((tb - ta) * (b_th ** 2)).b

    H1_dL_p0 = pref0 * iv.sqrt(iv.mpf([0, int_sq_p0]))

    # 0.C: Cushion-free Bessel L^2 tail on cancellation-free R_0(phi) and W_{0,j}(phi) (j = 0..16):
    #   - Branch 1 ([0, phi]): exact phi^4/phi^4-cancelled sinc representation;
    #   - Piece 2A (int_phi^pi (1 - c_phi * P_invV2(eta)) cot(eta/2) deta in R_0): exact closed-form log + trig sum;
    #   - Piece 2B (int_phi^pi G_0(eta, phi) cot(eta/2) F(eta) deta): exact tau = 1 - (1 - s_phi)*sin^2(pi*t/2) substitution;
    #   - Piece 2C (-c_phi * int_phi^pi cot(eta/2) P_invV2(eta) B_{0,j}^-(eta) deta in W_{0,j}): exact division-free
    #     1D antiderivative + FTC derivative!
    J_cut_0 = J_self_max_by_pm[0]
    a0_0 = iv.mpf(2) ** (-34)
    q_cut_0 = iv.mpf(1) / 64
    t_pts_0 = (
        [iv.mpf(k) / 192 for k in range(0, 13)]
        + [iv.mpf(k) / 96 for k in range(7, 90)]
        + [iv.mpf(k) / 384 for k in range(360, 385)]
    )
    t_segs_0 = [(ta, tb, (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")) for ta, tb in zip(t_pts_0[:-1], t_pts_0[1:])]

    # Dyadic-near-endpoints (1 box/octave below 2^-10, 8 boxes/octave up to 1/64) + 850 uniform interior boxes:
    phi_boxes_0 = []
    cur_p0 = a0_0
    while (2 * cur_p0).b < q_cut_0.a:
        nsub_p0 = 1 if cur_p0.b < (mp.mpf(2) ** (-10)) else 8
        for k in range(nsub_p0):
            phi_boxes_0.append((cur_p0 * (iv.mpf(1) + iv.mpf(k) / nsub_p0), cur_p0 * (iv.mpf(1) + iv.mpf(k + 1) / nsub_p0)))
        cur_p0 = 2 * cur_p0
    for k in range(8):
        phi_boxes_0.append((cur_p0 + (q_cut_0 - cur_p0) * k / 8, cur_p0 + (q_cut_0 - cur_p0) * (k + 1) / 8))
    n_unif_0 = 850
    span_u0 = iv.pi - 2 * q_cut_0
    for k in range(n_unif_0):
        phi_boxes_0.append((q_cut_0 + span_u0 * k / n_unif_0, q_cut_0 + span_u0 * (k + 1) / n_unif_0))
    r_pts_0 = [a0_0]
    rc_0 = a0_0
    while (2 * rc_0).b < q_cut_0.a:
        rc_0 = 2 * rc_0
        r_pts_0.append(rc_0)
    r_pts_0.append(q_cut_0)
    for dhi, dlo in zip(reversed(r_pts_0[1:]), reversed(r_pts_0[:-1])):
        span_d = dhi - dlo
        nsub_r0 = 1 if dhi.b <= (mp.mpf(2) ** (-10)) else 8
        for k in range(nsub_r0):
            phi_boxes_0.append((iv.pi - dhi + span_d * k / nsub_r0, iv.pi - dhi + span_d * (k + 1) / nsub_r0))
    n_b0 = len(phi_boxes_0)
    mids_0 = [(pa + pb) * iv.mpf("0.5") for pa, pb in phi_boxes_0]
    dels_0 = [(pb - pa) * iv.mpf("0.5") for pa, pb in phi_boxes_0]

    # Precompute closed-form Piece 2A cosine weights from invV2_cos_panels[0]:
    # Since sum_{k=0}^{Nv} c_{0,k} == 1 identically, 1 - P_{invV2,0}(eta) = sum_{k=1}^{Nv} c_{0,k}*(1 - cos(k*eta)),
    # and int_phi^pi (1 - cos(k*eta))/tan(eta/2) deta = (cos(k*phi) - (-1)^k)/k + 2*sum_{m=1}^{k-1} (cos(m*phi) - (-1)^m)/m!
    vc0_p0 = invV2_cos_panels[0]
    Nv0_p0 = len(vc0_p0) - 1
    p2a_cos_w = [iv.mpf(0)] * (Nv0_p0 + 1)
    p2a_const = iv.mpf(0)
    for k in range(1, Nv0_p0 + 1):
        ck = vc0_p0[k]
        p2a_cos_w[k] += ck / k
        p2a_const -= ck * ((iv.mpf(1) if k % 2 == 0 else iv.mpf(-1)) / k)
        for m_i in range(1, k):
            p2a_cos_w[m_i] += (2 * ck) / m_i
            p2a_const -= (2 * ck) * ((iv.mpf(1) if m_i % 2 == 0 else iv.mpf(-1)) / m_i)
    p2a_cos_w[0] = p2a_const
    p2a_tab_0 = _build_cos_poly_table(p2a_cos_w)

    def _eval_p0_piece2A_dual(phi_d: DualIV) -> DualIV:
        c_phi = (phi_d * iv.mpf("0.5")).cos()
        s_phi = (phi_d * iv.mpf("0.5")).sin()
        sh_p4 = (phi_d * iv.mpf("0.25")).sin()
        term_log = (sh_p4 * sh_p4) * (-4) * (s_phi.log())
        pv_v = phi_d.v
        need_d = not (phi_d.d.a == 0 and phi_d.d.b == 0)
        if (pv_v.b - pv_v.a) < mp.mpf("1e-10"):
            acc_v = p2a_const
            acc_d = iv.mpf(0)
            c1, s1 = iv.cos(pv_v), iv.sin(pv_v)
            ck, sk = iv.mpf(1), iv.mpf(0)
            for m_i in range(1, Nv0_p0 + 1):
                if m_i % 16 == 0:
                    ck, sk = iv.cos(m_i * pv_v), iv.sin(m_i * pv_v)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                acc_v += p2a_cos_w[m_i] * ck
                if need_d:
                    acc_d -= (m_i * p2a_cos_w[m_i]) * sk
        else:
            i0, i1 = _tab_bin_range(pv_v)
            sl = slice(i0, i1 + 1)
            g0_lo, g0_hi, g1_lo, g1_hi, _, _, _ = p2a_tab_0
            acc_v = iv.mpf([min(g0_lo[sl]), max(g0_hi[sl])])
            acc_d = iv.mpf([min(g1_lo[sl]), max(g1_hi[sl])]) if need_d else iv.mpf(0)
        trig_d = DualIV(acc_v, acc_d * phi_d.d if need_d else iv.mpf(0))
        return term_log + c_phi * trig_d

    # Precompute division-free Piece 2C integrand M_j(eta) = cot(eta/2) * P_{invV2,0}(eta) * B_{0,j}^-(eta)
    # via sin(m*eta)/tan(eta/2) = 1 + cos(m*eta) + 2*sum_{l=1}^{m-1} cos(l*eta) and eta/tan(eta/2) = 2*cos(eta/2)/sinc(eta/2):
    b0_p0_tab, sparse_p0_tab = B_poly_tables[0]
    max_m_p0 = len(P_cos_panels[0]) - 1 + J_cut_0
    bj_cot_cos = [[iv.mpf(0)] * (max_m_p0 + 1) for _ in range(J_cut_0 + 1)]
    for j in range(J_cut_0 + 1):
        for m_i, beta_v in sparse_p0_tab[j]:
            bj_cot_cos[j][0] += beta_v
            bj_cot_cos[j][m_i] += beta_v
            for l_i in range(1, m_i):
                bj_cot_cos[j][l_i] += 2 * beta_v

    def _eval_Mj_p0_dual(eta_d: DualIV) -> list[DualIV]:
        inv_v2 = eval_invPV2_dual(0, eta_d)
        he = eta_d * iv.mpf("0.5")
        ev = eta_d.v
        if ev.a >= mp.mpf("0.05"):
            cot_h = he.cos() / he.sin()
            fac_cot = inv_v2 * cot_h
            bjs = eval_B_poly_dual(0, eta_d, J_cut_0, from_zero=True)
            return [fac_cot * bj for bj in bjs]
        lin_fac = (he.cos() * 2) / _sinc_half_dual(he)
        need_d = not (eta_d.d.a == 0 and eta_d.d.b == 0)
        c_arr = [iv.mpf(1)] + [iv.mpf(0)] * max_m_p0
        s_arr = [iv.mpf(0)] * (max_m_p0 + 1) if need_d else None
        if (ev.b - ev.a) < mp.mpf("1e-10"):
            c1, s1 = iv.cos(ev), iv.sin(ev)
            ck, sk = iv.mpf(1), iv.mpf(0)
            for l_i in range(1, max_m_p0 + 1):
                if l_i % 16 == 0:
                    ck, sk = iv.cos(l_i * ev), iv.sin(l_i * ev)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                c_arr[l_i] = ck
                if need_d:
                    s_arr[l_i] = sk
        else:
            for l_i in range(1, max_m_p0 + 1):
                c_arr[l_i] = iv.cos(l_i * ev)
                if need_d:
                    s_arr[l_i] = iv.sin(l_i * ev)
        out_m = []
        for j in range(J_cut_0 + 1):
            w_row = bj_cot_cos[j]
            sv = w_row[0]
            sd = iv.mpf(0)
            for l_i in range(1, max_m_p0 + 1):
                wl = w_row[l_i]
                if wl.a == 0 and wl.b == 0:
                    continue
                sv += wl * c_arr[l_i]
                if need_d:
                    sd -= (l_i * wl) * s_arr[l_i]
            trig_part = DualIV(sv, sd * eta_d.d if need_d else iv.mpf(0))
            out_m.append(inv_v2 * (lin_fac * b0_p0_tab[j] + trig_part))
        return out_m

    # Backward cumulative MVT integration of I_j(m_r) = int_{m_r}^pi M_j(eta) deta at all midpoints mids_0:
    Ij_mids_0 = [[iv.mpf(0)] * n_b0 for _ in range(J_cut_0 + 1)]
    pts_i0 = list(mids_0) + [iv.pi]
    cur_Ij = [iv.mpf(0) for _ in range(J_cut_0 + 1)]
    for r in range(n_b0 - 1, -1, -1):
        ea_seg, eb_seg = pts_i0[r], pts_i0[r + 1]
        n_s_i0 = 12 if (eb_seg - ea_seg).b > mp.mpf("0.004") else 6
        h_s = (eb_seg - ea_seg) / (2 * n_s_i0)
        for js in range(n_s_i0):
            sa = ea_seg + 2 * h_s * js
            sb = ea_seg + 2 * h_s * (js + 1)
            sm = ea_seg + h_s * (2 * js + 1)
            mv_list = _eval_Mj_p0_dual(DualIV(sm, iv.mpf(0)))
            md_list = _eval_Mj_p0_dual(DualIV(iv.mpf([sa.a, sb.b]), iv.mpf(1)))
            for j in range(J_cut_0 + 1):
                rad_s = (((md_list[j].d.b - md_list[j].d.a) * iv.mpf("0.5")) * (h_s ** 2)).b
                cur_Ij[j] += 2 * h_s * mv_list[j].v + iv.mpf([-rad_s, rad_s])
        for j in range(J_cut_0 + 1):
            Ij_mids_0[j][r] = cur_Ij[j]

    def _eval_invPV2_p0_val_deriv(eta_v: iv.mpf, need_d: bool, need_d2: bool = False):
        if (eta_v.b - eta_v.a) < mp.mpf("1e-10"):
            vc_q = invV2_cos_panels[0]
            kvc_q = invV2_k_panels[0]
            k2vc_q = invV2_k2_panels[0]
            n_v = len(vc_q) - 1
            pv_v = vc_q[0]
            dpv_v = iv.mpf(0)
            d2pv_v = iv.mpf(0)
            c1, s1 = iv.cos(eta_v), iv.sin(eta_v)
            ck, sk = iv.mpf(1), iv.mpf(0)
            for k in range(1, n_v + 1):
                if k % 16 == 0:
                    ck, sk = iv.cos(k * eta_v), iv.sin(k * eta_v)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                pv_v += vc_q[k] * ck
                if need_d:
                    dpv_v -= kvc_q[k] * sk
                    if need_d2:
                        d2pv_v -= k2vc_q[k] * ck
        else:
            i0, i1 = _tab_bin_range(eta_v)
            sl = slice(i0, i1 + 1)
            g0_lo, g0_hi, g1_lo, g1_hi, g2_lo, g2_hi, _ = invV2_tabs[0]
            pv_v = iv.mpf([min(g0_lo[sl]), max(g0_hi[sl])])
            dpv_v = iv.mpf([min(g1_lo[sl]), max(g1_hi[sl])]) if need_d else iv.mpf(0)
            d2pv_v = iv.mpf([min(g2_lo[sl]), max(g2_hi[sl])]) if (need_d and need_d2) else iv.mpf(0)
        if need_d2:
            return pv_v, dpv_v, d2pv_v
        return pv_v, dpv_v

    def _eval_B0_vals_derivs(eta_v: iv.mpf, need_d: bool, need_d2: bool = False):
        if (eta_v.b - eta_v.a) < mp.mpf("1e-10"):
            p_cos_0 = P_cos_panels[0]
            Nov0 = len(p_cos_0) - 1
            max_m0 = Nov0 + J_cut_0
            b0_0, sp_0 = B_poly_tables[0]
            s_arr = [iv.mpf(0)] * (max_m0 + 1)
            c_arr = [iv.mpf(1)] + [iv.mpf(0)] * Nov0 if need_d else None
            c1, s1 = iv.cos(eta_v), iv.sin(eta_v)
            ck, sk = iv.mpf(1), iv.mpf(0)
            for m_i in range(1, max_m0 + 1):
                if m_i % 16 == 0:
                    ck, sk = iv.cos(m_i * eta_v), iv.sin(m_i * eta_v)
                else:
                    ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
                s_arr[m_i] = sk
                if need_d and m_i <= Nov0:
                    c_arr[m_i] = ck
            p_val = iv.mpf(0)
            dp_val = iv.mpf(0)
            if need_d:
                p_val = p_cos_0[0]
                for l_i in range(1, Nov0 + 1):
                    p_val += p_cos_0[l_i] * c_arr[l_i]
                    if need_d2:
                        dp_val -= (l_i * p_cos_0[l_i]) * s_arr[l_i]
            vals = []
            detas = []
            d2etas = [] if need_d2 else None
            for j in range(J_cut_0 + 1):
                acc = b0_0[j] * eta_v
                for m_i, c_v in sp_0[j]:
                    acc += c_v * s_arr[m_i]
                vals.append(acc)
                detas.append(p_val * c_arr[j] if need_d else iv.mpf(0))
                if need_d2:
                    d2etas.append(dp_val * c_arr[j] - (j * p_val) * s_arr[j])
            if need_d2:
                return vals, detas, d2etas
            return vals, detas
        else:
            i0, i1 = _tab_bin_range(eta_v)
            sl = slice(i0, i1 + 1)
            bm_lo_j, bm_hi_j, _, _ = B_bin_tables[0]
            p_val = iv.mpf(0)
            dp_val = iv.mpf(0)
            if need_d:
                p0_lo, p0_hi, p1_lo, p1_hi, _, _, _ = P_cos_tabs[0]
                p_val = iv.mpf([min(p0_lo[sl]), max(p0_hi[sl])])
                if need_d2:
                    dp_val = iv.mpf([min(p1_lo[sl]), max(p1_hi[sl])])
            vals = []
            detas = []
            d2etas = [] if need_d2 else None
            for j in range(J_cut_0 + 1):
                vals.append(iv.mpf([min(bm_lo_j[j][sl]), max(bm_hi_j[j][sl])]))
                if not need_d:
                    detas.append(iv.mpf(0))
                else:
                    cj = iv.mpf(1) if j == 0 else iv.cos(j * eta_v)
                    detas.append(p_val * cj)
                    if need_d2:
                        sj = iv.mpf(0) if j == 0 else iv.sin(j * eta_v)
                        d2etas.append(dp_val * cj - (j * p_val) * sj)
            if need_d2:
                return vals, detas, d2etas
            return vals, detas

    def _eval_p0_pair_bd_t(phi_box: iv.mpf, t_box: iv.mpf):
        """
        Second-order BiDualIV wrt t on t_box at fixed phi in phi_box (phi' = phi'' = 0, t' = 1, t'' = 0),
        with exact cancellation-free tau^2 * d/dt and tau^2 * d^2/dt^2 on Piece 2B.
        """
        D1, D2 = BiDualIV(1), BiDualIV(2)
        phi_bd = BiDualIV(phi_box)
        t_bd = BiDualIV(t_box, iv.mpf(1), iv.mpf(1), iv.mpf(0))
        half_p = phi_bd * iv.mpf("0.5")
        c_phi = half_p.cos()
        s_phi = half_p.sin()
        sinc_hp = _sinc_half_dual(half_p)
        t2 = t_bd * t_bd

        # Branch 1:
        om_t2 = D1 - t2
        eta1 = phi_bd * om_t2
        half_e1 = eta1 * iv.mpf("0.5")
        ch_e1 = half_e1.cos()
        q0 = (om_t2 * _sinc_half_dual(half_e1)) / sinc_hp
        r_s = q0 * q0
        sinc1 = _sinc_half_dual(half_p * t2)
        if phi_box.b <= mp.mpf("2.0"):
            fac_2m = (D2 - t2) * _sinc_half_dual(half_p * (D2 - t2))
        else:
            h2_b1 = BiDualIV(iv.pi - phi_box)
            fac_2m = (h2_b1 + half_p * t2).sin() / half_p
        u_core = ((fac_2m * sinc1) / (sinc_hp * sinc_hp)) * (D1 + r_s)
        u_sq = u_core * t2
        u_v = t_bd * u_core.sqrt()
        W_u = u_v * ((D1 + u_v) * iv.mpf("0.5")).sqrt()
        num_alg = D2 + u_v * 2 + u_sq
        den_alg = (D1 + u_v) * (D1 + W_u) * ((D1 + r_s) * ((D1 + u_v) * iv.mpf("0.5"))).sqrt() * 2
        fac_clean = (BiDualIV(4) / (fac_2m * sinc1)).sqrt() * 2
        b1 = (c_phi * (q0 * r_s * ch_e1) * (num_alg / den_alg) * fac_clean) * eval_invPV2_dual(0, eta1)
        bjs1 = eval_B_poly_dual(0, eta1, J_cut_0, from_zero=True)
        b1_wj = [b1 * bjs1[j] for j in range(J_cut_0 + 1)]

        # Piece 2B with exact cancellation-free 1st and 2nd t-derivatives of tau^2 * g(eta2):
        ang_p4 = (iv.pi - phi_box) * iv.mpf("0.25")
        A_v = iv.sin(ang_p4) * iv.sqrt(iv.mpf(2))
        sp_v = s_phi.v
        ang_t = t_bd * (iv.pi * iv.mpf("0.5"))
        st = ang_t.sin()
        ct = ang_t.cos()
        tau = ct * ct + (st * st) * sp_v
        st_v, ct_v, tau_v = st.v, ct.v, tau.v
        om_inv_sp = iv.mpf([max(mp.mpf(0), (iv.mpf(1) / sp_v - iv.mpf(1)).a), max(mp.mpf(0), (iv.mpf(1) / sp_v - iv.mpf(1)).b)])
        ct2_cl = iv.mpf([max(mp.mpf(0), (ct_v ** 2).a), max(mp.mpf(0), (ct_v ** 2).b)])
        eta2_v = 2 * _iv_asin_full(iv.mpf(1) / (iv.mpf(1) + om_inv_sp * ct2_cl))

        ta_lo, tb_hi = max(mp.mpf(0), tau_v.a), max(mp.mpf(0), tau_v.b)
        sp_lo, sp_hi = max(mp.mpf(0), sp_v.a), max(mp.mpf(0), sp_v.b)
        r_lo_t = mp.mpf(0) if ta_lo == 0 else (iv.mpf(ta_lo) / iv.sqrt(iv.mpf(ta_lo) + iv.mpf(sp_hi))).a
        r_hi_t = (iv.mpf(tb_hi) / iv.sqrt(iv.mpf(tb_hi) + iv.mpf(sp_lo))).b
        tau_over_sq = iv.mpf([r_lo_t, r_hi_t])
        sp_over_sq = iv.mpf([
            mp.mpf(0) if sp_lo == 0 else (iv.mpf(sp_lo) / iv.sqrt(iv.mpf(tb_hi) + iv.mpf(sp_lo))).a,
            (iv.mpf(sp_hi) / iv.sqrt(iv.mpf(ta_lo) + iv.mpf(sp_hi))).b,
        ])
        sp_over_sum = iv.mpf([
            mp.mpf(0) if sp_lo == 0 else (iv.mpf(sp_lo) / (iv.mpf(tb_hi) + iv.mpf(sp_lo))).a,
            min(mp.mpf("0.5"), (iv.mpf(sp_hi) / (iv.mpf(ta_lo) + iv.mpf(sp_hi))).b),
        ])

        dtau_v = -iv.pi * (A_v ** 2) * st_v * ct_v
        d2tau_v = -iv.mpf("0.5") * (iv.pi ** 2) * (A_v ** 2) * (ct_v ** 2 - st_v ** 2)
        tau_eta1 = (2 * iv.pi) * A_v * st_v * sp_over_sq
        tau2_eta1 = (2 * iv.pi) * sp_v * A_v * st_v * tau_over_sq
        tau2_eta1_sq = (((2 * iv.pi) * A_v * st_v) ** 2) * (sp_v * sp_over_sum)
        tau2_eta2 = (iv.pi ** 2) * A_v * ct_v * (
            sp_v * tau_over_sq + (A_v ** 2) * (st_v ** 2) * (3 * tau_over_sq * sp_over_sum + 2 * sp_over_sq * sp_over_sum)
        )

        t2_tau = tau * tau
        s_plus = (D1 + tau).sqrt()
        s_1pt2 = (D1 + t2_tau).sqrt()
        sd_tau = st * (s_plus * A_v)
        den_2b = s_plus * s_1pt2 * (s_1pt2 + sd_tau)
        K_tau2 = (ct * t2_tau * (c_phi.v * A_v * (4 * iv.pi))) / den_2b

        pv2, dpv2, d2pv2 = _eval_invPV2_p0_val_deriv(eta2_v, True, True)
        v_iv2 = (tau_v ** 2) * pv2
        d1_iv2 = (2 * tau_v * dtau_v) * pv2 + tau2_eta1 * dpv2
        d2_iv2 = (2 * (dtau_v ** 2) + 2 * tau_v * d2tau_v) * pv2 + (4 * dtau_v * tau_eta1 + tau2_eta2) * dpv2 + tau2_eta1_sq * d2pv2
        b2b = K_tau2 * BiDualIV(v_iv2, d1_iv2, d1_iv2, d2_iv2)

        b2_vals, b2_detas, b2_d2etas = _eval_B0_vals_derivs(eta2_v, True, True)
        b2_wj = []
        for j in range(J_cut_0 + 1):
            g0 = pv2 * b2_vals[j]
            g1 = dpv2 * b2_vals[j] + pv2 * b2_detas[j]
            g2 = d2pv2 * b2_vals[j] + 2 * dpv2 * b2_detas[j] + pv2 * b2_d2etas[j]
            vj = (tau_v ** 2) * g0
            d1j = (2 * tau_v * dtau_v) * g0 + tau2_eta1 * g1
            d2j = (2 * (dtau_v ** 2) + 2 * tau_v * d2tau_v) * g0 + (4 * dtau_v * tau_eta1 + tau2_eta2) * g1 + tau2_eta1_sq * g2
            b2_wj.append(K_tau2 * BiDualIV(vj, d1j, d1j, d2j))
        return b1, b2b, b1_wj, b2_wj

    def _eval_p0_pair_cancelled(phi_d: DualIV, t_d: DualIV):
        """
        Evaluate BOTH Branch 1 ([0, phi]) and Piece 2B ([phi, pi]) together with exact algebraic
        tau^2 * d_eta2 = (tau / sqrt(tau + s_phi)) * (...) cancellation (zero small denominator).
        """
        D1, D2 = DualIV(1), DualIV(2)
        need_d = not (phi_d.d.a == 0 and phi_d.d.b == 0 and t_d.d.a == 0 and t_d.d.b == 0)
        half_p = phi_d * iv.mpf("0.5")
        c_phi = half_p.cos()
        s_phi = half_p.sin()
        sinc_hp = _sinc_half_dual(half_p)
        t2 = t_d * t_d

        # Branch 1:
        om_t2 = D1 - t2
        eta1 = phi_d * om_t2
        half_e1 = eta1 * iv.mpf("0.5")
        ch_e1 = half_e1.cos()
        q0 = (om_t2 * _sinc_half_dual(half_e1)) / sinc_hp
        r_s = q0 * q0
        sinc1 = _sinc_half_dual(half_p * t2)
        if phi_d.v.b <= mp.mpf("2.0"):
            fac_2m = (D2 - t2) * _sinc_half_dual(half_p * (D2 - t2))
        else:
            h2_b1 = DualIV(iv.pi) - phi_d
            fac_2m = (h2_b1 + half_p * t2).sin() / half_p
        u_core = ((fac_2m * sinc1) / (sinc_hp * sinc_hp)) * (D1 + r_s)
        u_sq = u_core * t2
        u_v = t_d * u_core.sqrt()
        W_u = u_v * ((D1 + u_v) * iv.mpf("0.5")).sqrt()
        num_alg = D2 + u_v * 2 + u_sq
        den_alg = (D1 + u_v) * (D1 + W_u) * ((D1 + r_s) * ((D1 + u_v) * iv.mpf("0.5"))).sqrt() * 2
        fac_clean = (DualIV(4) / (fac_2m * sinc1)).sqrt() * 2
        pv1, dpv1 = _eval_invPV2_p0_val_deriv(eta1.v, need_d)
        b1 = (c_phi * (q0 * r_s * ch_e1) * (num_alg / den_alg) * fac_clean) * DualIV(pv1, dpv1 * eta1.d if need_d else iv.mpf(0))
        b1_vals, b1_detas = _eval_B0_vals_derivs(eta1.v, need_d)
        b1_wj = [b1 * DualIV(b1_vals[j], b1_detas[j] * eta1.d if need_d else iv.mpf(0)) for j in range(J_cut_0 + 1)]

        # Piece 2B: tau = ct^2 + s_phi * st^2 in [s_phi, 1], sin(eta2/2) = s_phi / tau
        ang_p4 = (DualIV(iv.pi) - phi_d) * iv.mpf("0.25")
        sq_om_sp = ang_p4.sin() * iv.sqrt(iv.mpf(2))
        cos_p4_comp = ang_p4.cos() * iv.sqrt(iv.mpf(2))
        ang_t = t_d * (iv.pi * iv.mpf("0.5"))
        st = ang_t.sin()
        ct = ang_t.cos()
        tau = ct * ct + s_phi * (st * st)
        om_inv_sp = iv.mpf([max(mp.mpf(0), (iv.mpf(1) / s_phi.v - iv.mpf(1)).a), max(mp.mpf(0), (iv.mpf(1) / s_phi.v - iv.mpf(1)).b)])
        ct2_cl = iv.mpf([max(mp.mpf(0), (ct.v ** 2).a), max(mp.mpf(0), (ct.v ** 2).b)])
        eta2_v = 2 * _iv_asin_full(iv.mpf(1) / (iv.mpf(1) + om_inv_sp * ct2_cl))

        tau2_d_eta2 = iv.mpf(0)
        if need_d:
            ta_lo = max(mp.mpf(0), tau.v.a)
            tb_hi = max(mp.mpf(0), tau.v.b)
            sp_lo = max(mp.mpf(0), s_phi.v.a)
            sp_hi = max(mp.mpf(0), s_phi.v.b)
            r_lo_t = mp.mpf(0) if ta_lo == 0 else (iv.mpf(ta_lo) / iv.sqrt(iv.mpf(ta_lo) + iv.mpf(sp_hi))).a
            r_hi_t = (iv.mpf(tb_hi) / iv.sqrt(iv.mpf(tb_hi) + iv.mpf(sp_lo))).b
            tau_over_sq = iv.mpf([r_lo_t, r_hi_t])
            tau2_d_eta2 = tau_over_sq * (cos_p4_comp.v * ct.v * phi_d.d + (2 * iv.pi) * s_phi.v * sq_om_sp.v * st.v * t_d.d)

        t2_tau = tau * tau
        s_plus = (D1 + tau).sqrt()
        s_1pt2 = (D1 + t2_tau).sqrt()
        sd_tau = st * sq_om_sp * s_plus
        den_2b = s_plus * s_1pt2 * (s_1pt2 + sd_tau)
        K_tau2 = (c_phi * sq_om_sp * ct * t2_tau * (4 * iv.pi)) / den_2b

        pv2, dpv2 = _eval_invPV2_p0_val_deriv(eta2_v, need_d)
        tau2_invV2 = DualIV((tau.v ** 2) * pv2, ((2 * tau.v * tau.d) * pv2 + dpv2 * tau2_d_eta2) if need_d else iv.mpf(0))
        b2b = K_tau2 * tau2_invV2
        b2_vals, b2_detas = _eval_B0_vals_derivs(eta2_v, need_d)
        wj_pair = []
        for j in range(J_cut_0 + 1):
            prod_v = pv2 * b2_vals[j]
            if need_d:
                prod_de = dpv2 * b2_vals[j] + pv2 * b2_detas[j]
                tau2_prod = DualIV((tau.v ** 2) * prod_v, (2 * tau.v * tau.d) * prod_v + prod_de * tau2_d_eta2)
            else:
                tau2_prod = DualIV((tau.v ** 2) * prod_v, iv.mpf(0))
            wj_pair.append(b1_wj[j] + K_tau2 * tau2_prod)
        return b1 + b2b, wj_pair

    # Piecewise L^2-weighted 2nd-order midpoint remainder (|F_tt| * hs^3 / 3) over covering super-boxes of [a0_0, pi - a0_0]:
    sboxes_0 = []
    cur_s0 = a0_0
    while (2 * cur_s0).b < q_cut_0.a:
        sboxes_0.append((cur_s0, 2 * cur_s0))
        cur_s0 = 2 * cur_s0
    sboxes_0.append((cur_s0, q_cut_0))
    for k in range(32):
        sboxes_0.append((q_cut_0 + span_u0 * k / 32, q_cut_0 + span_u0 * (k + 1) / 32))
    for dhi, dlo in zip(reversed(r_pts_0[1:]), reversed(r_pts_0[:-1])):
        sboxes_0.append((iv.pi - dhi, iv.pi - dlo))

    l2_in_r0_sq = iv.mpf(0)
    l2_in_w0_sq_j = [iv.mpf(0) for _ in range(J_cut_0 + 1)]
    for pa, pb in sboxes_0:
        pbox_s0 = iv.mpf([pa.a, pb.b])
        rr_loc = iv.mpf(0)
        rw_loc_j = [iv.mpf(0) for _ in range(J_cut_0 + 1)]
        for ta_s, tb_s, _tm, hs in t_segs_0:
            b1_bd, b2_bd, b1_wj_bd, b2_wj_bd = _eval_p0_pair_bd_t(pbox_s0, iv.mpf([ta_s.a, tb_s.b]))
            rr_loc += _mid_err_bd(b1_bd, hs) + _mid_err_bd(b2_bd, hs)
            for j in range(J_cut_0 + 1):
                rw_loc_j[j] += _mid_err_bd(b1_wj_bd[j], hs) + _mid_err_bd(b2_wj_bd[j], hs)
        dp_box_0 = pb - pa
        l2_in_r0_sq += (dp_box_0 * (rr_loc ** 2)).b
        for j in range(J_cut_0 + 1):
            l2_in_w0_sq_j[j] += (dp_box_0 * (rw_loc_j[j] ** 2)).b
    bessel_in_r0 = iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_r0_sq.b]))
    bessel_in_w0_j = [iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_w0_sq_j[j].b])) for j in range(J_cut_0 + 1)]

    # Exact kernel integral bounds M_{K,0}(a0_0) on [a0_0, pi - a0_0]:
    # Note on [phi, pi], int_phi^pi G_0*cot(eta/2) deta = c_phi * int_{s_phi}^1 4*tau^4 / (sqrt(1-tau^2)*(1+tau^2+sqrt(1-tau^4))) dtau
    # <= int_0^1 2*tau^2 / sqrt(1 - tau^2) dtau = pi / 2 (since tau^4 <= tau^2 and u -> 1 + u + sqrt(1 - u^2) is concave with h(0)=h(1)=2)!
    I_left_0 = iv.mpf(0)
    for ju in range(32):
        ua, ub_ = iv.mpf(ju) / 32, iv.mpf(ju + 1) / 32
        u_iv = iv.mpf([ua.a, ub_.b])
        u2_iv = u_iv ** 2
        tau_iv = iv.mpf(1) - u2_iv
        v_iv = u_iv * iv.sqrt(iv.mpf(2) - u2_iv)
        Wv_iv = v_iv * iv.sqrt((iv.mpf(1) + v_iv) * iv.mpf("0.5"))
        integrand_u = tau_iv * (iv.mpf(2) + 2 * v_iv + v_iv ** 2) / ((iv.mpf(1) + v_iv) * (iv.mpf(1) + Wv_iv) * iv.sqrt(iv.mpf(2) - u2_iv) * iv.sqrt((iv.mpf(1) + v_iv) * iv.mpf("0.5")))
        I_left_0 += (integrand_u / 32).b
    M_K0_int = iv.mpf(I_left_0) + iv.pi * iv.mpf("0.5") - 2 * iv.log(iv.sin(a0_0 * iv.mpf("0.5")))
    invV2_sup_0 = iv.mpf(1) / (Vmin0 ** 2) + eps_invV2_panels[0]
    extra_unif_R0 = M_K0_int * eps_invV2_panels[0]
    extra_unif_W0 = M_K0_int * (iv.pi * Phi_inf[0] * eps_invV2_panels[0] + iv.sqrt(iv.pi) * E_L2_panels[0] * invV2_sup_0)

    # Global collar sups on [0, a0_0] U [pi - a0_0, pi]:
    V0_max_zb = iv.mpf(max(vb.b for vb in V_boxes_64[0]))
    w0_zbar_sup = iv.mpf(abs(step1_info["u_ranges_zbar"][0]).b)
    r0_col_log = (a0_0 ** 2) * abs(iv.log(a0_0 * iv.mpf("0.25"))) + 2 * iv.log(iv.mpf(1) / iv.sin((iv.pi - a0_0) * iv.mpf("0.5"))) * (iv.mpf(1) + iv.mpf(1) / (Vmin0 ** 2))
    col_sup_R0 = (iv.mpf(I_left_0) + iv.pi * iv.mpf("0.5")) / (Vmin0 ** 2) + r0_col_log + (iv.pi * (iv.mpf(1) + V0_max_zb) * lam0 * w0_zbar_sup * iv.sqrt(X1)) / (Vmin0 ** 2)
    col_sup_W0 = (Phi_inf[0] / (Vmin0 ** 2)) * (iv.pi * iv.mpf(I_left_0) + (iv.pi ** 2) * iv.mpf("0.5") + 2 * iv.pi)

    def _bessel_from_cached_mids_boxes(mids_arr, boxes_arr, N_cut, a0_v, del_v, col_sup, extra_rad):
        p_coeffs = []
        wt_m = mp.mpf((2 * del_v).mid)
        mids_loc = [a0_v + (2 * r + 1) * del_v for r in range(len(mids_arr))]
        for k in range(N_cut + 1):
            fac = (mp.mpf(1) / mp.pi) if k == 0 else (mp.mpf(2) / mp.pi)
            s = mp.mpf(0)
            for m, mv in zip(mids_loc, mids_arr):
                s += wt_m * mp.mpf(mv.v.mid) * mp.cos(k * mp.mpf(m.mid))
            pk = fac * s
            p_coeffs.append(iv.mpf([pk, pk]))
        p_l1 = sum((abs(pk) for pk in p_coeffs), iv.mpf(0))
        int_sq = (2 * a0_v * ((col_sup + p_l1) ** 2)).b  # covers BOTH [0, a0_v] and [pi - a0_v, pi]
        d2 = del_v ** 2
        d3_23 = (iv.mpf(2) / 3) * (del_v ** 3)
        for r in range(len(mids_arr)):
            m_iv = mids_loc[r]
            p_box = iv.mpf([(a0_v + 2 * r * del_v).a, (a0_v + 2 * (r + 1) * del_v).b])
            pm_v = p_coeffs[0]
            pp_box = iv.mpf(0)
            for k in range(1, N_cut + 1):
                pk = p_coeffs[k]
                pm_v += pk * iv.cos(k * m_iv)
                pp_box -= (k * pk) * iv.sin(k * p_box)
            a_r = mids_arr[r].v - pm_v
            D_r = boxes_arr[r].d - pp_box
            b_mid_iv, eps_r = _iv_mid_rad(D_r)
            abs_a = iv.mpf(abs(a_r).b)
            abs_b = abs(b_mid_iv)
            int_sq += (2 * del_v * (abs_a ** 2) + d3_23 * (abs_b ** 2) + 2 * eps_r * (abs_a * d2 + abs_b * d3_23) + d3_23 * (eps_r ** 2)).b
        return iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, int_sq])) + iv.sqrt(iv.mpf(2)) * iv.mpf([0, extra_rad.b])

    def _eval_p0_box_r(r: int):
        iv.dps = 28
        mp.dps = 40
        pa, pb = phi_boxes_0[r]
        m_iv = mids_0[r]
        del_r = dels_0[r]
        p_box = iv.mpf([pa.a, pb.b])
        mj_box_vals = _eval_Mj_p0_dual(DualIV(p_box, iv.mpf(0)))
        r0_mid_out = None
        wj_mid_out = None
        r0_box_out = None
        wj_box_out = None
        for is_box, pd in [(False, DualIV(m_iv, iv.mpf(0))), (True, DualIV(p_box, iv.mpf(1)))]:
            r0_acc = _eval_p0_piece2A_dual(pd)
            wj_acc = []
            if not is_box:
                cp_m = iv.cos(m_iv * iv.mpf("0.5"))
                for j in range(J_cut_0 + 1):
                    wj_acc.append(DualIV(-cp_m * Ij_mids_0[j][r], iv.mpf(0)))
            else:
                cp_b = iv.cos(p_box * iv.mpf("0.5"))
                sp_bh = iv.sin(p_box * iv.mpf("0.5")) * iv.mpf("0.5")
                for j in range(J_cut_0 + 1):
                    rad_ij = (del_r * abs(mj_box_vals[j].v)).b
                    ij_b = Ij_mids_0[j][r] + iv.mpf([-rad_ij, rad_ij])
                    # Exact FTC derivative d/dphi [-cos(phi/2) * I_j(phi)] = 0.5*sin(phi/2)*I_j(phi) + cos(phi/2)*M_j(phi)
                    wj_acc.append(DualIV(-cp_b * ij_b, sp_bh * ij_b + cp_b * mj_box_vals[j].v))

            for _ta, _tb, tm, hs in t_segs_0:
                td_c = DualIV(tm, iv.mpf(0))
                wt_t = 2 * hs
                btot_p, bwj_p = _eval_p0_pair_cancelled(pd, td_c)
                r0_acc = r0_acc + btot_p * wt_t
                for j in range(J_cut_0 + 1):
                    wj_acc[j] = wj_acc[j] + bwj_p[j] * wt_t
            if not is_box:
                r0_mid_out = r0_acc.v._mpi_
                wj_mid_out = [w.v._mpi_ for w in wj_acc]
            else:
                r0_box_out = (r0_acc.v._mpi_, r0_acc.d._mpi_)
                wj_box_out = [(w.v._mpi_, w.d._mpi_) for w in wj_acc]
        return (r0_mid_out, wj_mid_out, r0_box_out, wj_box_out)

    n_workers_s3 = min(2, int(os.environ.get("HQSW_PART1_WORKERS", "2")))
    use_fork_s3 = (n_workers_s3 > 1) and ("fork" in mp_proc.get_all_start_methods())
    global _STEP3_P0_BOX_WORKER_FN
    _STEP3_P0_BOX_WORKER_FN = _eval_p0_box_r
    if use_fork_s3:
        with mp_proc.get_context("fork").Pool(n_workers_s3) as pool_s3:
            raw_p0 = pool_s3.map(_step3_p0_pool_entry, range(n_b0))
    else:
        raw_p0 = [_eval_p0_box_r(r) for r in range(n_b0)]

    iv.dps = 28
    mp.dps = 40
    R0_mids = [DualIV(iv.make_mpf(item[0]), iv.mpf(0)) for item in raw_p0]
    R0_boxes = [DualIV(iv.make_mpf(item[2][0]), iv.make_mpf(item[2][1])) for item in raw_p0]
    W0j_mids = [[DualIV(iv.make_mpf(item[1][j]), iv.mpf(0)) for item in raw_p0] for j in range(J_cut_0 + 1)]
    W0j_boxes = [[DualIV(iv.make_mpf(item[3][j][0]), iv.make_mpf(item[3][j][1])) for item in raw_p0] for j in range(J_cut_0 + 1)]

    bessel_R0 = (iv.pi * iv.mpf("0.5")) * _bessel_from_var_boxes(
        R0_mids, R0_boxes, phi_boxes_0, mids_0, dels_0, N0, a0_0, col_sup_R0, a0_0, col_sup_R0, bessel_in_r0, extra_unif_R0
    )
    dL_X1_bound = pref0 * (iv.pi / k0 + bessel_R0)
    term_p0_rank1 = dL_X1_bound * norm_A_afp

    term_p0_low = iv.mpf(0)
    for j in range(J_cut_0 + 1):
        fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
        bt_wj = _bessel_from_var_boxes(
            W0j_mids[j], W0j_boxes[j], phi_boxes_0, mids_0, dels_0, N0, a0_0, col_sup_W0, a0_0, col_sup_W0, bessel_in_w0_j[j], extra_unif_W0
        )
        term_p0_low += cn_by_panel[0][j] * (fac * pref0 * bt_wj)

    H1_fpsi_p0 = (Phi_inf[0] + 2 * Phip_inf[0]) * H1_dL_p0
    w_cs_p0 = iv.sqrt(sum(((cn_by_panel[0][j] / j) ** 2 for j in range(J_cut_0 + 1, N0 + 1)), iv.mpf(0)))
    term_p0_high = w_cs_p0 * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_p0
    term_p0_tail = iv.sqrt(iv.mpf(2) / (iv.pi * N0)) * H1_fpsi_p0

    term_p0_other = iv.mpf(0)
    for qm in range(1, 5):
        term_p0_other += bound_off_panel_bessel_rigorous(0, qm, du0_p0)

    Z1_p0 = term_p0_rank1 + term_p0_low + term_p0_high + term_p0_tail + term_p0_other + term_p0_dp
    Z1_panels = [Z1_p0]
    breakdown = [{
        "panel": 0, "N": N0,
        "total": Z1_p0, "rank1": term_p0_rank1, "low": term_p0_low,
        "high": term_p0_high, "tail": term_p0_tail, "other": term_p0_other, "dp": term_p0_dp,
        "H1_dL": H1_dL_p0, "du0_exact": du0_p0,
    }]
    print(
        f"  [Step 3] Panel 0 done ({time.time() - t0:.1f}s): total <= {float(mp.mpf(Z1_p0.b)):.5f} "
        f"(rank1={float(mp.mpf(term_p0_rank1.b)):.5f}, low={float(mp.mpf(term_p0_low.b)):.5f}, "
        f"high={float(mp.mpf(term_p0_high.b)):.5f}, tail={float(mp.mpf(term_p0_tail.b)):.5f}, "
        f"other={float(mp.mpf(term_p0_other.b)):.5f})",
        flush=True,
    )

    # ---------------- PANELS 1, 2, 3 (m = 1, 2, 3) ----------------
    for m in [1, 2, 3]:
        Nm = N_list[m]
        km = Nm + 1
        am, bm = edges_loc[m], edges_loc[m + 1]
        hm = bm - am

        du0_m = C_hp_loc * (iv.pi * iv.mpf("0.5")) * _bessel_tail_mvt_dual(
            lambda pd, _m=m: eval_du0_kern_dual(_m, pd), Nm, n_boxes=160
        )
        dp_m = (lam0 / (cl_hat ** 2)) * du0_m
        term_m_dp = cn_p * dp_m

        # Self-panel phi-IBP H^1(theta) via 48 contiguous real boxes on [0, pi]:
        delta_m = iv.mpf(1) / km
        int_sq_m = iv.mpf(0)
        n_thm = 48
        for ks in range(n_thm):
            ta = iv.pi * ks / n_thm
            tb = iv.pi * (ks + 1) / n_thm
            th_b = iv.mpf([ta.a, tb.b])
            i0 = max(0, int(mp.floor(mp.mpf(((ta / iv.pi) * 64).a))))
            i1 = min(63, int(mp.floor(mp.mpf(((tb / iv.pi) * 64).b))))
            vmin_loc = iv.mpf(min(V_boxes_64[m][ii].a for ii in range(i0, i1 + 1)))
            t_s = iv.sin(th_b * iv.mpf("0.5")) ** 2
            xb = aq_m = am + hm * t_s

            I_near_m = iv.mpf(0)
            n_u = 16
            if tb.b > mp.mpf("1e-12"):
                hL_b = iv.mpf([min(ta.a, delta_m.a), min(tb.b, delta_m.b)])
                for ju in range(n_u):
                    ub = iv.mpf([ju / n_u, (ju + 1) / n_u])
                    u2 = ub ** 2
                    phi_b = iv.mpf([max((th_b - hL_b * u2).a, mp.mpf(0)), max((th_b - hL_b * u2).b, mp.mpf(0))])
                    xi_b = am + hm * (iv.sin(phi_b * iv.mpf("0.5")) ** 2)
                    arg_h = hL_b * u2 * iv.mpf("0.5")
                    sinc_h = _sinc_half_dual(DualIV(arg_h, iv.mpf(0))).v
                    sp_rat = _sin_phi_over_2sqrt_sin_mid(th_b, phi_b, arg_h, True)
                    ss = iv.sqrt(xb + xi_b)
                    sd = iv.sqrt(iv.mpf([0, max((xb - xi_b).b, mp.mpf(0))]))
                    integ = ((2 * (xi_b ** 2) * iv.sqrt(2 / (hm * sinc_h))) / (ss * (ss + sd))) * (hm * sp_rat) * (2 * hL_b * ub)
                    I_near_m += (integ / n_u).b

            if ta.a < (iv.pi - iv.mpf("1e-12")).a:
                hR_b = iv.mpf([max(mp.mpf(0), min(delta_m.a, (iv.pi - tb).a)), min(delta_m.b, (iv.pi - ta).b)])
                if hR_b.b > 0:
                    for ju in range(n_u):
                        ub = iv.mpf([ju / n_u, (ju + 1) / n_u])
                        u2 = ub ** 2
                        phi_b = iv.mpf([min((th_b + hR_b * u2).a, iv.pi.a), min((th_b + hR_b * u2).b, iv.pi.b)])
                        xi_b = am + hm * (iv.sin(phi_b * iv.mpf("0.5")) ** 2)
                        arg_h = hR_b * u2 * iv.mpf("0.5")
                        sinc_h = _sinc_half_dual(DualIV(arg_h, iv.mpf(0))).v
                        sp_rat = _sin_phi_over_2sqrt_sin_mid(th_b, phi_b, arg_h, False)
                        ss = iv.sqrt(xb + xi_b)
                        sd = iv.sqrt(iv.mpf([0, max((xi_b - xb).b, mp.mpf(0))]))
                        integ = ((2 * xb * xi_b * iv.sqrt(2 / (hm * sinc_h))) / (ss * (ss + sd))) * (hm * sp_rat) * (2 * hR_b * ub)
                        I_near_m += (integ / n_u).b

            def _Km_sep_iv(th_sub: iv.mpf, left_side: bool) -> iv.mpf:
                x_sub = am + hm * (iv.sin(th_sub * iv.mpf("0.5")) ** 2)
                p_sub = (th_sub - delta_m) if left_side else (th_sub + delta_m)
                xi_sub = am + hm * (iv.sin(p_sub * iv.mpf("0.5")) ** 2)
                dx_sep = hm * iv.sin(delta_m * iv.mpf("0.5")) * iv.sin(
                    (th_sub - delta_m * iv.mpf("0.5")) if left_side else (th_sub + delta_m * iv.mpf("0.5"))
                )
                if not (dx_sep.a > 0):
                    raise AssertionError(f"_Km_sep_iv non-positive dx_sep={dx_sep} on panel {m}")
                sd = iv.sqrt(dx_sep)
                ss = iv.sqrt(x_sub + xi_sub)
                num_v = (2 * (xi_sub ** 2)) if left_side else (2 * x_sub * xi_sub)
                return (num_v / (sd * ss * (sd + ss))) * (hm * iv.mpf("0.5") * iv.sin(p_sub))

            k_lo_b = mp.mpf(0) if (tb - delta_m).b <= 0 else _Km_sep_iv(iv.mpf([max(ta.a, delta_m.a), tb.b]), True).b
            k_hi_b = mp.mpf(0) if (ta + delta_m).a >= iv.pi.b else _Km_sep_iv(iv.mpf([ta.a, min(tb.b, (iv.pi - delta_m).b)]), False).b

            du_b = (C_hp_loc / xb) * (iv.mpf(I_near_m) + (iv.mpf(2) / km) * iv.mpf(k_lo_b + k_hi_b))
            dL_b = (lam0 / (vmin_loc ** 2)) * (du_b + du0_m) * (hm * iv.sin(th_b) / (2 * xb))
            int_sq_m += ((tb - ta) * (dL_b ** 2)).b

        H1_dL_m = iv.sqrt(iv.mpf([0, int_sq_m]))
        H1_fpsi_m = (Phi_inf[m] + 2 * Phip_inf[m]) * H1_dL_m

        # Low-mode Bessel adjoints W_tot_m and W_{m,j} (j = 0..8) on [a0_m, pi - a0_m] with dyadic endpoint grading:
        J_cut_m = J_self_max_by_pm[m]
        M_tm = 64 if m == 1 else 52
        dt_m = iv.mpf(1) / (2 * M_tm)
        tmids_m = [(2 * s + 1) * dt_m for s in range(M_tm)]
        a0_m = iv.mpf(2) ** (-34)
        q_cut_m = iv.mpf(1) / 64
        n_unif_m = 360 if m == 1 else 192
        phi_boxes_m = []
        cur_pm = a0_m
        while (2 * cur_pm).b < q_cut_m.a:
            nsub_pm = 1 if cur_pm.b < (mp.mpf(2) ** (-10)) else 4
            for k in range(nsub_pm):
                phi_boxes_m.append((cur_pm * (iv.mpf(1) + iv.mpf(k) / nsub_pm), cur_pm * (iv.mpf(1) + iv.mpf(k + 1) / nsub_pm)))
            cur_pm = 2 * cur_pm
        for k in range(4):
            phi_boxes_m.append((cur_pm + (q_cut_m - cur_pm) * k / 4, cur_pm + (q_cut_m - cur_pm) * (k + 1) / 4))
        span_um = iv.pi - 2 * q_cut_m
        for k in range(n_unif_m):
            phi_boxes_m.append((q_cut_m + span_um * k / n_unif_m, q_cut_m + span_um * (k + 1) / n_unif_m))
        r_pts_m = [a0_m]
        rc_m = a0_m
        while (2 * rc_m).b < q_cut_m.a:
            rc_m = 2 * rc_m
            r_pts_m.append(rc_m)
        r_pts_m.append(q_cut_m)
        for dhi, dlo in zip(reversed(r_pts_m[1:]), reversed(r_pts_m[:-1])):
            sp_dm = dhi - dlo
            nsub_rm = 1 if dhi.b <= (mp.mpf(2) ** (-10)) else 4
            for k in range(nsub_rm):
                phi_boxes_m.append((iv.pi - dhi + sp_dm * k / nsub_rm, iv.pi - dhi + sp_dm * (k + 1) / nsub_rm))
        mids_m = [(pa + pb) * iv.mpf("0.5") for pa, pb in phi_boxes_m]
        dels_m = [(pb - pa) * iv.mpf("0.5") for pa, pb in phi_boxes_m]

        four_sq_hm = 4 * iv.sqrt(hm)
        two_sq_2hm = 2 * iv.sqrt(2 * hm)

        def _pm_inner_dual(phi_arg, t_arg, branch: int, _m=m, _am=am, _hm=hm, _fshm=four_sq_hm, _ts2hm=two_sq_2hm):
            cls = BiDualIV if (isinstance(phi_arg, BiDualIV) or isinstance(t_arg, BiDualIV)) else DualIV
            phi_d = _lift_ad(phi_arg, cls)
            t_d = _lift_ad(t_arg, cls)
            D1, D2 = cls(1), cls(2)
            du0_kd = eval_du0_kern_dual(_m, phi_d)
            half_p = phi_d * iv.mpf("0.5")
            sh_p = half_p.sin()
            ch_p = half_p.cos()
            xi_p = (sh_p * sh_p) * _hm + _am
            t2 = t_d * t_d
            if branch == 1:
                eta = phi_d * (D1 - t2)
                sh_e = (eta * iv.mpf("0.5")).sin()
                x_e = (sh_e * sh_e) * _hm + _am
                sinc_hp = _sinc_half_dual(half_p)
                sinc1 = _sinc_half_dual(half_p * t2)
                if phi_d.v.b <= mp.mpf("2.0"):
                    fac_2m = (D2 - t2) * _sinc_half_dual(half_p * (D2 - t2))
                else:
                    h2_b1 = cls(iv.pi) - phi_d
                    fac_2m = (h2_b1 + half_p * t2).sin() / half_p
                ss = (x_e + xi_p).sqrt()
                sq_den1 = (fac_2m * sinc1).sqrt()
                sd = (t_d * half_p) * (sq_den1 * iv.sqrt(_hm))
                km_jac = (x_e * xi_p * sinc_hp * ch_p * phi_d * _fshm) / (ss * (ss + sd) * sq_den1)
                sub_jac = (x_e * du0_kd) * (phi_d * t_d * 2)
                inv_v2 = eval_invPV2_dual(_m, eta)
                return (km_jac - sub_jac) * inv_v2 * ((eta.sin() * (_hm * iv.mpf("0.5")) * (lam0 * C_hp_loc)) / (x_e * x_e)), eta
            else:
                h2 = cls(iv.pi) - phi_d
                h2_h = h2 * iv.mpf("0.5")
                eta = cls(iv.pi) - h2 * (D1 - t2)
                sh_e = (eta * iv.mpf("0.5")).sin()
                x_e = (sh_e * sh_e) * _hm + _am
                sinc_hh2 = _sinc_half_dual(h2_h)
                ch_h2 = h2_h.cos()
                sinc2 = _sinc_half_dual(h2_h * t2)
                if h2.v.b <= mp.mpf("2.0"):
                    fac_p2 = (D1 - t2 * iv.mpf("0.5")) * _sinc_half_dual(h2 * (D1 - t2 * iv.mpf("0.5")))
                else:
                    fac_p2 = (phi_d + h2_h * t2).sin() / h2
                ss = (x_e + xi_p).sqrt()
                sq_den2 = (fac_p2 * sinc2).sqrt()
                sd = (t_d * h2) * (sq_den2 * iv.sqrt(_hm * iv.mpf("0.5")))
                km_jac2 = (xi_p * xi_p * sinc_hh2 * ch_h2 * h2 * _ts2hm) / (ss * (ss + sd) * sq_den2)
                sub_jac2 = (x_e * du0_kd) * (h2 * t_d * 2)
                inv_v2 = eval_invPV2_dual(_m, eta)
                return (km_jac2 - sub_jac2) * inv_v2 * ((eta.sin() * (_hm * iv.mpf("0.5")) * (lam0 * C_hp_loc)) / (x_e * x_e)), eta

        Wtot_mids, Wtot_boxes = [], []
        Wmj_mids = [[] for _ in range(J_cut_m + 1)]
        Wmj_boxes = [[] for _ in range(J_cut_m + 1)]
        for r, (pa, pb) in enumerate(phi_boxes_m):
            m_iv = mids_m[r]
            p_box = iv.mpf([pa.a, pb.b])
            for is_box, pd in [(False, DualIV(m_iv, iv.mpf(0))), (True, DualIV(p_box, iv.mpf(1)))]:
                wtot_a = DualIV(0)
                wj_a = [DualIV(0) for _ in range(J_cut_m + 1)]
                for tm in tmids_m:
                    td_c = DualIV(tm, iv.mpf(0))
                    b1, e1 = _pm_inner_dual(pd, td_c, 1)
                    bjs1 = eval_B_poly_dual(m, e1, J_cut_m, from_zero=False)
                    b2, e2 = _pm_inner_dual(pd, td_c, 2)
                    bjs2 = eval_B_poly_dual(m, e2, J_cut_m, from_zero=False)
                    wtot_a = wtot_a + (b1 + b2) * (2 * dt_m)
                    for j in range(J_cut_m + 1):
                        wj_a[j] = wj_a[j] + (b1 * bjs1[j] + b2 * bjs2[j]) * (2 * dt_m)
                if not is_box:
                    Wtot_mids.append(wtot_a)
                    for j in range(J_cut_m + 1):
                        Wmj_mids[j].append(wj_a[j])
                else:
                    Wtot_boxes.append(wtot_a)
                    for j in range(J_cut_m + 1):
                        Wmj_boxes[j].append(wj_a[j])

        # Rigorous inner t-quadrature remainder over dyadic+uniform super-boxes of [a0_m, pi - a0_m] (tracked per j):
        sboxes_m = []
        cur_sm = a0_m
        while (2 * cur_sm).b < q_cut_m.a:
            sboxes_m.append((cur_sm, 2 * cur_sm))
            cur_sm = 2 * cur_sm
        sboxes_m.append((cur_sm, q_cut_m))
        for ksb in range(48):
            sboxes_m.append((q_cut_m + span_um * ksb / 48, q_cut_m + span_um * (ksb + 1) / 48))
        for dhi, dlo in zip(reversed(r_pts_m[1:]), reversed(r_pts_m[:-1])):
            sboxes_m.append((iv.pi - dhi, iv.pi - dlo))

        l2_in_tot_m = iv.mpf(0)
        l2_in_wj_m = [iv.mpf(0) for _ in range(J_cut_m + 1)]
        for pa, pb in sboxes_m:
            pd_s = BiDualIV(iv.mpf([pa.a, pb.b]))
            rt_loc = iv.mpf(0)
            rw_loc_j = [iv.mpf(0) for _ in range(J_cut_m + 1)]
            for s in range(M_tm):
                tb_s = iv.mpf([(2 * s * dt_m).a, (2 * (s + 1) * dt_m).b])
                td_v = BiDualIV(tb_s, iv.mpf(1), iv.mpf(1), iv.mpf(0))
                b1, e1 = _pm_inner_dual(pd_s, td_v, 1)
                bjs1 = eval_B_poly_dual(m, e1, J_cut_m, from_zero=False)
                b2, e2 = _pm_inner_dual(pd_s, td_v, 2)
                bjs2 = eval_B_poly_dual(m, e2, J_cut_m, from_zero=False)
                rt_loc += _mid_err_bd(b1, dt_m) + _mid_err_bd(b2, dt_m)
                for j in range(J_cut_m + 1):
                    rw_loc_j[j] += _mid_err_bd(b1 * bjs1[j], dt_m) + _mid_err_bd(b2 * bjs2[j], dt_m)
            w_sb = pb - pa
            l2_in_tot_m += (w_sb * (rt_loc ** 2)).b
            for j in range(J_cut_m + 1):
                l2_in_wj_m[j] += (w_sb * (rw_loc_j[j] ** 2)).b

        bessel_in_tot_m = iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_tot_m.b]))
        bessel_in_wj_m = [iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_wj_m[j].b])) for j in range(J_cut_m + 1)]

        # Exact elementary integral bound M_{K,m} = sup_phi int_0^pi |K_{self,m}(eta, phi)| deta:
        M_Km = (lam0 * C_hp_loc * hm * iv.mpf("0.5")) * ((2 * iv.sqrt(2 * hm) * bm) / (am ** 2) + iv.log(bm / am) / iv.sqrt(am))
        col_sup_m = M_Km / (V_mins[m].a ** 2)
        invV2_sup_m = iv.mpf(1) / (V_mins[m].a ** 2) + eps_invV2_panels[m]
        unif_tot_m = M_Km * eps_invV2_panels[m]
        unif_wj_m = M_Km * (iv.pi * Phi_inf[m] * eps_invV2_panels[m] + iv.sqrt(iv.pi) * E_L2_panels[m] * invV2_sup_m)

        dL_self_shift = (iv.pi * iv.mpf("0.5")) * _bessel_from_var_boxes(
            Wtot_mids, Wtot_boxes, phi_boxes_m, mids_m, dels_m, Nm, a0_m, col_sup_m, a0_m, col_sup_m, bessel_in_tot_m, unif_tot_m
        )
        term_m_low = iv.mpf(0)
        for j in range(J_cut_m + 1):
            fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
            bt_j = _bessel_from_var_boxes(
                Wmj_mids[j], Wmj_boxes[j], phi_boxes_m, mids_m, dels_m, Nm,
                a0_m, col_sup_m * iv.pi * Phi_inf[m], a0_m, col_sup_m * iv.pi * Phi_inf[m], bessel_in_wj_m[j], unif_wj_m
            )
            term_m_low += cn_by_panel[m][j] * (fac * bt_j)

        w_cs_m = iv.sqrt(sum(((cn_by_panel[m][j] / j) ** 2 for j in range(J_cut_m + 1, Nm + 1)), iv.mpf(0)))
        term_m_high = w_cs_m * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_m
        term_m_tail = iv.sqrt(iv.mpf(2) / (iv.pi * Nm)) * H1_fpsi_m

        term_m_rank1 = dL_self_shift * norm_A_after[m]
        term_m_other = iv.mpf(0)
        for qm in range(5):
            if qm == m:
                continue
            term_m_other += bound_off_panel_bessel_rigorous(m, qm, du0_m)

        Z1_m = term_m_rank1 + term_m_low + term_m_high + term_m_tail + term_m_other + term_m_dp
        Z1_panels.append(Z1_m)
        breakdown.append({
            "panel": m, "N": Nm,
            "total": Z1_m, "rank1": term_m_rank1, "low": term_m_low,
            "high": term_m_high, "tail": term_m_tail, "other": term_m_other, "dp": term_m_dp,
            "H1_dL": H1_dL_m, "du0_bound": du0_m, "dL_self_shift": dL_self_shift,
        })
        print(
            f"  [Step 3] Panel {m} done ({time.time() - t0:.1f}s): total <= {float(mp.mpf(Z1_m.b)):.5f} "
            f"(rank1={float(mp.mpf(term_m_rank1.b)):.5f}, low={float(mp.mpf(term_m_low.b)):.5f}, "
            f"high={float(mp.mpf(term_m_high.b)):.5f}, tail={float(mp.mpf(term_m_tail.b)):.5f}, "
            f"other={float(mp.mpf(term_m_other.b)):.5f})",
            flush=True,
        )

    # ---------------- PANEL 4 (m = 4, N4 = 32, k >= 33) ----------------
    N4 = N_list[4]
    k4 = N4 + 1
    du0_4 = C_hp_loc * (iv.pi * iv.mpf("0.5")) * _bessel_tail_mvt_dual(
        lambda pd: eval_du0_kern_dual(4, pd), N4, n_boxes=160,
        collar_left=iv.mpf(2) ** (-16), collar_sup_left=((R_mb / (4 * beta)) * ((iv.mpf(16) / 17) ** iv.mpf("-0.75"))),
    )
    dp_4 = (lam0 / (cl_hat ** 2)) * du0_4
    term_4_dp = cn_p * dp_4

    # Self-panel phi-IBP H^1(theta) on Panel 4 via [0, th_c4] scaling collar + 16 subintervals/octave + 96 uniform boxes:
    th_c4 = iv.mpf(1) / 32
    from rigorous_part1_velocity import _bound_W4_tiny_collar_iv
    y_c4_hi = iv.sin(th_c4 * iv.mpf("0.5")) ** 2
    w4_unit_c4 = _bound_W4_tiny_collar_iv(y_c4_hi, iv.mpf([0, ((y_c4_hi ** ib) / R).b]), ib, beta, C_hp_loc, iv.mpf(0), iv.mpf(1))
    V4_min = iv.mpf(V_mins[4].a)
    du0_4_fac_c4 = iv.mpf(1) / R + lam0 * w4_zbar_sup * (V4_max_zb + cl_hat) / (V4_min ** 2)
    dQ4_collar = ((lam0 / (V4_min ** 2)) * w4_unit_c4 + (lam0 / (cl_hat ** 2)) * du0_4 * du0_4_fac_c4) / (2 * beta * (iv.mpf(1) - iv.mpf(1) / R)) * (iv.sin(th_c4) * iv.mpf("0.5"))
    int_sq4 = (th_c4 * (dQ4_collar ** 2)).b

    delta4 = iv.mpf(1) / k4
    pref4_far = (R ** (iv.mpf(1) - p_bar * iv.mpf("0.5"))) / (2 * beta)
    yp_exp = -iv.mpf("0.75") * ib
    p4_th_boxes = []
    for jd in range(5, 2, -1):
        base_th4 = iv.mpf(2) ** (-jd)
        for js in range(16):
            p4_th_boxes.append((base_th4 * (iv.mpf(1) + iv.mpf(js) / 16), base_th4 * (iv.mpf(1) + iv.mpf(js + 1) / 16)))
    for k in range(96):
        p4_th_boxes.append((iv.mpf("0.25") + (iv.pi - iv.mpf("0.25")) * k / 96, iv.mpf("0.25") + (iv.pi - iv.mpf("0.25")) * (k + 1) / 96))

    for ta, tb in p4_th_boxes:
        th_b = iv.mpf([ta.a, tb.b])
        i0 = max(0, int(mp.floor(mp.mpf(((ta / iv.pi) * 64).a))))
        i1 = min(63, int(mp.floor(mp.mpf(((tb / iv.pi) * 64).b))))
        vmin_loc = iv.mpf(min(V_boxes_64[4][ii].a for ii in range(i0, i1 + 1)))
        ub_loc = iv.mpf([min(u4_boxes_64[ii].a for ii in range(i0, i1 + 1)), max(u4_boxes_64[ii].b for ii in range(i0, i1 + 1))])

        yb = iv.sin(th_b * iv.mpf("0.5")) ** 2
        y_ib = yb ** ib
        xb = iv.sqrt(R / y_ib - iv.mpf(1))

        I_near_4 = iv.mpf(0)
        n_u = 16
        if ta.a <= (delta4 + iv.mpf("0.02")).b:
            w4_box_u = _bound_W4_tiny_collar_iv(iv.mpf(yb.b), iv.mpf([0, (y_ib / R).b]), ib, beta, C_hp_loc, iv.mpf(0), iv.mpf(1))
            du_b4 = yb * w4_box_u
        else:
            hL_b = delta4
            for ju in range(n_u):
                ub = iv.mpf([ju / n_u, (ju + 1) / n_u])
                u2 = ub ** 2
                phi_b = th_b - hL_b * u2
                eta_b = iv.sin(phi_b * iv.mpf("0.5")) ** 2
                emib = eta_b ** (-ib)
                xi_b = iv.sqrt(R * emib - iv.mpf(1))
                arg_h = hL_b * u2 * iv.mpf("0.5")
                sinc_h = _sinc_half_dual(DualIV(arg_h, iv.mpf(0))).v
                sp_rat = _sin_phi_over_2sqrt_sin_mid(th_b, phi_b, arg_h, True)
                r_ey = iv.mpf([max(mp.mpf(0), (eta_b / yb).a), min(mp.mpf(1), (eta_b / yb).b)])
                sec_lb = ib * (r_ey ** (ib - iv.mpf(1)))
                sq_core = iv.sqrt(((xi_b + xb) * yb * 2) / (R * emib * sinc_h * sec_lb))
                ss = iv.sqrt(xb + xi_b)
                sd = iv.sqrt(iv.mpf([0, max((xi_b - xb).b, mp.mpf(0))]))
                integ = pref4_far * (eta_b ** yp_exp) * ((2 * xb * sq_core) / (ss * (ss + sd))) * sp_rat * (2 * hL_b * ub)
                I_near_4 += (integ / n_u).b

            if ta.a < (iv.pi - iv.mpf("1e-12")).a:
                hR_b = iv.mpf([max(mp.mpf(0), min(delta4.a, (iv.pi - tb).a)), min(delta4.b, (iv.pi - ta).b)])
                if hR_b.b > 0:
                    for ju in range(n_u):
                        ub = iv.mpf([ju / n_u, (ju + 1) / n_u])
                        u2 = ub ** 2
                        phi_b = iv.mpf([min((th_b + hR_b * u2).a, iv.pi.a), min((th_b + hR_b * u2).b, iv.pi.b)])
                        eta_b = iv.sin(phi_b * iv.mpf("0.5")) ** 2
                        emib = eta_b ** (-ib)
                        xi_b = iv.sqrt(R * emib - iv.mpf(1))
                        arg_h = hR_b * u2 * iv.mpf("0.5")
                        sinc_h = _sinc_half_dual(DualIV(arg_h, iv.mpf(0))).v
                        sp_rat = _sin_phi_over_2sqrt_sin_mid(th_b, phi_b, arg_h, False)
                        r_ye = iv.mpf([max(mp.mpf(0), (yb / eta_b).a), min(mp.mpf(1), (yb / eta_b).b)])
                        sec_lb = ib * (r_ye ** ib)
                        sq_core = iv.sqrt(((xb + xi_b) * y_ib * eta_b * 2) / (R * sinc_h * sec_lb))
                        ss = iv.sqrt(xb + xi_b)
                        sd = iv.sqrt(iv.mpf([0, max((xb - xi_b).b, mp.mpf(0))]))
                        integ = pref4_far * (eta_b ** yp_exp) * ((2 * xi_b * sq_core) / (ss * (ss + sd))) * sp_rat * (2 * hR_b * ub)
                        I_near_4 += (integ / n_u).b

            def _K4_sep(th_sub: iv.mpf, p_sub: iv.mpf, left_side: bool) -> iv.mpf:
                ys_s = iv.sin(th_sub * iv.mpf("0.5")) ** 2
                es_s = iv.sin(p_sub * iv.mpf("0.5")) ** 2
                xs_s = iv.sqrt(R * (ys_s ** (-ib)) - iv.mpf(1))
                xis_s = iv.sqrt(R * (es_s ** (-ib)) - iv.mpf(1))
                dy_min = iv.sin(delta4 * iv.mpf("0.5")) * iv.sin(th_sub - delta4 * iv.mpf("0.5") if left_side else th_sub + delta4 * iv.mpf("0.5"))
                if left_side:
                    r_ey_s = iv.mpf([max(mp.mpf(0), (es_s / ys_s).a), min(mp.mpf(1), (es_s / ys_s).b)])
                    dxi_min = (R * (es_s ** (-ib)) * ib * (r_ey_s ** ib) * (dy_min / ys_s)) / (xis_s + xs_s)
                    mn_v = xs_s
                else:
                    r_ye_s = iv.mpf([max(mp.mpf(0), (ys_s / es_s).a), min(mp.mpf(1), (ys_s / es_s).b)])
                    dxi_min = (R * (ys_s ** (-ib)) * ib * (r_ye_s ** ib) * (dy_min / es_s)) / (xs_s + xis_s)
                    mn_v = xis_s
                if not (dxi_min.a > 0):
                    raise AssertionError(f"_K4_sep non-positive dxi_min={dxi_min}")
                sd = iv.sqrt(dxi_min)
                ss = iv.sqrt(xs_s + xis_s)
                return pref4_far * (es_s ** yp_exp) * ((2 * mn_v) / (sd * ss * (sd + ss))) * (iv.sin(p_sub) * iv.mpf("0.5"))

            k4_lo = _K4_sep(th_b, th_b - delta4, True).b
            if (ta + delta4).a >= iv.pi.b:
                k4_hi = mp.mpf(0)
            elif (tb + delta4).b < iv.pi.a:
                k4_hi = _K4_sep(th_b, th_b + delta4, False).b
            else:
                th_s = iv.mpf([ta.a, (iv.pi - delta4).b])
                p_s = iv.mpf([(ta + delta4).a, iv.pi.b])
                k4_hi = _K4_sep(th_s, p_s, False).b

            du_b4 = (C_hp_loc / xb) * (iv.mpf(I_near_4) + (iv.mpf(2) / k4) * iv.mpf(k4_lo + k4_hi))

        ysb_R = y_ib / R
        denom = 2 * beta * yb * (iv.mpf(1) - ysb_R)
        dQ_b = (iv.mpf(1) / denom) * (
            (lam0 / (vmin_loc ** 2)) * du_b4
            + (lam0 / (cl_hat ** 2)) * du0_4 * (ysb_R + lam0 * abs(ub_loc) * (vmin_loc + cl_hat) / (vmin_loc ** 2))
        ) * (iv.sin(th_b) * iv.mpf("0.5"))
        int_sq4 += ((tb - ta) * (dQ_b ** 2)).b

    H1_dL_4 = iv.sqrt(iv.mpf([0, int_sq4]))
    H1_fpsi_4 = (Phi_inf[4] + 2 * Phip_inf[4]) * H1_dL_4

    # Low-mode Bessel adjoints W_{4, j} (j = 0..8) on Panel 4:
    J_cut_4 = 8
    a0_l4 = iv.mpf(2) ** (-14)
    a0_r4 = iv.mpf(2) ** (-24)
    # Exact seam-matched endpoint-graded t-partition of [0, 1] (80 subintervals: 1/256 on [0,1/16], 1/128 on [1/16,1/8], 1/48 on [1/8,15/16], 1/256 on [15/16,1]):
    t_pts_4 = (
        [iv.mpf(k) / 256 for k in range(0, 17)]
        + [iv.mpf(k) / 128 for k in range(9, 17)]
        + [iv.mpf(k) / 48 for k in range(6, 46)]
        + [iv.mpf(k) / 256 for k in range(241, 257)]
    )
    t_segs_4 = [(ta, tb, (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")) for ta, tb in zip(t_pts_4[:-1], t_pts_4[1:])]

    # Dyadic-left + uniform-interior + dyadic-right outer phi-boxes covering [a0_l4, pi - a0_r4]:
    phi_boxes_4 = []
    cur_p4 = a0_l4
    while (2 * cur_p4).b < mp.mpf("0.25"):
        nsub_l4 = 2 if cur_p4.b < (iv.mpf(2) ** (-8)).a else 4
        for k in range(nsub_l4):
            phi_boxes_4.append((cur_p4 * (iv.mpf(1) + iv.mpf(k) / nsub_l4), cur_p4 * (iv.mpf(1) + iv.mpf(k + 1) / nsub_l4)))
        cur_p4 = 2 * cur_p4
    for k in range(4):
        phi_boxes_4.append((cur_p4 + (iv.mpf("0.25") - cur_p4) * k / 4, cur_p4 + (iv.mpf("0.25") - cur_p4) * (k + 1) / 4))
    n_unif_4 = 144
    span_u4 = (iv.pi - iv.mpf("0.25")) - iv.mpf("0.25")
    for k in range(n_unif_4):
        phi_boxes_4.append((iv.mpf("0.25") + span_u4 * k / n_unif_4, iv.mpf("0.25") + span_u4 * (k + 1) / n_unif_4))
    rpts_p4 = [a0_r4]
    rc_p4 = a0_r4
    while (2 * rc_p4).b < mp.mpf("0.25"):
        rc_p4 = 2 * rc_p4
        rpts_p4.append(rc_p4)
    rpts_p4.append(iv.mpf("0.25"))
    for dhi, dlo in zip(reversed(rpts_p4[1:]), reversed(rpts_p4[:-1])):
        sp_d4 = dhi - dlo
        nsub_r4 = 2 if dhi.b <= (iv.mpf(2) ** (-8)).b else 4
        for k in range(nsub_r4):
            phi_boxes_4.append((iv.pi - dhi + sp_d4 * k / nsub_r4, iv.pi - dhi + sp_d4 * (k + 1) / nsub_r4))
    n_b4 = len(phi_boxes_4)

    def _p4_inner_dual(phi_d: DualIV, t_d: DualIV, branch: int):
        D1, D2 = DualIV(1), DualIV(2)
        half_p = phi_d * iv.mpf("0.5")
        sh_p = half_p.sin()
        ch_p = half_p.cos()
        eta_p = sh_p * sh_p
        t2 = t_d * t_d

        if branch == 1:
            # Split [0, phi] at eta_cut(phi) = phi * (1 - (1 - 2^-12)^2) (explicitly adding [0, eta_cut] in extra_w4):
            sinc_hp = _sinc_half_dual(half_p)
            t_eff = t_d * (iv.mpf(1) - iv.mpf(2) ** (-12))
            t2_e = t_eff * t_eff
            om_t2 = D1 - t2_e
            eta = phi_d * om_t2
            half_e = eta * iv.mpf("0.5")
            sh_e = half_e.sin()
            ch_e = half_e.cos()
            y_e = sh_e * sh_e
            om_y = D1 - _pow_gt1_dual(y_e, ib) / R
            arg1 = half_p * t2_e
            sinc1 = _sinc_half_dual(arg1)
            sinc_a1h = _sinc_half_dual(arg1 * iv.mpf("0.5"))
            cos_mid1 = (half_p * (D1 - t2_e * iv.mpf("0.5"))).cos()
            om_q1 = (t2_e * sinc_a1h * cos_mid1) / sinc_hp
            q1 = (om_t2 * _sinc_half_dual(half_e)) / sinc_hp
            u_rel = om_q1 * (D1 + q1)
            sec_1 = _pow_secant_dual(u_rel, ib)
            r_y_eta = _pow_gt1_dual(q1, ib)
            x_sc = om_y.sqrt()
            xi_sc = r_y_eta * (D1 - _pow_gt1_dual(eta_p, ib) / R).sqrt()
            ss_sc = (x_sc + xi_sc).sqrt()
            ang_2m = half_p * (D2 - t2_e)
            sinc_2m = _sinc_half_dual(ang_2m)
            two_etap_over_sin2m = (phi_d * sinc_hp * sinc_hp) / ((D2 - t2_e) * sinc_2m)
            sq_rem = ((two_etap_over_sin2m * (x_sc + xi_sc)) / (sinc1 * sec_1)).sqrt()
            sd_sc = (phi_d.sqrt() * t_eff) / sq_rem
            k_scaled = ((xi_sc * 2 * sq_rem) / (x_sc * ss_sc * (ss_sc + sd_sc))) * (R_mb / (2 * beta))
            comb_pow = _pow_gt1_dual(q1, iv.mpf("1.5") * ib - iv.mpf(1)) * ch_e * ch_p
            inv_v2 = eval_invPV2_dual(4, eta)
            jac_t = phi_d.sqrt() * (2 * (iv.mpf(1) - iv.mpf(2) ** (-12)))
            base = (k_scaled * comb_pow * inv_v2) * (om_y.inv() * ((lam0 * C_hp_loc) / (2 * beta))) * jac_t
            return base, eta

        # branch == 2: eta in [phi, pi], y_e >= eta_p => x_e <= xi_p (with exact eta_p^(-1/beta) & sh_e cancellation)
        xi_hat = (DualIV(R) - _pow_gt1_dual(eta_p, ib)).sqrt()
        h2 = DualIV(iv.pi) - phi_d
        eta = DualIV(iv.pi) - h2 * (D1 - t2)
        sh_e = (eta * iv.mpf("0.5")).sin()
        ch_e = (eta * iv.mpf("0.5")).cos()
        y_e = sh_e * sh_e
        yib_e = _pow_gt1_dual(y_e, ib)
        om_y = D1 - yib_e / R
        arg2 = h2 * t2 * iv.mpf("0.5")
        sinc2 = _sinc_half_dual(arg2)
        sinc_a2h = _sinc_half_dual(arg2 * iv.mpf("0.5"))
        sin_comp = (h2 * (D1 - t2 * iv.mpf("0.5")) * iv.mpf("0.5")).sin()
        dq = (arg2 * sinc_a2h * sin_comp) / sh_p
        inv_q2 = D1 + dq
        q2 = inv_q2.inv()
        u_rel2 = (dq * (DualIV(2) + dq)) / (inv_q2 * inv_q2)
        x_hat = _pow_gt1_dual(q2, ib) * (DualIV(R) - yib_e).sqrt()
        sec_2 = _pow_secant_dual(u_rel2, ib)
        inv_v2 = eval_invPV2_dual(4, eta)
        if phi_d.v.b <= mp.mpf("1.2"):
            sp = phi_d.sin()
            cp = phi_d.cos()
            ratio_p2 = arg2.cos() + (cp / sp) * arg2.sin()
            sq_core_no_sp2 = ((DualIV(2) * (xi_hat + x_hat)) / (sinc2 * sec_2 * R)).sqrt()
            sd_hat = (h2.sqrt() * t_d * q2 * ((ch_p * 2 * ratio_p2) / sh_p).sqrt()) / sq_core_no_sp2
            ss_hat = (xi_hat + x_hat).sqrt()
            num_hat = sq_core_no_sp2 * ch_e * (sp / ratio_p2).sqrt()
            base2 = ((num_hat * inv_v2) / (ss_hat * (ss_hat + sd_hat))) * pref4_far * (om_y.inv() * ((lam0 * C_hp_loc) / (2 * beta))) * (h2.sqrt() * 2)
            return base2, eta

        h2_h = h2 * iv.mpf("0.5")
        sinc_hh2 = _sinc_half_dual(h2_h)
        ch_h2 = h2_h.cos()
        sinc_p2 = _sinc_half_dual(h2 * (D1 - t2 * iv.mpf("0.5")))
        sq_nosp2 = ((DualIV(2) * (xi_hat + x_hat)) / ((D1 - t2 * iv.mpf("0.5")) * sinc_p2 * sinc2 * sec_2 * R)).sqrt()
        ss_hat = (xi_hat + x_hat).sqrt()
        sd_hat = ((h2 * t_d * q2) / sh_p) / sq_nosp2
        base2 = (((DualIV(2) * sq_nosp2 * ch_e * sinc_hh2 * ch_h2) / (ss_hat * (ss_hat + sd_hat))) * pref4_far * inv_v2) * (om_y.inv() * ((lam0 * C_hp_loc) / (2 * beta))) * h2
        return base2, eta

    W4j_mids = [[] for _ in range(J_cut_4 + 1)]
    W4j_boxes = [[] for _ in range(J_cut_4 + 1)]
    mids_4 = [(pa + pb) * iv.mpf("0.5") for pa, pb in phi_boxes_4]
    dels_4 = [(pb - pa) * iv.mpf("0.5") for pa, pb in phi_boxes_4]
    for r, (pa, pb) in enumerate(phi_boxes_4):
        m_iv = mids_4[r]
        p_box = iv.mpf([pa.a, pb.b])
        for is_box, pd in [(False, DualIV(m_iv, iv.mpf(0))), (True, DualIV(p_box, iv.mpf(1)))]:
            wj_a = [DualIV(0) for _ in range(J_cut_4 + 1)]
            for _ta, _tb, tm, hs in t_segs_4:
                td_c = DualIV(tm, iv.mpf(0))
                wt_t = 2 * hs
                b1, e1 = _p4_inner_dual(pd, td_c, 1)
                bjs1 = eval_B_poly_dual(4, e1, J_cut_4, from_zero=True)
                b2, e2 = _p4_inner_dual(pd, td_c, 2)
                bjs2 = eval_B_poly_dual(4, e2, J_cut_4, from_zero=True)
                for j in range(J_cut_4 + 1):
                    wj_a[j] = wj_a[j] + (b1 * bjs1[j] + b2 * bjs2[j]) * wt_t
            if not is_box:
                for j in range(J_cut_4 + 1):
                    W4j_mids[j].append(wj_a[j])
            else:
                for j in range(J_cut_4 + 1):
                    W4j_boxes[j].append(wj_a[j])

    # Piecewise L^2-weighted inner t-MVT remainder over covering super-boxes of [a0_l4, pi - a0_r4]:
    sboxes_4 = []
    cur_s4 = a0_l4
    while (2 * cur_s4).b < mp.mpf("0.25"):
        for k in range(4):
            sboxes_4.append((cur_s4 * (iv.mpf(1) + iv.mpf(k) / 4), cur_s4 * (iv.mpf(1) + iv.mpf(k + 1) / 4)))
        cur_s4 = 2 * cur_s4
    for k in range(4):
        sboxes_4.append((cur_s4 + (iv.mpf("0.25") - cur_s4) * k / 4, cur_s4 + (iv.mpf("0.25") - cur_s4) * (k + 1) / 4))
    for k in range(48):
        sboxes_4.append((iv.mpf("0.25") + (iv.pi - iv.mpf("0.5")) * k / 48, iv.mpf("0.25") + (iv.pi - iv.mpf("0.5")) * (k + 1) / 48))
    rc_4 = a0_r4
    rpts_4 = [a0_r4]
    while (2 * rc_4).b < mp.mpf("0.25"):
        rc_4 = 2 * rc_4
        rpts_4.append(rc_4)
    rpts_4.append(iv.mpf("0.25"))
    for dhi, dlo in zip(reversed(rpts_4[1:]), reversed(rpts_4[:-1])):
        sboxes_4.append((iv.pi - dhi, iv.pi - dlo))

    l2_in_w4_sq_j = [iv.mpf(0) for _ in range(J_cut_4 + 1)]
    for pa, pb in sboxes_4:
        pd_s = DualIV(iv.mpf([pa.a, pb.b]), iv.mpf(0))
        rw_loc_j = [iv.mpf(0) for _ in range(J_cut_4 + 1)]
        for ta_s, tb_s, _tm, hs in t_segs_4:
            td_v = DualIV(iv.mpf([ta_s.a, tb_s.b]), iv.mpf(1))
            b1, e1 = _p4_inner_dual(pd_s, td_v, 1)
            bjs1 = eval_B_poly_dual(4, e1, J_cut_4, from_zero=True)
            b2, e2 = _p4_inner_dual(pd_s, td_v, 2)
            bjs2 = eval_B_poly_dual(4, e2, J_cut_4, from_zero=True)
            hs2_h4 = iv.mpf("0.5") * (hs ** 2)
            for j in range(J_cut_4 + 1):
                dj1 = (b1 * bjs1[j]).d
                dj2 = (b2 * bjs2[j]).d
                rw_loc_j[j] += (((dj1.b - dj1.a) + (dj2.b - dj2.a)) * hs2_h4).b
        w_sb4 = pb - pa
        for j in range(J_cut_4 + 1):
            l2_in_w4_sq_j[j] += (w_sb4 * (rw_loc_j[j] ** 2)).b
    bessel_in_w4_j = [iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, l2_in_w4_sq_j[j].b])) for j in range(J_cut_4 + 1)]

    # Exact closed-form kernel integral bound M_{K,4} via dy/(2*beta*y*(1-y^ib/R)*x) = dx/x^2 on (4, inf):
    diff_half_4 = _diff_even_scalar_hi(iv.mpf("0.5"))
    pref_MK4 = (lam0 * C_hp_loc * (R ** (iv.mpf(1) - p_bar * iv.mpf("0.5")))) / (16 * beta)
    M_K4_sup = pref_MK4 * (diff_half_4 / (iv.e * beta) + (8 * iv.sqrt(iv.mpf(2))) / 3 + iv.pi * iv.mpf("0.5"))
    u_min_cut = (iv.mpf(2) ** (10 * ib)) * iv.sqrt(iv.mpf(16) / 17)
    rad_cut_w4 = (pref_MK4 * iv.pi * Phi_inf[4] / (V4_min ** 2)) * (iv.mpf(2) / (3 * ((u_min_cut - iv.mpf(1)) ** iv.mpf("1.5"))))
    invV2_sup_4 = iv.mpf(1) / (V4_min ** 2) + eps_invV2_panels[4]
    extra_unif_w4 = rad_cut_w4 + M_K4_sup * (iv.pi * Phi_inf[4] * eps_invV2_panels[4] + iv.sqrt(iv.pi) * E_L2_panels[4] * invV2_sup_4)

    eta_l4_hi = iv.sin(a0_l4 * iv.mpf("0.5")) ** 2
    M_K4_left = pref_MK4 * iv.sqrt(eta_l4_hi) * (diff_half_4 * abs(iv.log(eta_l4_hi)) / (2 * beta) + (8 * iv.sqrt(iv.mpf(2))) / 3 + iv.pi * iv.mpf("0.5"))
    w4_left_sup = (M_K4_left * iv.pi * Phi_inf[4]) / (V4_min ** 2)
    w4_right_sup = (M_K4_sup * iv.pi * Phi_inf[4]) / (V4_min ** 2)

    term_4_low = iv.mpf(0)
    du0_4_int = (iv.mpf(1) / (2 * beta * (iv.mpf(1) - iv.mpf(1) / R))) * (lam0 / (cl_hat ** 2)) * du0_4 * (beta / R + lam0 * w4_zbar_sup * (V4_max_zb + cl_hat) / (V4_min ** 2))
    wts_m4 = [mp.mpf((2 * d).mid) for d in dels_4]
    mids_m4 = [mp.mpf(m.mid) for m in mids_4]
    for j in range(J_cut_4 + 1):
        p_coeffs = []
        for k in range(N4 + 1):
            fac = (mp.mpf(1) / mp.pi) if k == 0 else (mp.mpf(2) / mp.pi)
            s = sum((wts_m4[r] * mp.mpf(W4j_mids[j][r].v.mid) * mp.cos(k * mids_m4[r]) for r in range(n_b4)), mp.mpf(0))
            pk = fac * s
            p_coeffs.append(iv.mpf([pk, pk]))
        p_l1_4 = sum((abs(pk) for pk in p_coeffs), iv.mpf(0))
        int_sq_j4 = (a0_l4 * ((w4_left_sup + p_l1_4) ** 2) + a0_r4 * ((w4_right_sup + p_l1_4) ** 2)).b
        for r, (pa, pb) in enumerate(phi_boxes_4):
            m_iv = mids_4[r]
            del_r = dels_4[r]
            d2_4 = del_r ** 2
            d3_4 = (iv.mpf(2) / 3) * (del_r ** 3)
            p_box = iv.mpf([pa.a, pb.b])
            pm_v = p_coeffs[0]
            pp_box = iv.mpf(0)
            for k in range(1, N4 + 1):
                pk = p_coeffs[k]
                pm_v += pk * iv.cos(k * m_iv)
                pp_box -= (k * pk) * iv.sin(k * p_box)
            a_r = W4j_mids[j][r].v - pm_v
            D_r = W4j_boxes[j][r].d - pp_box
            b_mid_iv, eps_r = _iv_mid_rad(D_r)
            abs_a = iv.mpf(abs(a_r).b)
            abs_b = abs(b_mid_iv)
            int_sq_j4 += (2 * del_r * (abs_a ** 2) + d3_4 * (abs_b ** 2) + 2 * eps_r * (abs_a * d2_4 + abs_b * d3_4) + d3_4 * (eps_r ** 2)).b
        bt_4j = iv.sqrt((iv.mpf(2) / iv.pi) * iv.mpf([0, int_sq_j4])) + bessel_in_w4_j[j] + iv.sqrt(iv.mpf(2)) * extra_unif_w4
        fac = iv.mpf("0.5") if j == 0 else iv.mpf(1)
        # Note |(c_j / pi) int_0^pi B_{4,j}^-(th) w^{(du0)}(th) dth| <= c_j * Phi_inf[4] * du0_4_int = (2 * fac) * Phi_inf[4] * du0_4_int
        term_4_low += cn_by_panel[4][j] * (fac * bt_4j + (2 * fac) * Phi_inf[4] * du0_4_int)

    w_cs_4 = iv.sqrt(sum(((cn_by_panel[4][j] / j) ** 2 for j in range(J_cut_4 + 1, N4 + 1)), iv.mpf(0)))
    term_4_high = w_cs_4 * iv.sqrt(iv.mpf(2) / iv.pi) * H1_fpsi_4
    term_4_tail = iv.sqrt(iv.mpf(2) / (iv.pi * N4)) * H1_fpsi_4

    term_4_other = iv.mpf(0)
    for qm in range(4):
        term_4_other += bound_off_panel_bessel_rigorous(4, qm, du0_4)

    Z1_4 = term_4_low + term_4_high + term_4_tail + term_4_other + term_4_dp
    Z1_panels.append(Z1_4)
    breakdown.append({
        "panel": 4, "N": N4,
        "total": Z1_4, "low": term_4_low, "high": term_4_high, "tail": term_4_tail,
        "other": term_4_other, "dp": term_4_dp, "H1_dL": H1_dL_4, "du0_bound": du0_4,
    })
    print(
        f"  [Step 3] Panel 4 done ({time.time() - t0:.1f}s): total <= {float(mp.mpf(Z1_4.b)):.5f} "
        f"(low={float(mp.mpf(term_4_low.b)):.5f}, high={float(mp.mpf(term_4_high.b)):.5f}, "
        f"tail={float(mp.mpf(term_4_tail.b)):.5f}, other={float(mp.mpf(term_4_other.b)):.5f})",
        flush=True,
    )

    # Convert outputs outward to dps_out:
    iv.dps = dps_out
    mp.dps = dps_out + 15
    z1_hi = max(v.b for v in Z1_panels)
    Z1_total = iv.mpf([z1_hi, z1_hi])
    breakdown_out = []
    for item in breakdown:
        row_o = {}
        for k, v in item.items():
            row_o[k] = iv.mpf([v.a, v.b]) if isinstance(v, iv.mpf) else v
        breakdown_out.append(row_o)

    aux_out = {
        "norm_A_afp": iv.mpf([norm_A_afp.a, norm_A_afp.b]),
        "norm_A_after": [iv.mpf([v.a, v.b]) for v in norm_A_after],
        "max_cn_panel": [iv.mpf([v.a, v.b]) for v in max_cn_panel],
        "cn_p": iv.mpf([cn_p.a, cn_p.b]),
        "f_l1_panel": [iv.mpf([v.a, v.b]) for v in Phi_l1],
        "elapsed_step3": time.time() - t0,
    }
    mp.dps, iv.dps = old_mp, old_iv
    return Z1_total, breakdown_out, aux_out


# ---------------------------------------------------------------------------
# 5. Step 4: Operator-Derived BiDualIV C_2 & Z_2 on closedBall(z_bar, r_max) (E6)
# ---------------------------------------------------------------------------

def _acc_bd(ker: BiDualIV, weight: iv.mpf, acc_v: iv.mpf, acc_d1: iv.mpf, acc_d2: iv.mpf):
    return (
        acc_v + weight * abs(ker.v).b,
        acc_d1 + weight * abs(ker.d1).b,
        acc_d2 + weight * abs(ker.d12).b,
    )


def _pos_div_bd(ib_bd: BiDualIV, w_pos: iv.mpf, u_box: iv.mpf, u_hi_only: iv.mpf | None = None) -> BiDualIV:
    w_over_u = iv.mpf([1, (-iv.log(iv.mpf(1) - u_hi_only) / u_hi_only).b]) if u_hi_only is not None else (w_pos / u_box)
    exp_int = BiDualIV(0)
    for jt in range(4):
        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
        exp_int = exp_int + (ib_bd * (ib_bd * (w_pos * t_iv)).exp()) * iv.mpf("0.25")
    return exp_int * w_over_u


def _neg_div_bd(ib_bd: BiDualIV, w_pos: iv.mpf, u_box: iv.mpf, u_hi_only: iv.mpf | None = None) -> BiDualIV:
    w_over_u = iv.mpf([1, (-iv.log(iv.mpf(1) - u_hi_only) / u_hi_only).b]) if u_hi_only is not None else (w_pos / u_box)
    exp_int = BiDualIV(0)
    for jt in range(4):
        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
        exp_int = exp_int + (ib_bd * (ib_bd * (-w_pos * t_iv)).exp()) * iv.mpf("0.25")
    return exp_int * w_over_u


def _mono_pow_zero_collar_bd(d0: iv.mpf, gamma_bd: BiDualIV, scale_inv: iv.mpf = iv.mpf(1)) -> BiDualIV:
    """
    Exact analytic BiDualIV enclosure of t^gamma(p) / scale_inv across ALL t in (0, d0],
    where 0 < d0 <= 2^-25 and gamma(p) >= gamma_min >= 4 > 0 (so d0 <= exp(-2/gamma_min)):
      - |t^gamma| <= d0^{gamma_min}
      - |d/dp(t^gamma)| <= |gamma'| * |ln d0| * d0^{gamma_min}
      - |d^2/dp^2(t^gamma)| <= (|gamma''|*|ln d0| + |gamma'|^2*(ln d0)^2) * d0^{gamma_min}.
    Zero heuristic cushions!
    """
    g_min = iv.mpf(gamma_bd.v.a)
    if not (g_min.a > 2 and d0.b < mp.mpf("1e-6")):
        raise AssertionError(f"Monotone collar hypothesis violated: g_min={g_min}, d0={d0}")
    d0_pow = (d0 ** g_min) / scale_inv
    ln_d0 = abs(iv.log(d0))
    gp1 = abs(gamma_bd.d1)
    gp2 = abs(gamma_bd.d12)
    v_hi = d0_pow.b
    d1_hi = (gp1 * ln_d0 * d0_pow).b
    d2_hi = ((gp2 * ln_d0 + (gp1 ** 2) * (ln_d0 ** 2)) * d0_pow).b
    return BiDualIV(iv.mpf([0, v_hi]), BiDualIV.sym(d1_hi), BiDualIV.sym(d1_hi), BiDualIV.sym(d2_hi))


def compute_rigorous_C2_iv(
    z_bar: list[iv.mpf], edges: list[iv.mpf], N_list: list[int],
    C_hp: iv.mpf, step1_info: dict, r_max_str: str = "1e-8", dps_out: int = 60,
) -> dict:
    """
    Certify (E6): F is C^2 on closedBall(z_bar, r_max) and
      ||DF(z) - DF(z_bar)||_{ell^1 -> ell^1} <= C_2 * ||z - z_bar||_{ell^1}
    covering all directions (a_0, ..., a_4, p, lam0) with zero unproved constants.
    """
    t0 = time.time()
    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = 45
    iv.dps = 35

    r_max = iv.mpf(r_max_str)
    offsets = []
    off = 0
    for Nm in N_list:
        offsets.append((off, off + Nm + 1))
        off += Nm + 1
    n_coeff = off

    edges_loc = [iv.mpf([e.a, e.b]) for e in edges]
    C_hp_loc = iv.mpf([C_hp.a, C_hp.b])
    p_box = iv.mpf([z_bar[n_coeff].a, z_bar[n_coeff].b]) + iv.mpf([-r_max.b, r_max.b])
    lam_box = iv.mpf([z_bar[n_coeff + 1].a, z_bar[n_coeff + 1].b]) + iv.mpf([-r_max.b, r_max.b])

    a_bars = [[iv.mpf([v.a, v.b]) for v in z_bar[r0:r1]] for r0, r1 in offsets]
    a_l1_bars = [sum((abs(v) for v in vec), iv.mpf(0)) for vec in a_bars]
    G_fin_max = max(a_l1_bars[:4], key=lambda x: x.b) + r_max
    G4_max = a_l1_bars[4] + r_max

    u0_zbar = iv.mpf([step1_info["Up0"].a, step1_info["Up0"].b])
    V_mins_zbar = [iv.mpf([v.a, v.b]) for v in step1_info["V_min_by_panel"]]
    u_ranges_zbar = [iv.mpf([v.a, v.b]) for v in step1_info["u_ranges_zbar"]]
    W4_range_zbar = iv.mpf([step1_info["W4_range_zbar"].a, step1_info["W4_range_zbar"].b])
    phi_l1_zbar = [iv.mpf([0, v.b]) for v in step1_info["Phi_l1_panels"]]

    R = iv.mpf(17)
    D1, D2, DR = BiDualIV(1), BiDualIV(2), BiDualIV(R)
    P_bd = BiDualIV(p_box, 1, 1, 0)
    beta_bd = (P_bd - iv.mpf("0.5")) * iv.mpf("0.5")
    ib_bd = beta_bd.inv()
    R_mb_bd = DR.pow_iv(-beta_bd)
    pref_far_bd = DR.pow_iv(D1 - P_bd * iv.mpf("0.5")) / (beta_bd * 2)

    d0_c = iv.mpf(2) ** (-30)
    n_eta = 64
    intervals_01 = [(iv.mpf(2) ** (-(m_d + 1)), iv.mpf(2) ** (-m_d)) for m_d in range(6, 30)] + [
        (iv.mpf(k) / n_eta, iv.mpf(k + 1) / n_eta) for k in range(1, n_eta)
    ]

    # 1. U'_0(a, p)
    K_u0_fin = 4 * C_hp_loc
    K_u0_4_v, K_u0_4_d1, K_u0_4_d2 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
    yb_R_0 = _mono_pow_zero_collar_bd(d0_c, ib_bd, R)
    ker_u0_0 = (R_mb_bd / (beta_bd * 2)) * (D1 - yb_R_0).pow_iv(iv.mpf("-0.75")) * C_hp_loc
    K_u0_4_v, K_u0_4_d1, K_u0_4_d2 = _acc_bd(ker_u0_0, d0_c, K_u0_4_v, K_u0_4_d1, K_u0_4_d2)
    for ea, eb in intervals_01:
        eta_b = BiDualIV(iv.mpf([ea.a, eb.b]))
        yb_R = eta_b.pow_iv(ib_bd) / R
        ker = (R_mb_bd / (beta_bd * 2)) * (D1 - yb_R).pow_iv(iv.mpf("-0.75")) * C_hp_loc
        K_u0_4_v, K_u0_4_d1, K_u0_4_d2 = _acc_bd(ker, eb - ea, K_u0_4_v, K_u0_4_d1, K_u0_4_d2)

    # 2. Panel 0: |(u(x) - U'_0) / sqrt(x)| on x in (0, 1/20]
    K_p0_fin = 4 * C_hp_loc
    x1_val = edges_loc[1]
    K_p0_4_v, K_p0_4_d1, K_p0_4_d2 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
    om_0 = D1 - yb_R_0
    A2_0 = yb_R_0 / om_0
    s_bd_0 = (D1 - A2_0 * iv.mpf([0, (x1_val ** 2).b])).sqrt()
    ddiff_0 = A2_0 * (iv.sqrt(iv.mpf(2)) / 4) * (D2 + s_bd_0 * 3) / ((s_bd_0 * s_bd_0 * s_bd_0) * ((D1 + s_bd_0).pow_iv(iv.mpf("1.5"))))
    ker_p0_0 = (R_mb_bd / (beta_bd * 2)) * om_0.pow_iv(iv.mpf("-0.75")) * ddiff_0 * (C_hp_loc * (x1_val ** iv.mpf("1.5")))
    K_p0_4_v, K_p0_4_d1, K_p0_4_d2 = _acc_bd(ker_p0_0, d0_c, K_p0_4_v, K_p0_4_d1, K_p0_4_d2)
    for ea, eb in intervals_01:
        eta_b = BiDualIV(iv.mpf([ea.a, eb.b]))
        yb_R = eta_b.pow_iv(ib_bd) / R
        om = D1 - yb_R
        A2 = yb_R / om
        s_bd = (D1 - A2 * iv.mpf([0, (x1_val ** 2).b])).sqrt()
        ddiff_dw = A2 * (iv.sqrt(iv.mpf(2)) / 4) * (D2 + s_bd * 3) / ((s_bd * s_bd * s_bd) * ((D1 + s_bd).pow_iv(iv.mpf("1.5"))))
        ker = (R_mb_bd / (beta_bd * 2)) * om.pow_iv(iv.mpf("-0.75")) * ddiff_dw * (C_hp_loc * (x1_val ** iv.mpf("1.5")))
        K_p0_4_v, K_p0_4_d1, K_p0_4_d2 = _acc_bd(ker, eb - ea, K_p0_4_v, K_p0_4_d1, K_p0_4_d2)

    # 3. Panels 1, 2, 3: panel-specific |u(x)| bounds on [aq, bq] for q in {1, 2, 3}
    K_fin_fin = 4 * C_hp_loc
    half_ib_0 = _mono_pow_zero_collar_bd(d0_c, ib_bd * iv.mpf("0.5"), iv.mpf(1))

    def _bound_u4_panel_x(xb_iv: iv.mpf, split_near_4: bool = False):
        vv, d1, d2 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
        r_bd_0 = (half_ib_0 * xb_iv) / (om_0 * R).sqrt()
        s1_0, s2_0 = (D1 - r_bd_0).sqrt(), (D1 + r_bd_0).sqrt()
        ker_0 = (R_mb_bd / (beta_bd * 2)) * om_0.pow_iv(iv.mpf("-0.75")) * (D2 / (s1_0 * s2_0 * (s1_0 + s2_0))) * C_hp_loc
        vv, d1, d2 = _acc_bd(ker_0, d0_c, vv, d1, d2)
        if not split_near_4:
            for ea, eb in intervals_01:
                eta_b = BiDualIV(iv.mpf([ea.a, eb.b]))
                yb_R = eta_b.pow_iv(ib_bd) / R
                om = D1 - yb_R
                r_bd = (eta_b.pow_iv(ib_bd * iv.mpf("0.5")) * xb_iv) / (om * R).sqrt()
                s1, s2 = (D1 - r_bd).sqrt(), (D1 + r_bd).sqrt()
                ker = (R_mb_bd / (beta_bd * 2)) * om.pow_iv(iv.mpf("-0.75")) * (D2 / (s1 * s2 * (s1 + s2))) * C_hp_loc
                vv, d1, d2 = _acc_bd(ker, eb - ea, vv, d1, d2)
            return vv, d1, d2

        # Split at eta = 15/16 (s_top = 1/4) so |ln eta| <= 0.0646 on [15/16, 1]:
        ivs_15_16 = [(iv.mpf(2) ** (-(m_d + 1)), iv.mpf(2) ** (-m_d)) for m_d in range(6, 30)] + [
            (iv.mpf(k) / 64, iv.mpf(k + 1) / 64) for k in range(1, 60)
        ]
        for ea, eb in ivs_15_16:
            eta_b = BiDualIV(iv.mpf([ea.a, eb.b]))
            yb_R = eta_b.pow_iv(ib_bd) / R
            om = D1 - yb_R
            r_bd = (eta_b.pow_iv(ib_bd * iv.mpf("0.5")) * xb_iv) / (om * R).sqrt()
            s1, s2 = (D1 - r_bd).sqrt(), (D1 + r_bd).sqrt()
            ker = (R_mb_bd / (beta_bd * 2)) * om.pow_iv(iv.mpf("-0.75")) * (D2 / (s1 * s2 * (s1 + s2))) * C_hp_loc
            vv, d1, d2 = _acc_bd(ker, eb - ea, vv, d1, d2)

        s_top = iv.mpf("0.25")
        n_s = 32
        inv_xb = iv.mpf(1) / xb_iv
        for k in range(n_s):
            sa, sb = s_top * k / n_s, s_top * (k + 1) / n_s
            s_box = iv.mpf([sa.a, sb.b])
            u_box = s_box ** 2
            eta_box = iv.mpf(1) - u_box
            eta_bd = BiDualIV(eta_box)
            eta_m_ib = eta_bd.pow_iv(-ib_bd)
            xi_bd = (eta_m_ib * R - iv.mpf(1)).sqrt()
            Q_bd = (_pos_div_bd(ib_bd, -iv.log(eta_box), u_box, sb ** 2 if k == 0 else None) * R) / (xi_bd + iv.mpf(4))
            Qv_lb = iv.mpf(Q_bd.v.a)
            if Qv_lb.a <= 0:
                raise AssertionError("Q_bd non-positive near x=4")
            sing_v = 2 / iv.sqrt(Qv_lb)
            sing_d1 = abs(Q_bd.d1).b / (Qv_lb ** iv.mpf("1.5"))
            sing_d12 = iv.mpf("1.5") * (abs(Q_bd.d1).b ** 2) / (Qv_lb ** iv.mpf("2.5")) + abs(Q_bd.d12).b / (Qv_lb ** iv.mpf("1.5"))
            img_bd = (xi_bd + xb_iv).sqrt().inv() * (2 * s_box)
            ker_s = BiDualIV(
                iv.mpf([0, (sing_v + abs(img_bd.v).b).b]),
                BiDualIV.sym(sing_d1 + abs(img_bd.d1).b),
                BiDualIV.sym(sing_d1 + abs(img_bd.d1).b),
                BiDualIV.sym(sing_d12 + abs(img_bd.d12).b),
            )
            fac = pref_far_bd * eta_bd.pow_iv(ib_bd * iv.mpf("-0.75")) * (C_hp_loc * inv_xb)
            vv, d1, d2 = _acc_bd(fac * ker_s, sb - sa, vv, d1, d2)
        return vv, d1, d2

    K_q_4_v = {}
    K_q_4_d1 = {}
    K_q_4_d2 = {}
    K_q_4_v[1], K_q_4_d1[1], K_q_4_d2[1] = _bound_u4_panel_x(iv.mpf([edges_loc[1].a, edges_loc[2].b]), split_near_4=False)
    K_q_4_v[2], K_q_4_d1[2], K_q_4_d2[2] = _bound_u4_panel_x(iv.mpf([edges_loc[2].a, edges_loc[3].b]), split_near_4=False)
    v3a, d1_3a, d2_3a = _bound_u4_panel_x(iv.mpf([edges_loc[3].a, mp.mpf("2.5")]), split_near_4=False)
    v3b, d1_3b, d2_3b = _bound_u4_panel_x(iv.mpf([mp.mpf("2.5"), edges_loc[4].b]), split_near_4=True)
    K_q_4_v[3] = max(v3a, v3b, key=lambda x: x.b)
    K_q_4_d1[3] = max(d1_3a, d1_3b, key=lambda x: x.b)
    K_q_4_d2[3] = max(d2_3a, d2_3b, key=lambda x: x.b)
    K_fin_4_v = max((K_q_4_v[q] for q in (1, 2, 3)), key=lambda x: x.b)
    K_fin_4_d1 = max((K_q_4_d1[q] for q in (1, 2, 3)), key=lambda x: x.b)
    K_fin_4_d2 = max((K_q_4_d2[q] for q in (1, 2, 3)), key=lambda x: x.b)

    # 4A. Panel 4 W_fin(y; a_fin, p) := u_fin(x(y, p); a_fin) / y on y in (0, 1]:
    W_fin_v, W_fin_d1, W_fin_d2 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
    # Analytic collar on y in (0, 2^-30]:
    y_pow_fin_0 = _mono_pow_zero_collar_bd(d0_c, ib_bd * iv.mpf("1.25") - iv.mpf(1), iv.mpf(1))
    r_wf0 = (half_ib_0 * 4) / ((DR - yb_R_0 * R).sqrt())
    s1_wf0, s2_wf0 = (D1 - r_wf0).sqrt(), (D1 + r_wf0).sqrt()
    diff_wf0 = D2 / (s1_wf0 * s2_wf0 * (s1_wf0 + s2_wf0))
    ker_wf0 = (y_pow_fin_0 / ((DR - yb_R_0 * R).pow_iv(iv.mpf("1.25")))) * diff_wf0 * (C_hp_loc * iv.mpf(64) / 3)
    W_fin_v = max(W_fin_v, iv.mpf(abs(ker_wf0.v).b))
    W_fin_d1 = max(W_fin_d1, iv.mpf(abs(ker_wf0.d1).b))
    W_fin_d2 = max(W_fin_d2, iv.mpf(abs(ker_wf0.d12).b))

    y_sub_lo = [(iv.mpf(2) ** (-(md + 1)), iv.mpf(2) ** (-md)) for md in range(5, 30)] + [
        (iv.mpf(k) / 32, iv.mpf(k + 1) / 32) for k in range(1, 16)
    ]
    for ya, yb in y_sub_lo:
        y_bd = BiDualIV(iv.mpf([ya.a, yb.b]))
        y_ib = y_bd.pow_iv(ib_bd)
        x_bd = (y_ib.inv() * R - iv.mpf(1)).sqrt()
        fac_y = y_bd.pow_iv(ib_bd * iv.mpf("1.25") - iv.mpf(1)) / ((DR - y_ib).pow_iv(iv.mpf("1.25")))
        r_bd = x_bd.inv() * iv.mpf([0, 4])
        s1, s2 = (D1 - r_bd).sqrt(), (D1 + r_bd).sqrt()
        ker = fac_y * (D2 / (s1 * s2 * (s1 + s2))) * (C_hp_loc * iv.mpf(64) / 3)
        W_fin_v = max(W_fin_v, iv.mpf(abs(ker.v).b), key=lambda x: x.b)
        W_fin_d1 = max(W_fin_d1, iv.mpf(abs(ker.d1).b), key=lambda x: x.b)
        W_fin_d2 = max(W_fin_d2, iv.mpf(abs(ker.d12).b), key=lambda x: x.b)

    # y in [1/2, 1]: exact fixed-xi closed-form integral bounds on [3, 4] (zero g_3 derivatives!):
    # x(y, p) - xi = (4 - xi) + (1 - y)*Q_y(y, p):
    #   int_3^4 (x - xi)^(-1/2) dxi <= 2 * sqrt(1 + u_y * Q_y)
    #   int_3^4 |d/dp (x - xi)^(-1/2)| dxi <= sqrt(1 - y) * |Q'_y| / sqrt(Q_y)
    #   int_3^4 |d^2/dp^2 (x - xi)^(-1/2)| dxi <= sqrt(1 - y) * (|Q''_y| / sqrt(Q_y) + |Q'_y|^2 / (2 * Q_y^(3/2)))!
    for ky in range(16):
        ya, yb = iv.mpf("0.5") + iv.mpf(ky) / 32, iv.mpf("0.5") + iv.mpf(ky + 1) / 32
        y_box = iv.mpf([ya.a, yb.b])
        u_box = iv.mpf(1) - y_box
        su_box = iv.sqrt(iv.mpf([max(u_box.a, mp.mpf(0)), max(u_box.b, mp.mpf(0))]))
        y_bd = BiDualIV(y_box)
        y_m_ib = y_bd.pow_iv(-ib_bd)
        x_bd = (y_m_ib * R - iv.mpf(1)).sqrt()
        inv_yx = (y_bd * x_bd).inv() * C_hp_loc
        acc_03 = BiDualIV(0)
        for jx in range(12):
            xia, xib = iv.mpf(3 * jx) / 12, iv.mpf(3 * (jx + 1)) / 12
            xi_iv = iv.mpf([xia.a, xib.b])
            sd, ss = (x_bd - xi_iv).sqrt(), (x_bd + xi_iv).sqrt()
            acc_03 = acc_03 + ((D2 * (xi_iv ** 2)) / (sd * ss * (sd + ss))) * (xib - xia)
        Q_bd = (_pos_div_bd(ib_bd, -iv.log(y_box), u_box, (iv.mpf(1) - ya) if ky == 15 else None) * R) / (x_bd + iv.mpf(4))
        Qv_lb = iv.mpf(Q_bd.v.a)
        Qv_ub = iv.mpf(Q_bd.v.b)
        sing_v34 = 2 * iv.sqrt(iv.mpf(1) + u_box.b * Qv_ub)
        sing_d1_34 = su_box.b * abs(Q_bd.d1).b / iv.sqrt(Qv_lb)
        sing_d12_34 = su_box.b * (abs(Q_bd.d12).b / iv.sqrt(Qv_lb) + iv.mpf("0.5") * (abs(Q_bd.d1).b ** 2) / (Qv_lb ** iv.mpf("1.5")))
        img_bd = (x_bd + iv.mpf([3, 4])).sqrt().inv() * iv.mpf([0, 1])
        ker_34 = BiDualIV(
            iv.mpf([0, (sing_v34 + abs(img_bd.v).b).b]),
            BiDualIV.sym(sing_d1_34 + abs(img_bd.d1).b),
            BiDualIV.sym(sing_d1_34 + abs(img_bd.d1).b),
            BiDualIV.sym(sing_d12_34 + abs(img_bd.d12).b),
        ) * iv.mpf(4)
        tot_y = inv_yx * (acc_03 + ker_34)
        W_fin_v = max(W_fin_v, iv.mpf(abs(tot_y.v).b), key=lambda x: x.b)
        W_fin_d1 = max(W_fin_d1, iv.mpf(abs(tot_y.d1).b), key=lambda x: x.b)
        W_fin_d2 = max(W_fin_d2, iv.mpf(abs(tot_y.d12).b), key=lambda x: x.b)

    # 4B. Panel 4 W_4(y; a_4, p) := u_4(x(y, p); a_4, p) / y on y in (0, 1]:
    W_4_v, W_4_d1, W_4_d2 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
    ivs_tau = [(iv.mpf(2) ** (-(md + 1)), iv.mpf(2) ** (-md)) for md in range(5, 25)] + [
        (iv.mpf(k) / 32, iv.mpf(k + 1) / 32) for k in range(1, 16)
    ]
    d0_tau = iv.mpf(2) ** (-25)
    tau_ib_0 = _mono_pow_zero_collar_bd(d0_tau, ib_bd, iv.mpf(1))
    tau_hib_0 = _mono_pow_zero_collar_bd(d0_tau, ib_bd * iv.mpf("0.5"), iv.mpf(1))
    n_sb = 16

    # Enclose om_eta_any = 1 - eta^ib / R across ALL eta in (0, 1] including (0, 2^-30]:
    om_eta_d1_max = abs(yb_R_0.d1).b
    om_eta_d2_max = abs(yb_R_0.d12).b
    for ke in range(1, 16):
        eb_tmp = BiDualIV(iv.mpf([ke / 16, (ke + 1) / 16])).pow_iv(ib_bd) / R
        om_eta_d1_max = max(om_eta_d1_max, abs(eb_tmp.d1).b)
        om_eta_d2_max = max(om_eta_d2_max, abs(eb_tmp.d12).b)
    for md in range(4, 30):
        eb_tmp = BiDualIV(iv.mpf([2 ** -(md + 1), 2 ** -md])).pow_iv(ib_bd) / R
        om_eta_d1_max = max(om_eta_d1_max, abs(eb_tmp.d1).b)
        om_eta_d2_max = max(om_eta_d2_max, abs(eb_tmp.d12).b)
    om_eta_any = BiDualIV(
        iv.mpf([(iv.mpf(16) / 17).a, mp.mpf(1)]),
        BiDualIV.sym(om_eta_d1_max),
        BiDualIV.sym(om_eta_d1_max),
        BiDualIV.sym(om_eta_d2_max),
    )

    def bound_W4_A_and_B(wy_bd: BiDualIV):
        om_y = D1 - wy_bd
        sq_om_y = om_y.sqrt()
        vv, d1, d2 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
        om_e0 = D1 - wy_bd * tau_ib_0
        r_0 = tau_hib_0 * (om_y / om_e0).sqrt()
        s1_0, s2_0 = (D1 - r_0).sqrt(), (D1 + r_0).sqrt()
        ker_t0 = (R_mb_bd / (beta_bd * 2)) * om_e0.pow_iv(iv.mpf("-0.75")) * (D2 / (s1_0 * s2_0 * (s1_0 + s2_0))) * C_hp_loc
        vv, d1, d2 = _acc_bd(ker_t0, d0_tau, vv, d1, d2)
        for ta, tb in ivs_tau:
            tau_b = BiDualIV(iv.mpf([ta.a, tb.b]))
            t_ib = tau_b.pow_iv(ib_bd)
            om_eta = D1 - wy_bd * t_ib
            r_bd = tau_b.pow_iv(ib_bd * iv.mpf("0.5")) * (om_y / om_eta).sqrt()
            s1, s2 = (D1 - r_bd).sqrt(), (D1 + r_bd).sqrt()
            ker = (R_mb_bd / (beta_bd * 2)) * om_eta.pow_iv(iv.mpf("-0.75")) * (D2 / (s1 * s2 * (s1 + s2))) * C_hp_loc
            vv, d1, d2 = _acc_bd(ker, tb - ta, vv, d1, d2)
        pref_BC = (R_mb_bd / (beta_bd * 2)) * sq_om_y.inv() * C_hp_loc
        for ks in range(n_sb):
            sa, sb = iv.mpf(ks) / n_sb, iv.mpf(ks + 1) / n_sb
            s_box = iv.mpf([sa.a, sb.b])
            u_s = iv.mpf("0.5") * (s_box ** 2)
            tau_box = iv.mpf(1) - u_s
            tau_bd = BiDualIV(tau_box)
            tau_ib = tau_bd.pow_iv(ib_bd)
            xi_sc = tau_bd.pow_iv(ib_bd * iv.mpf("-0.5")) * (D1 - wy_bd * tau_ib).sqrt()
            denom_ratio = _neg_div_bd(ib_bd, -iv.log(tau_box), u_s, iv.mpf("0.5") * (sb ** 2) if ks == 0 else None) * iv.mpf("0.5")
            sing_t = ((xi_sc + sq_om_y) * tau_ib / denom_ratio).sqrt()
            img_t = (xi_sc + sq_om_y).sqrt().inv() * s_box
            ker = pref_BC * tau_bd.pow_iv(ib_bd * iv.mpf("-0.75")) * (sing_t - img_t)
            vv, d1, d2 = _acc_bd(ker, sb - sa, vv, d1, d2)
        return vv, d1, d2

    d0_y4 = iv.mpf(2) ** (-25)
    wy_0_y4 = _mono_pow_zero_collar_bd(d0_y4, ib_bd, R)
    sig_c2_0 = _mono_pow_zero_collar_bd(d0_tau, ib_bd * iv.mpf("1.25") - iv.mpf(2), iv.mpf(1))

    y_lo_list = [(iv.mpf(0), d0_y4)] + [
        (iv.mpf(2) ** (-(md + 1)), iv.mpf(2) ** (-md)) for md in range(4, 25)
    ] + [(iv.mpf(k) / 16, iv.mpf(k + 1) / 16) for k in range(1, 8)]

    for ya, yb in y_lo_list:
        wy_bd = wy_0_y4 if ya == 0 else (BiDualIV(iv.mpf([ya.a, yb.b])).pow_iv(ib_bd) / R)
        vv, d1, d2 = bound_W4_A_and_B(wy_bd)
        om_y = D1 - wy_bd
        sq_om_y = om_y.sqrt()
        pref_BC = (R_mb_bd / (beta_bd * 2)) * sq_om_y.inv() * C_hp_loc
        for ks in range(n_sb):
            sa, sb = iv.mpf(ks) / n_sb, iv.mpf(ks + 1) / n_sb
            s_box = iv.mpf([sa.a, sb.b])
            u_s = s_box ** 2
            eta_over_y = BiDualIV(iv.mpf(1) + u_s)
            eoy_ib = eta_over_y.pow_iv(ib_bd)
            om_eta = D1 - wy_bd * eoy_ib
            xi_sc = eta_over_y.pow_iv(ib_bd * iv.mpf("-0.5")) * om_eta.sqrt()
            w_ln = iv.log(iv.mpf(1) + u_s)
            wl_over_u = iv.mpf([iv.log(iv.mpf(1) + sb ** 2).a / (sb ** 2).b, 1]) if ks == 0 else (w_ln / u_s)
            exp_int = BiDualIV(0)
            for jt in range(4):
                t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                exp_int = exp_int + (ib_bd * (ib_bd * (-w_ln * t_iv)).exp()) * iv.mpf("0.25")
            denom_ratio = exp_int * wl_over_u
            sing_t = ((sq_om_y + xi_sc) / denom_ratio).sqrt() * 2
            img_t = (sq_om_y + xi_sc).sqrt().inv() * (2 * s_box)
            ker = pref_BC * eta_over_y.pow_iv(ib_bd * iv.mpf("-0.75")) * (sing_t - img_t)
            vv, d1, d2 = _acc_bd(ker, sb - sa, vv, d1, d2)

        # Piece C2 on sigma = y / eta in (0, 1/2], including analytic (0, 2^-25] collar:
        xi_sc_0 = tau_hib_0 * om_eta_any.sqrt()
        sd_0, ss_0 = (sq_om_y - xi_sc_0).sqrt(), (sq_om_y + xi_sc_0).sqrt()
        ker_c2_0 = pref_BC * sig_c2_0 * (om_eta_any.sqrt() * D2 / (sd_0 * ss_0 * (sd_0 + ss_0)))
        vv, d1, d2 = _acc_bd(ker_c2_0, d0_tau, vv, d1, d2)
        for ta, tb in ivs_tau:
            sig_b = BiDualIV(iv.mpf([ta.a, tb.b]))
            xi_sc = sig_b.pow_iv(ib_bd * iv.mpf("0.5")) * om_eta_any.sqrt()
            sd, ss = (sq_om_y - xi_sc).sqrt(), (sq_om_y + xi_sc).sqrt()
            kodd_sc = (xi_sc * 2) / (sd * ss * (sd + ss))
            ker = pref_BC * sig_b.pow_iv(ib_bd * iv.mpf("0.75") - iv.mpf(2)) * kodd_sc
            vv, d1, d2 = _acc_bd(ker, tb - ta, vv, d1, d2)

        W_4_v = max(W_4_v, vv, key=lambda x: x.b)
        W_4_d1 = max(W_4_d1, d1, key=lambda x: x.b)
        W_4_d2 = max(W_4_d2, d2, key=lambda x: x.b)

    for ky in range(8):
        ya, yb = iv.mpf("0.5") + iv.mpf(ky) / 16, iv.mpf("0.5") + iv.mpf(ky + 1) / 16
        y_box = iv.mpf([ya.a, yb.b])
        u_y = iv.mpf(1) - y_box
        wy_bd = BiDualIV(y_box).pow_iv(ib_bd) / R
        vv, d1, d2 = bound_W4_A_and_B(wy_bd)
        om_y = D1 - wy_bd
        sq_om_y = om_y.sqrt()
        pref_BC = (R_mb_bd / (beta_bd * 2)) * sq_om_y.inv() * C_hp_loc
        q_ratio = u_y / y_box
        for ks in range(n_sb):
            sa, sb = iv.mpf(ks) / n_sb, iv.mpf(ks + 1) / n_sb
            s_box = iv.mpf([sa.a, sb.b])
            u_s = q_ratio * (s_box ** 2)
            eta_box = y_box + u_y * (s_box ** 2)
            eta_over_y = BiDualIV(iv.mpf(1) + u_s)
            om_eta = D1 - BiDualIV(eta_box).pow_iv(ib_bd) / R
            xi_sc = eta_over_y.pow_iv(ib_bd * iv.mpf("-0.5")) * om_eta.sqrt()
            w_ln = iv.log(iv.mpf(1) + u_s)
            if float(u_s.a) == 0.0:
                u_hi = iv.mpf(u_s.b)
                wl_over_u = iv.mpf([(iv.log(iv.mpf(1) + u_hi) / u_hi).a, 1]) if float(u_hi.b) > 0 else iv.mpf(1)
            else:
                wl_over_u = w_ln / u_s
            exp_int = BiDualIV(0)
            for jt in range(4):
                t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                exp_int = exp_int + (ib_bd * (ib_bd * (-w_ln * t_iv)).exp()) * iv.mpf("0.25")
            denom_ratio = exp_int * wl_over_u
            sing_t = ((sq_om_y + xi_sc) / denom_ratio).sqrt() * (2 * iv.sqrt(q_ratio))
            img_t = (sq_om_y + xi_sc).sqrt().inv() * (2 * q_ratio * s_box)
            ker = pref_BC * eta_over_y.pow_iv(ib_bd * iv.mpf("-0.75")) * (sing_t - img_t)
            vv, d1, d2 = _acc_bd(ker, sb - sa, vv, d1, d2)
        W_4_v = max(W_4_v, vv, key=lambda x: x.b)
        W_4_d1 = max(W_4_d1, d1, key=lambda x: x.b)
        W_4_d2 = max(W_4_d2, d2, key=lambda x: x.b)

    # 5. Assemble exact bilinear ell^1 supremum over ||h_1||_1 <= 1, ||h_2||_1 <= 1:
    # Base point z in closedBall(z_bar, r_max) uses the global 1st-derivative supremum across all directions,
    # while tangent pairs (e_i, e_j) partition Idx into the 3 disjoint blocks I_a (m=0), {p} (m=1), {lam0} (m=2).
    du0_a = max(K_u0_fin, K_u0_4_v, key=lambda x: x.b)
    du0_p = K_u0_4_d1 * G4_max
    du0_1 = max(du0_a, du0_p, key=lambda x: x.b)
    u0_ball = u0_zbar + BiDualIV.sym(du0_1 * r_max)

    dp0_a = max(K_p0_fin, K_p0_4_v, key=lambda x: x.b)
    dp0_p = K_p0_4_d1 * G4_max
    dp0_1 = max(dp0_a, dp0_p, key=lambda x: x.b)
    du_sqrt_ball = u_ranges_zbar[0] + BiDualIV.sym(dp0_1 * r_max)
    V0_ball_lb = V_mins_zbar[0].a - ((lam_box.b * iv.sqrt(x1_val).b * dp0_1 + abs(du_sqrt_ball).b * iv.sqrt(x1_val).b) * r_max).b
    if V0_ball_lb <= 0:
        raise AssertionError("V0_ball_lb <= 0 on ball")

    du_q_a = {q: max(K_fin_fin, K_q_4_v[q], key=lambda x: x.b) for q in (1, 2, 3)}
    du_q_p = {q: K_q_4_d1[q] * G4_max for q in (1, 2, 3)}
    du_q_1 = {q: max(du_q_a[q], du_q_p[q], key=lambda x: x.b) for q in (1, 2, 3)}
    du_fin_1 = max((du_q_1[q] for q in (1, 2, 3)), key=lambda x: x.b)

    dW4_a = max(W_fin_v, W_4_v, key=lambda x: x.b)
    dW4_p = W_fin_d1 * G_fin_max + W_4_d1 * G4_max
    dW4_1 = max(dW4_a, dW4_p, key=lambda x: x.b)
    W4_ball = W4_range_zbar + BiDualIV.sym(dW4_1 * r_max)

    # Exact Wiener/Chebyshev l1 Banach algebra constant c_cheb = pi*(1/2 + 1/sqrt(3)):
    # Proof: for psi in C^1([0, pi]), |psi_hat_0| <= |psi(th_0)| + (pi/2)*||psi'||_inf, and by
    # Bessel's inequality on psi'(th) = sum_{k>=1} b_k sin(k*th) (int_0^pi |psi'|^2 = (pi/2)*sum b_k^2)
    # and Cauchy-Schwarz, sum_{k>=1} |psi_hat_k| = sum |b_k|/k <= sqrt(pi^2/6)*sqrt(2)*||psi'||_inf = (pi/sqrt(3))*||psi'||_inf.
    c_cheb = iv.pi * (iv.mpf("0.5") + iv.mpf(1) / iv.sqrt(iv.mpf(3)))
    pi_iv = iv.pi
    y4_boxes = [(iv.mpf(0), d0_c)] + [
        (iv.mpf(2) ** (-(md + 1)), iv.mpf(2) ** (-md)) for md in range(4, 30)
    ] + [(iv.mpf(k) / 16, iv.mpf(k + 1) / 16) for k in range(1, 16)]

    # Compute global ball lower bounds Vq_lb, Vy_lb and exp(Lq_l1_d1_sup * r_max) across all 3 blocks:
    Vq_ball_lbs = {}
    for q in (1, 2, 3):
        u_q_b = u_ranges_zbar[q] + BiDualIV.sym(du_q_1[q] * r_max)
        diff_sup = abs(u_q_b - u0_ball).b
        dvq_sup = max(lam_box.b * (du_q_1[q] + du0_1).b, diff_sup)
        vq_lb = V_mins_zbar[q].a - dvq_sup * r_max.b
        if vq_lb <= 0:
            raise AssertionError(f"V_{q} hits 0 on ball")
        Vq_ball_lbs[q] = vq_lb

    cl_ball_sup = iv.mpf(1) - lam_box * u0_ball
    if cl_ball_sup.a <= 0:
        raise AssertionError(f"c_l_hat hits 0 on ball r_max={r_max}: {cl_ball_sup}")
    dvy4_sup = max(lam_box.b * (du0_1 + dW4_1).b, (abs(u0_ball) + abs(W4_ball)).b)
    Vy4_ball_lb = V_mins_zbar[4].a - dvy4_sup * r_max.b
    if Vy4_ball_lb <= 0:
        raise AssertionError("V_4 hits 0 on ball")

    def _eval_c2_pair(m1: int, m2: int):
        u0_d1 = du0_a if m1 == 0 else (du0_p if m1 == 1 else iv.mpf(0))
        u0_d2 = du0_a if m2 == 0 else (du0_p if m2 == 1 else iv.mpf(0))
        u0_d12 = (K_u0_4_d2 * G4_max) if (m1 == 1 and m2 == 1) else (K_u0_4_d1 if (m1, m2) in ((0, 1), (1, 0)) else iv.mpf(0))
        U0_b = BiDualIV(u0_ball, BiDualIV.sym(u0_d1), BiDualIV.sym(u0_d2), BiDualIV.sym(u0_d12))
        Lam_b = BiDualIV(lam_box, BiDualIV.sym(1 if m1 == 2 else 0), BiDualIV.sym(1 if m2 == 2 else 0), iv.mpf(0))
        P_b = BiDualIV(p_box, BiDualIV.sym(1 if m1 == 1 else 0), BiDualIV.sym(1 if m2 == 1 else 0), iv.mpf(0))

        cl_b = D1 - Lam_b * U0_b
        phat_b = (-Lam_b * U0_b) / cl_b
        c2_ph = iv.mpf(abs(phat_b.d12).b)

        # Panel 0:
        w0_d1 = dp0_a if m1 == 0 else (dp0_p if m1 == 1 else iv.mpf(0))
        w0_d2 = dp0_a if m2 == 0 else (dp0_p if m2 == 1 else iv.mpf(0))
        w0_d12 = (K_p0_4_d2 * G4_max) if (m1 == 1 and m2 == 1) else (K_p0_4_d1 if (m1, m2) in ((0, 1), (1, 0)) else iv.mpf(0))
        W0_b = BiDualIV(du_sqrt_ball, BiDualIV.sym(w0_d1), BiDualIV.sym(w0_d2), BiDualIV.sym(w0_d12))
        V0_ex = D1 + Lam_b * (W0_b * iv.mpf([0, iv.sqrt(x1_val).b]))
        V0_ex.v = iv.mpf([max(V0_ex.v.a, V0_ball_lb), V0_ex.v.b])
        dL0 = -(Lam_b * W0_b * (iv.sqrt(x1_val) * iv.mpf([0, 1]))) / V0_ex

        L_l1_d1 = [c_cheb * abs(dL0.d1).b]
        L_l1_d2 = [c_cheb * abs(dL0.d2).b]
        L_l1_d12 = [c_cheb * abs(dL0.d12).b]
        end_d1 = pi_iv * abs(dL0.d1).b
        end_d2 = pi_iv * abs(dL0.d2).b
        end_d12 = pi_iv * abs(dL0.d12).b

        # Panels 1, 2, 3:
        for q in (1, 2, 3):
            aq, bq = edges_loc[q], edges_loc[q + 1]
            hq = bq - aq
            jac_max = hq / (2 * iv.sqrt(aq * bq))
            u_q_b = u_ranges_zbar[q] + BiDualIV.sym(du_q_1[q] * r_max)
            uq_d1 = du_q_a[q] if m1 == 0 else (du_q_p[q] if m1 == 1 else iv.mpf(0))
            uq_d2 = du_q_a[q] if m2 == 0 else (du_q_p[q] if m2 == 1 else iv.mpf(0))
            uq_d12 = (K_q_4_d2[q] * G4_max) if (m1 == 1 and m2 == 1) else (K_q_4_d1[q] if (m1, m2) in ((0, 1), (1, 0)) else iv.mpf(0))
            Uq_b = BiDualIV(u_q_b, BiDualIV.sym(uq_d1), BiDualIV.sym(uq_d2), BiDualIV.sym(uq_d12))
            diff_u = Uq_b - U0_b
            Vq_b = D1 + Lam_b * diff_u
            Vq_b.v = iv.mpf([max(Vq_b.v.a, Vq_ball_lbs[q]), Vq_b.v.b])
            dLq = -(Lam_b * diff_u / Vq_b) * iv.mpf([0, jac_max.b])

            L_l1_d1.append(end_d1 + c_cheb * abs(dLq.d1).b)
            L_l1_d2.append(end_d2 + c_cheb * abs(dLq.d2).b)
            L_l1_d12.append(end_d12 + c_cheb * abs(dLq.d12).b)
            end_d1 = end_d1 + pi_iv * abs(dLq.d1).b
            end_d2 = end_d2 + pi_iv * abs(dLq.d2).b
            end_d12 = end_d12 + pi_iv * abs(dLq.d12).b

        # Panel 4:
        st4_d1 = end_d1 + (iv.mpf("0.5") * iv.log(R) if m1 == 1 else iv.mpf(0))
        st4_d2 = end_d2 + (iv.mpf("0.5") * iv.log(R) if m2 == 1 else iv.mpf(0))
        st4_d12 = end_d12
        w4_d1 = dW4_a if m1 == 0 else (dW4_p if m1 == 1 else iv.mpf(0))
        w4_d2 = dW4_a if m2 == 0 else (dW4_p if m2 == 1 else iv.mpf(0))
        w4_d12 = (W_fin_d2 * G_fin_max + W_4_d2 * G4_max) if (m1 == 1 and m2 == 1) else (
            max(W_fin_d1, W_4_d1, key=lambda x: x.b) if (m1, m2) in ((0, 1), (1, 0)) else iv.mpf(0)
        )
        W4_b = BiDualIV(W4_ball, BiDualIV.sym(w4_d1), BiDualIV.sym(w4_d2), BiDualIV.sym(w4_d12))

        beta_u = (P_b - iv.mpf("0.5")) * iv.mpf("0.5")
        ib_u = beta_u.inv()
        y_ibm1_0 = _mono_pow_zero_collar_bd(d0_c, ib_u - iv.mpf(1), R)
        wy_u_0 = _mono_pow_zero_collar_bd(d0_c, ib_u, R)

        dL4_1_m, dL4_2_m, dL4_12_m = iv.mpf(0), iv.mpf(0), iv.mpf(0)
        sl4_m = iv.mpf(0)
        for ya, yb in y4_boxes:
            y_iv = iv.mpf([ya.a, yb.b])
            if ya == 0:
                y_ibm1_R, wy_u = y_ibm1_0, wy_u_0
            else:
                y_bu = BiDualIV(y_iv)
                y_ibm1_R = y_bu.pow_iv(ib_u - iv.mpf(1)) / R
                wy_u = y_bu.pow_iv(ib_u) / R
            Vy_b = cl_b + Lam_b * (W4_b * y_iv)
            Vy_b.v = iv.mpf([max(Vy_b.v.a, Vy4_ball_lb), Vy_b.v.b])
            num_b = (Lam_b * W4_b) / (cl_b * Vy_b) + phat_b * y_ibm1_R
            den_b = beta_u * (D1 - wy_u) * 2
            rat4 = num_b / den_b
            sl4_m = max(sl4_m, iv.mpf((abs(rat4.d1) * iv.mpf("0.5")).b), key=lambda x: x.b)
            q_th = rat4 * iv.sqrt(y_iv * (iv.mpf(1) - y_iv))
            dL4_1_m = max(dL4_1_m, iv.mpf(abs(q_th.d1).b), key=lambda x: x.b)
            dL4_2_m = max(dL4_2_m, iv.mpf(abs(q_th.d2).b), key=lambda x: x.b)
            dL4_12_m = max(dL4_12_m, iv.mpf(abs(q_th.d12).b), key=lambda x: x.b)

        L_l1_d1.append(st4_d1 + c_cheb * dL4_1_m)
        L_l1_d2.append(st4_d2 + c_cheb * dL4_2_m)
        L_l1_d12.append(st4_d12 + c_cheb * dL4_12_m)
        return L_l1_d1, L_l1_d2, L_l1_d12, c2_ph, sl4_m

    pair_diag = {m: _eval_c2_pair(m, m) for m in (0, 1, 2)}
    L_l1_sup = [max((pair_diag[m][0][q] for m in (0, 1, 2)), key=lambda x: x.b) for q in range(5)]
    phi_balls = [phi_l1_zbar[q] * iv.exp(L_l1_sup[q] * r_max) for q in range(5)]
    sl_4_collar_max = max((pair_diag[m][4] for m in (0, 1, 2)), key=lambda x: x.b)

    C2_raw = iv.mpf(0)
    C2_panels = [iv.mpf(0)] * 5
    C2_phat = iv.mpf(0)
    for m1 in (0, 1, 2):
        for m2 in range(m1, 3):
            if m1 == m2:
                d1_l, d2_l, d12_l, c2_ph, _ = pair_diag[m1]
            else:
                d1_l, d2_l, d12_l, c2_ph, _ = _eval_c2_pair(m1, m2)
            pans_pair = [phi_balls[q] * (d1_l[q] * d2_l[q] + d12_l[q]) for q in range(5)]
            tot_pair = sum(pans_pair, iv.mpf(0)) + c2_ph
            if tot_pair.b > C2_raw.b:
                C2_raw = tot_pair
                C2_panels = pans_pair
                C2_phat = c2_ph

    iv.dps = dps_out
    mp.dps = dps_out + 15
    c2_hi = C2_raw.b
    C2_out = iv.mpf([c2_hi, c2_hi])
    r_max_out = iv.mpf(r_max_str)
    dp0_1_out = iv.mpf([dp0_1.b, dp0_1.b])
    du_fin_1_out = iv.mpf([du_fin_1.b, du_fin_1.b])
    sl_4_out = iv.mpf([sl_4_collar_max.b, sl_4_collar_max.b])
    kp0_4_out = iv.mpf([K_p0_4_v.b, K_p0_4_v.b])
    kfin_4_out = iv.mpf([K_fin_4_v.b, K_fin_4_v.b])
    wfin_v_out = iv.mpf([W_fin_v.b, W_fin_v.b])
    mp.dps, iv.dps = old_mp, old_iv
    return {
        "C2": C2_out,
        "C2_panels_hi": [float(v.b) for v in C2_panels],
        "C2_phat_hi": float(C2_phat.b),
        "r_max": r_max_out,
        "dp0_1": dp0_1_out,
        "du_fin_1": du_fin_1_out,
        "sl_4_collar": sl_4_out,
        "K_p0_4_v": kp0_4_out,
        "K_fin_4_v": kfin_4_out,
        "W_fin_v": wfin_v_out,
        "elapsed_step4": time.time() - t0,
    }
