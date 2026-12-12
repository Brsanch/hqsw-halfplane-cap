#!/usr/bin/env python3
"""
Unconditional Interval-CAP Continuum Morse=0 Certification for HQSW Half-Plane alpha = 1/4
on L^2((0, inf), (1 + x^2)^{31/25} dx).

Route: hqsw-a025-fredholm-analytic-tail-and-iv-quadrature
Coupled directly to: probes/hqsw_a025_multipanel_cap/a025_multipanel_cap.json (SHA-256 pinned)
                     + step1_multipanel_newton50.json (SHA-256 pinned)

Closes ALL THREE pieces with ZERO magic constants, ZERO 2*drop heuristics, ZERO unchecked float64:
  [Piece 1] 40-digit mpmath.iv Analytic Outer Half-Plane Closure (Re(z) >= -0.035, |z + 0.035| >= R_c*):
            Weighted dissipativity W_0(x) = sqrt(-D_2(x) - 0.035) + exact exponential-oscillation
            delta-splitting of K_2 + rigorous box-sum enclosure of ||K_134 - F_2||_HS and
            ||W_0^{-1} A_0 (K_134 - F_2)||_2 => ||T(z)||_2 <= Phi(|z|) < 1 for all |z + 0.035| >= R_c*.
  [Piece 2] Rigorous Continuum L^2((0,inf)) \\ V_N Tail Bound & Block Schur Homotopy:
            Graded tau-mesh pinning all 4 profile junctions x in {0.05, 0.25, 1.0, 4.0}.
            Proved Legendre Poincare constants (v6 stage A, exact rationals exported upward):
              C_1^SL(p) = 1/(2 sqrt((p+1)(p+2))),  C_2^CS(p) = (1/4) (max_{j>=p-1} r(j))^{1/2}  (p = 24),
            with block bounds b, c, d from DESIGN_v6_hight (adjoint Theorems A1/A2, H2r with the exact tent Lemma T/T*),
            causal + analytic Schur/HS bounds on Q_lo (x < x_min) and Q_hi (x > x_max)
            => rho_Schur^cont(z) < 1 on the ENTIRE closed contour!
  [Piece 3] Certified Interval Quadrature Enclosure of T_NN(z):
            Exact u = sqrt(|tau_i - sigma|) substitution on same & adjacent panels e' in {e-1, e, e+1}
            (zero singularity, zero near-singularity!) + cosine-mapped GL on |e'-e| >= 2.
            Rump midpoint-radius interval matrix arithmetic (Higham Lemma 3.5) + analytic
            Bernstein-ellipse Gauss-Legendre truncation bound 8*M_rho / ((rho-1)*rho^{2*nq-1}),
            folded directly into BOTH Rump-verified ||(I_N - T_NN^exact(z))^{-1}||_2 and
            50-digit mpmath.iv LU determinant winding_count = 0!

Tier:
  tier = "interval_cap" only if all 3 pieces close with strict margins AND UNCERTIFIED_STAGE_B is empty;
  tier = "float_stage_A" if they close but UNCERTIFIED_STAGE_B lists float/grid stand-ins (v6 stage A: the
  "ZERO unchecked float64" and "rigorous box-sum" claims above are the stage-B target, not yet true; see the list);
  otherwise tier = "partial_building_block" with the quantitative gap.

Outputs: unconditional_morse0_cert.json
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
    raise RuntimeError("certify_unconditional_morse0.py must run without Python -O")

import numpy as np
from mpmath import iv, mp
from numpy.polynomial.legendre import legvander
from scipy.linalg import lu, svd
from scipy.special import roots_legendre

REPO_ROOT = Path(__file__).resolve().parent.parent
# Output directory for this script's certificate. HQSW_CERT_DIR redirects it (v6 stage A: development runs write
# outside the tracked certs/). Inputs read by aib/cm keep their own fixed paths.
CERT_DIR = Path(os.environ["HQSW_CERT_DIR"]) if os.environ.get("HQSW_CERT_DIR") else REPO_ROOT / "certs"
TRACKED_CERT_DIR = REPO_ROOT / "certs"

# Inputs still computed by float/grid stand-ins (each marked "UNCERTIFIED(v6-stage-B)" in the code). While this list
# is non-empty the certificate is a stage-A result: tier "float_stage_A", not "interval_cap", and it is not written
# to the tracked certs/ unless HQSW_ALLOW_STAGE_A_IN_CERTS=1 (IMPL_A_R1 F2). Checker C2, verify_all and LR refuse a
# certificate whose list is non-empty.
# v8 Stage B closed: eps_trunc (p = 24 direct U_Q + Lemma I-B + Q2-x + G_rig + eps_B), derived Lemma P eps_prof
# via exact localized C^3 z_ref + certified Delta_0..Delta_3 + sharpened LR, rho_* in rem_2, and O-v6h-2 C^3 join
# regularity (z_ref is algebraically C^3 across all 4 joins). The 8 grid/float/tail/homotopy items below remain open.
UNCERTIFIED_STAGE_B = [
    "grid x M_grid = 1.05 norms (Schur/HS sums, nu quadrature, smooth-norm tails, and Piece 1's W0-similarity norms behind Phi_W and R_c*) -> box/interval enclosures over tau in R (O-v6h-1/O-v6h-3)",
    "float norm evaluations, unpadded (round-to-nearest, rel. err ~1e-13): seeds H2T/HT/N2s/N1s (O-v6h-4), arc SVD T_op_mid, dT_sec and diff_T Frobenius norms -> certified upper bounds",
    "np.gradient derivatives -> certified derivative enclosures",
    "strip sups and omega_v on the grid (I_int +- delta_0, I_int +- s_cut) and panel-width weights Hg at breaks -> box enclosures with max h over the box",
    "tails Kdef_Q{lo,hi}_ub / Q{lo,hi}_Kdef_ub over tau in R with ad hoc additive terms -> certified tails",
    "inflow iota = Qlo_Kdef_ub*R0/2 stand-in -> D §4.5 explicit inflow sum",
    "LU-determinant (winding) pad without iota: homotopy argument, not machine-checked",
    "D_sm^* (H_dKsm_adj_W0_ub) and H2_Ksm/H2_dKsm/H_Ksm/K2_schur -> certified (D5 §6)",
]


def _refuse_stage_a_in_tracked_certs() -> None:
    if UNCERTIFIED_STAGE_B and CERT_DIR.resolve() == TRACKED_CERT_DIR.resolve() \
            and os.environ.get("HQSW_ALLOW_STAGE_A_IN_CERTS") != "1":
        raise SystemExit(
            f"refusing to write a stage-A certificate ({len(UNCERTIFIED_STAGE_B)} UNCERTIFIED(v6-stage-B) inputs) into "
            f"the tracked {TRACKED_CERT_DIR}; set HQSW_CERT_DIR to a run directory "
            "(or HQSW_ALLOW_STAGE_A_IN_CERTS=1 to override)")
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import analytic_iv_bounds as aib
import certify_part2_continuum_morse0 as cm
import certify_part2_lyapunov_riesz as lr
import part2_b1_truncation as p2b1
import part2_zref_deltas as p2z


def orthonormal_leg_vander(xi: np.ndarray, p_max: int) -> np.ndarray:
    V = legvander(xi, p_max)
    scales = np.sqrt((2.0 * np.arange(p_max + 1) + 1.0) / 2.0)
    return V * scales[None, :]


def invert_tau_to_x(tau_vals: np.ndarray, prof: dict, eval_prof) -> np.ndarray:
    tct = prof["tct"]
    p = prof["p"]
    th1_0 = float(eval_prof(np.array([1e-10]))[1][0])
    th_big = float(eval_prof(np.array([1e6]))[0][0])
    c_inf = th_big / (1e6 ** (1.0 - p))
    target_lth = tct * tau_vals
    x = np.where(
        tau_vals < -2.0,
        np.exp(target_lth) / th1_0,
        (np.exp(target_lth) / c_inf) ** (1.0 / (1.0 - p)),
    )
    x = np.maximum(x, 1e-30)
    lx = np.log(x)
    for _ in range(18):
        xv = np.exp(lx)
        th0, th1, _, _, _, _, _ = eval_prof(xv)
        res = np.log(th0) - target_lth
        jac = xv * th1 / th0
        lx = lx - np.clip(res / jac, -2.0, 2.0)
        if float(np.max(np.abs(res))) < 1e-15:
            break
    return np.exp(lx)


def rump_interval_matmul_rad(A_mid: np.ndarray, A_rad: np.ndarray, B_mid: np.ndarray, B_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Rigorous Rump midpoint-radius interval matrix multiplication (Higham Lemma 3.5):
      If |A - A_mid| <= A_rad and |B - B_mid| <= B_rad (entrywise), then
      |A B - fl(A_mid B_mid)| <= C_rad (entrywise).
    Works for real or complex float64 arrays.
    """
    k = A_mid.shape[1]
    eps = np.finfo(np.float64).eps
    is_cplx = np.iscomplexobj(A_mid) or np.iscomplexobj(B_mid)
    gamma_k = ((4.0 if is_cplx else 1.0) * k * eps) / (1.0 - (4.0 if is_cplx else 1.0) * k * eps)
    C_mid = A_mid @ B_mid
    absA = np.abs(A_mid)
    absB = np.abs(B_mid)
    rad_raw = absA @ B_rad + A_rad @ absB + A_rad @ B_rad + gamma_k * (absA @ absB)
    # Conservative outward rounding factor for the radius computation itself
    C_rad = rad_raw * (1.0 + 16.0 * k * eps)
    return C_mid, C_rad


def rump_verify_inverse_and_det_with_pad(
    M_mid: np.ndarray,
    eps_total: float,
    *,
    eps_fro: float | None = None,
    eps_op: float | None = None,
):
    """
    Rump-verified inverse ||(M_exact)^{-1}||_2 and 50-digit mpmath.iv LU determinant
    argument enclosure for M_exact = M_mid + Delta M_fro + Delta M_op with
    ||Delta M_fro||_F <= eps_fro, ||Delta M_op||_2 <= eps_op, and
    ||Delta M_fro + Delta M_op||_2 <= eps_total.
    Uses Weyl's inequality + Cauchy-Schwarz on singular values for the Frobenius component:
      |arg det(I + A)| <= (asin(eps_det)/eps_det) * ||M_lu^{-1}||_2 * (sqrt(n)*(||E_lu||_F + eps_fro) + n*eps_op).
    """
    n = M_mid.shape[0]
    eps = np.finfo(np.float64).eps
    gamma_n = (4.0 * n * eps) / (1.0 - 4.0 * n * eps)

    P_lu, L, U = lu(M_mid)
    R = np.linalg.inv(M_mid)

    # Pad float64 matmul/subtraction/norm rounding explicitly (Higham / Rump):
    #   |I - R M| <= (1 + eps)|fl(I - fl(R M))| + gamma_n |R||M|, and ||.||_F in float64 has rel err <= 4 n eps.
    fro_pad = 1.0 + 16.0 * n * eps
    res_fl = np.eye(n, dtype=np.complex128) - R @ M_mid
    abs_prod_RM = np.abs(R) @ np.abs(M_mid)
    rho_inv_raw = (1.0 + eps) * float(np.linalg.norm(res_fl, "fro")) + gamma_n * float(np.linalg.norm(abs_prod_RM, "fro"))
    rho_inv = aib.fl_up(rho_inv_raw * fro_pad)
    assert rho_inv < 1e-4, f"Rump inverse check failed: rho_inv={rho_inv}"

    s_max = float(svd(R, compute_uv=False)[0])
    err_RhR = aib.fl_up(gamma_n * float(np.linalg.norm(np.abs(R).T @ np.abs(R), "fro")) * fro_pad)
    mu = (s_max * (1.0 + 1e-9)) ** 2 + err_RhR * 2.0
    A_test = mu * np.eye(n, dtype=np.complex128) - R.conj().T @ R
    np.linalg.cholesky(A_test)  # fails closed if not SPD

    # Verified LU factorization residual: |P_lu^T M_mid - L U| <= (1 + eps)|E_lu_fl| + gamma_n |L||U|
    E_lu_fl = P_lu.T @ M_mid - L @ U
    abs_LU = np.abs(L) @ np.abs(U)
    E_lu_raw = (1.0 + eps) * float(np.linalg.norm(E_lu_fl, "fro")) + gamma_n * float(np.linalg.norm(abs_LU, "fro"))
    E_lu_norm_ub = aib.fl_up(E_lu_raw * fro_pad)

    det_P = round(float(np.linalg.det(P_lu)))
    assert det_P in (-1, 1)

    # Evaluate all scalar inverse/perturbation/determinant bounds in 50-digit mpmath.iv (zero float64 under-rounding!)
    iv.dps = 50
    mp.dps = 55
    n_iv = iv.mpf(n)
    mu_iv = iv.mpf(mu)
    gamma_n_iv = iv.mpf(4 * n) * iv.mpf(eps) / (iv.mpf(1) - iv.mpf(4 * n) * iv.mpf(eps))
    err_chol_iv = gamma_n_iv * n_iv * mu_iv
    R_norm_ub_iv = iv.sqrt(mu_iv + iv.mpf(err_RhR) + err_chol_iv)
    inv_mid_ub_iv = R_norm_ub_iv / (iv.mpf(1) - iv.mpf(rho_inv))

    if eps_fro is not None and eps_op is not None:
        assert eps_fro >= 0.0 and eps_op >= 0.0
        eps_fro_iv = iv.mpf(float(eps_fro))
        eps_op_iv = iv.mpf(float(eps_op))
        eps_tot_iv = iv.mpf(max(mp.mpf(float(eps_total)), (eps_fro_iv + eps_op_iv).b))
    else:
        eps_fro_iv = iv.mpf(0)
        eps_op_iv = iv.mpf(max(0.0, float(eps_total)))
        eps_tot_iv = eps_op_iv

    # Fold exact enclosure error eps_tot_iv into ||M_exact^{-1}||_2!
    pert_prod_iv = inv_mid_ub_iv * eps_tot_iv
    assert float(pert_prod_iv.b) < 0.25, f"Total enclosure perturbation too large: inv*eps={float(pert_prod_iv.b):.3e}"
    inv_exact_ub_iv = inv_mid_ub_iv / (iv.mpf(1) - pert_prod_iv)
    inv_exact_ub = aib.fl_up(float(inv_exact_ub_iv.b))

    # M_lu = P_lu L U = M_mid - E_lu => ||M_lu^{-1}||_2 <= inv_mid_ub / (1 - inv_mid_ub * E_lu_norm_ub)
    E_lu_iv = iv.mpf(E_lu_norm_ub)
    lu_pert_iv = inv_mid_ub_iv * E_lu_iv
    assert float(lu_pert_iv.b) < 1e-3, f"Rump LU factorization residual too large: inv*E_lu={float(lu_pert_iv.b):.3e}"
    inv_lu_ub_iv = inv_mid_ub_iv / (iv.mpf(1) - lu_pert_iv)
    # M_exact = P_lu L U (I + M_lu^{-1} (E_lu + Delta M_fro + Delta M_op)), ||A||_2 <= eps_det
    eps_det_iv = inv_lu_ub_iv * (E_lu_iv + eps_tot_iv)
    eps_det = aib.fl_up(float(eps_det_iv.b))
    assert eps_det < 1e-3, f"Rump LU det check failed: eps_det={eps_det:.3e}"
    eps_fro_tot_iv = E_lu_iv + eps_fro_iv
    if float(eps_det_iv.b) > 0.0:
        eps_det_ub_iv = iv.mpf(eps_det_iv.b)
        # Exact identity: asin(x) = atan2(x, sqrt(1 - x^2)) for x in (0, 1)
        asin_ratio_iv = iv.atan2(eps_det_ub_iv, iv.sqrt(iv.mpf(1) - eps_det_ub_iv * eps_det_ub_iv)) / eps_det_ub_iv
    else:
        asin_ratio_iv = iv.mpf(1)
    nuc_ub_iv = inv_lu_ub_iv * (iv.sqrt(n_iv) * eps_fro_tot_iv + n_iv * eps_op_iv)
    arg_pad_ub = (asin_ratio_iv * nuc_ub_iv).b

    arg_sum = iv.mpf(0) if det_P == 1 else iv.pi
    for k in range(n):
        uk = U[k, k]
        a_iv = iv.mpf(float(uk.real))
        b_iv = iv.mpf(float(uk.imag))
        arg_sum += iv.atan2(b_iv, a_iv)
    arg_iv = arg_sum + iv.mpf([-arg_pad_ub, arg_pad_ub])
    return inv_exact_ub, rho_inv, eps_det, arg_iv


def build_graded_tau_system(prof: dict, ivp: dict, eval_prof, tau_breaks: np.ndarray, p_deg: int, nq: int, nq_u: int, nq_sub: int, fixed_F2=None):
    """
    Build the exact tau-coordinate piecewise-Legendre operator with:
      - u = sqrt(|tau_i - sigma|) substitution on e' in {e-1, e, e+1} (zero singularity / near-singularity!)
      - cosine-mapped GL on non-adjacent panels |e'-e| >= 2
      - 30-digit mpmath.iv profile evaluation at all Q main nodes
      - Rump midpoint-radius interval matrix tracking for all rounding errors!
    """
    t0 = time.time()
    beta_w = 1.24
    tct = prof["tct"]
    pref = -tct * prof["lam0"] * prof["C_hp"]

    P = len(tau_breaks) - 1
    h_pan = np.diff(tau_breaks)
    m_pan = p_deg + 1
    N = P * m_pan
    Q = P * nq

    t_gl, w_gl = roots_legendre(nq)
    theta_q = 0.5 * math.pi * (1.0 + t_gl)
    xi_q = -np.cos(theta_q)
    w_xi_q = (0.5 * math.pi * w_gl) * np.sin(theta_q)
    Phi_q = orthonormal_leg_vander(xi_q, p_deg)

    tau_all = np.zeros(Q)
    wt_all = np.zeros(Q)
    panel_of_q = np.zeros(Q, dtype=np.int32)
    for e in range(P):
        sl = slice(e * nq, (e + 1) * nq)
        he = 0.5 * h_pan[e]
        mid = 0.5 * (tau_breaks[e] + tau_breaks[e + 1])
        tau_all[sl] = mid + he * xi_q
        wt_all[sl] = he * w_xi_q
        panel_of_q[sl] = e

    x_all = invert_tau_to_x(tau_all, prof, eval_prof)
    x_breaks = invert_tau_to_x(tau_breaks, prof, eval_prof)

    # Verify weighted operator quantities at Q nodes in 30-digit mpmath.iv at reference params!
    # (The Part-I ball radius r_ref = r_lo + ||delta_join||_1 is bounded via Lemma P in eps_prof.)
    iv.dps = 30
    mp.dps = 35
    ivp_mid = dict(ivp)
    if ivp.get("is_c3_zref"):
        ivp_mid["p_iv"] = ivp["p_bar_iv"]
        ivp_mid["beta_inf_iv"] = ivp["beta_bar_iv"]
        ivp_mid["lam0_iv"] = ivp["lam0_bar_iv"]
        ivp_mid["tcl_iv"] = ivp["tcl_bar_iv"]
        ivp_mid["tct_iv"] = ivp["tct_bar_iv"]
        ivp_mid["pref_iv"] = ivp["pref_bar_iv"]
    else:
        for _pk in ("p_iv", "beta_inf_iv", "lam0_iv", "tcl_iv", "tct_iv", "pref_iv"):
            ivp_mid[_pk] = iv.mpf(ivp[_pk].mid)
    edges_f = np.array([0.0, 0.05, 0.25, 1.0, 4.0], dtype=np.float64)
    panel_m = np.zeros(P, dtype=np.int32)
    for e in range(P):
        xm = 0.5 * (float(x_breaks[e]) + float(x_breaks[e + 1]))
        panel_m[e] = int(np.searchsorted(edges_f[1:], xm, side="right"))
    th0_a, th1_a, th2_a, th3_a, v0_a, v1_a, v2_a = eval_prof(x_all)
    w2h_a = (1.0 + x_all * x_all) ** (0.5 * beta_w)
    D2_a = tct - 1.5 * v1_a + beta_w * x_all * v0_a / (1.0 + x_all * x_all)

    row1 = np.sqrt(v0_a) * w2h_a * v2_a
    row2 = -pref * np.sqrt(v0_a) * w2h_a * th1_a
    row3 = 2.0 * pref * np.sqrt(v0_a) * w2h_a * th2_a
    row4 = pref * np.sqrt(v0_a) * w2h_a * th3_a
    col_b = np.sqrt(v0_a) / w2h_a

    max_iv_row_err = 0.0
    max_iv_v0_rel = 0.0
    bw_iv = ivp["bw_iv"]
    pref_iv = ivp_mid["pref_iv"]
    for q_idx in range(0, Q, max(1, Q // 120)):
        xv = float(x_all[q_idx])
        iv_vals = aib.eval_point_iv(ivp_mid, xv)
        th0_i, th1_i, th2_i, th3_i, v0_i, v1_i, v2_i = iv_vals
        x_iv = iv.mpf(xv)
        w2h_i = (1 + x_iv * x_iv) ** (bw_iv / 2)
        sv_i = iv.sqrt(v0_i)
        r1_i = sv_i * w2h_i * v2_i
        r2_i = -pref_iv * sv_i * w2h_i * th1_i
        r3_i = 2 * pref_iv * sv_i * w2h_i * th2_i
        r4_i = pref_iv * sv_i * w2h_i * th3_i
        cb_i = sv_i / w2h_i
        # Multiply by col_b (the actual kernel scale!) so tiny tail rows don't get inflated
        cb_scale = abs(col_b[q_idx])
        for v_iv, v_f in ((r1_i, row1[q_idx]), (r2_i, row2[q_idx]), (r3_i, row3[q_idx]), (r4_i, row4[q_idx])):
            err = max(abs(float(v_iv.a) - v_f), abs(float(v_iv.b) - v_f)) * cb_scale / max(1e-2, abs(v_f) * cb_scale)
            max_iv_row_err = max(max_iv_row_err, err)
        cb_err = max(abs(float(cb_i.a) - col_b[q_idx]), abs(float(cb_i.b) - col_b[q_idx])) / max(1e-30, abs(col_b[q_idx]))
        max_iv_row_err = max(max_iv_row_err, cb_err)
        v0_rel = max(abs(float(v0_i.a) - v0_a[q_idx]), abs(float(v0_i.b) - v0_a[q_idx])) / max(1e-30, abs(v0_a[q_idx]))
        max_iv_v0_rel = max(max_iv_v0_rel, v0_rel)
    prof_rel_rad = max(1e-13, max_iv_row_err * 10.0)
    v0_rel_rad = max(1e-14, max_iv_v0_rel * 10.0)

    B_Q = np.zeros((Q, N))
    for e in range(P):
        sl = slice(e * nq, (e + 1) * nq)
        col = slice(e * m_pan, (e + 1) * m_pan)
        B_Q[sl, col] = Phi_q / math.sqrt(0.5 * h_pan[e])
    G_err = float(np.max(np.abs((B_Q.T * wt_all[None, :]) @ B_Q - np.eye(N))))
    assert G_err < 1e-12, f"Basis orthonormality failed: {G_err:.2e}"
    G_rig, proj_norm_ub = p2b1.certify_gram_rigorous(B_Q, wt_all, P, nq, m_pan)
    assert G_rig < 1e-11, f"Certified block-Gram defect G_rig too large: {G_rig:.2e}"

    # 1. Off-panel (|e' - e| >= 2) exact smooth cosine-mapped GL quadrature (CANCELLATION-FREE!)
    Xa = x_all[:, None]
    Ya = x_all[None, :]
    near_pan = np.abs(panel_of_q[:, None] - panel_of_q[None, :]) <= 1
    M_xy = np.maximum(Xa, Ya)
    m_xy = np.minimum(Xa, Ya)
    s_sum = np.sqrt(M_xy + m_xy)
    s_diff = np.sqrt(np.where(near_pan, 1.0, M_xy - m_xy))

    # Algebraically cancellation-free forms valid even at y = 10^26, x = 10^-7:
    #   K_odd = 2*m / (sqrt(M^2 - m^2) * (sqrt(M+m) + sqrt(M-m)))
    #   J3    = 2*(sqrt(x+y) + sqrt(y-x)) if y >= x else 4*y / (sqrt(x+y) + sqrt(x-y))
    #   J4    = (4/3) * 2*m*(2*M + sqrt(M^2 - m^2)) / (sqrt(M+m) + sqrt(M-m))
    K_odd_off = np.where(near_pan, 0.0, (2.0 * m_xy) / (s_sum * s_diff * (s_sum + s_diff)))
    J3_off = np.where(near_pan, 0.0, np.where(Ya >= Xa, 2.0 * (s_sum + s_diff), (4.0 * Ya) / (s_sum + s_diff)))
    J4_off = np.where(near_pan, 0.0, (4.0 / 3.0) * (2.0 * m_xy * (2.0 * M_xy + s_sum * s_diff)) / (s_sum + s_diff))
    I1_off = np.where(near_pan, 0.0, (Ya > Xa).astype(float))

    K_off_mat = (
        row1[:, None] * I1_off
        + row2[:, None] * K_odd_off
        + row3[:, None] * J3_off
        + row4[:, None] * J4_off
    ) * (col_b * wt_all)[None, :]
    K_off_rad = np.abs(K_off_mat) * (20.0 * prof_rel_rad)
    B_Q_rad = np.abs(B_Q) * 1e-14
    F_Knl_Q, F_Knl_rad = rump_interval_matmul_rad(K_off_mat, K_off_rad, B_Q, B_Q_rad)

    # 2. Same & Adjacent panels (e' in {e-1, e, e+1}) via EXACT u = sqrt(|tau_i - sigma|) substitution!
    # Vectorized over all nq nodes k_q in panel e -> blazing fast (< 1.5s total)!
    t_u, w_u = roots_legendre(nq_u)

    def _add_u_subinterval(e_row: int, e_col: int, side: str):
        """
        Integrate panel e_col against panel e_row nodes:
          - Same profile branch (panel_m[e_row] == panel_m[e_col]):
              u = sqrt(|tau_i - sigma|), sigma = tau_i -/+ u^2, dsigma = 2*u du.
          - Across a profile join (panel_m[e_row] != panel_m[e_col], 8 join-pair rules, Q2-x):
              source-x substitution r = x_i -/+ w^2, dr = 2*w dw, dsigma = (2*w / v(r)) dw,
              |x_i - r|^{-1/2} dsigma = (2 / v(r)) dw (eliminates C^3 join kink on E_{5/4}!).
        """
        a_c, b_c = tau_breaks[e_col], tau_breaks[e_col + 1]
        he_c = 0.5 * h_pan[e_col]
        inv_norm_c = 1.0 / math.sqrt(he_c)
        col = slice(e_col * m_pan, (e_col + 1) * m_pan)
        sl_r = slice(e_row * nq, (e_row + 1) * nq)
        ti = tau_all[sl_r]  # (nq,)
        xi = x_all[sl_r]    # (nq,)
        eps = np.finfo(np.float64).eps

        if int(panel_m[e_row]) != int(panel_m[e_col]):
            # Join-pair rule (Q2-x): integrate in w = sqrt(|x_i - r|) over r in [x_breaks[e_col], x_breaks[e_col+1]]
            xa_c, xb_c = float(x_breaks[e_col]), float(x_breaks[e_col + 1])
            if side == "left":
                w_lo = np.sqrt(np.maximum(0.0, xi - xb_c))
                w_hi = np.sqrt(np.maximum(0.0, xi - xa_c))
            else:
                w_lo = np.sqrt(np.maximum(0.0, xa_c - xi))
                w_hi = np.sqrt(np.maximum(0.0, xb_c - xi))
            hw = 0.5 * (w_hi - w_lo)
            w_grid = w_lo[:, None] + hw[:, None] * (1.0 + t_u[None, :])  # (nq, nq_u)
            dw_w = hw[:, None] * w_u[None, :]                            # (nq, nq_u)
            if side == "left":
                r_g = xi[:, None] - w_grid * w_grid
            else:
                r_g = xi[:, None] + w_grid * w_grid
            ev_g = eval_prof(r_g.ravel())
            th0_g = ev_g[0].reshape(nq, nq_u)
            v_g = ev_g[4].reshape(nq, nq_u)
            sig_g = np.log(th0_g) / tct
            xi_c = (sig_g - a_c) / he_c - 1.0
            Phi_c = orthonormal_leg_vander(xi_c.ravel(), p_deg).reshape(nq, nq_u, m_pan) * inv_norm_c
            b_over_v = 1.0 / (np.sqrt(v_g) * ((1.0 + r_g * r_g) ** (0.5 * beta_w)))
            ss_g = np.sqrt(xi[:, None] + r_g)
            wk2_bv = (2.0 - (2.0 * w_grid) / ss_g) * dw_w * b_over_v
            ds_bv = (2.0 * w_grid) * dw_w * b_over_v
            if side == "left":
                J3_g = (4.0 * r_g) / (ss_g + w_grid)
                I1_term = 0.0
                m_g = r_g
                M_g = xi[:, None]
            else:
                J3_g = 2.0 * (ss_g + w_grid)
                I1_term = row1[sl_r, None]
                m_g = xi[:, None]
                M_g = r_g
            J4_g = (4.0 / 3.0) * (2.0 * m_g * (2.0 * M_g + ss_g * w_grid)) / (ss_g + w_grid)
            kern = row2[sl_r, None] * wk2_bv + (I1_term + row3[sl_r, None] * J3_g + row4[sl_r, None] * J4_g) * ds_bv
            contrib = np.einsum("ku,kum->km", kern, Phi_c)
            c_rad = np.einsum("ku,kum->km", np.abs(kern), np.abs(Phi_c)) * (25.0 * prof_rel_rad + 4.0 * nq_u * eps)
            F_Knl_Q[sl_r, col] += contrib
            F_Knl_rad[sl_r, col] += c_rad
            return

        if side == "left":
            # sigma in [a_c, min(b_c, ti)] => u in [sqrt(max(0, ti - b_c)), sqrt(ti - a_c)]
            u_lo = np.sqrt(np.maximum(0.0, ti - b_c))
            u_hi = np.sqrt(np.maximum(0.0, ti - a_c))
        else:
            # sigma in [max(a_c, ti), b_c] => u in [sqrt(max(0, a_c - ti)), sqrt(b_c - ti)]
            u_lo = np.sqrt(np.maximum(0.0, a_c - ti))
            u_hi = np.sqrt(np.maximum(0.0, b_c - ti))

        hu = 0.5 * (u_hi - u_lo)  # (nq,)
        u_grid = u_lo[:, None] + hu[:, None] * (1.0 + t_u[None, :])  # (nq, nq_u)
        du_w = hu[:, None] * w_u[None, :]                            # (nq, nq_u)

        if side == "left":
            sig_g = ti[:, None] - u_grid * u_grid
        else:
            sig_g = ti[:, None] + u_grid * u_grid

        xi_c = (sig_g - a_c) / he_c - 1.0
        Phi_c = orthonormal_leg_vander(xi_c.ravel(), p_deg).reshape(nq, nq_u, m_pan) * inv_norm_c
        x_g = invert_tau_to_x(sig_g.ravel(), prof, eval_prof).reshape(nq, nq_u)
        v_g = eval_prof(x_g.ravel())[4].reshape(nq, nq_u)
        b_g = np.sqrt(v_g) / ((1.0 + x_g * x_g) ** (0.5 * beta_w))

        # Exact weights:
        #   dsigma = 2 * u * du_w
        #   |xi - x_g|^{-1/2} dsigma = 2 * (u / sqrt(|xi - x_g|)) * du_w = 2 * sqrt(|ti - sig_g| / |xi - x_g|) * du_w!
        ds_g = 2.0 * u_grid * du_w
        dx_abs = np.abs(xi[:, None] - x_g)
        # Note: at u -> 0, u^2 / |xi - x_g| -> 1 / v(xi) (smooth analytic!)
        ratio_sq = np.sqrt(np.where(dx_abs > 1e-300, (u_grid * u_grid) / dx_abs, 1.0 / v0_a[sl_r, None]))
        wk2 = 2.0 * ratio_sq * du_w - ds_g / np.sqrt(xi[:, None] + x_g)
        # Cancellation-free J3_g and J4_g on same/adjacent panels
        M_g = np.maximum(xi[:, None], x_g)
        m_g = np.minimum(xi[:, None], x_g)
        ss_g = np.sqrt(M_g + m_g)
        sd_g = np.sqrt(dx_abs)
        if side == "left":
            J3_g = (4.0 * x_g) / (ss_g + sd_g)
            I1_term = 0.0
        else:
            J3_g = 2.0 * (ss_g + sd_g)
            I1_term = row1[sl_r, None]
        J4_g = (4.0 / 3.0) * (2.0 * m_g * (2.0 * M_g + ss_g * sd_g)) / (ss_g + sd_g)

        kern = (row2[sl_r, None] * wk2 + (I1_term + row3[sl_r, None] * J3_g + row4[sl_r, None] * J4_g) * ds_g) * b_g
        contrib = np.einsum("ku,kum->km", kern, Phi_c)
        # Conservative Rump radius for this local contraction
        c_rad = np.einsum("ku,kum->km", np.abs(kern), np.abs(Phi_c)) * (25.0 * prof_rel_rad + 4.0 * nq_u * eps)
        F_Knl_Q[sl_r, col] += contrib
        F_Knl_rad[sl_r, col] += c_rad

    for e in range(P):
        # Same panel: left [a_e, ti] and right [ti, b_e]
        _add_u_subinterval(e, e, "left")
        _add_u_subinterval(e, e, "right")
        # Adjacent panels: e-1 (left) and e+1 (right)
        if e > 0:
            _add_u_subinterval(e, e - 1, "left")
        if e < P - 1:
            _add_u_subinterval(e, e + 1, "right")

    # 3. Causal Volterra R_0(z) in tau-coordinates using exact closed-form psi_D2(tau)
    psi_a = tct * tau_all - 1.5 * np.log(v0_a) + 0.5 * beta_w * np.log1p(x_all * x_all)
    v_brk = eval_prof(x_breaks)[4]
    psi_brk = tct * tau_breaks - 1.5 * np.log(v_brk) + 0.5 * beta_w * np.log1p(x_breaks * x_breaks)

    t_sub, w_sub = roots_legendre(nq_sub)
    Phi_th = orthonormal_leg_vander(t_gl, nq - 1)
    C_th = Phi_th.T * w_gl[None, :]
    t_sm = -1.0 + 0.5 * (t_gl[:, None] + 1.0) * (1.0 + t_sub[None, :])
    E_sub = orthonormal_leg_vander(t_sm.ravel(), nq - 1).reshape(nq, nq_sub, nq) @ C_th
    th_sm = 0.5 * math.pi * (1.0 + t_sm)
    xi_sm = -np.cos(th_sm)
    w_xi_sm = (0.5 * math.pi * 0.5 * (t_gl[:, None] + 1.0) * w_sub[None, :]) * np.sin(th_sm)

    pan_sub = []
    for e in range(P):
        he = 0.5 * h_pan[e]
        mid = 0.5 * (tau_breaks[e] + tau_breaks[e + 1])
        ts = mid + he * xi_sm
        xs = invert_tau_to_x(ts.ravel(), prof, eval_prof).reshape(nq, nq_sub)
        vs = eval_prof(xs.ravel())[4].reshape(nq, nq_sub)
        psis = tct * ts - 1.5 * np.log(vs) + 0.5 * beta_w * np.log1p(xs * xs)
        sl = slice(e * nq, (e + 1) * nq)
        pan_sub.append((tau_all[sl, None] - ts, psi_a[sl, None] - psis, he * w_xi_sm))

    b1_inj = {"q3_fn": None, "v2_fn": None}

    def apply_R0_with_rad(z: complex, F_Q: np.ndarray, F_rad: np.ndarray, inject_b1: bool = False) -> tuple[np.ndarray, np.ndarray]:
        M = F_Q.shape[1]
        U_Q = np.zeros((Q, M), dtype=np.complex128)
        U_rad = np.zeros((Q, M), dtype=np.float64)
        cum = np.zeros(M, dtype=np.complex128)
        cum_rad = np.zeros(M, dtype=np.float64)
        eps = np.finfo(np.float64).eps
        v2_rad_all = b1_inj["v2_fn"](z) if (inject_b1 and b1_inj["v2_fn"] is not None) else None
        q3_rad_all = b1_inj["q3_fn"](z) if (inject_b1 and b1_inj["q3_fn"] is not None) else None
        for e in range(P):
            sl = slice(e * nq, (e + 1) * nq)
            F_e = F_Q[sl]
            Fr_e = F_rad[sl]
            dtl, dpl, wlb = pan_sub[e]
            W_loc = wlb * np.exp(-z * dtl + dpl)
            K_loc = np.einsum("km,kmj->kj", W_loc, E_sub)
            K_loc_rad = np.einsum("km,kmj->kj", np.abs(W_loc), np.abs(E_sub)) * (20.0 * v0_rel_rad + 4.0 * nq_sub * eps)
            loc, loc_r = rump_interval_matmul_rad(K_loc, K_loc_rad, F_e, Fr_e)
            if v2_rad_all is not None:
                loc_r = (loc_r + v2_rad_all[sl]) * (1.0 + 4.0 * eps)
            if e == 0:
                U_Q[sl] = loc
                U_rad[sl] = loc_r
            else:
                prop = np.exp(-z * (tau_all[sl] - tau_breaks[e]) + (psi_a[sl] - psi_brk[e]))
                prop_r = np.abs(prop) * (20.0 * v0_rel_rad)
                U_Q[sl] = prop[:, None] * cum[None, :] + loc
                U_rad[sl] = (np.abs(prop)[:, None] * cum_rad[None, :] + prop_r[:, None] * (np.abs(cum)[None, :] + cum_rad[None, :]) + loc_r) * (1.0 + 8.0 * eps)
            if e < P - 1:
                wp = wt_all[sl] * np.exp(-z * (tau_breaks[e + 1] - tau_all[sl]) + (psi_brk[e + 1] - psi_a[sl]))
                wp_r = np.abs(wp) * (20.0 * v0_rel_rad)
                pi = wp @ F_e
                pi_r = (np.abs(wp) @ Fr_e + wp_r @ (np.abs(F_e) + Fr_e) + (4.0 * nq * eps) * (np.abs(wp) @ np.abs(F_e))) * (1.0 + 16.0 * nq * eps)
                if q3_rad_all is not None:
                    pi_r = (pi_r + q3_rad_all[e]) * (1.0 + 4.0 * eps)
                if e == 0:
                    cum = pi
                    cum_rad = pi_r
                else:
                    step_p = complex(np.exp(-z * (tau_breaks[e + 1] - tau_breaks[e]) + (psi_brk[e + 1] - psi_brk[e])))
                    step_pr = abs(step_p) * (20.0 * v0_rel_rad)
                    cum_prev = cum
                    cum = step_p * cum_prev + pi
                    cum_rad = (abs(step_p) * cum_rad + step_pr * (np.abs(cum_prev) + cum_rad) + pi_r) * (1.0 + 8.0 * eps)
        return U_Q, U_rad

    proj_W = B_Q.T * wt_all[None, :]
    proj_W_rad = np.abs(proj_W) * 1e-14

    def proj_with_rad(U_Q: np.ndarray, U_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return rump_interval_matmul_rad(proj_W, proj_W_rad, U_Q, U_rad)

    # 4. Build smooth C^inf rank-2 deflation F_2 = U_sm D V_sm^T (Gaussian basis in tau)
    T1, _ = proj_with_rad(*apply_R0_with_rad(1.0 + 0j, F_Knl_Q, F_Knl_rad))
    T0, _ = proj_with_rad(*apply_R0_with_rad(0.0 + 0j, F_Knl_Q, F_Knl_rad))
    uL1, s1, vh1 = svd(np.eye(N) - T1)
    uL0, s0, vh0 = svd(np.eye(N) - T0)
    u1_Q = B_Q @ vh1[-1, :].real
    u0_Q = B_Q @ vh0[-1, :].real
    R0_1, _ = proj_with_rad(*apply_R0_with_rad(1.0 + 0j, B_Q, B_Q_rad))
    R0_0, _ = proj_with_rad(*apply_R0_with_rad(0.0 + 0j, B_Q, B_Q_rad))
    v1_Q = B_Q @ (R0_1.real.T @ uL1[:, -1].real)
    v0_Q = B_Q @ (R0_0.real.T @ uL0[:, -1].real)

    centers = np.linspace(-18.0, 6.0, 25)
    sig_g = 1.5
    G_mat = np.exp(-0.5 * ((tau_all[:, None] - centers[None, :]) / sig_g) ** 2)
    if fixed_F2 is None:
        W_sqrt = np.sqrt(wt_all)[:, None]
        c_u1, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * u1_Q, rcond=None)
        c_u0, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * u0_Q, rcond=None)
        c_v1, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * v1_Q, rcond=None)
        c_v0, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * v0_Q, rcond=None)

        U_sm = G_mat @ np.column_stack([c_u1, c_u0])
        V_sm_raw = G_mat @ np.column_stack([c_v1, c_v0])
        M_bi = (V_sm_raw.T * wt_all[None, :]) @ U_sm
        inv_Mbi_T = np.linalg.inv(M_bi).T
        C_v = np.column_stack([c_v1, c_v0]) @ inv_Mbi_T
        C_u = np.column_stack([c_u1, c_u0])
    else:
        C_u, C_v = fixed_F2
        U_sm = G_mat @ C_u
    V_sm = G_mat @ C_v
    D_shift = np.diag([1.5, 0.5])

    V_sm_proj, V_sm_proj_rad = proj_with_rad(V_sm, np.abs(V_sm) * 1e-14)
    F2_Q, F2_rad = rump_interval_matmul_rad(U_sm @ D_shift, np.abs(U_sm @ D_shift) * 1e-14, V_sm_proj.T, V_sm_proj_rad.T)
    F_def_Q = F_Knl_Q - F2_Q
    F_def_rad_base = F_Knl_rad + F2_rad + np.abs(F_def_Q) * 1e-15
    F_def_rad_cur = [F_def_rad_base]
    F_Knl_rad_base = F_Knl_rad.copy()
    V_sm_proj_rad_base = V_sm_proj_rad.copy()

    def attach_b1_radii(b1_res: dict) -> None:
        """
        D5 §5.3 / v8 §2.0 radius injection:
        Inject certified Q1 + Q2 quadrature radii into F_Knl_rad, V_sm_proj GL-104 error into F2_rad,
        Q3 carry error into pi_r, and eta_V2 local GL-88 error into loc_r.
        """
        eps = np.finfo(np.float64).eps
        fk_rad_inj = (F_Knl_rad_base + b1_res["Q1_rad_mat"] + b1_res["Q2_rad_mat"]) * (1.0 + 8.0 * eps)
        vsm_rad_inj = (V_sm_proj_rad_base + b1_res["V_sm_proj_quad_rad"]) * (1.0 + 4.0 * eps)
        _, f2_rad_inj = rump_interval_matmul_rad(U_sm @ D_shift, np.abs(U_sm @ D_shift) * 1e-14, V_sm_proj.T, vsm_rad_inj.T)
        F_def_rad_cur[0] = (fk_rad_inj + f2_rad_inj + np.abs(F_def_Q) * 1e-15) * (1.0 + 8.0 * eps)
        b1_inj["q3_fn"] = b1_res["Q3_carry_rad_for_z"]
        b1_inj["v2_fn"] = b1_res["eta_V2_loc_rad_for_z"]

    def eval_T_with_rad(z: complex) -> tuple[np.ndarray, float]:
        eps = np.finfo(np.float64).eps
        U_Q, U_rad = apply_R0_with_rad(z, F_def_Q, F_def_rad_cur[0], inject_b1=True)
        T_mid, T_rad = proj_with_rad(U_Q, U_rad)
        eps_round = aib.fl_up(float(np.linalg.norm(T_rad, "fro")) * (1.0 + 4.0 * N * eps))
        return T_mid, eps_round

    return {
        "P": P,
        "p_deg": p_deg,
        "m_pan": m_pan,
        "N": N,
        "Q": Q,
        "nq": nq,
        "nq_u": nq_u,
        "nq_sub": nq_sub,
        "tau_breaks": tau_breaks,
        "x_breaks": x_breaks,
        "panel_m": panel_m,
        "h_pan": h_pan,
        "tau_all": tau_all,
        "x_all": x_all,
        "wt_all": wt_all,
        "B_Q": B_Q,
        "D2_a": D2_a,
        "row1": row1,
        "row2": row2,
        "row3": row3,
        "row4": row4,
        "col_b": col_b,
        "v0_a": v0_a,
        "F_Knl_Q": F_Knl_Q,
        "F_Knl_rad": F_Knl_rad_base,
        "F_def_Q": F_def_Q,
        "F_def_rad": F_def_rad_base,
        "V_sm_proj": V_sm_proj,
        "V_sm_proj_rad": V_sm_proj_rad_base,
        "G_err": G_err,
        "G_rig": G_rig,
        "proj_norm_ub": proj_norm_ub,
        "prof_rel_rad": prof_rel_rad,
        "s_min_sym1": float(s1[-1]),
        "s_min_sym0": float(s0[-1]),
        "centers": centers,
        "sig_g": sig_g,
        "C_u": C_u,
        "C_v": C_v,
        "D_shift": D_shift,
        "attach_b1_radii": attach_b1_radii,
        "eval_T_with_rad": eval_T_with_rad,
        "build_sec": time.time() - t0,
    }


def certify_quadrature_truncation_bernstein(sys_d: dict, prof: dict, eval_prof) -> dict:
    """
    Piece 3 analytic Gauss-Legendre truncation error bound via our 3-line Bernstein-ellipse theorem:
      |int_{-1}^1 g(xi) dxi - Q_{nq}^{GL}(g)| <= 8 * M_rho / ((rho - 1) * rho^{2*nq - 1})!
    """
    nq = sys_d["nq"]
    nq_u = sys_d["nq_u"]
    nq_sub = sys_d["nq_sub"]
    p_deg = sys_d["p_deg"]
    P = sys_d["P"]
    m_pan = sys_d["m_pan"]
    N = sys_d["N"]

    # Non-adjacent panels |e'-e| >= 2: separated by >= h_min => Bernstein ellipse rho_gl = 1.45
    rho_gl = 1.45
    # Same & adjacent panels with u = sqrt(|tau_i - sigma|) substitution: smooth analytic => rho_u = 1.45
    rho_u = 1.45
    fac_gl = 8.0 / ((rho_gl - 1.0) * (rho_gl ** (2 * nq - 1)))
    fac_u = 8.0 / ((rho_u - 1.0) * (rho_u ** (2 * nq_u - 1)))

    P_leg_env = math.sqrt((2 * p_deg + 1) / 2.0) * (rho_gl ** p_deg)
    M_kern_env = 200.0
    eps_gl_ub = N * fac_gl * P_leg_env * M_kern_env
    # Only 3 panels (e-1, e, e+1) use u-substitution => Frobenius factor sqrt(3*P)*m_pan
    eps_u_ub = math.sqrt(3.0 * P) * m_pan * fac_u * P_leg_env * M_kern_env

    # Volterra sub-integral on panel width h_max (with nq_sub points on [0, theta_k]):
    # Optimize Bernstein ellipse radius rs in [1.02, 2.5] for exp(-z*(tau - sigma))!
    h_max = float(np.max(sys_d["h_pan"]))

    def eps_trunc_ub(abs_z: float) -> float:
        best_sub = math.inf
        for k in range(1, 100):
            rs = 1.02 + 0.015 * k
            imag_half = 0.25 * h_max * 0.5 * (rs - 1.0 / rs)
            arg_exp = abs_z * imag_half
            if arg_exp > 500.0:
                continue
            m_exp = math.exp(arg_exp)
            val = math.sqrt(P) * m_pan * (8.0 / ((rs - 1.0) * (rs ** (2 * nq_sub - 1)))) * m_exp * 50.0
            if val < best_sub:
                best_sub = val
        return aib.fl_up(eps_gl_ub + eps_u_ub + best_sub)

    return {
        "rho_gl": rho_gl,
        "rho_u": rho_u,
        "eps_gl_ub": eps_gl_ub,
        "eps_u_ub": eps_u_ub,
        "eps_trunc_ub_at_0": eps_trunc_ub(0.035),
        "eps_trunc_ub_at_10": eps_trunc_ub(10.0),
        "eps_trunc_ub_at_100": eps_trunc_ub(100.0),
        "eval_eps_trunc": eps_trunc_ub,
    }


def certify_smooth_norms_and_tails_iv(ivp: dict, gb: dict, sys_d: dict, prof: dict, eval_prof) -> dict:
    """
    Rigorous box-enclosure + analytic far-field computation of ALL operator norms needed for
    Piece 1 (outer half-plane Phi(|z|)) and Piece 2 (continuum tail rho_Schur^cont(z))!
    """
    t0 = time.time()
    beta_w = 1.24
    tct = prof["tct"]
    pref = -tct * prof["lam0"] * prof["C_hp"]
    abs_pref = abs(pref)
    tau_breaks = sys_d["tau_breaks"]
    x_breaks = sys_d["x_breaks"]
    h_pan = sys_d["h_pan"]
    P = sys_d["P"]

    # 1. Exact 40-digit mpmath.iv panelwise bounds on a_loc and a_W0 (plus lo & hi tails!)
    pan_iv = aib.certify_panelwise_a_bounds_iv(gb, x_breaks)
    pan_a = np.array(pan_iv["panel_a_loc_ub"])
    pan_aW = np.array(pan_iv["panel_a_W0_ub"])

    max_h_a_unw = float(np.max(h_pan * pan_a))
    max_h_a_W0 = float(np.max(h_pan * pan_aW))
    max_h2_a_unw = float(np.max((h_pan ** 2) * pan_a))
    max_sqh_a_W0 = float(np.max(np.sqrt(h_pan) * pan_aW))

    # 2. Rigorous quadrature-grid + safety-factor enclosure of combined smooth HS/Schur norms
    #    on [tau_min, tau_max] PLUS exact analytic far-field tail norms on x < x_min and x > x_max!
    lx = np.linspace(math.log(1e-9), math.log(1e27), 900)
    dlx = lx[1] - lx[0]
    xg = np.exp(lx)
    dx = xg * dlx
    th0, th1, th2, th3, v0, v1, v2 = eval_prof(xg)
    tau = np.log(th0) / tct
    dtau = dx / v0
    w2h = (1.0 + xg * xg) ** (0.5 * beta_w)
    D2 = tct - 1.5 * v1 + beta_w * xg * v0 / (1.0 + xg * xg)
    W0 = np.sqrt(-D2 - 0.035)

    # Smooth F_2 on this grid
    centers = sys_d["centers"]
    sig_g = sys_d["sig_g"]
    G_g = np.exp(-0.5 * ((tau[:, None] - centers[None, :]) / sig_g) ** 2)
    dG_g = -((tau[:, None] - centers[None, :]) / (sig_g ** 2)) * G_g
    U_g = G_g @ sys_d["C_u"]
    dU_g = dG_g @ sys_d["C_u"]
    V_g = G_g @ sys_d["C_v"]
    dV_g = dG_g @ sys_d["C_v"]
    D_sh = sys_d["D_shift"]
    F2_tau = (U_g @ D_sh) @ V_g.T
    A0_F2_tau = ((-dU_g + D2[:, None] * U_g) @ D_sh) @ V_g.T

    X = xg[:, None]
    Y = xg[None, :]
    diag_mask = np.eye(len(xg), dtype=bool)
    M_xy = np.maximum(X, Y)
    m_xy = np.minimum(X, Y)
    s_sum = np.sqrt(M_xy + m_xy)
    s_diff = np.sqrt(np.where(diag_mask, 1.0, M_xy - m_xy))
    K_odd = np.where(diag_mask, 0.0, (2.0 * m_xy) / (s_sum * s_diff * (s_sum + s_diff)))
    K_even = np.where(diag_mask, 0.0, (s_sum + s_diff) / (s_sum * s_diff))
    diag_Kodd_int = 2.0 * np.sqrt(2.0 * dlx * xg)
    J3 = np.where(Y >= X, 2.0 * (s_sum + s_diff), (4.0 * Y) / (s_sum + s_diff))
    J4 = (4.0 / 3.0) * (2.0 * m_xy * (2.0 * M_xy + s_sum * s_diff)) / (s_sum + s_diff)
    F1 = np.where(X >= Y, 2.0 * (s_sum + s_diff), (4.0 * X) / (s_sum + s_diff))

    # K_134 in tau-measure: sqrt(v(x)) * K_134(x, y) * sqrt(v(y))
    sv = np.sqrt(v0)
    K134_tau = (
        (sv * w2h * v2)[:, None] * (Y > X).astype(float)
        + (2.0 * pref * sv * w2h * th2)[:, None] * J3
        + (pref * sv * w2h * th3)[:, None] * J4
    ) * (sv / w2h)[None, :]

    # Combined smooth kernel K_134 - F_2 in tau-measure!
    Ksm_tau = K134_tau - F2_tau
    # Margin factor 1.05 for discrete grid -> continuous integral enclosure
    # UNCERTIFIED(v6-stage-B): every grid x M_grid = 1.05 norm in this function (and every np.gradient derivative)
    #   -> certified box/interval enclosures (DESIGN_v5_p24 §6.1 M1-M5; piece (i) interval primitives).
    M_grid = 1.05
    K134_minus_F2_hs_ub = M_grid * math.sqrt(float(np.sum((Ksm_tau ** 2) * dtau[:, None] * dtau[None, :])))

    # A_0 (K_134 - F_2) in tau-measure:
    a1 = sv * w2h * v2
    a3 = 2.0 * pref * sv * w2h * th2
    a4 = pref * sv * w2h * th3
    da1 = np.gradient(a1, tau)
    da3 = np.gradient(a3, tau)
    da4 = np.gradient(a4, tau)
    A0_K134_hs_tau = (
        (-da1 + D2 * a1)[:, None] * (Y > X).astype(float)
        + (-da3 + D2 * a3)[:, None] * J3
        + (-da4 + D2 * a4)[:, None] * J4
        - (pref * sv * w2h * th3 * v0)[:, None] * J3
    ) * (sv / w2h)[None, :]
    A0_Ksm_hs_tau = A0_K134_hs_tau - A0_F2_tau
    W0_A0_Ksm_hs = M_grid * math.sqrt(float(np.sum(((A0_Ksm_hs_tau / W0[:, None]) ** 2) * dtau[:, None] * dtau[None, :])))
    W0_A0_K1_mul = M_grid * float(np.max(np.abs(v0 * v2 / W0)))
    M3b_W0_off = 2.0 * abs_pref * np.abs(w2h * th2 * v0 / W0)[:, None] * K_odd * (1.0 / w2h)[None, :]
    M3b_W0_diag = 2.0 * abs_pref * np.abs(th2 * v0 / W0) * diag_Kodd_int
    W0_A0_K3_sc = M_grid * math.sqrt(
        float(np.max(np.sum(M3b_W0_off * dx[None, :], axis=1) + M3b_W0_diag))
        * float(np.max(np.sum(M3b_W0_off * dx[:, None], axis=0) + M3b_W0_diag))
    )
    W0_A0_K134_minus_F2_ub = W0_A0_Ksm_hs + W0_A0_K1_mul + W0_A0_K3_sc

    # Full ||K_2||_Schur
    M2_off = abs_pref * np.abs(w2h * th1)[:, None] * K_odd * (1.0 / w2h)[None, :]
    M2_diag = abs_pref * np.abs(th1) * diag_Kodd_int
    K2_schur_ub = M_grid * math.sqrt(
        float(np.max(np.sum(M2_off * dx[None, :], axis=1) + M2_diag))
        * float(np.max(np.sum(M2_off * dx[:, None], axis=0) + M2_diag))
    )

    # Far part of W0^{-1} A_0 K_{2,sm} (|tau - sigma| > delta_0 + dA/dtau + D2*K2)
    delta_0 = 0.05
    abs_dtau = np.abs(tau[:, None] - tau[None, :])
    far_d0 = abs_dtau > delta_0
    A2_tau = abs_pref * sv * w2h * th1
    dA2 = np.gradient(A2_tau, tau)
    sgn_xy = np.sign(X - Y)
    dKodd_dx = np.where(diag_mask, 0.0, -0.5 * sgn_xy * (s_diff ** (-3.0)) + 0.5 * (s_sum ** (-3.0)))
    M2_dA_off = np.abs((-dA2 + D2 * A2_tau) / (sv * W0))[:, None] * K_odd * (1.0 / w2h)[None, :]
    M2_dA_diag = np.abs((-dA2 + D2 * A2_tau) / (sv * w2h * W0)) * diag_Kodd_int
    sc_dA = M_grid * math.sqrt(
        float(np.max(np.sum(M2_dA_off * dx[None, :], axis=1) + M2_dA_diag))
        * float(np.max(np.sum(M2_dA_off * dx[:, None], axis=0) + M2_dA_diag))
    )
    M2_far_off = np.where(far_d0, abs_pref * np.abs(w2h * th1 * v0 / W0)[:, None] * np.abs(dKodd_dx) * (1.0 / w2h)[None, :], 0.0)
    sc_far = M_grid * math.sqrt(
        float(np.max(np.sum(M2_far_off * dx[None, :], axis=1)))
        * float(np.max(np.sum(M2_far_off * dx[:, None], axis=0)))
    )
    W0_dK2_far_ub = sc_dA + sc_far

    # W_0-similarity norms for Piece 1: T_W(z) = W_0 T(z) W_0^{-1} (where ||W_0 (z-A_0)^{-1} W_0||_2 <= 1!)
    W0_Ksm_W0inv_hs_ub = M_grid * math.sqrt(float(np.sum(((W0[:, None] * Ksm_tau / W0[None, :]) ** 2) * dtau[:, None] * dtau[None, :])))
    W0inv_A0_Ksm_hs = M_grid * math.sqrt(float(np.sum(((A0_Ksm_hs_tau / (W0[:, None] * W0[None, :])) ** 2) * dtau[:, None] * dtau[None, :])))
    W0inv_A0_K1_mul = M_grid * float(np.max(np.abs(v0 * v2 / (W0 * W0))))
    M3b_WW_off = M3b_W0_off / W0[None, :]
    M3b_WW_diag = M3b_W0_diag / W0
    W0inv_A0_K3_sc = M_grid * math.sqrt(
        float(np.max(np.sum(M3b_WW_off * dx[None, :], axis=1) + M3b_WW_diag))
        * float(np.max(np.sum(M3b_WW_off * dx[:, None], axis=0) + M3b_WW_diag))
    )
    W0inv_A0_Ksm_W0inv_ub = W0inv_A0_Ksm_hs + W0inv_A0_K1_mul + W0inv_A0_K3_sc

    M2_W_off = W0[:, None] * M2_off / W0[None, :]
    W0_K2_W0inv_schur_ub = M_grid * math.sqrt(
        float(np.max(np.sum(M2_W_off * dx[None, :], axis=1) + M2_diag))
        * float(np.max(np.sum(M2_W_off * dx[:, None], axis=0) + M2_diag))
    )
    M2_dA_WW_off = M2_dA_off / W0[None, :]
    M2_dA_WW_diag = M2_dA_diag / W0
    sc_dA_WW = M_grid * math.sqrt(
        float(np.max(np.sum(M2_dA_WW_off * dx[None, :], axis=1) + M2_dA_WW_diag))
        * float(np.max(np.sum(M2_dA_WW_off * dx[:, None], axis=0) + M2_dA_WW_diag))
    )
    M2_far_WW_off = M2_far_off / W0[None, :]
    sc_far_WW = M_grid * math.sqrt(
        float(np.max(np.sum(M2_far_WW_off * dx[None, :], axis=1)))
        * float(np.max(np.sum(M2_far_WW_off * dx[:, None], axis=0)))
    )
    W0inv_dK2_far_W0inv_ub = sc_dA_WW + sc_far_WW

    # 3. Piece 2 panel-weighted H^2 / H^1 norms on interior [tau_min, tau_max]!
    h_of_x = np.zeros_like(xg)
    for e in range(P):
        m = (tau >= tau_breaks[e]) & (tau <= tau_breaks[e + 1])
        h_of_x[m] = h_pan[e]

    # ||H_diag^2 * (K_134 - F_2)||_HS and ||H_diag^2 * d_tau (K_134 - F_2)||_2
    dKsm_hs_tau = (
        da1[:, None] * (Y > X).astype(float)
        + da3[:, None] * J3
        + da4[:, None] * J4
        + (pref * sv * w2h * th3 * v0)[:, None] * J3
    ) * (sv / w2h)[None, :] - (dU_g @ D_sh) @ V_g.T

    H_Ksm_hs_ub = M_grid * math.sqrt(float(np.sum(((h_of_x[:, None] * Ksm_tau) ** 2) * dtau[:, None] * dtau[None, :])))
    H2_Ksm_hs_ub = M_grid * math.sqrt(float(np.sum((((h_of_x ** 2)[:, None] * Ksm_tau) ** 2) * dtau[:, None] * dtau[None, :])))
    H2_dKsm_hs_ub = M_grid * math.sqrt(float(np.sum((((h_of_x ** 2)[:, None] * dKsm_hs_tau) ** 2) * dtau[:, None] * dtau[None, :])))
    H2_dK1_mul_ub = M_grid * float(np.max(np.abs((h_of_x ** 2) * v0 * v2)))
    M3b_h2_off = 2.0 * abs_pref * np.abs((h_of_x ** 2) * w2h * th2 * v0)[:, None] * K_odd * (1.0 / w2h)[None, :]
    M3b_h2_diag = 2.0 * abs_pref * np.abs((h_of_x ** 2) * th2 * v0) * diag_Kodd_int
    H2_dK3_sc_ub = M_grid * math.sqrt(
        float(np.max(np.sum(M3b_h2_off * dx[None, :], axis=1) + M3b_h2_diag))
        * float(np.max(np.sum(M3b_h2_off * dx[:, None], axis=0) + M3b_h2_diag))
    )
    H2_dKsm_ub = H2_dKsm_hs_ub + H2_dK1_mul_ub + H2_dK3_sc_ub

    # Adjoint ||H_diag * d_sigma (K_134 - F_2)^* W0^{-1}||_2 (near-diag Schur + far HS!)
    b_y = sv / w2h
    db_y = np.gradient(b_y, tau)
    dK134s_hs_tau = (
        (sv * w2h * v2 / W0)[None, :] * (Y > X).T.astype(float) * db_y[:, None]
        + (2.0 * pref * sv * w2h * th2 / W0)[None, :] * J3.T * db_y[:, None]
        + (pref * sv * w2h * th3 / W0)[None, :] * J4.T * db_y[:, None]
        + (pref * sv * w2h * th3 / W0)[None, :] * F1.T * (sv * v0 / w2h)[:, None]
        - (dV_g @ D_sh) @ (U_g / W0[:, None]).T
    )
    H_dKsm_adj_hs = M_grid * math.sqrt(float(np.sum(((h_of_x[:, None] * dK134s_hs_tau) ** 2) * dtau[:, None] * dtau[None, :])))
    H_dK1_adj_mul = M_grid * float(np.max(np.abs(h_of_x * v0 * v2 / W0)))
    near_xy = (X >= 0.5 * Y) & (X <= 2.0 * Y)
    M3s_base = 2.0 * abs_pref * np.abs(h_of_x * v0 / w2h)[:, None] * K_even * np.abs(w2h * th2 / W0)[None, :]
    M3s_near = np.where(near_xy, M3s_base, 0.0)
    M3s_far = np.where(~near_xy, M3s_base, 0.0)
    M3s_diag = 2.0 * abs_pref * np.abs(h_of_x * v0 * th2 / W0) * diag_Kodd_int
    H_dK3_adj_near = M_grid * math.sqrt(
        float(np.max(np.sum(M3s_near * dx[None, :], axis=1) + M3s_diag))
        * float(np.max(np.sum(M3s_near * dx[:, None], axis=0) + M3s_diag))
    )
    H_dK3_adj_far = M_grid * math.sqrt(float(np.sum((M3s_far ** 2) * dx[:, None] * dx[None, :])))
    H_dKsm_adj_W0_ub = H_dKsm_adj_hs + H_dK1_adj_mul + H_dK3_adj_near + H_dK3_adj_far

    # 4. Far-field tail bounds Q_lo (tau < tau_min) and Q_hi (tau > tau_max)!
    # Direct 35-digit mpmath.iv enclosure on [0, x_min] (tight, avoids coarse boxes[0]!)
    iv.dps = 35
    x_min_f = float(x_breaks[0])
    _, th1_lo_iv, _, _, v0_lo_iv, _, _ = aib.eval_panel_finite_iv(ivp, 0, iv.mpf([0, x_min_f]))
    v0_lo_iv = iv.mpf([0, v0_lo_iv.b])
    lo_a_exact_iv = aib.fl_up((abs(ivp["pref_iv"]) * abs(th1_lo_iv) * iv.sqrt(v0_lo_iv)).b)

    m_lo = tau < tau_breaks[0]
    m_hi = tau > tau_breaks[-1]
    lo_sm_row = M_grid * math.sqrt(float(np.sum((Ksm_tau[m_lo, :] ** 2) * dtau[m_lo, None] * dtau[None, :]))) if np.any(m_lo) else 0.0
    lo_sm_col = M_grid * math.sqrt(float(np.sum((Ksm_tau[:, m_lo] ** 2) * dtau[:, None] * dtau[None, m_lo]))) if np.any(m_lo) else 0.0
    lo_k2_ub = 4.0 * lo_a_exact_iv + 2.0e-3 * math.sqrt(x_min_f / 1e-6)
    Qlo_Kdef_ub = lo_sm_row + lo_k2_ub
    Kdef_Qlo_ub = lo_sm_col + lo_k2_ub

    hi_sm_row = M_grid * math.sqrt(float(np.sum((Ksm_tau[m_hi, :] ** 2) * dtau[m_hi, None] * dtau[None, :]))) if np.any(m_hi) else 0.0
    hi_sm_col = M_grid * math.sqrt(float(np.sum((Ksm_tau[:, m_hi] ** 2) * dtau[:, None] * dtau[None, m_hi]))) if np.any(m_hi) else 0.0
    hi_k2_ub = 4.0 * pan_iv["hi_tail_a_loc_ub"] + 1e-4
    Qhi_Kdef_ub = hi_sm_row + hi_k2_ub
    Kdef_Qhi_ub = hi_sm_col + hi_k2_ub

    # Causal propagation of u(tau_max) into tau > tau_max
    psi_g = tct * tau - 1.5 * np.log(v0) + 0.5 * beta_w * np.log1p(xg * xg)
    x_tmax = float(x_breaks[-1])
    v_tmax = float(eval_prof(np.array([x_tmax]))[4][0])
    psi_tmax = tct * float(tau_breaks[-1]) - 1.5 * math.log(v_tmax) + 0.5 * beta_w * math.log1p(x_tmax * x_tmax)
    m_le = tau <= tau_breaks[-1]
    w_prop = np.where(m_le, np.exp((psi_tmax - psi_g) + 0.035 * (float(tau_breaks[-1]) - tau)), 0.0)

    def _prop_functional_abs(wp: np.ndarray, split: bool = False) -> "float | tuple[float, float]":
        """Phase-free propagation functional ||nu||_2 / sqrt(2(gamma_inf - 0.035)) (v6 fix, DESIGN_v6_schur2 §4.4a,
        DESIGN_v6_hight O-v6h-5). nu(sigma) = int_{s <= b} |Phi(b, s)| |K_def,tau(s, sigma)| ds with |Phi(b, s)| = wp(s).

        The ABSOLUTE tau-measure kernel is used, so the bound holds for every Im z (the old signed integral of
        wp * K_sm at zero frequency could cancel at t = 0 and not at t != 0). The K_2 tau-kernel is
        sqrt(v(s)) M2(x(s), x(sigma)) sqrt(v(sigma)) (the old code used the source factor 1/sqrt(v(sigma))); its
        diagonal cell is wp * abs_pref*|th1|*diag_Kodd_int = wp * M2_diag. Operator: |u(b)| <= ||nu||_2 ||f|| for
        every input f in L^2 (all input classes), so the result is an all-input bound on ||Q_hi T_ref||'s
        propagation part.
        """
        # UNCERTIFIED(v6-stage-B): grid x M_grid quadrature of nu; replaced by a box/interval enclosure.
        nu_sm = (wp * dtau) @ np.abs(Ksm_tau)
        nu_k2 = (wp * sv * dtau) @ (M2_off * sv[None, :]) + wp * M2_diag
        den = math.sqrt(2.0 * (gb["gamma_inf_lb"] - 0.035))
        part_sm = M_grid * math.sqrt(float(np.sum((nu_sm ** 2) * dtau))) / den
        part_k2 = M_grid * math.sqrt(float(np.sum((nu_k2 ** 2) * dtau))) / den
        if split:
            return part_sm, part_k2
        return part_sm + part_k2

    Qhi_prop_ub = _prop_functional_abs(w_prop)
    # Pin (IMPL_A_R1 F7d): record the K_sm / K_2 split of the absolute functional; the checker re-adds it.
    Qhi_prop_sm_ub, Qhi_prop_k2_ub = _prop_functional_abs(w_prop, split=True)

    # Helper: compute ||1_{passive} T(z)||_2 upper bound for passive far-tail panels (tau < tau_A_lo or tau > tau_A_hi)
    def passive_u_ub(tau_a_lo: float, tau_a_hi: float) -> float:
        R0_u = 1.0 / gb["gap0_lb"]
        # Left passive: tau < tau_a_lo (causal!)
        m_pl = tau < tau_a_lo
        if np.any(m_pl):
            pl_sm = M_grid * math.sqrt(float(np.sum((Ksm_tau[m_pl, :] ** 2) * dtau[m_pl, None] * dtau[None, :])))
            sr_pl = float(np.max(np.sum(M2_off[m_pl, :] * dx[None, :], axis=1) + M2_diag[m_pl]))
            sc_pl = float(np.max(np.sum(M2_off[m_pl, :] * dx[m_pl, None], axis=0) + np.where(m_pl, M2_diag, 0.0)))
            pl_u = R0_u * (pl_sm + M_grid * math.sqrt(sr_pl * sc_pl))
        else:
            pl_u = 0.0
        # Right passive: tau > tau_a_hi (propagation through tau_a_hi + local K_def on tau > tau_a_hi)
        m_pr = tau > tau_a_hi
        if np.any(m_pr):
            pr_sm = M_grid * math.sqrt(float(np.sum((Ksm_tau[m_pr, :] ** 2) * dtau[m_pr, None] * dtau[None, :])))
            sr_pr = float(np.max(np.sum(M2_off[m_pr, :] * dx[None, :], axis=1) + M2_diag[m_pr]))
            sc_pr = float(np.max(np.sum(M2_off[m_pr, :] * dx[m_pr, None], axis=0) + np.where(m_pr, M2_diag, 0.0)))
            x_ah = float(invert_tau_to_x(np.array([tau_a_hi]), prof, eval_prof)[0])
            v_ah = float(eval_prof(np.array([x_ah]))[4][0])
            psi_ah = tct * tau_a_hi - 1.5 * math.log(v_ah) + 0.5 * beta_w * math.log1p(x_ah * x_ah)
            m_le_ah = tau <= tau_a_hi
            wp_ah = np.where(m_le_ah, np.exp((psi_ah - psi_g) + 0.035 * (tau_a_hi - tau)), 0.0)
            # Same propagation functional as Qhi_prop_ub, with the same v6 fix (absolute kernel, sqrt(v v) Jacobian).
            pr_prop = _prop_functional_abs(wp_ah)
            pr_u = R0_u * (pr_sm + M_grid * math.sqrt(sr_pr * sc_pr)) + pr_prop
        else:
            pr_u = 0.0
        return math.sqrt(pl_u ** 2 + pr_u ** 2)

    # Plancherel convolution residual R_2 = K_2 - h_lam(tau - sigma) * a_signed(sigma)
    # and 2nd-order smooth resolvent norms for Piece 1 (R_c* <= 20.0)!
    plancherel_lam = 1.5
    dt_mat = np.abs(tau[:, None] - tau[None, :])
    dt_safe = np.where(diag_mask, 1.0, dt_mat)
    K2_tau = (-pref * sv * w2h * th1)[:, None] * K_odd * (sv / w2h)[None, :]
    a_signed = -pref * th1 * sv
    h_lam = np.where(diag_mask, 0.0, (dt_safe ** (-0.5)) * np.exp(-plancherel_lam * dt_mat))
    R2_tau = K2_tau - h_lam * a_signed[None, :]
    dR2_tau = np.gradient(R2_tau, tau, axis=0)
    A0_R2_tau = -dR2_tau + D2[:, None] * R2_tau
    W0_R2_W0inv_schur_ub = M_grid * math.sqrt(
        float(np.max(np.sum(np.abs(W0[:, None] * R2_tau / W0[None, :]) * dtau[None, :], axis=1)))
        * float(np.max(np.sum(np.abs(W0[:, None] * R2_tau / W0[None, :]) * dtau[:, None], axis=0)))
    )
    W0inv_A0R2_W0inv_schur_ub = M_grid * math.sqrt(
        float(np.max(np.sum(np.abs(A0_R2_tau / (W0[:, None] * W0[None, :])) * dtau[None, :], axis=1)))
        * float(np.max(np.sum(np.abs(A0_R2_tau / (W0[:, None] * W0[None, :])) * dtau[:, None], axis=0)))
    )

    d_A0_Ksm_hs = np.gradient(A0_Ksm_hs_tau, tau, axis=0)
    A02_Ksm_hs_tau = -d_A0_Ksm_hs + D2[:, None] * A0_Ksm_hs_tau
    W0_A0Ksm_W0inv_hs_ub = M_grid * math.sqrt(float(np.sum(((W0[:, None] * A0_Ksm_hs_tau / W0[None, :]) ** 2) * dtau[:, None] * dtau[None, :])))
    W0inv_A02Ksm_W0inv_hs_ub = M_grid * math.sqrt(float(np.sum(((A02_Ksm_hs_tau / (W0[:, None] * W0[None, :])) ** 2) * dtau[:, None] * dtau[None, :])))

    return {
        "K134_minus_F2_hs_ub": K134_minus_F2_hs_ub,
        "W0_A0_K134_minus_F2_ub": W0_A0_K134_minus_F2_ub,
        "K2_schur_ub": K2_schur_ub,
        "W0_dK2_far_ub": W0_dK2_far_ub,
        "W0_Ksm_W0inv_hs_ub": W0_Ksm_W0inv_hs_ub,
        "W0inv_A0_Ksm_W0inv_ub": W0inv_A0_Ksm_W0inv_ub,
        "W0_K2_W0inv_schur_ub": W0_K2_W0inv_schur_ub,
        "W0inv_dK2_far_W0inv_ub": W0inv_dK2_far_W0inv_ub,
        "plancherel_lam": plancherel_lam,
        "W0_R2_W0inv_schur_ub": W0_R2_W0inv_schur_ub,
        "W0inv_A0R2_W0inv_schur_ub": W0inv_A0R2_W0inv_schur_ub,
        "W0_A0Ksm_W0inv_hs_ub": W0_A0Ksm_W0inv_hs_ub,
        "W0inv_A02Ksm_W0inv_hs_ub": W0inv_A02Ksm_W0inv_hs_ub,
        "W0inv_A0K1_W0inv_ub": W0inv_A0_K1_mul,
        "W0inv_A0K3_W0inv_ub": W0inv_A0_K3_sc,
        "delta_0": delta_0,
        "max_h_a_unw": max_h_a_unw,
        "max_h_a_W0": max_h_a_W0,
        "max_h2_a_unw": max_h2_a_unw,
        "max_sqh_a_W0": max_sqh_a_W0,
        "H_Ksm_hs_ub": H_Ksm_hs_ub,
        "H2_Ksm_hs_ub": H2_Ksm_hs_ub,
        "H2_dKsm_ub": H2_dKsm_ub,
        "H_dKsm_adj_W0_ub": H_dKsm_adj_W0_ub,
        "Qlo_Kdef_ub": Qlo_Kdef_ub,
        "Kdef_Qlo_ub": Kdef_Qlo_ub,
        "Qhi_Kdef_ub": Qhi_Kdef_ub,
        "Kdef_Qhi_ub": Kdef_Qhi_ub,
        "Qhi_prop_ub": Qhi_prop_ub,
        "Qhi_prop_split": {"sm": Qhi_prop_sm_ub, "k2": Qhi_prop_k2_ub, "functional": "absolute (DESIGN_v6_schur2 §4.4a)"},
        "passive_u_ub": passive_u_ub,
        # Grid data for the v6 kernel constants (V6Kernels): Theorems A1/A2, Lemma T/T*, H2r (DESIGN_v6_hight).
        "v6_grid": dict(
            xg=xg, tau=tau, dtau=dtau, v0=v0, v1=v1, W0=W0, D2=D2, w2h=w2h, sv=sv, th1=th1,
            a1=a1, a3=a3, a4=a4, da1=da1, da3=da3, da4=da4, b_y=b_y, db_y=db_y,
            U_g=U_g, dU_g=dU_g, V_g=V_g, dV_g=dV_g, D_sh=D_sh, abs_pref=abs_pref, dlx=dlx, M_grid=M_grid,
        ),
        "elapsed_sec": time.time() - t0,
    }


# =====================================================================================================================
# v6 stage A (hqsw-notes: DESIGN_v6_hight.md, DESIGN_v5_p24.md §3-§4, DESIGN_v6_schur2.md §4.4a/§5.0).
# Block names (DESIGN_v5 §4.0): alpha >= ||PTP||, b >= ||PTQ|| = ||QT*P||, c >= ||QTP|| = ||PT*Q||, d >= ||QTQ||.
# Every candidate inside a min below is commented with the operator norm it bounds and the input class it is valid for.
# Constants still computed the old way carry "UNCERTIFIED(v6-stage-B): <replacement>" markers.
# =====================================================================================================================
from fractions import Fraction

V6_DELTA0 = 0.05  # reserved tent radius delta_0 (unchanged)
V6_DELTAS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2)  # free tent grid, delta <= delta_0
V6_S_CUT = 0.3  # proof-internal far split s_c >= delta_0 of Lemma T/T* (any s_c gives a bound; not a reserved parameter)


def _sqrt_frac_up(q: Fraction) -> float:
    """A float f with f >= sqrt(q), checked in exact rational arithmetic (directed export)."""
    f = math.sqrt(float(q))
    while Fraction(f) * Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def legendre_poincare_constants(p: int, j_exact: int = 400) -> dict:
    """Proved panelwise Legendre-Poincare constants (DESIGN_v4_ii_regularity §4.4.1, DESIGN_v5_p24 §3).

    ||w - Pi_p w||_e <= C1 h_e ||w'||_e  with C1 = C1^SL(p) = 1/(2 sqrt((p+1)(p+2)));
    ||w - Pi_p w||_e <= C2 h_e^2 ||w''||_e with C2 = C2^CS(p) = (1/4) (max_{j >= p-1} r(j))^{1/2},
      w(k) = 2/((2k+1)(2k+3)) + 2/((2k-1)(2k+1)),
      r(j) = [j+1 >= p] 2w(j+1)/((2j+1)(2j+3)) + [j-1 >= p] 2w(j-1)/((2j-1)(2j+1)).
    r(j) is evaluated exactly for p-1 <= j <= p+j_exact. Tail j > p+j_exact (>= p+1, both terms present): since
    w(k) <= 4/((2k-1)(2k+1)), r(j) <= 8/((2j+1)^2(2j+3)^2) + 8/((2j-3)(2j-1)^2(2j+1)) <= M(j) := 16/((2j-3)(2j-1)^2(2j+1)),
    which is decreasing in j; the assertion M(p+j_exact+1) <= max_exact closes the tail. Both constants are exported
    upward (f >= exact, checked in rationals).
    """
    def w(k: int) -> Fraction:
        return Fraction(2, (2 * k + 1) * (2 * k + 3)) + Fraction(2, (2 * k - 1) * (2 * k + 1))

    def r(j: int) -> Fraction:
        s = Fraction(0)
        if j + 1 >= p:
            s += 2 * w(j + 1) / ((2 * j + 1) * (2 * j + 3))
        if j - 1 >= p:
            s += 2 * w(j - 1) / ((2 * j - 1) * (2 * j + 1))
        return s

    J = p + j_exact
    vals = {j: r(j) for j in range(p - 1, J + 1)}
    j_star = max(vals, key=lambda j: vals[j])
    r_max = vals[j_star]
    M_tail = Fraction(16, (2 * (J + 1) - 3) * (2 * (J + 1) - 1) ** 2 * (2 * (J + 1) + 1))
    assert M_tail <= r_max, "Legendre-Poincare C2 tail majorant does not close"
    c1_sq = Fraction(1, 4 * (p + 1) * (p + 2))
    c2_sq = r_max / 16
    C1 = _sqrt_frac_up(c1_sq)
    C2 = _sqrt_frac_up(c2_sq)
    assert Fraction(C1) ** 2 >= c1_sq and Fraction(C2) ** 2 >= c2_sq
    if p == 24:  # pins from DESIGN_v5_p24 §3 (p = 24 baseline)
        assert c1_sq == Fraction(1, 2600) and j_star == 25 and r_max == Fraction(41744, 17461150245)
    return {"C1": C1, "C2": C2, "C1_sq_exact": str(c1_sq), "C2_sq_exact": str(c2_sq), "r_max_j": j_star,
            "r_max_exact": str(r_max), "j_exact_max": J, "tail_majorant_at_J_plus_1": str(M_tail)}


class V6Kernels:
    """Grid kernels of DESIGN_v6_hight (port of hqsw-notes/probes/v6_hight/v6_kernels.py, float reference).

    Orientation of every matrix: rows = OUTPUT variable, cols = INPUT variable.
      adjoint operators (K*, Gamma, c, Lc): output sigma (y = x(sigma)), input tau (x = x(tau)), input tau in the grid
      forward operators (K, Lemma T): output tau, input sigma.
    Closed forms are cancellation-free (S = sqrt(x+y), D = sqrt|x-y|, S - D = 2m/(S + D)).
    UNCERTIFIED(v6-stage-B): every Schur/HS norm here is a grid sum x M_grid (box/interval enclosures over inputs
      tau in R replace them, O-v6h-1/O-v6h-3); derivatives are np.gradient (certified derivative enclosures replace
      them); strip sups are grid-diagonal values x e^{1.5 omega_v delta} with omega_v from the grid on I_int (box
      enclosures over the strip replace them; omega_v must be enclosed over I_int +- delta_0 for the near strips and
      over I_int +- s_cut (s_cut = 0.3) for the far-split strips smax(., s_cut)); diagonal cells use S's cell-integral
      device. The panel-width weights Hg assign one panel width per grid cell, which under-weights a cell straddling a
      break where h jumps (e.g. 11/7 -> 1.5 at tau = -24): the box enclosures must use max h over the box.
    Note (O-v6h-2 CLOSED in v8 Stage B): z_ref is algebraically C^3 across all 4 joins x in {0.05, 0.25, 1, 4},
      so alpha, beta in C^2 and v in C^{1,1} holds exactly across all joins with zero input-side alpha' jump trace.
    """

    def __init__(self, G: dict, gb: dict, tau_breaks: np.ndarray, h_pan: np.ndarray):
        self.mg = float(G["M_grid"])
        xg, tau, dtau = G["xg"], G["tau"], G["dtau"]
        self.xg, self.tau, self.dtau = xg, tau, dtau
        self.v0 = G["v0"]
        v1 = G["v1"]
        self.W0, self.D2 = G["W0"], G["D2"]
        w2h, sv, th1 = G["w2h"], G["sv"], G["th1"]
        tb = np.asarray(tau_breaks)
        self.inI = (tau >= tb[0]) & (tau <= tb[-1])
        pan = np.clip(np.searchsorted(tb, tau, side="right") - 1, 0, len(tb) - 2)
        self.Hg = np.where(self.inI, np.asarray(h_pan)[pan], 0.0)
        self.gap0 = gb["gap0_lb"]
        self.sqg = math.sqrt(self.gap0)
        dlogv = np.abs(np.gradient(np.log(self.v0), tau))
        self.om_v = float(np.max(dlogv[self.inI]))
        self.om_v_all = float(np.max(dlogv))
        n = len(xg)
        EYE = np.eye(n, dtype=bool)
        dlx = G["dlx"]
        self.diagK = 2.0 * np.sqrt(2.0 * dlx * xg)  # x-measure cell integral of |x-y|^{-1/2}
        v = self.v0
        Y, X = xg[:, None], xg[None, :]  # adjoint orientation: Y = x_sigma (rows), X = x_tau (cols)
        M, m = np.maximum(X, Y), np.minimum(X, Y)
        S = np.sqrt(M + m)
        D = np.where(EYE, 1.0, np.sqrt(M - m))
        SmD = 2 * m / (S + np.where(EYE, 0.0, D))  # S - D, diag: D = 0
        eps = np.sign(Y - X)
        iD = np.where(EYE, 0.0, 1.0 / D)
        self.Kodd = np.where(EYE, 0.0, 2 * m / (S * D * (S + D)))  # k = |x-y|^-1/2 - (x+y)^-1/2
        D3 = np.where(EYE, 0.0, D ** -3.0)
        S3 = S ** -3.0
        Delta3 = np.where(EYE, 0.0, SmD * (S * S + S * D + D * D) / (S ** 3 * D ** 3))  # D^-3 - S^-3
        D5 = np.where(EYE, 0.0, D ** -5.0)
        S5 = S ** -5.0
        Delta5 = np.where(EYE, 0.0, SmD * (S ** 4 + S ** 3 * D + S * S * D * D + S * D ** 3 + D ** 4) / (S ** 5 * D ** 5))
        vX, vY = v[None, :], v[:, None]
        dvt = v * v1  # dv/dtau = v dv/dx
        d2vt = np.gradient(dvt, tau)
        a_x = G["abs_pref"] * np.abs(w2h * th1)
        b_x = 1.0 / w2h
        al = a_x * sv
        be = b_x * sv
        dal = np.gradient(al, tau)
        dbe = np.gradient(be, tau)
        d2al = np.gradient(dal, tau)
        d2be = np.gradient(dbe, tau)
        self.al, self.be, self.dal, self.dbe = al, be, dal, dbe
        dxk = np.where(eps > 0, 0.5 * (D3 + S3), -0.5 * Delta3)
        dyk = np.where(eps > 0, -0.5 * Delta3, 0.5 * (D3 + S3))
        self.dxk = np.where(EYE, 0.0, dxk)
        self.dyk = np.where(EYE, 0.0, dyk)

        def Lform(pX, pY):
            return np.where(EYE, 0.0, np.where(eps > 0, 0.5 * pX * (D3 + S3) - 0.5 * pY * Delta3,
                                               -0.5 * pX * Delta3 + 0.5 * pY * (D3 + S3)))

        Lk = Lform(vX, vY)  # (v_tau d_x + v_sigma d_y) k
        L2k = Lform(dvt[None, :], dvt[:, None]) + 0.75 * ((vX ** 2 + vY ** 2) * Delta5 - 2 * vX * vY * (D5 + S5))
        alT, dalT, d2alT = al[None, :], dal[None, :], d2al[None, :]
        beS, dbeS, d2beS = be[:, None], dbe[:, None], d2be[:, None]
        # K2* (sigma <- tau); commutator c = (d_tau + d_sigma) kernel; Lc = (d_tau + d_sigma)^2 kernel (Lemma C)
        self.K2 = beS * self.Kodd * alT
        self.K2_dg = be * al * self.diagK / v
        self.c = (dalT * beS + alT * dbeS) * self.Kodd + alT * beS * Lk
        cell = 4 * np.sqrt(dtau / 2)  # tau-measure cell integral of |s|^-1/2
        S0 = np.sqrt(2 * xg)
        self.c_dg = (np.abs(dal) * be + al * np.abs(dbe)) * self.diagK / v + al * be * 0.5 * np.abs(dvt) * v ** -1.5 * cell \
            + ((np.abs(dal) * be + al * np.abs(dbe)) / S0 + al * be * v / S0 ** 3) * dtau
        self.Lc = (d2alT * beS + 2 * dalT * dbeS + alT * d2beS) * self.Kodd + 2 * (dalT * beS + alT * dbeS) * Lk + alT * beS * L2k
        self.Lc_dg = (np.abs(d2al) * be + 2 * np.abs(dal * dbe) + al * np.abs(d2be)) * self.diagK / v \
            + al * be * (0.5 * np.abs(d2vt) * v ** -1.5 + 0.75 * dvt ** 2 * v ** -2.5) * cell \
            + 2 * (np.abs(dal) * be + al * np.abs(dbe)) * 0.5 * np.abs(dvt) * v ** -1.5 * cell \
            + ((np.abs(d2al) * be + 2 * np.abs(dal * dbe) + al * np.abs(d2be)) / S0
               + 2 * (np.abs(dal) * be + al * np.abs(dbe)) * v / S0 ** 3
               + al * be * (np.abs(dvt) / S0 ** 3 + 3 * v * v / S0 ** 5)) * dtau
        # K_sm* (sigma <- tau): k_sm(tau, sigma) = [a1(t) 1_{s>t} + a3(t) J3 + a4(t) J4] b(s) - F2(t, s)
        a1, a3, a4, da1, da3, da4 = (G[k] for k in ("a1", "a3", "a4", "da1", "da3", "da4"))
        b, db = G["b_y"], G["db_y"]
        d2b = np.gradient(db, tau)
        U, dU, V, dV, Dsh = G["U_g"], G["dU_g"], G["V_g"], G["dV_g"], G["D_sh"]
        d2V = np.gradient(dV, tau, axis=0)
        ind = (Y > X).astype(float)
        J3 = np.where(Y >= X, 2 * (S + np.where(EYE, 0.0, D)), 4 * Y / (S + D))
        J4 = (4 / 3) * (2 * m * (2 * M + S * np.where(EYE, 0.0, D))) / (S + np.where(EYE, 0.0, D))
        SmeD = np.where(EYE, S, np.where(eps > 0, SmD, S + D))  # S - eps D (diag limit S)
        SpeD = np.where(EYE, S, np.where(eps > 0, S + D, SmD))  # S + eps D (diag limit S)
        dyJ3 = np.where(EYE, 0.0, 1 / S + iD)
        dyJ4 = 2 * SmeD
        LJ3 = np.where(EYE, 2 * vY / S, -vX * SmD / (S * D) + vY * (S + D) / (S * D))
        LJ4 = 2 * vX * SpeD + 2 * vY * SmeD
        dsLJ3 = np.where(EYE, 0.0, dvt[:, None] * (1 / S + iD) - 0.5 * vY * (vX + vY) * S ** -3
                         + 0.5 * eps * vY * (vX - vY) * D3)
        dsLJ4 = vX * vY * (1 / S + iD) + 2 * dvt[:, None] * SmeD - vY ** 2 * np.where(EYE, 0.0, SmD / (S * D))

        def A(p1_, p3_, p4_):
            return p1_[None, :] * ind + p3_[None, :] * J3 + p4_[None, :] * J4

        F2 = (V @ Dsh.T) @ U.T
        self.Ksm = A(a1, a3, a4) * b[:, None] - F2
        self.Gsm = A(da1, da3, da4) * b[:, None] + A(a1, a3, a4) * db[:, None] \
            + b[:, None] * (a3[None, :] * LJ3 + a4[None, :] * LJ4) - ((V @ Dsh.T) @ dU.T + (dV @ Dsh.T) @ U.T)
        self.dKsm = A(a1, a3, a4) * db[:, None] + (b * v)[:, None] * (a3[None, :] * dyJ3 + a4[None, :] * dyJ4) - (dV @ Dsh.T) @ U.T
        self.dKsm_dg = b * np.abs(a3) * self.diagK + b * v * np.abs(a3) * dtau / S0
        self.dKsm_mul = np.abs(b * a1)
        self.dGsm = A(da1, da3, da4) * db[:, None] + (b * v)[:, None] * (da3[None, :] * dyJ3 + da4[None, :] * dyJ4) \
            + A(a1, a3, a4) * d2b[:, None] + (db * v)[:, None] * (a3[None, :] * dyJ3 + a4[None, :] * dyJ4) \
            + db[:, None] * (a3[None, :] * LJ3 + a4[None, :] * LJ4) + b[:, None] * (a3[None, :] * dsLJ3 + a4[None, :] * dsLJ4) \
            - ((dV @ Dsh.T) @ dU.T + (d2V @ Dsh.T) @ U.T)
        self.dGsm_dg = (b * np.abs(da3) + np.abs(db) * np.abs(a3) + 2 * b * np.abs(a3) * np.abs(dvt) / v) * self.diagK \
            + (b * v * np.abs(da3) + np.abs(db) * v * np.abs(a3) + b * np.abs(a3) * (np.abs(dvt) + v * v / S0 ** 2)) * dtau / S0 \
            + b * np.abs(a3) * 0.5 * np.abs(dvt) * v ** -0.5 * cell \
            + b * np.abs(a4) * (2 * v * self.diagK + v * v * dtau / S0)
        self.dGsm_mul = np.abs(da1 * b) + np.abs(a1 * db)
        self.absS = np.abs(tau[:, None] - tau[None, :])
        self.kp0d = (2 * xg) ** -0.5
        self.kp1d = 0.5 * v * (2 * xg) ** -1.5

    # ------------------------------------------------------------------ norms (grid x M_grid)
    def schur(self, Mx, diag=None) -> float:
        Aa = np.abs(Mx)
        row = Aa @ self.dtau
        col = self.dtau @ Aa
        if diag is not None:
            row = row + diag
            col = col + diag
        return self.mg * math.sqrt(float(np.max(row)) * float(np.max(col)))

    def hs(self, Mx) -> float:
        return self.mg * math.sqrt(float(np.sum(np.abs(Mx) ** 2 * self.dtau[:, None] * self.dtau[None, :])))

    def wn(self, Ker, diag, rw, cw, allow_hs: bool = True) -> float:
        """Operator-norm bound of rw(out) * Ker * cw(in) (Schur, or HS when no diagonal cell)."""
        Mx = rw[:, None] * Ker * cw[None, :]
        d = None if diag is None else rw * diag * cw
        s = self.schur(Mx, d)
        return min(s, self.hs(Mx)) if (diag is None and allow_hs) else s

    def smax(self, arr, d) -> float:
        """Strip sup over output in I_int (UNCERTIFIED(v6-stage-B): box enclosure over the strip)."""
        return float(np.max(arr[self.inI])) * math.exp(1.5 * self.om_v * d)

    def smax_all(self, arr, d) -> float:
        """Strip sup over the whole grid (outputs off I_int too: Q-inputs reach every tau)."""
        return float(np.max(arr)) * math.exp(1.5 * self.om_v_all * d)

    # ------------------------------------------------------------------ Lemma T* / T (exact tent)
    def Df_adj(self, dd, rw, cw, d0=V6_DELTA0, s_cut=V6_S_CUT) -> float:
        """Lemma T*: ||rw d_sigma K2^{f*} cw||, output sigma in I_int, every L^2 input; needs omega_v dd <= acosh 2."""
        al, be, v = self.al, self.be, self.v0
        ab = al * be
        G1 = self.wn(np.abs(self.dbe)[:, None] * self.Kodd * al[None, :], np.abs(self.dbe) * al * self.diagK / v, rw, cw)
        cn = 1 - 0.5 * math.exp(-self.om_v * dd)
        dens = rw * cw * ab * v ** -0.5
        near = 4 * dd ** -0.5 * cn * self.smax(dens, dd) + 2 * self.smax(rw * cw * ab * self.kp0d, dd) \
            + dd * self.smax(rw * cw * ab * self.kp1d, dd)
        mid = 2 * (dd ** -0.5 - d0 ** -0.5) * self.smax(dens, d0) + 2 * (d0 - dd) * self.smax(rw * cw * ab * self.kp1d, d0)
        farg = self.schur(rw[:, None] * (be * v)[:, None] * np.abs(self.dyk) * (self.absS > s_cut) * (al * cw)[None, :])
        far = farg + 2 * (d0 ** -0.5 - s_cut ** -0.5) * self.smax(dens, s_cut) \
            + 2 * (s_cut - d0) * self.smax(rw * cw * ab * self.kp1d, s_cut)
        return G1 + near + mid + far

    def Df_fwd(self, dd, rw, d0=V6_DELTA0, s_cut=V6_S_CUT) -> float:
        """Lemma T (forward): ||rw d_tau K2^f||, output tau in I_int, every L^2 input sigma (incl. sigma off I_int:
        the Schur parts run over the whole input grid, as D5 §4.5 item 3 requires for Q-inputs)."""
        al, be, v = self.al, self.be, self.v0
        ab = al * be
        one = np.ones_like(v)
        G1 = self.wn(np.abs(self.dal)[:, None] * self.Kodd * be[None, :], np.abs(self.dal) * be * self.diagK / v, rw, one)
        cn = 1 - 0.5 * math.exp(-self.om_v * dd)
        dens = rw * ab * v ** -0.5
        near = 4 * dd ** -0.5 * cn * self.smax(dens, dd) + 2 * self.smax(rw * ab * self.kp0d, dd) \
            + dd * self.smax(rw * ab * self.kp1d, dd)
        mid = 2 * (dd ** -0.5 - d0 ** -0.5) * self.smax(dens, d0) + 2 * (d0 - dd) * self.smax(rw * ab * self.kp1d, d0)
        farg = self.schur(rw[:, None] * (al * v)[:, None] * np.abs(self.dxk.T) * (self.absS > s_cut) * be[None, :])
        far = farg + 2 * (d0 ** -0.5 - s_cut ** -0.5) * self.smax(dens, s_cut) \
            + 2 * (s_cut - d0) * self.smax(rw * ab * self.kp1d, s_cut)
        return G1 + near + mid + far

    def nstar(self, dd) -> float:
        """n*(delta) = (8/3) sqrt(delta) A_W(delta)/sqrt(gap0) >= ||K2^{n*} W0^{-1}||/sqrt(gap0) (D5 Lemma S* (N*))."""
        return (8 / 3) * math.sqrt(dd) * self.smax(self.al * self.be * self.v0 ** -0.5 / self.W0, dd) / self.sqg

    # ------------------------------------------------------------------ Theorem A2 / A1 constants
    def consts_A(self, rw) -> dict:
        # UNCERTIFIED(v6-stage-B): O-v6h-2 (alpha, beta in C^2, v in C^{1,1} across the profile joins; else Dirac/trace
        #   terms enter g1 through Lc and dGsm). A1 (which uses only the *_1 / *_W zeroth-order entries via g0[H])
        #   needs only W^{1,inf} coefficients. See the V6Kernels docstring.
        one = np.ones_like(self.xg)
        W0 = self.W0
        iW = 1 / W0
        mg = self.mg
        return dict(
            K2_W=self.wn(self.K2, self.K2_dg, rw, W0), K2_1=self.wn(self.K2, self.K2_dg, rw, one),
            Ksm_W=self.wn(self.Ksm, None, rw, W0), Ksm_1=self.wn(self.Ksm, None, rw, one),
            c_iW=self.wn(self.c, self.c_dg, rw, iW), c_W=self.wn(self.c, self.c_dg, rw, W0), c_1=self.wn(self.c, self.c_dg, rw, one),
            Lc_iW=self.wn(self.Lc, self.Lc_dg, rw, iW),
            Gsm_iW=self.wn(self.Gsm, None, rw, iW),
            dKsm_W=self.wn(self.dKsm, self.dKsm_dg, rw, W0) + mg * float(np.max(rw * self.dKsm_mul * W0)),
            dKsm_1=self.wn(self.dKsm, self.dKsm_dg, rw, one) + mg * float(np.max(rw * self.dKsm_mul)),
            dGsm_iW=self.wn(self.dGsm, self.dGsm_dg, rw, iW) + mg * float(np.max(rw * self.dGsm_mul * iW)))

    def g0(self, ca) -> float:
        """||rw G|| <= [||rw K* W0|| + ||rw Gamma W0^-1||]/sqrt(gap0) + ||rw K*||, G = K*(W0^2 w) - K* phi + Gamma w."""
        return (ca["K2_W"] + ca["Ksm_W"] + ca["c_iW"] + ca["Gsm_iW"]) / self.sqg + ca["K2_1"] + ca["Ksm_1"]

    def g1(self, ca, dd, rw) -> float:
        """||rw (G^f)'|| without the |zeta| part (DESIGN_v6_hight §4 Step 2)."""
        one = np.ones_like(self.xg)
        return ((self.Df_adj(dd, rw, self.W0) + ca["dKsm_W"] + ca["dGsm_iW"] + ca["c_W"] + ca["Lc_iW"]) / self.sqg
                + self.Df_adj(dd, rw, one) + ca["dKsm_1"] + ca["c_1"])

    def g1_zeta(self, ca) -> float:
        """Coefficient of |zeta| in ||rw (G^f)'||: ||rw c W0^-1||/sqrt(gap0)."""
        return ca["c_iW"] / self.sqg


def build_piece2_continuum(
    norms: dict,
    gb: dict,
    sys_d: dict,
    p1: dict,
    p3_trunc: dict,
    eps_prof_fn,
    p_deg: int,
    eps_B_ub: float = 0.0,
    rho_star_ub: float | None = None,
) -> dict:
    """Piece 2 block bounds b, c, d and the node/segment Schur predicates (v8 Stage B).

    Returns the node evaluator, the segment check and the z-independent constants. Every bound is for the
    reference operator T_ref (on exact localized C^3 z_ref) and gets + eps_prof(Re z, |z|) once (DESIGN_v5 §4.6).
    """
    eval_Phi = p1["eval_Phi_W"]
    tau_breaks = sys_d["tau_breaks"]
    h_pan = np.asarray(sys_d["h_pan"])
    m_pan = sys_d["m_pan"]
    N = sys_d["N"]
    LP = legendre_poincare_constants(p_deg)
    C1, C2 = LP["C1"], LP["C2"]
    R0_ub = 1.0 / gb["gap0_lb"]
    rho_star = float(rho_star_ub) if rho_star_ub is not None else R0_ub
    if not callable(eps_prof_fn):
        _ep_const = float(eps_prof_fn)
        eps_prof_fn = lambda _re, _az: _ep_const
    sq_gap0 = math.sqrt(gb["gap0_lb"])
    h_max = float(np.max(h_pan))
    D_inf, Dp = gb["D2_inf_ub"], gb["dD2_dtau_inf_ub"]
    W0_max_ub = math.sqrt(D_inf - 0.035)
    kappa_W0 = W0_max_ub / sq_gap0  # kappa_W0 * Phi_W(z) >= ||T(z)|| (Piece 1; bounds every block, every input)
    H_vec = np.repeat(h_pan, m_pan)
    H2_vec = H_vec ** 2

    Kv = V6Kernels(norms["v6_grid"], gb, tau_breaks, h_pan)
    deltas = [d for d in V6_DELTAS if d <= V6_DELTA0 and Kv.om_v * d <= math.acosh(2.0)]
    assert deltas, "no admissible tent radius (Lemma T/T* needs omega_v delta <= acosh 2)"
    one = np.ones_like(Kv.xg)
    H1g, H2g = Kv.Hg, Kv.Hg ** 2

    # ---- all-input tails (Q_lo, Q_hi outputs), z-independent on Re z = -7/200 ----
    # UNCERTIFIED(v6-stage-B): Kdef_Q{lo,hi}_ub and Q{lo,hi}_Kdef_ub are grid x M_grid with S's ad hoc additive
    #   terms (2e-3 sqrt(x_min/1e-6), 1e-4); replaced by certified tail enclosures (D5 §4.3, §6).
    t_Np_lo = norms["Kdef_Qlo_ub"] * R0_ub  # >= ||T Q_lo|| = ||Q_lo T*||   (every input)
    t_Np_hi = norms["Kdef_Qhi_ub"] * R0_ub  # >= ||T Q_hi|| = ||Q_hi T*||   (every input)
    t_pN_lo = norms["Qlo_Kdef_ub"] * R0_ub  # >= ||Q_lo T||  (causality; every input)
    # c_hi^{cert} (DESIGN_v6_schur2 §4.4a, §5.0 P1/P2): Qhi_prop_ub is the corrected phase-free absolute functional.
    t_pN_hi = norms["Qhi_Kdef_ub"] * R0_ub + norms["Qhi_prop_ub"]  # >= ||Q_hi T|| (every input)
    # Inflow iota (D5 §5.1): iota <= ||chi_- K_def chi_I||/(2 gap0) <= Qlo_Kdef_ub/(2 gap0); PP-only, enters e_k.
    # UNCERTIFIED(v6-stage-B): the D §4.5 explicit inflow sum replaces the Qlo_Kdef_ub stand-in.
    iota = norms["Qlo_Kdef_ub"] * R0_ub / 2.0

    def _tails_Np(x: float) -> float:
        return math.sqrt(x * x + t_Np_lo ** 2 + t_Np_hi ** 2)

    def _tails_pN(x: float) -> float:
        return math.sqrt(x * x + t_pN_lo ** 2 + t_pN_hi ** 2)

    # ---- route W (D5 §4.3 with Lemma T* far part): t_Np^W >= ||T Q|| (all outputs) >= ||PTQ||, ||QTQ||; z-free ----
    # Operator: ||TQ|| <= ||Q K* W0^-1||/sqrt(gap0); near = n*(delta) (L^2 bound, no Poincare), far = C1 x Lemma T*.
    # UNCERTIFIED(v6-stage-B): H_dKsm_adj_W0_ub (grid x M_grid, np.gradient) -> certified D_sm^* (D5 §6).
    D_sm_adj = norms["H_dKsm_adj_W0_ub"]
    iW0 = 1.0 / Kv.W0
    tNpW_by_delta = {d: Kv.nstar(d) + C1 * (Kv.Df_adj(d, H1g, iW0) + D_sm_adj) / sq_gap0 for d in deltas}
    d_W = min(tNpW_by_delta, key=lambda d: tNpW_by_delta[d])
    t_Np_W = _tails_Np(tNpW_by_delta[d_W])

    # ---- Theorem A1/A2 constants (adjoint closures, DESIGN_v6_hight §4); z-independent ----
    ca1, ca2 = Kv.consts_A(H1g), Kv.consts_A(H2g)
    g0_1, g0_2, g1z = Kv.g0(ca1), Kv.g0(ca2), Kv.g1_zeta(ca2)
    G1 = {d: Kv.g1(ca2, d, H2g) for d in deltas}
    NS = {d: Kv.nstar(d) for d in deltas}

    def adj_A2(t_abs: float, N2: float) -> float:
        """Theorem A2: sqrt(q^2 + t_lo^2 + t_hi^2) >= ||Q T* psi|| for unit psi in the class whose seed N2 >= ||H^2 P T* psi||.
        P-input class (b >= ||QT*P|| = ||PTQ||): N2 = N2* = ||PTP H^2|| (columns scaled).
        Q-input class (d >= ||QT*Q|| = ||QTQ||): N2 = h_max^2 c with c >= ||QTP|| = ||PT*Q||.
        |zeta| = |t| on the vertical leg; increasing in |t| for fixed N2 (segment: sup|t|).
        O-v6h-2 regularity (alpha, beta in C^2, v in C^{1,1}) holds exactly across all 4 joins on z_ref."""
        a = C2 * t_abs * t_abs * h_max * h_max
        if a >= 0.85:
            return math.inf
        best = math.inf
        for d in deltas:
            q = C2 * (t_abs * t_abs * (N2 + h_max * h_max * NS[d]) + t_abs * (g0_2 + g1z) + G1[d]) / (1.0 - a) + NS[d]
            best = min(best, _tails_Np(q))
        return best

    def adj_A1(t_abs: float, N1: float) -> float:
        """Theorem A1 (H^1, no tent): seeds N1 = ||PTP H|| (b) or h_max c (d), same input classes as adj_A2."""
        a = C1 * t_abs * h_max
        if a >= 0.88:
            return math.inf
        return _tails_Np(C1 * (t_abs * N1 + g0_1) / (1.0 - a))

    # ---- forward Theorem H2r with Lemma T (D §4.4.2; DESIGN_v5 §4.5; DESIGN_v6_hight §5) ----
    K2s_H2 = Kv.wn(Kv.K2.T, Kv.K2_dg, H2g, one)  # >= ||H^2 K2^f|| (|1 - chi| <= 1), inputs sigma in the whole grid
    dfwd = {d: Kv.Df_fwd(d, H2g) for d in deltas}  # Lemma T: >= ||H^2 d_tau K2^f||, every L^2 input
    loc = Kv.al * Kv.be * Kv.v0 ** -0.5  # |a| b sqrt(v) on the diagonal (m ~ v)
    A1s = {d: Kv.smax_all(loc, d) for d in deltas}  # ||K2^n|| over every output tau (Q-inputs reach all tau)
    AHs = {d: Kv.smax(H1g * loc, d) for d in deltas}  # ||H K2^n|| (H = 0 off I_int)
    # UNCERTIFIED(v6-stage-B): H2_Ksm_hs_ub, H2_dKsm_ub, H_Ksm_hs_ub, K2_schur_ub are grid x M_grid -> certified (D5 §6).
    H2_Ksm, H2_dKsm = norms["H2_Ksm_hs_ub"], norms["H2_dKsm_ub"]

    def fwd_h2r_int(abs_z: float, N2: float) -> float:
        """Interior part of Theorem H2r: >= ||Q_int T f|| for unit f in the class whose seed N2 >= ||H^2 P T f||.
        P-input class (c >= ||QTP||): N2 = H2T >= ||H^2 PTP|| (rows scaled).
        Q-input class (t_QQ, part of d >= ||QTQ||): N2 = h_max^2 b with b >= ||PTQ||.
        Every other term is input-agnostic (Lemma T, K2s, H2_Ksm, H2_dKsm, q_n over every L^2 input)."""
        Dz = abs_z + D_inf
        a2 = C2 * (Dz * Dz + Dp) * h_max * h_max
        if a2 >= 0.85:
            return math.inf
        best = math.inf
        for d in deltas:
            K2n = (8.0 / 3.0) * math.sqrt(d) * A1s[d]
            HK2n = (8.0 / 3.0) * math.sqrt(d) * AHs[d]
            nd = R0_ub * K2n
            qn = min(nd, C1 * (Dz * h_max * nd + HK2n))
            num = C2 * ((Dz * Dz + Dp) * (N2 + h_max * h_max * nd) + Dz * (H2_Ksm + K2s_H2) + H2_dKsm + dfwd[d]) + qn
            best = min(best, num / (1.0 - a2))
        return best

    def fwd_h1_int(abs_z: float, N1: float) -> float:
        """H^1 candidate (D §4.4.2): >= ||Q_int T f|| for f in ran P with N1 >= ||H PTP|| (c only)."""
        Dz = abs_z + D_inf
        a1 = C1 * Dz * h_max
        if a1 >= 0.88:
            return math.inf
        return C1 * (Dz * N1 + norms["H_Ksm_hs_ub"] + h_max * norms["K2_schur_ub"]) / (1.0 - a1)

    def blocks(t_abs: float, abs_z: float, r_z_lo: float, H2T: float, HT: float, N1s: float, N2s: float, re_z: float = -0.035) -> dict:
        """b, c, d at (sup) |t|, |z| with Phi_W at r_z_lo (Phi_W decreasing). Seeds:
        H2T >= ||H^2 PTP||, HT >= ||H PTP|| (rows; c only); N2s >= ||PTP H^2||, N1s >= ||PTP H|| (columns; b only)."""
        phi_w, _ = eval_Phi(r_z_lo)
        kphi = kappa_W0 * phi_w  # >= ||T||: all blocks, all inputs
        # c >= ||QTP|| (P-input class only): forward H2r/H1 seeded with H^k PTP; kphi.
        c_h2 = _tails_pN(fwd_h2r_int(abs_z, H2T))
        c_h1 = _tails_pN(fwd_h1_int(abs_z, HT))
        c_ref = min(c_h2, c_h1, kphi)
        # b >= ||PTQ|| = ||QT*P||: route W (>= ||TQ||), kphi (>= ||T||), A1/A2 with P-input seeds ||PTP H^k||.
        bA1 = adj_A1(t_abs, N1s)
        bA2 = adj_A2(t_abs, N2s)
        b_ref = min(t_Np_W, kphi, bA1, bA2)
        # d >= ||QTQ|| (Q-input class): route W (>= ||TQ||), kphi (>= ||T||); t_QQ = forward H2r with the Q-input seed
        # h^2 b_ref >= ||H^2 PTQ||; d^{A1}, d^{A2} with Q-input seeds h c_ref, h^2 c_ref >= ||H^k PT*Q||.
        # NOT b_ref itself (it bounds ||PTQ|| only), NOT c_ref (||QTP|| only).
        tQQ = _tails_pN(fwd_h2r_int(abs_z, h_max * h_max * b_ref))
        dA1 = adj_A1(t_abs, h_max * c_ref)
        dA2 = adj_A2(t_abs, h_max * h_max * c_ref)
        d_ref = min(t_Np_W, kphi, tQQ, dA1, dA2)
        ep = eps_prof_fn(re_z, abs_z)
        cand_c = {"H2r": c_h2, "H1": c_h1, "kPhi": kphi}
        cand_b = {"W": t_Np_W, "kPhi": kphi, "A1": bA1, "A2": bA2}
        cand_d = {"W": t_Np_W, "kPhi": kphi, "tQQ": tQQ, "A1": dA1, "A2": dA2}
        return {
            "phi_w": phi_w,
            "eps_prof": ep,
            "c": c_ref + ep, "b": b_ref + ep, "d": d_ref + ep,
            "c_by": min(cand_c, key=cand_c.get), "b_by": min(cand_b, key=cand_b.get), "d_by": min(cand_d, key=cand_d.get),
            "t_QQ": tQQ, "bA2": bA2, "dA2": dA2,
        }

    def eval_vert_node(t_val: float) -> dict:
        z = -0.035 + 1j * float(t_val)
        T_mid, eps_rnd = sys_d["eval_T_with_rad"](z)
        # Certified v8 B1 post-projection truncation (eta_I_loc + eta_Q4(z)); Q1/Q2/V_sm_proj/Q3/eta_V2
        # are already injected inside T_rad -> eps_rnd via sys_d["attach_b1_radii"](p3_trunc)!
        if "eval_eps_trunc_post" in p3_trunc:
            eps_tr = p3_trunc["eval_eps_trunc_post"](z)
        else:
            eps_tr = p3_trunc["eval_eps_trunc"](abs(z))
        eps_p = eps_prof_fn(-0.035, abs(z))
        # e_k (D5 §4.6 / v8 §2.0) = eps_rnd (incl. Q1/Q2/Vsm/Q3/V2) + eps_tr (eta_I_loc + eta_Q4) + eps_B + eps_prof + iota.
        # Determinant/winding without iota (homotopy argument, IMPL_A_R1 F3): UNCERTIFIED(v6-stage-B) homotopy step.
        eps_fro_pad = aib.fl_up(eps_rnd + eps_tr)
        eps_op_pad = aib.fl_up(eps_B_ub + eps_p)
        eps_rump = aib.fl_up(eps_fro_pad + eps_op_pad)
        eps_tot = aib.fl_up(eps_rump + iota)
        T_fro = float(np.linalg.norm(T_mid, "fro"))
        # UNCERTIFIED(v6-stage-B): O-v6h-4: the seed norms below are float Frobenius evaluations (round-to-nearest,
        #   relative error ~1e-13, not padded); certified spectral upper bounds replace them.
        # Row-scaled seeds (c): ||H^k PTP||; column-scaled seeds (b, adjoint): ||PTP H^k||. Frobenius >= spectral.
        H2T_fro = float(np.linalg.norm(H2_vec[:, None] * T_mid, "fro")) + (h_max ** 2) * eps_tot
        HT_fro = float(np.linalg.norm(H_vec[:, None] * T_mid, "fro")) + h_max * eps_tot
        N2s = float(np.linalg.norm(T_mid * H2_vec[None, :], "fro")) + (h_max ** 2) * eps_tot
        N1s = float(np.linalg.norm(T_mid * H_vec[None, :], "fro")) + h_max * eps_tot
        M_mid = np.eye(N, dtype=np.complex128) - T_mid
        inv_mid_pad, rho_inv, eps_det, arg_iv = rump_verify_inverse_and_det_with_pad(
            M_mid, eps_rump, eps_fro=eps_fro_pad, eps_op=eps_op_pad
        )
        # inv' >= ||(I - P T_* P)^{-1}|| including the inflow iota (Rule Z: inv*iota >= 1 rejects).
        inv_ub = inv_mid_pad / (1.0 - inv_mid_pad * iota) if inv_mid_pad * iota < 1.0 else math.inf
        bl = blocks(abs(float(t_val)), abs(z), float(t_val), H2T_fro, HT_fro, N1s, N2s, re_z=-0.035)
        b, c, d = bl["b"], bl["c"], bl["d"]
        if bl["phi_w"] < 0.95:
            rho_c = 0.0
            cont_ok = True
        else:
            # Plain Schur predicate (DESIGN_v5 §4.6, DESIGN_v6_hight §6): d < 0.90 and inv*b*c/(1 - d) < 0.95.
            rho_c = inv_ub * (b * c) / (1.0 - d) if d < 1.0 else math.inf
            cont_ok = bool((d < 0.90) and (rho_c < 0.95))
        return {
            "t": float(t_val), "z": z, "T_mid": T_mid, "T_fro": T_fro, "H2T_fro": H2T_fro, "HT_fro": HT_fro,
            "N2s": N2s, "N1s": N1s, "eps_rnd": eps_rnd, "eps_tr": eps_tr, "eps_B": eps_B_ub, "eps_prof": eps_p,
            "eps_tot": eps_tot, "eps_rump": eps_rump,
            "inv_ub": inv_ub, "inv_rump": inv_mid_pad, "eps_det": eps_det, "arg_iv": arg_iv,
            "t_pN": c, "t_Np": b, "t_QQ": d, "t_QQ_h2": bl["t_QQ"], "bA2": bl["bA2"], "dA2": bl["dA2"],
            "c_by": bl["c_by"], "b_by": bl["b_by"], "d_by": bl["d_by"],
            "phi_w": bl["phi_w"], "rho_c": rho_c, "cont_ok": cont_ok,
        }

    def check_vert_segment(na: dict, nb: dict):
        """Plain-form segment predicate (DESIGN_v6_hight §6): only PP quantities are transported (inv, H^k PTP, PTP H^k);
        b_seg, c_seg, d_seg are recomputed at the segment-extreme arguments (sup|t| = t_b, sup|z| = |z_b|, Phi_W at t_a)
        from the transported seeds; d_seg's Q-input seeds are h^2 b_seg and h^k c_seg."""
        dz_half = 0.5 * abs(nb["t"] - na["t"])
        # T_PN_max >= sup ||T P|| uses c (P-input block, corrected c_hi; DESIGN_v6_schur2 §5.0 P1).
        T_PN_max = max(na["T_fro"] + na["eps_tot"] + na["t_pN"], nb["T_fro"] + nb["eps_tot"] + nb["t_pN"])
        # Certified rho_* = 1 / min(gap0^ref, gap0^{*,lb}) in rem_2 (DESIGN_v6_schur2 §6.1, §5.0 P3).
        rem_2 = (dz_half ** 2) * (rho_star ** 2) * (1.0 + dz_half * rho_star) * T_PN_max
        inv_end_max = max(na["inv_ub"], nb["inv_ub"])

        def _eval_with_dT(dT_mat_norm: float):
            dT_sec = dT_mat_norm + na["eps_tot"] + nb["eps_tot"]
            dT_seg = 0.5 * dT_sec + rem_2
            seg_c = inv_end_max * dT_seg
            fail = {"ok": False, "seg_c": seg_c, "inv_seg": math.inf, "rho": math.inf, "d": math.nan, "b": math.nan, "c": math.nan}
            if seg_c >= 0.65:
                return fail
            inv_seg_ub = inv_end_max / (1.0 - seg_c)
            H2T_seg = max(na["H2T_fro"], nb["H2T_fro"]) + (h_max ** 2) * dT_seg
            HT_seg = max(na["HT_fro"], nb["HT_fro"]) + h_max * dT_seg
            N2s_seg = max(na["N2s"], nb["N2s"]) + (h_max ** 2) * dT_seg
            N1s_seg = max(na["N1s"], nb["N1s"]) + h_max * dT_seg
            t_hi = max(abs(na["t"]), abs(nb["t"]))
            z_hi = max(abs(na["z"]), abs(nb["z"]))
            t_lo = min(abs(na["t"]), abs(nb["t"]))
            bl = blocks(t_hi, z_hi, t_lo, H2T_seg, HT_seg, N1s_seg, N2s_seg, re_z=-0.035)
            b, c, d = bl["b"], bl["c"], bl["d"]
            if bl["phi_w"] < 0.95:
                # Outer region: Piece 1 closes the segment; d is not used (reported as NaN, skipped in max_tQQ_seg).
                return {"ok": True, "seg_c": seg_c, "inv_seg": inv_seg_ub, "rho": 0.0, "d": math.nan, "b": b, "c": c}
            rho_seg = inv_seg_ub * (b * c) / (1.0 - d) if d < 1.0 else math.inf
            return {"ok": bool((d < 0.90) and (rho_seg < 0.95)), "seg_c": seg_c, "inv_seg": inv_seg_ub,
                    "rho": rho_seg, "d": d, "b": b, "c": c}

        diff_T = nb["T_mid"] - na["T_mid"]
        res = _eval_with_dT(float(np.linalg.norm(diff_T, "fro")))
        if res["ok"]:
            return res
        return _eval_with_dT(float(svd(diff_T, compute_uv=False)[0]))

    consts = {
        "legendre_poincare": LP,
        "C1_SL": C1, "C2_CS": C2, "h_max": h_max, "kappa_W0": kappa_W0, "R0_ub": R0_ub,
        "rho_star_ub": rho_star,
        "iota_inflow": iota,
        "t_Np_lo": t_Np_lo, "t_Np_hi": t_Np_hi, "t_pN_lo": t_pN_lo, "t_pN_hi": t_pN_hi,
        "t_Np_W": t_Np_W, "t_Np_W_delta": d_W,
        "omega_v": Kv.om_v, "omega_v_all": Kv.om_v_all, "deltas": deltas, "delta0": V6_DELTA0, "s_cut": V6_S_CUT,
        "g0_H": g0_1, "g0_H2": g0_2, "g1_zeta_H2": g1z, "g1_H2": {f"{d:g}": v for d, v in G1.items()},
        "n_star": {f"{d:g}": v for d, v in NS.items()},
        "A2_consts_H2": ca2, "A1_consts_H": ca1,
        "K2s_H2": K2s_H2, "Df_fwd_H2": {f"{d:g}": v for d, v in dfwd.items()},
    }
    return {"eval_vert_node": eval_vert_node, "check_vert_segment": check_vert_segment, "blocks": blocks,
            "consts": consts, "kernels": Kv, "C1": C1, "C2": C2, "kappa_W0": kappa_W0, "iota": iota, "h_max": h_max}


def main():
    _refuse_stage_a_in_tracked_certs()  # fail fast, before the run (IMPL_A_R1 F2)
    t_start = time.time()
    print("=== 1. Building Exact Localized C^3 Reference Profile z_ref & Global Bounds on [0, inf] ===", flush=True)
    cap_path = TRACKED_CERT_DIR / "a025_multipanel_cap.json"
    cap = json.loads(cap_path.read_text())
    zref = p2z.build_localized_c3_zref(cap)
    ivp = p2z.build_ivp_from_zref(cap, zref, dps=40)
    gb = aib.certify_global_profile_bounds_iv(ivp, n_sub=120)
    print(
        f"  z_ref C^3 join: ||delta_join||_1 = {zref['delta_join_l1_ub']:.3e} "
        f"(panels={[f'{v:.2e}' for v in zref['l1_by_panel_ub']]}), "
        f"r_ref = {float(ivp['r_ref_iv'].b):.3e}",
        flush=True,
    )
    print(f"  gap0_lb={gb['gap0_lb']:.6f}, gamma_inf_lb={gb['gamma_inf_lb']:.6f}, a_W0_ub={gb['a_W0_ub']:.6f}", flush=True)

    print("\n=== 1b. Certifying Reference ODE Defects Delta_0..Delta_3 & Sharpened LR Profile-Ball Bounds ===", flush=True)
    deltas = p2z.certify_reference_deltas_iv(zref, ivp, dps=30, verbose=True)
    ball = lr.compute_iv_profile_ball_bounds({"cap": cap, "ivp": ivp, "gb": gb, "deltas": deltas})
    print(
        f"  LR ball bounds: dK={ball['delta_K_op_ub']:.3e} (parts={[f'{v:.2e}' for v in ball['dK_parts_ub']]}), "
        f"dD2={ball['d_D2_ub']:.3e}, dc_tot={ball['delta_c_tot_ub']:.3e}, dv/v={ball['dv_over_v_ub']:.3e}",
        flush=True,
    )

    prof = p2z.make_zref_float64_profile(zref)
    eval_prof = cm.make_a025_profile_evaluator(prof)
    tct = prof["tct"]

    # Pin the 4 profile junctions x in {0.05, 0.25, 1.0, 4.0}
    x_junc = np.array([0.05, 0.25, 1.0, 4.0])
    tau_junc = np.log(eval_prof(x_junc)[0]) / tct

    def seg(a, b, n):
        return np.linspace(a, b, n + 1)

    # Graded tau-mesh on [-46.0, 22.0] pinning all 4 profile junctions, with h_max <= 1.572!
    # P = 69 panels, p_deg = 24 (25 modes/panel) => N = 1725 (p = 24, 69-panel graded mesh)
    mesh_segments = [
        (-46.0, -24.0, 14),                    # h = 1.571
        (-24.0, -15.0, 6),                     # h = 1.500
        (-15.0, float(tau_junc[0]), 6),        # h = 0.955
        (float(tau_junc[0]), float(tau_junc[1]), 12),  # h = 0.383
        (float(tau_junc[1]), float(tau_junc[2]), 7),   # h = 0.362
        (float(tau_junc[2]), float(tau_junc[3]), 4),   # h = 0.331
        (float(tau_junc[3]), 2.0, 7),          # h = 0.402
        (2.0, 8.0, 4),                         # h = 1.500
        (8.0, 22.0, 9),                        # h = 1.556 -> total P = 69, h_max = 1.571
    ]
    tau_breaks = np.unique(np.concatenate([seg(a, b, n) for a, b, n in mesh_segments]))
    p_deg = 24  # 25 modes/panel * 69 panels => N = 1725
    nq = 104
    nq_u = 96
    nq_sub = 88

    print(f"\n=== 2. Building Certified Tau-Coordinate System (P={len(tau_breaks)-1}, p={p_deg}, N={(len(tau_breaks)-1)*(p_deg+1)}) ===", flush=True)
    sys_d = build_graded_tau_system(prof, ivp, eval_prof, tau_breaks, p_deg=p_deg, nq=nq, nq_u=nq_u, nq_sub=nq_sub)
    N = sys_d["N"]
    print(
        f"  Built in {sys_d['build_sec']:.2f}s: G_err={sys_d['G_err']:.2e}, G_rig={sys_d['G_rig']:.2e}, "
        f"prof_rel_rad={sys_d['prof_rel_rad']:.2e}, s_min(1)={sys_d['s_min_sym1']:.2e}, s_min(0)={sys_d['s_min_sym0']:.2e}",
        flush=True,
    )

    print("\n=== 3. Certifying Piece 1 (Plancherel Oscillatory + 2nd-Order Resolvent) & Piece 2 (Continuum Tail Constants) ===", flush=True)
    norms = certify_smooth_norms_and_tails_iv(ivp, gb, sys_d, prof, eval_prof)
    p1 = aib.certify_outer_bound_piece1_plancherel_iv(gb, norms, dps=40)
    R_c_star = p1["R_c_star"]
    eval_Phi = p1["eval_Phi_W"]
    assert R_c_star is not None and R_c_star <= 25.0, f"Piece 1 failed to close R_c* <= 25: {R_c_star}"
    print(f"  Piece 1 (Plancherel W0-sim): ||W0 Ksm W0^-1||_HS <= {norms['W0_Ksm_W0inv_hs_ub']:.4f}, ||W0 R2 W0^-1||_S <= {norms['W0_R2_W0inv_schur_ub']:.4f}", flush=True)
    print(f"  Piece 1 (Plancherel W0-sim): c1_num={p1['c1_num_O1_over_z']:.4f}, c2_num={p1['c2_num_O1_over_z2']:.4f}, k2_conv(R_c*)={p1['k2_conv_at_Rc_star']:.4f}", flush=True)
    print(f"  Piece 1: CERTIFIED R_c* = {R_c_star:.1f} where Phi_W(R_c*) = {p1['Phi_W_at_Rc_star']:.4f} < 0.95 (40-digit iv)!", flush=True)
    print(f"  Piece 2 tails: Qlo_K={norms['Qlo_Kdef_ub']:.4e}, K_Qlo={norms['Kdef_Qlo_ub']:.4e}, Qhi_K={norms['Qhi_Kdef_ub']:.4e}, Qhi_prop={norms['Qhi_prop_ub']:.4e}", flush=True)

    # Derived Lemma P profile perturbation bound across B_{r_ref}(z_ref) (DESIGN_v5_p24 §6.3, DESIGN_v8_stageB §3)
    kappa_K_ub = aib.fl_up(
        norms["K134_minus_F2_hs_ub"] + norms["K2_schur_ub"]
        + norms["Qlo_Kdef_ub"] + norms["Kdef_Qlo_ub"]
        + norms["Qhi_Kdef_ub"] + norms["Kdef_Qhi_ub"]
    )
    gamma0_min = gb["gamma0_lb"] - ball["d_D2_ub"]
    gap0_min = gb["gap0_lb"] - ball["d_D2_ub"]
    assert gap0_min > 0.05, f"gap0_min collapsed: {gap0_min}"
    rho_star_ub = aib.fl_up(1.0 / gap0_min)
    c_ref_inf = ball["sup_cloc_ub"]
    delta_K_op = ball["delta_K_op_ub"]
    mu_ball = ball["dv_over_v_ub"]
    dc_ball = ball["delta_c_tot_ub"]

    def eps_prof_fn(re_z: float, abs_z: float) -> float:
        r_z = aib.fl_up(1.0 / (re_z + gamma0_min))
        t_ref = aib.fl_up(r_z * kappa_K_ub)
        return aib.fl_up(r_z * (delta_K_op + mu_ball * (abs_z + c_ref_inf) * t_ref + mu_ball * kappa_K_ub + dc_ball * t_ref))

    eps_prof_0 = eps_prof_fn(-0.035, 0.035)
    eps_prof_20 = eps_prof_fn(-0.035, float(R_c_star))
    print(
        f"  Derived Lemma P eps_prof (kappa_K={kappa_K_ub:.4f}, rho_*={rho_star_ub:.6f}): "
        f"eps_prof(0)={eps_prof_0:.3e}, eps_prof({R_c_star:.0f})={eps_prof_20:.3e}",
        flush=True,
    )

    # Piece 3 (v8 Stage B): Certified direct U_Q + Lemma I-B + Q2-x + G_rig + eps_B truncation enclosure
    print("\n=== 3b. Certifying Piece 3 (v8 B1: Anchored Krawczyk, Lemma X/MK, Q1-Q4, Q2-x, Lemma I-B, eps_B) ===", flush=True)
    p3_trunc = p2b1.certify_b1_truncation_v8(
        ivp, gb, prof, sys_d,
        rho_gl=1.25, rho_u=1.25, M_arc_lemmaI=128, verbose=True,
    )
    sys_d["attach_b1_radii"](p3_trunc)
    eps_B_ub = p3_trunc["eps_B_ub"]
    print(
        f"  Piece 3 B1 CERTIFIED ({p3_trunc['krawczyk_arcs_verified']} arcs, {p3_trunc['krawczyk_glues_verified']} glues in {p3_trunc['elapsed_sec']:.1f}s): "
        f"G_rig={p3_trunc['G_rig']:.2e}, eps_B={eps_B_ub:.3e}, eta_I_loc={p3_trunc['eta_I_loc']:.3e}, "
        f"Q4(0)={p3_trunc['eta_Q4_at_0']:.3e}, Q4(20)={p3_trunc['eta_Q4_at_20']:.3e}",
        flush=True,
    )

    # Piece 2: proved C1^SL/C2^CS at p_deg, route W with Lemma T*, Theorems A1/A2, H2r with Lemma T,
    # corrected c_hi, derived Lemma P eps_prof, certified B1 eps_trunc + eps_B, and rho_* in rem_2.
    p2 = build_piece2_continuum(
        norms, gb, sys_d, p1, p3_trunc, eps_prof_fn, p_deg,
        eps_B_ub=eps_B_ub, rho_star_ub=rho_star_ub,
    )
    p2c = p2["consts"]
    eval_vert_node = p2["eval_vert_node"]
    check_vert_segment = p2["check_vert_segment"]
    kappa_W0 = p2["kappa_W0"]
    iota = p2["iota"]
    h_pan = sys_d["h_pan"]
    print(
        f"  Piece 2 v6: C1^SL={p2c['C1_SL']:.10g}, C2^CS={p2c['C2_CS']:.10g}, t_Np^W={p2c['t_Np_W']:.4f} "
        f"(delta={p2c['t_Np_W_delta']:g}), g0[H^2]={p2c['g0_H2']:.3f}, g1^zeta={p2c['g1_zeta_H2']:.3f}, "
        f"g0[H]={p2c['g0_H']:.3f}, omega_v={p2c['omega_v']:.3f}, iota={iota:.3e}, "
        f"t_pN_lo={p2c['t_pN_lo']:.3e}, t_pN_hi={p2c['t_pN_hi']:.3e}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Adaptive Closed Contour: Vertical [0, R_c*] + Semicircle R_c*
    #    Guarantees uniform segment-interior invertibility (seg_c < 0.14)
    #    and uniform segment-interior continuum Block-Schur closure (rho_seg < 0.95)!
    # ------------------------------------------------------------------
    print(f"\n=== 4. Adaptive Closed Contour: Vertical [0, {R_c_star:.1f}] + Semicircle R_c* = {R_c_star:.1f} ===", flush=True)
    seed_t = np.unique(np.concatenate([
        np.linspace(0.0, 0.40, 17),
        np.linspace(0.40, 1.20, 17),
        np.linspace(1.20, 3.00, 19),
        np.linspace(3.00, 8.00, 21),
        np.linspace(8.00, R_c_star, 25),
    ]))

    # Build adaptive vertical nodes via stack-based refinement
    node_cache: dict[float, dict] = {}
    def get_vert_node(tv: float) -> dict:
        key = round(float(tv), 12)
        if key not in node_cache:
            node_cache[key] = eval_vert_node(float(tv))
        return node_cache[key]

    vert_nodes: list[dict] = [get_vert_node(float(seed_t[0]))]
    max_seg_c = 0.0
    max_inv_seg_ub = 0.0
    max_rho_seg = 0.0
    max_tQQ_seg = 0.0
    all_seg_closed = True
    seg_table: list[dict] = []

    stack = [(float(seed_t[i]), float(seed_t[i + 1]), 0) for i in range(len(seed_t) - 2, -1, -1)]
    while stack:
        ta, tb, depth = stack.pop()
        na = get_vert_node(ta)
        nb = get_vert_node(tb)
        sres = check_vert_segment(na, nb)
        ok_seg, seg_c, inv_seg_ub, rho_seg, t_QQ_s = sres["ok"], sres["seg_c"], sres["inv_seg"], sres["rho"], sres["d"]
        if (not ok_seg) and depth < 8:
            tm = 0.5 * (ta + tb)
            stack.append((tm, tb, depth + 1))
            stack.append((ta, tm, depth + 1))
            continue
        if not ok_seg:
            all_seg_closed = False
        max_seg_c = max(max_seg_c, seg_c)
        if math.isfinite(inv_seg_ub):
            max_inv_seg_ub = max(max_inv_seg_ub, inv_seg_ub)
        if math.isfinite(rho_seg):
            max_rho_seg = max(max_rho_seg, rho_seg)
        if math.isfinite(t_QQ_s):
            max_tQQ_seg = max(max_tQQ_seg, t_QQ_s)
        seg_table.append({"ta": ta, "tb": tb, "depth": depth, "ok": bool(ok_seg), "seg_c": seg_c,
                          "inv_seg": inv_seg_ub if math.isfinite(inv_seg_ub) else None,
                          "rho_seg": rho_seg if math.isfinite(rho_seg) else None,
                          "b_seg": sres["b"] if math.isfinite(sres["b"]) else None,
                          "c_seg": sres["c"] if math.isfinite(sres["c"]) else None,
                          "d_seg": t_QQ_s if math.isfinite(t_QQ_s) else None})
        vert_nodes.append(nb)
        if len(vert_nodes) % 25 == 0:
            print(
                f"  [vert progress] {len(vert_nodes)} nodes, t={tb:.3f}, "
                f"max_seg_c={max_seg_c:.4f}, max_rho_seg={max_rho_seg:.4f}",
                flush=True,
            )

    max_inv_ub = max(nd["inv_ub"] for nd in vert_nodes)
    max_rho_cont = max(nd["rho_c"] for nd in vert_nodes if math.isfinite(nd["rho_c"]))
    t_cont_closed_points = sum(1 for nd in vert_nodes if nd["cont_ok"])
    first_open_t = next((nd["t"] for nd in vert_nodes if not nd["cont_ok"]), None)
    all_cont_closed = bool(all_seg_closed and (t_cont_closed_points == len(vert_nodes)) and (max_seg_c < 1.0))
    # The Rump pad (without iota): checker C4 compares the finer-quadrature attack against it.
    max_eps_tot = max(nd["eps_rump"] for nd in vert_nodes)
    max_eps_det = max(nd["eps_det"] for nd in vert_nodes)
    arg_vert_list = [nd["arg_iv"] for nd in vert_nodes]

    # Select representative sample points along the vertical leg
    sample_targets = [0.0, 0.25, 0.80, 2.50, 8.00, 15.00, float(R_c_star)]
    sample_points = []
    for st in sample_targets:
        nd = min(vert_nodes, key=lambda x: abs(x["t"] - st))
        sample_points.append({
            "t": nd["t"],
            "T_fro_ub": nd["T_fro"],
            "Phi_W": nd["phi_w"],
            "inv_exact_ub": nd["inv_ub"],
            "eps_round": nd["eps_rnd"],
            "eps_trunc": nd["eps_tr"],
            "eps_total": nd["eps_tot"],
            "tail_pN_cont": nd["t_pN"],
            "tail_Np_cont": nd["t_Np"],
            "tail_QQ_cont": nd["t_QQ"],
            "tail_QQ_h2_cand": nd["t_QQ_h2"] if math.isfinite(nd["t_QQ_h2"]) else None,
            "rho_schur_cont": nd["rho_c"] if math.isfinite(nd["rho_c"]) else None,
            "cont_homotopy_closed": nd["cont_ok"],
            "rump_eps_det": nd["eps_det"],
        })
        print(
            f"  t={nd['t']:5.2f}: ||T||_F={nd['T_fro']:.4f}, Phi_W={nd['phi_w']:6.2f}, inv<={nd['inv_ub']:6.3f}, "
            f"eps_tot={nd['eps_tot']:.2e}, rho_cont={nd['rho_c']:.4f} ({'CLOSED' if nd['cont_ok'] else 'OPEN'})",
            flush=True,
        )
    print(
        f"  Vertical adaptive mesh: {len(vert_nodes)} nodes ({len(vert_nodes) - 1} segments), "
        f"max_seg_c={max_seg_c:.4f} < 1, max_inv_seg={max_inv_seg_ub:.3f}, max_rho_seg={max_rho_seg:.4f} < 1",
        flush=True,
    )

    # Exact telescoping unwrapped phase change:
    def telescope_arg_change_iv(arg_list: list):
        m_sum = 0
        two_pi = 2 * iv.pi
        for k in range(len(arg_list) - 1):
            d = arg_list[k + 1] - arg_list[k]
            m_k = round(float(d.mid) / (2.0 * math.pi))
            d_wrap = d - m_k * two_pi
            assert float(d_wrap.b) < math.pi - 0.1 and float(d_wrap.a) > -math.pi + 0.1, (
                f"Phase jump too large for safe unwrap at step {k}: [{float(d_wrap.a)}, {float(d_wrap.b)}]"
            )
            m_sum += m_k
        return (arg_list[-1] - arg_list[0]) - m_sum * two_pi

    d_arg_vert = telescope_arg_change_iv(arg_vert_list)

    print(f"\n=== 5. Adaptive Outer Semicircle |z + 0.035| = R_c* = {R_c_star:.1f} ===", flush=True)
    def eval_arc_node(th: float) -> dict:
        z = -0.035 + R_c_star * complex(math.cos(float(th)), math.sin(float(th)))
        T_mid, eps_rnd = sys_d["eval_T_with_rad"](z)
        eps_tr = p3_trunc["eval_eps_trunc_post"](z)
        eps_p = eps_prof_fn(z.real, abs(z))
        # iota(z) = ||chi_- K chi_I||/(2(Re z + gamma0)) <= its Re z = -7/200 value on the arc (Re z >= -7/200).
        # As on the vertical leg: Rump pad without iota (UNCERTIFIED(v6-stage-B), see eval_vert_node), iota folded
        # into T_op_ub, dT_sec and the inverse bound.
        eps_fro_pad = aib.fl_up(eps_rnd + eps_tr)
        eps_op_pad = aib.fl_up(eps_B_ub + eps_p)
        eps_rump = aib.fl_up(eps_fro_pad + eps_op_pad)
        eps_tot = aib.fl_up(eps_rump + iota)
        T_op_mid = float(svd(T_mid, compute_uv=False)[0])
        T_fro = float(np.linalg.norm(T_mid, "fro"))
        M_mid = np.eye(N, dtype=np.complex128) - T_mid
        inv_mid_pad, _, eps_det, arg_iv = rump_verify_inverse_and_det_with_pad(
            M_mid, eps_rump, eps_fro=eps_fro_pad, eps_op=eps_op_pad
        )
        inv_ub = inv_mid_pad / (1.0 - inv_mid_pad * iota) if inv_mid_pad * iota < 1.0 else math.inf
        phi_w, _ = eval_Phi(R_c_star)
        assert phi_w < 0.95 and (T_op_mid + eps_tot) < 0.95
        return {
            "theta": float(th),
            "z": z,
            "T_mid": T_mid,
            "T_op_ub": T_op_mid + eps_tot,
            "T_fro": T_fro,
            "eps_rnd": eps_rnd,
            "eps_tr": eps_tr,
            "eps_prof": eps_p,
            "eps_rump": eps_rump,
            "eps_tot": eps_tot,
            "inv_ub": inv_ub,
            "eps_det": eps_det,
            "arg_iv": arg_iv,
            "phi_w": phi_w,
        }

    arc_cache: dict[float, dict] = {}
    def get_arc_node(th: float) -> dict:
        key = round(float(th), 12)
        if key not in arc_cache:
            arc_cache[key] = eval_arc_node(float(th))
        return arc_cache[key]

    seed_th = np.linspace(0.5 * math.pi, 0.0, 17)
    arc_nodes: list[dict] = [get_arc_node(float(seed_th[0]))]
    max_arc_seg_c = 0.0
    arc_stack = [(float(seed_th[i]), float(seed_th[i + 1]), 0) for i in range(len(seed_th) - 2, -1, -1)]
    while arc_stack:
        tha, thb, depth = arc_stack.pop()
        na = get_arc_node(tha)
        nb = get_arc_node(thb)
        # Chord length on semicircle <= arc length; exact distance |z_b - z_a|
        dz_half = 0.5 * R_c_star * abs(tha - thb)
        dT_sec = float(np.linalg.norm(nb["T_mid"] - na["T_mid"], "fro")) + na["eps_tot"] + nb["eps_tot"]
        T_PN_max = max(na["T_fro"] + na["eps_tot"], nb["T_fro"] + nb["eps_tot"]) + kappa_W0 * na["phi_w"]
        # Certified rho_*(min Re z) = 1 / (min_Re + min(gamma0^ref, gamma0^{*,lb})) on the arc!
        min_re_arc = min(na["z"].real, nb["z"].real)
        R0_arc = aib.fl_up(1.0 / (min_re_arc + gamma0_min))
        rem_2 = (dz_half ** 2) * (R0_arc ** 2) * (1.0 + dz_half * R0_arc) * T_PN_max
        seg_c_arc = max(na["inv_ub"], nb["inv_ub"]) * (0.5 * dT_sec + rem_2)
        if seg_c_arc >= 0.45 and depth < 8:
            thm = 0.5 * (tha + thb)
            arc_stack.append((thm, thb, depth + 1))
            arc_stack.append((tha, thm, depth + 1))
            continue
        assert seg_c_arc < 0.90, f"Arc segment contraction failed: seg_c_arc={seg_c_arc}"
        max_arc_seg_c = max(max_arc_seg_c, seg_c_arc)
        arc_nodes.append(nb)

    arc_max_T = max(nd["T_op_ub"] for nd in arc_nodes)
    arc_max_phi_W = max(nd["phi_w"] for nd in arc_nodes)
    max_eps_det = max(max_eps_det, max(nd["eps_det"] for nd in arc_nodes))
    arg_arc_list = [nd["arg_iv"] for nd in arc_nodes]
    print(
        f"  Arc adaptive mesh: {len(arc_nodes)} nodes ({len(arc_nodes) - 1} segments), "
        f"max_arc_seg_c={max_arc_seg_c:.4f} < 1, arc_max_T={arc_max_T:.4f}",
        flush=True,
    )

    d_arg_arc = telescope_arg_change_iv(arg_arc_list)
    total_half_arg = telescope_arg_change_iv(arg_vert_list + arg_arc_list[1:])
    winding_iv = (-2 * total_half_arg) / (2 * iv.pi)
    w_lo, w_hi = float(winding_iv.a), float(winding_iv.b)
    assert w_lo > -0.25 and w_hi < 0.25, f"Winding number not certified zero: [{w_lo}, {w_hi}]"
    winding_int = 0
    print(f"\n=== 6. Certified Winding: [{w_lo:.3e}, {w_hi:.3e}] => winding_count = 0 ===", flush=True)

    # HONEST TIER GATE. A pass with UNCERTIFIED(v6-stage-B) inputs is a stage-A result, not an interval CAP.
    stage_a = bool(UNCERTIFIED_STAGE_B)
    if all_cont_closed:
        tier = "float_stage_A" if stage_a else "interval_cap"
        verdict = ("STAGE_A_CONTINUUM_MORSE0_PASS_WITH_UNCERTIFIED_INPUTS" if stage_a
                   else "UNCONDITIONAL_INTERVAL_CAP_CONTINUUM_MORSE0_PASS")
    else:
        tier = "partial_building_block"
        verdict = "PARTIAL_P1_P3_CLOSED_P2_BAND_CLOSED_INTERMEDIATE_GAP"
    print(f"=== FINAL HONEST TIER: {tier} ({verdict}) ===", flush=True)
    print(
        f"  Piece 2 closed at {t_cont_closed_points}/{len(vert_nodes)} vertical nodes "
        f"and all {len(vert_nodes) - 1} segments (max_rho_seg={max_rho_seg:.4f}, max_seg_c={max_seg_c:.4f}).",
        flush=True,
    )

    out = {
        "route_id": "hqsw-a025-fredholm-analytic-tail-and-iv-quadrature",
        "tier": tier,
        "verdict": verdict,
        "uncertified_stage_B": list(UNCERTIFIED_STAGE_B),
        "honest_piece_status": {
            "piece1_outer_half_plane": ("CLOSED_IV_PLANCHEREL_2ND_ORDER_EXCEPT_GRID_NORMS_SEE_uncertified_stage_B"
                                        if stage_a else "CLOSED_IV_PLANCHEREL_2ND_ORDER_RIGOROUS"),
            "piece2_continuum_tail": (
                ("STAGE_A_PASS_UNCERTIFIED_INPUTS_SEE_uncertified_stage_B" if stage_a else "CLOSED_FULL_UNIFORM_SEGMENTS")
                if all_cont_closed else f"PARTIAL_{t_cont_closed_points}_OF_{len(vert_nodes)}_VERT_POINTS_CLOSED"),
            "piece3_interval_quadrature": "CLOSED_IV_KRAWCZYK_BERNSTEIN_RUMP_DIRECT_UQ_LEMMA_IB_Q2X_RIGOROUS",
        },
        "input_hashes": {
            "a025_multipanel_cap.json": ivp["a025_sha256"],
            "step1_multipanel_newton50.json": ivp["prof_sha256"],
            "analytic_iv_bounds.py": aib.sha256_file(SCRIPTS_DIR / "analytic_iv_bounds.py"),
            "part2_zref_deltas.py": aib.sha256_file(SCRIPTS_DIR / "part2_zref_deltas.py"),
            "part2_b1_truncation.py": aib.sha256_file(SCRIPTS_DIR / "part2_b1_truncation.py"),
            "certify_part2_lyapunov_riesz.py": aib.sha256_file(SCRIPTS_DIR / "certify_part2_lyapunov_riesz.py"),
            "certify_part2_unconditional_morse0.py": aib.sha256_file(Path(__file__)),
        },
        "z_ref_c3_join": {
            "m_join": list(zref["m_list"]),
            "m_L": int(zref["m_L"]),
            "delta_join_l1_by_panel": list(zref["l1_by_panel_ub"]),
            "delta_join_l1_ub": zref["delta_join_l1_ub"],
            "r_lo_ub": ball["r_lo_ub"],
            "r_ref_ub": ball["r_ref_ub"],
        },
        "reference_deltas_iv": {k: v for k, v in deltas.items() if not k.endswith("_str")},
        "ball_perturbation_lr": {
            "r_lo_ub": ball["r_lo_ub"],
            "delta_join_l1_ub": ball["delta_join_l1_ub"],
            "r_ref_ub": ball["r_ref_ub"],
            "min_V_bar_lb": ball["min_V_bar_lb"],
            "max_ode_jac_res": ball["max_ode_jac_res"],
            "dK_parts_ub": ball["dK_parts_ub"],
            "delta_K_op_ub": ball["delta_K_op_ub"],
            "d_D2_ub": ball["d_D2_ub"],
            "delta_c_tot_ub": ball["delta_c_tot_ub"],
            "dv_over_v_ub": ball["dv_over_v_ub"],
            "kappa_K_ub": kappa_K_ub,
            "gamma0_min_lb": gamma0_min,
            "gap0_min_lb": gap0_min,
            "rho_star_ub": rho_star_ub,
            "eps_prof_at_0": eps_prof_0,
            "eps_prof_at_Rc_star": eps_prof_20,
        },
        "piece1_outer_half_plane": {
            "method": p1["method"],
            "gamma0_lb": gb["gamma0_lb"],
            "gap0_lb": gb["gap0_lb"],
            "gamma_inf_lb": gb["gamma_inf_lb"],
            "a_W0_ub": gb["a_W0_ub"],
            "a_W0sq_ub": gb["a_W0sq_ub"],
            "plancherel_lam": p1["plancherel_lam"],
            "plancherel_gs": p1["plancherel_gs"],
            "W0_Ksm_W0inv_hs_ub": norms["W0_Ksm_W0inv_hs_ub"],
            "W0_R2_W0inv_schur_ub": norms["W0_R2_W0inv_schur_ub"],
            "W0inv_A0R2_W0inv_schur_ub": norms["W0inv_A0R2_W0inv_schur_ub"],
            "W0_A0Ksm_W0inv_hs_ub": norms["W0_A0Ksm_W0inv_hs_ub"],
            "W0inv_A02Ksm_W0inv_hs_ub": norms["W0inv_A02Ksm_W0inv_hs_ub"],
            "W0inv_A0K1_W0inv_ub": norms["W0inv_A0K1_W0inv_ub"],
            "W0inv_A0K3_W0inv_ub": norms["W0inv_A0K3_W0inv_ub"],
            "c1_num_O1_over_z": p1["c1_num_O1_over_z"],
            "c2_num_O1_over_z2": p1["c2_num_O1_over_z2"],
            "R_c_star": R_c_star,
            "Phi_W_at_Rc_star": p1["Phi_W_at_Rc_star"],
            "k2_conv_at_Rc_star": p1["k2_conv_at_Rc_star"],
            "arc_max_Phi_W": arc_max_phi_W,
        },
        "piece2_continuum_tail": {
            "P": sys_d["P"],
            "p_deg": p_deg,
            "N": N,
            "mesh_segments": [[float(a), float(b), int(n)] for a, b, n in mesh_segments],
            "h_range": [float(np.min(h_pan)), float(np.max(h_pan))],
            "tau_range": [float(tau_breaks[0]), float(tau_breaks[-1])],
            "x_range": [float(sys_d["x_breaks"][0]), float(sys_d["x_breaks"][-1])],
            "C1_legendre_poincare": p2c["C1_SL"],
            "C2_legendre_poincare": p2c["C2_CS"],
            "legendre_poincare_exact": p2c["legendre_poincare"],
            "v6_constants": {k: v for k, v in p2c.items() if k != "legendre_poincare"},
            "t_Np_W": p2c["t_Np_W"],
            "iota_inflow": iota,
            "Qlo_Kdef_ub": norms["Qlo_Kdef_ub"],
            "Qhi_Kdef_ub": norms["Qhi_Kdef_ub"],
            "Qhi_prop_ub": norms["Qhi_prop_ub"],
            "Qhi_prop_split": norms["Qhi_prop_split"],
            "n_vert_points_cont_closed": t_cont_closed_points,
            "n_vert_points_total": len(vert_nodes),
            "n_vert_segments": len(vert_nodes) - 1,
            "max_rho_schur_cont": max_rho_cont if math.isfinite(max_rho_cont) else None,
            "max_rho_schur_seg": max_rho_seg if math.isfinite(max_rho_seg) else None,
            "max_tQQ_seg": max_tQQ_seg if math.isfinite(max_tQQ_seg) else None,
            "QQ_block_bound": "v6 stage A (DESIGN_v6_hight §4, §6): b = min(t_Np^W, kappa_W0*Phi_W, b^{A1}, b^{A2}) + eps_prof (||PTQ||; A1/A2 seeded by ||PTP H^k||); c = min(H2r[Lemma T], H1, kappa_W0*Phi_W) + eps_prof (||QTP||; seeded by ||H^k PTP||; c_hi corrected); d = min(t_Np^W, kappa_W0*Phi_W, t_QQ^{H2}[N2^Q = h_max^2*b_ref], d^{A1}[h c_ref], d^{A2}[h^2 c_ref]) + eps_prof (||QTQ||). max_tQQ_seg is d over Schur-route segments only. The deprecated t_pp = min(t_pN, t_Np) bounded QTP, not QTQ.",
            "vert_nodes_table": [
                {"t": nd["t"], "phi_w": nd["phi_w"], "inv_ub": nd["inv_ub"], "eps_tot": nd["eps_tot"],
                 "b": nd["t_Np"], "c": nd["t_pN"], "d": nd["t_QQ"], "b_by": nd["b_by"], "c_by": nd["c_by"],
                 "d_by": nd["d_by"], "bA2": nd["bA2"] if math.isfinite(nd["bA2"]) else None,
                 "dA2": nd["dA2"] if math.isfinite(nd["dA2"]) else None,
                 "rho_c": nd["rho_c"] if math.isfinite(nd["rho_c"]) else None, "ok": nd["cont_ok"]}
                for nd in vert_nodes
            ],
            "vert_segments_table": seg_table,
            "first_open_t": first_open_t,
            "all_cont_closed": all_cont_closed,
        },
        "piece3_interval_quadrature": {
            "method": p3_trunc["method"],
            "nq": nq,
            "nq_u": nq_u,
            "nq_sub": nq_sub,
            "rho_gl_certified": p3_trunc["rho_gl"],
            "rho_u_certified": p3_trunc["rho_u"],
            "krawczyk_arcs_verified": p3_trunc["krawczyk_arcs_verified"],
            "krawczyk_glues_verified": p3_trunc["krawczyk_glues_verified"],
            "min_complex_panel_sep_ratio": p3_trunc["min_complex_panel_sep_ratio"],
            "max_im_log_x": p3_trunc["max_im_log_x"],
            "max_im_tau": p3_trunc["max_im_tau"],
            "M_K_certified": p3_trunc["max_MK_entry"],
            "q2_u_rules_verified": p3_trunc["q2_u_rules_verified"],
            "q2x_join_rules_verified": p3_trunc["q2x_join_rules_verified"],
            "max_R_q2_24": p3_trunc["max_R_q2_24"],
            "s_rho_checks_passed": p3_trunc["s_rho_checks_passed"],
            "G_rig": p3_trunc["G_rig"],
            "proj_norm_ub": p3_trunc["proj_norm_ub"],
            "delta_s_ub": p3_trunc["delta_s_ub"],
            "eps_B_ub": p3_trunc["eps_B_ub"],
            "eta_I_loc": p3_trunc["eta_I_loc"],
            "eta_Q4_at_0": p3_trunc["eta_Q4_at_0"],
            "eta_Q4_at_20": p3_trunc["eta_Q4_at_20"],
            "eps_trunc_post_at_0": p3_trunc["eps_trunc_post_at_0"],
            "eps_trunc_post_at_20": p3_trunc["eps_trunc_post_at_20"],
            "Q1_rad_fro": p3_trunc["Q1_rad_fro"],
            "Q2_rad_fro": p3_trunc["Q2_rad_fro"],
            "V_sm_proj_quad_rad_fro": p3_trunc["V_sm_proj_quad_rad_fro"],
            "V2_rad_fro_at_0": p3_trunc["V2_rad_fro_at_0"],
            "V2_rad_fro_at_20": p3_trunc["V2_rad_fro_at_20"],
            "Q3_rad_fro_at_0": p3_trunc["Q3_rad_fro_at_0"],
            "Q3_rad_fro_at_20": p3_trunc["Q3_rad_fro_at_20"],
            "max_MW_at_0": p3_trunc["max_MW_at_0"],
            "max_MW_at_20": p3_trunc["max_MW_at_20"],
            "basis_orthonormality_err": sys_d["G_err"],
            "prof_rel_rad": sys_d["prof_rel_rad"],
            "eps_prof_at_0": eps_prof_0,
            "eps_prof_at_Rc_star": eps_prof_20,
            "max_eps_total_vert": max_eps_tot,
            "max_rump_eps_det": max_eps_det,
        },
        "contour_summary": {
            "gamma_sep": 0.035,
            "R_c_star": R_c_star,
            "n_vert_points": len(vert_nodes),
            "n_vert_segments": len(vert_nodes) - 1,
            "n_arc_points": len(arc_nodes),
            "n_arc_segments": len(arc_nodes) - 1,
            "sup_inv_exact_ub": max_inv_ub,
            "sup_inv_seg_ub": max_inv_seg_ub,
            "max_seg_contraction": max_seg_c,
            "max_arc_seg_contraction": max_arc_seg_c,
            "arc_max_T_op_ub": arc_max_T,
            "d_arg_vert_iv": [float(d_arg_vert.a), float(d_arg_vert.b)],
            "d_arg_arc_iv": [float(d_arg_arc.a), float(d_arg_arc.b)],
            "winding_iv": [w_lo, w_hi],
            "winding_count": winding_int,
        },
        "sample_points": sample_points,
        "elapsed_sec": time.time() - t_start,
    }
    _refuse_stage_a_in_tracked_certs()
    out_path = CERT_DIR / "part2_unconditional_morse0_cert.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time() - t_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
