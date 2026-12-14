#!/usr/bin/env python3
"""
Step 3: 60-digit mpmath.iv Conditional DWR Certification & Symmetry-Mode Verification
for HQSW half-plane alpha = 0.25 weighted L^(2) (beta_w = 1.24, N = 400).

Verifies:
  1. Trap 2 (Symmetry-mode identity): the two rank-2 deflated eigenmodes match the exact
     analytic time-shift (lambda=+1) and scaling (lambda=0) modes eta_1'', eta_0'' with
     cosine similarity > 0.999.
  2. Global dissipativity of A_0 and peeled core A_1 = L_def - U_r V_r^T via exact
     Rump IEEE-754 verified Cholesky (BIT 2006 Thm. 3.1).
  3. 60-digit mpmath.iv Dual-Weighted Residual (DWR) certification at worst contour point
     z* = -0.035 + 0.12i (and z_0 = -0.035):
       M(z) = I_r - V_r^T (z - A_1)^{-1} U_r
            = I_r - V_r^T Y_bar + Z_bar^* R_Y - R_Z^* (z - A_1)^{-1} R_Y,
     certifying r_Y, r_Z, ||M_DWR(z)^{-1}||_2, DWR Neumann margin > 0, and
     Woodbury upper bound on ||(z - L_def)^{-1}||_2 in 60-digit mpmath.iv!

Tier: interval_cap_conditional_on_heuristic_profile
  (60-digit mpmath.iv + Rump Cholesky on the exact dyadic N=400 matrix built from the
   heuristic Step-1 profile; NOT an unconditional continuum stability certificate.)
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
from mpmath import iv
from scipy.linalg import cholesky, eig, eigh, solve_triangular, svd
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_beta import (
    OUT_DIR,
    build_weighted_L2_multipanel,
    gll_nodes_weights_diff,
    lagrange_eval_matrix,
    load_step1_profile,
    make_panel_breaks,
    make_profile_evaluator,
)


# ---------------------------------------------------------------------------
# 1. Exact Rump Verified IEEE-754 Cholesky (BIT 2006, Thm. 3.1)
# ---------------------------------------------------------------------------

def rump_verified_pd_f64(A: np.ndarray) -> tuple[bool, float]:
    n = A.shape[0]
    A_sym = 0.5 * (A + A.T)
    u_m = 2.0 ** -53
    gam = ((n + 6) * u_m) / (1.0 - (n + 6) * u_m)
    inv_1mg = 1.0 / (1.0 - gam)
    ew_est = float(np.min(eigh(A_sym, eigvals_only=True)))
    if ew_est <= 0.0:
        return False, ew_est
    tau = 0.5 * ew_est
    for _ in range(6):
        try:
            A_sh = A_sym.copy()
            A_sh[np.diag_indices(n)] -= tau
            L = cholesky(A_sh, lower=True)
        except np.linalg.LinAlgError:
            tau *= 0.25
            continue
        if not np.all(np.isfinite(L)):
            tau *= 0.25
            continue
        P_fl = L @ L.T
        R_fl = A_sh - P_fl
        AbsP_fl = np.abs(L) @ np.abs(L).T
        diag_sub_err = np.zeros((n, n), dtype=float)
        diag_sub_err[np.diag_indices(n)] = 2.0 * u_m * (np.abs(np.diag(A_sym)) + tau)
        B = (1.0 + 4.0 * u_m) * np.abs(R_fl) + (1.0 + 4.0 * u_m) * gam * inv_1mg * AbsP_fl + diag_sub_err
        row_sums = np.sum(B, axis=1) * (1.0 + gam) * inv_1mg
        err_inf = float(np.max(row_sums))
        if err_inf < tau:
            return True, tau - err_inf
        tau *= 0.5
    return False, -1.0


def rump_verified_max_eig_sym(S: np.ndarray, pad: float = 1e-6) -> float:
    S_sym = 0.5 * (S + S.T)
    est = float(np.max(eigh(S_sym, eigvals_only=True)))
    n = S_sym.shape[0]
    for mult in (1.0, 4.0, 16.0, 64.0, 256.0):
        cand = est + mult * pad
        M = cand * np.eye(n) - S_sym
        ok, margin = rump_verified_pd_f64(M)
        if ok and margin > 0.0:
            return cand
    raise RuntimeError(f"Rump verified max eig failed near {est}")


def rump_verified_op_norm(M: np.ndarray, pad: float = 1e-6) -> float:
    if np.iscomplexobj(M):
        M_r = np.block([[M.real, -M.imag], [M.imag, M.real]])
    else:
        M_r = M
    m, n = M_r.shape
    s_est = float(svd(M_r, compute_uv=False)[0])
    pad_eff = max(pad, 1e-7 * s_est)
    for mult in (1.0, 4.0, 16.0, 64.0, 256.0):
        cand = s_est + mult * pad_eff
        JW = np.zeros((m + n, m + n), dtype=float)
        JW[np.diag_indices(m + n)] = cand
        JW[:m, m:] = M_r
        JW[m:, :m] = M_r.T
        ok, margin = rump_verified_pd_f64(JW)
        if ok and margin > 0.0:
            return cand
    raise RuntimeError(f"Rump verified op norm failed near {s_est}")


# ---------------------------------------------------------------------------
# 2. Analytic Symmetry Mode Projection (Trap 2 Verification)
# ---------------------------------------------------------------------------

def project_analytic_symmetry_modes(prof: dict, beta_w: float, P: int = 20, p_deg: int = 20, L_map: float = 2.0, x_max: float = 2e4):
    """
    Project exact analytic symmetry modes onto the orthonormal basis Phi:
      - Time-shift (lambda = +1): eta_1(x) = tct * Theta - tcl * x * Theta'
          => eta_1''(x) = (tct - 2*tcl) * Theta'' - tcl * x * Theta'''
      - Spatial scaling (lambda = 0): eta_0(x) = 2*alpha * Theta + x * Theta'
          => eta_0''(x) = (2*alpha + 2) * Theta'' + x * Theta'''
    Returns unit vectors (c_sym1, c_sym0) in orthonormal Galerkin coordinates.
    """
    N = P * p_deg
    s_breaks = make_panel_breaks(P, L_map=L_map, x_max=x_max)
    tau_gll, _, _, V_gll = gll_nodes_weights_diff(p_deg)
    t_gl, w_gl = roots_legendre(24)
    E_gl = lagrange_eval_matrix(tau_gll, V_gll, t_gl)
    M_ref = (E_gl.T * w_gl) @ E_gl
    eval_prof = make_profile_evaluator(prof)

    G = np.zeros((N, N), dtype=np.float64)
    rhs1 = np.zeros(N, dtype=np.float64)
    rhs0 = np.zeros(N, dtype=np.float64)
    tcl, tct, alpha = prof["tcl"], prof["tct"], prof["alpha"]

    for e in range(P):
        a_e, b_e = s_breaks[e], s_breaks[e + 1]
        he = 0.5 * (b_e - a_e)
        se = a_e + he * (1.0 + t_gl)
        we = he * w_gl
        xe = L_map * se / (1.0 - se)

        if e == 0:
            loc = np.arange(1, p_deg + 1)
            glob = np.arange(0, p_deg)
        else:
            loc = np.arange(0, p_deg + 1)
            glob = e * p_deg - 1 + loc

        G[np.ix_(glob, glob)] += L_map * he * M_ref[np.ix_(loc, loc)]
        _, _, _, _, th2, th3 = eval_prof(xe)
        g2_sym1 = (tct - 2.0 * tcl) * th2 - tcl * xe * th3
        g2_sym0 = (2.0 - 2.0 * alpha) * th2 + xe * th3
        w_half = (1.0 + xe * xe) ** (0.5 * beta_w)
        # <w_2^{1/2} g2, h_i> = int w_2^{1/2} g2 * (1-s) tilde_h_i * L/(1-s)^2 ds
        row_wt = we * L_map * w_half / (1.0 - se)
        rhs1[glob] += (E_gl[:, loc].T * row_wt) @ g2_sym1
        rhs0[glob] += (E_gl[:, loc].T * row_wt) @ g2_sym0

    R = cholesky(G, lower=False)
    c1 = solve_triangular(R, rhs1, trans="T", lower=False)
    c0 = solve_triangular(R, rhs0, trans="T", lower=False)
    c1 /= np.linalg.norm(c1)
    c0 /= np.linalg.norm(c0)
    return c1, c0


# ---------------------------------------------------------------------------
# 3. 60-Digit mpmath.iv DWR Certification at a Contour Point z
# ---------------------------------------------------------------------------

def certify_dwr_point_iv(
    A1: np.ndarray,
    U_r: np.ndarray,
    V_r: np.ndarray,
    z: complex,
    gamma1_cert: float,
    gamma_sep: float,
    dps: int = 60,
) -> dict:
    """Enclose the Woodbury solve for dyadic A1, U_r, V_r using a DWR residual."""
    from hqsw_interval import hi, lo
    iv.dps = dps
    t0 = time.time()
    n, r = U_r.shape
    gap = lo(iv.mpf(gamma1_cert) - iv.mpf(gamma_sep))
    assert gap > 0.0

    # Float64 witnesses (exact dyadic numbers!)
    B = z * np.eye(n, dtype=np.complex128) - A1.astype(np.complex128)
    Y_bar = np.linalg.solve(B, U_r.astype(np.complex128))
    Z_bar = np.linalg.solve(B.conj().T, V_r.astype(np.complex128))

    # Bound both components of the residual. The factor 16(n+4)u
    # dominates gamma_(8n+16) for the complex product and subtraction,
    # including formation of B and rounding of the positive majorant.
    u_m = 2.0 ** -53
    assert n <= 400
    zr, zi = float(z.real), float(z.imag)
    RY_fl = B @ Y_bar - U_r
    RZ_fl = B.conj().T @ Z_bar - V_r

    def residual_error(A, W, rhs, residual):
        scale = np.abs(A) @ np.abs(W) + abs(z) * np.abs(W) + np.abs(rhs)
        radius = 16 * (n + 4) * u_m * scale
        # The Frobenius norm of the componentwise error is at most
        # sqrt(2) times that of the radii. Use 2 for reduction rounding.
        return radius, hi(iv.mpf(rump_verified_op_norm(residual)) +
                          2 * iv.mpf(float(np.linalg.norm(radius, "fro"))))

    err_Y, rY_ub = residual_error(A1, Y_bar, U_r, RY_fl)
    _, rZ_ub = residual_error(A1.T, Z_bar, V_r, RZ_fl)

    # Full 60-digit mpmath.iv enclosure of M_DWR = I_r - V_r^T Y_bar + Z_bar^* R_Y!
    M_fl = np.eye(r, dtype=np.complex128) - V_r.T @ Y_bar + Z_bar.conj().T @ RY_fl
    X_fl = np.linalg.inv(M_fl)  # float64 approximate inverse of M_DWR

    # Build exact 60-digit iv enclosure of M_DWR (r x r, r = 48):
    # M_DWR = I_r - V_r^T Y_bar + Z_bar^* R_Y
    # Convert V_r, Y_bar, Z_bar, RY_iv to 60-digit iv!
    Vr_iv = [[iv.mpf(float(V_r[k, i])) for k in range(n)] for i in range(r)]
    Yr_iv = [[iv.mpf(float(Y_bar[k, j].real)) for k in range(n)] for j in range(r)]
    Yi_iv = [[iv.mpf(float(Y_bar[k, j].imag)) for k in range(n)] for j in range(r)]
    Zr_iv = [[iv.mpf(float(Z_bar[k, i].real)) for k in range(n)] for i in range(r)]
    Zi_iv = [[iv.mpf(float(Z_bar[k, i].imag)) for k in range(n)] for i in range(r)]
    def enclose_residual(values):
        return [[iv.mpf(float(values[k, j])) + iv.mpf([-1, 1]) * float(err_Y[k, j])
                 for k in range(n)] for j in range(r)]

    RYr_iv, RYi_iv = enclose_residual(RY_fl.real), enclose_residual(RY_fl.imag)

    Mr_iv = [[iv.mpf(0)] * r for _ in range(r)]
    Mi_iv = [[iv.mpf(0)] * r for _ in range(r)]
    for i in range(r):
        v_i = Vr_iv[i]
        zr_i = Zr_iv[i]
        zi_i = Zi_iv[i]
        for j in range(r):
            yr_j = Yr_iv[j]
            yi_j = Yi_iv[j]
            ryr_j = RYr_iv[j]
            ryi_j = RYi_iv[j]
            sr = iv.mpf(1) if i == j else iv.mpf(0)
            si = iv.mpf(0)
            for k in range(n):
                # - V_r[k,i] * Y_bar[k,j] + conj(Z_bar[k,i]) * R_Y[k,j]
                sr += -v_i[k] * yr_j[k] + (zr_i[k] * ryr_j[k] + zi_i[k] * ryi_j[k])
                si += -v_i[k] * yi_j[k] + (zr_i[k] * ryi_j[k] - zi_i[k] * ryr_j[k])
            Mr_iv[i][j] = sr
            Mi_iv[i][j] = si

    # Certify ||I_r - X_fl @ M_DWR||_F in 60-digit iv!
    Xr_iv = [[iv.mpf(float(X_fl[i, k].real)) for k in range(r)] for i in range(r)]
    Xi_iv = [[iv.mpf(float(X_fl[i, k].imag)) for k in range(r)] for i in range(r)]
    defect_sq = iv.mpf(0)
    for i in range(r):
        for j in range(r):
            sr = iv.mpf(1) if i == j else iv.mpf(0)
            si = iv.mpf(0)
            for k in range(r):
                sr -= Xr_iv[i][k] * Mr_iv[k][j] - Xi_iv[i][k] * Mi_iv[k][j]
                si -= Xr_iv[i][k] * Mi_iv[k][j] + Xi_iv[i][k] * Mr_iv[k][j]
            defect_sq += (sr ** 2) + (si ** 2)
    defect_ub = hi(iv.sqrt(iv.mpf([0, defect_sq.b])))
    assert defect_ub < 1.0, f"60-digit iv M_DWR inversion defect >= 1: {defect_ub}"

    X_norm_ub = rump_verified_op_norm(X_fl)
    M_dwr_inv_ub = hi(iv.mpf(X_norm_ub) / (1 - iv.mpf(defect_ub)))

    # Exact DWR quadratic error bound: ||M(z) - M_DWR(z)||_2 <= r_Z * r_Y / gap
    dwr_err_iv = iv.mpf(rZ_ub) * iv.mpf(rY_ub) / iv.mpf(gap)
    dwr_contract_iv = iv.mpf(M_dwr_inv_ub) * dwr_err_iv
    dwr_contract_ub = hi(dwr_contract_iv)
    dwr_margin_lb = lo(iv.mpf(1) - dwr_contract_iv)
    assert dwr_margin_lb > 0.0, f"DWR margin <= 0: {dwr_margin_lb}"

    # Certified upper bound on ||M(z)^{-1}||_2 and Woodbury resolvent ||(z - L_def)^{-1}||_2!
    M_inv_ub = hi(iv.mpf(M_dwr_inv_ub) / (iv.mpf(1) - dwr_contract_iv))
    Y_norm_ub = rump_verified_op_norm(Y_bar)
    Z_norm_ub = rump_verified_op_norm(Z_bar)
    res_woodbury_ub = hi(
        (iv.mpf(1) / iv.mpf(gap)
         + (iv.mpf(Y_norm_ub) + iv.mpf(rY_ub) / iv.mpf(gap))
         * iv.mpf(M_inv_ub)
         * (iv.mpf(Z_norm_ub) + iv.mpf(rZ_ub) / iv.mpf(gap)))
    )

    return {
        "z": [zr, zi],
        "dps": dps,
        "rY_ub": rY_ub,
        "rZ_ub": rZ_ub,
        "dwr_quad_err_ub": hi(dwr_err_iv),
        "iv_M_dwr_defect_ub": defect_ub,
        "M_dwr_inv_ub": M_dwr_inv_ub,
        "dwr_contraction_ub": dwr_contract_ub,
        "dwr_margin_lb": dwr_margin_lb,
        "M_inv_cert_ub": M_inv_ub,
        "woodbury_resolvent_ub": res_woodbury_ub,
        "elapsed_sec": time.time() - t0,
    }


def main():
    if not __debug__:
        raise RuntimeError("Reference generation requires Python assertions")
    t0 = time.time()
    from hqsw_interval import hi, lo
    iv.dps = 60
    prof = load_step1_profile()
    beta_w = 1.24
    P, p_deg = 20, 20
    N = P * p_deg
    gamma_sep = 0.035
    mu_shift = -0.50

    print(f"Building weighted L^(2) at beta_w={beta_w}, N={N}...", flush=True)
    L_gal, A0_gal, _, meta = build_weighted_L2_multipanel(prof, beta_w=beta_w, P=P, p_deg=p_deg)

    # 1. Verify symmetry modes (Trap 2)
    c_sym1, c_sym0 = project_analytic_symmetry_modes(prof, beta_w=beta_w, P=P, p_deg=p_deg)
    w, vl, vr = eig(L_gal, left=True, right=True)
    idx = np.argsort(-w.real)
    w, vl, vr = w[idx], vl[:, idx], vr[:, idx]

    i_one = int(np.argmin(np.abs(w - 1.0)))
    w_tmp = np.abs(w - 0.0)
    w_tmp[i_one] = 1e9
    i_zero = int(np.argmin(w_tmp))

    v1 = vr[:, i_one].real.copy()
    v1 /= np.linalg.norm(v1)
    v0 = vr[:, i_zero].real.copy()
    v0 /= np.linalg.norm(v0)
    cos_1 = abs(float(np.dot(v1, c_sym1)))
    cos_0 = abs(float(np.dot(v0, c_sym0)))
    print(f"Trap-2 Symmetry Mode Check:", flush=True)
    print(f"  lambda_1 = {w[i_one].real:+.8f}{w[i_one].imag:+.2e}j | |<v_1, eta_1''>| = {cos_1:.8f}", flush=True)
    print(f"  lambda_0 = {w[i_zero].real:+.8f}{w[i_zero].imag:+.2e}j | |<v_0, eta_0''>| = {cos_0:.8f}", flush=True)
    assert cos_1 > 0.999 and cos_0 > 0.999, f"Symmetry mode mismatch: {cos_1}, {cos_0}"

    # 2. Rank-2 deflation + Rump Cholesky on A_0 and peeled A_1
    U2 = np.column_stack([vr[:, i_one].real, vr[:, i_zero].real])
    V2 = np.column_stack([vl[:, i_one].real, vl[:, i_zero].real])
    V2 = V2 @ np.linalg.inv(V2.T @ U2).T
    F2 = U2 @ np.diag([w[i_one].real - mu_shift, w[i_zero].real - mu_shift]) @ V2.T
    L_def = L_gal - F2

    # Allow for floating symmetrization of the exact dyadic matrices.
    u = 2.0 ** -53
    def symmetric_bound(matrix):
        value = rump_verified_max_eig_sym(0.5 * (matrix + matrix.T))
        return hi(iv.mpf(value) + iv.mpf(2*u) * float(np.linalg.norm(matrix, "fro")))

    sym_A0_ub = symmetric_bound(A0_gal)
    print(f"Rump-certified sym_max(A_0) <= {sym_A0_ub:+.8f} < 0", flush=True)
    assert sym_A0_ub < -0.16

    K_tot = L_def - A0_gal
    U, s, Vt = svd(K_tot, full_matrices=False)
    r = 48
    sq_s = np.sqrt(s[:r])
    U_r = U[:, :r] * sq_s[None, :]
    V_r = Vt[:r, :].T * sq_s[None, :]
    A1 = L_def - U_r @ V_r.T
    # Bound the difference between stored A1 and the exact peeled core.
    peel_error = hi(iv.mpf(4*u) * (float(np.linalg.norm(L_def, "fro")) +
                    (r + 2) * iv.mpf(float(np.linalg.norm(U_r, "fro"))) *
                    float(np.linalg.norm(V_r, "fro"))))
    gamma1_stored = -symmetric_bound(A1)
    sym_A1_ub = hi(iv.mpf(peel_error) - iv.mpf(gamma1_stored))
    gamma1_cert = -sym_A1_ub
    print(f"Rump-certified sym_max(A_1) (rank r={r}) <= {sym_A1_ub:+.8f} => gamma_1 >= {gamma1_cert:.8f} > {gamma_sep}", flush=True)
    assert gamma1_cert > gamma_sep + 0.05

    # 3. 60-digit mpmath.iv DWR certification at z_0 = -0.035 and z* = -0.035 + 0.12j!
    pts = [(-gamma_sep + 0.0j, "t0"), (-gamma_sep + 0.12j, "t_worst_0.12")]
    dwr_certs = {}
    for z_pt, label in pts:
        print(f"\nRunning 60-digit mpmath.iv DWR at {label} (z = {z_pt})...", flush=True)
        cert = certify_dwr_point_iv(A1, U_r, V_r, z_pt, gamma1_stored, gamma_sep, dps=60)
        # Transfer the dyadic solve back to L_def, including the decimal z point.
        raw = iv.mpf(cert["woodbury_resolvent_ub"])
        q = raw * (iv.mpf(peel_error) + 2*u)
        assert hi(q) < 1
        cert["woodbury_peeled_ub"] = hi(raw)
        cert["woodbury_resolvent_ub"] = hi(raw / (1 - q))
        dwr_certs[label] = cert
        print(
            f"  PASS ({cert['elapsed_sec']:.1f}s): r_Y<={cert['rY_ub']:.3e}, r_Z<={cert['rZ_ub']:.3e}, "
            f"DWR_err<={cert['dwr_quad_err_ub']:.3e}, ||M^-1||<={cert['M_inv_cert_ub']:.4f}, "
            f"DWR_margin>={cert['dwr_margin_lb']:.12f}, Woodbury_res<={cert['woodbury_resolvent_ub']:.3f}",
            flush=True,
        )

    out = {
        "tier": "interval_cap_conditional_on_heuristic_profile",
        "caveat": (
            "Conditional on the uncertified 50-digit heuristic Step-1 profile at alpha=0.25 "
            "and finite-dimensional N=400 multi-panel Galerkin discretization. "
            "NOT an unconditional continuum stability certificate."
        ),
        "route_id": "hqsw-weighted-l2-morse0",
        "alpha": 0.25,
        "N": N,
        "beta_w": beta_w,
        "gamma_sep": gamma_sep,
        "rank_r": r,
        "peel_error_ub": peel_error,
        "panels": P,
        "degree": p_deg,
        "deflation_shift": mu_shift,
        "matrix_sha256": {
            key: hashlib.sha256(matrix.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
            for key, matrix in (("L", L_gal), ("A0", A0_gal), ("F2", F2), ("L_def", L_def))
        },
        "input_hashes": {
            "step1_hp_newton.json": prof["sha256"],
            "scan_beta.py": hashlib.sha256(Path(__file__).resolve().with_name("scan_beta.py").read_bytes()).hexdigest(),
            "step3_dwr_iv_cert.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "symmetry_mode_verification": {
            "lam_one": [float(w[i_one].real), float(w[i_one].imag)],
            "lam_zero": [float(w[i_zero].real), float(w[i_zero].imag)],
            "cos_sim_time_shift_eta1pp": cos_1,
            "cos_sim_scaling_eta0pp": cos_0,
            "pass": bool(cos_1 > 0.999 and cos_0 > 0.999),
        },
        "rump_cholesky_dissipativity": {
            "sym_max_A0_ub": sym_A0_ub,
            "sym_max_A1_ub": sym_A1_ub,
            "gamma1_cert_lb": gamma1_cert,
            "gap_cert_lb": lo(iv.mpf(gamma1_cert) - iv.mpf(gamma_sep)),
        },
        "dwr_iv_60dps": dwr_certs,
        "total_elapsed_sec": time.time() - t0,
    }
    directory = Path(os.environ.get("HQSW_CERT_DIR") or Path(__file__).resolve().parents[1] / "certs")
    out_path = directory / "step3_dwr_iv_cert.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
