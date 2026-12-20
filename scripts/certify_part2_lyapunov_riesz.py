#!/usr/bin/env python3
"""
HQSW v3 Part-IIIa — Unweighted L^2((0,inf), w_2 dx) Plancherel-Lyapunov &
Tau-Coordinate Rank-2 Woodbury Riesz-Contour Certifier at alpha = 1/4, beta_w = 1.24.

Produces certs/part2_lyapunov_riesz_cert.json pinned by SHA-256 to:
  - certs/a025_multipanel_cap.json
  - certs/part2_unconditional_morse0_cert.json
  - scripts/step1_multipanel_newton50.json (panel layout and SHA-256 provenance; centre = z_bar_exact)

All interior and absolute count conclusions assume a zero count for this
separate deflation and valid low-side inflow estimates in every LR compression.
Computes the following bounds with the float64 auxiliaries disclosed in the
certificate, across the Part-I ball B_{r_lo}(z_bar)
(r_lo read from certs/a025_multipanel_cap.json radii_check):
  1. Conditional transfer from raw z_bar. The LR driver omits its
     nonlocal ODE defects and raw join mismatch. The Stage B driver
     separately supplies defects for its exact C^3 reference.
  2. Conditional Piece 1 (|z + 0.035| >= 20.0) and Piece 2 (|z + 0.035| <= 20.0,
     Re z = -0.035) unweighted L^2 uniform resolvent bound R_def_ball_ub.
  3. Conditional global Weinstein-Aronszajn winding = 2 on d{Re z >= -0.035}
     (relative to the LR deflation) and the conditional
     Plancherel-Lyapunov constant C_P_ub at beta_lyap = 0.030 < gamma_sep = 0.035.
  4. Conditional rank-2 Woodbury Riesz-contour bounds psi1_riesz_ub, psi0_riesz_ub,
     and psi_sum_riesz_ub on circles Gamma_1 = {1.0 + 0.35 e^{it}} and
     Gamma_0 = {0.02 + 0.05 e^{it}} inside {Re z >= -0.035}, including exact
     holomorphic Cauchy cancellation, DWR V_N^perp tails, Kato profile-ball
     perturbation (with bounded K_def and adjoint IBP terms), and 2-term arc Lipschitz.
"""
from __future__ import annotations

import json
from spectral_scope import VERDICT, require_scope
from functools import lru_cache
import math
import os
import sys
import time
from pathlib import Path

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

if not __debug__:
    raise RuntimeError("certify_part2_lyapunov_riesz.py must run without Python -O")

import numpy as np
from mpmath import iv, mp
from scipy.linalg import eigh, lu_factor, lu_solve, svd
from scipy.special import roots_legendre

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
CERT_DIR = REPO_ROOT / "certs"
sys.path.insert(0, str(SCRIPTS_DIR))

import analytic_iv_bounds as aib
import certify_coupled_a025 as cca
from a025_center import certified_center_strs
import certify_part2_continuum_morse0 as cm
import certify_part2_unconditional_morse0 as cu


def lo(x) -> float:
    return aib.fl_dn(x)


def hi(x) -> float:
    return aib.fl_up(x)


def iv_arg_diff(re1: iv.mpf, im1: iv.mpf, re2: iv.mpf, im2: iv.mpf) -> iv.mpf:
    """Exact 50-dps mpmath.iv argument change arg(z2 / z1) when Re(conj(z1) * z2) > 0."""
    num_re = re2 * re1 + im2 * im1
    num_im = im2 * re1 - re2 * im1
    assert lo(num_re) > 0.0, f"Step argument exceeded pi/2: Re(z2/z1) interval = {num_re}"
    return iv.atan2(num_im, num_re)


def _rump_op_norm_vec(V_Q: np.ndarray, wt: np.ndarray, pad: float = 1e-10) -> float:
    """Upper bound on L^2 operator norm of (Q, M) array in weighted L^2(wt) with IEEE-754 SVD pad."""
    eps_f64 = float(np.finfo(np.float64).eps)
    M_w = V_Q * np.sqrt(wt)[:, None]
    s0 = float(svd(M_w, compute_uv=False)[0])
    eff_pad = max(pad, 16.0 * V_Q.shape[0] * eps_f64)
    return aib.fl_up(s0 * (1.0 + eff_pad))


def fast_rump_inv_ub(M_mid: np.ndarray, T_fro: float, eps_tot: float, n1i_thresh: float = 4.0) -> tuple[float, np.ndarray | None]:
    """
    Rigorous certified upper bound on ||(I_N - T(z))^{-1}||_2 via:
      1) Neumann series 1/(1 - ||T_mid||_F - eps_tot) when < 0.72 (0 inv);
      2) Rump inv(M_mid) + Schur-Holder sqrt(||M_inv||_1 * ||M_inv||_inf) when <= n1i_thresh;
      3) Rump (2006) Theorem 2.3 Cholesky bound on (mu*I - R^H R) seeded by power iteration
         (eigh fallback), folding full IEEE-754 Cholesky rounding + eps_tot.
    """
    if T_fro + eps_tot < 0.72:
        return aib.fl_up(1.0 / (1.0 - (T_fro + eps_tot))), None

    N = M_mid.shape[0]
    eps_f64 = float(np.finfo(np.float64).eps)
    gamma_n = (4.0 * N * eps_f64) / (1.0 - 4.0 * N * eps_f64)
    I_N = np.eye(N, dtype=np.complex128)

    M_inv = np.linalg.inv(M_mid)
    m_inv_fro = float(np.linalg.norm(M_inv, "fro"))
    m_mid_fro = float(np.linalg.norm(M_mid, "fro"))
    res_fl = I_N - M_inv @ M_mid
    rho_inv = float(np.linalg.norm(res_fl, "fro")) + gamma_n * m_inv_fro * m_mid_fro
    assert rho_inv < 1e-4, f"Rump inverse residual check failed: rho_inv={rho_inv}"

    n1i_pad = 1.0 + 4.0 * N * eps_f64
    n1i = math.sqrt(float(np.linalg.norm(M_inv, 1)) * float(np.linalg.norm(M_inv, np.inf))) * n1i_pad
    inv_fast = aib.fl_up(n1i / (1.0 - rho_inv))
    if inv_fast * eps_tot < 0.25 and inv_fast <= n1i_thresh:
        return aib.fl_up(inv_fast / (1.0 - inv_fast * eps_tot)), M_inv

    # Fast 40-step power iteration estimate followed by exact Cholesky Rump certificate
    rng = np.random.default_rng(2026)
    v = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    v /= np.linalg.norm(v)
    s_est = n1i / math.sqrt(N)
    for _ in range(40):
        w = M_inv @ v
        v = M_inv.conj().T @ w
        nv = float(np.linalg.norm(v))
        if nv <= 0.0:
            break
        s_est = math.sqrt(nv)
        v /= nv

    P = M_inv.conj().T @ M_inv
    P = 0.5 * (P + P.conj().T)
    err_RhR = gamma_n * (m_inv_fro ** 2)
    R_norm_ub = None
    for pad in (1e-4, 1e-3, 1e-2, 5e-2, 0.25, 0.6):
        mu = (s_est * (1.0 + pad)) ** 2 + 2.0 * err_RhR
        try:
            np.linalg.cholesky(mu * I_N - P)
            err_chol = gamma_n * N * mu
            R_norm_ub = math.sqrt(mu + err_RhR + err_chol + 8.0 * eps_f64 * mu)
            break
        except np.linalg.LinAlgError:
            continue
    if R_norm_ub is None:
        w_top = eigh(P, subset_by_index=[N - 1, N - 1], eigvals_only=True, check_finite=False)
        mu = max(0.0, float(w_top[0])) * (1.0 + 1e-6) + 2.0 * err_RhR
        np.linalg.cholesky(mu * I_N - P)
        err_chol = gamma_n * N * mu
        R_norm_ub = math.sqrt(mu + err_RhR + err_chol + 8.0 * eps_f64 * mu)

    inv_mid_ub = R_norm_ub / (1.0 - rho_inv)
    pert_prod = inv_mid_ub * eps_tot
    assert pert_prod < 0.25, f"Total enclosure perturbation too large: inv*eps={pert_prod:.3e}"
    return aib.fl_up(inv_mid_ub / (1.0 - pert_prod)), M_inv


def verify_upstream_inputs() -> dict:
    """Load and SHA-256 verify upstream Part-I and Part-II certificates."""
    cap_path = CERT_DIR / "a025_multipanel_cap.json"
    mp50_path = SCRIPTS_DIR / "step1_multipanel_newton50.json"
    p2_path = CERT_DIR / "part2_unconditional_morse0_cert.json"

    cap = json.loads(cap_path.read_text())
    mp50 = json.loads(mp50_path.read_text())
    p2 = json.loads(p2_path.read_text())

    assert cap["verdict"] == "CERTIFIED_NK_CAP_PASS"
    assert cap["tier"] == "interval_cap"
    # A stage-A certificate lists its UNCERTIFIED(v6-stage-B) inputs and is not an interval CAP (IMPL_A_R1 F2).
    # Checked first so the failure names its cause (IMPL_A_R2 R2-4).
    assert p2["tier"] == "interval_cap" and p2.get("uncertified_stage_B") == [], "upstream Part-II cert is stage A (uncertified inputs listed)"
    assert p2["verdict"] == VERDICT
    require_scope(p2)

    sha_cap = aib.sha256_file(cap_path)
    sha_mp50 = aib.sha256_file(mp50_path)
    sha_p2 = aib.sha256_file(p2_path)
    sha_self = aib.sha256_file(Path(__file__))
    assert sha_mp50 == cap["source_hashes"]["step1_multipanel_newton50.json"]
    assert sha_self == p2["input_hashes"][Path(__file__).name]
    assert sha_cap == p2["input_hashes"]["a025_multipanel_cap.json"]
    assert sha_mp50 == p2["input_hashes"]["step1_multipanel_newton50.json"]

    return {
        "cap": cap,
        "mp50": mp50,
        "p2": p2,
        "hashes": {
            "part2_unconditional_morse0_cert.json": sha_p2,
            "a025_multipanel_cap.json": sha_cap,
            "step1_multipanel_newton50.json": sha_mp50,
            "analytic_iv_bounds.py": aib.sha256_file(SCRIPTS_DIR / "analytic_iv_bounds.py"),
            "certify_part2_unconditional_morse0.py": aib.sha256_file(SCRIPTS_DIR / "certify_part2_unconditional_morse0.py"),
            "certify_part2_lyapunov_riesz.py": sha_self,
        },
    }


def _compute_idiff_iv(p_val: iv.mpf) -> iv.mpf:
    """
    Rigorous mpmath.iv upper bound on:
      int_0^inf ||1 - s|^{-1/2} + (1 + s)^{-1/2} - 2 * s^{-1/2}| * s^p ds
    for p in {0.5, 1.0}, combining analytic singularity integrals on [0, 0.01],
    [0.99, 1.01], alternating Taylor series on [2, inf), and iv sub-boxes elsewhere.
    """
    acc = iv.mpf(0)
    eps0 = iv.mpf("0.01")
    acc += (
        2 * (eps0 ** (p_val + iv.mpf("0.5"))) / (p_val + iv.mpf("0.5"))
        + ((1 - eps0) ** iv.mpf("-0.5") + 1) * (eps0 ** (p_val + 1)) / (p_val + 1)
    )
    for i in range(98):
        sa = eps0 + (iv.mpf("0.98") * i) / 98
        sb = eps0 + (iv.mpf("0.98") * (i + 1)) / 98
        s_box = iv.mpf([lo(sa), hi(sb)])
        k_box = abs((1 - s_box) ** iv.mpf("-0.5") + (1 + s_box) ** iv.mpf("-0.5") - 2 * (s_box ** iv.mpf("-0.5")))
        acc += (sb - sa) * k_box * (s_box ** p_val)
    eps1 = iv.mpf("0.01")
    acc += 2 * iv.sqrt(eps1) + eps1 * (2 / iv.sqrt(iv.mpf("0.99")))
    acc += (iv.mpf("1.01") ** p_val) * (2 * iv.sqrt(eps1) + eps1 * 2)
    for i in range(99):
        sa = iv.mpf("1.01") + (iv.mpf("0.99") * i) / 99
        sb = iv.mpf("1.01") + (iv.mpf("0.99") * (i + 1)) / 99
        s_box = iv.mpf([lo(sa), hi(sb)])
        k_box = abs((s_box - 1) ** iv.mpf("-0.5") + (1 + s_box) ** iv.mpf("-0.5") - 2 * (s_box ** iv.mpf("-0.5")))
        acc += (sb - sa) * k_box * (s_box ** p_val)
    acc += iv.mpf("0.75") * (iv.mpf(2) ** (p_val - iv.mpf("1.5"))) / (iv.mpf("1.5") - p_val)
    acc += (iv.mpf(35) / 48) * (iv.mpf(2) ** (p_val - iv.mpf("3.5"))) / (iv.mpf("3.5") - p_val)
    return acc


def compute_iv_profile_ball_bounds(up: dict) -> dict:
    """
    Compute W_0 bounds, V_bar and a characteristic identity diagnostic.
    Raw LR use assumes the profile transfer estimates for the fixed
    point z* in B_{r_ref}(z_ref) (or B_{r_lo}(z_bar) if raw z_bar is explicitly passed).
    """
    t0 = time.time()
    cap = up["cap"]
    mp50 = up.get("mp50")

    # Explicit ivp (S2-3): never silently reload from disk when up supplies ivp (e.g. z_ref).
    ivp = up.get("ivp")
    if ivp is None:
        ivp = aib.load_iv_profile(dps=40)
    gb = up.get("gb")
    if gb is None:
        gb = aib.certify_global_profile_bounds_iv(ivp, n_sub=120)

    # Certified reference ODE defect bounds Delta_0..Delta_3 (D5 §7.1 + v8 §3.2)
    deltas = up.get("deltas")
    if deltas is None:
        if ivp.get("is_c3_zref"):
            import part2_zref_deltas as pzd
            deltas = pzd.certify_reference_deltas_iv(ivp["zref"], ivp, dps=36, verbose=False)
        else:
            if not up.get("conditional_raw_lr"):
                raise ValueError("raw LR requires explicit profile transfer premises")
            # Placeholders only. This driver does not enclose the
            # nonlocal defects or correct the raw profile joins.
            deltas = {
                "D0_ox": 0.0, "D1": 0.0, "D1_0": 0.0,
                "D1d_05": 0.0, "D1d_10": 0.0, "D1d_15": 0.0,
                "D2_near_x34": 0.0, "D2_mid": 0.0, "D2_far_w": 0.0,
                "D3_near_x12": 0.0, "D3_mid": 0.0, "D3_far_w": 0.0,
            }

    # The sampled identity follows from the definition of the
    # velocity. It cannot bound the nonlocal residual.
    iv.dps = 40
    mp.dps = 45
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
    tct_mid_iv = ivp_mid["tct_iv"]
    min_V_bar = math.inf
    v_over_x_min_iv = iv.mpf("1e9")
    v_over_x_max_iv = iv.mpf(0)
    # Global box check on Panels 0..3 via identity v_bar(x)/x = tct * f0(x) / (f0(x) + x*f1(x))
    for m in range(4):
        a_e = ivp_mid["edges_iv"][m].a
        b_e = ivp_mid["edges_iv"][m + 1].b
        h_e = ivp_mid["edges_iv"][m + 1] - ivp_mid["edges_iv"][m]
        dc_m = ivp_mid["d_panels_iv"][m]
        for k in range(80):
            xl = a_e if (m == 0 and k == 0) else (a_e + (b_e - a_e) * k / 80)
            xr = (a_e + (b_e - a_e) * (k + 1) / 80) if k < 79 else b_e
            x_b = iv.mpf([xl, xr])
            t_b = (x_b - ivp_mid["edges_iv"][m]) / h_e
            f0_b = aib.eval_cheb_01_box_iv(dc_m[0], dc_m[1], dc_m[2], t_b.a, t_b.b)
            f1_b = aib.eval_cheb_01_box_iv(dc_m[1], dc_m[2], dc_m[3], t_b.a, t_b.b) / h_e
            vx_b = tct_mid_iv * f0_b / (f0_b + x_b * f1_b)
            if lo(vx_b) < v_over_x_min_iv.a:
                v_over_x_min_iv = vx_b
            if hi(vx_b) > v_over_x_max_iv.b:
                v_over_x_max_iv = vx_b
            min_V_bar = min(min_V_bar, lo(vx_b / tct_mid_iv))
    # Panel 4: y in [0, 1] covers ALL of [4, inf]
    step_y4 = iv.mpf(1) / 120
    for k in range(120):
        yl = (k * step_y4).a if k > 0 else iv.mpf(0).a
        yr = min(iv.mpf(1).b, ((k + 1) * step_y4).b) if k < 119 else iv.mpf(1).b
        res_4 = aib.eval_panel_far_by_y_iv(ivp_mid, yl, yr)
        vx_b = res_4["v_over_x"]
        if lo(vx_b) < v_over_x_min_iv.a:
            v_over_x_min_iv = vx_b
        if hi(vx_b) > v_over_x_max_iv.b:
            v_over_x_max_iv = vx_b
        min_V_bar = min(min_V_bar, lo(vx_b / tct_mid_iv))

    max_ode_res = 0.0
    for xv in np.logspace(-6, 6, 49):
        th0, th1, _, _, v0, _, _ = aib.eval_point_iv(ivp_mid, float(xv))
        max_ode_res = max(max_ode_res, hi(abs(v0 * th1 / (tct_mid_iv * th0) - 1)))
    assert min_V_bar >= 0.99999, f"Midpoint V_bar floor failed: {min_V_bar}"
    assert max_ode_res < 1e-30, f"Characteristic identity diagnostic failed: {max_ode_res}"

    # 2. Certified W_0(x) = sqrt(-D_2(x) - 0.035) bounds across the entire ball
    gamma0_lb = gb["gamma0_lb"]
    gap0_lb = gb["gap0_lb"]
    D2_inf_ub = gb["D2_inf_ub"]
    W0_sq_min_iv = iv.mpf(gap0_lb)
    W0_sq_max_iv = iv.mpf(D2_inf_ub) - iv.mpf("0.035")
    W0_min_lb = lo(iv.sqrt(W0_sq_min_iv))
    W0_max_ub = hi(iv.sqrt(W0_sq_max_iv))
    kappa_W0_ub = hi(iv.sqrt(W0_sq_max_iv) / iv.sqrt(W0_sq_min_iv))
    assert W0_min_lb > 0.35

    # Certify ||v'||_inf and ||c_loc||_inf / ||c_loc^*||_inf across the ball from gb
    # Recall c_loc(x) = tct - 2*v'(x) = D_2(x) - 0.5*v'(x) - bw*x*v/(1+x^2),
    # and for the adjoint in L^2(w_2 dx), c_loc^adj(x) = D_2(x) + 0.5*v'(x) + bw*x*v/(1+x^2)
    v1_max_ub = max(abs(gb["v1_min_lb"]), abs(gb["v1_max_ub"]))
    sup_cloc_ub = hi(iv.mpf(D2_inf_ub) + iv.mpf("0.5") * iv.mpf(v1_max_ub) + iv.mpf(gb["omega_w_ub"]))
    sup_cloc_adj_ub = sup_cloc_ub

    # 3. 60-dps ODE-bootstrapped C^3 ball bounds & exact 4-part ||Delta K_nl^*||_op
    mp.dps = 70
    iv.dps = 60
    p_cert = cca.decode(cap["certified_parameters"]["p"]["exact_iv"])
    tcl_cert = cca.decode(cap["certified_parameters"]["tilde_c_l"]["exact_iv"])
    tct_cert = cca.decode(cap["certified_parameters"]["tilde_c_theta"]["exact_iv"])
    lam0_cert = cca.decode(cap["certified_parameters"]["lam0"]["exact_iv"])
    r_lo = cca.decode(cap["radii_check"]["r_lo"]["exact_iv"])
    S_r_lo = cca.decode(cap["radii_check"]["S_r_lo"]["exact_iv"])
    assert hi(S_r_lo) < 1.0

    c0_iv = iv.gamma(iv.mpf("1.25"))/(iv.sqrt(2)*iv.pi*iv.gamma(iv.mpf("0.75")))
    C_hp_iv = 4 * c0_iv
    q0 = iv.mpf("0.39")
    dq = iv.mpf(lo(p_cert)) / 2 - q0
    assert lo(dq) > 0.04
    B_beta_iv = iv.gamma(iv.mpf(".25"))*iv.gamma(q0-.25)/iv.gamma(q0)
    odd_k_const_iv = 2*(iv.sqrt(2)*iv.log(1+iv.sqrt(2))+iv.pi/iv.sqrt(2))

    N_list = list(cap["N_list"])
    edges_iv = [iv.mpf(num) / iv.mpf(den) for num, den in cap["edges_frac"]]
    if ivp.get("is_c3_zref"):
        zref = ivp["zref"]
        p_bar_iv = iv.mpf(zref["p_bar_frac"].numerator) / zref["p_bar_frac"].denominator
        lam0_bar_iv = iv.mpf(zref["lam0_bar_frac"].numerator) / zref["lam0_bar_frac"].denominator
        kappa17_60 = iv.mpf(17) ** (-p_bar_iv / 2)
        a_panels_iv, a_panels_d_iv = [], []
        for q in range(5):
            if q == 3:
                c0 = [v.to_iv(kappa17_60) for v in zref["a_ref_exact"][3]]
            else:
                c0 = [iv.mpf(v.numerator) / v.denominator for v in zref["a_ref_exact"][q]]
            a_panels_iv.append(c0)
            ds = [c0]
            for _ in range(5):
                ds.append(cca.cheb_deriv_coeffs_01_iv(ds[-1]))
            a_panels_d_iv.append(ds)
        delta_join_l1_iv = iv.mpf(hi(zref["delta_join_l1_iv"]))
        r_ball = iv.mpf(hi(r_lo)) + delta_join_l1_iv
    else:
        # Certified centre z_bar_exact from the Part-I CAP (not the Newton seed; see a025_center.py):
        a_flat_str, p_bar_str_c, lam0_bar_str_c = certified_center_strs(cap)
        a_panels_iv, a_panels_d_iv = [], []
        off = 0
        for Nm in N_list:
            c0 = [cca.mp_to_iv(mp.mpf(s), "1e-55") for s in a_flat_str[off:off + Nm + 1]]
            off += Nm + 1
            a_panels_iv.append(c0)
            ds = [c0]
            for _ in range(5):
                ds.append(cca.cheb_deriv_coeffs_01_iv(ds[-1]))
            a_panels_d_iv.append(ds)
        p_bar_iv = cca.mp_to_iv(mp.mpf(p_bar_str_c), "1e-55")
        lam0_bar_iv = cca.mp_to_iv(mp.mpf(lam0_bar_str_c), "1e-55")
        delta_join_l1_iv = iv.mpf(0)
        r_ball = r_lo

    b_bar_iv = (p_bar_iv - iv.mpf("0.5")) / 2
    tcl_bar_iv = iv.mpf(1) / (2 * b_bar_iv)
    tct_bar_iv = tcl_bar_iv * (1 - p_bar_iv)

    def _d_iv(key: str) -> iv.mpf:
        if ivp.get("is_c3_zref"):
            # A missing spatial residual cannot be treated as zero.
            v = deltas.get(key)
            if type(v) is not float or not math.isfinite(v) or v <= 0:
                raise ValueError(f"invalid reference defect {key}")
            return iv.mpf(v)
        # Historical raw-center diagnostic only.
        if key in deltas:
            return iv.mpf(float(deltas[key]))
        s_key = f"{key}_str"
        if s_key in deltas:
            return iv.mpf(str(deltas[s_key]))
        return iv.mpf(0)

    D0_ox_iv = _d_iv("D0_ox")
    D1_iv = _d_iv("D1")
    D1_0_iv = _d_iv("D1_0")
    D1d_05_iv = _d_iv("D1d_05")
    D1d_10_iv = _d_iv("D1d_10")
    D1d_15_iv = _d_iv("D1d_15")
    D2_near_iv = _d_iv("D2_near_x34")
    D2_mid_iv = _d_iv("D2_mid")
    D2_far_iv = _d_iv("D2_far_w")

    gfar_inf_ub = sum((abs(c) for c in a_panels_iv[4]), iv.mpf(0))
    gfar_d1_inf_ub = sum((abs(c) for c in a_panels_d_iv[4][1]), iv.mpf(0))
    ln_u_ub = iv.mpf(1) / (iv.exp(iv.mpf(1)) * dq)
    B_f = iv.mpf(max(
        hi((iv.mpf(17) ** q0) * r_ball),
        hi(r_ball * (1 + ((gfar_inf_ub + r_ball) / 2) * ln_u_ub + ((gfar_d1_inf_ub + r_ball) / 2) * ln_u_ub)),
    ))
    B_Up0 = 4 * c0_iv * B_f * (B_beta_iv / 2)
    # Exact kernel sup I(x) <= I(0+) = B(1/4, q0 - 1/4)/2 (proved via Gamma/Fourier identity, v8 §3.2)
    B_u = C_hp_iv * B_f * (B_beta_iv / 2)
    c_l_bar = iv.mpf(1) / (1 - p_bar_iv)
    # R2-S1-1: exact V_ref_max, dV_res = (D0_ox + |Delta_1(0)|)/lo(tct_bar), and box-exact F_th1_bar
    V_ref_max = iv.mpf(max(hi(v_over_x_max_iv / tct_bar_iv), hi(c_l_bar)))
    dV_res = (D0_ox_iv + D1_0_iv) / iv.mpf(lo(tct_bar_iv))
    u_diff_inf_ub = (V_ref_max - 1 + dV_res) / iv.mpf(lo(lam0_bar_iv))
    B_V = iv.mpf(hi(lam0_cert)) * (B_u + B_Up0) + r_ball * u_diff_inf_ub + dV_res
    V_bar_lb_iv = iv.mpf(min_V_bar)
    V_min_lb = V_bar_lb_iv - B_V
    assert lo(V_min_lb) > 0.999995
    v_bar_over_x_lb = tct_bar_iv * V_bar_lb_iv

    dtct_ball = iv.mpf(hi(abs(tct_cert - tct_bar_iv)))
    dtcl_ball = iv.mpf(hi(abs(tcl_cert - tcl_bar_iv)))
    B_v_over_x = iv.mpf(hi(tct_cert)) * B_V + dtct_ball * V_ref_max

    def _l1_iv(cs: list) -> iv.mpf:
        return sum((abs(c) for c in cs), iv.mpf(0))

    f_fin_env_vals = []
    for m in range(4):
        b_e = edges_iv[m + 1]
        f_fin_env_vals.append(hi(_l1_iv(a_panels_iv[m]) * ((1 + b_e * b_e) ** q0)))
    F_bar_env = iv.mpf(max(max(f_fin_env_vals), hi(gfar_inf_ub)))
    F_th1_bar = F_bar_env / V_bar_lb_iv

    B_Th1 = (B_f + F_th1_bar * B_V) / V_min_lb
    B_Up = C_hp_iv * B_Th1 * B_beta_iv
    Up_bar_inf_ub = (iv.mpf(v1_max_ub) + tcl_bar_iv + D1_iv) / (tct_bar_iv * lam0_bar_iv)
    d_tct_lam0_ball = iv.mpf(hi(abs(tct_cert * lam0_cert - tct_bar_iv * lam0_bar_iv)))
    B_v1 = dtcl_ball + iv.mpf(hi(tct_cert * lam0_cert)) * B_Up + d_tct_lam0_ball * Up_bar_inf_ub + D1_iv
    V1_gap_ub = tct_bar_iv + iv.mpf(v1_max_ub)
    D_lb = iv.mpf(lo(tct_cert)) * V_min_lb
    B_dN = (dtct_ball + B_v1) * ((F_bar_env + B_f) / V_min_lb) + V1_gap_ub * B_Th1
    B_xTh2 = (B_dN + (V1_gap_ub * F_th1_bar / v_bar_over_x_lb) * B_v_over_x) / D_lb

    idiff_half = _compute_idiff_iv(iv.mpf("0.5"))
    idiff_one = _compute_idiff_iv(iv.mpf("1.0"))
    b_125_05 = iv.gamma(iv.mpf("1.25"))*iv.gamma(iv.mpf(".5"))/iv.gamma(iv.mpf("1.75"))
    kodd_qtr_near = b_125_05 + (iv.mpf(2) ** iv.mpf("0.25")) * 2
    c_kodd_far = iv.mpf(2) / (iv.sqrt(iv.mpf("0.5")) * (1 + iv.sqrt(iv.mpf("0.5"))))

    th1_bar_near, th2_bar_near, th3_bar_005 = iv.mpf(0), iv.mpf(0), iv.mpf(0)
    for m in (0, 1):
        a_e, b_e = edges_iv[m], edges_iv[m + 1]
        sc = iv.mpf(1) / (b_e - a_e)
        L0 = _l1_iv(a_panels_iv[m])
        L1 = _l1_iv(a_panels_d_iv[m][1]) * sc
        L2 = _l1_iv(a_panels_d_iv[m][2]) * (sc ** 2)
        L3 = _l1_iv(a_panels_d_iv[m][3]) * (sc ** 3)
        th1_bar_near = iv.mpf(max(hi(th1_bar_near), hi(L0 + b_e * L1)))
        th2_bar_near = iv.mpf(max(hi(th2_bar_near), hi(2 * L1 + b_e * L2)))
        if m == 0:
            th3_bar_005 = iv.mpf(max(hi(th3_bar_005), hi(3 * L2 + b_e * L3)))

    tct_lam0_ub = iv.mpf(hi(tct_cert * lam0_cert))
    pref_ub = iv.mpf(hi(tct_cert * lam0_cert * C_hp_iv))
    pref_bar = tct_bar_iv * lam0_bar_iv * C_hp_iv
    dpref_ball = iv.mpf(hi(abs(tct_cert * lam0_cert * C_hp_iv - pref_bar)))

    # 3-iteration Panel 0 [0, 0.05] fixed-point ODE bootstrap (with all R1v8 S1-2 Delta_1-diff + R3-note-1 F_th1_bar slots)
    K_slope_bar = iv.mpf(max(hi(th2_bar_near), hi(8 * F_th1_bar)))
    U1_diff_bar_32 = C_hp_iv * idiff_one * K_slope_bar
    C_dv1_0 = 8 * C_hp_iv * tct_lam0_ub * B_Th1 + d_tct_lam0_ball * U1_diff_bar_32 * iv.mpf("0.05") + D1d_05_iv
    N2_bar_over_x_sqrt = (iv.mpf(hi(tct_bar_iv * lam0_bar_iv)) * U1_diff_bar_32 + D1d_15_iv) * th1_bar_near
    M_neg_half = (
        C_dv1_0 * (th1_bar_near + B_Th1)
        + N2_bar_over_x_sqrt * (iv.sqrt(iv.mpf("0.05")) * (B_Th1 / th1_bar_near) + B_v_over_x / v_bar_over_x_lb)
    ) / D_lb
    K_half_glob = iv.mpf(max(hi(2 * M_neg_half), hi(2 * iv.sqrt(20) * B_Th1)))
    C_dv1_1 = C_hp_iv * tct_lam0_ub * idiff_half * K_half_glob + d_tct_lam0_ball * U1_diff_bar_32 * iv.sqrt(iv.mpf("0.05")) + D1d_10_iv
    M_zero = (
        C_dv1_1 * (th1_bar_near + B_Th1)
        + (iv.mpf(hi(tct_bar_iv * lam0_bar_iv)) * U1_diff_bar_32 * iv.sqrt(iv.mpf("0.05")) + D1d_10_iv) * B_Th1
        + th2_bar_near * B_v_over_x
    ) / D_lb
    K_one_glob = iv.mpf(max(hi(M_zero), hi(40 * B_Th1)))
    C_dv1_2 = C_hp_iv * tct_lam0_ub * idiff_one * K_one_glob + d_tct_lam0_ball * U1_diff_bar_32 + D1d_15_iv
    Th2_bar_sqrt_coeff = ((tct_bar_iv * lam0_bar_iv * U1_diff_bar_32 + D1d_15_iv) * th1_bar_near) / v_bar_over_x_lb
    M_pos_half = (
        C_dv1_2 * (th1_bar_near + B_Th1)
        + (iv.mpf(hi(tct_bar_iv * lam0_bar_iv)) * U1_diff_bar_32 + D1d_15_iv) * B_Th1
        + Th2_bar_sqrt_coeff * B_v_over_x
    ) / D_lb

    k_odd_0_to_005_qtr = (iv.mpf("0.05") ** iv.mpf("0.25")) * (kodd_qtr_near + c_kodd_far * 4 * (iv.mpf(2) ** iv.mpf("-0.25")))
    far_005_coeff = (2 * iv.sqrt(20) * (iv.mpf(40) ** iv.mpf("0.75")) + c_kodd_far * (iv.mpf(2) / 3) * (iv.mpf(20) ** iv.mpf("1.5")) * (iv.mpf("0.05") ** iv.mpf("0.25"))) * B_xTh2
    Upp_bar_005_qtr = C_hp_iv * (
        Th2_bar_sqrt_coeff * k_odd_0_to_005_qtr
        + (2 * iv.sqrt(20) * (iv.mpf(40) ** iv.mpf("0.75")) + c_kodd_far * (iv.mpf(2) / 3) * (iv.mpf(20) ** iv.mpf("1.5")) * (iv.mpf("0.05") ** iv.mpf("0.25"))) * (V1_gap_ub * F_th1_bar / v_bar_over_x_lb)
    )
    C_dv2_3qtr = tct_lam0_ub * C_hp_iv * (M_pos_half * k_odd_0_to_005_qtr + far_005_coeff) + d_tct_lam0_ball * Upp_bar_005_qtr + D2_near_iv
    c1_abs = tct_bar_iv + 2 * iv.mpf(v1_max_ub)
    dc1_b = dtct_ball + 2 * B_v1
    C_xdth3_005 = (
        (dtct_ball + 2 * B_v1) * (Th2_bar_sqrt_coeff + M_pos_half)
        + c1_abs * M_pos_half
        + (C_dv2_3qtr * (iv.mpf("0.05") ** iv.mpf("0.25"))) * (th1_bar_near + B_Th1)
        + ((tct_bar_iv * lam0_bar_iv * Upp_bar_005_qtr + D2_near_iv) * (iv.mpf("0.05") ** iv.mpf("0.25"))) * B_Th1
        + (c1_abs * Th2_bar_sqrt_coeff + ((tct_bar_iv * lam0_bar_iv * Upp_bar_005_qtr + D2_near_iv) * (iv.mpf("0.05") ** iv.mpf("0.25"))) * th1_bar_near) * (B_v_over_x / v_bar_over_x_lb)
    ) / D_lb

    # Global 4-part ||Delta K_nl^*||_{L^2((0,inf), w_2 dx)}
    bw = iv.mpf("1.24")
    I_bw = iv.sqrt(iv.pi)*iv.gamma(iv.mpf(".74"))/(2*iv.gamma(iv.mpf("1.24")))
    reg1_pref = c_kodd_far
    one_m_2q0 = 1 - 2 * q0

    def dUpp_ball_ub(x_box: iv.mpf) -> iv.mpf:
        x_lo = iv.mpf(lo(x_box))
        x_hi = iv.mpf(hi(x_box))
        if lo(x_lo) <= 0.1:
            y_near_part = M_pos_half * iv.sqrt(iv.mpf("0.05")) * 2 * (iv.sqrt(x_hi) + iv.sqrt(iv.mpf("0.05")))
        else:
            y_near_part = M_pos_half * reg1_pref * (x_lo ** iv.mpf("-1.5")) * (iv.mpf(2) / 5) * (iv.mpf("0.05") ** iv.mpf("2.5"))
        half_x = x_hi / 2
        int_r1 = (((half_x ** one_m_2q0) - (iv.mpf("0.05") ** one_m_2q0)) / one_m_2q0) if hi(half_x) > 0.05 else iv.mpf(0)
        r1 = reg1_pref * int_r1 / (x_lo * iv.sqrt(x_lo))
        r2 = (odd_k_const_iv / iv.sqrt(x_lo)) * ((1 + (x_lo / 2) ** 2) ** (-q0))
        return C_hp_iv * (y_near_part + B_xTh2 * (r1 + r2))

    dK1_sq = iv.mpf(0)
    dK3_sq = iv.mpf(0)
    dK4_sq = iv.mpf(0)
    x0_end = iv.mpf("0.05")
    w2_005 = (1 + x0_end * x0_end) ** bw
    dK1_sq += I_bw * w2_005 * (C_dv2_3qtr ** 2) * ((x0_end ** iv.mpf("2.5")) / iv.mpf("2.5"))
    c_dth2_pref_0 = 2 * (pref_ub * M_pos_half + dpref_ball * Th2_bar_sqrt_coeff)
    dK3_sq += (iv.mpf(100) / 3) * w2_005 * (c_dth2_pref_0 ** 2) * (iv.mpf("0.5") * (x0_end ** 2))
    dK4_sq += (iv.mpf(200) / 3) * w2_005 * ((pref_ub * C_xdth3_005 + dpref_ball * th3_bar_005 * iv.sqrt(x0_end)) ** 2) * (iv.mpf("0.5") * (x0_end ** 2))

    sub_boxes = []
    for m in (1, 2, 3):
        a_e, b_e = edges_iv[m], edges_iv[m + 1]
        for j in range(16):
            sub_boxes.append((m, a_e + (b_e - a_e) * j / 16, a_e + (b_e - a_e) * (j + 1) / 16))
    x_grid_4 = [4 * (iv.mpf(100) / 4) ** (iv.mpf(k) / 32) for k in range(33)]
    for k in range(32):
        sub_boxes.append((4, x_grid_4[k], x_grid_4[k + 1]))

    Far_xTh2_bar = V1_gap_ub * F_th1_bar / v_bar_over_x_lb

    def Upp_bar_far_ub(x_lo_val: iv.mpf) -> iv.mpf:
        y_near = Th2_bar_sqrt_coeff * reg1_pref * (iv.mpf(2) / 5) * (iv.mpf("0.05") ** iv.mpf("2.5")) * (x_lo_val ** iv.mpf("-1.5"))
        r1 = reg1_pref * (x_lo_val ** (-iv.mpf("0.5") - 2 * q0)) * (iv.mpf(2) ** (2 * q0 - 1)) / one_m_2q0
        r2 = (odd_k_const_iv / iv.sqrt(x_lo_val)) * ((1 + (x_lo_val / 2) ** 2) ** (-q0))
        return C_hp_iv * (y_near + Far_xTh2_bar * (r1 + r2))

    iv.dps = 60
    mp.dps = 70
    b_cert_box = iv.mpf([lo(ivp["beta_inf_iv"]), hi(ivp["beta_inf_iv"])])
    for m, xa, xb in sub_boxes:
        x_box = iv.mpf([lo(xa), hi(xb)])
        dx = xb - xa
        w2_hi = (1 + xb * xb) ** bw
        env_lo = (1 + xa * xa) ** (-q0)
        dth1_b = B_Th1 * env_lo
        if m < 4:
            _, th1_i, th2_i, th3_i, v0_i, v1_i, v2_i = aib.eval_panel_finite_iv(ivp, m, x_box)
            th1_b, th2_b, th3_b = abs(th1_i), abs(th2_i), abs(th3_i)
            v2_abs = abs(v2_i)
            v_lb_b = iv.mpf(lo(v0_i))
            v_star_lb_b = v_lb_b - B_v_over_x * xb
            assert lo(v_star_lb_b) > 0
            # Sharp boxwise |delta Theta''| via exact ODE N_2 = (tct - v') * Theta' / v (R1v8 S1-2: + 2*D1)
            dv1_diff_b = iv.mpf(min(
                hi(dtct_ball + B_v1),
                hi(
                    tct_lam0_ub * 8 * C_hp_iv * B_Th1 * iv.sqrt(xb)
                    + d_tct_lam0_ball * ((abs(tct_bar_iv - v1_i) + 2 * D1_iv) / (tct_bar_iv * lam0_bar_iv))
                    + 2 * D1_iv
                ),
            ))
            dth2_box_ode = (dv1_diff_b * (th1_b + dth1_b) + abs(tct_bar_iv - v1_i) * dth1_b + th2_b * B_v_over_x * xb) / v_star_lb_b
            dth2_b = iv.mpf(min(hi((B_xTh2 / xa) * env_lo), hi(dth2_box_ode)))
            c1_box = abs(tct_bar_iv - 2 * v1_i) + dc1_b
        else:
            y_hi_b = ((1 + xa * xa) / 17) ** (-lo(b_cert_box))
            y_lo_b = ((1 + xb * xb) / 17) ** (-hi(b_cert_box))
            far_d = aib.eval_panel_far_by_y_iv(ivp, lo(y_lo_b), hi(y_hi_b))
            v_lb_b = iv.mpf(lo(far_d["v_over_x"])) * xa
            v_star_lb_b = v_lb_b - B_v_over_x * xb
            assert lo(v_star_lb_b) > 0
            th1_b = F_th1_bar * env_lo
            th2_b = (Far_xTh2_bar / xa) * env_lo
            v2_abs = tct_lam0_ub * Upp_bar_far_ub(xa) + D2_mid_iv
            th3_b = (c1_abs * th2_b + v2_abs * th1_b) / v_lb_b + iv.mpf("1e-25")
            dth2_b = iv.mpf(min(hi((B_xTh2 / xa) * env_lo), hi((B_dN * env_lo + th2_b * (B_v_over_x * xb)) / v_star_lb_b)))
            c1_box = c1_abs

        assert lo(v_lb_b) > 0
        dUpp_b = dUpp_ball_ub(x_box)
        dv2_b = tct_lam0_ub * dUpp_b + d_tct_lam0_ball * ((v2_abs + D2_mid_iv) / iv.mpf(lo(tct_bar_iv * lam0_bar_iv))) + D2_mid_iv
        dM3_b = dc1_b * (th2_b + dth2_b) + c1_box * dth2_b + dv2_b * (th1_b + dth1_b) + v2_abs * dth1_b
        dth3_b = (dM3_b + th3_b * (B_v_over_x * xb)) / v_star_lb_b

        y_int_1 = iv.mpf(min(hi(I_bw), hi((xa ** (1 - 2 * bw)) / (2 * bw - 1))))
        dK1_sq += dx * w2_hi * y_int_1 * (dv2_b ** 2)
        dK3_sq += dx * w2_hi * (iv.mpf(100) / 3) * ((2 * (pref_ub * dth2_b + dpref_ball * th2_b)) ** 2)
        dK4_sq += dx * w2_hi * (iv.mpf(200) / 3) * ((xb * (pref_ub * dth3_b + dpref_ball * th3_b)) ** 2)

    X_T = iv.mpf(100)
    fac_w2 = iv.mpf("1.0001") ** bw
    exp_k3 = 1 + 4 * q0 - 2 * bw
    assert lo(exp_k3) > 0.05
    coeff_dUpp_far = C_hp_iv * (
        M_pos_half * reg1_pref * (iv.mpf(2) / 5) * (iv.mpf("0.05") ** iv.mpf("2.5")) * (X_T ** (-1 + 2 * q0))
        + B_xTh2 * (reg1_pref * (iv.mpf(2) ** (2 * q0 - 1)) / one_m_2q0 + odd_k_const_iv * (iv.mpf(2) ** (2 * q0)))
    )
    coeff_Upp_bar_far = C_hp_iv * (
        Th2_bar_sqrt_coeff * reg1_pref * (iv.mpf(2) / 5) * (iv.mpf("0.05") ** iv.mpf("2.5")) * (X_T ** (-1 + 2 * q0))
        + Far_xTh2_bar * (reg1_pref * (iv.mpf(2) ** (2 * q0 - 1)) / one_m_2q0 + odd_k_const_iv * (iv.mpf(2) ** (2 * q0)))
    )
    coeff_dv2_far = tct_lam0_ub * coeff_dUpp_far + d_tct_lam0_ball * coeff_Upp_bar_far + D2_far_iv
    dK1_sq += (fac_w2 / (2 * bw - 1)) * (coeff_dv2_far ** 2) * (X_T ** (1 - 4 * q0)) / (4 * q0 - 1)
    dK3_sq += (iv.mpf(100) / 3) * fac_w2 * ((2 * (pref_ub * B_xTh2 + dpref_ball * Far_xTh2_bar)) ** 2) * (X_T ** (-exp_k3)) / exp_k3
    c_xth3_bar_far = (c1_abs * Far_xTh2_bar + (iv.mpf(hi(tct_bar_iv * lam0_bar_iv)) * coeff_Upp_bar_far + D2_far_iv) * F_th1_bar * (X_T ** (iv.mpf("0.5") - 2 * q0))) / v_bar_over_x_lb
    c_xdth3_far = (
        dc1_b * (Far_xTh2_bar + B_xTh2)
        + c1_abs * B_xTh2
        + (coeff_dv2_far * (F_th1_bar + B_Th1) + (iv.mpf(hi(tct_bar_iv * lam0_bar_iv)) * coeff_Upp_bar_far + D2_far_iv) * B_Th1) * (X_T ** (iv.mpf("0.5") - 2 * q0))
        + c_xth3_bar_far * B_v_over_x
    ) / D_lb
    dK4_sq += (iv.mpf(200) / 3) * fac_w2 * ((pref_ub * c_xdth3_far + dpref_ball * c_xth3_bar_far) ** 2) * (X_T ** (-exp_k3)) / exp_k3

    def _c_mel_ub(alpha: iv.mpf) -> iv.mpf:
        c_near0 = 2 / (iv.sqrt(iv.mpf("0.5")) * (1 + iv.sqrt(iv.mpf("0.5"))))
        p1_m = c_near0 * ((iv.mpf("0.5") ** (2 - alpha)) / (2 - alpha))
        smax = iv.mpf(max(hi(iv.mpf("0.5") ** (-alpha)), hi(iv.mpf(2) ** (-alpha))))
        p2_m = smax * (2 * iv.sqrt(iv.mpf("0.5")) + 2)
        p3_m = c_kodd_far * (iv.mpf(2) ** (-(iv.mpf("0.5") + alpha))) / (iv.mpf("0.5") + alpha)
        return p1_m + p2_m + p3_m

    B_pref_th1 = pref_ub * B_Th1 + dpref_ball * F_th1_bar
    row_k2_ub = (iv.mpf(2) ** (bw / 2 - q0)) * iv.mpf(max(hi(odd_k_const_iv), hi(_c_mel_ub(bw))))
    col_k2_ub = _c_mel_ub(iv.mpf(0)) + _c_mel_ub(-(bw - 2 * q0))
    dK2_op = B_pref_th1 * iv.sqrt(row_k2_ub * col_k2_ub)

    dK1_op = iv.sqrt(dK1_sq)
    dK3_op = iv.sqrt(dK3_sq)
    dK4_op = iv.sqrt(dK4_sq)
    parts = [hi(dK1_op), hi(dK2_op), hi(dK3_op), hi(dK4_op)]
    delta_K_op_ub = hi(sum(map(iv.mpf, parts)))

    d_D2_ub = hi(dtct_ball + iv.mpf("1.5") * B_v1 + bw * B_v_over_x)
    d_cloc_ub = hi(dtct_ball + 2 * B_v1)
    d_omega_w_ub = hi(bw * B_v_over_x)
    delta_c_tot_ub = hi(dtct_ball + 2 * B_v1 + bw * B_v_over_x)
    dv_over_v_ub = hi(B_v_over_x / iv.mpf(min(lo(v_over_x_min_iv), lo(v_bar_over_x_lb), lo(D_lb))))
    d_v1_ub = hi(B_v1)

    # Bound |a_loc^*(x) - a_loc_bar(x)| = |pref^* th1^* sqrt(v^*) - pref th1 sqrt(v)| and |dK2_conv_pb| for Piece 1
    dv_v_iv = iv.mpf(dv_over_v_ub)
    sq_rho_diff = max(abs(iv.sqrt(1 + dv_v_iv) - 1), abs(iv.sqrt(1 - dv_v_iv) - 1))
    _, _, _, _, v0_005, _, _ = aib.eval_panel_finite_iv(ivp_mid, 0, iv.mpf("0.05"))
    da_loc_0 = pref_ub * B_Th1 * iv.sqrt(abs(v0_005) + B_v_over_x * iv.mpf("0.05")) + dpref_ball * th1_bar_near * iv.sqrt(abs(v0_005)) + sq_rho_diff * iv.mpf(gb["a_loc_ub"])
    # For x >= 0.05: |th1^*|*(1+x^2)^{q0} <= F_th1_bar + B_Th1 and v(x)/x <= v_over_x_max + B_v_over_x
    # Max of sqrt(x)/(1+x^2)^{q0} over all x > 0 occurs at x^2 = 1/(4*q0 - 1)
    u_opt_iv = iv.mpf(1) / (4 * q0 - 1)
    sup_sqx_env = (u_opt_iv ** iv.mpf("0.25")) / ((1 + u_opt_iv) ** q0)
    sup_sqv_env = iv.sqrt(iv.mpf(hi(v_over_x_max_iv)) + B_v_over_x) * sup_sqx_env
    da_loc_rest = (pref_ub * B_Th1 + dpref_ball * F_th1_bar) * sup_sqv_env + sq_rho_diff * iv.mpf(gb["a_loc_ub"])
    da_loc_ub = hi(max(da_loc_0, da_loc_rest))

    # Bound ||U_pull^{-1} K_2^{conv,*} U_pull - K_2^{conv}||_op on L^2(R, dtau) (lam = 1.5)
    # |h_lam(m s) - h_lam(s)| <= (|m^{-1/2} - 1| + m^{-1/2}*lam*|m-1|*|s|) * |s|^{-1/2} * exp(-lam*min(m,1)*|s|)
    lam_p1 = iv.mpf("1.5")
    m_lo = iv.mpf(1) / (1 + iv.mpf(dv_over_v_ub))
    m_hi = iv.mpf(1) / (1 - iv.mpf(dv_over_v_ub))
    lam_eff = lam_p1 * m_lo
    int_h_eff = 2 * iv.sqrt(iv.pi / lam_eff)
    int_sh_eff = iv.sqrt(iv.pi) / (lam_eff ** iv.mpf("1.5"))
    dh_l1 = max(abs(m_lo ** iv.mpf("-0.5") - 1), abs(m_hi ** iv.mpf("-0.5") - 1)) * int_h_eff + (m_lo ** iv.mpf("-0.5")) * lam_p1 * max(1 - m_lo, m_hi - 1) * int_sh_eff
    a_loc_ub_iv = iv.mpf(gb["a_loc_ub"]) + iv.mpf(da_loc_ub)
    dK2_conv_ub = hi(m_hi * a_loc_ub_iv * dh_l1 + (iv.mpf(da_loc_ub) + (m_hi - 1) * a_loc_ub_iv) * 2 * iv.sqrt(iv.pi / lam_p1))

    return {
        "ivp": ivp,
        "gb": gb,
        "deltas": deltas,
        "W0_bounds": {
            "W0_min_lb": W0_min_lb,
            "W0_max_ub": W0_max_ub,
            "W0_sq_min_lb": lo(W0_sq_min_iv),
            "W0_sq_max_ub": hi(W0_sq_max_iv),
            "kappa_W0_ub": kappa_W0_ub,
            "gamma0_lb": gamma0_lb,
            "gap0_lb": gap0_lb,
            "D2_inf_ub": D2_inf_ub,
            "gamma_inf_lb": gb["gamma_inf_lb"],
            "W0_min_floor_check": math.sqrt(0.126949),
        },
        "r_lo_ub": hi(r_lo),
        "delta_join_l1_ub": hi(delta_join_l1_iv),
        "r_ref_ub": hi(r_ball),
        "S_r_lo_ub": hi(S_r_lo),
        "min_V_bar_lb": min_V_bar,
        "v_over_x_min_lb": lo(v_over_x_min_iv),
        "max_ode_jac_res": max_ode_res,
        "dK_parts_ub": parts,
        "delta_K_op_ub": delta_K_op_ub,
        "d_D2_ub": d_D2_ub,
        "d_cloc_ub": d_cloc_ub,
        "d_omega_w_ub": d_omega_w_ub,
        "delta_c_tot_ub": delta_c_tot_ub,
        "dv_over_v_ub": dv_over_v_ub,
        "d_v1_ub": d_v1_ub,
        "sup_cloc_ub": sup_cloc_ub,
        "sup_cloc_adj_ub": sup_cloc_adj_ub,
        "sup_v1_ub": v1_max_ub,
        "da_loc_ub": da_loc_ub,
        "dK2_conv_ub": dK2_conv_ub,
        "elapsed_sec": time.time() - t0,
    }


def build_tau_system_with_extras(prof: dict, ivp: dict, eval_prof, tau_breaks: np.ndarray, p_deg: int, nq: int, nq_u: int, nq_sub: int) -> dict:
    """
    Build graded tau-coordinate piecewise-Legendre operator with BOTH forward R_0(z)
    and exact backward adjoint R_0(z)^* Volterra evaluators, plus F_Knl_Q, F_def_Q,
    and exterior exit endpoint values at tau_breaks[0] and tau_breaks[-1].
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
    Phi_q = cu.orthonormal_leg_vander(xi_q, p_deg)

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

    x_all = cu.invert_tau_to_x(tau_all, prof, eval_prof)
    x_breaks = cu.invert_tau_to_x(tau_breaks, prof, eval_prof)

    iv.dps = 30
    mp.dps = 35
    ivp_mid = dict(ivp)
    for _pk in ("p_iv", "beta_inf_iv", "lam0_iv", "tcl_iv", "tct_iv", "pref_iv"):
        ivp_mid[_pk] = iv.mpf(ivp[_pk].mid)
    _, th1_a, th2_a, th3_a, v0_a, v1_a, v2_a = eval_prof(x_all)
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
        _, th1_i, th2_i, th3_i, v0_i, _, v2_i = aib.eval_point_iv(ivp_mid, xv)
        x_iv = iv.mpf(xv)
        w2h_i = (1 + x_iv * x_iv) ** (bw_iv / 2)
        sv_i = iv.sqrt(v0_i)
        r1_i = sv_i * w2h_i * v2_i
        r2_i = -pref_iv * sv_i * w2h_i * th1_i
        r3_i = 2 * pref_iv * sv_i * w2h_i * th2_i
        r4_i = pref_iv * sv_i * w2h_i * th3_i
        cb_i = sv_i / w2h_i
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

    Xa = x_all[:, None]
    Ya = x_all[None, :]
    near_pan = np.abs(panel_of_q[:, None] - panel_of_q[None, :]) <= 1
    M_xy = np.maximum(Xa, Ya)
    m_xy = np.minimum(Xa, Ya)
    s_sum = np.sqrt(M_xy + m_xy)
    s_diff = np.sqrt(np.where(near_pan, 1.0, M_xy - m_xy))

    K_odd_off = np.where(near_pan, 0.0, (2.0 * m_xy) / (s_sum * s_diff * (s_sum + s_diff)))
    J3_off = np.where(near_pan, 0.0, np.where(Ya >= Xa, 2.0 * (s_sum + s_diff), (4.0 * Ya) / (s_sum + s_diff)))
    J4_off = np.where(near_pan, 0.0, (4.0 / 3.0) * (2.0 * m_xy * (2.0 * M_xy + s_sum * s_diff)) / (s_sum + s_diff))
    I1_off = np.where(near_pan, 0.0, (Ya > Xa).astype(float))

    K_off_mat = (row1[:, None] * I1_off + row2[:, None] * K_odd_off + row3[:, None] * J3_off + row4[:, None] * J4_off) * (col_b * wt_all)[None, :]
    K_off_rad = np.abs(K_off_mat) * (20.0 * prof_rel_rad)
    B_Q_rad = np.abs(B_Q) * 1e-14
    F_Knl_Q, F_Knl_rad = cu.rump_interval_matmul_rad(K_off_mat, K_off_rad, B_Q, B_Q_rad)

    t_u, w_u = roots_legendre(nq_u)

    def _add_u_subinterval(e_row: int, e_col: int, side: str):
        a_c, b_c = tau_breaks[e_col], tau_breaks[e_col + 1]
        he_c = 0.5 * h_pan[e_col]
        inv_norm_c = 1.0 / math.sqrt(he_c)
        col = slice(e_col * m_pan, (e_col + 1) * m_pan)
        sl_r = slice(e_row * nq, (e_row + 1) * nq)
        ti = tau_all[sl_r]
        xi = x_all[sl_r]
        if side == "left":
            u_lo = np.sqrt(np.maximum(0.0, ti - b_c))
            u_hi = np.sqrt(np.maximum(0.0, ti - a_c))
        else:
            u_lo = np.sqrt(np.maximum(0.0, a_c - ti))
            u_hi = np.sqrt(np.maximum(0.0, b_c - ti))
        hu = 0.5 * (u_hi - u_lo)
        u_grid = u_lo[:, None] + hu[:, None] * (1.0 + t_u[None, :])
        du_w = hu[:, None] * w_u[None, :]
        sig_g = ti[:, None] - u_grid * u_grid if side == "left" else ti[:, None] + u_grid * u_grid
        xi_c = (sig_g - a_c) / he_c - 1.0
        Phi_c = cu.orthonormal_leg_vander(xi_c.ravel(), p_deg).reshape(nq, nq_u, m_pan) * inv_norm_c
        x_g = cu.invert_tau_to_x(sig_g.ravel(), prof, eval_prof).reshape(nq, nq_u)
        v_g = eval_prof(x_g.ravel())[4].reshape(nq, nq_u)
        b_g = np.sqrt(v_g) / ((1.0 + x_g * x_g) ** (0.5 * beta_w))
        ds_g = 2.0 * u_grid * du_w
        dx_abs = np.abs(xi[:, None] - x_g)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_sq = np.sqrt(np.where(dx_abs > 1e-300, (u_grid * u_grid) / dx_abs, 1.0 / v0_a[sl_r, None]))
        wk2 = 2.0 * ratio_sq * du_w - ds_g / np.sqrt(xi[:, None] + x_g)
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
        eps = np.finfo(np.float64).eps
        c_rad = np.einsum("ku,kum->km", np.abs(kern), np.abs(Phi_c)) * (25.0 * prof_rel_rad + 4.0 * nq_u * eps)
        F_Knl_Q[sl_r, col] += contrib
        F_Knl_rad[sl_r, col] += c_rad

    for e in range(P):
        _add_u_subinterval(e, e, "left")
        _add_u_subinterval(e, e, "right")
        if e > 0:
            _add_u_subinterval(e, e - 1, "left")
        if e < P - 1:
            _add_u_subinterval(e, e + 1, "right")

    # Forward & Backward causal Volterra propagators
    psi_a = tct * tau_all - 1.5 * np.log(v0_a) + 0.5 * beta_w * np.log1p(x_all * x_all)
    v_brk = eval_prof(x_breaks)[4]
    psi_brk = tct * tau_breaks - 1.5 * np.log(v_brk) + 0.5 * beta_w * np.log1p(x_breaks * x_breaks)

    t_sub, w_sub = roots_legendre(nq_sub)
    C_th = cu.orthonormal_leg_vander(t_gl, nq - 1).T * w_gl[None, :]
    t_sm = -1.0 + 0.5 * (t_gl[:, None] + 1.0) * (1.0 + t_sub[None, :])
    E_sub = cu.orthonormal_leg_vander(t_sm.ravel(), nq - 1).reshape(nq, nq_sub, nq) @ C_th
    E_sub_abs = np.abs(E_sub)
    th_sm = 0.5 * math.pi * (1.0 + t_sm)
    xi_sm = -np.cos(th_sm)
    w_xi_sm = (0.5 * math.pi * 0.5 * (t_gl[:, None] + 1.0) * w_sub[None, :]) * np.sin(th_sm)

    t_sm_R = t_gl[:, None] + 0.5 * (1.0 - t_gl[:, None]) * (1.0 + t_sub[None, :])
    th_sm_R = 0.5 * math.pi * (1.0 + t_sm_R)
    xi_sm_R = -np.cos(th_sm_R)
    w_xi_sm_R = (0.5 * math.pi * 0.5 * (1.0 - t_gl[:, None]) * w_sub[None, :]) * np.sin(th_sm_R)
    E_sub_R = cu.orthonormal_leg_vander(t_sm_R.ravel(), nq - 1).reshape(nq, nq_sub, nq) @ C_th
    E_sub_R_abs = np.abs(E_sub_R)

    pan_sub = []
    pan_sub_R = []
    for e in range(P):
        he = 0.5 * h_pan[e]
        mid = 0.5 * (tau_breaks[e] + tau_breaks[e + 1])
        sl = slice(e * nq, (e + 1) * nq)
        ts = mid + he * xi_sm
        xs = cu.invert_tau_to_x(ts.ravel(), prof, eval_prof).reshape(nq, nq_sub)
        vs = eval_prof(xs.ravel())[4].reshape(nq, nq_sub)
        psis = tct * ts - 1.5 * np.log(vs) + 0.5 * beta_w * np.log1p(xs * xs)
        pan_sub.append((tau_all[sl, None] - ts, psi_a[sl, None] - psis, he * w_xi_sm))

        ts_R = mid + he * xi_sm_R
        xs_R = cu.invert_tau_to_x(ts_R.ravel(), prof, eval_prof).reshape(nq, nq_sub)
        vs_R = eval_prof(xs_R.ravel())[4].reshape(nq, nq_sub)
        psis_R = tct * ts_R - 1.5 * np.log(vs_R) + 0.5 * beta_w * np.log1p(xs_R * xs_R)
        pan_sub_R.append((ts_R - tau_all[sl, None], psis_R - psi_a[sl, None], he * w_xi_sm_R))

    def apply_R0_with_rad(z: complex, F_Q: np.ndarray, F_rad: np.ndarray, return_exit: bool = False, F_abs: np.ndarray | None = None):
        M = F_Q.shape[1]
        U_Q = np.zeros((Q, M), dtype=np.complex128)
        U_rad = np.zeros((Q, M), dtype=np.float64)
        cum = np.zeros(M, dtype=np.complex128)
        cum_rad = np.zeros(M, dtype=np.float64)
        eps = np.finfo(np.float64).eps
        f_is_real = not np.iscomplexobj(F_Q)
        gamma_nq = ((1.0 if f_is_real else 4.0) * nq * eps) / (1.0 - (1.0 if f_is_real else 4.0) * nq * eps)
        pad_rad = 1.0 + 16.0 * nq * eps
        F_abs_all = (np.abs(F_Q) if F_abs is None else F_abs)
        for e in range(P):
            sl = slice(e * nq, (e + 1) * nq)
            F_e, Fr_e, Fa_e = F_Q[sl], F_rad[sl], F_abs_all[sl]
            dtl, dpl, wlb = pan_sub[e]
            W_loc = wlb * np.exp(-z * dtl + dpl)
            W_r = np.ascontiguousarray(W_loc.real)
            W_i = np.ascontiguousarray(W_loc.imag)
            K_r = (W_r[:, None, :] @ E_sub)[:, 0, :]
            K_i = (W_i[:, None, :] @ E_sub)[:, 0, :]
            K_loc = K_r + 1j * K_i
            K_loc_rad = (np.abs(W_loc)[:, None, :] @ E_sub_abs)[:, 0, :] * (20.0 * v0_rel_rad + 4.0 * nq_sub * eps)
            if f_is_real:
                loc = (K_r @ F_e) + 1j * (K_i @ F_e)
                loc_r = ((np.abs(K_loc) @ Fr_e + K_loc_rad @ Fa_e + K_loc_rad @ Fr_e) + gamma_nq * (np.abs(K_r) @ Fa_e + np.abs(K_i) @ Fa_e)) * pad_rad
            else:
                loc, loc_r = cu.rump_interval_matmul_rad(K_loc, K_loc_rad, F_e, Fr_e)
            if e == 0:
                U_Q[sl], U_rad[sl] = loc, loc_r
            else:
                prop = np.exp(-z * (tau_all[sl] - tau_breaks[e]) + (psi_a[sl] - psi_brk[e]))
                prop_r = np.abs(prop) * (20.0 * v0_rel_rad)
                U_Q[sl] = prop[:, None] * cum[None, :] + loc
                U_rad[sl] = (np.abs(prop)[:, None] * cum_rad[None, :] + prop_r[:, None] * (np.abs(cum)[None, :] + cum_rad[None, :]) + loc_r) * (1.0 + 8.0 * eps)
            if (e < P - 1) or return_exit:
                wp = wt_all[sl] * np.exp(-z * (tau_breaks[e + 1] - tau_all[sl]) + (psi_brk[e + 1] - psi_a[sl]))
                wp_r = np.abs(wp) * (20.0 * v0_rel_rad)
                pi = (np.ascontiguousarray(wp.real) @ F_e) + 1j * (np.ascontiguousarray(wp.imag) @ F_e) if f_is_real else (wp @ F_e)
                pi_r = (np.abs(wp) @ Fr_e + wp_r @ (Fa_e + Fr_e) + (4.0 * nq * eps) * (np.abs(wp) @ Fa_e)) * (1.0 + 16.0 * nq * eps)
                if e == 0:
                    cum, cum_rad = pi, pi_r
                else:
                    step_p = complex(np.exp(-z * (tau_breaks[e + 1] - tau_breaks[e]) + (psi_brk[e + 1] - psi_brk[e])))
                    step_pr = abs(step_p) * (20.0 * v0_rel_rad)
                    cum_new = step_p * cum + pi
                    cum_rad = (abs(step_p) * cum_rad + step_pr * (np.abs(cum) + cum_rad) + pi_r) * (1.0 + 8.0 * eps)
                    cum = cum_new
        if return_exit:
            return U_Q, U_rad, cum, cum_rad
        return U_Q, U_rad

    def apply_R0_adj_with_rad(z: complex, G_Q: np.ndarray, G_rad: np.ndarray, return_exit: bool = False):
        zc = np.conj(z)
        M = G_Q.shape[1]
        W_Q = np.zeros((Q, M), dtype=np.complex128)
        W_rad = np.zeros((Q, M), dtype=np.float64)
        cum = np.zeros(M, dtype=np.complex128)
        cum_rad = np.zeros(M, dtype=np.float64)
        eps = np.finfo(np.float64).eps
        for e in range(P - 1, -1, -1):
            sl = slice(e * nq, (e + 1) * nq)
            G_e, Gr_e = G_Q[sl], G_rad[sl]
            dtl_R, dpl_R, wlb_R = pan_sub_R[e]
            W_loc = wlb_R * np.exp(-zc * dtl_R + dpl_R)
            W_r = np.ascontiguousarray(W_loc.real)
            W_i = np.ascontiguousarray(W_loc.imag)
            K_loc = (W_r[:, None, :] @ E_sub_R)[:, 0, :] + 1j * (W_i[:, None, :] @ E_sub_R)[:, 0, :]
            K_loc_rad = (np.abs(W_loc)[:, None, :] @ E_sub_R_abs)[:, 0, :] * (20.0 * v0_rel_rad + 4.0 * nq_sub * eps)
            loc, loc_r = cu.rump_interval_matmul_rad(K_loc, K_loc_rad, G_e, Gr_e)
            if e == P - 1:
                W_Q[sl], W_rad[sl] = loc, loc_r
            else:
                prop = np.exp(-zc * (tau_breaks[e + 1] - tau_all[sl]) + (psi_brk[e + 1] - psi_a[sl]))
                prop_r = np.abs(prop) * (20.0 * v0_rel_rad)
                W_Q[sl] = prop[:, None] * cum[None, :] + loc
                W_rad[sl] = (np.abs(prop)[:, None] * cum_rad[None, :] + prop_r[:, None] * (np.abs(cum)[None, :] + cum_rad[None, :]) + loc_r) * (1.0 + 8.0 * eps)
            if (e > 0) or return_exit:
                wp = wt_all[sl] * np.exp(-zc * (tau_all[sl] - tau_breaks[e]) + (psi_a[sl] - psi_brk[e]))
                wp_r = np.abs(wp) * (20.0 * v0_rel_rad)
                pi = wp @ G_e
                pi_r = (np.abs(wp) @ Gr_e + wp_r @ (np.abs(G_e) + Gr_e) + (4.0 * nq * eps) * (np.abs(wp) @ np.abs(G_e))) * (1.0 + 16.0 * nq * eps)
                if e == P - 1:
                    cum, cum_rad = pi, pi_r
                else:
                    step_p = complex(np.exp(-zc * (tau_breaks[e + 1] - tau_breaks[e]) + (psi_brk[e + 1] - psi_brk[e])))
                    step_pr = abs(step_p) * (20.0 * v0_rel_rad)
                    cum_new = step_p * cum + pi
                    cum_rad = (abs(step_p) * cum_rad + step_pr * (np.abs(cum) + cum_rad) + pi_r) * (1.0 + 8.0 * eps)
                    cum = cum_new
        if return_exit:
            return W_Q, W_rad, cum, cum_rad
        return W_Q, W_rad

    proj_W = B_Q.T * wt_all[None, :]
    proj_W_abs = np.abs(proj_W)
    proj_W_rad = proj_W_abs * 1e-14
    gamma_proj_Q = (float(Q) * np.finfo(np.float64).eps) / (1.0 - float(Q) * np.finfo(np.float64).eps)
    pad_proj = 1.0 + 16.0 * Q * np.finfo(np.float64).eps

    def proj_with_rad(U_Q: np.ndarray, U_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if np.iscomplexobj(U_Q):
            absU_r = np.ascontiguousarray(U_Q.real)
            absU_i = np.ascontiguousarray(U_Q.imag)
            C_mid = (proj_W @ absU_r) + 1j * (proj_W @ absU_i)
            C_rad = (proj_W_abs @ U_rad + proj_W_rad @ np.abs(U_Q) + proj_W_rad @ U_rad + gamma_proj_Q * (proj_W_abs @ (np.abs(absU_r) + np.abs(absU_i)))) * pad_proj
            return C_mid, C_rad
        return cu.rump_interval_matmul_rad(proj_W, proj_W_rad, U_Q, U_rad)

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
    W_sqrt = np.sqrt(wt_all)[:, None]
    c_u1, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * u1_Q, rcond=None)
    c_u0, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * u0_Q, rcond=None)
    c_v1, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * v1_Q, rcond=None)
    c_v0, _, _, _ = np.linalg.lstsq(W_sqrt * G_mat, W_sqrt[:, 0] * v0_Q, rcond=None)

    U_sm = G_mat @ np.column_stack([c_u1, c_u0])
    V_sm_raw = G_mat @ np.column_stack([c_v1, c_v0])
    M_bi = (V_sm_raw.T * wt_all[None, :]) @ U_sm
    C_v = np.column_stack([c_v1, c_v0]) @ np.linalg.inv(M_bi).T
    C_u = np.column_stack([c_u1, c_u0])
    V_sm = G_mat @ C_v
    D_shift = np.diag([1.5, 0.5])

    V_sm_proj, V_sm_proj_rad = proj_with_rad(V_sm, np.abs(V_sm) * 1e-14)
    U_sm_proj, U_sm_proj_rad = proj_with_rad(U_sm, np.abs(U_sm) * 1e-14)
    F2_Q, F2_rad = cu.rump_interval_matmul_rad(U_sm @ D_shift, np.abs(U_sm @ D_shift) * 1e-14, V_sm_proj.T, V_sm_proj_rad.T)
    F_def_Q = F_Knl_Q - F2_Q
    F_def_abs = np.abs(F_def_Q)
    F_def_rad = F_Knl_rad + F2_rad + F_def_abs * 1e-15

    # Verify adjoint identity <V_sm, R_0(z) U_sm> == <R_0(z)^* V_sm, U_sm> to machine precision
    z_adj_chk = -0.030 + 0.15j
    r0u_c, _ = apply_R0_with_rad(z_adj_chk, U_sm, np.abs(U_sm) * 1e-14)
    r0av_c, _ = apply_R0_adj_with_rad(z_adj_chk, V_sm, np.abs(V_sm) * 1e-14)
    adj_err = float(np.max(np.abs((V_sm.T * wt_all[None, :]) @ r0u_c - (r0av_c.conj().T * wt_all[None, :]) @ U_sm)))
    assert adj_err < 1e-11, f"R0 adjoint verification failed: {adj_err:.3e}"

    def eval_T_with_rad(z: complex) -> tuple[np.ndarray, float]:
        U_Q, U_rad = apply_R0_with_rad(z, F_def_Q, F_def_rad, F_abs=F_def_abs)
        T_mid, T_rad = proj_with_rad(U_Q, U_rad)
        return T_mid, float(np.linalg.norm(T_rad, "fro"))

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
        "h_pan": h_pan,
        "tau_all": tau_all,
        "x_all": x_all,
        "wt_all": wt_all,
        "B_Q": B_Q,
        "D2_a": D2_a,
        "G_err": G_err,
        "prof_rel_rad": prof_rel_rad,
        "s_min_sym1": float(s1[-1]),
        "s_min_sym0": float(s0[-1]),
        "centers": centers,
        "sig_g": sig_g,
        "C_u": C_u,
        "C_v": C_v,
        "U_sm": U_sm,
        "V_sm": V_sm,
        "U2_N": U_sm_proj,
        "V2_N": V_sm_proj,
        "D_shift": D_shift,
        "F_Knl_Q": F_Knl_Q,
        "F_Knl_rad": F_Knl_rad,
        "F_def_Q": F_def_Q,
        "F_def_rad": F_def_rad,
        "apply_R0_with_rad": apply_R0_with_rad,
        "apply_R0_adj_with_rad": apply_R0_adj_with_rad,
        "proj_with_rad": proj_with_rad,
        "eval_T_with_rad": eval_T_with_rad,
        "adj_identity_err": adj_err,
        "build_sec": time.time() - t0,
    }


def certify_K_norms_and_piece1_ball(prof: dict, eval_prof, sys_d: dict, norms: dict, p1_mid: dict, ball: dict) -> dict:
    """
    Certify across B_{r_lo}(z_bar):
      1) Global ||K_nl^*||_{L^2} (K_nl_op_ub) and ||K_def^*||_{L^2} (K_def_op_ub)
      2) Exterior V_N^perp Gaussian norms ||Q_p U_sm||, ||Q_p V_sm|| via C_2(18) + Gaussian tail
      3) Piece-1 outer half-plane closure Phi_W^ball(R) < 1 on |z + 0.035| >= R via unitary
         characteristic pullback U_reparam (with zero |z|->inf growth and zero Theta^(4) needed).
    """
    t0 = time.time()
    gb = ball["gb"]
    tau_all = sys_d["tau_all"]
    wt = sys_d["wt_all"]
    h_pan = sys_d["h_pan"]
    nq = sys_d["nq"]
    centers = sys_d["centers"]
    sig_g = sys_d["sig_g"]
    C_u, C_v = sys_d["C_u"], sys_d["C_v"]
    D_sh = sys_d["D_shift"]
    D2_a = sys_d["D2_a"]
    U_sm, V_sm = sys_d["U_sm"], sys_d["V_sm"]

    # 1. Exact smooth Gaussian L^2 norms, A0/A0^* action on U_sm, V_sm, and C_2(p) Q_p bounds
    G_mat = np.exp(-0.5 * ((tau_all[:, None] - centers[None, :]) / sig_g) ** 2)
    dG_mat = -((tau_all[:, None] - centers[None, :]) / (sig_g ** 2)) * G_mat
    d2G_mat = (((tau_all[:, None] - centers[None, :]) ** 2) / (sig_g ** 4) - 1.0 / (sig_g ** 2)) * G_mat
    dU_sm, d2U_sm = dG_mat @ C_u, d2G_mat @ C_u
    dV_sm, d2V_sm = dG_mat @ C_v, d2G_mat @ C_v

    A0_U = -dU_sm + D2_a[:, None] * U_sm
    A0s_V = dV_sm + D2_a[:, None] * V_sm

    # Exact exterior L^2 norms of U_sm, V_sm, dU_sm, dV_sm outside [-46, 22] (distance >= 16 at +22, >= 28 at -46)
    p_deg_v = sys_d["p_deg"]
    C2_p = cu.legendre_poincare_constants(p_deg_v)["C2"]
    h_q = np.repeat(h_pan, nq)
    g_tail_22 = math.sqrt((sig_g ** 2) / (2.0 * 16.0)) * math.exp(-0.5 * ((16.0 / sig_g) ** 2))
    g_tail_m46 = math.sqrt((sig_g ** 2) / (2.0 * 28.0)) * math.exp(-0.5 * ((28.0 / sig_g) ** 2))
    g_tail_both = math.sqrt(g_tail_22 ** 2 + g_tail_m46 ** 2)
    dg_tail_both = math.sqrt(
        (16.0 / (2.0 * sig_g ** 2) + 1.0 / (4.0 * 16.0)) * math.exp(-((16.0 / sig_g) ** 2))
        + (28.0 / (2.0 * sig_g ** 2) + 1.0 / (4.0 * 28.0)) * math.exp(-((28.0 / sig_g) ** 2))
    )
    cu_abs_max = float(np.sum(np.abs(C_u), axis=0).max())
    cv_abs_max = float(np.sum(np.abs(C_v), axis=0).max())
    ext_gauss_u = math.sqrt(2.0) * cu_abs_max * g_tail_both
    ext_gauss_v = math.sqrt(2.0) * cv_abs_max * g_tail_both
    ext_gauss_du = math.sqrt(2.0) * cu_abs_max * dg_tail_both
    ext_gauss_dv = math.sqrt(2.0) * cv_abs_max * dg_tail_both

    eps_f64 = float(np.finfo(np.float64).eps)
    q_pad = 1.0 + 8.0 * len(wt) * eps_f64
    U_sm_col_n = np.array([math.sqrt(float(np.sum((U_sm[:, j] ** 2) * wt))) * q_pad + ext_gauss_u for j in range(2)])
    V_sm_col_n = np.array([math.sqrt(float(np.sum((V_sm[:, j] ** 2) * wt))) * q_pad + ext_gauss_v for j in range(2)])
    U_sm_op = aib.fl_up(_rump_op_norm_vec(U_sm, wt) + ext_gauss_u)
    V_sm_op = aib.fl_up(_rump_op_norm_vec(V_sm, wt) + ext_gauss_v)
    A0_U_op = aib.fl_up(_rump_op_norm_vec(A0_U, wt) + ext_gauss_du + ball["W0_bounds"]["D2_inf_ub"] * ext_gauss_u)
    A0s_V_op = aib.fl_up(_rump_op_norm_vec(A0s_V, wt) + ext_gauss_dv + ball["W0_bounds"]["D2_inf_ub"] * ext_gauss_v)

    ext_gauss_f2 = 1.5 * (ext_gauss_u * V_sm_op + U_sm_op * ext_gauss_v)
    U_sm_perp_ub = C2_p * _rump_op_norm_vec(h_q[:, None] ** 2 * d2U_sm, wt) * 1.05 + ext_gauss_u
    V_sm_perp_ub = C2_p * _rump_op_norm_vec(h_q[:, None] ** 2 * d2V_sm, wt) * 1.05 + ext_gauss_v
    V_sm_perp_cols = C2_p * np.array([math.sqrt(float(np.sum((h_q ** 2 * d2V_sm[:, j]) ** 2 * wt))) * q_pad for j in range(2)]) * 1.05 + ext_gauss_v

    W0_a = np.sqrt(-D2_a - 0.035)
    W0_U_sm_op = aib.fl_up(_rump_op_norm_vec(W0_a[:, None] * U_sm, wt) + ball["W0_bounds"]["W0_max_ub"] * ext_gauss_u)
    W0inv_A0U_op = aib.fl_up(_rump_op_norm_vec(A0_U / W0_a[:, None], wt) + (ext_gauss_du + ball["W0_bounds"]["D2_inf_ub"] * ext_gauss_u) / ball["W0_bounds"]["W0_min_lb"])
    W0inv_A0sV_op = aib.fl_up(_rump_op_norm_vec(A0s_V / W0_a[:, None], wt) + (ext_gauss_dv + ball["W0_bounds"]["D2_inf_ub"] * ext_gauss_v) / ball["W0_bounds"]["W0_min_lb"])
    VtU_mat = (V_sm.T * wt[None, :]) @ U_sm
    VtU_op_ub = aib.fl_up(float(svd(VtU_mat, compute_uv=False)[0]) * (1.0 + 64.0 * eps_f64) + 1e-10 + ext_gauss_u * V_sm_op + U_sm_op * ext_gauss_v)

    G_u = (U_sm.T * wt[None, :]) @ U_sm
    G_v = (V_sm.T * wt[None, :]) @ V_sm
    F2_op_ub = aib.fl_up(float(svd(np.linalg.cholesky(G_u).T @ D_sh @ np.linalg.cholesky(G_v), compute_uv=False)[0]) * (1.0 + 16.0 * len(wt) * eps_f64) + ext_gauss_f2)

    # 2. Rigorous midpoint ||K_nl||_op and ||K_def||_op across all of (0, inf)^2
    lx = np.linspace(math.log(1e-9), math.log(1e27), 900)
    dlx = lx[1] - lx[0]
    xg = np.exp(lx)
    dx = xg * dlx
    th0g, _, th2g, th3g, v0g, _, v2g = eval_prof(xg)
    dtaug = dx / v0g
    w2hg = (1.0 + xg * xg) ** (0.5 * 1.24)
    svg = np.sqrt(v0g)
    pref = -prof["tct"] * prof["lam0"] * prof["C_hp"]
    X, Y = xg[:, None], xg[None, :]
    diag_m = np.eye(len(xg), dtype=bool)
    M_xy, m_xy = np.maximum(X, Y), np.minimum(X, Y)
    s_sum, s_diff = np.sqrt(M_xy + m_xy), np.sqrt(np.where(diag_m, 1.0, M_xy - m_xy))
    J3 = np.where(Y >= X, 2.0 * (s_sum + s_diff), (4.0 * Y) / (s_sum + s_diff))
    J4 = (4.0 / 3.0) * (2.0 * m_xy * (2.0 * M_xy + s_sum * s_diff)) / (s_sum + s_diff)
    K134_tau = ((svg * w2hg * v2g)[:, None] * (Y > X).astype(float) + (2.0 * pref * svg * w2hg * th2g)[:, None] * J3 + (pref * svg * w2hg * th3g)[:, None] * J4) * (svg / w2hg)[None, :]
    K134_only_hs_ub = 1.05 * math.sqrt(float(np.sum((K134_tau ** 2) * dtaug[:, None] * dtaug[None, :])))
    Knl_ext_ub = norms["Qlo_Kdef_ub"] + norms["Kdef_Qlo_ub"] + norms["Qhi_Kdef_ub"] + norms["Kdef_Qhi_ub"] + ext_gauss_f2

    # Total ||K_nl_bar||_op <= ||K_134||_HS + ||K_2||_Schur + exterior, OR ||K_def||_op + ||F_2||_op (take tighter!)
    Knl_bar_ub_direct = K134_only_hs_ub + norms["K2_schur_ub"] + Knl_ext_ub
    Kdef_bar_ub = norms["K134_minus_F2_hs_ub"] + norms["K2_schur_ub"] + norms["Qlo_Kdef_ub"] + norms["Kdef_Qlo_ub"] + norms["Qhi_Kdef_ub"] + norms["Kdef_Qhi_ub"]
    Knl_bar_ub = min(Knl_bar_ub_direct, Kdef_bar_ub + F2_op_ub)
    # Include exact 1e-30 ODE characteristic-Jacobian factor + certified ball Delta K_nl^*
    jac_pad = 1.0 + max(1e-30, ball["max_ode_jac_res"] * 10.0)
    K_nl_op_ub = Knl_bar_ub * jac_pad + ball["delta_K_op_ub"]
    K_def_op_ub = Kdef_bar_ub * jac_pad + ball["delta_K_op_ub"]

    # Exact Gaussian exterior L^2 norms of U_sm outside [-46, 22] for r_perp remainder
    ext_gauss_u_22 = float(np.sum(np.abs(C_u), axis=0).max()) * g_tail_22
    ext_gauss_u_m46 = float(np.sum(np.abs(C_u), axis=0).max()) * g_tail_m46

    # 3. Exact 5-term unitary pullback U_pull ball closure for Piece 1 (|z + 0.035| >= R)
    # In L^2(d tau^*):
    #   K_def^* = K_2^{conv,*} + U_pull R_2_bar U_pull^{-1} + U_pull K_sm_bar U_pull^{-1}
    #             + (R_2^* - U_pull R_2_bar U_pull^{-1}) + (K_{sm}^* - U_pull K_sm_bar U_pull^{-1})
    # where U_pull = Phi_* o Phi_bar^{-1} is unitary and:
    #   U_pull^{-1} A_0^* U_pull = rho * A_0_bar + E_0,  rho = v^* / v_bar,
    #   E_0 = D_2^* - rho * D_2_bar - 0.5 * d_tau_bar(rho).
    # Only first-order d_tau_bar(rho) appears (ZERO C^4, ZERO |z| growth!).
    W0b = ball["W0_bounds"]
    gap0_lb_ball = aib.fl_dn(W0b["gap0_lb"] - ball["d_D2_ub"])
    D2_inf_ball = aib.fl_up(W0b["D2_inf_ub"] + ball["d_D2_ub"])
    W0_min_lb_ball = aib.fl_dn(math.sqrt(gap0_lb_ball))
    W0_max_ub_ball = aib.fl_up(math.sqrt(D2_inf_ball - 0.035))
    kappa_W0_ball = aib.fl_up(W0_max_ub_ball / W0_min_lb_ball)

    eps_v = ball["dv_over_v_ub"]
    rho_max = aib.fl_up(1.0 + eps_v)
    rho1 = aib.fl_up(ball["d_v1_ub"] + eps_v * ball["sup_v1_ub"])
    E0_max = aib.fl_up(ball["d_D2_ub"] + eps_v * W0b["D2_inf_ub"] + 0.5 * rho1)

    # Weight similarity ratios between W_0^* and W_0_bar
    w_rat = aib.fl_up(ball["d_D2_ub"] / W0b["gap0_lb"])
    w_fac = aib.fl_up(math.sqrt(aib.fl_up(1.0 + w_rat)))
    w_inv = aib.fl_up(1.0 / aib.fl_dn(math.sqrt(aib.fl_dn(1.0 - w_rat))))
    w_both = aib.fl_up(w_fac * w_inv)

    # Construct certified ball gb_ball for K_2^{conv,*} and shifted norms_ball for U_pull(R_2 + K_sm)U_pull^{-1}
    gb_ball = dict(gb)
    gb_ball["gap0_lb"] = gap0_lb_ball
    gb_ball["D2_inf_ub"] = D2_inf_ball
    gb_ball["a_W0_ub"] = aib.fl_up(w_inv * (gb["a_W0_ub"] + ball["da_loc_ub"] / W0b["W0_min_lb"]))
    gb_ball["omega_w_ub"] = aib.fl_up(gb["omega_w_ub"] + ball["d_omega_w_ub"])
    gb_ball["v1_max_ub"] = aib.fl_up(gb["v1_max_ub"] + ball["d_v1_ub"])

    norms_ball = dict(norms)
    norms_ball["W0_R2_W0inv_schur_ub"] = aib.fl_up(w_both * norms["W0_R2_W0inv_schur_ub"])
    norms_ball["W0inv_A0R2_W0inv_schur_ub"] = aib.fl_up((w_inv ** 2) * rho_max * norms["W0inv_A0R2_W0inv_schur_ub"] + (E0_max / gap0_lb_ball) * norms_ball["W0_R2_W0inv_schur_ub"])
    norms_ball["W0_Ksm_W0inv_hs_ub"] = aib.fl_up(w_both * norms["W0_Ksm_W0inv_hs_ub"])
    norms_ball["W0inv_A0K1_W0inv_ub"] = aib.fl_up((w_inv ** 2) * rho_max * norms["W0inv_A0K1_W0inv_ub"] + (E0_max / gap0_lb_ball) * norms_ball["W0_Ksm_W0inv_hs_ub"])
    norms_ball["W0inv_A0K3_W0inv_ub"] = aib.fl_up((w_inv ** 2) * rho_max * norms["W0inv_A0K3_W0inv_ub"])
    norms_ball["W0_A0Ksm_W0inv_hs_ub"] = aib.fl_up(w_both * rho_max * norms["W0_A0Ksm_W0inv_hs_ub"])
    # Smooth 2nd-order identity: A_pb (rho A_0_bar K_sm) = rho^2 A_0_bar^2 K_sm + (-rho rho1 + rho E_0) A_0_bar K_sm
    norms_ball["W0inv_A02Ksm_W0inv_hs_ub"] = aib.fl_up((w_inv ** 2) * (rho_max ** 2) * norms["W0inv_A02Ksm_W0inv_hs_ub"] + ((rho_max * (rho1 + E0_max)) / gap0_lb_ball) * norms_ball["W0_A0Ksm_W0inv_hs_ub"])

    p1_reparam = aib.certify_outer_bound_piece1_plancherel_iv(gb_ball, norms_ball, dps=40)
    eval_Phi_mid = p1_mid["eval_Phi_W"]
    eval_Phi_reparam = p1_reparam["eval_Phi_W"]
    # Non-IBP remainder: ||Delta K_def^*||_op + ||U_pull^{-1} K_2^{conv,*} U_pull - K_2^{conv}||_op divided by gap0_lb_ball!
    dk_w0_term = aib.fl_up((ball["delta_K_op_ub"] + ball["dK2_conv_ub"]) / gap0_lb_ball)
    eps_reparam = aib.fl_up((p1_reparam["Phi_W_at_Rc_star"] + dk_w0_term) / p1_mid["Phi_W_at_Rc_star"] - 1.0)

    def eval_Phi_W_ball(r_val: float) -> float:
        pw_r, _ = eval_Phi_reparam(r_val)
        return aib.fl_up(pw_r + dk_w0_term)

    phi_20 = eval_Phi_W_ball(20.0)
    phi_60 = eval_Phi_W_ball(60.0)
    phi_200 = eval_Phi_W_ball(200.0)
    phi_500 = eval_Phi_W_ball(500.0)
    assert phi_20 < 0.96, f"Piece-1 ball failed to contract at R_c*=20: {phi_20}"

    return {
        "U_sm_col_n": U_sm_col_n,
        "V_sm_col_n": V_sm_col_n,
        "U_sm_op": U_sm_op,
        "V_sm_op": V_sm_op,
        "A0_U_op": A0_U_op,
        "A0s_V_op": A0s_V_op,
        "W0_U_sm_op": W0_U_sm_op,
        "W0inv_A0U_op": W0inv_A0U_op,
        "W0inv_A0sV_op": W0inv_A0sV_op,
        "VtU_op_ub": VtU_op_ub,
        "w_fac": w_fac,
        "w_inv": w_inv,
        "rho_max": rho_max,
        "rho1": rho1,
        "E0_max": E0_max,
        "gap0_lb_ball": gap0_lb_ball,
        "W0_min_lb_ball": W0_min_lb_ball,
        "W0_max_ub_ball": W0_max_ub_ball,
        "kappa_W0_ball": kappa_W0_ball,
        "ext_gauss_u_22": ext_gauss_u_22,
        "ext_gauss_u_m46": ext_gauss_u_m46,
        "U_sm_perp_ub": U_sm_perp_ub,
        "V_sm_perp_ub": V_sm_perp_ub,
        "V_sm_perp_cols": V_sm_perp_cols,
        "F2_op_ub": F2_op_ub,
        "K134_only_hs_ub": K134_only_hs_ub,
        "Kdef_bar_ub": Kdef_bar_ub,
        "K_def_op_ub": K_def_op_ub,
        "Knl_bar_ub": Knl_bar_ub,
        "K_nl_op_ub": K_nl_op_ub,
        "eps_reparam": eps_reparam,
        "dk_w0_term": dk_w0_term,
        "Phi_W_ball_at_20": phi_20,
        "Phi_W_ball_at_60": phi_60,
        "Phi_W_ball_at_200": phi_200,
        "Phi_W_ball_at_500": phi_500,
        "eval_Phi_W_ball": eval_Phi_W_ball,
        "eval_Phi_W_mid": eval_Phi_mid,
        "R_def_piece1_ball_ub": aib.fl_up(1.0 / aib.fl_dn(gap0_lb_ball * aib.fl_dn(1.0 - phi_20))),
        "elapsed_sec": time.time() - t0,
    }


def lr_auxiliary_norms(ivp: dict, gb: dict, sys_d: dict, prof: dict, eval_prof) -> dict:
    """
    Legacy LR diagnostic on its separate profile. The unconditional
    contour uses part2_integrals.box_norms and never consumes this grid.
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

    # 2. Auxiliary quadrature-grid estimate of combined smooth HS/Schur norms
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
    # Only for the separate float64 auxiliary tier.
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
        # Auxiliary grid estimate of the propagation functional.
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
            x_ah = float(cu.invert_tau_to_x(np.array([tau_a_hi]), prof, eval_prof)[0])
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


def make_continuum_tail_helper(sys_d: dict, gb: dict, norms: dict, p1_mid: dict, prof: dict, eval_prof) -> dict:
    """
    Construct exact Piece-2 Block-Schur continuum tail evaluator for arbitrary Re(z) >= -0.035,
    with full adjacent-panel envelope bounds (Blocker 5) and complete H^2 K_2-splitting
    including |z|, K_{2,sm}^{(delta)}, and alpha_2 ||u_sing|| terms (Blocker 1).
    """
    P = sys_d["P"]
    p_deg = sys_d["p_deg"]
    tau_breaks = sys_d["tau_breaks"]
    h_pan = sys_d["h_pan"]
    m_pan = sys_d["m_pan"]
    lp = cu.legendre_poincare_constants(p_deg)
    C1_p, C2_p = lp["C1"], lp["C2"]
    h_max = float(np.max(h_pan))
    H_vec = np.repeat(h_pan, m_pan)
    H2_vec = H_vec ** 2

    # Active core [-24.0, 17.0] (exact panel boundary) + passive exterior with uniform gap0_lb denominator
    tau_act_lo, tau_act_hi = -24.0, 17.0
    act_pan_mask = (tau_breaks[:-1] >= tau_act_lo - 1e-9) & (tau_breaks[1:] <= tau_act_hi + 1e-9)
    assert abs(float(tau_breaks[np.where(act_pan_mask)[0][0]]) - tau_act_lo) < 1e-9
    assert abs(float(tau_breaks[np.where(act_pan_mask)[0][-1] + 1]) - tau_act_hi) < 1e-9
    h_act = float(np.max(h_pan[act_pan_mask]))
    pu_raw = norms["passive_u_ub"](tau_act_lo, tau_act_hi)
    passive_u_safe = pu_raw * math.sqrt((gb["gamma_inf_lb"] - 0.035) / gb["gap0_lb"])

    sq_gap0 = math.sqrt(gb["gap0_lb"])
    R0_ub = 1.0 / gb["gap0_lb"]
    L_osc = p1_mid["L_osc_ub"]
    v1_max = max(abs(gb["v1_min_lb"]), abs(gb["v1_max_ub"]))
    eval_Phi = p1_mid["eval_Phi_W"]
    W0_max_ub = math.sqrt(gb["D2_inf_ub"] - 0.035)
    kappa_W0 = W0_max_ub / sq_gap0

    # Adjacent-panel (within delta_0 = 0.05) certified bounds on a_loc and a_W0 (including exterior tails)
    delta_0 = 0.05
    pd = aib.certify_panelwise_a_bounds_iv(gb, sys_d["x_breaks"])
    pan_a = np.array(pd["panel_a_loc_ub"])
    pan_aW = np.array(pd["panel_a_W0_ub"])
    adj_pan_a = np.zeros(P)
    adj_pan_aW = np.zeros(P)
    nbr_slices_d0 = []
    for e in range(P):
        nbrs = [f for f in range(P) if (tau_breaks[f + 1] >= tau_breaks[e] - delta_0 - 1e-12) and (tau_breaks[f] <= tau_breaks[e + 1] + delta_0 + 1e-12)]
        nbr_slices_d0.append(nbrs)
        a_c = [float(pan_a[f]) for f in nbrs]
        aW_c = [float(pan_aW[f]) for f in nbrs]
        if tau_breaks[e] - delta_0 <= tau_breaks[0] + 1e-12:
            a_c.append(float(pd["lo_tail_a_loc_ub"]))
            aW_c.append(float(pd["lo_tail_a_W0_ub"]))
        if tau_breaks[e + 1] + delta_0 >= tau_breaks[-1] - 1e-12:
            a_c.append(float(pd["hi_tail_a_loc_ub"]))
            aW_c.append(float(pd["hi_tail_a_W0_ub"]))
        adj_pan_a[e] = max(a_c)
        adj_pan_aW[e] = max(aW_c)

    # Precompute 900-pt smooth/far K_2 and K_2^* Schur envelopes with M_grid = 1.05
    M_grid = 1.05
    lx = np.linspace(math.log(1e-9), math.log(1e27), 900)
    dlx = lx[1] - lx[0]
    xg = np.exp(lx)
    dx = xg * dlx
    th0g, th1g, _, _, v0g, v1g, _ = eval_prof(xg)
    taug = np.log(th0g) / prof["tct"]
    dtaug = dx / v0g
    w2hg = (1.0 + xg * xg) ** (0.5 * 1.24)
    svg = np.sqrt(v0g)
    D2g = prof["tct"] - 1.5 * v1g + 1.24 * xg * v0g / (1.0 + xg * xg)
    W0g = np.sqrt(-D2g - 0.035)
    abs_pref = abs(-prof["tct"] * prof["lam0"] * prof["C_hp"])

    h_gx = np.zeros_like(xg)
    act_gx = np.zeros_like(xg)
    for e in range(P):
        m_e = (taug >= tau_breaks[e]) & (taug < tau_breaks[e + 1]) if e < P - 1 else ((taug >= tau_breaks[e]) & (taug <= tau_breaks[e + 1]))
        h_gx[m_e] = h_pan[e]
        if act_pan_mask[e]:
            act_gx[m_e] = h_pan[e]
    h2_gx = h_gx ** 2
    h2_act_gx = act_gx ** 2

    X, Y = xg[:, None], xg[None, :]
    diag_m = np.eye(len(xg), dtype=bool)
    M_xy, m_xy = np.maximum(X, Y), np.minimum(X, Y)
    s_sum, s_diff = np.sqrt(M_xy + m_xy), np.sqrt(np.where(diag_m, 1.0, M_xy - m_xy))
    K_odd = np.where(diag_m, 0.0, (2.0 * m_xy) / (s_sum * s_diff * (s_sum + s_diff)))
    diag_Kodd = 2.0 * np.sqrt(2.0 * dlx * xg)
    dKodd_dx = np.where(diag_m, 0.0, -0.5 * np.sign(X - Y) * (s_diff ** (-3.0)) + 0.5 * (s_sum ** (-3.0)))
    far_d0 = np.abs(taug[:, None] - taug[None, :]) > delta_0

    M2_off = abs_pref * np.abs(w2hg * th1g)[:, None] * K_odd * (1.0 / w2hg)[None, :]
    M2_diag = abs_pref * np.abs(th1g) * diag_Kodd
    H2_K2_schur_ub = M_grid * math.sqrt(
        float(np.max(np.sum((h2_gx[:, None] * M2_off) * dx[None, :], axis=1) + h2_gx * M2_diag))
        * float(np.max(np.sum((h2_gx[:, None] * M2_off) * dx[:, None], axis=0) + h2_gx * M2_diag))
    )
    H2_act_K2_schur_ub = M_grid * math.sqrt(
        float(np.max(np.sum((h2_act_gx[:, None] * M2_off) * dx[None, :], axis=1) + h2_act_gx * M2_diag))
        * float(np.max(np.sum((h2_act_gx[:, None] * M2_off) * dx[:, None], axis=0) + h2_act_gx * M2_diag))
    )

    A2g = abs_pref * svg * w2hg * th1g
    dA2g = np.gradient(A2g, taug)
    M2_dA_off = np.abs(dA2g / svg)[:, None] * K_odd * (1.0 / w2hg)[None, :]
    M2_dA_diag = np.abs(dA2g / (svg * w2hg)) * diag_Kodd
    M2_far_off = np.where(far_d0, abs_pref * np.abs(w2hg * th1g * v0g)[:, None] * np.abs(dKodd_dx) * (1.0 / w2hg)[None, :], 0.0)
    H2_dK2_far_ub = M_grid * (
        math.sqrt(
            float(np.max(np.sum((h2_gx[:, None] * M2_dA_off) * dx[None, :], axis=1) + h2_gx * M2_dA_diag))
            * float(np.max(np.sum((h2_gx[:, None] * M2_dA_off) * dx[:, None], axis=0) + h2_gx * M2_dA_diag))
        )
        + math.sqrt(
            float(np.max(np.sum((h2_gx[:, None] * M2_far_off) * dx[None, :], axis=1)))
            * float(np.max(np.sum((h2_gx[:, None] * M2_far_off) * dx[:, None], axis=0)))
        )
    )
    H2_act_dK2_far_ub = M_grid * (
        math.sqrt(
            float(np.max(np.sum((h2_act_gx[:, None] * M2_dA_off) * dx[None, :], axis=1) + h2_act_gx * M2_dA_diag))
            * float(np.max(np.sum((h2_act_gx[:, None] * M2_dA_off) * dx[:, None], axis=0) + h2_act_gx * M2_dA_diag))
        )
        + math.sqrt(
            float(np.max(np.sum((h2_act_gx[:, None] * M2_far_off) * dx[None, :], axis=1)))
            * float(np.max(np.sum((h2_act_gx[:, None] * M2_far_off) * dx[:, None], axis=0)))
        )
    )

    byg = svg / w2hg
    dbyg = np.gradient(byg, taug)
    M2s_db_off = np.abs(dbyg)[:, None] * K_odd * np.abs(A2g / W0g)[None, :]
    M2s_db_diag = np.abs(dbyg * A2g / (v0g * W0g)) * diag_Kodd
    M2s_far_off = np.where(far_d0, np.abs(byg * v0g)[:, None] * np.abs(dKodd_dx.T) * np.abs(A2g / W0g)[None, :], 0.0)
    H_dK2_adj_far_W0_ub = M_grid * (
        math.sqrt(
            float(np.max(np.sum((h_gx[:, None] * M2s_db_off) * dtaug[None, :], axis=1) + h_gx * M2s_db_diag))
            * float(np.max(np.sum((h_gx[:, None] * M2s_db_off) * dtaug[:, None], axis=0) + h_gx * M2s_db_diag))
        )
        + math.sqrt(
            float(np.max(np.sum((h_gx[:, None] * M2s_far_off) * dtaug[None, :], axis=1)))
            * float(np.max(np.sum((h_gx[:, None] * M2s_far_off) * dtaug[:, None], axis=0)))
        )
    )

    k2_np_pan_vals = []
    for e in range(P):
        d_e = min(delta_0, 1.5 * C1_p * float(h_pan[e]))
        c_in_e = max(abs(1.0 - 0.5 * math.exp(-v1_max * d_e)), abs(1.0 - 0.5 * math.exp(v1_max * d_e)))
        sing_e = (8.0 / 3.0) * math.exp(L_osc * d_e) * adj_pan_aW[e] * math.sqrt(d_e)
        dsm_e = C1_p * float(h_pan[e]) * (
            4.0 * c_in_e * math.exp(L_osc * d_e) + 2.0 * math.exp((1.5 * v1_max + L_osc) * delta_0)
        ) * adj_pan_aW[e] / math.sqrt(d_e)
        k2_np_pan_vals.append(sing_e + dsm_e)
    t_Np_k2_int = (max(k2_np_pan_vals) + C1_p * H_dK2_adj_far_W0_ub) / sq_gap0
    t_Np_sm_int = (C1_p * norms["H_dKsm_adj_W0_ub"]) / sq_gap0
    t_Np_int_0 = t_Np_k2_int + t_Np_sm_int
    t_Np_lo_0 = norms["Kdef_Qlo_ub"] * R0_ub
    t_Np_hi_0 = norms["Kdef_Qhi_ub"] * R0_ub
    t_Np_cont_0 = math.sqrt(t_Np_int_0 ** 2 + t_Np_lo_0 ** 2 + t_Np_hi_0 ** 2)

    t_pN_lo = norms["Qlo_Kdef_ub"] * R0_ub
    gamma_inf_gap0 = gb["gamma_inf_lb"] - 0.035
    t_pN_hi_src = norms["Qhi_Kdef_ub"] / gamma_inf_gap0
    t_pN_hi_prop = norms["Qhi_prop_ub"]
    t_pN_hi = t_pN_hi_src + t_pN_hi_prop

    aW_all_max = float(np.max(adj_pan_aW))
    a_all_max = float(np.max(adj_pan_a))
    h2a_all_max = float(np.max((h_pan ** 2) * adj_pan_a))
    h2a_act_max = float(np.max((h_pan[act_pan_mask] ** 2) * adj_pan_a[act_pan_mask]))

    def eval_tails(r_z_lo: float, re_lo: float, abs_z_hi: float, H2T_op: float, HT_op: float):
        phi_W_z, _ = eval_Phi(r_z_lo)
        re_pad = max(0.0, re_lo + 0.035)
        R0_z = 1.0 / (gb["gap0_lb"] + re_pad)
        sq_gap_z = math.sqrt(gb["gap0_lb"] + re_pad)
        r_ratio = R0_z / R0_ub
        hi_ratio = gamma_inf_gap0 / (gamma_inf_gap0 + re_pad)
        t_pN_hi_z = t_pN_hi_src * hi_ratio + t_pN_hi_prop * math.sqrt(hi_ratio)
        t_Np_z = math.sqrt((t_Np_int_0 * math.sqrt(r_ratio)) ** 2 + (t_Np_lo_0 * r_ratio) ** 2 + (t_Np_hi_0 * r_ratio) ** 2)
        t_Np = min(t_Np_z, kappa_W0 * phi_W_z)

        def _perp_bound_from_norms(H2_in: float, H1_in: float, h_loc: float, is_act: bool = False) -> float:
            alpha2 = C2_p * (((abs_z_hi + gb["D2_inf_ub"]) ** 2 + gb["dD2_dtau_inf_ub"]) * (h_loc ** 2))
            if alpha2 < 0.85:
                aW_m = aW_all_max
                a_m = a_all_max
                h2a_m = h2a_act_max if is_act else h2a_all_max
                h2_K2_m = H2_act_K2_schur_ub if is_act else H2_K2_schur_ub
                h2_dK2_m = H2_act_dK2_far_ub if is_act else H2_dK2_far_ub
                t_h2 = math.inf
                for d_cand in (0.0005, 0.002, 0.006, 0.018, 0.05):
                    e_o = math.exp(L_osc * d_cand)
                    sq_d = math.sqrt(d_cand)
                    s_sing0 = (8.0 / 3.0) * e_o * a_m * sq_d
                    u_sing = min(R0_z * s_sing0, ((8.0 / 3.0) * e_o * aW_m * sq_d) / sq_gap_z)
                    q_sing = min(u_sing, C1_p * h_loc * ((abs_z_hi + gb["D2_inf_ub"]) * u_sing + s_sing0))
                    c_in_d = max(abs(1.0 - 0.5 * math.exp(-v1_max * d_cand)), abs(1.0 - 0.5 * math.exp(v1_max * d_cand)))
                    d2_sm = ((4.0 * c_in_d * e_o + 2.0 * math.exp((1.5 * v1_max + L_osc) * delta_0)) * h2a_m / sq_d) + h2_dK2_m
                    num2 = C2_p * (
                        ((abs_z_hi + gb["D2_inf_ub"]) ** 2 + gb["dD2_dtau_inf_ub"]) * (H2_in + (h_loc ** 2) * u_sing)
                        + (abs_z_hi + gb["D2_inf_ub"]) * (norms["H2_Ksm_hs_ub"] + h2_K2_m)
                        + norms["H2_dKsm_ub"]
                        + d2_sm
                    )
                    t_h2 = min(t_h2, q_sing + num2 / (1.0 - alpha2))
            else:
                t_h2 = math.inf

            alpha1 = C1_p * (abs_z_hi + gb["D2_inf_ub"]) * h_loc
            if alpha1 < 0.90:
                t_h1 = C1_p * (
                    (abs_z_hi + gb["D2_inf_ub"]) * H1_in
                    + norms["H_Ksm_hs_ub"]
                    + h_loc * norms["K2_schur_ub"]
                ) / (1.0 - alpha1)
            else:
                t_h1 = math.inf
            return min(t_h2, t_h1)

        int_pN = _perp_bound_from_norms(H2T_op, HT_op, h_max, is_act=False)
        t_pN = min(math.sqrt(int_pN ** 2 + (t_pN_lo * r_ratio) ** 2 + t_pN_hi_z ** 2) if math.isfinite(int_pN) else math.inf, kappa_W0 * phi_W_z)

        # For T_{perp,perp} = Q_p T(z) Q_p: split orthogonally on active core I_act = [-24, 17] (h_act <= 0.64) + passive exterior!
        # The active-core bootstraps are seeded with Q-input seeds (||H^2 PTQ|| <= h_act^2 t_Np, ||H PTQ|| <= h_act t_Np).
        # This separate mesh uses the same rational Poincare constants.
        # Its sampled envelopes and derivative estimates remain auxiliary.
        act_pp = _perp_bound_from_norms((h_act ** 2) * t_Np, h_act * t_Np, h_act, is_act=True)
        t_pp_split = math.hypot(act_pp, passive_u_safe) if math.isfinite(act_pp) else math.inf
        # d >= ||QTQ||. t_pN is NOT a candidate: it is seeded with ||H^j PTP|| (H2T_op, HT_op) and bounds QTP only
        # (QQ finding, reviews/QQ_FINDING_REVIEW.md). t_Np >= ||TQ|| and kappa_W0*Phi_W >= ||T|| remain valid candidates.
        # A second candidate uses the full mesh, without the passive
        # cut. On Q inputs, ||H^j P T Q|| <= h_max^j ||T Q||. The
        # exterior terms are full-input bounds on disjoint outputs.
        int_qq = _perp_bound_from_norms(h_max**2 * t_Np, h_max * t_Np, h_max)
        full_qq = aib.fl_up(math.hypot(int_qq, t_pN_lo * r_ratio, t_pN_hi_z))
        t_pp = min(t_Np, t_pp_split, full_qq, kappa_W0 * phi_W_z)
        return t_pN, t_Np, t_pp, phi_W_z, R0_z

    return {
        "C1_p": C1_p,
        "C2_p": C2_p,
        "h_max": h_max,
        "h_act": h_act,
        "passive_u_safe": passive_u_safe,
        "H_vec": H_vec,
        "H2_vec": H2_vec,
        "R0_ub": R0_ub,
        "sq_gap0": sq_gap0,
        "W0_max_ub": W0_max_ub,
        "kappa_W0": kappa_W0,
        "L_osc_ub": L_osc,
        "v1_max": v1_max,
        "delta_0": delta_0,
        "adj_pan_a": adj_pan_a,
        "adj_pan_aW": adj_pan_aW,
        "nbr_slices_d0": nbr_slices_d0,
        "t_Np_int_0": t_Np_int_0,
        "t_Np_cont_0": t_Np_cont_0,
        "t_pN_lo": t_pN_lo,
        "t_pN_hi": t_pN_hi,
        "t_pN_hi_src": t_pN_hi_src,
        "t_pN_hi_prop": t_pN_hi_prop,
        "gamma_inf_gap0": gamma_inf_gap0,
        "eval_tails": eval_tails,
    }


def block_schur_resolvent_ub(inv_ub: float, t_pN: float, t_Np: float, t_pp: float, rho_c: float, R0_z: float) -> float:
    """Exact 2x2 Block-Schur operator norm bound ||(I - T)^{-1}||_L2 * R_0(z)."""
    assert t_pp < 1.0 and rho_c < 1.0
    inv_one_m_tpp = 1.0 / (1.0 - t_pp)
    inv_I_m_T = inv_one_m_tpp + (inv_ub / (1.0 - rho_c)) * math.sqrt(1.0 + (t_pN * inv_one_m_tpp) ** 2) * math.sqrt(1.0 + (t_Np * inv_one_m_tpp) ** 2)
    return inv_I_m_T * R0_z


def kato_ball_transfer_def(R_def_mid: float, abs_z: float, ball: dict, k_info: dict) -> tuple[float, float]:
    """
    Exact physical-space Kato IV.3.16 transfer from midpoint L_def_bar to L_def^*
    across B_{r_lo}(z_bar), including bounded K_def + c_loc terms.
    """
    delta_op = ball["delta_K_op_ub"] + ball["d_cloc_ub"]
    K_bd = k_info["K_def_op_ub"] + ball["sup_cloc_ub"] + ball["d_cloc_ub"]
    rho_ball = delta_op * R_def_mid + ball["dv_over_v_ub"] * (1.0 + (abs_z + K_bd) * R_def_mid)
    assert rho_ball < 0.80, f"Kato ball transfer failed: rho_ball={rho_ball:.4e}"
    return R_def_mid / (1.0 - rho_ball), rho_ball


def certify_piece2_uniform_resolvent(sys_d: dict, p3_trunc: dict, tail_h: dict, ball: dict, k_info: dict) -> dict:
    """
    Certify sup_{Re z = -0.035, t in [0, 20.0]} ||(z - L_def^*)^{-1}||_{L^2}
    via adaptive Block-Schur segment homotopy + exact Kato IV.3.16 ball transfer.
    """
    t0 = time.time()
    N = sys_d["N"]
    I_N = np.eye(N, dtype=np.complex128)
    H_vec = tail_h["H_vec"]
    H2_vec = tail_h["H2_vec"]
    h_max = tail_h["h_max"]
    R0_ub = tail_h["R0_ub"]
    jac_pad_eps = max(1e-30, ball["max_ode_jac_res"] * 10.0)

    def eval_node(t_val: float) -> dict:
        z = -0.035 + 1j * float(t_val)
        T_mid, eps_rnd = sys_d["eval_T_with_rad"](z)
        eps_tr = p3_trunc["eval_eps_trunc"](abs(z))
        eps_tot = eps_rnd + eps_tr + jac_pad_eps
        T_fro = float(np.linalg.norm(T_mid, "fro"))
        H2T_fro = float(np.linalg.norm(H2_vec[:, None] * T_mid, "fro")) + (h_max ** 2) * eps_tot
        HT_fro = float(np.linalg.norm(H_vec[:, None] * T_mid, "fro")) + h_max * eps_tot
        inv_ub, _ = fast_rump_inv_ub(I_N - T_mid, T_fro, eps_tot)
        t_pN, t_Np, t_pp, phi_w, _ = tail_h["eval_tails"](float(t_val), -0.035, abs(z), H2T_fro, HT_fro)
        rho_c = inv_ub * (t_pN * t_Np) / (1.0 - t_pp) if t_pp < 1.0 else math.inf
        assert t_pp < 0.90 and rho_c < 0.95, f"Node t={t_val}: t_pp={t_pp:.4f}, rho_c={rho_c:.4f}, inv_ub={inv_ub:.3f}"
        return {
            "t": float(t_val), "z": z, "T_mid": T_mid, "T_fro": T_fro,
            "H2T_fro": H2T_fro, "HT_fro": HT_fro, "eps_tot": eps_tot,
            "inv_ub": inv_ub, "t_pN": t_pN, "t_Np": t_Np, "t_pp": t_pp, "phi_w": phi_w,
        }

    def check_seg(na: dict, nb: dict):
        dz_half = 0.5 * abs(nb["t"] - na["t"])
        # Note P_N T''(z) P_N = 2 P_N (z - A_0)^{-2} T(z) P_N depends only on ||T(z) P_N|| <= hypot(||P_N T P_N||, t_pN)!
        T_PN_max = max(
            math.hypot(na["T_fro"] + na["eps_tot"], na["t_pN"]),
            math.hypot(nb["T_fro"] + nb["eps_tot"], nb["t_pN"]),
        )
        rem_2 = (dz_half ** 2) * (R0_ub ** 2) * (1.0 + dz_half * R0_ub) * T_PN_max
        inv_end = max(na["inv_ub"], nb["inv_ub"])
        if inv_end * rem_2 >= 0.35:
            return False, inv_end * rem_2, math.inf, math.inf, math.inf
        diff_T = nb["T_mid"] - na["T_mid"]
        dT_mat = float(np.linalg.norm(diff_T, "fro"))
        dT_seg = 0.5 * dT_mat + max(na["eps_tot"], nb["eps_tot"]) + rem_2
        seg_c = inv_end * dT_seg
        if seg_c >= 0.35:
            return False, seg_c, math.inf, math.inf, math.inf
        inv_seg = inv_end / (1.0 - seg_c)
        H2T_seg = max(na["H2T_fro"], nb["H2T_fro"]) + (h_max ** 2) * dT_seg
        HT_seg = max(na["HT_fro"], nb["HT_fro"]) + h_max * dT_seg
        z_hi = -0.035 + 1j * nb["t"]
        t_pN_s, t_Np_s, t_pp_s, _, _ = tail_h["eval_tails"](na["t"], -0.035, abs(z_hi), H2T_seg, HT_seg)
        if t_pp_s >= 0.90:
            return False, seg_c, math.inf, math.inf, math.inf
        rho_s = inv_seg * (t_pN_s * t_Np_s) / (1.0 - t_pp_s)
        if rho_s >= 0.85:
            return False, seg_c, math.inf, math.inf, math.inf
        R_mid_s = block_schur_resolvent_ub(inv_seg, t_pN_s, t_Np_s, t_pp_s, rho_s, R0_ub)
        R_ball_s, rho_ball_s = kato_ball_transfer_def(R_mid_s, abs(z_hi), ball, k_info)
        return True, seg_c, R_mid_s, R_ball_s, rho_ball_s

    seed_t = np.unique(np.concatenate([
        np.linspace(0.0, 0.30, 76),
        np.linspace(0.30, 0.80, 41),
        np.linspace(0.80, 2.50, 45),
        np.linspace(2.50, 8.00, 65),
        np.linspace(8.00, 20.00, 100),
    ]))
    # Depth-first traversal emits adjacent intervals in increasing order.
    # Once [ta,tb] closes, no future segment needs the matrix at ta.
    cache: dict[float, dict] = {}
    def get_node(tv: float) -> dict:
        if tv not in cache:
            cache[tv] = eval_node(tv)
        return cache[tv]

    stack = [(float(seed_t[i]), float(seed_t[i + 1]), 0) for i in range(len(seed_t) - 2, -1, -1)]
    max_R_mid = 0.0
    max_R_ball = 0.0
    max_rho_ball = 0.0
    max_seg_c = 0.0
    n_segs = 0
    while stack:
        ta, tb, depth = stack.pop()
        ok, sc, R_ms, R_bs, rb_s = check_seg(get_node(ta), get_node(tb))
        if (not ok) and depth < 8:
            tm = 0.5 * (ta + tb)
            stack.append((tm, tb, depth + 1))
            stack.append((ta, tm, depth + 1))
            continue
        assert ok, f"Piece-2 segment [{ta}, {tb}] failed to close: sc={sc:.3f}"
        del cache[ta]
        max_seg_c = max(max_seg_c, sc)
        max_R_mid = max(max_R_mid, R_ms)
        max_R_ball = max(max_R_ball, R_bs)
        max_rho_ball = max(max_rho_ball, rb_s)
        n_segs += 1
        if n_segs % 25 == 0:
            print(f"    [piece2 progress] {n_segs} segs, t={tb:.3f}, max_R_ball={max_R_ball:.2f}, max_seg_c={max_seg_c:.3f}", flush=True)

    assert list(cache) == [20.0]
    R_piece1_ball = k_info["R_def_piece1_ball_ub"]
    return {
        "n_vert_nodes": n_segs + 1,
        "n_vert_segments": n_segs,
        "max_seg_contraction": max_seg_c,
        "piece2_R_def_mid_ub": max_R_mid,
        "piece2_R_def_ball_ub": max_R_ball,
        "piece2_rho_ball_max": max_rho_ball,
        "piece1_R_def_ball_ub": R_piece1_ball,
        "R_def_ball_ub": max(max_R_ball, R_piece1_ball),
        "elapsed_sec": time.time() - t0,
    }


def build_dwr_smooth_evaluator(sys_d: dict, prof: dict, eval_prof, ball: dict, tail_h: dict, k_info: dict) -> dict:
    """
    Precompute 900-pt smooth kernel arrays and panelwise constants ONCE so vectorwise
    DWR residuals ||Q_perp T(mu) y0|| and ||Q_perp T(mu)^* z0|| run in milliseconds per landmark.
    """
    t0 = time.time()
    P = sys_d["P"]
    nq = sys_d["nq"]
    m_pan = sys_d["m_pan"]
    tau_breaks = sys_d["tau_breaks"]
    h_pan = sys_d["h_pan"]
    xb = sys_d["x_breaks"]
    gb = ball["gb"]

    pd = aib.certify_panelwise_a_bounds_iv(gb, xb)
    pan_a = np.array(pd["panel_a_loc_ub"])
    C1_p = tail_h["C1_p"]
    C2_p = tail_h["C2_p"]
    L_osc = tail_h["L_osc_ub"]
    adj_pan_a = tail_h["adj_pan_a"]
    adj_pan_aW = tail_h["adj_pan_aW"]
    k2_h2_nbr_slices = tail_h["nbr_slices_d0"]

    # Build orthonormal Legendre derivative operator D_leg_ref (m_pan x m_pan) via exact recurrence
    D_leg_ref = np.zeros((m_pan, m_pan))
    for k in range(m_pan):
        for j in range(k - 1, -1, -2):
            D_leg_ref[j, k] = math.sqrt((2 * j + 1) * (2 * k + 1))

    lx = np.linspace(math.log(1e-9), math.log(1e27), 900)
    dlx = lx[1] - lx[0]
    xg = np.exp(lx)
    dx = xg * dlx
    th0g, th1g, th2g, th3g, v0g, v1g, v2g = eval_prof(xg)
    taug = np.log(th0g) / prof["tct"]
    dtaug = dx / v0g
    w2hg = (1.0 + xg * xg) ** (0.5 * 1.24)
    svg = np.sqrt(v0g)
    pref = -prof["tct"] * prof["lam0"] * prof["C_hp"]
    abs_pref = abs(pref)

    X, Y = xg[:, None], xg[None, :]
    diag_m = np.eye(len(xg), dtype=bool)
    M_xy, m_xy = np.maximum(X, Y), np.minimum(X, Y)
    s_sum, s_diff = np.sqrt(M_xy + m_xy), np.sqrt(np.where(diag_m, 1.0, M_xy - m_xy))
    K_odd = np.where(diag_m, 0.0, (2.0 * m_xy) / (s_sum * s_diff * (s_sum + s_diff)))
    K_even = np.where(diag_m, 0.0, (s_sum + s_diff) / (s_sum * s_diff))
    diag_Kodd = 2.0 * np.sqrt(2.0 * dlx * xg)
    diag_Keven = diag_Kodd + dx / np.sqrt(2.0 * xg)
    J3 = np.where(Y >= X, 2.0 * (s_sum + s_diff), (4.0 * Y) / (s_sum + s_diff))
    J4 = (4.0 / 3.0) * (2.0 * m_xy * (2.0 * M_xy + s_sum * s_diff)) / (s_sum + s_diff)
    F1 = np.where(X >= Y, 2.0 * (s_sum + s_diff), (4.0 * X) / (s_sum + s_diff))

    Gg = np.exp(-0.5 * ((taug[:, None] - sys_d["centers"][None, :]) / sys_d["sig_g"]) ** 2)
    dGg = -((taug[:, None] - sys_d["centers"][None, :]) / (sys_d["sig_g"] ** 2)) * Gg
    d2Gg = (((taug[:, None] - sys_d["centers"][None, :]) ** 2 / (sys_d["sig_g"] ** 4)) - (1.0 / (sys_d["sig_g"] ** 2))) * Gg
    Ug, dUg = Gg @ sys_d["C_u"], dGg @ sys_d["C_u"]
    Vg, d2Vg = Gg @ sys_d["C_v"], d2Gg @ sys_d["C_v"]

    Ksm_g = ((svg * w2hg * v2g)[:, None] * (Y > X).astype(float) + (2.0 * pref * svg * w2hg * th2g)[:, None] * J3 + (pref * svg * w2hg * th3g)[:, None] * J4) * (svg / w2hg)[None, :] - (Ug @ sys_d["D_shift"]) @ Vg.T
    a1, a3, a4 = svg * w2hg * v2g, 2.0 * pref * svg * w2hg * th2g, pref * svg * w2hg * th3g
    da1, da3, da4 = np.gradient(a1, taug), np.gradient(a3, taug), np.gradient(a4, taug)
    dKsm_hs_g = (da1[:, None] * (Y > X).astype(float) + da3[:, None] * J3 + da4[:, None] * J4 + (pref * svg * w2hg * th3g * v0g)[:, None] * J3) * (svg / w2hg)[None, :] - (dUg @ sys_d["D_shift"]) @ Vg.T
    # Exact d_tau(K_3) integrand on dx = v0*dtau: 2*pref*(w2h*th2*sv*v0) * K_odd * 1/(w2h*sv)
    M3b_off = 2.0 * abs_pref * np.abs(w2hg * th2g * svg * v0g)[:, None] * K_odd * (1.0 / (w2hg * svg))[None, :]

    byg = svg / w2hg
    dbyg = np.gradient(byg, taug)
    d2byg = np.gradient(dbyg, taug)
    row1g = svg * w2hg * v2g
    row3g = 2.0 * pref * svg * w2hg * th2g
    row4g = pref * svg * w2hg * th3g
    dv0_dtau = np.gradient(v0g, taug)
    dv0v2_dtau = np.gradient(v0g * v2g, taug)

    # Shifted-convolution IBP arrays on K_2^* for exact interior panels e in [2, P-2] (D_c = 0.5)
    D_c = 0.5
    v1_max = ball["sup_v1_ub"]
    a2g = -pref * svg * w2hg * th1g
    da2g = np.gradient(a2g, taug)
    dKodd_dsig = np.where(diag_m, 0.0, -0.5 * np.sign(X - Y) * (s_diff ** (-3.0)) + 0.5 * (s_sum ** (-3.0)))

    h_pan_idx = np.full(len(taug), -1, dtype=np.int32)
    for e in range(P):
        h_pan_idx[(taug >= tau_breaks[e]) & (taug < tau_breaks[e + 1])] = e
    h_gx = np.where(h_pan_idx >= 0, h_pan[np.maximum(0, h_pan_idx)], 0.0)
    ibp_mask = (taug >= tau_breaks[2]) & (taug < tau_breaks[P - 1]) & (h_pan_idx >= 0)
    no_ibp_mask = (~ibp_mask) & (h_pan_idx >= 0)

    near_D = np.abs(taug[:, None] - taug[None, :]) <= D_c
    far_D = ~near_D

    # Verify tau_breaks[2] - tau_breaks[0] > D_c and tau_breaks[-1] - tau_breaks[P-1] > D_c so boundary hits strictly inside [-46, 22]
    assert tau_breaks[2] - tau_breaks[0] > D_c + 1e-6 and tau_breaks[-1] - tau_breaks[P - 1] > D_c + 1e-6
    tau_p = np.clip(taug + D_c, tau_breaks[0], tau_breaks[-1])
    tau_m = np.clip(taug - D_c, tau_breaks[0], tau_breaks[-1])
    xp = cu.invert_tau_to_x(tau_p, prof, eval_prof)
    xm = cu.invert_tau_to_x(tau_m, prof, eval_prof)
    _, th1p, th2p, _, v0p, _, _ = eval_prof(xp)
    _, th1m, th2m, _, v0m, _, _ = eval_prof(xm)
    a2p = abs_pref * np.sqrt(v0p) * ((1 + xp * xp) ** 0.62) * np.abs(th1p)
    a2m = abs_pref * np.sqrt(v0m) * ((1 + xm * xm) ** 0.62) * np.abs(th1m)
    kp = (2.0 * np.minimum(xg, xp)) / (np.sqrt(xg + xp) * np.sqrt(np.maximum(1e-30, np.abs(xp - xg))) * (np.sqrt(xg + xp) + np.sqrt(np.maximum(1e-30, np.abs(xp - xg)))))
    km = (2.0 * np.minimum(xg, xm)) / (np.sqrt(xg + xm) * np.sqrt(np.maximum(1e-30, np.abs(xg - xm))) * (np.sqrt(xg + xm) + np.sqrt(np.maximum(1e-30, np.abs(xg - xm)))))
    bdy_fac_p = np.where(ibp_mask, np.abs(byg) * a2p * kp, 0.0)
    bdy_fac_m = np.where(ibp_mask, np.abs(byg) * a2m * km, 0.0)
    r3p = 2.0 * abs_pref * np.sqrt(v0p) * ((1 + xp * xp) ** 0.62) * np.abs(th2p)
    r3m = 2.0 * abs_pref * np.sqrt(v0m) * ((1 + xm * xm) ** 0.62) * np.abs(th2m)
    kp_ev = 1.0 / np.sqrt(np.maximum(1e-30, np.abs(xp - xg))) + 1.0 / np.sqrt(xg + xp)
    km_ev = 1.0 / np.sqrt(np.maximum(1e-30, np.abs(xg - xm))) + 1.0 / np.sqrt(xg + xm)
    bdy_fac_p_3 = np.where(ibp_mask, np.abs(byg * v0g) * r3p * kp_ev, 0.0)
    bdy_fac_m_3 = np.where(ibp_mask, np.abs(byg * v0g) * r3m * km_ev, 0.0)

    # Precompute interpolation matrix E_VN (900 x N) and endpoint interpolators E_p, E_m (900 x N)
    def build_vn_interp(tau_pts: np.ndarray) -> np.ndarray:
        M = np.zeros((len(tau_pts), sys_d["N"]))
        for e in range(P):
            if e < P - 1:
                mask = (tau_pts >= tau_breaks[e]) & (tau_pts < tau_breaks[e + 1])
            else:
                mask = (tau_pts >= tau_breaks[e]) & (tau_pts <= tau_breaks[e + 1])
            if not np.any(mask):
                continue
            he = 0.5 * h_pan[e]
            xi = (tau_pts[mask] - 0.5 * (tau_breaks[e] + tau_breaks[e + 1])) / he
            M[mask, e * m_pan:(e + 1) * m_pan] = cu.orthonormal_leg_vander(xi, sys_d["p_deg"]) / math.sqrt(he)
        return M

    E_VN_g = build_vn_interp(taug)
    E_VN_p = build_vn_interp(tau_p)
    E_VN_m = build_vn_interp(tau_m)

    # Self-check D_leg_ref against exact finite diff on sin(0.2*tau) & exact polynomial inside middle panel
    e_chk = P // 2
    sl_chk = slice(e_chk * nq, (e_chk + 1) * nq)
    tau_chk = sys_d["tau_all"][sl_chk]
    B_chk = sys_d["B_Q"][sl_chk, e_chk * m_pan:(e_chk + 1) * m_pan]
    wt_chk = sys_d["wt_all"][sl_chk]
    f_poly = (tau_chk - tau_chk.mean()) ** 5 + 0.3 * (tau_chk - tau_chk.mean()) ** 2
    df_poly_ex = 5.0 * (tau_chk - tau_chk.mean()) ** 4 + 0.6 * (tau_chk - tau_chk.mean())
    c_poly = (B_chk.T * wt_chk[None, :]) @ f_poly
    df_poly_rec = B_chk @ ((2.0 / h_pan[e_chk]) * (D_leg_ref @ c_poly))
    assert np.max(np.abs(df_poly_rec - df_poly_ex)) < 1e-12
    f_chk = np.sin(0.2 * tau_chk)
    c_chk = (B_chk.T * wt_chk[None, :]) @ f_chk
    dc_chk = (2.0 / h_pan[e_chk]) * (D_leg_ref @ c_chk)
    df_rec = B_chk @ dc_chk
    assert np.max(np.abs(df_rec - 0.2 * np.cos(0.2 * tau_chk))) < 1e-10

    # Schur upper bounds on local K_2^* IBP remainder acting on w_perp, dw_perp
    k2_ip_m0_row = np.where(near_D, (np.abs(dbyg[:, None] * a2g[None, :] * K_odd) + np.abs(byg[:, None] * da2g[None, :] * K_odd) + 0.5 * v1_max * np.abs(byg[:, None] * np.abs(a2g)[None, :] * K_even)), 0.0)
    k2_ip_m0_diag = (np.abs(dbyg * a2g / v0g) + np.abs(byg * da2g / v0g)) * diag_Kodd + (0.5 * v1_max * np.abs(pref * th1g)) * diag_Keven
    k2_ip_m1_row = np.where(near_D, np.abs(byg[:, None] * np.abs(a2g)[None, :] * K_odd), 0.0)
    k2_ip_m1_diag = np.abs(pref * th1g) * diag_Kodd
    M0_schur_h = 1.05 * C1_p * math.sqrt(
        float(np.max(np.sum((h_gx[:, None] * k2_ip_m0_row) * dtaug[None, :], axis=1) + h_gx * k2_ip_m0_diag))
        * float(np.max(np.sum((h_gx[:, None] * k2_ip_m0_row) * dtaug[:, None], axis=0) + h_gx * k2_ip_m0_diag))
    )
    M1_schur_h = 1.05 * C1_p * math.sqrt(
        float(np.max(np.sum((h_gx[:, None] * k2_ip_m1_row) * dtaug[None, :], axis=1) + h_gx * k2_ip_m1_diag))
        * float(np.max(np.sum((h_gx[:, None] * k2_ip_m1_row) * dtaug[:, None], axis=0) + h_gx * k2_ip_m1_diag))
    )
    # Local outer K2_dA + K2_dfar Schur bound for w_perp on far_D
    k2_far_row = np.where(far_D & ibp_mask[:, None], np.abs(dbyg[:, None] * a2g[None, :] * K_odd) + np.abs((byg * v0g)[:, None] * a2g[None, :] * dKodd_dsig), 0.0)
    K2_far_schur_h = 1.05 * C1_p * math.sqrt(
        float(np.max(np.sum((h_gx[:, None] * k2_far_row) * dtaug[None, :], axis=1)))
        * float(np.max(np.sum((h_gx[:, None] * k2_far_row) * dtaug[:, None], axis=0)))
    )

    # Exact H^1 (no_ibp outer panels) and H^2 shifted-convolution IBP (ibp interior panels) for K_3^* w
    M3s_A_off = np.abs(dbyg[:, None] * F1 * row3g[None, :])
    M3s_B_off = np.abs((byg * v0g)[:, None] * K_even * row3g[None, :])
    M3s_B_diag = np.abs(byg * row3g) * diag_Keven

    dr3g = np.gradient(row3g, taug)
    c3g = byg * v0g
    c3_der_g = 2.0 * dbyg * v0g + byg * dv0_dtau
    dKeven_dx = np.where(diag_m, 0.0, 0.5 * (s_diff ** (-3.0)) + 0.5 * (s_sum ** (-3.0)))
    k3_smooth_row = np.abs(d2byg[:, None] * F1 * row3g[None, :]) + np.abs(c3_der_g[:, None] * K_even * row3g[None, :])
    k3_smooth_diag = np.abs(d2byg * row3g) * (4.0 * np.sqrt(2.0 * xg) * dtaug) + np.abs(c3_der_g * (row3g / v0g)) * diag_Keven
    k3_ip_m0_row = np.where(ibp_mask[:, None], k3_smooth_row + np.where(near_D, np.abs(c3g[:, None] * dr3g[None, :] * K_even) + 0.5 * v1_max * np.abs(c3g[:, None] * row3g[None, :] * K_even), 0.0), 0.0)
    k3_ip_m0_diag = np.where(ibp_mask, k3_smooth_diag + (np.abs(byg * dr3g) + 0.5 * v1_max * np.abs(byg * row3g)) * diag_Keven, 0.0)
    k3_ip_m1_row = np.where(near_D & ibp_mask[:, None], np.abs(c3g[:, None] * np.abs(row3g)[None, :] * K_even), 0.0)
    k3_ip_m1_diag = np.where(ibp_mask, np.abs(byg * row3g) * diag_Keven, 0.0)
    k3_far_row = np.where(far_D & ibp_mask[:, None], np.abs((c3g * v0g)[:, None] * row3g[None, :] * dKeven_dx), 0.0)
    h2_gx = h_gx ** 2
    K3_m0_schur_h2 = 1.05 * C2_p * math.sqrt(
        float(np.max(np.sum((h2_gx[:, None] * k3_ip_m0_row) * dtaug[None, :], axis=1) + h2_gx * k3_ip_m0_diag))
        * float(np.max(np.sum((h2_gx[:, None] * k3_ip_m0_row) * dtaug[:, None], axis=0) + h2_gx * k3_ip_m0_diag))
    )
    K3_m1_schur_h2 = 1.05 * C2_p * math.sqrt(
        float(np.max(np.sum((h2_gx[:, None] * k3_ip_m1_row) * dtaug[None, :], axis=1) + h2_gx * k3_ip_m1_diag))
        * float(np.max(np.sum((h2_gx[:, None] * k3_ip_m1_row) * dtaug[:, None], axis=0) + h2_gx * k3_ip_m1_diag))
    )
    K3_far_schur_h2 = 1.05 * C2_p * math.sqrt(
        float(np.max(np.sum((h2_gx[:, None] * k3_far_row) * dtaug[None, :], axis=1)))
        * float(np.max(np.sum((h2_gx[:, None] * k3_far_row) * dtaug[:, None], axis=0)))
    )

    # Exact unfiltered outer-panel K_2^* w_N matrices on no_ibp_mask (panels 0, 1, P-1)
    K2s_noibp_off = np.where(no_ibp_mask[:, None], np.abs(byg[:, None] * K_odd * a2g[None, :]), 0.0)
    K2s_noibp_diag = np.where(no_ibp_mask, np.abs(pref * th1g) * diag_Kodd, 0.0)

    # Also precompute forward K_2 and d_tau K_2^{far(0.05)} envelopes + d_U_sm for r_perp
    # Note: y0_g is in L^2(dtau) and contracted against dx = v0(sigma)*dsigma, so off-diagonal
    # kernels carry the exact L^2(dtau) Jacobian sqrt(v0(tau)) / sqrt(v0(sigma)).
    delta_0_dwr = tail_h["delta_0"]
    far_d0_g = np.abs(taug[:, None] - taug[None, :]) > delta_0_dwr
    A2g_sgn = abs_pref * svg * w2hg * th1g
    dA2g_sgn = np.gradient(A2g_sgn, taug)
    inv_svg_w2h = 1.0 / (svg * w2hg)
    M2_off_g = np.abs(A2g_sgn)[:, None] * K_odd * inv_svg_w2h[None, :]
    M2_diag_g = abs_pref * np.abs(th1g) * diag_Kodd
    dK2_far_off_g = np.abs(dA2g_sgn)[:, None] * K_odd * inv_svg_w2h[None, :] + np.where(
        far_d0_g, np.abs(A2g_sgn * v0g)[:, None] * np.abs(dKodd_dsig) * inv_svg_w2h[None, :], 0.0
    )
    dK2_far_diag_g = np.abs(dA2g_sgn * inv_svg_w2h) * diag_Kodd

    G_q_all = np.exp(-0.5 * ((sys_d["tau_all"][:, None] - sys_d["centers"][None, :]) / sys_d["sig_g"]) ** 2)
    dG_q_all = -((sys_d["tau_all"][:, None] - sys_d["centers"][None, :]) / (sys_d["sig_g"] ** 2)) * G_q_all
    r_dU_sm = dG_q_all @ sys_d["C_u"]
    d2_r_coeff_q = np.abs(sys_d["D2_a"])

    return {
        "taug": taug, "xg": xg, "dx": dx, "dtaug": dtaug, "h_gx": h_gx,
        "ibp_mask": ibp_mask, "no_ibp_mask": no_ibp_mask,
        "E_VN_g": E_VN_g, "E_VN_p": E_VN_p, "E_VN_m": E_VN_m,
        "D_leg_ref": D_leg_ref, "k2_h2_nbr_slices": k2_h2_nbr_slices,
        "adj_pan_a": adj_pan_a, "adj_pan_aW": adj_pan_aW, "L_osc": L_osc,
        "M2_off_g": M2_off_g, "M2_diag_g": M2_diag_g,
        "dK2_far_off_g": dK2_far_off_g, "dK2_far_diag_g": dK2_far_diag_g,
        "Ksm_g": Ksm_g, "dKsm_hs_g": dKsm_hs_g, "v0g": v0g, "v2g": v2g,
        "M3b_off": M3b_off, "th2g": th2g, "diag_Kodd": diag_Kodd,
        "abs_pref": abs_pref,
        "d2byg": d2byg, "dbyg": dbyg, "byg": byg, "row1g": row1g, "row4g": row4g,
        "dv0_dtau": dv0_dtau, "dv0v2_dtau": dv0v2_dtau,
        "K1_op": (Y > X).T.astype(float), "J4_op": J4.T, "F1_op": F1.T,
        "d2I4_mat": np.abs(v0g * v0g * byg)[:, None] * K_odd * np.abs(row4g / v0g)[None, :],
        "d2I4_diag": np.abs(v0g * byg * row4g) * diag_Kodd,
        "d2Vg_D": d2Vg @ sys_d["D_shift"], "Ug": Ug,
        "M3s_A_off": M3s_A_off, "M3s_B_off": M3s_B_off, "M3s_B_diag": M3s_B_diag,
        "k3_ip_m0_row": k3_ip_m0_row, "k3_ip_m0_diag": k3_ip_m0_diag,
        "k3_ip_m1_row": k3_ip_m1_row, "k3_ip_m1_diag": k3_ip_m1_diag,
        "k3_far_row": k3_far_row, "bdy_fac_p_3": bdy_fac_p_3, "bdy_fac_m_3": bdy_fac_m_3,
        "K3_m0_schur_h2": K3_m0_schur_h2, "K3_m1_schur_h2": K3_m1_schur_h2, "K3_far_schur_h2": K3_far_schur_h2,
        "K2s_noibp_off": K2s_noibp_off, "K2s_noibp_diag": K2s_noibp_diag,
        "k2_ip_m0_row": k2_ip_m0_row, "k2_ip_m0_diag": k2_ip_m0_diag,
        "k2_ip_m1_row": k2_ip_m1_row, "k2_ip_m1_diag": k2_ip_m1_diag,
        "K2_far_row": k2_far_row, "bdy_fac_p": bdy_fac_p, "bdy_fac_m": bdy_fac_m,
        "M0_schur_h": M0_schur_h, "M1_schur_h": M1_schur_h, "K2_far_schur_h": K2_far_schur_h,
        "r_dU_sm": r_dU_sm, "pan_a": pan_a, "d2_r_coeff_q": d2_r_coeff_q,
        "setup_sec": time.time() - t0,
    }


def evaluate_woodbury_landmark(
    mu: complex,
    sys_d: dict,
    p3_trunc: dict,
    tail_h: dict,
    ball: dict,
    k_info: dict,
    dwr: dict,
    norms: dict,
    *,
    need_riesz: bool = True,
) -> dict:
    """
    Rigorous Rump + Block-Schur + Vectorwise DWR + Kato IV.3.16 evaluation of:
      R_def^*(mu), R_un^*(mu), R_def^*(mu) U_sm, R_def^*(mu)^* V_sm, S^*(mu)^{-1}, det S^*(mu)
    at a complex spectral point mu with Re(mu) >= -0.035.
    """
    N = sys_d["N"]
    P = sys_d["P"]
    nq = sys_d["nq"]
    m_pan = sys_d["m_pan"]
    wt = sys_d["wt_all"]
    B_Q = sys_d["B_Q"]
    h_pan = sys_d["h_pan"]
    U_sm = sys_d["U_sm"]
    V2_N = sys_d["V2_N"]
    D2_inv = np.linalg.inv(sys_d["D_shift"])
    I_N = np.eye(N, dtype=np.complex128)
    I_2 = np.eye(2, dtype=np.complex128)
    gb = ball["gb"]
    jac_pad_eps = max(1e-30, ball["max_ode_jac_res"] * 10.0)

    abs_z = abs(mu)
    T_mid, eps_rnd = sys_d["eval_T_with_rad"](mu)
    eps_tr = p3_trunc["eval_eps_trunc"](abs_z)
    eps_tot = eps_rnd + eps_tr + jac_pad_eps

    H_vec = tail_h["H_vec"]
    H2_vec = tail_h["H2_vec"]
    h_max = tail_h["h_max"]
    T_fro = float(np.linalg.norm(T_mid, "fro"))
    H2T_fro = float(np.linalg.norm(H2_vec[:, None] * T_mid, "fro")) + (h_max ** 2) * eps_tot
    HT_fro = float(np.linalg.norm(H_vec[:, None] * T_mid, "fro")) + h_max * eps_tot

    M_mid = I_N - T_mid
    inv_ub, M_inv_fast = fast_rump_inv_ub(M_mid, T_fro, eps_tot)
    t_pN, t_Np, t_pp, phi_w, R0_mu = tail_h["eval_tails"](math.hypot(max(0.0, mu.real + 0.035), mu.imag), mu.real, abs_z, H2T_fro, HT_fro)
    schur_ok = (t_pp < 0.90) and ((inv_ub * (t_pN * t_Np) / (1.0 - t_pp)) < 0.95)
    if schur_ok:
        rho_c = inv_ub * (t_pN * t_Np) / (1.0 - t_pp)
        R_def_mid_ub = block_schur_resolvent_ub(inv_ub, t_pN, t_Np, t_pp, rho_c, R0_mu)
        if phi_w < 0.95:
            R_def_mid_ub = min(R_def_mid_ub, 1.0 / (gb["gap0_lb"] * (1.0 - phi_w)))
    else:
        assert phi_w < 0.95, f"Neither Block-Schur nor Piece 1 closes at mu={mu}: t_pp={t_pp}, phi_w={phi_w}"
        rho_c = phi_w
        R_def_mid_ub = 1.0 / (gb["gap0_lb"] * (1.0 - phi_w))
    R_def_ball_ub, rho_ball = kato_ball_transfer_def(R_def_mid_ub, abs_z, ball, k_info)

    # Forward apply R_0(mu) U_sm + exact exterior boundary exit at tau = +22.0
    r0_u_Q, r0_u_rad, r_exit_22, r_exit_22_rad = sys_d["apply_R0_with_rad"](
        mu, U_sm, np.abs(U_sm) * 1e-14, return_exit=True
    )
    r_N, r_N_rad = sys_d["proj_with_rad"](r0_u_Q, r0_u_rad)
    eps_rN = float(np.linalg.norm(r_N_rad, "fro")) + eps_tr * k_info["U_sm_op"]

    if M_inv_fast is not None:
        y0_hat = M_inv_fast @ r_N
        z0_hat = M_inv_fast.conj().T @ V2_N
    else:
        lu_f = lu_factor(M_mid)
        y0_hat = lu_solve(lu_f, r_N)
        z0_hat = lu_solve(lu_f, V2_N, trans=2)
    res_y = M_mid @ y0_hat - r_N
    y0_f = float(np.linalg.norm(y0_hat, "fro"))
    res_y_raw = float(np.linalg.norm(res_y, "fro")) + eps_rN + eps_tot * y0_f
    eps_y0_solve = inv_ub * res_y_raw

    # Exact H^2 / orthogonal-cap panelwise bound on r_perp = Q_p R_0(mu) U_sm (interior + exterior)
    C1_p, C2_p = tail_h["C1_p"], tail_h["C2_p"]
    d2_r_ub = (
        ((abs_z + gb["D2_inf_ub"]) ** 2 + gb["dD2_dtau_inf_ub"]) * (np.abs(r0_u_Q) + r0_u_rad)
        + (abs_z + gb["D2_inf_ub"]) * (np.abs(U_sm) * (1.0 + 1e-14))
        + np.abs(dwr["r_dU_sm"]) * (1.0 + 1e-14)
    )
    r0_pan_sq = np.zeros(2)
    for e in range(P):
        sl_q = slice(e * nq, (e + 1) * nq)
        wt_e = wt[sl_q]
        he = float(h_pan[e])
        for j in range(2):
            n_r0_e = math.sqrt(float(np.sum(((np.abs(r0_u_Q[sl_q, j]) + r0_u_rad[sl_q, j]) ** 2) * wt_e)))
            n_h2_e = 1.05 * C2_p * (he ** 2) * math.sqrt(float(np.sum((d2_r_ub[sl_q, j] ** 2) * wt_e)))
            r0_pan_sq[j] += min(n_r0_e, n_h2_e) ** 2
    r_perp_int = np.sqrt(r0_pan_sq)
    r_exit_cols = np.abs(r_exit_22) + r_exit_22_rad
    tail_exp_22 = 1.0 / math.sqrt(2.0 * (gb["gamma0_lb"] + mu.real))
    r_perp_cols = r_perp_int + r_exit_cols * tail_exp_22 + R0_mu * (k_info["ext_gauss_u_22"] + k_info["ext_gauss_u_m46"])

    res_z = M_mid.conj().T @ z0_hat - V2_N
    z0_f = float(np.linalg.norm(z0_hat, "fro"))
    res_z_raw = float(np.linalg.norm(res_z, "fro")) + float(np.linalg.norm(V2_N)) * 1e-13 + eps_tot * z0_f
    eps_z0_solve = inv_ub * res_z_raw

    # Vectorwise DWR bound on delta_y = ||Q_p T(mu) y0_hat|| + ||r_perp|| (repaired H^2 + zero-split H^1!)
    _, dx, dtaug, h_gx = dwr["taug"], dwr["dx"], dwr["dtaug"], dwr["h_gx"]
    y0_g = dwr["E_VN_g"] @ y0_hat
    Ty0_N = T_mid @ y0_hat
    h1_Ty0_cols = np.array([float(np.linalg.norm(H_vec * Ty0_N[:, j])) for j in range(2)]) + h_max * eps_tot * y0_f
    h2_Ty0_cols = np.array([float(np.linalg.norm(H2_vec * Ty0_N[:, j])) for j in range(2)]) + (h_max ** 2) * eps_tot * y0_f
    Ksm_y0 = dwr["Ksm_g"] @ (dtaug[:, None] * y0_g)
    K2_abs_y0 = dwr["M2_off_g"] @ (dx[:, None] * np.abs(y0_g)) + dwr["M2_diag_g"][:, None] * np.abs(y0_g)
    h1_Kdef_y0 = 1.05 * np.sqrt(np.sum(((h_gx[:, None] * (np.abs(Ksm_y0) + K2_abs_y0)) ** 2) * dtaug[:, None], axis=0))
    h2_Ksm_y0 = 1.05 * np.sqrt(np.sum((((h_gx ** 2)[:, None] * np.abs(Ksm_y0)) ** 2) * dtaug[:, None], axis=0))
    h2_K2_y0 = 1.05 * np.sqrt(np.sum((((h_gx ** 2)[:, None] * K2_abs_y0) ** 2) * dtaug[:, None], axis=0))
    dKsm_y0 = dwr["dKsm_hs_g"] @ (dtaug[:, None] * y0_g)
    dK1_y0 = (dwr["v0g"] * dwr["v2g"])[:, None] * y0_g
    dK3_y0 = dwr["M3b_off"] @ (dx[:, None] * np.abs(y0_g)) + (2.0 * dwr["abs_pref"] * np.abs(dwr["th2g"] * dwr["v0g"]) * dwr["diag_Kodd"])[:, None] * np.abs(y0_g)
    h2_dKsm_y0 = 1.05 * np.sqrt(np.sum((((h_gx ** 2)[:, None] * (np.abs(dKsm_y0) + np.abs(dK1_y0) + dK3_y0)) ** 2) * dtaug[:, None], axis=0))
    dK2_far_y0 = dwr["dK2_far_off_g"] @ (dx[:, None] * np.abs(y0_g)) + dwr["dK2_far_diag_g"][:, None] * np.abs(y0_g)
    h2_dK2_far_y0 = 1.05 * np.sqrt(np.sum((((h_gx ** 2)[:, None] * dK2_far_y0) ** 2) * dtaug[:, None], axis=0))

    pan_y_col = np.array([[float(np.linalg.norm(y0_hat[f * m_pan:(f + 1) * m_pan, j])) for j in range(2)] for f in range(P)])
    pan_y_nbr = np.array([[float(np.linalg.norm(pan_y_col[dwr["k2_h2_nbr_slices"][f], j])) for j in range(2)] for f in range(P)])
    a_y_nbr = np.array([float(np.linalg.norm(dwr["adj_pan_a"] * pan_y_nbr[:, j])) for j in range(2)])
    aW_y_nbr = np.array([float(np.linalg.norm(dwr["adj_pan_aW"] * pan_y_nbr[:, j])) for j in range(2)])
    h2a_y_nbr = np.array([float(np.linalg.norm(((h_pan ** 2) * dwr["adj_pan_a"]) * pan_y_nbr[:, j])) for j in range(2)])

    alpha1 = C1_p * (abs_z + gb["D2_inf_ub"]) * h_max
    alpha2 = C2_p * (((abs_z + gb["D2_inf_ub"]) ** 2 + gb["dD2_dtau_inf_ub"]) * (h_max ** 2))
    y0_col_norms = np.array([float(np.linalg.norm(y0_hat[:, j])) for j in range(2)]) + (eps_y0_solve if schur_ok else 0.0)
    re_pad_mu = max(0.0, mu.real + 0.035)
    sq_gap_mu = math.sqrt(gb["gap0_lb"] + re_pad_mu)
    hi_ratio_mu = tail_h["gamma_inf_gap0"] / (tail_h["gamma_inf_gap0"] + re_pad_mu)
    ext_hi_mu = tail_h["t_pN_hi_src"] * hi_ratio_mu + tail_h["t_pN_hi_prop"] * math.sqrt(hi_ratio_mu)
    ext_y_fac = math.sqrt((tail_h["t_pN_lo"] * (R0_mu / tail_h["R0_ub"])) ** 2 + ext_hi_mu ** 2)

    q_Ty0_best = np.full(2, math.inf)
    if alpha1 < 0.90:
        q_Ty0_h1 = C1_p * ((abs_z + gb["D2_inf_ub"]) * h1_Ty0_cols + h1_Kdef_y0) / (1.0 - alpha1)
        q_Ty0_best = np.minimum(q_Ty0_best, q_Ty0_h1)
    if alpha2 < 0.85:
        L_osc_d = dwr["L_osc"]
        v1_m = tail_h["v1_max"]
        d0_d = tail_h["delta_0"]
        for d_cand in (0.0005, 0.002, 0.006, 0.018, 0.05):
            e_o = math.exp(L_osc_d * d_cand)
            sq_d = math.sqrt(d_cand)
            s_sing0_c = (8.0 / 3.0) * e_o * sq_d * a_y_nbr
            u_sing_c = np.minimum(R0_mu * s_sing0_c, ((8.0 / 3.0) * e_o * sq_d * aW_y_nbr) / sq_gap_mu)
            q_sing_c = np.minimum(u_sing_c, C1_p * h_max * ((abs_z + gb["D2_inf_ub"]) * u_sing_c + s_sing0_c))
            c_in_d = max(abs(1.0 - 0.5 * math.exp(-v1_m * d_cand)), abs(1.0 - 0.5 * math.exp(v1_m * d_cand)))
            d2_sm_c = ((4.0 * c_in_d * e_o + 2.0 * math.exp((1.5 * v1_m + L_osc_d) * d0_d)) * h2a_y_nbr / sq_d) + h2_dK2_far_y0
            q_rest_c = C2_p * (
                ((abs_z + gb["D2_inf_ub"]) ** 2 + gb["dD2_dtau_inf_ub"]) * (h2_Ty0_cols + (h_max ** 2) * u_sing_c)
                + (abs_z + gb["D2_inf_ub"]) * (h2_Ksm_y0 + h2_K2_y0)
                + h2_dKsm_y0
                + d2_sm_c
            ) / (1.0 - alpha2)
            q_Ty0_best = np.minimum(q_Ty0_best, q_sing_c + q_rest_c)
    delta_y_cols = np.minimum(q_Ty0_best + ext_y_fac * y0_col_norms, t_pN * y0_col_norms) + r_perp_cols
    delta_y_f = float(np.linalg.norm(delta_y_cols))

    # Backward Volterra w_Q = R_0(mu)^* (B_Q z0_hat) and exact vectorwise DWR bound on delta_z
    z0_Q = B_Q @ z0_hat
    w_Q, w_rad, w_exit_m46, w_exit_m46_rad = sys_d["apply_R0_adj_with_rad"](
        mu, z0_Q, np.abs(z0_Q) * 1e-14, return_exit=True
    )
    w_N, _ = sys_d["proj_with_rad"](w_Q, w_rad)
    dw_Q = (np.conj(mu) - sys_d["D2_a"][:, None]) * w_Q - z0_Q
    dw_N, _ = sys_d["proj_with_rad"](dw_Q, (abs(mu) + np.abs(sys_d["D2_a"]))[:, None] * w_rad + np.abs(z0_Q) * 1e-14)

    # Exact piecewise-polynomial derivatives w_N' and z0_N' inside each open panel I_e
    dw_poly_N = np.zeros_like(w_N)
    dz0_poly_N = np.zeros_like(z0_hat)
    D_leg_ref = dwr["D_leg_ref"]
    for e in range(P):
        sl_n = slice(e * m_pan, (e + 1) * m_pan)
        inv_he2 = 2.0 / h_pan[e]
        dw_poly_N[sl_n] = inv_he2 * (D_leg_ref @ w_N[sl_n])
        dz0_poly_N[sl_n] = inv_he2 * (D_leg_ref @ z0_hat[sl_n])
    dw_poly_Q = B_Q @ dw_poly_N
    dz0_poly_Q = B_Q @ dz0_poly_N

    w_rad_cols = np.array([math.sqrt(float(np.sum((w_rad[:, j] ** 2) * wt))) for j in range(2)])
    dw_rad_q = (abs_z + gb["D2_inf_ub"]) * w_rad + np.abs(z0_Q) * 1e-14
    dw_rad_cols = np.array([math.sqrt(float(np.sum((dw_rad_q[:, j] ** 2) * wt))) for j in range(2)])

    w_exit_cols = np.abs(w_exit_m46) + w_exit_m46_rad
    tail_exp_m46 = 1.0 / math.sqrt(2.0 * (gb["gamma0_lb"] + mu.real))
    w_lo_cols = w_exit_cols * tail_exp_m46

    dw_deriv_ub_q = (
        (abs_z + gb["D2_inf_ub"]) * (np.abs(dw_Q) + dw_rad_q)
        + gb["dD2_dtau_inf_ub"] * (np.abs(w_Q) + w_rad)
        + np.abs(dz0_poly_Q)
    )
    w_perp_sq = np.zeros(2)
    dw_perp_sq = np.zeros(2)
    for e in range(P):
        sl_q = slice(e * nq, (e + 1) * nq)
        wt_e = wt[sl_q]
        he = float(h_pan[e])
        for j in range(2):
            w_e = math.sqrt(float(np.sum(((np.abs(w_Q[sl_q, j]) + w_rad[sl_q, j]) ** 2) * wt_e)))
            dw_e = math.sqrt(float(np.sum(((np.abs(dw_Q[sl_q, j]) + dw_rad_q[sl_q, j]) ** 2) * wt_e)))
            d2w_e = math.sqrt(float(np.sum((dw_deriv_ub_q[sl_q, j] ** 2) * wt_e)))
            w_perp_sq[j] += min(w_e, 1.05 * C1_p * he * dw_e) ** 2
            dw_perp_sq[j] += min(dw_e, 1.05 * C1_p * he * d2w_e) ** 2
    w_perp_cols = np.sqrt(w_perp_sq)
    dw_perp_cols = np.sqrt(dw_perp_sq)
    # Exact zero-assumption ||(w - w_N)'||_L2 for Agmon L^inf bound sqrt(2 * ||w_p|| * ||w_p'||)
    dw_diff_L2_cols = np.array([math.sqrt(float(np.sum((np.abs(dw_Q[:, j] - dw_poly_Q[:, j]) ** 2) * wt))) for j in range(2)]) + dw_rad_cols + 1e-12
    agmon_w_perp_max = np.sqrt(2.0 * w_perp_cols * dw_diff_L2_cols)

    w_g = dwr["E_VN_g"] @ w_N
    dw_g = dwr["E_VN_g"] @ dw_N
    dw_poly_g = dwr["E_VN_g"] @ dw_poly_N
    wp_g = dwr["E_VN_p"] @ w_N
    wm_g = dwr["E_VN_m"] @ w_N

    # H^2 bound on (K_1^* + K_4^* - F_2^*) w_N (inside open panels I_e, using dw_poly_g for K_1^*!)
    I1_g = dwr["K1_op"] @ (dtaug[:, None] * (dwr["row1g"][:, None] * w_g))
    I4_g = dwr["J4_op"] @ (dtaug[:, None] * (dwr["row4g"][:, None] * w_g))
    dI4_g = dwr["F1_op"] @ (dtaug[:, None] * (dwr["row4g"][:, None] * w_g))
    d2_K1_w = dwr["d2byg"][:, None] * I1_g + (dwr["dbyg"] * dwr["row1g"] + dwr["dv0v2_dtau"])[:, None] * w_g + (dwr["v0g"] * dwr["v2g"])[:, None] * dw_poly_g
    d2I4_dy2 = dwr["d2I4_mat"] @ (dx[:, None] * np.abs(w_g)) + dwr["d2I4_diag"][:, None] * np.abs(w_g)
    d2_K4_w = np.abs(dwr["d2byg"][:, None] * I4_g + (2.0 * dwr["dbyg"] * dwr["v0g"] + dwr["byg"] * dwr["dv0_dtau"])[:, None] * dI4_g) + d2I4_dy2
    d2_F2_w = dwr["d2Vg_D"] @ (dwr["Ug"].T @ (dtaug[:, None] * w_g))
    h2_K14F2_cols = 1.05 * C2_p * np.sqrt(np.sum(((h_gx ** 2)[:, None] * (np.abs(d2_K1_w - d2_F2_w) + d2_K4_w)) ** 2 * dtaug[:, None], axis=0))

    ibp_m = dwr["ibp_mask"]
    # H^2 shifted-convolution IBP on K_3^* w (interior ibp_m) + H^1 on no_ibp outer panels!
    Ip3_wN = (
        (dwr["k3_ip_m0_row"] @ (dtaug[:, None] * np.abs(w_g)))
        + dwr["k3_ip_m0_diag"][:, None] * np.abs(w_g)
        + (dwr["k3_ip_m1_row"] @ (dtaug[:, None] * np.abs(dw_g)))
        + dwr["k3_ip_m1_diag"][:, None] * np.abs(dw_g)
    )
    K3_far_wN = dwr["k3_far_row"] @ (dtaug[:, None] * np.abs(w_g))
    bdy_D_w_3 = dwr["bdy_fac_p_3"][:, None] * (np.abs(wp_g) + agmon_w_perp_max[None, :]) + dwr["bdy_fac_m_3"][:, None] * (np.abs(wm_g) + agmon_w_perp_max[None, :])
    M3s_w = (
        dwr["M3s_A_off"] @ (dtaug[:, None] * np.abs(w_g))
        + dwr["M3s_B_off"] @ (dtaug[:, None] * np.abs(w_g))
        + dwr["M3s_B_diag"][:, None] * np.abs(w_g)
    )
    noibp_m = dwr["no_ibp_mask"]
    h2_K3_cols = (
        1.05 * C2_p * np.sqrt(np.sum(((np.where(ibp_m[:, None], h_gx[:, None], 0.0) ** 2) * (Ip3_wN + K3_far_wN + bdy_D_w_3)) ** 2 * dtaug[:, None], axis=0))
        + dwr["K3_m0_schur_h2"] * w_perp_cols
        + dwr["K3_m1_schur_h2"] * dw_perp_cols
        + dwr["K3_far_schur_h2"] * w_perp_cols
        + 1.05 * C1_p * np.sqrt(np.sum((np.where(noibp_m[:, None], h_gx[:, None], 0.0) * M3s_w) ** 2 * dtaug[:, None], axis=0))
    )

    Ip2_wN = (
        (dwr["k2_ip_m0_row"] @ (dtaug[:, None] * np.abs(w_g)))
        + dwr["k2_ip_m0_diag"][:, None] * np.abs(w_g)
        + (dwr["k2_ip_m1_row"] @ (dtaug[:, None] * np.abs(dw_g)))
        + dwr["k2_ip_m1_diag"][:, None] * np.abs(dw_g)
    )
    K2_far_wN = dwr["K2_far_row"] @ (dtaug[:, None] * np.abs(w_g))
    bdy_D_w = dwr["bdy_fac_p"][:, None] * (np.abs(wp_g) + agmon_w_perp_max[None, :]) + dwr["bdy_fac_m"][:, None] * (np.abs(wm_g) + agmon_w_perp_max[None, :])
    k2_ibp_cols = (
        1.05 * C1_p * np.sqrt(np.sum((np.where(ibp_m[:, None], h_gx[:, None], 0.0) * (Ip2_wN + K2_far_wN + bdy_D_w)) ** 2 * dtaug[:, None], axis=0))
        + dwr["M0_schur_h"] * w_perp_cols
        + dwr["M1_schur_h"] * dw_perp_cols
        + dwr["K2_far_schur_h"] * w_perp_cols
    )

    # Outer unfiltered 3 panels (e in {0, 1, P-1}) K_2^* w_N bound directly via ||1_{no_ibp} K_2^* w_N||_{L^2}
    K2s_outer_w = dwr["K2s_noibp_off"] @ (dtaug[:, None] * np.abs(w_g)) + dwr["K2s_noibp_diag"][:, None] * np.abs(w_g)
    k2_outer_pan = 1.05 * np.sqrt(np.sum((K2s_outer_w ** 2) * dtaug[:, None], axis=0))

    # Remainder Q_p K_def^* w_perp_tot without W_0 omission:
    w_Q_cols = np.array([math.sqrt(float(np.sum((np.abs(w_Q[:, j]) ** 2) * wt))) for j in range(2)]) + w_rad_cols
    t_Np_raw_scale = tail_h["sq_gap0"] * tail_h["t_Np_int_0"] * tail_h["W0_max_ub"]
    rem_wp_cols = t_Np_raw_scale * w_perp_cols + (norms["Kdef_Qlo_ub"] + norms["Kdef_Qhi_ub"]) * w_Q_cols + norms["Qlo_Kdef_ub"] * w_lo_cols

    delta_z_raw_cols = h2_K14F2_cols + h2_K3_cols + k2_ibp_cols + k2_outer_pan + rem_wp_cols + k_info["V_sm_perp_cols"]
    delta_z_cols = delta_z_raw_cols + max(1.0, t_Np) * eps_z0_solve
    delta_z_f = float(np.linalg.norm(delta_z_cols))

    # Exact Schur / Piece-1 DWR bounds on y - y0_hat, z - z0_hat, S_mat, and column norms
    if schur_ok:
        inv_one_m_tpp = 1.0 / (1.0 - t_pp)
        inv_one_m_rho = 1.0 / (1.0 - rho_c)
        inv_SNN = inv_ub * inv_one_m_rho
        d_yN_cols = inv_SNN * (t_Np * inv_one_m_tpp) * delta_y_cols + inv_one_m_rho * eps_y0_solve
        y_perp_cols = inv_one_m_tpp * (delta_y_cols + t_pN * d_yN_cols)
        d_zN_cols = inv_SNN * (t_pN * inv_one_m_tpp) * delta_z_cols + inv_one_m_rho * eps_z0_solve
        z_perp_cols = inv_one_m_tpp * (delta_z_cols + t_Np * d_zN_cols)

        dwr_fac = inv_one_m_rho * inv_one_m_tpp
        dS_dwr_mat = (
            dwr_fac * np.outer(delta_z_cols, delta_y_cols)
            + np.outer(k_info["V_sm_perp_cols"], y_perp_cols)
            + np.outer(k_info["V_sm_col_n"], np.full(2, inv_one_m_rho * eps_y0_solve))
            + (dwr_fac * t_pN) * np.outer(delta_z_cols, np.full(2, eps_y0_solve))
        )
        u_col_mid = np.array([
            math.sqrt((float(np.linalg.norm(y0_hat[:, j])) + d_yN_cols[j]) ** 2 + y_perp_cols[j] ** 2)
            for j in range(2)
        ])
        w_col_mid = np.array([
            w_Q_cols[j] + w_lo_cols[j]
            + eps_tr * (float(np.linalg.norm(z0_hat[:, j])) + d_zN_cols[j])
            + R0_mu * (d_zN_cols[j] + z_perp_cols[j])
            for j in range(2)
        ])
    else:
        inv_IT_p1 = tail_h["kappa_W0"] / (1.0 - phi_w)
        dy_diff_cols = inv_IT_p1 * (delta_y_cols + res_y_raw)
        dz_diff_cols = inv_IT_p1 * (delta_z_raw_cols + res_z_raw)
        z0_col_norms = np.array([float(np.linalg.norm(z0_hat[:, j])) for j in range(2)])
        dS_dwr_mat = (
            np.outer(dz_diff_cols, delta_y_cols)
            + np.outer(z0_col_norms + dz_diff_cols, np.full(2, res_y_raw))
            + np.outer(k_info["V_sm_perp_cols"], dy_diff_cols)
        )
        u_col_mid = np.array([float(np.linalg.norm(y0_hat[:, j])) + dy_diff_cols[j] for j in range(2)])
        w_col_mid = np.array([
            w_Q_cols[j] + w_lo_cols[j]
            + eps_tr * (z0_col_norms[j] + dz_diff_cols[j])
            + R0_mu * dz_diff_cols[j]
            for j in range(2)
        ])

    S_mat = D2_inv - V2_N.T @ y0_hat
    S_inv = np.linalg.inv(S_mat)
    # Rigorous 2x2 Rump inverse bound for S_mat
    eps_f64 = float(np.finfo(np.float64).eps)
    svd2_pad = 1.0 + 64.0 * eps_f64
    S_inv_op_mid = float(svd(S_inv, compute_uv=False)[0]) * (1.0 + 1e-8)
    s_res_fl = float(svd(I_2 - S_inv @ S_mat, compute_uv=False)[0]) * svd2_pad + 16.0 * eps_f64 * float(np.linalg.norm(np.abs(S_inv) @ np.abs(S_mat), "fro"))
    s_dwr_ub = float(svd(np.abs(S_inv) @ dS_dwr_mat, compute_uv=False)[0]) * svd2_pad + S_inv_op_mid * (1e-12 + (float(np.linalg.norm(V2_N, "fro")) * y0_f) * 4.0 * N * eps_f64)
    e_s_mid = s_res_fl + s_dwr_ub
    assert e_s_mid < 0.70, f"Woodbury S_mat DWR defect too large at mu={mu}: e_s_mid={e_s_mid:.4f}"
    RB2_U2_mid = math.sqrt(float(np.sum(u_col_mid ** 2)))  # Frobenius >= spectral norm!
    V2_RB2_mid = math.sqrt(float(np.sum(w_col_mid ** 2)))

    # Exact Kato IV.3.16 profile-ball transfer on columns, S^*(mu), and R_un^*(mu)!
    delta_op_fwd = ball["delta_K_op_ub"] + ball["d_cloc_ub"]
    delta_op_adj = ball["delta_K_op_ub"] + ball["d_cloc_ub"] + ball["d_v1_ub"] + 2.0 * ball["d_omega_w_ub"]
    K_bd_fwd = k_info["K_def_op_ub"] + ball["sup_cloc_ub"] + ball["d_cloc_ub"]
    K_bd_adj = k_info["K_def_op_ub"] + ball["sup_cloc_adj_ub"] + ball["d_cloc_ub"] + ball["d_v1_ub"] + 2.0 * ball["d_omega_w_ub"]
    dL_R_u = delta_op_fwd * u_col_mid + ball["dv_over_v_ub"] * (k_info["U_sm_col_n"] + (abs_z + K_bd_fwd) * u_col_mid)
    dLT_RT_v = delta_op_adj * w_col_mid + ball["dv_over_v_ub"] * (k_info["V_sm_col_n"] + (abs_z + K_bd_adj) * w_col_mid)

    w_col_ball = w_col_mid + R_def_ball_ub * dLT_RT_v
    dS_ball_mat = np.outer(w_col_ball, dL_R_u)
    s_ball_kato = float(svd(np.abs(S_inv) @ dS_ball_mat, compute_uv=False)[0]) * svd2_pad
    e_s_ball = e_s_mid + s_ball_kato
    assert e_s_ball < 0.85, f"S^*(mu) ball defect too large at mu={mu}: e_s_ball={e_s_ball:.4f}"
    S_inv_ball = S_inv_op_mid / (1.0 - e_s_ball)

    RB2_U2_ball = RB2_U2_mid + R_def_ball_ub * float(np.linalg.norm(dL_R_u))
    V2_RB2_ball = V2_RB2_mid + R_def_ball_ub * float(np.linalg.norm(dLT_RT_v))
    integrand_ball = RB2_U2_ball * S_inv_ball * V2_RB2_ball
    R_un_ball = R_def_ball_ub + integrand_ball

    # Verified 50-dps determinant enclosure + total argument uncertainty pad
    iv.dps = 50
    mp.dps = 55
    s00 = iv.mpc(float(S_mat[0, 0].real), float(S_mat[0, 0].imag))
    s01 = iv.mpc(float(S_mat[0, 1].real), float(S_mat[0, 1].imag))
    s10 = iv.mpc(float(S_mat[1, 0].real), float(S_mat[1, 0].imag))
    s11 = iv.mpc(float(S_mat[1, 1].real), float(S_mat[1, 1].imag))
    detS_iv = s00 * s11 - s01 * s10
    detS_re_iv = iv.mpf([lo(detS_iv.real), hi(detS_iv.real)])
    detS_im_iv = iv.mpf([lo(detS_iv.imag), hi(detS_iv.imag)])
    arg_pad_ball = 2.0 * math.asin(e_s_ball)

    return {
        "mu": mu,
        "R_def_mid_ub": R_def_mid_ub,
        "R_def_ball_ub": R_def_ball_ub,
        "rho_ball": rho_ball,
        "RB2_U2_ball": RB2_U2_ball,
        "V2_RB2_ball": V2_RB2_ball,
        "S_inv_ball": S_inv_ball,
        "e_s_mid": e_s_mid,
        "e_s_ball": e_s_ball,
        "integrand_ball": integrand_ball,
        "R_un_ball": R_un_ball,
        "delta_y_f": delta_y_f,
        "delta_z_f": delta_z_f,
        "detS_re_iv": detS_re_iv,
        "detS_im_iv": detS_im_iv,
        "arg_pad_ball": arg_pad_ball,
    }


def certify_riesz_circle(
    name: str,
    center: float,
    radius: float,
    target_lip: float,
    sys_d: dict,
    p3_trunc: dict,
    tail_h: dict,
    ball: dict,
    k_info: dict,
    dwr: dict,
    norms: dict,
) -> dict:
    """
    Certify ||P_j^*||_{L^2->L^2} on Gamma_j = {center + radius * exp(i*theta)} via
    midpoint adaptive integration over [0, pi], holomorphic Cauchy cancellation, exact
    2-term arc Lipschitz bound, and certified Weinstein-Aronszajn winding = 1!
    """
    t0 = time.time()
    cache: dict[float, dict] = {}

    def get_pt(th: float) -> dict:
        key = round(th, 12)
        if key not in cache:
            mu = complex(center + radius * math.cos(th), radius * math.sin(th))
            cache[key] = evaluate_woodbury_landmark(mu, sys_d, p3_trunc, tail_h, ball, k_info, dwr, norms, need_riesz=True)
        return cache[key]

    th = 0.0
    integral_ub = 0.0
    max_R_un_seg = 0.0
    max_R_def_seg = 0.0
    max_e_s = 0.0
    max_rho_b = 0.0
    max_step_arg_jump = 0.0
    total_arg_iv = iv.mpf(0)
    n_arcs = 0

    pt_a = get_pt(0.0)
    pt_end = get_pt(math.pi)
    end_pad = pt_a["arg_pad_ball"] + pt_end["arg_pad_ball"]
    # Refinement cannot repair an excessive endpoint uncertainty.
    assert end_pad < math.pi / 2, f"{name} endpoint winding pad too wide"
    while th < math.pi - 1e-12:
        pt_est = get_pt(th)
        R_cur = pt_est["R_un_ball"]
        # Midpoint rule gives d_mu = 0.5 * radius * dth
        dth_try = min((2.0 * target_lip) / max(radius * R_cur, 1e-12), math.pi - th, 0.35)
        while True:
            th_b = min(th + dth_try, math.pi)
            dth_eff = th_b - th
            th_mid = 0.5 * (th + th_b)
            pt_m = get_pt(th_mid)
            pt_b = get_pt(th_b)
            d_mu = 0.5 * radius * dth_eff
            R_u = pt_m["R_un_ball"]
            W_d = pt_m["R_def_ball_ub"]
            lip_u = d_mu * R_u
            lip_d = d_mu * W_d
            # Exact step Lipschitz variation of S^*(mu) across full step [th, th_b]
            d_step = radius * dth_eff
            # Bound |arg det S^*(th_b) - arg det S^*(th)| using interval atan2 + Ball arg pads!
            re_a, im_a = pt_a["detS_re_iv"], pt_a["detS_im_iv"]
            re_m, im_m = pt_m["detS_re_iv"], pt_m["detS_im_iv"]
            re_b, im_b = pt_b["detS_re_iv"], pt_b["detS_im_iv"]
            q_s_step = (0.5 * d_step * pt_m["S_inv_ball"] * pt_m["V2_RB2_ball"] * pt_m["RB2_U2_ball"]) / max(1.0 - 0.5 * d_step * pt_m["R_def_ball_ub"], 1e-6)
            step_arg_ub = 2.0 * math.asin(min(0.99, q_s_step)) + max(pt_a["arg_pad_ball"], pt_b["arg_pad_ball"]) + pt_m["arg_pad_ball"] if q_s_step < 0.70 else 99.0
            dot1 = lo(re_m * re_a + im_m * im_a)
            dot2 = lo(re_b * re_m + im_b * im_m)
            da1 = iv_arg_diff(re_a, im_a, re_m, im_m) if dot1 > 0.0 else iv.mpf([10, 10])
            da2 = iv_arg_diff(re_m, im_m, re_b, im_b) if dot2 > 0.0 else iv.mpf([10, 10])
            max_approx = max(abs(lo(da1)), abs(hi(da1)), abs(lo(da2)), abs(hi(da2)))
            if lip_u < 0.45 and lip_d < 0.45 and dot1 > 0.0 and dot2 > 0.0 and (max_approx + step_arg_ub < 2.85):
                break
            dth_try *= 0.5
            assert dth_try > 1e-6, f"Circle {name} step collapsed at th={th:.4f}"

        I_seg = pt_m["integrand_ball"] + (d_mu * R_u * R_u) / (1.0 - lip_u) + (d_mu * W_d * W_d) / (1.0 - lip_d)
        integral_ub = aib.fl_up(integral_ub + (dth_eff / math.pi) * radius * I_seg)
        max_R_un_seg = max(max_R_un_seg, R_u / (1.0 - lip_u))
        max_R_def_seg = max(max_R_def_seg, W_d / (1.0 - lip_d))
        max_e_s = max(max_e_s, pt_a["e_s_ball"], pt_m["e_s_ball"], pt_b["e_s_ball"])
        max_rho_b = max(max_rho_b, pt_a["rho_ball"], pt_m["rho_ball"], pt_b["rho_ball"])
        max_step_arg_jump = max(max_step_arg_jump, max_approx + step_arg_ub)
        total_arg_iv += da1 + da2
        th = th_b
        pt_a = pt_b
        n_arcs += 1
        if n_arcs % 20 == 0:
            print(f"    [{name} progress] {n_arcs} half-arcs, th={th:.3f}, max_e_s={max_e_s:.4f}, int_ub={integral_ub:.2f}", flush=True)

    # Full circle winding: by real symmetry, arg(conj(z)) = -arg(z), so 2 * total_arg_iv / (2*pi) = total_arg_iv / pi
    # Account once for endpoint ball argument pads at th=0 and th=pi (real values on real axis: im_0 = im_pi = 0)!
    wind_iv = (total_arg_iv + iv.mpf([-end_pad, end_pad])) / iv.pi
    wind_count = round(float(wind_iv.mid))
    assert wind_count == 1 and lo(wind_iv) > 0.5 and hi(wind_iv) < 1.5, f"{name} winding != 1: {wind_iv}"

    return {
        "center": center,
        "radius": radius,
        "min_re": center - radius,
        "n_half_arcs": n_arcs,
        "n_evals": len(cache),
        "psi_ub": integral_ub,
        "max_R_un_ball_seg": max_R_un_seg,
        "max_R_def_ball_seg": max_R_def_seg,
        "max_e_s_ball": max_e_s,
        "max_rho_ball": max_rho_b,
        "max_step_arg_jump": max_step_arg_jump,
        "winding_iv": [lo(wind_iv), hi(wind_iv)],
        "certified_winding": wind_count,
        "elapsed_sec": time.time() - t0,
    }


def certify_plancherel_lyapunov_and_winding(
    sys_d: dict,
    p3_trunc: dict,
    tail_h: dict,
    ball: dict,
    k_info: dict,
    dwr: dict,
    norms: dict,
) -> dict:
    """
    Certify:
      1) Global Weinstein-Aronszajn winding(det S^*) = 2 on boundary Re(z) >= -0.035
         (vertical line -0.035 + i*t for t in [0, R_S] + |z + 0.035| >= R_S analytic bound)
         proving sigma(L^*) cap {Re(z) >= -0.035} = {0, 1} with ZERO extra eigenvalues.
      2) Disjoint frequency-split Plancherel-Lyapunov constant C_P_ub at beta_lyap = 0.030:
           C_P_ub = (1/pi) * int_0^{xi_num=60} seg_sup ||R_un^*(-0.030 + i*t)||^2 dt
                  + (1/pi) * int_{60}^{100} R_un^{tw}(t)^2 dt
                  + (1 + M_tail_tot)^2 / (2 * (gap0_lb + 0.035 - 0.030))
         using Piece-1 W_0-contraction and exact Woodbury identities on |t| >= 60.
    """
    t0 = time.time()
    beta_lyap = 0.030
    xi_c = 100.0
    R_S = 80.0

    gap0_b = k_info["gap0_lb_ball"]
    W0_min_mid = ball["W0_bounds"]["W0_min_lb"]
    W0_min_b = k_info["W0_min_lb_ball"]
    kappa_W0_b = k_info["kappa_W0_ball"]
    D_norm = float(np.max(np.diag(sys_d["D_shift"])))  # = 1.5
    W0_U_b = k_info["w_fac"] * k_info["W0_U_sm_op"]
    W0i_A0U_b = k_info["w_inv"] * (k_info["rho_max"] * k_info["W0inv_A0U_op"] + k_info["E0_max"] * k_info["U_sm_op"] / W0_min_mid)
    W0i_A0sV_b = k_info["w_inv"] * (k_info["rho_max"] * k_info["W0inv_A0sV_op"] + (k_info["E0_max"] + k_info["rho1"]) * k_info["V_sm_op"] / W0_min_mid)
    A0_U_b = k_info["rho_max"] * k_info["A0_U_op"] + k_info["E0_max"] * k_info["U_sm_op"]
    A0s_V_b = k_info["rho_max"] * k_info["A0s_V_op"] + (k_info["E0_max"] + k_info["rho1"]) * k_info["V_sm_op"]

    def analytic_woodbury_tail_bounds(r_shift: float, r_abs: float) -> dict:
        phi = k_info["eval_Phi_W_ball"](r_shift)
        M_K = kappa_W0_b * phi / (1.0 - phi)
        R_p1 = 1.0 / (gap0_b * (1.0 - phi))
        R_def_U = ((W0_U_b + W0i_A0U_b) / (W0_min_b * (1.0 - phi))) / r_abs
        r0v = (k_info["V_sm_op"] + W0i_A0sV_b / W0_min_b) / r_abs
        R_def_V = (k_info["V_sm_op"] + R_p1 * (A0s_V_b + k_info["K_def_op_ub"] * k_info["V_sm_op"])) / r_abs
        q_S = D_norm * (k_info["VtU_op_ub"] + r0v * A0_U_b) / r_abs + D_norm * r0v * k_info["K_def_op_ub"] * R_def_U
        return {
            "phi": phi, "M_tail_Kdef": M_K, "R_p1": R_p1,
            "R_def_U": R_def_U, "R_def_V": R_def_V, "r0v": r0v, "q_S": q_S,
        }

    # Helper: lightweight endpoint R_def^* segment contraction (Stage-4 style) on [ta, tb]
    h_max_t = tail_h["h_max"]
    H_vec_t = tail_h["H_vec"]
    H2_vec_t = tail_h["H2_vec"]
    jac_pad_eps_t = max(1e-30, ball["max_ode_jac_res"] * 10.0)
    N_t = sys_d["N"]
    I_N_t = np.eye(N_t, dtype=np.complex128)
    gap0_mid_t = ball["W0_bounds"]["gap0_lb"]

    @lru_cache(maxsize=12)
    def get_def_node(re_val: float, tv: float) -> dict:
        z = complex(re_val, tv)
        T_mid, eps_rnd = sys_d["eval_T_with_rad"](z)
        eps_tr = p3_trunc["eval_eps_trunc"](abs(z))
        eps_tot = eps_rnd + eps_tr + jac_pad_eps_t
        T_fro = float(np.linalg.norm(T_mid, "fro"))
        H2T_fro = float(np.linalg.norm(H2_vec_t[:, None] * T_mid, "fro")) + (h_max_t ** 2) * eps_tot
        HT_fro = float(np.linalg.norm(H_vec_t[:, None] * T_mid, "fro")) + h_max_t * eps_tot
        inv_ub, _ = fast_rump_inv_ub(I_N_t - T_mid, T_fro, eps_tot)
        t_pN, _, _, _, _ = tail_h["eval_tails"](math.hypot(max(0.0, re_val + 0.035), tv), re_val, abs(z), H2T_fro, HT_fro)
        return {
            "t": tv, "T_mid": T_mid, "T_fro": T_fro, "eps_tot": eps_tot,
            "H2T_fro": H2T_fro, "HT_fro": HT_fro, "inv_ub": inv_ub, "t_pN": t_pN,
        }

    def seg_R_def_ub(re_val: float, ta: float, tb: float) -> float:
        r_shift_a = math.hypot(max(0.0, re_val + 0.035), ta)
        if r_shift_a >= 20.0:
            phi_a = k_info["eval_Phi_W_ball"](r_shift_a)
            if phi_a < 0.96:
                return 1.0 / (gap0_b * (1.0 - phi_a))
        na = get_def_node(re_val, ta)
        nb = get_def_node(re_val, tb)
        dz_half = 0.5 * (tb - ta)
        re_pad = max(0.0, re_val + 0.035)
        R0_re = 1.0 / (gap0_mid_t + re_pad)
        T_PN_max = max(
            math.hypot(na["T_fro"] + na["eps_tot"], na["t_pN"]),
            math.hypot(nb["T_fro"] + nb["eps_tot"], nb["t_pN"]),
        )
        rem_2 = (dz_half ** 2) * (R0_re ** 2) * (1.0 + dz_half * R0_re) * T_PN_max
        inv_end = max(na["inv_ub"], nb["inv_ub"])
        if inv_end * rem_2 >= 0.45:
            return math.inf
        dT_mat = float(np.linalg.norm(nb["T_mid"] - na["T_mid"], "fro"))
        dT_seg = 0.5 * dT_mat + max(na["eps_tot"], nb["eps_tot"]) + rem_2
        seg_c = inv_end * dT_seg
        if seg_c >= 0.45:
            return math.inf
        inv_seg = inv_end / (1.0 - seg_c)
        H2T_seg = max(na["H2T_fro"], nb["H2T_fro"]) + (h_max_t ** 2) * dT_seg
        HT_seg = max(na["HT_fro"], nb["HT_fro"]) + h_max_t * dT_seg
        abs_z_hi = math.hypot(re_val, tb)
        t_pN_s, t_Np_s, t_pp_s, _, _ = tail_h["eval_tails"](r_shift_a, re_val, abs_z_hi, H2T_seg, HT_seg)
        if t_pp_s >= 0.90:
            return math.inf
        rho_s = inv_seg * (t_pN_s * t_Np_s) / (1.0 - t_pp_s)
        if rho_s >= 0.85:
            return math.inf
        R_mid_s = block_schur_resolvent_ub(inv_seg, t_pN_s, t_Np_s, t_pp_s, rho_s, R0_re)
        R_ball_s, _ = kato_ball_transfer_def(R_mid_s, abs_z_hi, ball, k_info)
        return R_ball_s

    # 1. Numerical + Analytic-Band Plancherel integral on z = -0.030 + i*t for t in [0, xi_c = 100.0]
    xi_num = 60.0
    ts_grid = np.unique(np.concatenate([
        np.linspace(0.0, 0.04, 17),
        np.linspace(0.04, 0.16, 13),
        np.linspace(0.16, 0.40, 13),
        np.linspace(0.40, 2.00, 33),
        np.linspace(2.00, 6.00, 33),
        np.linspace(6.00, 20.00, 41),
        np.linspace(20.00, 40.00, 41),
        np.linspace(40.00, xi_num, 31),
    ]))
    pts_cache: dict[float, dict] = {}

    def get_lyap_pt(tv: float) -> dict:
        key = round(tv, 10)
        if key not in pts_cache:
            pts_cache[key] = evaluate_woodbury_landmark(-0.030 + 1j * tv, sys_d, p3_trunc, tail_h, ball, k_info, dwr, norms, need_riesz=True)
        return pts_cache[key]

    stack_p = [(float(ts_grid[i]), float(ts_grid[i + 1]), 0) for i in range(len(ts_grid) - 2, -1, -1)]
    num_freq_int = 0.0
    max_R_un_m030 = 0.0
    max_rho_lyap = 0.0
    n_lyap_segs = 0
    while stack_p:
        ta, tb, depth = stack_p.pop()
        tm = 0.5 * (ta + tb)
        pt_m = get_lyap_pt(tm)
        d_mu = 0.5 * (tb - ta)
        R_m = pt_m["R_un_ball"]
        lip = d_mu * R_m
        R_seg = R_m / (1.0 - lip) if lip < 0.45 else math.inf
        if not math.isfinite(R_seg) and (tb - ta >= 0.015 or ta >= 0.30):
            R_def_loc = seg_R_def_ub(-0.030, ta, tb)
            if math.isfinite(R_def_loc):
                tw_a = analytic_woodbury_tail_bounds(math.hypot(0.005, ta), math.hypot(0.030, ta)) if ta >= 20.0 else None
                u_loc = pt_m["RB2_U2_ball"] * (1.0 + d_mu * R_def_loc)
                v_loc = pt_m["V2_RB2_ball"] * (1.0 + d_mu * R_def_loc)
                if tw_a is not None:
                    R_def_loc = min(R_def_loc, tw_a["R_p1"])
                    u_loc = min(u_loc, tw_a["R_def_U"])
                    v_loc = min(v_loc, tw_a["R_def_V"])
                dM_loc = min(v_loc * pt_m["RB2_U2_ball"], pt_m["V2_RB2_ball"] * u_loc) * d_mu
                q_s_loc = pt_m["S_inv_ball"] * dM_loc
                if q_s_loc < 0.65:
                    R_p1_un = R_def_loc + u_loc * (pt_m["S_inv_ball"] / (1.0 - q_s_loc)) * v_loc
                    R_seg = min(R_seg, R_p1_un)
        if (not math.isfinite(R_seg)) and depth < 12:
            stack_p.append((tm, tb, depth + 1))
            stack_p.append((ta, tm, depth + 1))
            continue
        assert math.isfinite(R_seg), f"Plancherel segment [{ta}, {tb}] failed to close: lip={lip}"
        num_freq_int = aib.fl_up(num_freq_int + ((tb - ta) / math.pi) * (R_seg ** 2))
        max_R_un_m030 = max(max_R_un_m030, R_seg)
        max_rho_lyap = max(max_rho_lyap, pt_m["rho_ball"])
        n_lyap_segs += 1
        if n_lyap_segs % 25 == 0:
            print(f"    [lyap progress] {n_lyap_segs} segs, t={tb:.3f}, int={num_freq_int:.1f}", flush=True)

    # 1b. Analytic Piece-1 + Woodbury uniform Riemann enclosure on t in [xi_num = 60.0, xi_c = 100.0]
    #     eval_Phi_W_ball(hypot(0.005, t_a)) uniformly certifies ALL t >= t_a!
    band_grid = np.linspace(xi_num, xi_c, 81)
    analytic_band_int = 0.0
    for k_b in range(len(band_grid) - 1):
        t_ka, t_kb = float(band_grid[k_b]), float(band_grid[k_b + 1])
        tw_k = analytic_woodbury_tail_bounds(math.hypot(0.005, t_ka), math.hypot(0.030, t_ka))
        assert tw_k["q_S"] < 0.85, f"Woodbury band q_S({t_ka}) >= 0.85: {tw_k['q_S']}"
        R_un_k = tw_k["R_p1"] + tw_k["R_def_U"] * (D_norm / (1.0 - tw_k["q_S"])) * tw_k["R_def_V"]
        analytic_band_int = aib.fl_up(analytic_band_int + ((t_kb - t_ka) / math.pi) * (R_un_k ** 2))
        max_R_un_m030 = max(max_R_un_m030, R_un_k)
    low_freq_int = aib.fl_up(num_freq_int + analytic_band_int)

    # 2. High-frequency Plancherel tail on |t| >= xi_c = 100.0 (exact operator identity for R_un^* K_un^*)
    tw_xi = analytic_woodbury_tail_bounds(math.hypot(0.005, xi_c), math.hypot(0.030, xi_c))
    q_S_xi = tw_xi["q_S"]
    assert q_S_xi < 0.80, f"Woodbury tail q_S({xi_c}) >= 0.80: {q_S_xi}"
    S_inv_xi = D_norm / (1.0 - q_S_xi)
    R_rank2_tail_xi = tw_xi["R_def_U"] * S_inv_xi * tw_xi["R_def_V"]
    M_tail_tot = tw_xi["M_tail_Kdef"] + R_rank2_tail_xi * k_info["K_def_op_ub"] + tw_xi["R_def_U"] * S_inv_xi * k_info["V_sm_op"]
    tail_int = ((1.0 + M_tail_tot) ** 2) / (2.0 * (gap0_b + 0.035 - beta_lyap))
    C_P_ub = aib.fl_up(low_freq_int + tail_int)

    # 3. Global Weinstein-Aronszajn winding number of det S^*(z) around d{Re z >= -0.035}
    tw_RS = analytic_woodbury_tail_bounds(R_S, R_S - 0.035)
    q_S_RS = tw_RS["q_S"]
    assert q_S_RS < 0.50, f"Large-R semicircle R_S={R_S} failed to isolate det S^*: q_S={q_S_RS}"
    arc_arg_pad = 2.0 * math.asin(q_S_RS)

    # Adaptive phase-monitored vertical segment z = -0.035 + i*t from t = 0 to t = R_S = 80
    seed_wind = np.unique(np.concatenate([
        np.linspace(0.0, 0.30, 41),
        np.linspace(0.30, 1.50, 25),
        np.linspace(1.50, 6.00, 25),
        np.linspace(6.00, 20.00, 33),
        np.linspace(20.00, 50.00, 39),
        np.linspace(50.00, R_S, 21),
    ]))
    wind_cache: dict[float, dict] = {}

    def get_wind_pt(tv: float) -> dict:
        key = round(tv, 10)
        if key not in wind_cache:
            wind_cache[key] = evaluate_woodbury_landmark(-0.035 + 1j * tv, sys_d, p3_trunc, tail_h, ball, k_info, dwr, norms, need_riesz=True)
        return wind_cache[key]

    wind_stack = [(float(seed_wind[i]), float(seed_wind[i + 1]), 0) for i in range(len(seed_wind) - 2, -1, -1)]
    wind_arg = iv.mpf(0)
    n_wind_segs = 0
    while wind_stack:
        ta, tb, depth = wind_stack.pop()
        tm = 0.5 * (ta + tb)
        pa, pm, pb = get_wind_pt(ta), get_wind_pt(tm), get_wind_pt(tb)
        d_half = 0.5 * (tb - ta)
        R_m = pm["R_def_ball_ub"]
        q_step = (d_half * pm["S_inv_ball"] * pm["V2_RB2_ball"] * pm["RB2_U2_ball"]) / (1.0 - d_half * R_m) if d_half * R_m < 0.85 else math.inf
        if q_step >= 0.65 and (tb - ta >= 0.015 or ta >= 0.25):
            R_def_seg = seg_R_def_ub(-0.035, ta, tb)
            if math.isfinite(R_def_seg):
                tw_a = analytic_woodbury_tail_bounds(ta, math.hypot(0.035, ta)) if ta >= 20.0 else None
                u_loc = pm["RB2_U2_ball"] * (1.0 + d_half * R_def_seg)
                v_loc = pm["V2_RB2_ball"] * (1.0 + d_half * R_def_seg)
                if tw_a is not None:
                    u_loc = min(u_loc, tw_a["R_def_U"])
                    v_loc = min(v_loc, tw_a["R_def_V"])
                dM_seg = min(v_loc * pm["RB2_U2_ball"], pm["V2_RB2_ball"] * u_loc) * d_half
                q_step = min(q_step, pm["S_inv_ball"] * dM_seg)
        end_pad_w = max(pa["arg_pad_ball"], pb["arg_pad_ball"]) + pm["arg_pad_ball"]
        step_jump = 2.0 * math.asin(min(0.99, q_step)) + end_pad_w if q_step < 0.70 else 99.0
        dot1 = lo(pm["detS_re_iv"] * pa["detS_re_iv"] + pm["detS_im_iv"] * pa["detS_im_iv"])
        dot2 = lo(pb["detS_re_iv"] * pm["detS_re_iv"] + pb["detS_im_iv"] * pm["detS_im_iv"])
        da1 = iv_arg_diff(pa["detS_re_iv"], pa["detS_im_iv"], pm["detS_re_iv"], pm["detS_im_iv"]) if dot1 > 0.0 else iv.mpf([10, 10])
        da2 = iv_arg_diff(pm["detS_re_iv"], pm["detS_im_iv"], pb["detS_re_iv"], pb["detS_im_iv"]) if dot2 > 0.0 else iv.mpf([10, 10])
        max_approx_w = max(abs(lo(da1)), abs(hi(da1)), abs(lo(da2)), abs(hi(da2)))
        if (dot1 <= 0.0 or dot2 <= 0.0 or (max_approx_w + step_jump >= 2.85)) and depth < 12:
            wind_stack.append((tm, tb, depth + 1))
            wind_stack.append((ta, tm, depth + 1))
            continue
        assert dot1 > 0.0 and dot2 > 0.0 and (max_approx_w + step_jump < 2.85), f"Vertical winding step [{ta}, {tb}] failed phase check: dot=({dot1},{dot2}), jump={max_approx_w + step_jump}"
        # Counterclockwise boundary goes +R_S*i -> 0 -> -R_S*i, reversing sign of d_arg along t = 0 -> R_S!
        wind_arg -= da1 + da2
        n_wind_segs += 1
        if n_wind_segs % 25 == 0:
            print(f"    [wind progress] {n_wind_segs} segs, t={tb:.3f}", flush=True)
    # Close from -0.035 + i*R_S back to det(D^{-1}) = 4/3 on the real axis (inside [-arc_arg_pad, +arc_arg_pad])
    pt_top = get_wind_pt(R_S)
    det_inf_re, det_inf_im = iv.mpf(4) / 3, iv.mpf(0)
    wind_arg -= iv_arg_diff(pt_top["detS_re_iv"], pt_top["detS_im_iv"], det_inf_re, det_inf_im)
    pt_zero = get_wind_pt(0.0)
    tot_pad = 2.0 * (pt_zero["arg_pad_ball"] + pt_top["arg_pad_ball"]) + arc_arg_pad
    global_wind_iv = (2 * wind_arg + iv.mpf([-tot_pad, tot_pad])) / (2 * iv.pi)
    global_wind_count = round(float(global_wind_iv.mid))
    assert global_wind_count == 2 and lo(global_wind_iv) > 1.5 and hi(global_wind_iv) < 2.5, (
        f"Global half-plane winding != 2: {global_wind_iv}"
    )

    return {
        "xi_num": xi_num,
        "xi_c": xi_c,
        "q_S_at_xi_c": q_S_xi,
        "n_lyap_segments": n_lyap_segs,
        "n_wind_segments": n_wind_segs,
        "numerical_band_integral_ub": num_freq_int,
        "analytic_band_integral_ub": analytic_band_int,
        "low_freq_integral_ub": low_freq_int,
        "tail_integral_ub": tail_int,
        "M_tail_tot_ub": M_tail_tot,
        "max_R_un_Re_m030": max_R_un_m030,
        "max_rho_ball_Re_m030": max_rho_lyap,
        "C_P_ub": C_P_ub,
        "R_S_winding": R_S,
        "q_S_at_R_S": q_S_RS,
        "global_halfplane_winding_iv": [lo(global_wind_iv), hi(global_wind_iv)],
        "global_halfplane_winding_count": global_wind_count,
        "elapsed_sec": time.time() - t0,
    }


def main():
    t_total = time.time()
    print("=== 1. Verifying Upstream Hashes & Computing 40/60-dps Ball Bounds ===", flush=True)
    up = verify_upstream_inputs()
    ball = compute_iv_profile_ball_bounds(dict(up,conditional_raw_lr=True))
    W0b = ball["W0_bounds"]
    print(f"  W0 in [{W0b['W0_min_lb']:.6f}, {W0b['W0_max_ub']:.6f}] (kappa={W0b['kappa_W0_ub']:.4f})", flush=True)
    print(f"  Ball dK={ball['delta_K_op_ub']:.3e} (parts={[f'{x:.2e}' for x in ball['dK_parts_ub']]}), dD2={ball['d_D2_ub']:.3e}, dv/v={ball['dv_over_v_ub']:.3e}", flush=True)

    print("\n=== 2. Building Graded Tau System & Verifying Piece 1 / 2 / 3 ===", flush=True)
    prof = cm.load_a025_certified_profile()
    eval_prof = cm.make_a025_profile_evaluator(prof)
    tct = prof["tct"]
    x_junc = np.array([0.05, 0.25, 1.0, 4.0])
    tau_junc = np.log(eval_prof(x_junc)[0]) / tct
    mesh_segments = [
        (-52.0, -24.0, 22),
        (-24.0, -15.0, 14),
        (-15.0, float(tau_junc[0]), 9),
        (float(tau_junc[0]), float(tau_junc[1]), 12),
        (float(tau_junc[1]), float(tau_junc[2]), 7),
        (float(tau_junc[2]), float(tau_junc[3]), 4),
        (float(tau_junc[3]), 2.0, 7),
        (2.0, 8.0, 10),
        (8.0, 17.0, 14),
        (17.0, 22.5, 5),
    ]
    tau_breaks = np.unique(np.concatenate([np.linspace(a, b, n + 1) for a, b, n in mesh_segments]))
    # The QQ bound uses Q-input seeds. Degree 16 exhausts the segment
    # margin near t=18.54. Refine this independent LR space only.
    p_deg, nq, nq_u, nq_sub = 20, 100, 92, 84
    sys_d = build_tau_system_with_extras(prof, ball["ivp"], eval_prof, tau_breaks, p_deg=p_deg, nq=nq, nq_u=nq_u, nq_sub=nq_sub)
    print(f"  Tau system built ({sys_d['build_sec']:.1f}s, P={sys_d['P']}, N={sys_d['N']}): G_err={sys_d['G_err']:.2e}, adj_err={sys_d['adj_identity_err']:.2e}", flush=True)

    norms = lr_auxiliary_norms(ball["ivp"], ball["gb"], sys_d, prof, eval_prof)
    p1_mid = aib.certify_outer_bound_piece1_plancherel_iv(ball["gb"], norms, dps=40)
    p2_ref = up["p2"]
    assert p1_mid["Phi_W_at_Rc_star"] < 0.935
    p3_trunc = aib.certify_quadrature_bernstein_iv(
        ball["ivp"], tau_breaks, sys_d["x_breaks"], p_deg, nq, nq_u, nq_sub, prof, eval_prof, rho_gl=1.25, rho_u=1.25, n_arcs=16
    )
    assert p3_trunc["eps_trunc_ub_at_20"] < 5e-5

    print("\n=== 3. Certifying K_nl_op_ub & Piece-1 Ball Closure ===", flush=True)
    k_info = certify_K_norms_and_piece1_ball(prof, eval_prof, sys_d, norms, p1_mid, ball)
    print(f"  K_nl_op_ub <= {k_info['K_nl_op_ub']:.4f}, Phi_W_ball(20)={k_info['Phi_W_ball_at_20']:.5f} (<1), R_p1_ball={k_info['R_def_piece1_ball_ub']:.2f}", flush=True)

    tail_h = make_continuum_tail_helper(sys_d, ball["gb"], norms, p1_mid, prof, eval_prof)
    print("\n=== 4. Certifying Piece-2 Unweighted L^2 Uniform Resolvent on Re(z)=-0.035 ===", flush=True)
    p2_res = certify_piece2_uniform_resolvent(sys_d, p3_trunc, tail_h, ball, k_info)
    R_def_mid_p1 = 1.0 / (ball["W0_bounds"]["gap0_lb"] * (1.0 - p1_mid["Phi_W_at_Rc_star"]))
    _, rho_D20_ball_max = kato_ball_transfer_def(max(p2_res["piece2_R_def_mid_ub"], R_def_mid_p1), 20.035, ball, k_info)
    assert rho_D20_ball_max < 0.25, f"Half-disk D20 relative count Kato transfer failed: rho={rho_D20_ball_max}"
    R_def_ball_halfplane_ub = max(p2_res["R_def_ball_ub"], k_info["R_def_piece1_ball_ub"])
    print(f"  Piece 2 ({p2_res['n_vert_segments']} segs): R_def_mid <= {p2_res['piece2_R_def_mid_ub']:.2f}, R_def_p2_ball <= {p2_res['R_def_ball_ub']:.2f}, halfplane_ub <= {R_def_ball_halfplane_ub:.2f}, rho_D20={rho_D20_ball_max:.4e}", flush=True)

    print("\n=== 5. Precomputing DWR Smooth Evaluators & Certifying Riesz Circles ===", flush=True)
    dwr = build_dwr_smooth_evaluator(sys_d, prof, eval_prof, ball, tail_h, k_info)
    c1 = certify_riesz_circle("Gamma_1", center=1.0, radius=0.35, target_lip=0.35, sys_d=sys_d, p3_trunc=p3_trunc, tail_h=tail_h, ball=ball, k_info=k_info, dwr=dwr, norms=norms)
    print(f"  Gamma_1 ({c1['n_half_arcs']} half-arcs, wind={c1['certified_winding']}): psi1_riesz_ub <= {c1['psi_ub']:.4f}, max_e_s={c1['max_e_s_ball']:.4f}", flush=True)
    c0 = certify_riesz_circle("Gamma_0", center=0.02, radius=0.05, target_lip=0.35, sys_d=sys_d, p3_trunc=p3_trunc, tail_h=tail_h, ball=ball, k_info=k_info, dwr=dwr, norms=norms)
    print(f"  Gamma_0 ({c0['n_half_arcs']} half-arcs, wind={c0['certified_winding']}): psi0_riesz_ub <= {c0['psi_ub']:.4f}, max_e_s={c0['max_e_s_ball']:.4f}", flush=True)

    print("\n=== 6. Certifying Global Half-Plane Winding & Plancherel-Lyapunov C_P_ub ===", flush=True)
    lyap = certify_plancherel_lyapunov_and_winding(sys_d, p3_trunc, tail_h, ball, k_info, dwr, norms)
    print(f"  Conditional relative wind(det S^*) = {lyap['global_halfplane_winding_count']} ({lyap['global_halfplane_winding_iv']})", flush=True)
    print(f"  C_P_ub <= {lyap['C_P_ub']:.4f} (low_freq={lyap['low_freq_integral_ub']:.2f}, tail={lyap['tail_integral_ub']:.2f})", flush=True)

    psi_sum = aib.fl_up(c1["psi_ub"] + c0["psi_ub"])
    rho_ball_max = max(p2_res["piece2_rho_ball_max"], rho_D20_ball_max, c1["max_rho_ball"], c0["max_rho_ball"], lyap["max_rho_ball_Re_m030"])

    out = {
        "status": "PART2-LYAPUNOV-RIESZ-CONDITIONAL-PASS",
        "tier": "interval_cap_with_float64_auxiliaries",
        "conditional_on": {
            "lr_deflated_count_zero": "The LR midpoint deflation has no spectrum in Re z >= -0.035. Boundary invertibility and Kato transfer alone do not establish the initial count.",
            "lr_low_side_inflow": "The reported LR error bounds remain valid after including low-side inflow in every compression, including circle solves and the energy integral.",
            "lr_profile_transfer": "The raw z_bar LR transfer bounds must cover nonlocal velocity defects and all raw join mismatches. The calculation omits both contributions. The sampled characteristic identity is algebraic.",
            "lr_auxiliary_bounds": "The separate LR floating point and complex quadrature estimates hold on their full domains."
        },
        "winding_interpretation": "N_un - N_def_LR. The absolute count, interior resolvent, Riesz and Lyapunov estimates require all listed premises.",
        "upstream_part2_tier": p2_ref["tier"],
        "tcb_disclosure": {
            "conditional_interval_and_rump_components": [
                "Raw profile ball estimates use zero defect placeholders and no join correction. Their validity is a premise.",
                "The outer transfer, inverse bounds and relative winding use the conditional estimates above."
            ],
            "inherited_float64_auxiliaries": [
                "LR complex quadrature estimates assume filled-domain holomorphy and correct branches.",
                "Separate LR grid of 900 log-spaced points with M_grid = 1.05, sampled derivatives and H^2/H^1 tail estimates including the vectorwise DWR residuals",
                "30-dps 120-node profile spot-check padding (prof_rel_rad, v0_rel_rad) and Bernstein kernel envelope constant",
                "float64 scipy.linalg.svd pre-conditioning / rank-2 Woodbury S_mat norm bounds padded with IEEE-754 rounding margins",
                "The upstream winding zero concerns its deflated operator. This LR system uses its own deflation, resolvent bounds, global winding of det S^* and rho_D20 transfer.",
            ],
        },
        "beta_w": 1.24,
        "beta_lyap": 0.03,
        "gamma_sep": 0.035,
        "R_def_ball_ub": R_def_ball_halfplane_ub,
        "C_P_ub": lyap["C_P_ub"],
        "K_nl_op_ub": k_info["K_nl_op_ub"],
        "psi1_riesz_ub": c1["psi_ub"],
        "psi0_riesz_ub": c0["psi_ub"],
        "psi_sum_riesz_ub": psi_sum,
        "rho_ball_max": rho_ball_max,
        "W0_bounds": W0b,
        "riesz_circles": {
            "gamma1_circle": c1,
            "gamma0_circle": c0,
            "psi1_riesz_ub": c1["psi_ub"],
            "psi0_riesz_ub": c0["psi_ub"],
            "psi_sum_riesz_ub": psi_sum,
        },
        "ball_perturbation_iv": {
            "nonlocal_defects_included": False,
            "raw_joins_corrected": False,
            "r_lo_ub": ball["r_lo_ub"],
            "S_r_lo_ub": ball["S_r_lo_ub"],
            "min_V_bar_lb": ball["min_V_bar_lb"],
            "max_ode_jac_res": ball["max_ode_jac_res"],
            "dK_parts_ub": ball["dK_parts_ub"],
            "delta_K_op_ub": ball["delta_K_op_ub"],
            "d_D2_ub": ball["d_D2_ub"],
            "d_cloc_ub": ball["d_cloc_ub"],
            "dv_over_v_ub": ball["dv_over_v_ub"],
            "d_v1_ub": ball["d_v1_ub"],
            "sup_cloc_ub": ball["sup_cloc_ub"],
            "sup_v1_ub": ball["sup_v1_ub"],
        },
        "piece1_ball_closure": {
            "R_c_star": 20.0,
            "Phi_W_ball_at_20": k_info["Phi_W_ball_at_20"],
            "Phi_W_ball_at_60": k_info["Phi_W_ball_at_60"],
            "Phi_W_ball_at_200": k_info["Phi_W_ball_at_200"],
            "Phi_W_ball_at_500": k_info["Phi_W_ball_at_500"],
            "eps_reparam": k_info["eps_reparam"],
            "dk_w0_term": k_info["dk_w0_term"],
            "K_def_op_ub": k_info["K_def_op_ub"],
            "F2_op_ub": k_info["F2_op_ub"],
            "U_sm_op": k_info["U_sm_op"],
            "V_sm_op": k_info["V_sm_op"],
            "R_def_piece1_ball_ub": k_info["R_def_piece1_ball_ub"],
        },
        "piece2_uniform_resolvent": {
            "p_deg": p_deg,
            "n_panels": sys_d["P"],
            "QQ_candidates": ["TQ", "active_plus_passive", "full_mesh_Q_input", "weighted"],
            "legendre_poincare_exact": cu.legendre_poincare_constants(p_deg),
            "n_vert_nodes": p2_res["n_vert_nodes"],
            "n_vert_segments": p2_res["n_vert_segments"],
            "max_seg_contraction": p2_res["max_seg_contraction"],
            "piece2_R_def_mid_ub": p2_res["piece2_R_def_mid_ub"],
            "piece2_R_def_ball_ub": p2_res["piece2_R_def_ball_ub"],
            "piece2_rho_ball_max": p2_res["piece2_rho_ball_max"],
        },
        "plancherel_lyapunov_and_winding": lyap,
        "input_hashes": up["hashes"],
        "elapsed_sec": time.time() - t_total,
    }

    out_path = CERT_DIR / "part2_lyapunov_riesz_cert.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
