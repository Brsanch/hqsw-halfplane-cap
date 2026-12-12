#!/usr/bin/env python3
"""
Certified Stage-B B1 Truncation, Quadrature, Interpolation & Surrogate Error Enclosures
at p = 24 (P = 69 panels, N = 1725, nq/nq_u/nq_sub = 104/96/88, rho = 5/4) for HQSW alpha = 1/4.

Implements DESIGN_v8_stageB.md §2 and §5 (with D5 §§5.2, 5.3, 7.2-7.4, 8):
  1. Certified block-spectral Gram error G_rig := max_e ||B_{Q,e}^T D_e B_{Q,e} - I||_1^up
     (replaces float G_err; yields ||proj_W D^{-1/2}||_2 <= sqrt(1 + G_rig)).
  2. Anchored & glued 40/16-dps mpmath.iv.mpc Krawczyk holomorphy cover on E_{5/4}
     for all 69 panels, verifying Re(x) > 0, 1 + x^2 notin (-inf, 0], Re(v) > 0, and
     strict complex separation for all |e' - e| >= 2.
  3. Lemma X (|P_l(xi(t))| <= exp(9*pi*l/80) <= 1.4239422^l) & Lemma MK (per-node,
     off-panel certified M_K[i, e'] -> per-entry Q1 injected into F_Knl_rad).
  4. Exact D5 §7.3 per-entry Q2 with R(xi_c)^24 <= 1961.8 on same-branch pairs AND
     source-x substitution Q2-x (r = x_i -/+ w^2) on the 8 join-pair rules (injected into F_Knl_rad).
  5. Direct U_Q(F) - R(F) local Volterra decomposition (nu_loc(e)) with Lemma I-B
     (direct arc box-iv on dE_{5/4} + complex s-ellipse E_{rho_s} with rho_s = 1.5 finite,
     1.25 far; all 3 analytic s-parametrizations; F_2 Gaussian inflation <= 1.0181).
  6. Q3 carry error (injected into pi_r), discrete-c_hat eta_V2 local GL-88 error with
     M_W(e, |z|) including exp(Re(psi(tau) - psi(sigma)) - Re(z) Re(tau - sigma)) and
     tau' Jacobian (injected into loc_r), V_sm_proj GL-104 error (injected into V_sm_proj_rad),
     and post-projection Q4 error eta_Q4(z).
  7. Certified analytic-surrogate error eps_B (D5 §5.2/§7.2(iv)) from exact delta_s = max_j |tau_junc - tau_ref(x_j)|.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import analytic_iv_bounds as aib

_EPS = float(np.finfo(np.float64).eps)
_LIBM_PAD = 16.0 * _EPS
_TINY = 1e-300


# ---------------------------------------------------------------------------
# 1. Vectorized Outward-Rounded Real & Complex Interval Arithmetic (RMR/CMR)
# ---------------------------------------------------------------------------

def _dn(x: np.ndarray) -> np.ndarray:
    return np.nextafter(x, -np.inf)


def _up(x: np.ndarray) -> np.ndarray:
    return np.nextafter(x, np.inf)


def _libm_dn(x: np.ndarray) -> np.ndarray:
    return _dn(x - (_LIBM_PAD * np.abs(x) + _TINY))


def _libm_up(x: np.ndarray) -> np.ndarray:
    return _up(x + (_LIBM_PAD * np.abs(x) + _TINY))


def _mp_dn(x) -> float:
    """Strict outward-downward conversion from mpmath mpf/interval-endpoint to float64."""
    return math.nextafter(float(x), -math.inf)


def _mp_up(x) -> float:
    """Strict outward-upward conversion from mpmath mpf/interval-endpoint to float64."""
    return math.nextafter(float(x), math.inf)


def _mul_iv(a_lo, a_hi, b_lo, b_hi):
    p1 = a_lo * b_lo
    p2 = a_lo * b_hi
    p3 = a_hi * b_lo
    p4 = a_hi * b_hi
    lo = _dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
    hi = _up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
    return lo, hi


def _sq_iv(a_lo, a_hi):
    p1 = a_lo * a_lo
    p2 = a_hi * a_hi
    hi = _up(np.maximum(p1, p2))
    lo = np.where((a_lo <= 0.0) & (a_hi >= 0.0), 0.0, _dn(np.minimum(p1, p2)))
    return lo, hi


def _inv_pos_iv(a_lo, a_hi):
    assert np.all(a_lo > 0.0), f"Non-positive interval in _inv_pos_iv: min={float(np.min(a_lo))}"
    return _dn(1.0 / a_hi), _up(1.0 / a_lo)


class CBox:
    """Vectorized outward-rounded complex rectangular box [rl, rh] + i [il, ih]."""
    __slots__ = ("rl", "rh", "il", "ih")

    def __init__(self, rl, rh, il, ih):
        self.rl = np.asarray(rl, dtype=np.float64)
        self.rh = np.asarray(rh, dtype=np.float64)
        self.il = np.asarray(il, dtype=np.float64)
        self.ih = np.asarray(ih, dtype=np.float64)

    @staticmethod
    def real(val, rad=0.0) -> "CBox":
        v = np.asarray(val, dtype=np.float64)
        r = np.asarray(rad, dtype=np.float64)
        z = np.zeros_like(v)
        return CBox(_dn(v - r), _up(v + r), z, z)

    @staticmethod
    def from_complex(z: np.ndarray, rad=0.0) -> "CBox":
        re = np.real(z)
        im = np.imag(z)
        r = np.asarray(rad, dtype=np.float64)
        return CBox(_dn(re - r), _up(re + r), _dn(im - r), _up(im + r))

    def __add__(self, o) -> "CBox":
        if not isinstance(o, CBox):
            o = CBox.real(o)
        return CBox(_dn(self.rl + o.rl), _up(self.rh + o.rh), _dn(self.il + o.il), _up(self.ih + o.ih))

    def __radd__(self, o) -> "CBox":
        return self.__add__(o)

    def __sub__(self, o) -> "CBox":
        if not isinstance(o, CBox):
            o = CBox.real(o)
        return CBox(_dn(self.rl - o.rh), _up(self.rh - o.rl), _dn(self.il - o.ih), _up(self.ih - o.il))

    def __rsub__(self, o) -> "CBox":
        return CBox.real(o).__sub__(self)

    def __neg__(self) -> "CBox":
        return CBox(-self.rh, -self.rl, -self.ih, -self.il)

    def __mul__(self, o) -> "CBox":
        if not isinstance(o, CBox):
            o = CBox.real(o)
        ac_l, ac_h = _mul_iv(self.rl, self.rh, o.rl, o.rh)
        bd_l, bd_h = _mul_iv(self.il, self.ih, o.il, o.ih)
        ad_l, ad_h = _mul_iv(self.rl, self.rh, o.il, o.ih)
        bc_l, bc_h = _mul_iv(self.il, self.ih, o.rl, o.rh)
        return CBox(_dn(ac_l - bd_h), _up(ac_h - bd_l), _dn(ad_l + bc_l), _up(ad_h + bc_h))

    def __rmul__(self, o) -> "CBox":
        return self.__mul__(o)

    def square(self) -> "CBox":
        r2_l, r2_h = _sq_iv(self.rl, self.rh)
        i2_l, i2_h = _sq_iv(self.il, self.ih)
        ri_l, ri_h = _mul_iv(self.rl, self.rh, self.il, self.ih)
        return CBox(_dn(r2_l - i2_h), _up(r2_h - i2_l), _dn(2.0 * ri_l), _up(2.0 * ri_h))

    def abs2_iv(self):
        r2_l, r2_h = _sq_iv(self.rl, self.rh)
        i2_l, i2_h = _sq_iv(self.il, self.ih)
        return _dn(r2_l + i2_l), _up(r2_h + i2_h)

    def abs_iv(self):
        a2_l, a2_h = self.abs2_iv()
        return _dn(np.sqrt(np.maximum(0.0, a2_l))), _up(np.sqrt(a2_h))

    def abs_ub(self) -> np.ndarray:
        return self.abs_iv()[1]

    def inv(self) -> "CBox":
        d_l, d_h = self.abs2_iv()
        id_l, id_h = _inv_pos_iv(d_l, d_h)
        nr_l, nr_h = _mul_iv(self.rl, self.rh, id_l, id_h)
        ni_l, ni_h = _mul_iv(-self.ih, -self.il, id_l, id_h)
        return CBox(nr_l, nr_h, ni_l, ni_h)

    def __truediv__(self, o) -> "CBox":
        if not isinstance(o, CBox):
            o = CBox.real(o)
        return self * o.inv()

    def sqrt_rhp(self) -> "CBox":
        """Principal complex square root on Re(z) > 0 (asserts rl > 0)."""
        assert np.all(self.rl > 0.0), f"CBox.sqrt_rhp failed Re > 0: min={float(np.min(self.rl))}"
        m_l, m_h = self.abs_iv()
        # u = sqrt((|z| + Re z)/2) >= sqrt(Re z) > 0
        u_l = _dn(np.sqrt(np.maximum(0.0, _dn(0.5 * _dn(m_l + self.rl)))))
        u_h = _up(np.sqrt(_up(0.5 * _up(m_h + self.rh))))
        # v = Im(z) / (2 * u) (exact sign & monotonicity!)
        iu_l, iu_h = _inv_pos_iv(_dn(2.0 * u_l), _up(2.0 * u_h))
        v_l, v_h = _mul_iv(self.il, self.ih, iu_l, iu_h)
        return CBox(u_l, u_h, v_l, v_h)

    def log_rhp(self) -> "CBox":
        """Principal complex logarithm on Re(z) > 0 (asserts rl > 0)."""
        assert np.all(self.rl > 0.0), f"CBox.log_rhp failed Re > 0: min={float(np.min(self.rl))}"
        m_l, m_h = self.abs_iv()
        re_l = _libm_dn(np.log(m_l))
        re_h = _libm_up(np.log(m_h))
        # arg(z) = atan(Im / Re): strictly increasing in Im, decreasing/increasing in Re depending on sign of Im
        ir_l, ir_h = _inv_pos_iv(self.rl, self.rh)
        t_l, t_h = _mul_iv(self.il, self.ih, ir_l, ir_h)
        im_l = _libm_dn(np.arctan(t_l))
        im_h = _libm_up(np.arctan(t_h))
        return CBox(re_l, re_h, im_l, im_h)

    def exp(self) -> "CBox":
        ea_l = _libm_dn(np.exp(self.rl))
        ea_h = _libm_up(np.exp(self.rh))
        # Enclose cos([il, ih]) and sin([il, ih]) outward
        # Using center + width bound (sharp when ih - il is small, always valid!):
        im_m = 0.5 * (self.il + self.ih)
        im_r = _up(0.5 * (self.ih - self.il) + _LIBM_PAD * (np.abs(im_m) + 1.0))
        cm = np.cos(im_m)
        sm = np.sin(im_m)
        c_l = np.maximum(-1.0, _dn(cm - im_r))
        c_h = np.minimum(1.0, _up(cm + im_r))
        s_l = np.maximum(-1.0, _dn(sm - im_r))
        s_h = np.minimum(1.0, _up(sm + im_r))
        re_l, re_h = _mul_iv(ea_l, ea_h, c_l, c_h)
        im_l, im_h = _mul_iv(ea_l, ea_h, s_l, s_h)
        return CBox(re_l, re_h, im_l, im_h)

    def pow_real(self, alpha: float) -> "CBox":
        return (self.log_rhp() * alpha).exp()


_CHEB_DERIV_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}


def _cheb_deriv_m11(c_f64: np.ndarray) -> np.ndarray:
    """Exact Chebyshev derivative on [-1, 1]: d/du sum c_k T_k(u) = sum d_k T_k(u)."""
    n = len(c_f64) - 1
    if n <= 0:
        return np.zeros(1, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    d[n - 1] = 2.0 * n * c_f64[n]
    for k in range(n - 2, -1, -1):
        d[k] = (d[k + 2] if k + 2 < n else 0.0) + 2.0 * (k + 1) * c_f64[k + 1]
    d[0] *= 0.5
    return d


def _cbox_cheb_point(c_f64: np.ndarray, u_re: np.ndarray, u_im: np.ndarray) -> CBox:
    """Outward-rounded Clenshaw evaluation at a thin (zero-width) complex point u_mid (zero wrapping)."""
    n = len(c_f64) - 1
    u_pt = CBox(u_re, u_re, u_im, u_im)
    z0 = np.zeros_like(u_re)
    b1 = CBox(z0, z0, z0, z0)
    b2 = CBox(z0, z0, z0, z0)
    u2 = u_pt * 2.0
    for k in range(n, 0, -1):
        b0 = CBox.real(c_f64[k]) + u2 * b1 - b2
        b2 = b1
        b1 = b0
    return CBox.real(c_f64[0]) + u_pt * b1 - b2


def _cbox_cheb_eval(c_f64: np.ndarray, u: CBox, c_rad: float = 0.0) -> CBox:
    """
    Zero-wrapping outward-rounded complex enclosure of P(u) = sum_{k=0}^n c_k T_k(u) on complex box u:
    Splits P = P_low (k <= K_split = 20) + P_tail (k > K_split):
      - P_low uses exact Taylor-2 centred form: P_low(u_mid) + P_low'(u_mid)*du + 0.5*P_low''(u_mid)*du^2 + R_3,
        avoiding high-degree k^6 derivative blowup on tiny join/truncation tail coefficients!
      - P_tail(u) - P_tail(u_mid) is bounded directly without differentiating by
        sum_{k > K_split} |c_k| * min(2 * J(u)^k, |du| * k^2 * J(u)^(k-1)),
        since |T_k(z)| <= J(u)^k and |T_k'(z)| = k |sum_{j=0}^{k-1} w^{k-1-2j}| <= k^2 J(u)^(k-1).
      - Coefficient uncertainty sum (c_rad * |c_k| + 1e-30) * J(u)^k is added post-Clenshaw.
    """
    key = id(c_f64)
    if key not in _CHEB_DERIV_CACHE:
        k_split = min(20, len(c_f64) - 1)
        c_low = c_f64[:k_split + 1]
        d1 = _cheb_deriv_m11(c_low)
        d2 = _cheb_deriv_m11(d1)
        d3 = _cheb_deriv_m11(d2)
        _CHEB_DERIV_CACHE[key] = (d1, d2, d3, k_split)
    d1, d2, d3, k_split = _CHEB_DERIV_CACHE[key]

    u_rm = 0.5 * (u.rl + u.rh)
    u_im = 0.5 * (u.il + u.ih)
    du = CBox(_dn(u.rl - u_rm), _up(u.rh - u_rm), _dn(u.il - u_im), _up(u.ih - u_im))
    p0 = _cbox_cheb_point(c_f64, u_rm, u_im)

    # Joukowski ellipse radius J >= sup_{z in u} |z + sqrt(z^2 - 1)| >= 1
    up1 = CBox(_dn(u.rl + 1.0), _up(u.rh + 1.0), u.il, u.ih).abs_ub()
    um1 = CBox(_dn(u.rl - 1.0), _up(u.rh - 1.0), u.il, u.ih).abs_ub()
    a_ub = np.maximum(1.0, _up(0.5 * _up(up1 + um1)))
    J_ub = _up(a_ub + _libm_up(np.sqrt(np.maximum(0.0, _up(_up(a_ub - 1.0) * _up(a_ub + 1.0))))))

    # Coefficient error bound: sum_{k=0}^n (c_rad * |c_f64[k]| + 1e-30) * J^k (relative to |c_k|!)
    n = len(c_f64) - 1
    k_arr = np.arange(n + 1, dtype=np.float64)
    J_pows = _up(np.power(J_ub[..., None], k_arr) * (1.0 + 32.0 * _EPS))
    if c_rad > 0.0:
        c_err = _up(c_rad * np.abs(c_f64) + 1e-30)
        err_pad = _up(np.sum(c_err * J_pows, axis=-1) * (1.0 + 16.0 * (n + 1) * _EPS))
    else:
        err_pad = np.zeros_like(u_rm)

    r_du = du.abs_ub()
    if float(np.max(r_du)) > 0.0:
        p1 = _cbox_cheb_point(d1, u_rm, u_im)
        p2 = _cbox_cheb_point(d2, u_rm, u_im)
        res = p0 + p1 * du + (p2 * du.square()) * 0.5
        if len(d3) > 0 and float(np.max(np.abs(d3))) > 0.0:
            M3 = _up(np.sum(np.abs(d3) * J_pows[..., :len(d3)], axis=-1) * (1.0 + 16.0 * len(d3) * _EPS))
            err_pad = _up(err_pad + _up((1.0 / 6.0) * _up(_up(r_du * r_du) * r_du) * M3))
        if n > k_split:
            kt = k_arr[k_split + 1:]
            ct_abs = np.abs(c_f64[k_split + 1:])
            # |T_k(u) - T_k(u_mid)| <= min(2 * J^k, r_du * k^2 * J^(k-1))
            b_direct = _up(2.0 * J_pows[..., k_split + 1:])
            b_lip = _up(_up(r_du[..., None] * (kt * kt)) * J_pows[..., k_split:n])
            tail_var = _up(np.sum(ct_abs * np.minimum(b_direct, b_lip), axis=-1) * (1.0 + 16.0 * len(kt) * _EPS))
            err_pad = _up(err_pad + tail_var)
    else:
        res = p0

    return CBox(_dn(res.rl - err_pad), _up(res.rh + err_pad), _dn(res.il - err_pad), _up(res.ih + err_pad))


_LOG17_BOX = CBox(_libm_dn(np.log(17.0)), _libm_up(np.log(17.0)), 0.0, 0.0)


def _cbox_log1p_x2(x_box: CBox) -> CBox:
    """
    Principal branch log(1 + x^2) valid for ALL Re(x) > 0 (all |arg(x)| < pi/2, even |arg(x)| > pi/4!):
      - For |x| > 1.5: log(1 + x^2) = 2 * log(x) + log(1 + 1/x^2)  (Re(1 + 1/x^2) >= 5/9 > 0 always, zero overflow!)
      - Otherwise:     log_rhp(1 + x^2)  (Re(1 + x^2) > 0 on finite panels).
    """
    abs_lo = x_box.abs_iv()[0]
    if bool(np.all(abs_lo > 1.5)):
        return x_box.log_rhp() * 2.0 + (CBox.real(1.0) + x_box.inv().square()).log_rhp()
    r = CBox.real(1.0) + x_box.square()
    if bool(np.all(r.rl > 0.0)):
        return r.log_rhp()
    # Mixed array: split safely by mask |x|_lo > 1.5
    mask = abs_lo > 1.5
    x_safe_big = CBox(
        np.where(mask, x_box.rl, 2.0), np.where(mask, x_box.rh, 2.0),
        np.where(mask, x_box.il, 0.0), np.where(mask, x_box.ih, 0.0),
    )
    x_safe_sm = CBox(
        np.where(~mask, x_box.rl, 0.5), np.where(~mask, x_box.rh, 0.5),
        np.where(~mask, x_box.il, 0.0), np.where(~mask, x_box.ih, 0.0),
    )
    big = x_safe_big.log_rhp() * 2.0 + (CBox.real(1.0) + x_safe_big.inv().square()).log_rhp()
    sm = (CBox.real(1.0) + x_safe_sm.square()).log_rhp()
    return CBox(
        np.where(mask, big.rl, sm.rl), np.where(mask, big.rh, sm.rh),
        np.where(mask, big.il, sm.il), np.where(mask, big.ih, sm.ih),
    )


def _cbox_w2_half(x_box: CBox, half_bw: float) -> CBox:
    """Principal branch (1 + x^2)^(beta_w/2) valid for all Re(x) > 0."""
    return (_cbox_log1p_x2(x_box) * half_bw).exp()


def _cbox_eval_branch(prof: dict, m: int, x_box: CBox, prof_rad: float = 1e-13):
    """
    Evaluate (th0, th1, th2, th3, v0, v1, v2) on branch m in {0..4} for complex box x_box.
    Asserts Re(x) > 0, Re(th0) > 0, Re(th1) > 0, Re(v0) > 0, and (for m=4) Re(1 + x^2) > 0.
    """
    tct = prof["tct"]
    dc = prof["d_panels"][m]
    if m < 4:
        a_e = float(prof["edges"][m])
        b_e = float(prof["edges"][m + 1])
        h_e = b_e - a_e
        u = (x_box - a_e) * (2.0 / h_e) - 1.0
        sc = 1.0 / h_e
        f0 = _cbox_cheb_eval(dc[0], u, prof_rad)
        f1 = _cbox_cheb_eval(dc[1], u, prof_rad) * sc
        f2 = _cbox_cheb_eval(dc[2], u, prof_rad) * (sc * sc)
        f3 = _cbox_cheb_eval(dc[3], u, prof_rad) * (sc ** 3)
        th0 = x_box * f0
        th1 = f0 + x_box * f1
        th2 = f1 * 2.0 + x_box * f2
        th3 = f2 * 3.0 + x_box * f3
        inv1 = th1.inv()
        r0 = th0 * inv1
        r1 = (th1 - th2 * r0) * inv1
        r2 = (th2 - (th2 * r1) * 2.0 - th3 * r0) * inv1
        v0 = r0 * tct
        v1 = r1 * tct
        v2 = r2 * tct
        return th0, th1, th2, th3, v0, v1, v2
    else:
        p = prof["p"]
        beta = prof["beta_inf"]
        # Branch-cut-safe & overflow-safe on all {Re(x) > 0, |x| > 1.5} (even arg(x) > pi/4!):
        #   log(1 + x^2) = 2*log(x) + log(1 + 1/x^2),  1/(1 + x^2) = (1/x^2)/(1 + 1/x^2)
        inv_x = x_box.inv()
        inv_x2 = inv_x.square()
        one_p_invx2 = CBox.real(1.0) + inv_x2
        assert bool(np.all(one_p_invx2.rl > 0.0)), f"Panel 4 Re(1 + 1/x^2) <= 0: min={float(np.min(one_p_invx2.rl))}"
        log_r = x_box.log_rhp() * 2.0 + one_p_invx2.log_rhp()
        y = ((log_r - _LOG17_BOX) * (-beta)).exp()
        u = y * 2.0 - 1.0
        g0 = _cbox_cheb_eval(dc[0], u, prof_rad)
        g1 = _cbox_cheb_eval(dc[1], u, prof_rad)
        g2 = _cbox_cheb_eval(dc[2], u, prof_rad)
        g3 = _cbox_cheb_eval(dc[3], u, prof_rad)
        inv_op = one_p_invx2.inv()
        inv_r = inv_x2 * inv_op
        s_rat = CBox.real(1.0) - inv_r  # x^2 / (1 + x^2) without x^2/x^2 wrapping!
        A0 = (log_r * (-0.5 * p)).exp()
        # Cancellation-free derivatives via L = x d/dx on D = th1h / g0 = (1-p) + p/r - 2*beta*s*y*(g1/g0):
        #   L(Theta) = Theta * D,  x^2*Theta'' = Theta*(D*(D-1) + L(D)),
        #   x^3*Theta''' = Theta*(D*(D-1)*(D-2) + 3*(D-1)*L(D) + L^2(D)),
        #   v0 = tct * x / D,  v1 = tct * (1/D - L(D)/D^2),  v2 = (tct/x) * (-(L(D)+L^2(D))/D^2 + 2*L(D)^2/D^3).
        # Eliminates both x*(1/x) complex wrapping in th2/th3 (160x-1276x) and float64 cancellation in v2!
        one_m_ps = CBox.real(1.0 - p) + inv_r * p
        inv_g0 = g0.inv()
        qg1 = g1 * inv_g0
        qg2 = g2 * inv_g0
        qg3 = g3 * inv_g0
        qg1_2 = qg1.square()
        dq2 = qg2 - qg1_2
        w0_d = y * qg1
        w1_d = y * (qg1 + y * dq2)
        w2_d = y * (qg1 + (y * dq2) * 3.0 + y.square() * (qg3 - (qg1 * qg2) * 3.0 + (qg1_2 * qg1) * 2.0))
        D_v = one_m_ps - (s_rat * w0_d) * (2.0 * beta)
        s_eta = s_rat * inv_r
        s_sq = s_rat.square()
        L1_sw = (s_eta * w0_d) * 2.0 - (s_sq * w1_d) * (2.0 * beta)
        L2_sw = (s_eta * (inv_r - s_rat) * w0_d) * 4.0 - (s_sq * inv_r * w1_d) * (12.0 * beta) + (s_sq * s_rat * w2_d) * (4.0 * beta * beta)
        L1_D = (s_eta * (-2.0 * p)) - L1_sw * (2.0 * beta)
        L2_D = (s_eta * (s_rat - inv_r) * (4.0 * p)) - L2_sw * (2.0 * beta)
        D_m1 = D_v - 1.0
        D_m2 = D_v - 2.0
        th1h = one_m_ps * g0 - (s_rat * (y * g1)) * (2.0 * beta)
        th2h = (g0 * (D_v * D_m1 + L1_D)) * inv_x
        th3h = (g0 * (D_v * D_m1 * D_m2 + (D_m1 * L1_D) * 3.0 + L2_D)) * inv_x2
        inv_D = D_v.inv()
        inv_D2 = inv_D.square()
        r0 = x_box * inv_D
        r1_v = inv_D - L1_D * inv_D2
        r2_v = (((L1_D + L2_D) * (-1.0) + (L1_D.square() * inv_D) * 2.0) * inv_D2) * inv_x
        th0 = (x_box * g0) * A0
        th1 = th1h * A0
        th2 = th2h * A0
        th3 = th3h * A0
        v0 = r0 * tct
        v1 = r1_v * tct
        v2 = r2_v * tct
        return th0, th1, th2, th3, v0, v1, v2


def _cbox_enclose_dd(
    prof: dict,
    m_branch: int,
    tau_a: CBox,
    tau_b: CBox,
    x_a: CBox,
    x_b: CBox,
    dtau: CBox,
    prof_rad: float = 1e-13,
    max_rel_wid: float = 1.5,
) -> CBox:
    """
    Rigorous outward-rounded complex enclosure of the difference quotient
      dd = (x(tau_b) - x(tau_a)) / dtau = int_0^1 v_0(x(tau_a + t*dtau)) dt
    valid throughout the complex plane:
      1. Direct complex division dd_dir = (x_b - x_a) / dtau wherever |dtau|_lo > 1e-6;
      2. Complex FTC enclosure v_0(x(hull(tau_a, tau_b))) via Krawczyk inversion of the convex
         tau-hull (100% rigorous in C: tau_a + t*dtau stays inside hull(tau_a, tau_b), so
         x(tau_a + t*dtau) stays inside Krawczyk's x_hull, and int_0^1 v_0(...) dt lies in the
         convex box v_0(x_hull)) whenever dd_dir is unavailable, non-RHP, or wide from cancellation;
      3. Componentwise intersection where both are available.
    """
    dtau_lo = dtau.abs_iv()[0]
    direct_mask = dtau_lo > 1e-6
    dx = x_b - x_a
    dt_safe = CBox(
        np.where(direct_mask, dtau.rl, 1.0), np.where(direct_mask, dtau.rh, 1.0),
        np.where(direct_mask, dtau.il, 0.0), np.where(direct_mask, dtau.ih, 0.0),
    )
    dd_dir = dx / dt_safe
    # Direct division is sharp enough without FTC fallback when Re(dd_dir) > 0 and box width <= max_rel_wid * Re_lo
    dir_wid = np.maximum(dd_dir.rh - dd_dir.rl, dd_dir.ih - dd_dir.il)
    sharp_dir = direct_mask & (dd_dir.rl > 0.0) & (dir_wid <= max_rel_wid * dd_dir.rl)
    if bool(np.all(sharp_dir)):
        return dd_dir

    need_ftc = ~sharp_dir
    # Broadcast tau_a and tau_b to common shape of dtau
    ta_rl = np.broadcast_to(tau_a.rl, dtau.rl.shape)
    ta_rh = np.broadcast_to(tau_a.rh, dtau.rl.shape)
    ta_il = np.broadcast_to(tau_a.il, dtau.rl.shape)
    ta_ih = np.broadcast_to(tau_a.ih, dtau.rl.shape)
    tb_rl = np.broadcast_to(tau_b.rl, dtau.rl.shape)
    tb_rh = np.broadcast_to(tau_b.rh, dtau.rl.shape)
    tb_il = np.broadcast_to(tau_b.il, dtau.rl.shape)
    tb_ih = np.broadcast_to(tau_b.ih, dtau.rl.shape)
    xa_rl = np.broadcast_to(x_a.rl, dtau.rl.shape)
    xa_rh = np.broadcast_to(x_a.rh, dtau.rl.shape)
    xb_rl = np.broadcast_to(x_b.rl, dtau.rl.shape)
    xb_rh = np.broadcast_to(x_b.rh, dtau.rl.shape)

    # Extract only the entries that need FTC (keeps Krawczyk fast!)
    idx = np.nonzero(need_ftc)
    # Subdivide straight segment [tau_a, tau_b] into K_seg pieces so Krawczyk always contracts cleanly
    ta_sub = CBox(ta_rl[idx], ta_rh[idx], ta_il[idx], ta_ih[idx])
    tb_sub = CBox(tb_rl[idx], tb_rh[idx], tb_il[idx], tb_ih[idx])
    max_span = float(np.max(np.maximum(
        np.maximum(tb_sub.rh - ta_sub.rl, ta_sub.rh - tb_sub.rl),
        np.maximum(tb_sub.ih - ta_sub.il, ta_sub.ih - tb_sub.il),
    )))
    K_seg = max(1, int(math.ceil(max_span / 0.05)))
    x_mid_init = 0.25 * (xa_rl[idx] + xa_rh[idx] + xb_rl[idx] + xb_rh[idx])
    lx_init = np.log(np.maximum(1e-300, x_mid_init)).astype(np.complex128)
    v_ftc = None
    for _retry in range(4):
        try:
            v_acc = None
            for ks in range(K_seg):
                t0_f, t1_f = ks / K_seg, (ks + 1) / K_seg
                p0 = ta_sub * (1.0 - t0_f) + tb_sub * t0_f
                p1 = ta_sub * (1.0 - t1_f) + tb_sub * t1_f
                tau_h = CBox(
                    np.minimum(p0.rl, p1.rl), np.maximum(p0.rh, p1.rh),
                    np.minimum(p0.il, p1.il), np.maximum(p0.ih, p1.ih),
                )
                x_thull, _ = _cbox_krawczyk_invert_tau(prof, m_branch, tau_h, lx_init, prof_rad)
                _, _, _, _, v_k, _, _ = _cbox_eval_branch(prof, m_branch, x_thull, prof_rad)
                v_acc = v_k if v_acc is None else (v_acc + v_k)
            v_ftc = v_acc * (1.0 / K_seg)
            break
        except AssertionError:
            K_seg *= 2
    assert v_ftc is not None, f"_cbox_enclose_dd FTC subdivision failed on branch m={m_branch} even at K_seg={K_seg}"

    rl = dd_dir.rl.copy()
    rh = dd_dir.rh.copy()
    il = dd_dir.il.copy()
    ih = dd_dir.ih.copy()
    dm_sub = direct_mask[idx]
    # Where direct_mask holds, intersect dd_dir and v_ftc; otherwise use v_ftc directly
    rl_new = np.where(dm_sub, np.maximum(dd_dir.rl[idx], v_ftc.rl), v_ftc.rl)
    rh_new = np.where(dm_sub, np.minimum(dd_dir.rh[idx], v_ftc.rh), v_ftc.rh)
    il_new = np.where(dm_sub, np.maximum(dd_dir.il[idx], v_ftc.il), v_ftc.il)
    ih_new = np.where(dm_sub, np.minimum(dd_dir.ih[idx], v_ftc.ih), v_ftc.ih)
    assert np.all(rl_new <= rh_new) and np.all(il_new <= ih_new), "Empty intersection in _cbox_enclose_dd"
    rl[idx] = rl_new
    rh[idx] = rh_new
    il[idx] = il_new
    ih[idx] = ih_new
    return CBox(rl, rh, il, ih)


def _cbox_krawczyk_invert_tau(prof: dict, m: int, sig_box: CBox, lx_init: np.ndarray, prof_rad: float = 1e-13) -> CBox:
    """
    Vectorized outward-rounded complex Krawczyk inversion of tau(x) = log(Theta_m(x)) / tct = sig_box
    in log-x coordinates lx = log(x). Returns certified CBox enclosing x = exp(lx).
    """
    tct = prof["tct"]
    sig_mid = 0.5 * (sig_box.rl + sig_box.rh) + 1j * 0.5 * (sig_box.il + sig_box.ih)
    lx = np.asarray(lx_init, dtype=np.complex128).copy()

    # Fast 10-step float64 Newton for sharp center lx_0
    dc = prof["d_panels"][m]
    edges = prof["edges"]
    p = prof["p"]
    beta = prof["beta_inf"]
    for _ in range(10):
        x = np.exp(lx)
        if m < 4:
            a_e, b_e = float(edges[m]), float(edges[m + 1])
            h_e = b_e - a_e
            u = 2.0 * (x - a_e) / h_e - 1.0
            # Complex Clenshaw in float64
            def _ce(c, uv):
                b1 = np.zeros_like(uv)
                b2 = np.zeros_like(uv)
                u2 = 2.0 * uv
                for k in range(len(c) - 1, 0, -1):
                    b0 = c[k] + u2 * b1 - b2
                    b2, b1 = b1, b0
                return c[0] + uv * b1 - b2
            f0 = _ce(dc[0], u)
            f1 = _ce(dc[1], u) / h_e
        else:
            r = 1.0 + x * x
            y = (r / 17.0) ** (-beta)
            u = 2.0 * y - 1.0
            def _ce(c, uv):
                b1 = np.zeros_like(uv)
                b2 = np.zeros_like(uv)
                u2 = 2.0 * uv
                for k in range(len(c) - 1, 0, -1):
                    b0 = c[k] + u2 * b1 - b2
                    b2, b1 = b1, b0
                return c[0] + uv * b1 - b2
            g0 = _ce(dc[0], u)
            g1 = _ce(dc[1], u)
            A0 = r ** (-0.5 * p)
            f0 = A0 * g0
            f1 = A0 * ((-p * x / r) * g0 + g1 * (-2.0 * beta * x / r) * y)
        th0 = x * f0
        th1 = f0 + x * f1
        F = np.log(th0) / tct - sig_mid
        dF = (x * th1) / (tct * th0)
        lx = lx - F / dF

    # Outward-rounded Krawczyk certification at lx
    def _eval_F_and_dF(lx_b: CBox, need_F: bool = True):
        xb = lx_b.exp()
        # Cancellation-free dF = d/d(log x) [log(Theta(x))/tct] = x / v_0(x)
        # On branch m == 4, log(th0) = lx + log(g0) - (p/2)*log(1 + x^2) avoids th0 underflow/branch cut
        # and x / v_0 = th1h / (g0 * tct) cancels x and A0 identically.
        if m == 4:
            p = prof["p"]
            beta = prof["beta_inf"]
            inv_x = xb.inv()
            inv_x2 = inv_x.square()
            one_p_invx2 = CBox.real(1.0) + inv_x2
            log_r = lx_b * 2.0 + one_p_invx2.log_rhp()
            y = ((log_r - _LOG17_BOX) * (-beta)).exp()
            u = y * 2.0 - 1.0
            g0 = _cbox_cheb_eval(dc[0], u, prof_rad)
            g1 = _cbox_cheb_eval(dc[1], u, prof_rad)
            inv_r = inv_x2 * one_p_invx2.inv()
            s_rat = CBox.real(1.0) - inv_r
            th1h = (CBox.real(1.0 - p) + inv_r * p) * g0 - (s_rat * (y * g1)) * (2.0 * beta)
            tau_b = (lx_b + g0.log_rhp() + log_r * (-0.5 * p)) * (1.0 / tct) if need_F else None
            dF_b = (th1h / g0) * (1.0 / tct)
        else:
            a_e = float(prof["edges"][m])
            h_e = float(prof["edges"][m + 1]) - a_e
            u = (xb - a_e) * (2.0 / h_e) - 1.0
            f0 = _cbox_cheb_eval(dc[0], u, prof_rad)
            f1 = _cbox_cheb_eval(dc[1], u, prof_rad) * (1.0 / h_e)
            th1_c = f0 + xb * f1
            tau_b = (lx_b + f0.log_rhp()) * (1.0 / tct) if need_F else None
            dF_b = (th1_c / f0) * (1.0 / tct)
        return tau_b, dF_b

    lx0_box = CBox.from_complex(lx, 0.0)
    tau0_box, dF0 = _eval_F_and_dF(lx0_box, need_F=True)
    F0 = tau0_box - sig_box
    Y_c = 1.0 / (0.5 * (dF0.rl + dF0.rh) + 1j * 0.5 * (dF0.il + dF0.ih))
    Y_box = CBox.from_complex(Y_c, 0.0)
    step_ub = (Y_box * F0).abs_ub()
    rad = np.maximum(step_ub * 1.5, 1e-12)

    for _attempt in range(12):
        B_lx = CBox.from_complex(lx, rad)
        _, dF_B = _eval_F_and_dF(B_lx, need_F=False)
        contr = (CBox.real(1.0) - Y_box * dF_B).abs_ub()
        K_rad = _up(step_ub + _up(contr * rad))
        if np.all(K_rad < rad):
            return CBox.from_complex(lx, K_rad).exp(), lx
        # Jump directly toward fixed point step_ub / (1 - contr) when contr < 0.85, else gentle 1.15x growth
        next_rad = np.where(
            contr < 0.85,
            np.maximum(_up(step_ub / np.maximum(0.15, 1.0 - contr) * 1.15), _up(K_rad * 1.05)),
            _up(rad * 1.15),
        )
        rad = np.where(K_rad < rad, rad, next_rad)
    raise AssertionError(
        f"Vectorized Krawczyk failed on branch m={m}: max(K_rad/rad)={float(np.max(K_rad / rad)):.3f}, "
        f"max(contr)={float(np.max(contr)):.3f}"
    )


def _joukowski_ub(xi_box: CBox) -> np.ndarray:
    """Outward upper bound on R(xi) = |xi + sqrt(xi^2 - 1)| = a + sqrt(a^2 - 1), a = (|xi-1| + |xi+1|)/2."""
    d_m = (xi_box - 1.0).abs_ub()
    d_p = (xi_box + 1.0).abs_ub()
    a = np.maximum(1.0, _up(0.5 * _up(d_m + d_p)))
    return _up(a + _libm_up(np.sqrt(np.maximum(0.0, _up(_up(a - 1.0) * _up(a + 1.0))))))


def _cbox_leg_vander_abs_ub(xi_box: CBox, p_deg: int) -> np.ndarray:
    """
    Outward upper bound on |P_l(xi)| for l = 0..p_deg on complex box xi_box,
    using min(direct 3-term recurrence box bound, Joukowski R(xi)^l).
    Returns array of shape (*xi_box.shape, p_deg + 1).
    """
    R_ub = _joukowski_ub(xi_box)
    out = np.empty(xi_box.rl.shape + (p_deg + 1,), dtype=np.float64)
    p0 = CBox.real(np.ones_like(xi_box.rl))
    p1 = xi_box
    out[..., 0] = 1.0
    if p_deg >= 1:
        out[..., 1] = np.minimum(p1.abs_ub(), R_ub)
    r_pow = R_ub.copy()
    for l in range(2, p_deg + 1):
        p2 = (xi_box * p1) * ((2 * l - 1) / l) - p0 * ((l - 1) / l)
        p0, p1 = p1, p2
        r_pow = _up(r_pow * R_ub)
        out[..., l] = np.minimum(p1.abs_ub(), r_pow)
    return out


def _cbox_leg_vander(xi_box: CBox, p_deg: int, K_t: int = 6) -> list[CBox]:
    """
    Zero-wrapping outward-rounded complex enclosure of Legendre polynomials P_0..P_{p_deg}(xi_box):
    Evaluates exact Taylor coefficients c_{l,m} = P_l^(m)(xi_0)/m! for m = 0..K_t-1 at the box center
    xi_0 via the differentiated 3-term recurrence in CBox arithmetic, adds the exact Cauchy integral
    Taylor remainder on the circle |w - xi_0| = R_c > r_dxi:
      |P_l(z) - sum_{m<K_t} c_{l,m} (z - xi_0)^m| <= (1 / (1 - r/R_c)) * (r / R_c)^{K_t} * R_circ^l,
    where R_circ = a_c + sqrt(a_c^2 - 1), a_c = (|xi_0 - 1| + |xi_0 + 1|)/2 + R_c >= sup_{|w-xi_0|=R_c} a(w),
    and intersects with the Joukowski box [-R(xi)^l, +R(xi)^l] + i[-R(xi)^l, +R(xi)^l].
    """
    R_ub = _joukowski_ub(xi_box)
    xm = 0.5 * (xi_box.rl + xi_box.rh)
    ym = 0.5 * (xi_box.il + xi_box.ih)
    xi0 = CBox(xm, xm, ym, ym)
    dxi = CBox(_dn(xi_box.rl - xm), _up(xi_box.rh - xm), _dn(xi_box.il - ym), _up(xi_box.ih - ym))
    r_dxi = dxi.abs_ub()
    # Exact Cauchy circle radius R_c >= max(0.18, 6 * r_dxi) => q_c = r_dxi / R_c <= 1/6
    R_c = np.maximum(0.18, _up(6.0 * r_dxi))
    d_m0 = (xi0 - 1.0).abs_ub()
    d_p0 = (xi0 + 1.0).abs_ub()
    a_c = np.maximum(1.0, _up(_up(0.5 * _up(d_m0 + d_p0)) + R_c))
    R_circ = _up(a_c + _libm_up(np.sqrt(np.maximum(0.0, _up(_up(a_c - 1.0) * _up(a_c + 1.0))))))
    q_c = _up(r_dxi / R_c)
    q_pow = np.ones_like(q_c)
    for _ in range(K_t):
        q_pow = _up(q_pow * q_c)
    cauchy_pref = _up(q_pow / _dn(1.0 - q_c))

    dxi_pows = [None, dxi]
    for m in range(2, K_t):
        dxi_pows.append(dxi_pows[-1] * dxi)

    ones = CBox.real(np.ones_like(xm))
    zeros = CBox.real(np.zeros_like(xm))
    # Differentiated 3-term recurrence for c_{l,m} = P_l^(m)(xi_0)/m!:
    #   l * c_{l,m} = (2l - 1) * (xi_0 * c_{l-1,m} + c_{l-1,m-1}) - (l - 1) * c_{l-2,m}
    C_prev2 = [ones] + [zeros] * (K_t - 1)
    C_prev1 = [xi0, ones] + [zeros] * (K_t - 2)
    out = [ones]
    if p_deg >= 1:
        out.append(xi_box)
    Rc_pow = R_circ.copy()
    R_pow = R_ub.copy()
    for l in range(2, p_deg + 1):
        c1 = (2 * l - 1) / l
        c2 = (l - 1) / l
        C_cur = []
        for m in range(K_t):
            t_m = xi0 * C_prev1[m] if m == 0 else (xi0 * C_prev1[m] + C_prev1[m - 1])
            C_cur.append(t_m * c1 - C_prev2[m] * c2)
        C_prev2, C_prev1 = C_prev1, C_cur
        Rc_pow = _up(Rc_pow * R_circ)
        R_pow = _up(R_pow * R_ub)
        acc = C_cur[0]
        for m in range(1, min(K_t, l + 1)):
            acc = acc + C_cur[m] * dxi_pows[m]
        rem = _up(cauchy_pref * Rc_pow) if l >= K_t else 0.0
        rl = np.maximum(_dn(acc.rl - rem), -R_pow)
        rh = np.minimum(_up(acc.rh + rem), R_pow)
        il = np.maximum(_dn(acc.il - rem), -R_pow)
        ih = np.minimum(_up(acc.ih + rem), R_pow)
        out.append(CBox(rl, rh, il, ih))
    return out


# ---------------------------------------------------------------------------
# 2. Certified Block-Spectral Gram Error G_rig (R1v8 S1-5)
# ---------------------------------------------------------------------------

def certify_gram_rigorous(B_Q: np.ndarray, wt_all: np.ndarray, P: int, nq: int, m_pan: int) -> tuple[float, float]:
    """
    Certify G_rig := max_e ||B_{Q,e}^T D_e B_{Q,e} - I_{m_pan}||_1^up via outward-rounded
    Rump interval matmul (B_Q_rad = |B_Q|*1e-14, wt_rad = |wt|*1e-14).
    Returns (G_rig, proj_norm_ub = sqrt(1 + G_rig) >= ||proj_W D^{-1/2}||_2).
    """
    from certify_part2_unconditional_morse0 import rump_interval_matmul_rad

    G_rig = 0.0
    I_m = np.eye(m_pan, dtype=np.float64)
    for e in range(P):
        sl = slice(e * nq, (e + 1) * nq)
        col = slice(e * m_pan, (e + 1) * m_pan)
        Be = B_Q[sl, col]
        we = wt_all[sl]
        Be_r = np.abs(Be) * 1e-14
        # (B_e^T * we) @ B_e
        A = Be.T * we[None, :]
        A_r = np.abs(A) * 3e-14
        G_mid, G_rad = rump_interval_matmul_rad(A, A_r, Be, Be_r)
        E_ub = np.abs(G_mid - I_m) + G_rad + _EPS * np.abs(G_mid)
        # 1-norm of symmetric matrix upper bounds spectral norm!
        norm1_e = float(np.max(np.sum(E_ub, axis=0)))
        norm1_e = math.nextafter(norm1_e * (1.0 + 4.0 * m_pan * _EPS), math.inf)
        if norm1_e > G_rig:
            G_rig = norm1_e
    assert G_rig < 1e-11, f"Certified Gram error G_rig too large: {G_rig:.3e}"
    proj_norm_ub = math.nextafter(math.sqrt(math.nextafter(1.0 + G_rig, math.inf)), math.inf)
    return G_rig, proj_norm_ub


# ---------------------------------------------------------------------------
# 3. Main Certified B1 Truncation Engine
# ---------------------------------------------------------------------------

def certify_b1_truncation_v8(
    ivp_ref: dict,
    gb_ref: dict,
    prof_ref: dict,
    sys_d: dict,
    rho_gl: float = 1.25,
    rho_u: float = 1.25,
    n_arcs_krawczyk: int = 16,
    M_arc_lemmaI: int = 128,
    verbose: bool = True,
) -> dict:
    """
    Compute ALL certified B1 quadrature, interpolation, projection, and surrogate error bounds
    for Stage B at p = 24, matching DESIGN_v8_stageB.md §§1-2 & §5.
    """
    t0 = time.time()
    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = 45
    iv.dps = 40

    # 0. Verify all closed-form Bernstein constants outward in 40-digit iv
    rho_iv = iv.mpf(str(rho_gl))
    _e9p = iv.exp(9 * iv.pi / 80)
    _em9p = iv.exp(-9 * iv.pi / 80)
    E_9PI80 = float(math.nextafter(float(_e9p.b), math.inf))
    COSH_9PI80 = float(math.nextafter(float(((_e9p + _em9p) / 2).b), math.inf))
    SINH_9PI80 = float(math.nextafter(float(((_e9p - _em9p) / 2).b), math.inf))
    assert E_9PI80 <= 1.4239422
    nq = int(sys_d["nq"])
    nq_u = int(sys_d["nq_u"])
    nq_sub = int(sys_d["nq_sub"])
    p_deg = int(sys_d["p_deg"])
    P = int(sys_d["P"])
    m_pan = p_deg + 1
    N = P * m_pan
    Q = P * nq

    FAC_I = float(math.nextafter(float((4 * iv.sqrt(2) / ((rho_iv - 1) * (rho_iv ** (nq - 1)))).b), math.inf))
    FAC_Q134 = float(math.nextafter(float((8 / ((rho_iv - 1) * (rho_iv ** (2 * nq - 1)))).b), math.inf))
    FAC_Q2 = float(math.nextafter(float((8 / ((rho_iv - 1) * (rho_iv ** (2 * nq_u - 1)))).b), math.inf))
    FAC_V2 = float(math.nextafter(float((4 / ((rho_iv - 1) * (rho_iv ** (2 * nq_sub - 1)))).b), math.inf))
    assert FAC_I <= 2.360e-9 and FAC_Q134 <= 2.785e-19 and FAC_Q2 <= 9.894e-18 and FAC_V2 <= 1.758e-16

    tau_breaks = np.asarray(sys_d["tau_breaks"], dtype=np.float64)
    x_breaks = np.asarray(sys_d["x_breaks"], dtype=np.float64)
    h_pan = np.asarray(sys_d["h_pan"], dtype=np.float64)
    tau_all = np.asarray(sys_d["tau_all"], dtype=np.float64)
    x_all = np.asarray(sys_d["x_all"], dtype=np.float64)
    wt_all = np.asarray(sys_d["wt_all"], dtype=np.float64)
    B_Q = sys_d["B_Q"]
    row1, row2, row3, row4 = sys_d["row1"], sys_d["row2"], sys_d["row3"], sys_d["row4"]
    col_b = sys_d["col_b"]
    v0_a = sys_d["v0_a"]
    beta_w = 1.24
    tct = float(prof_ref["tct"])
    pref = float(prof_ref["pref"])
    gap0_lb = float(gb_ref["gap0_lb"])
    prof_rad = max(1e-13, float(sys_d.get("prof_rel_rad", 1e-13)))

    # Map each tau-panel e to its unique home profile panel m in {0..4}
    edges_f = [0.0, 0.05, 0.25, 1.0, 4.0, math.inf]
    panel_m = np.zeros(P, dtype=np.int32)
    for e in range(P):
        xm = 0.5 * (float(x_breaks[e]) + float(x_breaks[e + 1]))
        m_found = 4
        for m in range(4):
            if xm <= edges_f[m + 1] + 1e-12:
                m_found = m
                break
        panel_m[e] = m_found

    # 1. Certified block-spectral Gram error G_rig
    G_rig, proj_norm_ub = certify_gram_rigorous(B_Q, wt_all, P, nq, m_pan)

    # 2. Certified analytic-surrogate sliver bound eps_B (D5 §5.2 & §7.2(iv))
    #    Check exact max_j |tau_junc_f64[j] - tau_ref_iv(x_j)| in 40-digit iv!
    iv.dps = 40
    mp.dps = 50
    ivp_mid = dict(ivp_ref)
    if ivp_ref.get("is_c3_zref"):
        for k_s, k_m in (("p_iv", "p_bar_iv"), ("beta_inf_iv", "beta_bar_iv"), ("lam0_iv", "lam0_bar_iv"),
                         ("tcl_iv", "tcl_bar_iv"), ("tct_iv", "tct_bar_iv"), ("pref_iv", "pref_bar_iv")):
            ivp_mid[k_s] = ivp_ref[k_m]
    delta_s_ub = 0.0
    delta_s_by_join = []
    junc_xs = [iv.mpf(1) / 20, iv.mpf(1) / 4, iv.mpf(1), iv.mpf(4)]
    for j_idx, xj_iv in enumerate(junc_xs):
        th0_j = aib.eval_panel_finite_iv(ivp_mid, j_idx, xj_iv)[0]
        tau_j_iv = iv.log(th0_j) / ivp_mid["tct_iv"]
        # Find matching breakpoint in tau_breaks
        idx_b = int(np.argmin(np.abs(tau_breaks - float(tau_j_iv.mid))))
        ds_j = _mp_up(abs(iv.mpf(float(tau_breaks[idx_b])) - tau_j_iv).b)
        delta_s_by_join.append(ds_j)
        delta_s_ub = max(delta_s_ub, ds_j)
    assert delta_s_ub < 1e-12, f"tau_breaks does not pin z_ref joins closely: delta_s={delta_s_ub:.3e}"
    # Evaluate certified 40-digit mpmath.iv branch differences (m=j vs m=j+1) on each sliver X_j = [x_j - dx_j, x_j + dx_j];
    # combined with the certified 69-panel Krawczyk cover below to form eps_B_ub with zero hardcoded constants.
    bw_iv = iv.mpf("1.24")
    abs_pref_iv = abs(ivp_mid["pref_iv"])
    ivp_p4 = dict(ivp_mid)
    ivp_p4["edges_iv"] = [iv.mpf(0)] * 5
    sliver_data = []
    for j_idx, xj_iv in enumerate(junc_xs):
        ds_iv = iv.mpf(delta_s_by_join[j_idx])
        probe_dx = iv.mpf("1e-10")
        x_probe = iv.mpf([(xj_iv - probe_dx).a, (xj_iv + probe_dx).b])
        vL_p = aib.eval_panel_finite_iv(ivp_mid, j_idx, x_probe)[4]
        vR_p = aib.eval_panel_finite_iv(ivp_mid, j_idx + 1, x_probe)[4] if j_idx < 3 else aib.eval_point_iv(ivp_p4, x_probe)[4]
        v_max_iv = iv.mpf(max(vL_p.b, vR_p.b))
        dx_iv = v_max_iv * ds_iv
        assert dx_iv.b < probe_dx.a, f"Join sliver {j_idx} dx={float(dx_iv.b):.3e} exceeds probe_dx"
        xs = iv.mpf([(xj_iv - dx_iv).a, (xj_iv + dx_iv).b])
        thL = aib.eval_panel_finite_iv(ivp_mid, j_idx, xs)
        thR = aib.eval_panel_finite_iv(ivp_mid, j_idx + 1, xs) if j_idx < 3 else aib.eval_point_iv(ivp_p4, xs)
        v_min_j = _mp_dn(min(thL[4].a, thR[4].a))
        assert v_min_j > 0.0
        inv_r_s = 1 / (1 + xs * xs)
        D2_L = iv.mpf("1.5") * thL[5] - bw_iv * xs * thL[4] * inv_r_s
        D2_R = iv.mpf("1.5") * thR[5] - bw_iv * xs * thR[4] * inv_r_s
        dD2_j = _mp_up(abs(D2_L - D2_R).b)
        w2h_s = (1 + xs * xs) ** (bw_iv / 2)
        sv_L, sv_R = iv.sqrt(thL[4]), iv.sqrt(thR[4])
        drows_j = [
            _mp_up(abs(sv_L * w2h_s * thL[6] - sv_R * w2h_s * thR[6]).b),
            _mp_up((abs(sv_L * w2h_s * thL[1] - sv_R * w2h_s * thR[1]) * abs_pref_iv).b),
            _mp_up((abs(sv_L * w2h_s * thL[2] - sv_R * w2h_s * thR[2]) * 2 * abs_pref_iv).b),
            _mp_up((abs(sv_L * w2h_s * thL[3] - sv_R * w2h_s * thR[3]) * abs_pref_iv).b),
        ]
        row_B_j = [
            _mp_up(max(abs(sv_L * w2h_s * thL[6]).b, abs(sv_R * w2h_s * thR[6]).b)),
            _mp_up(max((abs(sv_L * w2h_s * thL[1]) * abs_pref_iv).b, (abs(sv_R * w2h_s * thR[1]) * abs_pref_iv).b)),
            _mp_up(max((abs(sv_L * w2h_s * thL[2]) * 2 * abs_pref_iv).b, (abs(sv_R * w2h_s * thR[2]) * 2 * abs_pref_iv).b)),
            _mp_up(max((abs(sv_L * w2h_s * thL[3]) * abs_pref_iv).b, (abs(sv_R * w2h_s * thR[3]) * abs_pref_iv).b)),
        ]
        b_L_iv, b_R_iv = sv_L / w2h_s, sv_R / w2h_s
        db_j = _mp_up(abs(b_L_iv - b_R_iv).b)
        b_ref_j = _mp_up(max(abs(b_L_iv).b, abs(b_R_iv).b))
        # Exact coordinate-shift bound |x_ref(tau) - x_B(tau)| <= ds_j * sup_{x1,x2 in xs} |v_L(x1) - v_R(x2)|
        eta_j = _mp_up((abs(thL[4] - thR[4]) * ds_iv).b)
        sliver_data.append({
            "x_lo": _mp_dn(xs.a), "x_hi": _mp_up(xs.b), "ds": delta_s_by_join[j_idx], "dx": _mp_up(dx_iv.b),
            "v_min": v_min_j, "dD2": dD2_j, "drows": drows_j, "row_B": row_B_j,
            "db": db_j, "b_ref": b_ref_j, "eta": eta_j,
        })

    # 3. Anchored & Glued Krawczyk Cover on E_{5/4} (mpmath.iv.mpc, 16 arcs/panel + overlap glue check)
    mp.dps = 22
    iv.dps = 18
    a_el = iv.mpf(0.5 * (rho_gl + 1.0 / rho_gl))
    b_el = iv.mpf(0.5 * (rho_gl - 1.0 / rho_gl))

    lx_re_lo = np.zeros(P)
    lx_re_hi = np.zeros(P)
    lx_im_hi = np.zeros(P)
    psi_re_lo = np.full(P, 1e9)
    psi_re_hi = np.full(P, -1e9)
    psi_p_im_hi = np.zeros(P)
    col_b_ub = np.zeros(P)
    v_min_e = np.full(P, np.inf)
    row_ub_e = np.zeros((P, 4), dtype=np.float64)
    krawczyk_arcs_verified = 0
    krawczyk_glues_verified = 0

    for e in range(P):
        m = int(panel_m[e])
        he = iv.mpf(0.5 * float(h_pan[e]))
        mid = iv.mpf(0.5 * float(tau_breaks[e] + tau_breaks[e + 1]))
        lx_prev = complex(math.log(max(1e-30, float(x_breaks[e + 1]))), 0.0)
        r_lo_e, r_hi_e, i_hi_e = 1e9, -1e9, 0.0
        arc_boxes_e = []

        def _cert_arc(p0: float, p1: float, lx_init: complex, depth: int = 0):
            nonlocal r_lo_e, r_hi_e, i_hi_e, krawczyk_arcs_verified
            phi_iv = iv.mpf([p0, p1])
            t_b = iv.mpc(a_el * iv.cos(phi_iv), b_el * iv.sin(phi_iv))
            sig_b = mid + he * (-iv.cos((iv.pi / 2) * (1 + t_b)))
            ok, K_box, dFB = aib._krawczyk_invert_tau_mpc(ivp_mid, m, sig_b, lx_init)
            if ok:
                r_lo_e = min(r_lo_e, _mp_dn(K_box.real.a))
                r_hi_e = max(r_hi_e, _mp_up(K_box.real.b))
                i_hi_e = max(i_hi_e, _mp_up(abs(K_box.imag.a)), _mp_up(abs(K_box.imag.b)))
                krawczyk_arcs_verified += 1
                arc_boxes_e.append((p0, p1, sig_b, K_box))
                return complex(float(K_box.real.mid), float(K_box.imag.mid))
            assert depth < 5, f"Krawczyk failed on e={e} (m={m}) [{p0:.4f},{p1:.4f}]"
            pm = 0.5 * (p0 + p1)
            lm = _cert_arc(p0, pm, lx_init, depth + 1)
            return _cert_arc(pm, p1, lm, depth + 1)

        for k in range(n_arcs_krawczyk):
            lx_prev = _cert_arc(k * math.pi / n_arcs_krawczyk, (k + 1) * math.pi / n_arcs_krawczyk, lx_prev, 0)

        # Anchor check at real endpoints phi = 0 and phi = pi (Im(sig) = 0 => unique real branch straddles Im(lx) = 0):
        assert arc_boxes_e[0][3].imag.a <= 0 and arc_boxes_e[0][3].imag.b >= 0, f"Krawczyk phi=0 anchor failed on e={e}"
        assert arc_boxes_e[-1][3].imag.a <= 0 and arc_boxes_e[-1][3].imag.b >= 0, f"Krawczyk phi=pi anchor failed on e={e}"
        # Glue adjacent arc boxes on their shared endpoint phi = p_shared:
        for k_a in range(len(arc_boxes_e) - 1):
            _, p_shared, _, Kb1 = arc_boxes_e[k_a]
            _, _, _, Kb2 = arc_boxes_e[k_a + 1]
            # Verify boxes overlap in lx (uniqueness in K_box guarantees shared branch!)
            ov_re = min(Kb1.real.b, Kb2.real.b) >= max(Kb1.real.a, Kb2.real.a)
            ov_im = min(Kb1.imag.b, Kb2.imag.b) >= max(Kb1.imag.a, Kb2.imag.a)
            if not (ov_re and ov_im):
                # Explicitly glue via Krawczyk at shared point p_shared and verify K_sh overlaps both Kb1 and Kb2
                t_sh = iv.mpc(a_el * iv.cos(iv.mpf(p_shared)), b_el * iv.sin(iv.mpf(p_shared)))
                sig_sh = mid + he * (-iv.cos((iv.pi / 2) * (1 + t_sh)))
                lx_mid_sh = complex(0.5 * (float(Kb1.real.mid) + float(Kb2.real.mid)), 0.5 * (float(Kb1.imag.mid) + float(Kb2.imag.mid)))
                ok_g, K_sh, _ = aib._krawczyk_invert_tau_mpc(ivp_mid, m, sig_sh, lx_mid_sh)
                assert ok_g, f"Krawczyk glue failed on panel e={e} at phi={p_shared}"
                ov1 = min(K_sh.real.b, Kb1.real.b) >= max(K_sh.real.a, Kb1.real.a) and min(K_sh.imag.b, Kb1.imag.b) >= max(K_sh.imag.a, Kb1.imag.a)
                ov2 = min(K_sh.real.b, Kb2.real.b) >= max(K_sh.real.a, Kb2.real.a) and min(K_sh.imag.b, Kb2.imag.b) >= max(K_sh.imag.a, Kb2.imag.a)
                assert ov1 and ov2, f"Krawczyk glue box does not bridge Kb1 and Kb2 on e={e} at phi={p_shared}"
            krawczyk_glues_verified += 1

        assert i_hi_e < 1.35, f"Im(lx) too large on e={e}: {i_hi_e}"
        lx_re_lo[e] = r_lo_e
        lx_re_hi[e] = r_hi_e
        lx_im_hi[e] = i_hi_e

        # Enclose |col_b(x)|, |row_k(x)|, Re(v), and Re(psi(tau)) over the Krawczyk cover of panel e using CBox!
        # By Schwarz reflection symmetry, |col_b(conj(x))| = |col_b(x)| and Re(psi(conj(tau))) = Re(psi(tau)),
        # so the upper-half Krawczyk arc cover Kb covers the entire symmetric ellipse dE_{5/4}!
        for _, _, sig_b, Kb in arc_boxes_e:
            lx_cb = CBox(_mp_dn(Kb.real.a), _mp_up(Kb.real.b), _mp_dn(Kb.imag.a), _mp_up(Kb.imag.b))
            x_cb = lx_cb.exp()
            _, th1_cb, th2_cb, th3_cb, v_cb, v1_cb, v2_cb = _cbox_eval_branch(prof_ref, m, x_cb, prof_rad)
            assert np.all(v_cb.rl > 0.0), f"Re(v) <= 0 on Krawczyk cover e={e}"
            v_min_e[e] = min(v_min_e[e], float(v_cb.rl))
            w2_cb = _cbox_w2_half(x_cb, 0.5 * beta_w)
            sv_cb = v_cb.sqrt_rhp()
            cb_ub_arc = float((sv_cb / w2_cb).abs_ub())
            if cb_ub_arc > col_b_ub[e]:
                col_b_ub[e] = cb_ub_arc
            for k_r, r_cb in enumerate((
                sv_cb * w2_cb * v2_cb,
                sv_cb * w2_cb * th1_cb * (-pref),
                sv_cb * w2_cb * th2_cb * (2.0 * pref),
                sv_cb * w2_cb * th3_cb * pref,
            )):
                rk_u = float(r_cb.abs_ub())
                if rk_u > row_ub_e[e, k_r]:
                    row_ub_e[e, k_r] = rk_u
            # Enclose |Im(psi'(tau))| = |Im(-1.5*v'(x) + beta_w * (x*v(x))/(1+x^2))| on Krawczyk cover:
            if m == 4:
                # Cancellation-free on Panel 4: v1 = tct*(inv_D - L1_D*inv_D^2), x*v/(1+x^2) = tct*s_rat*inv_D
                # => psi'(tau) = tct * ((beta_w * s_rat - 1.5) * inv_D + 1.5 * L1_D * inv_D^2)
                p_p4 = prof_ref["p"]
                beta_p4 = prof_ref["beta_inf"]
                dc_p4 = prof_ref["d_panels"][4]
                inv_x_cb = x_cb.inv()
                inv_x2_cb = inv_x_cb.square()
                one_p_cb = CBox.real(1.0) + inv_x2_cb
                log_r_p4 = x_cb.log_rhp() * 2.0 + one_p_cb.log_rhp()
                y_p4 = ((log_r_p4 - _LOG17_BOX) * (-beta_p4)).exp()
                u_p4 = y_p4 * 2.0 - 1.0
                g0_p4 = _cbox_cheb_eval(dc_p4[0], u_p4, prof_rad)
                g1_p4 = _cbox_cheb_eval(dc_p4[1], u_p4, prof_rad)
                g2_p4 = _cbox_cheb_eval(dc_p4[2], u_p4, prof_rad)
                inv_r_p4 = inv_x2_cb * one_p_cb.inv()
                s_rat_p4 = CBox.real(1.0) - inv_r_p4
                inv_g0_p4 = g0_p4.inv()
                qg1_p4 = g1_p4 * inv_g0_p4
                qg2_p4 = g2_p4 * inv_g0_p4
                w0_p4 = y_p4 * qg1_p4
                w1_p4 = y_p4 * (qg1_p4 + y_p4 * (qg2_p4 - qg1_p4.square()))
                D_p4 = (CBox.real(1.0 - p_p4) + inv_r_p4 * p_p4) - (s_rat_p4 * w0_p4) * (2.0 * beta_p4)
                s_eta_p4 = s_rat_p4 * inv_r_p4
                L1_sw_p4 = (s_eta_p4 * w0_p4) * 2.0 - (s_rat_p4.square() * w1_p4) * (2.0 * beta_p4)
                L1_D_p4 = (s_eta_p4 * (-2.0 * p_p4)) - L1_sw_p4 * (2.0 * beta_p4)
                inv_D_p4 = D_p4.inv()
                psi_p_cb = ((s_rat_p4 * beta_w - 1.5) * inv_D_p4 + (L1_D_p4 * inv_D_p4.square()) * 1.5) * tct
            else:
                xv_or = (x_cb * v_cb) * (CBox.real(1.0) + x_cb.square()).inv()
                psi_p_cb = (v1_cb * (-1.5)) + xv_or * beta_w
            im_pp = max(abs(float(psi_p_cb.il)), abs(float(psi_p_cb.ih)))
            if im_pp > psi_p_im_hi[e]:
                psi_p_im_hi[e] = im_pp
            # Re(psi(tau)) = tct*Re(tau) - 1.5*log|v| + (beta_w/2)*Re(log(1+x^2))
            v_abs_l, v_abs_h = v_cb.abs_iv()
            log_r_cb = _cbox_log1p_x2(x_cb)
            t1_lo = _dn(_dn(tct * _mp_dn(sig_b.real.a)) - _up(1.5 * _libm_up(np.log(v_abs_h))))
            pr_lo = float(_dn(t1_lo + _dn(_dn(0.5 * beta_w) * float(log_r_cb.rl))))
            t1_hi = _up(_up(tct * _mp_up(sig_b.real.b)) - _dn(1.5 * _libm_dn(np.log(v_abs_l))))
            pr_hi = float(_up(t1_hi + _up(_up(0.5 * beta_w) * float(log_r_cb.rh))))
            psi_re_lo[e] = min(psi_re_lo[e], pr_lo)
            psi_re_hi[e] = max(psi_re_hi[e], pr_hi)

    # Certified analytic-surrogate sliver bound eps_B_ub from sliver_data + 69-panel Krawczyk cover (zero magic constants!)
    iv.dps = 40
    mp.dps = 50
    def _iv_kernel_pair_ub(xa_r: float, xb_r: float, ya_c: float, yb_c: float, h_c: float, v_min_c: float):
        """
        Certified upper bounds on int_{I_c} {I_1(x,y), |K_odd(x,y)|, |J_3(x,y)|, |J_4(x,y)|} dsigma
        for x in [xa_r, xb_r], y in [ya_c, yb_c] (|I_c| = h_c, v >= v_min_c on I_c).
        Uses exact cancellation-free separated-panel bounds and J_4(x,y) <= (16/3)*min(x,y)*sqrt(x+y).
        """
        h_iv = iv.mpf(h_c)
        xa_i, xb_i = iv.mpf(xa_r), iv.mpf(xb_r)
        ya_i, yb_i = iv.mpf(ya_c), iv.mpf(yb_c)
        sum_lo = xa_i + ya_i
        sum_hi = xb_i + yb_i
        sp_lo = iv.sqrt(sum_lo)
        sp_hi = iv.sqrt(sum_hi)
        xm_hi = iv.mpf(min(xb_r, yb_c))
        # I_1(x, y) = 1_{y > x} is identically 0 when yb_c <= xa_r
        i_1 = iv.mpf(0) if yb_c <= xa_r else h_iv
        # |K_odd(x, y)|: use separated algebraic bound whenever intervals are disjoint; singular bound only if overlapping
        if ya_c > xb_r:
            dist = ya_i - xb_i
            sm_lo = iv.sqrt(dist)
            k_sep = min(
                (1 / sm_lo + 1 / sp_lo).b,
                ((2 * xm_hi) / (sm_lo * sp_lo * (sp_lo + sm_lo))).b,
            )
            i_kodd = iv.mpf(k_sep) * h_iv
        elif xa_r > yb_c:
            dist = xa_i - yb_i
            sm_lo = iv.sqrt(dist)
            k_sep = min(
                (1 / sm_lo + 1 / sp_lo).b,
                ((2 * xm_hi) / (sm_lo * sp_lo * (sp_lo + sm_lo))).b,
            )
            i_kodd = iv.mpf(k_sep) * h_iv
        else:
            dx_c = iv.mpf(max(0.0, yb_c - ya_c))
            i_kodd = (2 * iv.sqrt(2 * dx_c)) / iv.mpf(v_min_c) + h_iv / sp_lo
        # |J_3(x, y)|: 4*y/(S+D) <= 4*yb/sp_lo when y <= x, else <= 4*sp_hi
        if yb_c <= xa_r:
            i_j3 = (4 * yb_i / sp_lo) * h_iv
        else:
            i_j3 = (4 * sp_hi) * h_iv
        # |J_4(x, y)| = (8/3)*min(x,y)*(S^2+SD+D^2)/(S+D) <= (8/3)*min(x,y)*(S+D) <= (16/3)*min(x,y)*sqrt(x+y)
        i_j4 = (iv.mpf(16) / 3) * xm_hi * sp_hi * h_iv
        return i_1, i_kodd, i_j3, i_j4

    # Certified panel endpoint enclosures & reference-branch padding in 40-digit iv:
    # apply join-sliver dx_j / db_j / drows_j ONLY on panels touching join j (outside join slivers,
    # z_ref and z_B are identical, and left-tail panels x ~ 1e-18 keep strictly relative 1e-12 padding!).
    xb_lo_pad = []
    xb_hi_pad = []
    b_ref_ub = []
    row_ref_ub = np.zeros((P, 4), dtype=np.float64)
    for e in range(P):
        xl_e, xh_e = float(x_breaks[e]), float(x_breaks[e + 1])
        sliv_touch_lo = [sd for sd in sliver_data if abs(xl_e - 0.5 * (sd["x_lo"] + sd["x_hi"])) < 1e-6]
        sliv_touch_hi = [sd for sd in sliver_data if abs(xh_e - 0.5 * (sd["x_lo"] + sd["x_hi"])) < 1e-6]
        sliv_touch = sliv_touch_lo + sliv_touch_hi
        xb_lo_pad.append(_dn(_dn(xl_e * (1.0 - 1e-12)) - sum(sd["dx"] for sd in sliv_touch_lo)))
        xb_hi_pad.append(_up(_up(xh_e * (1.0 + 1e-12)) + sum(sd["dx"] for sd in sliv_touch_hi)))
        assert xb_lo_pad[-1] > 0.0 and xb_hi_pad[-1] > xb_lo_pad[-1]
        b_ref_ub.append(_up(float(col_b_ub[e]) + sum(sd["db"] for sd in sliv_touch)))
        for k in range(4):
            row_ref_ub[e, k] = _up(float(row_ub_e[e, k]) + sum(sd["drows"][k] for sd in sliv_touch))

    def _iv_kernel_diff_ub(xa_r: float, xb_r: float, ya_c: float, yb_c: float, h_c: float, v_min_c: float, eta: float):
        """
        Certified upper bounds on int_{I_c} |kappa_k(x1, y) - kappa_k(x2, y)| dsigma for x1, x2 in [xa_r, xb_r]
        with |x1 - x2| <= eta and y in [ya_c, yb_c] (|I_c| = h_c, v >= v_min_c):
          - I_1: eta / v_min_c if overlapping, else 0;
          - K_odd: 0.5*eta*(dist^{-3/2} + (xa+ya)^{-3/2})*h if disjoint, else 17*sqrt(eta)/v_min_c + 0.5*eta*h*(xa+ya)^{-3/2};
          - J_3: 5*sqrt(eta)*h everywhere (2*(1+sqrt(2)) < 5);
          - J_4: 4*eta*sqrt(xb + yb)*h everywhere (|d J_4/dx| <= 4*sqrt(x+y)).
        All 4 bounds are symmetric under swapping the shifted variable (x <-> y).
        """
        h_iv = iv.mpf(h_c)
        eta_iv = iv.mpf(eta)
        sum_lo = iv.mpf(xa_r) + iv.mpf(ya_c)
        sum_hi = iv.mpf(xb_r) + iv.mpf(yb_c)
        s_term = iv.mpf("0.5") * eta_iv * h_iv / (sum_lo * iv.sqrt(sum_lo))
        if ya_c > xb_r:
            dist = iv.mpf(ya_c) - iv.mpf(xb_r)
            di1 = iv.mpf(0)
            dk_odd = iv.mpf("0.5") * eta_iv * h_iv / (dist * iv.sqrt(dist)) + s_term
        elif xa_r > yb_c:
            dist = iv.mpf(xa_r) - iv.mpf(yb_c)
            di1 = iv.mpf(0)
            dk_odd = iv.mpf("0.5") * eta_iv * h_iv / (dist * iv.sqrt(dist)) + s_term
        else:
            # 2*eta/v_min covers both fixed-(x1,x2) varying-y (len <= eta) and fixed-y varying-tau (|u(tau)-y| <= eta => len <= 2*eta)
            di1 = (2 * eta_iv) / iv.mpf(v_min_c)
            dk_odd = (17 * iv.sqrt(eta_iv)) / iv.mpf(v_min_c) + s_term
        dj3 = 5 * iv.sqrt(eta_iv) * h_iv
        dj4 = 4 * eta_iv * iv.sqrt(sum_hi) * h_iv
        return di1, dk_odd, dj3, dj4

    # 1) Certified 69-panel Schur bound on ||chi_I K_ref chi_I||_{L^2(I) -> L^2(I)}
    K_row_sum_max = iv.mpf(0)
    K_col_sum_max = iv.mpf(0)
    for e in range(P):
        rs_e = iv.mpf(0)
        for ep in range(P):
            i1_i, ik_i, ij3_i, ij4_i = _iv_kernel_pair_ub(
                xb_lo_pad[e], xb_hi_pad[e], xb_lo_pad[ep], xb_hi_pad[ep],
                float(h_pan[ep]), float(v_min_e[ep]),
            )
            rs_e += (
                iv.mpf(row_ref_ub[e, 0]) * i1_i + iv.mpf(row_ref_ub[e, 1]) * ik_i
                + iv.mpf(row_ref_ub[e, 2]) * ij3_i + iv.mpf(row_ref_ub[e, 3]) * ij4_i
            ) * iv.mpf(b_ref_ub[ep])
        if rs_e.b > K_row_sum_max.b:
            K_row_sum_max = iv.mpf(rs_e.b)
    for ep in range(P):
        cs_ep = iv.mpf(0)
        for e in range(P):
            i1_i, ik_i, ij3_i, ij4_i = _iv_kernel_pair_ub(
                xb_lo_pad[ep], xb_hi_pad[ep], xb_lo_pad[e], xb_hi_pad[e],
                float(h_pan[e]), float(v_min_e[e]),
            )
            i1_col = iv.mpf(0) if xb_hi_pad[ep] <= xb_lo_pad[e] else iv.mpf(float(h_pan[e]))
            if xb_hi_pad[ep] <= xb_lo_pad[e]:
                ij3_col = (4 * iv.mpf(xb_hi_pad[ep]) / iv.sqrt(iv.mpf(xb_lo_pad[e]) + iv.mpf(xb_lo_pad[ep]))) * iv.mpf(float(h_pan[e]))
            else:
                ij3_col = (4 * iv.sqrt(iv.mpf(xb_hi_pad[e]) + iv.mpf(xb_hi_pad[ep]))) * iv.mpf(float(h_pan[e]))
            cs_ep += (
                iv.mpf(row_ref_ub[e, 0]) * i1_col + iv.mpf(row_ref_ub[e, 1]) * ik_i
                + iv.mpf(row_ref_ub[e, 2]) * ij3_col + iv.mpf(row_ref_ub[e, 3]) * ij4_i
            )
        cs_ep *= iv.mpf(b_ref_ub[ep])
        if cs_ep.b > K_col_sum_max.b:
            K_col_sum_max = iv.mpf(cs_ep.b)
    K_ref_I_schur_iv = iv.sqrt(K_row_sum_max * K_col_sum_max)

    # Certified ||F_2 P||_op <= ||U_sm||_{L^2(R)} * max(D_shift) * ||V_sm||_{L^2(R)} (since ||P|| <= 1):
    # Each Gaussian g_k(tau) = exp(-0.5*((tau - c_k)/sig_g)^2) has ||g_k||_{L^2(R)} = (pi*sig_g^2)^{1/4}!
    g_l2_iv = (iv.pi * (iv.mpf("1.5") ** 2)) ** (iv.mpf(1) / 4)
    U_sm_l2_sq = iv.mpf(0)
    V_sm_l2_sq = iv.mpf(0)
    for r_idx in range(2):
        u_r = sum((iv.mpf(abs(float(c))) for c in sys_d["C_u"][:, r_idx]), iv.mpf(0)) * g_l2_iv
        v_r = sum((iv.mpf(abs(float(c))) for c in sys_d["C_v"][:, r_idx]), iv.mpf(0)) * g_l2_iv
        U_sm_l2_sq += u_r * u_r
        V_sm_l2_sq += v_r * v_r
    F2_I_op_iv = iv.sqrt(U_sm_l2_sq) * iv.mpf("1.5") * iv.sqrt(V_sm_l2_sq)

    # 2) Certified 3-term telescope on K_ref - K_B:
    #      (1) (r_ref - r_B) * kappa(x_ref, y_ref) * b_ref                 (tau in S)
    #      (2a) r_B * (kappa(x_ref, y_ref) - kappa(x_B, y_ref)) * b_ref    (tau in S, |x_ref - x_B| <= eta_j)
    #      (2b) r_B * (kappa(x_B, y_ref) - kappa(x_B, y_B)) * b_ref        (sigma in S, |y_ref - y_B| <= eta_j)
    #      (3) r_B * kappa(x_B, y_B) * (b_ref - b_B)                       (sigma in S)
    #    Plus R_ref - R_B = -R_ref (Delta D2 chi_S) R_B:
    #      ||R_ref - R_B||_{2->2} <= sqrt(sum_j dD2_j^2 * ds_j) / (gap0 * sqrt(2*gap0_B))!
    dD2_max_iv = iv.mpf(max(sd["dD2"] for sd in sliver_data))
    gap0_iv = iv.mpf(gap0_lb)
    gap0_B_iv = gap0_iv - dD2_max_iv
    assert gap0_B_iv.a > 0.05, f"gap0_B collapsed: {float(gap0_B_iv.a)}"
    dD2_l2_sq_iv = sum(((iv.mpf(sd["dD2"]) ** 2) * iv.mpf(sd["ds"]) for sd in sliver_data), iv.mpf(0))
    dR_term_iv = (iv.sqrt(dD2_l2_sq_iv) / (gap0_iv * iv.sqrt(2 * gap0_B_iv))) * (K_ref_I_schur_iv + F2_I_op_iv)

    # Term (1): (r_ref - r_B) * kappa(x_ref, y_ref) * b_ref
    row_sliv_r = iv.mpf(0)
    for sd in sliver_data:
        rs_j = iv.mpf(0)
        for ep in range(P):
            i1_i, ik_i, ij3_i, ij4_i = _iv_kernel_pair_ub(
                sd["x_lo"], sd["x_hi"], xb_lo_pad[ep], xb_hi_pad[ep],
                float(h_pan[ep]), float(v_min_e[ep]),
            )
            rs_j += (
                iv.mpf(sd["drows"][0]) * i1_i + iv.mpf(sd["drows"][1]) * ik_i
                + iv.mpf(sd["drows"][2]) * ij3_i + iv.mpf(sd["drows"][3]) * ij4_i
            ) * iv.mpf(b_ref_ub[ep])
        if rs_j.b > row_sliv_r.b:
            row_sliv_r = iv.mpf(rs_j.b)
    row_sliv_c = iv.mpf(0)
    for ep in range(P):
        cs_ep = iv.mpf(0)
        for sd in sliver_data:
            _, ik_s, _, ij4_s = _iv_kernel_pair_ub(
                xb_lo_pad[ep], xb_hi_pad[ep], sd["x_lo"], sd["x_hi"],
                sd["ds"], sd["v_min"],
            )
            ds_i = iv.mpf(sd["ds"])
            i1_s = iv.mpf(0) if xb_hi_pad[ep] <= sd["x_lo"] else ds_i
            if xb_hi_pad[ep] <= sd["x_lo"]:
                ij3_s = (4 * iv.mpf(xb_hi_pad[ep]) / iv.sqrt(iv.mpf(sd["x_lo"]) + iv.mpf(xb_lo_pad[ep]))) * ds_i
            else:
                ij3_s = (4 * iv.sqrt(iv.mpf(sd["x_hi"]) + iv.mpf(xb_hi_pad[ep]))) * ds_i
            cs_ep += (
                iv.mpf(sd["drows"][0]) * i1_s + iv.mpf(sd["drows"][1]) * ik_s
                + iv.mpf(sd["drows"][2]) * ij3_s + iv.mpf(sd["drows"][3]) * ij4_s
            )
        cs_ep *= iv.mpf(b_ref_ub[ep])
        if cs_ep.b > row_sliv_c.b:
            row_sliv_c = iv.mpf(cs_ep.b)
    dK_row_sliv_iv = iv.sqrt(row_sliv_r * row_sliv_c)

    # Term (2a): r_B * (kappa(x_ref, y_ref) - kappa(x_B, y_ref)) * b_ref (tau in S, |x_ref - x_B| <= eta_j)
    coord_row_r = iv.mpf(0)
    for sd in sliver_data:
        rs_j = iv.mpf(0)
        for ep in range(P):
            di1, dko, dj3, dj4 = _iv_kernel_diff_ub(
                sd["x_lo"], sd["x_hi"], xb_lo_pad[ep], xb_hi_pad[ep],
                float(h_pan[ep]), float(v_min_e[ep]), sd["eta"],
            )
            rs_j += (
                iv.mpf(sd["row_B"][0]) * di1 + iv.mpf(sd["row_B"][1]) * dko
                + iv.mpf(sd["row_B"][2]) * dj3 + iv.mpf(sd["row_B"][3]) * dj4
            ) * iv.mpf(b_ref_ub[ep])
        if rs_j.b > coord_row_r.b:
            coord_row_r = iv.mpf(rs_j.b)
    coord_row_c = iv.mpf(0)
    for ep in range(P):
        cs_ep = iv.mpf(0)
        for sd in sliver_data:
            # Integrating |kappa(x_ref(tau), y) - kappa(x_B(tau), y)| over tau in S_j (|S_j|=ds, v>=v_min,
            # |x_ref - x_B| <= eta) satisfies the exact same _iv_kernel_diff_ub bound!
            di1, dko, dj3, dj4 = _iv_kernel_diff_ub(
                xb_lo_pad[ep], xb_hi_pad[ep], sd["x_lo"], sd["x_hi"],
                sd["ds"], sd["v_min"], sd["eta"],
            )
            cs_ep += (
                iv.mpf(sd["row_B"][0]) * di1 + iv.mpf(sd["row_B"][1]) * dko
                + iv.mpf(sd["row_B"][2]) * dj3 + iv.mpf(sd["row_B"][3]) * dj4
            )
        cs_ep *= iv.mpf(b_ref_ub[ep])
        if cs_ep.b > coord_row_c.b:
            coord_row_c = iv.mpf(cs_ep.b)
    dK_coord_row_iv = iv.sqrt(coord_row_r * coord_row_c)

    # Term (2b): r_B * (kappa(x_B, y_ref) - kappa(x_B, y_B)) * b_ref (sigma in S, |y_ref - y_B| <= eta_j)
    coord_col_r = iv.mpf(0)
    for e in range(P):
        rs_e = iv.mpf(0)
        for sd in sliver_data:
            di1, dko, dj3, dj4 = _iv_kernel_diff_ub(
                xb_lo_pad[e], xb_hi_pad[e], sd["x_lo"], sd["x_hi"],
                sd["ds"], sd["v_min"], sd["eta"],
            )
            rs_e += (
                iv.mpf(row_ub_e[e, 0]) * di1 + iv.mpf(row_ub_e[e, 1]) * dko
                + iv.mpf(row_ub_e[e, 2]) * dj3 + iv.mpf(row_ub_e[e, 3]) * dj4
            ) * iv.mpf(sd["b_ref"])
        if rs_e.b > coord_col_r.b:
            coord_col_r = iv.mpf(rs_e.b)
    coord_col_c = iv.mpf(0)
    for sd in sliver_data:
        cs_j = iv.mpf(0)
        for e in range(P):
            di1, dko, dj3, dj4 = _iv_kernel_diff_ub(
                sd["x_lo"], sd["x_hi"], xb_lo_pad[e], xb_hi_pad[e],
                float(h_pan[e]), float(v_min_e[e]), sd["eta"],
            )
            cs_j += (
                iv.mpf(row_ub_e[e, 0]) * di1 + iv.mpf(row_ub_e[e, 1]) * dko
                + iv.mpf(row_ub_e[e, 2]) * dj3 + iv.mpf(row_ub_e[e, 3]) * dj4
            )
        cs_j *= iv.mpf(sd["b_ref"])
        if cs_j.b > coord_col_c.b:
            coord_col_c = iv.mpf(cs_j.b)
    dK_coord_col_iv = iv.sqrt(coord_col_r * coord_col_c)

    # Term (3): r_B * kappa(x_B, y_B) * (b_ref - b_B)
    col_sliv_r = iv.mpf(0)
    for e in range(P):
        rs_e = iv.mpf(0)
        for sd in sliver_data:
            i1_s, ik_s, ij3_s, ij4_s = _iv_kernel_pair_ub(
                xb_lo_pad[e], xb_hi_pad[e], sd["x_lo"], sd["x_hi"],
                sd["ds"], sd["v_min"],
            )
            rs_e += (
                iv.mpf(row_ub_e[e, 0]) * i1_s + iv.mpf(row_ub_e[e, 1]) * ik_s
                + iv.mpf(row_ub_e[e, 2]) * ij3_s + iv.mpf(row_ub_e[e, 3]) * ij4_s
            ) * iv.mpf(sd["db"])
        if rs_e.b > col_sliv_r.b:
            col_sliv_r = iv.mpf(rs_e.b)
    col_sliv_c = iv.mpf(0)
    for sd in sliver_data:
        cs_j = iv.mpf(0)
        for e in range(P):
            _, ik_i, _, ij4_i = _iv_kernel_pair_ub(
                sd["x_lo"], sd["x_hi"], xb_lo_pad[e], xb_hi_pad[e],
                float(h_pan[e]), float(v_min_e[e]),
            )
            h_i = iv.mpf(float(h_pan[e]))
            i1_col = iv.mpf(0) if sd["x_hi"] <= xb_lo_pad[e] else h_i
            if sd["x_hi"] <= xb_lo_pad[e]:
                ij3_col = (4 * iv.mpf(sd["x_hi"]) / iv.sqrt(iv.mpf(xb_lo_pad[e]) + iv.mpf(sd["x_lo"]))) * h_i
            else:
                ij3_col = (4 * iv.sqrt(iv.mpf(xb_hi_pad[e]) + iv.mpf(sd["x_hi"]))) * h_i
            cs_j += (
                iv.mpf(row_ub_e[e, 0]) * i1_col + iv.mpf(row_ub_e[e, 1]) * ik_i
                + iv.mpf(row_ub_e[e, 2]) * ij3_col + iv.mpf(row_ub_e[e, 3]) * ij4_i
            )
        cs_j *= iv.mpf(sd["db"])
        if cs_j.b > col_sliv_c.b:
            col_sliv_c = iv.mpf(cs_j.b)
    dK_col_sliv_iv = iv.sqrt(col_sliv_r * col_sliv_c)

    eps_B_ub = _mp_up(
        (dR_term_iv + (dK_row_sliv_iv + dK_coord_row_iv + dK_coord_col_iv + dK_col_sliv_iv) / gap0_B_iv).b
    )
    assert eps_B_ub < 1e-9, f"eps_B_ub unexpectedly large: {eps_B_ub:.3e}"

    # Strict complex separation check for all |e' - e| >= 2 (outward-rounded libm!)
    min_sep_ratio = 1e9
    assert np.all(lx_im_hi < 0.5 * math.pi)
    X_re_lo = _dn(_libm_dn(np.exp(lx_re_lo)) * _libm_dn(np.cos(lx_im_hi)))
    X_abs_hi = _libm_up(np.exp(lx_re_hi))
    X_abs_lo = _libm_dn(np.exp(lx_re_lo))
    for e in range(P):
        for ep in range(P):
            if abs(ep - e) >= 2:
                if ep > e:
                    ratio = (X_re_lo[ep] - X_abs_hi[e]) / max(1e-300, X_re_lo[ep])
                else:
                    ratio = (X_re_lo[e] - X_abs_hi[ep]) / max(1e-300, X_re_lo[e])
                assert ratio > 1e-4, f"Complex panel separation failed for ({e},{ep}): {ratio}"
                min_sep_ratio = min(min_sep_ratio, ratio)

    if verbose:
        print(
            f"  [B1:Krawczyk] {krawczyk_arcs_verified} arcs + {krawczyk_glues_verified} glues verified in "
            f"{time.time()-t0:.1f}s (min_sep={min_sep_ratio:.4f}, G_rig={G_rig:.2e}, eps_B={eps_B_ub:.2e})",
            flush=True,
        )

    # 4. Lemma MK + Per-entry Q1 (off-panel |e' - e| >= 2) -> Q1_rad_mat (Q, N)
    #    Vectorized over all Q nodes i and all P source panels e':
    #    For real target x_i (panel e) and complex source panel e' (|e' - e| >= 2):
    #      |y_c| in [X_abs_lo[e'], X_abs_hi[e']], Re(y_c) >= X_re_lo[e'].
    #      If e' > e: Re(y_c - x_i) >= X_re_lo[e'] - x_i > 0;
    #      If e' < e: Re(x_i - y_c) >= x_i - X_abs_hi[e'] > 0;
    #      Re(x_i + y_c) >= x_i + X_re_lo[e'] > 0.
    panel_of_q = np.repeat(np.arange(P, dtype=np.int32), nq)
    Q1_rad_mat = np.zeros((Q, N), dtype=np.float64)
    ell_arr = np.arange(m_pan, dtype=np.float64)
    # Compute scalar Legendre/Joukowski/Jacobian constants in 40-digit iv -> strict outward float64
    iv.dps = 40
    mp.dps = 50
    e_9pi80_iv = iv.exp(iv.mpf(9) * iv.pi / 80)
    cosh_9pi80_iv = (e_9pi80_iv + 1 / e_9pi80_iv) / 2
    lemX_vec = np.array([_mp_up((e_9pi80_iv ** l).b) for l in range(m_pan)], dtype=np.float64)
    leg_scale_vec = np.array([_mp_up(iv.sqrt(iv.mpf(2 * l + 1)).b) for l in range(m_pan)], dtype=np.float64)
    leg_lem_vec = np.array([_mp_up((iv.sqrt(iv.mpf(2 * l + 1)) * (e_9pi80_iv ** l)).b) for l in range(m_pan)], dtype=np.float64)
    jac_const = _mp_up((iv.pi * cosh_9pi80_iv / 4).b)

    max_MK_entry = 0.0
    for ep in range(P):
        far_mask = np.abs(panel_of_q - ep) >= 2
        xi = x_all[far_mask]
        is_right = panel_of_q[far_mask] < ep
        # Distance lower bound Re(diff) >= dist_lo > 0, Re(sum) >= sum_lo > 0
        dist_lo = np.where(is_right, _dn(X_re_lo[ep] - xi), _dn(xi - X_abs_hi[ep]))
        assert np.all(dist_lo > 0.0), f"Lemma MK dist_lo <= 0 on ep={ep}"
        sum_lo = _dn(xi + X_re_lo[ep])
        sm_lo = _libm_dn(np.sqrt(dist_lo))
        sp_lo = _libm_dn(np.sqrt(sum_lo))
        y_hi = X_abs_hi[ep]
        # Certified bounds on |K_odd|, |J3|, |J4|, |I1| on complex source box e':
        # Since Re(diff) >= dist_lo > 0 and Re(sum) >= sum_lo > 0, Re(sqrt(diff)) >= sm_lo and Re(sqrt(sum)) >= sp_lo,
        # so |sqrt(sum) + sqrt(diff)| >= sp_lo + sm_lo!
        k_odd_ub = np.minimum(
            _up(_up(1.0 / sm_lo) + _up(1.0 / sp_lo)),
            _up(_up(2.0 * np.minimum(xi, y_hi)) / _dn(_dn(sm_lo * sp_lo) * _dn(sp_lo + sm_lo))),
        )
        sp_hi = _libm_up(np.sqrt(_up(xi + y_hi)))
        sm_hi = sp_hi
        j3_ub = np.where(
            is_right,
            _up(2.0 * _up(sp_hi + sm_hi)),
            _up(_up(4.0 * y_hi) / _dn(sp_lo + sm_lo)),
        )
        M_ub = np.maximum(xi, y_hi)
        m_ub = np.minimum(xi, y_hi)
        j4_ub = _up(_up(_up(8.0 / 3.0) * _up(m_ub * _up(_up(2.0 * M_ub) + _up(sp_hi * sm_hi)))) / _dn(sp_lo + sm_lo))
        i1_ub = np.where(is_right, 1.0, 0.0)
        s12 = _up(_up(np.abs(row1[far_mask]) * i1_ub) + _up(np.abs(row2[far_mask]) * k_odd_ub))
        s34 = _up(_up(np.abs(row3[far_mask]) * j3_ub) + _up(np.abs(row4[far_mask]) * j4_ub))
        MK_ep = _up(_up(s12 + s34) * col_b_ub[ep])
        max_MK_entry = max(max_MK_entry, float(np.max(MK_ep)))
        # Per-entry Q1 bound: FAC_Q134 * (pi/4 * cosh(9pi/80) * h_ep) * MK_ep * sqrt((2l+1)/h_ep) * E_9PI80^l
        pref_ep = _up(_up(FAC_Q134 * jac_const) * _libm_up(math.sqrt(float(h_pan[ep]))))
        Q1_rad_mat[far_mask, ep * m_pan:(ep + 1) * m_pan] = _up(
            _up(pref_ep * MK_ep)[:, None] * leg_lem_vec[None, :]
        )

    # 5. Exact D5 §7.3 Per-Entry Q2 + Q2-x on the 8 Join Pairs -> Q2_rad_mat (Q, N)
    #    For every near rule (e_row, e_col, side), cover dE_{5/4} in t_u (or t_w) with n_q2_arcs = 16
    #    vectorized across all nq = 104 nodes in e_row!
    Q2_rad_mat = np.zeros((Q, N), dtype=np.float64)
    a_el_f = 0.5 * (rho_u + 1.0 / rho_u)
    b_el_f = 0.5 * (rho_u - 1.0 / rho_u)

    def _make_q2_arc_boxes(n_arcs: int) -> CBox:
        phi_l = np.linspace(0.0, math.pi, n_arcs + 1)[:-1]
        phi_r = np.linspace(0.0, math.pi, n_arcs + 1)[1:]
        c_l = np.cos(phi_r)
        c_h = np.cos(phi_l)
        s_l = np.minimum(np.sin(phi_l), np.sin(phi_r))
        s_h = np.where((phi_l <= 0.5 * math.pi) & (phi_r >= 0.5 * math.pi), 1.0, np.maximum(np.sin(phi_l), np.sin(phi_r)))
        return CBox(_libm_dn(a_el_f * c_l), _libm_up(a_el_f * c_h), _libm_dn(b_el_f * s_l), _libm_up(b_el_f * s_h))

    _q2_arc_cache = {64: _make_q2_arc_boxes(64), 128: _make_q2_arc_boxes(128)}

    q2_rules_verified = 0
    q2x_join_rules_verified = 0
    max_R_q2_24 = 0.0

    def _certify_q2_rule(e_row: int, e_col: int, side: str, n_arcs: int = 64):
        nonlocal q2_rules_verified, q2x_join_rules_verified, max_R_q2_24
        t_arc_q2 = _q2_arc_cache[n_arcs]
        m_row = int(panel_m[e_row])
        m_col = int(panel_m[e_col])
        sl_r = slice(e_row * nq, (e_row + 1) * nq)
        col = slice(e_col * m_pan, (e_col + 1) * m_pan)
        ti = tau_all[sl_r]
        xi = x_all[sl_r]
        a_c, b_c = float(tau_breaks[e_col]), float(tau_breaks[e_col + 1])
        xa_c, xb_c = float(x_breaks[e_col]), float(x_breaks[e_col + 1])
        he_c = 0.5 * float(h_pan[e_col])
        inv_norm_c = _up(1.0 / _libm_dn(math.sqrt(he_c)))
        r1_r, r2_r, r3_r, r4_r = np.abs(row1[sl_r]), np.abs(row2[sl_r]), np.abs(row3[sl_r]), np.abs(row4[sl_r])

        if m_row == m_col:
            # Same-branch u-substitution: sigma = ti -/+ u^2, u = u_lo + hu*(1 + t)
            if side == "left":
                u_lo = np.sqrt(np.maximum(0.0, ti - b_c))
                u_hi = np.sqrt(np.maximum(0.0, ti - a_c))
                sgn_s = -1.0
            else:
                u_lo = np.sqrt(np.maximum(0.0, a_c - ti))
                u_hi = np.sqrt(np.maximum(0.0, b_c - ti))
                sgn_s = 1.0
            hu = 0.5 * (u_hi - u_lo)
            # Broadcast to (nq, n_arcs)
            u_box = CBox.real(u_lo[:, None]) + CBox.real(hu[:, None]) * (CBox.real(1.0) + CBox(t_arc_q2.rl[None, :], t_arc_q2.rh[None, :], t_arc_q2.il[None, :], t_arc_q2.ih[None, :]))
            sig_box = CBox.real(ti[:, None]) + (u_box.square() * sgn_s)
            lx_init = np.full((nq, n_arcs), complex(math.log(max(1e-30, 0.5 * (xa_c + xb_c))), 0.0), dtype=np.complex128)
            try:
                x_box, _ = _cbox_krawczyk_invert_tau(prof_ref, m_col, sig_box, lx_init, prof_rad)
                _, _, _, _, v_box, _, _ = _cbox_eval_branch(prof_ref, m_col, x_box, prof_rad)
                x_i_box = CBox.real(xi[:, None] * np.ones((1, n_arcs), dtype=np.float64))
                tau_i_box = CBox.real(ti[:, None] * np.ones((1, n_arcs), dtype=np.float64))
                dtau_box = u_box.square() * sgn_s
                v_hull = _cbox_enclose_dd(prof_ref, m_col, tau_i_box, sig_box, x_i_box, x_box, dtau_box, prof_rad)
                assert np.all(v_hull.rl > 0.0), f"Q2 Re(dd) <= 0 on ({e_row},{e_col},{side})"
            except AssertionError:
                if n_arcs < 128:
                    _certify_q2_rule(e_row, e_col, side, n_arcs=128)
                    return
                raise
            # |1 / sqrt(dd)| <= 1 / sqrt(|v_hull|_lo)
            dd_abs_lo = v_hull.abs_iv()[0]
            dd_abs_hi = v_hull.abs_iv()[1]
            # Evaluate analytic integrand magnitude on (nq, n_q2_arcs):
            w2_box = _cbox_w2_half(x_box, 0.5 * beta_w)
            b_ub = (v_box.sqrt_rhp() / w2_box).abs_ub()
            ss_box = (CBox.real(xi[:, None]) + x_box).sqrt_rhp()
            u_abs_ub = u_box.abs_ub()
            sd_ub = _up(u_abs_ub * _libm_up(np.sqrt(dd_abs_hi)))
            wk2_ub = _up(_up(2.0 / _libm_dn(np.sqrt(dd_abs_lo))) + _up(_up(2.0 * u_abs_ub) / ss_box.abs_iv()[0]))
            if side == "left":
                sd_box = u_box * v_hull.sqrt_rhp()
                denom_j34 = (ss_box + sd_box).abs_iv()[0]
                assert np.all(denom_j34 > 0.0), f"Q2 ss+sd zero on ({e_row},{e_col},{side})"
                j3_ub = _up(_up(4.0 * x_box.abs_ub()) / denom_j34)
                i1_ub = 0.0
                m_ub = x_box.abs_ub()
                M_ub = np.maximum(xi[:, None], m_ub)
            else:
                sd_box = u_box * v_hull.sqrt_rhp()
                denom_j34 = (ss_box + sd_box).abs_iv()[0]
                assert np.all(denom_j34 > 0.0), f"Q2 ss+sd zero on ({e_row},{e_col},{side})"
                j3_ub = _up(2.0 * _up(ss_box.abs_ub() + sd_ub))
                i1_ub = r1_r[:, None]
                # Analytic continuation of J4 from x_g > x_i has fixed numerator x_i (not min(x_i, |x_g|))!
                m_ub = xi[:, None]
                M_ub = x_box.abs_ub()
            j4_ub = _up(_up(_up(8.0 / 3.0) * _up(m_ub * _up(_up(2.0 * M_ub) + _up(ss_box.abs_ub() * sd_ub)))) / denom_j34)
            t34 = _up(_up(i1_ub + _up(r3_r[:, None] * j3_ub)) + _up(r4_r[:, None] * j4_ub))
            kern_ub = _up(_up(_up(r2_r[:, None] * wk2_ub) + _up(t34 * _up(2.0 * u_abs_ub))) * b_ub)
            xi_c_box = (sig_box - a_c) * (1.0 / he_c) - 1.0
            R_xi = _joukowski_ub(xi_c_box)  # (nq, n_arcs)
            r_max_rule = float(np.max(R_xi)) ** p_deg
            if r_max_rule > 1e7 and n_arcs < 128:
                _certify_q2_rule(e_row, e_col, side, n_arcs=128)
                return
            max_R_q2_24 = max(max_R_q2_24, r_max_rule)
            # Couple kern_ub and R_xi^l per arc before taking max over arcs!
            R_pows_arc = _up(np.power(R_xi[:, :, None], ell_arr[None, None, :]) * (1.0 + 64.0 * _EPS))
            M_coupled = np.max(_up(kern_ub[:, :, None] * R_pows_arc), axis=1)  # (nq, m_pan)
            rad_block = _up(_up(_up(FAC_Q2 * hu) * _up(inv_norm_c))[:, None] * _up(leg_scale_vec[None, :] * M_coupled))
            Q2_rad_mat[sl_r, col] = _up(Q2_rad_mat[sl_r, col] + rad_block)
            q2_rules_verified += 1
        else:
            # Join pair (8 rules total): Q2-x (source-x substitution r = x_i -/+ w^2)!
            if side == "left":
                w_lo = np.sqrt(np.maximum(0.0, xi - xb_c))
                w_hi = np.sqrt(np.maximum(0.0, xi - xa_c))
                sgn_x = -1.0
            else:
                w_lo = np.sqrt(np.maximum(0.0, xa_c - xi))
                w_hi = np.sqrt(np.maximum(0.0, xb_c - xi))
                sgn_x = 1.0
            hw = 0.5 * (w_hi - w_lo)
            w_box = CBox.real(w_lo[:, None]) + CBox.real(hw[:, None]) * (CBox.real(1.0) + CBox(t_arc_q2.rl[None, :], t_arc_q2.rh[None, :], t_arc_q2.il[None, :], t_arc_q2.ih[None, :]))
            r_box = CBox.real(xi[:, None]) + (w_box.square() * sgn_x)
            assert np.all(r_box.rl > 0.0), f"Q2-x Re(r) <= 0 on join pair ({e_row},{e_col},{side})"
            th0_b, _, _, _, v_b, _, _ = _cbox_eval_branch(prof_ref, m_col, r_box, prof_rad)
            assert np.all(th0_b.rl > 0.0) and np.all(v_b.rl > 0.0), f"Q2-x branch cut on ({e_row},{e_col},{side})"
            sig_box = th0_b.log_rhp() * (1.0 / tct)
            w2_box = _cbox_w2_half(r_box, 0.5 * beta_w)
            # b_g / v_g = 1 / (sqrt(v_g) * w2_g)
            bv_ub = (v_b.sqrt_rhp() * w2_box).inv().abs_ub()
            ss_box = (CBox.real(xi[:, None]) + r_box).sqrt_rhp()
            w_abs_ub = w_box.abs_ub()
            # wk2 * b_g * dsigma/dw = (2 / v_g - 2*w / (v_g * ss)) * b_g = (2 - 2*w/ss) * (b_g / v_g)
            wk2_bv_ub = _up(_up(2.0 + _up(_up(2.0 * w_abs_ub) / ss_box.abs_iv()[0])) * bv_ub)
            # ds_g/dw * b_g = 2*w * (b_g / v_g)
            ds_bv_ub = _up(_up(2.0 * w_abs_ub) * bv_ub)
            denom_j34 = (ss_box + w_box).abs_iv()[0]
            assert np.all(denom_j34 > 0.0), f"Q2-x ss+w zero on ({e_row},{e_col},{side})"
            if side == "left":
                j3_ub = _up(_up(4.0 * r_box.abs_ub()) / denom_j34)
                i1_ub = 0.0
                m_ub = r_box.abs_ub()
                M_ub = np.maximum(xi[:, None], m_ub)
            else:
                j3_ub = _up(2.0 * _up(ss_box.abs_ub() + w_abs_ub))
                i1_ub = r1_r[:, None]
                # Analytic continuation of J4 from r > x_i has fixed numerator x_i (not min(x_i, |r|))!
                m_ub = xi[:, None]
                M_ub = r_box.abs_ub()
            j4_ub = _up(_up(_up(8.0 / 3.0) * _up(m_ub * _up(_up(2.0 * M_ub) + _up(ss_box.abs_ub() * w_abs_ub)))) / denom_j34)
            t34 = _up(_up(i1_ub + _up(r3_r[:, None] * j3_ub)) + _up(r4_r[:, None] * j4_ub))
            kern_ub = _up(_up(r2_r[:, None] * wk2_bv_ub) + _up(t34 * ds_bv_ub))
            xi_c_box = (sig_box - a_c) * (1.0 / he_c) - 1.0
            R_xi = _joukowski_ub(xi_c_box)
            r_max_rule = float(np.max(R_xi)) ** p_deg
            if r_max_rule > 1e7 and n_arcs < 128:
                _certify_q2_rule(e_row, e_col, side, n_arcs=128)
                return
            max_R_q2_24 = max(max_R_q2_24, r_max_rule)
            R_pows_arc = _up(np.power(R_xi[:, :, None], ell_arr[None, None, :]) * (1.0 + 64.0 * _EPS))
            M_coupled = np.max(_up(kern_ub[:, :, None] * R_pows_arc), axis=1)
            rad_block = _up(_up(_up(FAC_Q2 * hw) * _up(inv_norm_c))[:, None] * _up(leg_scale_vec[None, :] * M_coupled))
            Q2_rad_mat[sl_r, col] = _up(Q2_rad_mat[sl_r, col] + rad_block)
            q2x_join_rules_verified += 1

    for e in range(P):
        _certify_q2_rule(e, e, "left")
        _certify_q2_rule(e, e, "right")
        if e > 0:
            _certify_q2_rule(e, e - 1, "left")
        if e < P - 1:
            _certify_q2_rule(e, e + 1, "right")

    assert q2x_join_rules_verified == 8, f"Expected 8 Q2-x join-pair rules, got {q2x_join_rules_verified}"
    if verbose:
        print(
            f"  [B1:Q1+Q2] {q2_rules_verified} u-rules + {q2x_join_rules_verified} Q2-x join rules verified "
            f"({time.time()-t0:.1f}s): ||Q1_rad||_F={float(np.linalg.norm(Q1_rad_mat, 'fro')):.3e}, "
            f"||Q2_rad||_F={float(np.linalg.norm(Q2_rad_mat, 'fro')):.3e}, max_R^24={max_R_q2_24:.1f}",
            flush=True,
        )

    # 6. Lemma I-B (direct arc box-iv on dE_{5/4} + exact real-interval Riemann cover of s in [0, 1])
    #    & Direct U_Q(F) - R(F) local Volterra norm nu_loc(e) (DESIGN_v8 §2.2-§2.3)!
    nu_loc = np.zeros(P, dtype=np.float64)
    two_gap0_dn = _dn(2.0 * gap0_lb)
    for e in range(P):
        sl = slice(e * nq, (e + 1) * nq)
        dt_e = np.maximum(0.0, _up(tau_all[sl] - tau_breaks[e]))
        exp_dn = _libm_dn(np.exp(_dn(-_up(2.0 * gap0_lb) * dt_e)))
        int_w2 = _up(_up(1.0 - exp_dn) / two_gap0_dn)
        w_sum = _up(float(np.sum(_up(wt_all[sl] * int_w2))) * (1.0 + 4.0 * nq * _EPS))
        nu_loc[e] = _libm_up(math.sqrt(w_sum))

    def _cbox_cos_sin(z: CBox):
        iz = CBox(-z.ih, -z.il, z.rl, z.rh)
        e_p = iz.exp()
        e_m = (-iz).exp()
        cz = (e_p + e_m) * 0.5
        diff = e_p - e_m
        sz = CBox(_dn(0.5 * diff.il), _up(0.5 * diff.ih), _dn(-0.5 * diff.rh), _up(-0.5 * diff.rl))
        return cz, sz

    def _make_lemmaI_arcs(M_arc: int):
        phi_l = np.linspace(0.0, math.pi, M_arc + 1)[:-1]
        phi_r = np.linspace(0.0, math.pi, M_arc + 1)[1:]
        c_l, c_h = np.cos(phi_r), np.cos(phi_l)
        s_l = np.minimum(np.sin(phi_l), np.sin(phi_r))
        s_h = np.where((phi_l <= 0.5 * math.pi) & (phi_r >= 0.5 * math.pi), 1.0, np.maximum(np.sin(phi_l), np.sin(phi_r)))
        a_I = 0.5 * (rho_gl + 1.0 / rho_gl)
        b_I = 0.5 * (rho_gl - 1.0 / rho_gl)
        t_arc = CBox(_libm_dn(a_I * c_l), _libm_up(a_I * c_h), _libm_dn(b_I * s_l), _libm_up(b_I * s_h))
        th_arc = (CBox.real(1.0) + t_arc) * (0.5 * math.pi)
        cos_th, _ = _cbox_cos_sin(th_arc)
        xi_arc = -cos_th
        cos_ht, sin_ht = _cbox_cos_sin(th_arc * 0.5)
        return xi_arc, cos_ht, sin_ht

    def _make_real_s_cover(K_s: int):
        """Exact zero-gap real interval partition of [0, 1] into K_s subintervals with monotone s^2, 1-s^2, s(1-s)."""
        s_edges = np.linspace(0.0, 1.0, K_s + 1)
        s_l, s_r = s_edges[:-1], s_edges[1:]
        sb = CBox(s_l, s_r, np.zeros(K_s), np.zeros(K_s))
        om_s2 = CBox(_dn(1.0 - s_r * s_r), _up(1.0 - s_l * s_l), np.zeros(K_s), np.zeros(K_s))
        p_l, p_r = s_l * (1.0 - s_l), s_r * (1.0 - s_r)
        soms = CBox(
            _dn(np.minimum(p_l, p_r)),
            _up(np.where((s_l <= 0.5) & (s_r >= 0.5), 0.25, np.maximum(p_l, p_r))),
            np.zeros(K_s),
            np.zeros(K_s),
        )
        ds_w = _up(s_r - s_l)
        return (
            CBox(sb.rl[None, :], sb.rh[None, :], sb.il[None, :], sb.ih[None, :]),
            CBox(om_s2.rl[None, :], om_s2.rh[None, :], om_s2.il[None, :], om_s2.ih[None, :]),
            CBox(soms.rl[None, :], soms.rh[None, :], soms.il[None, :], soms.ih[None, :]),
            ds_w,
        )

    def _b2_col(c: CBox) -> CBox:
        return CBox(c.rl[:, None], c.rh[:, None], c.il[:, None], c.ih[:, None])

    _arcs_cache = {M_arc_lemmaI: _make_lemmaI_arcs(M_arc_lemmaI), 256: _make_lemmaI_arcs(256)}
    _s_cover_cache = {64: _make_real_s_cover(64), 128: _make_real_s_cover(128)}

    def _build_target_data(e: int, M_arc: int):
        m_e = int(panel_m[e])
        xi_arc, _, _ = _arcs_cache[M_arc]
        he = 0.5 * float(h_pan[e])
        mid_e = 0.5 * float(tau_breaks[e] + tau_breaks[e + 1])
        tau_t = CBox.real(mid_e) + xi_arc * he
        lx_init = np.full(M_arc, complex(math.log(max(1e-30, 0.5 * (x_breaks[e] + x_breaks[e + 1]))), 0.0), dtype=np.complex128)
        x_t, _ = _cbox_krawczyk_invert_tau(prof_ref, m_e, tau_t, lx_init, prof_rad)
        _, th1_t, th2_t, th3_t, v0_t, _, v2_t = _cbox_eval_branch(prof_ref, m_e, x_t, prof_rad)
        w2h_t = _cbox_w2_half(x_t, 0.5 * beta_w)
        sv_t = v0_t.sqrt_rhp()
        r1_t = sv_t * w2h_t * v2_t
        r2_t = sv_t * w2h_t * th1_t * (-pref)
        r3_t = sv_t * w2h_t * th2_t * (2.0 * pref)
        r4_t = sv_t * w2h_t * th3_t * pref
        return (tau_t, x_t, v0_t, r1_t, r2_t, r3_t, r4_t)

    # Compute M_F_c[e, j] >= sup_{t in E_{5/4}} |F_{def, e, j}(t)| for all e = 0..P-1, j = 0..N-1!
    M_F_c = np.zeros((P, N), dtype=np.float64)
    target_arc_cache: dict[tuple[int, int], tuple] = {}
    for e in range(P):
        target_arc_cache[(e, M_arc_lemmaI)] = _build_target_data(e, M_arc_lemmaI)

    # 6a. Non-adjacent contributions |e' - e| >= 2 to M_F_c[e, j] (exact Cauchy-Schwarz, ||phi||_{L^2} = 1):
    for e in range(P):
        _, x_t, _, r1_t, r2_t, r3_t, r4_t = target_arc_cache[(e, M_arc_lemmaI)]
        r1_u = float(np.max(r1_t.abs_ub()))
        r2_u = float(np.max(r2_t.abs_ub()))
        r3_u = float(np.max(r3_t.abs_ub()))
        r4_u = float(np.max(r4_t.abs_ub()))
        x_t_re_lo = float(np.min(x_t.rl))
        x_t_abs_hi = float(np.max(x_t.abs_ub()))
        for ep in range(P):
            if abs(ep - e) < 2:
                continue
            ya, yb = float(x_breaks[ep]), float(x_breaks[ep + 1])
            is_right = ep > e
            dist_lo = _dn(ya - x_t_abs_hi) if is_right else _dn(x_t_re_lo - yb)
            assert dist_lo > 0.0, f"Lemma I-B off-panel separation failed for ({e},{ep})"
            sum_lo = _dn(x_t_re_lo + ya)
            sm_lo = _libm_dn(math.sqrt(dist_lo))
            sp_lo = _libm_dn(math.sqrt(sum_lo))
            sp_hi = _libm_up(math.sqrt(_up(x_t_abs_hi + yb)))
            sm_hi = sp_hi
            k_odd_u = min(
                _up(_up(1.0 / sm_lo) + _up(1.0 / sp_lo)),
                _up(_up(2.0 * min(x_t_abs_hi, yb)) / _dn(_dn(sm_lo * sp_lo) * _dn(sp_lo + sm_lo))),
            )
            j3_u = _up(2.0 * _up(sp_hi + sm_hi)) if is_right else _up(_up(4.0 * yb) / _dn(sp_lo + sm_lo))
            M_u = max(x_t_abs_hi, yb)
            m_u = min(x_t_abs_hi, yb)
            j4_u = _up(_up(_up(8.0 / 3.0) * _up(m_u * _up(_up(2.0 * M_u) + _up(sp_hi * sm_hi)))) / _dn(sp_lo + sm_lo))
            i1_u = 1.0 if is_right else 0.0
            s12_u = _up(_up(r1_u * i1_u) + _up(r2_u * k_odd_u))
            s34_u = _up(_up(r3_u * j3_u) + _up(r4_u * j4_u))
            K_sup = _up(_up(s12_u + s34_u) * col_b_ub[ep])
            val_off = _up(K_sup * _libm_up(math.sqrt(float(h_pan[ep]))))
            M_F_c[e, ep * m_pan:(ep + 1) * m_pan] = val_off

    # 6b. Near contributions |e' - e| <= 1 to M_F_c[e, j] via exact real-interval Riemann cover of s in [0, 1]
    #     and shifted cancellation-free analytic parametrizations (zero s-truncation error, zero boundary excursions!)
    s_rho_checks_passed = 0

    def _riemann_sum_boxes(kern: CBox, xi_c: CBox, ds_w: np.ndarray, leg_norm: np.ndarray) -> list[CBox]:
        """Exact complex interval enclosure of int_0^1 kern(t, s) * phi_l(xi(t, s)) ds via Riemann sum over s-intervals."""
        P_boxes = _cbox_leg_vander(xi_c, p_deg)
        K_s = len(ds_w)
        w_row = CBox.real(ds_w[None, :])
        out_boxes = []
        for l in range(m_pan):
            term_l = (kern * P_boxes[l]) * w_row
            rl_s = np.sum(term_l.rl, axis=1)
            rh_s = np.sum(term_l.rh, axis=1)
            il_s = np.sum(term_l.il, axis=1)
            ih_s = np.sum(term_l.ih, axis=1)
            pad_r = (K_s * _EPS) * np.sum(np.maximum(np.abs(term_l.rl), np.abs(term_l.rh)), axis=1)
            pad_i = (K_s * _EPS) * np.sum(np.maximum(np.abs(term_l.il), np.abs(term_l.ih)), axis=1)
            s_box = CBox(_dn(rl_s - pad_r), _up(rh_s + pad_r), _dn(il_s - pad_i), _up(ih_s + pad_i))
            out_boxes.append(s_box * float(leg_norm[l]))
        return out_boxes

    def _eval_near_pair_lemmaI(e: int, ep: int):
        nonlocal s_rho_checks_passed
        m_e = int(panel_m[e])
        m_ep = int(panel_m[ep])
        # Use finer (M_arc=256, K_s=128) on join pairs (m_e != m_ep), pairs touching e=48, and e in (47, 56, 57); (128, 64) elsewhere
        fine_pair = (m_e != m_ep) or (e in (47, 48, 56, 57)) or (ep == 48)
        M_arc = 256 if fine_pair else M_arc_lemmaI
        K_s = 128 if fine_pair else 64
        if (e, M_arc) not in target_arc_cache:
            target_arc_cache[(e, M_arc)] = _build_target_data(e, M_arc)
        tau_t, x_t, v0_t, r1_t, r2_t, r3_t, r4_t = target_arc_cache[(e, M_arc)]
        _, cos_ht_I, sin_ht_I = _arcs_cache[M_arc]
        s_2, om_s2_2, soms_2, ds_w = _s_cover_cache[K_s]

        a_e, b_e = float(tau_breaks[e]), float(tau_breaks[e + 1])
        a_c, b_c = float(tau_breaks[ep]), float(tau_breaks[ep + 1])
        xa_c, xb_c = float(x_breaks[ep]), float(x_breaks[ep + 1])
        he_c = 0.5 * float(h_pan[ep])
        inv_norm_c = _up(1.0 / _libm_dn(math.sqrt(he_c)))
        leg_norm = np.array([math.sqrt((2 * l + 1) / 2.0) * inv_norm_c for l in range(m_pan)], dtype=np.float64)

        def _integrate_same_branch_boxes(mode: str) -> list[CBox]:
            """
            Exact real-interval Riemann enclosure on s in [0, 1] using shifted cancellation-free sig_g:
              - same_L: sig_g = a_e + (1 - s^2) * (tau_t - a_e)
              - same_R: sig_g = b_e - (1 - s^2) * (b_e - tau_t)
              - adj_L:  sig_g = a_e - s * h_c + s*(1-s) * du^2, du = h_c / (u_hi + u_lo)
              - adj_R:  sig_g = b_e + s * h_c - s*(1-s) * du^2, du = h_c / (u_hi + u_lo)
            """
            nonlocal s_rho_checks_passed
            tau_2 = _b2_col(tau_t)
            x_2 = _b2_col(x_t)
            if mode == "same_L":
                u_hi = sin_ht_I * math.sqrt(float(h_pan[e]))
                du_t = u_hi
                u_g = _b2_col(u_hi) * s_2
                sig_g = CBox.real(a_e) + _b2_col(tau_t - a_e) * om_s2_2
                dtau_g = u_g.square() * (-1.0)
                side = "left"
            elif mode == "same_R":
                u_hi = cos_ht_I * math.sqrt(float(h_pan[e]))
                du_t = u_hi
                u_g = _b2_col(u_hi) * s_2
                sig_g = CBox.real(b_e) - _b2_col(CBox.real(b_e) - tau_t) * om_s2_2
                dtau_g = u_g.square()
                side = "right"
            elif mode == "adj_L":
                h_c = a_e - a_c
                u_lo = sin_ht_I * math.sqrt(float(h_pan[e]))
                u_hi = (tau_t - a_c).sqrt_rhp()
                du_t = CBox.real(h_c) / (u_hi + u_lo)
                u_g = _b2_col(u_lo) + _b2_col(du_t) * s_2
                sig_g = CBox.real(a_e) - (s_2 * h_c) + _b2_col(du_t.square()) * soms_2
                dtau_g = u_g.square() * (-1.0)
                side = "left"
            else:
                h_c = b_c - b_e
                u_lo = cos_ht_I * math.sqrt(float(h_pan[e]))
                u_hi = (CBox.real(b_c) - tau_t).sqrt_rhp()
                du_t = CBox.real(h_c) / (u_hi + u_lo)
                u_g = _b2_col(u_lo) + _b2_col(du_t) * s_2
                sig_g = CBox.real(b_e) + (s_2 * h_c) - _b2_col(du_t.square()) * soms_2
                dtau_g = u_g.square()
                side = "right"

            lx_init = np.full(sig_g.rl.shape, complex(math.log(max(1e-30, 0.5 * (xa_c + xb_c))), 0.0), dtype=np.complex128)
            x_g, _ = _cbox_krawczyk_invert_tau(prof_ref, m_ep, sig_g, lx_init, prof_rad)
            _, _, _, _, v_g, _, _ = _cbox_eval_branch(prof_ref, m_ep, x_g, prof_rad)
            dd_box = _cbox_enclose_dd(prof_ref, m_ep, tau_2, sig_g, x_2, x_g, dtau_g, prof_rad)
            assert np.all(dd_box.rl > 0.0) and np.all(x_g.rl > 0.0), f"Lemma I-B domain fail on ({e},{ep},{mode})"
            if m_ep == 4:
                assert np.all((CBox.real(1.0) + x_g.inv().square()).rl > 0.0), f"Lemma I-B far domain fail on ({e},{ep},{mode})"
            s_rho_checks_passed += 1

            w2_g = _cbox_w2_half(x_g, 0.5 * beta_w)
            b_g = v_g.sqrt_rhp() / w2_g
            ss_g = (x_2 + x_g).sqrt_rhp()
            sd_g = u_g * dd_box.sqrt_rhp()
            du_2 = _b2_col(du_t)
            ds_fac = u_g * du_2 * 2.0
            wk2_fac = (du_2 * 2.0) / dd_box.sqrt_rhp() - ds_fac / ss_g
            denom = ss_g + sd_g
            if side == "left":
                j3_g = (x_g * 4.0) / denom
                i1_term = CBox.real(np.zeros_like(sig_g.rl))
                m_g, M_g = x_g, x_2
            else:
                j3_g = (ss_g + sd_g) * 2.0
                i1_term = _b2_col(r1_t)
                m_g, M_g = x_2, x_g
            j4_g = ((m_g * (M_g * 2.0 + ss_g * sd_g)) * (8.0 / 3.0)) / denom
            kern = (_b2_col(r2_t) * wk2_fac + (i1_term + _b2_col(r3_t) * j3_g + _b2_col(r4_t) * j4_g) * ds_fac) * b_g
            xi_c = (sig_g - a_c) * (1.0 / he_c) - 1.0
            return _riemann_sum_boxes(kern, xi_c, ds_w, leg_norm)

        def _integrate_join_pair_boxes(side: str) -> list[CBox]:
            """
            8 join-pair analytic x-form (DESIGN_v8 §2.3(3), R2-doc-1) with shifted cancellation-free r_g:
              - left:  r_g = r_b - s*hx_c + s*(1-s)*dw^2, dw = hx_c / (w_hi + w_lo)
              - right: r_g = r_b + s*hx_c - s*(1-s)*dw^2, dw = hx_c / (w_hi + w_lo)
            """
            nonlocal s_rho_checks_passed
            he_e = float(h_pan[e])
            r_b = float(x_breaks[e]) if side == "left" else float(x_breaks[e + 1])
            tau_b = float(tau_breaks[e]) if side == "left" else float(tau_breaks[e + 1])
            d1_box = _cbox_enclose_dd(
                prof_ref, m_e, CBox.real(np.full_like(x_t.rl, tau_b)), tau_t,
                CBox.real(np.full_like(x_t.rl, r_b)), x_t, tau_t - tau_b, prof_rad, max_rel_wid=0.02,
            )
            assert np.all(d1_box.rl > 0.0), f"Join-pair d_1 Re <= 0 on ({e},{ep},{side})"
            x_2 = _b2_col(x_t)
            if side == "left":
                hx_c = r_b - xa_c
                w_lo = (sin_ht_I * math.sqrt(he_e)) * d1_box.sqrt_rhp()
                w_hi = (x_t - xa_c).sqrt_rhp()
                dw = CBox.real(hx_c) / (w_hi + w_lo)
                w_g = _b2_col(w_lo) + _b2_col(dw) * s_2
                r_g = CBox.real(r_b) - (s_2 * hx_c) + _b2_col(dw.square()) * soms_2
            else:
                hx_c = xb_c - r_b
                w_lo = (cos_ht_I * math.sqrt(he_e)) * d1_box.sqrt_rhp()
                w_hi = (CBox.real(xb_c) - x_t).sqrt_rhp()
                dw = CBox.real(hx_c) / (w_hi + w_lo)
                w_g = _b2_col(w_lo) + _b2_col(dw) * s_2
                r_g = CBox.real(r_b) + (s_2 * hx_c) - _b2_col(dw.square()) * soms_2

            assert np.all(r_g.rl > 0.0), f"Join-pair Re(r) <= 0 on ({e},{ep},{side})"
            th0_g, _, _, _, v_g, _, _ = _cbox_eval_branch(prof_ref, m_ep, r_g, prof_rad)
            assert np.all(th0_g.rl > 0.0) and np.all(v_g.rl > 0.0), f"Join-pair branch fail on ({e},{ep},{side})"
            # Centred complex-FTC enclosure of sig(r) = log(Theta(r))/tct:
            #   sig(r) = sig(r_mid) + (r - r_mid) * int_0^1 dt / v(r_mid + t*(r - r_mid)) in sig(r_mid) + dr / v_g
            # Eliminates 4x Clenshaw/x*f0 wrapping on Panel 3 joins (drops P_24 box width by >400x!).
            rm_g = 0.5 * (r_g.rl + r_g.rh)
            im_g = 0.5 * (r_g.il + r_g.ih)
            r0_g = CBox(rm_g, rm_g, im_g, im_g)
            dr_g = CBox(_dn(r_g.rl - rm_g), _up(r_g.rh - rm_g), _dn(r_g.il - im_g), _up(r_g.ih - im_g))
            if m_ep == 4:
                # Cancellation-free log(Theta_4(r))/tct = ((1-p)*log(r) - (p/2)*log(1+1/r^2) + log(g0)) / tct
                p_val = prof_ref["p"]
                beta_val = prof_ref["beta_inf"]
                one_p_inv_box = CBox.real(1.0) + r_g.inv().square()
                assert np.all(one_p_inv_box.rl > 0.0), f"Join-pair far fail on ({e},{ep},{side})"
                lx_0 = r0_g.log_rhp()
                one_p_inv_0 = CBox.real(1.0) + r0_g.inv().square()
                log_r0 = lx_0 * 2.0 + one_p_inv_0.log_rhp()
                y_r0 = ((log_r0 - _LOG17_BOX) * (-beta_val)).exp()
                g0_r0 = _cbox_cheb_eval(prof_ref["d_panels"][4][0], y_r0 * 2.0 - 1.0, prof_rad)
                sig_0 = (lx_0 * (1.0 - p_val) + one_p_inv_0.log_rhp() * (-0.5 * p_val) + g0_r0.log_rhp()) * (1.0 / tct)
                sig_g = sig_0 + dr_g / v_g
            else:
                th0_0 = _cbox_eval_branch(prof_ref, m_ep, r0_g, prof_rad)[0]
                sig_0 = th0_0.log_rhp() * (1.0 / tct)
                sig_g = sig_0 + dr_g / v_g
            s_rho_checks_passed += 1
            w2_g = _cbox_w2_half(r_g, 0.5 * beta_w)
            bv_g = (v_g.sqrt_rhp() * w2_g).inv()
            ss_g = (x_2 + r_g).sqrt_rhp()
            dw_2 = _b2_col(dw)
            ds_bv = (w_g * dw_2 * 2.0) * bv_g
            wk2_bv = (dw_2 * 2.0) * bv_g - ds_bv / ss_g
            denom = ss_g + w_g
            if side == "left":
                j3_g = (r_g * 4.0) / denom
                i1_term = CBox.real(np.zeros_like(r_g.rl))
                m_g, M_g = r_g, x_2
            else:
                j3_g = (ss_g + w_g) * 2.0
                i1_term = _b2_col(r1_t)
                m_g, M_g = x_2, r_g
            j4_g = ((m_g * (M_g * 2.0 + ss_g * w_g)) * (8.0 / 3.0)) / denom
            kern = _b2_col(r2_t) * wk2_bv + (i1_term + _b2_col(r3_t) * j3_g + _b2_col(r4_t) * j4_g) * ds_bv
            xi_c = (sig_g - a_c) * (1.0 / he_c) - 1.0
            return _riemann_sum_boxes(kern, xi_c, ds_w, leg_norm)

        def _real_line_cs_adj(side: str) -> np.ndarray:
            """
            For adjacent ep = e +/- 1 and any arc box i strictly disjoint from real [a_c, b_c]
            (either strictly in UHP, strictly in LHP, or strictly real-separated on the opposite side),
            deform the certified analytic contour straight onto the real interval [a_c, b_c] where
            ||phi_{ep, l}||_{L^2} = 1 for ALL l = 0..24!
            By exact Cauchy-Schwarz: |F_{e, (ep, l)}(t)| <= sqrt(int_{a_c}^{b_c} |K(tau_t, sigma)|^2 dsigma),
            independent of l (ZERO P_24, ZERO R^24!). Returns shape (M_arc,) with +inf on non-disjoint arcs.
            """
            uhp_mask = (tau_t.il > 0.0) & (x_t.il > 0.0)
            lhp_mask = (tau_t.ih < 0.0) & (x_t.ih < 0.0)
            if side == "left":
                disj_real = (tau_t.rl > b_c) & (x_t.rl > xb_c)
            else:
                disj_real = (tau_t.rh < a_c) & (x_t.rh < xa_c)
            sep_mask = uhp_mask | lhp_mask | disj_real
            out_cs = np.full(tau_t.rl.shape, np.inf, dtype=np.float64)
            if not np.any(sep_mask):
                return out_cs
            # Partition real [xa_c, xb_c] into K_cs = 64 real intervals (dsigma = dx / v(x)!)
            K_cs = 64
            sig_e = np.linspace(a_c, b_c, K_cs + 1)
            sig_real = CBox(sig_e[:-1], sig_e[1:], np.zeros(K_cs), np.zeros(K_cs))
            lx_real_init = np.full(K_cs, complex(math.log(max(1e-30, 0.5 * (xa_c + xb_c))), 0.0), dtype=np.complex128)
            x_real, _ = _cbox_krawczyk_invert_tau(prof_ref, m_ep, sig_real, lx_real_init, prof_rad)
            _, _, _, _, v_real, _, _ = _cbox_eval_branch(prof_ref, m_ep, x_real, prof_rad)
            w2_real = _cbox_w2_half(x_real, 0.5 * beta_w)
            b_real_ub = (v_real.sqrt_rhp() / w2_real).abs_ub()  # (K_cs,)
            y_re_lo = x_real.rl  # (K_cs,)
            y_re_hi = x_real.rh  # (K_cs,)
            ds_real = _up(sig_e[1:] - sig_e[:-1])  # (K_cs,)

            idx_u = np.nonzero(sep_mask)[0]
            # Complex target boxes on disjoint arcs (N_u, 1) vs real source boxes (1, K_cs):
            xt_u = CBox(x_t.rl[idx_u, None], x_t.rh[idx_u, None], x_t.il[idx_u, None], x_t.ih[idx_u, None])
            yr_b = CBox(y_re_lo[None, :], y_re_hi[None, :], np.zeros((1, K_cs)), np.zeros((1, K_cs)))
            diff_b = (xt_u - yr_b) if side == "left" else (yr_b - xt_u)
            sum_b = xt_u + yr_b
            d_lo, d_hi = diff_b.abs_iv()
            s_lo, s_hi = sum_b.abs_iv()
            # Filter out any arc where x_t box accidentally touches real interval (d_lo == 0)
            ok_u = np.all(d_lo > 0.0, axis=1) & np.all(s_lo > 0.0, axis=1)
            if not np.any(ok_u):
                return out_cs
            idx_ok = idx_u[ok_u]
            d_lo, d_hi = d_lo[ok_u], d_hi[ok_u]
            s_lo, s_hi = s_lo[ok_u], s_hi[ok_u]
            xt_abs_hi = x_t.abs_ub()[idx_ok, None]
            sm_lo = _libm_dn(np.sqrt(d_lo))
            sm_hi = _libm_up(np.sqrt(d_hi))
            sp_lo = _libm_dn(np.sqrt(s_lo))
            sp_hi = _libm_up(np.sqrt(s_hi))
            # In all 3 disjoint regimes (UHP, LHP, or real-disjoint), diff stays off (-inf, 0],
            # so principal sqrt(diff) lies strictly in open RHP {Re > 0}, and ss = sqrt(x_t + y) has Re(ss) > 0:
            # therefore |ss + sd| >= Re(ss) + Re(sd) >= ss_ok.rl!
            ss_ok = CBox(sum_b.rl[ok_u], sum_b.rh[ok_u], sum_b.il[ok_u], sum_b.ih[ok_u]).sqrt_rhp()
            assert np.all(sep_mask[idx_ok]) and np.all(ss_ok.rl > 0.0)
            denom_lo = ss_ok.rl
            # Analytic continuation numerator is fixed y (side=="left") or fixed x_t (side=="right"), NOT min(|x_t|, y)!
            num_odd = y_re_hi[None, :] if side == "left" else xt_abs_hi
            k_odd_u = np.minimum(
                _up(_up(1.0 / sm_lo) + _up(1.0 / sp_lo)),
                _up(_up(2.0 * num_odd) / _dn(_dn(sm_lo * sp_lo) * denom_lo)),
            )
            if side == "left":
                j3_u = _up(_up(4.0 * y_re_hi[None, :]) / denom_lo)
                i1_u = 0.0
                m_u = y_re_hi[None, :]
                M_u = np.maximum(xt_abs_hi, m_u)
            else:
                j3_u = _up(2.0 * _up(sp_hi + sm_hi))
                i1_u = r1_t.abs_ub()[idx_ok, None]
                m_u = xt_abs_hi
                M_u = y_re_hi[None, :]
            j4_u = _up(_up(_up(8.0 / 3.0) * _up(m_u * _up(_up(2.0 * M_u) + _up(sp_hi * sm_hi)))) / denom_lo)
            s12_u = _up(i1_u + _up(r2_t.abs_ub()[idx_ok, None] * k_odd_u))
            s34_u = _up(_up(r3_t.abs_ub()[idx_ok, None] * j3_u) + _up(r4_t.abs_ub()[idx_ok, None] * j4_u))
            K_u = _up(_up(s12_u + s34_u) * b_real_ub[None, :])
            l2_sq = np.sum(_up(_up(K_u * K_u) * ds_real[None, :]), axis=1)
            out_cs[idx_ok] = _libm_up(np.sqrt(_up(l2_sq * (1.0 + 4.0 * K_cs * _EPS))))
            return out_cs

        if ep == e:
            boxes_L = _integrate_same_branch_boxes("same_L")
            boxes_R = _integrate_same_branch_boxes("same_R")
            # Combine left + right complex boxes before abs_ub to preserve diagonal cancellation!
            M_F_c[e, ep * m_pan:(ep + 1) * m_pan] = np.array(
                [float(np.max((boxes_L[l] + boxes_R[l]).abs_ub())) for l in range(m_pan)], dtype=np.float64
            )
        elif ep == e - 1:
            boxes = _integrate_same_branch_boxes("adj_L") if m_e == m_ep else _integrate_join_pair_boxes("left")
            cs_ub = _real_line_cs_adj("left")
            M_F_c[e, ep * m_pan:(ep + 1) * m_pan] = np.array(
                [float(np.max(np.minimum(boxes[l].abs_ub(), cs_ub))) for l in range(m_pan)], dtype=np.float64
            )
        elif ep == e + 1:
            boxes = _integrate_same_branch_boxes("adj_R") if m_e == m_ep else _integrate_join_pair_boxes("right")
            cs_ub = _real_line_cs_adj("right")
            M_F_c[e, ep * m_pan:(ep + 1) * m_pan] = np.array(
                [float(np.max(np.minimum(boxes[l].abs_ub(), cs_ub))) for l in range(m_pan)], dtype=np.float64
            )

    for e in range(P):
        _eval_near_pair_lemmaI(e, e)
        if e > 0:
            _eval_near_pair_lemmaI(e, e - 1)
        if e < P - 1:
            _eval_near_pair_lemmaI(e, e + 1)

    # 6c. Add F_2 deflation contribution (S1-5: 25 Gaussians sigma=1.5, inflation <= 1.0181 on E_{5/4})
    #     AND compute V_sm_proj GL-104 quadrature error V_sm_proj_quad_rad (N, 2)!
    C_u, C_v = sys_d["C_u"], sys_d["C_v"]
    D_shift_diag = np.array([1.5, 0.5], dtype=np.float64)
    centers = np.linspace(-18.0, 6.0, 25)
    sig_g = 1.5
    h_max = float(np.max(h_pan))
    iv.dps = 40
    mp.dps = 50
    e_9pi80_iv2 = iv.exp(iv.mpf(9) * iv.pi / 80)
    sinh_9pi80_iv = (e_9pi80_iv2 - 1 / e_9pi80_iv2) / 2
    im_tau_max_iv = iv.mpf("0.5") * iv.mpf(h_max) * sinh_9pi80_iv
    im_tau_max = _mp_up(im_tau_max_iv.b)
    assert im_tau_max <= 0.28352
    gauss_infl = _mp_up(iv.exp(iv.mpf("0.5") * ((im_tau_max_iv / iv.mpf("1.5")) ** 2)).b)
    assert gauss_infl <= 1.0181

    # First pass: compute certified V_sm_proj GL-104 error (N, 2) and U_sm_env_all (P, 2)
    V_sm_proj_quad_rad = np.zeros((N, 2), dtype=np.float64)
    U_sm_env_all = np.zeros((P, 2), dtype=np.float64)
    n_c = len(centers)
    for e in range(P):
        he_e = float(h_pan[e])
        ext_e = _up(_up(0.5 * he_e) * COSH_9PI80)
        mid_e = 0.5 * float(tau_breaks[e] + tau_breaks[e + 1])
        re_lo_e, re_hi_e = _dn(mid_e - ext_e), _up(mid_e + ext_e)
        # Lower bound on min distance from c_k to [re_lo_e, re_hi_e] => upper bound on exp(-0.5*(d/sig)^2)
        d_min_k = np.maximum(0.0, np.maximum(_dn(re_lo_e - centers), _dn(centers - re_hi_e)))
        d_ratio_dn = _dn(d_min_k / sig_g)
        G_env_e = _up(gauss_infl * _libm_up(np.exp(_up(-0.5 * _dn(d_ratio_dn * d_ratio_dn)))))  # (25,)
        V_sm_env_e = _up((G_env_e @ np.abs(C_v)) * (1.0 + 4.0 * n_c * _EPS))
        U_sm_env_e = _up((G_env_e @ np.abs(C_u)) * (1.0 + 4.0 * n_c * _EPS))
        U_sm_env_all[e, :] = U_sm_env_e
        pref_v = _up(_up(FAC_Q134 * jac_const) * _libm_up(math.sqrt(he_e)))
        V_sm_proj_quad_rad[e * m_pan:(e + 1) * m_pan, :] = _up(
            _up(pref_v * leg_lem_vec)[:, None] * V_sm_env_e[None, :]
        )
    # Include V_sm_proj_quad_rad in V_sm_proj_ub before forming F2_env_e!
    V_sm_proj_ub = _up(_up(np.abs(sys_d["V_sm_proj"]) + sys_d["V_sm_proj_rad"]) + V_sm_proj_quad_rad)
    for e in range(P):
        F2_env_e = _up((_up(U_sm_env_all[e, :] * D_shift_diag) @ V_sm_proj_ub.T) * (1.0 + 16.0 * _EPS))
        M_F_c[e, :] = _up(M_F_c[e, :] + F2_env_e)

    # Local Volterra Lemma I-B bound eta_I_loc (DESIGN_v8 §2.2):
    # ||I_n F_e - F_e||_{L^2(e)} <= sqrt(h_e * pi / 4) * FAC_I * ||M_F_c[e, :]||_2
    # eta_I_loc = proj_norm_ub * sqrt(sum_e nu_loc[e]^2 * ||I_n F_e - F_e||_{L^2(e)}^2)
    panel_MF_l2 = _up(np.linalg.norm(M_F_c, axis=1) * (1.0 + 8.0 * N * _EPS))
    pi_q_up = _mp_up((iv.pi / 4).b)
    panel_In_l2 = _up(_up(_libm_up(np.sqrt(_up(h_pan * pi_q_up))) * FAC_I) * panel_MF_l2)
    nu_in_sq = _up(_up(nu_loc * panel_In_l2) ** 2)
    sum_nu_in_sq = _up(float(np.sum(nu_in_sq)) * (1.0 + 4.0 * P * _EPS))
    eta_I_loc = _up(proj_norm_ub * _libm_up(math.sqrt(sum_nu_in_sq)))

    if verbose:
        top_e = np.argsort(nu_loc * panel_In_l2)[::-1][:6]
        print(
            f"  [B1:LemmaI-B] {s_rho_checks_passed} E_rho_s domain checks passed ({time.time()-t0:.1f}s): "
            f"eta_I_loc={eta_I_loc:.3e} (top panels {list(top_e)}: {[f'{(nu_loc[i]*panel_In_l2[i]):.2e}' for i in top_e]})",
            flush=True,
        )

    # 7. Exact M_W(e, z) including Re(psi(tau) - psi(sigma)) - Re(z)*Re(tau - sigma) + |Im z|*|Im(tau - sigma)|
    #    (R1v8 S2-2: M_W(e, |z|=20) <= 355!)
    #    Also precompute discrete Chebyshev coefficients c_hat of I_n F_e for exact eta_V2 (injected into loc_r)!
    t_gl, w_gl = roots_legendre(nq)
    Phi_th = legvander(t_gl, nq - 1) * np.sqrt((2.0 * np.arange(nq) + 1.0) / 2.0)[None, :]
    # Exact Chebyshev transform on cosine nodes t_gl? Wait: I_n F_e in S:414 is a Legendre expansion in t!
    # Check S:414-417: E_sub maps nodal values at t_gl to Legendre series sum_{m=0}^{nq-1} c_m Phi_m(t),
    # and |Phi_m(t)| <= sqrt((2m+1)/2) * (rho_gl)^m for t in E_{5/4}!
    # Exact Legendre coefficients on panel e: C_leg_e = (Phi_th.T * w_gl[None, :]) @ F_def_Q[sl] (shape (nq, N))!
    # Wait: for GL-88 (exact to deg 175), Trefethen Thm 19.3 applies to W_z(tau_k, sigma(t_sub)) * (I_n F_e)(t_sub) * tau'(t_sub)
    # on t_sub in E_{5/4}! Under the subinterval map t_sub -> t = -1 + 0.5*(t_k + 1)*(1 + t_sub) subset [-1, 1],
    # since [ -1, t_k ] is a subinterval of [-1, 1], the image of E_{5/4}(t_sub) is contained INSIDE E_{5/4}(t)!
    # Therefore |I_n F_e(t(t_sub))| <= sum_{m=0}^{nq-1} |c_m| * sqrt((2m+1)/2) * (1.25)^m!
    # Even tighter: |I_n F_e(t(t_sub))| <= M_F_c[e, :] + |I_n F_e - F_e|? No, I_n F_e is a degree-(nq-1) polynomial,
    # whose bound on E_{5/4} from its EXACT discrete Legendre coeffs c_m is sum_m |c_m| * sqrt((2m+1)/2) * 1.25^m!
    # Let's compute that exact discrete bound per (e, j) AND check its size!
    F_def_Q = sys_d["F_def_Q"]
    F_def_rad_base = sys_d["F_def_rad"]
    C_th = Phi_th.T * w_gl[None, :]  # (nq, nq)
    iv.dps = 40
    mp.dps = 50
    leg_e54_fac = np.array(
        [_mp_up((iv.sqrt(iv.mpf(2 * m + 1) / 2) * (rho_iv ** m)).b) for m in range(nq)],
        dtype=np.float64,
    )
    InF_e54_ub = np.zeros((P, N), dtype=np.float64)
    abs_C_th = np.abs(C_th)
    for e in range(P):
        sl = slice(e * nq, (e + 1) * nq)
        c_mid = C_th @ F_def_Q[sl]  # (nq, N)
        # Include V_sm_proj_quad_rad propagated through F2 = U_sm D V_sm_proj^T in nodal error on panel e!
        f2_qrad_e = _up((_up(U_sm_env_all[e, :] * D_shift_diag) @ V_sm_proj_quad_rad.T) * (1.0 + 16.0 * _EPS))
        tot_nodal_rad = _up(_up(_up(F_def_rad_base[sl] + Q1_rad_mat[sl]) + Q2_rad_mat[sl]) + f2_qrad_e[None, :])
        c_rad = _up(
            _up((abs_C_th @ tot_nodal_rad) * (1.0 + 4.0 * nq * _EPS))
            + _up((8.0 * nq * _EPS) * (abs_C_th @ np.abs(F_def_Q[sl])))
        )
        InF_e54_ub[e, :] = _up((leg_e54_fac @ _up(np.abs(c_mid) + c_rad)) * (1.0 + 4.0 * nq * _EPS))

    # Precompute sharp panel-level Re(psi(tau) - psi(sig)) upper bounds for M_W(e, z):
    # - When one endpoint is real (Q3, eta_V2, Q4 carry), vertical Cauchy-Riemann uses 1 * psi_p_im_hi * im_span_e.
    # - When both endpoints are complex on the straight segment sigma(s) = a_e + s*(tau_c - a_e) in E_{5/4}(e)
    #   (Q4 self-integral), |Im(tau_c - sigma(s))| = (1-s)*|Im(tau_c)| <= im_span_e, while real-axis decomposition
    #   of Re(psi(tau_c) - psi(sigma(s))) uses 2 * psi_p_im_hi * im_span_e!
    D2_inf_ub = float(gb_ref["D2_inf_ub"])
    ext_over_e = _up(_up(0.5 * h_pan) * _up(COSH_9PI80 - 1.0))
    re_span_e = _up(h_pan * COSH_9PI80)
    im_span_e = _up(_up(0.5 * h_pan) * SINH_9PI80)
    psi_pos_1 = np.minimum(_up(psi_re_hi - psi_re_lo), _up(_up(D2_inf_ub * ext_over_e) + _up(psi_p_im_hi * im_span_e)))
    psi_pos_2 = np.minimum(_up(psi_re_hi - psi_re_lo), _up(_up(D2_inf_ub * ext_over_e) + _up(2.0 * _up(psi_p_im_hi * im_span_e))))

    def _M_W_panel(z: complex, both_complex: bool = False) -> np.ndarray:
        """Certified M_W(e, z) >= sup |W_z(tau, sig)| (R1v8 S2-2); both_complex=True for Q4 self-integral."""
        rez = float(np.real(z))
        imz = abs(float(np.imag(z)))
        re_z_term = _up((-rez) * re_span_e) if rez < 0.0 else _up(rez * ext_over_e)
        psi_pos_use = psi_pos_2 if both_complex else psi_pos_1
        arg_ub = _up(_up(psi_pos_use + re_z_term) + _up(imz * im_span_e))
        return _libm_up(np.exp(arg_ub))

    # Precompute causal carry decay matrix C_decay[e, e'] for e' < e (independent of z for Re z >= -0.035!):
    C_decay = np.zeros((P, P), dtype=np.float64)
    for e in range(1, P):
        for ep in range(e):
            d_hi = max(0.0, float(_dn(tau_breaks[e] - tau_breaks[ep + 1])))
            d_lo = max(0.0, float(_up(tau_breaks[e] - tau_breaks[ep])))
            e_hi = _libm_up(math.exp(_up(-_dn(gap0_lb * d_hi))))
            e_lo = _libm_dn(math.exp(_dn(-_up(gap0_lb * d_lo))))
            C_decay[e, ep] = _up(max(0.0, _up(e_hi - e_lo)) / gap0_lb)
    R_carry_entry_ub = _up((C_decay @ M_F_c) * (1.0 + 4.0 * P * _EPS))  # (P, N): z-independent for Re z >= -0.035!
    R_carry_l2 = _up(np.linalg.norm(R_carry_entry_ub, axis=1) * (1.0 + 8.0 * N * _EPS))

    def Q3_carry_rad_for_z(z: complex) -> np.ndarray:
        """Per-(panel e=0..P-2, col j=0..N-1) GL-104 Q3 carry error injected into pi_r."""
        MW = _M_W_panel(z, both_complex=False)  # (P,)
        # Q3 integrates W_z(b_e, sig(t)) * F_e(sig(t)) * tau'(t) on t in [-1, 1]
        fac_q3 = _up(_up(_up(FAC_Q134 * jac_const) * h_pan[:-1]) * MW[:-1])
        return _up(fac_q3[:, None] * M_F_c[:-1, :])

    def eta_V2_loc_rad_for_z(z: complex) -> np.ndarray:
        """Per-(node q=0..Q-1, col j=0..N-1) GL-88 local Volterra error injected into loc_r."""
        MW = _M_W_panel(z, both_complex=False)  # (P,)
        # Broadcast per panel e across its nq nodes (with exact (t_gl + 1)/2 scaling!)
        t_half = _up(0.5 * _up(t_gl + 1.0))  # (nq,) in (0, 1)
        out = np.empty((Q, N), dtype=np.float64)
        for e in range(P):
            sl = slice(e * nq, (e + 1) * nq)
            fac_e = _up(_up(_up(FAC_V2 * jac_const) * h_pan[e]) * MW[e])
            out[sl, :] = _up(_up(fac_e * t_half)[:, None] * InF_e54_ub[e, :][None, :])
        return out

    leg_lem_l2 = _up(float(np.linalg.norm(leg_lem_vec)) * (1.0 + 8.0 * m_pan * _EPS))

    def eval_eta_Q4(z: complex) -> float:
        """Certified post-projection GL-104 Q4 Frobenius error bound on Q_{104}[B_Q * R(z) F]."""
        MW_carry = _M_W_panel(z, both_complex=False)  # W_z(tau_c, a_e): a_e real
        MW_self = _M_W_panel(z, both_complex=True)    # W_z(tau_c, sigma(s)): both complex
        MR_l2 = _up(
            _up(MW_carry * R_carry_l2)
            + _up(MW_self * _up(_up(h_pan * COSH_9PI80) * panel_MF_l2))
        )
        per_e = _up(_up(_up(_up(FAC_Q134 * jac_const) * _libm_up(np.sqrt(h_pan))) * leg_lem_l2) * MR_l2)
        sq_sum = _up(float(np.sum(_up(per_e * per_e))) * (1.0 + 4.0 * P * _EPS))
        return _libm_up(math.sqrt(sq_sum))

    def eval_eps_trunc_post(z: complex) -> float:
        """Post-projection certified truncation error (eta_I_loc + eta_Q4(z)) added to eps_rump."""
        return _up(eta_I_loc + eval_eta_Q4(z))

    # Diagnostic summary at z = -0.035 and z = -0.035 + 20i
    z0_d = -0.035 + 0j
    z20_d = -0.035 + 20.0j
    MW_0 = _M_W_panel(z0_d)
    MW_20 = _M_W_panel(z20_d)
    q4_0 = eval_eta_Q4(z0_d)
    q4_20 = eval_eta_Q4(z20_d)
    v2_0_fro = float(np.linalg.norm(eta_V2_loc_rad_for_z(z0_d), "fro"))
    v2_20_fro = float(np.linalg.norm(eta_V2_loc_rad_for_z(z20_d), "fro"))
    q3_0_fro = float(np.linalg.norm(Q3_carry_rad_for_z(z0_d), "fro"))
    q3_20_fro = float(np.linalg.norm(Q3_carry_rad_for_z(z20_d), "fro"))
    vsm_fro = float(np.linalg.norm(V_sm_proj_quad_rad, "fro"))

    if verbose:
        print(
            f"  [B1:DONE] ({time.time()-t0:.1f}s) eta_I_loc={eta_I_loc:.3e}, Q4(0)={q4_0:.3e}, Q4(20)={q4_20:.3e}, "
            f"V2_F(0)={v2_0_fro:.3e}, V2_F(20)={v2_20_fro:.3e}, Q3_F(20)={q3_20_fro:.3e}, "
            f"max_MW(20)={float(np.max(MW_20)):.1f}, Vsm_F={vsm_fro:.3e}, eps_B={eps_B_ub:.3e}",
            flush=True,
        )

    mp.dps, iv.dps = old_mp, old_iv
    return {
        "method": "v8_certified_b1_direct_UQ_lemmaIB_Q2x",
        "rho_gl": rho_gl,
        "rho_u": rho_u,
        "G_rig": G_rig,
        "proj_norm_ub": proj_norm_ub,
        "delta_s_ub": delta_s_ub,
        "eps_B_ub": eps_B_ub,
        "krawczyk_arcs_verified": krawczyk_arcs_verified,
        "krawczyk_glues_verified": krawczyk_glues_verified,
        "min_complex_panel_sep_ratio": min_sep_ratio,
        "max_im_log_x": float(np.max(lx_im_hi)),
        "max_im_tau": im_tau_max,
        "gauss_infl_ub": gauss_infl,
        "max_MK_entry": max_MK_entry,
        "q2_u_rules_verified": q2_rules_verified,
        "q2x_join_rules_verified": q2x_join_rules_verified,
        "max_R_q2_24": max_R_q2_24,
        "s_rho_checks_passed": s_rho_checks_passed,
        "eta_I_loc": eta_I_loc,
        "eta_Q4_at_0": q4_0,
        "eta_Q4_at_20": q4_20,
        "eps_trunc_post_at_0": eval_eps_trunc_post(z0_d),
        "eps_trunc_post_at_20": eval_eps_trunc_post(z20_d),
        "max_MW_at_0": float(np.max(MW_0)),
        "max_MW_at_20": float(np.max(MW_20)),
        "Q1_rad_fro": float(np.linalg.norm(Q1_rad_mat, "fro")),
        "Q2_rad_fro": float(np.linalg.norm(Q2_rad_mat, "fro")),
        "V_sm_proj_quad_rad_fro": vsm_fro,
        "V2_rad_fro_at_0": v2_0_fro,
        "V2_rad_fro_at_20": v2_20_fro,
        "Q3_rad_fro_at_0": q3_0_fro,
        "Q3_rad_fro_at_20": q3_20_fro,
        "Q1_rad_mat": Q1_rad_mat,
        "Q2_rad_mat": Q2_rad_mat,
        "V_sm_proj_quad_rad": V_sm_proj_quad_rad,
        "Q3_carry_rad_for_z": Q3_carry_rad_for_z,
        "eta_V2_loc_rad_for_z": eta_V2_loc_rad_for_z,
        "eval_eta_Q4": eval_eta_Q4,
        "eval_eps_trunc_post": eval_eps_trunc_post,
        "elapsed_sec": time.time() - t0,
    }
