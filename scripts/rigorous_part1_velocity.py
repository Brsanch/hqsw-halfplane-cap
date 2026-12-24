#!/usr/bin/env python3
"""
Rigorous outward-rounded interval primitives, velocity enclosures, centre refinement,
and true continuum residual / Chebyshev-Parseval tail bounds for the HQSW alpha = 1/4
five-panel self-similar profile operator on unweighted ell^1(Idx).

Discharges:
  - Certified Gauss-Legendre nodes and weights via Intermediate Value Theorem brackets.
  - Exact algebraic polynomial substitution (degree <= 2N+2 on (N+2)-pt GL, zero analytic
    quadrature remainder) for all finite-panel Hilbert velocity integrals.
  - Fixed-eta analytic + complex Bernstein-ellipse enclosures for Far Panel 4 velocity
    and its exact DualIV p-derivative (via Cauchy's inequality on a complex p-disk).
  - Optional Newton proposal for exploration only. Certification reads fixed dyadics.
  - Step 1: rigorous enclosure of F(z_bar)|_S in f_mid +/- f_rad (hypothesis E1) and
    tailNorm_S(F(z_bar)) <= Y_tail (hypothesis E2) via ChebTail.fourier_tail_le.
"""
from __future__ import annotations

import math
import multiprocessing as mp_proc
import os
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from mpmath import iv, mp
from mpmath.libmp import from_int, mpf_lt, mpi_add, mpi_mul, mpi_sub

_NEG_ONE_MPF = from_int(-1)
_POS_ONE_MPF = from_int(1)
_ONE_MPI = (from_int(1), from_int(1))
_TWO_MPI = (from_int(2), from_int(2))
_ZERO_MPI = (from_int(0), from_int(0))
_STEP1_SUB_WORKER_FN = None


def _step1_pool_entry(idx: int):
    return _STEP1_SUB_WORKER_FN(idx)


# ---------------------------------------------------------------------------
# 1. Certified Gauss-Legendre Quadrature & Automatic Differentiation Types
# ---------------------------------------------------------------------------

def _iv_mid_rad(v: iv.mpf) -> tuple[iv.mpf, iv.mpf]:
    """Return exact zero-width midpoint m_iv and outward-rounded zero-width radius r_iv >= 0 enclosing v."""
    m_t = v.mid._mpi_[0]
    m_iv = iv.make_mpf((m_t, m_t))
    d_hi = (v - m_iv).b
    d_lo = (m_iv - v).b
    r_cand = d_hi if d_hi >= d_lo else d_lo
    if r_cand <= iv.mpf(0):
        return m_iv, iv.mpf(0)
    r_t = r_cand._mpi_[1]
    return m_iv, iv.make_mpf((r_t, r_t))


def iv_gl_certified(n: int, dps: int = 65) -> tuple[list[iv.mpf], list[iv.mpf]]:
    """
    Certify n-point Gauss-Legendre nodes and weights on [-1, 1] in outward-rounded
    mpmath.iv via Intermediate Value Theorem sign changes of P_n and exact interval
    enclosure of w_i = 2 / ((1 - x_i^2) * P'_n(x_i)^2).
    """
    old_mp, old_iv = mp.dps, iv.dps
    rad_exp = dps + int(0.55 * n) + 12
    extra = int(1.15 * n) + 30
    mp.dps = dps + extra + 12
    iv.dps = dps + extra

    beta = np.array([k / math.sqrt(4 * k * k - 1) for k in range(1, n)], dtype=np.float64)
    jac = np.diag(beta, 1) + np.diag(beta, -1)
    xs_f64 = np.sort(np.linalg.eigvalsh(jac))
    xs_mp = []
    for x0 in xs_f64:
        x = mp.mpf(float(x0))
        for _ in range(16):
            p0, p1 = mp.mpf(1), x
            for k in range(1, n):
                p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
            dp = n * (p0 - x * p1) / (1 - x * x)
            x = x - p1 / dp
        xs_mp.append(x)

    def eval_pn_iv(x_iv: iv.mpf) -> tuple[iv.mpf, iv.mpf]:
        p0, p1 = iv.mpf(1), x_iv
        for k in range(1, n):
            p0, p1 = p1, ((2 * k + 1) * x_iv * p1 - k * p0) / (k + 1)
        return p0, p1

    rad = mp.power(10, -rad_exp)
    nodes_iv = []
    weights_iv = []
    prev_hi = mp.mpf(-1)
    for x_c in xs_mp:
        x_lo = x_c - rad
        x_hi = x_c + rad
        if not (x_lo > prev_hi and x_hi < 1):
            raise AssertionError("Gauss-Legendre node brackets overlap or exit (-1, 1)")
        prev_hi = x_hi
        _, p_lo = eval_pn_iv(iv.mpf(x_lo))
        _, p_hi = eval_pn_iv(iv.mpf(x_hi))
        if not ((p_lo.b < 0 < p_hi.a) or (p_lo.a > 0 > p_hi.b)):
            raise AssertionError("IVT sign check failed for Gauss-Legendre root")
        x_box = iv.mpf([x_lo, x_hi])
        p_nm1, p_n = eval_pn_iv(x_box)
        if not (p_n.a <= 0 <= p_n.b):
            raise AssertionError("Certified root box fails to straddle zero")
        dp_box = n * (p_nm1 - x_box * p_n) / (1 - x_box ** 2)
        w_box = iv.mpf(2) / ((1 - x_box ** 2) * (dp_box ** 2))
        nodes_iv.append(x_box)
        weights_iv.append(w_box)

    mp.dps, iv.dps = old_mp, old_iv
    return [iv.mpf([x.a, x.b]) for x in nodes_iv], [iv.mpf([w.a, w.b]) for w in weights_iv]


class DualIV:
    """
    First-order automatic differentiation v + d*eps (eps^2 = 0) over mpmath.iv.
    Keep DualIV on the left of binary operations with iv.mpf.
    """
    __slots__ = ("v", "d")

    def __init__(self, v, d=None):
        self.v = v if isinstance(v, iv.mpf) else iv.mpf(v)
        self.d = (d if isinstance(d, iv.mpf) else iv.mpf(d)) if d is not None else iv.mpf(0)

    def __add__(self, o):
        return DualIV(self.v + o.v, self.d + o.d) if isinstance(o, DualIV) else DualIV(self.v + o, self.d)

    def __sub__(self, o):
        return DualIV(self.v - o.v, self.d - o.d) if isinstance(o, DualIV) else DualIV(self.v - o, self.d)

    def __neg__(self):
        return DualIV(-self.v, -self.d)

    def __mul__(self, o):
        return DualIV(self.v * o.v, self.v * o.d + self.d * o.v) if isinstance(o, DualIV) else DualIV(self.v * o, self.d * o)

    def __truediv__(self, o):
        if isinstance(o, DualIV):
            return DualIV(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v ** 2))
        return DualIV(self.v / o, self.d / o)

    def inv(self):
        return DualIV(iv.mpf(1) / self.v, -self.d / (self.v ** 2))

    def sqrt(self):
        sv = iv.sqrt(self.v)
        return DualIV(sv, self.d / (2 * sv))

    def log(self):
        return DualIV(iv.log(self.v), self.d / self.v)

    def exp(self):
        ev = iv.exp(self.v)
        return DualIV(ev, ev * self.d)

    def sin(self):
        return DualIV(iv.sin(self.v), iv.cos(self.v) * self.d)

    def cos(self):
        return DualIV(iv.cos(self.v), -iv.sin(self.v) * self.d)

    def pow_iv(self, exp_dual):
        e = exp_dual if isinstance(exp_dual, DualIV) else DualIV(exp_dual)
        return (e * self.log()).exp()


class BiDualIV:
    """
    Second-order bilinear automatic differentiation v + d1*e1 + d2*e2 + d12*e1*e2
    (e1^2 = e2^2 = 0) over mpmath.iv. Keep BiDualIV on the left of binary ops.
    """
    __slots__ = ("v", "d1", "d2", "d12")

    def __init__(self, v, d1=0, d2=0, d12=0):
        self.v = v if isinstance(v, iv.mpf) else iv.mpf(v)
        self.d1 = d1 if isinstance(d1, iv.mpf) else iv.mpf(d1)
        self.d2 = d2 if isinstance(d2, iv.mpf) else iv.mpf(d2)
        self.d12 = d12 if isinstance(d12, iv.mpf) else iv.mpf(d12)

    @staticmethod
    def sym(bound) -> iv.mpf:
        b = abs(bound).b if isinstance(bound, iv.mpf) else abs(mp.mpf(bound))
        return iv.mpf([-b, b])

    def __add__(self, o):
        return BiDualIV(self.v + o.v, self.d1 + o.d1, self.d2 + o.d2, self.d12 + o.d12) if isinstance(o, BiDualIV) else BiDualIV(self.v + o, self.d1, self.d2, self.d12)

    def __sub__(self, o):
        return BiDualIV(self.v - o.v, self.d1 - o.d1, self.d2 - o.d2, self.d12 - o.d12) if isinstance(o, BiDualIV) else BiDualIV(self.v - o, self.d1, self.d2, self.d12)

    def __neg__(self):
        return BiDualIV(-self.v, -self.d1, -self.d2, -self.d12)

    def __mul__(self, o):
        if isinstance(o, BiDualIV):
            return BiDualIV(
                self.v * o.v,
                self.v * o.d1 + self.d1 * o.v,
                self.v * o.d2 + self.d2 * o.v,
                self.v * o.d12 + self.d1 * o.d2 + self.d2 * o.d1 + self.d12 * o.v,
            )
        return BiDualIV(self.v * o, self.d1 * o, self.d2 * o, self.d12 * o)

    def inv(self):
        iv1 = iv.mpf(1) / self.v
        iv2 = iv1 ** 2
        iv3 = iv2 * iv1
        return BiDualIV(iv1, -iv2 * self.d1, -iv2 * self.d2, 2 * iv3 * self.d1 * self.d2 - iv2 * self.d12)

    def __truediv__(self, o):
        return self * o.inv() if isinstance(o, BiDualIV) else BiDualIV(self.v / o, self.d1 / o, self.d2 / o, self.d12 / o)

    def sqrt(self):
        sv = iv.sqrt(self.v)
        inv2s = iv.mpf(1) / (2 * sv)
        inv4s3 = inv2s / (2 * self.v)
        return BiDualIV(sv, inv2s * self.d1, inv2s * self.d2, inv2s * self.d12 - inv4s3 * self.d1 * self.d2)

    def log(self):
        iv1 = iv.mpf(1) / self.v
        iv2 = iv1 ** 2
        return BiDualIV(iv.log(self.v), self.d1 * iv1, self.d2 * iv1, self.d12 * iv1 - self.d1 * self.d2 * iv2)

    def exp(self):
        ev = iv.exp(self.v)
        return BiDualIV(ev, ev * self.d1, ev * self.d2, ev * (self.d12 + self.d1 * self.d2))

    def sin(self):
        sv, cv = iv.sin(self.v), iv.cos(self.v)
        return BiDualIV(sv, cv * self.d1, cv * self.d2, cv * self.d12 - sv * self.d1 * self.d2)

    def cos(self):
        sv, cv = iv.sin(self.v), iv.cos(self.v)
        return BiDualIV(cv, -sv * self.d1, -sv * self.d2, -sv * self.d12 - cv * self.d1 * self.d2)

    def pow_iv(self, exp_bd):
        e = exp_bd if isinstance(exp_bd, BiDualIV) else BiDualIV(exp_bd)
        return (e * self.log()).exp()


# ---------------------------------------------------------------------------
# 2. Complex Interval Helpers & Bernstein-Ellipse GL Remainder Theorem
# ---------------------------------------------------------------------------

def c_sqrt(z: iv.mpc) -> iv.mpc:
    """
    Principal holomorphic square root on {Re(z) > 0}. Enforcing z.real.a > 0 strictly
    on partial E_rho^+([a, b]) guarantees by the Harmonic Minimum Principle (and Schwarz /
    conjugate symmetry) that Re(z) > 0 throughout the entire filled ellipse E_rho([a, b]),
    certifying both branch-cut avoidance and Re(c_sqrt(z)) > 0 everywhere inside E_rho([a, b]).
    """
    if not (z.real.a > 0):
        raise AssertionError(f"c_sqrt fails Re(z) > 0: Re={z.real}, Im={z.imag}")
    return iv.exp(iv.mpf("0.5") * iv.log(z))


def c_pow(z: iv.mpc, expo) -> iv.mpc:
    """Principal holomorphic power z^expo on {Re(z) > 0}; asserts z.real.a > 0 strictly."""
    if not (z.real.a > 0):
        raise AssertionError(f"c_pow fails Re(z) > 0: Re={z.real}, Im={z.imag}")
    return iv.exp(expo * iv.log(z))


def _iv_sinh(y: iv.mpf) -> iv.mpf:
    """Exact zero-wrapping sinh(y) = (exp(y) - exp(-y)) / 2 on mpmath.iv."""
    return (iv.exp(y) - iv.exp(-y)) * iv.mpf("0.5")


def _iv_cosh(y: iv.mpf) -> iv.mpf:
    """Exact monotone-endpoint cosh(y) = cosh(|y|) >= 1 on mpmath.iv."""
    ay = abs(y)
    lo_v = mp.mpf(1) if ay.a == 0 else max(mp.mpf(1), ((iv.exp(iv.mpf(ay.a)) + iv.exp(-iv.mpf(ay.a))) * iv.mpf("0.5")).a)
    hi_v = ((iv.exp(iv.mpf(ay.b)) + iv.exp(-iv.mpf(ay.b))) * iv.mpf("0.5")).b
    return iv.mpf([lo_v, hi_v])


def c_sin(z: iv.mpc) -> iv.mpc:
    x, y = z.real, z.imag
    return iv.mpc(iv.sin(x) * _iv_cosh(y), iv.cos(x) * _iv_sinh(y))


def c_cos(z: iv.mpc) -> iv.mpc:
    x, y = z.real, z.imag
    return iv.mpc(iv.cos(x) * _iv_cosh(y), -iv.sin(x) * _iv_sinh(y))


def _clog1m_over_z(z: iv.mpc) -> iv.mpc:
    """Rigorous holomorphic enclosure of -log(1 - z) / z on C \\ [1, +inf)."""
    rz = abs(z).b
    if rz < mp.mpf("0.5"):
        r_iv = iv.mpf(rz)
        rad = ((r_iv ** 3) / (4 * (iv.mpf(1) - r_iv))).b
        return 1 + z * iv.mpf("0.5") + (z * z) / 3 + iv.mpc(iv.mpf([-rad, rad]), iv.mpf([-rad, rad]))
    return -iv.log(1 - z) / z


def _clog1p_over_z(z: iv.mpc) -> iv.mpc:
    """Rigorous holomorphic enclosure of log(1 + z) / z on C \\ (-inf, -1]."""
    rz = abs(z).b
    if rz < mp.mpf("0.5"):
        r_iv = iv.mpf(rz)
        rad = ((r_iv ** 3) / (4 * (iv.mpf(1) - r_iv))).b
        return 1 - z * iv.mpf("0.5") + (z * z) / 3 + iv.mpc(iv.mpf([-rad, rad]), iv.mpf([-rad, rad]))
    return iv.log(1 + z) / z


def joukowski_param(w: iv.mpc) -> iv.mpf:
    """
    Upper bound J_w >= 1 such that |T_k(w)| <= J_w^k and |T'_k(w)| <= k^2 * J_w^(k-1) for all k >= 1.
    Since phi(x, y) = (|x + i*y + 1| + |x + i*y - 1|) / 2 is increasing in |y| and convex in x,
    its global maximum over the rectangle [x_a, x_b] x [y_a, y_b] is attained at (x_a, y_m) or (x_b, y_m)
    where y_m = max(|y_a|, |y_b|).
    """
    xa = iv.mpf(w.real.a)
    xb = iv.mpf(w.real.b)
    ym2 = iv.mpf(max(abs(w.imag.a), abs(w.imag.b))) ** 2
    a_left = (iv.sqrt((xa + 1) ** 2 + ym2) + iv.sqrt((xa - 1) ** 2 + ym2)) * iv.mpf("0.5")
    a_right = (iv.sqrt((xb + 1) ** 2 + ym2) + iv.sqrt((xb - 1) ** 2 + ym2)) * iv.mpf("0.5")
    a_iv = iv.mpf(max(a_left.b, a_right.b, mp.mpf(1)))
    disc = a_iv ** 2 - iv.mpf(1)
    if disc.a < 0:
        disc = iv.mpf([0, max(disc.b, mp.mpf(0))])
    return a_iv + iv.sqrt(disc)


def bernstein_upper_half_boxes(a: iv.mpf, b: iv.mpf, rho: iv.mpf, n_ang: int = 16, n_rad: int = 4):
    """
    Cover the closed upper half of the filled Bernstein ellipse E_rho([a, b]) by polar boxes
    (interior + boundary) and separately return boundary boxes on partial E_rho^+([a, b]).
    By Schwarz reflection for real-valued analytic integrands, holomorphicity and modulus bounds
    on E_rho^+([a, b]) hold identically on all of E_rho([a, b]).
    """
    mid = (a + b) * iv.mpf("0.5")
    half = (b - a) * iv.mpf("0.5")
    pi_iv = iv.pi
    interior_boxes = []
    boundary_boxes = []
    for ia in range(n_ang):
        th_box = pi_iv * iv.mpf([ia / n_ang, (ia + 1) / n_ang])
        ct, st = iv.cos(th_box), iv.sin(th_box)
        for ir in range(n_rad):
            ra = iv.mpf(1) + (rho - iv.mpf(1)) * iv.mpf(ir) / n_rad
            rb = iv.mpf(1) + (rho - iv.mpf(1)) * iv.mpf(ir + 1) / n_rad
            r_box = iv.mpf([ra.a, rb.b])
            u_re = iv.mpf("0.5") * (r_box + iv.mpf(1) / r_box) * ct
            u_im = iv.mpf("0.5") * (r_box - iv.mpf(1) / r_box) * st
            interior_boxes.append(iv.mpc(mid + half * u_re, half * u_im))
        u_re_b = iv.mpf("0.5") * (rho + iv.mpf(1) / rho) * ct
        u_im_b = iv.mpf("0.5") * (rho - iv.mpf(1) / rho) * st
        boundary_boxes.append(iv.mpc(mid + half * u_re_b, half * u_im_b))
    return interior_boxes, boundary_boxes


def gl_rem_from_M(a: iv.mpf, b: iv.mpf, rho: iv.mpf, n_gl: int, M_sup: iv.mpf) -> iv.mpf:
    """
    Standard Bernstein-ellipse Gauss-Legendre remainder bound on [a, b]:
      |int_a^b phi(s) ds - Q_n(phi)| <= 4*(b - a)*M_sup / ((rho - 1) * rho^(2*n - 1)).
    Proof: expand phi((a+b)/2 + ((b-a)/2)*u) = sum_{m>=0} c_m T_m(u); |c_m| <= 2*M_sup / rho^m;
    Q_n integrates T_m exactly for m <= 2n - 1, and |int_{-1}^1 T_m - Q_n(T_m)| <= 4 for m >= 2n.
    """
    return (4 * (b - a) * M_sup) / ((rho - iv.mpf(1)) * (rho ** (2 * n_gl - 1)))


# ---------------------------------------------------------------------------
# 3. Zero-Wrapping Chebyshev Evaluation (iv.mpf and DualIV)
# ---------------------------------------------------------------------------

def iv_acos_nowrap(u: iv.mpf) -> iv.mpf:
    """Directed inverse on the nonempty part of u in [-1,1]."""
    left, right = max(u.a, iv.mpf(-1)), min(u.b, iv.mpf(1))
    if left > right:
        raise ValueError("no real acos argument")

    def angle(z):
        if z == 1:
            return iv.mpf(0)
        if z == -1:
            return iv.pi
        return iv.atan2(iv.sqrt((1 - z) * (1 + z)), z)

    return iv.mpf([angle(right).a, angle(left).b])


def _cheb_T_vec_mpi(N: int, u_mpi, prec: int) -> list:
    """Outward-rounded libmpi Chebyshev doubling [T_0(u), ..., T_N(u)] on u in [-1, 1]."""
    ua, ub = u_mpi
    if mpf_lt(ua, _NEG_ONE_MPF):
        ua = _NEG_ONE_MPF
    if mpf_lt(_POS_ONE_MPF, ub):
        ub = _POS_ONE_MPF
    uc = (ua, ub)
    res = [_ONE_MPI]
    if N == 0:
        return res
    res.append(uc)
    for n in range(2, N + 1):
        k = n >> 1
        if (n & 1) == 0:
            rk = res[k]
            v = mpi_sub(mpi_mul(_TWO_MPI, mpi_mul(rk, rk, prec), prec), _ONE_MPI, prec)
        else:
            v = mpi_sub(mpi_mul(_TWO_MPI, mpi_mul(res[k + 1], res[k], prec), prec), uc, prec)
        va, vb = v
        if mpf_lt(va, _NEG_ONE_MPF):
            va = _NEG_ONE_MPF
        if mpf_lt(_POS_ONE_MPF, vb):
            vb = _POS_ONE_MPF
        res.append((va, vb))
    return res


def _cheb_T_mpi_dispatch(N: int, u: iv.mpf, prec: int) -> list:
    if (u.b - u.a) < mp.mpf("1e-12"):
        return _cheb_T_vec_mpi(N, u._mpi_, prec)
    alpha = iv_acos_nowrap(u)
    return [_ONE_MPI] + [iv.cos(k * alpha)._mpi_ for k in range(1, N + 1)]


def cheb_T_vec_iv(N: int, u: iv.mpf) -> list[iv.mpf]:
    """
    Zero-wrapping [T_0(u), ..., T_N(u)] on u in [-1, 1].
    For point-like intervals (width < 1e-12), uses exact Chebyshev doubling
    T_{2k}(u) = 2*T_k(u)^2 - 1 and T_{2k+1}(u) = 2*T_{k+1}(u)*T_k(u) - u,
    which has logarithmic tree depth ceil(log2 N) <= 6 (width amplification <= 4^6 = 4096
    instead of (1+sqrt(2))^64 ~ 2.4e24) and zero transcendental calls.
    """
    if (u.b - u.a) < mp.mpf("1e-12"):
        return [iv.make_mpf(v) for v in _cheb_T_vec_mpi(N, u._mpi_, iv.prec)]
    alpha = iv_acos_nowrap(u)
    return [iv.mpf(1)] + [iv.cos(k * alpha) for k in range(1, N + 1)]


def cheb_T_and_dT_vec_iv(N: int, u: iv.mpf) -> tuple[list[iv.mpf], list[iv.mpf]]:
    """
    Zero-wrapping [T_0(u), ..., T_N(u)] and [T'_0(u), ..., T'_N(u)] on u in [-1, 1],
    using T'_k(cos alpha) = k * sin(k*alpha) / sin(alpha) with exact endpoint clamp |T'_k| <= k^2.
    """
    alpha = iv_acos_nowrap(u)
    Tv = [iv.mpf(1)] + [iv.cos(k * alpha) for k in range(1, N + 1)]
    sa = iv.sin(alpha)
    dTv = [iv.mpf(0)]
    if N >= 1:
        dTv.append(iv.mpf(1))
    use_trig = sa.a > mp.mpf("1e-5")
    for k in range(2, N + 1):
        k2 = mp.mpf(k * k)
        if use_trig:
            raw = k * iv.sin(k * alpha) / sa
            lo_v = max(raw.a, -k2)
            hi_v = min(raw.b, k2)
            dTv.append(iv.mpf([lo_v, hi_v]))
        else:
            dTv.append(iv.mpf([-k2, k2]))
    return Tv, dTv


def cheb_T_vec_dual(N: int, u_dual: DualIV) -> list[DualIV]:
    Tv, dTv = cheb_T_and_dT_vec_iv(N, u_dual.v)
    return [DualIV(Tv[k], dTv[k] * u_dual.d) for k in range(N + 1)]


def eval_cheb_clenshaw_iv(a_vec: list[iv.mpf], u: iv.mpf) -> iv.mpf:
    Tv = cheb_T_vec_iv(len(a_vec) - 1, u)
    return sum((a_vec[k] * Tv[k] for k in range(len(a_vec))), iv.mpf(0))


def eval_cheb_clenshaw_dual(a_vec: list[iv.mpf], u_dual: DualIV) -> DualIV:
    Tv_d = cheb_T_vec_dual(len(a_vec) - 1, u_dual)
    acc = DualIV(0)
    for k, ck in enumerate(a_vec):
        acc = acc + Tv_d[k] * ck
    return acc


# ---------------------------------------------------------------------------
# 4. Exact Finite-Panel Hilbert Velocity (68-pt GL, Zero Analytic Remainder)
# ---------------------------------------------------------------------------

def fin_panel_basis_row_iv(m: int, x: iv.mpf, Nm: int, edges: list[iv.mpf],
                           gl68, C_hp: iv.mpf) -> list[iv.mpf]:
    """
    Exact enclosure of [u_m(x; e_0), ..., u_m(x; e_{Nm})] for finite panel m in {0,1,2,3}.
    Via algebraic square-root substitutions xi = x +/- s^2, every integrand is an exact
    polynomial in s of degree 2*k + 2 <= 2*Nm + 2 <= 2*n_gl - 1 (for any n_gl >= Nm + 2),
    so Gauss-Legendre quadrature has identically ZERO analytic truncation error.
    Supports both a single (xg, wg) pair and a degree-matched dict {Nm: (xg, wg)}.
    """
    am, bm = edges[m], edges[m + 1]
    hm = bm - am
    inv_hm = iv.mpf(1) / hm
    xg, wg = gl68[Nm] if isinstance(gl68, dict) else gl68
    if len(xg) < Nm + 2:
        raise AssertionError(f"Degree-exact finite panel GL requires n_gl >= {Nm + 2}, got {len(xg)}")
    prec = iv.prec

    if x.a == 0 and x.b == 0:
        if m == 0:
            sb = iv.sqrt(bm)
            return [(-C_hp) * (-2 * sb / (4 * k * k - 1)) for k in range(Nm + 1)]
        t0 = iv.sqrt(am)
        dt = hm / (iv.sqrt(bm) + t0)
        res_m = [_ZERO_MPI] * (Nm + 1)
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            dxi = dt * tau * (2 * t0 + dt * tau)
            u = 2 * dxi * inv_hm - iv.mpf(1)
            wt_m = (dt * wq)._mpi_
            Tv_m = _cheb_T_mpi_dispatch(Nm, u, prec)
            for k in range(Nm + 1):
                res_m[k] = mpi_add(res_m[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        neg_chp_m = (-C_hp)._mpi_
        return [iv.make_mpf(mpi_mul(neg_chp_m, v, prec)) for v in res_m]

    res_img = [_ZERO_MPI] * (Nm + 1)

    # Image integral: -int_{am}^{bm} xi * T_k(u(xi)) / sqrt(x + xi) dxi
    s0_img = iv.sqrt(x + am)
    ds_img = hm / (iv.sqrt(x + bm) + s0_img)
    for xq, wq in zip(xg, wg):
        tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
        dxi = ds_img * tau * (2 * s0_img + ds_img * tau)
        xi = am + dxi
        u = 2 * dxi * inv_hm - iv.mpf(1)
        wt_m = (-ds_img * wq * xi)._mpi_
        Tv_m = _cheb_T_mpi_dispatch(Nm, u, prec)
        for k in range(Nm + 1):
            res_img[k] = mpi_add(res_img[k], mpi_mul(wt_m, Tv_m[k], prec), prec)

    # Principal integral: +int_{am}^{bm} xi * T_k(u(xi)) / sqrt(|x - xi|) dxi
    # Evaluate every regime intersecting x = [x.a, x.b] and take their componentwise hull
    # so endpoints with 1-ulp interval width (e.g. 1/20) and boundary-touching boxes are exact.
    p_candidates = []

    if x.a <= am.b:
        x_left = iv.mpf([x.a, min(x.b, am.b)])
        d_lo = am - x_left
        d_lo = iv.mpf([max(d_lo.a, mp.mpf(0)), max(d_lo.b, mp.mpf(0))])
        d_hi = bm - x_left
        d_hi = iv.mpf([max(d_hi.a, mp.mpf(0)), max(d_hi.b, mp.mpf(0))])
        s0 = iv.sqrt(d_lo)
        ds = hm / (iv.sqrt(d_hi) + s0)
        acc_l = [_ZERO_MPI] * (Nm + 1)
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            dxi = ds * tau * (2 * s0 + ds * tau)
            xi = am + dxi
            u = 2 * dxi * inv_hm - iv.mpf(1)
            wt_m = (ds * wq * xi)._mpi_
            Tv_m = _cheb_T_mpi_dispatch(Nm, u, prec)
            for k in range(Nm + 1):
                acc_l[k] = mpi_add(acc_l[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        p_candidates.append([iv.make_mpf(v) for v in acc_l])

    if x.b >= am.a and x.a <= bm.b:
        x_in = iv.mpf([max(x.a, am.a), min(x.b, bm.b)])
        hL = x_in - am
        hL = iv.mpf([max(hL.a, mp.mpf(0)), min(max(hL.b, mp.mpf(0)), hm.b)])
        hR = bm - x_in
        hR = iv.mpf([max(hR.a, mp.mpf(0)), min(max(hR.b, mp.mpf(0)), hm.b)])
        acc_in = [_ZERO_MPI] * (Nm + 1)
        shL = iv.sqrt(hL)
        if shL.b > 0:
            for xq, wq in zip(xg, wg):
                tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
                om_t2 = (iv.mpf(1) - tau) * (iv.mpf(1) + tau)
                dxi = hL * om_t2
                xi = am + dxi
                u = 2 * dxi * inv_hm - iv.mpf(1)
                wt_m = (shL * wq * xi)._mpi_
                Tv_m = _cheb_T_mpi_dispatch(Nm, u, prec)
                for k in range(Nm + 1):
                    acc_in[k] = mpi_add(acc_in[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        shR = iv.sqrt(hR)
        if shR.b > 0:
            for xq, wq in zip(xg, wg):
                tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
                dxi = hL + hR * (tau ** 2)
                xi = am + dxi
                u = 2 * dxi * inv_hm - iv.mpf(1)
                wt_m = (shR * wq * xi)._mpi_
                Tv_m = _cheb_T_mpi_dispatch(Nm, u, prec)
                for k in range(Nm + 1):
                    acc_in[k] = mpi_add(acc_in[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        p_candidates.append([iv.make_mpf(v) for v in acc_in])

    if x.b >= bm.a:
        x_right = iv.mpf([max(x.a, bm.a), x.b])
        d_lo = x_right - bm
        d_lo = iv.mpf([max(d_lo.a, mp.mpf(0)), max(d_lo.b, mp.mpf(0))])
        d_hi = x_right - am
        d_hi = iv.mpf([max(d_hi.a, mp.mpf(0)), max(d_hi.b, mp.mpf(0))])
        s0 = iv.sqrt(d_lo)
        ds = hm / (iv.sqrt(d_hi) + s0)
        acc_r = [_ZERO_MPI] * (Nm + 1)
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            dxi = hm - ds * tau * (2 * s0 + ds * tau)
            xi = am + dxi
            u = 2 * dxi * inv_hm - iv.mpf(1)
            wt_m = (ds * wq * xi)._mpi_
            Tv_m = _cheb_T_mpi_dispatch(Nm, u, prec)
            for k in range(Nm + 1):
                acc_r[k] = mpi_add(acc_r[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        p_candidates.append([iv.make_mpf(v) for v in acc_r])

    pref = -C_hp / x
    out = []
    for k in range(Nm + 1):
        img_k = iv.make_mpf(res_img[k])
        if len(p_candidates) == 1:
            p_k = p_candidates[0][k]
        else:
            p_k = iv.mpf([min(c[k].a for c in p_candidates), max(c[k].b for c in p_candidates)])
        out.append(pref * (img_k + p_k))
    return out


def fin_panel_basis_row_dual(m: int, x_dual: DualIV, Nm: int, edges: list[iv.mpf],
                             gl68, C_hp: iv.mpf) -> list[DualIV]:
    """
    Exact DualIV enclosure of [u_m(x_dual; e_0), ..., u_m(x_dual; e_{Nm})] with respect to
    x_dual (e.g. x_dual = x_q(theta_dual) or x(y, p_dual)). Zero analytic quadrature error.
    """
    am, bm = edges[m], edges[m + 1]
    hm = bm - am
    inv_hm = iv.mpf(1) / hm
    xg, wg = gl68[Nm] if isinstance(gl68, dict) else gl68
    D1 = DualIV(1)
    res = [DualIV(0) for _ in range(Nm + 1)]

    # Image integral
    s0_img = (x_dual + am).sqrt()
    ds_img = ((x_dual + bm).sqrt() + s0_img).inv() * hm
    for xq, wq in zip(xg, wg):
        tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
        dxi = (s0_img * 2 + ds_img * tau) * (ds_img * tau)
        xi = dxi + am
        u = dxi * (2 * inv_hm) - iv.mpf(1)
        wt = (ds_img * xi) * (-wq)
        Tv = cheb_T_vec_dual(Nm, u)
        for k in range(Nm + 1):
            res[k] = res[k] + wt * Tv[k]

    x = x_dual.v
    if x.b <= am.a:
        s0 = (DualIV(am) - x_dual).sqrt()
        ds = ((DualIV(bm) - x_dual).sqrt() + s0).inv() * hm
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            dxi = (s0 * 2 + ds * tau) * (ds * tau)
            xi = dxi + am
            u = dxi * (2 * inv_hm) - iv.mpf(1)
            wt = (ds * xi) * wq
            Tv = cheb_T_vec_dual(Nm, u)
            for k in range(Nm + 1):
                res[k] = res[k] + wt * Tv[k]
    elif x.a >= bm.b:
        s0 = (x_dual - bm).sqrt()
        ds = ((x_dual - am).sqrt() + s0).inv() * hm
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            dxi = DualIV(hm) - (s0 * 2 + ds * tau) * (ds * tau)
            xi = dxi + am
            u = dxi * (2 * inv_hm) - iv.mpf(1)
            wt = (ds * xi) * wq
            Tv = cheb_T_vec_dual(Nm, u)
            for k in range(Nm + 1):
                res[k] = res[k] + wt * Tv[k]
    elif x.a > am.b and x.b < bm.a:
        hL = x_dual - am
        shL = hL.sqrt()
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            om_t2 = (iv.mpf(1) - tau) * (iv.mpf(1) + tau)
            dxi = hL * om_t2
            xi = dxi + am
            u = dxi * (2 * inv_hm) - iv.mpf(1)
            wt = (shL * xi) * wq
            Tv = cheb_T_vec_dual(Nm, u)
            for k in range(Nm + 1):
                res[k] = res[k] + wt * Tv[k]
        hR = DualIV(bm) - x_dual
        shR = hR.sqrt()
        for xq, wq in zip(xg, wg):
            tau = (iv.mpf(1) + xq) * iv.mpf("0.5")
            dxi = hL + hR * (tau ** 2)
            xi = dxi + am
            u = dxi * (2 * inv_hm) - iv.mpf(1)
            wt = (shR * xi) * wq
            Tv = cheb_T_vec_dual(Nm, u)
            for k in range(Nm + 1):
                res[k] = res[k] + wt * Tv[k]
    else:
        raise ValueError(f"DualIV interval x={x} touches panel {m} boundary; keep interior boxes open")

    pref = x_dual.inv() * (-C_hp)
    return [pref * v for v in res]


# ---------------------------------------------------------------------------
# 5. Certified Far-Panel Velocity & Exact DualIV p-Derivative (Fixed-eta)
# ---------------------------------------------------------------------------

def _diff_even_scalar_hi(r_iv: iv.mpf) -> iv.mpf:
    """Exact monotone upper bound on 2 / (sqrt(1-r)*sqrt(1+r)*(sqrt(1-r)+sqrt(1+r))) on [0, r_iv.b]."""
    rh = iv.mpf(r_iv.b)
    u2 = rh ** 2
    su = iv.sqrt(iv.mpf(1) - u2)
    return iv.mpf(2) / (su * iv.sqrt(iv.mpf(2) + 2 * su))


def _far_eta_subpanels_x_lt_4(x_iv: iv.mpf, beta_iv: iv.mpf, d0_pow: int = 10) -> list[tuple[iv.mpf, iv.mpf]]:
    """Dyadic grading toward eta = 0 AND toward eta_ext = (17 / (1 + x^2))^(+beta) near x -> 4^-."""
    pts = [iv.mpf(2) ** (-j) for j in range(d0_pow, 1, -1)]  # 2^-d0_pow .. 1/4
    # Mesh heuristics only. Freeze the panel-wide choice across precisions.
    yx_f = 0.90625 if x_iv == 3 else ((1.0 + float(x_iv.b) ** 2) / 17.0) ** (+float(beta_iv.mid))
    gap = min(max(1.0 - yx_f, 1e-6), 0.125)
    cur = 1.0 - gap
    if cur > 0.25:
        tail_pts = []
        while cur > 0.25:
            tail_pts.append(iv.mpf(cur))
            cur = 1.0 - 2.0 * (1.0 - cur)
        pts.extend(reversed(tail_pts))
    else:
        pts.append(iv.mpf("0.5"))
    pts.append(iv.mpf(1))
    clean = [pts[0]]
    for pt in pts[1:]:
        if pt.a > clean[-1].b + mp.mpf("1e-12"):
            clean.append(pt)
    if clean[-1] != iv.mpf(1):
        clean[-1] = iv.mpf(1)
    return list(zip(clean[:-1], clean[1:]))


def _rule_key(rule):
    """Cache the exact quadrature rule, including all node and weight endpoints."""
    nodes, weights = rule
    return tuple((x._mpi_, w._mpi_) for x, w in zip(nodes, weights, strict=True))


_FAR_XLT3_CACHE: dict = {}


def _get_far_xlt3_table(p_iv: iv.mpf, Nf: int, gl32, gl18, C_hp: iv.mpf):
    """
    Cache x-independent outward-rounded eta-quadrature quantities for 0 < x <= 3.0
    (where _far_eta_subpanels_x_lt_4 is identically independent of x).
    """
    prec = iv.prec
    xg32, wg32 = gl32
    xg18, wg18 = gl18
    if 2 * len(xg18) - 1 < Nf:
        raise ValueError(f"Micro-collar GL rule too low for Nf={Nf}: 2*{len(xg18)}-1 < {Nf}")
    key = (prec, p_iv._mpi_, C_hp._mpi_, Nf, _rule_key(gl32), _rule_key(gl18))
    cached = _FAR_XLT3_CACHE.get(key)
    if cached is not None:
        return cached
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    R_mb = R ** (-beta)
    pref = -C_hp * R_mb / (2 * beta)
    d0 = iv.mpf(2) ** (-12)
    mid_c, half_c = d0 * iv.mpf("0.5"), d0 * iv.mpf("0.5")
    mc_mpi = [_ZERO_MPI] * (Nf + 1)
    for xq, wq in zip(xg18, wg18):
        eta = mid_c + half_c * xq
        wt_m = (pref * half_c * wq)._mpi_
        Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
        for k in range(Nf + 1):
            mc_mpi[k] = mpi_add(mc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)

    subs = _far_eta_subpanels_x_lt_4(iv.mpf("3.0"), beta, d0_pow=12)
    nodes_data = []
    for ea, eb in subs:
        mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
        for xq, wq in zip(xg32, wg32):
            eta = mid + half * xq
            yb_R = (eta ** ib) / R
            om = iv.mpf(1) - yb_R
            rfac = (eta ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om)
            wt_base = pref * half * wq * (om ** iv.mpf("-0.75"))
            Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
            nodes_data.append((wt_base, rfac, Tv_m))

    val = (mc_mpi, nodes_data)
    if len(_FAR_XLT3_CACHE) > 8:
        _FAR_XLT3_CACHE.clear()
    _FAR_XLT3_CACHE[key] = val
    return val


_FAR_YTARGET_AB_CACHE: dict = {}


def _get_far_ytarget_ab_table(p_iv: iv.mpf, gl32, gl18):
    prec = iv.prec
    xg32, wg32 = gl32
    xg18, wg18 = gl18
    key = (prec, p_iv._mpi_, _rule_key(gl32), _rule_key(gl18))
    cached = _FAR_YTARGET_AB_CACHE.get(key)
    if cached is not None:
        return cached
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    d0_pow = 12
    d0 = iv.mpf(2) ** (-d0_pow)
    mid_c, half_c = d0 * iv.mpf("0.5"), d0 * iv.mpf("0.5")
    mc_nodes = [(mid_c + half_c * xq, half_c * wq) for xq, wq in zip(xg18, wg18)]

    a_nodes = []
    for j in range(d0_pow, 1, -1):
        ta, tb = iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))
        mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
        for xq, wq in zip(xg32, wg32):
            tau = mid + half * xq
            tib = tau ** ib
            thib = tau ** (ib * iv.mpf("0.5"))
            a_nodes.append((tau, tib, thib, half * wq))

    b_nodes = []
    for js in range(4):
        sa, sb = iv.mpf(js) / 4, iv.mpf(js + 1) / 4
        mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
        for xq, wq in zip(xg32, wg32):
            s = mid + half * xq
            s2_v = s ** 2
            tau = iv.mpf(1) - iv.mpf("0.5") * s2_v
            tib = tau ** ib
            tmib = iv.mpf(1) / tib
            tm075 = iv.sqrt(tmib * iv.sqrt(tmib))
            om_t = iv.mpf(1) - tib
            b_nodes.append((tau, tmib, tm075, om_t, s, s2_v, half * wq))

    val = (mc_nodes, a_nodes, b_nodes)
    if len(_FAR_YTARGET_AB_CACHE) > 8:
        _FAR_YTARGET_AB_CACHE.clear()
    _FAR_YTARGET_AB_CACHE[key] = val
    return val


def _s_subpanels_near_4(x_iv: iv.mpf) -> list[tuple[iv.mpf, iv.mpf, str]]:
    """
    Partition s in [0, 1/sqrt(2)] (eta = 1 - s^2 in [1/2, 1]) when 3.95 <= x_iv.b < 4.
    Grades s_0 <= 0.10 * sqrt(4 - x_iv.b) so that EVERY Bernstein ellipse E_rho([sa, sb])
    has Re(xi(1 - s^2) - x_iv) > 0 strictly all the way down to 4 - x ~ 10^-30.
    """
    dx_min = float((iv.mpf(4) - iv.mpf(x_iv.b)).a)
    if dx_min <= 0.0:
        raise ValueError(f"Expected x_iv.b < 4 strictly, got x_iv={x_iv}")
    s0_f = min(0.05, 0.10 * math.sqrt(dx_min))
    k_max = max(5, int(math.ceil(-math.log2(s0_f))))
    s_max = iv.mpf(1) / iv.sqrt(iv.mpf(2))
    out: list[tuple[iv.mpf, iv.mpf, str]] = [(iv.mpf(0), iv.mpf(2) ** (-k_max), "2.0")]
    for j in range(k_max, 3, -1):
        out.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1)), "1.8"))
    s_lo = iv.mpf("0.125")
    for js in range(6):
        sa = s_lo + (s_max - s_lo) * js / 6
        sb = s_lo + (s_max - s_lo) * (js + 1) / 6
        out.append((sa, sb, "1.8"))
    return out


def _rule_owner(y_target, x_fixed, owner):
    """Select all inner mesh decisions on the box that pays the remainder."""
    if (x_fixed is None) == (y_target is None):
        raise ValueError("expected exactly one target coordinate")
    target = x_fixed if y_target is None else y_target
    box = target if owner is None else owner
    if not (box.a <= target.a and target.b <= box.b):
        raise ValueError(f"target {target} outside quadrature owner {box}")
    if y_target is not None:
        if not (box.a > 0 and box.b <= 1):
            raise ValueError("expected 0 < y <= 1")
        return box
    if not (box.a >= 0 and (box.b < 4 or box == 4)):
        raise ValueError("junction requires a separate x = 4 rule")
    if target == 0 and box != 0:
        raise ValueError("x = 0 uses a separate rule")
    return iv.mpf(3) if box.b <= 3 else box


def _far_target_split(box):
    return min(iv.mpf(1), 2 * box.b)


def _far_c2_points(top):
    """Exact binary breakpoints, including even a very short final strip."""
    if not (top.a == top.b and 0 < top.a <= 1):
        raise ValueError("expected a positive point split")
    pts = [top]
    cur = float(top.b)
    if cur <= 0:
        raise ValueError("split underflow")
    while True:
        nxt = cur * 2.0 if cur < 0.2 else cur + 0.18
        if nxt >= 0.96:
            break
        pts.append(iv.mpf(nxt))
        cur = nxt
    if top.a < 1:
        pts.append(iv.mpf(1))
    return pts


def far_panel_basis_row_iv(y_target: iv.mpf | None, x_fixed: iv.mpf | None, p_iv: iv.mpf, Nf: int,
                           gl32: tuple[list[iv.mpf], list[iv.mpf]], gl18: tuple[list[iv.mpf], list[iv.mpf]],
                           C_hp: iv.mpf, certify_rem: bool = True, only_rem: bool = False, *, owner: iv.mpf | None = None) -> list[iv.mpf]:
    """
    Rigorous interval enclosure of [u_4(x; e_0, p), ..., u_4(x; e_{Nf}, p)] in fixed-eta coordinates.
    - Micro-collar eta in [0, 2^-10] (or tau in [0, 2^-10]): constant kernel part integrated EXACTLY
      by 26-pt GL (2*26 - 1 = 51 >= 48 = Nf), plus exact even-r scalar bound on |ker(eta) - ker(0)|.
    - Smooth subintervals: higher-order GL + rigorous complex Bernstein-ellipse remainder bound across all
      modes k = 0..Nf simultaneously via Joukowski bound |T_k(2*eta - 1)| <= J^k.
    If only_rem=True, skips the real GL point loop and returns only the certified remainder radii rem_vec.
    """
    rule_box = _rule_owner(y_target, x_fixed, owner)
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    R_mb = R ** (-beta)
    xg32, wg32 = gl32
    xg18, wg18 = gl18
    if 2 * len(xg18) - 1 < Nf:
        raise ValueError(f"Micro-collar GL rule too low for Nf={Nf}: 2*{len(xg18)}-1 < {Nf}")
    d0_pow = 12
    d0 = iv.mpf(2) ** (-d0_pow)
    res = [iv.mpf(0)] * (Nf + 1)
    rem_vec = [iv.mpf(0)] * (Nf + 1)

    def add_micro_collar_eta(scale_y: iv.mpf, pref_iv: iv.mpf, ker_diff_hi: iv.mpf):
        if not only_rem:
            mid_c, half_c = d0 * iv.mpf("0.5"), d0 * iv.mpf("0.5")
            for xq, wq in zip(xg18, wg18):
                t = mid_c + half_c * xq
                eta = scale_y * t
                Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                wt = pref_iv * scale_y * half_c * wq
                for k in range(Nf + 1):
                    res[k] += wt * Tv[k]
        rad_c = (abs(pref_iv) * scale_y * d0 * ker_diff_hi).b
        for k in range(Nf + 1):
            rem_vec[k] += rad_c

    def add_bernstein_rem_eta(ea: iv.mpf, eb: iv.mpf, rho_val: str, complex_ker_fn, eta_from_z_fn=None):
        if not certify_rem:
            return
        rho = iv.mpf(rho_val)
        _, bnd_boxes = bernstein_upper_half_boxes(ea, eb, rho, n_ang=8, n_rad=1)
        max_by_k = [iv.mpf(0)] * (Nf + 1)
        for zb in bnd_boxes:
            kv = abs(complex_ker_fn(zb))
            eta_z = zb if eta_from_z_fn is None else eta_from_z_fn(zb)
            Jw = joukowski_param(2 * eta_z - 1)
            jp = iv.mpf(1)
            for k in range(Nf + 1):
                cand = (kv * jp).b
                if cand > max_by_k[k].b:
                    max_by_k[k] = iv.mpf(cand)
                jp = jp * Jw
        for k in range(Nf + 1):
            rem_vec[k] += gl_rem_from_M(ea, eb, rho, len(xg32), max_by_k[k]).b

    if y_target is None and x_fixed is not None and x_fixed.a == 0 and x_fixed.b == 0:
        pref0 = -C_hp * R_mb / (2 * beta)
        yb0_hi = iv.mpf(((d0 ** ib) / R).b)
        kdiff0 = ((iv.mpf(1) - yb0_hi) ** iv.mpf("-0.75") - iv.mpf(1)).b
        add_micro_collar_eta(iv.mpf(1), pref0, iv.mpf(kdiff0))
        subs = [(iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))) for j in range(d0_pow, 0, -1)]
        ib_c = iv.mpc(ib)
        pref0_c = iv.mpc(pref0)
        for ea, eb in subs:
            if not only_rem:
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    om = iv.mpf(1) - (eta ** ib) / R
                    wt = pref0 * half * wq * (om ** iv.mpf("-0.75"))
                    Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                    for k in range(Nf + 1):
                        res[k] += wt * Tv[k]
            add_bernstein_rem_eta(
                ea, eb, "2.5",
                lambda zc: pref0_c * c_pow(1 - c_pow(zc, ib_c) / 17, iv.mpf("-0.75")),
            )
        if only_rem:
            return rem_vec
        return [res[k] + iv.mpf([-rem_vec[k].b, rem_vec[k].b]) for k in range(Nf + 1)]

    if y_target is None and x_fixed is not None:
        x = x_fixed
        if rule_box.b < mp.mpf("3.95"):
            if (not certify_rem) and (not only_rem) and x.a > 0 and rule_box.b <= 3:
                prec = iv.prec
                mc_mpi, nodes_data = _get_far_xlt3_table(p_iv, Nf, gl32, gl18, C_hp)
                acc_mpi = list(mc_mpi)
                for wt_base, rfac, Tv_m in nodes_data:
                    r = x * rfac
                    s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
                    wt_m = (wt_base * (2 / (s1 * s2 * (s1 + s2))))._mpi_
                    for k in range(Nf + 1):
                        acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
                return [iv.make_mpf(v) for v in acc_mpi]

            pref = -C_hp * R_mb / (2 * beta)
            yb0 = iv.mpf(((d0 ** ib) / R).b)
            om0 = iv.mpf(1) - yb0
            r0 = iv.mpf(x.b) * (d0 ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om0)
            kmax0 = (om0 ** iv.mpf("-0.75")) * _diff_even_scalar_hi(r0)
            add_micro_collar_eta(iv.mpf(1), pref, (kmax0 - iv.mpf(1)).b)
            subs = _far_eta_subpanels_x_lt_4(rule_box, beta, d0_pow=d0_pow)
            ib_c, x_c, pref_c = iv.mpc(ib), iv.mpc(x), iv.mpc(pref)
            prec = iv.prec
            acc_mpi = [v._mpi_ for v in res]
            for ea, eb in subs:
                if not only_rem:
                    mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                    for xq, wq in zip(xg32, wg32):
                        eta = mid + half * xq
                        yb_R = (eta ** ib) / R
                        om = iv.mpf(1) - yb_R
                        r = x * (eta ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om)
                        s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
                        diff = 2 / (s1 * s2 * (s1 + s2))
                        wt_m = (pref * half * wq * (om ** iv.mpf("-0.75")) * diff)._mpi_
                        Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
                        for k in range(Nf + 1):
                            acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)

                def _ker_xlt4(zc):
                    ybr = c_pow(zc, ib_c) / 17
                    omc = 1 - ybr
                    rc = x_c * c_pow(zc, ib_c * iv.mpf("0.5")) / c_sqrt(17 * omc)
                    sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                    return pref_c * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

                add_bernstein_rem_eta(ea, eb, "1.8", _ker_xlt4)
            if only_rem:
                return rem_vec
            return [iv.make_mpf(acc_mpi[k]) + iv.mpf([-rem_vec[k].b, rem_vec[k].b]) for k in range(Nf + 1)]

        if rule_box.b < 4:
            # 3.95 <= x.b < 4 (near junction x -> 4^- on Panel 3):
            # Split eta in [0, 1/2] + s = sqrt(1 - eta) in [0, 1/sqrt(2)] graded to sqrt(4 - x.b)!
            pref = -C_hp * R_mb / (2 * beta)
            yb0 = iv.mpf(((d0 ** ib) / R).b)
            om0 = iv.mpf(1) - yb0
            r0 = iv.mpf(x.b) * (d0 ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om0)
            kmax0 = (om0 ** iv.mpf("-0.75")) * _diff_even_scalar_hi(r0)
            add_micro_collar_eta(iv.mpf(1), pref, (kmax0 - iv.mpf(1)).b)
            subs1 = [(iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))) for j in range(d0_pow, 1, -1)]
            ib_c, x_c, pref_c = iv.mpc(ib), iv.mpc(x), iv.mpc(pref)
            for ea, eb in subs1:
                if not only_rem:
                    mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                    for xq, wq in zip(xg32, wg32):
                        eta = mid + half * xq
                        yb_R = (eta ** ib) / R
                        om = iv.mpf(1) - yb_R
                        r = x * (eta ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om)
                        s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
                        diff = 2 / (s1 * s2 * (s1 + s2))
                        wt = pref * half * wq * (om ** iv.mpf("-0.75")) * diff
                        Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                        for k in range(Nf + 1):
                            res[k] += wt * Tv[k]

                def _ker_near4_lo(zc):
                    ybr = c_pow(zc, ib_c) / 17
                    omc = 1 - ybr
                    rc = x_c * c_pow(zc, ib_c * iv.mpf("0.5")) / c_sqrt(17 * omc)
                    sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                    return pref_c * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

                add_bernstein_rem_eta(ea, eb, "2.0", _ker_near4_lo)

            pref_hi = (-C_hp) * (R ** (iv.mpf(1) - p_iv * iv.mpf("0.5"))) / (2 * beta)
            pref_hi_c = iv.mpc(pref_hi)
            for sa, sb, rho_s in _s_subpanels_near_4(rule_box):
                if not only_rem:
                    mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                    for xq, wq in zip(xg32, wg32):
                        s = mid + half * xq
                        eta = iv.mpf(1) - s ** 2
                        emib = eta ** (-ib)
                        xi = iv.sqrt(R * emib - iv.mpf(1))
                        sd, ss = iv.sqrt(xi - x), iv.sqrt(xi + x)
                        kern_s = (4 * s) / (sd * ss * (ss + sd))
                        wt = pref_hi * half * wq * (eta ** (-iv.mpf("0.75") * ib)) * kern_s
                        Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                        for k in range(Nf + 1):
                            res[k] += wt * Tv[k]

                def _ker_near4_s(sc):
                    etac = 1 - sc * sc
                    emib = c_pow(etac, -ib_c)
                    xic = c_sqrt(17 * emib - 1)
                    sdc, ssc = c_sqrt(xic - x_c), c_sqrt(xic + x_c)
                    return pref_hi_c * c_pow(etac, -iv.mpf("0.75") * ib_c) * ((4 * sc) / (sdc * ssc * (ssc + sdc)))

                add_bernstein_rem_eta(sa, sb, rho_s, _ker_near4_s, eta_from_z_fn=lambda sc: 1 - sc * sc)

            if only_rem:
                return rem_vec
            return [res[k] + iv.mpf([-rem_vec[k].b, rem_vec[k].b]) for k in range(Nf + 1)]

        # x == 4 exact junction (point check so wide boxes cannot silently enter):
        if x != 4:
            raise ValueError(f"far_panel_basis_row_iv requires x < 4 or point x == 4, got {x}")
        pref = -C_hp * R_mb / (2 * beta)
        yb0 = iv.mpf(((d0 ** ib) / R).b)
        om0 = iv.mpf(1) - yb0
        r0 = 4 * (d0 ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om0)
        kmax0 = (om0 ** iv.mpf("-0.75")) * _diff_even_scalar_hi(r0)
        add_micro_collar_eta(iv.mpf(1), pref, (kmax0 - iv.mpf(1)).b)
        subs1 = [(iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))) for j in range(d0_pow, 1, -1)]
        ib_c, pref_c = iv.mpc(ib), iv.mpc(pref)
        for ea, eb in subs1:
            if not only_rem:
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    yb_R = (eta ** ib) / R
                    om = iv.mpf(1) - yb_R
                    r = 4 * (eta ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om)
                    s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
                    diff = 2 / (s1 * s2 * (s1 + s2))
                    wt = pref * half * wq * (om ** iv.mpf("-0.75")) * diff
                    Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                    for k in range(Nf + 1):
                        res[k] += wt * Tv[k]

            def _ker_x4_lo(zc):
                ybr = c_pow(zc, ib_c) / 17
                omc = 1 - ybr
                rc = 4 * c_pow(zc, ib_c * iv.mpf("0.5")) / c_sqrt(17 * omc)
                sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                return pref_c * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

            add_bernstein_rem_eta(ea, eb, "2.0", _ker_x4_lo)

        s_max = iv.mpf(1) / iv.sqrt(iv.mpf(2))
        pref2 = (-C_hp / 4) * (R ** (iv.mpf(1) - p_iv * iv.mpf("0.5"))) / (2 * beta)
        pref2_c = iv.mpc(pref2)
        for js in range(4):
            sa, sb = s_max * js / 4, s_max * (js + 1) / 4
            if not only_rem:
                mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    s = mid + half * xq
                    s2_v = s ** 2
                    eta = iv.mpf(1) - s2_v
                    eta_m_ib = eta ** (-ib)
                    xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
                    ratio = iv.sqrt(((xi + 4) * s2_v) / (R * (eta_m_ib - iv.mpf(1))))
                    kern_s = 2 * ratio - (2 * s) / iv.sqrt(xi + 4)
                    wt = pref2 * half * wq * (eta ** (-iv.mpf("0.75") * ib)) * kern_s
                    Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                    for k in range(Nf + 1):
                        res[k] += wt * Tv[k]

            def _ker_x4_s(sc):
                u2 = sc * sc
                etac = 1 - u2
                emib = c_pow(etac, -ib_c)
                xic = c_sqrt(17 * emib - 1)
                if abs(u2).b < mp.mpf("0.45"):
                    w_l = -iv.log(etac)
                    acc_e = iv.mpc(0)
                    for jt in range(4):
                        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                        acc_e += ib_c * iv.exp(ib_c * w_l * t_iv) * iv.mpf("0.25")
                    den_rat = acc_e * _clog1m_over_z(u2)
                else:
                    den_rat = (emib - 1) / u2
                ratc = c_sqrt(xic + 4) / c_sqrt(17 * den_rat)
                ks_c = 2 * ratc - (2 * sc) / c_sqrt(xic + 4)
                return pref2_c * c_pow(etac, -iv.mpf("0.75") * ib_c) * ks_c

            add_bernstein_rem_eta(sa, sb, "1.75", _ker_x4_s, eta_from_z_fn=lambda sc: 1 - sc * sc)

        if only_rem:
            return rem_vec
        return [res[k] + iv.mpf([-rem_vec[k].b, rem_vec[k].b]) for k in range(Nf + 1)]

    # Far-panel target y in (0, 1):
    y = y_target
    assert y is not None
    y_ib = y ** ib
    y_m_ib = iv.mpf(1) / y_ib
    y_m075 = iv.sqrt(y_m_ib * iv.sqrt(y_m_ib))
    x = iv.sqrt(R * y_m_ib - iv.mpf(1))
    prefA = -C_hp * R_mb / (2 * beta)
    prefBC = (-C_hp / x) * (R ** (iv.mpf(1) - p_iv * iv.mpf("0.5"))) / (2 * beta)

    if (not certify_rem) and (not only_rem):
        prec = iv.prec
        mc_nodes, a_nodes, b_nodes = _get_far_ytarget_ab_table(p_iv, gl32, gl18)
        acc_mpi = [_ZERO_MPI] * (Nf + 1)
        prefA_y = prefA * y
        om_y_r = iv.mpf(1) - y_ib / R
        yib_over_R = y_ib / R
        for t_mc, hw_mc in mc_nodes:
            eta = y * t_mc
            wt_m = (prefA_y * hw_mc)._mpi_
            Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
            for k in range(Nf + 1):
                acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        for tau, tib, thib, hw in a_nodes:
            eta = y * tau
            om = iv.mpf(1) - yib_over_R * tib
            r = thib * iv.sqrt(om_y_r / om)
            s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
            om_m075 = iv.mpf(1) / iv.sqrt(om * iv.sqrt(om))
            wt_m = (prefA_y * hw * om_m075 * (2 / (s1 * s2 * (s1 + s2))))._mpi_
            Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
            for k in range(Nf + 1):
                acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        for tau, tmib, tm075, om_t, s, s2_v, hw in b_nodes:
            eta = y * tau
            eta_m_ib = y_m_ib * tmib
            xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
            sq_xpxi = iv.sqrt(xi + x)
            kern_s = y * (sq_xpxi * iv.sqrt(s2_v / (R * eta_m_ib * om_t)) - s / sq_xpxi)
            wt_m = (prefBC * hw * (y_m075 * tm075) * kern_s)._mpi_
            Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
            for k in range(Nf + 1):
                acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)

        y_top = _far_target_split(rule_box)
        hC1 = iv.mpf([max((y_top - y).a, mp.mpf(0)), max((y_top - y).b, mp.mpf(0))])
        if hC1.b > 0:
            c1_subs = [
                (iv.mpf(0), iv.mpf("0.125")),
                (iv.mpf("0.125"), iv.mpf("0.25")),
                (iv.mpf("0.25"), iv.mpf("0.5")),
                (iv.mpf("0.5"), iv.mpf("0.70")),
                (iv.mpf("0.70"), iv.mpf("0.85")),
                (iv.mpf("0.85"), iv.mpf("0.94")),
                (iv.mpf("0.94"), iv.mpf(1)),
            ]
            for sa, sb in c1_subs:
                mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    s = mid + half * xq
                    s2_v = s ** 2
                    eta = y + hC1 * s2_v
                    eta_m_ib = eta ** (-ib)
                    eta_m075 = iv.sqrt(eta_m_ib * iv.sqrt(eta_m_ib))
                    xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
                    om_r = iv.mpf(1) - y_ib * eta_m_ib
                    sq_xpxi = iv.sqrt(x + xi)
                    kern_s = (2 * hC1) * (sq_xpxi * iv.sqrt((y_ib * s2_v) / (R * om_r)) - s / sq_xpxi)
                    wt_m = (prefBC * half * wq * eta_m075 * kern_s)._mpi_
                    Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
                    for k in range(Nf + 1):
                        acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        if y_top.a < 1:
            pts = _far_c2_points(y_top)
            for ea, eb in zip(pts[:-1], pts[1:]):
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    eta_m_ib = eta ** (-ib)
                    eta_m075 = iv.sqrt(eta_m_ib * iv.sqrt(eta_m_ib))
                    xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
                    sd, ss = iv.sqrt(x - xi), iv.sqrt(x + xi)
                    kern = (2 * xi) / (sd * ss * (sd + ss))
                    wt_m = (prefBC * half * wq * eta_m075 * kern)._mpi_
                    Tv_m = _cheb_T_mpi_dispatch(Nf, 2 * eta - iv.mpf(1), prec)
                    for k in range(Nf + 1):
                        acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)

        tau0_ib = iv.mpf((d0 ** ib).b)
        om_a0 = iv.mpf(1) - (iv.mpf(y_ib.b) * tau0_ib) / R
        r_a0 = (d0 ** (ib * iv.mpf("0.5"))) * iv.sqrt(iv.mpf(1) / om_a0)
        kmax_a0 = (om_a0 ** iv.mpf("-0.75")) * _diff_even_scalar_hi(r_a0)
        rad_mc = (abs(prefA) * y * d0 * (kmax_a0 - iv.mpf(1)).b).b
        pad_mc = iv.mpf([-rad_mc, rad_mc])
        return [iv.make_mpf(acc_mpi[k]) + pad_mc for k in range(Nf + 1)]

    # Piece A: eta = y * tau, tau in [0, 1/2]
    tau0_ib = iv.mpf((d0 ** ib).b)
    om_a0 = iv.mpf(1) - (iv.mpf(y_ib.b) * tau0_ib) / R
    r_a0 = (d0 ** (ib * iv.mpf("0.5"))) * iv.sqrt(iv.mpf(1) / om_a0)
    kmax_a0 = (om_a0 ** iv.mpf("-0.75")) * _diff_even_scalar_hi(r_a0)
    add_micro_collar_eta(y, prefA, (kmax_a0 - iv.mpf(1)).b)

    ib_c, y_c, yib_c = iv.mpc(ib), iv.mpc(y), iv.mpc(y_ib)
    prefA_c = iv.mpc(prefA)
    wy_c = yib_c / 17
    om_yc = 1 - wy_c
    sq_om_yc = c_sqrt(om_yc)
    pref_bc_c = prefA_c / sq_om_yc

    for j in range(d0_pow, 1, -1):
        ta, tb = iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))
        if not only_rem:
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            for xq, wq in zip(xg32, wg32):
                tau = mid + half * xq
                eta = y * tau
                tib = tau ** ib
                om = iv.mpf(1) - (y_ib * tib) / R
                r = (tau ** (ib * iv.mpf("0.5"))) * iv.sqrt((iv.mpf(1) - y_ib / R) / om)
                s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
                diff = 2 / (s1 * s2 * (s1 + s2))
                wt = prefA * y * half * wq * (om ** iv.mpf("-0.75")) * diff
                Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                for k in range(Nf + 1):
                    res[k] += wt * Tv[k]

        def _ker_far_A(tc):
            tibc = c_pow(tc, ib_c)
            omc = 1 - wy_c * tibc
            rc = c_pow(tc, ib_c * iv.mpf("0.5")) * c_sqrt(om_yc / omc)
            sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
            return prefA_c * y_c * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

        add_bernstein_rem_eta(ta, tb, "2.2", _ker_far_A, eta_from_z_fn=lambda tc: y_c * tc)

    # Piece B: [y/2, y] via eta = y * (1 - 0.5*s^2), s in [0, 1] split into 4 subintervals
    for js in range(4):
        sa, sb = iv.mpf(js) / 4, iv.mpf(js + 1) / 4
        if not only_rem:
            mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
            for xq, wq in zip(xg32, wg32):
                s = mid + half * xq
                s2_v = s ** 2
                tau = iv.mpf(1) - iv.mpf("0.5") * s2_v
                eta = y * tau
                eta_m_ib = eta ** (-ib)
                xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
                om_t = iv.mpf(1) - (tau ** ib)
                ratio = y * iv.sqrt(((xi + x) * s2_v) / (R * eta_m_ib * om_t))
                kern_s = ratio - (y * s) / iv.sqrt(xi + x)
                wt = prefBC * half * wq * (eta ** (-iv.mpf("0.75") * ib)) * kern_s
                Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                for k in range(Nf + 1):
                    res[k] += wt * Tv[k]

        def _ker_far_B(sc):
            s2c = sc * sc
            u_h = iv.mpf("0.5") * s2c
            tauc = 1 - u_h
            tibc = c_pow(tauc, ib_c)
            xi_sc = c_pow(tauc, -iv.mpf("0.5") * ib_c) * c_sqrt(1 - wy_c * tibc)
            if abs(u_h).b < mp.mpf("0.45"):
                w_l = -iv.log(tauc)
                acc_e = iv.mpc(0)
                for jt in range(4):
                    t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                    acc_e += ib_c * iv.exp(ib_c * w_l * t_iv) * iv.mpf("0.25")
                den_pos = acc_e * _clog1m_over_z(u_h) * iv.mpf("0.5")
            else:
                den_pos = (c_pow(tauc, -ib_c) - 1) / s2c
            sing_c = c_sqrt(xi_sc + sq_om_yc) / c_sqrt(den_pos)
            img_c = sc / c_sqrt(xi_sc + sq_om_yc)
            return (pref_bc_c * y_c) * c_pow(tauc, -iv.mpf("0.75") * ib_c) * (sing_c - img_c)

        add_bernstein_rem_eta(sa, sb, "1.75", _ker_far_B, eta_from_z_fn=lambda sc: y_c * (1 - iv.mpf("0.5") * sc * sc))

    # Piece C1: [y, y_top] where y_top fixed by owner, eta = y + hC1 * s^2, s in [0, 1]
    y_top = _far_target_split(rule_box)
    hC1 = iv.mpf([max((y_top - y).a, mp.mpf(0)), max((y_top - y).b, mp.mpf(0))])
    if hC1.b > 0:
        hC1_c = iv.mpc(hC1)
        q_rat = hC1 / y
        q_rat_c = iv.mpc(q_rat)
        sq_q_c = c_sqrt(q_rat_c)
        c1_subs = [
            (iv.mpf(0), iv.mpf("0.125")),
            (iv.mpf("0.125"), iv.mpf("0.25")),
            (iv.mpf("0.25"), iv.mpf("0.5")),
            (iv.mpf("0.5"), iv.mpf("0.70")),
            (iv.mpf("0.70"), iv.mpf("0.85")),
            (iv.mpf("0.85"), iv.mpf("0.94")),
            (iv.mpf("0.94"), iv.mpf(1)),
        ]
        for sa, sb in c1_subs:
            if not only_rem:
                mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    s = mid + half * xq
                    s2_v = s ** 2
                    eta = y + hC1 * s2_v
                    eta_m_ib = eta ** (-ib)
                    xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
                    om_r = iv.mpf(1) - ((y / eta) ** ib)
                    ratio = 2 * hC1 * iv.sqrt(((x + xi) * y_ib * s2_v) / (R * om_r))
                    kern_s = ratio - (2 * hC1 * s) / iv.sqrt(x + xi)
                    wt = prefBC * half * wq * (eta ** (-iv.mpf("0.75") * ib)) * kern_s
                    Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                    for k in range(Nf + 1):
                        res[k] += wt * Tv[k]

            def _ker_far_C1(sc):
                s2c = sc * sc
                u_q = q_rat_c * s2c
                eoy = 1 + u_q
                etac = (1 - s2c) * y_c + s2c * y_top
                om_ec = 1 - c_pow(etac, ib_c) / 17
                xi_sc = c_pow(eoy, -iv.mpf("0.5") * ib_c) * c_sqrt(om_ec)
                if abs(u_q).b < mp.mpf("0.45"):
                    w_l = iv.log(eoy)
                    acc_e = iv.mpc(0)
                    for jt in range(4):
                        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                        acc_e += ib_disk_or_c(ib_c, w_l, t_iv)
                    den_q = acc_e * _clog1p_over_z(u_q)
                else:
                    den_q = (1 - c_pow(eoy, -ib_c)) / u_q
                sing_c = 2 * sq_q_c * (c_sqrt(sq_om_yc + xi_sc) / c_sqrt(den_q))
                img_c = (2 * q_rat_c * sc) / c_sqrt(sq_om_yc + xi_sc)
                return (pref_bc_c * y_c) * c_pow(eoy, -iv.mpf("0.75") * ib_c) * (sing_c - img_c)

            rho_c1 = "1.65" if sa.a >= mp.mpf("0.65") else "1.75"
            add_bernstein_rem_eta(sa, sb, rho_c1, _ker_far_C1, eta_from_z_fn=lambda sc: (1 - sc * sc) * y_c + (sc * sc) * y_top)

    # Piece C2: [y_top, 1] when y_top < 1 (dyadic steps up to 0.25, then <= 0.2-wide steps to 1)
    if y_top.a < 1:
        pts = _far_c2_points(y_top)
        for ea, eb in zip(pts[:-1], pts[1:]):
            if not only_rem:
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    eta_m_ib = eta ** (-ib)
                    xi = iv.sqrt(R * eta_m_ib - iv.mpf(1))
                    sd, ss = iv.sqrt(x - xi), iv.sqrt(x + xi)
                    kern = (2 * xi) / (sd * ss * (sd + ss))
                    wt = prefBC * half * wq * (eta ** (-iv.mpf("0.75") * ib)) * kern
                    Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                    for k in range(Nf + 1):
                        res[k] += wt * Tv[k]

            def _ker_far_C2(ec):
                sig_c = y_c / ec
                om_ec = 1 - c_pow(ec, ib_c) / 17
                xi_sc = c_pow(sig_c, iv.mpf("0.5") * ib_c) * c_sqrt(om_ec)
                sdc, ssc = c_sqrt(sq_om_yc - xi_sc), c_sqrt(sq_om_yc + xi_sc)
                return pref_bc_c * c_pow(sig_c, iv.mpf("0.75") * ib_c) * ((2 * xi_sc) / (sdc * ssc * (sdc + ssc)))

            add_bernstein_rem_eta(ea, eb, "1.6", _ker_far_C2)

    if only_rem:
        return rem_vec
    return [res[k] + iv.mpf([-rem_vec[k].b, rem_vec[k].b]) for k in range(Nf + 1)]


def ib_disk_or_c(ib_c, w_l, t_iv):
    return ib_c * iv.exp(-ib_c * w_l * t_iv) * iv.mpf("0.25")


def _mono_pow_zero_collar_dual(d0: iv.mpf, gamma_dual: DualIV, scale_inv: iv.mpf = iv.mpf(1)) -> DualIV:
    """
    Exact analytic DualIV enclosure of t^gamma(p) / scale_inv across ALL t in (0, d0],
    where 0 < d0 <= 2^-20 and gamma(p) >= gamma_min > 2:
      - t^gamma in [0, d0^{gamma_min}]
      - d/dp(t^gamma) in [-|gamma'|*|ln d0|*d0^{gamma_min}, +|gamma'|*|ln d0|*d0^{gamma_min}].
    """
    g_min = iv.mpf(gamma_dual.v.a)
    if not (g_min.a > 2 and d0.b < mp.mpf("1e-5")):
        raise AssertionError(f"DualIV collar hypothesis violated: g_min={g_min}, d0={d0}")
    d0_pow = (d0 ** g_min) / scale_inv
    ln_d0 = abs(iv.log(d0))
    d_hi = (abs(gamma_dual.d) * ln_d0 * d0_pow).b
    return DualIV(iv.mpf([0, d0_pow.b]), iv.mpf([-d_hi, d_hi]))


_FAR_DUAL_P_XLT3_CACHE: dict = {}


def _get_far_dual_p_xlt3_table(p_dual: DualIV, a4_iv: list[iv.mpf], gl32, gl18, C_hp: iv.mpf):
    prec = iv.prec
    xg32, wg32 = gl32
    xg18, wg18 = gl18
    if 2 * len(xg18) - 1 < len(a4_iv) - 1:
        raise ValueError(f"Micro-collar GL rule too low for deg(a4)={len(a4_iv)-1}: 2*{len(xg18)}-1 < {len(a4_iv)-1}")
    key = (
        prec, p_dual.v._mpi_, p_dual.d._mpi_, C_hp._mpi_,
        tuple(c._mpi_ for c in a4_iv), _rule_key(gl32), _rule_key(gl18),
    )
    cached = _FAR_DUAL_P_XLT3_CACHE.get(key)
    if cached is not None:
        return cached
    R = iv.mpf(17)
    D1, DR = DualIV(1), DualIV(R)
    beta = (p_dual - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = beta.inv()
    R_mb = DR.pow_iv(-beta)
    pref = (-R_mb * C_hp) / (beta * 2)
    d0 = iv.mpf(2) ** (-22)
    mid_c, half_c = d0 * iv.mpf("0.5"), d0 * iv.mpf("0.5")
    g_int = iv.mpf(0)
    for xq, wq in zip(xg18, wg18):
        eta_c = mid_c + half_c * xq
        g_int += half_c * wq * eval_cheb_clenshaw_iv(a4_iv, 2 * eta_c - iv.mpf(1))
    mc_base = pref * g_int

    subs = _far_eta_subpanels_x_lt_4(iv.mpf("3.0"), beta.v, d0_pow=22)
    nodes_d = []
    for ea, eb in subs:
        mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
        for xq, wq in zip(xg32, wg32):
            eta = mid + half * xq
            gv = eval_cheb_clenshaw_iv(a4_iv, 2 * eta - iv.mpf(1))
            yb_R = DualIV(eta).pow_iv(ib) / R
            om = D1 - yb_R
            rfac_d = DualIV(eta).pow_iv(ib * iv.mpf("0.5")) / (om * R).sqrt()
            wt_g_d = om.pow_iv(iv.mpf("-0.75")) * (pref * (half * wq * gv))
            nodes_d.append((wt_g_d, rfac_d))

    val = (mc_base, nodes_d)
    if len(_FAR_DUAL_P_XLT3_CACHE) > 4:
        _FAR_DUAL_P_XLT3_CACHE.clear()
    _FAR_DUAL_P_XLT3_CACHE[key] = val
    return val


_FAR_DUAL_P_YTARGET_AB_CACHE: dict = {}


def _get_far_dual_p_ytarget_ab_table(p_dual: DualIV, gl32):
    prec = iv.prec
    xg32, wg32 = gl32
    key = (prec, p_dual.v._mpi_, p_dual.d._mpi_, _rule_key(gl32))
    cached = _FAR_DUAL_P_YTARGET_AB_CACHE.get(key)
    if cached is not None:
        return cached
    D1 = DualIV(1)
    beta = (p_dual - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = beta.inv()
    a_dnodes = []
    for j in range(22, 1, -1):
        ta, tb = iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))
        mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
        for xq, wq in zip(xg32, wg32):
            tau = mid + half * xq
            tib_d = DualIV(tau).pow_iv(ib)
            thib_d = tib_d.sqrt()
            a_dnodes.append((tau, tib_d, thib_d, half * wq))
    b_dnodes = []
    for js in range(4):
        sa, sb = iv.mpf(js) / 4, iv.mpf(js + 1) / 4
        mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
        for xq, wq in zip(xg32, wg32):
            s = mid + half * xq
            s2_v = s ** 2
            tau = iv.mpf(1) - iv.mpf("0.5") * s2_v
            tib_d = DualIV(tau).pow_iv(ib)
            tmib_d = tib_d.inv()
            tm075_d = (tmib_d * tmib_d.sqrt()).sqrt()
            om_t_d = D1 - tib_d
            b_dnodes.append((tau, tmib_d, tm075_d, om_t_d, s, s2_v, half * wq))
    val = (a_dnodes, b_dnodes)
    if len(_FAR_DUAL_P_YTARGET_AB_CACHE) > 4:
        _FAR_DUAL_P_YTARGET_AB_CACHE.clear()
    _FAR_DUAL_P_YTARGET_AB_CACHE[key] = val
    return val


def eval_u_far_poly_dual_p(y_target: iv.mpf | None, x_fixed: iv.mpf | None, p_dual: DualIV,
                           a4_iv: list[iv.mpf], gl32: tuple[list[iv.mpf], list[iv.mpf]],
                           gl18: tuple[list[iv.mpf], list[iv.mpf]], C_hp: iv.mpf,
                           certify_rem: bool = True, only_rem: bool = False, *, owner: iv.mpf | None = None) -> DualIV:
    """
    Exact DualIV evaluation of u_4(x; a4, p_dual) and its partial derivative with respect to p
    in fixed-eta coordinates, including analytic [0, 2^-22] micro-collar + Cauchy p-disk
    (|p_tilde - p_bar| <= delta_p = 1e-2) Bernstein-ellipse remainder bound.
    When only_rem=True, skips the real GL point loops and returns DualIV(rem_v, rem_d).
    """
    rule_box = _rule_owner(y_target, x_fixed, owner)
    R = iv.mpf(17)
    D1, D2, DR = DualIV(1), DualIV(2), DualIV(R)
    beta = (p_dual - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = beta.inv()
    R_mb = DR.pow_iv(-beta)
    xg32, wg32 = gl32
    xg18, wg18 = gl18
    if 2 * len(xg18) - 1 < len(a4_iv) - 1:
        raise ValueError(f"Micro-collar GL rule too low for deg(a4)={len(a4_iv)-1}: 2*{len(xg18)}-1 < {len(a4_iv)-1}")
    d0 = iv.mpf(2) ** (-22)
    a4_l1 = sum((abs(c) for c in a4_iv), iv.mpf(0))

    # Complex p-disk around p_dual.v for Cauchy's derivative bound (scaled by 1/(1 + |ln y|) on far panel so y^ib_disk never wraps phase):
    if y_target is not None:
        ln_y_mag = float(abs(iv.log(iv.mpf(max(y_target.a, mp.mpf("1e-30"))))).b)
        dp_rad = iv.mpf(min(1e-2, 0.02 / (1.0 + ln_y_mag)))
    else:
        dp_rad = iv.mpf("1e-2")
    p_disk = iv.mpc(p_dual.v + iv.mpf([-dp_rad.b, dp_rad.b]), iv.mpf([-dp_rad.b, dp_rad.b]))
    beta_disk = (p_disk - iv.mpf("0.5")) * iv.mpf("0.5")
    ib_disk = 1 / beta_disk
    R_mb_disk = c_pow(iv.mpc(17), -beta_disk)

    rem_v = iv.mpf(0)
    rem_d = iv.mpf(0)

    def eval_g(eta_iv: iv.mpf) -> iv.mpf:
        return eval_cheb_clenshaw_iv(a4_iv, 2 * eta_iv - iv.mpf(1))

    def eval_g_complex_bound(eta_c: iv.mpc) -> iv.mpf:
        Jw = joukowski_param(2 * eta_c - 1)
        s = iv.mpf(0)
        jp = iv.mpf(1)
        for ck in a4_iv:
            s += abs(ck) * jp
            jp = jp * Jw
        return s

    def add_rem_dual(ea: iv.mpf, eb: iv.mpf, rho_val: str, complex_ker_p_fn, eta_from_z_fn=None):
        nonlocal rem_v, rem_d
        if not certify_rem:
            return
        rho = iv.mpf(rho_val)
        _, bnd_boxes = bernstein_upper_half_boxes(ea, eb, rho, n_ang=8, n_rad=1)
        M_sup = iv.mpf(0)
        for zb in bnd_boxes:
            kv = abs(complex_ker_p_fn(zb))
            eta_z = zb if eta_from_z_fn is None else eta_from_z_fn(zb)
            gb = eval_g_complex_bound(eta_z)
            cand = (kv * gb).b
            if cand > M_sup.b:
                M_sup = iv.mpf(cand)
        rv = gl_rem_from_M(ea, eb, rho, len(xg32), M_sup)
        rem_v += rv.b
        rem_d += (rv / dp_rad).b * abs(p_dual.d).b

    def micro_collar_dual(scale_y: iv.mpf, pref_d: DualIV, kdiff_dual: DualIV) -> DualIV:
        nonlocal rem_v, rem_d
        kv_hi = abs(kdiff_dual.v).b
        kd_hi = abs(kdiff_dual.d).b
        rem_v += (abs(pref_d.v) * scale_y * d0 * a4_l1 * kv_hi).b
        rem_d += ((abs(pref_d.d) * kv_hi + abs(pref_d.v) * kd_hi) * scale_y * d0 * a4_l1).b
        if only_rem:
            return DualIV(0)
        mid_c, half_c = d0 * iv.mpf("0.5"), d0 * iv.mpf("0.5")
        g_int = iv.mpf(0)
        for xq, wq in zip(xg18, wg18):
            t = mid_c + half_c * xq
            g_int += half_c * wq * eval_g(scale_y * t)
        return pref_d * (scale_y * g_int)

    w_c0 = _mono_pow_zero_collar_dual(d0, ib, R)
    hib_c0 = _mono_pow_zero_collar_dual(d0, ib * iv.mpf("0.5"), iv.mpf(1))
    om_c0 = D1 - w_c0

    if y_target is None and x_fixed is not None and x_fixed.a == 0 and x_fixed.b == 0:
        pref0 = (-R_mb * C_hp) / (beta * 2)
        pref0_disk = (-R_mb_disk * C_hp) / (2 * beta_disk)
        kdiff_0 = om_c0.pow_iv(iv.mpf("-0.75")) - D1
        acc = micro_collar_dual(iv.mpf(1), pref0, kdiff_0)
        subs = [(iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))) for j in range(22, 0, -1)]
        for ea, eb in subs:
            if not only_rem:
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    om = D1 - DualIV(eta).pow_iv(ib) / R
                    acc = acc + om.pow_iv(iv.mpf("-0.75")) * (pref0 * (half * wq * eval_g(eta)))
            add_rem_dual(
                ea, eb, "2.5",
                lambda zc: pref0_disk * c_pow(1 - c_pow(zc, ib_disk) / 17, iv.mpf("-0.75")),
            )
        if only_rem:
            return DualIV(rem_v, rem_d)
        return DualIV(acc.v + iv.mpf([-rem_v.b, rem_v.b]), acc.d + iv.mpf([-rem_d.b, rem_d.b]))

    if y_target is None and x_fixed is not None:
        x = x_fixed
        pref = (-R_mb * C_hp) / (beta * 2)
        pref_disk = (-R_mb_disk * C_hp) / (2 * beta_disk)
        r_c0 = (hib_c0 * iv.mpf([0, max(x.b, mp.mpf(0))])) / (om_c0 * R).sqrt()
        s1_c0, s2_c0 = (D1 - r_c0).sqrt(), (D1 + r_c0).sqrt()
        kdiff_x = om_c0.pow_iv(iv.mpf("-0.75")) * (D2 / (s1_c0 * s2_c0 * (s1_c0 + s2_c0))) - D1

        if rule_box.b < mp.mpf("3.95"):
            if (not certify_rem) and (not only_rem) and x.a > 0 and rule_box.b <= 3:
                mc_base, nodes_d = _get_far_dual_p_xlt3_table(p_dual, a4_iv, gl32, gl18, C_hp)
                _ = micro_collar_dual(iv.mpf(1), pref, kdiff_x)
                acc_v_m = mc_base.v._mpi_
                acc_d_m = mc_base.d._mpi_
                prec = iv.prec
                for wt_g_d, rfac_d in nodes_d:
                    r = rfac_d * x
                    s1, s2 = (D1 - r).sqrt(), (D1 + r).sqrt()
                    term = wt_g_d * (D2 / (s1 * s2 * (s1 + s2)))
                    acc_v_m = mpi_add(acc_v_m, term.v._mpi_, prec)
                    acc_d_m = mpi_add(acc_d_m, term.d._mpi_, prec)
                return DualIV(
                    iv.make_mpf(acc_v_m) + iv.mpf([-rem_v.b, rem_v.b]),
                    iv.make_mpf(acc_d_m) + iv.mpf([-rem_d.b, rem_d.b]),
                )
            acc = micro_collar_dual(iv.mpf(1), pref, kdiff_x)
            subs = _far_eta_subpanels_x_lt_4(rule_box, beta.v, d0_pow=22)
            x_c = iv.mpc(x)
            for ea, eb in subs:
                if not only_rem:
                    mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                    for xq, wq in zip(xg32, wg32):
                        eta = mid + half * xq
                        yb_R = DualIV(eta).pow_iv(ib) / R
                        om = D1 - yb_R
                        r = (DualIV(eta).pow_iv(ib * iv.mpf("0.5")) * x) / (om * R).sqrt()
                        s1, s2 = (D1 - r).sqrt(), (D1 + r).sqrt()
                        diff = D2 / (s1 * s2 * (s1 + s2))
                        acc = acc + (om.pow_iv(iv.mpf("-0.75")) * diff) * (pref * (half * wq * eval_g(eta)))

                def _kp_xlt4(zc):
                    ybr = c_pow(zc, ib_disk) / 17
                    omc = 1 - ybr
                    rc = x_c * c_pow(zc, ib_disk * iv.mpf("0.5")) / c_sqrt(17 * omc)
                    sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                    return pref_disk * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

                add_rem_dual(ea, eb, "1.8", _kp_xlt4)
            if only_rem:
                return DualIV(rem_v, rem_d)
            return DualIV(acc.v + iv.mpf([-rem_v.b, rem_v.b]), acc.d + iv.mpf([-rem_d.b, rem_d.b]))

        if rule_box.b < 4:
            acc = micro_collar_dual(iv.mpf(1), pref, kdiff_x)
            subs1 = [(iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))) for j in range(22, 1, -1)]
            x_c = iv.mpc(x)
            for ea, eb in subs1:
                if not only_rem:
                    mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                    for xq, wq in zip(xg32, wg32):
                        eta = mid + half * xq
                        yb_R = DualIV(eta).pow_iv(ib) / R
                        om = D1 - yb_R
                        r = (DualIV(eta).pow_iv(ib * iv.mpf("0.5")) * x) / (om * R).sqrt()
                        s1, s2 = (D1 - r).sqrt(), (D1 + r).sqrt()
                        diff = D2 / (s1 * s2 * (s1 + s2))
                        acc = acc + (om.pow_iv(iv.mpf("-0.75")) * diff) * (pref * (half * wq * eval_g(eta)))

                def _kp_near4_lo(zc):
                    ybr = c_pow(zc, ib_disk) / 17
                    omc = 1 - ybr
                    rc = x_c * c_pow(zc, ib_disk * iv.mpf("0.5")) / c_sqrt(17 * omc)
                    sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                    return pref_disk * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

                add_rem_dual(ea, eb, "2.0", _kp_near4_lo)

            pref_hi = (DR.pow_iv(D1 - p_dual * iv.mpf("0.5")) / (beta * 2)) * (-C_hp)
            pref_hi_disk = (c_pow(iv.mpc(17), 1 - p_disk * iv.mpf("0.5")) / (2 * beta_disk)) * (-C_hp)
            for sa, sb, rho_s in _s_subpanels_near_4(rule_box):
                if not only_rem:
                    mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                    for xq, wq in zip(xg32, wg32):
                        s = mid + half * xq
                        eta = iv.mpf(1) - s ** 2
                        eta_m_ib = DualIV(eta).pow_iv(-ib)
                        xi = (eta_m_ib * R - iv.mpf(1)).sqrt()
                        sd, ss = (xi - x).sqrt(), (xi + x).sqrt()
                        kern_s = DualIV(4 * s) / (sd * ss * (ss + sd))
                        yp_fac = DualIV(eta).pow_iv(ib * iv.mpf("-0.75"))
                        acc = acc + (yp_fac * kern_s) * (pref_hi * (half * wq * eval_g(eta)))

                def _kp_near4_s(sc):
                    etac = 1 - sc * sc
                    emib = c_pow(etac, -ib_disk)
                    xic = c_sqrt(17 * emib - 1)
                    sdc, ssc = c_sqrt(xic - x_c), c_sqrt(xic + x_c)
                    return pref_hi_disk * c_pow(etac, -iv.mpf("0.75") * ib_disk) * ((4 * sc) / (sdc * ssc * (ssc + sdc)))

                add_rem_dual(sa, sb, rho_s, _kp_near4_s, eta_from_z_fn=lambda sc: 1 - sc * sc)

            if only_rem:
                return DualIV(rem_v, rem_d)
            return DualIV(acc.v + iv.mpf([-rem_v.b, rem_v.b]), acc.d + iv.mpf([-rem_d.b, rem_d.b]))

        if x != 4:
            raise ValueError(f"eval_u_far_poly_dual_p requires x < 4 or point x == 4, got {x}")
        acc = micro_collar_dual(iv.mpf(1), pref, kdiff_x)
        subs1 = [(iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))) for j in range(22, 1, -1)]
        for ea, eb in subs1:
            if not only_rem:
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    yb_R = DualIV(eta).pow_iv(ib) / R
                    om = D1 - yb_R
                    r = (DualIV(eta).pow_iv(ib * iv.mpf("0.5")) * 4) / (om * R).sqrt()
                    s1, s2 = (D1 - r).sqrt(), (D1 + r).sqrt()
                    diff = D2 / (s1 * s2 * (s1 + s2))
                    acc = acc + (om.pow_iv(iv.mpf("-0.75")) * diff) * (pref * (half * wq * eval_g(eta)))

            def _kp_x4_lo(zc):
                ybr = c_pow(zc, ib_disk) / 17
                omc = 1 - ybr
                rc = 4 * c_pow(zc, ib_disk * iv.mpf("0.5")) / c_sqrt(17 * omc)
                sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                return pref_disk * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

            add_rem_dual(ea, eb, "2.0", _kp_x4_lo)

        s_max = iv.mpf(1) / iv.sqrt(iv.mpf(2))
        pref2 = (DR.pow_iv(D1 - p_dual * iv.mpf("0.5")) / (beta * 2)) * (-C_hp / 4)
        pref2_disk = (c_pow(iv.mpc(17), 1 - p_disk * iv.mpf("0.5")) / (2 * beta_disk)) * (-C_hp / 4)
        for js in range(4):
            sa, sb = s_max * js / 4, s_max * (js + 1) / 4
            if not only_rem:
                mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    s = mid + half * xq
                    s2_v = s ** 2
                    eta = iv.mpf(1) - s2_v
                    eta_m_ib = DualIV(eta).pow_iv(-ib)
                    xi = (eta_m_ib * R - iv.mpf(1)).sqrt()
                    ratio = (((xi + 4) * s2_v) / ((eta_m_ib - iv.mpf(1)) * R)).sqrt()
                    kern_s = ratio * 2 - (xi + 4).sqrt().inv() * (2 * s)
                    yp_fac = DualIV(eta).pow_iv(ib * iv.mpf("-0.75"))
                    acc = acc + (yp_fac * kern_s) * (pref2 * (half * wq * eval_g(eta)))

            def _kp_x4_s(sc):
                u2 = sc * sc
                etac = 1 - u2
                emib = c_pow(etac, -ib_disk)
                xic = c_sqrt(17 * emib - 1)
                if abs(u2).b < mp.mpf("0.45"):
                    w_l = -iv.log(etac)
                    acc_e = iv.mpc(0)
                    for jt in range(4):
                        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                        acc_e += ib_disk * iv.exp(ib_disk * w_l * t_iv) * iv.mpf("0.25")
                    den_rat = acc_e * _clog1m_over_z(u2)
                else:
                    den_rat = (emib - 1) / u2
                ratc = c_sqrt(xic + 4) / c_sqrt(17 * den_rat)
                ksc = 2 * ratc - (2 * sc) / c_sqrt(xic + 4)
                return pref2_disk * c_pow(etac, -iv.mpf("0.75") * ib_disk) * ksc

            add_rem_dual(sa, sb, "1.75", _kp_x4_s, eta_from_z_fn=lambda sc: 1 - sc * sc)

        if only_rem:
            return DualIV(rem_v, rem_d)
        return DualIV(acc.v + iv.mpf([-rem_v.b, rem_v.b]), acc.d + iv.mpf([-rem_d.b, rem_d.b]))

    # Far panel target y in (0, 1):
    y = y_target
    assert y is not None
    y_ib = DualIV(y).pow_iv(ib)
    y_m_ib = y_ib.inv()
    y_m075 = (y_m_ib * y_m_ib.sqrt()).sqrt()
    x_dual = (y_m_ib * R - iv.mpf(1)).sqrt()
    prefA = (-R_mb * C_hp) / (beta * 2)
    prefBC = ((DR.pow_iv(D1 - p_dual * iv.mpf("0.5")) / (beta * 2)) * (-C_hp)) / x_dual

    y_c = iv.mpc(y)
    yib_disk = c_pow(y_c, ib_disk)
    wy_disk = yib_disk / 17
    om_yd = 1 - wy_disk
    sq_om_yd = c_sqrt(om_yd)
    prefA_disk = (-R_mb_disk * C_hp) / (2 * beta_disk)
    pref_bc_disk = prefA_disk / sq_om_yd

    # Exact DualIV enclosure of (1 - y^ib * tau^ib / R)^(-3/4) * diff(r) - 1 on tau in (0, d0]:
    t_ib_c0 = _mono_pow_zero_collar_dual(d0, ib, iv.mpf(1))
    om_ya0 = D1 - (y_ib * t_ib_c0) / R
    r_ya0 = hib_c0 * ((D1 - y_ib / R) / om_ya0).sqrt()
    s1_ya0, s2_ya0 = (D1 - r_ya0).sqrt(), (D1 + r_ya0).sqrt()
    kdiff_a = om_ya0.pow_iv(iv.mpf("-0.75")) * (D2 / (s1_ya0 * s2_ya0 * (s1_ya0 + s2_ya0))) - D1
    acc = micro_collar_dual(y, prefA, kdiff_a)

    if (not certify_rem) and (not only_rem):
        a_dnodes, b_dnodes = _get_far_dual_p_ytarget_ab_table(p_dual, gl32)
        om_yr_d = D1 - y_ib / R
        yib_r_d = y_ib / R
        prefA_y = prefA * y
        for tau, tib_d, thib_d, hw in a_dnodes:
            eta = y * tau
            om = D1 - yib_r_d * tib_d
            r = thib_d * (om_yr_d / om).sqrt()
            s1, s2 = (D1 - r).sqrt(), (D1 + r).sqrt()
            om_m075 = (om * om.sqrt()).sqrt().inv()
            acc = acc + (om_m075 * (D2 / (s1 * s2 * (s1 + s2)))) * (prefA_y * (hw * eval_g(eta)))
        for tau, tmib_d, tm075_d, om_t_d, s, s2_v, hw in b_dnodes:
            eta = y * tau
            eta_m_ib = y_m_ib * tmib_d
            xi = (eta_m_ib * R - iv.mpf(1)).sqrt()
            sq_xpxi = (xi + x_dual).sqrt()
            kern_s = (sq_xpxi * ((eta_m_ib * om_t_d * R).inv() * s2_v).sqrt() - sq_xpxi.inv() * s) * y
            acc = acc + ((y_m075 * tm075_d) * kern_s) * (prefBC * (hw * eval_g(eta)))
    else:
        for j in range(22, 1, -1):
            ta, tb = iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))
            if not only_rem:
                mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    tau = mid + half * xq
                    eta = y * tau
                    tib = DualIV(tau).pow_iv(ib)
                    om = D1 - (y_ib * tib) / R
                    r = DualIV(tau).pow_iv(ib * iv.mpf("0.5")) * ((D1 - y_ib / R) / om).sqrt()
                    s1, s2 = (D1 - r).sqrt(), (D1 + r).sqrt()
                    diff = D2 / (s1 * s2 * (s1 + s2))
                    acc = acc + (om.pow_iv(iv.mpf("-0.75")) * diff) * (prefA * (y * half * wq * eval_g(eta)))

            def _kp_far_A(tc):
                tibc = c_pow(tc, ib_disk)
                omc = 1 - wy_disk * tibc
                rc = c_pow(tc, ib_disk * iv.mpf("0.5")) * c_sqrt(om_yd / omc)
                sc1, sc2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                return prefA_disk * y_c * c_pow(omc, iv.mpf("-0.75")) * (2 / (sc1 * sc2 * (sc1 + sc2)))

            add_rem_dual(ta, tb, "2.2", _kp_far_A, eta_from_z_fn=lambda tc: y_c * tc)

        for js in range(4):
            sa, sb = iv.mpf(js) / 4, iv.mpf(js + 1) / 4
            if not only_rem:
                mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    s = mid + half * xq
                    s2_v = s ** 2
                    tau = iv.mpf(1) - iv.mpf("0.5") * s2_v
                    eta = y * tau
                    eta_m_ib = DualIV(eta).pow_iv(-ib)
                    xi = (eta_m_ib * R - iv.mpf(1)).sqrt()
                    om_t = D1 - DualIV(tau).pow_iv(ib)
                    ratio = (((xi + x_dual) * s2_v) / (eta_m_ib * om_t * R)).sqrt() * y
                    kern_s = ratio - (xi + x_dual).sqrt().inv() * (y * s)
                    yp_fac = DualIV(eta).pow_iv(ib * iv.mpf("-0.75"))
                    acc = acc + (yp_fac * kern_s) * (prefBC * (half * wq * eval_g(eta)))

            def _kp_far_B(sc):
                s2c = sc * sc
                u_h = iv.mpf("0.5") * s2c
                tauc = 1 - u_h
                tibc = c_pow(tauc, ib_disk)
                xi_sc = c_pow(tauc, -iv.mpf("0.5") * ib_disk) * c_sqrt(1 - wy_disk * tibc)
                if abs(u_h).b < mp.mpf("0.45"):
                    w_l = -iv.log(tauc)
                    acc_e = iv.mpc(0)
                    for jt in range(4):
                        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                        acc_e += ib_disk * iv.exp(ib_disk * w_l * t_iv) * iv.mpf("0.25")
                    den_pos = acc_e * _clog1m_over_z(u_h) * iv.mpf("0.5")
                else:
                    den_pos = (c_pow(tauc, -ib_disk) - 1) / s2c
                sing_c = c_sqrt(xi_sc + sq_om_yd) / c_sqrt(den_pos)
                img_c = sc / c_sqrt(xi_sc + sq_om_yd)
                return (pref_bc_disk * y_c) * c_pow(tauc, -iv.mpf("0.75") * ib_disk) * (sing_c - img_c)

            add_rem_dual(sa, sb, "1.75", _kp_far_B, eta_from_z_fn=lambda sc: y_c * (1 - iv.mpf("0.5") * sc * sc))

    y_top = _far_target_split(rule_box)
    hC1 = iv.mpf([max((y_top - y).a, mp.mpf(0)), max((y_top - y).b, mp.mpf(0))])
    if hC1.b > 0:
        hC1_c = iv.mpc(hC1)
        q_rat_c = iv.mpc(hC1 / y)
        sq_qd_c = c_sqrt(q_rat_c)
        c1_subs = [
            (iv.mpf(0), iv.mpf("0.125")),
            (iv.mpf("0.125"), iv.mpf("0.25")),
            (iv.mpf("0.25"), iv.mpf("0.5")),
            (iv.mpf("0.5"), iv.mpf("0.70")),
            (iv.mpf("0.70"), iv.mpf("0.85")),
            (iv.mpf("0.85"), iv.mpf("0.94")),
            (iv.mpf("0.94"), iv.mpf(1)),
        ]
        for sa, sb in c1_subs:
            if not only_rem:
                mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    s = mid + half * xq
                    s2_v = s ** 2
                    eta = y + hC1 * s2_v
                    eta_m_ib = DualIV(eta).pow_iv(-ib)
                    xi = (eta_m_ib * R - iv.mpf(1)).sqrt()
                    om_r = D1 - y_ib * eta_m_ib
                    sq_xpxi = (x_dual + xi).sqrt()
                    kern_s = (sq_xpxi * ((y_ib * s2_v) / (om_r * R)).sqrt() - sq_xpxi.inv() * s) * (2 * hC1)
                    yp_fac = (eta_m_ib * eta_m_ib.sqrt()).sqrt()
                    acc = acc + (yp_fac * kern_s) * (prefBC * (half * wq * eval_g(eta)))

            def _kp_far_C1(sc):
                s2c = sc * sc
                u_q = q_rat_c * s2c
                eoy = 1 + u_q
                etac = (1 - s2c) * y_c + s2c * y_top
                om_ec = 1 - c_pow(etac, ib_disk) / 17
                xi_sc = c_pow(eoy, -iv.mpf("0.5") * ib_disk) * c_sqrt(om_ec)
                if abs(u_q).b < mp.mpf("0.45"):
                    w_l = iv.log(eoy)
                    acc_e = iv.mpc(0)
                    for jt in range(4):
                        t_iv = iv.mpf([jt / 4, (jt + 1) / 4])
                        acc_e += ib_disk * iv.exp(-ib_disk * w_l * t_iv) * iv.mpf("0.25")
                    den_q = acc_e * _clog1p_over_z(u_q)
                else:
                    den_q = (1 - c_pow(eoy, -ib_disk)) / u_q
                sing_c = 2 * sq_qd_c * (c_sqrt(sq_om_yd + xi_sc) / c_sqrt(den_q))
                img_c = (2 * q_rat_c * sc) / c_sqrt(sq_om_yd + xi_sc)
                return (pref_bc_disk * y_c) * c_pow(eoy, -iv.mpf("0.75") * ib_disk) * (sing_c - img_c)

            rho_c1 = "1.65" if sa.a >= mp.mpf("0.65") else "1.75"
            add_rem_dual(sa, sb, rho_c1, _kp_far_C1, eta_from_z_fn=lambda sc: (1 - sc * sc) * y_c + (sc * sc) * y_top)

    if y_top.a < 1:
        pts = _far_c2_points(y_top)
        for ea, eb in zip(pts[:-1], pts[1:]):
            if not only_rem:
                mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
                for xq, wq in zip(xg32, wg32):
                    eta = mid + half * xq
                    eta_m_ib = DualIV(eta).pow_iv(-ib)
                    xi = (eta_m_ib * R - iv.mpf(1)).sqrt()
                    sd, ss = (x_dual - xi).sqrt(), (x_dual + xi).sqrt()
                    kern = (xi * 2) / (sd * ss * (sd + ss))
                    yp_fac = (eta_m_ib * eta_m_ib.sqrt()).sqrt()
                    acc = acc + (yp_fac * kern) * (prefBC * (half * wq * eval_g(eta)))

            def _kp_far_C2(ec):
                sig_c = y_c / ec
                om_ec = 1 - c_pow(ec, ib_disk) / 17
                xi_sc = c_pow(sig_c, iv.mpf("0.5") * ib_disk) * c_sqrt(om_ec)
                sdc, ssc = c_sqrt(sq_om_yd - xi_sc), c_sqrt(sq_om_yd + xi_sc)
                return pref_bc_disk * c_pow(sig_c, iv.mpf("0.75") * ib_disk) * ((2 * xi_sc) / (sdc * ssc * (sdc + ssc)))

            add_rem_dual(ea, eb, "1.6", _kp_far_C2)

    if only_rem:
        return DualIV(rem_v, rem_d)
    return DualIV(acc.v + iv.mpf([-rem_v.b, rem_v.b]), acc.d + iv.mpf([-rem_d.b, rem_d.b]))


def far_panel_basis_diff0_row_iv(x_fixed: iv.mpf, p_iv: iv.mpf, Nf: int,
                                 gl32: tuple[list[iv.mpf], list[iv.mpf]],
                                 gl18: tuple[list[iv.mpf], list[iv.mpf]],
                                 C_hp: iv.mpf, certify_rem: bool = True,
                                 only_rem_over_x2: bool = False) -> list[iv.mpf]:
    """
    Cancellation-free O(x^2) enclosure of [u_4(x; e_k, p) - u_4(0; e_k, p)]_{k=0..Nf}
    for 0 <= x <= 0.1 via the exact even-r algebraic identity
      2 / (sqrt(1-r)*sqrt(1+r)*(sqrt(1-r)+sqrt(1+r))) - 1
        = r^2 * (2 + 2*w + w^2) / (2*(1 + w)*(1 + W)*W),
    with w = sqrt(1 - r^2), W = w * sqrt((1 + w)/2), r = x * rfac(eta).
    When only_rem_over_x2=True, returns rigorous upper bounds rem_ox2[k] on the
    quadrature + micro-collar remainder of (u_4(x; e_k, p) - u_4(0; e_k, p)) / x^2.
    """
    if not (x_fixed.a >= 0 and x_fixed.b <= mp.mpf("0.1")):
        raise ValueError(f"far_panel_basis_diff0_row_iv requires 0 <= x <= 0.1, got {x_fixed}")
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    R_mb = R ** (-beta)
    pref = -C_hp * R_mb / (2 * beta)
    xg32, wg32 = gl32
    d0_pow = 12
    d0 = iv.mpf(2) ** (-d0_pow)

    yb0 = iv.mpf(((d0 ** ib) / R).b)
    om0 = iv.mpf(1) - yb0
    rfac2_0 = yb0 / om0
    r2_0 = iv.mpf([0, ((iv.mpf(x_fixed.b) ** 2) * rfac2_0).b])
    w0 = iv.sqrt(iv.mpf(1) - r2_0)
    W0 = w0 * iv.sqrt((iv.mpf(1) + w0) * iv.mpf("0.5"))
    phi0 = (iv.mpf(2) + 2 * w0 + w0 * w0) / (2 * (iv.mpf(1) + w0) * (iv.mpf(1) + W0) * W0)
    rad_c_ox2 = (abs(pref) * d0 * (om0 ** iv.mpf("-0.75")) * rfac2_0 * phi0).b

    if (not certify_rem) and (not only_rem_over_x2):
        prec = iv.prec
        _, nodes_data = _get_far_xlt3_table(p_iv, Nf, gl32, gl18, C_hp)
        x2 = x_fixed ** 2
        acc_mpi = [_ZERO_MPI] * (Nf + 1)
        for wt_base, rfac, Tv_m in nodes_data:
            rfac2 = rfac ** 2
            r2 = x2 * rfac2
            w = iv.sqrt(iv.mpf(1) - r2)
            W = w * iv.sqrt((iv.mpf(1) + w) * iv.mpf("0.5"))
            phi_d = (iv.mpf(2) + 2 * w + w * w) / (2 * (iv.mpf(1) + w) * (iv.mpf(1) + W) * W)
            wt_m = (wt_base * rfac2 * phi_d)._mpi_
            for k in range(Nf + 1):
                acc_mpi[k] = mpi_add(acc_mpi[k], mpi_mul(wt_m, Tv_m[k], prec), prec)
        pad_ox2 = iv.mpf([-rad_c_ox2, rad_c_ox2])
        return [x2 * (iv.make_mpf(v) + pad_ox2) for v in acc_mpi]

    rem_ox2 = [iv.mpf(rad_c_ox2) for _ in range(Nf + 1)]
    acc_ox2 = [iv.mpf(0) for _ in range(Nf + 1)]
    subs = _far_eta_subpanels_x_lt_4(iv.mpf("3.0"), beta, d0_pow=d0_pow)
    ib_c = iv.mpc(ib)
    pref_c = iv.mpc(pref)
    x_c = iv.mpc(iv.mpf([0, max(x_fixed.b, mp.mpf(0))]))
    x2 = x_fixed ** 2
    for ea, eb in subs:
        if not only_rem_over_x2:
            mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
            for xq, wq in zip(xg32, wg32):
                eta = mid + half * xq
                yb_R = (eta ** ib) / R
                om = iv.mpf(1) - yb_R
                rfac2 = yb_R / om
                r2 = x2 * rfac2
                w = iv.sqrt(iv.mpf(1) - r2)
                W = w * iv.sqrt((iv.mpf(1) + w) * iv.mpf("0.5"))
                phi_d = (iv.mpf(2) + 2 * w + w * w) / (2 * (iv.mpf(1) + w) * (iv.mpf(1) + W) * W)
                wt = pref * half * wq * (om ** iv.mpf("-0.75")) * rfac2 * phi_d
                Tv = cheb_T_vec_iv(Nf, 2 * eta - iv.mpf(1))
                for k in range(Nf + 1):
                    acc_ox2[k] += wt * Tv[k]
        if certify_rem:
            rho = iv.mpf("1.8")
            _, bnd_boxes = bernstein_upper_half_boxes(ea, eb, rho, n_ang=8, n_rad=1)
            max_by_k = [iv.mpf(0)] * (Nf + 1)
            for zb in bnd_boxes:
                ybr = c_pow(zb, ib_c) / 17
                omc = 1 - ybr
                rfac2_c = ybr / omc
                rc2 = (x_c * x_c) * rfac2_c
                wc = c_sqrt(1 - rc2)
                Wc = wc * c_sqrt((1 + wc) * iv.mpf("0.5"))
                phic = (2 + 2 * wc + wc * wc) / (2 * (1 + wc) * (1 + Wc) * Wc)
                kv = abs(pref_c * c_pow(omc, iv.mpf("-0.75")) * rfac2_c * phic)
                Jw = joukowski_param(2 * zb - 1)
                jp = iv.mpf(1)
                for k in range(Nf + 1):
                    cand = (kv * jp).b
                    if cand > max_by_k[k].b:
                        max_by_k[k] = iv.mpf(cand)
                    jp = jp * Jw
            for k in range(Nf + 1):
                rem_ox2[k] += gl_rem_from_M(ea, eb, rho, len(xg32), max_by_k[k]).b
    if only_rem_over_x2:
        return rem_ox2
    return [x2 * (acc_ox2[k] + iv.mpf([-rem_ox2[k].b, rem_ox2[k].b])) for k in range(Nf + 1)]


def eval_u_far_diff0_dual_p(x_fixed: iv.mpf, p_dual: DualIV, a4_iv: list[iv.mpf],
                            gl32: tuple[list[iv.mpf], list[iv.mpf]],
                            gl18: tuple[list[iv.mpf], list[iv.mpf]],
                            C_hp: iv.mpf, certify_rem: bool = True,
                            only_rem_over_x2: bool = False) -> DualIV:
    """
    Cancellation-free O(x^2) DualIV enclosure of u_4(x; a4, p_dual) - u_4(0; a4, p_dual)
    and its p-derivative for 0 <= x <= 0.1. When only_rem_over_x2=True, returns
    DualIV(rem_v_ox2, rem_d_ox2) bounding the remainder of (u_4(x) - u_4(0)) / x^2.
    """
    if not (x_fixed.a >= 0 and x_fixed.b <= mp.mpf("0.1")):
        raise ValueError(f"eval_u_far_diff0_dual_p requires 0 <= x <= 0.1, got {x_fixed}")
    R = iv.mpf(17)
    D1, D2, DR = DualIV(1), DualIV(2), DualIV(R)
    beta = (p_dual - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = beta.inv()
    R_mb = DR.pow_iv(-beta)
    pref = (-R_mb * C_hp) / (beta * 2)
    xg32, wg32 = gl32
    d0 = iv.mpf(2) ** (-22)
    a4_l1 = sum((abs(c) for c in a4_iv), iv.mpf(0))

    w_c0 = _mono_pow_zero_collar_dual(d0, ib, R)
    om_c0 = D1 - w_c0
    rfac2_c0 = w_c0 / om_c0
    x2_box = iv.mpf([0, (iv.mpf(x_fixed.b) ** 2).b])
    r2_c0 = rfac2_c0 * x2_box
    wc0 = (D1 - r2_c0).sqrt()
    Wc0 = wc0 * ((D1 + wc0) * iv.mpf("0.5")).sqrt()
    phic0 = (D2 + wc0 * 2 + wc0 * wc0) / ((D1 + wc0) * (D1 + Wc0) * Wc0 * 2)
    ker_ox2_c0 = om_c0.pow_iv(iv.mpf("-0.75")) * rfac2_c0 * phic0
    kv_hi = abs(ker_ox2_c0.v).b
    kd_hi = abs(ker_ox2_c0.d).b
    rem_v_ox2 = iv.mpf((abs(pref.v) * d0 * a4_l1 * kv_hi).b)
    rem_d_ox2 = iv.mpf(((abs(pref.d) * kv_hi + abs(pref.v) * kd_hi) * d0 * a4_l1).b)

    if (not certify_rem) and (not only_rem_over_x2):
        _, nodes_d = _get_far_dual_p_xlt3_table(p_dual, a4_iv, gl32, gl18, C_hp)
        x2 = x_fixed ** 2
        acc_v_m = _ZERO_MPI
        acc_d_m = _ZERO_MPI
        prec = iv.prec
        for wt_g_d, rfac_d in nodes_d:
            rfac2 = rfac_d * rfac_d
            r2 = rfac2 * x2
            w = (D1 - r2).sqrt()
            W = w * ((D1 + w) * iv.mpf("0.5")).sqrt()
            phi_d = (D2 + w * 2 + w * w) / ((D1 + w) * (D1 + W) * W * 2)
            term = wt_g_d * (rfac2 * phi_d)
            acc_v_m = mpi_add(acc_v_m, term.v._mpi_, prec)
            acc_d_m = mpi_add(acc_d_m, term.d._mpi_, prec)
        return DualIV(
            x2 * (iv.make_mpf(acc_v_m) + iv.mpf([-rem_v_ox2.b, rem_v_ox2.b])),
            x2 * (iv.make_mpf(acc_d_m) + iv.mpf([-rem_d_ox2.b, rem_d_ox2.b])),
        )

    dp_rad = iv.mpf("1e-2")
    p_disk = iv.mpc(p_dual.v + iv.mpf([-dp_rad.b, dp_rad.b]), iv.mpf([-dp_rad.b, dp_rad.b]))
    beta_disk = (p_disk - iv.mpf("0.5")) * iv.mpf("0.5")
    ib_disk = 1 / beta_disk
    R_mb_disk = c_pow(iv.mpc(17), -beta_disk)
    pref_disk = (-R_mb_disk * C_hp) / (2 * beta_disk)
    x_c = iv.mpc(iv.mpf([0, max(x_fixed.b, mp.mpf(0))]))
    x2 = x_fixed ** 2
    acc_ox2 = DualIV(0)
    subs = _far_eta_subpanels_x_lt_4(iv.mpf("3.0"), beta.v, d0_pow=22)
    for ea, eb in subs:
        if not only_rem_over_x2:
            mid, half = (ea + eb) * iv.mpf("0.5"), (eb - ea) * iv.mpf("0.5")
            for xq, wq in zip(xg32, wg32):
                eta = mid + half * xq
                gv = eval_cheb_clenshaw_iv(a4_iv, 2 * eta - iv.mpf(1))
                yb_R = DualIV(eta).pow_iv(ib) / R
                om = D1 - yb_R
                rfac2 = yb_R / om
                r2 = rfac2 * x2
                w = (D1 - r2).sqrt()
                W = w * ((D1 + w) * iv.mpf("0.5")).sqrt()
                phi_d = (D2 + w * 2 + w * w) / ((D1 + w) * (D1 + W) * W * 2)
                acc_ox2 = acc_ox2 + (om.pow_iv(iv.mpf("-0.75")) * rfac2 * phi_d) * (pref * (half * wq * gv))
        if certify_rem:
            rho = iv.mpf("1.8")
            _, bnd_boxes = bernstein_upper_half_boxes(ea, eb, rho, n_ang=8, n_rad=1)
            M_sup = iv.mpf(0)
            for zb in bnd_boxes:
                ybr = c_pow(zb, ib_disk) / 17
                omc = 1 - ybr
                rfac2_c = ybr / omc
                rc2 = (x_c * x_c) * rfac2_c
                wc = c_sqrt(1 - rc2)
                Wc = wc * c_sqrt((1 + wc) * iv.mpf("0.5"))
                phic = (2 + 2 * wc + wc * wc) / (2 * (1 + wc) * (1 + Wc) * Wc)
                kv = abs(pref_disk * c_pow(omc, iv.mpf("-0.75")) * rfac2_c * phic)
                Jw = joukowski_param(2 * zb - 1)
                gb = iv.mpf(0)
                jp = iv.mpf(1)
                for ck in a4_iv:
                    gb += abs(ck) * jp
                    jp = jp * Jw
                cand = (kv * gb).b
                if cand > M_sup.b:
                    M_sup = iv.mpf(cand)
            rv = gl_rem_from_M(ea, eb, rho, len(xg32), M_sup)
            rem_v_ox2 += rv.b
            rem_d_ox2 += (rv / dp_rad).b * abs(p_dual.d).b
    if only_rem_over_x2:
        return DualIV(rem_v_ox2, rem_d_ox2)
    return DualIV(
        x2 * (acc_ox2.v + iv.mpf([-rem_v_ox2.b, rem_v_ox2.b])),
        x2 * (acc_ox2.d + iv.mpf([-rem_d_ox2.b, rem_d_ox2.b])),
    )


def bound_u_total_real_box_iv(pm: int, x_box: iv.mpf, a_panels: list[list[iv.mpf]],
                              p_iv: iv.mpf, edges: list[iv.mpf], C_hp: iv.mpf) -> iv.mpf:
    """
    Cancellation-free, 1/x-free rigorous real-box enclosure of u(x; a, p) for wide boxes
    x_box = [x_a, x_b] subset [a_pm, b_pm] with x_a > 0 on finite panels pm in {0, 1, 2, 3}.
    Pairs principal and image integrals on [a_m, x] and [x, b_m] using exact monotone-endpoint
    kernel factors bounded in [0, 4] everywhere up to x -> 0^+ and x -> 4^-.
    """
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    xa = iv.mpf(x_box.a)
    xb = iv.mpf(x_box.b)
    if not (xa.a > 0):
        raise ValueError(f"bound_u_total_real_box_iv requires x_box.a > 0, got {x_box}")

    tot = iv.mpf(0)
    n_b = 32

    for m in range(4):
        am, bm = edges[m], edges[m + 1]
        hm = bm - am
        inv_hm = iv.mpf(1) / hm
        a_vec = a_panels[m]

        if m == pm:
            # 1. Left sub-integral xi in [a_m, x] via xi = x - (x - a_m)*s^2, s in [0, 1]:
            if m == 0:
                sx = iv.sqrt(x_box)
                acc_l = iv.mpf(0)
                for jb in range(n_b):
                    sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
                    s_iv = iv.mpf([sa.a, sb.b])
                    s2 = s_iv ** 2
                    om_s2 = iv.mpf(1) - s2
                    xi_iv = x_box * om_s2
                    gv = eval_cheb_clenshaw_iv(a_vec, 2 * xi_iv * inv_hm - iv.mpf(1))
                    fac_s = 2 * om_s2 * (iv.mpf(1) - s_iv / iv.sqrt(iv.mpf(2) - s2))
                    acc_l += fac_s * gv * (sb - sa)
                tot += (-C_hp) * sx * acc_l
            else:
                dx_l = iv.mpf([max((xa - am).a, mp.mpf(0)), max((xb - am).b, mp.mpf(0))])
                sdx_l = iv.sqrt(dx_l)
                if sdx_l.b > 0:
                    acc_l = iv.mpf(0)
                    for jb in range(n_b):
                        sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
                        s_iv = iv.mpf([sa.a, sb.b])
                        s2 = s_iv ** 2
                        # xi / x = 1 - (1 - am/x)*s^2 is decreasing in x and s:
                        xi_over_x = iv.mpf([
                            (iv.mpf(1) - (iv.mpf(1) - am / xb) * (sb ** 2)).a,
                            (iv.mpf(1) - (iv.mpf(1) - am / xa) * (sa ** 2)).b,
                        ])
                        xi_iv = am + (x_box - am) * (iv.mpf(1) - s2)
                        xi_iv = iv.mpf([max(xi_iv.a, am.a), min(xi_iv.b, xb.b)])
                        gv = eval_cheb_clenshaw_iv(a_vec, 2 * (xi_iv - am) * inv_hm - iv.mpf(1))
                        q_sub = (s_iv * sdx_l) / iv.sqrt(x_box + xi_iv)
                        q_sub = iv.mpf([max(q_sub.a, mp.mpf(0)), min(q_sub.b, mp.mpf(1))])
                        acc_l += (2 * xi_over_x) * (iv.mpf(1) - q_sub) * gv * (sb - sa)
                    tot += (-C_hp) * sdx_l * acc_l

            # 2. Right sub-integral xi in [x, b_m] via xi = x + (b_m - x)*w^2, w in [0, 1]:
            dx_r = iv.mpf([max((bm - xb).a, mp.mpf(0)), max((bm - xa).b, mp.mpf(0))])
            sdx_r = iv.sqrt(dx_r)
            if sdx_r.b > 0:
                acc_r = iv.mpf(0)
                r_xa = iv.mpf([max((bm / xa - iv.mpf(1)).a, mp.mpf(0)), max((bm / xa - iv.mpf(1)).b, mp.mpf(0))])
                r_xb = iv.mpf([max((bm / xb - iv.mpf(1)).a, mp.mpf(0)), max((bm / xb - iv.mpf(1)).b, mp.mpf(0))])
                for jb in range(n_b):
                    wa, wb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
                    w_iv = iv.mpf([wa.a, wb.b])
                    w2 = w_iv ** 2
                    # q1 = 1 / (2 + (bm/x - 1)*w^2) in [0, 1/2], increasing in x, decreasing in w:
                    q1_lo = (iv.mpf(1) / (iv.mpf(2) + r_xa.b * (wb ** 2))).a
                    q1_hi = (iv.mpf(1) / (iv.mpf(2) + r_xb.a * (wa ** 2))).b
                    q1 = iv.mpf([max(q1_lo, mp.mpf(0)), min(q1_hi, mp.mpf("0.5"))])
                    # q2 = w*sqrt(bm - x) / sqrt(2*x + (bm - x)*w^2) in [0, 1], decreasing in x, increasing in w:
                    q2_lo = (wa * iv.sqrt(dx_r.a) / iv.sqrt(2 * xb + dx_r.a * (wa ** 2))).a
                    q2_hi = (wb * iv.sqrt(dx_r.b) / iv.sqrt(2 * xa + dx_r.b * (wb ** 2))).b
                    q2 = iv.mpf([max(q2_lo, mp.mpf(0)), min(q2_hi, mp.mpf(1))])
                    xi_lo = (xa + iv.mpf(max((bm - xa).a, mp.mpf(0))) * (wa ** 2)).a
                    xi_hi = (xb + iv.mpf(max((bm - xb).b, mp.mpf(0))) * (wb ** 2)).b
                    xi_iv = iv.mpf([max(xi_lo, xa.a), min(max(xi_hi, xa.a), bm.b)])
                    gv = eval_cheb_clenshaw_iv(a_vec, 2 * (xi_iv - am) * inv_hm - iv.mpf(1))
                    ker_w = 4 * (iv.mpf(1) - q1) / (iv.mpf(1) + q2)
                    acc_r += ker_w * gv * (wb - wa)
                tot += (-C_hp) * sdx_r * acc_r

        elif m > pm:
            # Right off-panel m > pm (am >= b_pm >= xb): xi = am + hm * w^2, w in [0, 1]
            d_iv = iv.mpf([max((am - xb).a, mp.mpf(0)), max((am - xa).b, mp.mpf(0))])
            acc_o = iv.mpf(0)
            for jb in range(n_b):
                wa, wb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
                w_iv = iv.mpf([wa.a, wb.b])
                w2 = w_iv ** 2
                xi_iv = am + hm * w2
                # w / sqrt(d + hm * w^2) is decreasing in d, increasing in w:
                ws_lo = (wa / iv.sqrt(d_iv.b + hm * (wa ** 2))).a
                ws_hi = (wb / iv.sqrt(d_iv.a + hm * (wb ** 2))).b
                w_over_sd = iv.mpf([max(ws_lo, mp.mpf(0)), ws_hi])
                sd = iv.sqrt(d_iv + hm * w2)
                ss = iv.sqrt(xi_iv + x_box)
                gv = eval_cheb_clenshaw_iv(a_vec, 2 * w2 - iv.mpf(1))
                acc_o += (4 * hm * w_over_sd) * (xi_iv / (ss * (ss + sd))) * gv * (wb - wa)
            tot += (-C_hp) * acc_o

        else:
            # Left off-panel m < pm (bm <= a_pm <= xa, xa >= 1/20): xi = bm - hm * w^2, w in [0, 1]
            d_iv = iv.mpf([max((xa - bm).a, mp.mpf(0)), max((xb - bm).b, mp.mpf(0))])
            acc_o = iv.mpf(0)
            for jb in range(n_b):
                wa, wb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
                w_iv = iv.mpf([wa.a, wb.b])
                w2 = w_iv ** 2
                xi_iv = bm - hm * w2
                ws_lo = (wa / iv.sqrt(d_iv.b + hm * (wa ** 2))).a
                ws_hi = (wb / iv.sqrt(d_iv.a + hm * (wb ** 2))).b
                w_over_sd = iv.mpf([max(ws_lo, mp.mpf(0)), ws_hi])
                sd = iv.sqrt(d_iv + hm * w2)
                ss = iv.sqrt(x_box + xi_iv)
                gv = eval_cheb_clenshaw_iv(a_vec, iv.mpf(1) - 2 * w2)
                acc_o += (4 * hm * w_over_sd) * ((xi_iv ** 2) / (ss * (ss + sd))) * gv * (wb - wa)
            tot += (-C_hp / x_box) * acc_o

    # Far Panel m == 4 contribution on x_box subset (0, 4]:
    a4 = a_panels[4]
    pref4_lo = -C_hp * (R ** (-beta)) / (2 * beta)
    # eta in [0, 1/2]:
    eta_subs = [(iv.mpf(0), iv.mpf("0.0625"))] + [
        (iv.mpf("0.0625") + iv.mpf("0.4375") * jb / 20, iv.mpf("0.0625") + iv.mpf("0.4375") * (jb + 1) / 20)
        for jb in range(20)
    ]
    for ea, eb in eta_subs:
        e_iv = iv.mpf([ea.a, eb.b])
        om = iv.mpf(1) - (e_iv ** ib) / R
        r = x_box * (e_iv ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om)
        s1, s2 = iv.sqrt(iv.mpf(1) - r), iv.sqrt(iv.mpf(1) + r)
        diff = 2 / (s1 * s2 * (s1 + s2))
        gv = eval_cheb_clenshaw_iv(a4, 2 * e_iv - iv.mpf(1))
        tot += pref4_lo * (om ** iv.mpf("-0.75")) * diff * gv * (eb - ea)

    # eta in [1/2, 1] via eta = 1 - s^2, s in [0, 1/sqrt(2)]:
    s_top = iv.mpf(1) / iv.sqrt(iv.mpf(2))
    pref4_hi = (-C_hp) * (R ** (iv.mpf(1) - p_iv * iv.mpf("0.5"))) / (2 * beta)
    d4_iv = iv.mpf([max((iv.mpf(4) - xb).a, mp.mpf(0)), max((iv.mpf(4) - xa).b, mp.mpf(0))])
    for jb in range(n_b):
        sa, sb = s_top * jb / n_b, s_top * (jb + 1) / n_b
        s_iv = iv.mpf([sa.a, sb.b])
        s2 = s_iv ** 2
        eta_iv = iv.mpf(1) - s2
        emib = eta_iv ** (-ib)
        xi_iv = iv.sqrt(R * emib - iv.mpf(1))
        # Q4(s) = (xi - 4)/s^2 = R * ((1 - s^2)^(-ib) - 1)/s^2 / (xi + 4)
        if jb == 0:
            sb2 = sb ** 2
            sec_s = iv.mpf([ib.a, (((iv.mpf(1) - sb2) ** (-ib) - iv.mpf(1)) / sb2).b])
        else:
            sec_s = (emib - iv.mpf(1)) / s2
        Q4 = (R * sec_s) / (xi_iv + iv.mpf(4))
        ss_lo = (sa / iv.sqrt(d4_iv.b + (sa ** 2) * Q4.b)).a
        ss_hi = (sb / iv.sqrt(d4_iv.a + (sb ** 2) * Q4.a)).b
        s_over_sd = iv.mpf([max(ss_lo, mp.mpf(0)), ss_hi])
        sd = iv.sqrt(d4_iv + s2 * Q4)
        ss = iv.sqrt(xi_iv + x_box)
        gv = eval_cheb_clenshaw_iv(a4, 2 * eta_iv - iv.mpf(1))
        tot += pref4_hi * (eta_iv ** (-iv.mpf("0.75") * ib)) * ((4 * s_over_sd) / (ss * (ss + sd))) * gv * (sb - sa)

    return tot


# ---------------------------------------------------------------------------
# 6. Full Continuum Velocity u(x; a, p) at Point / Box / Complex Ellipse
# ---------------------------------------------------------------------------

def eval_u_total_iv(y_target: iv.mpf | None, x_fixed: iv.mpf | None, a_panels: list[list[iv.mpf]],
                    p_iv: iv.mpf, edges: list[iv.mpf], gl68, gl32, gl18, C_hp: iv.mpf,
                    certify_rem: bool = True, *, owner: iv.mpf | None = None) -> iv.mpf:
    """Evaluate exact continuum velocity u(x; a, p) across all 5 panels."""
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    x_eval = iv.sqrt(R * (y_target ** (-ib)) - iv.mpf(1)) if y_target is not None else x_fixed
    assert x_eval is not None
    total = iv.mpf(0)
    for m in range(4):
        row_m = fin_panel_basis_row_iv(m, x_eval, len(a_panels[m]) - 1, edges, gl68, C_hp)
        total += sum((row_m[k] * a_panels[m][k] for k in range(len(row_m))), iv.mpf(0))
    row_4 = far_panel_basis_row_iv(y_target, x_fixed, p_iv, len(a_panels[4]) - 1, gl32, gl18, C_hp, certify_rem=certify_rem, owner=owner)
    total += sum((row_4[k] * a_panels[4][k] for k in range(len(row_4))), iv.mpf(0))
    return total


_GL_COMPLEX_PANEL_CACHE: dict = {}


def _get_gl_panel_iv(n_pts: int):
    key = (iv.prec, n_pts)
    val = _GL_COMPLEX_PANEL_CACHE.get(key)
    if val is None:
        val = iv_gl_certified(n_pts, dps=iv.dps)
        _GL_COMPLEX_PANEL_CACHE[key] = val
    return val


def _eval_cheb_mpc_box(coeffs: list[iv.mpf], z_box: iv.mpc) -> iv.mpc:
    """
    Outward-rounded complex enclosure of sum_{k=0}^N coeffs[k] * T_k(z) over z in z_box,
    using point evaluation at midpoint z_mid plus the tighter of the two exact Joukowski
    derivative bounds |T'_k(w)| <= k^2 * J_w^(k-1) and |T'_k(w)| <= k * J_w^k / sqrt(|1 - w^2|)
    on the convex rectangle z_box. Eliminates Clenshaw wrapping on wide boxes.
    """
    z_mid = iv.mpc(iv.mpf(z_box.real.mid), iv.mpf(z_box.imag.mid))
    n = len(coeffs) - 1
    if n < 0:
        return iv.mpc(0)
    t_prev = iv.mpc(1)
    val_mid = iv.mpc(coeffs[0])
    if n >= 1:
        t_cur = z_mid
        val_mid += coeffs[1] * t_cur
        two_z = 2 * z_mid
        for k in range(2, n + 1):
            t_nxt = two_z * t_cur - t_prev
            val_mid += coeffs[k] * t_nxt
            t_prev, t_cur = t_cur, t_nxt
    dz_rad = iv.mpf(abs(z_box - z_mid).b)
    if dz_rad.b == 0:
        return val_mid
    Jw = joukowski_param(z_box)
    om_z2_lo = abs(1 - z_box * z_box).a
    inv_sq_om = (iv.mpf(1) / iv.sqrt(iv.mpf(om_z2_lo))) if om_z2_lo > 0 else None
    jp_prev = iv.mpf(1)
    lip = iv.mpf(0)
    lip_k2 = iv.mpf(0)
    osc = iv.mpf(0)
    for k in range(1, n + 1):
        ak = abs(coeffs[k])
        jp_cur = jp_prev * Jw
        d_b1 = (k * k) * jp_prev
        lip_k2 += ak * d_b1
        if inv_sq_om is not None:
            d_b2 = k * jp_cur * inv_sq_om
            d_b = iv.mpf(min(d_b1.b, d_b2.b))
        else:
            d_b = d_b1
        lip += ak * d_b
        osc += 2 * ak * jp_cur
        jp_prev = jp_cur
    rad = min((lip * dz_rad).b, osc.b)
    enc1 = val_mid + iv.mpc(iv.mpf([-rad, rad]), iv.mpf([-rad, rad]))
    if z_box.real.b >= mp.mpf(-1) and z_box.real.a <= mp.mpf(1):
        xr_lo = max(z_box.real.a, mp.mpf(-1))
        xr_hi = min(z_box.real.b, mp.mpf(1))
        p_real = eval_cheb_clenshaw_iv(coeffs, iv.mpf([xr_lo, xr_hi]))
        dx_out = max(mp.mpf(0), mp.mpf(-1) - z_box.real.a, z_box.real.b - mp.mpf(1))
        dy_max = max(abs(z_box.imag.a), abs(z_box.imag.b))
        r_perp = iv.sqrt(iv.mpf(dx_out) ** 2 + iv.mpf(dy_max) ** 2)
        rad_p = min((lip_k2 * r_perp).b, osc.b)
        enc2_re = p_real + iv.mpf([-rad_p, rad_p])
        enc2_im = iv.mpf([-rad_p, rad_p])
        return iv.mpc(
            iv.mpf([max(enc1.real.a, enc2_re.a), min(enc1.real.b, enc2_re.b)]),
            iv.mpf([max(enc1.imag.a, enc2_im.a), min(enc1.imag.b, enc2_im.b)]),
        )
    return enc1


_COMPLEX_FAR_ETA_CACHE: dict = {}


def _get_complex_far_eta_table(p_iv: iv.mpf, a4_vec: list[iv.mpf], C_hp: iv.mpf):
    prec = iv.prec
    key = (prec, p_iv._mpi_, C_hp._mpi_, tuple(c._mpi_ for c in a4_vec))
    cached = _COMPLEX_FAR_ETA_CACHE.get(key)
    if cached is not None:
        return cached
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    pref4_lo = iv.mpc(-C_hp * (R ** (-beta)) / (2 * beta))
    tab48 = []
    for jb in range(48):
        ea, eb = iv.mpf(jb) / 48, iv.mpf(jb + 1) / 48
        eb_iv = iv.mpf([ea.a, eb.b])
        om = iv.mpf(1) - (eb_iv ** ib) / R
        rfac_c = iv.mpc((eb_iv ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om))
        gv = eval_cheb_clenshaw_iv(a4_vec, 2 * eb_iv - iv.mpf(1))
        wt_c = pref4_lo * iv.mpc((om ** iv.mpf("-0.75")) * gv * (eb - ea))
        tab48.append((rfac_c, wt_c))
    tab56 = []
    for jb in range(56):
        ea, eb = iv.mpf(jb) / 64, iv.mpf(jb + 1) / 64
        eb_iv = iv.mpf([ea.a, eb.b])
        om = iv.mpf(1) - (eb_iv ** ib) / R
        rfac_c = iv.mpc((eb_iv ** (ib * iv.mpf("0.5"))) / iv.sqrt(R * om))
        gv = eval_cheb_clenshaw_iv(a4_vec, 2 * eb_iv - iv.mpf(1))
        wt_c = pref4_lo * iv.mpc((om ** iv.mpf("-0.75")) * gv * (eb - ea))
        tab56.append((rfac_c, wt_c))
    val = (tab48, tab56)
    if len(_COMPLEX_FAR_ETA_CACHE) > 8:
        _COMPLEX_FAR_ETA_CACHE.clear()
    _COMPLEX_FAR_ETA_CACHE[key] = val
    return val


def bound_u_total_complex_open_panel(panel_q: int, theta_c: iv.mpc, a_panels: list[list[iv.mpf]],
                                     p_iv: iv.mpf, edges: list[iv.mpf], C_hp: iv.mpf,
                                     Up0_known: iv.mpf | None = None) -> iv.mpc:
    """
    Signed O(1)-box holomorphic enclosure of u(x(theta_c); a, p) when theta_c lies in a small
    convex Bernstein ellipse box strictly inside the open panel q in {0,1,2,3,4}.
    Asserts branch-cut avoidance everywhere and preserves polynomial/kernel signs so Re(V) > 0.
    """
    if panel_q == 0 and abs(theta_c).b <= mp.mpf("0.65"):
        Up0_c = Up0_known if Up0_known is not None else _eval_up0_closed_and_far_iv(a_panels, p_iv, edges, C_hp)
        du_sqx_bar, _ = _bound_panel0_small_theta_complex(
            theta_c, a_panels, p_iv, edges, C_hp, [len(pan) - 1 for pan in a_panels], need_cols=False
        )
        sh = c_sin(theta_c * iv.mpf("0.5"))
        sq_xc_abs = iv.sqrt(edges[1]) * iv.mpf(abs(sh).b)
        rad = (du_sqx_bar * sq_xc_abs).b
        return iv.mpc(Up0_c) + iv.mpc(iv.mpf([-rad, rad]), iv.mpf([-rad, rad]))

    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    sh = c_sin(theta_c * iv.mpf("0.5"))
    ch = c_cos(theta_c * iv.mpf("0.5"))
    t_c = sh * sh          # sin^2(theta/2), strictly in Re > 0
    omt_c = ch * ch        # cos^2(theta/2), strictly in Re > 0
    if not (t_c.real.a > 0 and omt_c.real.a > 0):
        raise AssertionError(f"Complex theta box exits open panel {panel_q}: t={t_c}, 1-t={omt_c}")

    n_b = 32
    tot = iv.mpc(0)

    if panel_q < 4:
        aq, bq = edges[panel_q], edges[panel_q + 1]
        hq = bq - aq
        xc = aq + hq * t_c
        pref_x = iv.mpc(-C_hp) / xc
        for m in range(4):
            am, bm = edges[m], edges[m + 1]
            hm = bm - am
            a_vec = a_panels[m]
            if m > panel_q:
                # Off-panel m > panel_q: integral is over REAL xi in [am, bm] where Re(am - xc) > 0.
                # Real substitution w(tau) = w0 + dw * tau, xi - am = w(tau)^2 - d_R in [0, hm]
                # keeps 2*(xi - am)/hm - 1 in [-1, 1] (zero complex Chebyshev J_w^N blowup!).
                diff_c = am - xc
                d_R = iv.mpf(diff_c.real.a)
                if not (d_R.a > 0):
                    raise AssertionError(f"Off-panel m={m} > q={panel_q} fails Re(am - xc) > 0: {diff_c}")
                delta_c = iv.mpc(iv.mpf([0, max(mp.mpf(0), diff_c.real.b - d_R.a)]), diff_c.imag)
                w0 = iv.sqrt(d_R)
                dw = hm / (iv.sqrt(d_R + hm) + w0)
                for jb in range(n_b):
                    tau = iv.mpf([jb, jb + 1]) / n_b
                    w_tau = w0 + dw * tau
                    dxi = dw * tau * (2 * w0 + dw * tau)
                    xi_r = am + dxi
                    inv_w2 = iv.mpf(1) / (w_tau ** 2)
                    q_root = c_sqrt(iv.mpc(iv.mpf(1) + delta_c.real * inv_w2, delta_c.imag * inv_w2))
                    sdc = w_tau * q_root
                    ssc = c_sqrt(xi_r + xc)
                    gv = eval_cheb_clenshaw_iv(a_vec, 2 * dxi / hm - iv.mpf(1))
                    kc = ((((iv.mpc(-C_hp) * (4 * dw * xi_r)) / q_root) / ssc) / (sdc + ssc)) / n_b
                    tot += kc * iv.mpc(gv)
            elif m < panel_q:
                # Off-panel m < panel_q: integral is over REAL xi in [am, bm] where Re(xc - bm) > 0.
                diff_c = xc - bm
                d_R = iv.mpf(diff_c.real.a)
                if not (d_R.a > 0):
                    raise AssertionError(f"Off-panel m={m} < q={panel_q} fails Re(xc - bm) > 0: {diff_c}")
                delta_c = iv.mpc(iv.mpf([0, max(mp.mpf(0), diff_c.real.b - d_R.a)]), diff_c.imag)
                w0 = iv.sqrt(d_R)
                dw = hm / (iv.sqrt(d_R + hm) + w0)
                for jb in range(n_b):
                    tau = iv.mpf([jb, jb + 1]) / n_b
                    w_tau = w0 + dw * tau
                    dxi_from_b = dw * tau * (2 * w0 + dw * tau)
                    xi_r = bm - dxi_from_b
                    inv_w2 = iv.mpf(1) / (w_tau ** 2)
                    q_root = c_sqrt(iv.mpc(iv.mpf(1) + delta_c.real * inv_w2, delta_c.imag * inv_w2))
                    sdc = w_tau * q_root
                    ssc = c_sqrt(xc + xi_r)
                    gv = eval_cheb_clenshaw_iv(a_vec, iv.mpf(1) - 2 * dxi_from_b / hm)
                    kc = ((((pref_x * (4 * dw * (xi_r ** 2))) / q_root) / ssc) / (sdc + ssc)) / n_b
                    tot += kc * iv.mpc(gv)
            else:
                # m == panel_q: combine principal + image integrals on [aq, xc] and [xc, bq]
                # so xc / xc and +I_prin - I_img cancel algebraically with zero 1/xc wrapping!
                n_b_same = 32 if len(a_vec) > 50 else 24
                shL = iv.sqrt(hq) * sh
                shR = iv.sqrt(hq) * ch
                om_aq_xc = iv.mpc(1) if panel_q == 0 else (1 - am / xc)
                for jb in range(n_b_same):
                    tau = iv.mpf([jb, jb + 1]) / n_b_same
                    tau2 = tau * tau
                    dxiL = (hq * t_c) * (iv.mpf(1) - tau2)
                    xicL = am + dxiL
                    xi_over_xc = 1 - om_aq_xc * tau2
                    q_sub = (tau * shL) / c_sqrt(xc + xicL)
                    gL = _eval_cheb_mpc_box(a_vec, 2 * dxiL / hm - 1)
                    tot += (iv.mpc(-C_hp) * shL * (2 * xi_over_xc) * (1 - q_sub) * gL) / n_b_same

                    dxiR = hq * t_c + (hq * omt_c) * tau2
                    xicR = am + dxiR
                    ssR = c_sqrt(xicR + xc)
                    kerR = (4 * xicR) / (ssR * (ssR + tau * shR))
                    gR = _eval_cheb_mpc_box(a_vec, 2 * dxiR / hm - 1)
                    tot += (iv.mpc(-C_hp) * shR * kerR * gR) / n_b_same

        if not ((4 - xc).real.a > 0):
            raise AssertionError(f"Complex xc approaches 4 on panel {panel_q}: 4 - xc = {4 - xc}")
        a4_vec = a_panels[4]
        tab48, tab56 = _get_complex_far_eta_table(p_iv, a4_vec, C_hp)
        if (abs(xc) / 4).b <= mp.mpf("0.88"):
            # |rc| <= 0.88 across all eta in [0, 1], and (1 - eta^ib / 17)^(-0.75) varies by < 4.7% total!
            for rfac_c, wt_c in tab48:
                rc = xc * rfac_c
                s1, s2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                tot += wt_c * (2 / (s1 * s2 * (s1 + s2)))
        else:
            # Near xc -> 4 on panel 3: smooth bounded-rc formula on [0, 7/8], w = 1 - eta on [7/8, 1]
            for rfac_c, wt_c in tab56:
                rc = xc * rfac_c
                s1, s2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
                tot += wt_c * (2 / (s1 * s2 * (s1 + s2)))
            # On eta = 1 - w in [7/8, 1] (w in [0, 1/8], d_eta = -dw => ZERO numerator s!):
            w_top = iv.mpf("0.125")
            pref4_hi = iv.mpc((-C_hp) * (R ** (iv.mpf(1) - p_iv * iv.mpf("0.5"))) / (2 * beta))
            Q4_min = (R * ib) / (iv.sqrt(R * ((iv.mpf(7) / 8) ** (-ib)) - iv.mpf(1)) + 4)
            dx4_hi = float(abs(4 - xc).b)
            w_del_f = min(0.0005, max(1e-30, 0.25 * dx4_hi))
            w_del = iv.mpf(w_del_f)
            g4_del_sup = abs(eval_cheb_clenshaw_iv(a4_vec, iv.mpf([(iv.mpf(1) - 2 * w_del).a, mp.mpf(1)])))
            rad_del = (
                abs(pref4_hi)
                * ((iv.mpf(1) - w_del) ** (-iv.mpf("0.75") * ib))
                * (4 * iv.sqrt(w_del) / (iv.sqrt(Q4_min) * abs(4 + xc)))
                * g4_del_sup
            ).b
            tot += iv.mpc(iv.mpf([-rad_del, rad_del]), iv.mpf([-rad_del, rad_del]))

            w_pts = [w_del]
            cur_w = w_del_f * 1.5
            while cur_w < 0.125 * 0.96:
                w_pts.append(iv.mpf(cur_w))
                cur_w *= 1.5
            w_pts.append(w_top)
            for wa, wb in zip(w_pts[:-1], w_pts[1:]):
                wb_iv = iv.mpf([wa.a, wb.b])
                eta_b = iv.mpf(1) - wb_iv
                emib = eta_b ** (-ib)
                xi_b = iv.sqrt(R * emib - iv.mpf(1))
                Q4_b = (R * ((emib - iv.mpf(1)) / wb_iv)) / (xi_b + 4)
                sd = c_sqrt((4 - xc) + wb_iv * Q4_b)
                ss = c_sqrt(xi_b + xc)
                kc = pref4_hi * iv.mpc(eta_b ** (-iv.mpf("0.75") * ib)) * (2 / (sd * ss * (sd + ss)))
                gv = eval_cheb_clenshaw_iv(a4_vec, 2 * eta_b - iv.mpf(1))
                tot += kc * iv.mpc(gv) * (wb - wa)
        return tot

    # panel_q == 4: signed yc^(-ib)-factored enclosure!
    u_signed_4, _, _ = _bound_far_panel_complex_pieces(t_c, iv.mpc(p_iv), a_panels, edges, C_hp, need_modes=False)
    return u_signed_4


def _eval_up0_closed_and_far_iv(a_panels: list[list[iv.mpf]], p_iv: iv.mpf, edges: list[iv.mpf], C_hp: iv.mpf) -> iv.mpf:
    """Fast certified enclosure of Up0 = u(0; a, p) for complex open-panel bounds."""
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    sb0 = iv.sqrt(edges[1])
    tot = sum(((-C_hp) * (-2 * sb0 / (4 * k * k - 1)) * ck for k, ck in enumerate(a_panels[0])), iv.mpf(0))
    for m in range(1, 4):
        am, bm = edges[m], edges[m + 1]
        hm = bm - am
        t0 = iv.sqrt(am)
        dt = hm / (iv.sqrt(bm) + t0)
        for jb in range(16):
            tau = iv.mpf([jb / 16, (jb + 1) / 16])
            dxi = dt * tau * (2 * t0 + dt * tau)
            Tv = cheb_T_vec_iv(len(a_panels[m]) - 1, 2 * dxi / hm - iv.mpf(1))
            gv = sum((ck * Tv[k] for k, ck in enumerate(a_panels[m])), iv.mpf(0))
            tot += (-C_hp) * (2 * dt / 16) * gv
    pref4 = -C_hp * (R ** (-beta)) / (2 * beta)
    for jb in range(16):
        e_iv = iv.mpf([jb / 16, (jb + 1) / 16])
        om = iv.mpf(1) - (e_iv ** ib) / R
        Tv = cheb_T_vec_iv(len(a_panels[4]) - 1, 2 * e_iv - iv.mpf(1))
        gv = sum((ck * Tv[k] for k, ck in enumerate(a_panels[4])), iv.mpf(0))
        tot += pref4 * (om ** iv.mpf("-0.75")) * gv * (iv.mpf(1) / 16)
    return tot


def _real_zero_collar_cpow_vel(b_hi: iv.mpf, alpha_c: iv.mpc) -> iv.mpc:
    """Outward complex box enclosing t^alpha_c for real t in [0, b_hi] when Re(alpha_c) > 0."""
    if not (b_hi.a >= 0 and b_hi.b > 0 and alpha_c.real.a > 0):
        raise AssertionError(f"_real_zero_collar_cpow_vel invalid args: b_hi={b_hi}, alpha_c={alpha_c}")
    rad = (iv.mpf(b_hi.b) ** iv.mpf(alpha_c.real.a)).b
    r_iv = iv.mpf([-rad, rad])
    return iv.mpc(r_iv, r_iv)


def _bound_panel0_small_theta_complex(
    th_c: iv.mpc, a_panels: list[list[iv.mpf]], p_bar: iv.mpf,
    edges: list[iv.mpf], C_hp: iv.mpf, N_list: list[int], need_cols: bool = False,
) -> tuple[iv.mpf, list[iv.mpf] | None]:
    """
    Cancellation-free complex contour bound on |(u(xc; a, p) - u(0; a, p)) / sqrt(xc)| for
    Panel 0 when |th_c| <= 0.65 (so Re(xc) > 0, Re(x1 - xc) > 0, and |xc / x1| <= 0.15).
    Deforms [0, x1] to Gamma_0 = [0, xc] U [xc, 2*xc] U [2*xc, x1], separates constant g_0(0)
    (which satisfies |u_0(xc; 1) - u_0(0; 1)| = O(|xc|^2) identically), and bounds both
    T_k(2*xi/x1 - 1) - (-1)^k and panels m = 1..4 (plus Cauchy p-disk) with zero 1/xc blow-up.
    """
    sh = c_sin(th_c * iv.mpf("0.5"))
    ch = c_cos(th_c * iv.mpf("0.5"))
    ts = sh * sh
    omts = ch * ch
    if not (ts.real.a > 0 and omts.real.a > 0):
        raise AssertionError(f"_bound_panel0_small_theta_complex exits open panel 0: ts={ts}")
    x1 = edges[1]
    xc = x1 * ts
    if not (xc.real.a > 0 and (x1 - xc).real.a > 0):
        raise AssertionError(f"_bound_panel0_small_theta_complex fails Re>0: xc={xc}")
    abs_xc = iv.mpf(abs(xc).b)
    r0_max = abs_xc / x1
    if not (r0_max.b <= mp.mpf("0.15")):
        raise AssertionError(f"_bound_panel0_small_theta_complex r0_max={r0_max} exceeds 0.15")

    # Constant mode u_0(xc; 1) - u_0(0; 1): exact power series bound <= C_hp * (5 / (12 * x1^(3/2))) * |xc|^2 / (1 - r0_max^2)
    K_const0_sqx = C_hp * (iv.mpf(5) / (12 * (x1 ** iv.mpf("1.5")))) * (abs_xc ** iv.mpf("1.5")) / (iv.mpf(1) - r0_max ** 2)

    # By convexity of Bernstein ellipses E_J, max_{xi in [0, 2*xc] U [2*xc, x1]} J(2*xi/x1 - 1)
    # is attained at the vertices xi = 0 (J=1), xi = x1 (J=1), or xi = 2*xc:
    J_all = iv.mpf(joukowski_param(4 * xc / x1 - 1).b)

    sq2 = iv.sqrt(iv.mpf(2))
    C_0_xc = C_hp * (iv.mpf(4) / 3 + (4 - 2 * sq2) / 3 + iv.mpf(2))
    C_xc_2xc = C_hp * (iv.mpf(8) / 3 + 2 * sq2 / 3 + 2 * (sq2 - iv.mpf(1)))
    C_seg12 = C_0_xc + C_xc_2xc

    r_seg3_max = iv.sqrt(iv.mpf(1) + 4 * (r0_max ** 2)) * iv.mpf("0.5")
    if not (r_seg3_max.b < mp.mpf("0.60")):
        raise AssertionError(f"Unexpected r_seg3_max={r_seg3_max}")
    D_fac = iv.mpf(5) / (8 * (iv.mpf(1) - r_seg3_max ** 2))
    seg_len_rat = iv.mpf(abs(x1 - 2 * xc).b) / (x1 - 2 * abs_xc)
    K_tail_52 = C_hp * D_fac * ((iv.mpf(2) ** iv.mpf("0.75")) / 3) * seg_len_rat
    K_tail_32 = C_hp * D_fac * (2 * (iv.mpf(2) ** iv.mpf("0.25"))) * seg_len_rat * abs_xc

    N0 = N_list[0]
    a0 = a_panels[0]
    g0_at_0 = sum(((-1 if (k % 2 == 1) else 1) * ck for k, ck in enumerate(a0)), iv.mpf(0))
    du_sqx_bar = abs(g0_at_0) * K_const0_sqx

    tilde_mode_sqx = [iv.mpf(0)] * (N0 + 1)
    jp_prev = iv.mpf(1)
    for k in range(1, N0 + 1):
        jp_cur = jp_prev * J_all
        # On [0, 2*xc]: |T_k(2*xi/x1 - 1) - (-1)^k| <= min(2 * J^k, 4 * k^2 * (|xc|/x1) * J^(k-1))
        sup_near = iv.mpf(min((2 * jp_cur).b, (4 * (k * k) * r0_max * jp_prev).b))
        b_seg12 = C_seg12 * sup_near
        # On [2*xc, x1]: min of |tilde_T_k| <= 2 * J^k vs |tilde_T_k(xi)| <= (2*k^2*J^(k-1)/x1)*|xi|
        b_tail1 = (2 * jp_cur) * K_tail_52
        b_tail2 = ((2 * (k * k) * jp_prev) / x1) * K_tail_32
        b_seg3 = iv.mpf(min(b_tail1.b, b_tail2.b))
        mk = b_seg12 + b_seg3
        tilde_mode_sqx[k] = mk
        du_sqx_bar += abs(a0[k]) * mk
        jp_prev = jp_cur

    # Panels m = 1, 2, 3: |D(xc/xi)| <= (5/8) * |xc/xi|^2 / (1 - (|xc|/am)^2)
    wm_sqx_list = []
    for m in range(1, 4):
        am, bm = edges[m], edges[m + 1]
        rm_max = abs_xc / am
        wm_sqx = C_hp * (iv.mpf(5) / (12 * (iv.mpf(1) - rm_max ** 2))) * (abs_xc ** iv.mpf("1.5")) * (am ** iv.mpf("-1.5") - bm ** iv.mpf("-1.5"))
        wm_sqx_list.append(wm_sqx)
        am_l1 = sum((abs(ck) for ck in a_panels[m]), iv.mpf(0))
        du_sqx_bar += am_l1 * wm_sqx

    # Far panel m = 4: |r(eta)| <= |xc| / 4, |1 - eta^(1/beta)/17| >= 16/17
    beta = (p_bar - iv.mpf("0.5")) * iv.mpf("0.5")
    r4_max = abs_xc / 4
    w4_sqx = (C_hp * (iv.mpf(17) ** (-beta)) / (2 * beta)) * ((iv.mpf(16) / 17) ** iv.mpf("-0.75")) * (iv.mpf(5) / (128 * (iv.mpf(1) - r4_max ** 2))) * (abs_xc ** iv.mpf("1.5"))
    a4_l1 = sum((abs(ck) for ck in a_panels[4]), iv.mpf(0))
    du_sqx_bar += a4_l1 * w4_sqx

    if not need_cols:
        return iv.mpf(du_sqx_bar.b), None

    n_coeff = sum(N + 1 for N in N_list)
    cols_sqx = [iv.mpf(0)] * (n_coeff + 1)  # 0..n_coeff-1 plus p at n_coeff
    for k in range(N0 + 1):
        cols_sqx[k] = iv.mpf((K_const0_sqx + tilde_mode_sqx[k]).b)
    off = N0 + 1
    for idx_m, m in enumerate(range(1, 4)):
        Nm = N_list[m]
        val_m = iv.mpf(wm_sqx_list[idx_m].b)
        for k in range(Nm + 1):
            cols_sqx[off + k] = val_m
        off += Nm + 1
    val_4 = iv.mpf(w4_sqx.b)
    for k in range(N_list[4] + 1):
        cols_sqx[off + k] = val_4

    # Cauchy disk |p_tilde - p_bar| <= dp_rad = 1e-2 directly on u_4(xc; a_4, p) - u_4(0; a_4, p):
    dp_rad = iv.mpf("1e-2")
    p_disk = iv.mpc(p_bar + iv.mpf([-dp_rad.b, dp_rad.b]), iv.mpf([-dp_rad.b, dp_rad.b]))
    beta_d = (p_disk - iv.mpf("0.5")) * iv.mpf("0.5")
    om_disk_box = iv.mpc(iv.mpf([16, 18]) / 17, iv.mpf([-1, 1]) / 17)
    pref_d = abs((-C_hp * c_pow(iv.mpc(17), -beta_d)) / (2 * beta_d)) * abs(c_pow(om_disk_box, iv.mpf("-0.75")))
    wp_sqx = (pref_d * (iv.mpf(5) / (128 * (iv.mpf(1) - r4_max ** 2))) * (abs_xc ** iv.mpf("1.5")) * a4_l1) / dp_rad
    cols_sqx[n_coeff] = iv.mpf(wp_sqx.b)
    return iv.mpf(du_sqx_bar.b), cols_sqx


def _bound_far_panel_complex_pieces(
    yc: iv.mpc, p_c: iv.mpc, a_panels: list[list[iv.mpf]], edges: list[iv.mpf],
    C_hp: iv.mpf, need_modes: bool = False,
) -> tuple[iv.mpc, iv.mpf, list[iv.mpf] | None]:
    """
    Cancellation-free, yc^(-ib)-factored signed complex enclosure u_signed_c of u(x(yc); a, p_c),
    together with u_rad = |u_signed_c|.b (and basis mode upper bounds if need_modes=True) for
    complex yc strictly inside open Panel 4 (Re(yc) > 0, Re(1 - yc) > 0, |arg(yc)| < 25 deg).
    Scales as O(|yc|) as yc -> 0 and avoids 1/sqrt(xc - 4) as yc -> 1.
    """
    beta_c = (p_c - iv.mpf("0.5")) * iv.mpf("0.5")
    ib_c = 1 / beta_c
    yib_c = c_pow(yc, ib_c)
    wy_c = yib_c / 17
    om_yc = 1 - wy_c
    if not (om_yc.real.a > 0):
        raise AssertionError(f"Complex far-panel 1 - yc^ib/17 fails Re > 0: {om_yc}")
    sq_om_yc = c_sqrt(om_yc)
    xc = c_pow(yc, -iv.mpf("0.5") * ib_c) * c_sqrt(17 - yib_c)
    if not (xc.real.a > 0 and (xc - 4).real.a > 0):
        raise AssertionError(f"Complex far-panel xc fails Re(xc - 4) > 0: xc - 4 = {xc - 4}")

    n_b = 12
    pref_x = iv.mpc(-C_hp) / xc
    N_list = [len(pan) - 1 for pan in a_panels]
    n_coeff = sum(N + 1 for N in N_list)
    du_modes = [iv.mpf(0)] * n_coeff if need_modes else None
    u_signed = iv.mpc(0)

    # 1. Finite panels m = 0..3: exact closed-form O(|xc|^(-5/2)) bound when |xc| >= 100, else s = c_sqrt(xc - xi):
    pref_x_abs = C_hp / abs(xc)
    off = 0
    xc_abs_lo = abs(xc).a
    if xc_abs_lo >= mp.mpf(100):
        # For |xc| >= 100 and xi in [am, bm] subset [0, 4]: |xc +- xi| >= |xc| - bm and
        # Re(xc +- xi) > 0 => |sqrt(xc - xi) + sqrt(xc + xi)| >= sqrt(|xc| - bm), so
        # |2*xi^2 / (sd * ss * (sd + ss))| <= 2*xi^2 / (|xc| - bm)^(3/2)!
        xc_lo_iv = iv.mpf(xc_abs_lo)
        for m in range(4):
            am, bm = edges[m], edges[m + 1]
            Nm = N_list[m]
            a_vec = a_panels[m]
            um_b = pref_x_abs * ((2 * (bm ** 3 - am ** 3) / 3) / ((xc_lo_iv - bm) ** iv.mpf("1.5")))
            rad_m = (um_b * sum((abs(ck) for ck in a_vec), iv.mpf(0))).b
            u_signed += iv.mpc(iv.mpf([-rad_m, rad_m]), iv.mpf([-rad_m, rad_m]))
            if need_modes:
                val_m = iv.mpf(um_b.b)
                for k in range(Nm + 1):
                    du_modes[off + k] = val_m
            off += Nm + 1
    else:
        for m in range(4):
            am, bm = edges[m], edges[m + 1]
            hm = bm - am
            Nm = N_list[m]
            a_vec = a_panels[m]
            diff_c = xc - bm
            d_R = iv.mpf(diff_c.real.a)
            if not (d_R.a > 0):
                raise AssertionError(f"Far panel off-panel m={m} fails Re(xc - bm) > 0: {diff_c}")
            delta_c = iv.mpc(iv.mpf([0, max(mp.mpf(0), diff_c.real.b - d_R.a)]), diff_c.imag)
            w0 = iv.sqrt(d_R)
            dw = hm / (iv.sqrt(d_R + hm) + w0)
            um_b = iv.mpf(0)
            for jb in range(n_b):
                tau = iv.mpf([jb, jb + 1]) / n_b
                w_tau = w0 + dw * tau
                dxi_from_b = dw * tau * (2 * w0 + dw * tau)
                xi_r = bm - dxi_from_b
                inv_w2 = iv.mpf(1) / (w_tau ** 2)
                q_root = c_sqrt(iv.mpc(iv.mpf(1) + delta_c.real * inv_w2, delta_c.imag * inv_w2))
                sdc = w_tau * q_root
                ssc = c_sqrt(xc + xi_r)
                kc = ((((pref_x * (4 * dw * (xi_r ** 2))) / q_root) / ssc) / (sdc + ssc)) / n_b
                gv = eval_cheb_clenshaw_iv(a_vec, iv.mpf(1) - 2 * dxi_from_b / hm)
                u_signed += kc * iv.mpc(gv)
                if need_modes:
                    um_b += abs(kc)
            if need_modes:
                val_m = iv.mpf(um_b.b)
                for k in range(Nm + 1):
                    du_modes[off + k] = val_m
            off += Nm + 1

    # 2. Far panel m = 4: Piece A on tau in [0, 1/2]
    Nf = N_list[4]
    a4_vec = a_panels[4]
    acc4 = [iv.mpf(0)] * (Nf + 1) if need_modes else None
    prefA_c = (-C_hp * c_pow(iv.mpc(17), -beta_c)) / (2 * beta_c)
    pref_bc_c = prefA_c / sq_om_yc
    n_b_ab = 64 if abs(yc).b > mp.mpf("0.35") else n_b

    tau_subs = [(iv.mpf(0), iv.mpf(1) / 64)] + [
        (iv.mpf(1) / 64 + (iv.mpf("0.5") - iv.mpf(1) / 64) * jb / n_b_ab,
         iv.mpf(1) / 64 + (iv.mpf("0.5") - iv.mpf(1) / 64) * (jb + 1) / n_b_ab)
        for jb in range(n_b_ab)
    ]
    J_yc = joukowski_param(2 * yc - 1) if need_modes else None
    for ta, tb in tau_subs:
        t_iv = iv.mpf([ta.a, tb.b])
        if ta.a == 0:
            tib = _real_zero_collar_cpow_vel(tb, ib_c)
            tib_h = _real_zero_collar_cpow_vel(tb, ib_c * iv.mpf("0.5"))
        else:
            tib = c_pow(iv.mpc(t_iv), ib_c)
            tib_h = c_pow(iv.mpc(t_iv), ib_c * iv.mpf("0.5"))
        omc = 1 - wy_c * tib
        rc = tib_h * (sq_om_yc / c_sqrt(omc))
        s1, s2 = c_sqrt(1 - rc), c_sqrt(1 + rc)
        kc = (((prefA_c * yc * c_pow(omc, iv.mpf("-0.75")) * 2) / s1) / s2) / (s1 + s2) * (tb - ta)
        u_arg = 2 * yc * t_iv - 1
        u_signed += kc * _eval_cheb_mpc_box(a4_vec, u_arg)
        if need_modes:
            wt = abs(kc)
            jp = iv.mpf(1)
            for k in range(Nf + 1):
                acc4[k] += wt * jp
                jp = jp * J_yc

    # 3. Piece B on [yc/2, yc] via etac = yc * (1 - 0.5 * s^2), s in [0, 1] (yc^(-ib)-factored):
    for jb in range(n_b_ab):
        sa, sb = iv.mpf(jb) / n_b_ab, iv.mpf(jb + 1) / n_b_ab
        s_iv = iv.mpf([sa.a, sb.b])
        s2_iv = s_iv ** 2
        u_h = iv.mpf("0.5") * s2_iv
        tau_iv = iv.mpf(1) - u_h
        tibc = c_pow(iv.mpc(tau_iv), ib_c)
        xi_sc = c_pow(iv.mpc(tau_iv), -iv.mpf("0.5") * ib_c) * c_sqrt(1 - wy_c * tibc)
        w_l = -iv.log(tau_iv)
        if jb == 0:
            u_hi = iv.mpf("0.5") * (sb ** 2)
            wl_u = iv.mpf([1, (-iv.log(1 - u_hi) / u_hi).b])
        else:
            wl_u = w_l / u_h
        acc_e = iv.mpc(0)
        for jt in range(4):
            t_b = iv.mpf([jt / 4, (jt + 1) / 4])
            acc_e += ib_c * iv.exp(ib_c * w_l * t_b) * iv.mpf("0.25")
        den_pos = iv.mpf("0.5") * wl_u * acc_e
        sing_c = c_sqrt(xi_sc + sq_om_yc) / c_sqrt(den_pos)
        img_c = s_iv / c_sqrt(xi_sc + sq_om_yc)
        kc = (pref_bc_c * yc) * c_pow(iv.mpc(tau_iv), -iv.mpf("0.75") * ib_c) * (sing_c - img_c) * (sb - sa)
        u_arg = 2 * yc * tau_iv - 1
        u_signed += kc * _eval_cheb_mpc_box(a4_vec, u_arg)
        if need_modes:
            wt = abs(kc)
            jp = iv.mpf(1)
            for k in range(Nf + 1):
                acc4[k] += wt * jp
                jp = jp * J_yc

    # 4. Piece C on [yc, 1] (yc^(-ib)-factored):
    if abs(yc).b <= mp.mpf("0.35"):
        J_2yc = joukowski_param(4 * yc - 1) if need_modes else None
        # C1a: [yc, 2*yc] via etac = yc * (1 + s^2), s in [0, 1] (eoy = 1 + s^2 is purely real!)
        for jb in range(n_b):
            sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
            s_iv = iv.mpf([sa.a, sb.b])
            u_q = s_iv ** 2
            eoy = iv.mpf(1) + u_q
            om_ec = 1 - wy_c * c_pow(iv.mpc(eoy), ib_c)
            xi_sc = c_pow(iv.mpc(eoy), -iv.mpf("0.5") * ib_c) * c_sqrt(om_ec)
            w_l = iv.log(eoy)
            if jb == 0:
                u_hi = sb ** 2
                wl_u = iv.mpf([(iv.log(1 + u_hi) / u_hi).a, 1])
            else:
                wl_u = w_l / u_q
            acc_e = iv.mpc(0)
            for jt in range(4):
                t_b = iv.mpf([jt / 4, (jt + 1) / 4])
                acc_e += ib_c * iv.exp(-ib_c * w_l * t_b) * iv.mpf("0.25")
            den_q = wl_u * acc_e
            sing_c = 2 * (c_sqrt(sq_om_yc + xi_sc) / c_sqrt(den_q))
            img_c = (2 * s_iv) / c_sqrt(sq_om_yc + xi_sc)
            kc = (pref_bc_c * yc) * c_pow(iv.mpc(eoy), -iv.mpf("0.75") * ib_c) * (sing_c - img_c) * (sb - sa)
            u_arg = 2 * yc * eoy - 1
            u_signed += kc * _eval_cheb_mpc_box(a4_vec, u_arg)
            if need_modes:
                wt = abs(kc)
                jp = iv.mpf(1)
                for k in range(Nf + 1):
                    acc4[k] += wt * jp
                    jp = jp * J_2yc

        # C1b: straight segment [2*yc, y_r] where y_r = min(1.0, 4.0 * |yc|.b) is positive real
        y_r_f = min(1.0, 4.0 * float(abs(yc).b))
        y_r = iv.mpf(y_r_f)
        if y_r.a < 2 * abs(yc).b:
            raise ValueError("complex far split too small")
        d_seg = y_r - 2 * yc
        yr_over_yc_m2 = (y_r / yc) - 2
        for jb in range(8):
            t_iv = iv.mpf([jb / 8, (jb + 1) / 8])
            om_t = iv.mpf(1) - t_iv
            ec = om_t * (2 * yc) + t_iv * y_r
            eoy_b = 2 + t_iv * yr_over_yc_m2
            sig_c = 1 / eoy_b
            om_ec = 1 - c_pow(ec, ib_c) / 17
            xi_sc = c_pow(sig_c, iv.mpf("0.5") * ib_c) * c_sqrt(om_ec)
            sdc, ssc = c_sqrt(sq_om_yc - xi_sc), c_sqrt(sq_om_yc + xi_sc)
            kc = ((((pref_bc_c * c_pow(sig_c, iv.mpf("0.75") * ib_c) * (2 * xi_sc)) / sdc) / ssc) / (sdc + ssc) * d_seg) / 8
            u_arg = 2 * ec - 1
            u_signed += kc * _eval_cheb_mpc_box(a4_vec, u_arg)
            if need_modes:
                wt = abs(kc)
                jp = iv.mpf(1)
                for k in range(Nf + 1):
                    acc4[k] += wt * jp
                    jp = jp * J_2yc

        # C2: real dyadic boxes on [y_r, 1] (real eta in [0, 1] => |T_k(2*eta - 1)| <= 1!)
        if y_r_f < 1.0:
            pts = [y_r]
            cur = y_r_f * 2.0
            while cur < 0.98:
                pts.append(iv.mpf(cur))
                cur *= 2.0
            pts.append(iv.mpf(1))
            c2_mode_b = iv.mpf(0)
            for ea, eb in zip(pts[:-1], pts[1:]):
                emid = (ea + eb) * iv.mpf("0.5")
                for e_lo, e_hi in [(ea, emid), (emid, eb)]:
                    e_iv = iv.mpf([e_lo.a, e_hi.b])
                    ec = iv.mpc(e_iv)
                    sig_c = yc / ec
                    om_ec = 1 - c_pow(ec, ib_c) / 17
                    xi_sc = c_pow(sig_c, iv.mpf("0.5") * ib_c) * c_sqrt(om_ec)
                    sdc, ssc = c_sqrt(sq_om_yc - xi_sc), c_sqrt(sq_om_yc + xi_sc)
                    kc = (((pref_bc_c * c_pow(sig_c, iv.mpf("0.75") * ib_c) * (2 * xi_sc)) / sdc) / ssc) / (sdc + ssc) * (e_hi - e_lo)
                    gv = eval_cheb_clenshaw_iv(a4_vec, 2 * e_iv - iv.mpf(1))
                    u_signed += kc * iv.mpc(gv)
                    if need_modes:
                        c2_mode_b += abs(kc)
            if need_modes:
                for k in range(Nf + 1):
                    acc4[k] += c2_mode_b
    else:
        # |yc| > 0.35: single Piece C along [yc, 1] via etac = yc + (1 - yc) * s^2
        # By convexity of E_{J_yc}, 2*etac - 1 = (1 - s^2)*(2*yc - 1) + s^2*(+1) lies in E_{J_yc}!
        h_cy = 1 - yc
        q_rat_c = h_cy / yc
        sq_q_c = c_sqrt(h_cy) / c_sqrt(yc)
        for jb in range(n_b):
            sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
            s_iv = iv.mpf([sa.a, sb.b])
            s2_iv = s_iv ** 2
            u_q = q_rat_c * s2_iv
            eoy = 1 + u_q
            etac = yc + s2_iv * h_cy
            om_ec = 1 - c_pow(etac, ib_c) / 17
            xi_sc = c_pow(eoy, -iv.mpf("0.5") * ib_c) * c_sqrt(om_ec)
            if abs(u_q).b < mp.mpf("0.35"):
                den_q = iv.mpc(0)
                for jt in range(4):
                    t_b = iv.mpf([jt / 4, (jt + 1) / 4])
                    den_q += ib_c * c_pow(1 + t_b * u_q, -ib_c - 1) * iv.mpf("0.25")
            else:
                den_q = (1 - c_pow(eoy, -ib_c)) / u_q
            sing_c = (2 * sq_q_c * c_sqrt(sq_om_yc + xi_sc)) / c_sqrt(den_q)
            img_c = (2 * q_rat_c * s_iv) / c_sqrt(sq_om_yc + xi_sc)
            kc = (pref_bc_c * yc) * c_pow(eoy, -iv.mpf("0.75") * ib_c) * (sing_c - img_c) * (sb - sa)
            u_arg = 2 * etac - 1
            u_signed += kc * _eval_cheb_mpc_box(a4_vec, u_arg)
            if need_modes:
                wt = abs(kc)
                jp = iv.mpf(1)
                for k in range(Nf + 1):
                    acc4[k] += wt * jp
                    jp = jp * J_yc

    if need_modes:
        for k in range(Nf + 1):
            du_modes[off + k] = iv.mpf(acc4[k].b)
    return u_signed, iv.mpf(abs(u_signed).b), du_modes


# ---------------------------------------------------------------------------
# 7. Step 0: Deterministic 1-Step 60-Digit Newton Centre Refinement
# ---------------------------------------------------------------------------

def refine_center_dyadic(seed: dict, edges: list[iv.mpf], N_list: list[int],
                         pin_panel: int, c_pin: iv.mpf, J_f64_inv: np.ndarray,
                         n_passes: int = 2) -> tuple[list[iv.mpf], float]:
    """
    Starting from step1_multipanel_newton50.json, perform n_passes (default 2) fast 35-digit
    Lobatto-oversampled Newton corrections (resolving the Far-Panel node-1 quadrature error down
    to ~1e-15) and snap each coordinate to a zero-width exact dyadic iv.mpf.
    """
    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = 42
    iv.dps = 34

    n_far_ref = max(28, 40 if N_list[4] > 32 else 28)
    n_mc_ref = max(18, (N_list[4] // 2) + 2)
    gl68 = {Nm: iv_gl_certified(Nm + 2, dps=34) for Nm in set(N_list[:4])}
    gl28 = iv_gl_certified(n_far_ref, dps=34)
    gl18 = iv_gl_certified(n_mc_ref, dps=34)
    c0_mp = mp.power(2, mp.mpf("-0.5")) * mp.gamma(mp.mpf("1.25")) / (mp.pi * mp.gamma(mp.mpf("0.75")))
    C_hp = 4 * iv.mpf([c0_mp - mp.mpf("1e-38"), c0_mp + mp.mpf("1e-38")])
    edges_loc = [iv.mpf([e.a, e.b]) for e in edges]

    z0 = [iv.mpf(s) for s in seed["a_str"]] + [iv.mpf(seed["p_str"]), iv.mpf(seed["lam0_str"])]
    offsets = []
    off = 0
    for Nm in N_list:
        offsets.append((off, off + Nm + 1))
        off += Nm + 1
    R = iv.mpf(17)
    xg16, wg16 = iv_gl_certified(16, dps=34)

    def _dct_lobatto(vals: list[iv.mpf]) -> list[iv.mpf]:
        N = len(vals) - 1
        out = []
        for k in range(N + 1):
            sgn = iv.mpf(1) if k % 2 == 0 else iv.mpf(-1)
            ck_f = iv.mpf(1) / N if (k == 0 or k == N) else iv.mpf(2) / N
            s = iv.mpf(0)
            for i, vi in enumerate(vals):
                wi = iv.mpf("0.5") if (i == 0 or i == N) else iv.mpf(1)
                s += wi * vi * iv.cos(iv.pi * k * i / N)
            out.append(sgn * ck_f * s)
        return out

    dz_last = 0.0
    for _pass in range(max(1, int(n_passes))):
        a_panels = [z0[r0:r1] for r0, r1 in offsets]
        p0, lam0 = z0[off], z0[off + 1]

        Up0 = eval_u_total_iv(None, iv.mpf(0), a_panels, p0, edges_loc, gl68, gl28, gl18, C_hp, certify_rem=False)
        cl_hat = iv.mpf(1) - lam0 * Up0
        p_hat = (-lam0 * Up0) / cl_hat
        beta = (p0 - iv.mpf("0.5")) * iv.mpf("0.5")
        ib = iv.mpf(1) / beta

        a_fp_mid = []
        log_cur = iv.mpf(0)
        for pm in range(4):
            Nov = N_list[pm] + 14
            aq, bq = edges_loc[pm], edges_loc[pm + 1]
            hq = bq - aq
            th_ov = [iv.pi * i / Nov for i in range(Nov + 1)]
            u_nod = []
            for i, th in enumerate(th_ov):
                if pm == 0 and i == 0:
                    u_nod.append(Up0)
                elif i == 0:
                    u_nod.append(eval_u_total_iv(None, aq, a_panels, p0, edges_loc, gl68, gl28, gl18, C_hp, certify_rem=False))
                elif i == Nov:
                    u_nod.append(eval_u_total_iv(None, bq, a_panels, p0, edges_loc, gl68, gl28, gl18, C_hp, certify_rem=False))
                else:
                    xs = aq + hq * (iv.sin(th * iv.mpf("0.5")) ** 2)
                    u_nod.append(eval_u_total_iv(None, xs, a_panels, p0, edges_loc, gl68, gl28, gl18, C_hp, certify_rem=False))
            u_c = _dct_lobatto(u_nod)
            lv = [iv.mpf(0)] * (Nov + 1)
            lv[0] = log_cur
            for i in range(Nov):
                ta, tb = th_ov[i], th_ov[i + 1]
                mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
                s_int = iv.mpf(0)
                for xq, wq in zip(xg16, wg16):
                    th = mid + half * xq
                    ts = iv.sin(th * iv.mpf("0.5")) ** 2
                    xs = aq + hq * ts
                    us = eval_cheb_clenshaw_iv(u_c, 2 * ts - iv.mpf(1))
                    vs = iv.mpf(1) + lam0 * (us - Up0)
                    s_int += half * wq * (lam0 * (us - Up0) / (xs * vs)) * (hq * iv.sin(th) * iv.mpf("0.5"))
                lv[i + 1] = lv[i] - s_int
            log_cur = lv[-1]
            fv = [iv.exp(v) for v in lv]
            c_full = _dct_lobatto(fv)
            a_fp_mid.extend(c_full[:N_list[pm] + 1])

        Nov4 = N_list[4] + 14
        th_ov4 = [iv.pi * i / Nov4 for i in range(Nov4 + 1)]
        u_nod4 = [iv.mpf(0)]
        for i in range(1, Nov4 + 1):
            if i == Nov4:
                u_nod4.append(eval_u_total_iv(None, iv.mpf(4), a_panels, p0, edges_loc, gl68, gl28, gl18, C_hp, certify_rem=False))
            else:
                ys = iv.sin(th_ov4[i] * iv.mpf("0.5")) ** 2
                u_nod4.append(eval_u_total_iv(ys, None, a_panels, p0, edges_loc, gl68, gl28, gl18, C_hp, certify_rem=False))
        u_c4 = _dct_lobatto(u_nod4)
        lv4 = [iv.mpf(0)] * (Nov4 + 1)
        lv4[Nov4] = log_cur + (p0 * iv.mpf("0.5")) * iv.log(R)
        for i in range(Nov4 - 1, -1, -1):
            ta, tb = th_ov4[i], th_ov4[i + 1]
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            s_int = iv.mpf(0)
            for xq, wq in zip(xg16, wg16):
                th = mid + half * xq
                ys = iv.sin(th * iv.mpf("0.5")) ** 2
                us = eval_cheb_clenshaw_iv(u_c4, 2 * ys - iv.mpf(1))
                vs = cl_hat + lam0 * us
                ysb_R = (ys ** ib) / R
                ws_y = us / ys
                num = lam0 * ws_y / (cl_hat * vs) + p_hat * ((ys ** (ib - iv.mpf(1))) / R)
                den = 2 * beta * (iv.mpf(1) - ysb_R)
                s_int += half * wq * (num / den) * (iv.sin(th) * iv.mpf("0.5"))
            lv4[i] = lv4[i + 1] - s_int
        c_full4 = _dct_lobatto([iv.exp(v) for v in lv4])
        a_fp_mid.extend(c_full4[:N_list[4] + 1])

        pin_idx = offsets[pin_panel][0]
        F_f64 = np.zeros(len(z0), dtype=np.float64)
        for i in range(off):
            F_f64[i] = float((z0[i] - a_fp_mid[i]).mid)
        F_f64[off] = float((p0 - p_hat).mid)
        F_f64[off + 1] = float((z0[pin_idx] - c_pin).mid)

        dz_f64 = -(J_f64_inv @ F_f64)
        dz_last = float(np.max(np.abs(dz_f64)))
        z1_mp = [mp.mpf(z0[i].mid) + mp.mpf(float(dz_f64[i])) for i in range(len(z0))]
        z0 = [iv.mpf([v, v]) for v in z1_mp]

    mp.dps, iv.dps = old_mp, old_iv
    return [iv.mpf([mp.mpf(v.mid), mp.mpf(v.mid)]) for v in z0], dz_last


# ---------------------------------------------------------------------------
# 8. Step 1: Certified Continuum F(z_bar)|_S (E1), Y_tail (E2) & Global Enclosures
# ---------------------------------------------------------------------------

def _open_panel_dyadic_theta_grid(panel_q: int, d_pow: int = 50, n_mid: int = 16) -> list[tuple[iv.mpf, iv.mpf]]:
    """
    Partition (delta_th, pi - delta_th) with delta_th = 2^-d_pow into open subintervals whose
    closed Bernstein ellipses E_{2.0} stay strictly inside (0, pi).
    """
    pi_iv = iv.pi
    subs = []
    # Left dyadic ladder [2^-j, 2^-(j-1)] for j = d_pow .. 4 (up to 1/8)
    for j in range(d_pow, 3, -1):
        subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1))))
    # Interior [1/8, pi - 1/8] split into n_mid uniform subintervals
    a_in = iv.mpf("0.125")
    b_in = pi_iv - iv.mpf("0.125")
    for k in range(n_mid):
        ta = a_in + (b_in - a_in) * k / n_mid
        tb = a_in + (b_in - a_in) * (k + 1) / n_mid
        subs.append((ta, tb))
    # Right dyadic ladder [pi - 2^-(j-1), pi - 2^-j] for j = 4 .. d_pow
    for j in range(4, d_pow + 1):
        subs.append((pi_iv - iv.mpf(2) ** (-(j - 1)), pi_iv - iv.mpf(2) ** (-j)))
    return subs


def compute_rigorous_F_and_Ytail_iv(z_bar: list[iv.mpf], edges: list[iv.mpf], N_list: list[int],
                                    pin_panel: int, c_pin: iv.mpf, C_hp: iv.mpf, dps_main: int = 60):
    """
    Rigorously enclose:
      1. True continuum residual F(z_bar)|_S in f_mid +/- f_rad (discharging E1),
      2. True continuum tail sum_{q=0}^4 sum_{k > N_q} |Phi_hat_{q,k}(z_bar)| <= Y_tail (discharging E2)
         via auxiliary concrete polynomial P_q(theta) of degree N_{ov,q} = N_q + 20 and ChebTail.fourier_tail_le,
      3. Certified panel-wide real interval enclosures of V_min, u_range, W4_range, ||Phi_q||_inf,
         ||Phi'_q||_inf, ||Phi''_q||_inf, and ||Phi_hat_q||_1 for Steps 2-4.
    """
    t0 = time.time()
    old_mp, old_iv = mp.dps, iv.dps
    iv.dps = dps_main
    mp.dps = dps_main + 15

    offsets = []
    off = 0
    for Nm in N_list:
        offsets.append((off, off + Nm + 1))
        off += Nm + 1
    a_panels = [z_bar[r0:r1] for r0, r1 in offsets]
    p_bar = z_bar[off]
    lam0_bar = z_bar[off + 1]
    beta = (p_bar - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    R = iv.mpf(17)

    n_mc_step1 = max(18, (N_list[4] // 2) + 2)
    gl68_60 = {Nm: iv_gl_certified(Nm + 2, dps=dps_main) for Nm in set(N_list[:4])}
    gl32_60 = iv_gl_certified(42, dps=dps_main)
    gl18_60 = iv_gl_certified(n_mc_step1, dps=dps_main)

    # Certified Up0, u_fin(0), c_l_hat, p_hat in 60-digit iv
    Up0 = eval_u_total_iv(None, iv.mpf(0), a_panels, p_bar, edges, gl68_60, gl32_60, gl18_60, C_hp, certify_rem=True)
    u_fin0_60 = iv.mpf(0)
    for m_s in range(4):
        rm0_60 = fin_panel_basis_row_iv(m_s, iv.mpf(0), N_list[m_s], edges, gl68_60, C_hp)
        for k_s, val_s in enumerate(rm0_60):
            u_fin0_60 += val_s * a_panels[m_s][k_s]
    cl_hat = iv.mpf(1) - lam0_bar * Up0
    if not (cl_hat.a > 0):
        raise AssertionError("c_l_hat fails positivity at z_bar")
    p_hat = (-lam0_bar * Up0) / cl_hat

    # Panel-wide real interval enclosures (covering [0, pi] by contiguous real boxes)
    iv.dps = 38
    mp.dps = 50
    gl68_38 = {Nm: iv_gl_certified(Nm + 2, dps=38) for Nm in set(N_list[:4])}
    gl32_38 = iv_gl_certified(42, dps=38)
    gl18_38 = iv_gl_certified(n_mc_step1, dps=38)
    C_hp_38 = iv.mpf([C_hp.a, C_hp.b])
    edges_38 = [iv.mpf([e.a, e.b]) for e in edges]
    a_panels_38 = [[iv.mpf([v.a, v.b]) for v in pan] for pan in a_panels]
    p_38 = iv.mpf([p_bar.a, p_bar.b])
    lam0_38 = iv.mpf([lam0_bar.a, lam0_bar.b])
    Up0_38 = iv.mpf([Up0.a, Up0.b])
    cl_38 = iv.mpf([cl_hat.a, cl_hat.b])
    phat_38 = iv.mpf([p_hat.a, p_hat.b])
    beta_38 = (p_38 - iv.mpf("0.5")) * iv.mpf("0.5")
    ib_38 = iv.mpf(1) / beta_38
    R_38 = iv.mpf(17)
    a4_l1_38 = sum((abs(c) for c in a_panels_38[4]), iv.mpf(0))
    a_fin_max_38 = max(sum((abs(c) for c in a_panels_38[m]), iv.mpf(0)) for m in range(4))

    V_min_by_panel = []
    u_ranges_zbar = []
    Lprime_inf_panel = []

    # 3A. Contiguous real-box enclosures on Panels 0..3 (for V_min, u_range, ||L'_q||_inf)
    for pm in range(4):
        aq, bq = edges_38[pm], edges_38[pm + 1]
        hq = bq - aq
        vmin_q = iv.mpf(1000)
        ulo_q, uhi_q = mp.mpf("1e30"), mp.mpf("-1e30")
        lp_max = iv.mpf(0)
        if pm == 0:
            # Exact O(x^(3/2)) operator scaling bound on theta in [0, 0.125] (r_hi < 0.004 << 0.5):
            th_col_0 = iv.mpf("0.125")
            r_hi_c0 = iv.sin(th_col_0 * iv.mpf("0.5")) ** 2
            x_hi_c0 = hq * r_hi_c0
            sx_hi_c0 = iv.sqrt(x_hi_c0)
            K_half_c0 = 4 * (_diff_even_scalar_hi(iv.mpf("0.5")) - iv.mpf(1))
            a0_l1_c0 = sum((abs(c) for c in a_panels_38[0]), iv.mpf(0))
            L0_lip_c0 = (2 / hq) * sum(((k * k) * abs(c) for k, c in enumerate(a_panels_38[0]) if k >= 1), iv.mpf(0))
            c32_const_c0 = C_hp_38 * a0_l1_c0 * (hq ** iv.mpf("-1.5")) * (iv.mpf(2) / 3) * ((iv.mpf(1) - r_hi_c0) ** iv.mpf("-2.5")) * sx_hi_c0
            c32_lip_c0 = C_hp_38 * L0_lip_c0 * (4 * iv.sqrt(iv.mpf(2)) / 3 + iv.mpf(7) / 5 + iv.mpf(76) / 15 + iv.sqrt(iv.mpf(2)) * K_half_c0)
            c32_off_c0 = sum(
                ((iv.mpf(2) / 3) * K_half_c0 * C_hp_38 * sum((abs(c) for c in a_panels_38[m]), iv.mpf(0)) * (edges_38[m] ** iv.mpf("-1.5")) * sx_hi_c0 for m in range(1, 4)),
                iv.mpf(0),
            )
            om_m0_c0 = iv.mpf(1) - iv.mpf(1) / R_38
            s_m0_c0 = iv.sqrt(iv.mpf(1) - x_hi_c0 / iv.sqrt(R_38 * om_m0_c0))
            dd_m0_c0 = (iv.mpf(1) / (R_38 * om_m0_c0)) * (iv.sqrt(iv.mpf(2)) / 4) * (2 + 3 * s_m0_c0) / ((s_m0_c0 ** 3) * ((1 + s_m0_c0) ** iv.mpf("1.5")))
            c32_far_c0 = (C_hp_38 * (R_38 ** (-beta_38)) / (2 * beta_38)) * (om_m0_c0 ** iv.mpf("-0.75")) * dd_m0_c0 * a4_l1_38 * sx_hi_c0
            c32_tot_c0 = c32_const_c0 + c32_lip_c0 + c32_off_c0 + c32_far_c0
            w0_bound = c32_tot_c0 * x_hi_c0
            du_box = iv.mpf([-(w0_bound * sx_hi_c0).b, (w0_bound * sx_hi_c0).b])
            vbox = iv.mpf(1) + lam0_38 * du_box
            vmin_q = iv.mpf(min(vmin_q.a, vbox.a))
            ulo_q = min(ulo_q, -w0_bound.b)
            uhi_q = max(uhi_q, w0_bound.b)
            q_val = abs(lam0_38 * w0_bound * iv.sqrt(hq) / vbox)
            if q_val.b > lp_max.b:
                lp_max = iv.mpf(q_val.b)
            n_box = 256
            span_0 = iv.pi - th_col_0
            th_boxes_q = [(th_col_0 + span_0 * kb / n_box, th_col_0 + span_0 * (kb + 1) / n_box) for kb in range(n_box)]
        else:
            n_box = 256
            th_boxes_q = [(iv.pi * kb / n_box, iv.pi * (kb + 1) / n_box) for kb in range(n_box)]

        for kb, (ta, tb) in enumerate(th_boxes_q):
            th_box = iv.mpf([ta.a, tb.b])
            t_s = iv.sin(th_box * iv.mpf("0.5")) ** 2
            x_box = aq + hq * t_s
            u_box = bound_u_total_real_box_iv(pm, x_box, a_panels_38, p_38, edges_38, C_hp_38)
            v_box = iv.mpf(1) + lam0_38 * (u_box - Up0_38)
            if v_box.a <= 0:
                raise AssertionError(f"V_box hits zero on panel {pm} box {kb}: {v_box}")
            vmin_q = iv.mpf(min(vmin_q.a, v_box.a))
            if pm == 0:
                w0_b = (u_box - Up0_38) / iv.sqrt(x_box)
                ulo_q, uhi_q = min(ulo_q, w0_b.a), max(uhi_q, w0_b.b)
            else:
                ulo_q, uhi_q = min(ulo_q, u_box.a), max(uhi_q, u_box.b)
            lp_v = abs(lam0_38 * (u_box - Up0_38) / (x_box * v_box) * (hq * iv.sin(th_box) * iv.mpf("0.5")))
            if lp_v.b > lp_max.b:
                lp_max = iv.mpf(lp_v.b)

        V_min_by_panel.append(vmin_q)
        u_ranges_zbar.append(iv.mpf([ulo_q, uhi_q]))
        Lprime_inf_panel.append(lp_max)

    # 3B. Far Panel 4 real-box enclosures for V_min[4], W4_range, Lprime_inf_panel[4]
    vmin_4 = cl_38
    w4_lo, w4_hi = mp.mpf("1e30"), mp.mpf("-1e30")
    lp4_max = iv.mpf(0)
    # Exact operator bound on y in (0, 2^-25] via scaled Pieces A + B + C1 + C2 + finite:
    y_tiny_hi = iv.mpf(2) ** (-25)
    wy_tiny = iv.mpf([0, ((y_tiny_hi ** ib_38) / R_38).b])
    w4_tiny = _bound_W4_tiny_collar_iv(y_tiny_hi, wy_tiny, ib_38, beta_38, C_hp_38, a_fin_max_38, a4_l1_38)
    v4_tiny = cl_38 + iv.mpf([-(lam0_38 * y_tiny_hi * w4_tiny).b, (lam0_38 * y_tiny_hi * w4_tiny).b])
    vmin_4 = iv.mpf(min(vmin_4.a, v4_tiny.a))
    w4_lo, w4_hi = min(w4_lo, -w4_tiny.b), max(w4_hi, w4_tiny.b)
    num_t = abs(lam0_38 * w4_tiny / (cl_38 * v4_tiny)) + abs(phat_38) * ((y_tiny_hi ** (ib_38 - iv.mpf(1))) / R_38)
    den_t = 2 * beta_38 * (iv.mpf(1) - wy_tiny)
    lp4_max = max(lp4_max, iv.mpf(((num_t / den_t) * iv.sqrt(y_tiny_hi)).b))

    y_boxes_4 = []
    for jd in range(25, 4, -1):
        ylo_d = iv.mpf(2) ** (-jd)
        for js in range(8):
            y_boxes_4.append((ylo_d * (iv.mpf(1) + iv.mpf(js) / 8), ylo_d * (iv.mpf(1) + iv.mpf(js + 1) / 8)))
    for k in range(192):
        y_boxes_4.append((iv.mpf("0.0625") + iv.mpf("0.9375") * k / 192, iv.mpf("0.0625") + iv.mpf("0.9375") * (k + 1) / 192))
    for ya, yb in y_boxes_4:
        y_iv = iv.mpf([ya.a, yb.b])
        u_iv = _bound_u_far_y_box(y_iv, a_panels_38, p_38, edges_38, gl68_38, C_hp_38)
        w_iv = u_iv / y_iv
        v_iv = cl_38 + lam0_38 * u_iv
        if v_iv.a <= 0:
            raise AssertionError(f"Far V hits zero on y={y_iv}: {v_iv}")
        vmin_4 = iv.mpf(min(vmin_4.a, v_iv.a))
        w4_lo, w4_hi = min(w4_lo, w_iv.a), max(w4_hi, w_iv.b)
        yib_r = (y_iv ** ib_38) / R_38
        num_iv = lam0_38 * w_iv / (cl_38 * v_iv) + phat_38 * ((y_iv ** (ib_38 - iv.mpf(1))) / R_38)
        den_iv = 2 * beta_38 * (iv.mpf(1) - yib_r)
        lp_v = abs((num_iv / den_iv) * iv.sqrt(y_iv * (iv.mpf(1) - y_iv)))
        if lp_v.b > lp4_max.b:
            lp4_max = iv.mpf(lp_v.b)

    V_min_by_panel.append(vmin_4)
    W4_range_zbar = iv.mpf([w4_lo, w4_hi])
    Lprime_inf_panel.append(lp4_max)

    # Run Step 1 subinterval GL + Bernstein-ellipse certification in 38-digit iv (~2e-23 precision,
    # 7 orders of magnitude tighter than Y_tail ~ 3e-16 and 10 orders tighter than 1.15e-13),
    # then convert all output bounds outward into dps_main.
    gl80_38 = iv_gl_certified(80, dps=38)
    gl48_38 = iv_gl_certified(48, dps=38)
    gl28_38 = iv_gl_certified(28, dps=38)
    gl12_38 = iv_gl_certified(12, dps=38)

    P_cos_panels = []
    invV2_cos_panels = []
    eps_invV2_panels = []
    V_boxes_64 = []
    u4_boxes_64 = []
    E_L2_panels = []
    Ep_L2_panels = []
    tau_panels = []
    Y_tail_by_panel = []
    Phi_inf_panels = []
    Phip_inf_panels = []
    Phi_l1_panels = []

    f_mid = [iv.mpf(0)] * len(z_bar)
    f_rad = [iv.mpf(0)] * len(z_bar)
    Nf_4 = len(a_panels_38[4]) - 1

    # Point evaluation with certify_rem=False + subinterval-level Bernstein remainder added once per subinterval.
    def eval_Lprime_real_fast(pm: int, th: iv.mpf, owner: iv.mpf, u4_rem_rad: iv.mpf, u4_diff0_rem_ox2: iv.mpf = iv.mpf(0)) -> tuple[iv.mpf, iv.mpf, iv.mpf]:
        u4_pad = iv.mpf([-u4_rem_rad.b, u4_rem_rad.b])
        if pm == 0 and th.b < mp.mpf("0.016"):
            # Evaluate tiny-theta Panel 0 at 60-digit precision using exact O(x^2) far-panel difference!
            iv.dps = dps_main
            mp.dps = dps_main + 15
            th_hi = iv.mpf([th.a, th.b])
            hq_hi = edges[1]
            xs_hi = hq_hi * (iv.sin(th_hi * iv.mpf("0.5")) ** 2)
            u_fin_hi = iv.mpf(0)
            for m_s in range(4):
                rm_hi = fin_panel_basis_row_iv(m_s, xs_hi, N_list[m_s], edges, gl68_60, C_hp)
                for k_s, val_s in enumerate(rm_hi):
                    u_fin_hi += val_s * a_panels[m_s][k_s]
            du_fin_hi = u_fin_hi - u_fin0_60
            r4_diff_hi = far_panel_basis_diff0_row_iv(
                xs_hi, p_bar, Nf_4, gl32_60, gl18_60, C_hp, certify_rem=False
            )
            du4_hi = sum((r4_diff_hi[k_s] * a_panels[4][k_s] for k_s in range(Nf_4 + 1)), iv.mpf(0))
            rem4_d_hi = ((xs_hi ** 2) * iv.mpf(u4_diff0_rem_ox2.b)).b
            du_hi = du_fin_hi + du4_hi + iv.mpf([-rem4_d_hi, rem4_d_hi])
            vs_hi = iv.mpf(1) + lam0_bar * du_hi
            us_hi = Up0 + du_hi
            res_hi = -(lam0_bar * du_hi / (xs_hi * vs_hi)) * (hq_hi * iv.sin(th_hi) * iv.mpf("0.5"))
            iv.dps = 38
            mp.dps = 50
            return iv.mpf([res_hi.a, res_hi.b]), iv.mpf([vs_hi.a, vs_hi.b]), iv.mpf([us_hi.a, us_hi.b])
        sh = iv.sin(th * iv.mpf("0.5"))
        ts = sh ** 2
        if pm < 4:
            aq, bq = edges_38[pm], edges_38[pm + 1]
            hq = bq - aq
            xs = aq + hq * ts
            us = eval_u_total_iv(None, xs, a_panels_38, p_38, edges_38, gl68_38, gl32_38, gl18_38, C_hp_38, certify_rem=False, owner=owner) + u4_pad
            vs = iv.mpf(1) + lam0_38 * (us - Up0_38)
            lp_v = -(lam0_38 * (us - Up0_38) / (xs * vs)) * (hq * iv.sin(th) * iv.mpf("0.5"))
            return lp_v, vs, us
        else:
            ys = ts
            us = eval_u_total_iv(ys, None, a_panels_38, p_38, edges_38, gl68_38, gl32_38, gl18_38, C_hp_38, certify_rem=False, owner=owner) + u4_pad
            vs = cl_38 + lam0_38 * us
            ysb_R = (ys ** ib_38) / R_38
            ws_y = us / ys
            num = lam0_38 * ws_y / (cl_38 * vs) + phat_38 * ((ys ** (ib_38 - iv.mpf(1))) / R_38)
            den = 2 * beta_38 * (iv.mpf(1) - ysb_R)
            lp_v = (num / den) * (iv.sin(th) * iv.mpf("0.5"))
            return lp_v, vs, us

    def bound_Lprime_complex(pm: int, th_c: iv.mpc) -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf]:
        if pm == 0 and abs(th_c).b <= mp.mpf("0.65"):
            du_sqx_bar, _ = _bound_panel0_small_theta_complex(
                th_c, a_panels_38, p_38, edges_38, C_hp_38, N_list, need_cols=False
            )
            sh = c_sin(th_c * iv.mpf("0.5"))
            ch = c_cos(th_c * iv.mpf("0.5"))
            sq_x1 = iv.sqrt(edges_38[1])
            du_rad = (du_sqx_bar * sq_x1 * iv.mpf(abs(sh).b)).b
            vc = 1 + lam0_38 * iv.mpc(iv.mpf([-du_rad, du_rad]), iv.mpf([-du_rad, du_rad]))
            if not (vc.real.a > 0):
                raise AssertionError(f"Complex V(theta_c) fails Re > 0 on small-theta panel 0: {vc}")
            avc = abs(vc)
            qc_abs = (lam0_38 * du_sqx_bar * sq_x1 * abs(ch)) / avc
            return iv.mpf(qc_abs.b), iv.mpf((iv.mpf(1) / (avc ** 2)).b), iv.mpf(avc.b), iv.mpf(du_sqx_bar.b)

        uc = bound_u_total_complex_open_panel(pm, th_c, a_panels_38, p_38, edges_38, C_hp_38, Up0_known=Up0_38)
        sh = c_sin(th_c * iv.mpf("0.5"))
        ts = sh * sh
        sin_th = c_sin(th_c)
        if pm < 4:
            aq, bq = edges_38[pm], edges_38[pm + 1]
            hq = bq - aq
            xc = aq + hq * ts
            vc = 1 + lam0_38 * (uc - Up0_38)
            if not (vc.real.a > 0):
                raise AssertionError(f"Complex V(theta_c) fails Re > 0 on panel {pm}: {vc}")
            avc = abs(vc)
            qc_abs = (lam0_38 * abs(uc - Up0_38) * hq * abs(sin_th) * iv.mpf("0.5")) / (abs(xc) * avc)
            aux_u = iv.mpf((abs(uc - Up0_38) / iv.sqrt(abs(xc))).b) if pm == 0 else iv.mpf(abs(uc).b)
            return iv.mpf(qc_abs.b), iv.mpf((iv.mpf(1) / (avc ** 2)).b), iv.mpf(avc.b), aux_u
        else:
            yc = ts
            vc = cl_38 + lam0_38 * uc
            if not (vc.real.a > 0):
                raise AssertionError(f"Complex far V(theta_c) fails Re > 0: {vc}")
            avc = abs(vc)
            ib_c = iv.mpc(ib_38)
            yib_r = c_pow(yc, ib_c) / 17
            if not ((1 - yib_r).real.a > 0):
                raise AssertionError("Complex 1 - y^ib/17 fails Re > 0")
            yc_abs = abs(yc)
            num_abs = lam0_38 * (abs(uc) / yc_abs) / (cl_38 * avc) + abs(phat_38) * (abs(c_pow(yc, ib_c - 1)) / 17)
            den_abs = 2 * beta_38 * abs(1 - yib_r)
            qc_abs = (num_abs / den_abs) * (abs(sin_th) * iv.mpf("0.5"))
            return iv.mpf(qc_abs.b), iv.mpf((iv.mpf(1) / (avc ** 2)).b), iv.mpf(avc.b), iv.mpf(abs(uc).b)

    log_start_panel = [iv.mpf(0)] * 5
    panel_sub_data = []

    # Certified point evaluations at interior panel junctions {x1, x2, x3, 4} + exact L^1-kernel
    # Holder modulus for tiny endpoint collars [0, left_edge] and [pi - right_edge, pi]:
    u_junc_38 = {
        m_j: eval_u_total_iv(None, edges_38[m_j], a_panels_38, p_38, edges_38, gl68_38, gl32_38, gl18_38, C_hp_38, certify_rem=True)
        for m_j in (1, 2, 3, 4)
    }
    G_max_38 = max(a_fin_max_38, a4_l1_38, key=lambda v: v.b)

    def _bound_u_near_junc_38(m_j: int, dx_hi: iv.mpf) -> iv.mpf:
        """
        Rigorous enclosure of u(x) for |x - edges[m_j]| <= dx_hi (dx_hi <= 1e-14, x_j in [0.05, 4]):
        Write W(x) = x*u(x) = -C_hp * int_0^inf xi*g(xi)*(1/|x - xi|^0.5 - 1/(x + xi)^0.5) dxi.
        Splitting at xi = 9 (so xi - max(x, x_j) > xi/2 on (9, inf)):
          int_0^9 |K(x, xi) - K(x_j, xi)| dxi <= 8*sqrt(dx) + dx / sqrt(x_a),
          int_9^inf xi*|g(xi)|*|K(x, xi) - K(x_j, xi)| dxi <= (sqrt(2) + 0.5) * 17^(p/2) * ||a_4||_1 * (9^(-2*beta)/(2*beta)) * dx.
        """
        xj = edges_38[m_j]
        xa = xj - dx_hi
        if not (xa.a > mp.mpf("0.04") and (xj + dx_hi).b < mp.mpf("4.1")):
            raise AssertionError(f"_bound_u_near_junc_38 out of range: m_j={m_j}, dx_hi={dx_hi}")
        uj = u_junc_38[m_j]
        dW_near = 9 * G_max_38 * (8 * iv.sqrt(dx_hi) + dx_hi / iv.sqrt(xa))
        dW_far = (iv.sqrt(iv.mpf(2)) + iv.mpf("0.5")) * (R_38 ** (p_38 * iv.mpf("0.5"))) * a4_l1_38 * ((iv.mpf(9) ** (-2 * beta_38)) / (2 * beta_38)) * dx_hi
        rad_u = ((C_hp_38 * (dW_near + dW_far) + dx_hi * abs(uj)) / xa).b
        return uj + iv.mpf([-rad_u, rad_u])

    # Precompute Legendre basis matrices up to exact GL Lagrange degree K_sub = n_g - 1
    # and zero-width dyadic midpoint P_m(xm_l), P'_m(xm_l) on 128 subboxes of [-1, 1],
    # plus exact ultraspherical upper bound sup_{[-1,1]} |P''_m| = P''_m(1) = (m-1)*m*(m+1)*(m+2)/8:
    max_K_leg = 79
    leg_gl_mats = {}
    for n_g_k, (xg_k, wg_k) in [(28, gl28_38), (48, gl48_38), (80, gl80_38)]:
        K_k = n_g_k - 1
        mat_k = []
        for xq in xg_k:
            row_p = [iv.mpf(1), xq]
            for m_l in range(1, K_k):
                row_p.append(((2 * m_l + 1) * xq * row_p[-1] - m_l * row_p[-2]) / (m_l + 1))
            mat_k.append(row_p)
        leg_gl_mats[n_g_k] = mat_k

    leg_p2_sup = [
        iv.mpf(((m_l - 1) * m_l * (m_l + 1) * (m_l + 2)) // 8) if m_l >= 2 else iv.mpf(0)
        for m_l in range(max_K_leg + 1)
    ]
    n_xsub_leg = 128
    hx_leg = iv.mpf(1) / n_xsub_leg
    leg_sub_mids = []
    for s_l in range(n_xsub_leg):
        xa_l = iv.mpf(-1) + 2 * hx_leg * s_l
        xb_l = iv.mpf(-1) + 2 * hx_leg * (s_l + 1)
        xm_l = iv.mpf(-1) + hx_leg * (2 * s_l + 1)
        pm_mid = [iv.mpf(1), xm_l]
        dpm_mid = [iv.mpf(0), iv.mpf(1)]
        for m_l in range(1, max_K_leg):
            pm_mid.append(((2 * m_l + 1) * xm_l * pm_mid[-1] - m_l * pm_mid[-2]) / (m_l + 1))
            dpm_mid.append((m_l + 1) * pm_mid[-2] + xm_l * dpm_mid[-1])
        leg_sub_mids.append((xa_l, xb_l, xm_l, pm_mid, dpm_mid))

    vb64_lo_b = [mp.mpf((iv.pi * kb / 64).a) for kb in range(64)]
    vb64_hi_b = [mp.mpf((iv.pi * (kb + 1) / 64).b) for kb in range(64)]

    # Warm x-independent and y-independent tables in parent before fork Pool(2)!
    _ = _get_far_xlt3_table(p_38, Nf_4, gl32_38, gl18_38, C_hp_38)
    _ = _get_far_ytarget_ab_table(p_38, gl32_38, gl18_38)
    _ = _get_complex_far_eta_table(p_38, a_panels_38[4], C_hp_38)
    iv.dps = dps_main
    mp.dps = dps_main + 15
    _ = _get_far_xlt3_table(p_bar, Nf_4, gl32_60, gl18_60, C_hp)
    iv.dps = 38
    mp.dps = 50

    n_workers = min(2, int(os.environ.get("HQSW_PART1_WORKERS", "2")))
    use_fork = (n_workers > 1) and ("fork" in mp_proc.get_all_start_methods())

    log_cur = iv.mpf(0)
    for pm in range(5):
        t_pan = time.time()
        Nov = N_list[pm] + 20
        subs = []
        if pm < 4:
            # Even dyadic depth (40) matches step-2 range(d_left, 8, -2) / range(10, d_right+1, 2)
            # without leaving any gap at [2^-9, 2^-8] (v8 Option P1-B).
            d_left = 40
            d_right = 40
            for j in range(d_left, 8, -2):
                subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 2)), "1.9"))
            for j in range(8, 3, -1):
                subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1)), "2.2"))
            a_in = iv.mpf("0.125")
            b_in = iv.pi - iv.mpf("0.125")
            n_mid = 16
            for k in range(n_mid):
                subs.append((a_in + (b_in - a_in) * k / n_mid, a_in + (b_in - a_in) * (k + 1) / n_mid, "2.2"))
            for j in range(4, 9):
                subs.append((iv.pi - iv.mpf(2) ** (-(j - 1)), iv.pi - iv.mpf(2) ** (-j), "2.2"))
            for j in range(10, d_right + 1, 2):
                subs.append((iv.pi - iv.mpf(2) ** (-(j - 2)), iv.pi - iv.mpf(2) ** (-j), "1.9"))
        else:
            # The far ellipses give |arg(yc)| < 0.4 and |yc| < 1.
            # We need Re(1 - yc**(1/beta)/17) > 0. The power itself can have negative real part.
            d_left = 40
            d_right = 40
            for j in range(d_left, 2, -1):
                subs.append((iv.mpf(2) ** (-j), iv.mpf(2) ** (-(j - 1)), "1.65"))
            a_in = iv.mpf("0.25")
            b_in = iv.pi - iv.mpf("0.25")
            n_mid = 24  # even so k=12 hits pi/2 (y=1/2) exactly
            for k in range(n_mid):
                subs.append((a_in + (b_in - a_in) * k / n_mid, a_in + (b_in - a_in) * (k + 1) / n_mid, "2.2"))
            for j in range(3, d_right + 1):
                subs.append((iv.pi - iv.mpf(2) ** (-(j - 1)), iv.pi - iv.mpf(2) ** (-j), "1.65"))

        # Precompute panel-level far-panel Bernstein remainder for all x <= 3.0 once per panel.
        rem_k_panel_le3 = None
        u4_diff0_rem_ox2_p0 = iv.mpf(0)
        if pm < 3:
            rem_k_panel_le3 = far_panel_basis_row_iv(
                None, iv.mpf([edges_38[pm].a, edges_38[pm + 1].b]), p_38, Nf_4, gl32_38, gl18_38, C_hp_38,
                certify_rem=True, only_rem=True,
            )
            if pm == 0:
                rem_diff0_ox2_p0 = far_panel_basis_diff0_row_iv(
                    iv.mpf([0, edges_38[1].b]), p_38, Nf_4, gl32_38, gl18_38, C_hp_38,
                    certify_rem=True, only_rem_over_x2=True,
                )
                u4_diff0_rem_ox2_p0 = sum((rem_diff0_ox2_p0[k] * abs(a_panels_38[4][k]) for k in range(Nf_4 + 1)), iv.mpf(0))
        elif pm == 3:
            rem_k_panel_le3 = far_panel_basis_row_iv(
                None, iv.mpf([edges_38[3].a, mp.mpf("3.0")]), p_38, Nf_4, gl32_38, gl18_38, C_hp_38,
                certify_rem=True, only_rem=True,
            )

        def _eval_step1_sub(idx_s: int):
            mp.dps = 50
            iv.dps = 38
            ta, tb, rho_str = subs[idx_s]
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            # Option P1-B: uniform GL-80 across all step-1 subintervals eliminates the
            # gl_rem_Ep2 floor on Panel 4 and tightens Y_tail to < 5e-17 across all 5 panels.
            xg_u, wg_u, n_gl_u = gl80_38[0], gl80_38[1], 80

            ts_a = iv.sin(ta * iv.mpf("0.5")) ** 2
            ts_b = iv.sin(tb * iv.mpf("0.5")) ** 2
            ts_box = iv.mpf([ts_a.a, ts_b.b])
            if pm < 4:
                aq, bq = edges_38[pm], edges_38[pm + 1]
                x_sub_box = aq + (bq - aq) * ts_box
                if x_sub_box.b <= mp.mpf("3.0"):
                    rem_k_vec = rem_k_panel_le3
                else:
                    rem_k_vec = far_panel_basis_row_iv(None, x_sub_box, p_38, Nf_4, gl32_38, gl18_38, C_hp_38, certify_rem=True, only_rem=True)
            else:
                rem_k_vec = far_panel_basis_row_iv(ts_box, None, p_38, Nf_4, gl32_38, gl18_38, C_hp_38, certify_rem=True, only_rem=True)
            u4_rem_rad = sum((rem_k_vec[k] * abs(a_panels_38[4][k]) for k in range(Nf_4 + 1)), iv.mpf(0))

            ths = [mid + half * xq for xq in xg_u]
            lps = []
            vs_list = []
            us_list = []
            for th in ths:
                lp_i, vs_i, us_i = eval_Lprime_real_fast(pm, th, x_sub_box if pm < 4 else ts_box, u4_rem_rad, u4_diff0_rem_ox2_p0)
                lps.append(lp_i)
                vs_list.append(vs_i)
                us_list.append(us_i)

            rho = iv.mpf(rho_str)
            n_ang_sub = 8 if (pm < 4 and half.b <= mp.mpf("0.065")) else (10 if (pm == 4 and half.b <= mp.mpf("0.07")) else 12)
            _, bnd_b = bernstein_upper_half_boxes(ta, tb, rho, n_ang=n_ang_sub, n_rad=1)
            M_lp = iv.mpf(0)
            M_invV2 = iv.mpf(0)
            M_V = iv.mpf(0)
            M_u4 = iv.mpf(0)
            for zb in bnd_b:
                cand_lp, cand_iv2, cand_v, cand_u4 = bound_Lprime_complex(pm, zb)
                if cand_lp.b > M_lp.b:
                    M_lp = cand_lp
                if cand_iv2.b > M_invV2.b:
                    M_invV2 = cand_iv2
                if cand_v.b > M_V.b:
                    M_V = cand_v
                if cand_u4.b > M_u4.b:
                    M_u4 = cand_u4
            rem_L = gl_rem_from_M(ta, tb, rho, n_gl_u, M_lp)
            dL_sub = sum((half * wq * lp for wq, lp in zip(wg_u, lps)), iv.mpf(0)) + iv.mpf([-rem_L.b, rem_L.b])
            return (
                n_gl_u,
                [lp._mpi_ for lp in lps],
                [vv._mpi_ for vv in vs_list],
                [uu._mpi_ for uu in us_list],
                M_lp._mpi_, M_invV2._mpi_, M_V._mpi_, M_u4._mpi_, dL_sub._mpi_,
            )

        global _STEP1_SUB_WORKER_FN
        _STEP1_SUB_WORKER_FN = _eval_step1_sub
        if use_fork:
            with mp_proc.get_context("fork").Pool(n_workers) as pool:
                raw_subs = pool.map(_step1_pool_entry, range(len(subs)))
        else:
            raw_subs = [_eval_step1_sub(idx_s) for idx_s in range(len(subs))]

        gl_by_n = {12: gl12_38, 28: gl28_38, 48: gl48_38, 80: gl80_38}
        sub_records = []
        for (ta, tb, rho_str), (n_gl_u, lps_mpi, vs_mpi, us_mpi, mlp_mpi, miv2_mpi, mv_mpi, mu4_mpi, dl_mpi) in zip(subs, raw_subs):
            mid, half = (ta + tb) * iv.mpf("0.5"), (tb - ta) * iv.mpf("0.5")
            xg_u, wg_u = gl_by_n[n_gl_u]
            ths = [mid + half * xq for xq in xg_u]
            lps = [iv.make_mpf(m) for m in lps_mpi]
            vs_ths = [iv.make_mpf(m) for m in vs_mpi]
            us_ths = [iv.make_mpf(m) for m in us_mpi]
            sub_records.append({
                "ta": ta, "tb": tb, "mid": mid, "half": half,
                "n_gl": n_gl_u, "wg": wg_u, "ths": ths, "lps": lps,
                "vs_ths": vs_ths, "us_ths": us_ths,
                "M_lp": iv.make_mpf(mlp_mpi),
                "M_invV2": iv.make_mpf(miv2_mpi),
                "M_V": iv.make_mpf(mv_mpi),
                "M_u4": iv.make_mpf(mu4_mpi),
                "dL_sub": iv.make_mpf(dl_mpi), "rho": iv.mpf(rho_str),
            })
        print(f"  [Step 1] Panel {pm} ({len(subs)} subs) integrated in {time.time() - t_pan:.1f}s", flush=True)

        left_edge = subs[0][0]
        right_edge = iv.pi - subs[-1][1]
        if pm < 4:
            aq_38, bq_38 = edges_38[pm], edges_38[pm + 1]
            hq_38 = bq_38 - aq_38
            u_sup_q = abs(u_ranges_zbar[pm]).b
            if pm == 0:
                # Exact O(x^(3/2)) = O(theta^3) polynomial velocity bound near x = 0^+ on Panel 0:
                # Write g_0(xi) = g_0(0) + h(xi) with |h(xi)| <= L_0*xi, L_0 = (2/x1)*sum_{k>=1} k^2*|a_{0,k}|.
                # Then |u(x) - Up0| <= C_32 * x^(3/2), so |L'_0(th)| <= c_slope_0 * th on [0, left_edge]!
                r_hi_0 = iv.sin(left_edge * iv.mpf("0.5")) ** 2
                x_hi_0 = hq_38 * r_hi_0
                sx_hi_0 = iv.sqrt(x_hi_0)
                K_half = 4 * (_diff_even_scalar_hi(iv.mpf("0.5")) - iv.mpf(1))
                a0_l1 = sum((abs(c) for c in a_panels_38[0]), iv.mpf(0))
                L0_lip = (2 / hq_38) * sum(((k * k) * abs(c) for k, c in enumerate(a_panels_38[0]) if k >= 1), iv.mpf(0))
                c32_const = C_hp_38 * a0_l1 * (hq_38 ** iv.mpf("-1.5")) * (iv.mpf(2) / 3) * ((iv.mpf(1) - r_hi_0) ** iv.mpf("-2.5")) * sx_hi_0
                c32_lip = C_hp_38 * L0_lip * (4 * iv.sqrt(iv.mpf(2)) / 3 + iv.mpf(7) / 5 + iv.mpf(76) / 15 + iv.sqrt(iv.mpf(2)) * K_half)
                c32_off = sum(
                    ((iv.mpf(2) / 3) * K_half * C_hp_38 * sum((abs(c) for c in a_panels_38[m]), iv.mpf(0)) * (edges_38[m] ** iv.mpf("-1.5")) * sx_hi_0 for m in range(1, 4)),
                    iv.mpf(0),
                )
                om_m0 = iv.mpf(1) - iv.mpf(1) / R_38
                s_m0 = iv.sqrt(iv.mpf(1) - x_hi_0 / iv.sqrt(R_38 * om_m0))
                dd_m0 = (iv.mpf(1) / (R_38 * om_m0)) * (iv.sqrt(iv.mpf(2)) / 4) * (2 + 3 * s_m0) / ((s_m0 ** 3) * ((1 + s_m0) ** iv.mpf("1.5")))
                c32_far = (C_hp_38 * (R_38 ** (-beta_38)) / (2 * beta_38)) * (om_m0 ** iv.mpf("-0.75")) * dd_m0 * a4_l1_38 * sx_hi_0
                c32_tot = c32_const + c32_lip + c32_off + c32_far
                c_slope_0 = (lam0_38 * c32_tot * sx_hi_0 / iv.mpf(V_min_by_panel[0].a)) * (hq_38 * iv.mpf("0.5"))
                rem_left_L = c_slope_0 * (left_edge ** 2) * iv.mpf("0.5")
                x_pi_lo = aq_38 + hq_38 * (iv.sin((iv.pi - right_edge) * iv.mpf("0.5")) ** 2)
                c_slope_pi = (lam0_38 * (iv.mpf(u_sup_q) * iv.sqrt(bq_38)) / (x_pi_lo * iv.mpf(V_min_by_panel[0].a))) * (hq_38 * iv.mpf("0.5"))
            else:
                c_slope_0 = (lam0_38 * (iv.mpf(u_sup_q) + abs(Up0_38)) / (aq_38 * iv.mpf(V_min_by_panel[pm].a))) * (hq_38 * iv.mpf("0.5"))
                rem_left_L = c_slope_0 * (left_edge ** 2) * iv.mpf("0.5")
                x_pi_lo = aq_38 + hq_38 * (iv.sin((iv.pi - right_edge) * iv.mpf("0.5")) ** 2)
                c_slope_pi = (lam0_38 * (iv.mpf(u_sup_q) + abs(Up0_38)) / (x_pi_lo * iv.mpf(V_min_by_panel[pm].a))) * (hq_38 * iv.mpf("0.5"))
            rem_right_L = c_slope_pi * (right_edge ** 2) * iv.mpf("0.5")
        else:
            w4_sup = abs(W4_range_zbar).b
            c_slope_4 = ((lam0_38 * iv.mpf(w4_sup) / (cl_38 * iv.mpf(V_min_by_panel[4].a)) + abs(phat_38) / R_38) / (2 * beta_38 * (iv.mpf(1) - iv.mpf(1) / R_38))) * iv.mpf("0.5")
            rem_left_L = c_slope_4 * (left_edge ** 2) * iv.mpf("0.5")
            rem_right_L = c_slope_4 * (right_edge ** 2) * iv.mpf("0.5")

        if pm < 4:
            log_start_panel[pm] = log_cur
            cur_v = log_cur + iv.mpf([-rem_left_L.b, rem_left_L.b])
            for rec in sub_records:
                rec["L_ta"] = cur_v
                cur_v = cur_v + rec["dL_sub"]
                rec["L_tb"] = cur_v
            log_cur = cur_v + iv.mpf([-rem_right_L.b, rem_right_L.b])
        else:
            log_start_panel[4] = log_cur + (p_38 * iv.mpf("0.5")) * iv.log(R_38)
            cur_v = log_start_panel[4] + iv.mpf([-rem_right_L.b, rem_right_L.b])
            for rec in reversed(sub_records):
                rec["L_tb"] = cur_v
                cur_v = cur_v - rec["dL_sub"]
                rec["L_ta"] = cur_v

        panel_sub_data.append((Nov, sub_records, left_edge, right_edge, rem_left_L, rem_right_L))

    s_mats = {}
    for n_g, (xg_g, wg_g) in [(12, gl12_38), (28, gl28_38), (48, gl48_38), (80, gl80_38)]:
        s_mats[n_g] = _build_gl_spectral_int_matrix(xg_g, wg_g)

    for pm in range(5):
        Nov, sub_records, left_edge, right_edge, rem_left_L, rem_right_L = panel_sub_data[pm]
        phi_max_q = iv.mpf(0)
        for rec in sub_records:
            n_g = rec["n_gl"]
            S_from_left, S_from_right = s_mats[n_g]
            half = rec["half"]
            lps = rec["lps"]
            # Proof of constant 8 (zero Lebesgue constant): for degree <= n-1 interpolant Q_{n-1}(T_m)
            # at n GL nodes, deg(Q_{n-1}^2) <= 2n-2, so GL exactness gives ||Q_{n-1}(T_m)||_{L^2(-1,1)}
            # = sqrt(sum w_j T_m(x_j)^2) <= sqrt(2), hence |int_{-1}^x Q_{n-1}(T_m)| <= 2 by CS.
            # Together with |int_{-1}^x T_m| <= 2 and |c_m| <= 2*M_lp / rho^m, summing m >= n gives
            # half * sum_{m>=n} (2*M_lp/rho^m) * 4 = 8 * half * M_lp / ((rho - 1) * rho^(n - 1)).
            rho = rec["rho"]
            spec_err = (8 * half * rec["M_lp"]) / ((rho - iv.mpf(1)) * (rho ** (n_g - 1)))
            spec_pad = iv.mpf([-spec_err.b, spec_err.b])
            L_ths = []
            G_ths = []
            if pm < 4:
                base_L = rec["L_ta"]
                for idx_m in range(n_g):
                    inc = half * sum((S_from_left[idx_m][j] * lps[j] for j in range(n_g)), iv.mpf(0))
                    lv = base_L + inc + spec_pad
                    gv = iv.exp(lv)
                    L_ths.append(lv)
                    G_ths.append(gv)
                    if gv.b > phi_max_q.b:
                        phi_max_q = iv.mpf(gv.b)
            else:
                base_L = rec["L_tb"]
                for idx_m in range(n_g):
                    inc = half * sum((S_from_right[idx_m][j] * lps[j] for j in range(n_g)), iv.mpf(0))
                    lv = base_L - inc + spec_pad
                    gv = iv.exp(lv)
                    L_ths.append(lv)
                    G_ths.append(gv)
                    if gv.b > phi_max_q.b:
                        phi_max_q = iv.mpf(gv.b)
            rec["L_ths"] = L_ths
            rec["G_ths"] = G_ths
            r_ell = half * iv.mpf("0.5") * (rho + iv.mpf(1) / rho)
            dist_anchor = r_ell + abs(rec["ths"][n_g // 2] - rec["mid"])
            g_ell_max = iv.exp(L_ths[n_g // 2] + iv.mpf([0, (dist_anchor * rec["M_lp"]).b]))
            rec["G_ell_max"] = g_ell_max
            if g_ell_max.b > phi_max_q.b:
                phi_max_q = iv.mpf(g_ell_max.b)

        # The closed real panel also contains both omitted endpoint collars.
        phi_max_q = iv.mpf(max(
            phi_max_q.b,
            iv.exp(sub_records[0]["L_ta"] + iv.mpf([0, rem_left_L.b])).b,
            iv.exp(sub_records[-1]["L_tb"] + iv.mpf([0, rem_right_L.b])).b,
        ))
        Phi_inf_panels.append(phi_max_q)
        Phip_inf_panels.append(phi_max_q * Lprime_inf_panel[pm])

        # Compute concrete zero-width dyadic polynomial P_q(theta) = sum_{k=0}^{Nov} p_{q,k} cos(k*theta)
        # by midpoint quadrature across sub_records plus endpoint collars [0, left_edge] and [pi - right_edge, pi].
        acc_mp_vec = [mp.mpf(0)] * (Nov + 1)
        for rec in sub_records:
            half_m = mp.mpf(rec["half"].mid)
            for wq, th, gv in zip(rec["wg"], rec["ths"], rec["G_ths"]):
                wt_g = half_m * mp.mpf(wq.mid) * mp.mpf(gv.mid)
                th_m = mp.mpf(th.mid)
                c1_m = mp.cos(th_m)
                two_c1 = 2 * c1_m
                c_prev, c_cur = mp.mpf(1), c1_m
                acc_mp_vec[0] += wt_g
                if Nov >= 1:
                    acc_mp_vec[1] += wt_g * c_cur
                for k in range(2, Nov + 1):
                    c_nxt = two_c1 * c_cur - c_prev
                    acc_mp_vec[k] += wt_g * c_nxt
                    c_prev, c_cur = c_cur, c_nxt
        g_le_iv = iv.exp(sub_records[0]["L_ta"])
        g_re_iv = iv.exp(sub_records[-1]["L_tb"])
        le_m = mp.mpf(left_edge.mid)
        re_m = mp.mpf(right_edge.mid)
        g_le_m = mp.mpf(g_le_iv.mid)
        g_re_m = mp.mpf(g_re_iv.mid)
        acc_mp_vec[0] += le_m * g_le_m + re_m * g_re_m
        for k in range(1, Nov + 1):
            int_l_k = (mp.sin(k * le_m) / k) * g_le_m
            int_r_k = (mp.sin(k * re_m) / k) * g_re_m
            acc_mp_vec[k] += int_l_k + (int_r_k if k % 2 == 0 else -int_r_k)
        p_cos_q = []
        for k in range(Nov + 1):
            fac = iv.mpf(1) / iv.pi if k == 0 else iv.mpf(2) / iv.pi
            pk_val = mp.mpf(fac.mid) * acc_mp_vec[k]
            p_cos_q.append(iv.mpf([pk_val, pk_val]))  # EXACT zero-width dyadic rational
        P_cos_panels.append(p_cos_q)

        # Now rigorously enclose:
        #   (a) int_0^pi E_q(theta) cos(k*theta) dtheta for k = 0..N_q  (giving exact Phi_hat_{q,k}(z_bar) -> E1),
        #   (b) int_0^pi E_q(theta)^2 dtheta  (giving ||E_q||_{L^2}),
        #   (c) int_0^pi E'_q(theta)^2 dtheta (giving ||E'_q||_{L^2} -> tau_q via ChebTail.fourier_tail_le -> E2).
        Nm = N_list[pm]
        e_proj_iv = [iv.mpf(0)] * (Nm + 1)
        e_sq_int = iv.mpf(0)
        ep_sq_int = iv.mpf(0)

        p_l1_sum = sum((abs(pk) for pk in p_cos_q), iv.mpf(0))
        p_k1_sum = sum((k * abs(pk) for k, pk in enumerate(p_cos_q)), iv.mpf(0))
        p_k2_sum = sum(((k * k) * abs(pk) for k, pk in enumerate(p_cos_q)), iv.mpf(0))

        for rec in sub_records:
            ta, tb, half, rho = rec["ta"], rec["tb"], rec["half"], rec["rho"]
            n_g = rec["n_gl"]
            wg = rec["wg"]
            ths = rec["ths"]
            G_ths = rec["G_ths"]
            lps = rec["lps"]

            # Bound |E_q(zb)| and |E'_q(zb)| on boundary of E_rho([ta, tb]) for GL remainder:
            # Note |P_q(zb)| <= sum |p_k| exp(k*|Im zb|), |P'_q(zb)| <= sum k*|p_k| exp(k*|Im zb|)
            im_max = (half * iv.mpf("0.5") * (rho - iv.mpf(1) / rho)).b
            exp_im = iv.exp(iv.mpf(im_max))
            P_ell_b = iv.mpf(0)
            Pp_ell_b = iv.mpf(0)
            ep_k = iv.mpf(1)
            for k, pk in enumerate(p_cos_q):
                apk = abs(pk)
                P_ell_b += apk * ep_k
                Pp_ell_b += (k * apk) * ep_k
                ep_k = ep_k * exp_im
            G_ell_b = rec["G_ell_max"]
            Gp_ell_b = G_ell_b * rec["M_lp"]
            E_ell_b = G_ell_b + P_ell_b
            Ep_ell_b = Gp_ell_b + Pp_ell_b

            for wq, th, gv, lpv in zip(wg, ths, G_ths, lps):
                # Evaluate cos(k*th), sin(k*th) for k=0..Nov via 16-step re-anchored angle addition:
                c1_iv = iv.cos(th)
                s1_iv = iv.sin(th)
                cos_arr = [iv.mpf(1)] * (Nov + 1)
                pv = p_cos_q[0]
                ppv = iv.mpf(0)
                c_k, s_k = iv.mpf(1), iv.mpf(0)
                for k in range(1, Nov + 1):
                    if k % 16 == 0:
                        kth = k * th
                        c_k = iv.cos(kth)
                        s_k = iv.sin(kth)
                    else:
                        c_k, s_k = c_k * c1_iv - s_k * s1_iv, s_k * c1_iv + c_k * s1_iv
                    cos_arr[k] = c_k
                    pk = p_cos_q[k]
                    pv += pk * c_k
                    ppv -= (k * pk) * s_k
                ev = gv - pv
                epv = gv * lpv - ppv
                wt = half * wq
                wt_ev = wt * ev
                e_sq_int += wt * (ev ** 2)
                ep_sq_int += wt * (epv ** 2)
                for k in range(Nm + 1):
                    e_proj_iv[k] += wt_ev * cos_arr[k]

            # Add GL remainders on [ta, tb]:
            e_sq_int += gl_rem_from_M(ta, tb, rho, n_g, E_ell_b ** 2).b
            ep_sq_int += gl_rem_from_M(ta, tb, rho, n_g, Ep_ell_b ** 2).b
            for k in range(Nm + 1):
                m_ek = E_ell_b * (exp_im ** k)
                rem_k = gl_rem_from_M(ta, tb, rho, n_g, m_ek)
                e_proj_iv[k] += iv.mpf([-rem_k.b, rem_k.b])

        # Add endpoint micro-collars [0, left_edge] and [pi - right_edge, pi] via FTC from
        # the certified junction values L_q(left_edge) and L_q(pi - right_edge):
        # On all 5 panels, |L'_q(th)| <= c_slope_0 * th near th = 0 and <= c_slope_pi * (pi - th) near th = pi,
        # while |P'_q(th)| <= p_k2_sum * min(th, pi - th), so |E'_q(th)| <= slope_tot * dist_to_endpoint.
        p_at_le = sum((p_cos_q[k] * iv.cos(k * left_edge) for k in range(Nov + 1)), iv.mpf(0))
        p_at_re = sum(
            ((p_cos_q[k] if k % 2 == 0 else -p_cos_q[k]) * iv.cos(k * right_edge) for k in range(Nov + 1)),
            iv.mpf(0),
        )
        slope_g_0 = phi_max_q * (rem_left_L * 2 / (left_edge ** 2))
        slope_tot_0 = slope_g_0 + p_k2_sum
        e_sup_0 = abs(g_le_iv - p_at_le) + iv.mpf("0.5") * slope_tot_0 * (left_edge ** 2)
        ep_sq_int += ((slope_tot_0 ** 2) * (left_edge ** 3) / 3).b
        e_sq_int += (left_edge * (e_sup_0 ** 2)).b
        rad_l = (left_edge * e_sup_0).b

        slope_g_pi = phi_max_q * (rem_right_L * 2 / (right_edge ** 2))
        slope_tot_pi = slope_g_pi + p_k2_sum
        e_sup_pi = abs(g_re_iv - p_at_re) + iv.mpf("0.5") * slope_tot_pi * (right_edge ** 2)
        ep_sq_int += ((slope_tot_pi ** 2) * (right_edge ** 3) / 3).b
        e_sq_int += (right_edge * (e_sup_pi ** 2)).b
        rad_r = (right_edge * e_sup_pi).b

        for k in range(Nm + 1):
            e_proj_iv[k] += iv.mpf([-(rad_l + rad_r), +(rad_l + rad_r)])

        E_L2 = iv.sqrt(iv.mpf([0, e_sq_int.b]))
        Ep_L2 = iv.sqrt(iv.mpf([0, ep_sq_int.b]))
        E_L2_panels.append(iv.mpf(E_L2.b))
        Ep_L2_panels.append(iv.mpf(Ep_L2.b))

        # ChebTail.fourier_tail_le: sum_{k > Nov} |Phi_hat_{q,k}| <= sqrt(2 / (pi * Nov)) * ||E'_q||_{L^2(0,pi)}
        tau_q = iv.sqrt(iv.mpf(2) / (iv.pi * Nov)) * iv.mpf(Ep_L2.b)
        tau_panels.append(iv.mpf(tau_q.b))

        # For k = N_q + 1 .. Nov: |Phi_hat_{q,k}| = |(-1)^k (p_{q,k} + (2/pi)*int_0^pi E_q cos(k*th) dth)|
        # Note by Bessel's inequality on E'_q, sum_{k = N_q + 1}^{Nov} |(2/pi) int E_q cos(k*th)|
        # <= sqrt(sum_{k=N_q+1}^{Nov} 1/k^2) * sqrt(2/pi) * ||E'_q||_{L^2} <= sqrt(2/(pi*N_q)) * ||E'_q||_{L^2}.
        tail_mid_p = sum((abs(p_cos_q[k]) for k in range(Nm + 1, Nov + 1)), iv.mpf(0))
        tail_mid_E = iv.sqrt(iv.mpf(2) / (iv.pi * Nm)) * iv.mpf(Ep_L2.b)
        yt_q = tail_mid_p + tail_mid_E + tau_q
        Y_tail_by_panel.append(iv.mpf(yt_q.b))

        # Disjointness / exact projection for k = 0..N_q:
        # Phi_hat_{q,k}(z_bar) = (-1)^k * (p_{q,k} + (c_k / pi) * e_proj_iv[k])
        r0, _ = offsets[pm]
        phi_hat_fin_l1 = iv.mpf(0)
        for k in range(Nm + 1):
            sgn = iv.mpf(1) if k % 2 == 0 else iv.mpf(-1)
            ck_pi = iv.mpf(1) / iv.pi if k == 0 else iv.mpf(2) / iv.pi
            phi_hat_k = sgn * (p_cos_q[k] + ck_pi * e_proj_iv[k])
            phi_hat_fin_l1 += abs(phi_hat_k)
            f_iv_k = a_panels_38[pm][k] - phi_hat_k
            f_mid[r0 + k], f_rad[r0 + k] = _iv_mid_rad(f_iv_k)

        Phi_l1_panels.append(iv.mpf((phi_hat_fin_l1 + yt_q).b))

        # Build concrete degree-Nov cosine polynomial invV2_cos_q for V_q(theta)^(-2)
        # (with exact dyadic multiples of 2^-80 so sum_{k=0}^{Nov} c_{0,k} == 1 identically on Panel 0),
        # certify uniform error eps_invV2_panels[pm] = sup_{[0,pi]} |V_q(th)^(-2) - P_{invV2,q}(th)|,
        # and build tight 64-box enclosures V_boxes_64[pm] (and u4_boxes_64 on Panel 4):
        Nv_cos = Nov
        acc_iv2_mp = [mp.mpf(0)] * (Nv_cos + 1)
        for rec in sub_records:
            half_m = mp.mpf(rec["half"].mid)
            for wq, th, vv in zip(rec["wg"], rec["ths"], rec["vs_ths"]):
                iv2_m = mp.mpf(1) / (mp.mpf(vv.mid) ** 2)
                wt_v = half_m * mp.mpf(wq.mid) * iv2_m
                th_m = mp.mpf(th.mid)
                c1_m = mp.cos(th_m)
                two_c1 = 2 * c1_m
                c_prev, c_cur = mp.mpf(1), c1_m
                acc_iv2_mp[0] += wt_v
                acc_iv2_mp[1] += wt_v * c_cur
                for k in range(2, Nv_cos + 1):
                    c_nxt = two_c1 * c_cur - c_prev
                    acc_iv2_mp[k] += wt_v * c_nxt
                    c_prev, c_cur = c_cur, c_nxt
        iv2_le_m = mp.mpf(1) / (mp.mpf(sub_records[0]["vs_ths"][0].mid) ** 2)
        iv2_re_m = mp.mpf(1) / (mp.mpf(sub_records[-1]["vs_ths"][-1].mid) ** 2)
        acc_iv2_mp[0] += le_m * iv2_le_m + re_m * iv2_re_m
        for k in range(1, Nv_cos + 1):
            int_l_v = (mp.sin(k * le_m) / k) * iv2_le_m
            int_r_v = (mp.sin(k * re_m) / k) * iv2_re_m
            acc_iv2_mp[k] += int_l_v + (int_r_v if k % 2 == 0 else -int_r_v)

        scale_80 = mp.mpf(1 << 80)
        inv_scale_80 = mp.mpf(2) ** (-80)
        ints_80 = [0] * (Nv_cos + 1)
        for k in range(Nv_cos + 1):
            fac_m = (mp.mpf(1) / mp.pi) if k == 0 else (mp.mpf(2) / mp.pi)
            ints_80[k] = int(mp.nint((fac_m * acc_iv2_mp[k]) * scale_80))
        if pm == 0:
            ints_80[0] = (1 << 80) - sum(ints_80[1:])
        invv2_cos_q = [iv.mpf([m_int * inv_scale_80, m_int * inv_scale_80]) for m_int in ints_80]
        invV2_cos_panels.append(invv2_cos_q)
        k_invv2_q = [k * invv2_cos_q[k] for k in range(Nv_cos + 1)]
        invv2_k2_sum = sum(((k * k) * abs(invv2_cos_q[k]) for k in range(1, Nv_cos + 1)), iv.mpf(0))

        # Endpoint collar enclosures on [0, col_l_iv2] and [pi - col_r_iv2, pi]:
        col_l_iv2 = (iv.mpf(2) ** (-16)) if pm == 4 else left_edge
        col_r_iv2 = (iv.mpf(2) ** (-22)) if pm == 4 else right_edge
        if pm == 0:
            sx_l = iv.sqrt(edges_38[1]) * iv.sin(col_l_iv2 * iv.mpf("0.5"))
            du_l = iv.mpf(abs(u_ranges_zbar[0]).b) * sx_l
            v_left_col = iv.mpf(1) + lam0_38 * iv.mpf([-du_l.b, du_l.b])
            u_left_col = iv.mpf(0)
        elif pm < 4:
            dx_l = (edges_38[pm + 1] - edges_38[pm]) * (iv.sin(col_l_iv2 * iv.mpf("0.5")) ** 2)
            u_left_col = _bound_u_near_junc_38(pm, iv.mpf(dx_l.b))
            v_left_col = iv.mpf(1) + lam0_38 * (u_left_col - Up0_38)
        else:
            y_l_hi = iv.sin(col_l_iv2 * iv.mpf("0.5")) ** 2
            du4_l = (y_l_hi * abs(W4_range_zbar)).b
            u_left_col = iv.mpf([-du4_l, du4_l])
            v_left_col = cl_38 + lam0_38 * u_left_col

        if pm < 4:
            dx_r = (edges_38[pm + 1] - edges_38[pm]) * (iv.sin(col_r_iv2 * iv.mpf("0.5")) ** 2)
            u_right_col = _bound_u_near_junc_38(pm + 1, iv.mpf(dx_r.b))
            v_right_col = iv.mpf(1) + lam0_38 * (u_right_col - Up0_38)
        else:
            y_r_lo = iv.sin((iv.pi - col_r_iv2) * iv.mpf("0.5")) ** 2
            dx_r4 = (R_38 * ((y_r_lo ** (-ib_38)) - iv.mpf(1))) / 8
            u_right_col = _bound_u_near_junc_38(4, iv.mpf(dx_r4.b))
            v_right_col = cl_38 + lam0_38 * u_right_col

        if v_left_col.a <= 0 or v_right_col.a <= 0:
            raise AssertionError(f"Endpoint collar V_q non-positive on panel {pm}")

        # Evaluate P_{invV2,q} on [0, col_l_iv2] and [pi - col_r_iv2, pi]:
        p_iv2_0 = sum(invv2_cos_q, iv.mpf(0))
        rad_piv2_l = (iv.mpf("0.5") * invv2_k2_sum * (col_l_iv2 ** 2)).b
        piv2_left_col = p_iv2_0 + iv.mpf([-rad_piv2_l, rad_piv2_l])
        p_iv2_pi = sum((invv2_cos_q[k] if k % 2 == 0 else -invv2_cos_q[k] for k in range(Nv_cos + 1)), iv.mpf(0))
        rad_piv2_r = (iv.mpf("0.5") * invv2_k2_sum * (col_r_iv2 ** 2)).b
        piv2_right_col = p_iv2_pi + iv.mpf([-rad_piv2_r, rad_piv2_r])

        eps_iv2_q = max(
            abs(iv.mpf(1) / (v_left_col ** 2) - piv2_left_col).b,
            abs(iv.mpf(1) / (v_right_col ** 2) - piv2_right_col).b,
        )

        vbox_lo = [mp.mpf("1e30")] * 64
        vbox_hi = [mp.mpf("-1e30")] * 64
        vbox_lo[0], vbox_hi[0] = min(vbox_lo[0], v_left_col.a), max(vbox_hi[0], v_left_col.b)
        vbox_lo[63], vbox_hi[63] = min(vbox_lo[63], v_right_col.a), max(vbox_hi[63], v_right_col.b)
        if pm in (1, 2, 3):
            u_fin_lo_tight = min(u_left_col.a, u_right_col.a)
            u_fin_hi_tight = max(u_left_col.b, u_right_col.b)
        if pm == 4:
            u4_lo = [mp.mpf("1e30")] * 64
            u4_hi = [mp.mpf("-1e30")] * 64
            u4_lo[0], u4_hi[0] = min(u4_lo[0], u_left_col.a), max(u4_hi[0], u_left_col.b)
            u4_lo[63], u4_hi[63] = min(u4_lo[63], u_right_col.a), max(u4_hi[63], u_right_col.b)

        lp_col_l = ((2 * rem_left_L) / (left_edge ** 2)) * col_l_iv2
        lp_col_r = ((2 * rem_right_L) / (right_edge ** 2)) * col_r_iv2
        lp_max_tight = max(lp_col_l.b, lp_col_r.b)

        half_hx2 = iv.mpf("0.5") * (hx_leg ** 2)
        for rec in sub_records:
            if rec["tb"].b <= col_l_iv2.b or rec["ta"].a >= (iv.pi - col_r_iv2).a:
                continue
            mid, half, rho = rec["mid"], rec["half"], rec["rho"]
            n_g = rec["n_gl"]
            K_sub = n_g - 1
            wg = rec["wg"]
            vs_ths = rec["vs_ths"]
            lps_ths = rec["lps"]
            leg_mat = leg_gl_mats[n_g]
            # Exact degree-(n_g - 1) GL Lagrange interpolant remainder:
            # ||L_{n_g-1}(T_k)||_inf <= n_g by GL exactness on Q^2 + Cauchy-Schwarz,
            # so sum_{k >= n_g} |b_k|*(1 + ||L_{n_g-1}(T_k)||_inf) <= 2*(1 + n_g)*M / ((rho - 1)*rho^(n_g - 1)).
            leg_fac_num = 2 * (1 + n_g)
            den_leg = (rho - iv.mpf(1)) * (rho ** K_sub)
            rem_iv2_sub = (leg_fac_num * rec["M_invV2"]) / den_leg
            rem_v_sub = (leg_fac_num * rec["M_V"]) / den_leg
            rem_lp_sub = (leg_fac_num * rec["M_lp"]) / den_leg

            iv2_ths = [iv.mpf(1) / (vv ** 2) for vv in vs_ths]
            a_iv2 = []
            a_v = []
            a_lp = []
            a_u_sub = [] if pm >= 1 else None
            us_ths = rec["us_ths"]
            for m_l in range(K_sub + 1):
                fac_l = iv.mpf(2 * m_l + 1) * iv.mpf("0.5")
                s_iv2 = iv.mpf(0)
                s_v = iv.mpf(0)
                s_lp = iv.mpf(0)
                for j_g in range(n_g):
                    w_pm = wg[j_g] * leg_mat[j_g][m_l]
                    s_iv2 += w_pm * iv2_ths[j_g]
                    s_v += w_pm * vs_ths[j_g]
                    s_lp += w_pm * lps_ths[j_g]
                a_iv2.append(fac_l * s_iv2)
                a_v.append(fac_l * s_v)
                a_lp.append(fac_l * s_lp)
                if pm >= 1:
                    s_u = sum((wg[j_g] * leg_mat[j_g][m_l] * us_ths[j_g] for j_g in range(n_g)), iv.mpf(0))
                    a_u_sub.append(fac_l * s_u)
            rem_u_sub = ((leg_fac_num * rec["M_u4"]) / den_leg) if pm >= 1 else iv.mpf(0)

            m2_iv2 = sum((abs(a_iv2[m_l]) * leg_p2_sup[m_l] for m_l in range(2, K_sub + 1)), iv.mpf(0))
            m2_v = sum((abs(a_v[m_l]) * leg_p2_sup[m_l] for m_l in range(2, K_sub + 1)), iv.mpf(0))
            m2_lp = sum((abs(a_lp[m_l]) * leg_p2_sup[m_l] for m_l in range(2, K_sub + 1)), iv.mpf(0))
            m2_u = sum((abs(a_u_sub[m_l]) * leg_p2_sup[m_l] for m_l in range(2, K_sub + 1)), iv.mpf(0)) if pm >= 1 else iv.mpf(0)
            quad_iv2 = (half_hx2 * (m2_iv2 + (half ** 2) * invv2_k2_sum)).b
            quad_v = (half_hx2 * m2_v).b
            quad_lp = (half_hx2 * m2_lp).b
            quad_u = (half_hx2 * m2_u).b if pm >= 1 else mp.mpf(0)

            for xa_l, xb_l, xm_l, pm_mid, dpm_mid in leg_sub_mids:
                th_m = mid + half * xm_l
                tha_s = mid + half * xa_l
                thb_s = mid + half * xb_l

                # Taylor order-2 comparison around exact dyadic midpoint xm_l:
                sk_iv2_m = sum((a_iv2[m_l] * pm_mid[m_l] for m_l in range(K_sub + 1)), iv.mpf(0))
                dsk_iv2_m = sum((a_iv2[m_l] * dpm_mid[m_l] for m_l in range(1, K_sub + 1)), iv.mpf(0))

                c1_m = iv.cos(th_m)
                s1_m = iv.sin(th_m)
                ck_m, sk_m = iv.mpf(1), iv.mpf(0)
                piv2_m = invv2_cos_q[0]
                dpiv2_m = iv.mpf(0)
                for k in range(1, Nv_cos + 1):
                    if k % 16 == 0:
                        kth = k * th_m
                        ck_m, sk_m = iv.cos(kth), iv.sin(kth)
                    else:
                        ck_m, sk_m = ck_m * c1_m - sk_m * s1_m, sk_m * c1_m + ck_m * s1_m
                    piv2_m += invv2_cos_q[k] * ck_m
                    dpiv2_m -= k_invv2_q[k] * sk_m

                diff_m = abs(sk_iv2_m - piv2_m).b
                diff_d = abs(dsk_iv2_m - half * dpiv2_m).b
                cand_eps = (iv.mpf(diff_m) + hx_leg * iv.mpf(diff_d) + iv.mpf(quad_iv2) + rem_iv2_sub).b
                if cand_eps > eps_iv2_q:
                    eps_iv2_q = cand_eps

                # Tight L'_q(th_box_s) sup enclosure:
                sk_lp_m = sum((a_lp[m_l] * pm_mid[m_l] for m_l in range(K_sub + 1)), iv.mpf(0))
                dsk_lp_m = sum((a_lp[m_l] * dpm_mid[m_l] for m_l in range(1, K_sub + 1)), iv.mpf(0))
                cand_lp_max = (abs(sk_lp_m) + hx_leg * abs(dsk_lp_m) + iv.mpf(quad_lp) + rem_lp_sub).b
                if cand_lp_max > lp_max_tight:
                    lp_max_tight = cand_lp_max

                # Tight V_q(th_box_s) (and u_q(th_box_s)) enclosure:
                sk_v_m = sum((a_v[m_l] * pm_mid[m_l] for m_l in range(K_sub + 1)), iv.mpf(0))
                dsk_v_m = sum((a_v[m_l] * dpm_mid[m_l] for m_l in range(1, K_sub + 1)), iv.mpf(0))
                rad_v_s = (hx_leg * abs(dsk_v_m) + iv.mpf(quad_v) + rem_v_sub).b
                v_sub_enc = sk_v_m + iv.mpf([-rad_v_s, rad_v_s])
                if v_sub_enc.a <= 0:
                    raise AssertionError(f"Tight V_sub_enc non-positive on panel {pm}: {v_sub_enc}")

                tha_mp, thb_mp = mp.mpf(tha_s.a), mp.mpf(thb_s.b)
                kb0 = max(0, int(mp.floor(mp.mpf(((tha_s / iv.pi) * 64).a))))
                kb1 = min(63, int(mp.floor(mp.mpf(((thb_s / iv.pi) * 64).b))))
                while kb0 > 0 and tha_mp <= vb64_hi_b[kb0 - 1]:
                    kb0 -= 1
                while kb1 + 1 < 64 and thb_mp >= vb64_lo_b[kb1 + 1]:
                    kb1 += 1
                for kb in range(kb0, kb1 + 1):
                    if tha_mp <= vb64_hi_b[kb] and thb_mp >= vb64_lo_b[kb]:
                        if v_sub_enc.a < vbox_lo[kb]:
                            vbox_lo[kb] = v_sub_enc.a
                        if v_sub_enc.b > vbox_hi[kb]:
                            vbox_hi[kb] = v_sub_enc.b

                if pm >= 1:
                    sk_u_m = sum((a_u_sub[m_l] * pm_mid[m_l] for m_l in range(K_sub + 1)), iv.mpf(0))
                    dsk_u_m = sum((a_u_sub[m_l] * dpm_mid[m_l] for m_l in range(1, K_sub + 1)), iv.mpf(0))
                    rad_u_s = (hx_leg * abs(dsk_u_m) + iv.mpf(quad_u) + rem_u_sub).b
                    u_sub_enc = sk_u_m + iv.mpf([-rad_u_s, rad_u_s])
                    if pm < 4:
                        if u_sub_enc.a < u_fin_lo_tight:
                            u_fin_lo_tight = u_sub_enc.a
                        if u_sub_enc.b > u_fin_hi_tight:
                            u_fin_hi_tight = u_sub_enc.b
                    else:
                        for kb in range(kb0, kb1 + 1):
                            if tha_mp <= vb64_hi_b[kb] and thb_mp >= vb64_lo_b[kb]:
                                if u_sub_enc.a < u4_lo[kb]:
                                    u4_lo[kb] = u_sub_enc.a
                                if u_sub_enc.b > u4_hi[kb]:
                                    u4_hi[kb] = u_sub_enc.b

        eps_iv2_box = iv.mpf([0, eps_iv2_q])
        eps_invV2_panels.append(eps_iv2_box)
        V_boxes_64.append([iv.mpf([vbox_lo[kb], vbox_hi[kb]]) for kb in range(64)])
        V_min_by_panel[pm] = iv.mpf(min(vbox_lo[kb] for kb in range(64)))
        Lprime_inf_panel[pm] = iv.mpf(min(Lprime_inf_panel[pm].b, lp_max_tight))
        lp_sup_iv = Lprime_inf_panel[pm]
        phi_real_sup = max(
            iv.exp(sub_records[0]["L_ta"] + iv.mpf([0, rem_left_L.b])).b,
            iv.exp(sub_records[-1]["L_tb"] + iv.mpf([0, rem_right_L.b])).b,
        )
        for rec in sub_records:
            ths_r = rec["ths"]
            g_node_max = max((gv.b for gv in rec["G_ths"]))
            gap_r = max(
                (ths_r[0] - rec["ta"]).b,
                (rec["tb"] - ths_r[-1]).b,
                max((((ths_r[i + 1] - ths_r[i]) * iv.mpf("0.5")).b for i in range(len(ths_r) - 1)), default=mp.mpf(0)),
            )
            cand_g = (iv.mpf(g_node_max) * iv.exp(iv.mpf(gap_r) * lp_sup_iv)).b
            if cand_g > phi_real_sup:
                phi_real_sup = cand_g
        Phi_inf_panels[pm] = iv.mpf(phi_real_sup)
        Phip_inf_panels[pm] = Phi_inf_panels[pm] * lp_sup_iv
        if pm in (1, 2, 3):
            u_ranges_zbar[pm] = iv.mpf([
                max(u_ranges_zbar[pm].a, u_fin_lo_tight),
                min(u_ranges_zbar[pm].b, u_fin_hi_tight),
            ])
        if pm == 4:
            u4_boxes_64 = [iv.mpf([u4_lo[kb], u4_hi[kb]]) for kb in range(64)]
        print(
            f"  [Step 1] Panel {pm} eps_invV2 ~ {float(mp.mpf(eps_iv2_box.b)):.3e}, "
            f"V_min ~ {float(mp.mpf(V_min_by_panel[pm].a)):.6f}, "
            f"Phi_inf ~ {float(mp.mpf(Phi_inf_panels[pm].b)):.6f}, "
            f"Lprime_inf ~ {float(mp.mpf(Lprime_inf_panel[pm].b)):.6f}",
            flush=True,
        )

    iv.dps = dps_main
    mp.dps = dps_main + 15

    # Scalar components of F(z_bar) in dps_main:
    f_p = p_bar - p_hat
    f_mid[off], f_rad[off] = _iv_mid_rad(f_p)

    pin_idx = offsets[pin_panel][0]
    f_pin = z_bar[pin_idx] - c_pin
    f_mid[off + 1], f_rad[off + 1] = _iv_mid_rad(f_pin)

    f_mid = [iv.mpf([v.a, v.b]) for v in f_mid]
    f_rad = [iv.mpf([0, v.b]) if v.a == 0 else iv.mpf([v.a, v.b]) for v in f_rad]
    Y_tail_by_panel = [iv.mpf([0, v.b]) for v in Y_tail_by_panel]
    Y_tail = sum(Y_tail_by_panel, iv.mpf(0))
    invV2_cos_panels = [[iv.mpf([v.a, v.b]) for v in pan] for pan in invV2_cos_panels]
    eps_invV2_panels = [iv.mpf([0, v.b]) for v in eps_invV2_panels]
    V_boxes_64 = [[iv.mpf([v.a, v.b]) for v in pan] for pan in V_boxes_64]
    u4_boxes_64 = [iv.mpf([v.a, v.b]) for v in u4_boxes_64]
    V_min_by_panel = [iv.mpf([v.a, v.b]) for v in V_min_by_panel]
    u_ranges_zbar = [iv.mpf([v.a, v.b]) for v in u_ranges_zbar]
    W4_range_zbar = iv.mpf([W4_range_zbar.a, W4_range_zbar.b])
    Phi_inf_panels = [iv.mpf([0, v.b]) for v in Phi_inf_panels]
    Phip_inf_panels = [iv.mpf([0, v.b]) for v in Phip_inf_panels]
    Phi_l1_panels = [iv.mpf([0, v.b]) for v in Phi_l1_panels]
    Lprime_inf_panel = [iv.mpf([0, v.b]) for v in Lprime_inf_panel]
    mp.dps, iv.dps = old_mp, old_iv
    return {
        "f_mid": f_mid,
        "f_rad": f_rad,
        "Y_tail": Y_tail,
        "Y_tail_by_panel": Y_tail_by_panel,
        "tau_panels": tau_panels,
        "P_cos_panels": P_cos_panels,
        "invV2_cos_panels": invV2_cos_panels,
        "eps_invV2_panels": eps_invV2_panels,
        "V_boxes_64": V_boxes_64,
        "u4_boxes_64": u4_boxes_64,
        "E_L2_panels": E_L2_panels,
        "Ep_L2_panels": Ep_L2_panels,
        "Up0": Up0,
        "c_l_hat": cl_hat,
        "p_hat": p_hat,
        "V_min_by_panel": V_min_by_panel,
        "u_ranges_zbar": u_ranges_zbar,
        "W4_range_zbar": W4_range_zbar,
        "Phi_inf_panels": Phi_inf_panels,
        "Phip_inf_panels": Phip_inf_panels,
        "Phi_l1_panels": Phi_l1_panels,
        "Lprime_inf_panel": Lprime_inf_panel,
        "elapsed_step1": time.time() - t0,
    }


def _bound_W4_tiny_collar_iv(y_hi: iv.mpf, wy_iv: iv.mpf, ib: iv.mpf, beta: iv.mpf,
                             C_hp: iv.mpf, a_fin_max: iv.mpf, a4_l1: iv.mpf) -> iv.mpf:
    """
    Rigorous operator-derived upper bound on sup_{y in (0, y_hi]} |u(x(y); a, p) / y|
    with zero heuristic constants, via scaling decomposition Pieces A + B + C1 + C2 + finite.
    """
    R = iv.mpf(17)
    # 1. Finite panels [0, 4]: x(y) = sqrt(R*y^(-ib) - 1), u_fin(x)/y <= C_hp*(64/3)*a_fin_max * y^(1.25*ib - 1)/(R - y^ib)^1.25 * diff_max
    r_fin = 4 / iv.sqrt(R * (y_hi ** (-ib)) - iv.mpf(1))
    s1f, s2f = iv.sqrt(iv.mpf(1) - r_fin), iv.sqrt(iv.mpf(1) + r_fin)
    diff_f = 2 / (s1f * s2f * (s1f + s2f))
    w_fin = (C_hp * iv.mpf(64) / 3) * a_fin_max * ((y_hi ** (iv.mpf("1.25") * ib - iv.mpf(1))) / ((R - R * wy_iv) ** iv.mpf("1.25"))) * diff_f

    # 2. Far panel Piece A (tau in (0, 1/2]):
    om_y = iv.mpf(1) - wy_iv
    sq_om_y = iv.sqrt(om_y)
    pref = C_hp * (R ** (-beta)) / (2 * beta)
    acc4 = iv.mpf(0)
    n_b = 16
    for jb in range(n_b):
        ta, tb = iv.mpf("0.5") * jb / n_b, iv.mpf("0.5") * (jb + 1) / n_b
        t_iv = iv.mpf([ta.a, tb.b])
        tib = t_iv ** ib
        om_e = iv.mpf(1) - wy_iv * tib
        r = (t_iv ** (ib * iv.mpf("0.5"))) * iv.sqrt(om_y / om_e)
        s1, s2 = iv.sqrt(iv.mpf(1) - r), iv.sqrt(iv.mpf(1) + r)
        acc4 += pref * (om_e ** iv.mpf("-0.75")) * (2 / (s1 * s2 * (s1 + s2))) * (tb - ta)

    # 3. Piece B (s in [0, 1], tau = 1 - 0.5*s^2):
    pref_bc = pref / sq_om_y
    for jb in range(n_b):
        sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
        s_iv = iv.mpf([sa.a, sb.b])
        u_s = iv.mpf("0.5") * (s_iv ** 2)
        tau_iv = iv.mpf(1) - u_s
        tib = tau_iv ** ib
        xi_sc = (tau_iv ** (-iv.mpf("0.5") * ib)) * iv.sqrt(iv.mpf(1) - wy_iv * tib)
        if jb == 0:
            u_hi = iv.mpf("0.5") * (sb ** 2)
            wl_u = iv.mpf([1, (-iv.log(iv.mpf(1) - u_hi) / u_hi).b])
        else:
            wl_u = (-iv.log(tau_iv)) / u_s
        den_r = iv.mpf("0.5") * wl_u * iv.mpf([(ib * tib).a, ib.b])
        sing = iv.sqrt(((xi_sc + sq_om_y) * tib) / den_r)
        img = s_iv / iv.sqrt(xi_sc + sq_om_y)
        acc4 += pref_bc * (tau_iv ** (-iv.mpf("0.75") * ib)) * abs(sing - img) * (sb - sa)

    # 4. Piece C1 (eta = y*(1 + s^2), s in [0, 1]):
    for jb in range(n_b):
        sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
        s_iv = iv.mpf([sa.a, sb.b])
        u_s = s_iv ** 2
        eoy = iv.mpf(1) + u_s
        eoy_ib = eoy ** ib
        om_e = iv.mpf(1) - wy_iv * eoy_ib
        xi_sc = (eoy ** (-iv.mpf("0.5") * ib)) * iv.sqrt(om_e)
        if jb == 0:
            u_hi = sb ** 2
            wl_u = iv.mpf([iv.log(iv.mpf(1) + u_hi).a / u_hi.b, 1])
        else:
            wl_u = iv.log(eoy) / u_s
        den_q = wl_u * iv.mpf([(ib * (eoy ** (-ib))).a, ib.b])
        sing = 2 * iv.sqrt((sq_om_y + xi_sc) / den_q)
        img = (2 * s_iv) / iv.sqrt(sq_om_y + xi_sc)
        acc4 += pref_bc * (eoy ** (-iv.mpf("0.75") * ib)) * abs(sing - img) * (sb - sa)

    # 5. Piece C2 (sigma = y / eta in (0, 1/2], om_eta in [16/17, 1]):
    om_any = iv.mpf([iv.mpf(16) / 17, iv.mpf(1)])
    for jb in range(n_b):
        sa, sb = iv.mpf("0.5") * jb / n_b, iv.mpf("0.5") * (jb + 1) / n_b
        sig_iv = iv.mpf([sa.a, sb.b])
        xi_sc = (sig_iv ** (iv.mpf("0.5") * ib)) * iv.sqrt(om_any)
        sd, ss = iv.sqrt(sq_om_y - xi_sc), iv.sqrt(sq_om_y + xi_sc)
        kodd = (2 * xi_sc) / (sd * ss * (sd + ss))
        acc4 += pref_bc * (sig_iv ** (iv.mpf("0.75") * ib - iv.mpf(2))) * kodd * (sb - sa)

    return iv.mpf((w_fin + acc4 * a4_l1).b)


def _bound_u_far_y_box(y_iv: iv.mpf, a_panels: list[list[iv.mpf]], p_iv: iv.mpf,
                       edges: list[iv.mpf], gl68, C_hp: iv.mpf) -> iv.mpf:
    """
    Cancellation-free and y^(-ib)-free rigorous real-box enclosure of u(x(y_iv); a, p)
    for open y_iv subset (0, 1). Analytically factors out all powers of y^(+/- ib) in
    Pieces B, C1, and C2 so dyadic y-boxes never suffer interval dependency blow-up.
    """
    R = iv.mpf(17)
    beta = (p_iv - iv.mpf("0.5")) * iv.mpf("0.5")
    ib = iv.mpf(1) / beta
    y_ib = y_iv ** ib
    wy_iv = y_ib / R
    om_y = iv.mpf(1) - wy_iv
    sq_om_y = iv.sqrt(om_y)
    x_iv = iv.sqrt(R / y_ib - iv.mpf(1))
    xa = iv.mpf(x_iv.a)
    xb = iv.mpf(x_iv.b)
    tot = iv.mpf(0)

    n_fin = 16
    for m in range(4):
        am, bm = edges[m], edges[m + 1]
        hm = bm - am
        a_vec = a_panels[m]
        d_iv = iv.mpf([max((xa - bm).a, mp.mpf(0)), max((xb - bm).b, mp.mpf(0))])
        acc_m = iv.mpf(0)
        for jb in range(n_fin):
            wa, wb = iv.mpf(jb) / n_fin, iv.mpf(jb + 1) / n_fin
            w_iv = iv.mpf([wa.a, wb.b])
            w2 = w_iv ** 2
            xi_iv = bm - hm * w2
            ws_lo = (wa / iv.sqrt(d_iv.b + hm * (wa ** 2))).a
            ws_hi = (wb / iv.sqrt(d_iv.a + hm * (wb ** 2))).b
            w_over_sd = iv.mpf([max(ws_lo, mp.mpf(0)), ws_hi])
            sd = iv.sqrt(d_iv + hm * w2)
            ss = iv.sqrt(x_iv + xi_iv)
            gv = eval_cheb_clenshaw_iv(a_vec, iv.mpf(1) - 2 * w2)
            acc_m += (4 * hm * w_over_sd) * ((xi_iv ** 2) / (ss * (ss + sd))) * gv * (wb - wa)
        tot += (-C_hp / x_iv) * acc_m

    a4 = a_panels[4]
    prefA = -C_hp * (R ** (-beta)) / (2 * beta)
    pref_bc = prefA / sq_om_y

    n_b = 16
    # Piece A: eta = y * t, t in [0, 1/2]
    for jb in range(n_b):
        ta, tb = iv.mpf("0.5") * jb / n_b, iv.mpf("0.5") * (jb + 1) / n_b
        t_iv = iv.mpf([ta.a, tb.b])
        eta_iv = y_iv * t_iv
        om = iv.mpf(1) - wy_iv * (t_iv ** ib)
        r = (t_iv ** (ib * iv.mpf("0.5"))) * iv.sqrt(om_y / om)
        s1, s2 = iv.sqrt(1 - r), iv.sqrt(1 + r)
        diff = 2 / (s1 * s2 * (s1 + s2))
        gv = eval_cheb_clenshaw_iv(a4, 2 * eta_iv - iv.mpf(1))
        tot += prefA * y_iv * (om ** iv.mpf("-0.75")) * diff * gv * (tb - ta)

    # Piece B: eta = y * tau, tau = 1 - 0.5*s^2, s in [0, 1] (y^(-ib) factored out identically)
    for jb in range(n_b):
        sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
        s_iv = iv.mpf([sa.a, sb.b])
        u_s = iv.mpf("0.5") * (s_iv ** 2)
        tau_iv = iv.mpf(1) - u_s
        eta_iv = y_iv * tau_iv
        tib = tau_iv ** ib
        xi_sc = (tau_iv ** (-iv.mpf("0.5") * ib)) * iv.sqrt(iv.mpf(1) - wy_iv * tib)
        if jb == 0:
            u_hi = iv.mpf("0.5") * (sb ** 2)
            wl_u = iv.mpf([1, (-iv.log(1 - u_hi) / u_hi).b])
            den_r = iv.mpf("0.5") * wl_u * iv.mpf([(ib * tib).a, ib.b])
        else:
            den_r = iv.mpf("0.5") * (iv.mpf(1) - tib) / u_s
        sing = iv.sqrt(((xi_sc + sq_om_y) * tib) / den_r)
        img = s_iv / iv.sqrt(xi_sc + sq_om_y)
        gv = eval_cheb_clenshaw_iv(a4, 2 * eta_iv - iv.mpf(1))
        tot += (pref_bc * y_iv) * (tau_iv ** (-iv.mpf("0.75") * ib)) * (sing - img) * gv * (sb - sa)

    # Piece C1: [y, y_split] where y_split = min(1, 2 * y_iv.b), y^(-ib) factored out identically
    y_split = iv.mpf(min(mp.mpf(1), 2 * y_iv.b))
    h_cy = iv.mpf([max((y_split - y_iv).a, mp.mpf(0)), max((y_split - y_iv).b, mp.mpf(0))])
    if h_cy.b > 0:
        q_cy = h_cy / y_iv
        sq_qcy = iv.sqrt(q_cy)
        for jb in range(n_b):
            sa, sb = iv.mpf(jb) / n_b, iv.mpf(jb + 1) / n_b
            s_iv = iv.mpf([sa.a, sb.b])
            s2_iv = s_iv ** 2
            u_q = q_cy * s2_iv
            eoy = iv.mpf(1) + u_q
            eta_iv = iv.mpf([max((y_iv + h_cy * s2_iv).a, y_iv.a), min((y_iv + h_cy * s2_iv).b, y_split.b)])
            om_e = iv.mpf(1) - (eta_iv ** ib) / R
            xi_sc = (eoy ** (-iv.mpf("0.5") * ib)) * iv.sqrt(om_e)
            if float(u_q.a) == 0.0:
                u_hi = iv.mpf(u_q.b)
                wl_u = iv.mpf([(iv.log(1 + u_hi) / u_hi).a, 1]) if float(u_hi.b) > 0 else iv.mpf(1)
                den_q = wl_u * iv.mpf([(ib * (eoy ** (-ib))).a, ib.b])
            else:
                den_q = (iv.mpf(1) - (eoy ** (-ib))) / u_q
            sing = 2 * sq_qcy * iv.sqrt((sq_om_y + xi_sc) / den_q)
            img = (2 * q_cy * s_iv) / iv.sqrt(sq_om_y + xi_sc)
            gv = eval_cheb_clenshaw_iv(a4, 2 * eta_iv - iv.mpf(1))
            tot += (pref_bc * y_iv) * (eoy ** (-iv.mpf("0.75") * ib)) * (sing - img) * gv * (sb - sa)

    # Piece C2: [y_split, 1] when y_split < 1, using exact positive-power sigma = y / eta <= 1/2
    if y_split.a < 1:
        pts = [y_split]
        cur = float(y_split.b) * 2.0
        while cur < 0.98:
            pts.append(iv.mpf(cur))
            cur *= 2.0
        pts.append(iv.mpf(1))
        n_c2 = 8
        for ea, eb in zip(pts[:-1], pts[1:]):
            he = eb - ea
            for jb in range(n_c2):
                sub_a = ea + he * jb / n_c2
                sub_b = ea + he * (jb + 1) / n_c2
                eta_iv = iv.mpf([sub_a.a, sub_b.b])
                om_e = iv.mpf(1) - (eta_iv ** ib) / R
                sig_iv = y_iv / eta_iv
                xi_sc = (sig_iv ** (iv.mpf("0.5") * ib)) * iv.sqrt(om_e)
                sd_sc = iv.sqrt(sq_om_y - xi_sc)
                ss_sc = iv.sqrt(sq_om_y + xi_sc)
                kodd_sc = (2 * xi_sc) / (sd_sc * ss_sc * (sd_sc + ss_sc))
                gv = eval_cheb_clenshaw_iv(a4, 2 * eta_iv - iv.mpf(1))
                tot += pref_bc * (sig_iv ** (iv.mpf("0.75") * ib)) * kodd_sc * gv * (sub_b - sub_a)

    return tot


def _build_gl_spectral_int_matrix(xg: list[iv.mpf], wg: list[iv.mpf]):
    """
    Build exact Legendre spectral antiderivative matrices on [-1, 1]:
      S_left[m][j]  = int_{-1}^{x_m} ell_j(u) du,
      S_right[m][j] = int_{x_m}^{1}  ell_j(u) du,
    using Legendre polynomials P_r (0 <= r < n):
      c_r = ((2*r + 1)/2) * sum_j w_j f(x_j) P_r(x_j),
      int_{-1}^x P_0(u) du = x + 1,
      int_{-1}^x P_r(u) du = (P_{r+1}(x) - P_{r-1}(x)) / (2*r + 1)  for r >= 1.
    """
    n = len(xg)
    old_mp, old_iv = mp.dps, iv.dps
    extra = max(40, int(0.65 * n) + 20)
    mp.dps = old_iv + extra + 8
    iv.dps = old_iv + extra
    xg_hi = [iv.mpf([x.a, x.b]) for x in xg]
    wg_hi = [iv.mpf([w.a, w.b]) for w in wg]
    P_at_x = []
    for x in xg_hi:
        ps = [iv.mpf(1), x]
        for r in range(1, n):
            ps.append(((2 * r + 1) * x * ps[-1] - r * ps[-2]) / (r + 1))
        P_at_x.append(ps)  # length n + 1 (P_0 .. P_n)

    S_left = [[iv.mpf(0)] * n for _ in range(n)]
    S_right = [[iv.mpf(0)] * n for _ in range(n)]
    for m in range(n):
        xm = xg_hi[m]
        Pm = P_at_x[m]
        int_P_left = [xm + iv.mpf(1)]
        int_P_right = [iv.mpf(1) - xm]
        for r in range(1, n):
            ip = (Pm[r + 1] - Pm[r - 1]) / (2 * r + 1)
            int_P_left.append(ip)
            int_P_right.append(-ip)  # since int_{-1}^1 P_r(u) du == 0 for r >= 1!
        for j in range(n):
            Pj = P_at_x[j]
            wj = wg_hi[j]
            sl = iv.mpf(0)
            sr = iv.mpf(0)
            for r in range(n):
                coeff = iv.mpf(2 * r + 1) * iv.mpf("0.5") * wj * Pj[r]
                sl += coeff * int_P_left[r]
                sr += coeff * int_P_right[r]
            S_left[m][j] = sl
            S_right[m][j] = sr
    mp.dps, iv.dps = old_mp, old_iv
    return (
        [[iv.mpf([v.a, v.b]) for v in row] for row in S_left],
        [[iv.mpf([v.a, v.b]) for v in row] for row in S_right],
    )
