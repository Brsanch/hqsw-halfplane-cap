#!/usr/bin/env python3
"""
Localized C^3 Hermite Reference Profile z_ref and Certified Interval Enclosures of
Reference ODE Defects Delta_0..Delta_3 for HQSW alpha = 1/4 Part II Stage B.

Implements:
  1. Exact localized C^3 Hermite join z_ref in Q (panels 0..2) and Q + Q*kappa_17
     (panel 3, kappa_17 = 17^(-p_bar/2)) with m = (60, 28, 28, 44), m_L = 60:
       - H_{R,q}(t) = t^{m_q} * sum_{r=0}^3 c_{q,r} (t - 1)^r   (deg <= N_q)
       - H_{L,0}(t) = (-h_0 f_0'(0)) * t * (1 + m_L t + m_L(m_L+1)/2 t^2) * (1 - t)^{m_L}
     Guarantees exact f_ref in C^3[0, inf), f_ref'(0) = 0, H_0''(0) = H_0'''(0) = 0,
     and Theta_tilde_ref in C^3(R) with zero new Chebyshev modes.
  2. Exact ivp_ref builder compatible with analytic_iv_bounds.py (no disk reload).
  3. Certified outward-rounded mpmath.iv enclosures of Delta_0/x, Delta_1,
     Delta_1(x) - Delta_1(0) (weighted by x^{-1/2}, x^{-1}, x^{-3/2} on (0, 0.05]),
     Delta_2 (near/box/far), and Delta_3 (near/box/far), combining:
       - Degree-3 Taylor models with certified crude |Delta_4| on micro-collars at
         0 and both sides of the 4 joins {0.05, 0.25, 1.0, 4.0};
       - Chebyshev interpolation with complex Bernstein-ellipse remainders on all
         smooth interior subintervals of (0, X_c];
       - Lemma COL + Lemma FD (signed far decay) on the far collar [X_c, inf).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from check_q1_q4_a025 import dyadic_to_fraction
from hqsw_interval import hi, lo
from rigorous_part1_velocity import (
    bernstein_upper_half_boxes,
    c_pow,
    c_sqrt,
    gl_rem_from_M,
    iv_gl_certified,
)


# ---------------------------------------------------------------------------
# 1. Exact arithmetic in Q and Q(kappa_17) = Q + Q * kappa_17
# ---------------------------------------------------------------------------

class Q17:
    """Exact element a + b * kappa_17 with a, b in Fraction (linear in kappa_17)."""
    __slots__ = ("a", "b")

    def __init__(self, a: Fraction | int = 0, b: Fraction | int = 0):
        self.a = a if isinstance(a, Fraction) else Fraction(a)
        self.b = b if isinstance(b, Fraction) else Fraction(b)

    def __add__(self, o: Q17 | Fraction | int) -> Q17:
        if isinstance(o, Q17):
            return Q17(self.a + o.a, self.b + o.b)
        return Q17(self.a + o, self.b)

    def __radd__(self, o: Fraction | int) -> Q17:
        return Q17(self.a + o, self.b)

    def __sub__(self, o: Q17 | Fraction | int) -> Q17:
        if isinstance(o, Q17):
            return Q17(self.a - o.a, self.b - o.b)
        return Q17(self.a - o, self.b)

    def __rsub__(self, o: Fraction | int) -> Q17:
        return Q17(o - self.a, -self.b)

    def __neg__(self) -> Q17:
        return Q17(-self.a, -self.b)

    def scale(self, s: Fraction | int) -> Q17:
        sf = s if isinstance(s, Fraction) else Fraction(s)
        return Q17(self.a * sf, self.b * sf)

    def is_zero(self) -> bool:
        return self.a == 0 and self.b == 0

    def to_iv(self, kappa17_iv: iv.mpf) -> iv.mpf:
        av = iv.mpf(self.a.numerator) / self.a.denominator if self.a != 0 else iv.mpf(0)
        if self.b == 0:
            return av
        bv = iv.mpf(self.b.numerator) / self.b.denominator
        return av + bv * kappa17_iv


def _cheb_deriv_frac(c: list[Fraction]) -> list[Fraction]:
    """Derivative of sum_{k=0}^N c_k T_k(u) with respect to u in [-1, 1] in exact Fraction."""
    n = len(c) - 1
    if n <= 0:
        return [Fraction(0)]
    d = [Fraction(0)] * n
    d[n - 1] = Fraction(2 * n) * c[n]
    for k in range(n - 2, -1, -1):
        d[k] = (d[k + 2] if k + 2 < n else Fraction(0)) + Fraction(2 * (k + 1)) * c[k + 1]
    d[0] = d[0] / 2
    return d


def _cheb_eval_frac(c: list[Fraction], u: Fraction) -> Fraction:
    b1 = Fraction(0)
    b2 = Fraction(0)
    u2 = 2 * u
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + u2 * b1 - b2
        b2 = b1
        b1 = b0
    return c[0] + u * b1 - b2


def _cheb_deriv_q17(c: list[Q17]) -> list[Q17]:
    n = len(c) - 1
    if n <= 0:
        return [Q17(0, 0)]
    d = [Q17(0, 0)] * n
    d[n - 1] = c[n].scale(2 * n)
    for k in range(n - 2, -1, -1):
        nxt = d[k + 2] if k + 2 < n else Q17(0, 0)
        d[k] = nxt + c[k + 1].scale(2 * (k + 1))
    d[0] = d[0].scale(Fraction(1, 2))
    return d


def _cheb_eval_q17(c: list[Q17], u: Fraction) -> Q17:
    b1 = Q17(0, 0)
    b2 = Q17(0, 0)
    u2 = 2 * u
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + b1.scale(u2) - b2
        b2 = b1
        b1 = b0
    return c[0] + b1.scale(u) - b2


def _x_jets_fin_frac(c: list[Fraction], a_e: Fraction, b_e: Fraction, x: Fraction) -> list[Fraction]:
    h = b_e - a_e
    u = Fraction(2) * (x - a_e) / h - 1
    scale = Fraction(2) / h
    cc = list(c)
    out = []
    sc_pow = Fraction(1)
    for _ in range(4):
        out.append(_cheb_eval_frac(cc, u) * sc_pow)
        cc = _cheb_deriv_frac(cc)
        sc_pow *= scale
    return out


def _x_jets_fin_q17(c: list[Q17], a_e: Fraction, b_e: Fraction, x: Fraction) -> list[Q17]:
    h = b_e - a_e
    u = Fraction(2) * (x - a_e) / h - 1
    scale = Fraction(2) / h
    cc = list(c)
    out = []
    sc_pow = Fraction(1)
    for _ in range(4):
        out.append(_cheb_eval_q17(cc, u).scale(sc_pow))
        cc = _cheb_deriv_q17(cc)
        sc_pow *= scale
    return out


def _far_x4_jets_over_kappa17(c4: list[Fraction], p_bar: Fraction) -> list[Fraction]:
    """
    Exact rational vector [q_0, q_1, q_2, q_3] such that f_4^(j)(4) = kappa_17 * q_j,
    where f_4(x) = (1 + x^2)^(-p/2) * g_4(y(x)), y(x) = ((1 + x^2)/17)^(-beta),
    beta = (p - 1/2)/2, kappa_17 = 17^(-p/2).
    At x = 4: r = 1 + x^2 = 17, so r/17 = 1 and all derivatives are exact rationals.
    """
    beta = (p_bar - Fraction(1, 2)) / 2

    def j_mul(A, B):
        return (
            A[0] * B[0],
            A[1] * B[0] + A[0] * B[1],
            A[2] * B[0] + 2 * A[1] * B[1] + A[0] * B[2],
            A[3] * B[0] + 3 * A[2] * B[1] + 3 * A[1] * B[2] + A[0] * B[3],
        )

    def j_pow_at_one(a_jet, e: Fraction):
        # a_jet[0] == 1 exactly!
        assert a_jet[0] == 1
        f0 = Fraction(1)
        f1 = e
        f2 = e * (e - 1)
        f3 = e * (e - 1) * (e - 2)
        return (
            f0,
            f1 * a_jet[1],
            f2 * (a_jet[1] ** 2) + f1 * a_jet[2],
            f3 * (a_jet[1] ** 3) + 3 * f2 * a_jet[1] * a_jet[2] + f1 * a_jet[3],
        )

    # r(x)/17 at x = 4: (1, 8/17, 2/17, 0)
    r17 = (Fraction(1), Fraction(8, 17), Fraction(2, 17), Fraction(0))
    A_hat = j_pow_at_one(r17, -p_bar / 2)
    y_jet = j_pow_at_one(r17, -beta)

    # g_4(y) = sum c4[k] T_k(2y - 1), evaluated at y = 1 (u = 1)
    g_ders = []
    cc = list(c4)
    sc = Fraction(1)
    for _ in range(4):
        g_ders.append(_cheb_eval_frac(cc, Fraction(1)) * sc)
        cc = _cheb_deriv_frac(cc)
        sc *= 2
    g0, g1, g2, g3 = g_ders
    G_jet = (
        g0,
        g1 * y_jet[1],
        g2 * (y_jet[1] ** 2) + g1 * y_jet[2],
        g3 * (y_jet[1] ** 3) + 3 * g2 * y_jet[1] * y_jet[2] + g1 * y_jet[3],
    )
    return list(j_mul(A_hat, G_jet))


def _poly_t_to_shifted_cheb_frac(mon_coeffs: list[Fraction]) -> list[Fraction]:
    """
    Convert polynomial sum_{k=0}^d mon_coeffs[k] * t^k (t in [0, 1]) exactly to
    shifted Chebyshev basis sum_{j=0}^d c_j * T_j(2t - 1) in exact Fraction arithmetic.
    Uses t = (u + 1)/2 and the exact recurrence:
      t * T_0(u) = (1/2) T_0 + (1/2) T_1
      t * T_1(u) = (1/4) T_0 + (1/2) T_1 + (1/4) T_2
      t * T_j(u) = (1/4) T_{j-1} + (1/2) T_j + (1/4) T_{j+1}  (j >= 2).
    """
    d = len(mon_coeffs) - 1
    out = [Fraction(0)] * (d + 1)
    # Basis representation of t^k in T_j(u):
    cur = [Fraction(0)] * (d + 1)
    cur[0] = Fraction(1)
    for k in range(d + 1):
        mk = mon_coeffs[k]
        if mk != 0:
            for j in range(k + 1):
                if cur[j] != 0:
                    out[j] += mk * cur[j]
        if k < d:
            nxt = [Fraction(0)] * (d + 1)
            if cur[0] != 0:
                nxt[0] += cur[0] * Fraction(1, 2)
                nxt[1] += cur[0] * Fraction(1, 2)
            for j in range(1, k + 1):
                cj = cur[j]
                if cj != 0:
                    nxt[j - 1] += cj * Fraction(1, 4)
                    nxt[j] += cj * Fraction(1, 2)
                    nxt[j + 1] += cj * Fraction(1, 4)
            cur = nxt
    return out


def _solve_localized_right_coeffs_frac(J_scaled: list[Fraction], m_pow: int) -> list[Fraction]:
    """
    Solve for c_0..c_3 in H_R(t) = t^m * (c_0 + c_1*(t-1) + c_2*(t-1)^2 + c_3*(t-1)^3)
    satisfying H_R^(k)(1) = J_scaled[k] for k = 0..3.
    Lower-triangular system:
      J_scaled[k] = sum_{r=0}^k (k! / (k-r)!) * ff(m, k-r) * c_r.
    """
    c = [Fraction(0)] * 4
    fact = [1, 1, 2, 6]

    def ff(n: int, r: int) -> int:
        res = 1
        for i in range(r):
            res *= (n - i)
        return res

    for k in range(4):
        rhs = J_scaled[k]
        for r in range(k):
            coeff = Fraction(fact[k], fact[k - r]) * ff(m_pow, k - r)
            rhs -= coeff * c[r]
        c[k] = rhs / Fraction(fact[k])
    return c


def _expand_localized_right_monomial_frac(c: list[Fraction], m_pow: int) -> list[Fraction]:
    """Expand t^m * (c_0 + c_1*(t-1) + c_2*(t-1)^2 + c_3*(t-1)^3) in monomials t^k."""
    # (t-1)^0 = [1], (t-1)^1 = [-1, 1], (t-1)^2 = [1, -2, 1], (t-1)^3 = [-1, 3, -3, 1]
    p_shift = [
        c[0] - c[1] + c[2] - c[3],
        c[1] - 2 * c[2] + 3 * c[3],
        c[2] - 3 * c[3],
        c[3],
    ]
    out = [Fraction(0)] * (m_pow + 4)
    for r in range(4):
        out[m_pow + r] = p_shift[r]
    return out


def _expand_localized_origin_monomial_frac(neg_h_fp0: Fraction, m_L: int) -> list[Fraction]:
    """
    Expand H_{L,0}(t) = (-h_0 * f_0'(0)) * t * (1 + m_L*t + m_L*(m_L+1)/2 * t^2) * (1 - t)^m_L
    in exact monomials t^k. Satisfies H(0) = H''(0) = H'''(0) = 0, H'(0) = -h_0*f_0'(0),
    H^(j)(1) = 0 for j = 0..3 (m_L >= 4).
    """
    # (1 - t)^m_L = sum_{j=0}^{m_L} (-1)^j * binom(m_L, j) * t^j
    binom = [0] * (m_L + 1)
    binom[0] = 1
    for j in range(1, m_L + 1):
        binom[j] = binom[j - 1] * (m_L - j + 1) // j
    q_poly = [Fraction(1), Fraction(m_L), Fraction(m_L * (m_L + 1), 2)]
    out = [Fraction(0)] * (m_L + 4)
    for i, qi in enumerate(q_poly):
        for j in range(m_L + 1):
            sgn = -1 if (j % 2 == 1) else 1
            out[1 + i + j] += neg_h_fp0 * qi * Fraction(sgn * binom[j])
    return out


def build_localized_c3_zref(
    cap: dict,
    m_list: tuple[int, int, int, int] = (60, 28, 28, 44),
    m_L: int = 60,
    dps: int = 60,
) -> dict:
    """
    Construct the exact localized C^3 reference profile z_ref from a Part-I CAP dictionary.
    Panels 0, 1, 2, 4 are stored as exact Fraction Chebyshev vectors; Panel 3 is stored as
    exact Q17 (a + b * kappa_17) Chebyshev vectors. All C^3 join conditions and f_ref'(0) = 0
    are verified as EXACT algebraic identities (zero residual).
    """
    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = dps + 15
    iv.dps = dps

    edges_frac = [Fraction(int(n), int(d)) for n, d in cap["edges_frac"]]
    N_list = [int(n) for n in cap["N_list"]]
    z_bar_frac = [dyadic_to_fraction(t) for t in cap["z_bar_exact"]]

    off = 0
    a_bar_frac = []
    for Nm in N_list:
        a_bar_frac.append(z_bar_frac[off:off + Nm + 1])
        off += Nm + 1
    p_bar_frac = z_bar_frac[off]
    lam0_bar_frac = z_bar_frac[off + 1]
    assert off + 2 == len(z_bar_frac)

    # Check degree constraint: m_q + 3 <= N_q and m_L + 3 <= N_0 (zero new Chebyshev modes)
    for q in range(4):
        assert m_list[q] + 3 <= N_list[q], f"m_list[{q}]+3 > N_list[{q}]"
    assert m_L + 3 <= N_list[0], f"m_L+3 > N_list[0]"

    p_bar_iv = iv.mpf(p_bar_frac.numerator) / p_bar_frac.denominator
    lam0_bar_iv = iv.mpf(lam0_bar_frac.numerator) / lam0_bar_frac.denominator
    kappa17_iv = iv.mpf(17) ** (-p_bar_iv / 2)

    a_ref_panels: list = []  # Panels 0, 1, 2: list[Fraction]; Panel 3: list[Q17]; Panel 4: list[Fraction]
    h_cheb_panels: list = []
    l1_by_panel_iv: list[iv.mpf] = []
    jumps_float: list[list[float]] = []

    # Panels 0, 1, 2 (pure Fraction)
    for q in range(3):
        a_e, b_e = edges_frac[q], edges_frac[q + 1]
        h_e = b_e - a_e
        jl = _x_jets_fin_frac(a_bar_frac[q], a_e, b_e, b_e)
        jr = _x_jets_fin_frac(a_bar_frac[q + 1], edges_frac[q + 1], edges_frac[q + 2], b_e)
        J = [jr[k] - jl[k] for k in range(4)]
        jumps_float.append([float(v) for v in J])
        J_scaled = [(h_e ** k) * J[k] for k in range(4)]
        c_r = _solve_localized_right_coeffs_frac(J_scaled, m_list[q])
        mon = _expand_localized_right_monomial_frac(c_r, m_list[q])
        if q == 0:
            fp0 = _x_jets_fin_frac(a_bar_frac[0], a_e, b_e, a_e)[1]
            mon_l = _expand_localized_origin_monomial_frac(-h_e * fp0, m_L)
            deg_max = max(len(mon), len(mon_l))
            mon = [
                (mon[i] if i < len(mon) else Fraction(0)) + (mon_l[i] if i < len(mon_l) else Fraction(0))
                for i in range(deg_max)
            ]
        h_cs = _poly_t_to_shifted_cheb_frac(mon)
        assert len(h_cs) <= N_list[q] + 1
        h_pad = h_cs + [Fraction(0)] * (N_list[q] + 1 - len(h_cs))
        a_ref_q = [a_bar_frac[q][k] + h_pad[k] for k in range(N_list[q] + 1)]
        a_ref_panels.append(a_ref_q)
        h_cheb_panels.append(h_pad)
        l1_q = sum((abs(iv.mpf(v.numerator) / v.denominator) for v in h_pad if v != 0), iv.mpf(0))
        l1_by_panel_iv.append(l1_q)

    # Panel 3 (exact Q + Q * kappa_17)
    a3, b3 = edges_frac[3], edges_frac[4]
    h3 = b3 - a3
    jl3 = _x_jets_fin_frac(a_bar_frac[3], a3, b3, b3)
    jr4_k17 = _far_x4_jets_over_kappa17(a_bar_frac[4], p_bar_frac)
    # J3[k] = (-jl3[k]) + jr4_k17[k] * kappa_17
    J3_a = [-jl3[k] for k in range(4)]
    J3_b = [jr4_k17[k] for k in range(4)]
    jumps_float.append([float(iv.mpf(J3_a[k].numerator) / J3_a[k].denominator + (iv.mpf(J3_b[k].numerator) / J3_b[k].denominator) * kappa17_iv).mid if False else hi(abs(Q17(J3_a[k], J3_b[k]).to_iv(kappa17_iv))) for k in range(4)])

    c3_a = _solve_localized_right_coeffs_frac([(h3 ** k) * J3_a[k] for k in range(4)], m_list[3])
    c3_b = _solve_localized_right_coeffs_frac([(h3 ** k) * J3_b[k] for k in range(4)], m_list[3])
    h3_a = _poly_t_to_shifted_cheb_frac(_expand_localized_right_monomial_frac(c3_a, m_list[3]))
    h3_b = _poly_t_to_shifted_cheb_frac(_expand_localized_right_monomial_frac(c3_b, m_list[3]))
    assert len(h3_a) <= N_list[3] + 1 and len(h3_b) <= N_list[3] + 1
    h3_pad = [
        Q17(h3_a[k] if k < len(h3_a) else Fraction(0), h3_b[k] if k < len(h3_b) else Fraction(0))
        for k in range(N_list[3] + 1)
    ]
    a_ref_3 = [Q17(a_bar_frac[3][k], 0) + h3_pad[k] for k in range(N_list[3] + 1)]
    a_ref_panels.append(a_ref_3)
    h_cheb_panels.append(h3_pad)
    l1_3 = sum((abs(v.to_iv(kappa17_iv)) for v in h3_pad), iv.mpf(0))
    l1_by_panel_iv.append(l1_3)

    # Panel 4 unchanged
    a_ref_panels.append(list(a_bar_frac[4]))
    h_cheb_panels.append([Fraction(0)] * (N_list[4] + 1))

    # --- EXACT ALGEBRAIC VERIFICATION OF C^3 CONTINUITY AND ORIGIN PARITY ---
    j0_orig = _x_jets_fin_frac(a_bar_frac[0], edges_frac[0], edges_frac[1], edges_frac[0])
    j0_ref = _x_jets_fin_frac(a_ref_panels[0], edges_frac[0], edges_frac[1], edges_frac[0])
    assert j0_ref[1] == 0, f"Exact f_ref'(0) != 0: {j0_ref[1]}"
    assert j0_ref[0] == j0_orig[0], "f_ref(0) shifted"
    assert j0_ref[2] == j0_orig[2], "H_0''(0) != 0"
    assert j0_ref[3] == j0_orig[3], "H_0'''(0) != 0"

    for q in range(2):
        jl = _x_jets_fin_frac(a_ref_panels[q], edges_frac[q], edges_frac[q + 1], edges_frac[q + 1])
        jr = _x_jets_fin_frac(a_ref_panels[q + 1], edges_frac[q + 1], edges_frac[q + 2], edges_frac[q + 1])
        for k in range(4):
            assert jl[k] == jr[k], f"Exact C^{k} join mismatch at x_{q+1}"

    # Join at x_3 = 1 (panel 2 Fraction vs panel 3 Q17)
    jl2 = _x_jets_fin_frac(a_ref_panels[2], edges_frac[2], edges_frac[3], edges_frac[3])
    jr3 = _x_jets_fin_q17(a_ref_panels[3], edges_frac[3], edges_frac[4], edges_frac[3])
    for k in range(4):
        assert (jr3[k] - jl2[k]).is_zero(), f"Exact C^{k} join mismatch at x_3=1"

    # Join at x_4 = 4 (panel 3 Q17 vs panel 4 kappa_17 * jr4_k17)
    jl3_ref = _x_jets_fin_q17(a_ref_panels[3], edges_frac[3], edges_frac[4], edges_frac[4])
    for k in range(4):
        assert (jl3_ref[k] - Q17(0, jr4_k17[k])).is_zero(), f"Exact C^{k} join mismatch at x_4=4"

    delta_join_l1_iv = sum(l1_by_panel_iv, iv.mpf(0))

    # Build 60-digit iv Chebyshev vectors for all 5 panels
    a_ref_iv = []
    for q in range(5):
        if q == 3:
            a_ref_iv.append([v.to_iv(kappa17_iv) for v in a_ref_panels[3]])
        else:
            a_ref_iv.append([iv.mpf(v.numerator) / v.denominator for v in a_ref_panels[q]])

    mp.dps, iv.dps = old_mp, old_iv
    return {
        "m_list": list(m_list),
        "m_L": int(m_L),
        "edges_frac": edges_frac,
        "N_list": N_list,
        "p_bar_frac": p_bar_frac,
        "lam0_bar_frac": lam0_bar_frac,
        "kappa17_iv": kappa17_iv,
        "a_ref_exact": a_ref_panels,
        "a_ref_iv": a_ref_iv,
        "l1_by_panel_iv": l1_by_panel_iv,
        "l1_by_panel_ub": [hi(v) for v in l1_by_panel_iv],
        "delta_join_l1_iv": delta_join_l1_iv,
        "delta_join_l1_ub": hi(delta_join_l1_iv),
        "jumps_ub": jumps_float,
    }


def build_ivp_from_zref(
    cap: dict,
    zref: dict,
    cap_sha256: str = "",
    prof_sha256: str = "",
    dps: int = 40,
) -> dict:
    """
    Build an analytic_iv_bounds-compatible ivp dictionary directly from the localized C^3
    reference z_ref (never reloads from disk). Certified parameter balls come from cap,
    and r_ref_iv = r_lo_iv + delta_join_l1_iv encloses ||z* - z_ref||_1.
    """
    import analytic_iv_bounds as aib

    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = dps + 15
    iv.dps = dps

    edges_iv = [iv.mpf(e.numerator) / e.denominator for e in zref["edges_frac"]]
    N_list = list(zref["N_list"])
    p_bar_iv = iv.mpf(zref["p_bar_frac"].numerator) / zref["p_bar_frac"].denominator
    lam0_bar_iv = iv.mpf(zref["lam0_bar_frac"].numerator) / zref["lam0_bar_frac"].denominator
    kappa17_iv = iv.mpf(17) ** (-p_bar_iv / 2)

    d_panels_iv = []
    for q in range(5):
        if q == 3:
            c0 = [v.to_iv(kappa17_iv) for v in zref["a_ref_exact"][3]]
        else:
            c0 = [iv.mpf(v.numerator) / v.denominator for v in zref["a_ref_exact"][q]]
        dc = [c0]
        for _ in range(7):
            dc.append(aib._cheb_deriv_coeffs_01_iv(dc[-1]))
        d_panels_iv.append(dc)

    p_iv = aib.decode_exact_iv(cap["certified_parameters"]["p"])
    beta_inf_iv = aib.decode_exact_iv(cap["certified_parameters"]["beta_inf"])
    lam0_iv = aib.decode_exact_iv(cap["certified_parameters"]["lam0"])
    tcl_iv = aib.decode_exact_iv(cap["certified_parameters"]["tilde_c_l"])
    tct_iv = aib.decode_exact_iv(cap["certified_parameters"]["tilde_c_theta"])

    C_hp_iv = 4*iv.gamma(iv.mpf("1.25"))/(iv.sqrt(2)*iv.pi*iv.gamma(iv.mpf("0.75")))
    pref_iv = -tct_iv * lam0_iv * C_hp_iv
    bw_iv = iv.mpf(31) / iv.mpf(25)
    R_far_iv = iv.mpf(1) + edges_iv[-1] ** 2  # exact 17

    r_lo_iv = aib.decode_exact_iv(cap["radii_check"]["r_lo"])
    r_ref_iv = iv.mpf([0, (iv.mpf(r_lo_iv.b) + iv.mpf(zref["delta_join_l1_iv"].b)).b])

    # Midpoint-parameter (z_ref) exact scalars for point/box evaluation of f_ref, Theta_ref, v_ref
    b_bar_iv = (p_bar_iv - iv.mpf("0.5")) / 2
    tcl_bar_iv = iv.mpf(1) / (2 * b_bar_iv)
    tct_bar_iv = tcl_bar_iv * (1 - p_bar_iv)
    pref_bar_iv = -tct_bar_iv * lam0_bar_iv * C_hp_iv

    mp.dps, iv.dps = old_mp, old_iv
    return {
        "a025_sha256": cap_sha256,
        "prof_sha256": prof_sha256,
        "a025_cert": cap,
        "zref": zref,
        "is_c3_zref": True,
        "edges_iv": edges_iv,
        "N_list": N_list,
        "d_panels_iv": d_panels_iv,
        "R_far_iv": R_far_iv,
        "p_iv": p_iv,
        "beta_inf_iv": beta_inf_iv,
        "lam0_iv": lam0_iv,
        "tcl_iv": tcl_iv,
        "tct_iv": tct_iv,
        "p_bar_iv": p_bar_iv,
        "beta_bar_iv": b_bar_iv,
        "lam0_bar_iv": lam0_bar_iv,
        "tcl_bar_iv": tcl_bar_iv,
        "tct_bar_iv": tct_bar_iv,
        "C_hp_iv": C_hp_iv,
        "pref_iv": pref_iv,
        "pref_bar_iv": pref_bar_iv,
        "bw_iv": bw_iv,
        "r_lo_iv": iv.mpf(hi(r_lo_iv)),
        "r_ref_iv": iv.mpf(hi(r_ref_iv)),
        "delta_join_l1_ub": zref["delta_join_l1_ub"],
    }


def make_zref_float64_profile(zref: dict) -> dict:
    """Build a float64 profile dictionary matching certify_part2_continuum_morse0's schema from z_ref."""
    import numpy as np

    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = 50
    iv.dps = 40
    edges = np.array([float(e) for e in zref["edges_frac"]], dtype=np.float64)
    p_val = float(zref["p_bar_frac"])
    lam0 = float(zref["lam0_bar_frac"])
    beta = 0.5 * (p_val - 0.5)
    tcl = 1.0 / (2.0 * beta)
    tct = tcl * (1.0 - p_val)
    kappa17_iv = iv.mpf(17) ** (-(iv.mpf(zref["p_bar_frac"].numerator) / zref["p_bar_frac"].denominator) / 2)

    def _cheb_d_f64(c):
        n = len(c) - 1
        d = np.zeros(n + 1, dtype=np.float64)
        if n >= 1:
            d[n - 1] = 2.0 * n * c[n]
        for k in range(n - 2, -1, -1):
            d[k] = d[k + 2] + 2.0 * (k + 1) * c[k + 1]
        d[0] *= 0.5
        return 2.0 * d

    d_panels = []
    for q in range(5):
        if q == 3:
            c0 = np.array([float(v.to_iv(kappa17_iv).mid) for v in zref["a_ref_exact"][3]], dtype=np.float64)
        else:
            c0 = np.array([float(v) for v in zref["a_ref_exact"][q]], dtype=np.float64)
        dc = [c0]
        for _ in range(5):
            dc.append(_cheb_d_f64(dc[-1]))
        d_panels.append(dc)

    c0_mp = mp.power(2, mp.mpf("-0.5")) * mp.gamma(mp.mpf("1.25")) / (mp.pi * mp.gamma(mp.mpf("0.75")))
    C_hp = float(4 * c0_mp)
    mp.dps, iv.dps = old_mp, old_iv
    return {
        "edges": edges,
        "N_list": list(zref["N_list"]),
        "d_panels": d_panels,
        "p": p_val,
        "beta_inf": beta,
        "lam0": lam0,
        "tcl": tcl,
        "tct": tct,
        "C_hp": C_hp,
        "pref": -tct * lam0 * C_hp,
        "R_far": 17.0,
    }


# ---------------------------------------------------------------------------
# 2. Certified Outward-Rounded Interval Enclosures of Delta_0 .. Delta_3
# ---------------------------------------------------------------------------

def _iv_cheb_eval(c: list[iv.mpf], u):
    b1 = iv.mpc(0) if isinstance(u, iv.mpc) else iv.mpf(0)
    b2 = b1
    u2 = 2 * u
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + u2 * b1 - b2
        b2 = b1
        b1 = b0
    return c[0] + u * b1 - b2


def _iv_cheb_l1(c: list[iv.mpf]) -> iv.mpf:
    return sum((abs(v) for v in c), iv.mpf(0))


def _iv_jet_mul(A: tuple, B: tuple) -> tuple:
    n = len(A)
    # Binomial table up to order 4
    binom = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1))
    out = []
    for k in range(n):
        s = A[0] * B[k]
        for j in range(1, k + 1):
            s = s + binom[k][j] * A[j] * B[k - j]
        out.append(s)
    return tuple(out)


def _iv_jet_pow(a: tuple, e: iv.mpf) -> tuple:
    """Up to 4-jet (order 0..4) of a(x)^e for real iv.mpf or complex iv.mpc."""
    u0 = a[0]
    is_c = isinstance(u0, iv.mpc)
    pow_fn = (lambda z, p: c_pow(z, p)) if is_c else (lambda z, p: z ** p)
    f0 = pow_fn(u0, e)
    f1 = e * pow_fn(u0, e - 1)
    f2 = e * (e - 1) * pow_fn(u0, e - 2)
    f3 = e * (e - 1) * (e - 2) * pow_fn(u0, e - 3)
    res0 = f0
    res1 = f1 * a[1]
    res2 = f2 * (a[1] ** 2) + f1 * a[2]
    res3 = f3 * (a[1] ** 3) + 3 * f2 * a[1] * a[2] + f1 * a[3]
    if len(a) == 4:
        return (res0, res1, res2, res3)
    f4 = e * (e - 1) * (e - 2) * (e - 3) * pow_fn(u0, e - 4)
    res4 = (
        f4 * (a[1] ** 4)
        + 6 * f3 * (a[1] ** 2) * a[2]
        + f2 * (3 * (a[2] ** 2) + 4 * a[1] * a[3])
        + f1 * a[4]
    )
    return (res0, res1, res2, res3, res4)


def _iv_jet_compose_g(g_ders: list, y_jet: tuple) -> tuple:
    """Compose g(y) (derivatives g^(0..n)(y0)) with y_jet (order 0..3 or 0..4)."""
    g0, g1, g2, g3 = g_ders[0], g_ders[1], g_ders[2], g_ders[3]
    r0 = g0
    r1 = g1 * y_jet[1]
    r2 = g2 * (y_jet[1] ** 2) + g1 * y_jet[2]
    r3 = g3 * (y_jet[1] ** 3) + 3 * g2 * y_jet[1] * y_jet[2] + g1 * y_jet[3]
    if len(y_jet) == 4:
        return (r0, r1, r2, r3)
    g4 = g_ders[4]
    r4 = (
        g4 * (y_jet[1] ** 4)
        + 6 * g3 * (y_jet[1] ** 2) * y_jet[2]
        + g2 * (3 * (y_jet[2] ** 2) + 4 * y_jet[1] * y_jet[3])
        + g1 * y_jet[4]
    )
    return (r0, r1, r2, r3, r4)


def _iv_vref_jets_from_th(th: tuple, tct: iv.mpf) -> tuple:
    """
    Compute (v0, v1, v2, v3) [or + v4 if len(th) == 6] for v_ref = tct * th0 / th1
    from th = (th0, th1, th2, th3, th4[, th5]).
    """
    th0, th1, th2, th3, th4 = th[0], th[1], th[2], th[3], th[4]
    inv1 = 1 / th1
    # r = th0 / th1 satisfies th1 * r = th0:
    # r'   = (th1 - th2*r) / th1 = 1 - th2*r/th1
    # r''  = (th2 - 2*th2*r' - th3*r) / th1
    # r''' = (th3 - 3*th2*r'' - 3*th3*r' - th4*r) / th1
    r0 = th0 * inv1
    r1 = (th1 - th2 * r0) * inv1
    r2 = (th2 - 2 * th2 * r1 - th3 * r0) * inv1
    r3 = (th3 - 3 * th2 * r2 - 3 * th3 * r1 - th4 * r0) * inv1
    if len(th) == 5:
        return (tct * r0, tct * r1, tct * r2, tct * r3)
    th5 = th[5]
    r4 = (th4 - 4 * th2 * r3 - 6 * th3 * r2 - 4 * th4 * r1 - th5 * r0) * inv1
    return (tct * r0, tct * r1, tct * r2, tct * r3, tct * r4)


_DCT_COS_CACHE: dict[tuple[int, int], list[list[iv.mpf]]] = {}


def _dct_cheb_lobatto_iv(vals: list[iv.mpf]) -> list[iv.mpf]:
    """Exact Chebyshev-Lobatto DCT on n+1 nodes u_j = cos(pi * j / n), j = 0..n (descending u)."""
    n = len(vals) - 1
    key = (n, iv.dps)
    cos_tab = _DCT_COS_CACHE.get(key)
    if cos_tab is None:
        # cos(pi * m / n) is periodic with period 2n
        c_mod = [iv.cos(iv.pi * m / n) for m in range(2 * n)]
        cos_tab = [[c_mod[(k * j) % (2 * n)] for j in range(n + 1)] for k in range(n + 1)]
        _DCT_COS_CACHE[key] = cos_tab
    half_iv = iv.mpf("0.5")
    out = []
    for k in range(n + 1):
        fac = (iv.mpf(1) / n) if (k == 0 or k == n) else (iv.mpf(2) / n)
        row = cos_tab[k]
        s = half_iv * vals[0] * row[0] + half_iv * vals[n] * row[n]
        for j in range(1, n):
            s += vals[j] * row[j]
        out.append(fac * s)
    return out


def _jouk_iv_ub(u_box):
    """Upper radius of a Bernstein ellipse containing a complex rectangle.

    The sum of the two focal distances is convex and even in each
    coordinate, so its maximum occurs at the largest absolute real
    and imaginary coordinates. Enclose both distances at that corner.
    """
    z = iv.mpc(abs(u_box.real).b,abs(u_box.imag).b)
    a = iv.mpf(((abs(z-1)+abs(z+1))/2).b)
    if a.a<1:
        raise ArithmeticError("invalid focal distance")
    return iv.mpf((a+iv.sqrt((a-1)*(a+1))).b)


def _self_ellipse_radius(zc,left,right):
    # Normalization maps the real endpoints to -1 and 1. The filled
    # ellipse is convex, so it contains both quadratic substitution
    # paths, including all paths for the panel-zero FTC at w in [0,z].
    return _jouk_iv_ub(2*(zc-left)/(right-left)-1)


def certify_reference_deltas_iv(
    zref: dict,
    ivp_ref: dict,
    sub_boxes_lr: list[tuple[int, iv.mpf, iv.mpf]] | None = None,
    X_T: float = 100.0,
    q0_str: str = "0.39",
    dps: int = 24,
    verbose: bool = True,
) -> dict:
    """
    Rigorous outward-rounded mpmath.iv certification of ALL reference ODE defects
    Delta_k = v_nl^(k)[Theta_ref] - v_ref^(k) (k = 0..3) across ALL x in (0, inf):
      - D0_ox        >= sup_{(0, inf)} |Delta_0(x) / x|
      - D1           >= sup_{(0, inf)} |Delta_1(x)|
      - D1_0         >= |Delta_1(0)|
      - D1d_05       >= sup_{(0, 0.05]} x^{-1/2} |Delta_1(x) - Delta_1(0)|
      - D1d_10       >= sup_{(0, 0.05]} x^{-1}   |Delta_1(x) - Delta_1(0)|
      - D1d_15       >= sup_{(0, 0.05]} x^{-3/2} |Delta_1(x) - Delta_1(0)|
      - D2_near_x34  >= sup_{(0, 0.05]} x^{-3/4} |Delta_2(x)|
      - D2_mid       >= sup_{[0.05, X_T]} |Delta_2(x)|
      - D2_far_w     >= sup_{[X_T, inf)} x^{0.5 + 2*q0} |Delta_2(x)|
      - D3_near_x12  >= sup_{(0, 0.05]} x^{1/2} |Delta_3(x)|
      - D3_mid       >= sup_{[0.05, X_T]} |Delta_3(x)|
      - D3_far_w     >= sup_{[X_T, inf)} x^{1.5 + 2*q0} |Delta_3(x)|
    """
    t0 = time.time()
    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = dps + 14
    iv.dps = dps

    edges = [iv.mpf(e.numerator) / e.denominator for e in zref["edges_frac"]]
    N_list = list(zref["N_list"])
    p_bar = iv.mpf(zref["p_bar_frac"].numerator) / zref["p_bar_frac"].denominator
    lam0_bar = iv.mpf(zref["lam0_bar_frac"].numerator) / zref["lam0_bar_frac"].denominator
    beta = (p_bar - iv.mpf("0.5")) / 2
    ib = iv.mpf(1) / beta
    tcl = iv.mpf(1) / (2 * beta)
    tct = tcl * (1 - p_bar)
    tl_bar = tct * lam0_bar
    R = iv.mpf(17)
    q0 = iv.mpf(q0_str)

    C_hp = 4*iv.gamma(iv.mpf("1.25"))/(iv.sqrt(2)*iv.pi*iv.gamma(iv.mpf("0.75")))

    # Derivative tables in x-scaling for panels 0..3 and y-scaling for panel 4
    d_pan = []
    for q in range(4):
        h_e = edges[q + 1] - edges[q]
        sc = iv.mpf(1) / h_e
        dc = []
        for j in range(6):
            dc.append([iv.mpf([v.a, v.b]) * (sc ** j) for v in ivp_ref["d_panels_iv"][q][j]])
        d_pan.append(dc)
    g4_d = [[iv.mpf([v.a, v.b]) for v in ivp_ref["d_panels_iv"][4][j]] for j in range(6)]
    g4_l1 = [_iv_cheb_l1(g4_d[j]) for j in range(6)]

    # Certified Gauss-Legendre rules:
    # - Per-panel exact singular rules: 2*n - 1 >= 2*(N_q + 1) (zero truncation error on singular finite panels!)
    # - GL-32/48/56 for smooth partner and y_far / y subintervals (with certified Bernstein remainders!)
    gl66 = iv_gl_certified(66, dps=dps)
    gl56 = iv_gl_certified(56, dps=dps)
    gl50 = iv_gl_certified(50, dps=dps)
    gl48 = iv_gl_certified(48, dps=dps)
    gl34 = iv_gl_certified(34, dps=dps)
    gl32 = iv_gl_certified(32, dps=dps)
    gl24 = iv_gl_certified(24, dps=dps)
    gl_cache = {24: gl24, 32: gl32, 34: gl34, 48: gl48, 50: gl50, 56: gl56, 66: gl66}

    def _get_gl(n_pts: int):
        if n_pts not in gl_cache:
            gl_cache[n_pts] = iv_gl_certified(n_pts, dps=dps)
        return gl_cache[n_pts]

    gl_sing_by_q = [_get_gl(max(18, N_list[q] + 2)) for q in range(4)]

    def _cheb_bound_jouk(cs: list[iv.mpf], J_ub: iv.mpf) -> iv.mpf:
        s = iv.mpf(0)
        Jp = iv.mpf(1)
        for v in cs:
            s += abs(v) * Jp
            Jp = Jp * J_ub
        return s

    def eval_f_jets_fin(q: int, x, order: int = 4):
        a_e, b_e = edges[q], edges[q + 1]
        u = 2 * (x - a_e) / (b_e - a_e) - 1
        if not isinstance(u, iv.mpc):
            # Single-pass Chebyshev basis T_0..T_N on real u in [-1, 1] (3x faster than 4 separate Clenshaws!)
            n_max = len(d_pan[q][0]) - 1
            T = [iv.mpf(1), u]
            u2 = 2 * u
            for _ in range(2, n_max + 1):
                T.append(u2 * T[-1] - T[-2])
            out = []
            for j in range(order + 1):
                cs = d_pan[q][j]
                s = iv.mpf(0)
                for k_i in range(len(cs)):
                    s += cs[k_i] * T[k_i]
                out.append(s)
            return tuple(out)
        # Complex box: zero-wrapping centred-form Taylor-1 evaluation with Joukowski derivative bound!
        if u.real.b > u.real.a or u.imag.b > u.imag.a:
            x_m = iv.mpc(x.real.mid, x.imag.mid)
            u_m = 2 * (x_m - a_e) / (b_e - a_e) - 1
            dx_ub = abs(x - x_m).b
            J_ub = _jouk_iv_ub(u)
            out = []
            for j in range(order + 1):
                p0 = _iv_cheb_eval(d_pan[q][j], u_m)
                M1 = _cheb_bound_jouk(d_pan[q][j + 1], J_ub)
                pad = (iv.mpf(dx_ub) * M1).b
                out.append(p0 + iv.mpc(iv.mpf([-pad, pad]), iv.mpf([-pad, pad])))
            return tuple(out)
        return tuple(_iv_cheb_eval(d_pan[q][j], u) for j in range(order + 1))

    def eval_f_jets_far_from_y(y_val, x_val, order: int = 4):
        """Evaluate f_4^(0..order)(x) at real or complex (y, x) with r = 1 + x^2 = 17 * y^(-1/beta)."""
        is_c = isinstance(y_val, iv.mpc) or isinstance(x_val, iv.mpc)
        z0 = iv.mpc(0) if is_c else iv.mpf(0)
        z2 = iv.mpc(2) if is_c else iv.mpf(2)
        r = R * (c_pow(y_val, -ib) if is_c else (y_val ** (-ib)))
        r_jet = (r, 2 * x_val, z2, z0, z0)[:order + 1]
        A_jet = _iv_jet_pow(r_jet, -p_bar / 2)
        r17_jet = tuple(v / R for v in r_jet)
        y_jet = _iv_jet_pow(r17_jet, -beta)
        u = 2 * y_val - 1
        if isinstance(u, iv.mpc) and (u.real.b > u.real.a or u.imag.b > u.imag.a):
            y_m = iv.mpc(y_val.real.mid, y_val.imag.mid)
            u_m = 2 * y_m - 1
            dy_ub = abs(y_val - y_m).b
            J_ub = _jouk_iv_ub(u)
            g_ders = []
            for j in range(order + 1):
                p0 = _iv_cheb_eval(g4_d[j], u_m)
                M1 = _cheb_bound_jouk(g4_d[j + 1], J_ub)
                pad = (iv.mpf(dy_ub) * M1).b
                g_ders.append(p0 + iv.mpc(iv.mpf([-pad, pad]), iv.mpf([-pad, pad])))
        else:
            g_ders = [_iv_cheb_eval(g4_d[j], u) for j in range(order + 1)]
        G_jet = _iv_jet_compose_g(g_ders, y_jet)
        return _iv_jet_mul(A_jet, G_jet)

    def eval_f_jets_far_x(x_val, order: int = 4):
        is_c = isinstance(x_val, iv.mpc)
        r = 1 + x_val * x_val
        y_val = c_pow(r / R, -beta) if is_c else ((r / R) ** (-beta))
        return eval_f_jets_far_from_y(y_val, x_val, order=order)

    def eval_th_jets_panel(q: int, x_val, y_val=None, order: int = 4):
        """Return (th0, th1, ..., th_{order}) for Theta = x * f on panel q (0..4)."""
        f_j = eval_f_jets_fin(q, x_val, order=order) if q < 4 else (
            eval_f_jets_far_from_y(y_val, x_val, order=order) if y_val is not None else eval_f_jets_far_x(x_val, order=order)
        )
        out = [x_val * f_j[0]]
        for k in range(1, order + 1):
            out.append(k * f_j[k - 1] + x_val * f_j[k])
        return tuple(out)

    # ------------------------------------------------------------------
    # Global certified polynomial & far-panel envelopes on |Theta_ref^(k)| (k = 0..4)
    # ------------------------------------------------------------------
    # Finite panels: exact Chebyshev l1 bounds for |Theta_ref^(k)| (k = 0..4) on [x_q, x_{q+1}]
    # (l1(f^4) is already <= 402 on Panel 0, 296 on Panel 1, 129 on Panel 2, 1.4 on Panel 3!)
    fin_th_sup = []  # fin_th_sup[q][k] >= sup_{[x_q, x_{q+1}]} |Theta_ref^(k)| for k = 0..4
    fin_f_l1 = []    # fin_f_l1[q][j] >= sup_{[x_q, x_{q+1}]} |f_ref^(j)| for j = 0..5
    for q in range(4):
        b_e = edges[q + 1]
        fl = [_iv_cheb_l1(d_pan[q][j]) for j in range(6)]
        fin_f_l1.append(fl)
        s_q = [b_e * fl[0]]
        for k in range(1, 5):
            s_q.append(k * fl[k - 1] + b_e * fl[k])
        fin_th_sup.append(s_q)

    # Far panel (x >= 4, y in [0, 1]): exact explicit scaling envelopes |Theta_ref^(k)(x)| <= C_th_far[k] * (1+x^2)^((1-p-k)/2)
    # Using exact derivatives of r^(-p/2) and y = (r/17)^(-beta) with |x|/sqrt(r) <= 1, 1/r <= 1/17:
    #   r_1 = 2x/r  => |r_1| <= 2 / sqrt(r)
    #   r_2 = 2/r   => |r_2| <= 2 / r <= (2/sqrt(17)) / sqrt(r)^2
    # Express each jet entry scaled by r^{j/2}:
    #   a_hat = (1, 2, 2, 0, 0) bounds r^(j/2) * |r^(j) / r|
    r_inv_half_max = iv.mpf(1) / iv.sqrt(R)
    # Tight certified upper bounds on r^(j/2) * |d^j/dx^j (r^(-p/2))| / r^(-p/2):
    # Let u = x/sqrt(r) in [4/sqrt(17), 1], s = 1/sqrt(r) in (0, 1/sqrt(17)].
    # Exact formulas via jet with |r'/r| <= 2*s, |r''/r| <= 2*s^2:
    #   |A'|/A   <= p * s
    #   |A''|/A  <= (p*(p+2) + p) * s^2 = p*(p+3) * s^2   [actually exact: A''/A = p*((p+2)*u^2 - 1)*s^2 => <= p*(p+1)*s^2 + p*s^2]
    # More simply, evaluate nonnegative majorant jet with a_maj = (1, 2, 2, 0, 0) in s-scaled units!
    def _far_theta_env_consts():
        # For y = (r/17)^(-beta): |y^(j)| <= Y_c[j] * y * r^(-j/2)
        # Compute Y_c[0..4] by bounding |Faa di Bruno| terms with |r'/r| <= 2*r^(-1/2), |r''/r| <= 2*r^(-1):
        b1 = beta
        b2 = beta * (beta + 1)
        b3 = beta * (beta + 1) * (beta + 2)
        b4 = beta * (beta + 1) * (beta + 2) * (beta + 3)
        b5 = beta * (beta + 1) * (beta + 2) * (beta + 3) * (beta + 4)
        # Derivatives of r^(-beta) / r^(-beta) in units of r^(-j/2):
        # d1 = -2*b*u -> <= 2*b
        # d2 = 4*b2*u^2 - 2*b -> <= 4*b2 + 2*b
        # d3 = -8*b3*u^3 + 12*b2*u -> <= 8*b3 + 12*b2
        # d4 = 16*b4*u^4 - 48*b3*u^2 + 12*b2 -> <= 16*b4 + 48*b3 + 12*b2
        # d5 = -32*b5*u^5 + 160*b4*u^3 - 120*b3*u -> <= 32*b5 + 160*b4 + 120*b3
        Y_c = (
            iv.mpf(1), 2 * b1, 4 * b2 + 2 * b1, 8 * b3 + 12 * b2,
            16 * b4 + 48 * b3 + 12 * b2, 32 * b5 + 160 * b4 + 120 * b3,
        )
        # Derivatives of A = r^(-p/2) / r^(-p/2) in units of r^(-j/2):
        ph = p_bar / 2
        p1 = ph
        p2 = ph * (ph + 1)
        p3 = ph * (ph + 1) * (ph + 2)
        p4 = ph * (ph + 1) * (ph + 2) * (ph + 3)
        p5 = ph * (ph + 1) * (ph + 2) * (ph + 3) * (ph + 4)
        A_c = (
            iv.mpf(1), 2 * p1, 4 * p2 + 2 * p1, 8 * p3 + 12 * p2,
            16 * p4 + 48 * p3 + 12 * p2, 32 * p5 + 160 * p4 + 120 * p3,
        )
        # Derivatives of G(x) = g4(y(x)) in units of r^(-j/2) (Bell polynomials B_{j,k} for j=1..5):
        G_c = [
            g4_l1[0],
            g4_l1[1] * Y_c[1],
            g4_l1[2] * (Y_c[1] ** 2) + g4_l1[1] * Y_c[2],
            g4_l1[3] * (Y_c[1] ** 3) + 3 * g4_l1[2] * Y_c[1] * Y_c[2] + g4_l1[1] * Y_c[3],
            (
                g4_l1[4] * (Y_c[1] ** 4)
                + 6 * g4_l1[3] * (Y_c[1] ** 2) * Y_c[2]
                + g4_l1[2] * (3 * (Y_c[2] ** 2) + 4 * Y_c[1] * Y_c[3])
                + g4_l1[1] * Y_c[4]
            ),
            (
                g4_l1[5] * (Y_c[1] ** 5)
                + 10 * g4_l1[4] * (Y_c[1] ** 3) * Y_c[2]
                + g4_l1[3] * (15 * Y_c[1] * (Y_c[2] ** 2) + 10 * (Y_c[1] ** 2) * Y_c[3])
                + g4_l1[2] * (10 * Y_c[2] * Y_c[3] + 5 * Y_c[1] * Y_c[4])
                + g4_l1[1] * Y_c[5]
            ),
        ]
        # f_4^(j) = sum_{i=0}^j binom(j,i) A^(i) G^(j-i) => |f_4^(j)(x)| <= F_c[j] * r^((-p - j)/2)
        binom = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1), (1, 5, 10, 10, 5, 1))
        F_c = []
        for j in range(6):
            s = iv.mpf(0)
            for i in range(j + 1):
                s += binom[j][i] * A_c[i] * G_c[j - i]
            F_c.append(s)
        # Theta_4^(k) = k * f^(k-1) + x * f^(k) => |Theta_4^(k)(x)| <= Th_c[k] * r^((1 - p - k)/2)
        # (since |x| <= r^(1/2) and r^((-p-(k-1))/2) = r^((1-p-k)/2)!)
        Th_c = [F_c[0]] + [k * F_c[k - 1] + F_c[k] for k in range(1, 5)]
        return F_c, Th_c, G_c

    F_far_c, Th_far_c, G_far_c = _far_theta_env_consts()

    # Global certified crude bound on |U''''(x)| for x in [0, 5] (used ONLY on micro-collars!)
    # By Lemma DU' (k=4): U''''(x) = -C_hp * int_0^inf K_odd(x,y) * Theta_ref''''(y) dy
    #   <= C_hp * int_R |x - y|^{-1/2} |Theta_tilde_ref''''(y)| dy (since 0 <= K_odd <= |x-y|^{-1/2}).
    # Split at |y - x| <= 1 and |y - x| >= 1 (using exact panel bounds on [0, 4] and far envelope on [4, inf)):
    th4_max_fin = iv.mpf(max(hi(fin_th_sup[q][4]) for q in range(4)))
    th4_max_far = Th_far_c[4] * (R ** ((1 - p_bar - 4) / 2))
    th4_glob_sup = iv.mpf(max(hi(th4_max_fin), hi(th4_max_far)))
    # int_0^inf |Theta_ref''''(y)| dy <= sum_{q=0}^3 (x_{q+1}-x_q)*fin_th_sup[q][4] + Th_far_c[4] * int_4^inf y^(-3-p) dy
    th4_l1_pos = sum(((edges[q + 1] - edges[q]) * fin_th_sup[q][4] for q in range(4)), iv.mpf(0))
    th4_l1_pos += Th_far_c[4] * (iv.mpf(4) ** (-2 - p_bar)) / (2 + p_bar)
    # On R (odd Theta => even |Theta''''|): int_{|y-x|<=1} |x-y|^{-1/2} <= 4; int_{|y-x|>1} <= 2 * th4_l1_pos
    U4_glob_sup = C_hp * (4 * th4_glob_sup + 2 * th4_l1_pos)
    tl_U4_glob_sup = tl_bar * U4_glob_sup

    # ------------------------------------------------------------------
    # Certified real-point evaluation of U^(k)[Theta_ref](x) for k = 0..3
    # ------------------------------------------------------------------
    def _eval_smooth_partner_fin_iv(q: int, x: iv.mpf):
        """
        Exact polynomial quadrature of smooth partner on entire finite panel q < 4:
          (-1, +1, -1, +1) * 2 * int_{sqrt(x+a_q)}^{sqrt(x+b_q)} Theta_q^(k)(w^2 - x) dw.
        """
        a_e, b_e = edges[q], edges[q + 1]
        w0 = iv.sqrt(x + a_e)
        w1 = iv.sqrt(x + b_e)
        mid_w = (w0 + w1) * iv.mpf("0.5")
        half_w = (w1 - w0) * iv.mpf("0.5")
        gl_s = gl_sing_by_q[q]
        sgn_arr = (-1, 1, -1, 1)
        u_acc = [iv.mpf(0)] * 4
        for xq, wq in zip(gl_s[0], gl_s[1]):
            w = mid_w + half_w * xq
            y = w * w - x
            th = eval_th_jets_panel(q, y, order=3)
            wt2 = 2 * half_w * wq
            for k in range(4):
                u_acc[k] += (sgn_arr[k] * wt2) * th[k]
        return u_acc

    def _eval_s_panel_iv(q: int, x: iv.mpf, s0: iv.mpf, s1: iv.mpf, sgn: int, include_smooth: bool = True):
        """
        Certified outward-rounded mpmath.iv enclosure of:
          int_{y_a}^{y_b} K_par(x, y) * Theta_ref^(k)(y) dy   (k = 0..3)
        where y_a, y_b are the endpoints corresponding to s in [s0, s1] (y = x + sgn*s^2).
        - For finite panels q < 4: BOTH the singular part int |x-y|^{-1/2} Theta^(k)(y) dy
          (via y = x + sgn*s^2) AND the smooth partner int (x+y)^{-1/2} Theta^(k)(y) dy
          (via w = sqrt(x+y), y = w^2 - x) are EXACT polynomials of degree <= 2*(N_q + 1)!
          Each is integrated with ZERO truncation error by one GL-(N_q+2) call (zero complex boxes!).
        - For far panel q == 4: GL-48 + certified complex Bernstein-ellipse remainder.
        """
        u_acc = [iv.mpf(0)] * 4
        if s1.b <= s0.a:
            return u_acc
        # 1. Exact polynomial singular + optional smooth-partner quadrature on finite panels q < 4
        if q < 4:
            gl_s = gl_sing_by_q[q]
            mid_s = (s0 + s1) * iv.mpf("0.5")
            half_s = (s1 - s0) * iv.mpf("0.5")
            for xq, wq in zip(gl_s[0], gl_s[1]):
                s = mid_s + half_s * xq
                y = x + sgn * (s * s)
                th = eval_th_jets_panel(q, y, order=3)
                wt2 = 2 * half_s * wq
                for k in range(4):
                    u_acc[k] += wt2 * th[k]
            if include_smooth:
                ya_s = x + sgn * (s0 * s0)
                yb_s = x + sgn * (s1 * s1)
                if sgn < 0:
                    ya_s, yb_s = yb_s, ya_s
                w0 = iv.sqrt(iv.mpf([max(mp.mpf(0), (x + ya_s).a), max(mp.mpf(0), (x + ya_s).b)]))
                w1 = iv.sqrt(iv.mpf([max(mp.mpf(0), (x + yb_s).a), max(mp.mpf(0), (x + yb_s).b)]))
                mid_w = (w0 + w1) * iv.mpf("0.5")
                half_w = (w1 - w0) * iv.mpf("0.5")
                sgn_arr = (-1, 1, -1, 1)
                for xq, wq in zip(gl_s[0], gl_s[1]):
                    w = mid_w + half_w * xq
                    y = w * w - x
                    th = eval_th_jets_panel(q, y, order=3)
                    wt2 = 2 * half_w * wq
                    for k in range(4):
                        u_acc[k] += (sgn_arr[k] * wt2) * th[k]
            return u_acc

        # 2. Far panel q == 4: dyadic split near sqrt(2*x) when sgn == +1 + GL-48 + Bernstein remainder
        pts = [s0]
        if sgn == 1 and s1.a > s0.b:
            sc = iv.sqrt(2 * x)
            cur = iv.mpf(max(s0.b, sc.b))
            while cur.b < (s1 * iv.mpf("0.5")).a:
                if cur.a > pts[-1].b:
                    pts.append(cur)
                cur = cur * 2
        pts.append(s1)

        rho = iv.mpf("1.32")
        gl_use = gl66
        n_gl_u = len(gl_use[0])
        for j in range(len(pts) - 1):
            sa, sb = pts[j], pts[j + 1]
            if sb.b <= sa.a:
                continue
            mid_s, half_s = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
            for xq, wq in zip(gl_use[0], gl_use[1]):
                s = mid_s + half_s * xq
                y = x + sgn * (s * s)
                th = eval_th_jets_panel(4, y, order=3)
                wt = half_s * wq
                inv_sp = 1 / iv.sqrt(x + y)
                w_odd = wt * (2 - 2 * s * inv_sp)
                w_ev = wt * (2 + 2 * s * inv_sp)
                u_acc[0] += w_odd * th[0]
                u_acc[1] += w_ev * th[1]
                u_acc[2] += w_odd * th[2]
                u_acc[3] += w_ev * th[3]
            _, bnd = bernstein_upper_half_boxes(sa, sb, rho, n_ang=6, n_rad=1)
            M_k = [iv.mpf(0)] * 4
            xc = iv.mpc(x)
            for sc_b in bnd:
                yc = xc + sgn * (sc_b * sc_b)
                sp_c = c_sqrt(xc + yc)
                th_c = eval_th_jets_panel(4, yc, order=3)
                km_o = abs(2 - 2 * sc_b / sp_c)
                km_e = abs(2 + 2 * sc_b / sp_c)
                for k in range(4):
                    km = km_o if (k % 2 == 0) else km_e
                    cand = (km * abs(th_c[k])).b
                    if cand > M_k[k].b:
                        M_k[k] = iv.mpf(cand)
            for k in range(4):
                rem = gl_rem_from_M(sa, sb, rho, n_gl_u, M_k[k]).b
                u_acc[k] += iv.mpf([-rem, rem])
        return u_acc

    # ------------------------------------------------------------------
    # Exact binomial-series moment tables for O(1) far-tail & left-tail evaluation:
    #   (1 - u)^(-1/2) = sum_{m>=0} c_m u^m,  c_m = (2m)! / (4^m (m!)^2)
    #   K_odd(x,y)  = 2 * sum_{r>=0} c_{2r+1} min(x,y)^(2r+1) max(x,y)^(-2r-3/2)
    #   K_even(x,y) = 2 * sum_{r>=0} c_{2r}   min(x,y)^(2r)   max(x,y)^(-2r-1/2)
    # ------------------------------------------------------------------
    R_FIN = 32   # for x in [0, 4], y >= 8: (x/y)^2 <= 1/4 => (1/4)^32 < 6e-20
    R_FAR = 12   # for x > 4, y <= x/8 or y >= 8*x: (1/8)^24 < 2.2e-22
    c_bin = [iv.mpf(1)]
    for m_idx in range(1, 2 * R_FIN + 4):
        c_bin.append(c_bin[-1] * iv.mpf(2 * m_idx - 1) / iv.mpf(2 * m_idx))

    def _build_master_yfar_moments():
        """
        Precompute once:
          1. Master y_far grid 1 = yf_0 > yf_1 > ... > yf_M = 2^-160 (ratio 1.5, rho 1.38, GL-56):
             - cum_left[i][k][r]  = int_0^{y_grid[i]}   2 * c_{m(k,r)} * y^{m(k,r)}       * Theta^(k)(y) dy  (r=0..R_FAR-1)
             - cum_right[i][k][r] = int_{y_grid[i]}^inf 2 * c_{m(k,r)} * y^{-m(k,r)-1/2}  * Theta^(k)(y) dy  (r=0..R_FAR-1)
             where m(k, r) = 2*r + 1 for even k (K_odd) and 2*r for odd k (K_even).
          2. Exact right-tail moments at y_hi = 8 for x in [0, 4] (r = 0..R_FIN-1):
             split into [8, y_split_fin] (y-panels, ratio 1.5, rho 1.8, GL-48, r=0..31) + [y_split_fin, inf)
             from cum_right[i_split_fin] (r=0..5, with r>=6 bounded by exact positive remainder < 1e-40!).
          3. Exact x = 0 right-tail integral int_4^inf (2/sqrt(y)) Theta^(k)(y) dy = cum_right[0][k][0] for k=1,3!
        """
        yf_end = iv.mpf(2) ** (-160)
        r_step = iv.mpf("1.30")
        yf_pts = [iv.mpf(1)]
        cur = iv.mpf(1)
        while (cur / r_step).a > yf_end.b:
            cur = cur / r_step
            yf_pts.append(cur)
        yf_pts.append(yf_end)
        M_grid = len(yf_pts) - 1
        y_grid = [edges[4]] + [iv.sqrt(R * (yf ** (-ib)) - 1) for yf in yf_pts[1:]]

        rho_yf = iv.mpf("1.38")
        xg_r, wg_r = gl56
        n_gl_r = len(xg_r)

        seg_left = []
        seg_right = []
        for idx_p in range(M_grid):
            ya, yb = yf_pts[idx_p + 1], yf_pts[idx_p]
            mid, half = (ya + yb) * iv.mpf("0.5"), (yb - ya) * iv.mpf("0.5")
            sl = [[iv.mpf(0)] * R_FAR for _ in range(4)]
            sr = [[iv.mpf(0)] * R_FAR for _ in range(4)]
            for xq, wq in zip(xg_r, wg_r):
                yf = mid + half * xq
                r_sq = R * (yf ** (-ib))
                y = iv.sqrt(r_sq - 1)
                dy_dyf = (r_sq / (2 * beta * yf)) / y
                wt = half * wq * dy_dyf
                th = eval_th_jets_panel(4, y, y_val=yf, order=3)
                y2 = y * y
                iy = 1 / y
                iy2 = iy * iy
                isqy = 1 / iv.sqrt(y)
                # Accumulate r = 0..R_FAR-1
                p_ev = iv.mpf(1)
                p_od = y
                ip_ev = isqy
                ip_od = isqy * iy
                for r_i in range(R_FAR):
                    c_ev = 2 * c_bin[2 * r_i]
                    c_od = 2 * c_bin[2 * r_i + 1]
                    sl[0][r_i] += wt * c_od * p_od * th[0]
                    sl[1][r_i] += wt * c_ev * p_ev * th[1]
                    sl[2][r_i] += wt * c_od * p_od * th[2]
                    sl[3][r_i] += wt * c_ev * p_ev * th[3]
                    sr[0][r_i] += wt * c_od * ip_od * th[0]
                    sr[1][r_i] += wt * c_ev * ip_ev * th[1]
                    sr[2][r_i] += wt * c_od * ip_od * th[2]
                    sr[3][r_i] += wt * c_ev * ip_ev * th[3]
                    p_ev = p_ev * y2
                    p_od = p_od * y2
                    ip_ev = ip_ev * iy2
                    ip_od = ip_od * iy2

            # Certified Bernstein remainder on E_{1.38}([ya, yb])
            _, bnd = bernstein_upper_half_boxes(ya, yb, rho_yf, n_ang=6, n_rad=1)
            Ml = [[iv.mpf(0)] * R_FAR for _ in range(4)]
            Mr = [[iv.mpf(0)] * R_FAR for _ in range(4)]
            for yfc in bnd:
                r_sq_c = R * c_pow(yfc, -ib)
                yc = c_sqrt(r_sq_c - 1)
                dy_dyf_c = (r_sq_c / (2 * beta * yfc)) / yc
                th_c = eval_th_jets_panel(4, yc, y_val=yfc, order=3)
                ym = abs(yc)
                ym2 = ym * ym
                iym = 1 / ym
                iym2 = iym * iym
                isqym = 1 / iv.sqrt(ym)
                dm = abs(dy_dyf_c)
                th_m = [abs(th_c[k]) for k in range(4)]
                p_ev = iv.mpf(1)
                p_od = ym
                ip_ev = isqym
                ip_od = isqym * iym
                for r_i in range(R_FAR):
                    c_ev = 2 * c_bin[2 * r_i]
                    c_od = 2 * c_bin[2 * r_i + 1]
                    for k in range(4):
                        cl_v = (dm * (c_od * p_od if k % 2 == 0 else c_ev * p_ev) * th_m[k]).b
                        cr_v = (dm * (c_od * ip_od if k % 2 == 0 else c_ev * ip_ev) * th_m[k]).b
                        if cl_v > Ml[k][r_i].b:
                            Ml[k][r_i] = iv.mpf(cl_v)
                        if cr_v > Mr[k][r_i].b:
                            Mr[k][r_i] = iv.mpf(cr_v)
                    p_ev = p_ev * ym2
                    p_od = p_od * ym2
                    ip_ev = ip_ev * iym2
                    ip_od = ip_od * iym2
            for k in range(4):
                for r_i in range(R_FAR):
                    rl_v = gl_rem_from_M(ya, yb, rho_yf, n_gl_r, Ml[k][r_i]).b
                    rr_v = gl_rem_from_M(ya, yb, rho_yf, n_gl_r, Mr[k][r_i]).b
                    sl[k][r_i] += iv.mpf([-rl_v, rl_v])
                    sr[k][r_i] += iv.mpf([-rr_v, rr_v])
            seg_left.append(sl)
            seg_right.append(sr)

        # Base [0, 4] exact polynomial left moments (max deg = 11 + 65 = 76 <= 131 -> GL-66 exact!)
        base_left = [[iv.mpf(0)] * R_FAR for _ in range(4)]
        for q in range(4):
            a_e, b_e = edges[q], edges[q + 1]
            mid, half = (a_e + b_e) * iv.mpf("0.5"), (b_e - a_e) * iv.mpf("0.5")
            for xq, wq in zip(gl66[0], gl66[1]):
                y = mid + half * xq
                wt = half * wq
                th = eval_th_jets_panel(q, y, order=3)
                y2 = y * y
                p_ev = iv.mpf(1)
                p_od = y
                for r_i in range(R_FAR):
                    c_ev = 2 * c_bin[2 * r_i]
                    c_od = 2 * c_bin[2 * r_i + 1]
                    base_left[0][r_i] += wt * c_od * p_od * th[0]
                    base_left[1][r_i] += wt * c_ev * p_ev * th[1]
                    base_left[2][r_i] += wt * c_od * p_od * th[2]
                    base_left[3][r_i] += wt * c_ev * p_ev * th[3]
                    p_ev = p_ev * y2
                    p_od = p_od * y2

        cum_left = [base_left]
        for idx_p in range(M_grid):
            prev = cum_left[-1]
            nxt = [[prev[k][r_i] + seg_left[idx_p][k][r_i] for r_i in range(R_FAR)] for k in range(4)]
            cum_left.append(nxt)

        # Far analytic collar [y_grid[M_grid], inf) for cum_right[M_grid]
        Y_end = y_grid[-1]
        base_right = [[iv.mpf(0)] * R_FAR for _ in range(4)]
        for k in range(4):
            for r_i in range(R_FAR):
                if k % 2 == 0:
                    m_exp = 2 * r_i + 1
                    c_m = 2 * c_bin[m_exp]
                    # int_{Y_end}^inf y^(-m_exp - 1/2) * Th_far_c[k] * y^(1 - p - k) dy
                    #   = Th_far_c[k] * Y_end^(1.5 - m_exp - p - k) / (m_exp + p + k - 1.5)
                    pow_e = iv.mpf(m_exp) + p_bar + k - iv.mpf("1.5")
                else:
                    m_exp = 2 * r_i
                    c_m = 2 * c_bin[m_exp]
                    # int_{Y_end}^inf y^(-m_exp - 1/2) * Th_far_c[k] * y^(1 - p - k) dy
                    #   = Th_far_c[k] * Y_end^(1.5 - m_exp - p - k) / (m_exp + p + k - 1.5)
                    pow_e = iv.mpf(m_exp) + p_bar + k - iv.mpf("1.5")
                col_b = (c_m * Th_far_c[k] * (Y_end ** (-pow_e)) / pow_e).b
                base_right[k][r_i] = iv.mpf([-col_b, col_b])

        cum_right = [None] * (M_grid + 1)
        cum_right[M_grid] = base_right
        for idx_p in range(M_grid - 1, -1, -1):
            nxt = cum_right[idx_p + 1]
            cum_right[idx_p] = [[nxt[k][r_i] + seg_right[idx_p][k][r_i] for r_i in range(R_FAR)] for k in range(4)]

        # Build exact R_FIN = 32 right moments at y_hi = 8 for x in [0, 4]:
        # Split at first y_grid[i_fin] >= 10000
        i_fin = 0
        while i_fin < M_grid and y_grid[i_fin].a < 10000:
            i_fin += 1
        y_fin_split = y_grid[i_fin]
        # Geometric y-panels from 8 to y_fin_split (ratio 1.5, rho = 1.8, GL-48)
        y8_pts = [iv.mpf(8)]
        cy = iv.mpf(8)
        while (cy * iv.mpf("1.5")).b < y_fin_split.a:
            cy = cy * iv.mpf("1.5")
            y8_pts.append(cy)
        y8_pts.append(y_fin_split)
        rho_y8 = iv.mpf("1.8")

        def _add_y_seg_to_mom(mom_arr, ya, yb, rho_u):
            mid, half = (ya + yb) * iv.mpf("0.5"), (yb - ya) * iv.mpf("0.5")
            for xq, wq in zip(gl48[0], gl48[1]):
                y = mid + half * xq
                wt = half * wq
                th = eval_th_jets_panel(4, y, order=3)
                iy = 1 / y
                iy2 = iy * iy
                isqy = 1 / iv.sqrt(y)
                ip_ev = isqy
                ip_od = isqy * iy
                for r_i in range(R_FIN):
                    c_ev = 2 * c_bin[2 * r_i]
                    c_od = 2 * c_bin[2 * r_i + 1]
                    mom_arr[0][r_i] += wt * c_od * ip_od * th[0]
                    mom_arr[1][r_i] += wt * c_ev * ip_ev * th[1]
                    mom_arr[2][r_i] += wt * c_od * ip_od * th[2]
                    mom_arr[3][r_i] += wt * c_ev * ip_ev * th[3]
                    ip_ev = ip_ev * iy2
                    ip_od = ip_od * iy2
            _, bnd = bernstein_upper_half_boxes(ya, yb, rho_u, n_ang=6, n_rad=1)
            M8 = [[iv.mpf(0)] * R_FIN for _ in range(4)]
            for yc in bnd:
                th_c = eval_th_jets_panel(4, yc, order=3)
                th_m = [abs(th_c[k]) for k in range(4)]
                iym = 1 / abs(yc)
                iym2 = iym * iym
                isqym = 1 / iv.sqrt(abs(yc))
                ip_ev = isqym
                ip_od = isqym * iym
                for r_i in range(R_FIN):
                    c_ev = 2 * c_bin[2 * r_i]
                    c_od = 2 * c_bin[2 * r_i + 1]
                    for k in range(4):
                        cv = ((c_od * ip_od if k % 2 == 0 else c_ev * ip_ev) * th_m[k]).b
                        if cv > M8[k][r_i].b:
                            M8[k][r_i] = iv.mpf(cv)
                    ip_ev = ip_ev * iym2
                    ip_od = ip_od * iym2
            for k in range(4):
                for r_i in range(R_FIN):
                    rv = gl_rem_from_M(ya, yb, rho_u, 48, M8[k][r_i]).b
                    mom_arr[k][r_i] += iv.mpf([-rv, rv])

        mom8 = [[iv.mpf(0)] * R_FIN for _ in range(4)]
        for k in range(4):
            for r_i in range(R_FAR):
                mom8[k][r_i] = cum_right[i_fin][k][r_i]
        for j in range(len(y8_pts) - 1):
            _add_y_seg_to_mom(mom8, y8_pts[j], y8_pts[j + 1], rho_y8)

        # Also build mom4 = int_4^inf by adding [4, 6] and [6, 8] (used for ALL x in [0, 2]!)
        mom4 = [list(row) for row in mom8]
        _add_y_seg_to_mom(mom4, iv.mpf(4), iv.mpf(6), iv.mpf("1.7"))
        _add_y_seg_to_mom(mom4, iv.mpf(6), iv.mpf(8), iv.mpf("1.7"))

        # Helper to add finite-panel [a_q, b_q] right moments (r = 0..R_SHORT-1) using geometric y-split + GL-48
        R_SHORT = 20
        def _add_fin_panel_right_mom(mom_arr, q_f: int):
            a_f, b_f = edges[q_f], edges[q_f + 1]
            ypts = [a_f]
            cy = a_f
            while (cy * iv.mpf("1.4")).b < b_f.a:
                cy = cy * iv.mpf("1.4")
                ypts.append(cy)
            ypts.append(b_f)
            rho_f = iv.mpf("1.7")
            for j in range(len(ypts) - 1):
                ya, yb = ypts[j], ypts[j + 1]
                mid, half = (ya + yb) * iv.mpf("0.5"), (yb - ya) * iv.mpf("0.5")
                for xq, wq in zip(gl48[0], gl48[1]):
                    y = mid + half * xq
                    wt = half * wq
                    th = eval_th_jets_panel(q_f, y, order=3)
                    iy = 1 / y
                    iy2 = iy * iy
                    isqy = 1 / iv.sqrt(y)
                    ip_ev, ip_od = isqy, isqy * iy
                    for r_i in range(R_SHORT):
                        c_ev, c_od = 2 * c_bin[2 * r_i], 2 * c_bin[2 * r_i + 1]
                        mom_arr[0][r_i] += wt * c_od * ip_od * th[0]
                        mom_arr[1][r_i] += wt * c_ev * ip_ev * th[1]
                        mom_arr[2][r_i] += wt * c_od * ip_od * th[2]
                        mom_arr[3][r_i] += wt * c_ev * ip_ev * th[3]
                        ip_ev, ip_od = ip_ev * iy2, ip_od * iy2
                _, bnd = bernstein_upper_half_boxes(ya, yb, rho_f, n_ang=6, n_rad=1)
                Mf = [[iv.mpf(0)] * R_SHORT for _ in range(4)]
                for yc in bnd:
                    th_c = eval_th_jets_panel(q_f, yc, order=3)
                    th_m = [abs(th_c[k]) for k in range(4)]
                    iym = 1 / abs(yc)
                    iym2 = iym * iym
                    isqym = 1 / iv.sqrt(abs(yc))
                    ip_ev, ip_od = isqym, isqym * iym
                    for r_i in range(R_SHORT):
                        c_ev, c_od = 2 * c_bin[2 * r_i], 2 * c_bin[2 * r_i + 1]
                        for k in range(4):
                            cv = ((c_od * ip_od if k % 2 == 0 else c_ev * ip_ev) * th_m[k]).b
                            if cv > Mf[k][r_i].b:
                                Mf[k][r_i] = iv.mpf(cv)
                        ip_ev, ip_od = ip_ev * iym2, ip_od * iym2
                for k in range(4):
                    for r_i in range(R_SHORT):
                        rv = gl_rem_from_M(ya, yb, rho_f, 48, Mf[k][r_i]).b
                        mom_arr[k][r_i] += iv.mpf([-rv, rv])

        # mom1 = int_1^inf (r=0..19, for x <= 0.25: (x/1)^2 <= 1/16 => 16^-20 < 1e-24!)
        mom1 = [row[:R_SHORT] for row in mom4]
        _add_fin_panel_right_mom(mom1, 3)
        # mom025 = int_{0.25}^inf (r=0..19, for x <= 0.05: (x/0.25)^2 <= 1/25 => 25^-20 < 1e-28!)
        mom025 = [list(row) for row in mom1]
        _add_fin_panel_right_mom(mom025, 2)

        # lmom005 = int_0^{0.05} 2*c_m*y^m*Theta^(k)(y) dy (r=0..19, exact deg <= 39+65 = 104 <= 131 by GL-66!)
        lmom005 = [[iv.mpf(0)] * R_SHORT for _ in range(4)]
        mid0, half0 = (edges[0] + edges[1]) * iv.mpf("0.5"), (edges[1] - edges[0]) * iv.mpf("0.5")
        for xq, wq in zip(gl66[0], gl66[1]):
            y = mid0 + half0 * xq
            wt = half0 * wq
            th = eval_th_jets_panel(0, y, order=3)
            y2 = y * y
            p_ev, p_od = iv.mpf(1), y
            for r_i in range(R_SHORT):
                c_ev, c_od = 2 * c_bin[2 * r_i], 2 * c_bin[2 * r_i + 1]
                lmom005[0][r_i] += wt * c_od * p_od * th[0]
                lmom005[1][r_i] += wt * c_ev * p_ev * th[1]
                lmom005[2][r_i] += wt * c_od * p_od * th[2]
                lmom005[3][r_i] += wt * c_ev * p_ev * th[3]
                p_ev, p_od = p_ev * y2, p_od * y2

        return y_grid, cum_left, cum_right, mom8, mom4, mom1, mom025, lmom005, y_fin_split

    _y_grid, _cum_left, _cum_right, _mom8, _mom4, _mom1, _mom025, _lmom005, _y_fin_split = _build_master_yfar_moments()
    if verbose:
        print(f"  [Deltas:init] Precomputed master y_far ({len(_y_grid)-1} segs) & panel moments in {time.time()-t0:.2f}s", flush=True)

    def _eval_right_series_short(x: iv.mpf, mom_arr, y_lo_cut: iv.mpf, q_start: int):
        """O(1) int_{y_lo_cut}^inf K_par(x,y) Theta^(k)(y) dy for x <= y_lo_cut/4 using R_SHORT=20 terms."""
        R_S = len(mom_arr[0])
        x2 = x * x
        out = []
        for k in range(4):
            acc = mom_arr[k][R_S - 1]
            for r_i in range(R_S - 2, -1, -1):
                acc = acc * x2 + mom_arr[k][r_i]
            if k % 2 == 0:
                acc = acc * x
                m_s, m_t = 2 * R_S + 1, 2 * R_FAR + 1
            else:
                m_s, m_t = 2 * R_S, 2 * R_FAR
            # Remainder on finite panels q_start..3 + [4, inf) for r >= R_S, plus [_y_fin_split, inf) for r >= R_FAR
            rem_fin = iv.mpf(0)
            for q_f in range(q_start, 4):
                # int_{a}^{b} y^(-m_s - 1/2) dy <= a^(-m_s + 1/2) / (m_s - 1/2)
                rem_fin += fin_th_sup[q_f][k] * (edges[q_f] ** (iv.mpf("0.5") - m_s)) / (m_s - iv.mpf("0.5"))
            pow_4 = iv.mpf(m_s) + p_bar + k - iv.mpf("1.5")
            rem_4 = Th_far_c[k] * (edges[4] ** (-pow_4)) / pow_4
            pow_t = iv.mpf(m_t) + p_bar + k - iv.mpf("1.5")
            rem_t = (iv.mpf(8) / 3) * c_bin[m_t] * (x ** m_t) * Th_far_c[k] * (_y_fin_split ** (-pow_t)) / pow_t
            rem_s = (iv.mpf(8) / 3) * c_bin[m_s] * (x ** m_s) * (rem_fin + rem_4)
            rtot = (rem_s + rem_t).b
            out.append(acc + iv.mpf([-rtot, rtot]))
        return out

    def _eval_left_series_005(x: iv.mpf):
        """O(1) int_0^{0.05} K_par(x,y) Theta^(k)(y) dy for x >= 0.25 using R_SHORT=20 terms."""
        R_S = len(_lmom005[0])
        ix = 1 / x
        ix2 = ix * ix
        isqx = 1 / iv.sqrt(x)
        out = []
        for k in range(4):
            acc = _lmom005[k][R_S - 1]
            for r_i in range(R_S - 2, -1, -1):
                acc = acc * ix2 + _lmom005[k][r_i]
            if k % 2 == 0:
                acc = acc * (isqx * ix)
                m_s = 2 * R_S + 1
            else:
                acc = acc * isqx
                m_s = 2 * R_S
            rem = (iv.mpf(8) / 3) * c_bin[m_s] * (x ** (-iv.mpf(m_s) - iv.mpf("0.5"))) * fin_th_sup[0][k] * (edges[1] ** (m_s + 1)) / (m_s + 1)
            rb = rem.b
            out.append(acc + iv.mpf([-rb, rb]))
        return out

    def _eval_right_series_fin(x: iv.mpf, mom_arr, y_lo_cut: iv.mpf):
        """O(1) outward-rounded int_{y_lo_cut}^inf K_par(x, y) Theta^(k)(y) dy for x <= y_lo_cut / 2."""
        x2 = x * x
        out = []
        for k in range(4):
            acc = mom_arr[k][R_FIN - 1]
            for r_i in range(R_FIN - 2, -1, -1):
                acc = acc * x2 + mom_arr[k][r_i]
            if k % 2 == 0:
                acc = acc * x
                m_f = 2 * R_FIN + 1
                m_t = 2 * R_FAR + 1
            else:
                m_f = 2 * R_FIN
                m_t = 2 * R_FAR
            pow_f = iv.mpf(m_f) + p_bar + k - iv.mpf("1.5")
            rem_f = (iv.mpf(8) / 3) * c_bin[m_f] * (x ** m_f) * Th_far_c[k] * (y_lo_cut ** (-pow_f)) / pow_f
            pow_t = iv.mpf(m_t) + p_bar + k - iv.mpf("1.5")
            rem_t = (iv.mpf(8) / 3) * c_bin[m_t] * (x ** m_t) * Th_far_c[k] * (_y_fin_split ** (-pow_t)) / pow_t
            rtot = (rem_f + rem_t).b
            out.append(acc + iv.mpf([-rtot, rtot]))
        return out

    def _eval_right_series_grid(x: iv.mpf, idx_hi: int):
        """O(1) outward-rounded int_{y_grid[idx_hi]}^inf K_par(x, y) Theta^(k)(y) dy for y_grid[idx_hi] >= 40*x."""
        y_hi = _y_grid[idx_hi]
        x2 = x * x
        out = []
        for k in range(4):
            acc = _cum_right[idx_hi][k][R_FAR - 1]
            for r_i in range(R_FAR - 2, -1, -1):
                acc = acc * x2 + _cum_right[idx_hi][k][r_i]
            if k % 2 == 0:
                acc = acc * x
                m_t = 2 * R_FAR + 1
            else:
                m_t = 2 * R_FAR
            pow_t = iv.mpf(m_t) + p_bar + k - iv.mpf("1.5")
            # For x/y <= 1/40, 1/(1 - (x/y)^2) <= 1600/1599 < 8/3
            rem = (iv.mpf(8) / 3) * c_bin[m_t] * (x ** m_t) * Th_far_c[k] * (y_hi ** (-pow_t)) / pow_t
            rb = rem.b
            out.append(acc + iv.mpf([-rb, rb]))
        return out

    def _eval_left_series_grid(x: iv.mpf, idx_lo: int):
        """O(1) outward-rounded int_0^{y_grid[idx_lo]} K_par(x, y) Theta^(k)(y) dy for y_grid[idx_lo] <= x/40."""
        y_lo = _y_grid[idx_lo]
        ix = 1 / x
        ix2 = ix * ix
        isqx = 1 / iv.sqrt(x)
        out = []
        for k in range(4):
            acc = _cum_left[idx_lo][k][R_FAR - 1]
            for r_i in range(R_FAR - 2, -1, -1):
                acc = acc * ix2 + _cum_left[idx_lo][k][r_i]
            if k % 2 == 0:
                acc = acc * (isqx * ix)
                m_t = 2 * R_FAR + 1
            else:
                acc = acc * isqx
                m_t = 2 * R_FAR
            # int_0^{y_lo} y^m |Theta^(k)(y)| dy <= fin + far
            int_fin = sum((fin_th_sup[q][k] * (edges[q + 1] ** (m_t + 1) - edges[q] ** (m_t + 1)) / (m_t + 1) for q in range(4)), iv.mpf(0))
            pow_l = iv.mpf(m_t) + 2 - p_bar - k
            int_far = Th_far_c[k] * (y_lo ** pow_l) / pow_l
            rem = (iv.mpf(8) / 3) * c_bin[m_t] * (x ** (-iv.mpf(m_t) - iv.mpf("0.5"))) * (int_fin + int_far)
            rb = rem.b
            out.append(acc + iv.mpf([-rb, rb]))
        return out

    def _eval_y_smooth_interval_iv(x: iv.mpf, y_start: iv.mpf, y_end: iv.mpf):
        """Geometric y-subintervals on [y_start, y_end] subset [4, inf) away from x (either <= x/2 or >= 2x)."""
        u_acc = [iv.mpf(0)] * 4
        if y_end.b <= y_start.a:
            return u_acc
        pts = [y_start]
        cur = y_start
        while (cur * iv.mpf("1.5")).b < y_end.a:
            cur = cur * iv.mpf("1.5")
            pts.append(cur)
        pts.append(y_end)
        rho_m = iv.mpf("1.45")
        xc = iv.mpc(x)
        is_left = (y_end.b < x.a)
        for j in range(len(pts) - 1):
            ya, yb = pts[j], pts[j + 1]
            mid, half = (ya + yb) * iv.mpf("0.5"), (yb - ya) * iv.mpf("0.5")
            gl_cur = gl48 if ya.a >= mp.mpf(8) else gl56
            rho_cur = iv.mpf("1.65") if ya.a >= mp.mpf(8) else rho_m
            n_gl_cur = len(gl_cur[0])
            for xq, wq in zip(gl_cur[0], gl_cur[1]):
                y = mid + half * xq
                th = eval_th_jets_panel(4, y, order=3)
                sm = iv.sqrt(x - y) if is_left else iv.sqrt(y - x)
                sp = iv.sqrt(x + y)
                k_odd = (2 * y if is_left else 2 * x) / (sm * sp * (sp + sm))
                k_ev = 1 / sm + 1 / sp
                wt = half * wq
                u_acc[0] += wt * k_odd * th[0]
                u_acc[1] += wt * k_ev * th[1]
                u_acc[2] += wt * k_odd * th[2]
                u_acc[3] += wt * k_ev * th[3]
            _, bnd = bernstein_upper_half_boxes(ya, yb, rho_cur, n_ang=6, n_rad=1)
            M_k = [iv.mpf(0)] * 4
            for yc in bnd:
                th_c = eval_th_jets_panel(4, yc, order=3)
                sm_c = c_sqrt(xc - yc) if is_left else c_sqrt(yc - xc)
                sp_c = c_sqrt(xc + yc)
                ko_c = (2 * yc if is_left else 2 * xc) / (sm_c * sp_c * (sp_c + sm_c))
                ke_c = 1 / sm_c + 1 / sp_c
                for k in range(4):
                    kc = ko_c if (k % 2 == 0) else ke_c
                    cand = abs(kc * th_c[k]).b
                    if cand > M_k[k].b:
                        M_k[k] = iv.mpf(cand)
            for k in range(4):
                rem = gl_rem_from_M(ya, yb, rho_cur, n_gl_cur, M_k[k]).b
                u_acc[k] += iv.mpf([-rem, rem])
        return u_acc

    def eval_U_jets_real_iv(x: iv.mpf) -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf]:
        """Certified outward-rounded O(1)-time enclosure of (U(x)/x, U'(x), U''(x), U'''(x)) at any real x > 0."""
        def _safe_sqrt_nonneg(d_iv: iv.mpf) -> iv.mpf:
            return iv.sqrt(iv.mpf([max(mp.mpf(0), d_iv.a), max(mp.mpf(0), d_iv.b)]))

        u_tot = [iv.mpf(0)] * 4
        if x.b <= edges[4].b:
            # Determine which finite panels q in 0..3 need direct integration vs O(1) precomputed series!
            # - x <= 0.05: direct q in {0, 1} + _mom025 on [0.25, inf)
            # - 0.05 < x <= 0.25: direct q in {0, 1, 2} + _mom1 on [1.0, inf)
            # - 0.25 < x <= 2.0:  _lmom005 on [0, 0.05] + direct q in {1, 2, 3} + _mom4 on [4, inf)
            # - 2.0 < x <= 4.0:   _lmom005 on [0, 0.05] + direct q in {1, 2, 3} + [4, 8] + _mom8 on [8, inf)
            if x.b <= edges[1].b:
                q_lo_d, q_hi_d = 0, 2
                uf_r = _eval_right_series_short(x, _mom025, edges[2], 2)
                for k in range(4):
                    u_tot[k] += uf_r[k]
            elif x.b <= edges[2].b:
                q_lo_d, q_hi_d = 0, 3
                uf_r = _eval_right_series_short(x, _mom1, edges[3], 3)
                for k in range(4):
                    u_tot[k] += uf_r[k]
            else:
                q_lo_d, q_hi_d = 1, 4
                ul0 = _eval_left_series_005(x)
                for k in range(4):
                    u_tot[k] += ul0[k]
                if x.b <= 2:
                    uf4 = _eval_right_series_fin(x, _mom4, iv.mpf(4))
                    for k in range(4):
                        u_tot[k] += uf4[k]
                else:
                    s0_4 = iv.mpf(0) if (x.a == edges[4].a and x.b == edges[4].b) else _safe_sqrt_nonneg(edges[4] - x)
                    ua4 = _eval_s_panel_iv(4, x, s0_4, _safe_sqrt_nonneg(iv.mpf(8) - x), +1)
                    uf8 = _eval_right_series_fin(x, _mom8, iv.mpf(8))
                    for k in range(4):
                        u_tot[k] += ua4[k] + uf8[k]

            for q in range(q_lo_d, q_hi_d):
                a_e, b_e = edges[q], edges[q + 1]
                if a_e.b < x.a and x.b < b_e.a:
                    # Self-panel: left + right singular parts + ONE smooth-partner pass over [a_e, b_e]!
                    ua = _eval_s_panel_iv(q, x, iv.mpf(0), _safe_sqrt_nonneg(x - a_e), -1, include_smooth=False)
                    ub = _eval_s_panel_iv(q, x, iv.mpf(0), _safe_sqrt_nonneg(b_e - x), +1, include_smooth=False)
                    usm = _eval_smooth_partner_fin_iv(q, x)
                    for k in range(4):
                        u_tot[k] += ua[k] + ub[k] + usm[k]
                elif x.b <= a_e.b:
                    s0 = iv.mpf(0) if (x.a == a_e.a and x.b == a_e.b) else _safe_sqrt_nonneg(a_e - x)
                    ua = _eval_s_panel_iv(q, x, s0, _safe_sqrt_nonneg(b_e - x), +1, include_smooth=True)
                    for k in range(4):
                        u_tot[k] += ua[k]
                else:
                    s0 = iv.mpf(0) if (x.a == b_e.a and x.b == b_e.b) else _safe_sqrt_nonneg(x - b_e)
                    ua = _eval_s_panel_iv(q, x, s0, _safe_sqrt_nonneg(x - a_e), -1, include_smooth=True)
                    for k in range(4):
                        u_tot[k] += ua[k]
        else:
            # Panel 4 (x > 4): O(1) left series on [0, y_lo] + O(1) right series on [y_hi, inf) + local window [y_lo, y_hi]!
            # Find largest idx_lo with y_grid[idx_lo] <= x/8 (or direct [0, 4] if x < 32)
            if x.a >= 32:
                # Binary search on _y_grid
                lo_i, hi_i = 0, len(_y_grid) - 1
                target_lo = (x / 8).a
                while lo_i < hi_i:
                    mid_i = (lo_i + hi_i + 1) // 2
                    if _y_grid[mid_i].b <= target_lo:
                        lo_i = mid_i
                    else:
                        hi_i = mid_i - 1
                ul = _eval_left_series_grid(x, lo_i)
                for k in range(4):
                    u_tot[k] += ul[k]
                y_left_start = _y_grid[lo_i]
            else:
                for q in range(4):
                    a_e, b_e = edges[q], edges[q + 1]
                    ua = _eval_s_panel_iv(q, x, _safe_sqrt_nonneg(x - b_e), _safe_sqrt_nonneg(x - a_e), -1)
                    for k in range(4):
                        u_tot[k] += ua[k]
                y_left_start = edges[4]

            y_mid_l = iv.mpf(max(y_left_start.b, (x * iv.mpf("0.5")).a))
            if y_mid_l.a > y_left_start.b:
                um_l = _eval_y_smooth_interval_iv(x, y_left_start, y_mid_l)
                for k in range(4):
                    u_tot[k] += um_l[k]

            ua = _eval_s_panel_iv(4, x, iv.mpf(0), _safe_sqrt_nonneg(x - y_mid_l), -1)
            ub = _eval_s_panel_iv(4, x, iv.mpf(0), _safe_sqrt_nonneg(x), +1)
            for k in range(4):
                u_tot[k] += ua[k] + ub[k]

            # Find smallest idx_hi with y_grid[idx_hi] >= 8*x
            lo_i, hi_i = 0, len(_y_grid) - 1
            target_hi = (8 * x).b
            while lo_i < hi_i:
                mid_i = (lo_i + hi_i) // 2
                if _y_grid[mid_i].a >= target_hi:
                    hi_i = mid_i
                else:
                    lo_i = mid_i + 1
            y_right_end = _y_grid[lo_i]
            um_r = _eval_y_smooth_interval_iv(x, 2 * x, y_right_end)
            ur = _eval_right_series_grid(x, lo_i)
            for k in range(4):
                u_tot[k] += um_r[k] + ur[k]

        return (-C_hp * u_tot[0] / x, -C_hp * u_tot[1], -C_hp * u_tot[2], -C_hp * u_tot[3])

    def eval_U_at_0_iv() -> tuple[iv.mpf, iv.mpf]:
        """
        Certified outward-rounded enclosure of (U'(0), U'''(0)):
          U^(k)(0) = -2 * C_hp * int_0^inf y^(-1/2) Theta_ref^(k)(y) dy   (k = 1, 3).
        On finite panels [x_q, x_{q+1}]: y = s^2 gives 2 * Theta^(k)(s^2) ds integrated EXACTLY!
        On [4, inf): _cum_right[0][k][0] IS exact int_4^inf (2/sqrt(y)) Theta^(k)(y) dy!
        """
        acc1 = iv.mpf(0)
        acc3 = iv.mpf(0)
        for q in range(4):
            sa, sb = iv.sqrt(edges[q]), iv.sqrt(edges[q + 1])
            mid, half = (sa + sb) * iv.mpf("0.5"), (sb - sa) * iv.mpf("0.5")
            gl_s = gl_sing_by_q[q]
            for xq, wq in zip(gl_s[0], gl_s[1]):
                s = mid + half * xq
                th = eval_th_jets_panel(q, s * s, order=3)
                wt = 2 * half * wq
                acc1 += wt * th[1]
                acc3 += wt * th[3]
        u1_0 = -C_hp * (2 * acc1 + _cum_right[0][1][0])
        u3_0 = -C_hp * (2 * acc3 + _cum_right[0][3][0])
        return u1_0, u3_0

    def eval_vref_p4_L(x, y_val=None):
        """
        Exact cancellation-free Panel-4 (tcl - v_ref(x)/x, tcl - v_ref'(x), v_ref''(x), v_ref'''(x))
        via the Euler operator L = x d/dx on D = (1-p) + dD, dD = p*eta - 2*beta*s*y*(g'/g),
        where eta = 1/(1+x^2) = y^(1/beta)/17, s = 1 - eta, 1/x^2 = eta/s, and
        tcl - h = tcl * dD / D = O(y).
        Eliminates 2.65-2.65 cancellation in Delta_0/Delta_1 AND 34-digit cancellation / 10^14
        complex-box wrapping in v2/v3 all the way to y = 2^-112 (x ~ 7.5e89)!
        """
        if y_val is not None:
            y = y_val
            eta = (c_pow(y, ib) if isinstance(y, iv.mpc) else (y ** ib)) / R
        else:
            r_sq = 1 + x * x
            eta = 1 / r_sq
            y = (c_pow(r_sq / R, -beta) if isinstance(x, iv.mpc) else ((r_sq / R) ** (-beta)))
        s = 1 - eta
        u = 2 * y - 1
        g = [_iv_cheb_eval(g4_d[k], u) for k in range(5)]
        if isinstance(g[0], iv.mpc):
            if not (s.real.a > 0 and g[0].real.a > 0):
                raise ValueError("Panel-4 Re(s) or Re(g) <= 0 on complex boundary box")
        ig0 = 1 / g[0]
        r1, r2, r3, r4 = g[1] * ig0, g[2] * ig0, g[3] * ig0, g[4] * ig0
        q0_l = r1
        q1_l = r2 - r1 * r1
        q2_l = r3 - 3 * r1 * r2 + 2 * (r1 ** 3)
        q3_l = r4 - 4 * r1 * r3 - 3 * (r2 ** 2) + 12 * (r1 ** 2) * r2 - 6 * (r1 ** 4)
        y2 = y * y
        y3 = y2 * y
        w0 = y * q0_l
        w1 = y * (q0_l + y * q1_l)
        w2 = y * (q0_l + 3 * y * q1_l + y2 * q2_l)
        w3 = y * (q0_l + 7 * y * q1_l + 6 * y2 * q2_l + y3 * q3_l)
        se = s * eta
        s2 = s * s
        s3 = s2 * s
        s4 = s2 * s2
        L1_F = 2 * se * w0 - 2 * beta * s2 * w1
        L2_F = 4 * se * (eta - s) * w0 - 12 * beta * s2 * eta * w1 + 4 * (beta ** 2) * s3 * w2
        L3_F = (
            8 * se * (s2 - 4 * se + eta * eta) * w0
            - 8 * beta * s2 * eta * (7 * eta - 4 * s) * w1
            + 48 * (beta ** 2) * s3 * eta * w2
            - 8 * (beta ** 3) * s4 * w3
        )
        dD = p_bar * eta - 2 * beta * s * w0
        D = (1 - p_bar) + dD
        L1_D = -2 * p_bar * se - 2 * beta * L1_F
        L2_D = 4 * p_bar * se * (s - eta) - 2 * beta * L2_F
        L3_D = -8 * p_bar * se * (s2 - 4 * se + eta * eta) - 2 * beta * L3_F
        if isinstance(D, iv.mpc):
            if not (D.real.a > 0):
                raise ValueError("Panel-4 Re(D) <= 0 on complex boundary box")
        iD = 1 / D
        iD2 = iD * iD
        iD3 = iD2 * iD
        iD4 = iD2 * iD2
        tcl_m_h = tcl * dD * iD
        L1_h = tct * (-L1_D * iD2)
        L2_h = tct * (-L2_D * iD2 + 2 * (L1_D ** 2) * iD3)
        L3_h = tct * (-L3_D * iD2 + 6 * L1_D * L2_D * iD3 - 6 * (L1_D ** 3) * iD4)
        return (tcl_m_h, tcl_m_h - L1_h, (L1_h + L2_h) / x, (L3_h - L1_h) * (eta / s))

    def eval_deltas_at_point_iv(q_branch: int, x: iv.mpf, y_val=None) -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf]:
        """Certified (Delta_0(x)/x, Delta_1(x), Delta_2(x), Delta_3(x)) at x > 0 on branch q_branch."""
        u0_ox, u1, u2, u3 = eval_U_jets_real_iv(x)
        if q_branch == 4:
            tcl_m_h, tcl_m_v1, v2, v3 = eval_vref_p4_L(x, y_val=y_val)
            d0_ox = tcl_m_h + tl_bar * u0_ox
            d1 = tcl_m_v1 + tl_bar * u1
        else:
            th = eval_th_jets_panel(q_branch, x, y_val=y_val, order=4)
            v0, v1, v2, v3 = _iv_vref_jets_from_th(th, tct)
            d0_ox = (tcl + tl_bar * u0_ox) - v0 / x
            d1 = (tcl + tl_bar * u1) - v1
        d2 = tl_bar * u2 - v2
        d3 = tl_bar * u3 - v3
        return d0_ox, d1, d2, d3

    # ------------------------------------------------------------------
    # Certified complex envelope M_k(E_rho) for Delta_k on interior subinterval [xa, xb] of panel q
    # ------------------------------------------------------------------
    def _bound_U_complex_on_box(q: int, zc: iv.mpc) -> list[iv.mpf]:
        """
        Rigorous upper bound on (|U[Theta_ref](zc)/zc|, |U'(zc)|, |U''(zc)|, |U'''(zc)|) for complex zc
        strictly inside open panel q (Re(zc) > x_q, Re(zc) < x_{q+1} for q<4; Re(zc) > 4, |Im zc| < Re(zc)-4 for q=4).
        On panel q == 0, uses exact FTC along [0, zc] (since U(0)=0): |U(zc)/zc| <= sup_{w in [0, zc]} |U'(w)|,
        which is uniformly O(1) all the way down to x = 1e-8!
        """
        re_lo = iv.mpf(zc.real.a)
        re_hi = iv.mpf(zc.real.b)
        im_hi = iv.mpf(max(abs(zc.imag.a), abs(zc.imag.b)))
        out = [iv.mpf(0)] * 4
        u1_seg0 = iv.mpf(0)  # sup_{w in [0, zc]} |U'(w)| / C_hp when q == 0

        # Choose self-interval [a_s, b_s]: panel [x_q, x_{q+1}] for q < 4, or [4, max(8, 2*re_hi)] for q == 4
        if q < 4:
            a_s, b_s = edges[q], edges[q + 1]
            assert re_lo.a > a_s.b and re_hi.b < b_s.a
            # Segment box enclosing z - (z-a)*s^2 for s in [0,1] is contained in convex hull of {z, a_s},
            # i.e. Re in [a_s, re_hi], Im in [-im_hi, im_hi]; similarly right segment in [re_lo, b_s] x [-im_hi, im_hi].
            seg_box = iv.mpc(iv.mpf([a_s.a, b_s.b]), iv.mpf([-im_hi.b, im_hi.b]))
            # The rectangle above bounds |x|. For the polynomials we
            # only need the convex hull of zc and the two endpoints.
            J_u = _self_ellipse_radius(zc,a_s,b_s)
            x_abs_max = abs(seg_box).b
            f_c_sup = []
            for j in range(4):
                s_l1 = iv.mpf(0)
                jp = iv.mpf(1)
                for ck in d_pan[q][j]:
                    s_l1 += abs(ck) * jp
                    jp = jp * J_u
                f_c_sup.append(s_l1)
            th_self_sup = [iv.mpf(x_abs_max) * f_c_sup[0]] + [
                k * f_c_sup[k - 1] + iv.mpf(x_abs_max) * f_c_sup[k] for k in range(1, 4)
            ]
            # Self integral: |2*sqrt(z-a_s)| + |2*sqrt(b_s-z)| + int_{a_s}^{b_s} |z+y|^{-1/2} dy
            fac_self = 2 * abs(c_sqrt(zc - a_s)) + 2 * abs(c_sqrt(b_s - zc)) + (b_s - a_s) / iv.sqrt(re_lo + a_s)
            for k in range(4):
                out[k] += fac_self * th_self_sup[k]
            if q == 0:
                # For any w on segment [0, zc], Re(w) in [0, re_hi], |Im(w)| <= im_hi:
                #   |2*sqrt(w)| <= 2*sqrt(|zc|), |2*sqrt(b_s - w)| <= 2*sqrt(b_s + im_hi),
                #   int_0^{b_s} |w + y|^{-1/2} dy <= int_0^{b_s} y^{-1/2} dy = 2*sqrt(b_s).
                fac_self_0 = 2 * iv.sqrt(abs(zc)) + 2 * iv.sqrt(b_s + im_hi) + 2 * iv.sqrt(b_s)
                u1_seg0 += fac_self_0 * th_self_sup[1]
        else:
            # Panel 4: self interval [a_s, b_s] with a_s = max(4, re_lo/2), b_s = max(8, 2*re_hi).
            # Keeping a_s >= re_lo/2 guarantees Re(x) >> |Im(x)| across the entire self-box!
            a_s = iv.mpf(max(edges[4].b, (re_lo * iv.mpf("0.5")).a))
            b_s = iv.mpf(max(mp.mpf(8), (2 * re_hi).b))
            assert re_lo.a > a_s.b
            # Near-left contribution [0, a_s] for q == 4:
            #   - For even k in {0, 2}: |K_odd(z, y)| <= 2*y / (sqrt(dist_0)*sqrt(re_lo)*(sqrt(re_lo)+sqrt(dist_0)))
            #     with dist_0 = re_lo - a_s > 0 => O(x^{-3/2})!
            #   - For odd k in {1, 3}: exact IBP on [0, a_s] (since Theta^(0)(0)=Theta^(2)(0)=0 and Theta is C^3):
            #     |int_0^{a_s} K_ev(z,y) Th^(k)(y) dy| <= |K_ev(z,a_s)|*|Th^(k-1)(a_s)| + 1.5*(re_lo-a_s)^(-5/2)*int_0^{a_s} y*|Th^(k-1)(y)| dy!
            dist_0 = re_lo - a_s
            assert dist_0.a > 0
            if re_lo.a <= mp.mpf(8):
                # Near x = 4+ (a_s = 4, dist_0 can be ~1e-6): integrate (re_lo - y)^(-1/2) + (re_lo + y)^(-1/2)
                # directly over each finite panel [ae, be] subset [0, 4] (O(1) uniformly as dist_0 -> 0!).
                for qe in range(4):
                    ae, be = edges[qe], edges[qe + 1]
                    fac_qe = 2 * (iv.sqrt(re_lo - ae) - iv.sqrt(re_lo - be) + iv.sqrt(re_lo + be) - iv.sqrt(re_lo + ae))
                    for k in range(4):
                        out[k] += fac_qe * fin_th_sup[qe][k]
            else:
                k_odd_pref = 2 / (iv.sqrt(dist_0) * iv.sqrt(re_lo) * (iv.sqrt(re_lo) + iv.sqrt(dist_0)))
                k_ev_as = 1 / iv.sqrt(dist_0) + 1 / iv.sqrt(re_lo + a_s)
                dk_ev_pref = iv.mpf("1.5") * (dist_0 ** iv.mpf("-2.5"))
                for k in (0, 2):
                    # int_0^4 y*|Th^(k)(y)| dy + int_4^{a_s} y*|Th^(k)(y)| dy
                    i_y_fin = sum((fin_th_sup[qe][k] * (edges[qe + 1] ** 2 - edges[qe] ** 2) * iv.mpf("0.5") for qe in range(4)), iv.mpf(0))
                    i_y_4 = iv.mpf(0)
                    if a_s.a > edges[4].b:
                        # int_4^{a_s} y * Th_far_c[k] * y^(1 - p - k) dy = Th_far_c[k] * int_4^{a_s} y^(2 - p - k) dy
                        e_y = 3 - p_bar - k
                        if e_y.a > 0:
                            i_y_4 = Th_far_c[k] * (a_s ** e_y) / e_y
                        else:
                            i_y_4 = Th_far_c[k] * (edges[4] ** e_y) / (-e_y)
                    out[k] += k_odd_pref * (i_y_fin + i_y_4)
                for k in (1, 3):
                    km = k - 1
                    th_as = Th_far_c[km] * (a_s ** (1 - p_bar - km))
                    i_y_fin = sum((fin_th_sup[qe][km] * (edges[qe + 1] ** 2 - edges[qe] ** 2) * iv.mpf("0.5") for qe in range(4)), iv.mpf(0))
                    i_y_4 = iv.mpf(0)
                    if a_s.a > edges[4].b:
                        e_y = 3 - p_bar - km
                        if e_y.a > 0:
                            i_y_4 = Th_far_c[km] * (a_s ** e_y) / e_y
                        else:
                            i_y_4 = Th_far_c[km] * (edges[4] ** e_y) / (-e_y)
                    out[k] += k_ev_as * th_as + dk_ev_pref * (i_y_fin + i_y_4)

            th_self_sup = [iv.mpf(0)] * 4
            slope_im = (im_hi / re_lo).b
            n_r_self = 8
            r_pts = [a_s * ((b_s / a_s) ** (iv.mpf(j) / n_r_self)) for j in range(n_r_self + 1)]
            for j in range(n_r_self):
                # On both segments [a_s, zc] and [zc, b_s], |Im(w)| / Re(w) <= |Im(zc)| / Re(zc) <= slope_im
                im_j = min(im_hi.b, (r_pts[j + 1] * slope_im).b)
                xb_c = iv.mpc(iv.mpf([r_pts[j].a, r_pts[j + 1].b]), iv.mpf([-im_j, im_j]))
                th_b = eval_th_jets_panel(4, xb_c, order=3)
                for k in range(4):
                    if abs(th_b[k]).b > th_self_sup[k].b:
                        th_self_sup[k] = iv.mpf(abs(th_b[k]).b)
            fac_self = 2 * abs(c_sqrt(zc - a_s)) + 2 * abs(c_sqrt(b_s - zc)) + (b_s - a_s) / iv.sqrt(re_lo + a_s)
            for k in range(4):
                out[k] += fac_self * th_self_sup[k]

        # Exterior finite panels q_ext != q (q_ext in 0..3) — only for q < 4 (q == 4 already integrated [0, a_s] above!)
        if q < 4:
            for qe in range(4):
                if qe == q:
                    continue
                ae, be = edges[qe], edges[qe + 1]
                # Distance from zc to [ae, be]:
                dist_min = (re_lo - be) if be.b < re_lo.a else (ae - re_hi)
                assert dist_min.a > 0, f"Complex box zc touches exterior panel {qe}"
                # int_{ae}^{be} (|z-y|^{-1/2} + |z+y|^{-1/2}) dy <= (be - ae) * (dist_min^{-1/2} + (re_lo + ae)^{-1/2})
                fac_ext = (be - ae) * (1 / iv.sqrt(dist_min) + 1 / iv.sqrt(re_lo + ae))
                for k in range(4):
                    out[k] += fac_ext * fin_th_sup[qe][k]
                if q == 0:
                    fac_ext_0 = (be - ae) * (1 / iv.sqrt(dist_min) + 1 / iv.sqrt(ae))
                    u1_seg0 += fac_ext_0 * fin_th_sup[qe][1]

        # Exterior far tail [y_tail, inf): y_tail = 4 if q < 4 else b_s
        y_tail = edges[4] if q < 4 else b_s
        dist_f = y_tail - re_hi
        assert dist_f.a > 0
        y_2 = iv.mpf(max(hi(y_tail), hi(2 * re_hi)))
        z_abs = abs(zc)
        if y_2.a > y_tail.b:
            assert lo(1 - p_bar) > 0 and hi(-p_bar) < 0
            f_mid = (y_2 - y_tail) * (1 / iv.sqrt(dist_f) + 1 / iv.sqrt(re_lo + y_tail))
            for k in range(4):
                # For k = 0, exponent 1 - p_bar > 0 so y^(1 - p_bar) attains its max on [y_tail, y_2] at y_2;
                # for k >= 1, exponent 1 - p_bar - k < 0 so max is at y_tail.
                y_end = y_2 if k == 0 else y_tail
                out[k] += f_mid * Th_far_c[k] * (y_end ** (1 - p_bar - k))
            if q == 0:
                f_mid_0 = (y_2 - y_tail) * (1 / iv.sqrt(dist_f) + 1 / iv.sqrt(y_tail))
                u1_seg0 += f_mid_0 * Th_far_c[1] * (y_tail ** (-p_bar))
        # Tail [y_2, inf) where y >= 2*re_hi => Re(y - zc) >= y/2 => |y - zc| >= y/2, |y + zc| >= y
        c_odd_c = 2 * z_abs * iv.sqrt(iv.mpf(2)) / (1 + iv.sqrt(iv.mpf("0.5")))
        c_ev_c = iv.sqrt(iv.mpf(2)) + 1
        out[0] += c_odd_c * Th_far_c[0] * (y_2 ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
        out[1] += c_ev_c * Th_far_c[1] * (y_2 ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
        out[2] += c_odd_c * Th_far_c[2] * (y_2 ** (iv.mpf("-1.5") - p_bar)) / (p_bar + iv.mpf("1.5"))
        out[3] += c_ev_c * Th_far_c[3] * (y_2 ** (iv.mpf("-1.5") - p_bar)) / (p_bar + iv.mpf("1.5"))
        if q == 0:
            u1_seg0 += c_ev_c * Th_far_c[1] * (y_2 ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
            u0_ox = min(u1_seg0.b, (out[0] / z_abs).b)
            return [C_hp * iv.mpf(u0_ox), C_hp * out[1], C_hp * out[2], C_hp * out[3]]

        return [C_hp * (out[0] / z_abs), C_hp * out[1], C_hp * out[2], C_hp * out[3]]

    def _safe_rho_for_sub(q: int, sa: iv.mpf, sb: iv.mpf, in_y: bool) -> iv.mpf:
        half = (sb - sa) * iv.mpf("0.5")
        if in_y:
            dist_edge = sa.a
            dist_one = mp.mpf(1) - sb.b
            rho_val = iv.mpf("2.2")
            # Keep |Im(y)| <= min(0.18 * Re(y), 0.03) and stay strictly inside (0, 1) so
            # both |arg(x)| < pi/6 AND degree-48 Panel-4 Chebyshev T_48(2y-1) stays O(100)!
            while True:
                re_over = ((rho_val + 1 / rho_val) * iv.mpf("0.5") - 1) * half.b
                im_max = ((rho_val - 1 / rho_val) * iv.mpf("0.5")) * half.b
                re_lo_y = dist_edge - re_over
                if (
                    re_over <= 0.35 * dist_edge
                    and (dist_one <= 0 or re_over <= 0.40 * dist_one)
                    and re_lo_y > 0
                    and im_max <= 0.18 * re_lo_y
                    and im_max <= mp.mpf("0.03")
                ):
                    break
                rho_val = iv.mpf(1) + (rho_val - 1) * iv.mpf("0.80")
            return rho_val
        if q < 4:
            dist_edge = min((sa - edges[q]).a, (edges[q + 1] - sb).a)
            im_cap = float((iv.mpf("0.06") * (edges[q + 1] - edges[q])).a)
        else:
            dist_edge = (sa - edges[4]).a
            im_cap = float((iv.mpf("0.15") * sa).a)
        rho_val = iv.mpf("2.8")
        while (
            ((rho_val + 1 / rho_val) * iv.mpf("0.5") - 1) * half.b > 0.40 * dist_edge
            or ((rho_val - 1 / rho_val) * iv.mpf("0.5")) * half.b > im_cap
        ):
            rho_val = iv.mpf(1) + (rho_val - 1) * iv.mpf("0.80")
        return rho_val

    def _certify_interior_subinterval(
        q: int,
        xa: iv.mpf,
        xb: iv.mpf,
        n_cheb: int | None,
        rho: iv.mpf,
        in_y: bool = False,
        shift_d1_0: bool = False,
        depth: int = 0,
    ):
        """
        Certify sup_{[xa, xb]} |Delta_0(x)/x|, |Delta_1(x)|, |Delta_2(x)|, |Delta_3(x)|
        (and optionally |Delta_1(x) - Delta_1(0)| if shift_d1_0=True) via degree-n_cheb
        Chebyshev-Lobatto interpolation + certified complex Bernstein-ellipse remainder on E_rho.
        Computes complex envelope M_k FIRST; automatically shrinks rho (or bisects if rho < 1.15)
        whenever M_k wraps to inf or > 1e8, BEFORE evaluating any real Chebyshev nodes!
        """
        # 1. Complex envelope M_k on E_rho([xa, xb]) for Delta_k = v_nl^(k) - v_ref^(k)
        rho_cur = rho
        M_k = None
        for attempt in range(8):
            n_ang_c = 10 if attempt < 2 else 16
            _, bnd = bernstein_upper_half_boxes(xa, xb, rho_cur, n_ang=n_ang_c, n_rad=1)
            M_cand = [iv.mpf(0)] * 4
            ok_box = True
            for z_param in bnd:
                try:
                    if in_y:
                        r_c = R * c_pow(z_param, -ib)
                        xc = c_sqrt(r_c - 1)
                        tm_h, tm_v1, v2_c, v3_c = eval_vref_p4_L(xc, y_val=z_param)
                        u_sup = _bound_U_complex_on_box(q, xc)
                        c0 = (abs(tm_h) + tl_bar * u_sup[0]).b
                        c1 = (abs(tm_v1) + tl_bar * u_sup[1]).b
                        c2 = (tl_bar * u_sup[2] + abs(v2_c)).b
                        c3 = (tl_bar * u_sup[3] + abs(v3_c)).b
                    elif q == 4:
                        xc = z_param
                        tm_h, tm_v1, v2_c, v3_c = eval_vref_p4_L(xc, y_val=None)
                        u_sup = _bound_U_complex_on_box(q, xc)
                        c0 = (abs(tm_h) + tl_bar * u_sup[0]).b
                        c1 = (abs(tm_v1) + tl_bar * u_sup[1]).b
                        c2 = (tl_bar * u_sup[2] + abs(v2_c)).b
                        c3 = (tl_bar * u_sup[3] + abs(v3_c)).b
                    elif q == 0:
                        xc = z_param
                        f_c = eval_f_jets_fin(0, xc, order=4)
                        th_c = tuple([xc * f_c[0]] + [k * f_c[k - 1] + xc * f_c[k] for k in range(1, 5)])
                        if not (th_c[1].real.a > 0):
                            raise ValueError("Panel-0 Re(Theta') <= 0 on complex boundary box")
                        v_c = _iv_vref_jets_from_th(th_c, tct)
                        v0_ox_abs = abs(tct * f_c[0] / th_c[1])
                        u_sup = _bound_U_complex_on_box(q, xc)
                        c0 = (abs(tcl) + tl_bar * u_sup[0] + v0_ox_abs).b
                        c1 = (abs(tcl) + tl_bar * u_sup[1] + abs(v_c[1])).b
                        c2 = (tl_bar * u_sup[2] + abs(v_c[2])).b
                        c3 = (tl_bar * u_sup[3] + abs(v_c[3])).b
                    else:
                        xc = z_param
                        th_c = eval_th_jets_panel(q, xc, order=4)
                        if not (th_c[1].real.a > 0):
                            raise ValueError(f"Panel-{q} Re(Theta') <= 0 on complex boundary box")
                        v_c = _iv_vref_jets_from_th(th_c, tct)
                        v0_ox_abs = abs(v_c[0] / xc)
                        u_sup = _bound_U_complex_on_box(q, xc)
                        c0 = (abs(tcl) + tl_bar * u_sup[0] + v0_ox_abs).b
                        c1 = (abs(tcl) + tl_bar * u_sup[1] + abs(v_c[1])).b
                        c2 = (tl_bar * u_sup[2] + abs(v_c[2])).b
                        c3 = (tl_bar * u_sup[3] + abs(v_c[3])).b
                except Exception:
                    ok_box = False
                    break
                if not all(mp.isfinite(c) for c in (c0, c1, c2, c3)):
                    ok_box = False
                    break
                for k, ck in enumerate((c0, c1, c2, c3)):
                    if ck > M_cand[k].b:
                        M_cand[k] = iv.mpf(ck)
            if ok_box and max(float(M_cand[0].b), float(M_cand[1].b)) < 1e7:
                M_k = M_cand
                break
            rho_cur = iv.mpf(1) + (rho_cur - 1) * iv.mpf("0.75")
            if float(rho_cur.a) < (1.30 if in_y else 1.50):
                break

        if M_k is None:
            assert depth < 5, f"Complex envelope failed even after bisection on q={q}, [{float(xa.a):.3e}, {float(xb.b):.3e}]"
            xm = (xa + xb) * iv.mpf("0.5")
            sL, s1dL = _certify_interior_subinterval(q, xa, xm, n_cheb, _safe_rho_for_sub(q, xa, xm, in_y), in_y=in_y, shift_d1_0=shift_d1_0, depth=depth + 1)
            sR, s1dR = _certify_interior_subinterval(q, xm, xb, n_cheb, _safe_rho_for_sub(q, xm, xb, in_y), in_y=in_y, shift_d1_0=shift_d1_0, depth=depth + 1)
            return [max(sL[k], sR[k]) for k in range(4)], max(s1dL, s1dR)

        rho = rho_cur
        if n_cheb is None:
            if in_y:
                m01 = max(float(M_k[0].b), float(M_k[1].b), 1e-30)
                x_hi_est = iv.sqrt(R * (xa ** (-ib)) - 1)
                m2 = max(float((M_k[2] * (x_hi_est ** (iv.mpf("0.5") + 2 * q0))).b), 1e-30)
                m3 = max(float((M_k[3] * (x_hi_est ** (iv.mpf("1.5") + 2 * q0))).b), 1e-30)
                # By Maximum Modulus Principle on [xa, xb] subset E_rho, if M_k itself already meets
                # target tolerances (true for all small y << 1), return M_k directly with zero real nodes!
                if m01 <= 1e-13 and m2 <= 1e-9 and m3 <= 1e-7 and not shift_d1_0:
                    return [M_k[k].b for k in range(4)], mp.mpf(0)
                req_fac = min(1e-13 / m01, 1e-9 / m2, 1e-7 / m3)
                n_cap = 68
            else:
                m01 = max(float(M_k[0].b), float(M_k[1].b), 1.0)
                m2 = max(float(M_k[2].b), 1.0)
                req_fac = min(1e-14 / m01, 1e-12 / m2)
                n_cap = 56
            n_req = int(math.ceil(math.log(4.0 / (max(1e-300, req_fac) * float(rho.a - 1))) / math.log(float(rho.a))))
            if n_req > n_cap and depth < 5:
                xm = (xa + xb) * iv.mpf("0.5")
                sL, s1dL = _certify_interior_subinterval(q, xa, xm, None, _safe_rho_for_sub(q, xa, xm, in_y), in_y=in_y, shift_d1_0=shift_d1_0, depth=depth + 1)
                sR, s1dR = _certify_interior_subinterval(q, xm, xb, None, _safe_rho_for_sub(q, xm, xb, in_y), in_y=in_y, shift_d1_0=shift_d1_0, depth=depth + 1)
                return [max(sL[k], sR[k]) for k in range(4)], max(s1dL, s1dR)
            n_cheb = max(6 if in_y else 14, min(n_cap, n_req))

        mid = (xa + xb) * iv.mpf("0.5")
        half = (xb - xa) * iv.mpf("0.5")
        vals = [[], [], [], []]
        for j in range(n_cheb + 1):
            u_j = iv.cos(iv.pi * j / n_cheb)
            pt = mid + half * u_j
            if in_y:
                x_pt = iv.sqrt(R * (pt ** (-ib)) - 1)
                d0, d1, d2, d3 = eval_deltas_at_point_iv(4, x_pt, y_val=pt)
            else:
                d0, d1, d2, d3 = eval_deltas_at_point_iv(q, pt)
            vals[0].append(d0)
            vals[1].append(d1)
            vals[2].append(d2)
            vals[3].append(d3)

        # Exact Chebyshev-Lobatto aliasing remainder: 4 * M / ((rho - 1) * rho^n) (Trefethen Thm 4.2/8.2)
        bern_fac = iv.mpf(4) / ((rho - 1) * (rho ** n_cheb))
        sups = []
        s1d_sup = mp.mpf(0)
        for k in range(4):
            cs_k = _dct_cheb_lobatto_iv(vals[k])
            rem_k = (bern_fac * M_k[k]).b
            sups.append((_iv_cheb_l1(cs_k) + iv.mpf(rem_k)).b)
            if k == 1 and shift_d1_0:
                cs1_diff = list(cs_k)
                cs1_diff[0] = cs1_diff[0] - Delta1_0
                s1d_sup = (_iv_cheb_l1(cs1_diff) + iv.mpf(rem_k)).b
        return sups, s1d_sup

    # ------------------------------------------------------------------
    # STEP A: Origin micro-collar [0, delta_0] via exact parity + Taylor degree 3
    # ------------------------------------------------------------------
    u1_0, u3_0 = eval_U_at_0_iv()
    th_0 = eval_th_jets_panel(0, iv.mpf(0), order=5)
    # At x = 0: f_ref'(0) = 0 => th0(0)=0, th1(0)=f0(0)>0, th2(0)=0, th3(0)=3*f2(0), th4(0)=4*f3(0)
    # From th1*r''' + 3*th3*r' = th3 with r'(0)=1: r'''(0) = -2*th3(0)/th1(0), so v_ref'''(0) = -2*tct*th3(0)/th1(0)!
    v1_0 = tct
    v3_0 = -2 * tct * th_0[3] / th_0[1]
    Delta1_0 = tcl + tl_bar * u1_0 - v1_0
    Delta3_0 = tl_bar * u3_0 - v3_0

    def _bound_v4_on_collar_box(q_b: int, box_x: iv.mpf) -> iv.mpf:
        """
        Zero-wrapping outward enclosure of |v_ref''''(x)| on a tiny collar box box_x subset panel q_b.
        Uses 1st-order Taylor-Chebyshev on finite panels (no Clenshaw wrapping!) and 4-jet + crude
        5th-derivative bound on panel 4 near x = 4+.
        """
        xm = iv.mpf(box_x.mid)
        hw = abs(box_x - xm).b
        if q_b < 4:
            if not edges[q_b].b <= xm.a <= xm.b <= edges[q_b+1].a:
                raise ArithmeticError("Taylor center outside its branch")
            fj_m = eval_f_jets_fin(q_b, xm, order=4)
            fj_box = [fj_m[j] + iv.mpf([-1, 1]) * (fin_f_l1[q_b][j + 1] * hw) for j in range(5)]
            fj_box.append(iv.mpf([-1, 1]) * fin_f_l1[q_b][5])
            th_box = [box_x * fj_box[0]] + [k * fj_box[k - 1] + box_x * fj_box[k] for k in range(1, 6)]
            return abs(_iv_vref_jets_from_th(tuple(th_box), tct)[4])
        else:
            # On [4, 4 + delta_j]: evaluate exact 4-jet on box_x (small width ~1e-7 on degree-48 y-poly)
            # and bound |f_4^(5)| conservatively using 5th-order far envelope!
            f4_box = eval_f_jets_far_x(box_x, order=4)
            # Exact 5th-order Faa di Bruno envelope for |f_4^(5)(x)| on x >= 4:
            f5_far_ub = F_far_c[5] * (R ** ((-p_bar - 5) / 2))
            fj_box = list(f4_box) + [iv.mpf([-1, 1]) * f5_far_ub]
            th_box = [box_x * fj_box[0]] + [k * fj_box[k - 1] + box_x * fj_box[k] for k in range(1, 6)]
            return abs(_iv_vref_jets_from_th(tuple(th_box), tct)[4])

    delta_0 = iv.mpf("1e-8")
    # Enclose |v_ref''''| on [0, delta_0] with zero Clenshaw wrapping
    x_col0 = iv.mpf([0, delta_0.b])
    v4_col0 = _bound_v4_on_collar_box(0, x_col0)
    D4_col0 = (tl_U4_glob_sup + abs(v4_col0)).b

    D0_ox_ub = (abs(Delta1_0) + abs(Delta3_0) * (delta_0 ** 2) / 6 + iv.mpf(D4_col0) * (delta_0 ** 3) / 24).b
    D1_ub = (abs(Delta1_0) + abs(Delta3_0) * (delta_0 ** 2) / 2 + iv.mpf(D4_col0) * (delta_0 ** 3) / 6).b
    D1_0_ub = abs(Delta1_0).b
    # (Delta_1(x) - Delta_1(0)) / x^alpha <= |Delta_3(0)| * delta_0^(2-alpha)/2 + D4_col0 * delta_0^(3-alpha)/6
    D1d_05_ub = (abs(Delta3_0) * (delta_0 ** iv.mpf("1.5")) / 2 + iv.mpf(D4_col0) * (delta_0 ** iv.mpf("2.5")) / 6).b
    D1d_10_ub = (abs(Delta3_0) * delta_0 / 2 + iv.mpf(D4_col0) * (delta_0 ** 2) / 6).b
    D1d_15_ub = (abs(Delta3_0) * iv.sqrt(delta_0) / 2 + iv.mpf(D4_col0) * (delta_0 ** iv.mpf("1.5")) / 6).b
    D2_near_x34_ub = (abs(Delta3_0) * (delta_0 ** iv.mpf("0.25")) + iv.mpf(D4_col0) * (delta_0 ** iv.mpf("1.25")) / 2).b
    D3_near_x12_ub = ((abs(Delta3_0) + iv.mpf(D4_col0) * delta_0) * iv.sqrt(delta_0)).b
    D2_mid_ub = mp.mpf(0)
    D2_far_w_ub = mp.mpf(0)
    D3_mid_ub = mp.mpf(0)
    D3_far_w_ub = mp.mpf(0)

    if verbose:
        print(
            f"  [Deltas:0] |Delta_1(0)|<={float(D1_0_ub):.3e}, |Delta_3(0)|<={hi(abs(Delta3_0)):.3e}, "
            f"|Delta_4(0)|<={float(D4_col0):.2e}, D2_near(col0)<={float(D2_near_x34_ub):.3e}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STEP B: Micro-collars at both sides of the 4 joins x_j in {0.05, 0.25, 1, 4}
    # ------------------------------------------------------------------
    delta_j = iv.mpf("1e-6")
    for j_idx in range(1, 5):
        xj = edges[j_idx]
        # U^(0..3)(xj) is continuous across xj! Compute once.
        u0_j, u1_j, u2_j, u3_j = eval_U_jets_real_iv(xj)
        for side, q_b, box_x in [
            ("L", j_idx - 1, iv.mpf([(xj - delta_j).a, xj.b])),
            ("R", j_idx, iv.mpf([xj.a, (xj + delta_j).b])),
        ]:
            th_j = eval_th_jets_panel(q_b, xj, order=4)
            v0_j, v1_j, v2_j, v3_j = _iv_vref_jets_from_th(th_j, tct)
            d0_j = (tcl + tl_bar * u0_j) * xj - v0_j
            d1_j = (tcl + tl_bar * u1_j) - v1_j
            d2_j = tl_bar * u2_j - v2_j
            d3_j = tl_bar * u3_j - v3_j
            v4_b = _bound_v4_on_collar_box(q_b, box_x)
            D4_b = (tl_U4_glob_sup + abs(v4_b)).b

            s0 = (abs(d0_j) + abs(d1_j) * delta_j + abs(d2_j) * (delta_j ** 2) / 2 + abs(d3_j) * (delta_j ** 3) / 6 + iv.mpf(D4_b) * (delta_j ** 4) / 24) / iv.mpf(box_x.a)
            s1 = abs(d1_j) + abs(d2_j) * delta_j + abs(d3_j) * (delta_j ** 2) / 2 + iv.mpf(D4_b) * (delta_j ** 3) / 6
            s2 = abs(d2_j) + abs(d3_j) * delta_j + iv.mpf(D4_b) * (delta_j ** 2) / 2
            s3 = abs(d3_j) + iv.mpf(D4_b) * delta_j

            D0_ox_ub = max(D0_ox_ub, s0.b)
            D1_ub = max(D1_ub, s1.b)
            if q_b == 0:
                s1d = abs(d1_j - Delta1_0) + abs(d2_j) * delta_j + abs(d3_j) * (delta_j ** 2) / 2 + iv.mpf(D4_b) * (delta_j ** 3) / 6
                xl_iv = iv.mpf(box_x.a)
                D1d_05_ub = max(D1d_05_ub, (s1d * (xl_iv ** iv.mpf("-0.5"))).b)
                D1d_10_ub = max(D1d_10_ub, (s1d / xl_iv).b)
                D1d_15_ub = max(D1d_15_ub, (s1d * (xl_iv ** iv.mpf("-1.5"))).b)
                D2_near_x34_ub = max(D2_near_x34_ub, (s2 * (xl_iv ** iv.mpf("-0.75"))).b)
                D3_near_x12_ub = max(D3_near_x12_ub, (s3 * iv.sqrt(iv.mpf(box_x.b))).b)
            else:
                D2_mid_ub = max(D2_mid_ub, s2.b)
                D3_mid_ub = max(D3_mid_ub, s3.b)

    # ------------------------------------------------------------------
    # STEP C: Smooth interior subintervals on Panels 0..3 via Chebyshev + Bernstein
    # ------------------------------------------------------------------
    def _build_two_sided_ladder(a_e: iv.mpf, b_e: iv.mpf, dl: iv.mpf, dr: iv.mpf):
        """Partition [a_e + dl, b_e - dr] into geometric subintervals staying >= width from endpoints & <= h/6."""
        mid_p = (a_e + b_e) * iv.mpf("0.5")
        max_step = (b_e - a_e) / iv.mpf(6)
        pts_l = [a_e + dl]
        step = dl * iv.mpf("2.0")
        while (pts_l[-1] + step).b < mid_p.a:
            pts_l.append(pts_l[-1] + step)
            step = min(step * iv.mpf("3.0"), max_step)
        pts_r = [b_e - dr]
        step = dr * iv.mpf("2.0")
        while (pts_r[-1] - step).a > mid_p.b:
            pts_r.append(pts_r[-1] - step)
            step = min(step * iv.mpf("3.0"), max_step)
        # Split the central gap [pts_l[-1], pts_r[-1]] if larger than max_step
        c_a, c_b = pts_l[-1], pts_r[-1]
        if (c_b - c_a).b > max_step.a:
            n_mid = max(2, int(math.ceil(float((c_b - c_a).b / max_step.a))))
            mid_pts = [c_a + (c_b - c_a) * iv.mpf(j) / n_mid for j in range(1, n_mid)]
        else:
            mid_pts = []
        pts = pts_l + mid_pts + list(reversed(pts_r))
        subs = []
        for i in range(len(pts) - 1):
            if not pts[i + 1].a > pts[i].b:
                raise ArithmeticError("overlapping residual ladder endpoints")
            subs.append((pts[i], pts[i + 1]))
        return subs

    n_subs_total = 0
    for q in range(4):
        dl = delta_0 if q == 0 else delta_j
        dr = delta_j
        h_q = edges[q + 1] - edges[q]
        subs_q = _build_two_sided_ladder(edges[q], edges[q + 1], dl, dr)
        for xa, xb in subs_q:
            # Choose safe rho staying strictly inside (edges[q], edges[q+1]) AND keeping im_hi <= 0.06 * h_q
            # (so B_u = 2*im_hi/h_q <= 0.12 => J_u <= 1.13, zero Clenshaw/th1 wrapping!)
            half = (xb - xa) * iv.mpf("0.5")
            dist_edge = min((xa - edges[q]).a, (edges[q + 1] - xb).a)
            im_cap = float((iv.mpf("0.06") * h_q).a)
            rho_val = iv.mpf("2.8")
            while (
                ((rho_val + 1 / rho_val) * iv.mpf("0.5") - 1) * half.b > 0.40 * dist_edge
                or ((rho_val - 1 / rho_val) * iv.mpf("0.5")) * half.b > im_cap
            ):
                rho_val = iv.mpf(1) + (rho_val - 1) * iv.mpf("0.80")
            sups, s1d = _certify_interior_subinterval(q, xa, xb, None, rho_val, in_y=False, shift_d1_0=(q == 0))
            n_subs_total += 1
            D0_ox_ub = max(D0_ox_ub, sups[0])
            D1_ub = max(D1_ub, sups[1])
            if q == 0:
                D1d_05_ub = max(D1d_05_ub, (iv.mpf(s1d) * (xa ** iv.mpf("-0.5"))).b)
                D1d_10_ub = max(D1d_10_ub, (iv.mpf(s1d) / xa).b)
                D1d_15_ub = max(D1d_15_ub, (iv.mpf(s1d) * (xa ** iv.mpf("-1.5"))).b)
                D2_near_x34_ub = max(D2_near_x34_ub, (iv.mpf(sups[2]) * (xa ** iv.mpf("-0.75"))).b)
                D3_near_x12_ub = max(D3_near_x12_ub, (iv.mpf(sups[3]) * iv.sqrt(xb)).b)
            else:
                D2_mid_ub = max(D2_mid_ub, sups[2])
                D3_mid_ub = max(D3_mid_ub, sups[3])
        if verbose:
            print(
                f"  [Deltas:P{q}] {len(subs_q)} subs done ({time.time()-t0:.1f}s): "
                f"D0/x<={float(D0_ox_ub):.3e}, D1<={float(D1_ub):.3e}, "
                f"D2_near<={float(D2_near_x34_ub):.3e}, D2_mid<={float(D2_mid_ub):.3e}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # STEP D: Panel 4 smooth interior: [4 + delta_j, X_T] and y in [y_c, y(X_T)]
    # ------------------------------------------------------------------
    # 1. Near x = 4+: ladder from 4 + delta_j up to x = 5.0
    x_join4_end = iv.mpf(5)
    pts_4a = [edges[4] + delta_j]
    step = delta_j * iv.mpf("1.5")
    while (pts_4a[-1] + step).b < x_join4_end.a:
        pts_4a.append(pts_4a[-1] + step)
        step = step * iv.mpf("2.2")
    pts_4a.append(x_join4_end)
    for i in range(len(pts_4a) - 1):
        xa, xb = pts_4a[i], pts_4a[i + 1]
        half = (xb - xa) * iv.mpf("0.5")
        dist_e = (xa - edges[4]).a
        rho_val = iv.mpf("2.0")
        while ((rho_val + 1 / rho_val) * iv.mpf("0.5") - 1) * half.b > 0.40 * dist_e:
            rho_val = iv.mpf(1) + (rho_val - 1) * iv.mpf("0.75")
        n_ch = max(16, min(48, int(math.ceil(math.log(4e16 / float(rho_val.a - 1)) / math.log(float(rho_val.a))))))
        sups, _ = _certify_interior_subinterval(4, xa, xb, None, rho_val, in_y=False)
        n_subs_total += 1
        D0_ox_ub = max(D0_ox_ub, sups[0])
        D1_ub = max(D1_ub, sups[1])
        D2_mid_ub = max(D2_mid_ub, sups[2])
        D3_mid_ub = max(D3_mid_ub, sups[3])
    if verbose:
        print(
            f"  [Deltas:P4a] {len(pts_4a)-1} subs [4+dj, 5] done ({time.time()-t0:.1f}s): "
            f"D0/x<={float(D0_ox_ub):.3e}, D1<={float(D1_ub):.3e}, D2_mid<={float(D2_mid_ub):.3e}",
            flush=True,
        )

    # 2. Geometric y_far subintervals from y(5) down to y_c = 2^(-124)
    #    (splitting explicitly at y(X_T) = y(100) so mid [5, 100] and far [100, inf) never mix!)
    y_at_5 = ((1 + x_join4_end ** 2) / R) ** (-beta)
    X_T_iv = iv.mpf(X_T)
    y_at_XT = ((1 + X_T_iv ** 2) / R) ** (-beta)
    y_c_pow = 124
    y_c = iv.mpf(2) ** (-y_c_pow)

    def _y_chain(y_hi_v: iv.mpf, y_lo_v: iv.mpf, ratio_step: float = 1.45):
        pts = [y_hi_v]
        cur = y_hi_v
        r_iv = iv.mpf(str(ratio_step))
        while (cur / r_iv).a > y_lo_v.b:
            cur = cur / r_iv
            pts.append(cur)
        pts.append(y_lo_v)
        return [(pts[i + 1], pts[i]) for i in range(len(pts) - 1)]

    # Mid-far [5, X_T]: y in [y_at_XT, y_at_5] (small step 1.15 keeps im_y <= 0.03 at rho >= 1.6 -> zero T_48 wrap!)
    y_subs_mid = _y_chain(y_at_5, y_at_XT, ratio_step=1.15)
    for ya, yb in y_subs_mid:
        sups, _ = _certify_interior_subinterval(4, ya, yb, None, _safe_rho_for_sub(4, ya, yb, True), in_y=True)
        n_subs_total += 1
        D0_ox_ub = max(D0_ox_ub, sups[0])
        D1_ub = max(D1_ub, sups[1])
        D2_mid_ub = max(D2_mid_ub, sups[2])
        D3_mid_ub = max(D3_mid_ub, sups[3])
    if verbose:
        print(
            f"  [Deltas:P4mid] {len(y_subs_mid)} subs [5, {float(X_T):.0f}] done ({time.time()-t0:.1f}s): "
            f"D0/x<={float(D0_ox_ub):.3e}, D1<={float(D1_ub):.3e}, D2_mid<={float(D2_mid_ub):.3e}",
            flush=True,
        )

    # Far [X_T, X_c]: y in [y_c, y_at_XT]
    # On each y-box [ya, yb], x_hi = sqrt(17 * ya^(-1/beta) - 1)
    y_subs_far = _y_chain(y_at_XT, y_c, ratio_step=1.6)
    exp_d2 = iv.mpf("0.5") + 2 * q0
    exp_d3 = iv.mpf("1.5") + 2 * q0
    for idx_f, (ya, yb) in enumerate(y_subs_far, 1):
        sups, _ = _certify_interior_subinterval(4, ya, yb, None, _safe_rho_for_sub(4, ya, yb, True), in_y=True)
        n_subs_total += 1
        x_hi_b = iv.sqrt(R * (ya ** (-ib)) - 1)
        D0_ox_ub = max(D0_ox_ub, sups[0])
        D1_ub = max(D1_ub, sups[1])
        D2_far_w_ub = max(D2_far_w_ub, (iv.mpf(sups[2]) * (x_hi_b ** exp_d2)).b)
        D3_far_w_ub = max(D3_far_w_ub, (iv.mpf(sups[3]) * (x_hi_b ** exp_d3)).b)
        if verbose and (idx_f % 40 == 0 or idx_f == len(y_subs_far)):
            print(
                f"  [Deltas:P4far {idx_f}/{len(y_subs_far)}] ({time.time()-t0:.1f}s): "
                f"D0/x<={float(D0_ox_ub):.3e}, D1<={float(D1_ub):.3e}, D2_far_w<={float(D2_far_w_ub):.3e}",
                flush=True,
            )

    if verbose:
        print(
            f"  [Deltas:P4] {len(pts_4a)-1 + len(y_subs_mid) + len(y_subs_far)} subs done ({time.time()-t0:.1f}s): "
            f"D2_far_w<={float(D2_far_w_ub):.3e}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STEP E: Far collar y in [0, y_c] (x >= X_c) via Lemma COL + Lemma FD (D4-ii §4.2.4)
    # ------------------------------------------------------------------
    X_c = iv.sqrt(R * (y_c ** (-ib)) - 1)
    # 1. Exact Lemma FD / COL bounds on |U^(k)[Theta_ref](x)| for ALL x >= X_c:
    #    |u_ref(x)| = |U(x)/x| <= C0_u * x^(1/2 - p)
    #    |U'(x)|               <= C1_u * x^(1/2 - p)
    #    |x * U''(x)|          <= C2_u * x^(1/2 - p)
    #    |x^2 * U'''(x)|       <= C3_u * x^(1/2 - p)
    # Moments on [0, 4]:
    I_f_y2_fin = sum((fin_th_sup[q][0] * (edges[q + 1] ** 2 - edges[q] ** 2) / 2 for q in range(4)), iv.mpf(0))
    I_th_y_fin = [
        sum((fin_th_sup[q][k] * (edges[q + 1] ** 2 - edges[q] ** 2) / 2 for q in range(4)), iv.mpf(0))
        for k in range(4)
    ]
    mu_1 = 2 * (iv.sqrt(iv.mpf("0.5")) + 1) + 2 * (iv.sqrt(iv.mpf(3)) - iv.sqrt(iv.mpf("1.5")))
    c1_k = iv.mpf("0.5") * (2 ** iv.mpf("1.5") + 1)
    c2_k = iv.mpf("0.75") * (2 ** iv.mpf("2.5") + 1)
    c_ev_inf = iv.sqrt(iv.mpf(2)) + 1
    c_odd_inf = 2 * iv.sqrt(iv.mpf(2))
    # For x >= X_c >> 8:
    # k = 0 (u_ref = U/x):
    #   (i)  near [0, x/2]: c_odd_inf * x^(-5/2) * (I_f_y2_fin + F_far_c[0] * (x/2)^(3-p)/(3-p))
    #   (ii) mid [x/2, 2x]: (1/x) * (Th_far_c[0] * (2x)^(1-p)) * mu_1 * x^(1/2)   [since 1 - p > 0]
    #   (iii) far [2x, inf): c_odd_inf * F_far_c[0] * (2x)^(0.5-p)/(p-0.5)
    assert lo(1 - p_bar) > 0
    C0_u = C_hp * (
        c_odd_inf * (I_f_y2_fin * (X_c ** (p_bar - 3)) + F_far_c[0] * (iv.mpf("0.5") ** (3 - p_bar)) / (3 - p_bar))
        + Th_far_c[0] * (iv.mpf(2) ** (1 - p_bar)) * mu_1
        + c_odd_inf * F_far_c[0] * (iv.mpf(2) ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
    )
    # k = 1 (odd, Lemma FD):
    #   N_1 = K_even(x, x/2)*|Th(x/2)| + c2_k * x^(-5/2) * int_0^{x/2} y*|Th(y)| dy
    #   K_even(x, x/2) = (sqrt(2) + sqrt(2/3)) * x^(-1/2)
    ke_half = iv.sqrt(iv.mpf(2)) + iv.sqrt(iv.mpf(2) / 3)
    C1_u = C_hp * (
        ke_half * Th_far_c[0] * (iv.mpf("0.5") ** (1 - p_bar))
        + c2_k * (I_th_y_fin[0] * (X_c ** (p_bar - 3)) + Th_far_c[0] * (iv.mpf("0.5") ** (3 - p_bar)) / (3 - p_bar))
        + Th_far_c[1] * (iv.mpf("0.5") ** (-p_bar)) * mu_1
        + c_ev_inf * Th_far_c[1] * (iv.mpf(2) ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
    )
    # k = 2 (even, Lemma FD, multiplied by x):
    #   x * N_2 = c1_k * x^(-1/2) * int_0^{x/2} y*|Th''(y)| dy
    #   On [4, x/2]: y*|Th''(y)| <= Th_far_c[2] * y^(-p), int <= Th_far_c[2] * (x/2)^(1-p)/(1-p)!
    C2_u = C_hp * (
        c1_k * (I_th_y_fin[2] * (X_c ** (p_bar - 1)) + Th_far_c[2] * (iv.mpf("0.5") ** (1 - p_bar)) / (1 - p_bar))
        + Th_far_c[2] * (iv.mpf("0.5") ** (-1 - p_bar)) * mu_1
        + c_ev_inf * Th_far_c[2] * (iv.mpf(2) ** (iv.mpf("-0.5") - p_bar)) / (p_bar + iv.mpf("0.5"))
    )
    # k = 3 (odd, Lemma FD, multiplied by x^2):
    #   x^2 * N_3 = x^2*K_even(x,x/2)*|Th''(x/2)| + c2_k * x^(-1/2) * int_0^{x/2} y*|Th''(y)| dy
    C3_u = C_hp * (
        ke_half * Th_far_c[2] * (iv.mpf("0.5") ** (-1 - p_bar))
        + c2_k * (I_th_y_fin[2] * (X_c ** (p_bar - 1)) + Th_far_c[2] * (iv.mpf("0.5") ** (1 - p_bar)) / (1 - p_bar))
        + Th_far_c[3] * (iv.mpf("0.5") ** (-2 - p_bar)) * mu_1
        + c_ev_inf * Th_far_c[3] * (iv.mpf(2) ** (iv.mpf("-1.5") - p_bar)) / (p_bar + iv.mpf("1.5"))
    )

    # 2. Exact asymptotic reference side on y in [0, y_c]:
    #    Let eta_c = y_c^(1/beta) / 17 (<= 10^(-600) at y_c = 2^(-120)!), s = 1 - eta in [1 - eta_c, 1].
    #    Then Th'/f = 1 - p*s - 2*beta*s*(y*g'/g), so:
    #      v_ref/x - tcl = tct / (Th'/f) - tct/(1-p)
    #    With y in [0, y_c] and eta in [0, eta_c], evaluate directly in interval arithmetic on y_box = [0, y_c]!
    y_col_box = iv.mpf([0, y_c.b])
    eta_col_box = iv.mpf([0, ((y_c ** ib) / R).b])
    s_col = iv.mpf(1) - eta_col_box
    # g4(y) = g4(0) + y * g4'([0, y_c]) => exact enclosure on [0, y_c] without Clenshaw wrapping
    g0_0 = _iv_cheb_eval(g4_d[0], iv.mpf(-1))
    g_col = g0_0 + iv.mpf([-1, 1]) * (g4_l1[1] * y_c)
    assert lo(g_col) > 0
    # Bound |x*f'/f + p| = |p*eta - 2*beta*s*y*g'/g| <= C_r1 * y_c
    # Direct enclosure of v_ref/x - tcl:
    th1_over_f_col = (1 - p_bar) + p_bar * eta_col_box - 2 * beta * s_col * y_col_box * (iv.mpf([-1, 1]) * g4_l1[1] / g_col)
    vref_ox_diff_col = abs(tct / th1_over_f_col - tcl)
    # For v_ref' - tcl, x*v_ref'', x^2*v_ref''':
    # Exact identity: v_ref = tct * x * (f / (f + x*f')) = x * h(y, eta) where h(0, 0) = tcl!
    # By chain rule:
    #   x*d/dx(y) = -2*beta*s*y,  x*d/dx(eta) = -2*s*eta.
    # Bound |x*h'|, |x^2*h''|, |x^3*h'''| directly via s_y = 2*beta*s*y and s_eta = 2*s*eta:
    # Since h(y, eta) = tct / D(y, eta) with D = (1-p) + p*eta - 2*beta*s*y*(g'/g),
    # every derivative x^m d^m D / dx^m (m >= 1) is O(y + eta) <= C_Dm * y_c!
    # Compute explicit certified bounds on |x^m D^(m)| for m = 1, 2, 3 on [0, y_c]:
    D_lb = iv.mpf(lo(th1_over_f_col))
    assert D_lb.a > 0.05
    # Using |x^m (g'/g)^(m)| via G_far_c and g_col:
    # Simpler exact identity: v_ref' - tcl = (v_ref/x - tcl) + x*(v_ref/x)'
    #   and x*(v_ref/x)' = -tct * (x*D') / D^2,
    #   x*v_ref'' = 2*x*(v_ref/x)' + x^2*(v_ref/x)'',
    #   x^2*v_ref''' = 3*x^2*(v_ref/x)'' + x^3*(v_ref/x)'''!
    # Bound |x*d/dx (f^{(k)}/f)|? Even cleaner: evaluate (x*d/dx)^m on (y, eta) jets!
    # Under operator L = x*d/dx:
    #   L(eta) = -2*s*eta, L(s) = 2*s*eta, L(y) = -2*beta*s*y.
    # For any ratio q(y) = g'/g: |q| <= g4_l1[1]/g_lb, |q'| <= g4_l1[2]/g_lb + (g4_l1[1]/g_lb)^2,
    #   |q''| <= g4_l1[3]/g_lb + 3*g4_l1[1]*g4_l1[2]/g_lb^2 + 2*(g4_l1[1]/g_lb)^3,
    #   |q'''| <= g4_l1[4]/g_lb + 4*g4_l1[1]*g4_l1[3]/g_lb^2 + 3*g4_l1[2]^2/g_lb^2 + 12*g4_l1[1]^2*g4_l1[2]/g_lb^3 + 6*(g4_l1[1]/g_lb)^4.
    g_lb = iv.mpf(lo(g_col))
    q0_b = g4_l1[1] / g_lb
    q1_b = g4_l1[2] / g_lb + q0_b ** 2
    q2_b = g4_l1[3] / g_lb + 3 * g4_l1[1] * g4_l1[2] / (g_lb ** 2) + 2 * (q0_b ** 3)
    q3_b = (
        g4_l1[4] / g_lb + 4 * g4_l1[1] * g4_l1[3] / (g_lb ** 2) + 3 * (g4_l1[2] ** 2) / (g_lb ** 2)
        + 12 * (g4_l1[1] ** 2) * g4_l1[2] / (g_lb ** 3) + 6 * (q0_b ** 4)
    )
    # Bound |L^m(eta)| <= (2^m * m!) * eta_c, |L^m(s*y*q(y))| <= (2*beta)^m * ... * y_c (generous valid UB since eta_c << y_c^5 << 1!):
    # Exact operator bounds (using L(s) = 2*s*eta, |L(y)| <= 2*beta*y, |L^2(y)| <= 4*beta*(beta+1)*y, |L^3(y)| <= 8*beta*(beta+1)*(beta+2)*y):
    assert hi(beta) < 0.5, f"STEP E L2_D/L3_D constants assume beta < 0.5, got {float(hi(beta))}"
    eta_hi = iv.mpf(eta_col_box.b)
    # L^1(D) = p*L(eta) - 2*beta*(L(s)*y*q + s*L(y)*(q + y*q'))
    L1_D = p_bar * 2 * eta_hi + 2 * beta * (2 * eta_hi * y_c * q0_b + 2 * beta * y_c * (q0_b + y_c * q1_b))
    # L^2(D): |L^2(eta)| <= 4*(1 + 2*eta_hi)*eta_hi <= 8*eta_hi; |L^2(s*y*q)| <= (2*beta)^2 * y_c * (q0 + 3*y_c*q1 + y_c^2*q2) + 16*eta_hi*y_c*(q0 + y_c*q1)
    L2_D = p_bar * 8 * eta_hi + 2 * beta * (4 * (beta ** 2) * y_c * (q0_b + 3 * y_c * q1_b + (y_c ** 2) * q2_b) + 16 * eta_hi * y_c * (q0_b + y_c * q1_b))
    # L^3(D): |L^3(eta)| <= 48*eta_hi; |L^3(s*y*q)| <= (2*beta)^3 * y_c * (q0 + 7*y_c*q1 + 6*y_c^2*q2 + y_c^3*q3) + 64*eta_hi*y_c*(q0 + 3*y_c*q1 + y_c^2*q2)
    L3_D = p_bar * 48 * eta_hi + 2 * beta * (8 * (beta ** 3) * y_c * (q0_b + 7 * y_c * q1_b + 6 * (y_c ** 2) * q2_b + (y_c ** 3) * q3_b) + 64 * eta_hi * y_c * (q0_b + 3 * y_c * q1_b + (y_c ** 2) * q2_b))
    # Convert L^m(h) for h = tct / D:
    L1_h = tct * L1_D / (D_lb ** 2)
    L2_h = tct * (L2_D / (D_lb ** 2) + 2 * (L1_D ** 2) / (D_lb ** 3))
    L3_h = tct * (L3_D / (D_lb ** 2) + 6 * L1_D * L2_D / (D_lb ** 3) + 6 * (L1_D ** 3) / (D_lb ** 4))
    # Note x*h' = L(h), x^2*h'' = L^2(h) - L(h), x^3*h''' = L^3(h) - 3*L^2(h) + 2*L(h):
    xh1_ub = L1_h
    x2h2_ub = L2_h + L1_h
    x3h3_ub = L3_h + 3 * L2_h + 2 * L1_h

    vref_d1_diff_col = vref_ox_diff_col + xh1_ub
    vref_xd2_col = 2 * xh1_ub + x2h2_ub
    vref_x2d3_col = 3 * x2h2_ub + x3h3_ub

    # Combine U-side (Lemma COL/FD) + v_ref-side on [X_c, inf):
    # Note x^(0.5 - p) = x^(-2*beta) <= X_c^(-2*beta), and for x >= X_c:
    #   x^(exp_d2) * |Delta_2(x)| <= (tl_bar * C2_u * x^(-2*beta) + vref_xd2_col) * x^(exp_d2 - 1)
    # Wait: vref_xd2_col decays like y(x) = ((1+x^2)/17)^(-beta) <= 17^beta * x^(-2*beta)!
    # Keep exact y(x)/y_c scaling: since vref_xd2_col = C_ref2 * y_c (linear in y_c since eta_c << y_c),
    # for x >= X_c, x^(exp_d2 - 1) * y(x) <= X_c^(exp_d2 - 1) * y_c because exp_d2 - 1 - 2*beta = 0.28 - 0.3777 < 0!
    assert hi(exp_d2 - 1 - 2 * beta) < -0.05, "Far exponent must decay faster than x^(-2*beta)"
    assert hi(exp_d3 - 2 - 2 * beta) < -0.05, "Far D3 exponent must decay faster than x^(-2*beta)"
    col_d0_ox = (tl_bar * C0_u * (X_c ** (-2 * beta)) + vref_ox_diff_col).b
    col_d1 = (tl_bar * C1_u * (X_c ** (-2 * beta)) + vref_d1_diff_col).b
    # On [X_c, inf): x^(exp_d2 - 1) * x^(-2*beta) <= X_c^(exp_d2 - 1 - 2*beta),
    # and for vref_xd2_col (which is bounded by (vref_xd2_col / y_c) * y(x) for all x >= X_c since L_D bounds are monotone in y/y_c):
    # Note y(x) / y_c <= (x / X_c)^(-2*beta) * (1 + X_c^(-2))^beta, so x^(exp_d2 - 1) * (y(x)/y_c) <= X_c^(exp_d2 - 1) * (1 + X_c^(-2))^beta!
    x_rat_fac = (iv.mpf(1) + X_c ** (-2)) ** beta
    col_d2_w = (tl_bar * C2_u * (X_c ** (exp_d2 - 1 - 2 * beta)) + vref_xd2_col * x_rat_fac * (X_c ** (exp_d2 - 1))).b
    col_d3_w = (tl_bar * C3_u * (X_c ** (exp_d3 - 2 - 2 * beta)) + vref_x2d3_col * x_rat_fac * (X_c ** (exp_d3 - 2))).b

    D0_ox_ub = max(D0_ox_ub, col_d0_ox)
    D1_ub = max(D1_ub, col_d1)
    D2_far_w_ub = max(D2_far_w_ub, col_d2_w)
    D3_far_w_ub = max(D3_far_w_ub, col_d3_w)

    # Exact FTC + L^inf crossing sharpening for D1d_05, D1d_10, D1d_15 on (0, 0.05]:
    # Since |Delta_1(x) - Delta_1(0)| = |int_0^x Delta_2(t) dt| <= (4/7) * D2_near_x34 * x^(7/4)
    # AND |Delta_1(x) - Delta_1(0)| <= D1 + |Delta_1(0)|, for every alpha in {1/2, 1, 3/2}:
    #   sup_{(0, 0.05]} x^(-alpha) |Delta_1(x) - Delta_1(0)| <= min((4/7)*D2_near*x_*^(7/4-alpha), (D1+D1_0)*x_*^(-alpha))
    # evaluated at the exact crossing point x_* = min(0.05, ((7*(D1 + D1_0)) / (4*D2_near))^(4/7)).
    c_ftc_iv = (iv.mpf(4) / 7) * iv.mpf(D2_near_x34_ub)
    d1_sum_iv = iv.mpf(D1_ub) + iv.mpf(D1_0_ub)
    if lo(c_ftc_iv) > 0:
        x_star_iv = (d1_sum_iv / c_ftc_iv) ** (iv.mpf(4) / 7)
        x_cap_iv = iv.mpf("0.05")
        if x_star_iv.b <= x_cap_iv.a:
            ftc_05 = (c_ftc_iv * (x_star_iv ** iv.mpf("1.25"))).b
            ftc_10 = (c_ftc_iv * (x_star_iv ** iv.mpf("0.75"))).b
            ftc_15 = (c_ftc_iv * (x_star_iv ** iv.mpf("0.25"))).b
        else:
            ftc_05 = (c_ftc_iv * (x_cap_iv ** iv.mpf("1.25"))).b
            ftc_10 = (c_ftc_iv * (x_cap_iv ** iv.mpf("0.75"))).b
            ftc_15 = (c_ftc_iv * (x_cap_iv ** iv.mpf("0.25"))).b
        D1d_05_ub = min(D1d_05_ub, ftc_05)
        D1d_10_ub = min(D1d_10_ub, ftc_10)
        D1d_15_ub = min(D1d_15_ub, ftc_15)

    if verbose:
        print(
            f"  [Deltas:COL] y_c=2^(-{y_c_pow}): col_d0={float(col_d0_ox):.3e}, col_d1={float(col_d1):.3e}, "
            f"col_d2_w={float(col_d2_w):.3e}, col_d3_w={float(col_d3_w):.3e}",
            flush=True,
        )
        print(
            f"  [Deltas:DONE] ({n_subs_total} certified Chebyshev subs, {time.time()-t0:.1f}s): "
            f"D0/x<={float(D0_ox_ub):.3e}, D1<={float(D1_ub):.3e}, D1d_15<={float(D1d_15_ub):.3e}, "
            f"D2_near<={float(D2_near_x34_ub):.3e}, D2_mid<={float(D2_mid_ub):.3e}, D2_far_w<={float(D2_far_w_ub):.3e}",
            flush=True,
        )

    def _up_f(v) -> float:
        return math.nextafter(float(v), math.inf)

    mp.dps, iv.dps = old_mp, old_iv
    return {
        "method": "certified_iv_taylor_collar_cheb_bernstein_col",
        "dps": dps,
        "X_T": float(X_T),
        "q0": q0_str,
        "y_c_pow": y_c_pow,
        "n_cheb_subs": n_subs_total,
        "D0_ox": _up_f(D0_ox_ub),
        "D1": _up_f(D1_ub),
        "D1_0": _up_f(D1_0_ub),
        "D1d_05": _up_f(D1d_05_ub),
        "D1d_10": _up_f(D1d_10_ub),
        "D1d_15": _up_f(D1d_15_ub),
        "D2_near_x34": _up_f(D2_near_x34_ub),
        "D2_mid": _up_f(D2_mid_ub),
        "D2_far_w": _up_f(D2_far_w_ub),
        "D3_near_x12": _up_f(D3_near_x12_ub),
        "D3_mid": _up_f(D3_mid_ub),
        "D3_far_w": _up_f(D3_far_w_ub),
        "D0_ox_str": repr(_up_f(D0_ox_ub)),
        "D1_str": repr(_up_f(D1_ub)),
        "D1_0_str": repr(_up_f(D1_0_ub)),
        "D1d_05_str": repr(_up_f(D1d_05_ub)),
        "D1d_10_str": repr(_up_f(D1d_10_ub)),
        "D1d_15_str": repr(_up_f(D1d_15_ub)),
        "D2_near_x34_str": repr(_up_f(D2_near_x34_ub)),
        "D2_mid_str": repr(_up_f(D2_mid_ub)),
        "D2_far_w_str": repr(_up_f(D2_far_w_ub)),
        "D3_near_x12_str": repr(_up_f(D3_near_x12_ub)),
        "D3_mid_str": repr(_up_f(D3_mid_ub)),
        "D3_far_w_str": repr(_up_f(D3_far_w_ub)),
        "collar_bounds": {
            "col_d0_ox": _up_f(col_d0_ox),
            "col_d1": _up_f(col_d1),
            "col_d2_w": _up_f(col_d2_w),
            "col_d3_w": _up_f(col_d3_w),
        },
        "elapsed_sec": time.time() - t0,
    }


if __name__ == "__main__":
    cap_path = REPO_ROOT / "certs" / "a025_multipanel_cap.json"
    cap_data = json.loads(cap_path.read_text(encoding="utf-8"))
    zref = build_localized_c3_zref(cap_data)
    print(f"Exact localized C^3 z_ref built: l1_by_panel={zref['l1_by_panel_ub']}, total={zref['delta_join_l1_ub']:.3e}")
    ivp_r = build_ivp_from_zref(cap_data, zref, dps=40)
    deltas = certify_reference_deltas_iv(zref, ivp_r, dps=36, verbose=True)
    print(json.dumps({k: v for k, v in deltas.items() if not k.endswith("_str")}, indent=2))
