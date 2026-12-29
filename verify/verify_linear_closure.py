#!/usr/bin/env python3
"""Independent stdlib-only exact-rational checks for conditional HQSW alpha=1/4 linear spectral closure.

Verification scope (explicitly separated):
  1. Proved from scratch in exact rational arithmetic (`fractions.Fraction`):
     - >65-digit rational bracket for pi via Machin's formula.
     - All five six-point cardinal interpolation / stencil-symbol inequalities
       (Lebesgue bound < 231/100, Newton product discrepancy < 1/4, two-variable
       lag interpolation discrepancy < 2/100, one-sided derivative stencil
       discrepancy < 55/1000, and exact mass symbol contraction ||If||_2 <= |f|_h
       with pairing defect < 1/100).
     - Exact degree-7 Bernstein frequency interpolation bounds on
       NODE_GRID = [0, 1, 4, 8, 12, 15, 16]/16 via depth-6 de Casteljau
       subdivision (Lebesgue constant < 5/2 and monic nodal polynomial < 1/3000).
     - >60-digit exact rational evaluation of the analytic diagonal-model phase
       increment Delta arg det S_0(-gamma + i*t) over t in [0, 19] derived
       directly from the checked rational deflation shifts and spectral gap.
     - Exact rational Part-I Q5 radii-polynomial checks, exact dyadic center-to-
       parameter bindings (z_bar +/- r_lo), non-circular rational S_0 root/pole
       contour windings, rigorous upper enclosure of 2*arcsin(q_19), strict
       outward Track-2 component-sum containment, and downstream algebraic
       consistency checks (energy sum, tail_M formula, exterior resolvent lower
       bounds, Riesz triangle inequality).
  2. Authenticated upstream summaries. This verifier does not regenerate the
     underlying interval or binary64 calculations. The upstream global check
     remains REJECTED with open = [8, 4, 1].
     - C^3-joined reference trace identities and adjustment norm delta_join.
     - Directed-interval C++/MPFR exterior composite operator norms & Phi_W(R).
     - Vertical 64-dim surrogate chord, guard, and resolvent bounds.
     - Whole-line Woodbury row summaries (peak_q, outer_by_R.{R, q, qD}, tail_M,
       projections, energy_integrals[0..3]) and Track-2 interior span outputs.
     All three summary certificates in `certs/` are authenticated from single-read
     byte buffers against both `certs/SHA256SUMS-linear.txt` and hard-pinned
     SHA-256 digests (fail-closed on missing, extra, or altered files).
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

EXPECTED_CERT_FILES = (
    "part1_a025_pointwise_witness.json",
    "track1_continuum_dual_cert.json",
    "track2_primary_vertical_sweep_summary.json",
)
ALLOWED_EXTRA_CERTS = frozenset({"part3_track1_nonlinear_blowup_cert.json"})

EXPECTED_LINEAR_SHAS: dict[str, str] = {
    "part1_a025_pointwise_witness.json": "c775c2cb2e8c33dffcbe7bb292049498da984ae92eb7174b91fb62fc0a815924",
    "track1_continuum_dual_cert.json": "34088bfedbee0e9a66ca997de5331dc9367238e8e3042f201be126c77d6d0ff0",
    "track2_primary_vertical_sweep_summary.json": "222a304134c2791e8ae5b5790766f12adf3374fb24e50c7bc0673d6ed714321b",
}

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# Exact rational lower/upper brackets for pi (>65-digit precision, proved from scratch via Machin's formula)
def _atan_small_interval(u: Fraction, terms: int = 50) -> tuple[Fraction, Fraction]:
    """Rigorous alternating-series rational enclosure of atan(u) for 0 < u < 1."""
    _require(Fraction(0) < u < Fraction(1), "u must lie in (0, 1)")
    u2 = u * u
    uk = u
    s = Fraction(0)
    lo = Fraction(0)
    hi = Fraction(0)
    for k in range(2 * terms + 1):
        term = uk / (2 * k + 1)
        if k % 2 == 0:
            s += term
            hi = s
        else:
            s -= term
            lo = s
        uk *= u2
    _require(lo < hi, "invalid alternating bracket")
    return lo, hi


def _prove_pi_bracket() -> tuple[Fraction, Fraction]:
    """Proved >=65-digit exact rational bracket for pi via Machin's identity pi/4 = 4*atan(1/5) - atan(1/239)."""
    a5_lo, a5_hi = _atan_small_interval(Fraction(1, 5), terms=50)
    a239_lo, a239_hi = _atan_small_interval(Fraction(1, 239), terms=20)
    pi_lo = 16 * a5_lo - 4 * a239_hi
    pi_hi = 16 * a5_hi - 4 * a239_lo
    _require(pi_lo < pi_hi and (pi_hi - pi_lo) < Fraction(1, 10**65), "Machin pi precision failure")
    return pi_lo, pi_hi


PI_LO, PI_HI = _prove_pi_bracket()


def _frac_floor_float(q: Fraction) -> float:
    x = float(q)
    while Fraction(x) > q:
        x = math.nextafter(x, -math.inf)
    return x


def _frac_ceil_float(q: Fraction) -> float:
    x = float(q)
    while Fraction(x) < q:
        x = math.nextafter(x, math.inf)
    return x

NODE_GRID = tuple(Fraction(n, 16) for n in (0, 1, 4, 8, 12, 15, 16))

PRIMARY_DEFLATION_SHA = "0cd42e3dd58fcf2ddb49d815b1661bb4f295c134666e9e3dea03a6c3c43c8de9"
AUXILIARY_DEFLATION_SHA = "cf4456581594b0bb519332b3e3665f0c7443a9b1201a14ea644b871986065b56"
EXPECTED_REFERENCE_SHA = "4eaa6743b621377c4023113a93f73e8e3d2975b4331c636ce586b67959902219"


def _as_strict_int(val: Any, name: str) -> int:
    _require(isinstance(val, int) and not isinstance(val, bool), f"{name}: expected int, got {type(val).__name__}")
    return val


def _as_strict_frac(val: Any, name: str) -> Fraction:
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool),
        f"{name}: expected finite number, got {type(val).__name__}",
    )
    if isinstance(val, float):
        _require(math.isfinite(val), f"{name}: non-finite float")
    return Fraction(val)


def _pair_to_frac(val: Any, name: str) -> Fraction:
    _require(isinstance(val, list) and len(val) == 2, f"{name}: expected [num, den]")
    num = _as_strict_int(val[0], f"{name}[0]")
    den = _as_strict_int(val[1], f"{name}[1]")
    _require(den > 0, f"{name}: denominator must be positive")
    return Fraction(num, den)


def _str_pair_to_frac(val: Any, name: str) -> Fraction:
    _require(isinstance(val, list) and len(val) == 2, f"{name}: expected [num_str, den_str]")
    _require(isinstance(val[0], str) and isinstance(val[1], str), f"{name}: expected string pair")
    num = int(val[0])
    den = int(val[1])
    _require(den > 0, f"{name}: denominator must be positive")
    return Fraction(num, den)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _strict_json_load(raw: bytes) -> dict[str, Any]:
    def unique(items):
        obj = dict(items)
        _require(len(items) == len(obj), "duplicate JSON key")
        return obj

    def finite_float(s: str) -> float:
        x = float(s)
        _require(math.isfinite(x), f"non-finite JSON number: {s}")
        return x

    obj = json.loads(raw, object_pairs_hook=unique, parse_float=finite_float, parse_constant=finite_float)
    _require(type(obj) is dict, "top-level JSON must be an object")
    return obj


def _fmt_dec_directed(q: Fraction, places: int, upward: bool, sci: bool = False) -> str:
    """Exact directed decimal formatter: upward=True guarantees dec >= q; upward=False guarantees dec <= q."""
    if not sci:
        scale = 10 ** places
        scaled = q * scale
        k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
        sign = "-" if k < 0 else ""
        ak = abs(k)
        whole, frac = divmod(ak, scale)
        return f"{sign}{whole}.{frac:0{places}d}" if places > 0 else f"{sign}{whole}"
    _require(q > 0, f"scientific directed formatter requires q > 0, got {q}")
    exp = math.floor(math.log10(float(q)))
    while q >= Fraction(10) ** (exp + 1):
        exp += 1
    while q < Fraction(10) ** exp:
        exp -= 1
    scale = 10 ** places
    scaled = q * (10 ** (places - exp)) if places >= exp else q / (10 ** (exp - places))
    k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
    if k >= 10 * scale:
        k //= 10
        exp += 1
    whole, frac = divmod(k, scale)
    return f"{whole}.{frac:0{places}d}e{exp:+03d}" if places > 0 else f"{whole}e{exp:+03d}"


# ---------------------------------------------------------------------------
# Exact pure-Fraction polynomial & Bernstein helpers (zero third-party deps)
# ---------------------------------------------------------------------------

def _poly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    out = [Fraction(0)] * n
    for i, c in enumerate(a):
        out[i] += c
    for i, c in enumerate(b):
        out[i] += c
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    return _poly_add(a, [-c for c in b])


def _poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            out[i + j] += ca * cb
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_scale(a: list[Fraction], s: Fraction) -> list[Fraction]:
    out = [c * s for c in a]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_diff(a: list[Fraction]) -> list[Fraction]:
    if len(a) <= 1:
        return [Fraction(0)]
    return [a[k] * k for k in range(1, len(a))]


def _poly_int_01(a: list[Fraction]) -> Fraction:
    return sum((c / (k + 1) for k, c in enumerate(a)), Fraction(0))


def _poly_eval(a: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(a):
        acc = acc * x + c
    return acc


def _power_to_bernstein_1d(coeffs: list[Fraction], deg: int | None = None) -> list[Fraction]:
    d = max(len(coeffs) - 1, 0) if deg is None else deg
    _require(d >= len(coeffs) - 1, "degree too small for Bernstein conversion")
    out: list[Fraction] = []
    for j in range(d + 1):
        s = Fraction(0)
        for k in range(min(j, len(coeffs) - 1) + 1):
            if coeffs[k] != 0:
                s += coeffs[k] * Fraction(math.comb(j, k), math.comb(d, k))
        out.append(s)
    return out


def _bernstein_bound_1d(coeffs: list[Fraction]) -> Fraction:
    if all(c == 0 for c in coeffs):
        return Fraction(0)
    b = _power_to_bernstein_1d(coeffs)
    return max(abs(v) for v in b)


def _de_casteljau_split(b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    n = len(b)
    work = list(b)
    left = [work[0]]
    right = [work[-1]]
    for _ in range(1, n):
        work = [(work[i] + work[i + 1]) / 2 for i in range(len(work) - 1)]
        left.append(work[0])
        right.append(work[-1])
    right.reverse()
    return left, right


def _lagrange_basis_1d(nodes: tuple[Fraction, ...]) -> list[list[Fraction]]:
    basis: list[list[Fraction]] = []
    for i, xi in enumerate(nodes):
        poly = [Fraction(1)]
        denom = Fraction(1)
        for j, xj in enumerate(nodes):
            if i == j:
                continue
            poly = _poly_mul(poly, [-xj, Fraction(1)])
            denom *= (xi - xj)
        basis.append(_poly_scale(poly, Fraction(1) / denom))
    return basis


# Bivariate polynomial in (x, y) represented as dict[(ix, iy)] -> Fraction
BivPoly = dict[tuple[int, int], Fraction]


def _biv_clean(p: BivPoly) -> BivPoly:
    return {k: v for k, v in p.items() if v != 0}


def _biv_add(a: BivPoly, b: BivPoly) -> BivPoly:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def _biv_mul(a: BivPoly, b: BivPoly) -> BivPoly:
    out: BivPoly = {}
    for (ix, iy), va in a.items():
        for (jx, jy), vb in b.items():
            k = (ix + jx, iy + jy)
            out[k] = out.get(k, Fraction(0)) + va * vb
    return _biv_clean(out)


def _biv_bernstein_bound(p: BivPoly) -> Fraction:
    p = _biv_clean(p)
    if not p:
        return Fraction(0)
    dx = max(ix for ix, _ in p)
    dy = max(iy for _, iy in p)
    best = Fraction(0)
    for ux in range(dx + 1):
        for uy in range(dy + 1):
            s = Fraction(0)
            for (kx, ky), v in p.items():
                if kx <= ux and ky <= uy:
                    s += v * Fraction(math.comb(ux, kx), math.comb(dx, kx)) * Fraction(math.comb(uy, ky), math.comb(dy, ky))
            if abs(s) > best:
                best = abs(s)
    return best


def _poly_z_div_zminus1_6(coeffs_z: list[Any], sub_fn, mul_fn, zero_val) -> list[Any]:
    """Exact polynomial division by (Z - 1)^6 where coefficients lie in a ring."""
    # (Z - 1)^6 = 1 - 6Z + 15Z^2 - 20Z^3 + 15Z^4 - 6Z^5 + Z^6
    div_c = [Fraction(c) for c in (1, -6, 15, -20, 15, -6, 1)]
    rem = list(coeffs_z)
    n = len(rem) - 1
    _require(n >= 6, "polynomial degree < 6 for (Z-1)^6 division")
    q = [zero_val for _ in range(n - 5)]
    for k in range(n, 5, -1):
        lead = rem[k]
        q[k - 6] = lead
        for j in range(7):
            rem[k - 6 + j] = sub_fn(rem[k - 6 + j], mul_fn(lead, div_c[j]))
    for r in rem[:6]:
        _require(r == zero_val, "exact division by (Z-1)^6 has nonzero remainder")
    return q


def prove_cardinal_stencil_symbols() -> dict[str, Any]:
    """Independently re-prove all five six-point cardinal stencil inequalities in exact Fraction arithmetic."""
    nodes = tuple(Fraction(k) for k in range(-2, 4))
    B = _lagrange_basis_1d(nodes)

    # 1. Lebesgue bound < 231/100
    lebesgue = sum((_bernstein_bound_1d(v) for v in B), Fraction(0))
    _require(lebesgue < Fraction(231, 100), f"cardinal Lebesgue bound failed: {float(lebesgue)}")

    # 2. Newton-basis product discrepancy vanishes for i+k < 6 and < 1/4 for all i,k
    N = []
    for i in range(6):
        acc = [Fraction(0)]
        for j, v in enumerate(B):
            acc = _poly_add(acc, _poly_scale(v, Fraction(math.comb(j, i))))
        N.append(acc)
    max_prod = Fraction(0)
    for i, k in itertools.product(range(6), repeat=2):
        lhs = _poly_mul(N[i], N[k])
        rhs = [Fraction(0)]
        for j, v in enumerate(B):
            rhs = _poly_add(rhs, _poly_scale(v, Fraction(math.comb(j, i) * math.comb(j, k))))
        term = _poly_sub(lhs, rhs)
        if i + k < 6:
            _require(all(c == 0 for c in term), f"product discrepancy nonzero for i={i}, k={k}")
        bnd = _bernstein_bound_1d(term)
        _require(bnd < Fraction(1, 4), f"product discrepancy >= 1/4 for i={i}, k={k}")
        if bnd > max_prod:
            max_prod = bnd

    # 3. One-sided derivative stencil discrepancy: (F(x) D(Z) - Z^3 F'(x)) / (Z-1)^6, sum of sup < 55/1000
    D_z = [Fraction(c, 60) for c in (-2, 15, -60, 20, 30, -3)]
    # Multiply F(x, Z) = sum_{j=0}^5 B[j](x) Z^j by D(Z)
    prod_z: list[list[Fraction]] = [[Fraction(0)] for _ in range(11)]
    for j in range(6):
        for m in range(6):
            prod_z[j + m] = _poly_add(prod_z[j + m], _poly_scale(B[j], D_z[m]))
    for j in range(6):
        prod_z[j + 3] = _poly_sub(prod_z[j + 3], _poly_diff(B[j]))
    q_deriv = _poly_z_div_zminus1_6(prod_z, _poly_sub, _poly_scale, [Fraction(0)])
    deriv_sum = sum((_bernstein_bound_1d(v) for v in q_deriv), Fraction(0))
    _require(deriv_sum < Fraction(55, 1000), f"derivative stencil bound failed: {float(deriv_sum)}")

    # 4. Exact mass symbol: int_0^1 F(x, Z) F(x, 1/Z) Z^5 dx - Z^5 = (Z-1)^6 * Q(Z)
    mass_z = [Fraction(0)] * 11
    for i in range(6):
        for j in range(6):
            mass_z[i - j + 5] += _poly_int_01(_poly_mul(B[i], B[j]))
    mass_z[5] -= Fraction(1)
    q_mass = _poly_z_div_zminus1_6(mass_z, lambda a, b: a - b, lambda a, s: a * s, Fraction(0))
    expected_mass = [Fraction(c, 13305600) for c in (939, -10114, 102390, -10114, 939)]
    _require(q_mass == expected_mass, f"mass symbol quotient mismatch: {q_mass}")
    # Positivity on unit circle: Z^{-2} Q(Z) = (102390 - 20228 cos(th) + 1878 cos(2 th)) / 13305600
    # Strictly positive because 102390 > 20228 + 1878 = 22106, and Z^{-3}(Z-1)^6 = -(4 sin^2(th/2))^3 <= 0
    _require(102390 > 2 * 10114 + 2 * 939, "mass symbol non-positivity margin failed")
    pairing_sum = sum((abs(c) for c in q_mass), Fraction(0))
    _require(pairing_sum < Fraction(1, 100), f"pairing defect bound failed: {float(pairing_sum)}")

    # 5. Two-variable lag interpolation: (F(x, Z) F(y, Z) - Z^2 F(x+y, Z)) / (Z-1)^6
    # Substitute y -> (1 - x) * y' so (x, y') in [0, 1]^2 covers x + y <= 1.
    def _biv_from_1d_x(p: list[Fraction]) -> BivPoly:
        return _biv_clean({(k, 0): c for k, c in enumerate(p)})

    def _biv_from_1d_y_sub(p: list[Fraction]) -> BivPoly:
        # Evaluate p((1 - x) * y)
        # ((1 - x) * y)^k = sum_{m=0}^k comb(k, m) (-1)^m x^m y^k
        out: BivPoly = {}
        for k, c in enumerate(p):
            if c == 0:
                continue
            for m in range(k + 1):
                key = (m, k)
                term = c * Fraction(math.comb(k, m) * ((-1) ** m))
                out[key] = out.get(key, Fraction(0)) + term
        return _biv_clean(out)

    def _biv_from_1d_x_plus_sub(p: list[Fraction]) -> BivPoly:
        # Evaluate p(x + (1 - x) * y) = p(y + x*(1 - y))
        base = {(0, 1): Fraction(1), (1, 0): Fraction(1), (1, 1): Fraction(-1)}
        pow_poly: BivPoly = {(0, 0): Fraction(1)}
        out: BivPoly = {}
        for c in p:
            if c != 0:
                out = _biv_add(out, {k: v * c for k, v in pow_poly.items()})
            pow_poly = _biv_mul(pow_poly, base)
        return _biv_clean(out)

    Fx = [_biv_from_1d_x(v) for v in B]
    Fy = [_biv_from_1d_y_sub(v) for v in B]
    Fxy = [_biv_from_1d_x_plus_sub(v) for v in B]

    lag_z: list[BivPoly] = [{} for _ in range(11)]
    for i in range(6):
        for j in range(6):
            lag_z[i + j] = _biv_add(lag_z[i + j], _biv_mul(Fx[i], Fy[j]))
    for j in range(6):
        neg = {k: -v for k, v in Fxy[j].items()}
        lag_z[j + 2] = _biv_add(lag_z[j + 2], neg)

    q_lag = _poly_z_div_zminus1_6(
        lag_z,
        lambda a, b: _biv_add(a, {k: -v for k, v in b.items()}),
        lambda a, s: _biv_clean({k: v * s for k, v in a.items()}),
        {},
    )
    lag_sum = sum((_biv_bernstein_bound(v) for v in q_lag), Fraction(0))
    _require(lag_sum < Fraction(2, 100), f"lag interpolation bound failed: {float(lag_sum)}")

    return {
        "lebesgue_exact_upper": _frac_ceil_float(lebesgue),
        "lebesgue_exact_frac": f"{lebesgue.numerator}/{lebesgue.denominator}",
        "lebesgue_limit": 2.31,
        "product_exact_upper": _frac_ceil_float(max_prod),
        "product_exact_frac": f"{max_prod.numerator}/{max_prod.denominator}",
        "product_limit": 0.25,
        "derivative_exact_upper": _frac_ceil_float(deriv_sum),
        "derivative_exact_frac": f"{deriv_sum.numerator}/{deriv_sum.denominator}",
        "derivative_limit": 0.055,
        "mass_quotient_verified": True,
        "pairing_exact_upper": _frac_ceil_float(pairing_sum),
        "pairing_exact_frac": f"{pairing_sum.numerator}/{pairing_sum.denominator}",
        "pairing_limit": 0.01,
        "lag_exact_upper": _frac_ceil_float(lag_sum),
        "lag_exact_frac": f"{lag_sum.numerator}/{lag_sum.denominator}",
        "lag_limit": 0.02,
    }


def prove_bernstein_degree7_interpolation(depth: int = 6) -> dict[str, Any]:
    """Re-prove degree-7 Lagrange Bernstein bounds on NODE_GRID via exact depth-6 de Casteljau."""
    _require(depth >= 1, "subdivision depth must be >= 1")
    basis = _lagrange_basis_1d(NODE_GRID)
    # Check exact cardinality l_i(t_j) == delta_{ij}
    for i, poly in enumerate(basis):
        for j, tj in enumerate(NODE_GRID):
            expected = Fraction(1) if i == j else Fraction(0)
            _require(_poly_eval(poly, tj) == expected, f"Lagrange cardinality failed at ({i},{j})")

    # Monic nodal polynomial p(t) = prod (t - t_i)
    monic = [Fraction(1)]
    for ti in NODE_GRID:
        monic = _poly_mul(monic, [-ti, Fraction(1)])

    # Convert all 7 basis polynomials (degree 6) and monic polynomial (degree 7) to Bernstein form
    basis_b = [_power_to_bernstein_1d(poly, deg=6) for poly in basis]
    monic_b = _power_to_bernstein_1d(monic, deg=7)

    # Subdivide dyadically to given depth
    cells_basis = [basis_b]
    cells_monic = [monic_b]
    for _ in range(depth):
        next_basis = []
        for grp in cells_basis:
            split_l = []
            split_r = []
            for b in grp:
                bl, br = _de_casteljau_split(b)
                split_l.append(bl)
                split_r.append(br)
            next_basis.append(split_l)
            next_basis.append(split_r)
        cells_basis = next_basis

        next_monic = []
        for mb in cells_monic:
            ml, mr = _de_casteljau_split(mb)
            next_monic.append(ml)
            next_monic.append(mr)
        cells_monic = next_monic

    lebesgue_ub = max(
        sum((max(abs(c) for c in b) for b in grp), Fraction(0))
        for grp in cells_basis
    )
    monic_ub = max(max(abs(c) for c in mb) for mb in cells_monic)
    _require(lebesgue_ub < Fraction(5, 2), f"degree-7 Lebesgue bound >= 5/2: {float(lebesgue_ub)}")
    _require(monic_ub < Fraction(1, 3000), f"degree-7 monic bound >= 1/3000: {float(monic_ub)}")

    return {
        "subdivision_depth": depth,
        "subintervals": 1 << depth,
        "lebesgue_upper": _frac_ceil_float(lebesgue_ub),
        "lebesgue_exact_frac": f"{lebesgue_ub.numerator}/{lebesgue_ub.denominator}",
        "lebesgue_limit": 2.5,
        "monic_upper": _frac_ceil_float(monic_ub),
        "monic_exact_frac": f"{monic_ub.numerator}/{monic_ub.denominator}",
        "monic_limit": _frac_ceil_float(Fraction(1, 3000)),
    }


def compute_exact_s0_phase_0_19(
    deflation_shifts: tuple[Fraction, Fraction] = (Fraction(3, 2), Fraction(1, 2)),
    spectral_gap: Fraction = Fraction(7, 200),
) -> tuple[Fraction, Fraction]:
    """Compute outward >60-digit exact rational enclosure of Delta arg det S_0(-gamma + i*t) on t in [0, 19].

    Derived directly from the checked rational deflation shifts d_j and spectral gap gamma:
    S_0(z) = diag(1/d_j - 1/(z - z_p)) with pole z_p = -1/2 (order 2 in det S_0) and zeros
    lambda_j = z_p + d_j. For each real root/pole a != -gamma along z(t) = -gamma + i*t (t in [0, 19]):
      - if a > -gamma, Re(z - a) = -(a + gamma) < 0, so Delta arg(z - a) = -atan(19 / (a + gamma));
      - if a < -gamma, Re(z - a) = (-gamma - a) > 0, so Delta arg(z - a) = +atan(19 / (-gamma - a)).
    """
    z_p = Fraction(-1, 2)
    t_end = Fraction(19, 1)

    def _atan_pos_interval(x: Fraction) -> tuple[Fraction, Fraction]:
        _require(x > 0, "atan argument must be positive")
        if x > 1:
            a_lo, a_hi = _atan_small_interval(Fraction(1) / x, terms=40)
            return PI_LO / 2 - a_hi, PI_HI / 2 - a_lo
        if x < 1:
            return _atan_small_interval(x, terms=80)
        return PI_LO / 4, PI_HI / 4

    def _factor_delta_arg(a: Fraction) -> tuple[Fraction, Fraction]:
        dx = -spectral_gap - a
        _require(dx != 0, f"model root/pole {a} lies on vertical line Re z = -{spectral_gap}")
        a_lo, a_hi = _atan_pos_interval(t_end / abs(dx))
        return (a_lo, a_hi) if dx > 0 else (-a_hi, -a_lo)

    tot_lo = Fraction(0)
    tot_hi = Fraction(0)
    for d_j in deflation_shifts:
        f_lo, f_hi = _factor_delta_arg(z_p + d_j)
        tot_lo += f_lo
        tot_hi += f_hi
    p_lo, p_hi = _factor_delta_arg(z_p)
    tot_lo -= 2 * p_hi
    tot_hi -= 2 * p_lo
    _require(tot_lo < tot_hi and (tot_hi - tot_lo) < Fraction(1, 10**50), "S0 phase 50-digit precision failure")
    return tot_lo, tot_hi


# ---------------------------------------------------------------------------
# Certificate checks (strict fail-closed, exact rational, zero hardcoded results)
# ---------------------------------------------------------------------------

def verify_sha256_manifest_and_read_buffers(certs_dir: Path) -> tuple[dict[str, str], dict[str, bytes]]:
    manifest_path = certs_dir / "SHA256SUMS-linear.txt"
    _require(manifest_path.is_file(), f"missing manifest: {manifest_path}")
    recorded: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        _require(len(parts) == 2, f"malformed SHA256SUMS-linear line: {line!r}")
        digest, fname = parts[0].strip(), parts[1].strip()
        _require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"bad hex digest for {fname}")
        _require(fname not in recorded, f"duplicate manifest entry: {fname}")
        recorded[fname] = digest

    _require(
        set(recorded.keys()) == set(EXPECTED_CERT_FILES),
        f"manifest file set mismatch: got {sorted(recorded.keys())}, expected {sorted(EXPECTED_CERT_FILES)}",
    )
    actual_jsons = {p.name for p in certs_dir.glob("*.json")}
    unexpected = actual_jsons - (set(EXPECTED_CERT_FILES) | ALLOWED_EXTRA_CERTS)
    missing = set(EXPECTED_CERT_FILES) - actual_jsons
    _require(
        not unexpected and not missing,
        f"unexpected/missing JSON files in certs/: got {sorted(actual_jsons)}",
    )
    buffers: dict[str, bytes] = {}
    for fname, expected_sha in recorded.items():
        fpath = certs_dir / fname
        _require(fpath.is_file(), f"missing certificate file: {fname}")
        raw = fpath.read_bytes()
        got_sha = _sha256_bytes(raw)
        _require(got_sha == expected_sha, f"SHA-256 mismatch for {fname}: got {got_sha}, expected {expected_sha}")
        buffers[fname] = raw
    return recorded, buffers


def verify_part1(cert: dict[str, Any]) -> dict[str, Any]:
    _require(cert.get("schema") == "HQSW/linear-spectral-preprint/part1-pointwise-witness/1", "bad part1 schema")
    _require(cert.get("alpha") == "1/4", "bad alpha")
    _require(cert.get("witness_check") == "Q1_Q5_EXACT_RATIONAL_PASS", "part1 witness_check not Q1_Q5_EXACT_RATIONAL_PASS")
    _require(cert.get("reference_joined_sha256") == EXPECTED_REFERENCE_SHA, "part1 reference_joined_sha256 mismatch")

    lr = cert.get("lean_rationals")
    _require(isinstance(lr, dict), "missing lean_rationals")
    Y = _pair_to_frac(lr.get("Y"), "lean_rationals.Y")
    Z = _pair_to_frac(lr.get("Z"), "lean_rationals.Z")
    Z2 = _pair_to_frac(lr.get("Z2"), "lean_rationals.Z2")
    r_lo = _pair_to_frac(lr.get("r_lo"), "lean_rationals.r_lo")
    r_hi = _pair_to_frac(lr.get("r_hi"), "lean_rationals.r_hi")

    _require(Y > 0 and Z > 0 and Z2 > 0, "lean_rationals must be positive")
    _require(Fraction(0) < r_lo < r_hi, "require 0 < r_lo < r_hi")
    _require(Z < 1, "Z must be < 1")

    # Exact Q5 nominal and 1%-inflated radii-polynomial checks
    s_lo = Y / r_lo + Z + Z2 * r_lo
    s_hi = Y / r_hi + Z + Z2 * r_hi
    _require(s_lo < 1, f"Q5 nominal S(r_lo) >= 1: {float(s_lo)}")
    _require(s_hi < 1, f"Q5 nominal S(r_hi) >= 1: {float(s_hi)}")
    infl = Fraction(101, 100)
    _require(infl * s_lo < 1, f"Q5 1%-inflated S(r_lo) >= 1: {float(infl * s_lo)}")
    _require(infl * s_hi < 1, f"Q5 1%-inflated S(r_hi) >= 1: {float(infl * s_hi)}")

    # Compare stored bounds against lean_rationals (conservative outward direction, zero epsilon)
    bs = cert.get("bounds_summary")
    _require(isinstance(bs, dict), "missing bounds_summary")
    Y_hi = _as_strict_frac(bs["Y"]["hi"], "bounds_summary.Y.hi")
    Z0_hi = _as_strict_frac(bs["Z0"]["hi"], "bounds_summary.Z0.hi")
    Z1_hi = _as_strict_frac(bs["Z1"]["hi"], "bounds_summary.Z1.hi")
    Z_hi = _as_strict_frac(bs["Z"]["hi"], "bounds_summary.Z.hi")
    Z2_hi = _as_strict_frac(bs["Z2"]["hi"], "bounds_summary.Z2.hi")
    _require(Y_hi <= Y, "bounds_summary.Y.hi exceeds lean_rationals.Y")
    _require(Z0_hi + Z1_hi <= Z, "Z0_hi + Z1_hi exceeds lean_rationals.Z")
    _require(Z_hi <= Z, "bounds_summary.Z.hi exceeds lean_rationals.Z")
    _require(Z2_hi <= Z2, "bounds_summary.Z2.hi exceeds lean_rationals.Z2")

    # Joined reference radius bound
    delta_join = _as_strict_frac(cert.get("delta_join_l1_ub"), "delta_join_l1_ub")
    r_lo_ub = _as_strict_frac(cert.get("r_lo_ub"), "r_lo_ub")
    r_ref_ub = _as_strict_frac(cert.get("r_ref_ub"), "r_ref_ub")
    _require(r_lo_ub >= r_lo and delta_join > 0 and r_ref_ub >= r_lo_ub + delta_join, "r_ref_ub inconsistent with r_lo + delta_join")
    _require(r_ref_ub < r_hi, "joined r_ref_ub exceeds uniqueness radius r_hi")

    # Exact self-similar parameter identities on exact 203-bit dyadic intervals + outward binary64 checks
    cp = cert.get("certified_parameters")
    _require(isinstance(cp, dict), "missing certified_parameters")

    def _exact_iv_pair(rec: Any, name: str) -> tuple[Fraction, Fraction]:
        _require(isinstance(rec, dict) and "exact_iv" in rec, f"{name}: missing exact_iv")
        eiv = rec["exact_iv"]
        _require(isinstance(eiv, list) and len(eiv) == 2, f"{name}.exact_iv: expected pair")
        out = []
        for idx, tup in enumerate(eiv):
            _require(isinstance(tup, list) and len(tup) == 4, f"{name}.exact_iv[{idx}]: expected 4-tuple")
            sign = _as_strict_int(tup[0], f"{name}.exact_iv[{idx}][0]")
            man = _as_strict_int(tup[1], f"{name}.exact_iv[{idx}][1]")
            exp = _as_strict_int(tup[2], f"{name}.exact_iv[{idx}][2]")
            _require(sign in (0, 1) and man >= 0, f"{name}.exact_iv[{idx}]: invalid sign/mantissa")
            val = Fraction(man) * (Fraction(2) ** exp) if exp >= 0 else Fraction(man, 1 << (-exp))
            out.append(-val if sign else val)
        elo, ehi = out[0], out[1]
        _require(elo < ehi, f"{name}.exact_iv: inverted")
        flo = _as_strict_frac(rec.get("lo"), f"{name}.lo")
        fhi = _as_strict_frac(rec.get("hi"), f"{name}.hi")
        _require(flo <= elo and fhi >= ehi, f"{name}: float [{float(flo)}, {float(fhi)}] does not enclose exact_iv")
        return elo, ehi

    def _dyadic_3tuple(tup: Any, name: str) -> Fraction:
        _require(isinstance(tup, list) and len(tup) == 3, f"{name}: expected 3-tuple")
        sign = _as_strict_int(tup[0], f"{name}[0]")
        man = _as_strict_int(tup[1], f"{name}[1]")
        exp = _as_strict_int(tup[2], f"{name}[2]")
        _require(
            sign in (0, 1) and man >= 0 and abs(exp) <= 16384 and (man % 2 == 1 or (sign == man == exp == 0)),
            f"{name}: noncanonical dyadic 3-tuple",
        )
        val = Fraction(man) * (Fraction(2) ** exp) if exp >= 0 else Fraction(man, 1 << (-exp))
        return -val if sign else val

    zb = cert.get("z_bar_p_lam0_exact")
    _require(isinstance(zb, list) and len(zb) == 2, "missing z_bar_p_lam0_exact pair")
    p_bar = _dyadic_3tuple(zb[0], "z_bar_p_lam0_exact[0]")
    lam0_bar = _dyadic_3tuple(zb[1], "z_bar_p_lam0_exact[1]")

    p_lo, p_hi = _exact_iv_pair(cp.get("p"), "p")
    b_lo, b_hi = _exact_iv_pair(cp.get("beta_inf"), "beta_inf")
    cl_lo, cl_hi = _exact_iv_pair(cp.get("tilde_c_l"), "tilde_c_l")
    ct_lo, ct_hi = _exact_iv_pair(cp.get("tilde_c_theta"), "tilde_c_theta")
    lam_lo, lam_hi = _exact_iv_pair(cp.get("lam0"), "lam0")

    # Bind p and lam0 intervals directly to authenticated dyadic center +/- r_lo (matching scripts/p1b_inputs.py)
    _require(p_bar - r_lo > Fraction(1, 2), "p_bar - r_lo <= 1/2")
    _require(p_lo <= p_bar - r_lo and p_hi >= p_bar + r_lo, "p interval misses z_bar_p +/- r_lo")
    _require((p_hi - p_lo) <= 2 * r_lo + Fraction(1, 10**30), "p interval unexpectedly wide relative to 2*r_lo")
    _require(lam_lo <= lam0_bar - r_lo and lam_hi >= lam0_bar + r_lo, "lam0 interval misses z_bar_lam0 +/- r_lo")
    _require((lam_hi - lam_lo) <= 2 * r_lo + Fraction(1, 10**30), "lam0 interval unexpectedly wide relative to 2*r_lo")

    _require(Fraction(1, 2) < p_lo < p_hi < Fraction(1), "p interval outside (1/2, 1)")
    _require(b_lo <= (p_lo - Fraction(1, 2)) / 2 and b_hi >= (p_hi - Fraction(1, 2)) / 2, "beta_inf does not enclose (p - 1/2)/2")
    _require(cl_lo <= Fraction(1) / (p_hi - Fraction(1, 2)) and cl_hi >= Fraction(1) / (p_lo - Fraction(1, 2)), "tilde_c_l does not enclose 1/(p - 1/2)")
    _require(ct_lo <= (cl_lo - 2) / 2 and ct_hi >= (cl_hi - 2) / 2, "tilde_c_theta does not enclose (tilde_c_l - 2)/2")
    _require(Fraction(3) < lam_lo < lam_hi < Fraction(4), "lam0 interval out of expected range")

    return {
        "S_r_lo_nominal": _frac_ceil_float(s_lo),
        "S_r_hi_nominal": _frac_ceil_float(s_hi),
        "S_r_hi_inflated_1pct": _frac_ceil_float(infl * s_hi),
        "radius_ratio": _frac_floor_float(r_hi / r_lo),
    }


def _derive_unique_integer_in_interval(lo: Fraction, hi: Fraction, name: str) -> int:
    _require(lo <= hi, f"{name}: inverted interval [{lo}, {hi}]")
    # Integer n satisfies lo <= n <= hi iff ceil(lo) <= n <= floor(hi)
    n_lo = math.ceil(lo)
    n_hi = math.floor(hi)
    _require(n_lo == n_hi, f"{name}: interval [{float(lo)}, {float(hi)}] does not isolate a unique integer")
    return n_lo


def _derive_s0_model_winding(
    deflation_shifts: tuple[Fraction, Fraction],
    spectral_gap: Fraction,
    outer_radius: Fraction,
) -> list[int]:
    """Non-circular exact rational derivation of det S_0(z) CCW windings on (half-disk_R, Gamma_1, Gamma_0).

    Diagonal model: S_0(z) = diag(1/d_j - 1/(z - z_p)) with pole z_p = -1/2 (order 2 in det S_0)
    and simple zeros lambda_j = z_p + d_j derived strictly from the checked rational shifts d_j.
    Contours:
      - Half-disk Omega_R = {Re z > -gamma, |z + gamma| < R}
      - Circle Gamma_1 = {1 + (7/20) e^{i theta}}
      - Circle Gamma_0 = {1/50 + (1/20) e^{i theta}}
    """
    z_p = Fraction(-1, 2)
    zeros = [z_p + d for d in deflation_shifts]
    poles = [(z_p, 2)]

    def _halfdisk_indicator(x: Fraction) -> int:
        # Real point x lies strictly inside Omega_R iff -gamma < x < R - gamma
        left = -spectral_gap
        right = outer_radius - spectral_gap
        _require(x != left and x != right, f"model root/pole {x} lies on half-disk boundary")
        return 1 if (left < x < right) else 0

    def _circle_indicator(x: Fraction, center: Fraction, radius: Fraction) -> int:
        dist = abs(x - center)
        _require(dist != radius, f"model root/pole {x} lies on circle boundary ({center}, {radius})")
        return 1 if dist < radius else 0

    w_hd = sum(_halfdisk_indicator(z0) for z0 in zeros) - sum(m * _halfdisk_indicator(p0) for p0, m in poles)
    w_c1 = sum(_circle_indicator(z0, Fraction(1), Fraction(7, 20)) for z0 in zeros) - sum(
        m * _circle_indicator(p0, Fraction(1), Fraction(7, 20)) for p0, m in poles
    )
    w_c0 = sum(_circle_indicator(z0, Fraction(1, 50), Fraction(1, 20)) for z0 in zeros) - sum(
        m * _circle_indicator(p0, Fraction(1, 50), Fraction(1, 20)) for p0, m in poles
    )
    return [w_hd, w_c1, w_c0]


def verify_track1(cert: dict[str, Any]) -> dict[str, Any]:
    _require(cert.get("schema") == "HQSW/linear-spectral-preprint/track1-continuum-dual/1", "bad track1 schema")
    _require(cert.get("reference_joined_sha256") == EXPECTED_REFERENCE_SHA, "track1 reference_joined_sha256 mismatch")
    _require(_pair_to_frac(cert.get("weight_exponent_frac"), "weight_exponent_frac") == Fraction(31, 25), "weight_exponent != 31/25")
    gamma_gap = _pair_to_frac(cert.get("spectral_gap_frac"), "spectral_gap_frac")
    _require(gamma_gap == Fraction(7, 200), "spectral_gap != 7/200")
    beta_lyap = _pair_to_frac(cert.get("lyapunov_shift_frac"), "lyapunov_shift_frac")
    _require(beta_lyap == Fraction(3, 100), "lyapunov_shift != 3/100")
    dshifts_raw = cert.get("deflation_shifts_frac")
    _require(isinstance(dshifts_raw, list) and len(dshifts_raw) == 2, "missing deflation_shifts_frac")
    deflation_shifts = (_pair_to_frac(dshifts_raw[0], "deflation_shifts_frac[0]"), _pair_to_frac(dshifts_raw[1], "deflation_shifts_frac[1]"))
    _require(deflation_shifts == (Fraction(3, 2), Fraction(1, 2)), "deflation_shifts_frac != [(3,2), (1,2)]")
    _require(cert.get("audit_scope") == "gram_bernstein_interpolation_and_row_summary_exact_rational", "unexpected audit_scope")
    _require(cert.get("spatial_certification") == "wood_paths_exact_rational_gram__wood_model_residuals_pinned_producer", "unexpected spatial_certification")
    _require(_as_strict_int(cert.get("self_attacks_rejected"), "self_attacks_rejected") == 39, "self_attacks_rejected != 39")
    _require(cert.get("skeptic_replayed") is True, "skeptic_replayed must be True")

    # Exterior closure checks across all archived radii
    phi19 = _as_strict_frac(cert.get("exterior_revised_ball_upper_R19"), "exterior_revised_ball_upper_R19")
    phi20 = _as_strict_frac(cert.get("exterior_revised_ball_upper_R20"), "exterior_revised_ball_upper_R20")
    phi60 = _as_strict_frac(cert.get("exterior_revised_ball_upper_R60"), "exterior_revised_ball_upper_R60")
    phi80 = _as_strict_frac(cert.get("exterior_revised_ball_upper_R80"), "exterior_revised_ball_upper_R80")
    phi100 = _as_strict_frac(cert.get("exterior_revised_ball_upper_R100"), "exterior_revised_ball_upper_R100")
    phi_by_R = {"19": phi19, "20": phi20, "60": phi60, "80": phi80, "100": phi100}
    add20_lo = _as_strict_frac(cert.get("exterior_additive_obstruction_lower_R20"), "exterior_additive_obstruction_lower_R20")
    _require(Fraction(0) < phi100 < phi80 < phi60 < phi20 < phi19 < Fraction(95, 100), "exterior closure failed across R=19..100")
    _require(add20_lo > Fraction(1), "additive obstruction at R=20 must exceed 1")

    eg40 = cert.get("exterior_global40")
    _require(isinstance(eg40, dict), "missing exterior_global40")
    gap0_lb = _as_strict_frac(eg40.get("gap0_lb"), "exterior_global40.gap0_lb")
    _require(gap0_lb >= Fraction(12694, 100000), "exterior gap0_lb below 0.12694")

    d2_inf = _as_strict_frac(cert.get("exterior_d2_inf_upper"), "exterior_d2_inf_upper")
    knl_ub = _as_strict_frac(cert.get("nonlocal_kernel_norm_upper"), "nonlocal_kernel_norm_upper")
    c_p_theoretical = Fraction(1) / (2 * (d2_inf + knl_ub + beta_lyap))

    systems = cert.get("systems")
    _require(isinstance(systems, dict) and set(systems.keys()) == {"primary", "auxiliary"}, "systems must be {primary, auxiliary}")

    expected_meta = {
        "primary": (PRIMARY_DEFLATION_SHA, 69, 24, [0.0, 19.0], 552, Fraction(529), Fraction(95, 100), Fraction(65, 100)),
        "auxiliary": (AUXILIARY_DEFLATION_SHA, 104, 16, [0.0, 20.0], 764, Fraction(542), Fraction(85, 100), Fraction(35, 100)),
    }

    derived: dict[str, Any] = {}
    for sys_name, (exp_sha, exp_panels, exp_deg, exp_vint, exp_comp, exp_rcap, exp_rho_lim, exp_seg_lim) in expected_meta.items():
        s = systems[sys_name]
        _require(isinstance(s, dict), f"{sys_name}: expected dict")
        _require(s.get("deflation_sha256") == exp_sha, f"{sys_name}: deflation SHA mismatch (possible label swap)")
        _require(_as_strict_int(s.get("mesh_panels"), f"{sys_name}.mesh_panels") == exp_panels, f"{sys_name}: mesh_panels mismatch")
        _require(_as_strict_int(s.get("mesh_degree"), f"{sys_name}.mesh_degree") == exp_deg, f"{sys_name}: mesh_degree mismatch")
        _require(s.get("vertical_interval") == exp_vint, f"{sys_name}: vertical_interval mismatch")
        _require(_as_strict_int(s.get("vertical_comparison_intervals"), f"{sys_name}.vertical_comparison_intervals") == exp_comp, f"{sys_name}: vertical_comparison_intervals mismatch")

        # Derive deflated winding integer strictly from verified interval (never hardcoded)
        w_iv = s.get("deflated_winding_ccw_interval")
        _require(isinstance(w_iv, list) and len(w_iv) == 2, f"{sys_name}: bad deflated_winding_ccw_interval")
        w_lo = _as_strict_frac(w_iv[0], f"{sys_name}.deflated_winding[0]")
        w_hi = _as_strict_frac(w_iv[1], f"{sys_name}.deflated_winding[1]")
        _require(w_hi - w_lo < Fraction(1, 1000), f"{sys_name}: deflated winding interval too wide")
        deflated_winding = _derive_unique_integer_in_interval(w_lo, w_hi, f"{sys_name}.deflated_winding")
        _require(deflated_winding == 0, f"{sys_name}: nonzero deflated winding {deflated_winding}")

        # Vertical peak & deflated resolvent / Kato / Poisson tail checks
        vpeak = s["vertical_peak"]
        _require(_as_strict_frac(vpeak["rho"], f"{sys_name}.vpeak.rho") < exp_rho_lim, f"{sys_name}: Schur rho limit breached")
        _require(_as_strict_frac(vpeak["seg"], f"{sys_name}.vpeak.seg") < exp_seg_lim, f"{sys_name}: segment limit breached")
        _require(_as_strict_frac(vpeak["d"], f"{sys_name}.vpeak.d") < Fraction(9, 10), f"{sys_name}: complementary block d >= 0.90")

        r_hp = _as_strict_frac(s["deflated_halfplane_resolvent_upper"], f"{sys_name}.r_hp")
        r_cap = _as_strict_frac(s["deflated_halfplane_cap"], f"{sys_name}.r_cap")
        _require(r_cap == exp_rcap and Fraction(0) < r_hp < r_cap, f"{sys_name}: deflated halfplane resolvent cap breached")
        kato = _as_strict_frac(s["kato_ball_transfer_upper"], f"{sys_name}.kato")
        _require(Fraction(0) < kato < Fraction(1, 4), f"{sys_name}: Kato transfer >= 0.25")

        # Poisson tail on strip width 0.005 outside buffer 0.1: R_cap * 2 * (1/200) / ((1/10) * PI_LO) < 18
        poisson_tail = r_cap * Fraction(2) * Fraction(1, 200) / (Fraction(1, 10) * PI_LO)
        _require(poisson_tail < Fraction(18), f"{sys_name}: Poisson tail >= 18")

        # Radius-19 arc checks
        arc = s["contour_arc_R19"]
        _require(_as_strict_frac(arc["full"], f"{sys_name}.arc.full") < Fraction(95, 100), f"{sys_name}: arc full >= 0.95")
        _require(_as_strict_frac(arc["compression"], f"{sys_name}.arc.compression") < Fraction(95, 100), f"{sys_name}: arc compression >= 0.95")
        _require(_as_strict_frac(arc["unweighted"], f"{sys_name}.arc.unweighted") < Fraction(1), f"{sys_name}: arc unweighted >= 1")

        # Woodbury & Riesz & Plancherel-Lyapunov checks
        wb = s["woodbury"]
        _require(_as_strict_int(wb["nodes_checked"], f"{sys_name}.nodes_checked") == 172, f"{sys_name}: nodes_checked != 172")
        _require(_as_strict_int(wb["rows_checked"], f"{sys_name}.rows_checked") == 596, f"{sys_name}: rows_checked != 596")

        peaks = wb["peak_q"]
        _require(set(peaks.keys()) == {"count", "energy", "one", "zero", "outside"}, f"{sys_name}: missing peak_q keys")
        max_q = Fraction(0)
        for pk_name, pk_val in peaks.items():
            q_val = _as_strict_frac(pk_val, f"{sys_name}.peak_q.{pk_name}")
            _require(Fraction(0) < q_val < Fraction(7, 10), f"{sys_name}: peak_q.{pk_name} >= 0.70")
            if q_val > max_q:
                max_q = q_val

        # Validate every required outer_by_R row on BOTH systems (R, q, qD, monotonicity, consistency with peak_q.outside & tail_M)
        expected_outer_radii = ("19", "20", "60", "80", "100") if sys_name == "primary" else ("60", "80", "100")
        _require(_as_strict_int(wb.get("outer_checked"), f"{sys_name}.outer_checked") == len(expected_outer_radii), f"{sys_name}: outer_checked mismatch")
        outer_by_R = wb.get("outer_by_R")
        _require(isinstance(outer_by_R, dict) and set(outer_by_R.keys()) == set(expected_outer_radii), f"{sys_name}: outer_by_R keys mismatch")
        prev_R_val: Fraction | None = None
        prev_q_val: Fraction | None = None
        prev_qD_val: Fraction | None = None
        max_outer_q = Fraction(0)
        for r_str in expected_outer_radii:
            row = outer_by_R[r_str]
            _require(isinstance(row, dict) and set(row.keys()) == {"R", "q", "qD"}, f"{sys_name}.outer_by_R[{r_str}]: bad schema")
            row_R = _as_strict_frac(row["R"], f"{sys_name}.outer_by_R[{r_str}].R")
            row_q = _as_strict_frac(row["q"], f"{sys_name}.outer_by_R[{r_str}].q")
            row_qD = _as_strict_frac(row["qD"], f"{sys_name}.outer_by_R[{r_str}].qD")
            r_ext_lb = Fraction(1) / (gap0_lb * (Fraction(1) - phi_by_R[r_str]))
            _require(row_R >= r_ext_lb, f"{sys_name}.outer_by_R[{r_str}].R below exterior resolvent lower bound")
            _require(Fraction(0) < row_q < Fraction(7, 10), f"{sys_name}.outer_by_R[{r_str}].q >= 0.70")
            _require(Fraction(0) < row_qD < Fraction(1, 2), f"{sys_name}.outer_by_R[{r_str}].qD >= 0.50")
            if prev_R_val is not None:
                _require(row_R < prev_R_val, f"{sys_name}.outer_by_R[{r_str}].R not strictly decreasing with R")
                _require(row_q < prev_q_val, f"{sys_name}.outer_by_R[{r_str}].q not strictly decreasing with R")
                _require(row_qD < prev_qD_val, f"{sys_name}.outer_by_R[{r_str}].qD not strictly decreasing with R")
            prev_R_val, prev_q_val, prev_qD_val = row_R, row_q, row_qD
            if row_q > max_outer_q:
                max_outer_q = row_q
        _require(_as_strict_frac(peaks["outside"], f"{sys_name}.peak_q.outside") == max_outer_q, f"{sys_name}: peak_q.outside disagrees with max(outer_by_R.q)")

        tail_M = _as_strict_frac(wb.get("tail_M"), f"{sys_name}.tail_M")
        _require(Fraction(0) < tail_M < Fraction(2), f"{sys_name}: tail_M out of range")

        # Non-circular derivation of undeflated counts from exact rational S_0(z) root/pole geometry
        # plus perturbation Lemma (||H||_F <= q_Gamma < 0.70 < 1 implies single-valued zero-net-change
        # branch varphi_H along each closed real-symmetric contour, so wind(det S_z) == wind(det S_0)).
        outer_count_R = Fraction(80)
        q_halfdisk = max(_as_strict_frac(peaks["count"], f"{sys_name}.q_count"), max_outer_q)
        q_c1 = _as_strict_frac(peaks["one"], f"{sys_name}.q_one")
        q_c0 = _as_strict_frac(peaks["zero"], f"{sys_name}.q_zero")
        _require(max(q_halfdisk, q_c1, q_c0) < Fraction(7, 10), f"{sys_name}: contour q >= 0.70 breaks continuous branch")
        derived_counts = _derive_s0_model_winding(deflation_shifts, gamma_gap, outer_count_R)
        if sys_name == "primary":
            derived_counts_R19 = _derive_s0_model_winding(deflation_shifts, gamma_gap, Fraction(19))
            _require(derived_counts_R19 == derived_counts, f"primary R=19 count {derived_counts_R19} != R=80 count {derived_counts}")
        _require(derived_counts == [2, 1, 1], f"{sys_name}: unexpected derived counts {derived_counts}")
        morse_index_mod_sym = derived_counts[0] - (derived_counts[1] + derived_counts[2])
        _require(morse_index_mod_sym == 0, f"{sys_name}: nonzero Morse index modulo symmetry modes")

        # Riesz projection triangle bound: ||P_s|| = ||I - P_1 - P_0|| <= 1 + ||P_1|| + ||P_0||
        projs = wb["projections"]
        _require(isinstance(projs, list) and len(projs) == 2, f"{sys_name}: projections must have length 2")
        p1 = _as_strict_frac(projs[0], f"{sys_name}.P1")
        p0 = _as_strict_frac(projs[1], f"{sys_name}.P0")
        ps = _as_strict_frac(wb["stable_projection_upper"], f"{sys_name}.Ps")
        _require(p1 > 0 and p0 > 0 and ps >= Fraction(1) + p1 + p0, f"{sys_name}: stable_projection_upper violates 1 + P1 + P0")
        _require(ps <= Fraction(1) + p1 + p0 + Fraction(1, 10**6), f"{sys_name}: stable_projection_upper unexpectedly loose")

        # Plancherel-Lyapunov energy upper, tail consistency, & lower bounds
        integrals = wb["energy_integrals"]
        _require(isinstance(integrals, list) and len(integrals) == 5, f"{sys_name}: expected 5 energy integrals")
        int_fracs = [_as_strict_frac(x, f"{sys_name}.integrals[{i}]") for i, x in enumerate(integrals)]
        tail_int_lb = (Fraction(1) + tail_M) ** 2 / (2 * (Fraction(12694, 100000) + (gamma_gap - beta_lyap)))
        _require(int_fracs[4] >= tail_int_lb, f"{sys_name}: energy_integrals[4] below tail_M formula")
        int_sum = sum(int_fracs, Fraction(0))
        e_lo = _as_strict_frac(wb["energy_lower"], f"{sys_name}.energy_lower")
        e_hi = _as_strict_frac(wb["energy_upper"], f"{sys_name}.energy_upper")
        _require(int_sum <= e_hi, f"{sys_name}: sum of 5 energy integrals {float(int_sum)} exceeds energy_upper {float(e_hi)}")
        _require(Fraction(0) < e_lo <= c_p_theoretical, f"{sys_name}: energy_lower {float(e_lo)} exceeds conservative lower bound {float(c_p_theoretical)}")

        if sys_name == "primary":
            _require(_as_strict_int(wb["vectors_authenticated"], "primary.vectors_authenticated") == 172, "vectors_authenticated != 172")
            _require(_as_strict_int(wb["direct_vector_rows_checked"], "primary.direct_vector_rows_checked") == 28, "direct_vector_rows_checked != 28")
            _require(_as_strict_int(wb["low_rows_gram_checked"], "primary.low_rows_gram_checked") == 28, "low_rows_gram_checked != 28")
            _require(_as_strict_int(wb["high_rows_checked"], "primary.high_rows_checked") == 573, "high_rows_checked != 573")
            _require(_as_strict_int(s["row_grams_audited"], "primary.row_grams_audited") == 28, "row_grams_audited != 28")
            _require(_as_strict_int(s["row_gram_matrices_audited"], "primary.row_gram_matrices_audited") == 112, "row_gram_matrices_audited != 112")
            _require(s["row_gram_matrices_audited"] == 4 * s["row_grams_audited"], "gram matrix count != 4 * low rows")
            _require(wb["analytic_gram_checked"] is True and wb["bernstein_exact_proved"] is True, "primary analytic/bernstein flags false")
            q19 = _as_strict_frac(wb["outer_by_R"]["19"]["q"], "primary.outer_by_R.19.q")
            arc19_err = _as_strict_frac(wb["arc19_phase_error_upper"], "primary.arc19_phase_error_upper")
            # Rigorous exact rational UPPER bound on 2*arcsin(q) for 0 < q < 1:
            # arcsin(q) = sum_{n>=0} c_n q^{2n+1} with decreasing positive coefficients c_n <= c_4 = 35/1152 for n >= 4,
            # so 2*arcsin(q) < 2*q + q^3/3 + 3*q^5/20 + 5*q^7/56 + (35/576) * q^9 / (1 - q^2).
            _require(Fraction(0) < q19 < Fraction(1, 100), "primary q_19 >= 0.01")
            two_asin_q19_ub = (
                2 * q19
                + (q19 ** 3) / 3
                + Fraction(3, 20) * (q19 ** 5)
                + Fraction(5, 56) * (q19 ** 7)
                + Fraction(35, 576) * (q19 ** 9) / (Fraction(1) - q19 * q19)
            )
            _require(arc19_err >= two_asin_q19_ub and arc19_err < Fraction(1, 100), "primary arc19_phase_error_upper below rigorous 2*arcsin(q19) upper bound or >= 0.01")
            gc = s["gram_check"]
            _require(_as_strict_frac(gc["err_vu"], "gram_check.err_vu") < Fraction(1, 10**8), "gram err_vu >= 1e-8")
            _require(_as_strict_frac(gc["err_vv"], "gram_check.err_vv") < Fraction(1, 10**7), "gram err_vv >= 1e-7")

        derived[sys_name] = {
            "deflated_winding": deflated_winding,
            "undeflated_counts": derived_counts,
            "morse_index_mod_symmetry": morse_index_mod_sym,
            "peak_q_max": _frac_ceil_float(max_q),
            "energy_lower": _frac_floor_float(e_lo),
            "energy_upper": _frac_ceil_float(e_hi),
            "poisson_tail_upper": _frac_ceil_float(poisson_tail),
        }
    return derived


def verify_track2(cert: dict[str, Any], s0_lo: Fraction, s0_hi: Fraction) -> dict[str, Any]:
    _require(cert.get("schema") == "HQSW/linear-spectral-preprint/track2-vertical-crosscheck/1", "bad track2 schema")
    _require(cert.get("vertical_interval") == [0.0, 19.0], "track2 vertical_interval != [0, 19]")

    total_edges = _as_strict_int(cert.get("total_primary_edges"), "total_primary_edges")
    pref_edges = _as_strict_int(cert.get("prefix_edges"), "prefix_edges")
    int_edges = _as_strict_int(cert.get("interior_edges"), "interior_edges")
    suff_edges = _as_strict_int(cert.get("suffix_edges"), "suffix_edges")
    _require(total_edges == 24064 and pref_edges == 2 and int_edges == 24046 and suff_edges == 16, "unexpected edge partition")
    _require(pref_edges + int_edges + suff_edges == total_edges, "edge sum mismatch")

    spans = _as_strict_int(cert.get("interior_span_count"), "interior_span_count")
    seams = _as_strict_int(cert.get("interior_seams_verified"), "interior_seams_verified")
    failed = _as_strict_int(cert.get("failed_splits"), "failed_splits")
    _require(failed == 0, f"track2 has {failed} failed splits")
    _require(spans == 1538 and seams == spans - 1, f"span/seam mismatch: spans={spans}, seams={seams}")
    _require(cert.get("seam2_boundary_verified") is True and cert.get("seam24048_boundary_verified") is True, "boundary seam verification false")

    # Verify width histogram sums to BOTH exact span count (1538) AND exact interior edge count (24046)
    wh = cert.get("width_histogram")
    _require(isinstance(wh, dict) and len(wh) > 0, "missing width_histogram")
    hist_spans = 0
    hist_edges = 0
    for k_str, cnt_val in wh.items():
        _require(isinstance(k_str, str) and k_str.isdigit(), f"invalid width key: {k_str!r}")
        k_int = int(k_str)
        cnt = _as_strict_int(cnt_val, f"width_histogram[{k_str}]")
        _require(k_int >= 1 and cnt >= 0, "invalid histogram entry")
        hist_spans += cnt
        hist_edges += k_int * cnt
    _require(hist_spans == spans, f"histogram span sum {hist_spans} != {spans}")
    _require(hist_edges == int_edges, f"histogram edge sum {hist_edges} != {int_edges}")

    # Verify all 9 frozen guards strictly below thresholds (exact Fraction, zero epsilon)
    mg = cert.get("max_guards")
    _require(isinstance(mg, dict), "missing max_guards")
    frozen_limits = {
        "contraction": Fraction(65, 100),
        "d": Fraction(90, 100),
        "rho": Fraction(95, 100),
        "kato": Fraction(25, 100),
        "perturbation": Fraction(25, 100),
        "screen": Fraction(1, 1000),
        "relative": Fraction(70, 100),
        "taylor_mass": Fraction(75, 100),
        "turn": PI_LO - Fraction(1, 10),
    }
    _require(set(mg.keys()) == set(frozen_limits.keys()), f"max_guards keys mismatch: {sorted(mg.keys())}")
    for gname, lim in frozen_limits.items():
        val = _as_strict_frac(mg[gname], f"max_guards.{gname}")
        _require(Fraction(0) <= val < lim, f"guard {gname} breached: {float(val)} >= {float(lim)}")

    # Carry summary exact rational check
    cs = cert.get("carry_summary")
    _require(isinstance(cs, dict), "missing carry_summary")
    int_sites = _as_strict_int(cs.get("interior_sites"), "interior_sites")
    comb_sites = _as_strict_int(cs.get("combined_0_19_sites"), "combined_0_19_sites")
    _require(int_sites == spans + 1 and comb_sites == int_sites + 9, "site count inconsistency")
    sweep_exact = _str_pair_to_frac(cs.get("sweep_exact_frac"), "sweep_exact_frac")
    sweep_ub = _as_strict_frac(cs.get("sweep_normalized_upper"), "sweep_normalized_upper")
    _require(Fraction(0) < sweep_exact <= sweep_ub and sweep_ub < Fraction(1, 100), "carry bound invalid")

    # Combined [0, 19] argument enclosures: strict outward sum containment, unique 2*pi sheet, and S_0 containment
    tot = cert.get("combined_0_19_totals")
    _require(isinstance(tot, dict), "missing combined_0_19_totals")
    exact_totals: dict[tuple[str, str], tuple[Fraction, Fraction]] = {}
    for ch in ("reference", "solution"):
        for op in ("compression", "small"):
            rec = tot[ch][op]
            p_lo, p_hi = (_as_strict_frac(rec["prefix_0_2_rad"][i], f"{ch}.{op}.pref[{i}]") for i in (0, 1))
            m_lo, m_hi = (_as_strict_frac(rec["interior_2_24048_rad"][i], f"{ch}.{op}.int[{i}]") for i in (0, 1))
            s_lo, s_hi = (_as_strict_frac(rec["suffix_24048_24064_rad"][i], f"{ch}.{op}.suff[{i}]") for i in (0, 1))
            tot_lo, tot_hi = (_as_strict_frac(rec["summed_rad"][i], f"{ch}.{op}.summed[{i}]") for i in (0, 1))
            _require(p_lo <= p_hi and m_lo <= m_hi and s_lo <= s_hi and tot_lo <= tot_hi, f"{ch}.{op}: inverted interval")
            exact_lo = p_lo + m_lo + s_lo
            exact_hi = p_hi + m_hi + s_hi
            exact_totals[(ch, op)] = (exact_lo, exact_hi)
            # Zero inward tolerance: stored summed_rad must strictly enclose the exact rational component sum outward
            _require(tot_lo <= exact_lo, f"{ch}.{op}: summed_rad lower rounds inward ({float(tot_lo - exact_lo):.3e})")
            _require(tot_hi >= exact_hi, f"{ch}.{op}: summed_rad upper rounds inward ({float(tot_hi - exact_hi):.3e})")
            _require((exact_lo - tot_lo) < Fraction(1, 10**14), f"{ch}.{op}: summed_rad lower unexpectedly loose")
            _require((tot_hi - exact_hi) < Fraction(1, 10**14), f"{ch}.{op}: summed_rad upper unexpectedly loose")
            summed_w = _as_strict_frac(rec.get("summed_width_rad"), f"{ch}.{op}.summed_width_rad")
            _require(summed_w >= tot_hi - tot_lo, f"{ch}.{op}: summed_width_rad rounds inward")
            _require((exact_hi - exact_lo) < 2 * PI_LO and (tot_hi - tot_lo) < 2 * PI_LO, f"{ch}.{op}: summed width >= 2*pi (sheet not unique)")
            _require(rec.get("unique_sheet") is True, f"{ch}.{op}: unique_sheet flag not True")

    # Cross-track check: exact analytic S_0 phase on [0, 19] lies strictly inside both exact & stored small.argument
    for ch in ("reference", "solution"):
        ex_lo, ex_hi = exact_totals[(ch, "small")]
        sm_lo = _as_strict_frac(tot[ch]["small"]["summed_rad"][0], f"{ch}.small.lo")
        sm_hi = _as_strict_frac(tot[ch]["small"]["summed_rad"][1], f"{ch}.small.hi")
        _require(
            sm_lo <= ex_lo <= s0_lo and s0_hi <= ex_hi <= sm_hi,
            f"exact S_0 phase [{float(s0_lo)}, {float(s0_hi)}] outside Track 2 {ch}.small [{float(ex_lo)}, {float(ex_hi)}]",
        )

    sol_lo, sol_hi = exact_totals[("solution", "small")]
    sol_mid = (sol_lo + sol_hi) / 2
    s0_mid = (s0_lo + s0_hi) / 2
    return {
        "total_edges": total_edges,
        "interior_spans": spans,
        "combined_sites": comb_sites,
        # Diagnostic midpoints only. Bound their difference before conversion.
        "s0_exact_mid_rad": float(s0_mid),
        "track2_solution_small_mid_rad": float(sol_mid),
        "cross_track_midpoint_diff_rad": _frac_ceil_float(abs(sol_mid - s0_mid)),
        "s0_strictly_enclosed": True,
    }


def _verify_loaded_linear_buffers(manifest: dict[str, str], buffers: dict[str, bytes]) -> dict[str, Any]:
    part1_cert = _strict_json_load(buffers["part1_a025_pointwise_witness.json"])
    track1_cert = _strict_json_load(buffers["track1_continuum_dual_cert.json"])
    track2_cert = _strict_json_load(buffers["track2_primary_vertical_sweep_summary.json"])

    stencil_proof = prove_cardinal_stencil_symbols()
    bernstein_proof = prove_bernstein_degree7_interpolation(depth=6)

    p1_res = verify_part1(part1_cert)
    t1_res = verify_track1(track1_cert)
    checked_shifts = (
        _pair_to_frac(track1_cert["deflation_shifts_frac"][0], "deflation_shifts_frac[0]"),
        _pair_to_frac(track1_cert["deflation_shifts_frac"][1], "deflation_shifts_frac[1]"),
    )
    checked_gap = _pair_to_frac(track1_cert["spectral_gap_frac"], "spectral_gap_frac")
    s0_lo, s0_hi = compute_exact_s0_phase_0_19(checked_shifts, checked_gap)
    t2_res = verify_track2(track2_cert, s0_lo, s0_hi)

    return {
        "verdict": "CONDITIONAL_LINEAR_CERTIFICATE_CHECKS_PASSED",
        "conditional": True,
        "conditional_premises": [
            "Part I continuum reduction (E1)-(E6) and C^4 profile regularity",
            "Exact-profile symmetry modes at 0 and 1, including operator-domain membership",
            "Control of the exact-profile complementary block in the finite-dimensional Schur reduction",
            "Upstream C++/MPFR interval and binary64 bounds, including spatial residuals and contour estimates",
        ],
        "upstream_global_check": {
            "status": "REJECTED",
            "open": [8, 4, 1],
            "complete": False,
            "official": False,
            "replayed_here": False,
        },
        "verification_scope": (
            "Spectral counts and the Morse index are conditional on the listed assumptions. "
            "The arithmetic checks leave the upstream global rejection unchanged. "
            "The verifier proves from scratch the >65-digit Machin pi "
            "bracket, five six-point cardinal stencil inequalities, degree-7 Bernstein depth-6 de Casteljau "
            "bounds, and >60-digit analytic S_0 phase from the checked frozen shifts [(3,2), (1,2)], "
            "authenticates the 3 linear summary certificates from single-read byte buffers against "
            "SHA256SUMS-linear.txt and hard-pinned SHA-256 digests, and checks Part-I Q5/center bindings, "
            "non-circular S_0 contour windings, rigorous 2*arcsin(q_19) upper enclosure, strict outward "
            "Track-2 sums, and downstream algebraic consistency. Upstream producer summaries (C^3-joined "
            "reference traces & delta_join, C++/MPFR exterior composite norms & Phi_W(R), vertical 64-dim "
            "surrogate chords, whole-line Woodbury row summaries outer_by_R.{R,q,qD}/tail_M/projections/"
            "energy_integrals[0..3], and Track-2 interior spans) are authenticated as pinned upstream "
            "inputs. This verifier does not regenerate the upstream sweeps."
        ),
        "numeric_conventions": (
            "Binary64 upper bounds include the three S values, peak_q_max and the midpoint difference. "
            "The radius_ratio is a lower bound. The two Track 2 midpoints are diagnostic approximations."
        ),
        "upstream_trusted_summary_fields": [
            "part1.delta_join_l1_ub_and_C3_joined_traces",
            "track1.exterior_composite_norms_and_Phi_W",
            "track1.vertical_64dim_surrogate_chords_and_guards",
            "track1.woodbury_row_summaries_outer_by_R_q_qD_tail_M_projections_energy_bands_0_to_3",
            "track2.interior_span_sweeps_and_max_guards",
        ],
        "manifest_verified": manifest,
        "from_scratch_exact_proofs": {
            "cardinal_stencil_symbols": stencil_proof,
            "bernstein_degree7_de_casteljau": bernstein_proof,
            "pi_machin_width_upper_dec": _fmt_dec_directed(PI_HI - PI_LO, 4, upward=True, sci=True),
            "analytic_s0_phase_0_19_rad_exact_frac": [
                [str(s0_lo.numerator), str(s0_lo.denominator)],
                [str(s0_hi.numerator), str(s0_hi.denominator)],
            ],
            "analytic_s0_phase_0_19_rad_dec50": [
                _fmt_dec_directed(s0_lo, 50, upward=False),
                _fmt_dec_directed(s0_hi, 50, upward=True),
            ],
            "analytic_s0_phase_0_19_rad_float_enclosure": [
                _frac_floor_float(s0_lo),
                _frac_ceil_float(s0_hi),
            ],
            "analytic_s0_phase_width_upper_dec": _fmt_dec_directed(s0_hi - s0_lo, 4, upward=True, sci=True),
        },
        "part1_pointwise": p1_res,
        "track1_continuum_dual": t1_res,
        "track2_vertical_crosscheck": t2_res,
    }


def verify_all(certs_dir: Path) -> dict[str, Any]:
    manifest, buffers = verify_sha256_manifest_and_read_buffers(certs_dir)
    for fname, exp_sha in EXPECTED_LINEAR_SHAS.items():
        _require(manifest[fname] == exp_sha, f"pinned linear certificate SHA mismatch for {fname}: {manifest[fname]}")
    return _verify_loaded_linear_buffers(manifest, buffers)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check conditional HQSW alpha=1/4 linear certificates and exact rational lemmas.")
    parser.add_argument(
        "--certs-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "certs",
        help="Path to the certs/ directory containing SHA256SUMS-linear.txt and certificate JSONs.",
    )
    parser.add_argument("--json", action="store_true", help="Emit full structured verification report as JSON.")
    args = parser.parse_args(argv)
    try:
        report = verify_all(args.certs_dir)
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        p = report["track1_continuum_dual"]["primary"]
        a = report["track1_continuum_dual"]["auxiliary"]
        t2 = report["track2_vertical_crosscheck"]
        p1 = report["part1_pointwise"]
        print("HQSW alpha=1/4 CONDITIONAL linear certificate checks passed (directed decimal display)")
        print("  Spectral counts and the Morse index depend on these assumptions outside the arithmetic checks")
        for premise in report["conditional_premises"]:
            print(f"    - {premise}")
        upstream = report["upstream_global_check"]
        print(f"  Upstream global check remains {upstream['status']} with open={upstream['open']}. "
              "This verifier does not regenerate the upstream sweeps or establish global closure.")
        print("  Scope: from-scratch stencil/Bernstein/S_0 proofs + hard-pinned archived-certificate provenance & inequality audit")
        print(f"  Manifest + hard pins: {len(report['manifest_verified'])}/3 linear certificates authenticated via SHA256SUMS-linear.txt")
        print(
            f"  Part I Q5: S(r_lo)<={_fmt_dec_directed(Fraction(p1['S_r_lo_nominal']), 6, upward=True)}, "
            f"S(r_hi)<={_fmt_dec_directed(Fraction(p1['S_r_hi_nominal']), 6, upward=True)}, "
            f"ratio>={_fmt_dec_directed(Fraction(p1['radius_ratio']), 2, upward=False)}"
        )
        print(
            f"  Track 1 primary:   deflated_winding={p['deflated_winding']}, counts={p['undeflated_counts']}, "
            f"morse_mod_sym={p['morse_index_mod_symmetry']}, "
            f"E_P in [{_fmt_dec_directed(Fraction(p['energy_lower']), 6, upward=False)}, {_fmt_dec_directed(Fraction(p['energy_upper']), 2, upward=True)}]"
        )
        print(
            f"  Track 1 auxiliary: deflated_winding={a['deflated_winding']}, counts={a['undeflated_counts']}, "
            f"morse_mod_sym={a['morse_index_mod_symmetry']}, "
            f"E_P in [{_fmt_dec_directed(Fraction(a['energy_lower']), 6, upward=False)}, {_fmt_dec_directed(Fraction(a['energy_upper']), 2, upward=True)}]"
        )
        print(
            f"  Track 2 [0,19]:    edges={t2['total_edges']}, spans={t2['interior_spans']}, sites={t2['combined_sites']}, "
            f"|Track2_mid - S0_exact|<={_fmt_dec_directed(Fraction(t2['cross_track_midpoint_diff_rad']), 3, upward=True, sci=True)} rad (strictly enclosed)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
