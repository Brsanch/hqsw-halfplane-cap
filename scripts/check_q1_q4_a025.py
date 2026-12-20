#!/usr/bin/env python3
"""
Standalone, zero-dependency exact rational verifier for finite inequalities (Q1)-(Q5)
of HqswHalfplaneCap.A025.a025_unique_zero_of_finite_data (lean/HqswHalfplaneCap/A025Reduction.lean).

Uses ONLY Python standard-library exact integer and fractions.Fraction arithmetic
(zero floating-point operations in any inequality check, zero external imports).

Verifies from certs/a025_part1_finite_data.json.gz and certs/a025_multipanel_cap.json:
  - SHA-256 pins for the witness, producer, seed and the authoritative dyadic center.
  - Exact equality of the three copies of the center and consistent scalar exports.
  - Nonnegativity of all radii and norm bounds (f_rad, J_rad, Y_tail, leak, Z1, C2, a).
  - (Q1)  sum_{i in S} (|sum_{j in S} A_S[i,j]*f_mid[j]| + sum_{j in S} |A_S[i,j]|*f_rad[j]) + Y_tail <= Y_rat
  - (Q2)  max_{j in S} sum_{i in S} (|delta_{i,j} - sum_{k in S} A_S[i,k]*J_mid[k,j]| + sum_{k in S} |A_S[i,k]|*J_rad[k,j]) + leak <= Z_rat
  - (Q3)  Z1 <= Z_rat  (plus the stronger paper sum Z0 + Z1 <= Z_rat)
  - (Q4a) max_{j in S} sum_{i in S} |A_S[i,j]| <= a
  - (Q4)  max(a, 1) * C2 <= Z2_rat
  - (Q5)  0 < r_lo <= r_hi <= r_max and Y_rat/r + Z_rat + Z2_rat*r < 1 at r in {r_lo, r_hi}
          (both nominal and 1%-inflated).
"""
from __future__ import annotations

from fractions import Fraction
import gzip
import hashlib
import json
from math import gcd, isfinite
from pathlib import Path
import time


_DEGREES = (64, 32, 32, 48, 48)
_DIM = sum(n + 1 for n in _DEGREES) + 2
_CENTER = "a025_center_dyadics.json"
_SEED = "step1_multipanel_newton50.json"
_WITNESS = "a025_part1_finite_data.json.gz"
_SOURCES = {
    _CENTER, _SEED, _WITNESS, "certify_part1_pointwise_a025.py",
    "check_q1_q4_a025.py", "rigorous_part1_bounds.py",
    "rigorous_part1_velocity.py", "hqsw_interval.py",
}


def _integers(t, size: int) -> tuple[int, ...]:
    """Check before comparison or conversion. JSON true and 1.0 both compare equal to 1."""
    if not isinstance(t, (list, tuple)) or len(t) != size or any(type(v) is not int for v in t):
        raise ValueError(f"Expected exactly {size} integers")
    return tuple(t)


def _validate_dyadic_finite(t, size: int = 3) -> tuple[int, int, int]:
    """Witness triples and finite libmp endpoints use normalized odd mantissas."""
    if size not in (3, 4):
        raise ValueError("Expected a dyadic triple or a four-component libmp endpoint")
    fields = _integers(t, size)
    s, m, e = fields[:3]
    if s not in (0, 1) or m < 0 or (m and m % 2 == 0):
        raise ValueError(f"Invalid sign or noncanonical mantissa: {t}")
    if m == 0 and (s or e):
        raise ValueError(f"Nonfinite or noncanonical zero: {t}")
    if size == 4 and fields[3] != m.bit_length():
        raise ValueError(f"Inconsistent libmp bit count: {t}")
    # Bound shifts before allocating integers. The 60-digit witness uses |e| < 300.
    if abs(e) > 4096:
        raise ValueError("Exponent outside the finite witness range")
    return s, m, e


def dyadic_to_fraction(t: list[int] | tuple[int, ...], *, size: int | None = None) -> Fraction:
    """Accept either canonical encoding for callers that consume both formats."""
    if size is None:
        if not isinstance(t, (list, tuple)):
            raise ValueError("Expected a dyadic tuple")
        size = len(t)
    s, m, e = _validate_dyadic_finite(t, size)
    return _int_pow2_to_fraction(-m if s else m, e)


def rat_pair_to_fraction(pair: list[int] | tuple[int, int]) -> Fraction:
    """The producer writes Lean bounds using Fraction's reduced numerator and denominator."""
    num, den = _integers(pair, 2)
    if den <= 0 or gcd(num, den) != 1:
        raise ValueError(f"Expected a reduced rational with positive denominator: {pair}")
    return Fraction(num, den)


def _exact_interval(raw) -> tuple[Fraction, Fraction]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("Expected two libmp endpoints")
    lo, hi = (dyadic_to_fraction(t, size=4) for t in raw)
    if lo > hi:
        raise ValueError("Reversed interval")
    return lo, hi


def _packed_interval(entry: dict) -> tuple[Fraction, Fraction]:
    """Only exact endpoints enter (Q1)-(Q5). Also check the printed binary64 enclosure."""
    lo, hi = _exact_interval(entry["exact_iv"])
    a, b = entry["lo"], entry["hi"]
    if any(type(x) not in (int, float) or (type(x) is float and not isfinite(x)) for x in (a, b)):
        raise ValueError("Expected finite numeric interval summaries")
    if not Fraction(a) <= lo <= hi <= Fraction(b):
        raise ValueError("Summary does not enclose its exact interval")
    return lo, hi


def validate_center(raw: list[list[int]]) -> list[list[int]]:
    """Validate the 229 Chebyshev coefficients and the two parameters before use."""
    if not isinstance(raw, list) or len(raw) != _DIM:
        raise ValueError(f"Expected {_DIM} center entries")
    for t in raw:
        _validate_dyadic_finite(t)
    return raw


def _scale_dyadic_vec(vec: list[list[int]]) -> tuple[list[int], int]:
    """Represent vec[k] = out[k] * 2^e_min with out[k] in Z and e_min <= 0."""
    parsed = [_validate_dyadic_finite(t) for t in vec]
    exps = [e for _s, m, e in parsed if m != 0]
    e_min = min(exps + [0])
    out = []
    for s, m, e in parsed:
        if m == 0:
            out.append(0)
        else:
            v = m << (e - e_min)
            out.append(-v if s else v)
    return out, e_min


def _scale_dyadic_mat(mat: list[list[list[int]]]) -> tuple[list[list[int]], int]:
    """Represent mat[i][j] = out[i][j] * 2^e_min with out[i][j] in Z and e_min <= 0."""
    e_min = 0
    parsed_rows = []
    for row in mat:
        prow = [_validate_dyadic_finite(t) for t in row]
        for _s, m, e in prow:
            if m != 0 and e < e_min:
                e_min = e
        parsed_rows.append(prow)
    out = []
    for prow in parsed_rows:
        r_int = []
        for s, m, e in prow:
            if m == 0:
                r_int.append(0)
            else:
                v = m << (e - e_min)
                r_int.append(-v if s else v)
        out.append(r_int)
    return out, e_min


def _int_pow2_to_fraction(val_int: int, exp2: int) -> Fraction:
    if val_int == 0:
        return Fraction(0)
    return Fraction(val_int << exp2, 1) if exp2 >= 0 else Fraction(val_int, 1 << (-exp2))


def _unique_fields(pairs) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _check_layout(record: dict) -> None:
    if record["alpha"] != "1/4" or _integers(record["N_list"], 5) != _DEGREES:
        raise ValueError("Unexpected alpha or panel degrees")
    if type(record["pin_panel"]) is not int or record["pin_panel"] != 3:
        raise ValueError("Unexpected pin panel")
    edges = [_integers(pair, 2) for pair in record["edges_frac"]]
    # The Newton seed records the pin with a fixed decimal denominator.
    if edges != [(0, 1), (1, 20), (1, 4), (1, 1), (4, 1)] or (
        _integers(record["c_pin_frac"], 2) != (30647394, 100000000)
    ):
        raise ValueError("Unexpected panel layout or pin fraction")


def _read_witness(root: Path) -> tuple[dict, dict, str]:
    """Check every required source once, then parse the same bytes that were hashed."""
    cap_path = root / "certs" / "a025_multipanel_cap.json"
    cap = json.loads(cap_path.read_bytes(), object_pairs_hook=_unique_fields)
    hashes = cap["source_hashes"]
    if not isinstance(hashes, dict) or hashes.keys() != _SOURCES:
        raise ValueError("Unexpected or missing source_hashes entries")
    inputs = {}
    for name, digest in hashes.items():
        path = root / ("certs" if name == _WITNESS else "scripts") / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise AssertionError(f"SHA-256 mismatch for {name}")
        if name in (_WITNESS, _SEED, _CENTER):
            inputs[name] = raw

    seed = json.loads(inputs[_SEED], object_pairs_hook=_unique_fields)
    center = json.loads(inputs[_CENTER], object_pairs_hook=_unique_fields)
    fdata = json.loads(gzip.decompress(inputs[_WITNESS]), object_pairs_hook=_unique_fields)
    _check_layout(seed)
    _check_layout(cap)
    if type(cap["dps"]) is not int or cap["dps"] != 60:
        raise ValueError("Unexpected certificate precision")
    if fdata["schema"] != "hqsw_a025_part1_finite_data_v1":
        raise ValueError("Unexpected finite data schema")
    if type(fdata["dim"]) is not int or fdata["dim"] != _DIM or _integers(fdata["N_list"], 5) != _DEGREES:
        raise ValueError("Unexpected finite data dimension or panel degrees")
    validate_center(center)
    if validate_center(fdata["z_bar"]) != center or validate_center(cap["z_bar_exact"]) != center:
        raise AssertionError("Witness or summary disagrees with the pinned dyadic center")
    return fdata, cap, hashes[_WITNESS]


def _lean_bounds(record: dict) -> tuple[Fraction, ...]:
    keys = ("Y", "Z", "Z2", "r_lo", "r_hi")
    lr = record["lean_rationals"]
    if not isinstance(lr, dict) or lr.keys() != set(keys):
        raise ValueError("Expected exactly five Lean rationals")
    return tuple(rat_pair_to_fraction(lr[k]) for k in keys)


def _check_summary(cap: dict) -> dict[str, tuple[Fraction, Fraction]]:
    """Validate both endpoints, including when a check needs only the upper one."""
    bounds = cap["bounds"]
    intervals = {k: _packed_interval(bounds[k]) for k in (
        "Y_fin", "Y_tail", "Y", "Z0_fin", "Z0_leak", "Z0", "Z1", "Z", "C2", "Z2", "A_l1", "norm_A_afp",
    )}
    for k in ("r_max", "r_lo", "r_hi", "S_r_lo", "S_r_hi"):
        intervals[k] = _packed_interval(cap["radii_check"][k])
    for k in ("p", "beta_inf", "tilde_c_l", "tilde_c_theta", "lam0"):
        _packed_interval(cap["certified_parameters"][k])
    for j, (degree, tail, row) in enumerate(zip(
        _DEGREES, bounds["Y_tail_by_panel"], cap["Z1_by_panel"], strict=True,
    )):
        if _integers((row["panel"], row["N"]), 2) != (j, degree):
            raise ValueError("Unexpected panel index or degree")
        _packed_interval(tail)
        for key, value in row.items():
            if key not in ("panel", "N"):
                _packed_interval(value)
    return intervals


def _scalar_bounds(fdata: dict, intervals: dict) -> tuple[Fraction, ...]:
    # r_max uses a lower endpoint. The other scalars are upper bounds.
    names = ("Y_tail", "leak", "Z1", "C2", "a", "r_max")
    values = tuple(dyadic_to_fraction(fdata[name], size=3) for name in names)
    if values != (
        intervals["Y_tail"][1], intervals["Z0_leak"][1], intervals["Z1"][1],
        intervals["C2"][1], intervals["A_l1"][1], intervals["r_max"][0],
    ):
        raise AssertionError("Finite scalar bounds differ from the summary endpoints")
    return values


def verify_q1_q4(repo_root: Path | None = None, verbose: bool = True) -> dict:
    t0 = time.time()
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    fdata, cap, fdata_sha = _read_witness(root)
    dim = _DIM
    for name in ("f_mid", "f_rad", "A_S", "J_mid", "J_rad"):
        data = fdata[name]
        if not isinstance(data, list) or len(data) != dim:
            raise ValueError(f"{name} length mismatch")
        if name in ("A_S", "J_mid", "J_rad") and any(
            not isinstance(row, list) or len(row) != dim for row in data
        ):
            raise ValueError(f"{name} shape mismatch")

    intervals = _check_summary(cap)
    Y_tail, leak, Z1, C2, a_bound, r_max = _scalar_bounds(fdata, intervals)
    lean = _lean_bounds(fdata)
    if lean != _lean_bounds(cap):
        raise AssertionError("lean_rationals mismatch between finite_data and a025_multipanel_cap.json")
    Y_rat, Z_rat, Z2_rat, r_lo_rat, r_hi_rat = lean

    if any(x < 0 for x in (Y_tail, leak, Z1, C2, a_bound)):
        raise AssertionError("Negative scalar bound in finite_data")

    # Scale dyadic arrays to exact common-exponent integer grids (zero rounding)
    A_int, eA = _scale_dyadic_mat(fdata["A_S"])
    abs_A_int = [[abs(v) for v in row] for row in A_int]
    fmid_int, efm = _scale_dyadic_vec(fdata["f_mid"])
    frad_int, efr = _scale_dyadic_vec(fdata["f_rad"])
    Jmid_int, eJm = _scale_dyadic_mat(fdata["J_mid"])
    Jrad_int, eJr = _scale_dyadic_mat(fdata["J_rad"])

    if any(v < 0 for v in frad_int):
        raise AssertionError("Negative entry in f_rad")
    if any(v < 0 for row in Jrad_int for v in row):
        raise AssertionError("Negative entry in J_rad")

    # 2. Exact check of (Q1):
    # sum_{i in S} (|sum_{j in S} A_S[i,j]*f_mid[j]| + sum_{j in S} |A_S[i,j]|*f_rad[j]) + Y_tail <= Y_rat
    sum_mid_af = 0
    sum_rad_af = 0
    for i in range(dim):
        Ai = A_int[i]
        aAi = abs_A_int[i]
        dot_m = sum(Ai[j] * fmid_int[j] for j in range(dim))
        dot_r = sum(aAi[j] * frad_int[j] for j in range(dim))
        sum_mid_af += abs(dot_m)
        sum_rad_af += dot_r
    Y_fin_exact = _int_pow2_to_fraction(sum_mid_af, eA + efm) + _int_pow2_to_fraction(sum_rad_af, eA + efr)
    Y_lhs_exact = Y_fin_exact + Y_tail
    q1_pass = (Y_lhs_exact <= Y_rat)
    if not q1_pass:
        raise AssertionError(f"(Q1) FAILED: {float(Y_lhs_exact):.6e} > {float(Y_rat):.6e}")

    # 3. Exact check of (Q4a) & (Q4):
    # forall j in S, sum_{i in S} |A_S[i,j]| <= a, and max(a, 1) * C2 <= Z2_rat
    max_col_A_int = max(sum(abs_A_int[i][j] for i in range(dim)) for j in range(dim))
    a_exact_max = _int_pow2_to_fraction(max_col_A_int, eA)
    q4a_pass = (a_exact_max <= a_bound)
    Z2_lhs_exact = max(a_bound, Fraction(1)) * C2
    q4_pass = q4a_pass and (Z2_lhs_exact <= Z2_rat)
    if not q4_pass:
        raise AssertionError(f"(Q4a)/(Q4) FAILED: q4a={q4a_pass}, max(a,1)*C2={float(Z2_lhs_exact):.6e} vs {float(Z2_rat):.6e}")

    # 4. Exact check of (Q2) & (Q3):
    # Transpose Jmid_int and Jrad_int for contiguous column dot products:
    Jmid_cols = [[Jmid_int[k][j] for k in range(dim)] for j in range(dim)]
    Jrad_cols = [[Jrad_int[k][j] for k in range(dim)] for j in range(dim)]
    e_prod_m = eA + eJm  # <= 0
    one_scaled = 1 << (-e_prod_m)

    max_z0_fin_col = Fraction(0)
    for j in range(dim):
        jm_col = Jmid_cols[j]
        jr_col = Jrad_cols[j]
        col_m_int = 0
        col_r_int = 0
        for i in range(dim):
            Ai = A_int[i]
            aAi = abs_A_int[i]
            dot_jm = sum(Ai[k] * jm_col[k] for k in range(dim))
            diff_ij = (one_scaled - dot_jm) if (i == j) else (-dot_jm)
            col_m_int += abs(diff_ij)
            col_r_int += sum(aAi[k] * jr_col[k] for k in range(dim))
        col_frac = _int_pow2_to_fraction(col_m_int, e_prod_m) + _int_pow2_to_fraction(col_r_int, eA + eJr)
        if col_frac > max_z0_fin_col:
            max_z0_fin_col = col_frac

    Z0_exact = max_z0_fin_col + leak
    # The paper also quotes individual components. A valid combined
    # bound cannot justify an understated component of the same sum.
    for field, lhs in (("Y_fin", Y_fin_exact), ("Z0_fin", max_z0_fin_col), ("Z0", Z0_exact)):
        if lhs > intervals[field][1]:
            raise AssertionError(f"{field} upper endpoint is below the exact finite bound")
    q2_pass = (Z0_exact <= Z_rat)
    q3_pass = (Z1 <= Z_rat)
    Z_paper_sum = Z0_exact + Z1
    z_sum_pass = (Z_paper_sum <= Z_rat)
    if not (q2_pass and q3_pass and z_sum_pass):
        raise AssertionError(
            f"(Q2)/(Q3) FAILED: Z0={float(Z0_exact):.6f}, Z1={float(Z1):.6f}, "
            f"Z0+Z1={float(Z_paper_sum):.6f}, Z_rat={float(Z_rat):.6f}"
        )

    # 5. Exact check of (Q5) + 1% inflation + cap["bounds"] enclosure consistency:
    if not (Fraction(0) < r_lo_rat <= r_hi_rat <= r_max):
        raise AssertionError("Invalid radius ordering in (Q5)")
    S_lo = Y_rat / r_lo_rat + Z_rat + Z2_rat * r_lo_rat
    S_hi = Y_rat / r_hi_rat + Z_rat + Z2_rat * r_hi_rat
    infl = Fraction(101, 100)
    S_lo_1pct = (infl * Y_rat) / r_lo_rat + (infl * Z_rat) + (infl * Z2_rat) * r_lo_rat
    S_hi_1pct = (infl * Y_rat) / r_hi_rat + (infl * Z_rat) + (infl * Z2_rat) * r_hi_rat
    q5_pass = (S_lo < 1) and (S_hi < 1) and (S_lo_1pct < 1) and (S_hi_1pct < 1)
    if not q5_pass:
        raise AssertionError(f"(Q5) FAILED: S_lo={float(S_lo):.6f}, S_hi={float(S_hi):.6f}")

    # Verify cap["bounds"] upper endpoints lie <= Lean rationals and r_lo/r_hi intervals enclose Lean rationals:
    Y_cap_hi, Z_cap_hi, Z2_cap_hi = (intervals[k][1] for k in ("Y", "Z", "Z2"))
    r_lo_iv_a, r_lo_iv_b = intervals["r_lo"]
    r_hi_iv_a, r_hi_iv_b = intervals["r_hi"]
    if not (Y_lhs_exact <= Y_cap_hi <= Y_rat and Z_paper_sum <= Z_cap_hi <= Z_rat and Z2_lhs_exact <= Z2_cap_hi <= Z2_rat):
        raise AssertionError("Mismatch between exact Q1-Q4 LHS, cap['bounds'] upper endpoints, and lean_rationals")
    if not (r_lo_iv_a <= r_lo_rat <= r_lo_iv_b and r_hi_iv_a <= r_hi_rat <= r_hi_iv_b):
        raise AssertionError("r_lo or r_hi interval in a025_multipanel_cap.json fails to enclose lean_rationals")

    # Keep reported upper endpoints directed even after conversion to binary64.
    # All pass decisions above use the exact rationals.
    elapsed = time.time() - t0
    summary = {
        "verdict": "Q1_Q5_EXACT_RATIONAL_PASS",
        "dim": dim,
        "finite_data_sha256": fdata_sha,
        "Y_lhs_hi": upper_float(Y_lhs_exact),
        "Y_rat": [Y_rat.numerator, Y_rat.denominator],
        "Z0_fin_hi": upper_float(max_z0_fin_col),
        "Z0_hi": upper_float(Z0_exact),
        "Z1_hi": upper_float(Z1),
        "Z0_plus_Z1_hi": upper_float(Z_paper_sum),
        "Z_rat": [Z_rat.numerator, Z_rat.denominator],
        "a_max_col_hi": upper_float(a_exact_max),
        "Z2_lhs_hi": upper_float(Z2_lhs_exact),
        "Z2_rat": [Z2_rat.numerator, Z2_rat.denominator],
        "r_lo_rat": [r_lo_rat.numerator, r_lo_rat.denominator],
        "r_hi_rat": [r_hi_rat.numerator, r_hi_rat.denominator],
        "S_r_lo": upper_float(S_lo),
        "S_r_hi": upper_float(S_hi),
        "S_r_lo_1pct": upper_float(S_lo_1pct),
        "S_r_hi_1pct": upper_float(S_hi_1pct),
        "elapsed_sec": elapsed,
    }
    if verbose:
        print(f"=== Standalone Exact-Rational Checker (Q1)-(Q5): {summary['verdict']} ({elapsed:.2f}s) ===")
        print(f"  (Q1)  Y <= {summary['Y_lhs_hi']!r}, budget {Y_rat}")
        print(f"  (Q2)  Z0 <= {summary['Z0_hi']!r}, finite part <= {summary['Z0_fin_hi']!r}")
        print(f"  (Q3)  Z1 <= {summary['Z1_hi']!r}, Z0 + Z1 <= {summary['Z0_plus_Z1_hi']!r}, budget {Z_rat}")
        print(f"  (Q4a) ||A_S||_1 <= {summary['a_max_col_hi']!r}")
        print(f"  (Q4)  max(a,1)*C2 <= {summary['Z2_lhs_hi']!r}, budget {Z2_rat}")
        print(f"  (Q5)  Endpoint ratios <= {summary['S_r_lo']!r}, {summary['S_r_hi']!r}")
        print(f"        With 1% inflation <= {summary['S_r_lo_1pct']!r}, {summary['S_r_hi_1pct']!r}")
    return summary


def upper_float(value: Fraction) -> float:
    """Least binary64 upper endpoint for a finite nonnegative witness value."""
    import math
    nearest = float(value)
    if not math.isfinite(nearest):
        raise ValueError("Nonfinite summary")
    return math.nextafter(nearest, math.inf) if nearest < value else nearest


if __name__ == "__main__":
    verify_q1_q4(verbose=True)
