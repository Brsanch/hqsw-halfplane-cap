#!/usr/bin/env python3
"""
Standalone, zero-dependency exact rational verifier for finite inequalities (Q1)-(Q5)
of HqswHalfplaneCap.A025.a025_unique_zero_of_finite_data (lean/HqswHalfplaneCap/A025Reduction.lean).

Uses ONLY Python standard-library exact integer and fractions.Fraction arithmetic
(zero floating-point operations in any inequality check, zero external imports).

Verifies from certs/a025_part1_finite_data.json.gz and certs/a025_multipanel_cap.json:
  - SHA-256 provenance of certs/a025_part1_finite_data.json.gz and producer scripts/seed.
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
from pathlib import Path
import sys
import time


def dyadic_to_fraction(t: list[int] | tuple[int, ...]) -> Fraction:
    """Convert an exact dyadic tuple [sign, man, exp] (or 4-tuple libmp) to Fraction."""
    sign, man, exp = int(t[0]), int(t[1]), int(t[2])
    if man < 0 or sign not in (0, 1):
        raise ValueError(f"Invalid dyadic tuple: {t}")
    if man == 0:
        return Fraction(0)
    val = Fraction(man << exp, 1) if exp >= 0 else Fraction(man, 1 << (-exp))
    return -val if sign else val


def rat_pair_to_fraction(pair: list[int] | tuple[int, int]) -> Fraction:
    if len(pair) != 2:
        raise ValueError(f"Expected [num, den] rational pair, got {pair}")
    num, den = int(pair[0]), int(pair[1])
    if den <= 0:
        raise ValueError(f"Rational denominator must be positive: {pair}")
    return Fraction(num, den)


def _scale_dyadic_vec(vec: list[list[int]]) -> tuple[list[int], int]:
    """Represent vec[k] = out[k] * 2^e_min with out[k] in Z and e_min <= 0."""
    exps = [int(t[2]) for t in vec if int(t[1]) != 0]
    e_min = min(exps + [0])
    out = []
    for t in vec:
        s, m, e = int(t[0]), int(t[1]), int(t[2])
        if m == 0:
            out.append(0)
        else:
            v = m << (e - e_min)
            out.append(-v if s else v)
    return out, e_min


def _scale_dyadic_mat(mat: list[list[list[int]]]) -> tuple[list[list[int]], int]:
    """Represent mat[i][j] = out[i][j] * 2^e_min with out[i][j] in Z and e_min <= 0."""
    e_min = 0
    for row in mat:
        for t in row:
            if int(t[1]) != 0:
                e = int(t[2])
                if e < e_min:
                    e_min = e
    out = []
    for row in mat:
        r_int = []
        for t in row:
            s, m, e = int(t[0]), int(t[1]), int(t[2])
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


def _eval_lean_rat_expr(expr: str) -> Fraction:
    """Exactly evaluate a Lean numeral expression built from naturals, +, *, /, ^ and parentheses."""
    import ast
    tree = ast.parse(expr.replace("^", "**"), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow) and b.denominator == 1 and b >= 0:
                return a ** int(b)
        raise ValueError(f"Unsupported Lean numeral expression: {expr}")

    return ev(tree)


def lean_reduction_constants(root: Path) -> dict:
    """Read (Y, Z, Z2, r_lo, r_hi) actually used by A025Reduction.lean."""
    import re
    src = (root / "lean" / "HqswHalfplaneCap" / "A025Reduction.lean").read_text(encoding="utf-8")
    m = re.search(
        r"nk_unique_zero_of_finite_data finS F zbar AS fmid frad Jmid Jrad Ytail leak Z1 C2 a\s*"
        r"\(([^()]*)\)\s*\(([^()]*)\)\s*\(([^()]*)\)\s*\(([^()]*)\)\s*\(([^()]*)\)",
        src,
    )
    if m is None:
        raise AssertionError("Could not locate the radii constants in A025Reduction.lean")
    keys = ("Y", "Z", "Z2", "r_lo", "r_hi")
    return {k: _eval_lean_rat_expr(g) for k, g in zip(keys, m.groups())}


def verify_q1_q4(repo_root: Path | None = None, verbose: bool = True) -> dict:
    t0 = time.time()
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    cert_dir = root / "certs"
    scripts_dir = root / "scripts"
    fdata_path = cert_dir / "a025_part1_finite_data.json.gz"
    cap_path = cert_dir / "a025_multipanel_cap.json"

    if not fdata_path.exists():
        raise FileNotFoundError(f"Missing finite-data artifact: {fdata_path}")
    if not cap_path.exists():
        raise FileNotFoundError(f"Missing summary certificate: {cap_path}")

    fdata_sha = hashlib.sha256(fdata_path.read_bytes()).hexdigest()
    with gzip.open(fdata_path, "rt", encoding="utf-8") as fh:
        fdata = json.load(fh)
    cap = json.loads(cap_path.read_text(encoding="utf-8"))

    # 1. Provenance & schema match against certs/a025_multipanel_cap.json
    src_hashes = cap.get("source_hashes", {})
    if src_hashes.get("a025_part1_finite_data.json.gz") != fdata_sha:
        raise AssertionError("SHA-256 mismatch for a025_part1_finite_data.json.gz in a025_multipanel_cap.json")
    for fname, expected_hex in src_hashes.items():
        cand = (scripts_dir / fname) if (scripts_dir / fname).exists() else (cert_dir / fname)
        if not cand.exists():
            raise FileNotFoundError(f"Pinned source file not found: {fname}")
        actual_hex = hashlib.sha256(cand.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            raise AssertionError(f"SHA-256 mismatch for {fname}: {actual_hex} != {expected_hex}")

    N_list = list(fdata["N_list"])
    if N_list != [64, 32, 32, 48, 32] or N_list != list(cap["N_list"]):
        raise AssertionError(f"Unexpected N_list: {N_list}")
    dim = sum(n + 1 for n in N_list) + 2
    if dim != 215 or int(fdata["dim"]) != 215:
        raise AssertionError(f"Expected card(finS) == 215, got {dim}")

    z_bar_raw = fdata["z_bar"]
    if z_bar_raw != cap.get("z_bar_exact"):
        raise AssertionError("z_bar in finite_data does not match z_bar_exact in a025_multipanel_cap.json")

    f_mid_raw = fdata["f_mid"]
    f_rad_raw = fdata["f_rad"]
    A_S_raw = fdata["A_S"]
    J_mid_raw = fdata["J_mid"]
    J_rad_raw = fdata["J_rad"]

    if not (len(z_bar_raw) == len(f_mid_raw) == len(f_rad_raw) == dim):
        raise AssertionError("Vector length mismatch in finite_data")
    if any(len(r) != dim for r in A_S_raw) or len(A_S_raw) != dim:
        raise AssertionError("A_S shape mismatch")
    if any(len(r) != dim for r in J_mid_raw) or len(J_mid_raw) != dim:
        raise AssertionError("J_mid shape mismatch")
    if any(len(r) != dim for r in J_rad_raw) or len(J_rad_raw) != dim:
        raise AssertionError("J_rad shape mismatch")

    Y_tail = dyadic_to_fraction(fdata["Y_tail"])
    leak = dyadic_to_fraction(fdata["leak"])
    Z1 = dyadic_to_fraction(fdata["Z1"])
    C2 = dyadic_to_fraction(fdata["C2"])
    a_bound = dyadic_to_fraction(fdata["a"])
    r_max = dyadic_to_fraction(fdata["r_max"])

    lr = fdata["lean_rationals"]
    if lr != cap.get("lean_rationals"):
        raise AssertionError("lean_rationals mismatch between finite_data and a025_multipanel_cap.json")
    # The constants hard-coded in the Lean theorem must be exactly the certified rationals:
    lean_consts = lean_reduction_constants(root)
    for key in ("Y", "Z", "Z2", "r_lo", "r_hi"):
        if lean_consts[key] != rat_pair_to_fraction(lr[key]):
            raise AssertionError(
                f"A025Reduction.lean constant {key} = {lean_consts[key]} differs from certified lean_rationals {lr[key]}"
            )

    Y_rat = rat_pair_to_fraction(lr["Y"])
    Z_rat = rat_pair_to_fraction(lr["Z"])
    Z2_rat = rat_pair_to_fraction(lr["Z2"])
    r_lo_rat = rat_pair_to_fraction(lr["r_lo"])
    r_hi_rat = rat_pair_to_fraction(lr["r_hi"])

    if any(x < 0 for x in (Y_tail, leak, Z1, C2, a_bound)):
        raise AssertionError("Negative scalar bound in finite_data")

    # Scale dyadic arrays to exact common-exponent integer grids (zero rounding)
    A_int, eA = _scale_dyadic_mat(A_S_raw)
    abs_A_int = [[abs(v) for v in row] for row in A_int]
    fmid_int, efm = _scale_dyadic_vec(f_mid_raw)
    frad_int, efr = _scale_dyadic_vec(f_rad_raw)
    Jmid_int, eJm = _scale_dyadic_mat(J_mid_raw)
    Jrad_int, eJr = _scale_dyadic_mat(J_rad_raw)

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
    b_cap = cap["bounds"]
    rc_cap = cap["radii_check"]
    Y_cap_hi = dyadic_to_fraction(b_cap["Y"]["exact_iv"][1])
    Z_cap_hi = dyadic_to_fraction(b_cap["Z"]["exact_iv"][1])
    Z2_cap_hi = dyadic_to_fraction(b_cap["Z2"]["exact_iv"][1])
    r_lo_iv_a = dyadic_to_fraction(rc_cap["r_lo"]["exact_iv"][0])
    r_lo_iv_b = dyadic_to_fraction(rc_cap["r_lo"]["exact_iv"][1])
    r_hi_iv_a = dyadic_to_fraction(rc_cap["r_hi"]["exact_iv"][0])
    r_hi_iv_b = dyadic_to_fraction(rc_cap["r_hi"]["exact_iv"][1])
    if not (Y_lhs_exact <= Y_cap_hi <= Y_rat and Z_paper_sum <= Z_cap_hi <= Z_rat and Z2_lhs_exact <= Z2_cap_hi <= Z2_rat):
        raise AssertionError("Mismatch between exact Q1-Q4 LHS, cap['bounds'] upper endpoints, and lean_rationals")
    if not (r_lo_iv_a <= r_lo_rat <= r_lo_iv_b and r_hi_iv_a <= r_hi_rat <= r_hi_iv_b):
        raise AssertionError("r_lo or r_hi interval in a025_multipanel_cap.json fails to enclose lean_rationals")

    elapsed = time.time() - t0
    summary = {
        "verdict": "Q1_Q5_EXACT_RATIONAL_PASS",
        "dim": dim,
        "finite_data_sha256": fdata_sha,
        "Y_lhs_hi": float(Y_lhs_exact),
        "Y_rat": [Y_rat.numerator, Y_rat.denominator],
        "Z0_fin_hi": float(max_z0_fin_col),
        "Z0_hi": float(Z0_exact),
        "Z1_hi": float(Z1),
        "Z0_plus_Z1_hi": float(Z_paper_sum),
        "Z_rat": [Z_rat.numerator, Z_rat.denominator],
        "a_max_col_hi": float(a_exact_max),
        "Z2_lhs_hi": float(Z2_lhs_exact),
        "Z2_rat": [Z2_rat.numerator, Z2_rat.denominator],
        "r_lo_rat": [r_lo_rat.numerator, r_lo_rat.denominator],
        "r_hi_rat": [r_hi_rat.numerator, r_hi_rat.denominator],
        "S_r_lo": float(S_lo),
        "S_r_hi": float(S_hi),
        "S_r_lo_1pct": float(S_lo_1pct),
        "S_r_hi_1pct": float(S_hi_1pct),
        "elapsed_sec": elapsed,
    }
    if verbose:
        print(f"=== Standalone Exact-Rational Checker (Q1)-(Q5): {summary['verdict']} ({elapsed:.2f}s) ===")
        print(f"  (Q1)  Y_lhs  = {float(Y_lhs_exact):.6e} <= Y_rat  = {Y_rat.numerator}/{Y_rat.denominator} ({float(Y_rat):.6e})")
        print(f"  (Q2)  Z0_lhs = {float(Z0_exact):.6f} (Z0_fin={float(max_z0_fin_col):.3e}, leak={float(leak):.6f}) <= Z_rat = {Z_rat}")
        print(f"  (Q3)  Z1     = {float(Z1):.6f}, Z0 + Z1 = {float(Z_paper_sum):.6f} <= Z_rat = {Z_rat}")
        print(f"  (Q4a) ||A_S||_1 = {float(a_exact_max):.6f} <= a = {float(a_bound):.6f}")
        print(f"  (Q4)  max(a,1)*C2 = {float(Z2_lhs_exact):.6e} <= Z2_rat = {Z2_rat.numerator}/{Z2_rat.denominator} ({float(Z2_rat):.6e})")
        print(f"  (Q5)  S(r_lo) = {float(S_lo):.6f} < 1, S(r_hi) = {float(S_hi):.6f} < 1 (1% infl: {float(S_lo_1pct):.6f}, {float(S_hi_1pct):.6f})")
    return summary


if __name__ == "__main__":
    verify_q1_q4(verbose=True)
