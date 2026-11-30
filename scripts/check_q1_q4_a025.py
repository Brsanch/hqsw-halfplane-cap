#!/usr/bin/env python3
"""
Exact check of the finite inequalities (Q1)-(Q5) of lean/HqswHalfplaneCap/NKReductionMain.lean
(`nk_unique_zero_of_finite_data`) from the stored finite data, in integer arithmetic.

Input: certs/a025_part1_finite_data.json.gz (A_S, J_mid/J_rad, F_mid/F_rad, Y_tail, leak, Z1,
C2 as integers at fixed decimal scales) and the claimed constants (Y, Z, Z2, r_lo, r_hi) as
exact decimals from the certificate's `claims` block (or the command line).

  (Q1) sum_i (|sum_j A_ij fmid_j| + sum_j |A_ij| frad_j) + Ytail <= Y
  (Q2) for all j: sum_i (|delta_ij - sum_k A_ik Jmid_kj| + sum_k |A_ik| Jrad_kj) + leak <= Z
  (Q3) Z1 <= Z
  (Q4) a := max_j sum_i |A_ij|;  max(a, 1) * C2 <= Z2
  (Q5) Y/r + Z + Z2 r < 1 at r = r_lo and r = r_hi, 0 < r_lo <= r_hi, 0 <= Z, 0 <= Z2

All arithmetic is on Python integers and Fractions: no rounding.  This checks the algebra of
the reduction only.  Whether the stored boxes enclose the operator's values (E1)-(E6) is a
separate question; see the certificate's `gaps`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def frac(s: str) -> Fraction:
    return Fraction(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "certs" / "a025_part1_finite_data.json.gz"))
    ap.add_argument("--cert", default=str(REPO / "certs" / "a025_multipanel_cap_v3.json"))
    ap.add_argument("--Y"), ap.add_argument("--Z"), ap.add_argument("--Z2")
    ap.add_argument("--r-lo"), ap.add_argument("--r-hi")
    args = ap.parse_args()
    d = json.loads(gzip.open(args.data).read())
    claims = {}
    if Path(args.cert).exists():
        claims = json.loads(Path(args.cert).read_text()).get("claims", {}) or {}
    get = lambda k, v: frac(v if v is not None else claims[k])
    Y, Z, Z2 = get("Y", args.Y), get("Z", args.Z), get("Z2", args.Z2)
    r_lo, r_hi = get("r_lo", args.r_lo), get("r_hi", args.r_hi)
    # constants of a025_unique_zero_of_finite_data (lean/HqswHalfplaneCap/A025Reduction.lean)
    lean = {"Y": Fraction(115, 10 ** 15), "Z": Fraction(755, 1000), "Z2": Fraction(56 * 10 ** 6),
            "r_lo": Fraction(12, 10 ** 13), "r_hi": Fraction(18, 10 ** 10)}
    used = {"Y": Y, "Z": Z, "Z2": Z2, "r_lo": r_lo, "r_hi": r_hi}
    if all(v is None for v in (args.Y, args.Z, args.Z2, args.r_lo, args.r_hi)):
        assert used == lean, f"certificate claims {used} differ from the Lean constants {lean}"
        print("claims = constants of A025Reduction.lean")
    if Path(args.cert).exists():
        import hashlib
        fd = json.loads(Path(args.cert).read_text()).get("finite_data", {})
        if "sha256" in fd and Path(args.data).name == Path(fd["file"]).name:
            assert hashlib.sha256(Path(args.data).read_bytes()).hexdigest() == fd["sha256"], "finite data SHA mismatch"
            print("finite data SHA-256 matches the certificate")

    sA, sJ, sF, sS = (d["scales"][k] for k in ("A", "J", "F", "S"))
    A, Jm, Jr, Fm, Fr = d["A_S"], d["J_mid"], d["J_rad"], d["F_mid"], d["F_rad"]
    n = len(A)
    assert all(len(r) == n for r in A) and len(Jm) == n and len(Fm) == n
    absA = [[abs(v) for v in row] for row in A]
    Ytail = Fraction(d["Y_tail_upper"], 10 ** sS)
    leak = Fraction(d["leak_upper"], 10 ** sS)
    Z1 = Fraction(d["Z1_upper"], 10 ** sS)
    C2 = Fraction(d["C2_upper"], 10 ** sS)
    ok = True

    # Q1 (scale 10^-(sA+sF))
    tot = 0
    for i in range(n):
        tot += abs(sum(A[i][j] * Fm[j] for j in range(n))) + sum(absA[i][j] * Fr[j] for j in range(n))
    lhs1 = Fraction(tot, 10 ** (sA + sF)) + Ytail
    q1 = lhs1 <= Y
    ok &= q1
    print(f"(Q1) {float(lhs1):.6e} <= Y = {float(Y):.6e}: {q1}")

    # Q2 (scale 10^-(sA+sJ)); one = 10^(sA+sJ)
    one = 10 ** (sA + sJ)
    worst = Fraction(0)
    worst_j = None
    colT_m = [[Jm[k][j] for k in range(n)] for j in range(n)]
    colT_r = [[Jr[k][j] for k in range(n)] for j in range(n)]
    for j in range(n):
        cm, cr = colT_m[j], colT_r[j]
        s = 0
        for i in range(n):
            Ai, aAi = A[i], absA[i]
            prod = sum(Ai[k] * cm[k] for k in range(n))
            s += abs((one if i == j else 0) - prod) + sum(aAi[k] * cr[k] for k in range(n))
        v = Fraction(s, one) + leak
        if v > worst:
            worst, worst_j = v, j
    q2 = worst <= Z
    ok &= q2
    print(f"(Q2) max_j column = {float(worst):.6f} (column {worst_j}) <= Z = {float(Z):.6f}: {q2}")

    # Q3
    q3 = Z1 <= Z
    ok &= q3
    print(f"(Q3) Z1 = {float(Z1):.6f} <= Z: {q3}")

    # Q4
    a = max(Fraction(sum(absA[i][j] for i in range(n)), 10 ** sA) for j in range(n))
    lhs4 = max(a, Fraction(1)) * C2
    q4 = lhs4 <= Z2
    ok &= q4
    print(f"(Q4) a = {float(a):.6f}; max(a,1) * C2 = {float(lhs4):.6e} <= Z2 = {float(Z2):.6e}: {q4}")

    # Q5
    S = lambda r: Y / r + Z + Z2 * r
    q5 = (0 < r_lo <= r_hi) and Z >= 0 and Z2 >= 0 and S(r_lo) < 1 and S(r_hi) < 1
    ok &= q5
    print(f"(Q5) S(r_lo = {float(r_lo):.3e}) = {float(S(r_lo)):.6f}, S(r_hi = {float(r_hi):.3e}) = {float(S(r_hi)):.6f}: {q5}")
    print("Q1-Q5 HOLD" if ok else "Q1-Q5 FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
