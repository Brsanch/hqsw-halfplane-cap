#!/usr/bin/env python3
"""
Rigorous 60-Digit Outward-Rounded Interval Computer-Assisted Proof for the Five-Panel
HQSW Half-Plane Self-Similar Profile at alpha = 1/4 on Unweighted ell^1(Idx).

Discharges all six operator hypotheses (E1)-(E6) of
HqswHalfplaneCap.A025.a025_unique_zero_of_finite_data (lean/HqswHalfplaneCap/A025Reduction.lean)
with zero unproved quadrature cushions and zero heuristic envelope multipliers, and exports
the complete 231-coordinate finite witness data to certs/a025_part1_finite_data.json.gz so that
finite inequalities (Q1)-(Q5) are independently verified in exact rational arithmetic by
scripts/check_q1_q4_a025.py:

  - (E1) True continuum residual projection F(z_bar)|_S enclosed in f_mid +/- f_rad.
  - (E2) True continuum Chebyshev-Parseval tail sum_{q=0}^4 sum_{k > N_q} |Phi_hat_{q,k}(z_bar)| <= Y_tail
         via concrete degree-(N_q + 20) cosine polynomials and ChebTail.fourier_tail_le.
  - (E3) Exact Fubini projection of all 231 columns of DF(z_bar)|_{S x S} enclosed in J_mid +/- J_rad
         (including DualIV automatic differentiation + Cauchy p-disk remainders on the p and lam0 columns).
  - (E4) Continuum H^1 tail bound tailNorm_S(DF(z_bar) e_j) <= leak across all 231 columns
         via ChebTail.fourier_tail_le and ChebTail.fourier_poincare_le.
  - (E5) Cushion-free continuum all-k Z_1 across all 5 panels via DualIV/BiDualIV Mean-Value
         and midpoint Taylor Bessel L^2 enclosures, off-panel Fubini 1D Bessel projections,
         cancellation-free R_0(phi) decomposition on Panel 0, and contiguous real-box Darboux upper sums.
  - (E6) Operator-derived BiDualIV second-derivative Lipschitz constant C_2 on closedBall(z_bar, r_max)
         covering all perturbation directions (a_0, ..., a_4, p, lam0).
"""
from __future__ import annotations

from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CERT_DIR = REPO_ROOT / "certs"
sys.path.insert(0, str(SCRIPTS_DIR))

from check_q1_q4_a025 import dyadic_to_fraction, validate_center, verify_q1_q4
from hqsw_interval import encode, hi, lo, lower, upper
from rigorous_part1_bounds import (
    compute_rigorous_C2_iv,
    compute_rigorous_J_and_leak_iv,
    compute_rigorous_Z1_iv,
)
from rigorous_part1_velocity import (
    compute_rigorous_F_and_Ytail_iv,
)


def _assert_finite_dyadic_tuple(t: tuple | list) -> list[int]:
    s, m, e = int(t[0]), int(t[1]), int(t[2])
    if m < 0 or s not in (0, 1) or (m == 0 and (s != 0 or e != 0)):
        raise AssertionError(f"Non-finite or invalid dyadic tuple (inf/nan guard): {t}")
    return [s, m, e]


def dyadic_point_tuple(x: iv.mpf) -> list[int]:
    lo_t, hi_t = x._mpi_
    if lo_t != hi_t:
        raise AssertionError(f"Expected zero-width dyadic iv.mpf, got {lo_t} != {hi_t}")
    return _assert_finite_dyadic_tuple(lo_t)


def dyadic_upper_tuple(x: iv.mpf) -> list[int]:
    hi_t = _assert_finite_dyadic_tuple(x._mpi_[1])
    if hi_t[0] != 0 and hi_t[1] != 0:
        raise AssertionError(f"Expected non-negative upper endpoint, got {hi_t}")
    return [0, hi_t[1], hi_t[2]]


def point_iv_from_upper(x: iv.mpf) -> iv.mpf:
    hi_t = x._mpi_[1]
    return iv.make_mpf((hi_t, hi_t))


def invert_J_mid_mp(J_mid_iv: list[list[iv.mpf]], dps: int = 60) -> list[list[iv.mpf]]:
    """Compute concrete zero-width dyadic approximate inverse A_S of J_mid."""
    old_mp, old_iv = mp.dps, iv.dps
    mp.dps = dps + 15
    iv.dps = dps
    n = len(J_mid_iv)
    M = mp.matrix([[mp.mpf(J_mid_iv[i][j].mid) for j in range(n)] for i in range(n)])
    Minv = M ** (-1)
    out = []
    for i in range(n):
        row = []
        for j in range(n):
            iv_v = iv.mpf(mp.mpf(Minv[i, j]))
            mid_v = mp.mpf(iv_v.mid)
            row.append(iv.mpf([mid_v, mid_v]))
        out.append(row)
    mp.dps, iv.dps = old_mp, old_iv
    return out


CENTER_SHA256 = "b9c35d50b7e1663bb31f6bb771c365290a5beadaf7ba8f75b4bc8c54ca859e46"


def frozen_center() -> list[iv.mpf]:
    data = (SCRIPTS_DIR / "a025_center_dyadics.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != CENTER_SHA256:
        raise ValueError("wrong Part I centre")
    triples = validate_center(json.loads(data))
    return [iv.make_mpf(((s, m, e, m.bit_length()),) * 2) for s, m, e in triples]


def kernel_constant() -> iv.mpf:
    """C_hp = Gamma(1/4)^2/(2 pi^2) = 1/(sqrt(pi) AGM(1,1/sqrt(2)))."""
    a, b = iv.mpf(1), 1 / iv.sqrt(iv.mpf(2))
    for _ in range(8):
        a, b = (a + b) / 2, iv.sqrt(a * b)
    return 1 / (iv.sqrt(iv.pi) * iv.mpf([b.a, a.b]))


def choose_lean_rationals(
    Y_iv: iv.mpf, Z_iv: iv.mpf, Z2_iv: iv.mpf, r_max_iv: iv.mpf
) -> tuple[Fraction, Fraction, Fraction, Fraction, Fraction]:
    """Demand the original two radii and check the exact rational stress test."""
    Y, Z, Z2 = Fraction(232, 10**18), Fraction(88, 100), Fraction(49600000)
    r_lo, r_hi = Fraction(31, 10**16), Fraction(9, 5000000000)
    for label, value, budget in zip(("Y", "Z", "Z2"), (Y_iv, Z_iv, Z2_iv), (Y, Z, Z2)):
        if not 0 <= dyadic_to_fraction(encode(value)[1]) <= budget:
            raise ValueError(f"{label} exceeds budget {budget}: {value}")
    if not 0 < r_lo <= r_hi <= dyadic_to_fraction(encode(r_max_iv)[0]):
        raise ValueError("radii outside certified ball")
    for r in (r_lo, r_hi):
        if Fraction(101, 100) * (Y / r + Z + Z2 * r) >= 1:
            raise ValueError("rational stress test failed")
    return Y, Z, Z2, r_lo, r_hi


def pack_iv(x: iv.mpf) -> dict:
    return {"exact_iv": encode(x), "lo": lo(x), "hi": hi(x)}


def main():
    t0 = time.time()
    dps = 60
    iv.dps = dps
    mp.dps = dps + 15

    seed_path = SCRIPTS_DIR / "step1_multipanel_newton50.json"
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    edges_frac = seed["edges_frac"]
    N_list = list(seed["N_list"])
    pin_panel = int(seed["pin_panel"])
    c_pin_num, c_pin_den = seed["c_pin_frac"]

    edges = [iv.mpf(n) / d for n, d in edges_frac]
    c_pin = iv.mpf(c_pin_num) / c_pin_den
    C_hp = kernel_constant()

    z_bar = frozen_center()
    dim = len(z_bar)
    n_coeff = dim - 2
    print(f"[Step 0] Loaded exact frozen dyadics (dim={dim})", flush=True)

    # Step 1: Certified continuum F(z_bar)|_S (E1) and Chebyshev-Parseval Y_tail (E2)
    res1 = compute_rigorous_F_and_Ytail_iv(z_bar, edges, N_list, pin_panel, c_pin, C_hp, dps_main=dps)
    f_mid = res1["f_mid"]
    f_rad = [point_iv_from_upper(v) for v in res1["f_rad"]]
    Y_tail_by_panel = [iv.mpf([0, upper(v)]) for v in res1["Y_tail_by_panel"]]
    Y_tail = point_iv_from_upper(sum(Y_tail_by_panel, iv.mpf(0)))
    print(
        f"[Step 1] E1/E2 certified in {res1['elapsed_step1']:.2f}s: "
        f"||f_mid||_1 ~ {sum(hi(abs(v)) for v in f_mid):.3e}, "
        f"||f_rad||_1 ~ {sum(hi(v) for v in f_rad):.3e}, Y_tail ~ {hi(Y_tail):.4e}",
        flush=True,
    )

    # Step 4: Operator-derived BiDualIV C_2 on closedBall(z_bar, r_max) (E6)
    r_max_str = "1e-6"
    r_max = iv.mpf(r_max_str)
    res4 = compute_rigorous_C2_iv(z_bar, edges, N_list, C_hp, res1, r_max_str=r_max_str, dps_out=dps)
    C2 = point_iv_from_upper(res4["C2"])
    print(
        f"[Step 4] E6 certified in {res4['elapsed_step4']:.2f}s: "
        f"C2 ~ {hi(C2):.6e} on closedBall(z_bar, {r_max_str})",
        flush=True,
    )

    # Step 2: Exact Fubini DF(z_bar)|_{S x S} (E3) and all-column H^1 leak (E4)
    res2 = compute_rigorous_J_and_leak_iv(
        z_bar, edges, N_list, pin_panel, C_hp, res1, dps_out=dps, c2_info=res4
    )
    J_mid = res2["J_mid"]
    J_rad = [[point_iv_from_upper(v) for v in row] for row in res2["J_rad"]]
    Z0_leak = point_iv_from_upper(res2["leak"])
    print(
        f"[Step 2] E3/E4 certified in {res2['elapsed_step2']:.2f}s: "
        f"max(J_rad) = {res2['max_J_rad']:.3e}, leak ~ {hi(Z0_leak):.6f} "
        f"(p_col={hi(res2['leak_p_col']):.6f}, lam0_col={hi(res2['leak_lam0_col']):.6f})",
        flush=True,
    )

    # Matrix preconditioner A_S and outward-rounded bounds for (Q1), (Q2), (Q4a), (Q4)
    A_S = invert_J_mid_mp(J_mid, dps=dps)
    A_l1_raw = max((sum((abs(A_S[i][j]) for i in range(dim)), iv.mpf(0)) for j in range(dim)), key=upper)
    A_l1 = point_iv_from_upper(A_l1_raw)

    Y_fin_acc = iv.mpf(0)
    for i in range(dim):
        mid_af = abs(sum((A_S[i][k] * f_mid[k] for k in range(dim)), iv.mpf(0)))
        rad_af = sum((abs(A_S[i][k]) * f_rad[k] for k in range(dim)), iv.mpf(0))
        Y_fin_acc += mid_af + rad_af
    Y_fin = point_iv_from_upper(Y_fin_acc)
    Y_total = point_iv_from_upper(Y_fin + Y_tail)

    z0_fin_max = iv.mpf(0)
    for j in range(dim):
        col_sum = iv.mpf(0)
        for i in range(dim):
            d_ij = iv.mpf(1) if i == j else iv.mpf(0)
            m_ij = abs(d_ij - sum((A_S[i][k] * J_mid[k][j] for k in range(dim)), iv.mpf(0)))
            r_ij = sum((abs(A_S[i][k]) * J_rad[k][j] for k in range(dim)), iv.mpf(0))
            col_sum += m_ij + r_ij
        if upper(col_sum) > upper(z0_fin_max):
            z0_fin_max = col_sum
    Z0_fin = iv.mpf([0, upper(z0_fin_max)])
    Z0_total = point_iv_from_upper(Z0_fin + Z0_leak)
    print(
        f"[Matrix] ||A_S||_1 ~ {hi(A_l1):.6f}, Y_fin ~ {hi(Y_fin):.4e}, Y ~ {hi(Y_total):.4e}, "
        f"Z0_fin ~ {hi(Z0_fin):.4e}, Z0 ~ {hi(Z0_total):.6f}",
        flush=True,
    )

    # Step 3: Cushion-free continuum all-k Z_1 across all 5 panels (E5)
    Z1_raw, Z1_breakdown, z1_aux = compute_rigorous_Z1_iv(
        z_bar, edges, N_list, C_hp, A_S, res1, dps_out=dps, c2_info=res4
    )
    Z1_total = point_iv_from_upper(Z1_raw)
    Z_total = point_iv_from_upper(Z0_total + Z1_total)
    Z2 = point_iv_from_upper(max(A_l1, iv.mpf(1), key=upper) * C2)
    print(
        f"[Step 3] E5 certified in {z1_aux['elapsed_step3']:.2f}s: "
        f"Z1 ~ {hi(Z1_total):.6f}, Z = Z0 + Z1 ~ {hi(Z_total):.6f}, Z2 ~ {hi(Z2):.6e}",
        flush=True,
    )
    for row in Z1_breakdown:
        print(
            f"  Panel {row['panel']} (N={row['N']}): total ~ {hi(row['total']):.6f} "
            f"(low={hi(row['low']):.5f}, high+tail={hi(row['high_and_tail']):.5f}, "
            f"other={hi(row['other']):.5f})",
            flush=True,
        )

    if not (hi(Z_total) < 1.0):
        raise AssertionError(f"Contraction failed: Z0 + Z1 = {hi(Z_total):.6f} >= 1")

    # Select clean exact rational constants for Lean (A025Backbone.lean & A025Reduction.lean)
    Y_rat, Z_rat, Z2_rat, r_lo_rat, r_hi_rat = choose_lean_rationals(Y_total, Z_total, Z2, r_max)
    r_lo = iv.mpf(r_lo_rat.numerator) / r_lo_rat.denominator
    r_hi = iv.mpf(r_hi_rat.numerator) / r_hi_rat.denominator
    S_lo = Y_total / r_lo + Z_total + Z2 * r_lo
    S_hi = Y_total / r_hi + Z_total + Z2 * r_hi
    inf_1pct = iv.mpf(101) / 100
    S_lo_1pct = (inf_1pct * Y_total) / r_lo + (inf_1pct * Z_total) + (inf_1pct * Z2) * r_lo
    S_hi_1pct = (inf_1pct * Y_total) / r_hi + (inf_1pct * Z_total) + (inf_1pct * Z2) * r_hi
    if not (hi(S_lo) < 1.0 and hi(S_hi) < 1.0 and hi(S_lo_1pct) < 1.0 and hi(S_hi_1pct) < 1.0 and hi(r_hi) <= lo(r_max)):
        raise AssertionError("Interval radii polynomial check failed")

    verdict = "CERTIFIED_NK_CAP_PASS"
    lean_rationals = {
        "Y": [Y_rat.numerator, Y_rat.denominator],
        "Z": [Z_rat.numerator, Z_rat.denominator],
        "Z2": [Z2_rat.numerator, Z2_rat.denominator],
        "r_lo": [r_lo_rat.numerator, r_lo_rat.denominator],
        "r_hi": [r_hi_rat.numerator, r_hi_rat.denominator],
    }

    z_bar_exact = [dyadic_point_tuple(v) for v in z_bar]
    finite_data_obj = {
        "schema": "hqsw_a025_part1_finite_data_v1",
        "N_list": N_list,
        "dim": dim,
        "z_bar": z_bar_exact,
        "f_mid": [dyadic_point_tuple(v) for v in f_mid],
        "f_rad": [dyadic_upper_tuple(v) for v in f_rad],
        "A_S": [[dyadic_point_tuple(v) for v in row] for row in A_S],
        "J_mid": [[dyadic_point_tuple(v) for v in row] for row in J_mid],
        "J_rad": [[dyadic_upper_tuple(v) for v in row] for row in J_rad],
        "Y_tail": dyadic_upper_tuple(Y_tail),
        "leak": dyadic_upper_tuple(Z0_leak),
        "Z1": dyadic_upper_tuple(Z1_total),
        "C2": dyadic_upper_tuple(C2),
        "a": dyadic_upper_tuple(A_l1),
        "r_max": [int(r_max._mpi_[0][0]), int(r_max._mpi_[0][1]), int(r_max._mpi_[0][2])],
        "lean_rationals": lean_rationals,
    }

    CERT_DIR.mkdir(parents=True, exist_ok=True)
    fdata_path = CERT_DIR / "a025_part1_finite_data.json.gz"
    fdata_bytes = json.dumps(finite_data_obj, separators=(",", ":")).encode("utf-8")
    fdata_gz = gzip.compress(fdata_bytes, compresslevel=9, mtime=0)
    fdata_path.write_bytes(fdata_gz)
    fdata_sha = hashlib.sha256(fdata_gz).hexdigest()

    # Certified physical parameter enclosures on closedBall(z_bar, r_lo)
    r_lo_hi = upper(r_lo)
    p_cert = z_bar[n_coeff] + iv.mpf([-r_lo_hi, r_lo_hi])
    beta_cert = (p_cert - iv.mpf(1) / 2) / 2
    tcl_cert = iv.mpf(1) / (2 * beta_cert)
    tct_cert = (tcl_cert - 2) / 2
    lam0_cert = z_bar[n_coeff + 1] + iv.mpf([-r_lo_hi, r_lo_hi])

    p_bar_str = mp.nstr(mp.mpf(z_bar[n_coeff].mid), 52)
    lam0_bar_str = mp.nstr(mp.mpf(z_bar[n_coeff + 1].mid), 52)

    source_hashes = {
        "a025_center_dyadics.json": CENTER_SHA256,
        "hqsw_interval.py": hashlib.sha256((SCRIPTS_DIR / "hqsw_interval.py").read_bytes()).hexdigest(),
        "certify_part1_pointwise_a025.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rigorous_part1_velocity.py": hashlib.sha256((SCRIPTS_DIR / "rigorous_part1_velocity.py").read_bytes()).hexdigest(),
        "rigorous_part1_bounds.py": hashlib.sha256((SCRIPTS_DIR / "rigorous_part1_bounds.py").read_bytes()).hexdigest(),
        "check_q1_q4_a025.py": hashlib.sha256((SCRIPTS_DIR / "check_q1_q4_a025.py").read_bytes()).hexdigest(),
        "step1_multipanel_newton50.json": hashlib.sha256(seed_path.read_bytes()).hexdigest(),
        "a025_part1_finite_data.json.gz": fdata_sha,
    }

    out = {
        "mission": "Pointwise 60-Digit Multi-Panel Physical-x NK CAP at alpha = 1/4",
        "tier": "interval_cap",
        "verdict": verdict,
        "alpha": "1/4",
        "edges_frac": edges_frac,
        "N_list": N_list,
        "pin_panel": pin_panel,
        "c_pin_frac": [c_pin_num, c_pin_den],
        "dps": dps,
        "p_bar_str": p_bar_str,
        "lam0_bar_str": lam0_bar_str,
        "z_bar_exact": z_bar_exact,
        "lean_rationals": lean_rationals,
        "certified_parameters": {
            "p": pack_iv(p_cert),
            "beta_inf": pack_iv(beta_cert),
            "tilde_c_l": pack_iv(tcl_cert),
            "tilde_c_theta": pack_iv(tct_cert),
            "lam0": pack_iv(lam0_cert),
        },
        "bounds": {
            "Y_fin": pack_iv(Y_fin),
            "Y_tail": pack_iv(Y_tail),
            "Y_tail_by_panel": [pack_iv(v) for v in Y_tail_by_panel],
            "Y": pack_iv(Y_total),
            "Z0_fin": pack_iv(Z0_fin),
            "Z0_leak": pack_iv(Z0_leak),
            "Z0": pack_iv(Z0_total),
            "Z1": pack_iv(Z1_total),
            "Z": pack_iv(Z_total),
            "C2": pack_iv(C2),
            "Z2": pack_iv(Z2),
            "A_l1": pack_iv(A_l1),
            "norm_A_afp": pack_iv(z1_aux["norm_A_afp"]),
        },
        "Z1_by_panel": [
            {k: (pack_iv(v) if isinstance(v, iv.mpf) else v) for k, v in item.items()}
            for item in Z1_breakdown
        ],
        "radii_check": {
            "r_max": pack_iv(r_max),
            "r_lo": pack_iv(r_lo),
            "r_hi": pack_iv(r_hi),
            "S_r_lo": pack_iv(S_lo),
            "S_r_hi": pack_iv(S_hi),
            "convexity_note": "S(r) = Y/r + Z + Z2*r satisfies S''(r) = 2*Y/r^3 > 0 on (0, r_max]; S(r_lo)<1 and S(r_hi)<1 certify S(r)<1 for all r in [r_lo, r_hi].",
        },
        "source_hashes": source_hashes,
    }

    cap_path = CERT_DIR / "a025_multipanel_cap.json"
    cap_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {fdata_path} ({len(fdata_gz) / 1024:.1f} KiB) and {cap_path}", flush=True)

    # Mandatory standalone exact-rational re-check of (Q1)-(Q5) before reporting success:
    verify_q1_q4(REPO_ROOT, verbose=True)
    print(f"\n=== ALL (E1)-(E6) & (Q1)-(Q5) CERTIFIED PASS ({time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
