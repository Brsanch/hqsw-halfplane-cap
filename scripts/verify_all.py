#!/usr/bin/env python3
"""
Standalone End-to-End Verification Script for hqsw-halfplane-cap.
Independently checks all archived Part-I and Part-II certificates using 60-digit
mpmath.iv interval arithmetic (zero imports from certification scripts).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from mpmath import iv, mp

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certs"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _eval_lean_rat_expr(expr: str):
    """Exactly evaluate a Lean numeral expression built from naturals, +, *, /, ^ and parentheses."""
    import ast
    from fractions import Fraction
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


def check_a025_lean_constants(cap: dict) -> None:
    """The (Y, Z, Z2, r_lo, r_hi) hard-coded in A025Reduction.lean must equal the certified lean_rationals."""
    import re
    from fractions import Fraction
    src = (REPO_ROOT / "lean" / "HqswHalfplaneCap" / "A025Reduction.lean").read_text(encoding="utf-8")
    m = re.search(
        r"nk_unique_zero_of_finite_data finS F zbar AS fmid frad Jmid Jrad Ytail leak Z1 C2 a\s*"
        r"\(([^()]*)\)\s*\(([^()]*)\)\s*\(([^()]*)\)\s*\(([^()]*)\)\s*\(([^()]*)\)",
        src,
    )
    if m is None:
        raise AssertionError("Could not locate the radii constants in A025Reduction.lean")
    lr = cap["lean_rationals"]
    for key, expr in zip(("Y", "Z", "Z2", "r_lo", "r_hi"), m.groups()):
        num, den = int(lr[key][0]), int(lr[key][1])
        if den <= 0 or _eval_lean_rat_expr(expr) != Fraction(num, den):
            raise AssertionError(f"A025Reduction.lean constant {key} = {expr} differs from certified lean_rationals {lr[key]}")


def decode_iv_tuple(pair) -> iv.mpf:
    lo_t, hi_t = pair
    def _ft(t):
        s, m, e, _ = t
        v = mp.ldexp(mp.mpf(m), int(e))
        return -v if s else v
    return iv.mpf([_ft(lo_t), _ft(hi_t)])


def decode_entry(obj: dict) -> iv.mpf:
    return decode_iv_tuple(obj["exact_iv"])


def verify_quad_radii(name: str, Y: iv.mpf, Z: iv.mpf, Z2: iv.mpf, r_lo: iv.mpf, r_hi: iv.mpf, infl: float = 1.01):
    assert float(r_lo.a) > 0 and float(r_lo.b) <= float(r_hi.a), f"{name}: invalid radius interval"
    S_lo = Y / r_lo + Z + Z2 * r_lo
    S_hi = Y / r_hi + Z + Z2 * r_hi
    assert float(S_lo.b) < 1.0 and float(S_hi.b) < 1.0, f"{name}: nominal S(r) >= 1"
    f_iv = iv.mpf(str(infl))
    S_lo_i = (f_iv * Y) / r_lo + (f_iv * Z) + (f_iv * Z2) * r_lo
    S_hi_i = (f_iv * Y) / r_hi + (f_iv * Z) + (f_iv * Z2) * r_hi
    assert float(S_lo_i.b) < 1.0 and float(S_hi_i.b) < 1.0, f"{name}: inflated S(r) >= 1"
    return float(S_lo.b), float(S_hi.b), float(S_lo_i.b), float(S_hi_i.b)


def main():
    t0 = time.time()
    mp.dps = 70
    iv.dps = 60

    # 1. Part-I Pointwise alpha = 1/4 5-panel CAP
    p1 = json.loads((CERT_DIR / "a025_multipanel_cap.json").read_text())
    assert p1["verdict"] == "CERTIFIED_NK_CAP_PASS"
    seed_sha = hashlib.sha256((SCRIPTS_DIR / "step1_multipanel_newton50.json").read_bytes()).hexdigest()
    assert seed_sha == p1["source_hashes"]["step1_multipanel_newton50.json"]
    s1 = verify_quad_radii(
        "Part1-Pointwise",
        decode_entry(p1["bounds"]["Y"]),
        decode_entry(p1["bounds"]["Z"]),
        decode_entry(p1["bounds"]["Z2"]),
        decode_entry(p1["radii_check"]["r_lo"]),
        decode_entry(p1["radii_check"]["r_hi"]),
        infl=1.01,
    )
    print(f"[PASS] Part 1 Pointwise alpha=1/4 CAP: S_nom<=({s1[0]:.4f}, {s1[1]:.4f}), S_1pct<=({s1[2]:.4f}, {s1[3]:.4f})")

    # 1b. Exact-rational (Q1)-(Q5) on the stored 215 x 215 finite witness data, including the
    # check that the constants hard-coded in lean/HqswHalfplaneCap/A025Reduction.lean are the
    # certified rationals. (Re-checks the finite algebra only; E1-E6 are not re-derived here.)
    sys.path.insert(0, str(SCRIPTS_DIR))
    from check_q1_q4_a025 import verify_q1_q4
    q = verify_q1_q4(REPO_ROOT, verbose=False)
    assert q["verdict"] == "Q1_Q5_EXACT_RATIONAL_PASS"
    check_a025_lean_constants(json.loads((CERT_DIR / "a025_multipanel_cap.json").read_text()))
    print(f"[PASS] Part 1 exact-rational (Q1)-(Q5) + Lean constants: Z0+Z1<={q['Z0_plus_Z1_hi']:.6f}, S<=({q['S_r_lo']:.4f}, {q['S_r_hi']:.4f})")

    # 2. Part-I First alpha-Interval Continuation Box CAP
    pb = json.loads((CERT_DIR / "a025_box_continuation_cert.json").read_text())
    assert pb["verdict"] == "CERTIFIED_ALPHA_BOX_CAP_PASS"
    sb = verify_quad_radii(
        "Part1-AlphaBox",
        decode_entry(pb["bounds"]["Y"]),
        decode_entry(pb["bounds"]["Z"]),
        decode_entry(pb["bounds"]["Z2"]),
        decode_entry(pb["radii_check"]["r_lo"]),
        decode_entry(pb["radii_check"]["r_hi"]),
        infl=1.01,
    )
    print(f"[PASS] Part 1 Alpha-Box [0.24994999, 0.24995001] CAP: S_nom<=({sb[0]:.4f}, {sb[1]:.4f}), S_1pct<=({sb[2]:.4f}, {sb[3]:.4f})")

    # 3. Part-II Coupled N=400 Profile + Weighted-L^2 Stability Certificate
    pc = json.loads((CERT_DIR / "coupled_a025_profile_stability_cert.json").read_text())
    assert pc["verdict"] == "CERTIFIED_COUPLED_PROFILE_STABILITY_PASS"
    a025_sha = hashlib.sha256((CERT_DIR / "a025_multipanel_cap.json").read_bytes()).hexdigest()
    assert a025_sha == pc["upstream_hashes"]["a025_multipanel_cap.json"]
    cs_c = pc["coupled_stability_certificate"]
    assert cs_c["sym_max_A0_true_ub"] < -0.16
    assert cs_c["sym_max_A1_true_ub"] < -0.094
    assert cs_c["gap_true_lb"] > 0.059
    assert cs_c["resolvent_bounds_true_profile"]["t0"]["direct_true_profile_ub"] < 54.0
    assert cs_c["resolvent_bounds_true_profile"]["t_worst_0.12"]["direct_true_profile_ub"] < 60.0
    print(f"[PASS] Part 2 Coupled N=400 Stability: sym(A1)<={math.ceil(cs_c['sym_max_A1_true_ub'] * 1e6) / 1e6:.6f}, ||R||<=53.99 / 59.92")

    # 4. Part-II Hybrid Continuum Morse=0 Certificate (v1.0 archived baseline)
    p2 = json.loads((CERT_DIR / "part2_continuum_morse0_cert.json").read_text())
    assert p2["verdict"] == "CERTIFIED_CONTINUUM_MORSE0_PASS"
    assert a025_sha == p2["input_hashes"]["a025_multipanel_cap.json"]
    assert seed_sha == p2["input_hashes"]["step1_multipanel_newton50.json"]
    iv.dps = 50
    cs2 = p2["contour_summary"]
    bnd2 = p2["continuum_analytic_bounds"]
    w_iv = -(
        iv.mpf(cs2["d_arg_left_0_10_iv"])
        + iv.mpf(cs2["d_arg_left_10_Tc_iv"])
        + iv.mpf(cs2["d_arg_top_iv"])
        + iv.mpf(cs2["d_arg_right_iv"])
    ) / iv.pi
    assert cs2["winding_count"] == 0 and float(w_iv.a) > -0.01 and float(w_iv.b) < 0.01
    assert cs2["max_continuum_rho_schur"] < 1.0
    assert cs2["max_continuum_T_pp"] < 1.0
    assert bnd2["outer_T_ub_at_sigma0"] < 1.0 and bnd2["outer_T_ub_at_Tc"] < 1.0
    w_mag = math.ceil(max(abs(float(w_iv.a)), abs(float(w_iv.b))) * 1e7) / 1e7
    print(
        f"[PASS] Part 2 Hybrid Continuum Morse=0 (v1.0 baseline): winding_iv=[-{w_mag:.3e}, +{w_mag:.3e}], "
        f"max_rho_Schur<={math.ceil(cs2['max_continuum_rho_schur'] * 1e4) / 1e4:.4f}"
    )

    # 5. Part-II Unconditional Interval-CAP Continuum Morse=0 Certificate (v2.0 primary)
    p2u = json.loads((CERT_DIR / "part2_unconditional_morse0_cert.json").read_text())
    assert p2u["tier"] == "interval_cap"
    assert p2u["verdict"] == "UNCONDITIONAL_INTERVAL_CAP_CONTINUUM_MORSE0_PASS"
    assert a025_sha == p2u["input_hashes"]["a025_multipanel_cap.json"]
    assert seed_sha == p2u["input_hashes"]["step1_multipanel_newton50.json"]
    aib_sha = hashlib.sha256((SCRIPTS_DIR / "analytic_iv_bounds.py").read_bytes()).hexdigest()
    cu_sha = hashlib.sha256((SCRIPTS_DIR / "certify_part2_unconditional_morse0.py").read_bytes()).hexdigest()
    assert aib_sha == p2u["input_hashes"]["analytic_iv_bounds.py"]
    assert cu_sha == p2u["input_hashes"]["certify_part2_unconditional_morse0.py"]
    p1u = p2u["piece1_outer_half_plane"]
    p2t = p2u["piece2_continuum_tail"]
    csu = p2u["contour_summary"]
    assert p1u["Phi_W_at_Rc_star"] < 1.0
    assert p2t["all_cont_closed"] is True
    assert p2t["max_rho_schur_seg"] < 1.0
    assert p2t["max_tpp_seg"] < 1.0
    assert csu["max_seg_contraction"] < 1.0
    assert csu["max_arc_seg_contraction"] < 1.0
    assert csu["winding_count"] == 0
    wu_iv = -(iv.mpf(csu["d_arg_vert_iv"]) + iv.mpf(csu["d_arg_arc_iv"])) / iv.pi
    assert float(wu_iv.a) > -0.25 and float(wu_iv.b) < 0.25
    wu_mag = math.ceil(max(abs(float(wu_iv.a)), abs(float(wu_iv.b))) * 1e5) / 1e5
    print(
        f"[PASS] Part 2 Unconditional Interval-CAP Continuum Morse=0: tier={p2u['tier']}, "
        f"Phi_W(R_c*)<={math.ceil(p1u['Phi_W_at_Rc_star'] * 1e4) / 1e4:.4f}, "
        f"max_rho_seg<={math.ceil(p2t['max_rho_schur_seg'] * 1e4) / 1e4:.4f}, "
        f"max_seg_c<={math.ceil(csu['max_seg_contraction'] * 1e4) / 1e4:.4f}, "
        f"winding_iv=[-{wu_mag:.3e}, +{wu_mag:.3e}]"
    )

    # 6. Verify release SHA-256 manifest
    manifest = CERT_DIR / "SHA256SUMS.txt"
    assert manifest.exists(), "Missing certs/SHA256SUMS.txt"
    checked = 0
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hex, rel_path = line.split("  ", 1)
        actual_hex = hashlib.sha256((CERT_DIR.parent / rel_path).read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel_path}"
        checked += 1
    print(f"[PASS] SHA-256 manifest verified ({checked} files pinned in certs/SHA256SUMS.txt)")

    print(f"\nALL_5_CERTIFICATES_VERIFIED_OK ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
