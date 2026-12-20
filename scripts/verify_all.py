#!/usr/bin/env python3
"""
Standalone Consistency & Provenance Verification Script for hqsw-halfplane-cap.
Checks SHA-256 provenance and re-evaluates the final interval and scalar closure
inequalities across all archived Part-I, Part-II, and Part-III certificates using
mpmath.iv interval arithmetic. Imports the rational witness and contour replay
helpers for the archived Part-I and Part-II data.
Rebuilds the degree-24 Part III scalar bounds. Uses archived upstream spatial
estimates and historical LR data for their respective calculations.
"""
from __future__ import annotations

import hashlib
import json
from spectral_scope import VERDICT, require_scope
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from mpmath import iv, mp
from mpmath.libmp import to_float, round_ceiling, round_floor

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certs"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def iv_lo(x: iv.mpf) -> float:
    return to_float(x._mpi_[0], rnd=round_floor)


def iv_hi(x: iv.mpf) -> float:
    return to_float(x._mpi_[1], rnd=round_ceiling)


def _eval_lean_rat_expr(expr: str):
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


def check_a025_lean_constants(cap: dict) -> None:
    """The (Y, Z, Z2, r_lo, r_hi) hard-coded in A025Reduction.lean must equal the certified lean_rationals."""
    import re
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


def require_strict_int(val, label: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{label} must be an exact int, got {type(val).__name__}: {val!r}")
    return val


def require_iv_pair(pair, label: str) -> tuple[float, float]:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"{label} must be a 2-element [lo, hi] list, got {pair!r}")
    a, b = pair
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        raise TypeError(f"{label} endpoints must be real numbers, got {pair!r}")
    fa, fb = float(a), float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)) or fa > fb:
        raise ValueError(f"{label} must be finite and ordered lo <= hi, got {pair!r}")
    return fa, fb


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
    return tuple(iv_hi(x) for x in (S_lo, S_hi, S_lo_i, S_hi_i))


def verify_profile_endpoints(cap):
    """Check the far coefficient and velocity parameters in the profile theorem."""
    from check_q1_q4_a025 import dyadic_to_fraction as exact
    assert cap["N_list"] == [64, 32, 32, 48, 48]
    center = cap["z_bar_exact"]
    assert len(center) == 231
    far = sum((-1)**j * exact(c) for j, c in enumerate(center[180:229]))
    radius = exact(cap["radii_check"]["r_lo"]["exact_iv"][1])
    assert Fraction("0.8239868653512") <= far - radius <= far + radius <= Fraction("0.8239868653513")
    params = cap["certified_parameters"]
    l, u = map(exact, params["lam0"]["exact_iv"])
    a, b = map(exact, params["tilde_c_theta"]["exact_iv"])
    assert Fraction("3.1358625517798") <= l <= u <= Fraction("3.1358625517799")
    assert 0 < a <= b and Fraction("1.0156998433576") <= a*l <= b*u <= Fraction("1.0156998433577")
    assert 0 < exact(cap["bounds"]["C2"]["exact_iv"][1]) <= 1088239


def verify_profile_limits(cap):
    """Check the displayed upper bounds against the lossless endpoints."""
    from check_q1_q4_a025 import dyadic_to_fraction as exact, rat_pair_to_fraction
    bounds = cap["bounds"]
    limits = {"Y_fin": "1.791e-16", "Y": "2.249e-16", "Z0_fin": "6.711e-6",
              "Z0_leak": ".007370", "Z0": ".007377", "Z1": ".836831", "Z": ".844207",
              "C2": "1088239", "A_l1": "44.233394", "Z2": "48136480"}
    for key, limit in limits.items():
        assert 0 <= exact(bounds[key]["exact_iv"][1]) <= Fraction(limit), key
    panel_limits = (".836831", ".739410", ".431400", ".117053", ".334420")
    for row, limit in zip(cap["Z1_by_panel"], panel_limits, strict=True):
        total = exact(row["total"]["exact_iv"][1])
        assert 0 < total <= Fraction(limit) and total <= exact(bounds["Z1"]["exact_iv"][1])
    budget = {k: rat_pair_to_fraction(v) for k, v in cap["lean_rationals"].items()}
    assert budget == dict(Y=Fraction("2.32e-16"), Z=Fraction(".88"), Z2=49600000,
                          r_lo=Fraction("3.1e-15"), r_hi=Fraction("1.8e-9"))
    for key, raw, nominal, inflated in (
        ("r_lo", ".916754", ".954839", ".964388"), ("r_hi", ".930853", ".969281", ".978973")
    ):
        r = budget[key]
        y, z, z2 = (exact(bounds[name]["exact_iv"][1]) for name in ("Y", "Z", "Z2"))
        assert y/r + z + z2*r <= exact(cap["radii_check"]["S_" + key]["exact_iv"][1]) <= Fraction(raw)
        ratio = budget["Y"]/r + budget["Z"] + budget["Z2"]*r
        assert ratio <= Fraction(nominal) and ratio * Fraction("1.01") <= Fraction(inflated) < 1
    # Recompute the entire rational parameter image. Test the displayed
    # intervals independently of the SHA-256 check on the pre-repair inputs.
    p, lam = map(exact, cap["z_bar_exact"][-2:])
    r = budget["r_lo"]
    beta = (p - Fraction(1, 2))/2
    tcl = (1/(2*beta+r), 1/(2*beta-r))
    tct = tuple((x-2)/2 for x in tcl)
    for name, actual, left, right in (
        ("p", (p-r, p+r), ".87767257881667", ".87767257881669"),
        ("beta_inf", (beta-r/2, beta+r/2), ".18883628940833", ".18883628940835"),
        ("tilde_c_l", tcl, "2.64779614959918", "2.64779614959923"),
        ("tilde_c_theta", tct, ".32389807479959", ".32389807479962"),
        ("lam0", (lam-r, lam+r), "3.1358625517798", "3.1358625517799"),
    ):
        lo, hi = map(exact, cap["certified_parameters"][name]["exact_iv"])
        assert Fraction(left) <= lo <= actual[0] <= actual[1] <= hi <= Fraction(right), name


def verify_finite_reference(pc, step3):
    """Bind the direct and Woodbury records to one dyadic reference before transfer."""
    assert step3["tier"] == "interval_cap_conditional_on_heuristic_profile"
    assert (step3["alpha"], step3["beta_w"], step3["gamma_sep"]) == (0.25, 1.24, 0.035)
    assert (step3["N"], step3["panels"], step3["degree"], step3["rank_r"],
            step3["deflation_shift"]) == (400, 20, 20, 48, -0.5)
    assert step3["input_hashes"] == {
        name: hashlib.sha256((SCRIPTS_DIR / name).read_bytes()).hexdigest()
        for name in ("step1_hp_newton.json", "scan_beta.py", "step3_dwr_iv_cert.py")
    }
    assert pc["upstream_hashes"]["step1_hp_newton.json"] == step3["input_hashes"]["step1_hp_newton.json"]
    matrices = step3["matrix_sha256"]
    assert matrices == pc["reference_matrix_sha256"] and set(matrices) == {"L", "A0", "F2", "L_def"}
    assert all(len(value) == 64 and int(value, 16) > 0 for value in matrices.values())
    assert step3["symmetry_mode_verification"]["pass"] is True
    assert set(step3["dwr_iv_60dps"]) == {"t0", "t_worst_0.12"}
    for label, imag in (("t0", 0.0), ("t_worst_0.12", 0.12)):
        rec = step3["dwr_iv_60dps"][label]
        assert rec["z"] == [-0.035, imag] and rec["dps"] == 60
        assert 0 <= rec["iv_M_dwr_defect_ub"] < 1 and 0 < rec["dwr_margin_lb"] <= 1
        m = iv.mpf(rec["woodbury_peeled_ub"])
        q = m * (iv.mpf(step3["peel_error_ub"]) + 2**-52)
        assert 0 < iv_hi(q) < 1 and iv_hi(m / (1 - q)) == rec["woodbury_resolvent_ub"]


def verify_kernel_constants(pc):
    """A higher precision interval must fit inside each archived enclosure."""
    from hqsw_interval import decode
    old = iv.dps
    try:
        iv.dps = 90
        c = iv.gamma(iv.mpf(5)/4) / (iv.sqrt(2) * iv.pi * iv.gamma(iv.mpf(3)/4))
        beta = iv.gamma(iv.mpf(1)/4) * iv.gamma(iv.mpf(14)/100) / iv.gamma(iv.mpf(39)/100)
        odd = 2 * (iv.sqrt(2) * iv.log(1 + iv.sqrt(2)) + iv.pi / iv.sqrt(2))
        for name, value in (("c0", c), ("C_hp", 4*c), ("B_beta", beta), ("odd_kernel", odd)):
            stored = decode(pc["constant_enclosures"][name])
            assert 0 < stored.a <= value.a < value.b <= stored.b, name
    finally:
        iv.dps = old


def verify_finite_comparison(pc, step3):
    """Replay the conditional N=400 bounds from the six discrete components."""
    from hqsw_interval import encode
    assert (pc["tier"], pc["verdict"], pc["conditional_on"]) == (
        "conditional", "CONDITIONAL_FINITE_GALERKIN_PASS", "G")
    assert pc["unverified_transfer_inputs"] == [
        "raw_center_integral_velocity_and_joins", "decimal_reference_to_binary64_assembly"]
    assert pc["scope_note"].startswith("Conditional on (G)") and "UNCONDITIONAL" not in pc["scope_note"].upper()
    assert (pc["alpha"], pc["N_galerkin"], pc["beta_w"], pc["gamma_sep"]) == ("1/4", 400, 1.24, 0.035)
    assert iv.dps == 60
    verify_finite_reference(pc, step3)
    verify_kernel_constants(pc)
    b = pc["operator_perturbation_bounds"]
    cs = pc["coupled_stability_certificate"]
    assert b["cholesky_pad"] == "1.0000000001"
    assert b["dA0_sym_method"] == "cholesky_pad * (dA0_adv_ub + dA0_cloc_ub)"
    keys = ("dA0_adv_ub", "dA0_cloc_ub", "dK_v2_ub", "dK_th1_ub", "dK_th2_ub", "dK_th3_ub")
    assert all(math.isfinite(b[k]) and b[k] >= 0 for k in keys)
    assert Fraction(b[keys[0]]) <= Fraction("1.235601e-6")
    assert Fraction(b[keys[1]]) <= Fraction("6.640e-9")
    pad = iv.mpf(1) + iv.mpf("1e-10")
    transport = pad * sum(iv.mpf(b[k]) for k in keys[:2])
    delta = pad * sum(iv.mpf(b[k]) for k in keys)
    ref = step3["rump_cholesky_dissipativity"]
    assert Fraction(ref["sym_max_A0_ub"]) <= Fraction("-0.16199300875")
    a0 = iv.mpf(ref["sym_max_A0_ub"]) + transport
    a1 = iv.mpf(ref["sym_max_A1_ub"]) + delta
    gap = -a1 - iv.mpf("0.035")

    def check_upper(record, name, bound):
        assert record[name + "_iv"] == encode(bound), name
        assert record[name + "_ub"] == iv_hi(bound), name

    check_upper(b, "dA0_sym", transport)
    check_upper(b, "dL_total", delta)
    check_upper(cs, "sym_max_A0_true", a0)
    check_upper(cs, "sym_max_A1_true", a1)
    assert cs["gap_true_iv"] == encode(gap) and cs["gap_true_lb"] == iv_lo(gap)
    assert cs["gamma1_true_iv"] == encode(-a1) and cs["gamma1_true_lb"] == iv_lo(-a1)
    assert Fraction(iv_hi(delta)) <= Fraction("1.405e-6")
    assert Fraction(iv_hi(a0)) <= Fraction("-0.161991")
    assert Fraction(iv_hi(a1)) <= Fraction("-0.094352") and Fraction(iv_lo(gap)) >= Fraction("0.059352")

    points = {"t0": (0, "53.971", "221.614"), "t_worst_0.12": (0.12, "59.898", "208.647")}
    records = cs["resolvent_bounds_true_profile"]
    assert set(records) == set(points)
    direct = []
    for name, (t, d_max, w_max) in points.items():
        rec = records[name]
        assert rec["z"] == [-0.035, t]
        assert rec["inverse_norm_ub"] > 0 and 0 <= rec["inverse_residual_ub"] < 1
        d = iv.mpf(rec["inverse_norm_ub"]) / (1 - iv.mpf(rec["inverse_residual_ub"]))
        w = iv.mpf(step3["dwr_iv_60dps"][name]["woodbury_resolvent_ub"])
        assert rec["direct_ref_rump_ub"] == iv_hi(d) and rec["woodbury_ref_ub"] == iv_hi(w)
        for route, m, limit in (("direct", d, d_max), ("woodbury", w, w_max)):
            q = m * delta
            assert 0 < iv_hi(q) == rec[route + "_neumann_q_ub"] < 1
            bound = m / (1 - q)
            check_upper(rec, route + "_true_profile", bound)
            assert Fraction(iv_hi(bound)) <= Fraction(limit)
        direct.append(math.ceil(Fraction(rec["direct_true_profile_ub"]) * 1000) / 1000)
    return (math.ceil(Fraction(iv_hi(a0)) * 10**6) / 10**6, *direct)


def verify_box_scaling(box):
    """Use the normalization for variable alpha even on the legacy diagnostic."""
    from hqsw_interval import decode, encode
    params = box["estimated_parameters"]
    alpha = decode(box["alpha_box"]["exact_iv"])
    c_l = decode(params["tilde_c_l"]["exact_iv"])
    c_theta = 2 * alpha * c_l - 1
    assert params["tilde_c_theta"] == {
        "exact_iv": encode(c_theta), "lo": iv_lo(c_theta), "hi": iv_hi(c_theta)}
    return c_theta


def verify_legacy_box(box, report):
    """Verify the scope of the diagnostic and identify the available inputs."""
    assert box["tier"] == report["tier"] == "diagnostic"
    assert box["verdict"] == report["box_verdict"] == "ALPHA_BOX_DIAGNOSTIC_PASS"
    assert report["verdict"] == "DIAGNOSTIC_PASS"
    assert report["input_sha256"] == hashlib.sha256((CERT_DIR / "a025_box_continuation_cert.json").read_bytes()).hexdigest()
    assert box["alpha_mid_frac"] == [24995, 100000] and box["alpha_halfwidth_frac"] == [1, 100000000]
    assert iv_hi(decode_entry(box["alpha_box"])) < 0.25
    theta = verify_box_scaling(box)
    points = report["checks"]["pointwise_endpoints_and_midpoint"]["points"]
    assert set(points) == {"alpha_lo", "alpha_mid", "alpha_hi"}
    for label, alpha in (("alpha_lo", 0.24994999), ("alpha_mid", 0.24995), ("alpha_hi", 0.24995001)):
        pt = points[label]
        assert abs(pt["alpha"] - alpha) < 1e-15
        tct = pt["tilde_c_l_sol"] * (1 - pt["p_sol"])
        assert abs(tct - (2 * alpha * pt["tilde_c_l_sol"] - 1)) < 1e-14
        assert iv_lo(theta) <= tct == pt["tilde_c_theta_sol"] <= iv_hi(theta)
        assert pt["tct_in_box"] is True
    assert all(check["pass"] is True for check in report["checks"].values())
    inputs = [SCRIPTS_DIR / "box_anchor50.json"]
    if "historical_source" in box:
        assert report["producer_verified"] is False
        assert box["historical_source"]["name"] == "step3_certify_box_iv.py"
        assert box["historical_source"]["sha256"] == "71b7430b5816265f00fad078b235403b21530f6693fa81cbb4de026862748092"
    else:
        inputs.append(SCRIPTS_DIR / "certify_part1_alpha_box.py")
        assert report["producer_verified"] is True
    assert box["source_hashes"] == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}


def verify_transport_domain(cap, stage_b):
    """Check the kernel, dissipation and search range used in the continuation proof."""
    ball = stage_b["ball_perturbation_lr"]
    assert Fraction(ball["gamma0_min_lb"]) >= Fraction("0.161948")
    assert 0 < Fraction(ball["kappa_K_ub"]) <= Fraction("3.955588")
    assert 0 < Fraction(ball["delta_K_op_ub"]) <= Fraction("1.194e-6")
    # The monotone searches in eval_U_jets_real_iv always have admissible
    # endpoints. The left search only runs at x >= 32. On the right even
    # the last collar query has an 8*x target below the master grid end.
    collar = stage_b["reference_deltas_iv"]["y_c_pow"]
    assert collar == 124
    beta = decode_entry(cap["certified_parameters"]["beta_inf"])
    assert 0 < iv_lo(beta) <= iv_hi(beta) < 0.25
    grid_end = iv.sqrt(17 * iv.mpf(2)**(160 / beta) - 1)
    query_end = iv.sqrt(17 * iv.mpf(2)**(collar / beta) - 1)
    assert grid_end.a >= (8 * query_end).b
    assert Fraction(*cap["edges_frac"][4]) <= Fraction(32, 8)


def profile_inputs(cap):
    """Exact data defining the profile ball used by the downstream calculations."""
    return {
        **{k: cap[k] for k in ("alpha", "edges_frac", "N_list", "pin_panel", "c_pin_frac",
                                "z_bar_exact", "certified_parameters")},
        "radii": {k: cap["radii_check"][k]["exact_iv"] for k in ("r_lo", "r_hi")},
    }


def verify_profile_identity(cap):
    """Compare to the archived five-panel inputs, independently of the new witness."""
    proof = json.loads((CERT_DIR / "profile_transfer_provenance.json").read_text())
    require_scope(proof)
    assert proof["base_commit"] == "3110361de9b7e80ee0e37adc12b95d58050643b9"
    assert proof["center_sha256"] == cap["source_hashes"]["a025_center_dyadics.json"]
    raw = json.dumps(profile_inputs(cap), sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(raw).hexdigest() == proof["profile_inputs_sha256"]


def main():
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    t0 = time.time()
    mp.dps = 70
    iv.dps = 60

    # 1. Part-I Pointwise alpha = 1/4 5-panel CAP
    p1 = json.loads((CERT_DIR / "a025_multipanel_cap.json").read_text())
    assert p1["verdict"] == "CERTIFIED_NK_CAP_PASS"
    seed_sha = hashlib.sha256((SCRIPTS_DIR / "step1_multipanel_newton50.json").read_bytes()).hexdigest()
    assert seed_sha == p1["source_hashes"]["step1_multipanel_newton50.json"]
    # 1b. Exact-rational (Q1)-(Q5) on the stored finite witness data, including the
    # check that the constants hard-coded in lean/HqswHalfplaneCap/A025Reduction.lean are the
    # certified rationals. (Re-checks the finite algebra only; E1-E6 are not re-derived here.)
    sys.path.insert(0, str(SCRIPTS_DIR))
    from check_q1_q4_a025 import verify_q1_q4
    q = verify_q1_q4(REPO_ROOT, verbose=False)
    assert q["verdict"] == "Q1_Q5_EXACT_RATIONAL_PASS"
    check_a025_lean_constants(p1)
    verify_profile_endpoints(p1)
    verify_profile_limits(p1)
    s1 = verify_quad_radii(
        "Part1-Pointwise",
        decode_entry(p1["bounds"]["Y"]),
        decode_entry(p1["bounds"]["Z"]),
        decode_entry(p1["bounds"]["Z2"]),
        decode_entry(p1["radii_check"]["r_lo"]),
        decode_entry(p1["radii_check"]["r_hi"]),
        infl=1.01,
    )
    print(f"[PASS] Part 1 pointwise ratios {s1[:2]}, with 1% inflation {s1[2:]}")
    print(f"[PASS] Part 1 exact-rational (Q1)-(Q5) + Lean constants, "
          f"Z0+Z1 <= {q['Z0_plus_Z1_hi']}, budget ratios <= ({q['S_r_lo']}, {q['S_r_hi']})")

    # 2. Legacy collocation arithmetic only.
    pb = json.loads((CERT_DIR / "a025_box_continuation_cert.json").read_text())
    verify_legacy_box(pb, json.loads((CERT_DIR / "skeptic_part1_box.json").read_text()))
    sb = verify_quad_radii(
        "Part1-AlphaBox",
        decode_entry(pb["bounds"]["Y"]),
        decode_entry(pb["bounds"]["Z"]),
        decode_entry(pb["bounds"]["Z2"]),
        decode_entry(pb["radii_check"]["r_lo"]),
        decode_entry(pb["radii_check"]["r_hi"]),
        infl=1.01,
    )
    print(f"[DIAGNOSTIC] Legacy alpha-box [0.24994999, 0.24995001], heuristic only: S_nom<=({sb[0]:.4f}, {sb[1]:.4f}), S_1pct<=({sb[2]:.4f}, {sb[3]:.4f})")

    # 3. Conditional finite Galerkin comparison. No continuum conclusion follows.
    finite_path = CERT_DIR / "coupled_a025_profile_stability_cert.json"
    pc = json.loads(finite_path.read_text())
    step_path = CERT_DIR / "step3_dwr_iv_cert.json"
    inputs = (CERT_DIR / "a025_multipanel_cap.json", step_path, SCRIPTS_DIR / "step1_hp_newton.json",
              SCRIPTS_DIR / "step1_multipanel_newton50.json", SCRIPTS_DIR / "certify_coupled_a025.py")
    assert pc["upstream_hashes"] == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    a025_sha = pc["upstream_hashes"]["a025_multipanel_cap.json"]
    skc = json.loads((CERT_DIR / "skeptic_verify_coupled.json").read_text())
    assert skc["certificate_sha256"] == hashlib.sha256(finite_path.read_bytes()).hexdigest()
    assert skc["verdict"] == "CONDITIONAL_FINITE_CHECK_PASS" and skc["conditional_on"] == "G"
    assert skc["unverified_transfer_inputs"] == pc["unverified_transfer_inputs"]
    assert skc["meta_ok"] is True and skc["hash_checks"] == {p.name: True for p in inputs}
    assert skc["algebraic_iv_report"]["pass"] and skc["inflation_10pct_check"]["pass"]
    a0, r0, r12 = verify_finite_comparison(pc, json.loads(step_path.read_text()))
    print(f"[CONDITIONAL PASS] Part 2 N=400 under (G) only: sym(A0)<={a0:.6f}, ||R||<={r0:.3f} / {r12:.3f}")
    verify_profile_identity(p1)
    print("[PASS] Exact profile center, layout, radii and parameter intervals match the archived inputs")

    # 4. Part-II Hybrid Continuum Morse=0 Certificate (v1.0 archived baseline)
    p2 = json.loads((CERT_DIR / "part2_continuum_morse0_cert.json").read_text())
    assert p2["verdict"] == "CERTIFIED_CONTINUUM_MORSE0_PASS"
    assert a025_sha == p2["input_hashes"]["a025_multipanel_cap.json"]
    assert seed_sha == p2["input_hashes"]["step1_multipanel_newton50.json"]
    iv.dps = 50
    sk2 = json.loads((CERT_DIR / "skeptic_part2_continuum.json").read_text())
    assert sk2["skeptic_verdict"] == "SKEPTIC_PASS_4_OF_4"
    assert sk2["hashes"]["part2_continuum_morse0_cert.json"] == hashlib.sha256(
        (CERT_DIR / "part2_continuum_morse0_cert.json").read_bytes()
    ).hexdigest()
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
        f"[DIAGNOSTIC] Part 2 archived v1.0 hybrid baseline: winding_iv=[-{w_mag:.3e}, +{w_mag:.3e}], "
        f"max_rho_Schur<={math.ceil(cs2['max_continuum_rho_schur'] * 1e4) / 1e4:.4f}"
    )

    # 5. Stage B arithmetic under the two analytic assumptions in Section 4.
    p2u = json.loads((CERT_DIR / "part2_unconditional_morse0_cert.json").read_text())
    # A stage-A certificate lists its UNCERTIFIED(v6-stage-B) inputs and is not an interval CAP (IMPL_A_R1 F2).
    # Checked first so the failure names its cause (IMPL_A_R2 R2-4).
    assert p2u.get("uncertified_stage_B") == [], "Part-II cert is stage A (uncertified inputs listed)"
    assert p2u["tier"] == "interval_cap"
    assert p2u["verdict"] == VERDICT
    require_scope(p2u)
    print("[ASSUMPTIONS] Stage B through Part III require the weighted K2 bound and reference transfer.")
    assert a025_sha == p2u["input_hashes"]["a025_multipanel_cap.json"]
    assert seed_sha == p2u["input_hashes"]["step1_multipanel_newton50.json"]
    aib_sha = hashlib.sha256((SCRIPTS_DIR / "analytic_iv_bounds.py").read_bytes()).hexdigest()
    cu_sha = hashlib.sha256((SCRIPTS_DIR / "certify_part2_unconditional_morse0.py").read_bytes()).hexdigest()
    assert aib_sha == p2u["input_hashes"]["analytic_iv_bounds.py"]
    assert cu_sha == p2u["input_hashes"]["certify_part2_unconditional_morse0.py"]
    verify_transport_domain(p1, p2u)
    p1u = p2u["piece1_outer_half_plane"]
    p2t = p2u["piece2_continuum_tail"]
    csu = p2u["contour_summary"]
    from check_part2_unconditional_morse0 import v6_stage_a_pins
    assert all(v6_stage_a_pins(p2u).values()), "incomplete whole-line or contour witnesses"
    assert p1u["R_c_star"] == 20.0
    assert 0 < Fraction(p1u["Phi_W_at_Rc_star"]) <= Fraction("0.94050")
    assert p2u["piece3_interval_quadrature"]["max_rump_eps_det"] < 1e-3
    assert p2t["all_cont_closed"] is True
    assert p2t["max_rho_schur_seg"] < .95
    assert p2t["max_tQQ_seg"] < 0.90  # d >= ||QTQ|| (DESIGN_v5 §4.5); replaces max_tpp_seg
    assert csu["max_seg_contraction"] < .65
    assert csu["max_arc_seg_contraction"] < .45
    assert require_strict_int(csu["winding_count"], "winding_count") == 0
    lo_w, hi_w = require_iv_pair(csu["winding_iv"], "winding_iv")
    assert -0.25 < lo_w <= 0 <= hi_w < 0.25
    rows = p2t["vert_segments_table"]
    assert max(r["rho_seg"] for r in rows) == p2t["max_rho_schur_seg"]
    assert max(r["d_seg"] for r in rows if r["d_seg"] is not None) == p2t["max_tQQ_seg"]
    assert max(r["seg_c"] for r in rows) == csu["max_seg_contraction"]
    assert max(r["seg_c"] for r in csu["arc_steps"]) == csu["max_arc_seg_contraction"]
    wu_iv = -(iv.mpf(csu["d_arg_vert_iv"]) + iv.mpf(csu["d_arg_arc_iv"])) / iv.pi
    assert float(wu_iv.a) > -0.25 and float(wu_iv.b) < 0.25
    cross = json.loads((CERT_DIR / "check_part2_unconditional.json").read_text())
    require_scope(cross)
    assert cross["check_verdict"] == "CHECK_PASS_6_OF_6" and cross["cert_tier_verified"] == p2u["tier"]
    assert sorted(key.split("_")[0] for key in cross["checks"]) == [f"C{i}" for i in range(1, 7)]
    assert all(check["pass"] is True for check in cross["checks"].values())
    p2u_sha = hashlib.sha256((CERT_DIR / "part2_unconditional_morse0_cert.json").read_bytes()).hexdigest()
    assert cross["hashes"]["part2_unconditional_morse0_cert.json"] == p2u_sha
    wu_mag = math.ceil(max(abs(float(wu_iv.a)), abs(float(wu_iv.b))) * 1e5) / 1e5
    print(
        f"[CONDITIONAL PASS] Part 2 Stage B fixed degree-24 deflation only, Morse=0 (tier={p2u['tier']}, polygon transfer checked): "
        f"Phi_W(R_c*)<={math.ceil(p1u['Phi_W_at_Rc_star'] * 1e4) / 1e4:.4f}, "
        f"max_rho_seg<={math.ceil(p2t['max_rho_schur_seg'] * 1e4) / 1e4:.4f}, "
        f"max_seg_c<={math.ceil(csu['max_seg_contraction'] * 1e4) / 1e4:.4f}, "
        f"winding_iv=[-{wu_mag:.3e}, +{wu_mag:.3e}]"
    )

    # The degree-24 exterior has its own Gaussian factors, independent of LR.
    import part2_stageb_resolvent
    exterior = part2_stageb_resolvent.verify()
    assert exterior["input_sha256"] == p2u_sha and exterior["gamma"] == "0.035"
    rd, wb, energy = (exterior[key] for key in ("deflated", "woodbury", "energy_tail"))
    assert rd["schur_segments"] == 285 and rd["exterior_radius"] == "19.375"
    assert Fraction(rd["half_plane_resolvent_ub"]) <= Fraction("240.26")
    assert wb["radius"] == 23 and wb["beta"] == energy["beta"] == "0.03"
    assert Fraction(wb["Yt_R_def_X_ub"]) <= Fraction("0.88587")
    assert Fraction(wb["original_resolvent_ub"]) <= 383
    assert Fraction(wb["two_sided_integral_ub"]) <= 19238
    assert energy["min_abs_t"] == 100 and Fraction(energy["two_sided_integral_ub"]) <= Fraction("9.91")
    print("[CONDITIONAL PASS] Stage B resolvent <= 240.26, original exterior |z+0.035| >= 23, "
          "two-sided energy tails <= 19238 (23) and 9.91 (100).")

    # Replay the continuous determinant comparison with archived spatial bounds.
    # certify_part2_winding.py --full regenerates those bounds as well.
    import certify_part2_winding
    winding = certify_part2_winding.verify(exterior)
    assert require_strict_int(winding["original_count"], "original_count") == 2
    assert require_strict_int(winding["quadrature_nodes"], "quadrature_nodes") == 251600
    assert len(winding["segments"]) == 17 and winding["worst_segment"] == 0
    assert Fraction(winding["max_relative_error_ub"]) <= Fraction("0.34970")
    print("[CONDITIONAL PASS] Original half-plane spectral count 2, Stage B comparison <= 0.34970 "
          "(archived spatial bounds, 17 upper intervals).")

    # Degree-24 projections and energy. The --full producer also rebuilds
    # the adjoint trials and the profile inputs to the numerical test.
    import certify_part2_energy
    stage_energy = certify_part2_energy.verify(exterior, winding)
    proj0, proj1 = stage_energy["projections"]
    band = stage_energy["energy"]
    assert Fraction(proj0["projection_ub"]) <= Fraction("23.933")
    assert Fraction(proj1["projection_ub"]) <= Fraction("17.444")
    assert band["tail_from"] == 23 and band["tail_ub"] == wb["two_sided_integral_ub"]
    assert Fraction(band["finite_ub"]) <= 53006 and Fraction(band["whole_line_ub"]) <= 72243
    assert Fraction(band["stable_finite_ub"]) <= 44810 and Fraction(band["C_P_ub"]) <= 64047
    assert Fraction(band["c_P_lb"]) >= Fraction("0.033")
    print("[CONDITIONAL PASS] Stage B P0 <= 23.933, P1 <= 17.444, finite energy <= 53006, "
          "stable whole-line <= 64047.")

    import certify_part3_stageb
    certify_part3_stageb.verify(stage_energy)
    print("[CONDITIONAL PASS] Part III degree-24 estimates rebuilt at radius 3e-29. "
          "Evolution proved analytically in Proposition 5.5.")

    # The remaining LR runs are separate historical comparisons.
    print("[HISTORICAL] Degree-20 LR and its nonlinear calculation assume (L1)-(L4).")

    # 6. Part-II/IIIa Unweighted L^2 Plancherel-Lyapunov & Rank-2 Woodbury Riesz Certificate
    p2lr = json.loads((CERT_DIR / "part2_lyapunov_riesz_cert.json").read_text())
    assert p2lr["status"] == "PART2-LYAPUNOV-RIESZ-CONDITIONAL-PASS"
    assert p2lr["tier"] == "interval_cap_with_float64_auxiliaries"
    premises = p2lr["conditional_on"]
    assert set(premises)=={"lr_deflated_count_zero","lr_low_side_inflow","lr_auxiliary_bounds","lr_profile_transfer"}
    assert all(premises.values()) and p2lr["winding_interpretation"].startswith("N_un - N_def_LR.")
    assert p2lr["upstream_part2_tier"] == p2u["tier"]
    p2lr_py_sha = hashlib.sha256((SCRIPTS_DIR / "certify_part2_lyapunov_riesz.py").read_bytes()).hexdigest()
    p2lr_sha = hashlib.sha256((CERT_DIR / "part2_lyapunov_riesz_cert.json").read_bytes()).hexdigest()
    assert p2lr["input_hashes"]["part2_unconditional_morse0_cert.json"] == p2u_sha
    assert p2lr["input_hashes"]["a025_multipanel_cap.json"] == a025_sha
    assert p2lr["input_hashes"]["step1_multipanel_newton50.json"] == seed_sha
    assert p2lr["input_hashes"]["analytic_iv_bounds.py"] == aib_sha
    assert p2lr["input_hashes"]["certify_part2_unconditional_morse0.py"] == cu_sha
    assert p2lr["input_hashes"]["certify_part2_lyapunov_riesz.py"] == p2lr_py_sha
    assert abs(float(p2lr["beta_w"]) - 1.24) < 1e-12
    assert 0.0 < float(p2lr["beta_lyap"]) < float(p2lr["gamma_sep"])
    assert p2lr["W0_bounds"]["gap0_lb"] > 0.0 and p2lr["W0_bounds"]["W0_min_lb"] > 0.35
    assert p2lr["ball_perturbation_iv"]["nonlocal_defects_included"] is False
    assert p2lr["ball_perturbation_iv"]["raw_joins_corrected"] is False
    assert p2lr["ball_perturbation_iv"]["min_V_bar_lb"] > 0.99999
    assert p2lr["piece1_ball_closure"]["Phi_W_ball_at_20"] < 1.0
    lr_piece2 = p2lr["piece2_uniform_resolvent"]
    assert lr_piece2["max_seg_contraction"] < .35
    assert lr_piece2["n_vert_nodes"] == lr_piece2["n_vert_segments"] + 1
    assert (lr_piece2["p_deg"], lr_piece2["n_panels"]) == (20, 104)
    assert "full_mesh_Q_input" in lr_piece2["QQ_candidates"]
    # Test the printed coercivity calculation even after outward rounding its inputs.
    assert Fraction(p2lr["W0_bounds"]["D2_inf_ub"]) <= Fraction("1.399111")
    assert Fraction(p2lr["K_nl_op_ub"]) <= Fraction("8.089361")
    assert p2lr["beta_lyap"] == 0.03
    assert 1 / (2 * (Fraction("1.399111") + Fraction("8.089361") + Fraction("0.03"))) >= Fraction("0.052529")
    lp_lr = lr_piece2["legendre_poincare_exact"]
    assert Fraction(lp_lr["C1"]) ** 2 >= Fraction(1, 4 * 21 * 22) == Fraction(lp_lr["C1_sq_exact"])
    assert Fraction(lp_lr["C2"]) ** 2 >= Fraction(lp_lr["C2_sq_exact"]) == Fraction(lp_lr["r_max_exact"]) / 16
    assert Fraction(lp_lr["tail_majorant_at_J_plus_1"]) <= Fraction(lp_lr["r_max_exact"])
    assert p2lr["rho_ball_max"] < 1.0
    assert p2lr["R_def_ball_ub"] > 0.0 and p2lr["C_P_ub"] > 0.0 and p2lr["K_nl_op_ub"] >= 0.0
    rc = p2lr["riesz_circles"]
    g1, g0 = rc["gamma1_circle"], rc["gamma0_circle"]
    w1_c = require_strict_int(g1["certified_winding"], "gamma1_circle.certified_winding")
    w0_c = require_strict_int(g0["certified_winding"], "gamma0_circle.certified_winding")
    w1_lo, w1_hi = require_iv_pair(g1["winding_iv"], "gamma1_circle.winding_iv")
    w0_lo, w0_hi = require_iv_pair(g0["winding_iv"], "gamma0_circle.winding_iv")
    assert w1_c == 1 and 0.5 < w1_lo <= w1_hi < 1.5
    assert w0_c == 1 and 0.5 < w0_lo <= w0_hi < 1.5
    assert p2lr["psi_sum_riesz_ub"] >= g1["psi_ub"] + g0["psi_ub"] - 1e-12
    plw = p2lr["plancherel_lyapunov_and_winding"]
    assert plw["xi_c"] == 100 and plw["R_S_winding"] == 80
    assert 0 < Fraction(plw["q_S_at_R_S"]) <= Fraction("0.34417")
    gw_c = require_strict_int(plw["global_halfplane_winding_count"], "global_halfplane_winding_count")
    gw_lo, gw_hi = require_iv_pair(plw["global_halfplane_winding_iv"], "global_halfplane_winding_iv")
    assert gw_c == w1_c + w0_c == 2
    assert 1.5 < gw_lo <= gw_hi < 2.5
    print(
        f"[CONDITIONAL PASS] Part 2/3a Lyapunov + Woodbury Riesz CAP: tier={p2lr['tier']}, "
        f"R_def<={math.ceil(p2lr['R_def_ball_ub'] * 100) / 100:.2f}, "
        f"C_P<={math.ceil(p2lr['C_P_ub'] * 100) / 100:.2f}, "
        f"psi_sum<={math.ceil(p2lr['psi_sum_riesz_ub'] * 100) / 100:.2f}, "
        f"relative wind(det S*)={plw['global_halfplane_winding_count']}"
    )

    # 7. Part-IIIb 5-Panel C^4 Ball, Nonlinear Blowup Closure & Quantitative 2D IFT
    mp.dps = 70
    iv.dps = 60
    p3 = json.loads((CERT_DIR / "part3_nonlinear_blowup_cert.json").read_text())
    assert p3["status"] == "PART3-5PANEL-NONLINEAR-BLOWUP-CONDITIONAL-PASS"
    assert p3["conditional_on"]==premises
    assert p3["tier"] == "interval_cap_with_part2_auxiliaries"
    assert p3["alpha"] == "1/4" and abs(float(p3["beta_w"]) - 1.24) < 1e-12
    assert p3["iv_dps"] == 50 and p3["zero_magic_constants"] is True
    c4_py_sha = hashlib.sha256((SCRIPTS_DIR / "part3_c4_ball_5panel_iv.py").read_bytes()).hexdigest()
    p3_py_sha = hashlib.sha256((SCRIPTS_DIR / "certify_part3_nonlinear_blowup.py").read_bytes()).hexdigest()
    assert p3["input_hashes"]["a025_multipanel_cap.json"] == a025_sha
    assert p3["input_hashes"]["step1_multipanel_newton50.json"] == seed_sha
    assert p3["input_hashes"]["part2_lyapunov_riesz_cert.json"] == p2lr_sha
    assert p3["input_hashes"]["part3_c4_ball_5panel_iv.py"] == c4_py_sha
    assert p3["input_hashes"]["certify_part3_nonlinear_blowup.py"] == p3_py_sha

    l3 = p3["level3_dissipativity"]
    ml3 = p3["modulation_and_lyapunov"]
    nl3 = p3["analytic_nonlinear_constants"]
    bs3 = p3["bootstrap_closure"]
    ift3 = p3["quantitative_2d_ift"]

    gamma_3_iv = decode_iv_tuple(l3["exact_iv"]["gamma_3_lb"])
    D3_ball_iv = decode_iv_tuple(l3["exact_iv"]["D3_ball_ub"])
    neg_D2_iv = decode_iv_tuple(l3["exact_iv"]["neg_D2_max_ub"])
    assert iv_lo(gamma_3_iv) >= l3["gamma_3_lb"] and iv_lo(gamma_3_iv) > 0.34
    assert iv_hi(gamma_3_iv + D3_ball_iv) <= 1e-40
    assert iv_hi(neg_D2_iv) <= l3["neg_D2_max_ub"]

    tct_ball = decode_entry(p1["certified_parameters"]["tilde_c_theta"])
    tcl_ball = decode_entry(p1["certified_parameters"]["tilde_c_l"])
    det_T = tct_ball - iv.mpf("0.5") * tcl_ball
    # Part I sets tct = (tcl-2)/2, so det_T = -1 exactly for the true values; test containment, not a fixed width.
    assert iv_lo(det_T) <= -1 <= iv_hi(det_T)
    n1_iv = decode_entry(ml3["norm_eta1_pp_iv"])
    n0_iv = decode_entry(ml3["norm_eta0_pp_iv"])
    rho_ball_iv = iv.mpf(p2lr["rho_ball_max"])
    m_base_iv = iv.sqrt((tct_ball / n1_iv) ** 2 + (iv.mpf("0.5") / n0_iv) ** 2 + (tcl_ball / n1_iv) ** 2 + (iv.mpf(1) / n0_iv) ** 2)
    m_norm_iv = decode_iv_tuple(ml3["exact_iv"]["M_mod_inv_norm_ub"])
    assert iv_hi(m_base_iv / (iv.mpf(1) - rho_ball_iv)) <= iv_hi(m_norm_iv) + 1e-14
    assert iv_hi(m_norm_iv) <= ml3["M_mod_inv_norm_ub"]

    K_nl_iv = iv.mpf(p2lr["K_nl_op_ub"])
    C_P_iv = iv.mpf(p2lr["C_P_ub"])
    beta_lyap_iv = iv.mpf(p2lr["beta_lyap"])
    psi_sum_iv = iv.mpf(p2lr["psi_sum_riesz_ub"])
    assert iv_hi(neg_D2_iv) <= 0.96270
    assert iv_hi(4 * psi_sum_iv) == ift3["C_J0_ub"] <= 286.089
    c_P_re = iv.mpf(1) / (iv.mpf(2) * (neg_D2_iv + K_nl_iv + beta_lyap_iv))
    c_P_iv = decode_iv_tuple(ml3["exact_iv"]["c_P_lb"])
    assert Fraction(ml3["c_P_lb"]) >= Fraction("0.055053")
    assert iv_lo(c_P_iv) <= iv_lo(c_P_re) + 1e-15 and iv_lo(c_P_iv) >= ml3["c_P_lb"] and iv_lo(c_P_iv) > 0.0

    eps_3_iv = iv.mpf(nl3["eps_3_cert_ub"])
    gamma_3_eff_re = gamma_3_iv - eps_3_iv
    assert iv_lo(gamma_3_eff_re) >= nl3["gamma_3_eff_lb"] - 1e-14 and iv_lo(gamma_3_eff_re) > 0.15
    beta_lin_iv = iv.mpf(3) / iv.mpf(4) * beta_lyap_iv
    beta_nl_iv = iv.mpf("0.5") * beta_lyap_iv
    beta_margin_iv = beta_lin_iv - beta_nl_iv
    kappa_iv = decode_iv_tuple(bs3["exact_iv"]["kappa"])
    C_32_iv = iv.mpf(nl3["C_32_lin_ub"])
    assert iv_lo(iv.mpf(2) * (gamma_3_eff_re - beta_lin_iv) - kappa_iv * (C_32_iv ** 2)) > 0.0

    S_re = iv.mpf(1) / iv.sqrt(c_P_iv) + iv.mpf(1) / iv.sqrt(kappa_iv)
    C_dM_re = iv.mpf(2) * iv.sqrt(iv.mpf(2)) * psi_sum_iv
    C_N2_iv = iv.mpf(nl3["C_N2_max_ub"])
    C_mod_re = C_dM_re * m_norm_iv * C_N2_iv
    C_R2_re = (iv.mpf(1) + psi_sum_iv) * (C_N2_iv + iv.mpf(2) * C_mod_re)
    C_N3_iv = iv.mpf(nl3["C_N3_cub_ub"])
    C_cub_re = iv.mpf(2) * C_P_iv * (iv.mpf(1) / iv.sqrt(c_P_iv)) * C_R2_re * (S_re ** 2) + iv.mpf(2) * kappa_iv * C_N3_iv * (S_re ** 3)
    delta_boot_iv = decode_iv_tuple(bs3["exact_iv"]["delta_boot"])
    margin_nl_re = iv.mpf(2) * beta_margin_iv - C_cub_re * delta_boot_iv
    mod_inv_re = m_norm_iv * C_dM_re * S_re * delta_boot_iv
    blow_int_re = C_mod_re * (S_re ** 2) * (delta_boot_iv ** 2) / (iv.mpf(2) * beta_nl_iv)
    margin_nl_cert = decode_iv_tuple(bs3["exact_iv"]["margin_nl_lb"])
    mod_inv_cert = decode_iv_tuple(bs3["exact_iv"]["mod_invert_ratio_ub"])
    blow_int_cert = decode_iv_tuple(bs3["exact_iv"]["blowup_int_ub"])
    assert iv_lo(margin_nl_re) > 0.0 and iv_lo(margin_nl_cert) >= bs3["margin_nl_lb"]
    assert abs(float(iv_lo(margin_nl_re)) - float(iv_lo(margin_nl_cert))) <= 1e-12
    assert iv_hi(mod_inv_re) < 0.5 and iv_hi(mod_inv_cert) <= bs3["mod_invert_ratio_ub"]
    assert iv_hi(mod_inv_re) <= iv_hi(mod_inv_cert) * (1.0 + 1e-13)
    assert iv_hi(blow_int_re) < 0.25 and iv_hi(blow_int_cert) <= bs3["blowup_int_ub"]
    assert iv_hi(blow_int_re) <= iv_hi(blow_int_cert) * (1.0 + 1e-13)
    n_un_3 = require_strict_int(bs3["n_unstable_modes"], "bs3.n_unstable_modes")
    n_mod_3 = require_strict_int(bs3["n_modulation_params"], "bs3.n_modulation_params")
    codim_3 = require_strict_int(bs3["codimension"], "bs3.codimension")
    assert n_un_3 == gw_c
    assert n_mod_3 == 2
    assert codim_3 == n_un_3 - n_mod_3 == 0
    assert bs3["finite_time_blowup_certified"] is True

    bw_iv = iv.mpf(31) / iv.mpf(25)
    r_a_iv = decode_iv_tuple(ift3["exact_iv"]["r_a"])
    d_init_iv = decode_iv_tuple(ift3["exact_iv"]["delta_init_H4"])
    h4w = ml3["H4_weighted_norms"]
    h4_sum = (
        iv.mpf(h4w["n_th2_w2_ub"]) + iv.mpf(h4w["n_xth1_pp_w2_ub"])
        + iv.mpf(h4w["n_th3_w3_ub"]) + iv.mpf(h4w["n_xth1_ppp_w3_ub"]) + iv.mpf(1)
    )
    C_J0_re = iv.mpf(4) * psi_sum_iv
    L_IFT_re = iv.mpf(8) * psi_sum_iv * (h4_sum + iv.mpf(h4w["n_th4_w4_ub"]))
    C_shift_re = iv.mpf(4) * h4_sum
    assert iv_hi(iv.exp((bw_iv + iv.mpf("4.5")) * iv.sqrt(iv.mpf(2)) * r_a_iv)) < 1.01
    self_map_ratio_re = m_norm_iv * (psi_sum_iv * d_init_iv + C_J0_re * d_init_iv * r_a_iv + iv.mpf("0.5") * L_IFT_re * (r_a_iv ** 2)) / r_a_iv
    contr_re = m_norm_iv * (C_J0_re * d_init_iv + L_IFT_re * r_a_iv)
    init_e_ratio_re = iv.sqrt(C_P_iv + kappa_iv) * (iv.mpf(2) * d_init_iv + C_shift_re * r_a_iv) / delta_boot_iv
    self_map_cert = decode_iv_tuple(ift3["exact_iv"]["ift_self_map_ratio_ub"])
    contr_cert = decode_iv_tuple(ift3["exact_iv"]["ift_contraction_ub"])
    init_e_cert = decode_iv_tuple(ift3["exact_iv"]["init_energy_sqrt_over_delta_boot_ub"])
    assert iv_hi(self_map_ratio_re) < 1.0 and iv_hi(self_map_cert) <= ift3["ift_self_map_ratio_ub"]
    assert iv_hi(self_map_ratio_re) <= iv_hi(self_map_cert) * (1.0 + 1e-13)
    assert iv_hi(contr_re) < 0.5 and iv_hi(contr_cert) <= ift3["ift_contraction_ub"]
    assert iv_hi(contr_re) <= iv_hi(contr_cert) * (1.0 + 1e-13)
    assert iv_hi(init_e_ratio_re) < 1.0 and iv_hi(init_e_cert) <= ift3["init_energy_sqrt_over_delta_boot_ub"]
    assert iv_hi(init_e_ratio_re) <= iv_hi(init_e_cert) * (1.0 + 1e-12)
    assert iv_hi(iv.mpf(5) * d_init_iv) <= 1.0
    print(
        f"[CONDITIONAL PASS] Part 3b Nonlinear Blowup & 2D IFT: tier={p3['tier']}, "
        f"gamma_3>={math.floor(l3['gamma_3_lb'] * 1e6) / 1e6:.6f}, "
        f"delta_boot={bs3['delta_boot']:.3e}, codim={bs3['codimension']}"
    )

    # 8. Part-IIIb Cross-Check Report Consistency
    sk3 = json.loads((CERT_DIR / "skeptic_part3_nonlinear_blowup.json").read_text())
    assert sk3["conditional_on"]==premises
    assert sk3["verdict"] == "SKEPTIC_PART3_NONLINEAR_BLOWUP_CONDITIONAL_PASS"
    assert sk3["input_hashes_verified"] == p3["input_hashes"]
    sk3_rv = sk3["reverified_inequalities"]
    assert sk3_rv["zero_magic_constants"] is True
    assert require_strict_int(sk3_rv["n_unstable_modes"], "sk3.n_unstable_modes") == n_un_3
    assert require_strict_int(sk3_rv["n_modulation_params"], "sk3.n_modulation_params") == n_mod_3
    assert require_strict_int(sk3_rv["codimension"], "sk3.codimension") == codim_3 == 0
    print("[CONDITIONAL PASS] Part 3b Cross-Check Report: SKEPTIC_PART3_NONLINEAR_BLOWUP_CONDITIONAL_PASS")

    # 9. Verify release SHA-256 manifest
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

    print(f"\nALL_ARITHMETIC_CHECKS_PASSED_WITH_STATED_ASSUMPTIONS ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
