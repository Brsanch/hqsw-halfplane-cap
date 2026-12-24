#!/usr/bin/env python3
"""
Independent Skeptic Verification for the 60-Digit Multi-Panel Physical-x NK CAP
at alpha = 1/4 (certs/a025_multipanel_cap.json & certs/a025_part1_finite_data.json.gz).

Checks:
  1. Lossless integer endpoint tuple decoding and directed lo/hi consistency.
  2. Source SHA-256 provenance verification across scripts/ and certs/.
  3. Exact standard-library Fractions verification of finite inequalities (Q1)-(Q5)
     on the full 231 x 231 witness data via check_q1_q4_a025.verify_q1_q4.
  4. Certified physical parameter enclosures and exact algebraic self-similar identities.
  5. Padded numerical Gamma spot check of Panel-0 phi_1(e_{N_0+1}).
  6. Independent convexity & radii-polynomial check S(r_lo)<1, S(r_hi)<1, S''>0,
     plus 1% witness inflation stress test.
  7. Independent higher-quadrature (nq=128, nq_int=64) residual spot-check of z_bar_exact.
  8. Independent float64 finite-tail spot-check confirming heuristic actual Z_1(k=N_m+1)
     is strictly below the certified continuum all-k Z_1^(m) upper bound on all 5 panels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CERT_DIR = REPO_ROOT / "certs"
sys.path.insert(0, str(SCRIPTS_DIR))

from check_q1_q4_a025 import dyadic_to_fraction, verify_q1_q4
from hqsw_interval import decode, hi, lo
from multipanel_hp_ac import MultiPanelHPAc


def verify_iv_entry(name: str, entry: dict) -> iv.mpf:
    x = decode(entry["exact_iv"])
    x_lo = lo(x)
    x_hi = hi(x)
    if not (x_lo <= x_hi):
        raise AssertionError(f"{name}: invalid interval lo={x_lo} > hi={x_hi}")
    if entry["lo"] > x_lo or entry["hi"] < x_hi:
        raise AssertionError(f"{name}: stored directed float summary fails to enclose decoded interval")
    return x


def main():
    parser = argparse.ArgumentParser(description="Independent Part-I alpha=1/4 CAP skeptic")
    parser.add_argument("--write-json", type=str, default="", help="Optional path to write JSON report")
    parser.add_argument("--check", action="store_true",
                        help="Verify only (the default: no file is written unless --write-json is given); exit 1 on failure")
    args = parser.parse_args()

    t0 = time.time()
    iv.dps = 60
    mp.dps = 75

    cap_path = CERT_DIR / "a025_multipanel_cap.json"
    cap = json.loads(cap_path.read_text(encoding="utf-8"))
    checks = {}

    # 1. Source SHA-256 provenance across scripts/ and certs/
    hash_ok = True
    for fname, expected in cap["source_hashes"].items():
        cand = (SCRIPTS_DIR / fname) if (SCRIPTS_DIR / fname).exists() else (CERT_DIR / fname)
        if not cand.exists():
            hash_ok = False
            break
        actual = hashlib.sha256(cand.read_bytes()).hexdigest()
        if actual != expected:
            hash_ok = False
    checks["source_hashes"] = {"pass": hash_ok}

    # 2. Exact rational (Q1)-(Q5) verification on stored 231 x 231 finite witness data
    q_summary = verify_q1_q4(REPO_ROOT, verbose=True)
    checks["exact_q1_q5"] = {"pass": q_summary["verdict"] == "Q1_Q5_EXACT_RATIONAL_PASS", "summary": q_summary}

    # 3. Decode lossless integer endpoint tuples
    b = cap["bounds"]
    Y = verify_iv_entry("Y", b["Y"])
    Y_fin = verify_iv_entry("Y_fin", b["Y_fin"])
    Y_tail = verify_iv_entry("Y_tail", b["Y_tail"])
    Z0 = verify_iv_entry("Z0", b["Z0"])
    Z1 = verify_iv_entry("Z1", b["Z1"])
    Z = verify_iv_entry("Z", b["Z"])
    Z2 = verify_iv_entry("Z2", b["Z2"])

    rc = cap["radii_check"]
    r_max = verify_iv_entry("r_max", rc["r_max"])
    r_lo = verify_iv_entry("r_lo", rc["r_lo"])
    r_hi = verify_iv_entry("r_hi", rc["r_hi"])
    _ = verify_iv_entry("S_r_lo", rc["S_r_lo"])
    _ = verify_iv_entry("S_r_hi", rc["S_r_hi"])
    checks["lossless_decode"] = {"pass": True, "tier": "interval_cap"}

    # 4. Certified physical parameters & algebraic identities
    cp = cap["certified_parameters"]
    p_c = verify_iv_entry("p_cert", cp["p"])
    b_c = verify_iv_entry("beta_inf_cert", cp["beta_inf"])
    tcl_c = verify_iv_entry("tilde_c_l_cert", cp["tilde_c_l"])
    tct_c = verify_iv_entry("tilde_c_theta_cert", cp["tilde_c_theta"])
    lam_c = verify_iv_entry("lam0_cert", cp["lam0"])
    id_2bt = 2 * b_c * tcl_c
    id_ok = (lo(id_2bt) <= 1.0 <= hi(id_2bt)) and (lo(2 * tct_c + 2 - tcl_c) <= 0.0 <= hi(2 * tct_c + 2 - tcl_c))
    checks["certified_parameters"] = {
        "pass": bool(id_ok),
        "tier": "interval_cap",
        "p_lo": lo(p_c), "p_hi": hi(p_c),
        "beta_inf_lo": lo(b_c), "beta_inf_hi": hi(b_c),
        "tilde_c_l_lo": lo(tcl_c), "tilde_c_l_hi": hi(tcl_c),
        "tilde_c_theta_lo": lo(tct_c), "tilde_c_theta_hi": hi(tct_c),
        "lam0_lo": lo(lam_c), "lam0_hi": hi(lam_c),
    }

    # 5. Numerical overlap only. The padding around mp.gamma has no error proof.
    # The certified normalization uses the interval AGM in the pointwise producer.
    N0 = cap["N_list"][0]
    k0 = N0 + 1
    c0_mp = mp.power(2, mp.mpf("-0.5")) * mp.gamma(mp.mpf("1.25")) / (mp.pi * mp.gamma(mp.mpf("0.75")))
    c0_iv = iv.mpf([c0_mp - mp.mpf("1e-65"), c0_mp + mp.mpf("1e-65")])
    X1 = iv.mpf(1) / 20
    phi1_estimate = 8 * c0_iv * iv.sqrt(X1) / (4 * k0 * k0 - 1)
    du0_stored = verify_iv_entry("Z1_panel0_du0_exact", cap["Z1_by_panel"][0]["du0_exact"])
    phi1_match = (lo(phi1_estimate) <= hi(du0_stored)) and (lo(du0_stored) <= hi(phi1_estimate))
    checks["panel0_phi1_closed_form"] = {
        "pass": bool(phi1_match),
        "tier": "diagnostic",
        "method": "padded mp.gamma, binary64 overlap",
        "k0": k0,
        "independent_hi": hi(phi1_estimate),
        "stored_hi": hi(du0_stored),
    }

    # 6. Independent convexity & radii-polynomial check + 1% inflation stress test
    Z_recomp = Z0 + Z1
    S_lo = Y / r_lo + Z_recomp + Z2 * r_lo
    S_hi = Y / r_hi + Z_recomp + Z2 * r_hi
    S2_lo = 2 * Y / (r_lo ** 3)
    S2_hi = 2 * Y / (r_hi ** 3)
    inf_fac = iv.mpf("1.01")
    S_lo_1pct = (inf_fac * Y) / r_lo + (inf_fac * Z_recomp) + (inf_fac * Z2) * r_lo
    S_hi_1pct = (inf_fac * Y) / r_hi + (inf_fac * Z_recomp) + (inf_fac * Z2) * r_hi
    infl_1pct_pass = (hi(S_lo_1pct) < 1.0) and (hi(S_hi_1pct) < 1.0)
    radii_pass = (
        lo(Y) > 0
        and lo(Z2) > 0
        and hi(Y_fin + Y_tail) <= hi(Y) * (1.0 + 1e-15)
        and hi(Z_recomp) < 1.0
        and 0 < lo(r_lo) < hi(r_hi) <= lo(r_max)
        and hi(S_lo) < 1.0
        and hi(S_hi) < 1.0
        and lo(S2_lo) > 0
        and lo(S2_hi) > 0
        and infl_1pct_pass
    )
    checks["radii_convexity"] = {
        "pass": bool(radii_pass),
        "tier": "interval_cap",
        "Z0_plus_Z1_hi": hi(Z_recomp),
        "S_r_lo_hi": hi(S_lo),
        "S_r_hi_hi": hi(S_hi),
        "S_1pct_lo_hi": hi(S_lo_1pct),
        "S_1pct_hi_hi": hi(S_hi_1pct),
        "infl_1pct_pass": bool(infl_1pct_pass),
        "radius_ratio": hi(r_hi / r_lo),
    }

    # 7. Independent higher-quadrature (nq=128, nq_int=64) residual spot-check at z_bar_exact
    edges_f64 = [n / d for n, d in cap["edges_frac"]]
    N_fin = list(cap["N_list"])
    c_pin_f64 = cap["c_pin_frac"][0] / cap["c_pin_frac"][1]
    z_bar_f64 = np.array([float(dyadic_to_fraction(t)) for t in cap["z_bar_exact"]], dtype=np.float64)
    mp_hi = MultiPanelHPAc(0.25, edges_f64, N_fin, pin_panel=cap["pin_panel"], nq=128, nq_int=64)
    res_hi_l1 = float(np.sum(np.abs(mp_hi.eval_F(z_bar_f64, c_pin_f64))))
    res_spot_ok = math.isfinite(res_hi_l1) and res_hi_l1 < 5e-9
    checks["higher_quad_residual_spotcheck"] = {
        "pass": bool(res_spot_ok),
        "tier": "spotcheck",
        "f64_residual_l1_nq128": res_hi_l1,
    }

    # 8. Independent float64 finite-tail spot-check: heuristic actual Z_1(k=N_m+1) < certified Z_1^(m)
    N_big = [n + 4 for n in N_fin]
    mp_big = MultiPanelHPAc(0.25, edges_f64, N_big, pin_panel=cap["pin_panel"], nq=80, nq_int=24)
    z_big = np.zeros(mp_big.dim)
    off_src = 0
    for pm, Nm in enumerate(N_fin):
        r0, _ = mp_big.offsets[pm]
        for k in range(Nm + 1):
            z_big[r0 + k] = z_bar_f64[off_src + k]
        off_src += Nm + 1
    z_big[mp_big.n_coeff] = z_bar_f64[off_src]
    z_big[mp_big.n_coeff + 1] = z_bar_f64[off_src + 1]

    J_big = mp_big.build_jacobian(z_big, c_pin_f64)
    idx_fin = []
    idx_tail_first = []
    for pm in range(len(N_fin)):
        r0, _ = mp_big.offsets[pm]
        idx_fin.extend(range(r0, r0 + N_fin[pm] + 1))
        idx_tail_first.append(r0 + N_fin[pm] + 1)
    idx_fin.extend([mp_big.n_coeff, mp_big.n_coeff + 1])

    J_ff = J_big[np.ix_(idx_fin, idx_fin)]
    A_ff = np.linalg.inv(J_ff)
    A_big = np.eye(mp_big.dim)
    A_big[np.ix_(idx_fin, idx_fin)] = A_ff
    Def = np.eye(mp_big.dim) - A_big @ J_big

    panel_spot = []
    spot_all_ok = True
    for pm in range(len(N_fin)):
        heur_val = float(np.sum(np.abs(Def[:, idx_tail_first[pm]])))
        cert_val = hi(verify_iv_entry(f"Z1_panel_{pm}", cap["Z1_by_panel"][pm]["total"]))
        ok = heur_val < cert_val
        if not ok:
            spot_all_ok = False
        panel_spot.append({
            "panel": pm,
            "k_checked": N_fin[pm] + 1,
            "heuristic_actual": heur_val,
            "certified_upper": cert_val,
            "ratio_cert_over_actual": cert_val / heur_val if heur_val > 0 else None,
            "pass": bool(ok),
        })
    checks["finite_tail_spotcheck"] = {
        "pass": bool(spot_all_ok),
        "tier": "spotcheck",
        "panels": panel_spot,
    }

    overall_pass = all(c["pass"] for c in checks.values()) and (cap["verdict"] == "CERTIFIED_NK_CAP_PASS")
    out = {
        "verdict": "SKEPTIC_PASS" if overall_pass else "SKEPTIC_FAIL",
        "cap_verdict": cap["verdict"],
        "checks": checks,
        "elapsed_sec": time.time() - t0,
    }
    if args.write_json:
        Path(args.write_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"=== Skeptic Verification: {out['verdict']} (cap_verdict={cap['verdict']}) ===", flush=True)
    print(
        f"  source_hashes={checks['source_hashes']['pass']}, exact_q1_q5={checks['exact_q1_q5']['pass']}, "
        f"params={checks['certified_parameters']['pass']}, phi1_match={checks['panel0_phi1_closed_form']['pass']}, "
        f"radii_convexity={checks['radii_convexity']['pass']} (1pct={checks['radii_convexity']['infl_1pct_pass']}), "
        f"res_spot={checks['higher_quad_residual_spotcheck']['pass']} ({res_hi_l1:.2e}), "
        f"tail_spot={checks['finite_tail_spotcheck']['pass']}",
        flush=True,
    )
    for row in panel_spot:
        print(
            f"  Panel {row['panel']} (k={row['k_checked']}): heuristic={row['heuristic_actual']:.5f} "
            f"< certified={row['certified_upper']:.5f} (ratio={row['ratio_cert_over_actual']:.2f}x)",
            flush=True,
        )
    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
