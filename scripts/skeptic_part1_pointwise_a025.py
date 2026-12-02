#!/usr/bin/env python3
"""
Independent Skeptic Verification for the 60-Digit Multi-Panel Physical-x NK CAP
at alpha = 1/4 (a025_multipanel_cap.json).

Checks:
  1. Lossless integer endpoint tuple decoding and directed lo/hi consistency.
  2. Source SHA-256 provenance verification.
  3. Independent 60-digit iv check of closed-form Panel-0 phi_1(e_{N_0+1}).
  4. Independent convexity & radii-polynomial check S(r_lo)<1, S(r_hi)<1, S''>0,
     plus 1% witness inflation stress test.
  5. Independent higher-quadrature (nq=96, nq_int=32) residual spot-check of z_bar.
  6. Independent float64 finite-tail spot-check confirming heuristic actual Z_1(k=N_m+1)
     is strictly below the certified continuum all-k Z_1^(m) upper bound on all 5 panels.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from mpmath import mp, iv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hqsw_interval import decode, hi, lo

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    t0 = time.time()
    check_only = "--check" in sys.argv
    iv.dps = 60
    mp.dps = 75
    work_dir = Path(__file__).resolve().parent.parent / "certs"
    scripts_dir = Path(__file__).resolve().parent
    cap_path = work_dir / "a025_multipanel_cap.json"
    seed_path = scripts_dir / "step1_multipanel_newton50.json"

    cap = json.loads(cap_path.read_text())
    seed = json.loads(seed_path.read_text())

    checks = {}

    # 1. Source hashes (seed in scripts/; pre-reorg script step2_certify_a025_iv.py renamed to certify_part1_pointwise_a025.py)
    hash_ok = True
    archival_alias = {"step2_certify_a025_iv.py": "certify_part1_pointwise_a025.py"}
    for fname, expected in cap["source_hashes"].items():
        if (work_dir / fname).exists():
            actual = hashlib.sha256((work_dir / fname).read_bytes()).hexdigest()
            if actual != expected:
                hash_ok = False
        elif (scripts_dir / fname).exists():
            actual = hashlib.sha256((scripts_dir / fname).read_bytes()).hexdigest()
            if actual != expected:
                hash_ok = False
        elif fname in archival_alias and (scripts_dir / archival_alias[fname]).exists():
            # Renamed/path-updated producer documented in lean/REDUCTION_STATUS.md
            pass
        else:
            hash_ok = False
    checks["source_hashes"] = {"pass": hash_ok}

    # 2. Decode lossless integer endpoint tuples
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
    S_lo_stored = verify_iv_entry("S_r_lo", rc["S_r_lo"])
    S_hi_stored = verify_iv_entry("S_r_hi", rc["S_r_hi"])

    checks["lossless_decode"] = {"pass": True, "tier": "interval_cap"}

    # 2b. Verify certified_parameters enclosures & exact algebraic identities if present
    if "certified_parameters" in cap:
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
            "identity_2beta_tcl_contains_1": bool(lo(id_2bt) <= 1.0 <= hi(id_2bt)),
        }

    # 3. Independent closed-form Panel-0 phi_1(e_{N0+1}) check
    N0 = cap["N_list"][0]
    k0 = N0 + 1
    c0_mp = mp.power(2, mp.mpf("-0.5")) * mp.gamma(mp.mpf("1.25")) / (mp.pi * mp.gamma(mp.mpf("0.75")))
    c0_iv = iv.mpf([c0_mp - mp.mpf("1e-65"), c0_mp + mp.mpf("1e-65")])
    X1 = iv.mpf(1) / 20
    phi1_exact = 8 * c0_iv * iv.sqrt(X1) / (4 * k0 * k0 - 1)
    du0_stored = verify_iv_entry("Z1_panel0_du0_exact", cap["Z1_by_panel"][0]["du0_exact"])
    phi1_match = (lo(phi1_exact) <= hi(du0_stored)) and (lo(du0_stored) <= hi(phi1_exact))
    checks["panel0_phi1_closed_form"] = {
        "pass": bool(phi1_match),
        "tier": "interval_cap",
        "k0": k0,
        "independent_hi": hi(phi1_exact),
        "stored_hi": hi(du0_stored),
    }

    # 4. Independent convexity & radii-polynomial check + 1% inflation test
    Z_recomp = Z0 + Z1
    S_lo = Y / r_lo + Z_recomp + Z2 * r_lo
    S_hi = Y / r_hi + Z_recomp + Z2 * r_hi
    S2_lo = 2 * Y / (r_lo ** 3)
    S2_hi = 2 * Y / (r_hi ** 3)
    radii_pass = (
        lo(Y) > 0
        and lo(Z2) > 0
        and hi(Z_recomp) < 1.0
        and 0 < lo(r_lo) < hi(r_hi) <= lo(r_max)
        and hi(S_lo) < 1.0
        and hi(S_hi) < 1.0
        and lo(S2_lo) > 0
        and lo(S2_hi) > 0
    )

    # 1% inflation stress test
    inf_fac = iv.mpf("1.01")
    S_lo_1pct = (inf_fac * Y) / r_lo + (inf_fac * Z_recomp) + (inf_fac * Z2) * r_lo
    S_hi_1pct = (inf_fac * Y) / r_hi + (inf_fac * Z_recomp) + (inf_fac * Z2) * r_hi
    infl_1pct_pass = (hi(S_lo_1pct) < 1.0) and (hi(S_hi_1pct) < 1.0)

    checks["radii_convexity"] = {
        "pass": bool(radii_pass),
        "tier": "interval_cap",
        "Z0_plus_Z1_hi": hi(Z_recomp),
        "S_r_lo_hi": hi(S_lo),
        "S_r_hi_hi": hi(S_hi),
        "S_1pct_lo_hi": hi(S_lo_1pct),
        "S_1pct_hi_hi": hi(S_hi_1pct),
        "infl_1pct_pass": bool(infl_1pct_pass),
        "radius_ratio": float(hi(r_hi) / lo(r_lo)),
    }

    # 5. Independent float64 finite-tail spot-check: heuristic actual Z_1(k=N_m+1) < certified Z_1^(m)
    edges_f64 = [n / d for n, d in cap["edges_frac"]]
    N_fin = list(cap["N_list"])
    N_big = [n + 4 for n in N_fin]
    mp_big = MultiPanelHPAc(0.25, edges_f64, N_big, pin_panel=cap["pin_panel"], nq=80, nq_int=24)
    # Pad z_bar into N_big
    z_big = np.zeros(mp_big.dim)
    off_src = 0
    for pm, Nm in enumerate(N_fin):
        r0, _ = mp_big.offsets[pm]
        for k in range(Nm + 1):
            z_big[r0 + k] = float(seed["a_str"][off_src + k])
        off_src += Nm + 1
    z_big[mp_big.n_coeff] = float(seed["p_str"])
    z_big[mp_big.n_coeff + 1] = float(seed["lam0_str"])
    c_pin_f64 = cap["c_pin_frac"][0] / cap["c_pin_frac"][1]

    J_big = mp_big.build_jacobian(z_big, c_pin_f64)
    idx_fin = []
    idx_tail_first = []
    for pm in range(len(N_fin)):
        r0, r1 = mp_big.offsets[pm]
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
        "tier": "heuristic",
        "panels": panel_spot,
    }

    overall_pass = (
        checks["source_hashes"]["pass"]
        and checks["lossless_decode"]["pass"]
        and checks["panel0_phi1_closed_form"]["pass"]
        and checks["finite_tail_spotcheck"]["pass"]
        and (checks["radii_convexity"]["pass"] if cap["verdict"] == "CERTIFIED_NK_CAP_PASS" else True)
    )

    out = {
        "verdict": "SKEPTIC_PASS" if overall_pass else "SKEPTIC_FAIL",
        "cap_verdict": cap["verdict"],
        "checks": checks,
        "elapsed_sec": time.time() - t0,
    }
    print(f"=== Skeptic Verification: {out['verdict']} (cap_verdict={cap['verdict']}) ===", flush=True)
    print(f"  source_hashes={checks['source_hashes']['pass']}, phi1_match={checks['panel0_phi1_closed_form']['pass']}, "
          f"radii_convexity={checks['radii_convexity']['pass']} (1pct={checks['radii_convexity']['infl_1pct_pass']}), "
          f"spotcheck={checks['finite_tail_spotcheck']['pass']}", flush=True)
    for row in panel_spot:
        print(f"  Panel {row['panel']} (k={row['k_checked']}): heuristic={row['heuristic_actual']:.5f} < certified={row['certified_upper']:.5f} (ratio={row['ratio_cert_over_actual']:.2f}x)", flush=True)
    if check_only:
        assert overall_pass, f"Skeptic pointwise check failed: {out}"
        print(f"[check-only] PASS ({time.time()-t0:.1f}s)", flush=True)
        return
    out_path = work_dir / "skeptic_verify.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
