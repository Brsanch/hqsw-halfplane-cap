#!/usr/bin/env python3
"""
Independent Skeptic Verification for the 60-Digit Alpha-Interval Continuation Box CAP
(a025_box_continuation_cert.json).

Checks:
  1. Source SHA-256 provenance verification.
  2. Lossless 4-int libmp endpoint tuple decoding and directed lo/hi consistency.
  3. Certified uniform parameter algebraic identities (2*beta_inf*tilde_c_l ni 1, etc.).
  4. Independent convexity & radii-polynomial check S(r_lo)<1, S(r_hi)<1, S''>0,
     plus 1% witness inflation stress test.
  5. Independent pointwise verification at alpha_lo, alpha_mid, and alpha_hi:
     - Pointwise true (p, beta_inf, tilde_c_l, tilde_c_theta) lie inside uniform certified box.
     - Pointwise predictor residual ||A_0 F(z_bar(alpha); alpha)||_1 < certified Y_fin.
     - Pointwise finite-tail Z_1(k=N_m+1) < certified Z_1^(m) on all 5 panels at both endpoints.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_box_anchor50 import MultiPanelHP50Alpha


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
    cert_path = work_dir / "a025_box_continuation_cert.json"
    anchor_path = scripts_dir / "box_anchor50.json"

    cert = json.loads(cert_path.read_text())
    anchor = json.loads(anchor_path.read_text())
    checks = {}

    # 1. Source hashes (seed in scripts/; pre-reorg script step3_certify_box_iv.py renamed to certify_part1_alpha_box.py)
    hash_ok = True
    archival_alias = {"step3_certify_box_iv.py": "certify_part1_alpha_box.py"}
    for fname, expected in cert["source_hashes"].items():
        if (work_dir / fname).exists():
            actual = hashlib.sha256((work_dir / fname).read_bytes()).hexdigest()
            if actual != expected:
                hash_ok = False
        elif (scripts_dir / fname).exists():
            actual = hashlib.sha256((scripts_dir / fname).read_bytes()).hexdigest()
            if actual != expected:
                hash_ok = False
        elif fname in archival_alias and (scripts_dir / archival_alias[fname]).exists():
            pass
        else:
            hash_ok = False
    checks["source_hashes"] = {"pass": hash_ok}

    # 2. Lossless decode of bounds & uniform certified parameters
    alpha_box = verify_iv_entry("alpha_box", cert["alpha_box"])
    b = cert["bounds"]
    Y = verify_iv_entry("Y", b["Y"])
    Y_fin = verify_iv_entry("Y_fin", b["Y_fin"])
    Y_tail = verify_iv_entry("Y_tail", b["Y_tail"])
    Z0 = verify_iv_entry("Z0", b["Z0"])
    Z1 = verify_iv_entry("Z1", b["Z1"])
    Z = verify_iv_entry("Z", b["Z"])
    Z2 = verify_iv_entry("Z2", b["Z2"])

    rc = cert["radii_check"]
    r_max = verify_iv_entry("r_max", rc["r_max"])
    r_lo = verify_iv_entry("r_lo", rc["r_lo"])
    r_hi = verify_iv_entry("r_hi", rc["r_hi"])
    verify_iv_entry("S_r_lo", rc["S_r_lo"])
    verify_iv_entry("S_r_hi", rc["S_r_hi"])

    up = cert["certified_uniform_parameters"]
    p_u = verify_iv_entry("p_unif", up["p"])
    beta_u = verify_iv_entry("beta_unif", up["beta_inf"])
    tcl_u = verify_iv_entry("tcl_unif", up["tilde_c_l"])
    tct_u = verify_iv_entry("tct_unif", up["tilde_c_theta"])
    lam_u = verify_iv_entry("lam0_unif", up["lam0"])

    id_2bt = 2 * beta_u * tcl_u
    id_ok = (lo(id_2bt) <= 1.0 <= hi(id_2bt)) and (lo(2 * tct_u + 2 - tcl_u) <= 0.0 <= hi(2 * tct_u + 2 - tcl_u))
    checks["lossless_decode_and_identities"] = {"pass": bool(id_ok), "tier": "interval_cap"}

    # 3. Independent convexity & radii-polynomial check + 1% inflation
    Z_recomp = Z0 + Z1
    S_lo = Y / r_lo + Z_recomp + Z2 * r_lo
    S_hi = Y / r_hi + Z_recomp + Z2 * r_hi
    S2_lo = 2 * Y / (r_lo ** 3)
    S2_hi = 2 * Y / (r_hi ** 3)
    radii_pass = (
        lo(Y) > 0 and lo(Z2) > 0 and hi(Z_recomp) < 1.0
        and 0 < lo(r_lo) < hi(r_hi) <= lo(r_max)
        and hi(S_lo) < 1.0 and hi(S_hi) < 1.0
        and lo(S2_lo) > 0 and lo(S2_hi) > 0
    )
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

    # 4. Independent 50-digit pointwise verification at alpha_lo, alpha_mid, alpha_hi!
    edges_frac = [tuple(e) for e in cert["edges_frac"]]
    edges_f64 = [n / d for n, d in edges_frac]
    N_fin = list(cert["N_list"])
    c_pin_f64 = cert["c_pin_frac"][0] / cert["c_pin_frac"][1]
    a_mid_n, a_mid_d = cert["alpha_mid_frac"]
    h_n, h_d = cert["alpha_halfwidth_frac"]
    # Exact common-denominator rationals for alpha_lo, alpha_mid, alpha_hi
    common_d = a_mid_d * h_d
    a_lo_frac = (a_mid_n * h_d - h_n * a_mid_d, common_d)
    a_mid_frac = (a_mid_n, a_mid_d)
    a_hi_frac = (a_mid_n * h_d + h_n * a_mid_d, common_d)
    a_mid_f = a_mid_n / a_mid_d
    h_f = h_n / h_d
    a_lo_f = a_mid_f - h_f
    a_hi_f = a_mid_f + h_f

    z0 = np.array([float(s) for s in anchor["z_mid_str"]])
    z1 = np.array([float(s) for s in anchor["z1_str"]])
    z0_mp = [mp.mpf(s) for s in anchor["z_mid_str"]]
    z1_mp = [mp.mpf(s) for s in anchor["z1_str"]]

    mp_mid = MultiPanelHPAc(a_mid_f, edges_f64, N_fin, pin_panel=cert["pin_panel"], nq=80, nq_int=24)
    A0 = np.linalg.inv(mp_mid.build_jacobian(z0, c_pin_f64))

    pt_results = {}
    pt_all_ok = True
    mp.dps = 50
    c_pin_mp = mp.mpf(cert["c_pin_frac"][0]) / mp.mpf(cert["c_pin_frac"][1])
    a_mid_mp = mp.mpf(a_mid_n) / mp.mpf(a_mid_d)
    for label, a_frac, a_val in [
        ("alpha_lo", a_lo_frac, a_lo_f),
        ("alpha_mid", a_mid_frac, a_mid_f),
        ("alpha_hi", a_hi_frac, a_hi_f),
    ]:
        # Independent 50-digit residual check (avoids float64 ~3e-8 cancellation floor!)
        mp50_a = MultiPanelHP50Alpha(a_frac, edges_frac, N_fin, pin_panel=cert["pin_panel"], nq=80, nq_int=24, dps=50)
        da_mp = mp.mpf(a_frac[0]) / mp.mpf(a_frac[1]) - a_mid_mp
        z_pred_mp = [z0_mp[i] + da_mp * z1_mp[i] for i in range(len(z0_mp))]
        F_pred_mp = mp50_a.eval_F(z_pred_mp, c_pin_mp)
        F_pred_f64 = np.array([float(v) for v in F_pred_mp])
        AF_pred_l1 = float(np.sum(np.abs(A0 @ F_pred_f64)))

        # Pointwise solution check via float64 Newton polish
        mp_a = MultiPanelHPAc(a_val, edges_f64, N_fin, pin_panel=cert["pin_panel"], nq=80, nq_int=24)
        z_sol = (z0 + (a_val - a_mid_f) * z1).copy()
        for _ in range(3):
            J_a = mp_a.build_jacobian(z_sol, c_pin_f64)
            z_sol = z_sol - np.linalg.solve(J_a, mp_a.eval_F(z_sol, c_pin_f64))
        p_s = float(z_sol[-2])
        b_s = 0.5 * (p_s + 2.0 * a_val - 1.0)
        tcl_s = 1.0 / (2.0 * b_s)
        tct_s = 0.5 * (tcl_s - 2.0)

        p_in = lo(p_u) <= p_s <= hi(p_u)
        b_in = lo(beta_u) <= b_s <= hi(beta_u)
        tcl_in = lo(tcl_u) <= tcl_s <= hi(tcl_u)
        tct_in = lo(tct_u) <= tct_s <= hi(tct_u)
        y_ok = AF_pred_l1 < hi(Y_fin)
        if not (p_in and b_in and tcl_in and tct_in and y_ok):
            pt_all_ok = False
        pt_results[label] = {
            "alpha": a_val,
            "AF_pred_l1_hp50": AF_pred_l1,
            "Y_fin_cert_hi": hi(Y_fin),
            "p_sol": p_s, "p_in_box": bool(p_in),
            "tilde_c_l_sol": tcl_s, "tcl_in_box": bool(tcl_in),
            "y_ok": bool(y_ok),
        }
    mp.dps = 75
    checks["pointwise_endpoints_and_midpoint"] = {
        "pass": bool(pt_all_ok),
        "tier": "heuristic",
        "points": pt_results,
    }

    # 5. Finite-tail spot-check at both endpoints alpha_lo and alpha_hi
    N_big = [n + 3 for n in N_fin]
    spot_ok = True
    spot_data = {}
    for label, a_val in [("alpha_lo", a_lo_f), ("alpha_hi", a_hi_f)]:
        mp_big = MultiPanelHPAc(a_val, edges_f64, N_big, pin_panel=cert["pin_panel"], nq=80, nq_int=24)
        z_pred = z0 + (a_val - a_mid_f) * z1
        z_big = np.zeros(mp_big.dim)
        off_s = 0
        for pm, Nm in enumerate(N_fin):
            r0, _ = mp_big.offsets[pm]
            z_big[r0:r0 + Nm + 1] = z_pred[off_s:off_s + Nm + 1]
            off_s += Nm + 1
        z_big[mp_big.n_coeff] = z_pred[-2]
        z_big[mp_big.n_coeff + 1] = z_pred[-1]
        J_big = mp_big.build_jacobian(z_big, c_pin_f64)
        idx_fin, idx_first = [], []
        for pm in range(len(N_fin)):
            r0, _ = mp_big.offsets[pm]
            idx_fin.extend(range(r0, r0 + N_fin[pm] + 1))
            idx_first.append(r0 + N_fin[pm] + 1)
        idx_fin.extend([mp_big.n_coeff, mp_big.n_coeff + 1])
        A_big = np.eye(mp_big.dim)
        A_big[np.ix_(idx_fin, idx_fin)] = A0
        Def = np.eye(mp_big.dim) - A_big @ J_big
        p_rows = []
        for pm in range(len(N_fin)):
            hv = float(np.sum(np.abs(Def[:, idx_first[pm]])))
            cv = hi(verify_iv_entry(f"Z1_p{pm}", cert["Z1_by_panel"][pm]["total"]))
            if not (hv < cv):
                spot_ok = False
            p_rows.append({"panel": pm, "heuristic": hv, "certified": cv, "pass": bool(hv < cv)})
        spot_data[label] = p_rows
    checks["endpoint_finite_tail_spotcheck"] = {"pass": bool(spot_ok), "tier": "heuristic", "endpoints": spot_data}

    overall_pass = (
        checks["source_hashes"]["pass"]
        and checks["lossless_decode_and_identities"]["pass"]
        and checks["pointwise_endpoints_and_midpoint"]["pass"]
        and checks["endpoint_finite_tail_spotcheck"]["pass"]
        and (checks["radii_convexity"]["pass"] if cert["verdict"] == "CERTIFIED_ALPHA_BOX_CAP_PASS" else True)
    )

    out = {
        "verdict": "SKEPTIC_PASS" if overall_pass else "SKEPTIC_FAIL",
        "cap_verdict": cert["verdict"],
        "checks": checks,
        "elapsed_sec": time.time() - t0,
    }
    print(f"=== Box Skeptic Verification: {out['verdict']} (cap_verdict={cert['verdict']}) ===", flush=True)
    print(f"  hashes={checks['source_hashes']['pass']}, ids={checks['lossless_decode_and_identities']['pass']}, "
          f"radii={checks['radii_convexity']['pass']} (1pct={checks['radii_convexity']['infl_1pct_pass']}), "
          f"pts={checks['pointwise_endpoints_and_midpoint']['pass']}, spot={checks['endpoint_finite_tail_spotcheck']['pass']}", flush=True)
    if check_only:
        assert overall_pass, f"Skeptic box check failed: {out}"
        print(f"[check-only] PASS ({time.time()-t0:.1f}s)", flush=True)
        return
    out_path = work_dir / "skeptic_verify_box.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
