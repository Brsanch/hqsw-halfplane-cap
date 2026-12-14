#!/usr/bin/env python3
"""Audit conditional finite matrix arithmetic and 10% inflation.

The sampled ODE identities use the same ratio jets as the producer. They
check algebra only and cannot establish the integral velocity comparison (G).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

if not __debug__:
    raise RuntimeError("Skeptic checks must run without Python -O")

import numpy as np
from mpmath import iv, mp
from scipy.integrate import quad

SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(os.environ.get("HQSW_CERT_DIR") or SCRIPTS_DIR.parent / "certs")
CERT_JSON = OUT_DIR / "coupled_a025_profile_stability_cert.json"

sys.path.insert(0, str(SCRIPTS_DIR))
from certify_coupled_a025 import (
    CAP_JSON,
    STEP1_MP_JSON,
    STEP1_N96_JSON,
    STEP3_W2_JSON,
    cheb_deriv_coeffs_01_iv,
    eval_5panel_jet_iv,
    mp_to_iv,
    sha256_file,
)

from hqsw_interval import decode, hi, lo
from a025_center import certified_center_strs



def build_5panel_float_evaluator():
    mp50 = json.loads(STEP1_MP_JSON.read_text())
    iv.dps = 60
    mp.dps = 60
    N_list = mp50["N_list"]
    a_flat, p_c_str, lam0_c_str = certified_center_strs(json.loads(CAP_JSON.read_text()))
    a_panels = []
    a_panels_d = []
    off = 0
    for Nm in N_list:
        c0 = [mp_to_iv(mp.mpf(s), "1e-55") for s in a_flat[off:off + Nm + 1]]
        off += Nm + 1
        a_panels.append(c0)
        ds = [c0]
        for _ in range(5):
            ds.append(cheb_deriv_coeffs_01_iv(ds[-1]))
        a_panels_d.append(ds)
    p_iv = mp_to_iv(mp.mpf(p_c_str), "1e-55")
    b_iv = (p_iv - iv.mpf("0.5")) / 2
    tcl_iv = iv.mpf(1) / (2 * b_iv)
    tct_iv = tcl_iv * (1 - p_iv)
    lam0 = float(lam0_c_str)
    edges_iv = [iv.mpf(num) / iv.mpf(den) for num, den in mp50["edges_frac"]]
    return a_panels, a_panels_d, edges_iv, p_iv, b_iv, tct_iv, lam0


def main():
    t0 = time.time()
    iv.dps = 60
    mp.dps = 60

    cert = json.loads(CERT_JSON.read_text())
    step3_path = OUT_DIR / STEP3_W2_JSON.name
    step3 = json.loads(step3_path.read_text())

    # 1. Hashes & tier
    expected = {
        "a025_multipanel_cap.json": CAP_JSON,
        "step1_multipanel_newton50.json": STEP1_MP_JSON,
        "step1_hp_newton.json": STEP1_N96_JSON,
        "step3_dwr_iv_cert.json": step3_path,
        "certify_coupled_a025.py": SCRIPTS_DIR / "certify_coupled_a025.py",
    }
    hash_checks = {k: (sha256_file(p) == cert["upstream_hashes"][k]) for k, p in expected.items()}
    meta_ok = (cert["tier"] == "conditional" and cert["conditional_on"] == "G"
               and cert["unverified_transfer_inputs"] == [
                   "raw_center_integral_velocity_and_joins", "decimal_reference_to_binary64_assembly"]
               and cert["verdict"] == "CONDITIONAL_FINITE_GALERKIN_PASS"
               and cert["N_galerkin"] == 400 and cert["beta_w"] == 1.24
               and cert["gamma_sep"] == 0.035 and cert["alpha"] == "1/4")

    # 2. Lossless 4-int libmp algebraic re-verification
    b = cert["operator_perturbation_bounds"]
    pad = iv.mpf(1) + iv.mpf("1e-10")
    transport = iv.mpf(b["dA0_adv_ub"]) + iv.mpf(b["dA0_cloc_ub"])
    dA0_sym_iv = pad * transport
    dL_iv = pad * sum((iv.mpf(b[k]) for k in
                      ("dK_v2_ub", "dK_th1_ub", "dK_th2_ub", "dK_th3_ub")), transport)
    assert dA0_sym_iv._mpi_ == decode(b["dA0_sym_iv"])._mpi_
    assert dL_iv._mpi_ == decode(b["dL_total_iv"])._mpi_
    sym_A0_true = decode(cert["coupled_stability_certificate"]["sym_max_A0_true_iv"])
    sym_A1_true = decode(cert["coupled_stability_certificate"]["sym_max_A1_true_iv"])
    gap_true = decode(cert["coupled_stability_certificate"]["gap_true_iv"])

    sym_A0_ref = iv.mpf(float(step3["rump_cholesky_dissipativity"]["sym_max_A0_ub"]))
    sym_A1_ref = iv.mpf(float(step3["rump_cholesky_dissipativity"]["sym_max_A1_ub"]))

    # Recreate the producer's decimal separation and exact libmp enclosures.
    def ub_no_worse(recomp_hi, claim_hi):
        return recomp_hi <= claim_hi

    def lb_no_worse(recomp_lo, claim_lo):
        return recomp_lo >= claim_lo

    gamma_sep_iv = iv.mpf("0.035")
    A0_rc = sym_A0_ref + dA0_sym_iv
    A1_rc = sym_A1_ref + dL_iv
    gap_rc = -A1_rc - gamma_sep_iv
    alg_checks = {
        "closure_A0_dissipative": hi(A0_rc) < 0,
        "closure_A1_dissipative": hi(A1_rc) < 0,
        "closure_gap_positive": lo(gap_rc) > 0,
        "cert_sym_A0_no_worse": ub_no_worse(hi(A0_rc), hi(sym_A0_true)),
        "cert_sym_A1_no_worse": ub_no_worse(hi(A1_rc), hi(sym_A1_true)),
        "cert_gap_no_worse": lb_no_worse(lo(gap_rc), lo(gap_true)),
    }
    alg_report = {
        "rel_slack": 0,
        "gamma_sep": cert["gamma_sep"],
        "sym_A0_recomputed_ub": hi(A0_rc), "sym_A0_cert_ub": hi(sym_A0_true),
        "sym_A1_recomputed_ub": hi(A1_rc), "sym_A1_cert_ub": hi(sym_A1_true),
        "gap_recomputed_lb": lo(gap_rc), "gap_cert_lb": lo(gap_true),
        "resolvents": {},
    }
    print("=== Skeptic Check 2: closure inequalities on recomputed bounds + certificate consistency ===", flush=True)
    print(
        f"  recomputed: sym_A0<={hi(A0_rc):+.6f}<0, sym_A1<={hi(A1_rc):+.6f}<0, gap>={lo(gap_rc):.6f}>0 "
        f"(gamma_sep={cert['gamma_sep']}); cert: {hi(sym_A0_true):+.6f}, {hi(sym_A1_true):+.6f}, {lo(gap_true):.6f}",
        flush=True,
    )
    for lbl, rec in cert["coupled_stability_certificate"]["resolvent_bounds_true_profile"].items():
        # z = -gamma_sep + i t: the resolvent points must sit on the separation line the gap is measured to.
        alg_checks[f"{lbl}_z_on_gamma_sep_line"] = (rec["z"][0] == -cert["gamma_sep"])
        W_ref = iv.mpf(float(step3["dwr_iv_60dps"][lbl]["woodbury_resolvent_ub"]))
        alg_checks[f"{lbl}_woodbury_ref_matches_step3"] = ub_no_worse(hi(W_ref), rec["woodbury_ref_ub"])
        assert 0 <= rec["inverse_residual_ub"] < 1
        R_ref = iv.mpf(rec["inverse_norm_ub"]) / (1 - iv.mpf(rec["inverse_residual_ub"]))
        assert hi(R_ref) == rec["direct_ref_rump_ub"]
        for route, ref, claim_iv_key, claim_q_key in (
            ("woodbury", W_ref, "woodbury_true_profile_iv", "woodbury_neumann_q_ub"),
            ("direct", R_ref, "direct_true_profile_iv", "direct_neumann_q_ub"),
        ):
            q = ref * dL_iv
            q_ok = hi(q) < 1
            alg_checks[f"{lbl}_{route}_closure_neumann_q_lt_1"] = q_ok
            alg_checks[f"{lbl}_{route}_cert_q_no_worse"] = ub_no_worse(hi(q), rec[claim_q_key])
            claim_hi = hi(decode(rec[claim_iv_key]))
            entry = {"ref_ub": hi(ref), "q_recomputed_ub": hi(q), "q_cert_ub": rec[claim_q_key],
                     "bound_cert_ub": claim_hi}
            if q_ok:
                bound = ref / (iv.mpf(1) - q)
                entry["bound_recomputed_ub"] = hi(bound)
                alg_checks[f"{lbl}_{route}_cert_bound_no_worse"] = ub_no_worse(hi(bound), claim_hi)
            else:
                alg_checks[f"{lbl}_{route}_cert_bound_no_worse"] = False
            alg_report["resolvents"][f"{lbl}_{route}"] = entry
            print(
                f"  {lbl} {route}: q={hi(q):.6f}<1 pass={q_ok}, bound<={entry.get('bound_recomputed_ub', float('nan')):.4f} "
                f"(cert {claim_hi:.4f})",
                flush=True,
            )
    alg_report["checks"] = alg_checks
    alg_report["pass"] = all(alg_checks.values())
    print(f"  Check 2 pass={alg_report['pass']}" + ("" if alg_report["pass"] else
          f" FAILED: {[k for k, v in alg_checks.items() if not v]}"), flush=True)

    # 3. Algebraic diagnostic only. Neither side evaluates the integral velocity.
    print("=== Check 3: Sampled ODE identities (conditional on G) ===", flush=True)
    a_panels, a_panels_d, edges_iv, p_iv, b_iv, tct_iv, lam0_5p = build_5panel_float_evaluator()
    test_xs = [0.001, 0.02, 0.1, 0.5, 2.0, 10.0, 100.0, 5000.0]
    max_ode_err = 0.0
    for xv in test_xs:
        xq = iv.mpf(xv)
        f, v0, v1, v2, th1, th2, th3 = eval_5panel_jet_iv(a_panels, a_panels_d, edges_iv, p_iv, b_iv, tct_iv, xq)
        th0 = xq * f
        e1 = hi(abs(v0 * th1 - tct_iv * th0) / (abs(tct_iv * th0) + iv.mpf("1e-30")))
        e2 = hi(abs(v0 * th2 - (tct_iv - v1) * th1) / (abs(v0 * th2) + abs(th1) + iv.mpf("1e-30")))
        e3 = hi(abs(v0 * th3 - ((tct_iv - 2 * v1) * th2 - v2 * th1)) / (abs(v0 * th3) + abs(th2) + iv.mpf("1e-30")))
        max_ode_err = max(max_ode_err, e1, e2, e3)
    ode_check_pass = max_ode_err < 1e-20
    print(f"  Max relative ODE identity residual across x in [1e-3, 5e3]: {max_ode_err:.3e} (pass={ode_check_pass})", flush=True)

    # 4. Independent numerical verification of odd-kernel & Riesz Beta-function integral bounds
    odd_const = 2.0 * (math.sqrt(2.0) * math.log(1.0 + math.sqrt(2.0)) + math.pi / math.sqrt(2.0))
    beta_const = float(mp.beta(mp.mpf("0.25"), mp.mpf("0.14")))
    max_odd_ratio = 0.0
    max_beta_ratio = 0.0
    for xv in [0.001, 0.05, 1.0, 20.0, 500.0]:
        def f_odd(s):
            return (abs(xv - s) ** -0.5 - (xv + s) ** -0.5) / s
        v1, _ = quad(f_odd, 0.0, 2.0 * xv, points=[xv], limit=200)
        v2, _ = quad(f_odd, 2.0 * xv, np.inf, limit=200)
        val_odd = v1 + v2
        max_odd_ratio = max(max_odd_ratio, val_odd / (odd_const / math.sqrt(xv)))

        def f_beta(s):
            return (abs(xv - s) ** -0.5 + (xv + s) ** -0.5) * ((1.0 + s * s) ** -0.39)
        b1, _ = quad(f_beta, 0.0, 2.0 * xv, points=[xv], limit=200)
        b2, _ = quad(f_beta, 2.0 * xv, np.inf, limit=200)
        val_beta = b1 + b2
        max_beta_ratio = max(max_beta_ratio, val_beta / beta_const)
    integral_checks_pass = (max_odd_ratio <= 1.0001 and max_beta_ratio <= 1.0001)
    print(f"  Integral bound ratios: odd_kernel={max_odd_ratio:.6f} <= 1, riesz_beta={max_beta_ratio:.6f} <= 1", flush=True)

    # 5. 10% perturbation-budget inflation margin check.
    # Re-test the closure inequalities of certify_coupled_a025.py (Step 5) with every perturbation
    # bound inflated by 10%, reading all reference quantities from the certificate JSON:
    #   (a) A_0 dissipativity:  sym_max(A_0_ref) + 1.1*dA0_sym < 0
    #   (b) A_1 dissipativity:  sym_max(A_1_ref) + 1.1*dL      < 0
    #   (c) spectral gap:       -(sym_max(A_1_ref) + 1.1*dL) - gamma_sep > 0
    #   (d) Woodbury Neumann:   W_ref(z) * 1.1*dL < 1   at each certified z (t0, t_worst_0.12)
    #   (e) Direct Neumann:     R_ref(z) * 1.1*dL < 1   at each certified z
    # The reference values are recovered as true - dL (sym_max) or read as *_ref_ub (resolvents);
    # sym_true + 0.1*dL is an upper bound for sym_ref + 1.1*dL because sym_true >= sym_ref + dL.
    # Historical v3.0 version (pinned, not closure conditions): hi(sym_A1_ref + 1.1 dL) < -0.094 and
    # Woodbury(t0, 1.1 dL) < 222.0, built around old sym_A1 = -0.09435, Woodbury = 221.9, dL = 7.35e-6.
    infl = iv.mpf("1.1")
    dL_infl = infl * dL_iv
    dA0_infl_extra = (infl - 1) * dA0_sym_iv
    A0_infl = sym_A0_true + dA0_infl_extra
    A1_infl = sym_A1_true + (infl - 1) * dL_iv
    gap_infl = -A1_infl - gamma_sep_iv
    infl_checks = {
        "A0_dissipative": hi(A0_infl) < 0,
        "A1_dissipative": hi(A1_infl) < 0,
        "gap_positive": lo(gap_infl) > 0,
    }
    infl_report = {
        "inflation_factor": 1.1,
        "dL_inflated_ub": hi(dL_infl),
        "sym_A0_ub": hi(A0_infl),
        "sym_A1_ub": hi(A1_infl),
        "gamma_sep": cert["gamma_sep"],
        "gap_lb": lo(gap_infl),
        "resolvents": {},
    }
    print(
        f"  10% inflation: sym_A0<={hi(A0_infl):+.6f}<0, sym_A1<={hi(A1_infl):+.6f}<0, "
        f"gap>={lo(gap_infl):.6f}>0 (gamma_sep={cert['gamma_sep']})",
        flush=True,
    )
    for lbl, rec in cert["coupled_stability_certificate"]["resolvent_bounds_true_profile"].items():
        for route, key in (("woodbury", "woodbury_ref_ub"), ("direct", "direct_ref_rump_ub")):
            R_ref = iv.mpf(rec[key])
            q = R_ref * dL_infl
            ok = hi(q) < 1
            infl_checks[f"{lbl}_{route}_neumann"] = ok
            entry = {"ref_ub": hi(R_ref), "q_ub": hi(q), "pass": ok}
            if ok:
                entry["true_profile_ub"] = hi(R_ref / (iv.mpf(1) - q))
            infl_report["resolvents"][f"{lbl}_{route}"] = entry
            tail = f", bound<={entry['true_profile_ub']:.4f}" if ok else ""
            print(f"  10% inflation: {lbl} {route}: q={hi(q):.6f}<1 pass={ok}{tail}", flush=True)
    infl_report["checks"] = infl_checks
    inflation_10pct_pass = all(infl_checks.values())
    infl_report["pass"] = inflation_10pct_pass
    print(f"  10% inflation check pass={inflation_10pct_pass}", flush=True)

    all_pass = (
        all(hash_checks.values())
        and meta_ok
        and all(alg_checks.values())
        and ode_check_pass
        and integral_checks_pass
        and inflation_10pct_pass
    )

    report = {
        "certificate_sha256": sha256_file(CERT_JSON),
        "conditional_on": "G",
        "unverified_transfer_inputs": cert["unverified_transfer_inputs"],
        "verdict": "CONDITIONAL_FINITE_CHECK_PASS" if all_pass else "SKEPTIC-FAIL",
        "hash_checks": hash_checks,
        "meta_ok": meta_ok,
        "algebraic_iv_checks": alg_checks,
        "algebraic_iv_report": alg_report,
        "ode_identity_max_rel_err": max_ode_err,
        "ode_identity_pass": ode_check_pass,
        "integral_bound_ratios": {
            "odd_kernel_max_ratio": max_odd_ratio,
            "riesz_beta_max_ratio": max_beta_ratio,
            "pass": integral_checks_pass,
        },
        "inflation_10pct_check": infl_report,
        "elapsed_sec": time.time() - t0,
    }
    out_path = OUT_DIR / "skeptic_verify_coupled.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nVerdict: {report['verdict']} -> saved {out_path} ({report['elapsed_sec']:.1f}s)", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
