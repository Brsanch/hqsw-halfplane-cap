#!/usr/bin/env python3
"""
Cross-check and perturbation verification for the degree-24 interval calculation
Continuum Morse=0 Certificate (HQSW Half-Plane alpha = 1/4).

Note on TCB: This script imports helper routines from `analytic_iv_bounds`,
`certify_part2_continuum_morse0`, and `certify_part2_unconditional_morse0` to
perform finer-discretization and perturbation stress tests against the archived
certificate. For a consistency check of all archived certificates including
the same contour replay, run `scripts/verify_all.py`.

Modes:
  --check (default in gate.sh): Fast deterministic validation of the archived
      `certs/part2_unconditional_morse0_cert.json` and `certs/check_part2_unconditional.json`
      (SHA-256 provenance, tier/winding/segment-contraction invariants, 50-digit iv winding).
  (no flags): Full six-part cross-check verifying:
      [C1] SHA-256 provenance across inputs, scripts, and certificate.
      [C2] Honest tier, uniform segment closure, and winding=0 invariants.
      [C3] 50-digit mpmath.iv re-certification of Piece 1 global bounds (n_sub=160) & Phi_W(R_c*).
      [C4] Finer quadrature attack (nq+8, nq_u+8, nq_sub+8) at t in {0.0, 1.0, 10.0}.
      [C5] Embedded fine space (p_deg + 3) continuum tail dominance at t = 0.0.
      [C6] Direct SVD resolvent & outer semicircle check at R_c*.
"""
from __future__ import annotations

import hashlib
import json
from spectral_scope import VERDICT, require_scope, spectral_scope
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

if not __debug__:
    raise RuntimeError("check_part2_unconditional_morse0.py must run without Python -O")

from mpmath import iv

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certs"
SCRIPTS_DIR = REPO_ROOT / "scripts"
# HQSW_CERT_DIR redirects the S certificate read and the report written (v6 stage A development runs);
# the upstream inputs (A025_CERT, ...) stay in the tracked certs/.
OUT_DIR = Path(os.environ["HQSW_CERT_DIR"]) if os.environ.get("HQSW_CERT_DIR") else CERT_DIR
CERT_JSON = OUT_DIR / "part2_unconditional_morse0_cert.json"
REPORT_JSON = OUT_DIR / "check_part2_unconditional.json"

# Candidate labels each block may take (input-class discipline, DESIGN_v6_hight §4/§6; IMPL_A_R1 F7c).
# b >= ||PTQ||: route W, kappa*Phi_W, adjoint A1/A2 seeded by ||PTP H^k||. d >= ||QTQ||: those plus t_QQ (seeded by
# h^2 b) and the Q-input adjoint A1/A2 (seeded by h^k c). A c-only label (H2r, H1) is never a b or d bound.
ALLOWED_B_BY = {"W", "kPhi", "A1", "A2"}
ALLOWED_C_BY = {"H2r", "H1", "kPhi"}
ALLOWED_D_BY = {"W", "kPhi", "tQQ", "A1", "A2"}

PROOF_MODULES = (
    "spectral_scope.py",
    "a025_center.py", "analytic_iv_bounds.py", "certify_coupled_a025.py",
    "certify_part2_continuum_morse0.py", "certify_part2_lyapunov_riesz.py",
    "certify_part2_unconditional_morse0.py", "check_part2_unconditional_morse0.py",
    "check_q1_q4_a025.py", "hqsw_interval.py", "rigorous_part1_velocity.py",
    "part2_b1_truncation.py", "part2_collars.py", "part2_inflow.py", "part2_integrals.py",
    "part2_matrix_bounds.py", "part2_node_bounds.py", "part2_real_boxes.py", "part2_zref_deltas.py",
)


def check_k2(record):
    """Replay Collatz inequalities exactly. The full build forms the Gram image."""
    c = record["K2_comparison"]
    w, y = c["weight"], c["gram_upper"]
    u, e = c["norm_upper"], record["collars"]["operator"]
    def positive(a):
        return type(a) is float and math.isfinite(a) and a > 0
    if not (len(w) == len(y) == record["boxes"] == 5148
            and all(positive(a) for a in [*w, *y, u, e])):
        return False
    norm = Fraction(u)
    return (norm + Fraction(e) <= Fraction(record["integrals"]["K2"]) <= Fraction("0.662721")
            and all(Fraction(b) <= norm**2 * Fraction(a) for a, b in zip(w, y)))


def v6_stage_a_pins(cert: dict) -> dict:
    """Stage-A pins: no UNCERTIFIED(v6-stage-B) inputs for an interval_cap tier; exact Legendre-Poincare export;
    allowed candidate labels per block; Q_hi absolute-functional split."""
    p2 = cert["piece2_continuum_tail"]
    import part2_matrix_bounds as mb
    iv.dps = 50
    inf = p2["v6_constants"]["inflow"]
    parts = inf["parts_ub"]
    p1 = cert["piece1_outer_half_plane"]
    transport = p1["exterior_transfer"]
    c = p1["collars"]
    constants = p2["v6_constants"]
    strips = {float(k):v for k,v in p1["strips"].items()}
    def bounded(x):
        return math.isfinite(x) and x >= 0
    def good_strip(rec):
        return (all(bounded(rec[k]) for k in ("A_all","A_H","A_W"))
                and all(len(rec[k])==3 and all(map(bounded,rec[k]))
                        for k in ("fwd","adj_W","adj_one","adj_iW")))
    q3 = cert["piece3_interval_quadrature"]
    nodes = p2["vert_nodes_table"]
    out = {"weighted_K2": check_k2(p1),
           "endpoint_maxima": (
                q3["max_eps_total_vert"]==max(v["eps_tot"] for v in nodes)
                and q3["max_eps_rump_vert"]==max(v["eps_rump"] for v in nodes)
                and all(0<v["eps_rump"]<=v["eps_tot"] for v in nodes)),
           "mesh_and_rules": (
                (p2["P"], p2["p_deg"], p2["N"]) == (69, 24, 1725)
                and (q3["nq"], q3["nq_u"], q3["nq_sub"]) == (104, 96, 88)
                and q3["rho_gl_certified"] == q3["rho_u_certified"] == 1.25
                and q3["q2_u_rules_verified"] == 266 and q3["q2x_join_rules_verified"] == 8
                and q3["s_rho_checks_passed"] == 274
                and q3["krawczyk_arcs_verified"] == q3["krawczyk_glues_verified"] + 69
                and q3["krawczyk_glues_verified"] > 0
                and len(q3["inverse_domains"])==5
                and all(d["branch"]==m and d["tiles"]>0 and d["derivative_real_lb"]>0
                        and len(d["upper_hull"])>=2 for m,d in enumerate(q3["inverse_domains"]))
                and q3["eps_B_ub"]==0
                and 0 <= q3["G_rig"] < 1e-11
                and 0 <= q3["eps_prof_at_Rc_star"] <= 1e-5),
           "whole_line_tails": all(bounded(p2[k]) for k in
                ("Kdef_Qlo_ub", "Kdef_Qhi_ub", "Qlo_Kdef_ub", "Qhi_Kdef_ub", "Qhi_prop_ub")),
           "point_enclosures": (0<q3["basis_radius_max"]<1e-10
                                 and 0<q3["weight_radius_max"]<1e-10
                                 and 0<=q3["max_rump_eps_det"]<1e-3),
           "uncertified_stage_B_empty": cert.get("uncertified_stage_B") == [],
           "polygon_transfer": mb.replay_contour(cert),
           "cut_and_joins": (p1["boxes"]>0 and 0<c["edge"]<2e-18 and bounded(c["operator"])
                           and Fraction(c["operator"])>=81*10**11*Fraction(c["edge"])
                           and len(p1["trace_costs"])==4 and all(map(bounded,p1["trace_costs"]))),
           "strip_inputs": (set(strips)==set(constants["deltas"])|{.05,.3}
                          and constants["delta0"]==.05 and constants["s_cut"]==.3
                          and all(good_strip(v) for v in strips.values())
                          and all(bounded(v) for v in p1["integrals"].values())),
           "exterior": (0 < transport["k_lb"]<=1 and 0<=transport["mu"]<1
                        and bounded(transport["E_ub"]) and bounded(transport["fixed_error"])
                        and p1["R_c_star"]==20 and p1["Phi_W_at_Rc_star"]<.95),
           "inflow_split": (set(parts) == {"K1","K2","K3","K4","F2"}
                            and all(math.isfinite(v) and v > 0 for v in parts.values())
                            and sum(map(Fraction,parts.values())) <= Fraction(inf["source_ub"])
                            and inf["gap_lb"] == cert["piece1_outer_half_plane"]["gap0_lb"]
                            and inf["iota_ub"] == p2["iota_inflow"]
                            and Fraction(inf["iota_ub"])*2*Fraction(inf["gap_lb"]) >= Fraction(inf["source_ub"])),
           "module_hashes": all(sha256_file(SCRIPTS_DIR / name) == cert["input_hashes"][name]
                         for name in PROOF_MODULES)}
    lp = p2.get("legendre_poincare_exact")
    if lp is None:
        out["legendre_poincare_exact_present"] = False
    else:
        p = int(p2.get("p_deg", cert.get("piece3_interval_quadrature", {}).get("p_deg", -1)))
        c1_sq = Fraction(1, 4 * (p + 1) * (p + 2))
        c2_sq = Fraction(lp["r_max_exact"]) / 16
        ok = (Fraction(lp["C1_sq_exact"]) == c1_sq and Fraction(lp["C2_sq_exact"]) == c2_sq
              and Fraction(p2["C1_legendre_poincare"]) ** 2 >= c1_sq
              and Fraction(p2["C2_legendre_poincare"]) ** 2 >= c2_sq
              and Fraction(lp["tail_majorant_at_J_plus_1"]) <= Fraction(lp["r_max_exact"]))
        if p == 24:
            ok = ok and c1_sq == Fraction(1, 2600) and Fraction(lp["r_max_exact"]) == Fraction(41744, 17461150245)
        out["legendre_poincare_exact_export_upward"] = ok
    rows = p2.get("vert_nodes_table")
    out["candidate_labels_allowed"] = rows is not None and all(
        r["b_by"] in ALLOWED_B_BY and r["c_by"] in ALLOWED_C_BY and r["d_by"] in ALLOWED_D_BY for r in rows)
    sp = p2.get("Qhi_prop_split")
    out["Qhi_prop_absolute_split"] = sp is not None and sp.get("functional", "").startswith("absolute") \
        and abs(sp["sm"] + sp["k2"] - p2["Qhi_prop_ub"]) <= 1e-12 * max(1.0, p2["Qhi_prop_ub"])
    return out
CERT_PY = SCRIPTS_DIR / "certify_part2_unconditional_morse0.py"
AIB_PY = SCRIPTS_DIR / "analytic_iv_bounds.py"
A025_CERT = CERT_DIR / "a025_multipanel_cap.json"
A025_PROF = SCRIPTS_DIR / "step1_multipanel_newton50.json"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_fast_check() -> None:
    t0 = time.time()
    cert = json.loads(CERT_JSON.read_text())
    report = json.loads(REPORT_JSON.read_text())

    # Provenance hashes
    assert sha256_file(A025_CERT) == cert["input_hashes"]["a025_multipanel_cap.json"]
    assert sha256_file(A025_PROF) == cert["input_hashes"]["step1_multipanel_newton50.json"]
    assert sha256_file(AIB_PY) == cert["input_hashes"]["analytic_iv_bounds.py"]
    assert sha256_file(CERT_PY) == cert["input_hashes"]["certify_part2_unconditional_morse0.py"]

    # Certificate invariants
    assert not cert.get("uncertified_stage_B"), "stage-A certificate: UNCERTIFIED(v6-stage-B) inputs listed"
    assert all(v6_stage_a_pins(cert).values())
    assert cert["tier"] == "interval_cap"
    assert cert["verdict"] == VERDICT
    require_scope(cert)
    require_scope(report)
    assert cert["piece2_continuum_tail"]["all_cont_closed"] is True
    assert cert["piece2_continuum_tail"]["max_rho_schur_seg"] < 0.95
    # d >= ||QTQ|| (DESIGN_v5 §4.5). The former max_tpp_seg (t_pp = min(t_pN, t_Np)) bounded QTP, not QTQ.
    assert cert["piece2_continuum_tail"]["max_tQQ_seg"] < 0.90
    assert cert["piece1_outer_half_plane"]["Phi_W_at_Rc_star"] < 0.95
    cs = cert["contour_summary"]
    assert cs["max_seg_contraction"] < 0.65
    assert cs["max_arc_seg_contraction"] < 0.45
    assert cs["winding_count"] == 0
    w_lo, w_hi = cs["winding_iv"]
    assert w_lo > -0.25 and w_hi < 0.25

    # Re-verify winding enclosure from archived vert + arc argument intervals in 50-digit iv
    iv.dps = 50
    w_re = -(iv.mpf(cs["d_arg_vert_iv"]) + iv.mpf(cs["d_arg_arc_iv"])) / iv.pi
    assert float(w_re.a) > -0.25 and float(w_re.b) < 0.25

    # Verify cross-check report matches current certificate SHA-256
    assert report["check_verdict"] == "CHECK_PASS_6_OF_6"
    assert report["hashes"]["part2_unconditional_morse0_cert.json"] == sha256_file(CERT_JSON)
    assert report["cert_tier_verified"] == cert["tier"]
    assert sorted(k.split("_")[0] for k in report["checks"]) == [f"C{i}" for i in range(1, 7)]
    assert all(v["pass"] is True for v in report["checks"].values())

    print(
        f"[PASS] check_part2_unconditional_morse0 (--check): tier={cert['tier']}, "
        f"max_seg_c={cs['max_seg_contraction']:.4f}, "
        f"max_rho_seg={cert['piece2_continuum_tail']['max_rho_schur_seg']:.4f}, "
        f"winding=[{w_lo:.3e}, {w_hi:.3e}] ({time.time() - t0:.2f}s)"
    )


def run_full_checks() -> None:
    import numpy as np
    from scipy.linalg import svd

    sys.path.insert(0, str(SCRIPTS_DIR))
    import analytic_iv_bounds as aib
    import certify_part2_continuum_morse0 as cm
    import certify_part2_unconditional_morse0 as cu

    t0 = time.time()
    cert = json.loads(CERT_JSON.read_text())

    # [C1] SHA-256 provenance
    hashes = {
        "a025_multipanel_cap.json": sha256_file(A025_CERT),
        "step1_multipanel_newton50.json": sha256_file(A025_PROF),
        "analytic_iv_bounds.py": sha256_file(AIB_PY),
        "certify_part2_unconditional_morse0.py": sha256_file(CERT_PY),
        "part2_unconditional_morse0_cert.json": sha256_file(CERT_JSON),
    }
    c1_pass = (
        hashes["a025_multipanel_cap.json"] == cert["input_hashes"]["a025_multipanel_cap.json"]
        and hashes["step1_multipanel_newton50.json"] == cert["input_hashes"]["step1_multipanel_newton50.json"]
        and hashes["analytic_iv_bounds.py"] == cert["input_hashes"]["analytic_iv_bounds.py"]
        and hashes["certify_part2_unconditional_morse0.py"] == cert["input_hashes"]["certify_part2_unconditional_morse0.py"]
    )
    print(f"[C1] SHA-256 provenance: {'PASS' if c1_pass else 'FAIL'}", flush=True)

    # [C2] Tier, uniform segment closure & winding=0 audit, plus the v6 stage-A pins (IMPL_A_R1 F2, F7b-d)
    v6_pins = v6_stage_a_pins(cert)
    for k, v in v6_pins.items():
        print(f"  [C2 pin] {k}: {'PASS' if v else 'FAIL'}", flush=True)
    all_closed = bool(cert["piece2_continuum_tail"]["all_cont_closed"])
    require_scope(cert)
    tier = cert.get("tier")
    cs = cert["contour_summary"]
    w_lo, w_hi = cs["winding_iv"]
    c2_pass = (
        all_closed
        and tier == "interval_cap"
        and cert["verdict"] == VERDICT
        and cs["winding_count"] == 0
        and w_lo > -0.25
        and w_hi < 0.25
        and cs["max_seg_contraction"] < 0.65
        and cs["max_arc_seg_contraction"] < 0.45
        and cert["piece2_continuum_tail"]["max_rho_schur_seg"] < 0.95
        and cert["piece2_continuum_tail"]["max_tQQ_seg"] < 0.90
        and cert["piece1_outer_half_plane"]["Phi_W_at_Rc_star"] < 0.95
        and all(v6_pins.values())
    )
    print(f"[C2] Tier, uniform segments & winding=0 audit: {'PASS' if c2_pass else 'FAIL'}", flush=True)

    # [C3] 50-digit mpmath.iv re-certification of Piece 1 global bounds (n_sub=160) & Phi_W(R_c*)
    print("[C3] Re-certifying Piece 1 global bounds & Plancherel Phi_W(R_c*) in 50-digit mpmath.iv (n_sub=160)...", flush=True)
    import part2_zref_deltas as p2z
    cap = json.loads(A025_CERT.read_text())
    zref = p2z.build_localized_c3_zref(cap)
    ivp50 = p2z.build_ivp_from_zref(cap, zref, sha256_file(A025_CERT), sha256_file(A025_PROF), dps=50)
    gb50 = aib.certify_global_profile_bounds_iv(ivp50, n_sub=160)
    p1_cert = cert["piece1_outer_half_plane"]
    R_c_cert = float(p1_cert["R_c_star"])
    p1_50 = aib.certify_outer_bound_piece1_plancherel_iv(gb50, p1_cert, dps=50, ball=cert["ball_perturbation_lr"])
    phi_W_50, _ = p1_50["eval_Phi_W"](R_c_cert)
    c3_pass = (
        gb50["gap0_lb"] >= p1_cert["gap0_lb"] - 1e-6
        and gb50["a_W0_ub"] <= p1_cert["a_W0_ub"] + 1e-4
        and phi_W_50 < 0.95
    )
    print(f"  gap0_50={gb50['gap0_lb']:.6f}, Phi_W_50(R_c*={R_c_cert:.1f})={phi_W_50:.4f} < 0.95 -> {'PASS' if c3_pass else 'FAIL'}", flush=True)

    prof = p2z.make_zref_float64_profile(zref)
    import part2_b1_truncation as b1
    iv.dps = 50
    c3_pass = c3_pass and b1.replay_domains(ivp50,prof,cert["piece3_interval_quadrature"]["inverse_domains"])
    print("[C3] Inverse domain replay",c3_pass,flush=True)
    eval_prof = cm.make_a025_profile_evaluator(prof)
    def seg(a, b, n): return np.linspace(a, b, int(n) + 1)
    tau_breaks = np.unique(np.concatenate([seg(a, b, n) for a, b, n in cert["piece2_continuum_tail"]["mesh_segments"]]))
    p_deg = cert["piece2_continuum_tail"]["p_deg"]
    nq = cert["piece3_interval_quadrature"]["nq"]
    nq_u = cert["piece3_interval_quadrature"]["nq_u"]
    nq_sub = cert["piece3_interval_quadrature"]["nq_sub"]

    # [C4] Finer quadrature attack (nq+8, nq_u+8, nq_sub+8) on identical F_2
    print("[C4] Finer quadrature attack (nq+8, nq_u+8, nq_sub+8) on identical F_2...", flush=True)
    fixed = tuple(np.asarray(cert["deflation"][key],dtype=float) for key in ("C_u","C_v"))
    sys_c = cu.build_graded_tau_system(prof, ivp50, eval_prof, tau_breaks, p_deg=p_deg, nq=nq, nq_u=nq_u, nq_sub=nq_sub,fixed_F2=fixed)
    for key in ("centers","sig_g","D_shift"):
        if not np.array_equal(sys_c[key],cert["deflation"][key]):
            raise ArithmeticError("different rank-two operator")
    sys_f = cu.build_graded_tau_system(
        prof, ivp50, eval_prof, tau_breaks, p_deg=p_deg, nq=nq + 8, nq_u=nq_u + 8, nq_sub=nq_sub + 8,
        fixed_F2=(sys_c["C_u"], sys_c["C_v"]),
    )
    cert_eps_max = cert["piece3_interval_quadrature"]["max_eps_rump_vert"]
    c4_diffs = {}
    c4_pass = True
    c6_pass = True
    c6_checks = {}
    N = sys_c["N"]
    for t_val in [0.0, 1.0, 10.0]:
        z = -0.035 + 1j * t_val
        Tc, _ = sys_c["eval_T_with_rad"](z)
        Tf, _ = sys_f["eval_T_with_rad"](z)
        d_op = float(svd(Tc - Tf, compute_uv=False)[0])
        c4_diffs[f"t_{t_val:.1f}"] = d_op
        if d_op >= cert_eps_max:
            c4_pass = False
        inv_svd = float(1.0 / svd(np.eye(N, dtype=np.complex128) - Tf, compute_uv=False)[-1])
        c6_checks[f"t_{t_val:.1f}_inv_svd"] = inv_svd
        if t_val == 0.0 and inv_svd > cs["sup_inv_exact_ub"]:
            c6_pass = False
        print(f"  t={t_val:4.1f}: ||T_cert - T_finer||_2 = {d_op:.3e} < {cert_eps_max:.3e} | inv_svd={inv_svd:.4f}", flush=True)

    # [C5] Embedded fine space (p_deg + 3) tail dominance check
    print("[C5] Embedded fine space (p_deg + 3) tail dominance check...", flush=True)
    p_sk = p_deg + 3
    sys_emb = cu.build_graded_tau_system(prof, ivp50, eval_prof, tau_breaks, p_deg=p_sk, nq=nq + 8, nq_u=nq_u + 4, nq_sub=nq_sub,
                                      fixed_F2=(sys_c["C_u"], sys_c["C_v"]))
    P = sys_emb["P"]
    m_sk = sys_emb["m_pan"]
    idx_c = np.concatenate([np.arange(e * m_sk, e * m_sk + p_deg + 1) for e in range(P)])
    idx_p = np.concatenate([np.arange(e * m_sk + p_deg + 1, (e + 1) * m_sk) for e in range(P)])
    T_emb0, _ = sys_emb["eval_T_with_rad"](-0.035 + 0j)
    emb_pN_0 = float(svd(T_emb0[np.ix_(idx_p, idx_c)], compute_uv=False)[0])
    emb_Np_0 = float(svd(T_emb0[np.ix_(idx_c, idx_p)], compute_uv=False)[0])
    emb_QQ_0 = float(svd(T_emb0[np.ix_(idx_p, idx_p)], compute_uv=False)[0])
    cert_pN_0 = cert["sample_points"][0]["tail_pN_cont"]
    cert_Np_0 = cert["sample_points"][0]["tail_Np_cont"]
    cert_QQ_0 = cert["sample_points"][0]["tail_QQ_cont"]
    # Finite-embedding sanity check only (a compression of each block, not a proof of the bound).
    c5_pass = (cert_pN_0 > emb_pN_0) and (cert_Np_0 > emb_Np_0) and (cert_QQ_0 > emb_QQ_0)
    print(f"  t=0.0: emb_pN={emb_pN_0:.3e} < {cert_pN_0:.4f}, emb_Np={emb_Np_0:.3e} < {cert_Np_0:.4f}, emb_QQ={emb_QQ_0:.3e} < {cert_QQ_0:.4f} -> {'PASS' if c5_pass else 'FAIL'}", flush=True)

    # [C6] Outer semicircle check at R_c*
    R_c = cs["R_c_star"]
    arc_max = 0.0
    for th in [0.0, math.pi / 4, 0.5 * math.pi]:
        z = -0.035 + R_c * complex(math.cos(th), math.sin(th))
        Tz, _ = sys_c["eval_T_with_rad"](z)
        arc_max = max(arc_max, float(svd(Tz, compute_uv=False)[0]))
    if arc_max >= 0.5:
        c6_pass = False
    c6_checks["arc_max_T_op"] = arc_max
    print(f"[C6] Direct SVD & outer semicircle R_c*={R_c:.1f} (max ||T||_2={arc_max:.4f} < 0.5): {'PASS' if c6_pass else 'FAIL'}", flush=True)

    all_pass = all([c1_pass, c2_pass, c3_pass, c4_pass, c5_pass, c6_pass])
    out = {
        "route_id": "hqsw-a025-fredholm-analytic-tail-and-iv-quadrature",
        "check_verdict": "CHECK_PASS_6_OF_6" if all_pass else "CHECK_FAIL",
        "cert_tier_verified": tier,
        "spectral_scope": spectral_scope(),
        "hashes": hashes,
        "checks": {
            "C1_sha256_provenance": {"pass": c1_pass},
            "C2_tier_uniform_segments_and_winding0": {"pass": c2_pass, "tier": tier, "all_cont_closed": all_closed,
                                                       "v6_pins": v6_pins},
            "C3_piece1_iv50_global_bounds": {
                "pass": c3_pass,
                "gap0_lb_50": gb50["gap0_lb"],
                "a_W0_ub_50": gb50["a_W0_ub"],
                "R_c_star": R_c_cert,
                "Phi_W_50_at_Rc_star": phi_W_50,
            },
            "C4_piece3_finer_quadrature_attack": {"pass": c4_pass, "cert_eps_max": cert_eps_max, "measured_diffs": c4_diffs},
            "C5_piece2_continuum_tail_dominance": {
                "pass": c5_pass,
                "embedded_pN_0": emb_pN_0,
                "analytic_pN_0": cert_pN_0,
                "embedded_Np_0": emb_Np_0,
                "analytic_Np_0": cert_Np_0,
                "embedded_QQ_0": emb_QQ_0,
                "analytic_QQ_0": cert_QQ_0,
            },
            "C6_svd_and_outer_semicircle": {"pass": c6_pass, **c6_checks},
        },
        "elapsed_sec": time.time() - t0,
    }
    REPORT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nArithmetic cross-check: {out['check_verdict']} (saved {REPORT_JSON} in {time.time() - t0:.2f}s)", flush=True)
    if not all_pass:
        sys.exit(1)


def main() -> None:
    if "--check" in sys.argv:
        run_fast_check()
    else:
        run_full_checks()


if __name__ == "__main__":
    main()
