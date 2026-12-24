"""Quantitative resolvent and exterior Woodbury bounds for the Stage B operator.

The archived degree-24 count supplies the endpoint, block and profile data.
Recompute the scalar contour estimates, the joined-reference Gaussian integrals
and the exterior multipliers. No degree-20 LR certificate enters this proof.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from spectral_scope import VERDICT, require_scope, spectral_scope
import math
from pathlib import Path

from mpmath import iv, mp
import numpy as np

import analytic_iv_bounds as aib
from check_part2_unconditional_morse0 import v6_stage_a_pins
from part2_real_boxes import interior_boxes, sum_up
import part2_zref_deltas as joined


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "certs/part2_unconditional_morse0_cert.json"
RESULT = ROOT / "certs/part2_stageb_resolvent.json"
CUT = 19.375


def require(ok, label):
    if not ok:
        raise ValueError(label)


def upper(x):
    """Print upper bounds on an exact decimal grid, independently of libm."""
    u = aib.fl_up(x)
    require(math.isfinite(u) and u >= 0, "invalid enclosure")
    n = math.ceil(Fraction(u) * 100000)
    return f"{n // 100000}.{n % 100000:05d}"


def schur(row, left, right):
    """Norm of the comparison matrix for (I-T)^(-1) on a vertical segment."""
    p = row["polygon"]
    require(p["eps_end"] >= max(left["eps_tot"], right["eps_tot"]),
            "incomplete endpoint errors")
    k = iv.mpf(p["inv_end"])
    # Squared norm on the chord equals the convex interpolation of
    # squared norms minus t(1-t) times the squared endpoint difference.
    margin = iv.sqrt(1/k**2 - (iv.mpf(p["delta_fro"])/2)**2)
    margin -= iv.mpf(p["eps_end"]) + p["remainder"]
    require(margin.a > 0, "compression gap")
    b, c, d = (iv.mpf(row[key]) for key in ("b_seg", "c_seg", "d_seg"))
    require(b.a >= 0 and c.a >= 0 and 0 <= d.a <= d.b < 1, "block norms")
    det = margin*(1-d) - b*c
    require(det.a > 0, "complementary Schur bound")
    # Frobenius norm of [[1-d,b],[c,margin]] / det.
    return iv.sqrt((1-d)**2 + b**2 + c**2 + margin**2) / det


def contour(tail, phi, kw2):
    nodes = tail["vert_nodes_table"]
    rows = tail["vert_segments_table"]
    require(len(rows)+1 == len(nodes) and nodes[0]["t"] == 0
            and nodes[-1]["t"] == 20, "boundary coverage")
    norms = []
    for s, a, b in zip(rows, nodes, nodes[1:]):
        require(s["ta"] == a["t"] < b["t"] == s["tb"], "noncontiguous contour")
        if s["ta"] < CUT:
            norms.append(aib.fl_up(schur(s, a, b)/kw2))
    require(0 < phi.b < 1, "weighted exterior")
    outside = 1/(kw2*(1-phi))
    return {"schur_segments": len(norms), "schur_resolvent_ub": upper(max(norms)),
            "exterior_radius": "19.375", "exterior_phi_ub": upper(phi),
            "weighted_route_resolvent_ub": upper(outside),
            "half_plane_resolvent_ub": upper(max(max(norms), aib.fl_up(outside)))}


def frozen_system(data):
    require(isinstance(data, dict) and set(data) == {"centers", "sig_g", "D_shift", "C_u", "C_v"},
            "Stage B Gaussian fields")
    system = {}
    for key, value in data.items():
        raw = np.asarray(value, dtype=object)
        require(all(type(x) in (int, float) for x in raw.flat), "Gaussian numeric input")
        system[key] = np.asarray(value, dtype=float)
    require(np.array_equal(system["centers"], np.arange(-18, 7))
            and system["sig_g"].shape == () and system["sig_g"] == 1.5
            and np.array_equal(system["D_shift"], np.diag([1.5, .5])),
            "Stage B Gaussian parameters")
    for key in ("C_u", "C_v"):
        a = system[key]
        require(a.shape == (25, 2) and np.all(np.isfinite(a)) and np.max(abs(a)) <= 10000,
                "Gaussian coefficient envelope")
    # The panel-width field of interior_boxes is unused. Only the continuous
    # reference, cell measures and Gaussian jets enter these integrals.
    system["tau_breaks"] = np.asarray([-46., 22.])
    return system


def pairing(system):
    """Whole-line ||Y^T X||_F. X=(U1,U1+U0), Y=(1.5V1-.5V0,.5V0)."""
    x = iv.matrix(system["C_u"].tolist()) * iv.matrix([[1, 1], [0, 1]])
    y = iv.matrix(system["C_v"].tolist()) * iv.matrix([[1.5, 0], [-.5, .5]])
    g = [iv.sqrt(iv.pi)*iv.mpf(1.5)*iv.exp(-iv.mpf(j*j)/9) for j in range(25)]
    gram = iv.matrix([[g[abs(i-j)] for j in range(25)] for i in range(25)])
    prod = y.T * gram * x
    return iv.sqrt(sum(prod[i,j]**2 for i in range(2) for j in range(2)))


def moments(cells, adjoint):
    """Enclose six whole-line column norms using sums of squared L2 norms."""
    require(cells["t"].h[0] <= -100 and cells["t"].l[-1] >= 70, "Gaussian tails")
    w = cells["W"]
    name, sign = ("V", 1) if adjoint else ("U", -1)
    def columns(n):
        a, b = (cells["d"*n + name + str(j)] for j in range(2))
        return (1.5*a-.5*b, .5*b) if adjoint else (a, a+b)
    totals = {}
    for f, df, ddf in zip(columns(0), columns(1), columns(2)):
        # B = +/- d/dtau - W^2, (W^2)' = -D'.
        a = sign*df - w**2*f
        b = ddf + sign*cells["dD"]*f - 2*sign*w**2*df + w**4*f
        for key, val in dict(F=f, WF=w*f, BF=a, WBF=w*a, iWB2F=b/w, iWF=f/w).items():
            term = (val**2 * cells["dt"]).valid()
            totals[key] = totals.get(key, iv.mpf(0)) + float(sum_up(term.h))
    # On either omitted ray each translate has distance u>=64. Each
    # Gaussian jet through order 2 is <= (1+u)^2 exp(-2u^2/9) <= exp(-u).
    # With |C|<=10^4 and the multiplier bounds below, each column is
    # <= 10^9 exp(-64-s) at distance s from the cut, for all six fields.
    tail = 2 * 10**18 * iv.exp(-iv.mpf(128))
    return {key: iv.sqrt(val + tail) for key, val in totals.items()}


def transport(ball):
    w = iv.mpf("0.356")
    mu = iv.mpf(ball["dv_over_v_ub"])
    delta = iv.mpf(ball["d_D2_ub"])
    require(0 <= mu.a <= mu.b < 1 and 0 <= delta.a <= delta.b < w**2,
            "transport perturbations")
    k = 1 - delta/w**2
    require(all(math.isfinite(ball[key]) and ball[key] >= 0 for key in
                ("delta_c_tot_ub", "sup_cloc_ub", "kappa_K_ub", "delta_K_op_ub")),
            "profile magnitudes")
    err = iv.mpf(ball["delta_c_tot_ub"]) + mu*(iv.mpf(ball["sup_cloc_ub"]) + iv.mpf(7)/200)
    # B_true^dagger = 2(D_true+gamma)-B_true. The extra multiplier
    # costs at most 2 delta + 2 mu ||W||^2, with ||W||^2 <= 2.
    err += 2*delta + 4*mu
    require(mu.b < iv.mpf("2e-12") and 0 <= err.a <= err.b < iv.mpf("2e-10")
            and k.a > iv.mpf("0.999999999"), "shifted transport")
    return w, k, mu, err


def remainder(norms, radius, tr):
    """Bound ||W (p R F - F)|| for R either true transport resolvent."""
    w, k, mu, err = tr
    once = (mu*norms["BF"] + err*norms["F"])/(k*w)
    twice = ((1+mu)*norms["iWB2F"] + err*norms["BF"]/w)/k
    return once + (norms["WBF"] + twice)/radius


def woodbury(x, y, yx, tr, knorm, phi):
    r = 23
    w, k, mu, err = tr
    require(0 < phi.b < 1, "Woodbury exterior")
    rx = (x["WF"] + remainder(x, r, tr))/(r*w*(1-phi))
    yr = (y["F"] + remainder(y, r, tr)/w)/r
    ax = (1+mu)*x["BF"] + err*x["F"]
    direct = (yx + yr*ax)/r
    feedback = yr*knorm*rx
    q = direct + feedback
    require(q.b < 1, "Woodbury matrix contraction")
    # R_def = R0 + R0 Kdef R_def. The same bound holds on the full
    # exterior, so scaling the rank-two term to zero closes the outer arc.
    # For every f, ||R_un f|| <= a ||W R0 f|| + b ||Y^T R0 f||.
    b = rx/(1-q)
    a = (1 + b*yr*knorm)/(w*(1-phi))
    resolvent = a/(k*w) + b*yr
    tail = (a + b*y["iWF"])**2/(2*k)
    return {"radius": r, "phi_ub": upper(phi), "R_def_X_ub": upper(rx),
            "Yt_R0_ub": upper(yr), "Yt_R0_X_ub": upper(direct),
            "Yt_R_def_X_ub": upper(q), "original_resolvent_ub": upper(resolvent),
            "two_sided_integral_ub": upper(tail), "beta": "0.03"}


def energy_tail(x, y, tr, phi):
    w, k, _, _ = tr
    r = 100
    theta = phi + (x["WF"] + remainder(x, r, tr))*y["iWF"]/r
    require(0 < theta.b < 1, "energy tail contraction")
    return {"min_abs_t": r, "beta": "0.03", "phi_ub": upper(phi),
            "original_weighted_T_ub": upper(theta),
            "two_sided_integral_ub": upper(1/(2*k*w**2*(1-theta)**2))}


def derive():
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    old = (mp.dps, iv.dps)
    try:
        mp.dps, iv.dps = 70, 50
        raw = SOURCE.read_bytes()
        stage = json.loads(raw)
        cross = json.loads(SOURCE.with_name("check_part2_unconditional.json").read_bytes())
        require_scope(stage)
        require_scope(cross)
        require(cross["check_verdict"] == "CHECK_PASS_6_OF_6"
                and cross["hashes"][SOURCE.name] == hashlib.sha256(raw).hexdigest(),
                "Stage B source differs from the checked archive")
        require(stage["tier"] == "interval_cap" and same_json(stage["contour_summary"]["winding_count"], 0)
                and stage["verdict"] == VERDICT
                and all(v6_stage_a_pins(stage).values()), "degree-24 prerequisites")
        for src in (aib.A025_CERT_PATH, aib.A025_PROF_PATH):
            require(stage["input_hashes"][src.name] == aib.sha256_file(src), "profile provenance")
        cap = json.loads(aib.A025_CERT_PATH.read_bytes())
        ref = joined.build_localized_c3_zref(cap)
        profile = joined.build_ivp_from_zref(cap, ref, aib.sha256_file(aib.A025_CERT_PATH),
                                             aib.sha256_file(aib.A025_PROF_PATH), dps=50)
        global_bounds = aib.certify_global_profile_bounds_iv(profile, n_sub=160)
        ball = stage["ball_perturbation_lr"]
        tr = transport(ball)
        w, k, _, _ = tr
        require(iv.mpf(global_bounds["gap0_lb"]) > w**2 and global_bounds["D2_inf_ub"] <= 2
                and global_bounds["dD2_dtau_inf_ub"] <= 100, "weight envelope")
        system = frozen_system(stage["deflation"])
        cells = interior_boxes(profile, system)
        x, y = moments(cells, False), moments(cells, True)
        yx = pairing(system)
        knorm = iv.mpf(ball["kappa_K_ub"]) + ball["delta_K_op_ub"]
        require(0 < knorm.a <= knorm.b < iv.mpf("3.956"), "deflated kernel")
        outer = aib.certify_outer_bound_piece1_plancherel_iv(
            global_bounds, stage["piece1_outer_half_plane"], dps=50, ball=ball)
        def phi(radius):
            return iv.mpf(outer["eval_Phi_W"](radius)[0])
        return {
            "spectral_scope": spectral_scope(),
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "scope": "deflated half-plane, original exterior and two-sided energy tail",
            "gamma": "0.035",
            "deflated": contour(stage["piece2_continuum_tail"], phi(CUT), k*w**2),
            "gaussian_norms_ub": {
                "X": {key: upper(val) for key, val in x.items()},
                "Y": {key: upper(val) for key, val in y.items()}, "Yt_X": upper(yx)},
            "woodbury": woodbury(x, y, yx, tr, knorm, phi(23)),
            "energy_tail": energy_tail(x, y, tr, phi(100)),
        }
    finally:
        mp.dps, iv.dps = old


def same_json(left, right):
    """Compare records without treating true, 1 and 1.0 as interchangeable."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def verify():
    result = derive()
    require(same_json(json.loads(RESULT.read_bytes()), result), "Stage B resolvent replay mismatch")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="print recomputed certificate as JSON")
    if parser.parse_args().emit:
        print(json.dumps(derive(), indent=2, sort_keys=True, allow_nan=False))
    else:
        verify()
        print("Stage B resolvent bounds verified.")
