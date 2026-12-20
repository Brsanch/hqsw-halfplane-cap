"""Recompute the weighted K2 inequality and the fixed-coordinate transfer.

The default check rebuilds the real cell cover, both positive matrix products
and the profile-ball calculation using the archived velocity defects. --full
also reconstructs those defects (several hours). Neither mode recomputes the
Legendre quadrature or the determinant contour.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import json
import math

import numpy as np
from mpmath import iv, mp

import analytic_iv_bounds as aib
from check_part2_unconditional_morse0 import check_k2
from certify_part2_lyapunov_riesz import compute_iv_profile_ball_bounds
from part2_collars import collars
from part2_node_bounds import joined_mesh
from part2_real_boxes import Box, interior_boxes, sum_up, up
from part2_stageb_resolvent import SOURCE, frozen_system
import part2_zref_deltas as joined
from spectral_scope import VERDICT, require_scope


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive_blocks(cells, rows, cols):
    """Enclose cell norms directly, without a normalized comparison table."""
    x = cells["x"][rows, None]
    y = cells["x"][None, cols]
    dx = abs(x-y)
    adjacent = np.abs(rows[:, None] - cols[None, :]) <= 1
    require(np.all(adjacent | (dx.l > 0)), "nonadjacent overlapping cells")
    mass = cells["dt"][rows, None] * cells["dt"][None, cols]
    vmin = np.minimum(cells["v"].l[rows, None], cells["v"].l[None, cols])
    require(np.all(vmin > 0), "nonpositive speed")
    # The step from block estimates to a matrix uses the *upper* time
    # measures with positive exponents 1/2 off or 1/4 near the diagonal.
    pair = (8 * mass.sqrt() / Box(vmin)).sqrt()
    away = (mass / Box.where(adjacent, 1, dx)).sqrt()
    root = (x+y).sqrt()
    factor = 2 * Box(np.minimum(x.h, y.h)) / (root * (root + dx.sqrt()))
    scale = np.minimum(1., factor.valid().h)
    coeff = abs(cells["al"][rows, None]) * abs(cells["be"][None, cols])
    return (coeff * scale * Box.where(adjacent, pair, away)).valid().h


def check_gram(cells, record, chunk=64):
    """Form the two sums one block row/column at a time, without BLAS."""
    n = len(cells["dt"].h)
    ids = np.arange(n)
    vector = np.array(record["weight"], dtype=float)
    image = np.array(record["gram_upper"], dtype=float)
    require(vector.shape == image.shape == (n,) and np.all(np.isfinite(vector))
            and np.all(vector > 0) and np.all(np.isfinite(image)), "invalid Gram data")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        for transpose in (False, True):
            result = np.empty(n)
            for start in range(0, n, chunk):
                part = ids[start:start+chunk]
                if transpose:
                    table = positive_blocks(cells, ids, part).T
                else:
                    table = positive_blocks(cells, part, ids)
                result[part] = sum_up(up(table * vector), axis=1)
            vector = result
    require(np.all(vector <= image), "understated Gram image")


def check_arithmetic(stage):
    """Check all displayed ceilings and the resolvent identity in exact rationals."""
    p = stage["piece1_outer_half_plane"]
    b = stage["ball_perturbation_lr"]
    defects = stage["reference_deltas_iv"]
    require(check_k2(p), "weighted K2 bound")
    require((defects["dps"], defects["X_T"], defects["q0"], defects["y_c_pow"],
             defects["n_cheb_subs"]) == (30, 100, "0.39", 124, 310), "defect domain")
    for key, bound in {
        "D0_ox": "3.323e-13", "D1": "1.013e-11", "D1_0": "9.713e-15",
        "D1d_05": "9.212e-11", "D1d_10": "8.373e-10", "D1d_15": "7.610e-9",
        "D2_near_x34": "4.015e-8", "D2_mid": "1.939e-9", "D2_far_w": "2.044e-8"
    }.items():
        require(type(defects[key]) is float and 0 < F(defects[key]) <= F(bound), key)
    for key, bound in {
        "delta_join_l1_ub": "6.837e-16", "r_ref_ub": "3.784e-15",
        "dv_over_v_ub": "1.744e-12", "d_D2_ub": "4.038e-11",
        "delta_c_tot_ub": "5.360e-11", "sup_cloc_ub": "6.009"
    }.items():
        require(type(b[key]) is float and 0 < F(b[key]) <= F(bound), key)
    parts = b["dK_parts_ub"]
    limits = ("1.262e-7", "3.719e-11", "3.688e-8", "1.031e-6")
    require(len(parts) == 4 and all(0 < F(v) <= F(w) for v, w in zip(parts, limits)),
            "kernel components")
    dk, dc, mu = map(F, (b["delta_K_op_ub"], b["delta_c_tot_ub"], b["dv_over_v_ub"]))
    require(sum(map(F, parts)) <= dk <= F("1.194e-6"), "kernel difference")
    sm, k2 = map(F, (p["integrals"]["sm"], p["integrals"]["K2"]))
    k = F(b["kappa_K_ub"])
    require(0 < sm <= F("3.289819") and sm+k2 <= k <= F("3.952540"), "whole-line norm")
    gamma = F(7, 200)
    g = F(b["gamma0_min_lb"])
    gap = F(b["gap0_min_lb"])
    d = F(b["d_D2_ub"])
    require(F("0.16194896") <= F(p["gamma0_lb"]) and
            F("0.161948") <= g <= F(p["gamma0_lb"])-d and
            F("0.126948") <= gap <= F(p["gap0_lb"])-d and
            F(p["gap0_lb"]) <= F(p["gamma0_lb"])-gamma and
            F(b["rho_star_ub"])*gap >= 1, "transport gap")
    rho = 1/(g-gamma)
    # Round sqrt(20^2+gamma^2) above on a grid of step 10^-20.
    q = (400+gamma**2)*10**40
    r = F(math.isqrt(q.numerator//q.denominator)+1, 10**20)
    for z, name in ((gamma, "eps_prof_at_0"), (r, "eps_prof_at_Rc_star")):
        eps = rho*(dk + mu*k + (dc+mu*(z+F(b["sup_cloc_ub"])))*rho*k)
        require(eps <= F(b[name]) <= F("9.43e-6"), name)


def replay(cap, stage, full=False):
    """Use the production precisions, while verifying the positive sums separately."""
    require_scope(stage)
    require(stage["verdict"] == VERDICT, "wrong arithmetic status")
    check_arithmetic(stage)
    ref = joined.build_localized_c3_zref(cap)
    j = stage["z_ref_c3_join"]
    require(j["m_join"] == list(ref["m_list"]) and j["m_L"] == ref["m_L"]
            and j["delta_join_l1_by_panel"] == list(ref["l1_by_panel_ub"])
            and j["delta_join_l1_ub"] == ref["delta_join_l1_ub"], "reference join")
    profile = joined.build_ivp_from_zref(cap, ref, dps=40)
    mp.dps, iv.dps = 55, 40
    gb = aib.certify_global_profile_bounds_iv(profile, n_sub=120)
    p = stage["piece1_outer_half_plane"]
    require(all(p[name] == gb[name] for name in ("gamma0_lb","gap0_lb","a_W0_ub","a_W0sq_ub"))
            and F(gb["D2_inf_ub"]) <= F("1.40")
            and F(gb["dD2_dtau_inf_ub"]) <= F("5.76"), "reference transport")
    defects = stage["reference_deltas_iv"]
    if full:
        actual = joined.certify_reference_deltas_iv(ref, profile, dps=30)
        fields = {k: v for k, v in actual.items() if not k.endswith("_str") and k != "elapsed_sec"}
        require(fields == {k: v for k, v in defects.items() if k != "elapsed_sec"},
                "velocity defects differ from reconstruction")
    ball = compute_iv_profile_ball_bounds(dict(cap=cap, ivp=profile, gb=gb, deltas=defects))
    archived = stage["ball_perturbation_lr"]
    for key in ("r_lo_ub", "delta_join_l1_ub", "r_ref_ub", "min_V_bar_lb", "dK_parts_ub",
                "delta_K_op_ub", "d_D2_ub", "delta_c_tot_ub", "sup_cloc_ub", "dv_over_v_ub"):
        require(archived[key] == ball[key], "profile transfer mismatch in " + key)
    require(all(j[k] == ball[k] for k in ("r_lo_ub", "r_ref_ub")), "reference radius")
    iv.dps = 50
    system = frozen_system(stage["deflation"])
    mesh = stage["piece2_continuum_tail"]["mesh_segments"]
    breaks = np.unique(np.concatenate([np.linspace(a,b,n+1) for a,b,n in mesh]))
    require(len(breaks) == 70 and breaks[0] == -46 and breaks[-1] == 22, "mesh")
    system["mesh_iv"] = joined_mesh(profile, breaks)
    cells = interior_boxes(profile, system)
    bounds = collars(profile, cells, gb, system)
    require(bounds["operator"] <= p["collars"]["operator"] and
            F(p["collars"]["operator"]) <= F("8.486e-6"), "collar allowance")
    check_gram(cells, p["K2_comparison"])


def verify(full=False):
    old = mp.dps, iv.dps
    try:
        stage = json.loads(SOURCE.read_bytes())
        for name in (aib.A025_CERT_PATH, aib.A025_PROF_PATH):
            require(stage["input_hashes"][name.name] == aib.sha256_file(name), "profile provenance")
        replay(json.loads(aib.A025_CERT_PATH.read_bytes()), stage, full=full)
    finally:
        mp.dps, iv.dps = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also regenerate the spatial defects")
    args = parser.parse_args()
    verify(full=args.full)
    source = "reconstructed" if args.full else "archived"
    print(f"Weighted K2 Gram bounds and reference transfer verified ({source} velocity defects).")
