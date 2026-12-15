"""Numerical compatibility only. No PDE or local existence conclusion.

Check the displayed Part III radii with the Stage B constants. The full
mode regenerates only the LR-independent profile and level-three inputs.
"""

from __future__ import annotations

import json
from mpmath import iv, mp
import analytic_iv_bounds as aib
from part2_stageb_resolvent import require, upper


def check_inputs():
    import certify_part3_nonlinear_blowup as p3

    old = mp.dps, iv.dps
    try:
        mp.dps, iv.dps = 55, 50
        w = iv.mpf(31) / 25
        cap = json.loads(aib.A025_CERT_PATH.read_bytes())
        seed = json.loads(aib.A025_PROF_PATH.read_bytes())
        c = p3.certify_profile_c4_and_d3_5panel_iv(cap, seed, w)
        nl = p3.compute_analytic_nonlinear_constants_iv(c, w)
        require(c["n_eta1_pp"].a > 0 and c["n_eta0_pp"].a > 0, "mode normalization")
        inverse = iv.sqrt(
            (c["tct_ball"] ** 2 + c["tcl_ball"] ** 2) / c["n_eta1_pp"] ** 2
            + iv.mpf("1.25") / c["n_eta0_pp"] ** 2
        )
        require(inverse.b < 2 and -1 in c["tct_ball"] - c["tcl_ball"] / 2, "modulation matrix")
        subtotal = (
            1 + c["n_th2_w2_ub"] + c["n_xth1_pp_w2_ub"] + c["n_th3_w3_ub"] + c["n_xth1_ppp_w3_ub"]
        )
        require(
            subtotal.b < 1700 and (subtotal + c["n_th4_w4_ub"]).b < 11000,
            "scaling and IFT constants",
        )
        base = (
            (iv.mpf("4.5") + w) * nl["C_U1_inf"]
            + 3 * nl["C_w1_U2_inf"]
            + nl["C_U3_nl_near"]
            + nl["C_U3_nl_far"]
        )
        require(
            base.b < 10000
            and nl["gamma_3_eff_lb"].a > iv.mpf(".32")
            and nl["C_N2_max"].b < 160
            and nl["C_32_lin"].b < 865000,
            "IBP constants",
        )
    finally:
        mp.dps, iv.dps = old


def margins(projs, energy, lower):
    q = iv.mpf
    psi = sum(q(row["projection_ub"]) for row in projs)
    cp = q(energy["C_P_ub"])
    boot, ra, init = map(q, ("1.07818e-28", "1.47851e-35", "4.36323e-38"))
    kappa = q("2e-13")
    mod = 2 * iv.sqrt(2) * 2 * psi * 160
    r2 = (1 + psi) * (160 + 2 * mod)
    n3 = 10000 + mod * (1700 + q("6.74"))
    scale = 1 / iv.sqrt(lower) + 1 / iv.sqrt(kappa)
    cubic = 2 * cp * r2 * scale**2 / iv.sqrt(lower) + 2 * kappa * n3 * scale**3
    small = scale * boot
    jac, lip = 4 * psi, 8 * psi * 11000
    checks = {
        "square_completion": kappa * 865000**2 / (2 * (q(".32") - q(".0225"))),
        "bootstrap": cubic * boot / q(".015"),
        "smallness": 2 * small,
        "modulation_inverse": 2 * 2 * 2 * iv.sqrt(2) * psi * small,
        "modulation_integral": 4 * mod * small**2 / q(".03"),
        "self_map": 2 * (psi * init + jac * init * ra + lip * ra**2 / 2) / ra,
        "contraction": 2 * 2 * (jac * init + lip * ra),
        "scaling": iv.exp(q("5.74") * iv.sqrt(2) * ra) / q("1.01"),
        "initial_energy": iv.sqrt(cp + kappa) * (2 * init + 6800 * ra) / boot,
    }
    ratios = {k: upper(v) for k, v in checks.items()}
    require(
        all(v.a > 0 and q(ratios[k]).b < 1 for k, v in checks.items()), "Part III numerical test"
    )
    return {
        "scope": "scalar inequalities only, subject to the Part III analytic estimates",
        "delta_init": "4.36323e-38",
        "r_a": "1.47851e-35",
        "delta_boot": "1.07818e-28",
        "kappa": "2e-13",
        "ratios_to_threshold_ub": ratios,
    }
