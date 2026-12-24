"""Part III at the true profile. Check the scalar bounds with exact fractions.

The analytic local existence and continuation proof is in Proposition 5.5.

The CLI first checks the archived degree-24 inputs. The upstream --full
commands for the winding and energy witnesses are separate and optional.
"""

import argparse
from fractions import Fraction as F
import hashlib
import json
from spectral_scope import require_scope, spectral_scope
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "certs"
PROFILE = CERT / "a025_multipanel_cap.json"
ENERGY = CERT / "part2_stageb_energy.json"
ARCHIVE = CERT / "part3_stageb.json"
WEIGHT = F(31, 25)


def require(ok, name):
    if not ok:
        raise ValueError(name)


def dyadic(row):
    sign, mantissa, exponent = row[:3]
    return (-1) ** sign * mantissa * F(2) ** exponent


def inputs(cap, energy):
    require(cap["verdict"] == "CERTIFIED_NK_CAP_PASS", "pointwise certificate")
    require(cap["N_list"] == [64, 32, 32, 48, 48], "panels")
    a = list(map(dyadic, cap["z_bar_exact"]))
    panels = []
    for n, bound in zip(cap["N_list"], ("1.01", "1.01", ".89", ".501", ".83"), strict=True):
        require(sum(map(abs, a[: n + 1])) + F("3.10e-15") <= F(bound), "panel l1 norm")
        panels.append(bound)
        a = a[n + 1 :]
    require(len(a) == 2, "profile dimension")
    for key, lower, upper in (
        ("p", ".75", "1"),
        ("tilde_c_theta", ".323", ".324"),
        ("tilde_c_l", "2.64", "2.65"),
        ("lam0", "3.13", "3.13587"),
    ):
        lo, hi = map(dyadic, cap["certified_parameters"][key]["exact_iv"])
        require(F(lower) < lo <= hi < F(upper), key)
    require(energy["beta"] == "0.03" and energy["gamma"] == "0.035", "shifts")
    p0, p1 = (F(p["projection_ub"]) for p in energy["projections"])
    require(1 <= p0 <= F("23.933") and 1 <= p1 <= F("17.444") and p0 + p1 < 42, "projections")
    data = energy["energy"]
    require(F(".033") <= F(data["c_P_lb"]) <= F(data["C_P_ub"]) <= 64047, "stable energy")
    return panels


def profile():
    # Theorem 4.7: -D_2 >= gamma + k w^2. Log convexity of Gamma
    # bounds |b_* C_hp| by sqrt(6) b_* / pi.
    b, t, ell = WEIGHT, F(".323"), F("2.65")
    k, d, m = F(".8"), F(".1617"), F(".32")
    require(6 * (F(".324") * F("3.13587")) ** 2 < (F("3.14") * k) ** 2, "kernel")
    require(F(".035") + F(".999999999") * F(".356") ** 2 >= d, "D2")
    require(2 * (t + d) / 3 >= m, "v/x")
    require((5 * d + 2 * t) / 3 - (1 - 2 * b / 3) * ell >= F(".025"), "D3")
    ratio = F(".324") / m
    first = F("1.04")
    require(ratio * F("1.01") <= first, "theta prime")
    for power, norm in zip((2, 2, 2, 17, 1), ("1.01", "1.01", ".89", ".501", ".83"), strict=True):
        require(power**3 * (ratio * F(norm)) ** 8 <= 2**8, "weighted theta prime")

    # Close S by a strict supersolution of the affine inequality.
    require((ell - t) * first * 16 / m <= 122, "outside 1/16")
    slope, source = k * first / (4 * m), k * first * 12 * 122 / (2 * m)
    require(0 < slope < 1 and source <= 6000 * (1 - slope), "origin contraction")
    require(k * (3000 + 12 * 122) <= 3600, "v''/x")
    require(max(F(257, 256) * 6000 / 16, 2 * 122, (ell - t) * 3 / m) <= 400, "theta second")
    require(2**11 <= 3**8 and 2**7 <= F("3.5") ** 4 and 12 + 4 * F("3.5") <= 26, "odd kernel")
    require(k * 400 * 26 * F("1.5") <= 13000, "velocity second")
    third = max(
        3 * (2 * ell * 6000 + 3600 * first) / m,
        3 * 16 * (2 * ell * 122 + 4 * k * 400 * first) / m,
        F("1.5") * (2 * ell * 400 + 13000 * 2) / m,
    )
    require(third <= 400000, "theta third")
    require(2 * k * max(12 * 400000, (36 + 12) * 400 + 45 * 400000) <= 50000000, "velocity third")
    fourth = (3 * ell * 400000 + 3 * 13000 * 400 + 50000000 * 2) / m
    require(fourth <= 400000000, "x theta fourth")
    return {
        "origin_slope_ub": str(slope),
        "theta2_over_x_near_ub": 6000,
        "D3_ub": "-0.025",
        "weighted_theta1_to_x_theta4_ub": [2, 400, 400000, 400000000],
        "weighted_v2_v3_ub": [13000, 50000000],
    }


def coupling():
    # Bounds on eta', W', W'', W''' and the mixed A H terms.
    p = WEIGHT - F(1, 2)
    require(2 * (2 + 1 / (p * p)) < 16, "Hardy")
    require(F(".8") * 2 * (4 + 2 / (p - F(".5"))) <= 20, "W prime")
    moment = 3 / (1 - p) + 4 * F("3.5")
    require(F(".8") * 3 * F("1.5") * moment <= 100, "W second sup")
    require(2**5 <= 3**4 and F("1.2") ** 4 >= 2, "weight powers")
    require(F(".8") * (16 + 6 + F("1.2") * moment) <= 50, "W second L2")
    require(F(4, 3) ** 9 < 2**4 and 16**2 * F(4, 3) <= 20**2, "cutoff near")
    require(15 * 2 * F("1.5") / (p - F(".5")) + 18 / (1 - p) <= 300, "cutoff far")
    require(2 * 20 * F("1e-5") <= F(".001"), "absorption")
    require(1 + 1 / F(".02") < 8**2, "profile L2 weight")
    cross = (
        3 * 13000
        + 4 * 50000000
        + 3 * 50 * 400
        + 3 * 20 * 8 * 400000
        + 20 * 8 * 400000000
        + 2 * 300 * 10**5
    )
    require(cross <= 10**11, "level three coupling")
    require(2 * 20 + 100 <= 150 and 20 <= 150, "quadratic")
    require(6 * 20 + 3 * 100 + 2 * (10 + 600) <= 2000, "cubic pairing")
    return {
        "linear_cross_ub": 10**11,
        "effective_gap_lb": ".024",
        "quadratic_ub": 150,
        "cubic_unmodulated_ub": 2000,
    }


def closure(init=F("3e-29"), radius=F("1e-26"), boot=F("1e-23"), kappa=F("1e-26")):
    require(0 < init < radius < F("1e-3") and boot > 0 and kappa == F("1e-26"), "radii")
    # Unit symmetry coordinates and Cauchy-Schwarz in the stable energy.
    psi, ps, inverse, mod = 42, 43, 4, 80000
    require(
        2 * ((F(".324") ** 2 + F("2.65") ** 2) / F("2.3") ** 2 + 5) < inverse**2, "trace inverse"
    )
    require(3 * inverse * psi * 150 <= mod, "modulation rate")
    require(36 * F(".033") >= 1 and 254**2 >= 64047, "norm conversion")
    require(kappa * 10**22 <= 2 * (F(".024") - F(".0225")), "square completion")
    scale = 6 + 10**13
    small = scale * boot
    perturb = inverse * 3 * psi * small
    require(small < 1 and perturb < F("1e-7"), "matrix perturbation")
    require(ps * (150 + 3 * mod * small) < 6500, "stable residual")
    require(8 * (3 * 400000 + 400000000) < 4 * 10**9, "profile modulation")
    require(2000 + mod * (4 * 10**9 + 7 * small) <= 4 * 10**14, "third pairing")
    cubic = 2 * 254 * 6500 * 6 * scale + 2 * kappa * 4 * 10**14 * 6 * scale * 10**13
    require(cubic <= 21 * 10**19, "combined coefficient")
    margin = F(".015") - 21 * 10**19 * boot
    require(margin >= F(".0129"), "dissipation")
    integral = mod * 6 * scale * boot**2 / F(".03")
    require(integral < F("2e-26"), "integrated rates")

    # The second derivative in parameters is needed only at level two.
    require((1 - radius) ** (-12) < 2, "scaling")
    n2, n3, n4 = 8 * 400, 8 * 400000, 8 * 400000000
    lip = 10**12
    require(4 * psi * (2 * n2 + 4 * n3 + n4 + 7) <= lip, "Hessian")
    require(2 * (4 * n3 + n4) <= 10**10, "third shift")
    q = inverse * (4 * psi * init + lip * radius)
    image = inverse * psi * init / radius + q
    require(q <= F("5e-14") and image < F(".505"), "Newton map")
    a0 = ps * (2 * init + lip * radius**2 / 2)
    b0 = 2 * init + 10**10 * radius
    start = (254 * a0 + F("1e-13") * b0) / boot
    require(start <= F(".066"), "initial energy")
    return {
        "delta_init": str(init),
        "r_a": str(radius),
        "delta_boot": str(boot),
        "kappa": str(kappa),
        "C_mod": mod,
        "S": scale,
        "C_cubic": 21 * 10**19,
        "margin_lb": str(margin),
        "inverse_perturbation_ub": str(perturb),
        "integrated_rates_ub": str(integral),
        "contraction_ub": str(q),
        "image_ratio_ub": str(image),
        "initial_energy_sqrt_ratio_ub": str(start),
    }


def evolution(weight, bootstrap_h):
    """Check the two kernel integrals and the neighborhood for the rates.

    In the variable y = asinh(x), the fourth velocity derivative needs
    integrability of D^(-b) at infinity and t^(1/2-b) at zero.
    """
    tail = weight - 1
    origin = F(3, 2) - weight
    require(tail > 0 and origin > 0, "fourth derivative integrability")
    threshold = F("1e-4")
    inverse = 4 * 3 * 42 * threshold
    require(inverse < F(1, 2), "local modulation inverse")
    require(0 < bootstrap_h < threshold, "continuation threshold")
    return {
        "analytic_proof": "Proposition 5.5 (manuscript)",
        "weight": str(weight),
        "tail_margin": str(tail),
        "origin_margin": str(origin),
        "H_threshold": str(threshold),
        "local_inverse_perturbation_ub": str(inverse),
        "continuation_gap_lb": str(threshold - bootstrap_h),
    }


def derive(energy):
    require_scope(energy)
    paths = [
        PROFILE,
        ENERGY,
        CERT / "part2_stageb_resolvent.json",
        CERT / "part2_stageb_winding.json",
        Path(__file__),
    ]
    bounds = closure()
    return {
        "spectral_scope": spectral_scope(),
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "evolution": evolution(WEIGHT, bounds["S"] * F(bounds["delta_boot"])),
        "inputs": "Pointwise enclosure and degree-24 Theorems 4.7-4.9",
        "panel_l1_ub": inputs(json.loads(PROFILE.read_bytes()), energy),
        "profile": profile(),
        "coupling": coupling(),
        "closure": bounds,
    }


def verify(energy):
    result = derive(energy)
    # Numeric equality alone accepts bools and floats in integer fields.
    archived = json.loads(ARCHIVE.read_bytes())
    require(json.dumps(result, sort_keys=True, allow_nan=False) ==
            json.dumps(archived, sort_keys=True, allow_nan=False), "Part III replay mismatch")
    return result


if __name__ == "__main__":
    import certify_part2_energy as upstream

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", action="store_true", help="write reconstructed JSON to stdout")
    options = cli.parse_args()
    exterior = upstream.sr.verify()
    checked = upstream.verify(exterior, upstream.cw.verify(exterior))
    if options.emit:
        print(json.dumps(derive(checked), indent=2, sort_keys=True))
    else:
        verify(checked)
        print(
            "Stage B Part III scalar bounds rebuilt. See Proposition 5.5 for the evolution proof."
        )
