#!/usr/bin/env python3
"""
Exact certified Part-I centre z_bar for downstream Part-II consumers.

The Part-I CAP (certs/a025_multipanel_cap.json) certifies a unique zero z* of F in the
closed l^1 ball of radius r_lo about the exact dyadic centre z_bar_exact, which is one
continuum Newton step from the tracked seed scripts/step1_multipanel_newton50.json.
The seed itself is NOT the certified centre: ||z_bar - seed||_1 ~ 9.9e-10 > r_lo, so a
ball of radius r_lo about the seed need not contain z*. Downstream certificates that
propagate the ball B(z_bar, r_lo) must therefore evaluate the profile at z_bar_exact.

certified_center_strs(cap) returns the 229 Chebyshev coefficients and (p, lam0) of
z_bar_exact as EXACT decimal strings (a dyadic m * 2^e has a finite decimal expansion),
in the same layout as the seed's a_str / p_str / lam0_str fields.
"""
from __future__ import annotations

from check_q1_q4_a025 import validate_center


def _dyadic_to_exact_decimal(t) -> str:
    s, m, e = t
    if m < 0 or s not in (0, 1):
        raise ValueError(f"Invalid dyadic tuple: {t}")
    if m == 0:
        if s != 0 or e != 0:
            raise ValueError(f"Non-finite or non-canonical zero dyadic tuple: {t}")
        return "0"
    sign = "-" if s else ""
    if e >= 0:
        return sign + str(m << e)
    k = -e
    digits = str(m * (5 ** k)).rjust(k + 1, "0")
    int_part, frac_part = digits[:-k], digits[-k:].rstrip("0")
    return sign + int_part + ("." + frac_part if frac_part else "")


def certified_center_strs(cap: dict) -> tuple[list[str], str, str]:
    zb = validate_center(cap["z_bar_exact"])
    degrees = cap["N_list"]
    if degrees != [64, 32, 32, 48, 48] or any(type(n) is not int for n in degrees):
        raise ValueError("Unexpected certified panel degrees")
    n_coeff = sum(n + 1 for n in degrees)
    if len(zb) != n_coeff + 2:
        raise AssertionError(f"z_bar_exact length {len(zb)} != {n_coeff} + 2")
    strs = [_dyadic_to_exact_decimal(t) for t in zb]
    return strs[:n_coeff], strs[n_coeff], strs[n_coeff + 1]
