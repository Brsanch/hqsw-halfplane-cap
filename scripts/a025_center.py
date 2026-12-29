#!/usr/bin/env python3
"""
Exact certified Part-I centre z_bar for downstream Part-II consumers.

Use the center of the Part I ball, not the Newton seed. Refinement changes
the coefficients and the scalars. A radius around the refined center need
not contain the same points when applied to the original seed.

certified_center_strs(cap) returns the N_list-dependent coefficients and (p, lam0) of
z_bar_exact as EXACT decimal strings (a dyadic m * 2^e has a finite decimal expansion),
in the same layout as the seed's a_str / p_str / lam0_str fields.
"""
from __future__ import annotations


def _dyadic_to_exact_decimal(t) -> str:
    s, m, e = int(t[0]), int(t[1]), int(t[2])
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
    zb = cap["z_bar_exact"]
    n_coeff = sum(int(n) + 1 for n in cap["N_list"])
    if len(zb) != n_coeff + 2:
        raise AssertionError(f"z_bar_exact length {len(zb)} != {n_coeff} + 2")
    strs = [_dyadic_to_exact_decimal(t) for t in zb]
    return strs[:n_coeff], strs[n_coeff], strs[n_coeff + 1]
