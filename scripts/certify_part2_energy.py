"""Stage B individual projections and energy. Replay the archived adjoint
bounds by default. Use --full to reconstruct the new spatial estimates.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from spectral_scope import require_scope, spectral_scope
from pathlib import Path

from mpmath import iv, mp
import analytic_iv_bounds as aib
import certify_part2_winding as cw
import part2_adjoint as adj
import part3_stageb_check as p3
import part2_stageb_resolvent as sr
from part2_stageb_resolvent import require, upper

ARCHIVE = sr.ROOT / "certs/part2_stageb_energy.json"
KEYS = ("first", "second", "first_error", "second_error")
Q = iv.mpf


def adjoint_lines(rows):
    require(len(rows) == len(adj.BANDS), "incomplete adjoint cover")
    for row, (a, b, k) in zip(rows, adj.BANDS, strict=True):
        require(sr.same_json([row["left"], row["right"], row["order"]], [a, b, k]),
                "adjoint interval")
        require(
            all(isinstance(row[key], str) and 0 < Fraction(row[key]) < 100 for key in KEYS),
            "invalid adjoint norm",
        )
    require(adj.BANDS[:2] == ((0, None, 1), (1, None, 1)), "adjoint poles")
    return rows


def dual(row, M):
    # Transpose, without conjugating the frequency. The same transport
    # perturbation works for the adjoint on the fixed physical space.
    a, b, r, s = (Q(row[k]) for k in KEYS)
    z = Q(row["left"] if row["right"] is None else row["right"] + 0.5)

    def column(u, e):
        transport = (z + Q("3.956")) * u + Q("8.566") + e
        return u + M * (e + Q("2e-12") * transport + Q("1.201e-6") * u)

    return column(a, r), column(b, s)


def segments(stage, winding):
    """Common refinement, retaining the full endpoints and inflow in M."""
    src = stage["piece2_continuum_tail"]
    nodes = src["vert_nodes_table"]
    gamma = Q(7) / 200
    kw2 = Q(".356") ** 2 * Q(".999999999")
    points = {float(t) for t in cw.ENDS}
    points.update(float(t["t"]) for t in nodes if t["t"] <= sr.CUT)
    for a, b, _ in adj.BANDS[2:]:
        points.update([a, b])
    grid = sorted(points)
    require(grid[0] == 0 and grid[-1] == 23, "frequency range")
    for a, b in zip(grid, grid[1:]):
        M = Q("240.26")
        if a < sr.CUT:
            i, v = next(
                (i, v)
                for i, v in enumerate(src["vert_segments_table"])
                if v["ta"] <= a < b <= v["tb"]
            )
            M = sr.schur(v, nodes[i], nodes[i + 1]) / kw2
        row = next(r for r in winding["segments"] if r["left"] <= a < b <= r["right"])
        u, r, e, d = (Q(row[k]) for k in cw.FIELDS)
        ref = r + Q("1.021") * e
        transport = (iv.sqrt(gamma**2 + Q(b) ** 2) + Q("3.956")) * u + Q("1.021") + ref
        residual = ref + Q("2e-12") * transport + Q("1.201e-6") * u
        x = u + M * residual
        # Four equal subintervals for scalar integration only.
        for i in range(4):
            h = (Q(b) - a) / 4
            yield Q(a) + i * h, Q(a) + (i + 1) * h, h, M, x, residual, e, d, a, b


def vertical(stage, winding, rows):
    gamma = Q(7) / 200
    energy = Q(0)
    integrals = [[Q(0), Q(0)] for _ in range(2)]
    pieces = 0
    multiplier = 0.0
    for a, b, h, M, x, r, e, d, left, right in segments(stage, winding):
        pieces += 1

        def low(c):
            return iv.sqrt(c**2 + a**2)

        def high(c):
            return iv.sqrt(c**2 + b**2)

        pole, other, half = high(gamma), high(1 + gamma), high(0.5 - gamma)
        numerator = iv.sqrt(pole**2 + 1 + other**2)
        inv = half * numerator / (low(gamma) * low(1 + gamma))
        if left < 1.5:
            row = next(q for q in rows[2:] if q["left"] <= left < right <= q["right"])
            first, second = dual(row, M)
            y = iv.sqrt(first**2 + second**2)
            model_dual = half * iv.sqrt((pole * first + second) ** 2 + (other * second) ** 2)
            model_dual /= low(gamma) * low(1 + gamma)
        else:
            y = Q("8.566") * M

        mu = inv * (d / low(0.5 - gamma) + e + y * r)
        require(0 <= mu.a and mu.b < 1, "matrix correction")
        if left < 1.5:
            energy += h * (M + x * model_dual / (1 - mu)) ** 2 / iv.pi
        else:
            # At high frequencies use a multiplier of ||W R_0 h||,
            # then integrate the squared transport norm just once.
            scale = M * Q(".356") if left < sr.CUT else Q(86)
            mult = scale * (1 + x * inv * Q("8.566") / (1 - mu))
            multiplier = max(multiplier, aib.fl_up(mult))
        # Damped Poisson integrals for the leading term and the error.
        for j, (lead, err) in enumerate(integrals):
            p = j + gamma
            w = 2 * p * h / ((p * p + a * a) * iv.pi) * (p + 6) ** 2 / (36 + a * a)
            integrals[j] = [lead + w * half * x, err + w * x * numerator * mu / (1 - mu)]
    return pieces, energy, integrals, multiplier


def projections(rows, integrals):
    results = []
    for j, (lead, err) in enumerate(integrals):
        # |t|>=23. Theorem 4.7 gives |t| ||R_d X|| <= 23*0.455.
        p = j + Q(7) / 200
        tail = 2 * p * (p + 6) ** 2 / (iv.pi * 3 * 23**3)
        lead += tail * 11
        err += tail * 110
        a, b = dual(rows[j], Q("240.26"))
        size = iv.sqrt(2) * b if j == 0 else a + b
        proj = lead * size + (j + 0.5) * err * iv.sqrt(a * a + b * b)
        results.append(
            {
                "leading_ub": upper(lead),
                "error_ub": upper(err),
                "dual_first_ub": upper(a),
                "dual_second_ub": upper(b),
                "projection_ub": upper(proj),
            }
        )
    return results


def energy_bounds(integral, projs, exterior):
    """Poisson transfer. Only the radius-23 exterior integral is added."""
    gamma, beta = Q(7) / 200, Q(3) / 100
    delta = gamma - beta
    spill = 383**2 * delta * (1 + iv.log(46 / delta)) / iv.pi
    finite = iv.sqrt(integral + spill)
    for j, row in enumerate(projs):
        a, b = j + beta, j + gamma + delta
        finite += Q(row["projection_ub"]) * iv.sqrt(1 / (2 * a) + 1 / (2 * b) - 2 / (a + b))
    wb = exterior["woodbury"]
    require(
        wb["radius"] == 23
        and wb["beta"] == "0.03"
        and 0 < Fraction(wb["two_sided_integral_ub"]) <= 19238
        and 0 < Fraction(wb["original_resolvent_ub"]) <= 383
        and 0 < Fraction(wb["R_def_X_ub"]) <= Fraction(".455")
        and 0 < Fraction(wb["Yt_R_def_X_ub"]) <= Fraction(".88587"),
        "exterior",
    )
    tail = Q(wb["two_sided_integral_ub"])
    return {
        "boundary_band_ub": upper(integral),
        "poisson_spill_ub": upper(spill),
        "finite_ub": upper(finite**2),
        "stable_finite_ub": upper(integral + spill),
        "tail_from": 23,
        "tail_ub": wb["two_sided_integral_ub"],
        "whole_line_ub": upper(finite**2 + tail),
        "C_P_ub": upper(integral + spill + tail),
    }


def derive(stage, winding, exterior, rows):
    require(
        winding["original_count"] == 2
        and winding["gamma"] == "0.035"
        and winding["radius"] == 23,
        "Stage B count",
    )
    count, energy, integ, multiplier = vertical(stage, winding, adjoint_lines(rows))
    low_band = upper(energy)
    energy += Q(multiplier) ** 2 / (2 * Q(".999999999"))
    projs = projections(rows, integ)
    data = energy_bounds(energy, projs, exterior)
    lower = Q(".033")
    require(
        2 * lower * (Q("2.001") + Q("3.956") + Q("1.021") * Q("8.566") + Q(".03")) < 1,
        "lower energy bound",
    )
    require(
        Fraction(exterior["deflated"]["exterior_phi_ub"]) <= Fraction(".96716")
        and 86 * Q(".356") * (1 - Q(".96716")) > 1,
        "weighted high band",
    )
    files = [sr.SOURCE, sr.RESULT, cw.ARCHIVE, aib.A025_CERT_PATH, aib.A025_PROF_PATH]
    scripts = [
        "certify_part2_energy",
        "part2_adjoint",
        "part3_stageb_check",
        "part2_node_bounds",
        "part2_real_boxes",
        "part2_collars",
        "part2_zref_deltas",
        "analytic_iv_bounds",
        "hqsw_interval",
        "part3_c4_ball_5panel_iv",
        "certify_part3_nonlinear_blowup",
    ]
    files.extend(sr.ROOT / "scripts" / (k + ".py") for k in scripts)
    return {
        "spectral_scope": spectral_scope(),
        "input_hashes": {p.name: aib.sha256_file(p) for p in files},
        "adjoint": rows,
        "gamma": "0.035",
        "beta": "0.03",
        "upper_subintervals": count,
        "log_mesh": [adj.LEFT, adj.RIGHT, adj.H],
        "kernel_order": adj.ORDER,
        "low_band_ub": low_band,
        "high_multiplier_ub": upper(multiplier),
        "projections": projs,
        "energy": dict(data, c_P_lb="0.033"),
        "part3_compatibility": p3.margins(projs, data, lower),
    }


def reconstruct(stage):
    cap = json.loads(aib.A025_CERT_PATH.read_bytes())
    ref = sr.joined.build_localized_c3_zref(cap)
    profile = sr.joined.build_ivp_from_zref(
        cap, ref, aib.sha256_file(aib.A025_CERT_PATH), aib.sha256_file(aib.A025_PROF_PATH), dps=70
    )
    return adj.reconstruct(profile, sr.frozen_system(stage["deflation"]))


def check_trials(rows, computed):
    for row, values in zip(adjoint_lines(rows), computed, strict=True):
        for k, v in zip(KEYS, values, strict=True):
            require(
                0 <= Fraction(v) <= Fraction(row[k]), f"insufficient adjoint {k} at {row['left']}"
            )


def verify(exterior, winding, *, full=False, emit=False):
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    old = mp.dps, iv.dps
    try:
        mp.dps, iv.dps = 100, 80
        stage = json.loads(sr.SOURCE.read_bytes())
        cw.prerequisites(stage, exterior)
        require_scope(winding)
        if full or emit:
            computed = list(reconstruct(stage))
            p3.check_inputs()
        if emit:
            rows = []
            for (a, b, k), values in zip(adj.BANDS, computed, strict=True):
                norms = {key: upper(Q(v) * Q("1.1")) for key, v in zip(KEYS, values, strict=True)}
                rows.append(dict(left=a, right=b, order=k, **norms))
            check_trials(rows, computed)
            return derive(stage, winding, exterior, rows)
        cert = json.loads(ARCHIVE.read_bytes())
        require(
            sr.same_json(cert, derive(stage, winding, exterior, cert["adjoint"])),
            "energy replay mismatch",
        )
        if full:
            check_trials(cert["adjoint"], computed)
        return cert
    finally:
        mp.dps, iv.dps = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="regenerate adjoint and C4 inputs")
    parser.add_argument(
        "--emit", action="store_true", help="regenerate and print a new certificate"
    )
    options = parser.parse_args()
    exterior = sr.verify()
    cert = verify(exterior, cw.verify(exterior), full=options.full, emit=options.emit)
    if options.emit:
        print(json.dumps(cert, indent=2, sort_keys=True, allow_nan=False))
    else:
        mode = "adjoint and C4 reconstruction" if options.full else "scalar replay"
        print(f"Stage B energy verified ({mode}), stable upper bound {cert['energy']['C_P_ub']}")
