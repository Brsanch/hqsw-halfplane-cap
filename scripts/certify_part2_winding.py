"""Enclose the original Stage B spectral count by a two by two homotopy.

Use --full to reconstruct all trial functions and interval estimates.
Without --full only the archived scalar inequalities and inputs are checked.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from spectral_scope import require_scope, spectral_scope
import math
from pathlib import Path

import numpy as np
from mpmath import mp, iv

import analytic_iv_bounds as aib
import part2_stageb_resolvent as sr
import part2_winding_space as space
import part2_zref_deltas as joined
from part2_stageb_resolvent import require


ARCHIVE = sr.ROOT / "certs/part2_stageb_winding.json"
ENDS = np.array([0., .125, .25, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 15, 23])
FIELDS = ("trial", "reference_residual", "moment_error", "model_numerator")


def propose(ref, system, ends):
    """Solve overdetermined problems on a training grid, then interpolate.

    No sample, solution accuracy or interpolation error is trusted. The
    continuous checks act directly on the returned binary polynomials.
    """
    from scipy.linalg import lstsq
    from certify_part2_continuum_morse0 import make_a025_profile_evaluator
    from part2_zref_deltas import make_zref_float64_profile

    prof = make_zref_float64_profile(ref)
    evaluate = make_a025_profile_evaluator(prof)
    step = .205
    log_scale = (np.arange(560)-88)*step
    grid = np.arange(-23, log_scale[-1]+9, step/2)
    x = np.exp(grid)
    a = np.exp(log_scale)[None, :]
    s = x[:, None]/a
    t, p, q, r, v, vp, vpp = evaluate(x)
    tc, pref = prof["tct"], prof["pref"]
    n = v/x
    tau = np.log(t)/tc
    g = np.exp(-.5*((tau[:, None]-system["centers"])/1.5)**2)/np.sqrt(n[:, None])
    X = g @ system["C_u"] @ np.array([[1., 1.], [0., 1.]])
    Y = g @ system["C_v"] @ np.array([[1.5, 0.], [-.5, .5]])
    w = np.sqrt(x)*(1+x**2)**.62
    w = w[:, None]/(np.sqrt(a)*(1+a*a)**.62)
    b = 1/(1-1j*s)
    f = (b**4).imag
    df = (4*s)*(b**5).real
    k = np.sqrt(2)*np.pi*5/16
    knl = (vpp[:, None]*a*(b**3).real/3 - pref*p[:, None]*np.sqrt(a)*k*(b**3.5).imag
           + 2*pref*q[:, None]*a**1.5*k/2.5*(b**2.5).real
           + pref*r[:, None]*a**2.5*k/3.75*(b**1.5).imag)
    M = w*f
    P = Y.T @ M*(step/2)
    L = w*((tc-2*vp[:, None])*f-n[:, None]*df+knl) - X @ P

    def solve(tv):
        return lstsq((-.035+1j*tv)*M-L, X, cond=1.e-11, lapack_driver="gelsy",
                     check_finite=False, overwrite_a=True)[0]

    order = 12
    ang = np.pi*(np.arange(order)+.5)/order
    transform = np.cos(np.arange(order)[:, None]*ang)*(2./order)
    transform[0] /= 2
    trial = np.zeros((M.shape[1], len(ends)-1, order+1, 2), dtype=complex)
    for j, (left, right) in enumerate(zip(ends, ends[1:])):
        t = (left+right)*.5+(right-left)*.5*np.cos(ang)
        coef = transform @ np.array([solve(q).ravel() for q in t])
        trial[:, j, :-1] = coef.reshape(order, -1, 2).transpose(1, 0, 2)
    moment = (P @ trial.reshape(len(log_scale), -1)).reshape(2, *trial.shape[1:])
    return a.ravel(), trial, moment


def metadata():
    inputs = [sr.SOURCE, sr.RESULT, Path(sr.__file__), Path(space.__file__),
              Path(__file__), sr.ROOT / "scripts/certify_part2_continuum_morse0.py"]
    return {
        "spectral_scope": spectral_scope(),
        "input_hashes": {p.name: aib.sha256_file(p) for p in inputs},
        "gamma": "0.035", "radius": 23, "real_space_rule": space.ORDER,
        "x_powers_of_two": [-160, 248], "columns": 560, "trial_degree": 11,
        "model": "I - [[1.5,1],[0,0.5]]/(z+0.5)",
    }


def margin(left, right, data):
    """Return a bound for ||S-S0|| / sigma_min(S0) on one segment."""
    require(0 <= left < right <= 23, "invalid frequency range")
    require(all(isinstance(data[key], str) and 0 < Fraction(data[key]) < 1000
                for key in FIELDS), "invalid primitive")
    trial, residual, moment, model = (iv.mpf(data[k]) for k in FIELDS)
    a, b = iv.mpf(left), iv.mpf(right)
    gamma = iv.mpf(7)/200
    sqrt = iv.sqrt
    ref = residual + iv.mpf("1.021")*moment
    transport = (sqrt(gamma**2+b**2)+iv.mpf("3.956"))*trial + iv.mpf("1.021") + ref
    true = ref + iv.mpf("2e-12")*transport + (iv.mpf("2e-10")+iv.mpf("1.2e-6"))*trial
    error = (model/sqrt((.5-gamma)**2+a**2) + moment
             + iv.mpf("8.566")*iv.mpf("240.26")*true)
    lower = (sqrt((gamma**2+a**2)*((1+gamma)**2+a**2)) /
             sqrt(((.5-gamma)**2+b**2)*(gamma**2+(1+gamma)**2+1+2*b**2)))
    require(error.b < lower.a, "vertical Woodbury comparison does not close")
    return aib.fl_up(error/lower)


def summary(rows):
    require(len(rows) == len(ENDS)-1, "incomplete vertical contour")
    ratios = []
    for a, b, row in zip(ENDS, ENDS[1:], rows):
        require(sr.same_json([row["left"], row["right"]], [float(a), float(b)]),
                "wrong segment")
        ratios.append(margin(float(a), float(b), row))
    return {"max_relative_error_ub": sr.upper(max(ratios)),
            "worst_segment": ratios.index(max(ratios)), "original_count": 2}


def prerequisites(stage, bounds):
    require_scope(stage)
    require_scope(bounds)
    norms = bounds["gaussian_norms_ub"]
    arc = bounds["woodbury"]
    require(Fraction(norms["X"]["F"]) <= Fraction("1.021")
            and Fraction(norms["Y"]["F"]) <= Fraction("8.566")
            and bounds["gamma"] == "0.035"
            and Fraction(bounds["deflated"]["half_plane_resolvent_ub"]) <= Fraction("240.26")
            and arc["radius"] == 23 and 0 < Fraction(arc["Yt_R_def_X_ub"]) < 1,
            "Stage B resolvent or outer arc")
    ball = stage["ball_perturbation_lr"]
    sr.transport(ball)
    require(Fraction(ball["kappa_K_ub"]) <= Fraction("3.956")
            and Fraction(ball["delta_K_op_ub"]) <= Fraction("0.0000012"), "profile change")
    # Cauchy remainder and the two omitted rays per real primitive.
    # See the spatial verification lemma for the pointwise envelopes.
    require(1200 * 10**58 * Fraction(4, 15)**(2*space.ORDER) / (1-Fraction(4,15))
            + 10**28 * Fraction(1, 2**160)
            + 10**40 * Fraction(1, 2**416) < Fraction(1, 10**18),
            "insufficient quadrature allowance")
    require(space.LEFT == 2.**-160 and space.RIGHT == 2.**248 and space.ORDER == 80,
            "spatial quadrature hypotheses")


def reconstruct(stage):
    cap = json.loads(aib.A025_CERT_PATH.read_bytes())
    ref = joined.build_localized_c3_zref(cap)
    profile = joined.build_ivp_from_zref(cap, ref, aib.sha256_file(aib.A025_CERT_PATH),
                                         aib.sha256_file(aib.A025_PROF_PATH), dps=70)
    system = sr.frozen_system(stage["deflation"])
    scales, trial, moment = propose(ref, system, ENDS)
    require(trial.shape == (560, len(ENDS)-1, 13, 2) and moment.shape == (2, *trial.shape[1:])
            and np.isfinite(trial).all() and np.isfinite(moment).all(), "trial dimensions")
    return space.integrate(profile, system, scales, ENDS, trial, moment)


def check_record(cert):
    # The reference mesh in Theorem 4.8 has 3145 cells. Full replay also
    # reconstructs the mesh and compares the node count with the archived one.
    expected = dict(metadata(), quadrature_nodes=3145 * space.ORDER,
                    segments=cert["segments"], **summary(cert["segments"]))
    require(sr.same_json(cert, expected), "winding metadata or summary mismatch")


def check_bounds(cert, computed):
    count, *values = computed
    require(count == cert["quadrature_nodes"], "changed spatial mesh")
    for row, actual in zip(cert["segments"], zip(*values, strict=True), strict=True):
        for key, v in zip(FIELDS, actual, strict=True):
            require(0 <= Fraction(float(v)) <= Fraction(row[key]),
                    f"insufficient {key} bound at {row['left']}")


def coarse(v):
    # Round up with slack for changes in the untrusted proposal solver.
    require(math.isfinite(v) and 0 <= v < 100, "invalid computed norm")
    n = math.ceil(Fraction(float(v))*10**10*6/5)
    return f"{n//10**10}.{n%10**10:010d}"


def make_certificate(computed):
    count, *values = computed
    rows = []
    for a, b, norms in zip(ENDS[:-1], ENDS[1:], zip(*values, strict=True), strict=True):
        row = dict(zip(FIELDS, map(coarse, norms), strict=True))
        rows.append(dict(left=float(a), right=float(b), **row))
    cert = dict(metadata(), quadrature_nodes=count, segments=rows, **summary(rows))
    check_record(cert)
    check_bounds(cert, computed)
    return cert


def verify(bounds, *, full=False, emit=False):
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    old = mp.dps, iv.dps
    try:
        mp.dps, iv.dps = 100, 80
        stage = json.loads(sr.SOURCE.read_bytes())
        prerequisites(stage, bounds)
        if emit:
            return make_certificate(reconstruct(stage))
        cert = json.loads(ARCHIVE.read_bytes())
        check_record(cert)
        if full:
            check_bounds(cert, reconstruct(stage))
        return cert
    finally:
        mp.dps, iv.dps = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="recompute the whole-line estimates")
    parser.add_argument("--emit", action="store_true", help="recompute and print a new JSON certificate")
    options = parser.parse_args()
    result = verify(sr.verify(), full=options.full, emit=options.emit)
    if options.emit:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        mode = "full spatial verification" if options.full else "scalar replay"
        print(f"Stage B original count 2 ({mode}), ratio <= {result['max_relative_error_ub']}")
