"""Outward bounds for binary64 matrices and a polygonal determinant path.

Arithmetic model: IEEE binary64, nearest rounding, gradual underflow and
classical dot products (any summation order, fused operations allowed).
The SVD and Cholesky routines only construct candidate witnesses.
"""
from __future__ import annotations

import math
import numpy as np
from mpmath import iv
from scipy.linalg import svdvals

from analytic_iv_bounds import fl_up, fl_dn

_U = 2.0**-53
_TINY = np.finfo(np.float64).tiny


def _double(a):
    if a.dtype not in (np.dtype("float64"), np.dtype("complex128")):
        raise TypeError("requires double precision")
    if not np.all(np.isfinite(a)):
        raise ValueError("invalid matrix entries")


def fro_up(a, extra_ops=0):
    """Frobenius upper bound, optionally absorbing componentwise RN operations.

    Two sums of squares and their addition. Even a sequential reduction has
    path length <= size+2. With k*u < 1/8, (1-u)^(-k) < 1+2*k*u.
    The additive term exceeds the sum of all underflow errors in squared
    units, including a rounded input difference or bounded row scaling.
    """
    _double(a)
    k = a.size + 5 + 2*extra_ops
    if extra_ops < 0 or k*_U >= 0.125:
        raise ArithmeticError("invalid reduction length")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        s = float(np.sum(a.real * a.real))
        if np.iscomplexobj(a):
            s += float(np.sum(a.imag * a.imag))
    if not math.isfinite(s):
        raise ArithmeticError("overflow in norm")
    return fl_up(iv.sqrt(iv.mpf(s)*(1 + 4*k*_U) + iv.mpf(float(_TINY))*(8*k)))


def diff_up(a, b):
    """Exact input difference measured in Frobenius norm."""
    _double(a)
    _double(b)
    return fro_up(a-b, 1)


def spectral_up(a):
    """Prove ||A||² <= mu + ||mu I - A* A - L L*||_F for any factor L.

    The residual is formed afresh. This proof needs no backward stability
    hypothesis on the decomposition. The two Gram products contribute at
    most gamma_(8m) ||A||_F² + gamma_(8n) ||L||_F² in Frobenius norm,
    including the complex products. Use gamma_(8k+8) for the entire tree
    including final subtractions. The identity has Frobenius norm sqrt(n).
    """
    _double(a)
    m, n = a.shape
    if not m or not n:
        raise ValueError("empty matrix")
    f = fro_up(a)
    if not np.any(a):
        return 0.0
    proposal = float(svdvals(a)[0])
    mu = (proposal * (1.0 + 2.0**-28))**2
    gram = a.conj().T @ a
    target = mu*np.eye(n) - gram
    try:
        l = np.linalg.cholesky(target)
    except np.linalg.LinAlgError:
        return f
    residual = fro_up(target-l @ l.conj().T)
    k = 8*max(m,n)+8
    if k*_U >= 0.125:
        raise ArithmeticError("Gram product too large")
    gamma = iv.mpf(k)*_U/(1-iv.mpf(k)*_U)
    err = gamma*(iv.mpf(f)**2+iv.mpf(fro_up(l))**2+iv.sqrt(n)*mu)
    err += iv.mpf(float(_TINY))*n*k*4
    return min(f, fl_up(iv.sqrt(iv.mpf(mu)+residual+err)))


def spectral_diff_up(a, b):
    d = a-b
    return fl_up(iv.mpf(spectral_up(d)) + 2*_U*iv.mpf(fro_up(d, 1))
                 + iv.mpf(float(_TINY))*d.size)


def parity(p):
    """Compute sign exactly by counting cycles of a verified permutation."""
    n = p.shape[0]
    cols = np.argmax(p, axis=1)
    if (p.shape != (n,n) or len(set(cols)) != n or np.count_nonzero(p) != n
            or not np.all(p[np.arange(n),cols] == 1)):
        raise ValueError("LU left factor is not a permutation")
    sign = 1
    seen = set()
    for i in range(n):
        if i not in seen:
            seen.add(i)
            j = cols[i]
            while j not in seen:
                seen.add(j)
                sign *= -1
                j = cols[j]
    return sign


def interval_pair(x):
    return [fl_dn(x), fl_up(x)]


def phase_shift(left, right, lift):
    """Unique integer m with right-left-2*pi*m in lift. Reject ambiguity."""
    q = (right-left-lift)/(2*iv.pi)
    lo, hi = math.ceil(fl_dn(q)), math.floor(fl_up(q))
    if lo != hi:
        raise ArithmeticError("phase lift is not unique")
    return lo


def polygon_step(a, b, remainder):
    """Validate a straight matrix segment and transfer it to the contour.

    R is the approximate inverse at a. rho bounds ||I-R M_a||_F, hence
    ||R-M_a^-1||_F <= rho ||M_a^-1||_2. The log series supplies the
    continuous phase lift of det(M_a + u (M_b - M_a)), u in [0,1].
    """
    d = b["M"]-a["M"]
    r = a["R"]
    d_f = iv.mpf(fro_up(d, 1))
    kappa = iv.mpf(a["inv_rump"])
    q = kappa*d_f
    if q.b >= 1:
        raise ArithmeticError("polygon needs subdivision")
    # Frobenius trace duality bounds the first-order rounding error.
    # Each term has one multiplication and the reduction may be sequential.
    tr = float(np.sum(r.real.T*d.imag)+np.sum(r.imag.T*d.real))
    k = d.size+6
    rounding = 4*k*_U*iv.mpf(fro_up(r))*d_f + 8*k*iv.mpf(float(_TINY))
    pad = rounding + kappa*a["rho_inv"]*d_f + q*q/(2*(1-q))
    lift = iv.mpf(tr) + iv.mpf([-pad.b, pad.b])
    m = phase_shift(iv.mpf(interval_pair(a["arg_iv"])), iv.mpf(interval_pair(b["arg_iv"])),
                    iv.mpf(interval_pair(lift)))
    # For every point choose the nearer of the two endpoint matrices.
    k_end = iv.mpf(max(a["inv_rump"], b["inv_rump"]))
    contraction = k_end*d_f/2
    if contraction.b >= 1:
        raise ArithmeticError("polygon inverse unbounded")
    if not math.isfinite(remainder) or remainder < 0:
        raise ValueError("invalid interpolation error")
    e = iv.mpf(max(a["eps_tot"], b["eps_tot"])) + remainder
    sigma = k_end*e/(1-contraction)
    if sigma.b >= 1:
        raise ArithmeticError("compression homotopy needs subdivision")
    return {"shift": m, "phase_iv": interval_pair(lift), "q": fl_up(q),
            "sigma": fl_up(sigma), "remainder": remainder,
            "delta_fro": float(d_f), "inv_end": float(k_end),
            "eps_end": max(a["eps_tot"], b["eps_tot"])}


def count_turns(first, last, steps):
    """Clockwise half-path, followed by conjugate reflection."""
    def snap(arg):
        q = arg/iv.pi
        lo, hi = math.ceil(fl_dn(q)), math.floor(fl_up(q))
        if lo != hi:
            raise ArithmeticError("real endpoint not uniquely enclosed")
        return lo
    if not steps:
        raise ValueError("missing path")
    return snap(first)-snap(last)+2*sum(s["shift"] for s in steps)


def node_error(z, angle, radius, gamma, k_norm, T):
    """Errors of evaluating the reference operator at the binary point
    and forming M = fl(I-T). Arc parameters are exact fractions of pi/2.
    """
    x = -iv.mpf(7)/200
    y = iv.mpf(z.imag)
    if angle is not None:
        theta = iv.mpf(angle)*iv.pi/2
        x += radius*iv.cos(theta)
        y = radius*iv.sin(theta)
    delta = iv.sqrt((x-z.real)**2+(y-z.imag)**2)
    g = min(x.a, iv.mpf(z.real)) + gamma
    if g.a <= 0:
        raise ValueError("connector left the resolvent set")
    transfer = delta*k_norm/(g*g)
    # Only the real diagonal can round in I-T.
    form = 2*_U*(iv.sqrt(T.shape[0])+fro_up(T)) + T.shape[0]*iv.mpf(float(_TINY))
    return fl_up(transfer+form)


def interpolation_remainder(a, b, rho, tp, radius=None):
    """Uniform PP error of affine interpolation along the declared path.

    Write Z for the point on the contour and H for its chord interpolant.
    With endpoint average V=(1-u)T_a+uT_b the resolvent identity gives
    V-T_Z = R_Z[(Z-H)V + u(1-u)(z_b-z_a)(T_a-T_b)].
    The second term costs rho² L² tp/4 with L the arc length. The
    first term costs rho*tp times the chord error R (delta theta)^2/8.
    """
    length = abs(iv.mpf(b)-iv.mpf(a))
    bend = 0
    if radius is not None:
        angle = length*iv.pi/2
        length = radius*angle
        bend = radius*angle**2/8
    return fl_up(iv.mpf(tp)*(rho*bend+(rho*length)**2/4))


def replay_contour(cert):
    """Recheck scalar witnesses independently of the adaptive traversal."""
    cs = cert["contour_summary"]
    p = cert["piece2_continuum_tail"]
    nodes = p["vert_nodes_table"]
    rows = p["vert_segments_table"]
    arc = cs["arc_steps"]
    args = [iv.mpf(x) for x in cs["node_args"]]
    n = len(nodes)
    for key in ("n_vert_points", "n_vert_segments", "n_arc_points", "n_arc_segments"):
        if type(cs[key]) is not int:
            raise ValueError("contour counts must be integers")
    if (n < 2 or not arc or len(rows) != n-1 or len(args) != n+len(arc)
            or n != cs["n_vert_points"] or n-1 != cs["n_vert_segments"]
            or len(arc)+1 != cs["n_arc_points"] or len(arc) != cs["n_arc_segments"]
            or nodes[0]["t"] != 0 or nodes[-1]["t"] != cs["R_c_star"]
            or arc[0]["a"] != 1 or arc[-1]["b"] != 0):
        raise ValueError("incomplete contour")
    for a, b, row in zip(nodes, nodes[1:], rows):
        if not (row["ok"] is True and row["ta"] == a["t"] < b["t"] == row["tb"]
                and 0 <= row["seg_c"] < 0.65 and 0 <= row["rho_seg"] < 0.95):
            raise ValueError("bad or uncovered vertical segment")
        if row["d_seg"] is None:
            if not (a["phi_w"] < 0.95 and 0 <= row["wpp"] < 1):
                raise ValueError("missing weighted projection bound")
        elif not 0 <= row["d_seg"] < 0.90:
            raise ValueError("invalid QQ bound")
        else:
            inv, bnd_b, bnd_c = row["inv_seg"], row["b_seg"], row["c_seg"]
            if not (inv > 0 and bnd_b >= 0 and bnd_c >= 0):
                raise ValueError("invalid Schur inputs")
            rho = iv.mpf(inv)*bnd_b*bnd_c/(1-iv.mpf(row["d_seg"]))
            if not rho.b <= row["rho_seg"]:
                raise ValueError("understated Schur ratio")
    for i, row in enumerate(arc):
        if not (row["a"] > row["b"] and 0 <= row["seg_c"] < 0.45
                and 0 <= row["wpp"] < 1 and (i == 0 or row["a"] == arc[i-1]["b"])):
            raise ValueError("bad or uncovered arc segment")
    steps = [r["polygon"] for r in rows]+arc
    for a, b, s in zip(args, args[1:], steps):
        if type(s["shift"]) is not int or phase_shift(a, b, iv.mpf(s["phase_iv"])) != s["shift"]:
            raise ValueError("wrong winding shift")
        inv = iv.mpf(s["inv_end"])
        cost = inv*s["delta_fro"]/2
        if not (inv.a > 0 and 0 <= cost.a and cost.b < 1
                and 0 <= s["q"] < 1 and 0 <= s["sigma"] < 1
                and s["eps_end"] >= p["iota_inflow"] and s["remainder"] >= 0):
            raise ValueError("invalid transfer bounds")
        sigma = inv*(iv.mpf(s["eps_end"])+s["remainder"])/(1-cost)
        if not sigma.b <= s["sigma"]:
            raise ValueError("understated homotopy cost")
    if type(cs["winding_count"]) is not int or count_turns(args[0], args[-1], steps) != cs["winding_count"]:
        raise ValueError("winding mismatch")
    return True
