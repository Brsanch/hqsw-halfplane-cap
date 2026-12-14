"""Validated real-space trial functions for the Stage B Woodbury determinant."""
from __future__ import annotations

import math
import numpy as np
from mpmath import iv, mp

import analytic_iv_bounds as aib
from part2_node_bounds import gauss_legendre, array_of_iv
from part2_real_boxes import Box, up, sum_up, profile_jets, gaussian_jets
from part2_stageb_resolvent import require

# GL on each cell uses a disk four times its half-width.
ORDER = 80
LEFT = 2.**-160
RIGHT = 2.**248


def derivatives(profile, branch):
    rows = [profile["d_panels_iv"][branch][0]]
    for j in range(1, len(rows[0])):
        rows.append(aib._cheb_deriv_coeffs_01_iv(rows[-1])[:-1])
    return rows


def cheb_at(row, t):
    # At every real t in [0,1] the k-th recursion defect is multiplied
    # by T_k(2t-1), of magnitude at most one.
    u = 2*t-1
    b = d = err = 0.
    for coefficient in row[:0:-1]:
        v = Box.scalar(coefficient)+2*u*b-d
        d, b = b, (v.l+v.h)*.5
        err = up(err+(v-b).mag())
    return Box.scalar(row[0])+u*b-d+Box(-err,err)


def admissible(profile, branch, dc, center, radius, ray=False):
    """Bound the reference polynomial and Theta' after removing the far factor.

    Taylor series at a real argument have finite length. Bound every term
    of the variation on the complex disk before taking any ratios.
    """
    p, beta = (Box.scalar(profile[key]) for key in ("p_bar_iv", "beta_bar_iv"))
    if branch == 4:
        if ray:
            # x >= 2^248, |z/x-1| <= 1/4. Expand at y=0, rr=1.
            t, dt, rr, dr = Box(0), Box(2.**-70), Box(1), Box(2.**-400)
        else:
            den = 1+center**2
            t = (-(den/17).log()*beta).exp()
            rr = center**2/den
            # The two roots +/-i are both at distance sqrt(den).
            # Use |2u+u^2| <= 2r+r^2, u=(z-center)/center.
            deviation = 2*radius + radius**2
            rho = rr*deviation
            dt = t*((-beta*(1-rho).log()).exp()-1)
            dr = rr/den * deviation/(1-rho)
    else:
        a, b = map(Box.scalar, profile["edges_iv"][branch:branch+2])
        t = (center-a)/(b-a)
        dt = radius/(b-a)  # absolute radius in x on finite branches
    t = Box(np.maximum(0, t.l), np.minimum(1, t.h)).valid()
    tab = [cheb_at(row, t) for row in dc] + [Box(0)]
    delta_f = delta_g = Box(0)
    weight = Box(1)
    for j, f in enumerate(tab[:-1]):
        if branch == 4:
            term = (p + 2*beta*j)*f + 2*beta*t*tab[j+1]
            g = f-rr*term
            delta_g += dr*abs(term)*weight
        else:
            g = (j+1)*f + center/(b-a)*tab[j+1]
        if j == 0:
            f0, g0 = f, g
        else:
            delta_f += abs(f)*weight
            delta_g += abs(g)*weight
        weight = weight*dt/(j+1)
    # Each field is in a disk of radius at most half its positive central
    # value. The quotient and the logarithm have a single analytic branch.
    def good(v, e):
        return ((v.l >= 1.e-4) & (v.h <= 100)
                & (e.valid().h <= .5*v.l))
    return (good(f0, delta_f) & good(g0, delta_g)
            & (f0.l >= g0.h/2) & (f0.h <= 16*g0.l))


def mesh(profile, branch):
    dc = derivatives(profile, branch)
    edges = [Box(LEFT), *map(Box.scalar, profile["edges_iv"][1:]), Box(RIGHT)]
    a, b = edges[branch:branch+2]
    if branch == 0:
        require(admissible(profile, branch, dc, Box(0), Box(2.**-10)), "left ray")
    elif branch == 4:
        require(admissible(profile, branch, dc, Box(0), Box(0), True), "right ray")
    n = math.ceil(math.log(float(b.h)/float(a.l))/.09)
    pts = np.geomspace(float(a.l), float(b.h), n+1)
    grid = Box(np.r_[a.l, pts[1:-1], b.l], np.r_[a.h, pts[1:-1], b.h])
    for _ in range(14):
        center = (grid[1:]+grid[:-1])/2
        half = (grid[1:]-grid[:-1])/2
        require(np.all(half.l > 0), "invalid cell width")
        rel = 4*half/center
        require(np.max(rel.h) <= .19, "disk radius")
        good = admissible(profile, branch, dc, center, 4*half if branch<4 else rel)
        if np.all(good):
            require(np.min(rel.l) >= 2.**-5, "disk too small")
            return center, half
        bad = np.flatnonzero(~good)
        mid = center.l[bad]
        grid = Box(np.insert(grid.l, bad+1, mid), np.insert(grid.h, bad+1, mid))
    raise ArithmeticError("profile disk refinement")


def rule():
    old = mp.dps, iv.dps
    try:
        mp.dps = iv.dps = 150
        t, w = gauss_legendre(ORDER)
        return array_of_iv(t), array_of_iv(w)
    finally:
        mp.dps, iv.dps = old


def flatten(x):
    return Box(x.l.ravel(), x.h.ravel())


def pair(a, b):
    return Box(np.column_stack([a.l, b.l]), np.column_stack([a.h, b.h]))


def shapes(s):
    """Powers of (1-i s)^-1 evaluated without complex library functions."""
    re = 1/(1+s**2)
    im = s*re
    u = ((re.sqrt()+re)/2).sqrt()
    v = im/(2*u)

    def multiply(a, b):
        return a*re-b*im, a*im+b*re

    r15, i15 = multiply(u, v)
    r25, i25 = multiply(r15, i15)
    _, i35 = multiply(r25, i25)
    r3, i3 = multiply(*multiply(re, im))
    r4, i4 = multiply(r3, i3)
    r5, _ = multiply(r4, i4)
    return i4, 4*s*r5, r3, i35, r25, i15


def weight(x):
    return ((1+x**2).log()*31/50).exp()


def fields(profile, system, branch, x, dx):
    """GL samples with the square root of the quadrature mass included."""
    d = profile_jets(profile, branch, x)
    g = gaussian_jets(d["t"], system)
    scale = (dx/d["v"]).sqrt()
    X = pair(g["U0"], g["U0"]+g["U1"])*scale[:, None]
    Y = pair(1.5*g["V0"]-.5*g["V1"], .5*g["V1"])*scale[:, None]
    data = [x, dx.sqrt()*weight(x), Box.scalar(profile["tct_bar_iv"])-2*d["v1"], d["n"]]
    return X, Y, data + [scale*d[k] for k in ("a1", "al", "a3", "a4")]


def operators(data, scales):
    """Columns of the trial functions and the joined undeflated generator."""
    x, w, local, n, a1, a2, a3, a4 = data
    a = Box(scales[None, :])
    den = a.sqrt()*weight(a)
    f, df, r3, i35, r25, i15 = shapes(x/a)
    k = Box.scalar(iv.sqrt(2)*iv.pi*5/16)
    knl = a1*a*r3/3 + k*a.sqrt()*(a2*i35 + a*(a3*r25/2.5 + a*a4*i15/3.75))
    return (w*f/den).valid(), ((w*(local*f-n*df)+knl)/den).valid()


def blocks(profile, system, scales):
    require(0.87 < profile["p_bar_iv"].a and profile["p_bar_iv"].b < .88
            and profile["beta_bar_iv"].a > .18 and profile["beta_bar_iv"].b < .20
            and .32 < profile["tct_bar_iv"].a and profile["tct_bar_iv"].b < .33
            and abs(profile["pref_bar_iv"]).b < 10, "reference parameters")
    require(np.all((2.**-27 <= scales) & (scales <= 2.**144)), "trial scales")
    t, wt = rule()
    for branch in range(5):
        centers, widths = mesh(profile, branch)
        for j in range(0, len(centers.l), 80):
            h = widths[j:j+80, None]
            x = flatten(centers[j:j+80, None]+h*t)
            X, Y, data = fields(profile, system, branch, x, flatten(h*wt))
            for i in range(0, len(x.l), 480):
                sl = slice(i, i+480)
                m, l = operators([v[sl, None] for v in data], scales)
                yield branch, m, l, X[sl], Y[sl]

def dot(a, b):
    """Enclose a real binary64 matrix product with midpoint-radius data.

    Bound each absolute dot product by a row maximum times a column sum.
    Gamma covers accumulation and rounding, including a separate absolute
    allowance for gradual underflow. Reject non-finite endpoints.
    """
    n = a.l.shape[1]
    require(0 < n <= 4096 and n == b.l.shape[0], "dot length")
    x, y = (a.l+a.h)*.5, (b.l+b.h)*.5
    v = x @ y
    def rows(t):
        return Box(np.max(t, axis=1)[:, None])
    def cols(t):
        return Box(sum_up(t, axis=0)[None, :])
    pad = (rows((a-x).mag())*cols(b.mag())
           + rows(abs(x))*cols((b-y).mag())
           + rows(abs(x))*cols(abs(y))*((n+2)*2.**-50) + 1.e-290)
    return (Box(v)+Box(-pad.h, pad.h)).valid()


def pack(z):
    # Flatten (interval, Chebyshev degree, column, real/imaginary) per row.
    return np.stack((z.real, z.imag), axis=-1)


def matrix(z):
    return Box(z.l.reshape(len(z.l), -1), z.h.reshape(len(z.h), -1))


def multiply_z(c, ends, shift=0):
    """Full Chebyshev product by z+shift, preserving the top mode.

    The last input coefficient is an exact zero for padding.
    """
    require(np.all(c.l[:, :, -1] == 0) and np.all(c.h[:, :, -1] == 0),
            "missing Chebyshev padding")
    a = Box(ends[:-1])[None, :, None, None, None]
    b = Box(ends[1:])[None, :, None, None, None]
    ic = c[..., ::-1]*np.array([-1., 1.])
    # s*T_0=T_1, s*T_k=(T_{k-1}+T_{k+1})/2 otherwise.
    def neighbors(v):
        plus = np.zeros_like(v)
        minus = np.zeros_like(v)
        plus[:, :, 1:] = v[:, :, :-1]
        plus[:, :, 1] *= 2
        minus[:, :, :-1] = v[:, :, 1:]
        return plus, minus
    pl, ml = neighbors(ic.l)
    ph, mh = neighbors(ic.h)
    return (c*(Box(shift)-Box(7)/200) + ic*(a+b)/2
            + (Box(pl, ph)+Box(ml, mh))*(b-a)/4).valid()


def absolute_sum(c):
    return float(np.max(sum_up(c.valid().mag(), axis=0)))


def integrate(profile, system, scales, ends, trial, moment, progress=None):
    """Return norms of the trial, its differential residual and pairing error.

    The coefficients of trial and moment are exact binary inputs. The
    proposed moment decouples the rank-two term from the quadrature.
    """
    c, b = Box(pack(trial)), Box(pack(moment))
    zc = multiply_z(c, ends)
    identity = np.zeros_like(b.l)
    identity[:, :, 0, :, 0] = np.eye(2)[:, None, :]
    require(max(absolute_sum(v) for v in (c, zc, b-identity)) <= 1000, "trial envelope")
    c, zc, d = matrix(c), matrix(zc), matrix(b-identity)
    u2 = r2 = 0.
    ytu = Box(0)
    count = 0
    for branch, m, l, x, y in blocks(profile, system, scales):
        u = dot(m, c)
        res = dot(m, zc)-dot(l, c)+dot(x, d)
        ytu = ytu + dot(Box(y.l.T, y.h.T), u)
        u2 = up(u2+sum_up(up(u.mag()**2), 0))
        r2 = up(r2+sum_up(up(res.mag()**2), 0))
        count += len(m.l)
        if progress and count % 24000 == 0:
            progress(branch, count)
    # Each real integral carries its own analytic error, including both rays.
    e = Box(-1.e-18, 1.e-18)
    gap = (ytu+e)-matrix(b)
    gap2 = sum_up(up(gap.mag()**2), 0)
    def norm(sq):
        by_degree = sum_up(sq.reshape(len(ends)-1, -1, 4), 2)
        return sum_up(up(np.sqrt(by_degree)), 1)
    model = multiply_z(b, ends, .5)
    g = np.zeros_like(model.l)
    g[:, :, 0, :, 0] = np.array([[1.5, 1.], [0., .5]])[:, None, :]
    difference = matrix(model-g).mag()
    mod2 = sum_up(up(difference**2), 0)
    return (count, norm(up(u2+1.e-18)), norm(up(r2+1.e-18)), norm(gap2), norm(mod2))
