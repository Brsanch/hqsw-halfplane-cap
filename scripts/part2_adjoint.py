"""Log-space adjoint trials for the fixed Stage B deflation.

The proposal solver is untrusted. Verification uses a C1 Hermite trial,
interval product integration and whole-line interpolation estimates.
"""

from __future__ import annotations

import numpy as np
from mpmath import iv, mp

from part2_real_boxes import Box, stack_boxes, profile_jets, gaussian_jets, up, down, sum_up
from part2_node_bounds import gauss_legendre, array_of_iv
from part2_stageb_resolvent import require

H = 2.0**-8
LEFT, RIGHT = -40, 80
START, STOP = -36, 64
ALPHA = (0.5, 0.375, 0.625, 0.625)
DEGREE = (0.0, -0.5, 0.5, 1.5)
ORDER = 24


def mid(b):
    return (b.l + b.h) * 0.5


def hull(*seq):
    b = seq[0]
    for a in seq[1:]:
        b = Box.hull(b, a)
    return b.valid()


def width(b):
    return up(b.valid().h - b.l)


def total(b, axis=0):
    # Signed, with an absolute rounding budget.
    n = b.l.shape[axis]
    err = up(sum_up(b.mag(), axis) * (n * 2.0**-51) + n * 1.0e-300)
    return Box(down(b.l.sum(axis) - err), up(b.h.sum(axis) + err)).valid()


def kernels(t, sign):
    """k(l), t=|l| > 0. Factor out the larger of 1 and exp(l)."""
    r = (-t).exp()
    # Compute 1-exp(-t) accurately even on the dyadic tip.
    a = Box(np.minimum(t.l, 0.125), np.minimum(t.h, 0.125))
    p = Box(1)
    for j in range(16, 1, -1):
        p = 1 - a * p / j
    gap = Box.where(t.h <= 0.125, t * (p + Box(-1.0e-25, 1.0e-25)), 1 - r)
    m = gap.sqrt()
    b = (1 + r).sqrt()
    k2 = 2 * r / (b * m * (b + m))
    k3 = 2 * (b + m) if sign == -1 else 4 * r / (b + m)
    k4 = 8 * r * (2 + m * b) / (3 * (b + m))
    result = [Box(1) if sign == -1 else Box(0), k2, k3, k4]
    return [
        v * (t * (sign * alpha + (d if sign == -1 else 0))).exp()
        for v, alpha, d in zip(result, ALPHA, DEGREE)
    ]


def weights(n):
    """Integrate each kernel against the grid hats, offsets -(n-1)..n-1."""
    old = mp.dps, iv.dps
    try:
        mp.dps = iv.dps = 140
        x, w = map(array_of_iv, gauss_legendre(ORDER))
    finally:
        mp.dps, iv.dps = old
    sides = []
    for sign in (-1, 1):
        side = [[] for _ in DEGREE]
        # Subdivide [0,H] dyadically. The omitted mass costs < 1e-12.
        knots = np.r_[2.0 ** np.arange(-96, -8), H * np.arange(1, n + 1)]
        require(knots[88] == H and knots[-1] == n * H, "kernel grid")
        # 88 tip cells end at H. Cell index 88 starts at H.
        for start in range(0, len(knots) - 1, 4096):
            seg = knots[start : start + 4097]
            l, r = Box(seg[:-1, None]), Box(seg[1:, None])
            t = (r + l + (r - l) * x) / 2
            frac = (
                t - H * np.maximum(0, np.arange(start, start + len(seg) - 1) - 87)[:, None]
            ) / H
            for parts, k in zip(side, kernels(t, sign)):
                v = k * w * (r - l) / 2
                # 2 times the Taylor remainder after degree 47, times length.
                err = (r - l)[:, 0] * 8 * 10**3 / (t[:, 0].sqrt() * 2**48)
                pad = Box(-err.h, err.h)
                parts.append((total(v * (1 - frac), 1) + pad, total(v * frac, 1) + pad))

        def collapse(seq):
            b = stack_boxes(seq)
            first = total(b[:88]) + Box(-1.0e-12, 1.0e-12)
            return Box(np.r_[first.l, b.l[88:]], np.r_[first.h, b.h[88:]])

        def hats(parts):
            a, b = (collapse(seq) for seq in zip(*parts))
            return stack_boxes([a[:1], a[1:] + b[:-1]])

        sides.append([hats(parts) for parts in side])
    return [stack_boxes([a[:0:-1], a[:1] + b[:1], b[1:]]).valid() for a, b in zip(*sides)]


def fields(profile, system, s):
    """Enclosures of log-space multipliers and their first derivatives."""
    x = s.exp()
    parts = {}
    overlaps = np.zeros(x.l.shape, dtype=int)
    for j in range(5):
        lo = Box.scalar(profile["edges_iv"][j]).l if j else 0.0
        hi = Box.scalar(profile["edges_iv"][j + 1]).h if j < 4 else np.inf
        ix = (x.h >= lo) & (x.l <= hi)
        overlaps[ix] += 1
        cut = Box(np.maximum(x.l[ix], lo), np.minimum(x.h[ix], hi)).valid()
        if np.any(s.l != s.h):
            # The cells on each branch abut at exact exp(grid) endpoints.
            l, r = Box(s.l[ix]).exp(), Box(s.h[ix]).exp()
            if j:
                l.l[0], l.h[0] = lo, Box.scalar(profile["edges_iv"][j]).h
            if j < 4:
                r.l[-1], r.h[-1] = Box.scalar(profile["edges_iv"][j + 1]).l, hi
            pts = stack_boxes([l, r[-1:]]).valid()
            jets = {}
            profile_jets(profile, j, pts, order=9, save=jets)
            d = profile_jets(profile, j, cut, order=9, edge_jets=jets)
        else:
            d = profile_jets(profile, j, cut)
        for k, v in d.items():
            if k not in parts:
                parts[k] = Box(np.full_like(x.l, np.inf), np.full_like(x.h, -np.inf))
            b = parts[k]
            b.l[ix] = np.minimum(b.l[ix], v.l)
            b.h[ix] = np.maximum(b.h[ix], v.h)
    n = parts["n"].valid()
    t = parts["t"].valid()
    require(t.h[0] < -60 and t.l[-1] > 25 and np.all(overlaps > 0), "adjoint grid tails")
    dn = parts["v1"] - n
    # A^T in log measure is n d/ds + D + n'/2.
    local = parts["D"] + dn / 2
    dl = parts["dD"] / n + (parts["xv2"] - dn) / 2
    g = gaussian_jets(t, system)

    def scaled(a, da, dda, k):
        # a is in reference time. Differentiate exp(ks) a(tau)/sqrt(n).
        b = k - dn / (2 * n)
        db = (dn**2 / n**2 - (parts["xv2"] - dn) / n) / 2
        r = (s * k).exp() / n.sqrt()
        return (
            r * a,
            r * (da / n + b * a),
            r * (dda / n**2 + (2 * b / n - dn / n**2) * da + (b**2 + db) * a),
        )

    def gauss(k):
        return scaled(g[k], g["d" + k], g["dd" + k], 0)

    u, v = gauss("U0"), gauss("U1")
    X = [u, tuple(a + b for a, b in zip(u, v))]
    u, v = gauss("V0"), gauss("V1")
    Y = [tuple(1.5 * a - 0.5 * b for a, b in zip(u, v)), tuple(0.5 * b for b in v)]
    f, o = [], []
    for name, alpha, d in zip(("1", "l", "3", "4"), ALPHA, DEGREE):
        b = parts["dal" if name == "l" else "d" + name]
        e = parts["eal" if name == "l" else "e" + name]
        f.append(scaled(parts["a" + name], b, e, d - alpha))
        y = parts["be"] * (s * alpha).exp() / n.sqrt()
        o.append((y, y * (0.5 + alpha - Box(31) / 25 * x**2 / (1 + x**2))))
    return (n, dn), (local, dl), X, Y, f, o, overlaps == 1


def propose(nodes, weights, s, z):
    """Coarse upwind solve, returning values and first derivatives on the grid."""
    from scipy.interpolate import CubicSpline
    from scipy.signal import fftconvolve
    from scipy.sparse import diags
    from scipy.sparse.linalg import LinearOperator, gmres, splu

    step = int(1 / (64 * H))
    h = H * step
    grid = s[::step]

    def pick(a):
        return mid(a[0])[::step]

    n, c, x, y, f, o, _ = nodes
    N = len(grid)
    X, Y = [np.column_stack(list(map(pick, a))) for a in (x, y)]
    D = diags([k / (12 * h) for k in (-3, -10, 18, -6, 1)], [-1, 0, 1, 2, 3], shape=(N, N))
    solve = splu((diags(z - pick(c)).tocsc() - diags(pick(n)) @ D).tocsc()).solve
    hat = 1 - abs(np.arange(-step + 1, step)) / step
    ws = [np.convolve(mid(v), hat, mode="same")[::-step] for v in weights]

    def op(b):
        q = solve(b)
        r = b + h * Y @ (X.T @ q)
        for a, k, d in zip(f, ws, o):
            r -= pick(d) * fftconvolve(pick(a) * q, k, mode="same")
        return r

    M = LinearOperator((N, N), matvec=op, dtype=complex)
    v = []
    for col in Y.T:
        rhs, flag = gmres(M, col.astype(complex), rtol=1.0e-10, maxiter=10, restart=60)
        require(flag == 0, "proposal failed")
        v.append(solve(rhs))
    spline = CubicSpline(grid, np.column_stack(v))
    u = np.clip(np.minimum(s - START, STOP - s), 0, 1)
    cut = (u * u * (3 - 2 * u))[:, None]
    dc = (6 * u * (1 - u) * np.sign((START + STOP) / 2 - s))[:, None]
    return np.stack((cut * spline(s), cut * spline(s, 1) + dc * spline(s)), axis=1)


def hermite(z, dz):
    """Bernstein hulls for the trial and its first two derivatives."""
    u, v = z[:-1], z[1:]
    a, b = dz[:-1], dz[1:]
    m = 3 * (v - u) / H - a - b
    return (
        hull(u, u + H * a / 3, v - H * b / 3, v),
        hull(a, m, b),
        hull(2 * (m - a) / H, 2 * (b - m) / H),
    )


def norm(q):
    return (Box(sum_up((abs(q) ** 2).h)) * H).sqrt()


def apply_hat(kernel, seq):
    """Dense Toeplitz action with a binary64 dot-product allowance."""
    n = len(seq.l)
    require(len(kernel.l) == 2 * n - 1 and n <= 131072, "convolution length")
    a, b = mid(kernel), mid(seq)
    # Each row uses a subset of the weights. Treat columns independently.
    pad = (
        Box(sum_up((kernel - a).mag())) * np.max(seq.mag(), axis=0)
        + Box(sum_up(abs(a)))
        * (np.max((seq - b).mag(), axis=0) + Box(np.max(abs(b), axis=0)) * ((n + 2) * 2.0**-50))
        + 1.0e-280
    )
    windows = np.lib.stride_tricks.sliding_window_view(a, n)[::-1]
    y = np.empty_like(b)
    for i in range(0, n, 256):
        y[i : i + 256] = np.ascontiguousarray(windows[i : i + 256]) @ b
    return (Box(y) + Box(-pad.h, pad.h)).valid()


def interpolation(mult, trial, smooth):
    """Nodal interpolation error of the product on each log cell."""
    a, b, c = mult
    u, v, d = trial
    first = width(a * v + b * u) * (H / 4)
    second = (a * d + 2 * b * v + c * u).valid().mag() * (H * H / 8)
    return Box(np.where(smooth, np.minimum(first, second), first))


def stencil(signal, error):
    """Error of bilinear interpolation in the output and shift variables."""
    curvature = signal[:-2] - 2 * signal[1:-1] + signal[2:]
    err = Box(np.maximum(error.h[:-1], error.h[1:])) + abs(curvature) / 4
    # Compact trial with at least three zero boundary cells. No signal
    # or interpolation error outside the grid (ignore interval roundoff).
    return Box(np.r_[err.h[0], np.maximum(err.h[:-1], err.h[1:]), err.h[-1], 0.0])


def residual(nodes, cells, weights, s, trials):
    """Norms per real coefficient, batched for the four Toeplitz products."""
    n, c, X, Y, f, o, _ = nodes
    nc, cc, xc, yc, fc, oc, smooth = cells
    states = []
    for z, dz, zz, dzz, rhs in trials:
        trial = hermite(z, dz)
        u, v, d = trial
        ans = zz - n[0] * dz - c[0] * z
        deriv = hermite(zz, dzz)[1] - nc[0] * d - (nc[1] + cc[0]) * v - cc[1] * u
        extra = Box(0)
        for j in range(2):
            # The product vanishes at both ends.
            err = Box(sum_up(interpolation(xc[j], trial, smooth).h)) * H
            coeff = total(X[j][0] * z) * H - rhs[j] + Box(-err.h, err.h)
            ans += Y[j][0] * coeff
            deriv += yc[j][1] * coeff
            extra += abs(coeff) * 1.0e-16
        states.append((trial, ans, deriv, extra))

    for j, kernel in enumerate(weights):
        signals = []
        for (z, *_), (trial, *_) in zip(trials, states):
            a = f[j][0] * z
            signals.extend([a, stencil(a, interpolation(fc[j], trial, smooth))])
        cols = Box(
            np.column_stack([q.l for q in signals]), np.column_stack([q.h for q in signals])
        )
        result = apply_hat(kernel, cols)
        for i, (trial, ans, deriv, extra) in enumerate(states):
            conv = result[:, 2 * i]
            err = norm(result[:-1, 2 * i + 1] * oc[j][0])
            ans -= o[j][0] * conv
            deriv -= oc[j][1] * hull(conv[:-1], conv[1:]) + oc[j][0] * (conv[1:] - conv[:-1]) / H
            # Include the two omitted output rays.
            factor = Box(s[1:] * 0.125).exp() + 1 if j >= 2 else Box(1)
            tail = Box(sum_up((abs(fc[j][0] * trial[0]) * factor).h)) * H * 1.0e-7
            states[i] = trial, ans, deriv, extra + err + tail
    return [
        (norm(trial[0]), norm(ans) + norm(Box(width(deriv))) * (H / 4) + extra)
        for trial, ans, deriv, extra in states
    ]


def trial_bounds(nodes, cells, weights, s, left, right, order):
    """Regenerate both columns at a real pole or on a vertical segment."""
    from part2_winding_space import multiply_z, pack

    if right is None:
        trial = propose(nodes, weights, s, complex(left)).real[:, :, None, :]
        Z = Box(trial)
        product = Z * left
    else:
        ang = np.pi * (np.arange(order) + 0.5) / order
        times = (left + right) / 2 + (right - left) * np.cos(ang) / 2
        transform = np.cos(np.arange(order)[:, None] * ang) * (2 / order)
        transform[0] *= 0.5
        samples = np.array([propose(nodes, weights, s, -0.035 + 1j * t).ravel() for t in times])
        raw = np.zeros((order + 1, len(s), 2, 2), complex)
        raw[:-1] = (transform @ samples).reshape(order, len(s), 2, 2)
        trial = pack(raw.transpose(1, 2, 0, 3))
        Z = Box(trial)
        # Treat value and derivative as separate batches on one interval.
        product = multiply_z(Box(trial.reshape(-1, 1, order + 1, 2, 2)), np.array([left, right]))
        product = Box(product.l.reshape(trial.shape), product.h.reshape(trial.shape))
    require(
        np.all(np.isfinite(trial)) and np.all(trial[(s <= START) | (s >= STOP)] == 0),
        "compact Hermite trial",
    )
    k = trial.shape[2]
    cols = trial.reshape(len(s), 2, k, 2, -1)
    data = []
    for i in range(k):
        for j in range(2):
            for m in range(cols.shape[-1]):
                ix = (slice(None), slice(None), i, j) + (() if right is None else (m,))
                q, r = Z[ix], product[ix]
                data.append((q[:, 0], q[:, 1], r[:, 0], r[:, 1], np.eye(2)[j] * (i == m == 0)))
    values = residual(nodes, cells, weights, s, data)

    def bound(which):
        q = Box(np.array([a[which].valid().h for a in values]).reshape(k, 2, -1))
        return sum_up(Box(sum_up((q**2).h, 2)).sqrt().h, 0)

    return list(map(float, [*bound(0), *bound(1)]))


BANDS = ((0, None, 1), (1, None, 1), (0, 0.25, 8), (0.25, 0.75, 9), (0.75, 1.5, 9))


def reconstruct(profile, system):
    require(
        H == 2.0**-8 and ORDER == 24 and (LEFT, START, STOP, RIGHT) == (-40, -36, 64, 80),
        "adjoint quadrature hypotheses",
    )
    s = np.arange(LEFT, RIGHT + H, H)
    nodes = fields(profile, system, Box(s))
    cells = fields(profile, system, Box(s[:-1], s[1:]))
    w = weights(len(s))
    for interval in BANDS:
        yield trial_bounds(nodes, cells, w, s, *interval)
