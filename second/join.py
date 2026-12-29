"""Exact comparison of the two centers and construction of the v4 C³ reference."""

import hashlib
import json
from decimal import Decimal
from fractions import Fraction as Q
from math import comb, floor, ceil

EDGES = (Q(0), Q(1, 20), Q(1, 4), Q(1), Q(4))
DEGREES = (64, 32, 32, 48, 48)
CAP_SHA = "687b791bb9be05596f3f5043996906b3bd66626e3e9462510cdefacd8b014aea"
R3 = Q("1.6e-15")
R4 = Q("5.9e-15")
UNIQUE = Q("2e-14")


def _check(condition, why):
    if not condition:
        raise ValueError(why)


def _decode(triple):
    sign, m, e = triple
    _check(
        all(type(v) is int for v in triple)
        and sign in (0, 1)
        and m >= 0
        and -1024 <= e <= 0,
        "invalid v4 dyadic",
    )
    return Q(-m if sign else m, 1 << (-e))


def _decimal(x):
    _check(isinstance(x, Decimal) and x.is_finite(), "need exact JSON decimals")
    return Q(x)


def _power_interval(p):
    """Enclose exp(-p log(17)/2) using rational sums with explicit tails."""

    def logarithm(z):
        # log((1+z)/(1-z)) via the odd part of the log series.
        part = 2 * sum(z**k / k for k in range(1, 112, 2))
        return part, part + 2 * z**113 / (113 * (1 - z * z))

    log2, small = logarithm(Q(1, 3)), logarithm(Q(1, 33))
    step = 1 << 160
    lo = Q(floor(step * p * (4 * log2[0] + small[0]) / 2), step)
    hi = Q(ceil(step * p * (4 * log2[1] + small[1]) / 2), step)
    _check(0 < lo <= hi < 2, "exponential series domain")

    # The omitted terms alternate with decreasing magnitude.
    def partial(x, n):
        acc = Q(1)
        for k in range(n, 0, -1):
            acc = 1 - acc * x / k
        return acc

    return partial(hi, 49), partial(lo, 48)


def _jet(row, width, right):
    """Four Taylor coefficients in physical x from Chebyshev endpoint derivatives."""
    answer = [Q(0)] * 4
    for n, coefficient in enumerate(row):
        term = coefficient if right or n % 2 == 0 else -coefficient
        for j in range(4):
            answer[j] += term
            # (1-x²)T'' - xT' + n²T = 0 evaluated after j derivatives.
            term *= (
                Q(2 if right else -2, (j + 1) * (2 * j + 1)) * (n * n - j * j) / width
            )
    return answer


def _product(f, g):
    return [sum(f[j] * g[k - j] for j in range(k + 1)) for k in range(4)]


def _far_jet(row, p):
    """Physical expansion at 4+h with 17^(-p/2) factored out."""
    z = [Q(0), Q(8, 17), Q(1, 17), Q(0)]

    def power(a):
        square = _product(z, z)
        cube = _product(square, z)
        return [
            int(i == 0) + a * (z[i] + (a - 1) * (square[i] / 2 + (a - 2) * cube[i] / 6))
            for i in range(4)
        ]

    # The local coordinate increment is y(4+h) - 1.
    delta = power(-(p - Q(1, 2)) / 2)
    delta[0] -= 1
    value = [Q(0)] * 4
    for a in reversed(_jet(row, Q(1), True)):
        value = _product(value, delta)
        value[0] += a
    return _product(value, power(-p / 2))


def _patch(jump, width, degree, reflect=False):
    """Represent t^(N-4) times a cubic in (t-1) in the shifted Chebyshev basis."""
    m = degree - 4
    polynomial = [Q(0)] * 4
    for k in range(4):
        # Truncated series of jump(width*s) * (1+s)^(-m).
        term = sum(
            jump[j] * width**j * (-1) ** (k - j) * comb(m + k - j - 1, k - j)
            for j in range(k + 1)
        )
        for j in range(k + 1):
            polynomial[j] += term * comb(k, j) * (-1) ** (k - j)
    patch = [Q(0)] * (degree + 1)
    for j, c in enumerate(polynomial):
        n = m + j
        for k in range(n + 1):
            weight = Q(comb(2 * n, n + k) * (1 if k == 0 else 2), 4**n)
            patch[k] += c * weight * (-1 if reflect and k % 2 else 1)
    return patch


def _traces(rows, far):
    """Slope at zero and left-minus-right Taylor coefficients at all four joins."""
    widths = [b - a for a, b in zip(EDGES, EDGES[1:])]
    left = [_jet(row, h, False) for row, h in zip(rows, widths)]
    right = [_jet(row, h, True) for row, h in zip(rows, widths)]
    return [left[0][1]] + [
        x - y for a, b in zip(right, left[1:] + [far]) for x, y in zip(a, b)
    ]


def _construct(rows, p):
    # Run once for the rational part and once for the coefficient of kappa.
    far = _far_jet(rows[-1], p)

    def component(finite, target):
        jumps = _traces(finite, target)
        patches = []
        for i in range(4):
            jump = [-x for x in jumps[1 + 4 * i : 5 + 4 * i]]
            patches.append(_patch(jump, EDGES[i + 1] - EDGES[i], DEGREES[i]))
        # In the reflected variable 1-t a physical slope -f'(0) needs +width*f'(0).
        origin = _patch([Q(0), jumps[0], Q(0), Q(0)], EDGES[1], DEGREES[0], True)
        patches[0] = [a + b for a, b in zip(patches[0], origin)]
        joined = [
            [a + b for a, b in zip(row, pad)] for row, pad in zip(finite, patches)
        ]
        trace = _traces(joined, target)
        _check(len(trace) == 17 and not any(trace), "nonzero joined trace")
        return joined, patches

    rational, dr = component(rows[:-1], [Q(0)] * 4)
    symbolic, ds = component([[Q(0)] * len(r) for r in rows[:-1]], far)
    _check(not any(any(row) for row in symbolic[:3]), "unexpected symbolic join")
    return rational + [rows[-1]], symbolic[3], dr, ds


def _digest(rows, symbolic, p, lam):
    rep = [[str(x) for x in row] for row in rows]
    rep[3] = [[str(x), str(y)] for x, y in zip(rows[3], symbolic, strict=True)]
    payload = [CAP_SHA, list(map(str, EDGES)), str(p), str(lam), rep]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def _compare(center, b, w):
    _check(
        len(center) == 231 and all(isinstance(x, Q) for x in center), "v3 coordinates"
    )
    _check(b["N_list"] == w["panel_degrees"] == list(DEGREES), "degrees")
    _check(b["alpha"] == w["alpha"] == "1/4", "alpha")
    _check(
        b["pin_panel"] == w["pin_panel"] == 3
        and b["c_pin_frac"] == w["c_pin_frac"] == [30647394, 10**8],
        "pin",
    )
    _check(
        b["edges_frac"]
        == w["panel_edges_frac"]
        == [[t.numerator, t.denominator] for t in EDGES],
        "edges",
    )
    _check(
        b["lean_rationals"]["r_lo"] == w["lean_rationals"]["r_lo"] == [59, 10**16],
        "v4 radius",
    )
    _check(w["source_cert_sha256"] == CAP_SHA, "cap identity")
    z = [_decode(x) for x in b["z_bar_exact"]]
    _check(
        len(z) == len(center) and b["z_bar_exact"][-2:] == w["z_bar_p_lam0_exact"],
        "v4 coordinates",
    )
    distance = sum(abs(x - y) for x, y in zip(z, center))
    _check(Q("2.413e-19") < distance < Q("2.414e-19"), "center distance")
    _check(distance + R3 < R4 and distance + R4 < UNIQUE, "two ball inclusions")
    rows = []
    pos = 0
    for n in DEGREES:
        rows.append(z[pos : pos + n + 1])
        pos += n + 1
    return distance, rows, z[-2], z[-1]


def verify(center, b, w, linear):
    """Inputs are decoded by the caller, who verifies the immutable Git blobs."""
    distance, rows, p, lam = _compare(center, b, w)
    joined, symbolic, dr, ds = _construct(rows, p)
    digest = _digest(joined, symbolic, p, lam)
    ball = linear["ball_inclusion"]
    _check(
        digest
        == w["reference_joined_sha256"]
        == linear["reference_joined_sha256"]
        == ball["reference_sha256"],
        "joined reference digest",
    )
    bounds = _power_interval(p)
    # Each |a+b*k| is convex. Summing its endpoint maxima is an upper bound.
    costs = [
        sum(max(abs(a + b * k) for k in bounds) for a, b in zip(x, y, strict=True))
        for x, y in zip(dr, ds, strict=True)
    ]
    limits = list(map(_decimal, w["delta_join_l1_by_panel"]))
    _check(len(limits) == 4 and not any(ds[2]), "third panel must be rational")
    deficit = costs[2] - limits[2]
    _check(Q("6.32e-34") < deficit < Q("6.33e-34"), "printed third-panel deficit")
    limits[2] = Q("4.928087366896448e-17")
    _check(
        all(cost <= limit for cost, limit in zip(costs, limits)),
        "join coefficient allowance",
    )
    total = _decimal(w["delta_join_l1_ub"])
    radius = _decimal(w["r_ref_ub"])
    _check(
        sum(limits)
        == Q("6.37769500185700989e-16")
        < total
        == Q("6.37769500185701e-16"),
        "aggregate allowance",
    )
    _check(R4 + total <= radius == Q("6.537769500185702e-15"), "joined allowance")
    _check(
        R4 <= _decimal(w["r_lo_ub"]) and _decimal(w["r_lo_ub"]) + total <= radius,
        "outward v4 radius",
    )
    for field in ("r_ref_ub", "r_lo_ub", "delta_join_l1_ub"):
        _check(_decimal(ball[field]) == _decimal(w[field]), "inconsistent " + field)
    joined_bound = R3 + distance + total
    _check(joined_bound < Q("2.2381e-15"), "transferred distance")
    return dict(
        distance=str(distance),
        traces=17,
        reference_sha256=digest,
        delta_join=str(total),
        panel_correction_limits=list(map(str, limits)),
        third_panel_deficit=str(deficit),
        joined_bound=str(joined_bound),
        v4_radius=str(R4),
        v4_reference_allowance=str(radius),
        v3_uniqueness=str(UNIQUE),
    )
