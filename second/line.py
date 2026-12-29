"""Integer Schur certificates for the whole logarithmic line, including both half-lines.

Uses the positivity comparison in the manuscript and the weighted contraction's
ordinary radius. These are independent premises for the coefficient bounds.
"""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate
from math import ceil, factorial, isqrt, lcm
from operator import mul

START, STOP = -320, 256
SPAN = STOP - START
GRID = 1 << 256  # elementary functions
UNIT = 10**12  # positive multipliers, masses
EPS = Q("1.6e-15")
B = Q("2.092")
P = Q("1.001")
SHIFT = Q("0.00011")
EDGES = (Q(0), Q(1, 20), Q(1, 4), Q(1), Q(4))
CUTS = (0, 65, 98, 131, 180, 229)


def _require(condition, why):
    if not condition:
        raise ValueError(why)


def _up(x, y):
    return -(-x // y)


def _base():
    # Successive terms after 18 have ratio < 1/2.
    part = sum(Q(1, 4096**j * factorial(j)) for j in range(19))
    return int(GRID * part), ceil(GRID * (part + Q(2, 4096**19 * factorial(19))))


@lru_cache(maxsize=4096)
def _exp(n):
    """Outward scaled integer enclosure of exp(n / 4096)."""
    if n == 0:
        return GRID, GRID
    if n == 1:
        return _base()
    if n < 0:
        lo, hi = _exp(-n)
        return GRID**2 // hi, _up(GRID**2, lo)
    a, b = _exp(n // 2)
    c, d = _exp(n - n // 2)
    return a * c // GRID, _up(b * d, GRID)


def _value(row, t):
    """Evaluate the Chebyshev series by exact homogeneous integer recurrence."""
    scale = lcm(*(x.denominator for x in row))
    n, d = t.numerator, t.denominator
    prev, cur = 1, n
    total = int(scale * row[0]) * d + int(scale * row[1]) * n
    for x in row[2:]:
        prev, cur = cur, 2 * n * cur - d * d * prev
        total = total * d + int(scale * x) * cur
    return Q(total, scale * d ** (len(row) - 1))


def _samples(rows):
    # Only the center polynomial is differentiated for the abscissa error.
    for row, a, b in zip(rows, EDGES, EDGES[1:]):
        _require(
            2 * sum(i * i * abs(x) for i, x in enumerate(row)) < 10**6 * (b - a),
            "panel derivative",
        )
    samples = {}
    for j in range(START, 45):
        low, high = _exp(128 * j)
        x = Q(low >> 176, 1 << 80)
        y = Q(high, GRID)
        _require(0 < x <= y <= x + Q("2e-22"), "abscissa enclosure")
        for row, a, b in zip(rows, EDGES, EDGES[1:]):
            if a <= x and y <= b:
                value = _value(row, (2 * x - a - b) / (b - a))
                # Drop large recurrence denominators only after exact evaluation.
                low = Q((value.numerator << 96) // value.denominator, 1 << 96)
                err = EPS + Q("2e-16")
                samples[j] = low - err, low + Q(1, 1 << 96) + err
                _require(low > err, "nonpositive profile sample")
                break
        else:
            raise ValueError("abscissa not enclosed in one finite panel")
    _require(_exp(128 * 44)[1] < 4 * GRID < _exp(128 * 45)[0], "last finite sample")
    return samples


def _constants(p, lam):
    _require(Q(7, 8) < p - EPS and p + EPS < Q("0.878"), "spectral p")
    _require(Q("3.1") < lam - EPS and lam + EPS < Q("3.19"), "spectral lambda")
    # AGM(1,1/sqrt(2)) is above the second geometric iterate.
    g0, g1 = Q("0.7071"), Q("0.8408")
    _require(g0**2 < Q(1, 2) and g1**2 < g0, "AGM lower bounds")
    _require((lam + EPS) ** 2 < B**2 * Q("3.14") * (1 + g0) * g1 / 2, "spectral B")
    _require(
        1 / (1 - 24 * Q("1e-6") * B) < P and 24 * Q("1e-6") * B * P**2 < SHIFT,
        "comparison constants",
    )
    _require((P - Q(1, 2)) / 32 < Q(65, 4096), "cell growth")


def _coefficients(center):
    _require(
        len(center) == 231 and all(isinstance(q, Q) for q in center), "v3 coordinates"
    )
    _constants(*center[-2:])
    rows = [center[a:b] for a, b in zip(CUTS, CUTS[1:])]
    _require(sum(map(abs, rows[0])) + EPS < Q("1.02"), "first panel norm")
    _require(sum(map(abs, rows[-1])) + EPS < Q("0.84"), "far panel norm")
    _require(_exp(128 * (START + 1))[1] <= EDGES[1] * GRID, "first panel tail")
    sample = _samples(rows)
    aa, mm = [], []
    prev = None
    for j in range(START, STOP + 1):
        if j == START:
            p = P
            m = Q("1.02") * _exp((START + 1) * 64)[1] / GRID
        elif j <= 44:
            u = sample[j][1]
            p = min(P, 1 + 32 * (u / sample[j - 1][0] - 1) + SHIFT)
            m = u * _exp(64 * j + 65)[1] / GRID
        else:
            p = prev
            m = Q("0.84") * _exp(-48 * j)[1] / GRID
        _require(0 < p <= P and m > 0, "invalid cell upper bound")
        aa.append(ceil(UNIT * B * p * p))
        mm.append(ceil(UNIT * m))
        prev = p
    return aa, mm


def _lag_point(low, high):
    """From w=exp(-u/2) enclose D, F=w^5 D and w^3. Everything scaled by GRID."""
    _require(0 < low <= high < GRID, "lag endpoint")
    # D^{-2} = s (1+sqrt(s))/2, s = 1-w^4.
    s_lo = GRID - _up(high**4, GRID**3)
    s_hi = GRID - low**4 // GRID**3
    root_lo = isqrt(s_lo * GRID)
    root_hi = isqrt(s_hi * GRID) + 1
    den_lo = isqrt(s_lo * (GRID + root_lo) // 2)
    den_hi = isqrt(s_hi * (GRID + root_hi) // 2) + 1
    _require(den_lo > 0, "degenerate kernel denominator")
    d_lo, d_hi = GRID**2 // den_hi, _up(GRID**2, den_lo)
    f_lo, f_hi = low**5 * d_lo // GRID**5, _up(high**5 * d_hi, GRID**5)
    return d_hi, f_lo, f_hi, low**3 // GRID**2, _up(high**3, GRID**2)


def _masses(parts):
    _require(type(parts) is int and parts in (16, 32), "need 16 or 32 subdivisions")
    # Width 1/N, and an elementary step for exp(-u/2).
    n = 32 * parts
    step_lo, step_hi = _exp(-2048 // n)
    # Bound the singular first subinterval by the integrated square root majorant.
    neg0 = 2 * (isqrt((_exp(4096 // n)[1] * GRID) // n) + 1)
    pos0 = _up(neg0 * _exp(6144 // n)[1], GRID)
    low, high = step_lo, step_hi
    previous = _lag_point(low, high)
    neg, pos = [], []
    for bin_index in range(SPAN):
        p_sum = n * pos0 if bin_index == 0 else 0
        m_sum = n * neg0 if bin_index == 0 else 0
        for _ in range(int(bin_index == 0), parts):
            low, high = low * step_lo // GRID, _up(high * step_hi, GRID)
            current = _lag_point(low, high)
            d_left, _, f_left, _, w3_left = previous
            _, f_right, _, w3_right, _ = current
            # Integrand ceilings scaled by GRID. The remaining width 1/n is exact.
            p_sum += _up((d_left - GRID) * GRID, w3_right)
            m_sum += _up(w3_left * max(f_left - GRID, GRID - f_right), GRID)
            previous = current
        pos.append(_up(UNIT * p_sum, n * GRID))
        neg.append(_up(UNIT * m_sum, n * GRID))
    _require(previous[2] < GRID, "F(18)")
    root = isqrt((GRID - _exp(-18 * 4096)[1]) * GRID)
    rem = 2 * Q(_exp(-9 * 4096)[1], root) + Q(2, 3) * Q(_exp(-27 * 4096)[1], GRID)
    tail = ceil(UNIT * rem)
    _require(0 < tail < UNIT * Q("0.000247"), "infinite lag tails")
    return neg[::-1] + pos, tail


def _convolve(v, b, tail):
    """Bound C(v,b) in integer units. b is ordered by increasing signed lag."""
    count = len(v) - 1
    _require(
        count > 0 and len(b) == 2 * count and min(v) > 0 and min(b) > 0 and tail > 0,
        "invalid convolution",
    )
    extra = tail * max(v)
    # On the two unbounded rows take maxima over all possible starting points.
    prefix = list(accumulate(v, max))
    suffix = list(accumulate(reversed(v), max))[::-1]
    left = extra + v[0] * sum(b[:count]) + sum(map(mul, prefix[1:], b[count:]))
    right = extra + v[-1] * sum(b[count:]) + sum(map(mul, suffix[:-1], b[:count]))
    # Adjacent cell maxima clamped outside [0,count], for k=1-count,...,2*count-2.
    adjacent = [v[0]] * (count - 1) + list(map(max, v, v[1:])) + [v[-1]] * (count - 1)
    return (
        [left]
        + [
            extra + sum(map(mul, b, adjacent[i - 1 : i - 1 + 2 * count]))
            for i in range(1, count)
        ]
        + [right]
    )


def _numerators(a, m, b, tail, w):
    _require(
        len(a) == len(m) == len(w) == SPAN + 1 and len(b) == 2 * SPAN,
        "Schur dimensions",
    )
    _require(
        all(type(x) is int and x > 0 for x in (*a, *m, *b, tail, *w)),
        "positive integer bounds and weights",
    )
    f = _convolve(list(map(mul, m, w)), b, tail)
    g = _convolve(list(map(mul, a, w)), b[::-1], tail)
    return [x * y + v * u for x, y, v, u in zip(a, f, m, g, strict=True)]


def _certify(a, m, b, tail, w):
    numerators = _numerators(a, m, b, tail, w)
    ratios = [Q(x, 2 * UNIT**3 * y) for x, y in zip(numerators, w, strict=True)]
    _require(
        len(ratios) == 577 and all(5 * r < 7 for r in ratios),
        "Schur row at or above 7/5",
    )
    return ratios


def verify(center, parts):
    """Construct new integer weights, then test all rows independently of convergence."""
    b, tail = _masses(parts)
    a, m = _coefficients(center)
    w = [1] * (SPAN + 1)
    for _ in range(12):
        raw = _numerators(a, m, b, tail, w)
        top = max(raw)
        w = [10**6 + (UNIT * x) // top for x in raw]
    ratios = _certify(a, m, b, tail, w)
    worst = max(ratios)
    up = ceil(worst * UNIT)
    return dict(
        parts=parts,
        rows=len(ratios),
        max_ratio=str(worst),
        max_ratio_upper=f"{up // UNIT}.{up % UNIT:012d}",
        worst_cell=START + ratios.index(worst),
        tail_ratios=[str(ratios[0]), str(ratios[-1])],
        weights=w,
        coefficients=dict(
            B=str(B),
            P=str(P),
            p=[str(center[-2] - EPS), str(center[-2] + EPS)],
            lam=[str(center[-1] - EPS), str(center[-1] + EPS)],
            max_A=str(Q(max(a), UNIT)),
            max_m=str(Q(max(m), UNIT)),
        ),
        joint_lag_tail=str(Q(tail, UNIT)),
        signed_bins=len(b),
    )
