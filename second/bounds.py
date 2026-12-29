"""Exact implications of the profile and omitted-mode estimates.

verify consumes the v3 center and outward absolute coefficients of the joined
trial.  Its output is conditional on the scalar, matrix, trial, integral and
retained-derivative estimates checked by the caller.
"""

from fractions import Fraction as Q
from hashlib import sha256
from math import comb, isqrt


# Geometry, first omitted indices, projection weights and ordinary slope costs.
END = (Q(0), Q(1, 20), Q(1, 4), Q(1), Q(4))
CUT = (65, 33, 33, 49, 49)
WEIGHT = (100, 100, 100, 100, 20)
COST = (43, 27, 9, Q("3.5"), Q("1.14"))
SLOPE = tuple(map(Q, ("9.96e-20", "3.54e-21", "1.308e-18", "3.119e-18", "4.139e-18")))
LIMITS = tuple(map(Q, (".729505", ".694567", ".631026", ".390529", ".440507")))
CENTER_KEY = "db945b567aab4f2ed573b92ed2a46b16767fbb796052106e3b7e8fde23354bd7"
EPS, RADIUS, SHIFT = Q("1e-6"), Q("1e-4"), Q("1e-12")
PI, C, LAMBDA, V, B = Q(22, 7), Q(".666"), Q("3.14"), Q(".9999"), Q("1.27")


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def sqrt_bounds(x):
    """Adjacent 96-bit dyadics, coinciding for an exact dyadic root."""
    require(x >= 0, "negative radicand")
    scale = 1 << 96
    y = x * scale**2
    n = isqrt(y.numerator // y.denominator)
    return Q(n, scale), Q(n + (n * n < y), scale)


def top(x):
    return sqrt_bounds(x)[1]


def exp_bounds(x):
    """Partial sum through degree 40 and a geometric tail from degree 41."""
    require(0 <= x < 42, "exponential argument")
    term = total = Q(1)
    for j in range(1, 41):
        term = term * x / j
        total += term
    return total, total + term * x / 41 / (1 - x / Q(42))


def constants():
    # Machin, with even- and odd-length alternating sums.
    def atan(n):
        lower = sum(Q((-1) ** i, (2 * i + 1) * n ** (2 * i + 1)) for i in range(4))
        return lower, lower + Q(1, 9 * n**9)

    a, b = atan(5)
    c, d = atan(239)
    pi_lo = 16 * a - 4 * d
    require(Q("3.14") < pi_lo < 16 * b - 4 * c < PI, "pi bracket")
    # Monotonic AGM iteration, directed down for the lower limit.
    x, y = Q(1), sqrt_bounds(Q(1, 2))[0]
    for _ in range(3):
        x, y = (x + y) / 2, sqrt_bounds(x * y)[0]
    upper = (1 + top(Q(1, 2))) / 2
    require(pi_lo * y * y * C * C > 1 and PI * (upper * Q(".6")) ** 2 < 1, "AGM bounds")
    require(C < Q(".75") and LAMBDA < Q("3.2"), "kernel constants")
    require(top(2) / Q("3.14") < Q(".451") and Q(".578") ** 2 * 3 > 1, "Bessel")
    require(PI**2 < 3 * Q("1.83") ** 2, "cosine norm factor")


def split(center):
    require(len(center) == 231 and all(type(x) is Q for x in center), "v3 shape")
    key = sha256(" ".join(map(str, center)).encode("ascii")).hexdigest()
    require(key == CENTER_KEY, "v3 coefficient mismatch")
    panels = []
    start = 0
    for width in CUT:
        panels.append(center[start : start + width])
        start += width
    require(start == 229, "retained count")
    return panels, center[229], center[230]


def bernstein(row, panel):
    # Elevate T_k's signed even-binomial coefficients to degree 24.
    coeff = [Q(0)] * 25
    for k, value in enumerate(row[:25]):
        for j in range(k + 1):
            factor = value * (-1) ** (k - j) * comb(2 * k, 2 * j)
            for i in range(25 - k):
                coeff[j + i] += factor * comb(24 - k, i)
    return [
        v / comb(24, j) + EPS * (15 - 2 * panel - Q(j, 24)) / 16
        for j, v in enumerate(coeff)
    ]


def positivity(panels, p, lam):
    require(Q(".75") < p - EPS < p + EPS < 1, "real exponent")
    require(0 < lam - EPS < lam + EPS < 4, "real lambda")
    previous = None
    for i, row in enumerate(panels[:4]):
        trace = bernstein(row, i)
        require(all(a > b for a, b in zip(trace, trace[1:])), f"descent panel {i}")
        require(previous is None or previous > trace[0], f"left join {i}")
        error = EPS * (1 + Q(15 - 2 * i, 16)) + sum(map(abs, row[25:]))
        previous = trace[-1]
        require(error < 2 * EPS and previous - error > Q(".1"), f"finite margin {i}")
    g = panels[4]
    lower = g[0] - sum(map(abs, g[1:]))
    slope = 2 * sum(k * k * abs(v) for k, v in enumerate(g))
    require(lower - EPS > Q(".6") and slope < Q(".25"), "far amplitude")
    require((p - EPS) * lower > (p + EPS - Q(".5")) * slope, "far descent")
    # The join needs only a lower bound for 17^((p-eps)/2).
    # log 17 = 8 atanh(1/3) + 2 atanh(1/33), all terms positive.
    log_lo = sum((Q(8, 3**j) + Q(2, 33**j)) / j for j in range(1, 31, 2))
    power_lo = exp_bounds((p - EPS) * log_lo / 2)[0]
    require(previous * power_lo > sum(g), "far join")
    # H_0 error mass < (8 + 4) eps. H_x costs no more.
    require(1 - 4 * 2 * 12 * EPS > V, "real velocity")
    require(
        Q("3.2") * Q(".75") * 24 * EPS + 2 * Q("1e-45") < Q("1e-4"),
        "one-sided surrogate loss",
    )
    require(Q("3.81") - Q("1e-45") - Q("1e-4") > Q("3.8"), "far velocity anchor")


def kernels():
    # On |p-p0| <= .05, reciprocal disks give min Re(2/d) = 2/(d0+.05).
    require(2 / Q(".428") > Q("4.6") and 2 / Q(".327") < Q("6.2"), "q disk")
    require(Q("4.6") - Q("6.2") / 16 > 4 and Q(".327") / 2 > Q(".16"), "ratio exponent")
    require(Q("1.047") ** 4 > Q(17, 16) ** 3, "omega power")
    require(17**4 * Q(".65") ** 25 > 1, "complex source scale")
    require(17**377 * Q(".6") ** 2000 > 1, "real source scale")
    require(Q(".75") * Q(".65") * Q("1.047") / Q(".327") < Q("1.7"), "complex density")
    require(Q(".75") * Q(".6") * Q("1.047") / Q(".377") < B, "real density")
    require(4 * C < 3 and Q("1.7") * top(2) * 2 < 5, "finite target")
    require(END[1] ** 2 / 16 < Q(".01") and 4 / Q(".98") < 5, "D minus one")
    require(Q("1.7") * 5 * top(END[1] ** 3) / 16 < 1, "far to origin")
    require(Q(".75") * top(2) / 32 * 64 * 16 / 15 < Q("2.3"), "finite to far")
    require(Q("1.7") * top(2) * (2 + Q(32, 35)) < Q("7.1"), "far to far")
    for left, right in zip(END[1:], END[2:]):
        require(
            right <= 5 * left and (right - left) ** 2 < 4 * left * right, "panel aspect"
        )
    require(2 / Q(".378") > 5 and Q(".377") * 16 / 17 > Q(".35"), "real ratio exponent")
    require(
        Q(".75") / 32 * (Q("1.01") * top(Q(4, 3)) / 3 + Q(".51") * 64 * 16 / 15)
        < Q(".83"),
        "real finite to far",
    )
    require(
        B * PI * 11 / 16 < Q("2.75") and B * Q(".83") * PI * 11 / 16 < Q("2.29"),
        "real far to far",
    )
    require(Q(".83") + Q("2.29") < 4, "real W4")


def complex_ball(panels, p, lam):
    """Cauchy bounds, including both moving kernels and p ± 1e-12."""
    for j in (-1, 0, 1):
        require(Q(".877") < p + j * SHIFT < Q(".878"), "shifted exponent")
    require(Q("3.1") < lam < LAMBDA and lam + RADIUS < Q("3.2"), "center lambda")
    maxima = tuple(map(Q, ("1.01", "1.01", ".89", ".51", ".83")))
    minima = tuple(map(Q, (".98", ".87", ".45", ".11", ".65")))
    for i, row in enumerate(panels):
        rest = sum(map(abs, row[1:]))
        require(
            abs(row[0]) + rest < maxima[i] and row[0] - rest > minima[i],
            f"center coefficients panel {i}",
        )
    kernels()
    finite, far = maxima[0], maxima[4]
    # Rows u0, u on finite targets, W0 and W4. Both sources move for W4.
    rows = ((3, Q("1.7")), (3, 5), (3, 1), (Q("2.3"), Q("7.1")))
    delta = tuple(map(Q, (".0034", ".0092", ".0021", ".0182")))
    dlambda = tuple(map(Q, (".012", ".043", ".0072", ".06")))
    products = []
    for i, (m, n) in enumerate(rows):
        moving = n * far + (m * finite if i == 3 else 0)
        change = (m + n) * RADIUS + moving * RADIUS / (Q(".05") - RADIUS)
        require(change < delta[i], f"kernel variation {i}")
        old = m * finite + n * far if i != 3 else 5 * finite + 10 * far
        products.append(Q("3.2") * delta[i] + RADIUS * old)
    products[1] += products[0]  # V on finite panels includes the a term
    for i, value in enumerate(products):
        require(value < dlambda[i], f"lambda variation {i}")
    da, dv, dw0, dw4 = dlambda
    a, v = Q("7.98"), Q(".92")
    require(8 - da > a and 9 + da < 10 and 1 + 1 / a < Q("1.13"), "a and p hat")
    require(V - dv > Q(".956") and V - da - dw4 > v, "complex V")
    require(SHIFT < EPS < RADIUS, "shift in real ball")
    # Real shifted centers also have V>.9999 and W4<4 by positivity and kernels.
    require(
        Q(".35") * a * V > 2 and Q(".35") * Q("7.9") * Q(".999") > 2, "real denominator"
    )

    require(
        top(END[1]) * (Q("3.2") * (3 * finite + far) + dw0) / v < Q("3.1"),
        "origin slope",
    )
    require(top(END[1]) * dw0 / (v * V) < Q(".002"), "origin slope difference")
    require(
        (Q(".001") / PI) ** 2 > Q("1e-7") and exp_bounds(17)[0] > 10**7, "origin cutoff"
    )
    require(1 / V - 1 < Q(".000101"), "origin center log")
    require(
        Q("3.1") * Q(".001") + Q(".000101") * 17 + PI * Q(".002") < Q(".012"),
        "origin log",
    )
    require(
        1 / Q(".956") - 1 < Q(".047") and exp_bounds(Q("4.4"))[0] > 80,
        "finite log growth",
    )
    require(
        Q(".012") + Q(".047") * Q("4.4") < Q(".22")
        and exp_bounds(Q(".22"))[1] < Q("1.25"),
        "finite outputs",
    )

    require(Q("3.2") * (Q(".83") + Q("2.29")) + dw4 < Q("10.3"), "lambda W4")
    require(Q("10.3") / (a * v) < Q("1.41"), "J")
    cutoff = a - Q("10.3") * Q(".68")
    require(cutoff > 0 and exp_bounds(Q("2.2"))[0] > a / cutoff, "integrated J log")
    require(Q("2.2") / a + Q(".32") * Q("1.41") < Q(".73"), "integrated J")
    require(17 / (16 * (p - Q(".5") - RADIUS)) < Q("2.83"), "far multiplier")
    require(Q("2.83") * (Q("1.41") + Q("1.13") / 17) < Q("4.2"), "far y slope")
    require(Q("2.83") * (Q(".73") + Q("1.13") / 17) < Q("2.3"), "far total variation")
    require((p + RADIUS) / 2 < Q(".44") and 17**11 < Q("3.5") ** 25, "far power")
    require(Q("1.25") * Q("3.5") * exp_bounds(Q("2.3"))[1] < 44, "far output")
    norm = (
        Q("1.25") * (4 + Q("1.83") * Q("6.1"))
        + 44 * (1 + Q("1.83") * Q("2.1"))
        + Q("1.13")
    )
    require(norm < 240, "non-affine output")
    disk = Q("4.9e-5")
    require(EPS + 2 * disk < RADIUS and 240 / disk**2 < 10**11, "Hessian")
    ratio = (SHIFT / RADIUS) ** 2
    require(
        Q("3.1") / RADIUS == 31000 and Q("4.2") / RADIUS / 2 == 21000, "slope response"
    )
    require(31000 * ratio / (1 - ratio) < Q("4e-12"), "centered quotient")


def real_variations():
    """Real-axis margins in the variation estimates given the source error bounds."""
    # Bound cos(1/2) before squaring to obtain y. The powers below include this square.
    upper = 1 - Q(1, 8) + Q(1, 384)
    lower = upper - Q(1, 46080)
    require(upper**2000 < Q(17, 65) ** 189, "split x above eight")
    require(lower**4000 > (17 / (1 + Q("8.4") ** 2)) ** 377, "split x below 8.4")

    err = Q("1e-26")
    speed, d = Q("3.2"), Q(".378")
    # Each source direction occupies only one group of the complex table.
    # In the lambda column use (a-1)/lambda, (V-1)/lambda, W.
    require(
        speed * max(3 + 5, Q("1.7") + Q("7.1")) + speed * err < 50
        and max(9 / Q("3.1"), 4) + speed * err < 50,
        "unit responses",
    )
    v = Q(".999")
    require(
        V - err > v
        and Q("7.98") - err > Q("7.9")
        and Q("9.012") + err < 10
        and 4 + err < 5,
        "modeled fields",
    )
    require(
        2 * err / v**2 < Q("3e-26")
        and 2 * err * (1 / v**2 + 50 * 2 / v**3) < Q("1e-21"),
        "finite response error",
    )

    # N=L*+(a-1)VZ, E=d Omega a V. Contain both true and modeled values.
    require(speed * 5 + Q(9 * 11, 17) < 30 and d * 10 * 11 < 50, "far quotient")
    require(
        50 + Q(50 * (11 + 9), 17) < 200 and d * 50 * (11 + 10) < 500,
        "far quotient variations",
    )
    absolute, variation = Q("1e-24"), Q("1e-23")
    require(
        err * max(speed + Q(11 + 9, 17), d * (11 + 10)) < absolute
        and err * max(speed + Q(11 + 9 + 2 * 50, 17), d * (11 + 10 + 2 * 50))
        < variation,
        "far numerator and denominator errors",
    )
    # On E>=2 the inverse and inverse square have derivative bounded by 1/4.
    slope = absolute * (Q(1, 2) + Q(30, 4))
    response = (
        variation / 2
        + 200 * absolute / 4
        + (500 * absolute + 30 * variation) / 4
        + 30 * 500 * absolute / 4
    )
    require(slope < Q("1e-22") and response < Q("1e-18"), "far response error")
    require(
        Q("1e-22") / SHIFT + Q("4e-12") < Q("1e-9") and 31000 + Q("1e-9") < 10**5,
        "modeled angular slope",
    )


def origin_squared(k, h, multiplier):
    require(Q(2, 4 * k * k - 1) < Q(".002") * 4 / k, "origin absorption")
    require(exp_bounds(Q("3.5"))[0] > Q(k, 2), "origin logarithm")
    tail = Q("1.002") ** 2 * 16 / k * (Q("3.5") + Q(1, 2) - Q(1, k))
    return 2 * PI * multiplier**2 * h * (Q(32, k) + tail)


def angular_rows():
    """Upper bounds on R_mi for each entire input family k >= CUT[m]."""
    L = LAMBDA * C / V**2
    variation = (Q(".45"), 1, 1, 2, 2)
    require(
        top(END[1]) <= variation[0] and Q(".6") / Q(".377") * 17 / 16 < 2,
        "origin and far scalar variations",
    )
    for i in range(1, 4):
        require(
            2 * (top(END[i + 1]) - sqrt_bounds(END[i])[0]) <= variation[i],
            f"moment variation panel {i}",
        )
    require(
        max(x / Q(k) for x, k in zip(variation, CUT)) <= Q(2, 49), "scalar response"
    )
    result = []
    for m, k in enumerate(CUT):
        row = []
        if m < 4:
            b, c = END[m : m + 2]
            h = c - b
            G = 2 * top(h) / k
            U = (
                2 * top(h) / (4 * k * k - 1)
                if not b
                else 2 * (top(c) - sqrt_bounds(b)[0]) / k
            )
            u, v = C * U, C * G
        else:
            u, v = Q(2, k), Q("2.75")
        for i, (left, right) in enumerate(zip(END, END[1:])):
            H = right - left
            if m == 4:
                bound = PI * LAMBDA * B / (V**2 * k) * right * top(H) / 8
            elif i < m:
                bound = PI * L * G * H * right / (2 * b * b)
            elif i > m:
                bound = PI * L * (G + U)
            elif m > 0:
                bound = PI * L * (2 * top(2 * h / k) + U)
            else:
                bound = top(origin_squared(k, h, L))
            row.append(bound)
        den = Q("3.8") ** 2
        coeff = Q(1, 17 * 64) + Q("3.2") * 4 * 18 / (64 * den)
        row.append(PI * LAMBDA / Q(".7") * (v / den + u * coeff))
        result.append(row)
    return result


def projection(trial_abs):
    """Costs of the *extra* weight on every omitted product coefficient."""
    require(len(trial_abs) == 5, "trial panel count")
    total = tail = extra = Q(0)
    prices = []
    for i, row in enumerate(trial_abs):
        require(len(row) == (67, 35, 35, 51, 113)[i], f"trial length {i}")
        require(all(type(t) is Q and t >= 0 for t in row), f"trial magnitudes {i}")
        mass = sum(row)
        require((Q(".65") if i == 4 else Q(".11")) < mass < Q("1.1"), f"trial mass {i}")
        total += mass
        delta = sum(row[13:])
        tau = sum(row[CUT[i] :])
        tail += tau
        extra += (WEIGHT[i] - 1) * tau
        # For 1 <= j <= N-12 the prefix through degree 12 never leaks.
        D = Q(".451") * top(2 * delta**2 + mass**2 / (CUT[i] - 1 - 12))
        prices.append((WEIGHT[i] - 1) * D)
    require(total < Q("4.22") and tail < Q("1.42e-17"), "total trial budgets")
    return extra, prices


def weighted_residual(extra, prices):
    # Numerical assumptions from the residual, trial and the finite matrix.
    s = sum(SLOPE)
    e = s + Q(".578") * max(SLOPE)
    require(
        s < Q("8.67e-18") and max(SLOPE) < Q("4.14e-18") and e < Q("1.107e-17"),
        "log defect",
    )
    require(
        Q("1.1") * (exp_bounds(Q("1.107e-17"))[1] - 1) < Q("1.22e-17"),
        "output difference",
    )
    linear = sum(b * r for b, r in zip(COST, SLOPE))
    require(linear < Q("3.18e-17"), "linear defect")
    ordinary = (
        Q("5e-18")
        + 45 * Q("1e-24")
        + Q("1.42e-17")
        + Q("3.18e-17")
        + 45 * Q("4.22") * Q("4e-16") ** 2
    )
    require(ordinary < Q("5.11e-17") and e < Q("4e-16") < 1, "ordinary residual")
    nonlinear = sum((w - 1) * Q("1.1") * e**2 for w in WEIGHT)
    weighted = (
        Q("5.11e-17")
        + extra * (1 + s)
        + nonlinear
        + sum(charge * r for charge, r in zip(prices, SLOPE))
    )
    require(weighted < Q("3.5e-16"), "weighted residual")
    return weighted


def weighted_columns(extra, prices):
    # A_S has norm <=45, and A is identity on the omitted coordinates.
    require(max(45, *WEIGHT) == 100 and min(WEIGHT) >= 1, "weight equivalence")
    scalar = Q("1.765") * Q("3.2") * Q(".75") * Q(2, 49) / 64
    require(scalar < Q(".00271"), "scalar column")
    normalized = []
    for i, row in enumerate(angular_rows()):
        function = sum(
            (b + extra + charge) * r for b, charge, r in zip(COST, prices, row)
        )
        error = 100 * Q("1.22e-17") * (5 + Q(".578")) * sum(row)
        bound = (function + error + scalar) / WEIGHT[i]
        require(bound < LIMITS[i], f"omitted source {i}")
        normalized.append(bound)
    leakage = Q(".00652")
    ordinary = Q("7e-6") + 45 * (Q(".000342") + Q("2e-17")) + leakage
    require(ordinary < Q(".022"), "retained ordinary column")
    retained = Q(".022") + (max(WEIGHT) - 1) * leakage
    require(
        retained == Q(".66748") and max(retained, *LIMITS) < Q(".75"),
        "weighted derivative",
    )
    return normalized


def contraction():
    Y, Z = Q("3.5e-16"), Q(".75")
    curvature = max(45, *WEIGHT) * 10**11
    r, target, unique = Q("1.6e-15"), Q("3.10e-15"), Q("2e-14")
    require(0 < r < target < unique < EPS and Z < 1, "neighborhoods")
    lipschitz = Z + curvature * r
    ratio = Y / r + lipschitz
    wide = Y / target + Z + curvature * target
    uniqueness = Z + curvature * unique
    require(lipschitz == Q(".766") and ratio == Q(".98475") < 1, "self mapping")
    require(
        wide == Q(27711, 31000) < 1 and uniqueness == Q(".95") < 1,
        "target and ordinary uniqueness",
    )
    # Conditional on the two independent distance estimates in the auxiliary transfer calculation.
    distance, correction, v4 = Q("2.414e-19"), Q("6.3777e-16"), Q("5.9e-15")
    require(r + distance < v4 and v4 + distance < unique, "nested v4 ball")
    require(r + distance + correction < Q("2.2381e-15"), "joined reference")
    return {
        "Y_star_lt": str(Y),
        "Z_star_lt": str(Z),
        "weighted_curvature_le": curvature,
        "weighted_radius": str(r),
        "weighted_lipschitz_le": str(lipschitz),
        "image_ratio_le": str(ratio),
        "target_image_ratio_le": str(wide),
        "ordinary_uniqueness_radius": str(unique),
        "ordinary_ball_weighted_lipschitz_le": str(uniqueness),
        "conditional_v4_radius": str(v4),
        "conditional_joined_distance_lt": "2.2381e-15",
    }


def units_up(x, scale):
    return -((-x * scale) // 1)


def verify(center, trial_abs):
    """Return the bound implications. Premises and coordinate order as in the paper."""
    constants()
    panels, p, lam = split(center)
    positivity(panels, p, lam)
    complex_ball(panels, p, lam)
    real_variations()
    extra, prices = projection(trial_abs)
    y = weighted_residual(extra, prices)
    columns = weighted_columns(extra, prices)
    return {
        "real_radius": "1e-6",
        "finite_f_gt": "0.1",
        "g_gt": "0.6",
        "a_gt": 1,
        "V_gt": str(V),
        "complex_radius": "1e-4",
        "ordinary_hessian_lt": 10**11,
        "omitted_start": list(CUT),
        "omitted_weights": list(WEIGHT),
        "normalized_omitted_le_1e-12": [units_up(x, 10**12) for x in columns],
        "weighted_residual_le_1e-24": units_up(y, 10**24),
        "retained_weighted_lt": "0.66748",
        **contraction(),
    }
