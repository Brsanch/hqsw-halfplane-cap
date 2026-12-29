"""Finite and scalar checks for the normalized 231-coordinate map.

Only the two scalar rows use the archived radii. The function midpoint arrays
are comparison data, with no assumption of a function enclosure.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import comb, isqrt, lcm
from operator import mul

DEGREES = (64, 32, 32, 48, 48)
TRIAL = (66, 34, 34, 50, 112)
OFFSETS = (0, 65, 98, 131, 180)
SIZE = 231
PIN = F(30647394, 10**8)
TARGETS = (F(43), F(27), F(9), F("3.5"), F("1.14"))


def _require(condition, what):
    if not condition:
        raise ValueError(what)


def _list(items, size, name):
    _require(type(items) is list and len(items) == size, f"wrong shape of {name}")
    return items


def _entry(triple):
    sign, n, exponent = _list(triple, 3, "dyadic")
    _require(
        all(type(t) is int for t in triple)
        and sign in (0, 1)
        and 0 <= n < 2**512
        and -512 <= exponent <= 0
        and (n % 2 or triple == [0, 0, 0]),
        "invalid dyadic in v3 block",
    )
    return F(-n if sign else n, 1 << -exponent)


def _vector(row):
    return [_entry(t) for t in _list(row, SIZE, "row")]


def _integers(row):
    """Clear denominators on this row or input vector only."""
    scale = lcm(*(v.denominator for v in row))
    return [v.numerator * (scale // v.denominator) for v in row], scale


class _Matrix:
    def __init__(self, values):
        self.rows = [_integers(r) for r in values]
        self.weights = [sum(map(abs, c)) for c in zip(*values, strict=True)]

    def norm(self, vector, subtract_basis=None):
        """Exact output 1-norm, optionally after subtracting a unit vector."""
        _require(len(vector) == len(self.weights), "matrix input size")
        v, scale = _integers(vector)
        result = F(0)
        for i, (row, factor) in enumerate(self.rows):
            numerator = sum(map(mul, row, v))
            denominator = factor * scale
            if i == subtract_basis:
                numerator -= denominator
            result += F(abs(numerator), denominator)
        return result


# Fixed-point intervals on a decimal grid. Every division below rounds outward.
_UNIT = 10**140


@dataclass(frozen=True)
class _I:
    lo: int
    hi: int

    def __post_init__(self):
        _require(self.lo <= self.hi, "inverted interval")

    @classmethod
    def ratio(cls, n, d):
        _require(d > 0, "nonpositive denominator")
        return cls(n * _UNIT // d, -((-n * _UNIT) // d))

    def __add__(self, other):
        z = _box(other)
        return _I(self.lo + z.lo, self.hi + z.hi)

    __radd__ = __add__

    def __neg__(self):
        return _I(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        z = _box(other)
        products = (self.lo * z.lo, self.lo * z.hi, self.hi * z.lo, self.hi * z.hi)
        return _I(min(products) // _UNIT, -((-max(products)) // _UNIT))

    __rmul__ = __mul__

    def inverse(self):
        _require(self.lo > 0, "reciprocal requires strict positivity")
        return _I(_UNIT**2 // self.hi, -((-(_UNIT**2)) // self.lo))

    def root(self):
        _require(self.lo >= 0, "negative square-root argument")
        return _I(isqrt(self.lo * _UNIT), isqrt(self.hi * _UNIT) + 1)

    def bounds(self):
        return F(self.lo, _UNIT), F(self.hi, _UNIT)


def _box(x):
    if isinstance(x, _I):
        return x
    _require(type(x) in (F, int), "expected exact scalar")
    return _I.ratio(x.numerator, x.denominator)


def _pi():
    # 6 asin(1/2). Successive positive terms have ratio below 1/4.
    n = 200
    partial = sum(F(3 * comb(2 * j, j), 16**j * (2 * j + 1)) for j in range(n))
    return _box(partial) + _I(0, _box(F(4, 4**n)).hi)


def _constant(pi):
    lower = _box(F(1, 2)).root()
    upper = _box(1)
    for _ in range(8):
        lower, upper = (lower * upper).root(), (lower + upper) * F(1, 2)
    agm = _I(lower.lo, upper.hi)
    return (pi.root() * agm).inverse()


def _log_ratio(x):
    # log((1+x)/(1-x)), with a geometric upper bound after 180 terms.
    _require(0 < x < 1, "log ratio parameter")
    n = 180
    value = sum(2 * x ** (2 * j + 1) / (2 * j + 1) for j in range(n))
    error = 2 * x ** (2 * n + 1) / ((2 * n + 1) * (1 - x * x))
    return _box(value) + _I(0, _box(error).hi)


def _exp_negative(x):
    _require(0 < x.lo <= x.hi < _UNIT, "exponential argument outside (0,1)")
    term = total = _box(1)
    for j in range(1, 100):
        term = term * x * F(1, j)
        total += term
    # Term 100 and later have successive ratios below 1/2.
    return (total + _I(0, (term * x * F(2, 100)).hi)).inverse()


def _chebyshev(k):
    """Coefficients in t of T_k(2t-1), from its binomial expansion."""
    if not k:
        return (1,)
    return tuple(
        (-1) ** (k - j) * k * 4**j * comb(k + j, 2 * j) // (k + j) for j in range(k + 1)
    )


def _finite(left, right, degree):
    # Integrate the derivative of t^n sqrt(x) for t=(x-left)/(right-left).
    # The resulting recurrence is on powers of t, before the basis change.
    top = 2 * _box(right).root()
    powers = [top - 2 * _box(left).root()]
    for n in range(1, degree + 1):
        powers.append(
            (top - powers[-1] * (2 * n * left / (right - left))) * F(1, 2 * n + 1)
        )
    return [
        sum(c * powers[j] for j, c in enumerate(_chebyshev(k)))
        for k in range(degree + 1)
    ]


def _mellin(r, polys):
    """Sum the integer monomials over common denominators, without rounding.

    The primitive of t^(r+m) at 1 is d/(n+(m+1)d) for r=n/d.
    Its r derivative is the negative square of this fraction.
    """
    n, d = r.numerator, r.denominator
    den = [n + (j + 1) * d for j in range(len(polys))]
    common = lcm(*den)
    values = [d * (common // u) for u in den]
    slopes = [-v * v for v in values]
    for k, coefs in enumerate(polys):
        _require(len(coefs) == k + 1, "Mellin degree")
        yield (
            _I.ratio(sum(map(mul, coefs, values)), common),
            _I.ratio(sum(map(mul, coefs, slopes)), common**2),
        )


def _far(p, degree):
    d = p - F(1, 2)
    q = 2 / d
    dq = -2 / (d * d)
    # 17 = (5/2)^3 (136/125).
    log17 = 3 * _log_ratio(F(3, 7)) + _log_ratio(F(11, 261))
    scale = _exp_negative(log17 * (d / 2)) * (1 / d)
    dscale = -scale * (log17 * F(1, 2) + 1 / d)
    polys = [_chebyshev(k) for k in range(degree + 1)]
    vals = [_box(0)] * len(polys)
    slopes = [_box(0)] * len(polys)
    weight = F(1)
    count = 42
    for j in range(count):
        for k, (value, slope) in enumerate(_mellin(q * j, polys)):
            vals[k] += value * weight
            slopes[k] += slope * (weight * dq * j)
        weight *= F(4 * j + 3, 68 * (j + 1))
    tail = F(17, 16 * 17**count)
    ev = _box(tail).hi
    es = _box(tail * abs(dq) * (count + F(1, 16))).hi
    vals = [v + _I(-ev, ev) for v in vals]
    slopes = [s + _I(-es, es) for s in slopes]
    return (
        [scale * v for v in vals],
        [scale * s + dscale * v for v, s in zip(vals, slopes, strict=True)],
    )


def _scalar_rows(z):
    p, lam = z[-2:]
    _require(F(".877") < p < F(".878") and F("3.1") < lam < F("3.19"), "scalar center")
    pi = _pi()
    c = _constant(pi)
    _require(c.lo > _UNIT * 6 // 10 and c.hi < _UNIT * 3 // 4, "C range")
    _require(F(".451") ** 2 * pi.bounds()[0] ** 2 > 2, "Bessel constant")
    endpoints = (F(0), F(1, 20), F(1, 4), F(1), F(4))
    moments = []
    for i in range(4):
        moments.extend(_finite(endpoints[i], endpoints[i + 1], DEGREES[i]))
    far, deriv = _far(p, DEGREES[-1])
    moments.extend(far)
    integral = sum(v * x for v, x in zip(moments, z[:-2], strict=True))
    dintegral = sum(v * x for v, x in zip(deriv, z[OFFSETS[-1] : -2], strict=True))
    a = 1 + c * lam * integral
    _require(8 * _UNIT < a.lo and a.hi < 9 * _UNIT, "a range")
    inv = a.inverse()
    f = [inv + (p - 1), _box(z[131] - PIN)]
    factor = -c * inv * inv
    first = [factor * lam * m for m in moments] + [
        1 + factor * lam * dintegral,
        factor * integral,
    ]
    second = [_box(int(i == 131)) for i in range(SIZE)]
    return a, f, [first, second]


def _contained(value, center, radius, name):
    lo, hi = value.bounds()
    _require(
        center - radius <= lo <= hi <= center + radius, f"scalar containment {name}"
    )


def _check_scalars(z, fmid, jmid, frad, jrad):
    a, f, j = _scalar_rows(z)
    count = 0
    for row in range(2):
        _contained(f[row], fmid[row - 2], frad[row], f"residual {row}")
        for col, val in enumerate(_list(j[row], SIZE, "scalar Jacobian")):
            _contained(val, jmid[row - 2][col], jrad[row][col], f"Jacobian {row},{col}")
            count += 1
    ef = sum(frad)
    ej = max(map(sum, zip(*jrad, strict=True)))
    _require(ef < F("1e-24") and ej < F("2e-17"), "scalar uncertainty")
    return {
        "a_interval": [str(t) for t in a.bounds()],
        "residual_entries": len(f),
        "jacobian_entries": count,
        "residual_radius_sum": str(ef),
        "jacobian_radius_max_column_sum": str(ej),
    }


def _multiply_mode(coeffs, k):
    """Apply T_k and keep all product modes, with their signs."""
    values = [F(0)] * (len(coeffs) + k)
    for j, v in enumerate(coeffs):
        values[j + k] += v / 2
        values[abs(j - k)] += v / 2
    return values


def _cost_squared(matrix, i, signed, moduli, tail):
    n = DEGREES[i]
    start = OFFSETS[i]
    stop = start + n + 1
    weight = matrix.weights[start:stop]
    last = n + TRIAL[i]
    energy = F(0)
    for k in range(1, 13):
        poly = _multiply_mode(signed, k)
        kept = [F(0)] * SIZE
        kept[start:stop] = poly[: n + 1]
        c = matrix.norm(kept) + sum(map(abs, poly[n + 1 :])) + 45 * tail
        energy += (c / k) ** 2
    # Weights beyond n are one because A is the identity there.
    weight.extend([F(1)] * (last + TRIAL[i] - n))
    for k in range(13, last + 1):
        twice = sum(
            v * (weight[k + j] + weight[abs(k - j)]) for j, v in enumerate(moduli)
        )
        energy += (twice / (2 * k)) ** 2
    return energy + sum(moduli) ** 2 / last


def _root_ceiling(value):
    _require(value >= 0, "negative energy")
    scale = 10**35
    return F(1 + isqrt(value.numerator * scale**2 // value.denominator), scale)


def _upper_decimal(x):
    _require(x >= 0, "negative reported bound")
    digits = 36
    scale = 10**digits
    q, r = divmod(-((-x.numerator * scale) // x.denominator), scale)
    return f"{q}.{r:0{digits}d}"


def _comparison(matrix, z, fmid, trial_abs):
    _list(trial_abs, 5, "trial panels")
    retained = [a - b for a, b in zip(z[:-2], fmid[:-2], strict=True)]
    tail = F(0)
    for i, (n, m, start) in enumerate(zip(DEGREES, TRIAL, OFFSETS, strict=True)):
        mods = _list(trial_abs[i], m + 1, f"trial {i}")
        _require(all(type(v) is F and v >= 0 for v in mods), "invalid trial modulus")
        _require(
            all(mods[j] >= abs(retained[start + j]) for j in range(n + 1)),
            "retained trial mismatch",
        )
        tail += sum(mods[n + 1 :])
    _require(tail < F("1.42e-17"), "trial tail")
    means = []
    for start in OFFSETS:
        vector = [F(0)] * start + retained[start:] + [F(0), F(0)]
        means.append(matrix.norm(vector) + tail)
    means.append(F(0))
    costs = []
    for i, (n, start) in enumerate(zip(DEGREES, OFFSETS, strict=True)):
        left, right = means[i : i + 2]
        mean = _root_ceiling((left * left + left * right + right * right) / 3)
        # Cap denominator growth from the symbolic join by rounding up only.
        mods = [
            F(-((-v.numerator * 10**60) // v.denominator), 10**60) for v in trial_abs[i]
        ]
        energy = _cost_squared(matrix, i, retained[start : start + n + 1], mods, tail)
        cost = mean + F(".451") * _root_ceiling(energy)
        _require(cost <= TARGETS[i], f"trial multiplier {i}")
        costs.append(cost)
    return {
        "mean_norm_upper": [_upper_decimal(v) for v in means[:-1]],
        "multiplier_upper": [_upper_decimal(v) for v in costs],
        "omitted_norm_upper": _upper_decimal(tail),
    }


def verify(data, trial_abs):
    """Verify finite targets, scalar containments and all trial multipliers.

    The caller binds the v3 data blob and supplies proven upper bounds on
    each modulus in the five joined trials, including the symbolic far join.
    """
    _require(
        data["schema"] == "hqsw_a025_part1_finite_data_v1"
        and type(data["dim"]) is int
        and data["dim"] == SIZE
        and data["N_list"] == list(DEGREES)
        and all(type(n) is int for n in data["N_list"]),
        "v3 block header",
    )
    z = _vector(data["z_bar"])
    fmid = _vector(data["f_mid"])
    jmid = [_vector(row) for row in _list(data["J_mid"], SIZE, "J_mid")]
    frad = [_entry(t) for t in _list(data["f_rad"], SIZE, "f_rad")[-2:]]
    jrad = [_vector(row) for row in _list(data["J_rad"], SIZE, "J_rad")[-2:]]
    scalar = _check_scalars(z, fmid, jmid, frad, jrad)
    matrix = _Matrix([_vector(row) for row in _list(data["A_S"], SIZE, "A_S")])
    norm = max(matrix.weights)
    col = matrix.weights[229]
    _require(norm <= 45 and col < F("1.765"), "preconditioner norm or column 229")
    y = matrix.norm(fmid)
    _require(y < F("5e-18"), "preconditioned midpoint residual")
    defect = [
        matrix.norm(column, j) for j, column in enumerate(zip(*jmid, strict=True))
    ]
    worst = max(defect)
    _require(worst < F("7e-6"), "midpoint Jacobian defect")
    return {
        "A_norm": str(norm),
        "A_col229": str(col),
        "Y_mid": str(y),
        "Z_mid": str(worst),
        "worst_column": defect.index(worst),
        "scalar": scalar,
        "comparison": _comparison(matrix, z, fmid, trial_abs),
    }
