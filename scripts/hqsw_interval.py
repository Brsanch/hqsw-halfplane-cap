"""Lossless interval transport and directed binary64 summaries.

Proof inputs use raw libmp endpoints, never the human-readable float summaries.
The endpoints in the JSON representation are exact integer tuples.
"""
from mpmath import iv
from mpmath.libmp import to_float, round_ceiling, round_floor


def hi(x):
    return to_float(iv.mpf(x)._mpi_[1], rnd=round_ceiling)


def lo(x):
    return to_float(iv.mpf(x)._mpi_[0], rnd=round_floor)


def upper(x):
    return iv.mpf(x).b


def lower(x):
    return iv.mpf(x).a


def maximum(values):
    return max(upper(x) for x in values)


def encode(x):
    # libmp may supply integer mantissas from a multiprecision backend.
    return [list(map(int, t)) for t in iv.mpf(x)._mpi_]


def decode(raw):
    if len(raw) != 2 or any(len(t) != 4 for t in raw):
        raise ValueError("Expected two exact libmp endpoint tuples")
    if any(not isinstance(v, int) for t in raw for v in t):
        raise ValueError("Interval endpoint components must be integers")
    return iv.make_mpf(tuple(tuple(t) for t in raw))


def l1(values):
    return upper(sum((abs(x) for x in values), iv.mpf(0)))


def column_norms(mat):
    return [l1(mat[i, j] for i in range(mat.rows)) for j in range(mat.cols)]


def rational_budget(Y, Z, B, kappa, r):
    """Bounds for the preconditioned rational map on a radius-r ball.

    AF(a+h)=AF(a)+ADF(a)h+Bop(h,h)/(1+beta(h)),
    ||Bop||<=B, ||beta||<=kappa. The derivative of the remainder is at most
    B*r*(2-kappa*r)/(1-kappa*r)^2. Thus S<1 proves both self-mapping and
    contraction, where S=Y/r+Z+that derivative bound.
    S is convex on 0<r<1/kappa: its last term is
    (B/kappa)*((1-kappa*r)^(-2)-1). Endpoint bounds cover the full interval.
    """
    if any(lo(x) < 0 for x in (Y, Z, B, kappa)):
        raise ValueError("Norm bounds must be nonnegative")
    if not (lo(r) > 0 and hi(kappa * r) < 1):
        raise ValueError("Radius reaches the denominator singularity")
    q = Z + B * r * (2 - kappa * r) / (1 - kappa * r) ** 2
    return {"contraction": q, "self_mapping_ratio": Y / r + q}
