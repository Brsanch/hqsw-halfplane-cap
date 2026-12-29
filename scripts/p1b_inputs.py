"""Frozen Option P1-B roots, lossless ball transport and exact center scalars."""

from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path

from mpmath import iv
import hqsw_interval as h

SCRIPTS = Path(__file__).resolve().parent
CERTS = SCRIPTS.parent / "certs"
CAP = "a025_multipanel_cap.json"
SEED = "step1_multipanel_newton50.json"
CAP_SHA = "687b791bb9be05596f3f5043996906b3bd66626e3e9462510cdefacd8b014aea"
SEED_SHA = "ce767bd976de596545ea9b7ee564b232df1bfc7f6e31d7cdb3411961f19d64bc"
R = Q(59, 10**16)
NAMES = dict(p="p_iv", lam0="lam0_iv", beta_inf="beta_inf_iv", tilde_c_l="tcl_iv", tilde_c_theta="tct_iv")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def record(raw):
    """Reject ambiguous duplicate fields and nonfinite JSON numbers."""

    def unique(items):
        obj = dict(items)
        require(len(items) == len(obj), "duplicate JSON field")
        return obj

    def number(s):
        x = float(s)
        require(math.isfinite(x), "nonfinite JSON number")
        return x

    obj = json.loads(raw, object_pairs_hook=unique, parse_float=number, parse_constant=number)
    require(type(obj) is dict, "expected JSON object")
    return obj


def dyadic(t, length=4):
    require(type(t) is list and len(t) == length and all(type(i) is int for i in t), "exact dyadic tuple")
    s, m, e = t[:3]
    require(
        s in (0, 1)
        and m >= 0
        and abs(e) <= 16384
        and (m % 2 or (s == m == e == 0))
        and (length == 3 or m.bit_length() == t[3]),
        "noncanonical dyadic",
    )
    return (-1) ** s * m * Q(2) ** e


def decode_exact_iv(obj, required=None):
    pair = obj.get("exact_iv")
    require(type(pair) is list and len(pair) == 2, "exact_iv pair")
    low, high = map(dyadic, pair)
    require(low <= high, "reversed endpoints")
    if required is not None:
        require(low <= required[0] <= required[1] <= high, "missed parameter extremum")
    x = h.decode(pair)
    require(h.encode(x) == pair, "endpoint round trip")
    return x


def center(p, lam):
    a = p - Q(1, 2)
    return dict(p=p, lam0=lam, beta_inf=a / 2, tilde_c_l=1 / a, tilde_c_theta=1 / (2 * a) - 1)


def exact_center(cap):
    return center(*(dyadic(t, 3) for t in cap["z_bar_exact"][-2:]))


def parameters(cap):
    """Each marginal endpoint is attainable separately in the Part I l1 ball."""
    p, lam = (dyadic(t, 3) for t in cap["z_bar_exact"][-2:])
    require(Q(*cap["lean_rationals"]["r_lo"]) == R and p - R > Q(1, 2), "P1-B existence radius")
    left, right = center(p - R, lam - R), center(p + R, lam + R)
    out = {}
    for key, alias in NAMES.items():
        out[alias] = decode_exact_iv(cap["certified_parameters"][key], sorted((left[key], right[key])))
    out["r_lo_iv"] = decode_exact_iv(cap["radii_check"]["r_lo"], (R, R))
    return out


def point_profile(ivp):
    """Enclose each exact center rational at the working precision. Keep ball fields separate."""
    point = dict(ivp)
    for key, q in exact_center(ivp["a025_cert"]).items():
        point[NAMES[key]] = iv.mpf(q.numerator) / q.denominator
    point["pref_iv"] = -point["tct_iv"] * point["lam0_iv"] * point["C_hp_iv"]
    return point


def verify_pair(c, s):
    hc, hs = digest(c), digest(s)
    require(hc == CAP_SHA, "P1-B CAP bytes")
    require(hs == SEED_SHA, "P1-B seed bytes")
    cap, seed = record(c), record(s)
    require(cap["source_hashes"].get(SEED) == hs, "CAP seed binding")
    require(
        (cap["tier"], cap["verdict"], cap["alpha"]) == ("interval_cap", "CERTIFIED_NK_CAP_PASS", "1/4"),
        "P1-B identity",
    )
    require(cap["N_list"] == seed["N_list"], "seed layout")
    parameters(cap)
    return cap, seed, {CAP: hc, SEED: hs}


def read_pair():
    upstream = CERTS / "upstream"
    return verify_pair((upstream / CAP).read_bytes(), (upstream / SEED).read_bytes())
