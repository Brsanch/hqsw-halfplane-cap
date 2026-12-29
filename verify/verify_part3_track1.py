#!/usr/bin/env python3
"""
Zero-Producer-Import Standalone Conditional Verifier for HQSW Option P1-B Part-IIIb
(5-Panel C^4 Cascade, Track-1 Dual-System Woodbury Closure, Nonlinear Blowup
Bootstrap & Quantitative 2D IFT).

Trust boundary & scope (explicitly stated):
  - Imports ZERO modules from `scripts/` (pure Python 3.12 stdlib + `mpmath.iv`).
  - Authenticates ALL 4 pinned upstream files, ALL 5 producer dependency scripts
    (`a025_center.py`, `hqsw_interval.py`, `p1b_inputs.py`,
    `part3_c4_ball_5panel_iv.py`, `certify_part3_track1_nonlinear_blowup.py`),
    and the reviewed deterministic output certificate from single-read byte buffers
    (zero TOCTOU double-reads) against both `certs/SHA256SUMS.txt` and hard-pinned
    SHA-256 digests embedded directly in this verifier.
  - Preserves and validates upstream conditional status (`conditional=True`,
    `complete=False`, `official=False`, `open=[8, 4, 1]`, `producer_state="unresolved"`)
    and exact canonical `conditional_premises` (Part-I E1-E6, exact-profile
    symmetry-mode identification / domain membership, Hypothesis 2 weighted-H^4_w LWP,
    and Track-1/mpmath TCB), returning them verbatim in the verification report.
  - Re-verifies in exact `fractions.Fraction` arithmetic (zero epsilon tolerance):
      * Part-I Q5 radii-polynomial inequalities and pinned Track-1 ball inclusion
        B_{r_lo}(z_bar) subset B_{r_ref}(z_join).
      * Both Track-1 kernel operator bounds ||K_nl^*|| < 7.782 and ||K_d^*|| < 4.091,
        plus per-system Kato transfer (< 0.25), deflated resolvent < cap, peak q < 0.70,
        exact gamma_3_lb <= -D3_ball_ub, and exact public parameter float/domain checks.
      * Dynamic integer isolation of deflated winding = 0, undeflated counts [2, 1, 1],
        and codimension = n_unstable_modes - 2 = 0 on both primary and auxiliary systems.
  - Independently recomputes in certified 60-digit `mpmath.iv` (using native certified
    `iv.gamma` after shifting to [3/2, inf), zero nearest-rounded `mp` pads):
      * All Hardy, weighted Sobolev, Mellin-Schur, subcritical smooth-cutoff IBP,
        exact solution-space modulation Jacobian, sharpened coercivity c_P_lb,
        quadratic completion, bootstrap, and 2D IFT bounds directly from the fixed
        exact public binary64 parameter tuple `(kappa, delta_boot, r_a, delta_init_H4)`.
      * Exact directed binary64 conversion checks on every public float paired with
        `exact_iv`, directed-rounding JSON report values, and directed decimal CLI display.
  - Primitive 5-panel C^4 derivative suprema and mode norms are authenticated to the
    hard-pinned reviewed 50-digit deterministic producer and certificate witness;
    `--with-spot-checks` independently checks 5-panel center D_{2,w} <= -0.15 and
    D_{3,w} <= -0.35 directly from `z_bar_exact` with zero-epsilon pointwise lower-bound
    consistency against the certified ball bounds.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

if not __debug__:
    raise RuntimeError("verify_part3_track1.py must run without Python -O")

from mpmath import iv, mp
from mpmath.libmp import round_ceiling, round_floor, to_float

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_CAP_SHA = "687b791bb9be05596f3f5043996906b3bd66626e3e9462510cdefacd8b014aea"
EXPECTED_SEED_SHA = "ce767bd976de596545ea9b7ee564b232df1bfc7f6e31d7cdb3411961f19d64bc"
EXPECTED_BUNDLE_SHA = "500ff78f5e8dc7534c4ec3c487040ec25f9b34f08655c330631833020f4011fc"
EXPECTED_DUAL_SHA = "34088bfedbee0e9a66ca997de5331dc9367238e8e3042f201be126c77d6d0ff0"
EXPECTED_REFERENCE_SHA = "4eaa6743b621377c4023113a93f73e8e3d2975b4331c636ce586b67959902219"
EXPECTED_PRIMARY_DEFL_SHA = "0cd42e3dd58fcf2ddb49d815b1661bb4f295c134666e9e3dea03a6c3c43c8de9"
EXPECTED_AUXILIARY_DEFL_SHA = "cf4456581594b0bb519332b3e3665f0c7443a9b1201a14ea644b871986065b56"

PRODUCER_FILES = (
    "a025_center.py",
    "hqsw_interval.py",
    "p1b_inputs.py",
    "part3_c4_ball_5panel_iv.py",
    "certify_part3_track1_nonlinear_blowup.py",
)

# Independently pinned SHA-256 digests of the reviewed deterministic producer scripts
# and reviewed deterministic Part-IIIb certificate (prevents self-signed manifest bypass).
EXPECTED_PRODUCER_SHAS: dict[str, str] = {
    "scripts/a025_center.py": "7cf276a356776a2084cc8063a6a1e6d2491188448b86d6fb4aef720da0bc67af",
    "scripts/hqsw_interval.py": "fd87a30b5811dd6a11c9bd327e36facc02a89b0c02659540461f3e110ddeb6ec",
    "scripts/p1b_inputs.py": "195db6fed1827dba374afe4e82aa477448c8bdf56c77ab1caf1f7d52664fda52",
    "scripts/part3_c4_ball_5panel_iv.py": "c71326ea5c5122f25518d9759832bbe9206104979f8951bd763d3365c3fa869f",
    "scripts/certify_part3_track1_nonlinear_blowup.py": "1693edf6fc7135851e84504deb72bbf3dd787c6b0cb31e97a1ce31d255d52d64",
}
EXPECTED_CERT_SHA = "e7464d673f9bf817b3406fd8143c0b27880a8243591633066a043073b6d754c5"

REQUIRED_CONDITIONAL_PREMISES: tuple[str, ...] = (
    "Part-I discretization-to-continuum hypotheses (E1)-(E6) and C^4 profile regularity (Hypothesis 1): lifting the five-panel Q1-Q5 fixed-point ball B_{5.9e-15}(z_bar) to an odd positive classical solution Theta* in C^4([0,inf)) with Theta*(0)=Theta*''(0+)=Theta*^(4)(0+)=0, Theta*'(0)=1, bounded origin quotients Theta*''/x and Theta*^(4)/x on (0, 1/20], and algebraic tail decay |Theta*^(k)(x)| = O(x^{1-p*-k}) for 0 <= k <= 4.",
    "Track-1 analytical/operator-domain lemmas including exact-profile symmetry-mode domain membership and eigenvalue identification (h_1 = w_2^{1/2} eta_1'', h_0 = w_2^{1/2} eta_0'' in Dom(L_u^*) = H^1(R) with L_u^* h_1 = h_1, L_u^* h_0 = 0), yielding exact solution-space Riesz biorthogonality <psi_j^*, e_hat_k> = delta_{jk} on B_{r_lo}(z_bar) subset B_{r_ref}(z_join).",
    "Weighted-H^4_w local well-posedness, energy-differentiation regularity, and H^3_w => H^4_w continuation for the odd dynamic-rescaling PDE (Hypothesis 2).",
    "Directed-interval C++/MPFR and binary64 Track-1 upstream verification TCB (including the C^3-joined reference trace construction, exterior composite bounds, 64-dim surrogate homotopy, primary zero-producer-import spatial-Gram/172-vector audit, and pinned pointwise spatial residuals in the full upstream replay archive) plus pure 50/60-digit mpmath.iv arithmetic.",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _strict_json_load(raw: bytes) -> dict[str, Any]:
    def unique(items):
        obj = dict(items)
        _require(len(items) == len(obj), "duplicate JSON key")
        return obj

    def finite_float(s: str) -> float:
        x = float(s)
        _require(math.isfinite(x), f"non-finite JSON number: {s}")
        return x

    obj = json.loads(raw, object_pairs_hook=unique, parse_float=finite_float, parse_constant=finite_float)
    _require(type(obj) is dict, "top-level JSON must be an object")
    return obj


def _strict_int(val: Any, name: str) -> int:
    _require(type(val) is int, f"{name}: expected strict int, got {type(val).__name__}")
    return val


def _strict_frac(val: Any, name: str, positive: bool = False) -> Fraction:
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool),
        f"{name}: expected finite number, got {type(val).__name__}",
    )
    if isinstance(val, float):
        _require(math.isfinite(val), f"{name}: non-finite float")
    q = Fraction(val)
    if positive:
        _require(q > 0, f"{name}: expected > 0, got {float(q)}")
    return q


def _strict_exact_float_for_frac(val: Any, q: Fraction, name: str) -> float:
    """Require strict IEEE-754 float equality with float(q), rejecting bool and non-finite inputs."""
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool),
        f"{name}: expected finite number, got {type(val).__name__}",
    )
    f = float(val)
    _require(math.isfinite(f) and f == float(q), f"{name}: float {f!r} != expected {float(q)!r}")
    return f


def _fmt_dec_directed(q: Fraction, places: int, upward: bool, sci: bool = False) -> str:
    """Exact directed decimal formatter: upward=True guarantees dec >= q; upward=False guarantees dec <= q."""
    if not sci:
        scale = 10 ** places
        scaled = q * scale
        k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
        sign = "-" if k < 0 else ""
        ak = abs(k)
        whole, frac = divmod(ak, scale)
        return f"{sign}{whole}.{frac:0{places}d}" if places > 0 else f"{sign}{whole}"
    _require(q > 0, f"scientific directed formatter requires q > 0, got {q}")
    exp = math.floor(math.log10(float(q)))
    while q >= Fraction(10) ** (exp + 1):
        exp += 1
    while q < Fraction(10) ** exp:
        exp -= 1
    scale = 10 ** places
    if places >= exp:
        scaled = q * (10 ** (places - exp))
    else:
        scaled = q / (10 ** (exp - places))
    k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
    if k >= 10 * scale:
        k //= 10
        exp += 1
    whole, frac = divmod(k, scale)
    return f"{whole}.{frac:0{places}d}e{exp:+03d}" if places > 0 else f"{whole}e{exp:+03d}"


def _pair_frac(val: Any, name: str) -> Fraction:
    _require(isinstance(val, list) and len(val) == 2, f"{name}: expected [num, den]")
    n = _strict_int(val[0], f"{name}[0]")
    d = _strict_int(val[1], f"{name}[1]")
    _require(d > 0, f"{name}: non-positive denominator")
    return Fraction(n, d)


def _iv_lo_float(x: iv.mpf) -> float:
    return to_float(x._mpi_[0], rnd=round_floor)


def _iv_hi_float(x: iv.mpf) -> float:
    return to_float(x._mpi_[1], rnd=round_ceiling)


def _iv_lo_frac(x: iv.mpf) -> Fraction:
    s, m, e, _ = x._mpi_[0]
    mag = Fraction(int(m)) * (Fraction(2) ** int(e)) if int(e) >= 0 else Fraction(int(m), 1 << (-int(e)))
    return -mag if int(s) else mag


def _iv_hi_frac(x: iv.mpf) -> Fraction:
    s, m, e, _ = x._mpi_[1]
    mag = Fraction(int(m)) * (Fraction(2) ** int(e)) if int(e) >= 0 else Fraction(int(m), 1 << (-int(e)))
    return -mag if int(s) else mag


def _frac_floor_float(q: Fraction) -> float:
    """Exact directed-downward binary64 conversion satisfying Fraction(out) <= q."""
    f = _iv_lo_float(iv.mpf(q.numerator) / iv.mpf(q.denominator))
    while Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def _frac_ceil_float(q: Fraction) -> float:
    """Exact directed-upward binary64 conversion satisfying Fraction(out) >= q."""
    f = _iv_hi_float(iv.mpf(q.numerator) / iv.mpf(q.denominator))
    while Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def _dyadic_tuple_to_frac(t: Any, name: str, length: int = 4) -> Fraction:
    _require(isinstance(t, list) and len(t) == length, f"{name}: expected {length}-tuple")
    vals = [_strict_int(v, f"{name}[{i}]") for i, v in enumerate(t)]
    s, m, e = vals[0], vals[1], vals[2]
    _require(s in (0, 1) and m >= 0 and abs(e) <= 16384, f"{name}: invalid dyadic components")
    if length == 4:
        _require(m.bit_length() == vals[3], f"{name}: bit_length mismatch")
    mag = Fraction(m) * (Fraction(2) ** e) if e >= 0 else Fraction(m, 1 << (-e))
    return -mag if s else mag


def _decode_exact_iv(pair: Any, name: str) -> tuple[iv.mpf, Fraction, Fraction]:
    _require(isinstance(pair, list) and len(pair) == 2, f"{name}: expected exact_iv pair")
    q_lo = _dyadic_tuple_to_frac(pair[0], f"{name}[0]", length=4)
    q_hi = _dyadic_tuple_to_frac(pair[1], f"{name}[1]", length=4)
    _require(q_lo <= q_hi, f"{name}: inverted exact_iv endpoints")
    iv_val = iv.make_mpf((tuple(pair[0]), tuple(pair[1])))
    return iv_val, q_lo, q_hi


def _frac_to_iv(q: Fraction) -> iv.mpf:
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def _derive_unique_integer(lo_q: Fraction, hi_q: Fraction, name: str) -> int:
    _require(lo_q <= hi_q, f"{name}: inverted interval")
    n_lo = math.ceil(lo_q)
    n_hi = math.floor(hi_q)
    _require(n_lo == n_hi, f"{name}: interval [{float(lo_q)}, {float(hi_q)}] fails to isolate unique integer")
    return n_lo


def _gamma_iv_exact(z_iv: iv.mpf) -> iv.mpf:
    """Certified directed-rounding interval enclosure of Gamma(z) on R \\ {0, -1, -2, ...} via native iv.gamma."""
    z_iv = iv.mpf(z_iv)
    _require(_iv_lo_float(z_iv) > -50.0, f"Gamma argument out of bounded range: {z_iv}")
    cur_iv = z_iv
    denom = iv.mpf(1)
    shift = 0
    while _iv_lo_float(cur_iv) < 1.5:
        _require(
            _iv_lo_float(cur_iv) > 0.0 or _iv_hi_float(cur_iv) < 0.0,
            f"pole/zero in gamma interval: {z_iv} (shifted {cur_iv})",
        )
        denom = denom * cur_iv
        cur_iv = cur_iv + iv.mpf(1)
        shift += 1
    ga = iv.gamma(iv.mpf(cur_iv.a))
    gb = iv.gamma(iv.mpf(cur_iv.b))
    g_shifted = iv.mpf([ga.a, gb.b])
    return g_shifted / denom if shift > 0 else g_shifted


def _k_mellin_iv(b_iv: iv.mpf) -> iv.mpf:
    _require(_iv_lo_float(b_iv) > 0.5 and _iv_hi_float(b_iv) < 3.0, "Mellin argument out of (1/2, 3)")
    g_half = iv.sqrt(iv.pi)
    g2mb = _gamma_iv_exact(iv.mpf(2) - b_iv)
    gbm32 = _gamma_iv_exact(b_iv - iv.mpf("1.5"))
    return (
        g_half * (g2mb / _gamma_iv_exact(iv.mpf("2.5") - b_iv) + gbm32 / _gamma_iv_exact(b_iv - iv.mpf(1)))
        - g2mb * gbm32 / g_half
    )


def _recompute_u3_ibp_iv(r0_val: iv.mpf, p_val: iv.mpf, bw: iv.mpf) -> dict[str, iv.mpf]:
    _require(_iv_hi_float(r0_val * iv.sqrt(iv.mpf(2))) < 0.5, "r_0 overlaps Set B")
    s2 = iv.sqrt(iv.mpf(2))
    one_m_r0 = iv.mpf(1) - r0_val
    one_p_r0 = iv.mpf(1) + r0_val

    row_near = iv.mpf(8) * iv.sqrt(r0_val) * (one_m_r0 ** (-(bw + iv.mpf(1))))
    col_near = iv.mpf(8) * iv.sqrt(r0_val) * (one_m_r0 ** (-(bw + p_val + iv.mpf("1.5"))))
    near_schur = iv.sqrt(row_near * col_near)

    row_bdry = iv.mpf(4) * s2 / iv.sqrt(r0_val) * (one_m_r0 ** (-bw))
    col_bdry = (
        iv.mpf(8) * s2 / iv.sqrt(r0_val)
        * (one_p_r0 ** iv.mpf("1.5"))
        * (one_m_r0 ** (-(bw + iv.mpf(2) - p_val)))
    )
    c_bdry = iv.sqrt(row_bdry * col_bdry)

    row_A = (iv.mpf(2) ** bw) * iv.mpf(4) * s2 / iv.sqrt(r0_val)
    col_A = (iv.mpf(2) ** (bw + iv.mpf(1) - p_val)) * iv.mpf(8) / iv.sqrt(r0_val)
    c_setA = iv.sqrt(row_A * col_A)

    B1_near = iv.mpf(2) ** (bw - iv.mpf(1) - p_val)
    B1_far = (
        iv.mpf(9) * (iv.mpf(2) ** (iv.mpf(3) * bw + iv.mpf(1) - p_val))
        / ((iv.mpf(3) - iv.mpf(2) * bw) * (iv.mpf(2) * p_val - iv.mpf(1)))
    )
    B2_near = (
        (iv.mpf(2) ** (bw + iv.mpf(3) - p_val)) * ((iv.mpf(5) / iv.mpf(4)) ** (-bw))
        + (iv.mpf(2) ** (bw + iv.mpf(1) - p_val)) * iv.mpf(27)
        * ((iv.mpf(3) / iv.mpf(2)) ** (-(iv.mpf(2) + iv.mpf(2) * bw)))
        / (iv.mpf(2) + iv.mpf(2) * bw)
    )
    B2_far = (
        (((iv.mpf(3) * iv.sqrt(iv.mpf(3)) + iv.mpf(1)) ** 2) / iv.mpf(4))
        * (iv.mpf(2) ** (bw + iv.mpf(1) - p_val))
        * ((iv.mpf(3) / iv.mpf(2)) ** (-(iv.mpf(2) + iv.mpf(2) * bw)))
        / ((iv.mpf(2) + iv.mpf(2) * bw) * (iv.mpf(2) * p_val - iv.mpf(1)))
    )
    c_setB = iv.sqrt(B1_near + B1_far + B2_near + B2_far)
    return {
        "near_schur": near_schur,
        "c_bdry": c_bdry,
        "c_setA": c_setA,
        "c_setB": c_setB,
        "far_h2": c_bdry + c_setA + c_setB,
    }


def _iv_max(a: iv.mpf, b: iv.mpf) -> iv.mpf:
    return a if _iv_hi_frac(a) >= _iv_hi_frac(b) else b


def _verify_manifest_and_read_buffers(
    manifest_path: Path,
    cert_path: Path,
    upstream_dir: Path,
    scripts_dir: Path,
) -> tuple[dict[str, str], dict[str, bytes]]:
    """Read every manifest target ONCE into memory, verify SHA-256 against manifest, and return (hashes, raw_bytes)."""
    _require(manifest_path.is_file(), f"missing independent manifest: {manifest_path}")
    recorded: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        _require(len(parts) == 2, f"malformed manifest line: {line!r}")
        dig, rel = parts[0].strip(), parts[1].strip()
        _require(len(dig) == 64 and all(c in "0123456789abcdef" for c in dig), f"invalid hex digest for {rel}")
        _require(rel not in recorded, f"duplicate manifest entry: {rel}")
        recorded[rel] = dig

    expected_map: dict[str, Path] = {
        "certs/upstream/a025_multipanel_cap.json": upstream_dir / "a025_multipanel_cap.json",
        "certs/upstream/step1_multipanel_newton50.json": upstream_dir / "step1_multipanel_newton50.json",
        "certs/upstream/continuum-morse0.json": upstream_dir / "continuum-morse0.json",
        "certs/upstream/track1_continuum_dual_cert.json": upstream_dir / "track1_continuum_dual_cert.json",
        **{f"scripts/{fn}": scripts_dir / fn for fn in PRODUCER_FILES},
        f"certs/{cert_path.name}": cert_path,
    }
    _require(set(recorded.keys()) == set(expected_map.keys()), "manifest file set mismatch")
    actual: dict[str, str] = {}
    buffers: dict[str, bytes] = {}
    for rel, path in expected_map.items():
        _require(path.is_file(), f"manifest target missing: {rel}")
        raw = path.read_bytes()
        sha = _sha256_bytes(raw)
        _require(sha == recorded[rel], f"manifest SHA-256 mismatch for {rel}")
        actual[rel] = sha
        buffers[rel] = raw
    return actual, buffers


def _independent_5panel_center_spot_checks(cap: dict[str, Any], bw: iv.mpf) -> dict[str, float]:
    """Zero-producer-import 50-dps iv center spot checks for D_{2,w} <= -0.15, -D_{2,w}, and D_{3,w} <= -0.35."""
    N_list = [_strict_int(n, "N_list") for n in cap["N_list"]]
    edges = [_pair_frac(e, "edges_frac") for e in cap["edges_frac"]]
    _require(len(N_list) == 5 and len(edges) == 5, "expected 5 panels")
    zb = cap["z_bar_exact"]
    n_coeff = sum(n + 1 for n in N_list)
    _require(len(zb) == n_coeff + 2, "z_bar_exact length mismatch")
    z_fracs = [_dyadic_tuple_to_frac(t, f"z_bar[{i}]", length=3) for i, t in enumerate(zb)]
    p_bar = _frac_to_iv(z_fracs[n_coeff])
    bi_bar = (p_bar - iv.mpf("0.5")) / iv.mpf(2)
    tcl_bar = iv.mpf(1) / (iv.mpf(2) * bi_bar)
    tct_bar = tcl_bar * (iv.mpf(1) - p_bar)

    coeffs = [_frac_to_iv(q) for q in z_fracs[:n_coeff]]
    panels = []
    off = 0
    for n in N_list:
        panels.append(coeffs[off : off + n + 1])
        off += n + 1

    def cheb_deriv(c):
        m = len(c)
        if m <= 1:
            return [iv.mpf(0)]
        d = [iv.mpf(0)] * (m - 1)
        d[m - 2] = iv.mpf(2 * (m - 1)) * c[m - 1]
        for k in range(m - 3, -1, -1):
            d[k] = (d[k + 2] if k + 2 < m - 1 else iv.mpf(0)) + iv.mpf(2 * (k + 1)) * c[k + 1]
        d[0] = d[0] / iv.mpf(2)
        return d

    def cheb_mul_lin(c, mid, rad):
        out = [iv.mpf(0)] * (len(c) + 1)
        hr = rad / iv.mpf(2)
        for k, ck in enumerate(c):
            out[k] = out[k] + mid * ck
            if k == 0:
                out[1] = out[1] + rad * ck
            else:
                out[k + 1] = out[k + 1] + hr * ck
                out[k - 1] = out[k - 1] + hr * ck
        return out

    def cheb_eval(c, u):
        b1 = iv.mpf(0)
        b2 = iv.mpf(0)
        tu = iv.mpf(2) * u
        for ck in reversed(c[1:]):
            b1, b2 = ck + tu * b1 - b2, b1
        return c[0] + u * b1 - b2

    def cheb_l1(c):
        return iv.mpf(_iv_hi_float(sum((abs(v) for v in c), iv.mpf(0))))

    def cheb_mvt(c, dl1, u_box):
        um = (iv.mpf(u_box.a) + iv.mpf(u_box.b)) / iv.mpf(2)
        ur = (iv.mpf(u_box.b) - iv.mpf(u_box.a)) / iv.mpf(2)
        e = _iv_hi_float(ur * dl1)
        return cheb_eval(c, um) + iv.mpf([-e, e])

    max_d2 = -1e9
    max_neg_d2 = 0.0
    max_d3 = -1e9
    max_d2_lb = -1e9
    max_neg_d2_lb = 0.0
    max_d3_lb = -1e9
    for pm, n_sub in enumerate((64, 64, 64, 96)):
        a_e = _frac_to_iv(edges[pm])
        b_e = _frac_to_iv(edges[pm + 1])
        mid_x = (a_e + b_e) / iv.mpf(2)
        rad_x = (b_e - a_e) / iv.mpf(2)
        du = iv.mpf(1) / rad_x
        c0 = panels[pm]
        th0 = cheb_mul_lin(c0, mid_x, rad_x)
        th1u = cheb_deriv(th0)
        th1 = [v * du for v in th1u]
        th2u = cheb_deriv(th1)
        th2 = [v * du for v in th2u]
        th3u = cheb_deriv(th2)
        th3 = [v * du for v in th3u]
        th4u = cheb_deriv(th3)
        l1s = (cheb_l1(cheb_deriv(c0)), cheb_l1(th1u), cheb_l1(th2u), cheb_l1(th3u), cheb_l1(th4u))
        step = (b_e - a_e) / iv.mpf(n_sub)
        half = step / iv.mpf(2)
        for j in range(n_sub):
            xa = a_e if j == 0 else a_e + iv.mpf(j) * step
            xb = b_e if j + 1 == n_sub else a_e + iv.mpf(j + 1) * step
            xm = (xa + xb) / iv.mpf(2)
            xbox = iv.mpf([xa.a, xb.b])
            um = (xm - mid_x) / rad_x
            ub = (xbox - mid_x) / rad_x
            f0m = cheb_eval(c0, um)
            th0m, th1m, th2m = cheb_eval(th0, um), cheb_eval(th1, um), cheb_eval(th2, um)
            v0m = tct_bar * th0m / th1m
            v1m = (tct_bar * th1m - v0m * th2m) / th1m
            r2m = iv.mpf(1) + xm * xm
            d2m = tct_bar - iv.mpf("1.5") * v1m + bw * (xm * xm / r2m) * (tct_bar * f0m / th1m)
            d3m = tct_bar - iv.mpf("2.5") * v1m + (bw + iv.mpf(1)) * (xm * xm / r2m) * (tct_bar * f0m / th1m)

            t0b = cheb_mvt(th0, l1s[1], ub)
            t1b = cheb_mvt(th1, l1s[2], ub)
            t2b = cheb_mvt(th2, l1s[3], ub)
            t3b = cheb_mvt(th3, l1s[4], ub)
            inv1 = iv.mpf(1) / t1b
            v0b = tct_bar * t0b * inv1
            v1b = (tct_bar * t1b - v0b * t2b) * inv1
            v2b = (tct_bar * t2b - iv.mpf(2) * v1b * t2b - v0b * t3b) * inv1
            r2b = iv.mpf(1) + xbox * xbox
            dq = ((iv.mpf(1) - xbox * xbox) / (r2b * r2b)) * v0b + (xbox / r2b) * v1b
            d2_lip = half * abs(-iv.mpf("1.5") * v2b + bw * dq)
            d2_ub = d2m + d2_lip
            neg_d2_ub = -d2m + d2_lip
            d3b = d3m + half * abs(-iv.mpf("2.5") * v2b + (bw + iv.mpf(1)) * dq)
            max_d2 = max(max_d2, _iv_hi_float(d2_ub))
            max_neg_d2 = max(max_neg_d2, _iv_hi_float(neg_d2_ub))
            max_d3 = max(max_d3, _iv_hi_float(d3b))
            max_d2_lb = max(max_d2_lb, _iv_lo_float(d2m))
            max_neg_d2_lb = max(max_neg_d2_lb, _iv_lo_float(-d2m))
            max_d3_lb = max(max_d3_lb, _iv_lo_float(d3m))

    g0 = panels[4]
    g1 = [iv.mpf(2) * v for v in cheb_deriv(g0)]
    g2 = [iv.mpf(2) * v for v in cheb_deriv(g1)]
    yg = [
        g0,
        cheb_mul_lin(g1, iv.mpf("0.5"), iv.mpf("0.5")),
        cheb_mul_lin(cheb_mul_lin(g2, iv.mpf("0.5"), iv.mpf("0.5")), iv.mpf("0.5"), iv.mpf("0.5")),
    ]
    ygl1 = [cheb_l1(cheb_deriv(p)) for p in yg]

    def eval_B012(tau_b, yg_v):
        B0 = yg_v[0]
        one_m_t = iv.mpf(1) - tau_b
        B1 = (iv.mpf(1) - p_bar * one_m_t) * yg_v[0] - iv.mpf(2) * bi_bar * one_m_t * yg_v[1]
        B2 = (
            (-p_bar) * (iv.mpf(1) - p_bar) * yg_v[0]
            + (-p_bar - iv.mpf(2)) * p_bar * tau_b * yg_v[0]
            + (-p_bar - iv.mpf(2) * bi_bar) * (-iv.mpf(2) * bi_bar) * yg_v[1]
            + (-p_bar - iv.mpf(2) * bi_bar - iv.mpf(2)) * (iv.mpf(2) * bi_bar) * tau_b * yg_v[1]
            + (-iv.mpf(2) * bi_bar) * (iv.mpf(1) - p_bar * one_m_t) * yg_v[1]
            + (iv.mpf(4) * bi_bar * bi_bar) * one_m_t * yg_v[2]
        )
        return B0, B1, B2

    inv_bi = iv.mpf(1) / bi_bar
    for ya_b, yb_b, nb in (
        (iv.mpf(0), iv.mpf(1) / iv.mpf(256), 48),
        (iv.mpf(1) / iv.mpf(256), iv.mpf(1) / iv.mpf(32), 96),
        (iv.mpf(1) / iv.mpf(32), iv.mpf(1) / iv.mpf(4), 96),
        (iv.mpf(1) / iv.mpf(4), iv.mpf(1), 96),
    ):
        wy = (yb_b - ya_b) / iv.mpf(nb)
        for j in range(nb):
            ya_p = ya_b if j == 0 else ya_b + iv.mpf(j) * wy
            yb_p = yb_b if j + 1 == nb else ya_b + iv.mpf(j + 1) * wy
            yb = iv.mpf([ya_p.a, yb_p.b])
            ub = iv.mpf(2) * yb - iv.mpf(1)
            t_lo = iv.mpf(0) if _iv_lo_float(ya_p) <= 0.0 else (ya_p ** inv_bi) / iv.mpf(17)
            t_hi = (yb_p ** inv_bi) / iv.mpf(17)
            tau_b = iv.mpf([t_lo.a, t_hi.b])
            yg_v = [cheb_mvt(yg[k], ygl1[k], ub) for k in range(3)]
            B0, B1, B2 = eval_B012(tau_b, yg_v)
            inv_B1 = iv.mpf(1) / B1
            qf = B0 * inv_B1
            one_m_t = iv.mpf(1) - tau_b
            d2f = -iv.mpf("0.5") * tct_bar + tct_bar * one_m_t * qf * ((bw * B1 + iv.mpf("1.5") * B2) * inv_B1)
            d3f = -iv.mpf("1.5") * tct_bar + tct_bar * one_m_t * qf * (((bw + iv.mpf(1)) * B1 + iv.mpf("2.5") * B2) * inv_B1)
            max_d2 = max(max_d2, _iv_hi_float(d2f))
            max_neg_d2 = max(max_neg_d2, _iv_hi_float(-d2f))
            max_d3 = max(max_d3, _iv_hi_float(d3f))
            ym = (ya_p + yb_p) / iv.mpf(2)
            um_f = iv.mpf(2) * ym - iv.mpf(1)
            tau_m = (ym ** inv_bi) / iv.mpf(17)
            B0m, B1m, B2m = eval_B012(tau_m, [cheb_eval(yg[k], um_f) for k in range(3)])
            inv_B1m = iv.mpf(1) / B1m
            qfm = B0m * inv_B1m
            one_m_tm = iv.mpf(1) - tau_m
            d2fm = -iv.mpf("0.5") * tct_bar + tct_bar * one_m_tm * qfm * ((bw * B1m + iv.mpf("1.5") * B2m) * inv_B1m)
            d3fm = -iv.mpf("1.5") * tct_bar + tct_bar * one_m_tm * qfm * (((bw + iv.mpf(1)) * B1m + iv.mpf("2.5") * B2m) * inv_B1m)
            max_d2_lb = max(max_d2_lb, _iv_lo_float(d2fm))
            max_neg_d2_lb = max(max_neg_d2_lb, _iv_lo_float(-d2fm))
            max_d3_lb = max(max_d3_lb, _iv_lo_float(d3fm))

    _require(max_d2 < -0.15, f"independent spot check D2_max >= -0.15: {max_d2}")
    _require(max_d3 < -0.35, f"independent spot check D3_max >= -0.35: {max_d3}")
    return {
        "center_D2_max_spot_ub": max_d2,
        "center_neg_D2_max_spot_ub": max_neg_d2,
        "center_D3_max_spot_ub": max_d3,
        "center_D2_max_point_lb": max_d2_lb,
        "center_neg_D2_max_point_lb": max_neg_d2_lb,
        "center_D3_max_point_lb": max_d3_lb,
    }


def _verify_loaded_buffers(
    manifest_hashes: dict[str, str],
    buffers: dict[str, bytes],
    cert_rel_key: str,
    with_spot_checks: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    mp.dps = 70
    iv.dps = 60

    cap_sha = manifest_hashes["certs/upstream/a025_multipanel_cap.json"]
    seed_sha = manifest_hashes["certs/upstream/step1_multipanel_newton50.json"]
    bundle_sha = manifest_hashes["certs/upstream/continuum-morse0.json"]
    dual_sha = manifest_hashes["certs/upstream/track1_continuum_dual_cert.json"]
    _require(cap_sha == EXPECTED_CAP_SHA, f"Part-I CAP SHA mismatch: {cap_sha}")
    _require(seed_sha == EXPECTED_SEED_SHA, f"Part-I seed SHA mismatch: {seed_sha}")
    _require(bundle_sha == EXPECTED_BUNDLE_SHA, f"Track-1 bundle SHA mismatch: {bundle_sha}")
    _require(dual_sha == EXPECTED_DUAL_SHA, f"Track-1 dual summary SHA mismatch: {dual_sha}")

    # Parse from the EXACT same authenticated byte buffers (zero TOCTOU re-open)
    cert = _strict_json_load(buffers[cert_rel_key])
    cap = _strict_json_load(buffers["certs/upstream/a025_multipanel_cap.json"])
    seed = _strict_json_load(buffers["certs/upstream/step1_multipanel_newton50.json"])
    bundle = _strict_json_load(buffers["certs/upstream/continuum-morse0.json"])
    dual = _strict_json_load(buffers["certs/upstream/track1_continuum_dual_cert.json"])

    expected_input_hashes = {
        "a025_multipanel_cap.json": cap_sha,
        "step1_multipanel_newton50.json": seed_sha,
        "continuum-morse0.json": bundle_sha,
        "track1_continuum_dual_cert.json": dual_sha,
        **{fn: manifest_hashes[f"scripts/{fn}"] for fn in PRODUCER_FILES},
    }
    _require(cert.get("input_hashes") == expected_input_hashes, "input_hashes provenance mismatch")

    # 1. Schema, conditional status & exact canonical premise validation, Part-I Q5 + pinned ball inclusion
    _require(cert.get("schema") == "HQSW/part3b-track1-nonlinear-blowup/1", "bad cert schema")
    _require(cert.get("status") == "PART3-TRACK1-5PANEL-NONLINEAR-BLOWUP-CONDITIONAL-PASS", "bad cert status")
    _require(cert.get("conditional") is True, "cert conditional flag must be True")
    _require(cert.get("conditional_premises") == list(REQUIRED_CONDITIONAL_PREMISES), "conditional_premises mismatch")

    audit = bundle["audit"]
    expected_up_status = {
        "conditional": bool(bundle["conditional"]),
        "complete": bool(bundle["complete"]),
        "official": bool(bundle["official"]),
        "open_legacy_obligations": list(bundle["open"]),
        "legacy_refusals": list(audit["legacy_refusals"]),
        "producer_state": str(audit["producer_state"]),
        "audit_scope": str(audit["audit_scope"]),
        "spatial_certification": str(audit["spatial_certification"]),
    }
    _require(cert.get("upstream_continuum_status") == expected_up_status, "upstream_continuum_status mismatch")
    _require(cert.get("tier") == "50dps_mpmath_iv_with_track1_continuum_dual", "bad cert tier")
    _require(cert.get("alpha") == "1/4", "bad alpha")
    beta_w_q = _pair_frac(cert.get("beta_w_frac"), "beta_w_frac")
    _require(beta_w_q == Fraction(31, 25) and Fraction(1, 2) < beta_w_q < Fraction(3, 2), "beta_w_frac != 31/25")
    _strict_exact_float_for_frac(cert.get("beta_w"), beta_w_q, "beta_w")
    _require(_strict_int(cert.get("iv_dps"), "iv_dps") == 50, "iv_dps != 50")
    _require(_strict_int(cert.get("closure_iv_dps"), "closure_iv_dps") == 60, "closure_iv_dps != 60")
    _require(cert.get("zero_magic_constants") is True, "zero_magic_constants != True")
    _require(cert.get("zero_float64_smooth_kernel_grid_auxiliaries") is True, "float64 grid flag != True")

    _require(cap.get("verdict") == "CERTIFIED_NK_CAP_PASS" and cap.get("tier") == "interval_cap", "bad Part-I cap")
    _require(cap["source_hashes"].get("step1_multipanel_newton50.json") == seed_sha, "CAP seed hash mismatch")
    _require(cap.get("N_list") == seed.get("N_list") == [64, 32, 32, 48, 48], "unexpected panel degrees")

    lr = cap["lean_rationals"]
    Y_q = _pair_frac(lr["Y"], "Y")
    Z_q = _pair_frac(lr["Z"], "Z")
    Z2_q = _pair_frac(lr["Z2"], "Z2")
    r_lo_q = _pair_frac(lr["r_lo"], "r_lo")
    r_hi_q = _pair_frac(lr["r_hi"], "r_hi")
    _require(Fraction(0) < r_lo_q < r_hi_q and Y_q / r_lo_q + Z_q + Z2_q * r_lo_q < 1 and Y_q / r_hi_q + Z_q + Z2_q * r_hi_q < 1, "Part-I Q5 failed")

    # Bind ball_inclusion verbatim to pinned dual["ball_inclusion"] (never trust unauthenticated cert values)
    bi = cert["ball_inclusion"]
    dbi = dual["ball_inclusion"]
    _require(bi.get("reference_joined_sha256") == dbi.get("reference_sha256") == EXPECTED_REFERENCE_SHA, "ball_inclusion reference_sha mismatch")
    _require(_pair_frac(bi.get("r_lo_exact_frac"), "r_lo_exact_frac") == r_lo_q, "r_lo_exact_frac mismatch")
    _require(_pair_frac(bi.get("r_hi_exact_frac"), "r_hi_exact_frac") == r_hi_q, "r_hi_exact_frac mismatch")
    _require(bi.get("r_lo_ub") == dbi["r_lo_ub"] and bi.get("delta_join_l1_ub") == dbi["delta_join_l1_ub"] and bi.get("r_ref_ub") == dbi["r_ref_ub"], "ball_inclusion not bound to pinned Track-1 witness")
    r_lo_ub_q = _strict_frac(dbi["r_lo_ub"], "r_lo_ub", positive=True)
    d_join_q = _strict_frac(dbi["delta_join_l1_ub"], "delta_join_l1_ub", positive=True)
    r_ref_ub_q = _strict_frac(dbi["r_ref_ub"], "r_ref_ub", positive=True)
    _require(r_lo_ub_q >= r_lo_q and r_ref_ub_q >= r_lo_ub_q + d_join_q and r_ref_ub_q < r_hi_q, "ball inclusion B_{r_lo} subset B_{r_ref} failed")

    # 2. Track-1 bundle authentication and BOTH kernel sums ||K_nl^*|| < 7.782, ||K_d^*|| < 4.091
    _require(bundle.get("skeptic_replayed") is True and audit.get("track1_dual_closed") is True, "Track-1 bundle not closed")
    _require(audit.get("reference_sha") == EXPECTED_REFERENCE_SHA, "Track-1 reference_sha mismatch")
    _require(_strict_int(audit.get("self_attacks_rejected"), "self_attacks_rejected") == 39, "Track-1 self_attacks != 39")
    _require(dual.get("source_bundle_sha256") == bundle_sha, "dual cert source_bundle_sha256 mismatch")

    kb = cert["track1_kernel_bounds"]
    dkb = dual["kernel_operator_bounds"]
    for fld in ("contour_nonlocalB_ub", "contour_K0_ub", "contour_B0_ub", "omissions_ub", "exterior_delta_K_op_ub"):
        _require(kb[fld] == dkb[fld], f"kernel bound {fld} mismatch against pinned Track-1 dual summary")
    nonlocal_q = _strict_frac(dkb["contour_nonlocalB_ub"], "nonlocalB", positive=True)
    K0_q = _strict_frac(dkb["contour_K0_ub"], "K0", positive=True)
    B0_q = _strict_frac(dkb["contour_B0_ub"], "B0", positive=True)
    om_q = _strict_frac(dkb["omissions_ub"], "omissions", positive=True)
    dK_q = _strict_frac(dkb["exterior_delta_K_op_ub"], "delta_K", positive=True)
    k_nl_sum_q = nonlocal_q + K0_q + om_q + dK_q
    k_d_sum_q = B0_q + K0_q + om_q + dK_q
    k_nl_cap_q = _pair_frac(kb["K_nl_cap_frac"], "K_nl_cap_frac")
    k_d_cap_q = _pair_frac(kb["K_d_cap_frac"], "K_d_cap_frac")
    _require(k_nl_cap_q == Fraction(7782, 1000) and k_nl_sum_q < k_nl_cap_q, "||K_nl^*|| cap failed")
    _require(k_d_cap_q == Fraction(4091, 1000) and k_d_sum_q < k_d_cap_q, "||K_d^*|| cap failed")
    _require(k_nl_sum_q <= _strict_frac(kb["K_nl_exact_sum_ub"], "K_nl_exact_sum_ub", positive=True) < k_nl_cap_q, "K_nl_exact_sum_ub invalid")
    _require(k_d_sum_q <= _strict_frac(kb["K_d_exact_sum_ub"], "K_d_exact_sum_ub", positive=True) < k_d_cap_q, "K_d_exact_sum_ub invalid")

    # 3. Level-3 dissipativity & exact_iv zero-epsilon directed conversion checks
    l3 = cert["level3_dissipativity"]
    D2_ball_iv, _, D2_ball_hi_q = _decode_exact_iv(l3["exact_iv"]["D2_ball_ub"], "D2_ball_ub")
    D3_ball_iv, _, D3_ball_hi_q = _decode_exact_iv(l3["exact_iv"]["D3_ball_ub"], "D3_ball_ub")
    gamma_3_iv, gamma_3_lo_q, _ = _decode_exact_iv(l3["exact_iv"]["gamma_3_lb"], "gamma_3_lb")
    neg_D2_iv, _, neg_D2_hi_q = _decode_exact_iv(l3["exact_iv"]["neg_D2_max_ub"], "neg_D2_max_ub")

    _require(l3["D2_ball_ub"] == _iv_hi_float(D2_ball_iv) and D2_ball_hi_q < Fraction(-15, 100), "D2_ball_ub >= -0.15 or non-directed")
    _require(l3["D3_ball_ub"] == _iv_hi_float(D3_ball_iv), "D3_ball_ub non-directed")
    _require(l3["gamma_3_lb"] == _iv_lo_float(gamma_3_iv) and gamma_3_lo_q > Fraction(34, 100), "gamma_3_lb <= 0.34 or non-directed")
    _require(gamma_3_lo_q <= -D3_ball_hi_q, "gamma_3_lb exceeds -D3_ball_ub")
    _require(l3["neg_D2_max_ub"] == _iv_hi_float(neg_D2_iv) and neg_D2_hi_q > 0, "neg_D2_max_ub non-directed")

    # 4. Certified 60-dps iv recomputation of analytic Hardy / Sobolev / Mellin / IBP constants
    bw = iv.mpf(31) / iv.mpf(25)
    p_eff = iv.mpf(3) / iv.mpf(4)
    alpha_iv = iv.mpf(1) / iv.mpf(4)
    tct_ball, _, _ = _decode_exact_iv(cap["certified_parameters"]["tilde_c_theta"]["exact_iv"], "tct_ball")
    tcl_ball, _, _ = _decode_exact_iv(cap["certified_parameters"]["tilde_c_l"]["exact_iv"], "tcl_ball")
    lam0_ball, _, _ = _decode_exact_iv(cap["certified_parameters"]["lam0"]["exact_iv"], "lam0_ball")

    det_T = tct_ball - iv.mpf("0.5") * tcl_ball
    _require(_iv_lo_float(det_T) <= -1.0 <= _iv_hi_float(det_T), "det_T does not enclose -1")

    C_hp_iv = (
        (iv.mpf(2) ** (iv.mpf(2) * alpha_iv - iv.mpf(1)))
        * _gamma_iv_exact(iv.mpf(1) + alpha_iv)
        / (iv.pi * _gamma_iv_exact(iv.mpf(1) - alpha_iv))
    ) / alpha_iv
    C_hp_eff = abs(tct_ball * lam0_ball * C_hp_iv)

    s2 = iv.sqrt(iv.mpf(2))
    C_H1 = iv.mpf(2) / (iv.mpf(2) * bw - iv.mpf(1))
    I_bw = iv.sqrt(iv.pi) * _gamma_iv_exact(bw - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(bw))
    C_etap_inf = iv.sqrt(I_bw)
    C_etap_decay = iv.sqrt(iv.mpf(1) / (iv.mpf(2) * bw - iv.mpf(1)))
    C_etap_w = (iv.mpf(2) ** ((bw - iv.mpf("0.5")) / iv.mpf(2))) * _iv_max(C_etap_inf, C_etap_decay)
    s_g = bw + iv.mpf("0.5")
    C_sob = _iv_max(s2 * (iv.mpf("0.5") + iv.mpf("0.5") * s_g), s2 * iv.mpf("0.5"))

    I_riesz_etap = (
        iv.gamma(iv.mpf("0.25"))
        * _gamma_iv_exact(bw / iv.mpf(2) - iv.mpf("0.5"))
        / _gamma_iv_exact(bw / iv.mpf(2) - iv.mpf("0.25"))
    )
    C_U1_inf = C_hp_eff * C_etap_w * iv.mpf(2) * I_riesz_etap
    C_U0_over_x_inf = C_U1_inf
    I_riesz_g2 = (
        iv.gamma(iv.mpf("0.25"))
        * _gamma_iv_exact(s_g / iv.mpf(2) - iv.mpf("0.25"))
        / _gamma_iv_exact(s_g / iv.mpf(2))
    )
    c_far_1 = iv.mpf(2) * s2 * ((iv.mpf("1.25")) ** (iv.mpf(1) - s_g / iv.mpf(2))) / (iv.mpf(2) - s_g)
    c_far_2 = s2 * (iv.mpf(2) ** s_g) * (
        iv.mpf(4) + s2 * (iv.mpf(2) ** (iv.mpf("0.5") - s_g)) / (s_g - iv.mpf("0.5"))
    )
    C_w1_U2_inf = C_hp_eff * C_sob * _iv_max(s2 * I_riesz_g2, c_far_1 + c_far_2)
    C_etap_w2m1 = (
        C_etap_inf * iv.sqrt(iv.mpf(2) ** (bw - iv.mpf(1)))
        + (iv.mpf(2) ** ((bw - iv.mpf(1)) / iv.mpf(2))) * C_H1
    )

    nl = cert["analytic_nonlinear_constants"]
    r0_cut_q = _pair_frac(nl["r0_cut_frac"], "r0_cut_frac")
    r0_nl_q = _pair_frac(nl["r0_nl_frac"], "r0_nl_frac")
    p_nl_q = _pair_frac(nl["p_nl_frac"], "p_nl_frac")
    _require(r0_cut_q > 0 and Fraction(2) * r0_cut_q * r0_cut_q < Fraction(1, 4), "r0_cut outside separation domain r0*sqrt(2) < 1/2")
    _require(r0_nl_q > 0 and Fraction(2) * r0_nl_q * r0_nl_q < Fraction(1, 4), "r0_nl outside separation domain r0*sqrt(2) < 1/2")
    _require(p_nl_q == beta_w_q - Fraction(1, 2) and Fraction(1, 2) < p_nl_q <= Fraction(1), "p_nl_frac != beta_w - 1/2 or out of (1/2, 1]")
    _strict_exact_float_for_frac(nl["r0_cut"], r0_cut_q, "r0_cut")
    _strict_exact_float_for_frac(nl["r0_nl"], r0_nl_q, "r0_nl")
    _strict_exact_float_for_frac(nl["p_nl"], p_nl_q, "p_nl")

    sup_th1 = _frac_to_iv(_strict_frac(l3["sup_th1_p_ub"], "sup_th1_p_ub", positive=True))
    sup_th2 = _frac_to_iv(_strict_frac(l3["sup_th2_p_ub"], "sup_th2_p_ub", positive=True))
    sup_th3 = _frac_to_iv(_strict_frac(l3["sup_th3_p_ub"], "sup_th3_p_ub", positive=True))
    sup_th4 = _frac_to_iv(_strict_frac(l3["sup_th4_p_ub"], "sup_th4_p_ub", positive=True))
    sup_w1_v2 = _frac_to_iv(_strict_frac(l3["sup_w1_v2_ub"], "sup_w1_v2_ub", positive=True))
    sup_w2_v3 = _frac_to_iv(_strict_frac(l3["sup_w2_v3_ub"], "sup_w2_v3_ub", positive=True))

    ibp_lin = _recompute_u3_ibp_iv(_frac_to_iv(r0_cut_q), p_eff, bw)
    eps_3_re = C_hp_eff * sup_th1 * ibp_lin["near_schur"]
    gamma_3_eff_re = gamma_3_iv - eps_3_re
    C_K33_far_re = C_hp_eff * sup_th1 * ibp_lin["far_h2"]

    M_U2_hs = iv.sqrt(iv.mpf(8) / ((iv.mpf(2) + iv.mpf(2) * bw) * (iv.mpf(2) ** (iv.mpf(2) + iv.mpf(2) * bw))))
    M_U2_mellin = _k_mellin_iv(bw + iv.mpf("1.5"))
    C_U2_L2_p_re = C_hp_eff * (iv.mpf(2) ** ((bw - iv.mpf("0.75")) / iv.mpf(2))) * (iv.mpf(4) + M_U2_hs + M_U2_mellin)
    a_m = iv.mpf(1) + p_eff - bw
    norm_L2_bw_mp_re = iv.sqrt(iv.sqrt(iv.pi) * _gamma_iv_exact(a_m - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(a_m)))

    C_32_lin_re = (
        iv.mpf(3) * sup_w1_v2
        + sup_w2_v3 * C_etap_w2m1
        + iv.mpf(3) * sup_th2 * C_U2_L2_p_re
        + iv.mpf(3) * sup_th3 * norm_L2_bw_mp_re * C_U1_inf
        + sup_th4 * norm_L2_bw_mp_re * C_U0_over_x_inf
        + C_K33_far_re
    )
    C_N2_max_re = _iv_max(
        iv.mpf(2) * C_U1_inf + C_w1_U2_inf * C_etap_w2m1,
        C_U0_over_x_inf + C_w1_U2_inf * C_etap_w2m1,
    )
    ibp_nl = _recompute_u3_ibp_iv(_frac_to_iv(r0_nl_q), _frac_to_iv(p_nl_q), bw)
    C_U3_nl_near_re = C_hp_eff * C_etap_w * ibp_nl["near_schur"]
    C_U3_nl_far_re = C_hp_eff * C_etap_w * ibp_nl["far_h2"]

    _require(_strict_frac(nl["eps_3_cert_ub"], "eps_3_cert_ub", positive=True) >= _iv_hi_frac(eps_3_re), "eps_3_cert_ub under-reported")
    _require(_strict_frac(nl["gamma_3_eff_lb"], "gamma_3_eff_lb", positive=True) <= _iv_lo_frac(gamma_3_eff_re) and _iv_lo_float(gamma_3_eff_re) > 0.15, "gamma_3_eff_lb non-conservative or <= 0.15")
    _require(_strict_frac(nl["C_loc_ibp_ub"], "C_loc_ibp_ub", positive=True) >= _iv_hi_frac(ibp_lin["c_bdry"] + ibp_lin["c_setA"]), "C_loc_ibp_ub under-reported")
    _require(_strict_frac(nl["C_setB_ibp_ub"], "C_setB_ibp_ub", positive=True) >= _iv_hi_frac(ibp_lin["c_setB"]), "C_setB_ibp_ub under-reported")
    _require(_strict_frac(nl["C_K33_far_h2_ub"], "C_K33_far_h2_ub", positive=True) >= _iv_hi_frac(C_K33_far_re), "C_K33_far_h2_ub under-reported")
    _require(_strict_frac(nl["C_U2_L2_p_ub"], "C_U2_L2_p_ub", positive=True) >= _iv_hi_frac(C_U2_L2_p_re), "C_U2_L2_p_ub under-reported")
    _require(_strict_frac(nl["norm_L2_bw_mp_ub"], "norm_L2_bw_mp_ub", positive=True) >= _iv_hi_frac(norm_L2_bw_mp_re), "norm_L2_bw_mp_ub under-reported")
    _require(_strict_frac(nl["C_32_lin_ub"], "C_32_lin_ub", positive=True) >= _iv_hi_frac(C_32_lin_re), "C_32_lin_ub under-reported")
    _require(_strict_frac(nl["C_N2_max_ub"], "C_N2_max_ub", positive=True) >= _iv_hi_frac(C_N2_max_re), "C_N2_max_ub under-reported")
    _require(_strict_frac(nl["C_U3_nl_near_ub"], "C_U3_nl_near_ub", positive=True) >= _iv_hi_frac(C_U3_nl_near_re), "C_U3_nl_near_ub under-reported")
    _require(_strict_frac(nl["C_U3_nl_far_ub"], "C_U3_nl_far_ub", positive=True) >= _iv_hi_frac(C_U3_nl_far_re), "C_U3_nl_far_ub under-reported")

    # 5. Profile mode & H^4 norms + exact M_mod^{-1}
    pm = cert["profile_modes_and_H4_norms"]
    n1_iv, n1_lo_q, n1_hi_q = _decode_exact_iv(pm["norm_eta1_pp_iv"]["exact_iv"], "norm_eta1_pp")
    n0_iv, n0_lo_q, n0_hi_q = _decode_exact_iv(pm["norm_eta0_pp_iv"]["exact_iv"], "norm_eta0_pp")
    _require(n1_lo_q > 0 and n0_lo_q > 0, "symmetry mode norms must be positive")
    _require(pm["norm_eta1_pp_iv"]["lo"] == _iv_lo_float(n1_iv) and pm["norm_eta1_pp_iv"]["hi"] == _iv_hi_float(n1_iv), "n1 float non-directed")
    _require(pm["norm_eta0_pp_iv"]["lo"] == _iv_lo_float(n0_iv) and pm["norm_eta0_pp_iv"]["hi"] == _iv_hi_float(n0_iv), "n0 float non-directed")

    m_mod_re = iv.sqrt((tct_ball / n1_iv) ** 2 + (iv.mpf("0.5") / n0_iv) ** 2 + (tcl_ball / n1_iv) ** 2 + (iv.mpf(1) / n0_iv) ** 2)

    h4w = pm["H4_weighted_norms"]
    n_th2_w2 = _frac_to_iv(_strict_frac(h4w["n_th2_w2_ub"], "n_th2_w2_ub", positive=True))
    n_xth1_pp_w2 = _frac_to_iv(_strict_frac(h4w["n_xth1_pp_w2_ub"], "n_xth1_pp_w2_ub", positive=True))
    n_th3_w3 = _frac_to_iv(_strict_frac(h4w["n_th3_w3_ub"], "n_th3_w3_ub", positive=True))
    n_xth1_ppp_w3 = _frac_to_iv(_strict_frac(h4w["n_xth1_ppp_w3_ub"], "n_xth1_ppp_w3_ub", positive=True))
    n_th4_w4 = _frac_to_iv(_strict_frac(h4w["n_th4_w4_ub"], "n_th4_w4_ub", positive=True))

    # 6. Independently audit BOTH Track-1 systems (primary and auxiliary)
    _require(isinstance(cert.get("systems"), dict) and set(cert["systems"].keys()) == {"primary", "auxiliary"}, "systems must be {primary, auxiliary}")
    verified_systems: dict[str, Any] = {}
    for sys_name, audit_key, exp_defl in (
        ("primary", "primary", EXPECTED_PRIMARY_DEFL_SHA),
        ("auxiliary", "IIIa", EXPECTED_AUXILIARY_DEFL_SHA),
    ):
        s = cert["systems"][sys_name]
        a_sys = audit[audit_key]
        d_sys = dual["systems"][sys_name]
        _require(s.get("deflation_sha256") == exp_defl, f"{sys_name}: deflation SHA mismatch (possible swap)")

        t1 = s["track1_linear_inputs"]
        ml = s["modulation_and_lyapunov"]
        bs = s["bootstrap_closure"]
        ift = s["quantitative_2d_ift"]

        w_iv = audit["deflated_ccw"][audit_key]
        defl_w = _derive_unique_integer(_strict_frac(w_iv[0], f"{sys_name}.w0"), _strict_frac(w_iv[1], f"{sys_name}.w1"), f"{sys_name}.defl_w")
        _require(defl_w == 0 and _strict_int(t1["deflated_winding"], f"{sys_name}.deflated_winding") == 0, f"{sys_name}: nonzero deflated winding")
        counts = a_sys["conditional_windings"]
        _require(t1["undeflated_counts"] == counts == [2, 1, 1], f"{sys_name}: undeflated counts mismatch")
        n_un_re = _strict_int(counts[0], f"{sys_name}.n_un")
        _require(_strict_int(counts[1], f"{sys_name}.c1") == 1 and _strict_int(counts[2], f"{sys_name}.c0") == 1, f"{sys_name}: circle counts != 1")

        # Cross-check ALL Track-1 linear summaries verbatim against pinned bundle & dual cert + required guards
        _require(t1["psi1_riesz_ub"] == a_sys["projections"][0] and t1["psi0_riesz_ub"] == a_sys["projections"][1], f"{sys_name}: Riesz projection mismatch")
        _require(t1["C_P_ub"] == a_sys["energy_upper"] and t1["track1_c_P_lb"] == a_sys["energy_lower"], f"{sys_name}: Track-1 energy mismatch")
        _require(_pair_frac(t1["K_nl_op_ub_exact_frac"], f"{sys_name}.K_nl_frac") == k_nl_cap_q, f"{sys_name}: K_nl cap mismatch")
        _require(_strict_frac(t1["K_nl_op_ub"], f"{sys_name}.K_nl_ub", positive=True) >= k_nl_cap_q, f"{sys_name}: K_nl_op_ub < cap")
        _require(t1["kato_ball_transfer_upper"] == d_sys["kato_ball_transfer_upper"], f"{sys_name}: kato mismatch")
        _require(Fraction(0) < _strict_frac(t1["kato_ball_transfer_upper"], f"{sys_name}.kato", positive=True) < Fraction(1, 4), f"{sys_name}: kato >= 0.25")
        _require(t1["deflated_halfplane_resolvent_upper"] == d_sys["deflated_halfplane_resolvent_upper"], f"{sys_name}: r_hp mismatch")
        _require(t1["deflated_halfplane_cap"] == d_sys["deflated_halfplane_cap"], f"{sys_name}: r_cap mismatch")
        _require(Fraction(0) < _strict_frac(t1["deflated_halfplane_resolvent_upper"], f"{sys_name}.r_hp", positive=True) < _strict_frac(t1["deflated_halfplane_cap"], f"{sys_name}.r_cap", positive=True), f"{sys_name}: r_hp >= r_cap")
        exp_peak_q = max(float(a_sys["peak"][k]) for k in ("count", "energy", "one", "zero", "outside"))
        _require(t1["peak_q_max"] == exp_peak_q and Fraction(0) < _strict_frac(t1["peak_q_max"], f"{sys_name}.peak_q", positive=True) < Fraction(7, 10), f"{sys_name}: peak_q_max invalid")
        beta_lyap_q = _pair_frac(t1["beta_lyap_frac"], f"{sys_name}.beta_lyap_frac")
        _require(beta_lyap_q == Fraction(3, 100), f"{sys_name}: beta_lyap != 3/100")

        psi1_iv = _frac_to_iv(_strict_frac(t1["psi1_riesz_ub"], f"{sys_name}.psi1", positive=True))
        psi0_iv = _frac_to_iv(_strict_frac(t1["psi0_riesz_ub"], f"{sys_name}.psi0", positive=True))
        psi_sum_re = psi1_iv + psi0_iv
        _require(_strict_frac(t1["psi_sum_riesz_ub"], f"{sys_name}.psi_sum", positive=True) >= _iv_hi_frac(psi_sum_re), f"{sys_name}: psi_sum under-reported")
        P_s_re = _iv_max(iv.mpf(1) + psi_sum_re, _frac_to_iv(_strict_frac(a_sys["stable"], f"{sys_name}.stable", positive=True)))
        _require(_strict_frac(t1["P_s_norm_ub"], f"{sys_name}.P_s", positive=True) >= _iv_hi_frac(P_s_re), f"{sys_name}: P_s under-reported")

        # Modulation Jacobian, explicit symmetry-mode premise, & sharpened c_P_lb
        _require(ml.get("modulation_jacobian_mode") == "exact_solution_riesz_biorthogonality", f"{sys_name}: unexpected modulation mode")
        _require(ml.get("symmetry_mode_identification_premise") == "conditional_on_exact_profile_equation_and_domain_membership_lemma", f"{sys_name}: missing symmetry-mode premise")
        _require(_strict_frac(ml.get("rho_mod_residual"), f"{sys_name}.rho_mod_residual") == 0, f"{sys_name}: nonzero rho_mod_residual")
        m_cert_iv, _, m_cert_hi_q = _decode_exact_iv(ml["exact_iv"]["M_mod_inv_norm_ub"], f"{sys_name}.M_mod_inv")
        _require(m_cert_hi_q >= _iv_hi_frac(m_mod_re) and ml["M_mod_inv_norm_ub"] == _iv_hi_float(m_cert_iv), f"{sys_name}: M_mod_inv non-directed or under-reported")

        K_op_iv = _frac_to_iv(k_nl_cap_q)
        beta_lyap_iv = _frac_to_iv(beta_lyap_q)
        C_P_iv = _frac_to_iv(_strict_frac(t1["C_P_ub"], f"{sys_name}.C_P_ub", positive=True))
        c_P_re = iv.mpf(1) / (iv.mpf(2) * (neg_D2_iv + K_op_iv + beta_lyap_iv))
        c_P_cert_iv, c_P_lo_q, _ = _decode_exact_iv(ml["exact_iv"]["c_P_lb"], f"{sys_name}.c_P_lb")
        _require(Fraction(0) < c_P_lo_q <= _iv_lo_frac(c_P_re) and ml["c_P_lb"] == _iv_lo_float(c_P_cert_iv), f"{sys_name}: c_P_lb non-directed or over-reported")

        # Recompute modulation, R_2, N_3 and check BOTH exact_iv and exported floats
        C_dM_re = iv.mpf(2) * s2 * psi_sum_re
        C_mod_re = C_dM_re * m_cert_iv * C_N2_max_re
        C_R2_re = P_s_re * (C_N2_max_re + iv.mpf(2) * C_mod_re)
        C_mod_vec_3 = _iv_max(n_th3_w3, n_xth1_ppp_w3)
        C_N3_re = (
            (iv.mpf("4.5") + bw) * C_U1_inf
            + iv.mpf(3) * C_w1_U2_inf
            + (C_U3_nl_near_re + C_U3_nl_far_re)
            + C_mod_re * C_mod_vec_3
            + (iv.mpf("5.5") + bw) * C_mod_re
        )
        _require(_strict_frac(ml["C_dM_mod_ub"], f"{sys_name}.C_dM", positive=True) >= _iv_hi_frac(C_dM_re), f"{sys_name}: C_dM under-reported")
        for fld, re_iv in (("C_mod_ub", C_mod_re), ("C_R2_quad_ub", C_R2_re), ("C_N3_cub_ub", C_N3_re)):
            c_iv, _, c_hi_q = _decode_exact_iv(ml["exact_iv"][fld], f"{sys_name}.{fld}")
            _require(c_hi_q >= _iv_hi_frac(re_iv) and ml[fld] == _iv_hi_float(c_iv), f"{sys_name}: {fld} under-reported or non-directed")

        # Validate exact beta_lin, beta_nl, beta_margin (exact rational fracs + exact IEEE-754 display float)
        beta_lin_q = Fraction(3, 4) * beta_lyap_q
        beta_nl_q = Fraction(1, 2) * beta_lyap_q
        beta_margin_q = beta_lin_q - beta_nl_q
        _require(_pair_frac(bs["beta_lin_frac"], f"{sys_name}.beta_lin_frac") == beta_lin_q and isinstance(bs["beta_lin"], (int, float)) and not isinstance(bs["beta_lin"], bool) and float(bs["beta_lin"]) == float(beta_lin_q), f"{sys_name}: beta_lin mismatch")
        _require(_pair_frac(bs["beta_nl_frac"], f"{sys_name}.beta_nl_frac") == beta_nl_q and isinstance(bs["beta_nl"], (int, float)) and not isinstance(bs["beta_nl"], bool) and float(bs["beta_nl"]) == float(beta_nl_q), f"{sys_name}: beta_nl mismatch")
        _require(_pair_frac(bs["beta_margin_frac"], f"{sys_name}.beta_margin_frac") == beta_margin_q and isinstance(bs["beta_margin"], (int, float)) and not isinstance(bs["beta_margin"], bool) and float(bs["beta_margin"]) == float(beta_margin_q), f"{sys_name}: beta_margin mismatch")

        beta_lin_iv = _frac_to_iv(beta_lin_q)
        beta_nl_iv = _frac_to_iv(beta_nl_q)
        beta_margin_iv = _frac_to_iv(beta_margin_q)

        # Validate fixed exact public binary64 parameter tuple (kappa, delta_boot) and all downstream bounds
        kappa_iv, kappa_lo_q, kappa_hi_q = _decode_exact_iv(bs["exact_iv"]["kappa"], f"{sys_name}.kappa")
        kappa_pub_q = _strict_frac(bs["kappa"], f"{sys_name}.kappa_pub", positive=True)
        _require(kappa_lo_q == kappa_hi_q == kappa_pub_q > 0, f"{sys_name}: kappa must equal exact public binary64 witness")
        _require(_iv_lo_float(iv.mpf(2) * (gamma_3_eff_re - beta_lin_iv) - kappa_iv * (C_32_lin_re ** 2)) > 0.0, f"{sys_name}: quadratic completion failed")

        delta_boot_iv, dboot_lo_q, dboot_hi_q = _decode_exact_iv(bs["exact_iv"]["delta_boot"], f"{sys_name}.delta_boot")
        dboot_pub_q = _strict_frac(bs["delta_boot"], f"{sys_name}.dboot_pub", positive=True)
        _require(dboot_lo_q == dboot_hi_q == dboot_pub_q > 0, f"{sys_name}: delta_boot must equal exact public binary64 witness")

        S_re = iv.mpf(1) / iv.sqrt(c_P_cert_iv) + iv.mpf(1) / iv.sqrt(kappa_iv)
        C_cub_re = (
            iv.mpf(2) * C_P_iv * (iv.mpf(1) / iv.sqrt(c_P_cert_iv)) * C_R2_re * (S_re ** 2)
            + iv.mpf(2) * kappa_iv * C_N3_re * (S_re ** 3)
        )
        S_cert_iv, _, S_hi_q = _decode_exact_iv(bs["exact_iv"]["S_norm_ub"], f"{sys_name}.S_norm")
        C_cub_cert_iv, _, C_cub_hi_q = _decode_exact_iv(bs["exact_iv"]["C_cub_tot_ub"], f"{sys_name}.C_cub_tot")
        _require(S_hi_q >= _iv_hi_frac(S_re) and bs["S_norm_ub"] == _iv_hi_float(S_cert_iv), f"{sys_name}: S_norm_ub under-reported or non-directed")
        _require(C_cub_hi_q >= _iv_hi_frac(C_cub_re) and bs["C_cub_tot_ub"] == _iv_hi_float(C_cub_cert_iv), f"{sys_name}: C_cub_tot_ub under-reported or non-directed")

        margin_re = iv.mpf(2) * beta_margin_iv - C_cub_re * delta_boot_iv
        mod_inv_re = m_cert_iv * C_dM_re * S_re * delta_boot_iv
        blow_int_re = C_mod_re * (S_re ** 2) * (delta_boot_iv ** 2) / (iv.mpf(2) * beta_nl_iv)

        margin_cert_iv, margin_lo_q, _ = _decode_exact_iv(bs["exact_iv"]["margin_nl_lb"], f"{sys_name}.margin_nl")
        mod_inv_cert_iv, _, mod_inv_hi_q = _decode_exact_iv(bs["exact_iv"]["mod_invert_ratio_ub"], f"{sys_name}.mod_inv")
        blow_cert_iv, _, blow_hi_q = _decode_exact_iv(bs["exact_iv"]["blowup_int_ub"], f"{sys_name}.blowup_int")

        _require(_iv_lo_float(margin_re) > 0.0 and bs["margin_nl_lb"] == _iv_lo_float(margin_cert_iv) and margin_lo_q <= _iv_lo_frac(margin_re), f"{sys_name}: margin_nl failed")
        _require(_iv_hi_float(mod_inv_re) < 0.5 and bs["mod_invert_ratio_ub"] == _iv_hi_float(mod_inv_cert_iv) and _iv_hi_frac(mod_inv_re) <= mod_inv_hi_q < Fraction(1, 2), f"{sys_name}: mod_invert_ratio failed")
        _require(_iv_hi_float(blow_int_re) < 0.25 and bs["blowup_int_ub"] == _iv_hi_float(blow_cert_iv) and _iv_hi_frac(blow_int_re) <= blow_hi_q < Fraction(1, 4), f"{sys_name}: blowup_int failed")
        _require(_iv_hi_float(S_re * delta_boot_iv) < 0.5, f"{sys_name}: S_norm * delta_boot >= 0.5")

        n_un_cert = _strict_int(bs["n_unstable_modes"], f"{sys_name}.bs.n_unstable_modes")
        n_mod_cert = _strict_int(bs["n_modulation_params"], f"{sys_name}.bs.n_modulation_params")
        codim_cert = _strict_int(bs["codimension"], f"{sys_name}.bs.codimension")
        _require(n_un_cert == n_un_re == 2 and n_mod_cert == 2 and codim_cert == n_un_re - n_mod_cert == 0, f"{sys_name}: codimension derivation mismatch")
        _require(bs.get("conditional_finite_time_blowup_closed") is True, f"{sys_name}: conditional_finite_time_blowup_closed != True")

        # 2D IFT independent recomputation directly on the fixed exact public binary64 tuple (r_a, delta_init_H4)
        _require(ift.get("initial_data_space") == "H^4_weighted (odd perturbations)", f"{sys_name}: bad initial_data_space")
        r_a_iv, r_a_lo_q, r_a_hi_q = _decode_exact_iv(ift["exact_iv"]["r_a"], f"{sys_name}.r_a")
        d_init_iv, d_init_lo_q, d_init_hi_q = _decode_exact_iv(ift["exact_iv"]["delta_init_H4"], f"{sys_name}.delta_init_H4")
        r_a_pub_q = _strict_frac(ift["r_a"], f"{sys_name}.r_a_pub", positive=True)
        dinit_pub_q = _strict_frac(ift["delta_init_H4"], f"{sys_name}.dinit_pub", positive=True)
        _require(r_a_lo_q == r_a_hi_q == r_a_pub_q > 0, f"{sys_name}: r_a must equal exact public binary64 witness")
        _require(d_init_lo_q == d_init_hi_q == dinit_pub_q > 0, f"{sys_name}: delta_init_H4 must equal exact public binary64 witness")

        h4_sum = n_th2_w2 + n_xth1_pp_w2 + n_th3_w3 + n_xth1_ppp_w3 + iv.mpf(1)
        C_J0_re = iv.mpf(4) * psi_sum_re
        L_IFT_re = iv.mpf(8) * psi_sum_re * (h4_sum + n_th4_w4)
        C_shift_re = iv.mpf(4) * h4_sum
        _require(_strict_frac(ift["C_J0_ub"], f"{sys_name}.C_J0", positive=True) >= _iv_hi_frac(C_J0_re), f"{sys_name}: C_J0 under-reported")
        _require(_strict_frac(ift["L_IFT_ub"], f"{sys_name}.L_IFT", positive=True) >= _iv_hi_frac(L_IFT_re), f"{sys_name}: L_IFT under-reported")
        _require(_strict_frac(ift["C_shift_ub"], f"{sys_name}.C_shift", positive=True) >= _iv_hi_frac(C_shift_re), f"{sys_name}: C_shift under-reported")
        _require(_iv_hi_float(iv.exp((bw + iv.mpf("4.5")) * s2 * r_a_iv)) < 1.01, f"{sys_name}: scaling weight distortion >= 1.01")
        _require(_iv_hi_float(iv.mpf(5) * d_init_iv) <= 1.0, f"{sys_name}: 5*delta_init_H4 > 1")

        self_map_re = m_cert_iv * (psi_sum_re * d_init_iv + C_J0_re * d_init_iv * r_a_iv + iv.mpf("0.5") * L_IFT_re * (r_a_iv ** 2))
        self_ratio_re = self_map_re / r_a_iv
        contr_re = m_cert_iv * (C_J0_re * d_init_iv + L_IFT_re * r_a_iv)
        init_e_re = iv.sqrt(C_P_iv + kappa_iv) * (iv.mpf(2) * d_init_iv + C_shift_re * r_a_iv)
        init_e_ratio_re = init_e_re / delta_boot_iv

        self_map_cert_iv, _, self_map_hi_q = _decode_exact_iv(ift["exact_iv"]["ift_self_map_ub"], f"{sys_name}.self_map")
        self_cert_iv, _, self_hi_q = _decode_exact_iv(ift["exact_iv"]["ift_self_map_ratio_ub"], f"{sys_name}.self_ratio")
        contr_cert_iv, _, contr_hi_q = _decode_exact_iv(ift["exact_iv"]["ift_contraction_ub"], f"{sys_name}.contr")
        init_e_cert_iv, _, init_e_val_hi_q = _decode_exact_iv(ift["exact_iv"]["init_energy_sqrt_ub"], f"{sys_name}.init_e_val")
        init_e_ratio_cert_iv, _, init_e_hi_q = _decode_exact_iv(ift["exact_iv"]["init_energy_sqrt_over_delta_boot_ub"], f"{sys_name}.init_e_ratio")

        _require(ift["ift_self_map_ub"] == _iv_hi_float(self_map_cert_iv) and _iv_hi_frac(self_map_re) <= self_map_hi_q, f"{sys_name}: ift_self_map_ub invalid")
        _require(ift["ift_self_map_ratio_ub"] == _iv_hi_float(self_cert_iv) and _iv_hi_frac(self_ratio_re) <= self_hi_q < Fraction(1), f"{sys_name}: IFT self-map ratio failed")
        _require(ift["ift_contraction_ub"] == _iv_hi_float(contr_cert_iv) and _iv_hi_frac(contr_re) <= contr_hi_q < Fraction(1, 2), f"{sys_name}: IFT contraction failed")
        _require(ift["init_energy_sqrt_ub"] == _iv_hi_float(init_e_cert_iv) and _iv_hi_frac(init_e_re) <= init_e_val_hi_q, f"{sys_name}: init_energy_sqrt_ub invalid")
        _require(ift["init_energy_sqrt_over_delta_boot_ub"] == _iv_hi_float(init_e_ratio_cert_iv) and _iv_hi_frac(init_e_ratio_re) <= init_e_hi_q < Fraction(1), f"{sys_name}: initial energy ratio failed")

        # Re-check every quantitative bound directly against the public binary64 tuple (identical to exact_iv above)
        kappa_pub = _frac_to_iv(kappa_pub_q)
        dboot_pub = _frac_to_iv(dboot_pub_q)
        r_a_pub = _frac_to_iv(r_a_pub_q)
        dinit_pub = _frac_to_iv(dinit_pub_q)
        S_pub = iv.mpf(1) / iv.sqrt(c_P_cert_iv) + iv.mpf(1) / iv.sqrt(kappa_pub)
        C_cub_pub = (
            iv.mpf(2) * C_P_iv * (iv.mpf(1) / iv.sqrt(c_P_cert_iv)) * C_R2_re * (S_pub ** 2)
            + iv.mpf(2) * kappa_pub * C_N3_re * (S_pub ** 3)
        )
        _require(_iv_hi_frac(S_pub) <= S_hi_q and _iv_hi_frac(C_cub_pub) <= C_cub_hi_q, f"{sys_name}: public S_norm/C_cub exceeds advertised bound")
        _require(_iv_lo_float(iv.mpf(2) * (gamma_3_eff_re - beta_lin_iv) - kappa_pub * (C_32_lin_re ** 2)) > 0.0, f"{sys_name}: public kappa completion failed")
        _require(margin_lo_q <= _iv_lo_frac(iv.mpf(2) * beta_margin_iv - C_cub_pub * dboot_pub) and _iv_lo_float(iv.mpf(2) * beta_margin_iv - C_cub_pub * dboot_pub) > 0.0, f"{sys_name}: public margin_nl below advertised bound")
        _require(_iv_hi_frac(m_cert_iv * C_dM_re * S_pub * dboot_pub) <= mod_inv_hi_q < Fraction(1, 2), f"{sys_name}: public mod_inv exceeds advertised bound")
        _require(_iv_hi_frac(C_mod_re * (S_pub ** 2) * (dboot_pub ** 2) / (iv.mpf(2) * beta_nl_iv)) <= blow_hi_q < Fraction(1, 4), f"{sys_name}: public blowup_int exceeds advertised bound")
        _require(_iv_hi_float(S_pub * dboot_pub) < 0.5, f"{sys_name}: public S_norm*delta_boot >= 0.5")
        self_map_pub = m_cert_iv * (psi_sum_re * dinit_pub + C_J0_re * dinit_pub * r_a_pub + iv.mpf("0.5") * L_IFT_re * (r_a_pub ** 2))
        _require(_iv_hi_frac(self_map_pub) <= self_map_hi_q and _iv_hi_frac(self_map_pub / r_a_pub) <= self_hi_q < Fraction(1), f"{sys_name}: public IFT self-map exceeds advertised bound")
        _require(_iv_hi_frac(m_cert_iv * (C_J0_re * dinit_pub + L_IFT_re * r_a_pub)) <= contr_hi_q < Fraction(1, 2), f"{sys_name}: public IFT contraction exceeds advertised bound")
        init_e_pub = iv.sqrt(C_P_iv + kappa_pub) * (iv.mpf(2) * dinit_pub + C_shift_re * r_a_pub)
        _require(_iv_hi_frac(init_e_pub) <= init_e_val_hi_q and _iv_hi_frac(init_e_pub / dboot_pub) <= init_e_hi_q < Fraction(1), f"{sys_name}: public init energy exceeds advertised bound")

        verified_systems[sys_name] = {
            "deflated_winding": defl_w,
            "n_unstable_modes": n_un_re,
            "n_modulation_params": n_mod_cert,
            "codimension": codim_cert,
            "c_P_lb": _frac_floor_float(c_P_lo_q),
            "M_mod_inv_norm_ub": _frac_ceil_float(m_cert_hi_q),
            "delta_boot": _frac_floor_float(dboot_lo_q),
            "delta_init_H4": _frac_floor_float(d_init_lo_q),
            "r_a": _frac_floor_float(r_a_lo_q),
            "ift_self_map_ratio_ub": _frac_ceil_float(self_hi_q),
            "ift_contraction_ub": _frac_ceil_float(contr_hi_q),
            "init_energy_ratio_ub": _frac_ceil_float(init_e_hi_q),
        }

    spot = None
    if with_spot_checks:
        spot = _independent_5panel_center_spot_checks(cap, bw)
        # Certified center pointwise lower bounds must never exceed certified ball upper bounds (zero epsilon)
        _require(Fraction(spot["center_D2_max_point_lb"]) <= D2_ball_hi_q, "center D2 pointwise lb exceeds ball bound")
        _require(Fraction(spot["center_neg_D2_max_point_lb"]) <= neg_D2_hi_q, "center -D2 pointwise lb exceeds ball bound")
        _require(Fraction(spot["center_D3_max_point_lb"]) <= D3_ball_hi_q, "center D3 pointwise lb exceeds ball bound")

    return {
        "verdict": "ZERO_IMPORT_PART3_TRACK1_CONDITIONAL_VERIFIED_PASS",
        "conditional": True,
        "conditional_premises": list(REQUIRED_CONDITIONAL_PREMISES),
        "upstream_continuum_status": expected_up_status,
        "verification_scope": (
            "Zero-producer-import manifest-and-hard-pin-authenticated conditional verifier: "
            "authenticates all 10 files from single-read byte buffers against both SHA256SUMS.txt "
            "and independently pinned upstream/producer/certificate digests; independently re-checks "
            "all exact-rational Part-I Q5, ball-inclusion, Track-1 kernel-sum, and 60-dps certified "
            "iv Hardy/IBP/modulation/coercivity/bootstrap/2D-IFT inequalities directly on the fixed "
            "public binary64 parameter tuple. Pass --with-spot-checks for independent 5-panel center "
            "D2/D3 spot checks with zero-epsilon pointwise lower-bound consistency."
        ),
        "zero_producer_imports": True,
        "certificate_sha256": manifest_hashes[cert_rel_key],
        "manifest_verified_files": len(manifest_hashes),
        "gamma_3_lb": _frac_floor_float(gamma_3_lo_q),
        "D2_ball_ub": _frac_ceil_float(D2_ball_hi_q),
        "neg_D2_max_ub": _frac_ceil_float(neg_D2_hi_q),
        "K_nl_exact_sum_ub": _frac_ceil_float(k_nl_sum_q),
        "K_d_exact_sum_ub": _frac_ceil_float(k_d_sum_q),
        "systems": verified_systems,
        "spot_checks": spot,
        "elapsed_sec": time.time() - t0,
    }


def verify_all(
    cert_path: Path,
    upstream_dir: Path,
    scripts_dir: Path,
    manifest_path: Path,
    with_spot_checks: bool = False,
) -> dict[str, Any]:
    """Authenticate all 10 files against manifest + hard-pinned reviewed digests and verify all mathematical checks."""
    manifest_hashes, buffers = _verify_manifest_and_read_buffers(manifest_path, cert_path, upstream_dir, scripts_dir)
    for rel, exp_sha in EXPECTED_PRODUCER_SHAS.items():
        _require(manifest_hashes[rel] == exp_sha, f"pinned producer SHA mismatch for {rel}: {manifest_hashes[rel]}")
    cert_rel_key = f"certs/{cert_path.name}"
    _require(manifest_hashes[cert_rel_key] == EXPECTED_CERT_SHA, f"pinned certificate SHA mismatch: {manifest_hashes[cert_rel_key]}")
    return _verify_loaded_buffers(manifest_hashes, buffers, cert_rel_key, with_spot_checks=with_spot_checks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-producer-import conditional verifier for HQSW Part-IIIb Track-1 closure")
    parser.add_argument("--cert", type=Path, default=REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json")
    parser.add_argument("--upstream-dir", type=Path, default=REPO_ROOT / "certs" / "upstream")
    parser.add_argument("--scripts-dir", type=Path, default=REPO_ROOT / "scripts")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "certs" / "SHA256SUMS.txt")
    parser.add_argument("--with-spot-checks", action="store_true", help="Also run independent 50-dps 5-panel center D2/D3 spot checks")
    parser.add_argument("--json", action="store_true", help="Print structured JSON report")
    args = parser.parse_args(argv)

    try:
        rep = verify_all(args.cert, args.upstream_dir, args.scripts_dir, args.manifest, with_spot_checks=args.with_spot_checks)
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(f"ZERO-IMPORT PART-IIIb TRACK-1 CONDITIONAL VERIFICATION OK ({rep['elapsed_sec']:.2f}s, directed decimal display)")
        print(f"  Manifest + hard pins: {rep['manifest_verified_files']}/10 files authenticated | conditional={rep['conditional']} | premises={len(rep['conditional_premises'])} declared assumptions (not proved by arithmetic replay)")
        for idx, prem in enumerate(rep["conditional_premises"], start=1):
            print(f"    Premise {idx}: {prem}")
        print(
            f"  D2_ball_ub<={_fmt_dec_directed(Fraction(rep['D2_ball_ub']), 6, upward=True)} < -0.15, "
            f"neg_D2_ub<={_fmt_dec_directed(Fraction(rep['neg_D2_max_ub']), 6, upward=True)}, "
            f"gamma_3_lb>={_fmt_dec_directed(Fraction(rep['gamma_3_lb']), 6, upward=False)} > 0.34"
        )
        print(
            f"  K_nl_sum<={_fmt_dec_directed(Fraction(rep['K_nl_exact_sum_ub']), 6, upward=True)} < 7.782, "
            f"K_d_sum<={_fmt_dec_directed(Fraction(rep['K_d_exact_sum_ub']), 6, upward=True)} < 4.091"
        )
        for sname, s in rep["systems"].items():
            print(
                f"  [{sname:9s}] codim={s['codimension']}, "
                f"c_P>={_fmt_dec_directed(Fraction(s['c_P_lb']), 6, upward=False)}, "
                f"|M^-1|<={_fmt_dec_directed(Fraction(s['M_mod_inv_norm_ub']), 6, upward=True)}, "
                f"delta_boot>={_fmt_dec_directed(Fraction(s['delta_boot']), 4, upward=False, sci=True)}, "
                f"delta_init_H4>={_fmt_dec_directed(Fraction(s['delta_init_H4']), 4, upward=False, sci=True)}, "
                f"r_a>={_fmt_dec_directed(Fraction(s['r_a']), 4, upward=False, sci=True)}"
            )
        if rep["spot_checks"] is not None:
            sc = rep["spot_checks"]
            print(
                f"  Spot checks: center_D2_ub<={_fmt_dec_directed(Fraction(sc['center_D2_max_spot_ub']), 6, upward=True)}, "
                f"center_-D2_ub<={_fmt_dec_directed(Fraction(sc['center_neg_D2_max_spot_ub']), 6, upward=True)}, "
                f"center_D3_ub<={_fmt_dec_directed(Fraction(sc['center_D3_max_spot_ub']), 6, upward=True)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
