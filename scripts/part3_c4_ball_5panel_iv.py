#!/usr/bin/env python3
"""
Exact 50-Digit mpmath.iv C^4 Ball Cascade, Level-3 Dissipativity, and
Symmetry-Mode / H^4 Weighted Norms for the 5-Panel HQSW Half-Plane Profile
(alpha = 1/4, beta_w = 1.24).

Adapts the hostile-referee-hardened C^4 interval ball cascade to the 5-panel
certified fixed point in certs/a025_multipanel_cap.json (unweighted ell^1(N_0)^5
x R^2 with p_eff = 3/4 < lo(p_ball)):
  - Zero float64 grids, zero magic constants, full interval diameters.
  - Rigorous Bernstein-ellipse Gauss-Legendre error bounds + closed-form far
    tail [2^30, inf) to certify exact center integral-vs-ODE defects (R0, R1, R2)
    on every panel [0, 0.05], [0.05, 0.25], [0.25, 1], [1, 4], and [4, inf).
  - Exact fixed-point contraction bounds at Order 2 (|Theta''(x)/x|) and
    Order 4 integrating factor (|Theta^(4)(x)/x|) on Panel 0 [0, 1/20], with
    zero unweighted-tail Markov differentiation and zero 0/0 division.
  - Exact regular (y_far, tau) polynomial recurrence on Panel 4 [4, inf) for
    weighted derivatives B_0..B_4, Level-3 multiplier D_{3,w}(x), and exact
    y in [0, 1] closed-end weighted L^2 integrals.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

if not __debug__:
    raise RuntimeError("part3_c4_ball_5panel_iv must run without Python -O")

from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from a025_center import certified_center_strs
from hqsw_interval import decode, hi, lo, lower, upper
import p1b_inputs


def _fmt_dec_directed(q: Fraction, places: int = 6, upward: bool = True, sci: bool = False) -> str:
    """Exact directed decimal formatter from Fraction: never rounds uppers down or lowers up."""
    if q == 0:
        return f"0.{'0' * places}e+00" if sci else (f"0.{'0' * places}" if places > 0 else "0")
    if not sci:
        scale = 10 ** places
        scaled = q * scale
        k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
        sign = "-" if k < 0 else ""
        ak = abs(k)
        whole, frac = divmod(ak, scale)
        return f"{sign}{whole}.{frac:0{places}d}" if places > 0 else f"{sign}{whole}"
    neg = q < 0
    aq = -q if neg else q
    exp = math.floor(math.log10(float(aq)))
    while aq >= Fraction(10) ** (exp + 1):
        exp += 1
    while aq < Fraction(10) ** exp:
        exp -= 1
    scale = 10 ** places
    scaled = aq * (10 ** (places - exp)) if places >= exp else aq / (10 ** (exp - places))
    round_away = (upward and not neg) or ((not upward) and neg)
    k = -((-scaled.numerator) // scaled.denominator) if round_away else (scaled.numerator // scaled.denominator)
    if k >= 10 * scale:
        k //= 10
        exp += 1
    whole, frac = divmod(k, scale)
    sign = "-" if neg else ""
    return f"{sign}{whole}.{frac:0{places}d}e{exp:+03d}" if places > 0 else f"{sign}{whole}e{exp:+03d}"


def _omitted_sliver_width(x0, sa, sb, left_integrated: bool, right_integrated: bool):
    """Outward interval upper bound on omitted endpoint sliver width when x0 lies near sa or sb."""
    left_sliver = iv.mpf(0) if left_integrated else _iv_ub_max(iv.mpf(0), x0 - sa)
    right_sliver = iv.mpf(0) if right_integrated else _iv_ub_max(iv.mpf(0), sb - x0)
    return left_sliver + right_sliver


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iv_rad(z):
    """Full interval diameter upper bound >= diam(z)."""
    return iv.mpf(hi(z)) - iv.mpf(lo(z))


def _iv_abs_ub(z):
    """Exact interval upper bound on |z|."""
    return iv.mpf(hi(abs(z)))


def _iv_ub_max(*vals):
    """Upper-endpoint maximum across iv values."""
    m = vals[0]
    for v in vals[1:]:
        if hi(v) > hi(m):
            m = v
    return iv.mpf(hi(m))


def _iv_ub_min(*vals):
    """Upper-endpoint minimum across valid iv upper bounds (never takes a lower endpoint)."""
    m = vals[0]
    for v in vals[1:]:
        if hi(v) < hi(m):
            m = v
    return iv.mpf(hi(m))


def _iv_lb_min(*vals):
    """Lower-endpoint minimum across iv lower bounds."""
    m = vals[0]
    for v in vals[1:]:
        if lo(v) < lo(m):
            m = v
    return iv.mpf(lo(m))


def _delta_mul(a_bar_ub, da_ub, b_bar_ub, db_ub):
    """Exact bound on |delta(A*B)| <= |A_bar|*dB + (|B_bar| + dB)*dA."""
    return iv.mpf(hi(a_bar_ub * db_ub + (b_bar_ub + db_ub) * da_ub))


def _delta_div_q(a_bar_ub, da_ub, q_min_iv, dq_ub):
    """Exact bound on |delta(A/q)| <= dA/q_min + (|A_bar| + dA)*dq/q_min^2."""
    return iv.mpf(hi(da_ub / q_min_iv + (a_bar_ub + da_ub) * dq_ub / (q_min_iv ** 2)))


def iv_atan(x_iv):
    """Certified directed-rounding interval enclosure of atan(x) via native mpmath.iv.atan2."""
    x_iv = iv.mpf(x_iv)
    return iv.atan2(x_iv, iv.mpf(1))


def _gamma_iv_exact(z_iv):
    """Certified directed-rounding interval enclosure of Gamma(z) on R \\ {0, -1, -2, ...} via native iv.gamma.

    Uses Gamma(z) = Gamma(z + k) / prod_{j=0}^{k-1} (z + j) to shift into [3/2, inf),
    where psi(3/2) = 2 - gamma - 2*ln(2) > 0.036 > 0 and psi'(x) > 0 on (0, inf)
    establish strict monotonicity of Gamma on [3/2, inf). Every shifted factor (z + j)
    is asserted strictly disjoint from 0 (rejecting any nonpositive integer pole inside
    the interval), and certified iv.gamma is evaluated at the shifted endpoints with
    zero nearest-rounded mp arithmetic or ad-hoc pads.
    """
    z_iv = iv.mpf(z_iv)
    assert lo(z_iv) > -50.0, f"Gamma argument out of bounded range: {z_iv}"
    cur_iv = z_iv
    denom = iv.mpf(1)
    shift = 0
    while lo(cur_iv) < 1.5:
        assert lo(cur_iv) > 0.0 or hi(cur_iv) < 0.0, f"Pole/zero inside gamma interval: {z_iv} (shifted {cur_iv})"
        denom = denom * cur_iv
        cur_iv = cur_iv + iv.mpf(1)
        shift += 1
    ga = iv.gamma(iv.mpf(cur_iv.a))
    gb = iv.gamma(iv.mpf(cur_iv.b))
    g_shifted = iv.mpf([lower(ga), upper(gb)])
    return g_shifted / denom if shift > 0 else g_shifted


def K_mellin_iv(b_iv):
    """Exact iv Mellin transform int_0^inf t^{1-b} (|1-t|^{-1/2} - (1+t)^{-1/2}) dt for b in (1/2, 3)."""
    assert lo(b_iv) > 0.5 and hi(b_iv) < 3.0, f"b={b_iv} outside (1/2, 3)"
    g_half = iv.sqrt(iv.pi)
    g2mb = _gamma_iv_exact(iv.mpf(2) - b_iv)
    gbm32 = _gamma_iv_exact(b_iv - iv.mpf("1.5"))
    return (
        g_half * (g2mb / _gamma_iv_exact(iv.mpf("2.5") - b_iv) + gbm32 / _gamma_iv_exact(b_iv - iv.mpf(1)))
        - g2mb * gbm32 / g_half
    )


def cheb_deriv_iv(c):
    """Exact Chebyshev derivative coefficients of sum_{k=0}^{n-1} c_k T_k(u) in iv."""
    n = len(c)
    if n <= 1:
        return [iv.mpf(0)]
    d = [iv.mpf(0)] * (n - 1)
    d[n - 2] = iv.mpf(2 * (n - 1)) * c[n - 1]
    for k in range(n - 3, -1, -1):
        d[k] = (d[k + 2] if k + 2 < n - 1 else iv.mpf(0)) + iv.mpf(2 * (k + 1)) * c[k + 1]
    d[0] = d[0] / iv.mpf(2)
    return d


def cheb_mul_linear_iv(c, mid, rad):
    """Exact Chebyshev coefficients of (mid + rad*u) * sum c_k T_k(u) in iv."""
    n = len(c)
    out = [iv.mpf(0)] * (n + 1)
    half_rad = rad / iv.mpf(2)
    for k, ck in enumerate(c):
        out[k] = out[k] + mid * ck
        if k == 0:
            out[1] = out[1] + rad * ck
        else:
            out[k + 1] = out[k + 1] + half_rad * ck
            out[k - 1] = out[k - 1] + half_rad * ck
    return out


def cheb_l1_ub(c):
    """Exact iv upper bound on sum |c_k|."""
    acc = iv.mpf(0)
    for ck in c:
        acc = acc + abs(ck)
    return iv.mpf(hi(acc))


def cheb_eval_iv(c, u):
    """Clenshaw evaluation of sum_{k=0}^{n-1} c_k T_k(u) in iv."""
    if not c:
        return iv.mpf(0)
    if len(c) == 1:
        return c[0]
    b1 = iv.mpf(0)
    b2 = iv.mpf(0)
    two_u = iv.mpf(2) * u
    for ck in reversed(c[1:]):
        b1, b2 = ck + two_u * b1 - b2, b1
    return c[0] + u * b1 - b2


def cheb_eval_mvt_iv(c, c_deriv_l1, u_box):
    """Mean-Value-Theorem interval enclosure of sum c_k T_k(u) on u_box subset [-1, 1]."""
    u_lo_mp = lower(u_box)
    u_hi_mp = upper(u_box)
    assert u_lo_mp >= mp.mpf(-1) - mp.mpf("1e-40") and u_hi_mp <= mp.mpf(1) + mp.mpf("1e-40"), f"u_box out of [-1, 1]: {u_box}"
    u_lo = iv.mpf(u_lo_mp)
    u_hi = iv.mpf(u_hi_mp)
    ov = _iv_ub_max(iv.mpf(0), iv.mpf(-1) - u_lo, u_hi - iv.mpf(1))
    u_lo_c = iv.mpf(-1) if u_lo_mp < mp.mpf(-1) else u_lo
    u_hi_c = iv.mpf(1) if u_hi_mp > mp.mpf(1) else u_hi
    if u_lo_mp > u_hi_mp or upper(u_lo_c) > upper(u_hi_c):
        u_lo_c, u_hi_c = iv.mpf(-1), iv.mpf(1)
    u_mid = (u_lo_c + u_hi_c) / iv.mpf(2)
    u_rad = (u_hi_c - u_lo_c) / iv.mpf(2) + ov
    val_mid = cheb_eval_iv(c, u_mid)
    err = hi(u_rad * c_deriv_l1)
    return val_mid + iv.mpf([-err, err])


def _legendre_P_and_dP_mp(n: int, x):
    """Evaluate Legendre P_n(x) and P_n'(x) in ambient mpmath precision."""
    p0 = mp.mpf(1)
    p1 = x
    for k in range(1, n):
        p2 = ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
        p0, p1 = p1, p2
    dp = n * (x * p1 - p0) / (x * x - mp.mpf(1))
    return p1, dp


def _legendre_P_and_dP_iv(n: int, x):
    """Evaluate Legendre P_n(x) and P_n'(x) in ambient iv precision."""
    p0 = iv.mpf(1)
    p1 = x
    for k in range(1, n):
        p2 = (iv.mpf(2 * k + 1) * x * p1 - iv.mpf(k) * p0) / iv.mpf(k + 1)
        p0, p1 = p1, p2
    dp = iv.mpf(n) * (x * p1 - p0) / (x * x - iv.mpf(1))
    return p1, dp


def iv_roots_gl(n: int):
    """Compute and interval-verify n-point Gauss-Legendre nodes & weights on [-1, 1] in pure mpmath."""
    assert n >= 2
    old_mp_dps = mp.dps
    old_iv_dps = iv.dps
    mp.dps = 95
    iv.dps = 90
    try:
        eps = mp.mpf("1e-62")
        nodes_iv = []
        weights_iv = []
        for k in range(n):
            # Standard Tricomi asymptotic initial guess (strictly ordered in (-1, 1))
            x = -mp.cos(mp.pi * (k + mp.mpf("0.75")) / (n + mp.mpf("0.5")))
            for _ in range(15):
                px, dpx = _legendre_P_and_dP_mp(n, x)
                dx = px / dpx
                x -= dx
                if abs(dx) < mp.mpf("1e-85"):
                    break
            xa = x - eps
            xb = x + eps
            pa, _ = _legendre_P_and_dP_iv(n, iv.mpf(xa))
            pb, _ = _legendre_P_and_dP_iv(n, iv.mpf(xb))
            # Certified sign change proves a root lies strictly inside [xa, xb]
            assert (hi(pa) < 0.0 and lo(pb) > 0.0) or (lo(pa) > 0.0 and hi(pb) < 0.0), (
                f"GL root sign-bracket failed at n={n}, k={k}"
            )
            x_iv = iv.mpf([xa, xb])
            _, dp_iv = _legendre_P_and_dP_iv(n, x_iv)
            assert not (lo(dp_iv) <= 0.0 <= hi(dp_iv)), f"GL derivative bracket contains 0 at k={k}"
            w_iv = iv.mpf(2) / ((iv.mpf(1) - x_iv * x_iv) * dp_iv * dp_iv)
            assert lo(w_iv) > 0.0
            nodes_iv.append(x_iv)
            weights_iv.append(w_iv)

        # Verify strict disjoint ordering inside (-1, 1) -> all n distinct roots captured
        assert lo(nodes_iv[0]) > -1.0 and hi(nodes_iv[-1]) < 1.0
        for k in range(n - 1):
            assert hi(nodes_iv[k]) < lo(nodes_iv[k + 1]), f"GL roots not strictly separated at k={k}"
        w_sum = sum(weights_iv, iv.mpf(0))
        assert lo(w_sum) <= 2.0 <= hi(w_sum), f"GL weight sum does not enclose 2: {w_sum}"
    finally:
        mp.dps = old_mp_dps
        iv.dps = old_iv_dps
    return nodes_iv, weights_iv


def _panel4_symbolic_coeffs(p_val, bi_val):
    """
    Build exact bivariate polynomials C_k(m, j) representing:
      Theta^{(k)}(x) = s_x^{1 - (k mod 2)} * r^{-(p + k - 1)} * B_k(y, tau)
    where B_k(y, tau) = sum_{m,j} C_k[(m,j)] * tau^m * y^j * g_4^{(j)}(y),
    r = sqrt(1+x^2), tau = 1/(1+x^2), s_x = x/r = sqrt(1-tau), y = ((1+x^2)/17)^{-bi}.
    """
    def step_even_to_odd(C, k):
        res = {}
        def add(m, j, val):
            res[(m, j)] = res.get((m, j), iv.mpf(0)) + val
        for (m, j), v in C.items():
            add(m + 1, j, v)
            dval = (-(p_val + iv.mpf(k - 1)) - iv.mpf(2) * bi_val * iv.mpf(j) - iv.mpf(2 * m)) * v
            add(m, j, dval)
            add(m + 1, j, -dval)
            add(m, j + 1, -iv.mpf(2) * bi_val * v)
            add(m + 1, j + 1, iv.mpf(2) * bi_val * v)
        return res

    def step_odd_to_even(C, k):
        res = {}
        def add(m, j, val):
            res[(m, j)] = res.get((m, j), iv.mpf(0)) + val
        for (m, j), v in C.items():
            add(m, j, (-(p_val + iv.mpf(k - 1)) - iv.mpf(2) * bi_val * iv.mpf(j) - iv.mpf(2 * m)) * v)
            add(m, j + 1, -iv.mpf(2) * bi_val * v)
        return res

    C0 = {(0, 0): iv.mpf(1)}
    C1 = step_even_to_odd(C0, 0)
    C2 = step_odd_to_even(C1, 1)
    C3 = step_even_to_odd(C2, 2)
    C4 = step_odd_to_even(C3, 3)
    C5 = step_even_to_odd(C4, 4)
    return (C0, C1, C2, C3, C4, C5)


def _eval_B_on_ybox(Ck, tau_box, yg_box):
    acc = iv.mpf(0)
    for (m, j), v in Ck.items():
        t_pow = iv.mpf(1) if m == 0 else (tau_box ** m)
        acc = acc + v * t_pow * yg_box[j]
    return acc


def load_5panel_part1_data(p1: dict, s1: dict) -> dict:
    """Decode lossless Part-I parameters and build center 5-panel Chebyshev representations."""
    iv.dps = 50
    mp.dps = 50
    assert p1["verdict"] == "CERTIFIED_NK_CAP_PASS"
    assert p1["tier"] == "interval_cap"
    assert p1["alpha"] == "1/4"

    N_list = [int(n) for n in p1["N_list"]]
    assert N_list == [int(n) for n in s1["N_list"]]
    edges_iv = [iv.mpf(num) / iv.mpf(den) for num, den in p1["edges_frac"]]
    assert len(edges_iv) == 5 and len(N_list) == 5

    # Enforce exact Part-I ball parameter attainment and radius binding via p1b_inputs
    p1b_inputs.parameters(p1)
    cp = p1["certified_parameters"]
    p_ball = decode(cp["p"]["exact_iv"])
    beta_inf_ball = decode(cp["beta_inf"]["exact_iv"])
    tcl_ball = decode(cp["tilde_c_l"]["exact_iv"])
    tct_ball = decode(cp["tilde_c_theta"]["exact_iv"])
    lam0_ball = decode(cp["lam0"]["exact_iv"])
    r_lo_iv = iv.mpf(hi(decode(p1["radii_check"]["r_lo"]["exact_iv"])))

    # Certified centre z_bar_exact from the Part-I CAP (not the Newton seed s1; see a025_center.py).
    # s1 is used only for the panel layout (N_list).
    a_bar_strs, p_bar_str, lam0_bar_str = certified_center_strs(p1)
    p_bar = iv.mpf(p_bar_str)
    lam0_bar = iv.mpf(lam0_bar_str)
    beta_bar = (p_bar - iv.mpf("0.5")) / iv.mpf(2)
    tcl_bar = iv.mpf(1) / (iv.mpf(2) * beta_bar)
    tct_bar = tcl_bar * (iv.mpf(1) - p_bar)

    assert hi(abs(p_bar - p_ball)) <= hi(r_lo_iv) + 1e-45
    assert hi(abs(lam0_bar - lam0_ball)) <= hi(r_lo_iv) + 1e-45
    # Identity c_theta = c_l(1-p) holds for the true values, so 0 must lie in the enclosure (old 1e-10 width check assumed the legacy 1e-12 ball).
    _d = tct_ball - tcl_ball * (iv.mpf(1) - p_ball)
    assert lo(_d) <= 0 <= hi(_d)

    a_all = [iv.mpf(s) for s in a_bar_strs]
    offsets = []
    off = 0
    for N in N_list:
        offsets.append((off, off + N + 1))
        off += N + 1
    assert off == len(a_all)
    a_panels = [a_all[r0:r1] for r0, r1 in offsets]

    fin_panels = []
    for m in range(4):
        a_e, b_e = edges_iv[m], edges_iv[m + 1]
        mid_x = (a_e + b_e) / iv.mpf(2)
        rad_x = (b_e - a_e) / iv.mpf(2)
        du_dx = iv.mpf(1) / rad_x
        c0 = a_panels[m]
        c_f1u = cheb_deriv_iv(c0)
        f1 = [v * du_dx for v in c_f1u]
        f2 = [v * du_dx for v in cheb_deriv_iv(f1)]
        f3 = [v * du_dx for v in cheb_deriv_iv(f2)]
        f4 = [v * du_dx for v in cheb_deriv_iv(f3)]

        th0 = cheb_mul_linear_iv(c0, mid_x, rad_x)
        th1_u = cheb_deriv_iv(th0)
        th1 = [v * du_dx for v in th1_u]
        th2_u = cheb_deriv_iv(th1)
        th2 = [v * du_dx for v in th2_u]
        th3_u = cheb_deriv_iv(th2)
        th3 = [v * du_dx for v in th3_u]
        th4_u = cheb_deriv_iv(th3)
        th4 = [v * du_dx for v in th4_u]
        th5_u = cheb_deriv_iv(th4)
        th5 = [v * du_dx for v in th5_u]
        th6_u = cheb_deriv_iv(th5)

        fin_panels.append({
            "a": a_e, "b": b_e, "mid": mid_x, "rad": rad_x, "du_dx": du_dx,
            "f": (c0, f1, f2, f3, f4),
            "f_l1_u": tuple(cheb_l1_ub(d) for d in (c_f1u, cheb_deriv_iv(f1), cheb_deriv_iv(f2), cheb_deriv_iv(f3), cheb_deriv_iv(f4))),
            "th": (th0, th1, th2, th3, th4),
            "th_l1_u": tuple(cheb_l1_ub(d) for d in (th1_u, th2_u, th3_u, th4_u, th5_u)),
            "th5": th5,
            "th5_l1_u": cheb_l1_ub(th6_u),
        })

    g4_list = [a_panels[4]]
    for _ in range(5):
        g4_list.append([iv.mpf(2) * v for v in cheb_deriv_iv(g4_list[-1])])
    yg4_poly = []
    yg4_l1_u = []
    for j in range(6):
        poly = list(g4_list[j])
        for _ in range(j):
            poly = cheb_mul_linear_iv(poly, iv.mpf("0.5"), iv.mpf("0.5"))
        yg4_poly.append(poly)
        yg4_l1_u.append(cheb_l1_ub(cheb_deriv_iv(poly)))

    C_far_bar = _panel4_symbolic_coeffs(p_bar, beta_bar)

    alpha_iv = iv.mpf(1) / iv.mpf(4)
    c0_iv = (iv.mpf(2) ** (2 * alpha_iv - 1)) * iv.gamma(1 + alpha_iv) / (iv.pi * iv.gamma(1 - alpha_iv))
    C_hp_iv = c0_iv / alpha_iv

    return {
        "N_list": N_list,
        "edges_iv": edges_iv,
        "R_far_iv": edges_iv[-1],
        "p_ball": p_ball,
        "beta_inf_ball": beta_inf_ball,
        "tcl_ball": tcl_ball,
        "tct_ball": tct_ball,
        "lam0_ball": lam0_ball,
        "r_lo": r_lo_iv,
        "p_bar": p_bar,
        "beta_bar": beta_bar,
        "tcl_bar": tcl_bar,
        "tct_bar": tct_bar,
        "lam0_bar": lam0_bar,
        "C_hp_iv": C_hp_iv,
        "C_hp_eff_ball": abs(tct_ball * lam0_ball * C_hp_iv),
        "C_hp_eff_bar": abs(tct_bar * lam0_bar * C_hp_iv),
        "fin_panels": fin_panels,
        "g4_cheb": g4_list,
        "g4_l1": tuple(cheb_l1_ub(g4_list[j]) for j in range(5)),
        "yg4_poly": yg4_poly,
        "yg4_l1_u": yg4_l1_u,
        "C_far_bar": C_far_bar,
    }


def eval_center_fin_box(panel: dict, x_box):
    """Evaluate center (f0, th0..th4) on x_box subset [panel.a, panel.b] via MVT."""
    u_box = (x_box - panel["mid"]) / panel["rad"]
    f0 = cheb_eval_mvt_iv(panel["f"][0], panel["f_l1_u"][0], u_box)
    th0 = cheb_eval_mvt_iv(panel["th"][0], panel["th_l1_u"][0], u_box)
    th1 = cheb_eval_mvt_iv(panel["th"][1], panel["th_l1_u"][1], u_box)
    th2 = cheb_eval_mvt_iv(panel["th"][2], panel["th_l1_u"][2], u_box)
    th3 = cheb_eval_mvt_iv(panel["th"][3], panel["th_l1_u"][3], u_box)
    th4 = cheb_eval_mvt_iv(panel["th"][4], panel["th_l1_u"][4], u_box)
    return f0, th0, th1, th2, th3, th4


def eval_center_far_ybox(data: dict, y_box, beta_w_iv):
    """
    Exact 50-dps iv enclosure of center Panel 4 on y_box subset [0, 1] using
    regular (y, tau) bivariate polynomials B_0..B_4 (zero 1/x blowup as y -> 0).
    """
    bi_bar = data["beta_bar"]
    tct = data["tct_bar"]
    u_box = iv.mpf(2) * y_box - iv.mpf(1)

    y_lo = iv.mpf(lower(y_box))
    y_hi = iv.mpf(upper(y_box))
    inv_bi = iv.mpf(1) / bi_bar
    tau_lo = iv.mpf(0) if lo(y_lo) <= 0.0 else (y_lo ** inv_bi) / iv.mpf(17)
    tau_hi = (y_hi ** inv_bi) / iv.mpf(17)
    tau_box = iv.mpf([lower(tau_lo), upper(tau_hi)])
    one_m_tau = iv.mpf(1) - tau_box
    sx_box = iv.sqrt(one_m_tau)

    yg = [cheb_eval_mvt_iv(data["yg4_poly"][j], data["yg4_l1_u"][j], u_box) for j in range(6)]
    C = data["C_far_bar"]
    B0, B1, B2, B3, B4, B5 = [_eval_B_on_ybox(C[k], tau_box, yg) for k in range(6)]

    inv_B1 = iv.mpf(1) / B1
    q_far = B0 * inv_B1
    v_over_x = tct * q_far
    v1_t = iv.mpf(1) - one_m_tau * (B0 * B2) * (inv_B1 ** 2)
    v1 = tct * v1_t
    rv2_over_sx = tct * (B2 - iv.mpf(2) * v1_t * B2 - q_far * B3) * inv_B1
    rv2 = sx_box * rv2_over_sx
    r2v3 = tct * (B3 - iv.mpf(3) * (rv2_over_sx / tct) * one_m_tau * B2 - iv.mpf(3) * v1_t * B3 - q_far * one_m_tau * B4) * inv_B1
    r3v4 = sx_box * tct * (
        B4 - iv.mpf(4) * (r2v3 / tct) * B2 - iv.mpf(6) * (rv2_over_sx / tct) * B3 - iv.mpf(4) * v1_t * B4 - q_far * B5
    ) * inv_B1

    num_D2 = beta_w_iv * B1 + iv.mpf("1.5") * B2
    num_D3 = (beta_w_iv + iv.mpf(1)) * B1 + iv.mpf("2.5") * B2
    D2 = -iv.mpf("0.5") * tct + tct * one_m_tau * q_far * (num_D2 * inv_B1)
    D3 = -iv.mpf("1.5") * tct + tct * one_m_tau * q_far * (num_D3 * inv_B1)

    return {
        "tau": tau_box, "one_m_tau": one_m_tau, "sx": sx_box,
        "B0": B0, "B1": B1, "B2": B2, "B3": B3, "B4": B4, "B5": B5,
        "q_far": q_far, "v_over_x": v_over_x, "v1": v1, "v1_t": v1_t,
        "rv2": rv2, "r2v3": r2v3, "r3v4": r3v4, "D2": D2, "D3": D3,
    }


def _joukowski_rho(X, Y):
    """Upper bound on |T_k(w)| <= rho^k over |Re w| <= X, |Im w| <= Y."""
    Xp = iv.mpf(max(hi(X), 1.0))
    Yp = iv.mpf(max(hi(Y), 0.0))
    cosh_eta = (iv.sqrt((Xp - iv.mpf(1)) ** 2 + Yp ** 2) + iv.sqrt((Xp + iv.mpf(1)) ** 2 + Yp ** 2)) / iv.mpf(2)
    return iv.mpf(hi(cosh_eta + iv.sqrt(_iv_ub_max(iv.mpf(0), cosh_eta ** 2 - iv.mpf(1)))))


def _cheb_bound_ellipse(coeffs, rho_w):
    """Rigorous upper bound on |sum coeffs[k] T_k(w)| when |T_k(w)| <= rho_w^k."""
    acc = iv.mpf(0)
    rk = iv.mpf(1)
    for ck in coeffs:
        acc = acc + abs(ck) * rk
        rk = rk * rho_w
    return iv.mpf(hi(acc))


def _quad_bernstein_err(M_rho, rho, n_gl: int):
    """Elementary GL truncation error bound: |I(F) - Q_n(F)| <= 8 * M_rho / (rho^{2n-1} * (rho - 1))."""
    return iv.mpf(hi((iv.mpf(8) * M_rho) / ((rho ** (2 * n_gl - 1)) * (rho - iv.mpf(1)))))


def _far_th_ellipse_ub(g4_cheb, C_far, p_bar, bi_bar, re_y_min, re_y_max, im_y_max):
    """Complex Bernstein-ellipse envelope of |Theta_bar^{(0..3)}(y)| on Re(y) in [re_y_min, re_y_max], |Im(y)| <= im_y_max."""
    re_1py2_min = iv.mpf(1) + re_y_min ** 2 - im_y_max ** 2
    assert lo(re_1py2_min) > 0.5
    abs_1py2_ub = iv.mpf(1) + re_y_max ** 2 + im_y_max ** 2
    arg_1py2 = iv_atan((iv.mpf(2) * re_y_max * im_y_max) / re_1py2_min)
    abs_yf_ub = (re_1py2_min / iv.mpf(17)) ** (-bi_bar)
    abs_yf_lb = (abs_1py2_ub / iv.mpf(17)) ** (-bi_bar)
    ang_yf = bi_bar * arg_1py2
    re_u_lo = iv.mpf(2) * abs_yf_lb * iv.cos(ang_yf) - iv.mpf(1)
    re_u_hi = iv.mpf(2) * abs_yf_ub - iv.mpf(1)
    X_u4 = _iv_ub_max(abs(re_u_lo), abs(re_u_hi), iv.mpf(1))
    Y_u4 = iv.mpf(2) * abs_yf_ub * iv.sin(ang_yf)
    rho_u4 = _joukowski_rho(X_u4, Y_u4)
    g_rho_ub = [_cheb_bound_ellipse(g4_cheb[j], rho_u4) for j in range(5)]
    abs_r_lb = iv.sqrt(re_1py2_min)
    abs_r_ub = iv.sqrt(abs_1py2_ub)
    abs_tau_ub = iv.mpf(1) / re_1py2_min
    abs_sx_ub = iv.sqrt(iv.mpf(1) + abs_tau_ub)
    yg_rho = [(abs_yf_ub ** j) * g_rho_ub[j] for j in range(5)]
    th_ub = []
    for k in range(4):
        Bk_ub = sum((abs(coeff) * (abs_tau_ub ** m) * yg_rho[j] for (m, j), coeff in C_far[k].items()), iv.mpf(0))
        r_pow_ub = (abs_r_ub ** (iv.mpf(1) - p_bar)) if k == 0 else (abs_r_lb ** (-(p_bar + iv.mpf(k - 1))))
        th_ub.append(iv.mpf(hi((abs_sx_ub if k % 2 == 0 else iv.mpf(1)) * r_pow_ub * Bk_ub)))
    return th_ub


def _build_center_y_grid(data: dict, n_gl: int = 36):
    """Precompute GL segments covering [0, 2^52] with Bernstein-ellipse analytic bounds."""
    nodes_gl, weights_gl = iv_roots_gl(n_gl)
    rho = iv.mpf("1.45")
    a_rho = (rho + iv.mpf(1) / rho) / iv.mpf(2)
    b_rho = (rho - iv.mpf(1) / rho) / iv.mpf(2)

    fin_panels = data["fin_panels"]
    p_bar = data["p_bar"]
    bi_bar = data["beta_bar"]
    g4_cheb = data["g4_cheb"]
    C_far = data["C_far_bar"]

    segs = []
    for pm in range(4):
        pan = fin_panels[pm]
        a_p, b_p = pan["a"], pan["b"]
        n_sp = 6
        step = (b_p - a_p) / iv.mpf(n_sp)
        for j in range(n_sp):
            sa = a_p + iv.mpf(j) * step
            sb = a_p + iv.mpf(j + 1) * step
            mid = (sa + sb) / iv.mpf(2)
            half = (sb - sa) / iv.mpf(2)
            u_rad = half / pan["rad"]
            X_u = abs((mid - pan["mid"]) / pan["rad"]) + u_rad * a_rho
            Y_u = u_rad * b_rho
            rho_u = _joukowski_rho(X_u, Y_u)
            th_rho_ub = [_cheb_bound_ellipse(pan["th"][k], rho_u) for k in range(4)]

            pts = []
            for ti, wi in zip(nodes_gl, weights_gl):
                y = mid + half * ti
                u = (y - pan["mid"]) / pan["rad"]
                th_vals = [cheb_eval_iv(pan["th"][k], u) for k in range(4)]
                pts.append((y, half * wi, th_vals))
            segs.append({
                "kind": "fin", "panel_idx": pm, "a": sa, "b": sb, "mid": mid, "half": half,
                "pts": pts, "th_rho_ub": th_rho_ub,
            })

    for dk in range(2, 52):
        sa = iv.mpf(1 << dk)
        sb = iv.mpf(1 << (dk + 1))
        mid = (sa + sb) / iv.mpf(2)
        half = (sb - sa) / iv.mpf(2)
        re_y_min = mid - half * a_rho
        re_y_max = mid + half * a_rho
        im_y_max = half * b_rho
        th_rho_ub = _far_th_ellipse_ub(g4_cheb, C_far, p_bar, bi_bar, re_y_min, re_y_max, im_y_max)

        pts = []
        for ti, wi in zip(nodes_gl, weights_gl):
            y = mid + half * ti
            r2 = iv.mpf(1) + y * y
            r = iv.sqrt(r2)
            tau = iv.mpf(1) / r2
            sx = y / r
            yf = (r2 / iv.mpf(17)) ** (-bi_bar)
            u4 = iv.mpf(2) * yf - iv.mpf(1)
            yg_v = [(yf ** j) * cheb_eval_iv(g4_cheb[j], u4) for j in range(5)]
            th_vals = []
            for k in range(4):
                Bk = _eval_B_on_ybox(C_far[k], tau, yg_v)
                th_vals.append((sx if k % 2 == 0 else iv.mpf(1)) * (r ** (-(p_bar + iv.mpf(k - 1)))) * Bk)
            pts.append((y, half * wi, th_vals))
        segs.append({
            "kind": "far", "dk": dk, "a": sa, "b": sb, "mid": mid, "half": half,
            "pts": pts, "th_rho_ub": th_rho_ub,
        })

    return segs, nodes_gl, weights_gl, rho, a_rho, b_rho, iv.mpf(1 << 52)


def _eval_sing_seg_s2(data: dict, x0, seg: dict, a_sub, b_sub, is_left: bool, nodes_gl, weights_gl, rho, a_rho, b_rho):
    """Evaluate K_k(x0, y) * th_k(y) on [a_sub, b_sub] touching x0 via y = x0 -/+ s^2 with Bernstein GL bound."""
    S = iv.sqrt(b_sub - a_sub)
    sgn_y = iv.mpf(-1) if is_left else iv.mpf(1)
    half_s = S / iv.mpf(2)
    fin_panels = data["fin_panels"]
    p_bar = data["p_bar"]
    bi_bar = data["beta_bar"]
    g4_cheb = data["g4_cheb"]
    C_far = data["C_far_bar"]
    n_gl = len(nodes_gl)

    def eval_th_vec(y_pt):
        if seg["kind"] == "fin":
            pan = fin_panels[seg["panel_idx"]]
            u = (y_pt - pan["mid"]) / pan["rad"]
            return [cheb_eval_iv(pan["th"][k], u) for k in range(4)]
        r2 = iv.mpf(1) + y_pt * y_pt
        r = iv.sqrt(r2)
        tau = iv.mpf(1) / r2
        sx = y_pt / r
        yf = (r2 / iv.mpf(17)) ** (-bi_bar)
        u4 = iv.mpf(2) * yf - iv.mpf(1)
        yg_v = [(yf ** j) * cheb_eval_iv(g4_cheb[j], u4) for j in range(5)]
        return [
            (sx if k % 2 == 0 else iv.mpf(1)) * (r ** (-(p_bar + iv.mpf(k - 1)))) * _eval_B_on_ybox(C_far[k], tau, yg_v)
            for k in range(4)
        ]

    accs = [iv.mpf(0)] * 4
    for ti, wi in zip(nodes_gl, weights_gl):
        s = half_s * (iv.mpf(1) + ti)
        y = x0 + sgn_y * s * s
        th_v = eval_th_vec(y)
        den = iv.sqrt(x0 + y)
        wt = half_s * wi
        for k in range(4):
            sgn_k = iv.mpf(-1) if (k % 2 == 0) else iv.mpf(1)
            accs[k] = accs[k] + wt * (iv.mpf(2) + sgn_k * (iv.mpf(2) * s / den)) * th_v[k]

    s_abs_ub = half_s * (iv.mpf(1) + a_rho)
    s2_abs_ub = s_abs_ub ** 2
    assert hi(s2_abs_ub) < hi(iv.mpf("1.5") * x0), "Singular subsegment too wide near x0"
    re_x0py_min = iv.mpf(2) * x0 - s2_abs_ub
    assert lo(re_x0py_min) > 0
    ker_s_ub = iv.mpf(2) + iv.mpf(2) * s_abs_ub / iv.sqrt(re_x0py_min)

    re_s2_lo = -(half_s * b_rho) ** 2
    re_s2_hi = s2_abs_ub
    re_y_lo = x0 + (sgn_y * re_s2_hi if is_left else sgn_y * re_s2_lo)
    re_y_hi = x0 + (sgn_y * re_s2_lo if is_left else sgn_y * re_s2_hi)
    im_y_ub = iv.mpf(2) * half_s * (iv.mpf(1) + a_rho) * (half_s * b_rho)

    if seg["kind"] == "fin":
        pan = fin_panels[seg["panel_idx"]]
        X_u = _iv_ub_max(abs((re_y_lo - pan["mid"]) / pan["rad"]), abs((re_y_hi - pan["mid"]) / pan["rad"]), iv.mpf(1))
        Y_u = im_y_ub / pan["rad"]
        rho_u = _joukowski_rho(X_u, Y_u)
        th_ub = [_cheb_bound_ellipse(pan["th"][k], rho_u) for k in range(4)]
    else:
        th_ub = _far_th_ellipse_ub(g4_cheb, C_far, p_bar, bi_bar, re_y_lo, re_y_hi, im_y_ub)

    for k in range(4):
        err_k = _quad_bernstein_err(half_s * ker_s_ub * th_ub[k], rho, n_gl)
        accs[k] = accs[k] + iv.mpf([-hi(err_k), hi(err_k)])
    return accs


def _ellipse_ker_km_kp(x0, sa, sb, mid, half, a_rho, b_rho, d_min, re_sum_min):
    """Exact Bernstein-ellipse bounds (ker_Km, ker_Kp, ker_Km, ker_Kp) exploiting K_- cancellation."""
    if lo(re_sum_min) <= 0:
        ker_kp = iv.mpf(2) / iv.sqrt(d_min)
        return (ker_kp, ker_kp, ker_kp, ker_kp)
    sd = iv.sqrt(d_min)
    sr = iv.sqrt(re_sum_min)
    ker_kp = iv.mpf(1) / sd + iv.mpf(1) / sr
    if hi(x0) < lo(sa):
        num_ub = iv.mpf(2) * x0
    elif lo(x0) > hi(sb):
        num_ub = iv.mpf(2) * (abs(mid) + half * a_rho)
    else:
        num_ub = None
    if num_ub is not None:
        ker_km_alt = num_ub / (sd * sr * (sd + sr))
        ker_km = iv.mpf(min(hi(ker_kp), hi(ker_km_alt)))
    else:
        ker_km = ker_kp
    return (ker_km, ker_kp, ker_km, ker_kp)


def _eval_smooth_sub_rec(data: dict, x0, seg: dict, sa, sb, nodes_gl, weights_gl, rho, a_rho, b_rho, depth: int = 0):
    """Integrate K_k(x0, y) * th_k(y) on smooth [sa, sb] cleanly."""
    mid = (sa + sb) / iv.mpf(2)
    half = (sb - sa) / iv.mpf(2)
    if hi(x0) < lo(sa):
        dist = sa - x0
    elif lo(x0) > hi(sb):
        dist = x0 - sb
    else:
        dist = iv.mpf(0)
    if lo(dist) < hi(half) and depth < 60:
        l_res = _eval_smooth_sub_rec(data, x0, seg, sa, mid, nodes_gl, weights_gl, rho, a_rho, b_rho, depth + 1)
        r_res = _eval_smooth_sub_rec(data, x0, seg, mid, sb, nodes_gl, weights_gl, rho, a_rho, b_rho, depth + 1)
        return [l_res[k] + r_res[k] for k in range(4)]

    if lo(dist) <= 0.0:
        if hi(sb) <= lo(x0):
            return _eval_sing_seg_s2(data, x0, seg, sa, sb, True, nodes_gl, weights_gl, rho, a_rho, b_rho)
        elif lo(sa) >= hi(x0):
            return _eval_sing_seg_s2(data, x0, seg, sa, sb, False, nodes_gl, weights_gl, rho, a_rho, b_rho)
        raise ValueError(f"Unresolved singularity in smooth subrec: x0={x0}, [{sa}, {sb}]")

    fin_panels = data["fin_panels"]
    p_bar = data["p_bar"]
    bi_bar = data["beta_bar"]
    g4_cheb = data["g4_cheb"]
    C_far = data["C_far_bar"]
    n_gl = len(nodes_gl)

    accs = [iv.mpf(0)] * 4
    for ti, wi in zip(nodes_gl, weights_gl):
        y = mid + half * ti
        if seg["kind"] == "fin":
            pan = fin_panels[seg["panel_idx"]]
            u = (y - pan["mid"]) / pan["rad"]
            th_v = [cheb_eval_iv(pan["th"][k], u) for k in range(4)]
        else:
            r2 = iv.mpf(1) + y * y
            r = iv.sqrt(r2)
            tau = iv.mpf(1) / r2
            sx = y / r
            yf = (r2 / iv.mpf(17)) ** (-bi_bar)
            u4 = iv.mpf(2) * yf - iv.mpf(1)
            yg_v = [(yf ** j) * cheb_eval_iv(g4_cheb[j], u4) for j in range(5)]
            th_v = [
                (sx if k % 2 == 0 else iv.mpf(1)) * (r ** (-(p_bar + iv.mpf(k - 1)))) * _eval_B_on_ybox(C_far[k], tau, yg_v)
                for k in range(4)
            ]
        d1 = iv.sqrt(abs(x0 - y))
        d2 = iv.sqrt(x0 + y)
        Kp = iv.mpf(1) / d1 + iv.mpf(1) / d2
        if lo(y) > hi(iv.mpf(2) * x0):
            Km = (iv.mpf(2) * x0) / (d1 * d2 * (d1 + d2))
        elif lo(x0) > hi(iv.mpf(2) * y):
            Km = (iv.mpf(2) * y) / (d1 * d2 * (d1 + d2))
        else:
            Km = iv.mpf(1) / d1 - iv.mpf(1) / d2
        wt = half * wi
        accs[0] = accs[0] + wt * Km * th_v[0]
        accs[1] = accs[1] + wt * Kp * th_v[1]
        accs[2] = accs[2] + wt * Km * th_v[2]
        accs[3] = accs[3] + wt * Kp * th_v[3]

    d_min = dist - (a_rho - iv.mpf(1)) * half
    assert lo(d_min) > 0, f"d_min <= 0: x0={x0}, sa={sa}, sb={sb}, dist={dist}, half={half}, d_min={d_min}"
    re_sum_min = x0 + sa - (a_rho - iv.mpf(1)) * half
    ker_ubs = _ellipse_ker_km_kp(x0, sa, sb, mid, half, a_rho, b_rho, d_min, re_sum_min)

    if seg["kind"] == "fin":
        pan = fin_panels[seg["panel_idx"]]
        u_rad = half / pan["rad"]
        X_u = abs((mid - pan["mid"]) / pan["rad"]) + u_rad * a_rho
        Y_u = u_rad * b_rho
        rho_u = _joukowski_rho(X_u, Y_u)
        th_ub = [_cheb_bound_ellipse(pan["th"][k], rho_u) for k in range(4)]
    else:
        re_y_min = mid - half * a_rho
        re_y_max = mid + half * a_rho
        im_y_max = half * b_rho
        th_ub = _far_th_ellipse_ub(g4_cheb, C_far, p_bar, bi_bar, re_y_min, re_y_max, im_y_max)

    for k in range(4):
        err_k = _quad_bernstein_err(half * ker_ubs[k] * th_ub[k], rho, n_gl)
        accs[k] = accs[k] + iv.mpf([-hi(err_k), hi(err_k)])
    return accs


def eval_U_center_all_iv(data: dict, precomp, x0, sup_th_far_p):
    """Evaluate exact 50-dps iv enclosures of (U_0[th0], U_1[th1], U_0[th2], U_1[th3]) at point x0 > 0."""
    segs, nodes_gl, weights_gl, rho, a_rho, b_rho, X_cut = precomp
    n_gl = len(nodes_gl)
    I_tot = [iv.mpf(0)] * 4

    for seg in segs:
        sa, sb = seg["a"], seg["b"]
        half = seg["half"]
        if hi(x0) < lo(sa):
            dist = sa - x0
        elif lo(x0) > hi(sb):
            dist = x0 - sb
        else:
            dist = iv.mpf(0)

        if lo(dist) <= 0.0:
            dx_cap = _iv_lb_min(iv.mpf("0.5") * x0, half)
            eps_tiny = iv.mpf("1e-28")
            left_bound = sa
            right_bound = sb
            # Left side [sa, x0]
            left_integrated = lo(x0 - sa) > hi(eps_tiny)
            if left_integrated:
                xL = iv.mpf(lo(x0 - dx_cap))
                if lo(xL - sa) > hi(eps_tiny):
                    res = _eval_smooth_sub_rec(data, x0, seg, sa, xL, nodes_gl, weights_gl, rho, a_rho, b_rho)
                    for k in range(4):
                        I_tot[k] = I_tot[k] + res[k]
                else:
                    xL = sa
                resL = _eval_sing_seg_s2(data, x0, seg, xL, x0, True, nodes_gl, weights_gl, rho, a_rho, b_rho)
                for k in range(4):
                    I_tot[k] = I_tot[k] + resL[k]

            # Right side [x0, sb]
            right_integrated = lo(sb - x0) > hi(eps_tiny)
            if right_integrated:
                xR = iv.mpf(hi(x0 + dx_cap))
                if lo(sb - xR) > hi(eps_tiny):
                    res = _eval_smooth_sub_rec(data, x0, seg, xR, sb, nodes_gl, weights_gl, rho, a_rho, b_rho)
                    for k in range(4):
                        I_tot[k] = I_tot[k] + res[k]
                else:
                    xR = sb
                resR = _eval_sing_seg_s2(data, x0, seg, x0, xR, False, nodes_gl, weights_gl, rho, a_rho, b_rho)
                for k in range(4):
                    I_tot[k] = I_tot[k] + resR[k]

            # Outward interval sliver bound if x0 is within 1e-28 of sa or sb (zero if x0 strictly inside)
            gap_w = _omitted_sliver_width(x0, sa, sb, left_integrated, right_integrated)
            if hi(gap_w) > 0.0:
                rem = iv.mpf(4) * iv.sqrt(gap_w)
                for k in range(4):
                    th_b = _iv_ub_max(abs(seg["th_rho_ub"][k]), sup_th_far_p[k])
                    eb = hi(rem * th_b)
                    I_tot[k] = I_tot[k] + iv.mpf([-eb, eb])
        elif lo(dist) >= hi(half) and (seg["kind"] == "far" or lo(x0 + sa - (a_rho - iv.mpf(1)) * half) > 0):
            use_km_far = lo(sa) > hi(iv.mpf(2) * x0)
            use_km_near = hi(sb) < lo(iv.mpf("0.5") * x0)
            for y, wt, th_v in seg["pts"]:
                d1 = iv.sqrt(abs(x0 - y))
                d2 = iv.sqrt(x0 + y)
                Kp = iv.mpf(1) / d1 + iv.mpf(1) / d2
                if use_km_far:
                    Km = (iv.mpf(2) * x0) / (d1 * d2 * (d1 + d2))
                elif use_km_near:
                    Km = (iv.mpf(2) * y) / (d1 * d2 * (d1 + d2))
                else:
                    Km = iv.mpf(1) / d1 - iv.mpf(1) / d2
                I_tot[0] = I_tot[0] + wt * Km * th_v[0]
                I_tot[1] = I_tot[1] + wt * Kp * th_v[1]
                I_tot[2] = I_tot[2] + wt * Km * th_v[2]
                I_tot[3] = I_tot[3] + wt * Kp * th_v[3]
            d_min = dist - (a_rho - iv.mpf(1)) * half
            re_sum_min = x0 + sa - (a_rho - iv.mpf(1)) * half
            ker_ubs = _ellipse_ker_km_kp(x0, sa, sb, seg["mid"], half, a_rho, b_rho, d_min, re_sum_min)
            for k in range(4):
                err_k = _quad_bernstein_err(half * ker_ubs[k] * seg["th_rho_ub"][k], rho, n_gl)
                I_tot[k] = I_tot[k] + iv.mpf([-hi(err_k), hi(err_k)])
        else:
            res = _eval_smooth_sub_rec(data, x0, seg, sa, sb, nodes_gl, weights_gl, rho, a_rho, b_rho)
            for k in range(4):
                I_tot[k] = I_tot[k] + res[k]

    assert hi(x0) <= lo(X_cut) * 0.5, f"x0={x0} too large for tail cutoff {X_cut}"
    p_bar = data["p_bar"]
    g4_at_0 = cheb_eval_iv(data["g4_cheb"][0], iv.mpf(-1))
    bi_bar = data["beta_bar"]
    yf_cut = ((iv.mpf(1) + X_cut * X_cut) / iv.mpf(17)) ** (-bi_bar)
    dg4_tail = data["g4_l1"][1] * yf_cut

    g4_res_0 = dg4_tail + abs(g4_at_0) * p_bar / (iv.mpf(2) * X_cut ** 2)
    lead_0 = g4_at_0 * x0 * (X_cut ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
    err_0 = (
        g4_res_0 * iv.mpf(2) * x0 * (X_cut ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
        + abs(g4_at_0) * iv.mpf(2) * (x0 ** 3) * (X_cut ** (iv.mpf("-1.5") - p_bar)) / (p_bar + iv.mpf("1.5"))
    )
    tail_0 = lead_0 + iv.mpf([-hi(err_0), hi(err_0)])

    c1_lead = (iv.mpf(1) - p_bar) * g4_at_0
    dg1_res = (
        abs(iv.mpf(1) - p_bar) * dg4_tail
        + p_bar * (abs(g4_at_0) + dg4_tail) / (X_cut ** 2)
        + iv.mpf(2) * bi_bar * yf_cut * data["g4_l1"][1]
        + abs(c1_lead) * p_bar / (iv.mpf(2) * X_cut ** 2)
    )
    lead_1 = iv.mpf(2) * c1_lead * (X_cut ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
    err_1 = (
        iv.mpf(3) * dg1_res * (X_cut ** (iv.mpf("0.5") - p_bar)) / (p_bar - iv.mpf("0.5"))
        + abs(c1_lead) * (x0 ** 2) * (X_cut ** (iv.mpf("-1.5") - p_bar)) / (p_bar + iv.mpf("1.5"))
    )
    tail_1 = lead_1 + iv.mpf([-hi(err_1), hi(err_1)])

    err_2 = sup_th_far_p[2] * iv.mpf(2) * x0 * (X_cut ** (iv.mpf("-1.5") - iv.mpf("0.75"))) / iv.mpf("2.25")
    err_3 = sup_th_far_p[3] * (iv.sqrt(iv.mpf(2)) + iv.mpf(1)) * (X_cut ** (iv.mpf("-1.5") - iv.mpf("0.75"))) / iv.mpf("2.25")
    tails = [tail_0, tail_1, iv.mpf([-hi(err_2), hi(err_2)]), iv.mpf([-hi(err_3), hi(err_3)])]

    C_hp = data["C_hp_iv"]
    return [-C_hp * (I_tot[k] + tails[k]) for k in range(4)]


def _finite_panel_d2_bounds(d2m, d2_lip):
    """Return conservative upper bounds (D2_ub, neg_D2_ub) on a finite-panel box."""
    return d2m + d2_lip, -d2m + d2_lip


def _panel0_normalized_jump_bound(junction_diffs, junctions):
    """Uniform upper bound on (1/x) * int_0^x K_even(s, a_m) ds over x in (0, 0.05] <= a_m.

    For 0 < x <= a_m, (1/x) * int_0^x (|a_m - s|^{-1/2} + (a_m + s)^{-1/2}) ds
    = 4 / (sqrt(a_m + x) + sqrt(a_m - x)) <= 2 * sqrt(2) / sqrt(a_m), attained at x = a_m.
    """
    s2 = iv.sqrt(iv.mpf(2))
    acc = iv.mpf(0)
    for diff_val, a_m in zip(junction_diffs, junctions):
        acc = acc + abs(diff_val) * (iv.mpf(2) * s2 / iv.sqrt(a_m))
    return acc


def _extrapolate_u1_at_0(U_tiny_1, x_tiny, C_hp_iv, C_U2, sup_th2_p_ub, j_norm_p0_0, j_norm_p0_1):
    """Enclose U_0[th_bar]'(0+) from U_1[th_bar'_pw](x_tiny) including both order-0 and order-1 jump terms."""
    u1_0_rad = hi(x_tiny * C_hp_iv * (C_U2 * sup_th2_p_ub + j_norm_p0_1) + C_hp_iv * j_norm_p0_0)
    return U_tiny_1 + iv.mpf([-u1_0_rad, u1_0_rad])


def _assemble_panel0_r0_v(r1_box, C_hp_eff_b, tct_b, j_norm_p0_0, R_v1_at_0):
    """Enclose sup_{x in (0, 0.05]} |(1 + lam_bar*(u_bar(x) - u_bar(0))) - V_ODE(x)|.

    Combines the Panel-0 derivative residual r1_box, the normalized order-0 junction jump
    contribution C_hp_eff_b * j_norm_p0_0, and the origin normalization mismatch R_v1_at_0
    linking ell_bar/T_bar + lam_bar*u_bar(x) to 1 + lam_bar*(u_bar(x) - u_bar(0)).
    """
    return (r1_box + C_hp_eff_b * j_norm_p0_0 + R_v1_at_0) / abs(tct_b)


def _assemble_panel0_r3_tilde(R3_p0, C_hp_eff_b, th2_0_abs, v2_0_abs, j_norm_p0_2):
    """Enclose sup_{x in (0, 0.05]} |r_2^bridge(x)| / x with normalized interior derivative jumps."""
    return (
        R3_p0
        + C_hp_eff_b * (iv.mpf(20) * th2_0_abs * iv.mpf(4) * iv.sqrt(iv.mpf("0.05")) + j_norm_p0_2)
        + iv.mpf(20) * v2_0_abs
    )


def certify_profile_c4_and_d3_5panel_iv(p1: dict, s1: dict, beta_w_iv) -> dict:
    """Full 50-dps iv 5-panel C^4 ball certification & Level-3 dissipativity."""
    data = load_5panel_part1_data(p1, s1)
    p_ball = data["p_ball"]
    beta_inf_ball = data["beta_inf_ball"]
    tcl_ball = data["tcl_ball"]
    tct_ball = data["tct_ball"]
    lam0_ball = data["lam0_ball"]
    r_lo_iv = data["r_lo"]
    C_hp_iv = data["C_hp_iv"]
    C_hp_eff_ball = data["C_hp_eff_ball"]

    p_eff = iv.mpf(3) / iv.mpf(4)
    p_tail = iv.mpf(87) / iv.mpf(100)
    p_ball_min = iv.mpf(lo(p_ball))
    assert hi(p_eff) < hi(p_tail) < lo(p_ball_min), f"Weight incompatibility: p_eff={p_eff}, p_tail={p_tail}, lo(p_ball)={p_ball_min}"

    # 1. Exact C^0 weighted perturbation df_w = sup (1+x^2)^{p_eff/2} |f*(x) - f_bar(x)| (plus p_tail=0.87 on Panel 4)
    df_fin_raw = r_lo_iv
    df_w_fin_ub = iv.mpf(hi((iv.mpf(17) ** (p_eff / iv.mpf(2))) * df_fin_raw))

    dp_gap = p_ball_min - p_eff
    dp_gap_tail = p_ball_min - p_tail
    assert lo(data["p_bar"]) >= lo(p_ball) and hi(data["p_bar"]) <= hi(p_ball)
    assert lo(data["beta_bar"]) >= lo(beta_inf_ball) and hi(data["beta_bar"]) <= hi(beta_inf_ball)
    dp_rad = iv.mpf(hi(abs(p_ball - data["p_bar"])))
    db_rad = iv.mpf(hi(abs(beta_inf_ball - data["beta_bar"])))
    bi_min = iv.mpf(lo(beta_inf_ball))
    dy_inf_ub = db_rad / (iv.e * bi_min)
    sup_g4_star = data["g4_l1"][0] + r_lo_iv
    df_w_far_ub = iv.mpf(hi(
        sup_g4_star * dp_rad / (iv.e * dp_gap)
        + (iv.mpf(17) ** (-dp_gap / iv.mpf(2))) * (data["g4_l1"][1] * dy_inf_ub + r_lo_iv)
    ))
    df_w_far_tail_ub = iv.mpf(hi(
        sup_g4_star * dp_rad / (iv.e * dp_gap_tail)
        + (iv.mpf(17) ** (-dp_gap_tail / iv.mpf(2))) * (data["g4_l1"][1] * dy_inf_ub + r_lo_iv)
    ))
    df_w_glob_ub = _iv_ub_max(df_w_fin_ub, df_w_far_ub)

    # 2. Rigorous center profile bounds over ALL 5 panels (sub-box subdivision!)
    fin_panels = data["fin_panels"]
    D3_center_max = iv.mpf("-1e9")
    D2_center_max = iv.mpf("-1e9")
    neg_D2_center_max = iv.mpf(0)
    sup_f_ub = iv.mpf(0)
    sup_f_far_ub = iv.mpf(0)
    sup_f_far_tail_ub = iv.mpf(0)
    sup_v1_ub = iv.mpf(0)
    sup_w1_v2_ub = iv.mpf(0)
    sup_w2_v3_ub = iv.mpf(0)
    sup_th1_p_ub = iv.mpf(0)
    sup_th2_p_ub = iv.mpf(0)
    sup_th3_p_ub = iv.mpf(0)
    sup_th4_p_ub = iv.mpf(0)

    V_min_p0 = iv.mpf(1000)
    V_min_fin = iv.mpf(1000)
    V_min_far = iv.mpf(1000)
    sup_V_bar = iv.mpf(0)
    rb = {
        key: iv.mpf(0) for key in (
            "th1_p1", "th2_p1", "th3_p1", "th4_p1", "A1_p1", "A2_p1", "A3_p1", "v1_p1", "v2_tct_p1", "v3_tct_p1",
            "th1_p2", "th2_p2", "th3_p2", "th4_p2", "A1_p2", "A2_p2", "A3_p2", "v1_p2", "v2_tct_p2", "v3_tct_p2",
            "th1_p3", "th2_p3", "th3_p3", "th4_p3", "A1_p3", "A2_p3", "A3_p3", "v1_p3", "v2_tct_p3", "v3_tct_p3",
            "th1_far", "th2_far", "th3_far", "th4_far", "th1_far_t", "th2_far_t", "th3_far_t",
            "A1_far", "A2_far", "A3_far", "v1_far", "v2_tct_far", "v3_tct_far",
            "A2_p0", "v3_p0", "v2_over_x_p0", "th3_p0", "th2_over_x_p0", "th2_p0_max", "v2_p0_max", "f0_p0_max", "V_p0_max",
        )
    }
    rb["f0_p0_min"] = iv.mpf(1000)

    n_sub_fin = [128, 96, 96, 128]
    tct_b = data["tct_bar"]
    for pm in range(4):
        pan = fin_panels[pm]
        a_p, b_p = pan["a"], pan["b"]
        n_s = n_sub_fin[pm]
        step = (b_p - a_p) / iv.mpf(n_s)
        half_step_fin = step / iv.mpf(2)
        for j in range(n_s):
            xa = a_p if j == 0 else (a_p + iv.mpf(j) * step)
            xb_hi = b_p if j + 1 == n_s else (a_p + iv.mpf(j + 1) * step)
            xm = (xa + xb_hi) / iv.mpf(2)
            xb = iv.mpf([lower(xa), upper(xb_hi)])
            f0m, th0m, th1m, th2m, th3m, _ = eval_center_fin_box(pan, xm)
            inv1m = iv.mpf(1) / th1m
            v0m = tct_b * th0m * inv1m
            v1m = (tct_b * th1m - v0m * th2m) * inv1m
            r2m = iv.mpf(1) + xm * xm
            vx_m = (xm / r2m) * v0m
            D2m = tct_b - iv.mpf("1.5") * v1m + beta_w_iv * vx_m
            D3m = tct_b - iv.mpf("2.5") * v1m + (beta_w_iv + iv.mpf(1)) * vx_m

            f0, th0, th1, th2, th3, th4 = eval_center_fin_box(pan, xb)
            inv1 = iv.mpf(1) / th1
            V_ode = f0 * inv1
            v0_ode = tct_b * th0 * inv1
            v1_ode = (tct_b * th1 - v0_ode * th2) * inv1
            v2_ode = (tct_b * th2 - iv.mpf(2) * v1_ode * th2 - v0_ode * th3) * inv1
            v3_ode = (tct_b * th3 - iv.mpf(3) * v2_ode * th2 - iv.mpf(3) * v1_ode * th3 - v0_ode * th4) * inv1
            r2 = iv.mpf(1) + xb * xb
            d_qvx = ((iv.mpf(1) - xb * xb) / (r2 * r2)) * v0_ode + (xb / r2) * v1_ode
            d2_lip = half_step_fin * abs(-iv.mpf("1.5") * v2_ode + beta_w_iv * d_qvx)
            D2_ub, neg_D2_ub = _finite_panel_d2_bounds(D2m, d2_lip)
            D3 = D3m + half_step_fin * abs(-iv.mpf("2.5") * v2_ode + (beta_w_iv + iv.mpf(1)) * d_qvx)

            if hi(D3) > hi(D3_center_max): D3_center_max = iv.mpf(hi(D3))
            if hi(D2_ub) > hi(D2_center_max): D2_center_max = iv.mpf(hi(D2_ub))
            if hi(neg_D2_ub) > hi(neg_D2_center_max): neg_D2_center_max = iv.mpf(hi(neg_D2_ub))
            if lo(V_ode) < lo(V_min_fin): V_min_fin = iv.mpf(lo(V_ode))
            if hi(V_ode) > hi(sup_V_bar): sup_V_bar = iv.mpf(hi(V_ode))

            fv = abs(f0) * (r2 ** (p_eff / iv.mpf(2)))
            v1v = abs(v1_ode)
            w1v2 = iv.sqrt(r2) * abs(v2_ode)
            w2v3 = r2 * abs(v3_ode)
            t1v = (r2 ** (p_eff / iv.mpf(2))) * abs(th1)
            t2v = (r2 ** ((iv.mpf(1) + p_eff) / iv.mpf(2))) * abs(th2)
            t3v = (r2 ** ((iv.mpf(2) + p_eff) / iv.mpf(2))) * abs(th3)
            t4v = (r2 ** ((iv.mpf(3) + p_eff) / iv.mpf(2))) * abs(th4)
            if hi(fv) > hi(sup_f_ub): sup_f_ub = iv.mpf(hi(fv))
            if hi(v1v) > hi(sup_v1_ub): sup_v1_ub = iv.mpf(hi(v1v))
            if hi(w1v2) > hi(sup_w1_v2_ub): sup_w1_v2_ub = iv.mpf(hi(w1v2))
            if hi(w2v3) > hi(sup_w2_v3_ub): sup_w2_v3_ub = iv.mpf(hi(w2v3))
            if hi(t1v) > hi(sup_th1_p_ub): sup_th1_p_ub = iv.mpf(hi(t1v))
            if hi(t2v) > hi(sup_th2_p_ub): sup_th2_p_ub = iv.mpf(hi(t2v))
            if hi(t3v) > hi(sup_th3_p_ub): sup_th3_p_ub = iv.mpf(hi(t3v))
            if hi(t4v) > hi(sup_th4_p_ub): sup_th4_p_ub = iv.mpf(hi(t4v))

            a1v = abs(iv.mpf(1) - v1_ode / tct_b)
            a2v = abs(iv.mpf(1) - iv.mpf(2) * v1_ode / tct_b)
            a3v = abs(iv.mpf(1) - iv.mpf(3) * v1_ode / tct_b)
            v2t = w1v2 / abs(tct_b)
            v3t = w2v3 / abs(tct_b)

            if pm == 0:
                if lo(V_ode) < lo(V_min_p0): V_min_p0 = iv.mpf(lo(V_ode))
                if hi(V_ode) > hi(rb["V_p0_max"]): rb["V_p0_max"] = iv.mpf(hi(V_ode))
                if lo(f0) < lo(rb["f0_p0_min"]): rb["f0_p0_min"] = iv.mpf(lo(f0))
                if hi(f0) > hi(rb["f0_p0_max"]): rb["f0_p0_max"] = iv.mpf(hi(f0))
                if hi(a2v) > hi(rb["A2_p0"]): rb["A2_p0"] = iv.mpf(hi(a2v))
                if hi(abs(v3_ode)) > hi(rb["v3_p0"]): rb["v3_p0"] = iv.mpf(hi(abs(v3_ode)))
                if hi(abs(th3)) > hi(rb["th3_p0"]): rb["th3_p0"] = iv.mpf(hi(abs(th3)))
                if hi(abs(th2)) > hi(rb["th2_p0_max"]): rb["th2_p0_max"] = iv.mpf(hi(abs(th2)))
                if hi(abs(v2_ode)) > hi(rb["v2_p0_max"]): rb["v2_p0_max"] = iv.mpf(hi(abs(v2_ode)))
            elif pm == 1:
                for kn, val in [("th1_p1", t1v), ("th2_p1", t2v), ("th3_p1", t3v), ("th4_p1", t4v),
                                ("A1_p1", a1v), ("A2_p1", a2v), ("A3_p1", a3v), ("v1_p1", v1v), ("v2_tct_p1", v2t), ("v3_tct_p1", v3t)]:
                    if hi(val) > hi(rb[kn]): rb[kn] = iv.mpf(hi(val))
            elif pm == 2:
                for kn, val in [("th1_p2", t1v), ("th2_p2", t2v), ("th3_p2", t3v), ("th4_p2", t4v),
                                ("A1_p2", a1v), ("A2_p2", a2v), ("A3_p2", a3v), ("v1_p2", v1v), ("v2_tct_p2", v2t), ("v3_tct_p2", v3t)]:
                    if hi(val) > hi(rb[kn]): rb[kn] = iv.mpf(hi(val))
            elif pm == 3:
                for kn, val in [("th1_p3", t1v), ("th2_p3", t2v), ("th3_p3", t3v), ("th4_p3", t4v),
                                ("A1_p3", a1v), ("A2_p3", a2v), ("A3_p3", a3v), ("v1_p3", v1v), ("v2_tct_p3", v2t), ("v3_tct_p3", v3t)]:
                    if hi(val) > hi(rb[kn]): rb[kn] = iv.mpf(hi(val))

    fp0_bar = cheb_eval_iv(fin_panels[0]["f"][1], iv.mpf(-1))
    th2_0_abs = iv.mpf(hi(iv.mpf(2) * abs(fp0_bar)))
    v2_0_abs = iv.mpf(hi(abs(tct_b) * th2_0_abs / rb["f0_p0_min"]))
    # Linearly bridged profiles th2_tilde = th2_bar - th2(0)*(1-20x) and v2_tilde = v2_ode - v2_ode(0)*(1-20x) on [0, 0.05] vanish at x=0 identically.
    rb["th2_over_x_p0"] = iv.mpf(hi(rb["th3_p0"] + iv.mpf(20) * th2_0_abs))
    rb["v2_over_x_p0"] = iv.mpf(hi(rb["v3_p0"] + iv.mpf(20) * v2_0_abs))

    # Panel 4 graded y-box scan on [0, 1] with exact non-overlapping subinterval endpoints
    y_boxes_far = []
    y_edges_far = []
    for ya_b, yb_b, nb in [
        (iv.mpf(0), iv.mpf(1) / iv.mpf(256), 64),
        (iv.mpf(1) / iv.mpf(256), iv.mpf(1) / iv.mpf(32), 128),
        (iv.mpf(1) / iv.mpf(32), iv.mpf(1) / iv.mpf(4), 128),
        (iv.mpf(1) / iv.mpf(4), iv.mpf(1), 128),
    ]:
        wy = (yb_b - ya_b) / iv.mpf(nb)
        for j in range(nb):
            ya_pt = ya_b if j == 0 else (ya_b + iv.mpf(j) * wy)
            yb_pt = yb_b if j + 1 == nb else (ya_b + iv.mpf(j + 1) * wy)
            y_edges_far.append((ya_pt, yb_pt))
            y_boxes_far.append(iv.mpf([lower(ya_pt), upper(yb_pt)]))

    p_bar = data["p_bar"]
    bi_bar = data["beta_bar"]
    ef_yboxes = []
    sup_B1_p4 = iv.mpf(0)
    sup_B2_p4 = iv.mpf(0)
    for yb in y_boxes_far:
        ef = eval_center_far_ybox(data, yb, beta_w_iv)
        ef_yboxes.append(ef)
        if hi(abs(ef["B1"])) > hi(sup_B1_p4): sup_B1_p4 = iv.mpf(hi(abs(ef["B1"])))
        if hi(abs(ef["B2"])) > hi(sup_B2_p4): sup_B2_p4 = iv.mpf(hi(abs(ef["B2"])))
        if hi(ef["D3"]) > hi(D3_center_max): D3_center_max = iv.mpf(hi(ef["D3"]))
        if hi(ef["D2"]) > hi(D2_center_max): D2_center_max = iv.mpf(hi(ef["D2"]))
        if hi(-ef["D2"]) > hi(neg_D2_center_max): neg_D2_center_max = iv.mpf(hi(-ef["D2"]))
        if lo(ef["q_far"]) < lo(V_min_far): V_min_far = iv.mpf(lo(ef["q_far"]))
        if hi(ef["q_far"]) > hi(sup_V_bar): sup_V_bar = iv.mpf(hi(ef["q_far"]))

        y_hi_box = iv.mpf(hi(yb))
        r_m_dp = (iv.mpf(17) ** (-(p_bar - p_eff) / iv.mpf(2))) * (y_hi_box ** ((p_bar - p_eff) / (iv.mpf(2) * bi_bar)))
        r_m_dp_t = (iv.mpf(17) ** (-(p_bar - p_tail) / iv.mpf(2))) * (y_hi_box ** ((p_bar - p_tail) / (iv.mpf(2) * bi_bar)))
        fv = abs(ef["B0"]) * r_m_dp
        fv_t = abs(ef["B0"]) * r_m_dp_t
        t1v = abs(ef["B1"]) * r_m_dp
        t2v = ef["sx"] * abs(ef["B2"]) * r_m_dp
        t3v = abs(ef["B3"]) * r_m_dp
        t1v_t = abs(ef["B1"]) * r_m_dp_t
        t2v_t = ef["sx"] * abs(ef["B2"]) * r_m_dp_t
        t3v_t = abs(ef["B3"]) * r_m_dp_t
        t4v = ef["sx"] * abs(ef["B4"]) * r_m_dp
        v1v = abs(ef["v1"])
        w1v2 = abs(ef["rv2"])
        w2v3 = abs(ef["r2v3"])
        a1v = abs(iv.mpf(1) - ef["v1_t"])
        a2v = abs(iv.mpf(1) - iv.mpf(2) * ef["v1_t"])
        a3v = abs(iv.mpf(1) - iv.mpf(3) * ef["v1_t"])
        v2t = w1v2 / abs(tct_b)
        v3t = w2v3 / abs(tct_b)

        if hi(fv) > hi(sup_f_ub): sup_f_ub = iv.mpf(hi(fv))
        if hi(fv) > hi(sup_f_far_ub): sup_f_far_ub = iv.mpf(hi(fv))
        if hi(fv_t) > hi(sup_f_far_tail_ub): sup_f_far_tail_ub = iv.mpf(hi(fv_t))
        if hi(v1v) > hi(sup_v1_ub): sup_v1_ub = iv.mpf(hi(v1v))
        if hi(w1v2) > hi(sup_w1_v2_ub): sup_w1_v2_ub = iv.mpf(hi(w1v2))
        if hi(w2v3) > hi(sup_w2_v3_ub): sup_w2_v3_ub = iv.mpf(hi(w2v3))
        if hi(t1v) > hi(sup_th1_p_ub): sup_th1_p_ub = iv.mpf(hi(t1v))
        if hi(t2v) > hi(sup_th2_p_ub): sup_th2_p_ub = iv.mpf(hi(t2v))
        if hi(t3v) > hi(sup_th3_p_ub): sup_th3_p_ub = iv.mpf(hi(t3v))
        if hi(t4v) > hi(sup_th4_p_ub): sup_th4_p_ub = iv.mpf(hi(t4v))
        for kn, val in [("th1_far", t1v), ("th2_far", t2v), ("th3_far", t3v), ("th4_far", t4v),
                        ("th1_far_t", t1v_t), ("th2_far_t", t2v_t), ("th3_far_t", t3v_t),
                        ("A1_far", a1v), ("A2_far", a2v), ("A3_far", a3v), ("v1_far", v1v), ("v2_tct_far", v2t), ("v3_tct_far", v3t)]:
            if hi(val) > hi(rb[kn]): rb[kn] = iv.mpf(hi(val))

    V_min_center = _iv_lb_min(V_min_fin, V_min_far)
    assert lo(V_min_center) > 0.99, f"Center V_min too low: {V_min_center}"

    # 3. Analytic global Mellin-Gamma weighted-L^inf norms
    s2 = iv.sqrt(iv.mpf(2))
    B_14_12 = iv.gamma(iv.mpf("0.25")) * iv.gamma(iv.mpf("0.5")) / iv.gamma(iv.mpf("0.75"))
    B_14_14 = (iv.gamma(iv.mpf("0.25")) ** 2) / iv.gamma(iv.mpf("0.5"))
    C_U1_near = iv.mpf(4) + iv.mpf(2) * s2 + iv.mpf(4) * (s2 + iv.mpf(1)) * (iv.mpf(2) ** (iv.mpf(-1) / iv.mpf(4)))
    C_U1_far = iv.mpf(2) * B_14_12 + B_14_14
    C_U1 = _iv_ub_max(C_U1_near, C_U1_far)

    C_U2_near = s2 * (iv.mpf(4) + (iv.mpf(4) * s2 / iv.mpf(5)) * (iv.mpf(2) ** (iv.mpf(-5) / iv.mpf(4))))
    C_U2_far = s2 * K_mellin_iv(iv.mpf(11) / iv.mpf(4))
    C_U2 = _iv_ub_max(C_U2_near, C_U2_far)

    C_U3_near = iv.mpf(2) * (iv.mpf(4) + iv.mpf(2) * s2 + (iv.mpf(4) * (s2 + iv.mpf(1)) / iv.mpf(9)) * (iv.mpf(2) ** (iv.mpf(-9) / iv.mpf(4))))
    C_KP_HALF_TO_TWO = iv.mpf(2) + s2 + iv.mpf(2) * iv.sqrt(iv.mpf(3)) - iv.sqrt(iv.mpf(6))
    # Exact 2-term IBP constants on [1, inf) (Theta* in C^3, Theta*''(0+)=0; M_2 on [0, x/2], M_3 on [x/2, inf)):
    C_U3_M2_far = iv.mpf(2) * (s2 + iv.sqrt(iv.mpf(2) / iv.mpf(3))) * (iv.mpf(2) ** (iv.mpf(7) / iv.mpf(4))) + iv.mpf(24) * (iv.mpf(2) ** (iv.mpf(5) / iv.mpf(4)))
    C_U3_M3_far = (iv.mpf(2) ** (iv.mpf(15) / iv.mpf(4))) * C_KP_HALF_TO_TWO + (iv.mpf(8) / iv.mpf(9)) * (s2 + iv.mpf(1)) * (iv.mpf(2) ** (-iv.mpf(9) / iv.mpf(4)))
    C_U3 = _iv_ub_max(C_U3_near, C_U3_M2_far + C_U3_M3_far)

    # 4. Certify center integral-vs-ODE defects R_0, R_1, R_2 (plus R_3 on Panel 0) in 50-dps iv
    precomp = _build_center_y_grid(data, n_gl=32)
    tcl_b = data["tcl_bar"]
    lam0_b = data["lam0_bar"]
    C_hp_eff_b = data["C_hp_eff_bar"]
    sup_th_far_p = [sup_f_ub, sup_th1_p_ub, sup_th2_p_ub, sup_th3_p_ub]

    # Exact panel-junction jumps in th0..th3 at {0.05, 0.25, 1, 4} + th2(0)
    junctions = [fin_panels[m]["b"] for m in range(4)]
    j_sums = [iv.mpf(0)] * 4
    j_diffs_by_order = [[] for _ in range(4)]
    _, th0_0L, th1_0L, th2_0L, _, _ = eval_center_fin_box(fin_panels[0], iv.mpf(0))
    j_sums[2] = abs(th2_0L)
    for m in range(3):
        vals_L = eval_center_fin_box(fin_panels[m], fin_panels[m]["b"])
        vals_R = eval_center_fin_box(fin_panels[m + 1], fin_panels[m + 1]["a"])
        for k in range(4):
            dk = abs(vals_R[k + 1] - vals_L[k + 1])
            j_sums[k] = j_sums[k] + dk
            j_diffs_by_order[k].append(dk)
    vals_3R = eval_center_fin_box(fin_panels[3], fin_panels[3]["b"])
    ef_at_4 = eval_center_far_ybox(data, iv.mpf(1), beta_w_iv)
    r4_2 = iv.mpf(17)
    r4_1 = iv.sqrt(r4_2)
    s4_x = iv.mpf(4) / r4_1
    vals_4L = [
        iv.mpf(4) * (r4_2 ** (-p_bar / iv.mpf(2))) * ef_at_4["B0"],
        (r4_2 ** (-p_bar / iv.mpf(2))) * ef_at_4["B1"],
        s4_x * (r4_2 ** (-(p_bar + iv.mpf(1)) / iv.mpf(2))) * ef_at_4["B2"],
        (r4_2 ** (-(p_bar + iv.mpf(2)) / iv.mpf(2))) * ef_at_4["B3"],
    ]
    for k in range(4):
        dk = abs(vals_4L[k] - vals_3R[k + 1])
        j_sums[k] = j_sums[k] + dk
        j_diffs_by_order[k].append(dk)

    # Uniform Panel-0 normalized jump averages (1/x)*int_0^x K_even(s, a_m) ds <= 2*sqrt(2)/sqrt(a_m)
    j_norm_p0 = [_panel0_normalized_jump_bound(j_diffs_by_order[k], junctions) for k in range(4)]

    # Extrapolate U_0[th_bar]'(0+) = U_1[th_bar'_pw](0) - C_hp * sum_m K_even(0, a_m) * Delta_m^(0)
    # from x_tiny, including both the order-1 derivative-jump extrapolation term and order-0 value-jump term.
    x_tiny = iv.mpf("1e-12")
    U_tiny = eval_U_center_all_iv(data, precomp, x_tiny, sup_th_far_p)
    U1_at_0 = _extrapolate_u1_at_0(U_tiny[1], x_tiny, C_hp_iv, C_U2, sup_th2_p_ub, j_norm_p0[0], j_norm_p0[1])
    v1_int_at_0 = tcl_b + tct_b * lam0_b * U1_at_0
    R_v1_at_0 = abs(v1_int_at_0 - tct_b)
    assert hi(R_v1_at_0) < 1e-8, f"u(0) mismatch: {R_v1_at_0}"
    # Origin normalization mismatch |(ell_bar/T_bar + lam_bar*u_bar(0)) - 1| = |v_int'(0+) - T_bar| / |T_bar|
    # propagated into EVERY panel's R0_V defect so R0x encloses |(1 + lam_bar*(u_bar(x) - u_bar(0))) - V_ODE(x)|.
    R0_origin_mismatch = iv.mpf(hi(R_v1_at_0 / abs(tct_b)))

    v4_int_fin_bulk_ub = iv.mpf(6) * C_hp_eff_b * sup_th4_p_ub

    # Exact 64-box piecewise K_+ helpers for th3 & th4 over [0, 4]
    y_th3_boxes = []
    y_th4_boxes = []
    int_y_th4_fin = iv.mpf(0)
    for pan_y in fin_panels:
        st_y = (pan_y["b"] - pan_y["a"]) / iv.mpf(16)
        for jj in range(16):
            ya_y = pan_y["a"] if jj == 0 else (pan_y["a"] + iv.mpf(jj) * st_y)
            yb_y = pan_y["b"] if jj + 1 == 16 else (pan_y["a"] + iv.mpf(jj + 1) * st_y)
            xb_y = iv.mpf([lower(ya_y), upper(yb_y)])
            _, _, _, _, t3_y, t4_y = eval_center_fin_box(pan_y, xb_y)
            y_th3_boxes.append((ya_y, yb_y, iv.mpf(hi(abs(t3_y)))))
            s4_y = iv.mpf(hi(abs(t4_y)))
            y_th4_boxes.append((ya_y, yb_y, s4_y))
            int_y_th4_fin = int_y_th4_fin + st_y * xb_y * abs(t4_y)

    def _k_plus_box_int(xa_box, xb_box, y_boxes_vals):
        acc_04 = iv.mpf(0)
        for ya_y, yb_y, sv_y in y_boxes_vals:
            w_y = yb_y - ya_y
            i_plus = (iv.mpf(2) * w_y) / (iv.sqrt(xa_box + yb_y) + iv.sqrt(xa_box + ya_y))
            if hi(yb_y) <= lo(xa_box):
                i_minus = (iv.mpf(2) * w_y) / (iv.sqrt(xa_box - ya_y) + iv.sqrt(xa_box - yb_y))
            elif lo(ya_y) >= hi(xb_box):
                i_minus = (iv.mpf(2) * w_y) / (iv.sqrt(yb_y - xb_box) + iv.sqrt(ya_y - xb_box))
            else:
                i_minus = iv.mpf(2) * s2 * iv.sqrt(w_y)
            acc_04 = acc_04 + sv_y * (i_minus + i_plus)
        return acc_04

    def _v3_int_fin_exact_box(xa_box, xb_box, tail_4_inf):
        return iv.mpf(hi(C_hp_eff_b * (_k_plus_box_int(xa_box, xb_box, y_th3_boxes) + tail_4_inf + iv.mpf(2) * j_sums[2])))

    th3_tail_4_inf = rb["th3_far"] * (
        iv.mpf(4) * (iv.mpf(17) ** (-iv.mpf("2.75") / iv.mpf(2)))
        + (iv.sqrt(iv.mpf(5)) + iv.mpf(1)) * (iv.mpf(5) ** iv.mpf("-2.25")) / iv.mpf("2.25")
    )
    th4_tail_4_inf = rb["th4_far"] * (
        iv.mpf(4) * (iv.mpf(17) ** (-iv.mpf("3.75") / iv.mpf(2)))
        + (iv.sqrt(iv.mpf(5)) + iv.mpf(1)) * (iv.mpf(5) ** iv.mpf("-3.25")) / iv.mpf("3.25")
    )

    n_chk_fin = [32, 32, 36, 72]
    R_fin = {pm: {"R0x": iv.mpf(0), "R1": iv.mpf(0), "R2": iv.mpf(0), "R3": iv.mpf(0)} for pm in range(4)}
    u3_p0_cache = []
    for pm in range(4):
        pan = fin_panels[pm]
        a_p, b_p = pan["a"], pan["b"]
        nc = n_chk_fin[pm]
        step = (b_p - a_p) / iv.mpf(nc)
        half_step = step / iv.mpf(2)
        jump_err0 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_step) * j_sums[0]
        jump_err1 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_step) * j_sums[1]
        jump_err2 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_step) * j_sums[2]
        jump_err3 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_step) * j_sums[3]
        for j in range(nc):
            x_a = a_p + iv.mpf(j) * step
            x_b = a_p + iv.mpf(j + 1) * step
            xm = (x_a + x_b) / iv.mpf(2)
            U_k = eval_U_center_all_iv(data, precomp, xm, sup_th_far_p)
            if pm == 0:
                u3_p0_cache.append((xm, U_k[3]))
            v_int = [
                tcl_b * xm + tct_b * lam0_b * U_k[0],
                tcl_b + tct_b * lam0_b * U_k[1],
                tct_b * lam0_b * U_k[2],
                tct_b * lam0_b * U_k[3],
            ]
            _, th0_m, th1_m, th2_m, th3_m, th4_m = eval_center_fin_box(pan, xm)
            inv1_m = iv.mpf(1) / th1_m
            v0_m = tct_b * th0_m * inv1_m
            v1_m = (tct_b * th1_m - v0_m * th2_m) * inv1_m
            v2_m = (tct_b * th2_m - iv.mpf(2) * v1_m * th2_m - v0_m * th3_m) * inv1_m
            v3_m = (tct_b * th3_m - iv.mpf(3) * v2_m * th2_m - iv.mpf(3) * v1_m * th3_m - v0_m * th4_m) * inv1_m

            # 4 sub-intervals eliminate interval dependency wrapping in v3_ODE and v4_ODE
            v3_b_abs = iv.mpf(0)
            v4_b_abs = iv.mpf(0)
            sub_st = (x_b - x_a) / iv.mpf(4)
            for kk in range(4):
                xsa = x_a if kk == 0 else (x_a + iv.mpf(kk) * sub_st)
                xsb = x_b if kk + 1 == 4 else (x_a + iv.mpf(kk + 1) * sub_st)
                xb_s = iv.mpf([lower(xsa), upper(xsb)])
                u_s = (xb_s - pan["mid"]) / pan["rad"]
                _, th0_b, th1_b, th2_b, th3_b, th4_b = eval_center_fin_box(pan, xb_s)
                th5_b = cheb_eval_mvt_iv(pan["th5"], pan["th5_l1_u"], u_s)
                inv1_b = iv.mpf(1) / th1_b
                v0_b = tct_b * th0_b * inv1_b
                v1_b = (tct_b * th1_b - v0_b * th2_b) * inv1_b
                v2_b = (tct_b * th2_b - iv.mpf(2) * v1_b * th2_b - v0_b * th3_b) * inv1_b
                v3_b = (tct_b * th3_b - iv.mpf(3) * v2_b * th2_b - iv.mpf(3) * v1_b * th3_b - v0_b * th4_b) * inv1_b
                v4_b = (tct_b * th4_b - iv.mpf(4) * v3_b * th2_b - iv.mpf(6) * v2_b * th3_b - iv.mpf(4) * v1_b * th4_b - v0_b * th5_b) * inv1_b
                if hi(abs(v3_b)) > hi(v3_b_abs):
                    v3_b_abs = iv.mpf(hi(abs(v3_b)))
                if hi(abs(v4_b)) > hi(v4_b_abs):
                    v4_b_abs = iv.mpf(hi(abs(v4_b)))

            v3_loc_box = _v3_int_fin_exact_box(x_a, x_b, th3_tail_4_inf)
            v4_loc_box = iv.mpf(hi(C_hp_eff_b * (_k_plus_box_int(x_a, x_b, y_th4_boxes) + th4_tail_4_inf)))
            r3_tot_box = v3_loc_box + v3_b_abs
            r4_tot_box = v4_loc_box + v4_b_abs

            dv3_m = abs(v_int[3] - v3_m)
            dv2_m = abs(v_int[2] - v2_m)
            dv1_m = abs(v_int[1] - v1_m)
            r2_t1 = dv2_m + half_step * r3_tot_box + jump_err2
            r2_t2 = dv2_m + half_step * dv3_m + iv.mpf("0.5") * (half_step ** 2) * r4_tot_box + half_step * jump_err3 + jump_err2
            r2_box = iv.mpf(min(hi(r2_t1), hi(r2_t2)))

            r1_t2 = dv1_m + half_step * dv2_m + iv.mpf("0.5") * (half_step ** 2) * r3_tot_box + half_step * jump_err2 + jump_err1
            r1_t3 = (
                dv1_m + half_step * dv2_m + iv.mpf("0.5") * (half_step ** 2) * dv3_m
                + (iv.mpf(1) / iv.mpf(6)) * (half_step ** 3) * r4_tot_box
                + iv.mpf("0.5") * (half_step ** 2) * jump_err3 + half_step * jump_err2 + jump_err1
            )
            r1_box = iv.mpf(min(hi(r1_t2), hi(r1_t3)))
            r0_box = abs(v_int[0] - v0_m) + half_step * r1_box + jump_err0
            # Include origin normalization mismatch R_v1_at_0 / |tct_b| on all panels so R0_V bounds
            # |(1 + lam_bar*(u_bar(x) - u_bar(0))) - V_ODE(x)| rigorously everywhere on (0, 4].
            R0_V = (
                (r0_box / (tct_b * x_a) + R0_origin_mismatch)
                if pm >= 1
                else _assemble_panel0_r0_v(r1_box, C_hp_eff_b, tct_b, j_norm_p0[0], R_v1_at_0)
            )
            if hi(R0_V) > hi(R_fin[pm]["R0x"]): R_fin[pm]["R0x"] = iv.mpf(hi(R0_V))
            if hi(r1_box) > hi(R_fin[pm]["R1"]): R_fin[pm]["R1"] = iv.mpf(hi(r1_box))
            if hi(r2_box) > hi(R_fin[pm]["R2"]): R_fin[pm]["R2"] = iv.mpf(hi(r2_box))
            if pm == 0:
                r3_p0_cur = dv3_m + half_step * r4_tot_box + jump_err3
                if hi(r3_p0_cur) > hi(R_fin[0]["R3"]): R_fin[0]["R3"] = iv.mpf(hi(r3_p0_cur))

    # Panel 4 [4, inf) center defects on 7-band graded grid up to X_mid_cut = 1e15 + asymptotic tail [1e15, inf)
    int_y2_th3_fin = iv.mpf(0)
    int_y_th2_fin = iv.mpf(0)
    int_th1_fin = iv.mpf(0)
    int_y_f0_fin = iv.mpf(0)
    for m in range(4):
        pan = fin_panels[m]
        step = (pan["b"] - pan["a"]) / iv.mpf(32)
        for jj in range(32):
            xa_q = pan["a"] if jj == 0 else (pan["a"] + iv.mpf(jj) * step)
            xb_q = pan["b"] if jj + 1 == 32 else (pan["a"] + iv.mpf(jj + 1) * step)
            xb = iv.mpf([lower(xa_q), upper(xb_q)])
            f0_v, _, th1_v, th2_v, th3_v, _ = eval_center_fin_box(pan, xb)
            int_y2_th3_fin = int_y2_th3_fin + step * (xb ** 2) * abs(th3_v)
            int_y_th2_fin = int_y_th2_fin + step * xb * abs(th2_v)
            int_th1_fin = int_th1_fin + step * abs(th1_v)
            int_y_f0_fin = int_y_f0_fin + step * xb * abs(f0_v)

    X_mid_cut = iv.mpf(1000000000000000)
    far_grid = []
    for jj in range(48):
        far_grid.append((iv.mpf(4) + iv.mpf(4 * jj) / iv.mpf(48), iv.mpf(4) + iv.mpf(4 * (jj + 1)) / iv.mpf(48)))
    for a_z, b_z, n_z in [
        (8, 24, 56), (24, 128, 64), (128, 2048, 128), (2048, 65536, 96),
        (65536, 4000000, 80), (4000000, 1000000000000000, 112),
    ]:
        r_z = (iv.mpf(b_z) / iv.mpf(a_z)) ** (iv.mpf(1) / iv.mpf(n_z))
        for jj in range(n_z):
            far_grid.append((iv.mpf(a_z) * (r_z ** jj), iv.mpf(a_z) * (r_z ** (jj + 1))))

    R0_V_far = iv.mpf(0)
    R1_far = iv.mpf(0)
    R2w1_far = iv.mpf(0)
    th3_far_sc = rb["th3_far"]
    th4_far_sc = rb["th4_far"]
    c_v2_pbar = K_mellin_iv(iv.mpf(2) + p_bar)
    j_th3_sum = j_sums[3]
    j_th2_sum = j_sums[2]
    j_th1_sum = j_sums[1]
    j_th0_sum = j_sums[0]
    for j, (x_a, x_b) in enumerate(far_grid):
        xm = (x_a + x_b) / iv.mpf(2)
        half_x = (x_b - x_a) / iv.mpf(2)
        U_k = eval_U_center_all_iv(data, precomp, xm, sup_th_far_p)
        v_int = [
            tcl_b * xm + tct_b * lam0_b * U_k[0],
            tcl_b + tct_b * lam0_b * U_k[1],
            tct_b * lam0_b * U_k[2],
            tct_b * lam0_b * U_k[3],
        ]
        ym = ((iv.mpf(1) + xm * xm) / iv.mpf(17)) ** (-bi_bar)
        ef_m = eval_center_far_ybox(data, ym, beta_w_iv)
        v0_m = xm * ef_m["v_over_x"]
        v1_m = ef_m["v1"]
        v2_m = ef_m["rv2"] / iv.sqrt(iv.mpf(1) + xm * xm)
        v3_m = ef_m["r2v3"] / (iv.mpf(1) + xm * xm)
        ya = ((iv.mpf(1) + x_b * x_b) / iv.mpf(17)) ** (-bi_bar)
        yb_u = iv.mpf(1) if j == 0 else (((iv.mpf(1) + x_a * x_a) / iv.mpf(17)) ** (-bi_bar))
        ef_b = eval_center_far_ybox(data, iv.mpf([lower(ya), upper(yb_u)]), beta_w_iv)

        v3_jump_term = C_hp_eff_b * iv.mpf(2) * j_th2_sum / iv.sqrt(x_a)
        if lo(x_a) >= 8.0:
            c_04 = iv.mpf(4) * int_y2_th3_fin / (x_a ** iv.mpf("2.5"))
            c_4inf = (
                (iv.mpf(2) ** iv.mpf("2.75")) * rb["th2_far"] * (x_a ** iv.mpf("-2.25"))
                + th3_far_sc * (
                    iv.mpf(16) * (x_a ** iv.mpf("-2.25"))
                    + C_KP_HALF_TO_TWO * (iv.mpf(2) ** iv.mpf("2.75")) * (x_a ** iv.mpf("-2.25"))
                    + (s2 + iv.mpf(1)) * ((iv.mpf(2) * x_a) ** iv.mpf("-2.25")) / iv.mpf("2.25")
                )
            )
            v3_int_box_ub = v3_jump_term + C_hp_eff_b * (c_04 + c_4inf)
            v2_int_box_ub = C_hp_eff_b * (
                iv.mpf(2) * int_y_th2_fin / (x_a ** iv.mpf("1.5"))
                + sup_B2_p4 * c_v2_pbar * (x_a ** (-iv.mpf("0.5") - p_bar))
            )
            c4_04 = iv.mpf(4) * int_y_th4_fin / (x_a ** iv.mpf("1.5"))
            c4_4inf = th4_far_sc * (
                iv.mpf(4) * (iv.mpf(4) ** iv.mpf("-1.75")) / iv.mpf("1.75") * (x_a ** iv.mpf("-1.5"))
                + iv.mpf(4) * iv.sqrt(iv.mpf(3) * x_a) * ((x_a / iv.mpf(2)) ** iv.mpf("-3.75"))
                + (s2 + iv.mpf(1)) * ((iv.mpf(2) * x_a) ** iv.mpf("-3.25")) / iv.mpf("3.25")
            )
            v4_int_box_ub = C_hp_eff_b * (c4_04 + c4_4inf)
        else:
            c_4inf = th3_far_sc * (
                iv.mpf(4) * s2 * iv.sqrt(iv.mpf(12)) * (iv.mpf(17) ** (-iv.mpf("2.75") / iv.mpf(2)))
                + (s2 + iv.mpf(1)) * (iv.mpf(16) ** iv.mpf("-2.25")) / iv.mpf("2.25")
            )
            v3_int_box_ub = _v3_int_fin_exact_box(x_a, x_b, c_4inf)
            c4_th4_inf = th4_far_sc * (
                iv.mpf(4) * s2 * iv.sqrt(iv.mpf(12)) * (iv.mpf(17) ** (-iv.mpf("3.75") / iv.mpf(2)))
                + (s2 + iv.mpf(1)) * (iv.mpf(16) ** iv.mpf("-3.25")) / iv.mpf("3.25")
            )
            v4_int_box_ub = iv.mpf(hi(C_hp_eff_b * (_k_plus_box_int(x_a, x_b, y_th4_boxes) + c4_th4_inf)))
            v2_int_box_ub = C_hp_eff_b * C_U2 * sup_th2_p_ub
        v3_ode_box_ub = abs(ef_b["r2v3"]) / (iv.mpf(1) + x_a * x_a)
        v2_ode_box_ub = abs(ef_b["rv2"]) / iv.sqrt(iv.mpf(1) + x_a * x_a)
        v4_ode_box_ub = abs(ef_b["r3v4"]) / ((iv.mpf(1) + x_a * x_a) ** iv.mpf("1.5"))

        if j == 0:
            jump_far0 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_x) * j_th0_sum
            jump_far1 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_x) * j_th1_sum
            jump_far2 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_x) * j_th2_sum
            jump_far3 = iv.mpf(4) * C_hp_eff_b * iv.sqrt(half_x) * j_th3_sum
        else:
            inv_sxm4 = iv.mpf(2) * C_hp_eff_b * half_x / iv.sqrt(x_a - iv.mpf(4))
            jump_far0 = inv_sxm4 * j_th0_sum
            jump_far1 = inv_sxm4 * j_th1_sum
            jump_far2 = inv_sxm4 * j_th2_sum
            jump_far3 = inv_sxm4 * j_th3_sum

        dv3_m = abs(v_int[3] - v3_m)
        dv2_m = abs(v_int[2] - v2_m)
        dv1_m = abs(v_int[1] - v1_m)
        r3_tot_far = v3_int_box_ub + v3_ode_box_ub
        r4_tot_far = v4_int_box_ub + v4_ode_box_ub

        r2_t1 = dv2_m + half_x * r3_tot_far + jump_far2
        r2_t2 = dv2_m + half_x * dv3_m + iv.mpf("0.5") * (half_x ** 2) * r4_tot_far + half_x * jump_far3 + jump_far2
        r2_box = iv.mpf(min(hi(r2_t1), hi(r2_t2), hi(v2_int_box_ub + v2_ode_box_ub)))

        r1_t2 = dv1_m + half_x * dv2_m + iv.mpf("0.5") * (half_x ** 2) * r3_tot_far + half_x * jump_far2 + jump_far1
        r1_t3 = (
            dv1_m + half_x * dv2_m + iv.mpf("0.5") * (half_x ** 2) * dv3_m
            + (iv.mpf(1) / iv.mpf(6)) * (half_x ** 3) * r4_tot_far
            + iv.mpf("0.5") * (half_x ** 2) * jump_far3 + half_x * jump_far2 + jump_far1
        )
        r1_v2 = dv1_m + half_x * (v2_int_box_ub + v2_ode_box_ub) + jump_far1
        r1_box = iv.mpf(min(hi(r1_t2), hi(r1_t3), hi(r1_v2)))

        r0_via_r1 = abs(v_int[0] - v0_m) + half_x * r1_box + jump_far0
        r0_via_v2 = (
            abs(v_int[0] - v0_m)
            + half_x * dv1_m
            + iv.mpf("0.5") * (half_x ** 2) * (v2_int_box_ub + v2_ode_box_ub)
            + half_x * jump_far1
            + jump_far0
        )
        r0_box = iv.mpf(min(hi(r0_via_r1), hi(r0_via_v2)))
        r0V_cur = r0_box / (tct_b * x_a)
        r2w1_cur = iv.sqrt(iv.mpf(1) + x_b * x_b) * r2_box
        if hi(r0V_cur) > hi(R0_V_far): R0_V_far = iv.mpf(hi(r0V_cur))
        if hi(r1_box) > hi(R1_far): R1_far = iv.mpf(hi(r1_box))
        if hi(r2w1_cur) > hi(R2w1_far): R2w1_far = iv.mpf(hi(r2w1_cur))

    # Tail interval [1e15, inf) (reusing sup_B1_p4, int_th1_fin, int_y_f0_fin)
    exp_decay_bar = p_bar - iv.mpf("0.5")
    u1_x_tail_ub = C_hp_iv * (
        iv.mpf(2) * int_th1_fin / iv.sqrt(X_mid_cut - iv.mpf(4))
        + sup_B1_p4 * (
            iv.mpf("2.5") * (X_mid_cut ** (-exp_decay_bar)) / (iv.mpf(1) - p_bar)
            + C_KP_HALF_TO_TWO * (iv.mpf(2) ** p_bar) * (X_mid_cut ** (-exp_decay_bar))
            + (s2 + iv.mpf(1)) * ((iv.mpf(2) * X_mid_cut) ** (-exp_decay_bar)) / exp_decay_bar
        )
    )
    y_mid_cut = ((iv.mpf(1) + X_mid_cut ** 2) / iv.mpf(17)) ** (-bi_bar)
    ef_tail = eval_center_far_ybox(data, iv.mpf([0, hi(y_mid_cut)]), beta_w_iv)
    R1_far_tail = abs(tct_b * lam0_b) * u1_x_tail_ub + abs(ef_tail["v1"] - tcl_b)

    sup_B0_p4 = iv.mpf(hi(data["g4_l1"][0]))
    u0x_tail_ub = C_hp_iv * (iv.mpf(2) * int_y_f0_fin / (X_mid_cut ** iv.mpf("1.5")) + sup_B0_p4 * K_mellin_iv(p_bar) * (X_mid_cut ** (-exp_decay_bar)))
    R0_V_far_tail = (abs(tct_b * lam0_b) * u0x_tail_ub + abs(ef_tail["v_over_x"] - tcl_b)) / abs(tct_b)

    # Exact [0, 4] union [4, inf) split for x * |v''_int(x)| on x >= X_mid_cut:
    # - y in [0, 4]: K_odd(x,y) <= 2*y*x^{-3/2} -> 2 * int_y_th2_fin / sqrt(X_mid_cut)
    # - y in [4, inf): |Theta''(y)| <= sup_B2_p4 * y^{-1-p_bar}, so x * int_4^inf K_odd(x,y) y^{-1-p_bar} dy
    #   <= sup_B2_p4 * x^{1/2-p_bar} * int_0^inf t^{1-(2+p_bar)} K_odd(1,t) dt = sup_B2_p4 * K_mellin(2+p_bar) * x^{-(p_bar-1/2)}.
    xv2_int_tail = C_hp_eff_b * (
        iv.mpf(2) * int_y_th2_fin / iv.sqrt(X_mid_cut)
        + sup_B2_p4 * K_mellin_iv(iv.mpf(2) + p_bar) * (X_mid_cut ** (-exp_decay_bar))
    )
    R2w1_far_tail = iv.sqrt(iv.mpf(1) + iv.mpf(1) / (X_mid_cut ** 2)) * xv2_int_tail + abs(ef_tail["rv2"])

    R0_V_far = _iv_ub_max(R0_V_far, R0_V_far_tail) + R0_origin_mismatch
    R1_far = _iv_ub_max(R1_far, R1_far_tail)
    R2w1_far = _iv_ub_max(R2w1_far, R2w1_far_tail)

    R0_V_glob = _iv_ub_max(R_fin[0]["R0x"], R_fin[1]["R0x"], R_fin[2]["R0x"], R_fin[3]["R0x"], R0_V_far)
    R1_glob = _iv_ub_max(R_fin[0]["R1"], R_fin[1]["R1"], R_fin[2]["R1"], R_fin[3]["R1"], R1_far)
    R2_w1_glob = _iv_ub_max(*(iv.sqrt(iv.mpf(1) + fin_panels[pm]["b"] ** 2) * R_fin[pm]["R2"] for pm in range(4)), R2w1_far)

    # 5. Exact Ball Perturbation + Center Defect Algebraic Cascade
    d_tct = _iv_rad(tct_ball)
    d_tcl = _iv_rad(tcl_ball)
    d_tct_lam = _iv_rad(tct_ball * lam0_ball)
    inv_tct_lb = iv.mpf(1) / iv.mpf(lo(abs(tct_ball)))
    d_inv_tct = _iv_rad(iv.mpf(1) / tct_ball)
    lam_ub = iv.mpf(hi(abs(lam0_ball)))
    d_lam = _iv_rad(lam0_ball)

    du0_ub = iv.mpf(hi(C_hp_iv * (iv.mpf(4) * r_lo_iv + iv.mpf(2) * s2 * df_w_far_ub)))
    du_ge_005_ub = iv.mpf(hi(C_hp_iv * (
        iv.mpf(8) * iv.sqrt(iv.mpf(10)) * r_lo_iv
        + (iv.mpf(8) / (iv.mpf(5) * (iv.mpf(4) ** iv.mpf("1.25"))) + iv.mpf(4) * iv.sqrt(iv.mpf(10))) * df_w_far_ub
    )))
    dV_ball_ge_005 = iv.mpf(hi(lam_ub * (du_ge_005_ub + du0_ub) + d_lam * ((sup_V_bar + R0_V_glob + iv.mpf(1)) / lam0_b + du_ge_005_ub + du0_ub)))
    dV_tot_ge_005 = iv.mpf(hi(dV_ball_ge_005 + R0_V_glob))
    V_min_ge_005 = _iv_lb_min(V_min_fin, V_min_far) - dV_tot_ge_005
    assert lo(V_min_ge_005) > 0.99, f"V_min on [0.05, inf) <= 0.99: {V_min_ge_005}"

    c_u_p0_loc = iv.mpf(12) * iv.sqrt(iv.mpf("0.05")) + iv.mpf(6) * iv.sqrt(iv.mpf("0.1"))
    c_u_p0_out = iv.mpf(2) * (iv.mpf("0.05") ** 2) * (iv.mpf(4) / iv.mpf(3)) * (iv.mpf("0.1") ** iv.mpf("-1.5"))
    du_p0_ub = iv.mpf(hi(C_hp_iv * (iv.mpf(2) * r_lo_iv * c_u_p0_loc + c_u_p0_out * _iv_ub_max(r_lo_iv, df_w_far_ub))))
    dV_ball_p0 = iv.mpf(hi(lam_ub * du_p0_ub + d_lam * ((rb["V_p0_max"] + R_fin[0]["R0x"] + iv.mpf(1)) / lam0_b + du_p0_ub)))
    dV_tot_p0 = iv.mpf(hi(dV_ball_p0 + R_fin[0]["R0x"]))
    V_min_p0_ball = V_min_p0 - dV_tot_p0
    V_max_p0_ball = rb["V_p0_max"] + dV_tot_p0
    assert lo(V_min_p0_ball) > 0.99, f"V_min on Panel 0 failed: {V_min_p0_ball}"
    q_min_ball = _iv_lb_min(V_min_p0_ball, V_min_ge_005)

    # Localized V-perturbation bounds across all 5 regions + Order 1
    dV_tot_p1 = iv.mpf(hi(dV_ball_ge_005 + R_fin[1]["R0x"]))
    dV_tot_p2 = iv.mpf(hi(dV_ball_ge_005 + R_fin[2]["R0x"]))
    dV_tot_p3 = iv.mpf(hi(dV_ball_ge_005 + R_fin[3]["R0x"]))
    dV_tot_far = iv.mpf(hi(dV_ball_ge_005 + R0_V_far))
    d_th1_p0 = _delta_div_q(rb["f0_p0_max"], df_fin_raw, V_min_p0_ball, dV_tot_p0)
    d_th1_p1 = _delta_div_q(sup_f_ub, df_w_fin_ub, V_min_ge_005, dV_tot_p1)
    d_th1_p2 = _delta_div_q(sup_f_ub, df_w_fin_ub, V_min_ge_005, dV_tot_p2)
    d_th1_p3 = _delta_div_q(sup_f_ub, df_w_fin_ub, V_min_ge_005, dV_tot_p3)
    d_th1_mid = _iv_ub_max(d_th1_p1, d_th1_p2)
    d_th1_far = _delta_div_q(sup_f_far_ub, df_w_far_ub, V_min_ge_005, dV_tot_far)
    d_th1_far_t = _delta_div_q(sup_f_far_tail_ub, df_w_far_tail_ub, V_min_ge_005, dV_tot_far)
    d_th1_far_in_peff = iv.mpf(hi((iv.mpf(17) ** (-(p_tail - p_eff) / iv.mpf(2))) * d_th1_far_t))
    d_th1_far_eff = _iv_ub_min(d_th1_far, d_th1_far_in_peff)
    d_th1_04 = _iv_ub_max((iv.mpf("1.0025") ** (p_eff / iv.mpf(2))) * d_th1_p0, d_th1_mid, d_th1_p3)
    d_th1_b = _iv_ub_max(d_th1_04, d_th1_far_eff)

    # Region-split U_1[delta Theta'] on x in [0, 4]: [0, 4] uses p_eff, [4, inf) uses p_tail = 0.87
    C_U1_4_to_fin_t = (iv.mpf(4) ** (iv.mpf("0.5") - p_tail)) * (
        iv.gamma(iv.mpf("0.5")) * _gamma_iv_exact(p_tail - iv.mpf("0.5")) / _gamma_iv_exact(p_tail)
        + iv.mpf(1) / (p_tail - iv.mpf("0.5"))
    )
    d_v1_ball_glob = iv.mpf(hi(d_tcl + d_tct_lam * C_hp_iv * C_U1 * sup_th1_p_ub + _iv_abs_ub(C_hp_eff_ball) * C_U1 * d_th1_b))
    d_v1_ball_fin = iv.mpf(hi(_iv_ub_min(
        d_v1_ball_glob,
        d_tcl + d_tct_lam * C_hp_iv * C_U1 * sup_th1_p_ub + _iv_abs_ub(C_hp_eff_ball) * (C_U1 * d_th1_04 + C_U1_4_to_fin_t * d_th1_far_t),
    )))
    d_v1_b = iv.mpf(hi(d_v1_ball_glob + R1_glob))
    d_v1_r = {
        "p1": iv.mpf(hi(d_v1_ball_fin + R_fin[1]["R1"])),
        "p2": iv.mpf(hi(d_v1_ball_fin + R_fin[2]["R1"])),
        "p3": iv.mpf(hi(d_v1_ball_fin + R_fin[3]["R1"])),
        "far": iv.mpf(hi(d_v1_ball_glob + R1_far)),
    }
    d_v1_over_tct = _delta_mul(sup_v1_ub, d_v1_b, inv_tct_lb, d_inv_tct)
    d_v1_over_tct_r = {k: _delta_mul(rb["v1_" + k], d_v1_r[k], inv_tct_lb, d_inv_tct) for k in ("p1", "p2", "p3", "far")}

    # Order 2 on [0.05, inf) split across (p1, p2, p3, far) + exact Panel-0 contraction [0, 0.05]
    W_over_x_r = {
        "p1": iv.sqrt(iv.mpf(401)),
        "p2": iv.sqrt(iv.mpf(17)),
        "p3": s2,
        "far": iv.sqrt(iv.mpf(17)) / iv.mpf(4),
    }
    dV_map = {"p1": dV_tot_p1, "p2": dV_tot_p2, "p3": dV_tot_p3, "far": dV_tot_far}
    dth1_map = {"p1": d_th1_p1, "p2": d_th1_p2, "p3": d_th1_p3, "far": d_th1_far_eff}
    q2_r = {}
    d_th2_r = {}
    for rk in ("p1", "p2", "p3", "far"):
        q2_r[rk] = _delta_div_q(
            iv.mpf(hi(rb["A1_" + rk] * rb["th1_" + rk])),
            _delta_mul(rb["A1_" + rk], d_v1_over_tct_r[rk], rb["th1_" + rk], dth1_map[rk]),
            V_min_ge_005, dV_map[rk],
        )
        d_th2_r[rk] = iv.mpf(hi(W_over_x_r[rk] * q2_r[rk]))
    q2_far_t = _delta_div_q(
        iv.mpf(hi(rb["A1_far"] * rb["th1_far_t"])),
        _delta_mul(rb["A1_far"], d_v1_over_tct_r["far"], rb["th1_far_t"], d_th1_far_t),
        V_min_ge_005, dV_tot_far,
    )
    d_th2_far_t = iv.mpf(hi(W_over_x_r["far"] * q2_far_t))
    d_th2_ge_005 = _iv_ub_max(d_th2_r["p1"], d_th2_r["p2"], d_th2_r["p3"], d_th2_r["far"])

    I_tail2_005 = iv.mpf(4) / iv.sqrt(iv.mpf("0.05")) * iv_atan(iv.sqrt(iv.mpf(19))) + iv.mpf(2) / (iv.sqrt(iv.mpf("0.95")) * (iv.mpf(1) + p_eff))
    th1_p0_max = iv.mpf(hi((rb["f0_p0_max"] + df_fin_raw) / V_min_p0_ball))
    C2_inner = iv.mpf(hi(iv.mpf("0.5") * th1_p0_max / V_min_p0_ball * abs(lam0_ball) * C_hp_iv * iv.mpf(2) * iv.sqrt(iv.mpf("0.05"))))
    assert hi(C2_inner) < 0.55, f"Panel 0 Order-2 contraction failed: {C2_inner}"
    # Exact 32-box Fubini upper bounds on [0, 0.05] integrating against Panel 1 [0.05, 0.25]:
    # Order 2: 2/x^2 int_0^x K_odd(s,y) ds <= 4/a^2 * (2 sqrt(y) - sqrt(y-a) - sqrt(y+a)) for x in (0, a], a=0.05
    a_p0_end = iv.mpf(1) / iv.mpf(20)
    b_p1_end = iv.mpf(1) / iv.mpf(4)
    n_fub = 32
    st_fub = (b_p1_end - a_p0_end) / iv.mpf(n_fub)
    def _F2_fub(y_pt):
        ym = y_pt - a_p0_end
        ym32 = iv.mpf(0) if lo(ym) <= 0.0 else (ym ** iv.mpf("1.5"))
        return (iv.mpf(2) / iv.mpf(3)) * (iv.mpf(2) * (y_pt ** iv.mpf("1.5")) - ym32 - ((y_pt + a_p0_end) ** iv.mpf("1.5")))
    def _g4_norm_fub(u_pt):
        s1m = iv.sqrt(iv.mpf(1) - u_pt)
        s1p = iv.sqrt(iv.mpf(1) + u_pt)
        onemu = iv.mpf(1) - u_pt
        onepu = iv.mpf(1) + u_pt
        H_val = (
            iv.mpf(32) / iv.mpf(15)
            - s1m * (iv.mpf(2) - iv.mpf(4) / iv.mpf(3) * onemu + iv.mpf(2) / iv.mpf(5) * (onemu ** 2))
            - s1p * (iv.mpf(2) - iv.mpf(4) / iv.mpf(3) * onepu + iv.mpf(2) / iv.mpf(5) * (onepu ** 2))
        )
        return iv.mpf(4) * H_val / (u_pt ** 4)
    I_p1_from_0 = iv.mpf(0)
    I_tail4_p1 = iv.mpf(0)
    for jf in range(n_fub):
        yj = a_p0_end + iv.mpf(jf) * st_fub
        yj1 = b_p1_end if jf + 1 == n_fub else (a_p0_end + iv.mpf(jf + 1) * st_fub)
        w2j = (iv.mpf(1) + yj * yj) ** (-(iv.mpf(1) + p_eff) / iv.mpf(2))
        I_p1_from_0 = I_p1_from_0 + (iv.mpf(4) / (a_p0_end * a_p0_end)) * w2j * (_F2_fub(yj1) - _F2_fub(yj))
        w4j = (iv.mpf(1) + yj * yj) ** (-(iv.mpf(3) + p_eff) / iv.mpf(2))
        g4_j = (iv.mpf(4) * (iv.mpf(32) - iv.mpf(14) * s2) / iv.mpf(15)) if jf == 0 else _g4_norm_fub(a_p0_end / yj)
        I_tail4_p1 = I_tail4_p1 + g4_j * w4j * iv.mpf(2) * (iv.mpf(1) / iv.sqrt(yj) - iv.mpf(1) / iv.sqrt(yj1))
    I_ge025_from_0 = iv.mpf(4) / iv.sqrt(iv.mpf("0.25")) * iv_atan(iv.sqrt(iv.mpf(3))) + iv.mpf(2) / (iv.sqrt(iv.mpf("0.75")) * (iv.mpf(1) + p_eff))
    src2_outer_split = iv.mpf("0.5") * th1_p0_max / V_min_p0_ball * abs(lam0_ball) * C_hp_iv * (
        I_p1_from_0 * d_th2_r["p1"] + I_ge025_from_0 * _iv_ub_max(d_th2_r["p2"], d_th2_r["p3"], d_th2_r["far"])
    )
    src2_outer = _iv_ub_min(
        src2_outer_split,
        iv.mpf("0.5") * th1_p0_max / V_min_p0_ball * abs(lam0_ball) * C_hp_iv * I_tail2_005 * d_th2_ge_005,
    )
    d_fac2 = _delta_div_q(th1_p0_max, d_th1_p0, V_min_p0_ball, dV_tot_p0)
    # On Panel 0, tilde_th2(0+) = 0 removes the x=0 jump; the distributed bridge slope 20*|th2(0)| on [0,0.05]
    # averages through int_0^0.05 K_even <= 4*sqrt(0.05), while interior junction point jumps Delta_m^(2)
    # average through (1/x)*int_0^x K_even(s, a_m) ds <= 2*sqrt(2)/sqrt(a_m) (j_norm_p0[2]).
    R3_tilde_p0 = _assemble_panel0_r3_tilde(R_fin[0]["R3"], C_hp_eff_b, th2_0_abs, v2_0_abs, j_norm_p0[2])
    src2_param = iv.mpf("0.5") * (
        (d_fac2 * abs(lam0_ball) + (th1_p0_max / V_min_p0_ball) * d_lam) * ((rb["v2_over_x_p0"] + R3_tilde_p0 + iv.mpf(20) * v2_0_abs) / abs(tct_b))
        + (th1_p0_max / V_min_p0_ball) * abs(lam0_ball) * C_hp_iv * iv.mpf(2) * iv.sqrt(iv.mpf("0.05")) * th2_0_abs
    )
    c_bridge_slope = (
        iv.mpf(10)
        + rb["th2_p0_max"] / (iv.mpf(2) * rb["f0_p0_min"] * (V_min_p0 ** 2))
        + ((rb["V_p0_max"] + iv.mpf(1)) * rb["th2_p0_max"] * rb["V_p0_max"]) / (iv.mpf(2) * rb["f0_p0_min"] * (V_min_p0 ** 2))
    )
    src2_center_def = (
        iv.mpf("0.5") * th1_p0_max / (V_min_p0_ball * abs(tct_b)) * (R3_tilde_p0 + iv.mpf(20) * v2_0_abs)
        + th2_0_abs * c_bridge_slope
    )
    Delta_2_p0 = iv.mpf(hi((src2_outer + src2_param + src2_center_def) / (iv.mpf(1) - C2_inner)))
    d_th2_p0 = iv.mpf(hi((iv.mpf("1.0025") ** ((iv.mpf(1) + p_eff) / iv.mpf(2))) * (iv.mpf("0.05") * Delta_2_p0 + th2_0_abs)))
    d_th2_b = _iv_ub_max(d_th2_p0, d_th2_ge_005)

    # Region-split W(x) * |delta v''(x)| bounds isolating [0, 0.25] from [0.25, 4] and [4, inf):
    d_th2_01 = _iv_ub_max(d_th2_p0, d_th2_r["p1"])
    d_th2_ge025 = _iv_ub_max(d_th2_r["p2"], d_th2_r["p3"], d_th2_r["far"])
    C_U2_025_to_p1 = iv.sqrt(iv.mpf(17)) / iv.mpf(4) * s2
    C_U2_ge025_to_p1 = iv.sqrt(iv.mpf(17)) / iv.mpf(4) * (
        ((iv.mpf(17) / iv.mpf(16)) ** (-iv.mpf(7) / iv.mpf(8))) * iv.mpf(2) * iv.sqrt(iv.mpf("0.75"))
        + (iv.mpf(2) / iv.sqrt(iv.mpf(3))) * iv.mpf("0.8")
    )
    C_U2_025_to_p2 = s2 * (iv.mpf(2) - s2)
    C_U2_025_to_p3 = s2 / (iv.mpf(4) * iv.sqrt(iv.mpf(3)) * (iv.mpf(2) + iv.sqrt(iv.mpf(3))))
    C_U2_025_to_far = iv.sqrt(iv.mpf(17)) / (iv.mpf(8) * iv.sqrt(iv.mpf(15)) * (iv.mpf(4) + iv.sqrt(iv.mpf(15))))
    I_p2_y_int = iv.mpf(4) * ((iv.mpf(5) ** (iv.mpf(1) / iv.mpf(8))) - ((iv.mpf(17) / iv.mpf(16)) ** (iv.mpf(1) / iv.mpf(8))))
    I_24_y_int = iv.mpf(4) * ((iv.mpf(17) ** (iv.mpf(1) / iv.mpf(8))) - (iv.mpf(5) ** (iv.mpf(1) / iv.mpf(8))))
    C_U2_24_mid = iv.sqrt(iv.mpf(65)) * (iv.mpf(5) ** (-iv.mpf(7) / iv.mpf(8))) * iv.mpf(2) * s2
    C_U2_24_far = iv.sqrt(iv.mpf(65)) / (iv.mpf(4) * s2 * iv.sqrt(iv.mpf(8))) * I_24_y_int
    C_U2_p23_to_far = iv.sqrt(iv.mpf(17)) / (iv.mpf(2) * s2) * I_p2_y_int + _iv_ub_max(C_U2_24_mid, C_U2_24_far)

    d_v2_ball_pref = d_tct_lam * C_hp_iv * C_U2 * sup_th2_p_ub
    d_v2_ball_glob = iv.mpf(hi(d_v2_ball_pref + _iv_abs_ub(C_hp_eff_ball) * C_U2 * d_th2_b))
    d_v2_ball_r = {
        "p1": iv.mpf(hi(d_v2_ball_pref + _iv_abs_ub(C_hp_eff_ball) * (C_U2_025_to_p1 * d_th2_01 + C_U2_ge025_to_p1 * d_th2_ge025))),
        "p2": iv.mpf(hi(d_v2_ball_pref + _iv_abs_ub(C_hp_eff_ball) * (C_U2_025_to_p2 * d_th2_01 + C_U2 * d_th2_ge025))),
        "p3": iv.mpf(hi(d_v2_ball_pref + _iv_abs_ub(C_hp_eff_ball) * (C_U2_025_to_p3 * d_th2_01 + C_U2 * d_th2_ge025))),
        "far": iv.mpf(hi(d_v2_ball_pref + _iv_abs_ub(C_hp_eff_ball) * (
            C_U2 * d_th2_r["far"]
            + C_U2_p23_to_far * _iv_ub_max(d_th2_r["p2"], d_th2_r["p3"])
            + C_U2_025_to_far * d_th2_01
        ))),
    }
    R2_w1_r = {
        "p1": iv.sqrt(iv.mpf(1) + fin_panels[1]["b"] ** 2) * R_fin[1]["R2"],
        "p2": iv.sqrt(iv.mpf(1) + fin_panels[2]["b"] ** 2) * R_fin[2]["R2"],
        "p3": iv.sqrt(iv.mpf(1) + fin_panels[3]["b"] ** 2) * R_fin[3]["R2"],
        "far": R2w1_far,
    }
    d_v2_b = iv.mpf(hi(d_v2_ball_glob + R2_w1_glob))
    d_v2_r = {rk: iv.mpf(hi(_iv_ub_min(d_v2_ball_r[rk], d_v2_ball_glob) + R2_w1_r[rk])) for rk in ("p1", "p2", "p3", "far")}
    d_v2_over_tct = _delta_mul(sup_w1_v2_ub, d_v2_b, inv_tct_lb, d_inv_tct)
    d_v2_over_tct_r = {k: _delta_mul(rb["v2_tct_" + k], d_v2_r[k], inv_tct_lb, d_inv_tct) for k in ("p1", "p2", "p3", "far")}

    # Order 3: keep d_q3_r (x*th3'' weighted by (1+x^2)^{(1+p)/2}, no 1/x blowup) separate from d_th3_r
    d_q3_r = {}
    d_th3_r = {}
    for rk in ("p1", "p2", "p3", "far"):
        d_num3_rk = iv.mpf(hi(
            _delta_mul(rb["A2_" + rk], iv.mpf(2) * d_v1_over_tct_r[rk], rb["th2_" + rk], d_th2_r[rk])
            + _delta_mul(rb["v2_tct_" + rk], d_v2_over_tct_r[rk], rb["th1_" + rk], dth1_map[rk])
        ))
        d_q3_r[rk] = _delta_div_q(
            iv.mpf(hi(rb["A2_" + rk] * rb["th2_" + rk] + rb["v2_tct_" + rk] * rb["th1_" + rk])),
            d_num3_rk, V_min_ge_005, dV_map[rk],
        )
        d_th3_r[rk] = iv.mpf(hi(W_over_x_r[rk] * d_q3_r[rk]))
    d_num3_far_t = iv.mpf(hi(
        _delta_mul(rb["A2_far"], iv.mpf(2) * d_v1_over_tct_r["far"], rb["th2_far_t"], d_th2_far_t)
        + _delta_mul(rb["v2_tct_far"], d_v2_over_tct_r["far"], rb["th1_far_t"], d_th1_far_t)
    ))
    d_q3_far_t = _delta_div_q(
        iv.mpf(hi(rb["A2_far"] * rb["th2_far_t"] + rb["v2_tct_far"] * rb["th1_far_t"])),
        d_num3_far_t, V_min_ge_005, dV_tot_far,
    )
    d_th3_far_t = iv.mpf(hi(W_over_x_r["far"] * d_q3_far_t))
    d_th3_ge_005 = _iv_ub_max(d_th3_r["p1"], d_th3_r["p2"], d_th3_r["p3"], d_th3_r["far"])

    dv2_over_s_p0 = iv.mpf(hi(
        d_tct_lam * C_hp_iv * (iv.mpf(2) * iv.sqrt(iv.mpf("0.05")) * (rb["th2_over_x_p0"] + th2_0_abs) + I_tail2_005 * sup_th2_p_ub)
        + _iv_abs_ub(C_hp_eff_ball) * (iv.mpf(2) * iv.sqrt(iv.mpf("0.05")) * Delta_2_p0 + I_tail2_005 * d_th2_ge_005)
        + R3_tilde_p0 + iv.mpf(20) * v2_0_abs
    ))
    v2_over_s_p0_ball = rb["v2_over_x_p0"] + dv2_over_s_p0
    th2_over_x_p0_ball = rb["th2_over_x_p0"] + Delta_2_p0
    A2_p0_ub = rb["A2_p0"] + iv.mpf(2) * d_v1_over_tct
    dv2_tct_p0 = _delta_mul(rb["v2_over_x_p0"], dv2_over_s_p0, inv_tct_lb, d_inv_tct)
    d_num3_p0 = iv.mpf(hi(_delta_mul(A2_p0_ub, iv.mpf(2) * d_v1_over_tct, rb["th2_over_x_p0"], Delta_2_p0) + _delta_mul(rb["v2_over_x_p0"] * inv_tct_lb, dv2_tct_p0, th1_p0_max, d_th1_p0)))
    d_th3_bridge = (iv.mpf("1.0025") ** (iv.mpf("2.75") / iv.mpf(2))) * th2_0_abs * (
        iv.mpf(2) * rb["v2_p0_max"] / abs(tct_b) + rb["th2_p0_max"] * rb["V_p0_max"] / rb["f0_p0_min"]
    ) / V_min_p0_ball
    d_th3_p0 = iv.mpf(hi(
        (iv.mpf("1.0025") ** ((iv.mpf(2) + p_eff) / iv.mpf(2))) * _delta_div_q(iv.mpf(hi(A2_p0_ub * rb["th2_over_x_p0"] + rb["v2_over_x_p0"] * inv_tct_lb * th1_p0_max)), d_num3_p0, V_min_p0_ball, dV_tot_p0)
        + d_th3_bridge
    ))
    d_th3_b = _iv_ub_max(d_th3_p0, d_th3_ge_005)

    sup_th2_star_ub = sup_th2_p_ub + d_th2_b
    sup_th3_star_ub = sup_th3_p_ub + d_th3_b
    sup_th3_star_01 = _iv_ub_max((iv.mpf("1.0025") ** (iv.mpf("2.75") / iv.mpf(2))) * rb["th3_p0"] + d_th3_p0, rb["th3_p1"] + d_th3_r["p1"])
    sup_th3_star_ge025 = _iv_ub_max(rb["th3_p2"] + d_th3_r["p2"], rb["th3_p3"] + d_th3_r["p3"], rb["th3_far"] + d_th3_r["far"])
    sup_th3_star_ge1 = _iv_ub_max(rb["th3_p3"] + d_th3_r["p3"], rb["th3_far"] + d_th3_r["far"])
    d_th3_01 = _iv_ub_max(d_th3_p0, d_th3_r["p1"])
    d_th3_ge025 = _iv_ub_max(d_th3_r["p2"], d_th3_r["p3"], d_th3_r["far"])

    # Exact w_2(x)*U_3[g] constants from first principles (Theta* in C^3, Theta*''(0+)=0 for x >= 1 IBP):
    # - x in [0, 0.25]: w2<=17/16; on y in [0,0.25]: (1+sqrt(2)), on y in [0.25,inf): 4*sqrt(0.75)*17/16^{-11/8} + (2/sqrt(3)+1)*4/9
    C_U3_01_to_01 = (iv.mpf(17) / iv.mpf(16)) * (iv.mpf(1) + s2)
    C_U3_ge025_to_01 = (iv.mpf(17) / iv.mpf(16)) * (
        iv.mpf(4) * iv.sqrt(iv.mpf("0.75")) * ((iv.mpf(17) / iv.mpf(16)) ** (-iv.mpf(11) / iv.mpf(8)))
        + (iv.mpf(2) / iv.sqrt(iv.mpf(3)) + iv.mpf(1)) * (iv.mpf(4) / iv.mpf(9))
    )
    # - x in [0.25, 1]: w2<=2; on y in [0,0.25]: 2*sqrt(2), on y in [0.25,inf): C_U3_near
    C_U3_01_to_p2 = iv.mpf(2) * s2
    C_U3_ge025_to_p2 = C_U3_near

    sup_w2_v3_star_r = {
        "p1": iv.mpf(hi(_iv_abs_ub(C_hp_eff_ball) * (C_U3_01_to_01 * sup_th3_star_01 + C_U3_ge025_to_01 * sup_th3_star_ge025))),
        "p2": iv.mpf(hi(_iv_abs_ub(C_hp_eff_ball) * (C_U3_01_to_p2 * sup_th3_star_01 + C_U3_ge025_to_p2 * sup_th3_star_ge025))),
        "p3": iv.mpf(hi(_iv_abs_ub(C_hp_eff_ball) * (C_U3_M2_far * sup_th2_star_ub + C_U3_M3_far * sup_th3_star_ub))),
        "far": iv.mpf(hi(_iv_abs_ub(C_hp_eff_ball) * (C_U3_M2_far * sup_th2_star_ub + C_U3_M3_far * sup_th3_star_ge1))),
    }
    sup_w2_v3_star_ub = _iv_ub_max(sup_w2_v3_star_r["p1"], sup_w2_v3_star_r["p2"], sup_w2_v3_star_r["p3"], sup_w2_v3_star_r["far"])
    # On Panel 0 [0, 0.05] <= [0, 1], U_1[|(1+y^2)^{-(2+p_eff)/2}|] <= C_U3_near directly without IBP
    d_v3_p0_ub = iv.mpf(hi(d_tct_lam * C_hp_iv * C_U3_near * sup_th3_p_ub + _iv_abs_ub(C_hp_eff_ball) * C_U3_near * d_th3_b))

    # Order 4 on [0.05, inf) + exact Integrating-Factor contraction on Panel 0 [0, 0.05]
    inv_tct_lb_ub = iv.mpf(hi(iv.mpf(1) / iv.mpf(lo(abs(tct_ball)))))
    th4_star_r = {}
    for rk in ("p1", "p2", "p3", "far"):
        v3_tct_star_rk = sup_w2_v3_star_r[rk] * inv_tct_lb_ub
        th4_star_r[rk] = iv.mpf(hi(W_over_x_r[rk] * (
            (rb["A3_" + rk] + iv.mpf(3) * d_v1_over_tct_r[rk]) * (rb["th3_" + rk] + d_th3_r[rk])
            + iv.mpf(3) * (rb["v2_tct_" + rk] + d_v2_over_tct_r[rk]) * (rb["th2_" + rk] + d_th2_r[rk])
            + v3_tct_star_rk * (rb["th1_" + rk] + dth1_map[rk])
        ) / V_min_ge_005))
    th4_star_ge_005_ub = _iv_ub_max(th4_star_r["p1"], th4_star_r["p2"], th4_star_r["p3"], th4_star_r["far"])

    f_p0_min_ball = rb["f0_p0_min"] - df_fin_raw
    f_p0_max_ball = rb["f0_p0_max"] + df_fin_raw
    ratio_fV = (f_p0_max_ball / f_p0_min_ball) * ((V_max_p0_ball ** 3) / (V_min_p0_ball ** 4))
    ratio_fV_v4 = f_p0_max_ball * (V_max_p0_ball ** 2) / (V_min_p0_ball ** 4)
    C4_inner = iv.mpf(hi(iv.mpf("0.25") * ratio_fV_v4 * abs(lam0_ball) * C_hp_iv * iv.mpf(2) * iv.sqrt(iv.mpf("0.05"))))
    assert hi(C4_inner) < 0.35, f"Panel 0 Order-4 contraction failed: {C4_inner}"
    I_tail4_ge025 = iv.mpf(4) / iv.sqrt(iv.mpf("0.25")) * iv_atan(iv.sqrt(iv.mpf(3))) + iv.mpf(2) / (iv.sqrt(iv.mpf("0.75")) * (iv.mpf(3) + p_eff))
    th4_star_ge025_ub = _iv_ub_max(th4_star_r["p2"], th4_star_r["p3"], th4_star_r["far"])
    th3_p0_star_ub = rb["th3_p0"] + d_th3_p0
    v3_p0_star_ub = _iv_ub_min(sup_w2_v3_star_r["p1"], rb["v3_p0"] + d_v3_p0_ub + R_fin[0]["R3"])
    rhs4_bulk = iv.mpf(6) * v2_over_s_p0_ball * th3_p0_star_ub + iv.mpf(4) * v3_p0_star_ub * th2_over_x_p0_ball
    src4_ub = iv.mpf("0.25") * (
        ratio_fV * rhs4_bulk / iv.mpf(lo(abs(tct_ball)))
        + ratio_fV_v4 * abs(lam0_ball) * C_hp_iv * (I_tail4_p1 * th4_star_r["p1"] + I_tail4_ge025 * th4_star_ge025_ub)
    )
    B4_p0_ub = iv.mpf(hi(src4_ub / (iv.mpf(1) - C4_inner)))
    th4_p0_star_ub = iv.mpf(hi((iv.mpf("1.0025") ** ((iv.mpf(3) + p_eff) / iv.mpf(2))) * iv.mpf("0.05") * B4_p0_ub))
    sup_th4_star_ub = _iv_ub_max(th4_p0_star_ub, th4_star_ge_005_ub)

    # 6. Level-3 & Level-2 dissipativity
    d_v_over_x = iv.mpf(hi(d_tct * (sup_V_bar + _iv_ub_max(dV_tot_ge_005, dV_tot_p0)) + _iv_abs_ub(tct_ball) * _iv_ub_max(dV_tot_ge_005, dV_tot_p0)))
    d_D2w_ub = iv.mpf(hi(d_tct + iv.mpf("1.5") * d_v1_b + beta_w_iv * d_v_over_x))
    d_D3w_ub = iv.mpf(hi(d_tct + iv.mpf("2.5") * d_v1_b + (beta_w_iv + iv.mpf(1)) * d_v_over_x))
    D2_ball_ub = D2_center_max + d_D2w_ub
    assert hi(D2_ball_ub) < -0.15, f"D2_ball_ub >= -0.15: {D2_ball_ub} (D2_center={D2_center_max}, d_D2w={d_D2w_ub})"
    D3_ball_ub = D3_center_max + d_D3w_ub
    gamma_3_lb = -D3_ball_ub
    assert lo(gamma_3_lb) > 0.34, f"gamma_3_lb <= 0.34: {gamma_3_lb} (D3_center={D3_center_max}, d_D3w={d_D3w_ub})"

    # 7. Exact Weighted L^2(w_k dx) Symmetry-Mode & H^4 Profile Norms!
    n_eta1_sq = iv.mpf(0)
    n_eta0_sq = iv.mpf(0)
    n_th2_w2_sq = iv.mpf(0)
    n_xth1_pp_w2_sq = iv.mpf(0)
    n_th3_w3_sq = iv.mpf(0)
    n_xth1_ppp_w3_sq = iv.mpf(0)
    n_th4_w4_sq = iv.mpf(0)

    for pm in range(4):
        pan = fin_panels[pm]
        n_qs = 64 if pm == 0 else 48
        qstep = (pan["b"] - pan["a"]) / iv.mpf(n_qs)
        for j in range(n_qs):
            xa_q = pan["a"] if j == 0 else (pan["a"] + iv.mpf(j) * qstep)
            xb_q = pan["b"] if j + 1 == n_qs else (pan["a"] + iv.mpf(j + 1) * qstep)
            xb = iv.mpf([lower(xa_q), upper(xb_q)])
            _, _, _, th2, th3, th4 = eval_center_fin_box(pan, xb)
            r2 = iv.mpf(1) + xb * xb
            w2 = r2 ** beta_w_iv
            w3 = r2 ** (beta_w_iv + iv.mpf(1))
            w4 = r2 ** (beta_w_iv + iv.mpf(2))
            xth1_pp = xb * th3 + iv.mpf(2) * th2
            eta1_pp = tct_ball * th2 - tcl_ball * xth1_pp
            eta0_pp = -iv.mpf("0.5") * th2 + xth1_pp
            n_eta1_sq = n_eta1_sq + qstep * w2 * (eta1_pp ** 2)
            n_eta0_sq = n_eta0_sq + qstep * w2 * (eta0_pp ** 2)
            n_th2_w2_sq = n_th2_w2_sq + qstep * w2 * (th2 ** 2)
            n_xth1_pp_w2_sq = n_xth1_pp_w2_sq + qstep * w2 * (xth1_pp ** 2)
            n_th3_w3_sq = n_th3_w3_sq + qstep * w3 * (th3 ** 2)
            if pm == 0:
                n_xth1_ppp_w3_sq = n_xth1_ppp_w3_sq + qstep * w3 * ((iv.mpf(3) * th3) ** 2)
            else:
                xth1_ppp = xb * th4 + iv.mpf(3) * th3
                n_xth1_ppp_w3_sq = n_xth1_ppp_w3_sq + qstep * w3 * (xth1_ppp ** 2)
                n_th4_w4_sq = n_th4_w4_sq + qstep * w4 * (th4 ** 2)

    alpha_far = (iv.mpf(2) * p_bar + iv.mpf(1) - iv.mpf(2) * beta_w_iv) / (iv.mpf(2) * bi_bar)
    assert lo(alpha_far) > 0.5, f"Center Panel 4 tail diverges! alpha_far={alpha_far}"
    pref_far_L2 = (iv.mpf(17) ** (beta_w_iv - p_bar - iv.mpf("0.5"))) / (iv.mpf(2) * bi_bar)
    for (y_a_b, y_b_b), ef in zip(y_edges_far, ef_yboxes):
        y_int = ((y_b_b ** alpha_far) - (iv.mpf(0) if lo(y_a_b) <= 0.0 else (y_a_b ** alpha_far))) / alpha_far
        wt_y = pref_far_L2 * y_int
        sx = ef["sx"]
        inv_sx = iv.mpf(1) / sx
        B2, B3, B4 = ef["B2"], ef["B3"], ef["B4"]
        one_m_t = ef["one_m_tau"]
        B_xth1_pp = B3 + iv.mpf(2) * B2
        B_xth1_ppp = one_m_t * B4 + iv.mpf(3) * B3
        B_eta1_pp = tct_ball * B2 - tcl_ball * B_xth1_pp
        B_eta0_pp = iv.mpf("1.5") * B2 + B3
        n_eta1_sq = n_eta1_sq + wt_y * sx * (B_eta1_pp ** 2)
        n_eta0_sq = n_eta0_sq + wt_y * sx * (B_eta0_pp ** 2)
        n_th2_w2_sq = n_th2_w2_sq + wt_y * sx * (B2 ** 2)
        n_xth1_pp_w2_sq = n_xth1_pp_w2_sq + wt_y * sx * (B_xth1_pp ** 2)
        n_th3_w3_sq = n_th3_w3_sq + wt_y * inv_sx * (B3 ** 2)
        n_xth1_ppp_w3_sq = n_xth1_ppp_w3_sq + wt_y * inv_sx * (B_xth1_ppp ** 2)
        n_th4_w4_sq = n_th4_w4_sq + wt_y * sx * (B4 ** 2)

    a_l2_conv = iv.mpf(1) + p_eff - beta_w_iv
    C_Linf_to_L2_sq = iv.sqrt(iv.pi) * _gamma_iv_exact(a_l2_conv - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(a_l2_conv))
    C_Linf_to_L2 = iv.sqrt(C_Linf_to_L2_sq)
    # Tight tail conversion on [4, inf) using p_tail = 0.87 < lo(p_ball): int_4^inf (1+x^2)^{beta_w-1-p_tail} dx <= 4^{1-2*0.63}/0.26 = 2.682
    dec_exp_tail = iv.mpf(2) * (iv.mpf(1) + p_tail - beta_w_iv) - iv.mpf(1)
    assert lo(dec_exp_tail) > 0.2
    C_L2_far_tail_sq = (iv.mpf(4) ** (-dec_exp_tail)) / dec_exp_tail
    neg_exp_L2 = beta_w_iv - iv.mpf(1) - p_eff
    l2_w_fin = {
        "p0": iv.mpf("0.05"),
        "p1": iv.mpf("0.20") * (iv.mpf("1.0025") ** neg_exp_L2),
        "p2": iv.mpf("0.75") * (iv.mpf("1.0625") ** neg_exp_L2),
        "p3": iv.mpf(3) * (iv.mpf(2) ** neg_exp_L2),
    }

    def _l2_piecewise_ub(d_p0, d_r, far_t_val=None):
        far_sq = C_L2_far_tail_sq * (far_t_val ** 2) if far_t_val is not None else C_Linf_to_L2_sq * (d_r["far"] ** 2)
        if far_t_val is not None and hi(C_Linf_to_L2_sq * (d_r["far"] ** 2)) < hi(far_sq):
            far_sq = C_Linf_to_L2_sq * (d_r["far"] ** 2)
        sq_tot = (
            l2_w_fin["p0"] * (d_p0 ** 2)
            + l2_w_fin["p1"] * (d_r["p1"] ** 2)
            + l2_w_fin["p2"] * (d_r["p2"] ** 2)
            + l2_w_fin["p3"] * (d_r["p3"] ** 2)
            + far_sq
        )
        return iv.mpf(hi(iv.sqrt(sq_tot)))

    # On [0, 0.05], (1+x^2)^{(1+p)/2} * |x * delta_th3| <= 0.05 * d_th3_p0; on [0.05, inf) <= d_q3_r[rk] (exact cancellation!)
    d_xth3_p0 = iv.mpf("0.05") * d_th3_p0
    d_xth1_pp_p0 = d_xth3_p0 + iv.mpf(2) * d_th2_p0
    d_xth1_pp_r = {rk: d_q3_r[rk] + iv.mpf(2) * d_th2_r[rk] for rk in ("p1", "p2", "p3", "far")}
    d_xth1_pp_far_t = d_q3_far_t + iv.mpf(2) * d_th2_far_t
    d_eta1_pp_p0 = abs(tct_ball) * d_th2_p0 + abs(tcl_ball) * d_xth1_pp_p0
    d_eta1_pp_r = {rk: abs(tct_ball) * d_th2_r[rk] + abs(tcl_ball) * d_xth1_pp_r[rk] for rk in ("p1", "p2", "p3", "far")}
    d_eta1_pp_far_t = abs(tct_ball) * d_th2_far_t + abs(tcl_ball) * d_xth1_pp_far_t
    d_eta0_pp_p0 = iv.mpf("0.5") * d_th2_p0 + d_xth1_pp_p0
    d_eta0_pp_r = {rk: iv.mpf("0.5") * d_th2_r[rk] + d_xth1_pp_r[rk] for rk in ("p1", "p2", "p3", "far")}
    d_eta0_pp_far_t = iv.mpf("0.5") * d_th2_far_t + d_xth1_pp_far_t

    err_eta1_L2 = _l2_piecewise_ub(d_eta1_pp_p0, d_eta1_pp_r, d_eta1_pp_far_t)
    err_eta0_L2 = _l2_piecewise_ub(d_eta0_pp_p0, d_eta0_pp_r, d_eta0_pp_far_t)

    n_eta1_raw = iv.sqrt(n_eta1_sq)
    n_eta0_raw = iv.sqrt(n_eta0_sq)
    n_eta1_lo = iv.mpf(lo(n_eta1_raw)) - err_eta1_L2
    n_eta1_hi = iv.mpf(hi(n_eta1_raw)) + err_eta1_L2
    n_eta0_lo = iv.mpf(lo(n_eta0_raw)) - err_eta0_L2
    n_eta0_hi = iv.mpf(hi(n_eta0_raw)) + err_eta0_L2
    assert lo(n_eta1_lo) > 0 and lo(n_eta0_lo) > 0, f"n_eta_lo<=0: n1={n_eta1_lo}, n0={n_eta0_lo}"
    n_eta1_pp = iv.mpf([lower(n_eta1_lo), upper(n_eta1_hi)])
    n_eta0_pp = iv.mpf([lower(n_eta0_lo), upper(n_eta0_hi)])

    n_th2_w2_ub = iv.sqrt(iv.mpf(hi(n_th2_w2_sq))) + _l2_piecewise_ub(d_th2_p0, d_th2_r, d_th2_far_t)
    n_xth1_pp_w2_ub = iv.sqrt(iv.mpf(hi(n_xth1_pp_w2_sq))) + _l2_piecewise_ub(d_xth1_pp_p0, d_xth1_pp_r, d_xth1_pp_far_t)
    n_th3_w3_ub = iv.sqrt(iv.mpf(hi(n_th3_w3_sq))) + _l2_piecewise_ub(d_th3_p0, d_th3_r, d_th3_far_t)

    p0_th4_w4_ub = iv.sqrt((iv.mpf("1.0025") ** (beta_w_iv + iv.mpf(2))) * (B4_p0_ub ** 2) * (iv.mpf("0.05") ** 3) / iv.mpf(3))
    d_q4_r = {}
    d_th4_r = {}
    for rk in ("p1", "p2", "p3", "far"):
        d_v3_star_rk = sup_w2_v3_star_r[rk] + sup_w2_v3_ub
        d_q4_r[rk] = _delta_div_q(
            iv.mpf(hi(rb["A3_" + rk] * rb["th3_" + rk] + iv.mpf(3) * rb["v2_tct_" + rk] * rb["th2_" + rk] + rb["v3_tct_" + rk] * rb["th1_" + rk])),
            iv.mpf(hi(_delta_mul(rb["A3_" + rk], iv.mpf(3) * d_v1_over_tct_r[rk], rb["th3_" + rk], d_th3_r[rk])
                      + iv.mpf(3) * _delta_mul(rb["v2_tct_" + rk], d_v2_over_tct_r[rk], rb["th2_" + rk], d_th2_r[rk])
                      + _delta_mul(rb["v3_tct_" + rk], d_v3_star_rk * inv_tct_lb + sup_w2_v3_ub * d_inv_tct, rb["th1_" + rk], dth1_map[rk]))),
            V_min_ge_005, dV_map[rk],
        )
        d_th4_r[rk] = iv.mpf(hi(W_over_x_r[rk] * d_q4_r[rk]))
    d_q4_far_t = _delta_div_q(
        iv.mpf(hi(rb["A3_far"] * rb["th3_far_t"] + iv.mpf(3) * rb["v2_tct_far"] * rb["th2_far_t"] + rb["v3_tct_far"] * rb["th1_far_t"])),
        iv.mpf(hi(_delta_mul(rb["A3_far"], iv.mpf(3) * d_v1_over_tct_r["far"], rb["th3_far_t"], d_th3_far_t)
                  + iv.mpf(3) * _delta_mul(rb["v2_tct_far"], d_v2_over_tct_r["far"], rb["th2_far_t"], d_th2_far_t)
                  + _delta_mul(rb["v3_tct_far"], (sup_w2_v3_star_r["far"] + sup_w2_v3_ub) * inv_tct_lb + sup_w2_v3_ub * d_inv_tct, rb["th1_far_t"], d_th1_far_t))),
        V_min_ge_005, dV_tot_far,
    )
    d_th4_far_t = iv.mpf(hi(W_over_x_r["far"] * d_q4_far_t))
    d_th4_L2_ge005 = _l2_piecewise_ub(iv.mpf(0), d_th4_r, d_th4_far_t)
    d_xth4_L2_ge005 = _l2_piecewise_ub(iv.mpf(0), d_q4_r, d_q4_far_t)
    n_th4_w4_ub = p0_th4_w4_ub + iv.sqrt(iv.mpf(hi(n_th4_w4_sq))) + d_th4_L2_ge005
    n_xth1_ppp_w3_ub = iv.mpf("0.05") * p0_th4_w4_ub + iv.sqrt(iv.mpf(hi(n_xth1_ppp_w3_sq))) + d_xth4_L2_ge005 + iv.mpf(3) * _l2_piecewise_ub(d_th3_p0, d_th3_r, d_th3_far_t)

    return {
        "p_ball": p_ball,
        "beta_inf_ball": beta_inf_ball,
        "tct_ball": tct_ball,
        "tcl_ball": tcl_ball,
        "lam0_ball": lam0_ball,
        "p_eff": p_eff,
        "C_hp_iv": C_hp_iv,
        "C_hp_eff_ball": C_hp_eff_ball,
        "C_U1": C_U1,
        "C_U2": C_U2,
        "C_U3": C_U3,
        "V_min_ball_lb": q_min_ball,
        "D3_center_max_ub": D3_center_max,
        "D2_ball_ub": D2_ball_ub,
        "D3_ball_ub": D3_ball_ub,
        "gamma_3_lb": gamma_3_lb,
        "d_D2w_ub": d_D2w_ub,
        "d_D3w_ub": d_D3w_ub,
        "neg_D2_max_ub": neg_D2_center_max + d_D2w_ub,
        "sup_f_ub": sup_f_ub + df_w_glob_ub,
        "sup_v1_ub": sup_v1_ub + d_v1_b,
        "sup_w1_v2_ub": sup_w1_v2_ub + d_v2_b,
        "sup_w2_v3_ub": sup_w2_v3_star_ub,
        "sup_th1_p_ub": sup_th1_p_ub + d_th1_b,
        "sup_th2_p_ub": sup_th2_p_ub + d_th2_b,
        "sup_th3_p_ub": sup_th3_star_ub,
        "sup_th4_p_ub": sup_th4_star_ub,
        "n_eta1_pp": n_eta1_pp,
        "n_eta0_pp": n_eta0_pp,
        "n_th2_w2_ub": n_th2_w2_ub,
        "n_xth1_pp_w2_ub": n_xth1_pp_w2_ub,
        "n_th3_w3_ub": n_th3_w3_ub,
        "n_xth1_ppp_w3_ub": n_xth1_ppp_w3_ub,
        "n_th4_w4_ub": n_th4_w4_ub,
        "center_defects": {
            "R0_V_glob": R0_V_glob,
            "R1_glob": R1_glob,
            "R2_w1_glob": R2_w1_glob,
            "R3_p0": R_fin[0]["R3"],
        },
        "ball_errors": {
            "r_lo": r_lo_iv,
            "df_w_fin_ub": df_w_fin_ub,
            "df_w_far_ub": df_w_far_ub,
            "d_th1_b": d_th1_b,
            "d_v1_b": d_v1_b,
            "d_th2_b": d_th2_b,
            "d_v2_b": d_v2_b,
            "d_th3_b": d_th3_b,
            "d_v3_p0_ub": d_v3_p0_ub,
            "C2_p0": C2_inner,
            "C4_p0": C4_inner,
            "B4_p0_ub": B4_p0_ub,
        },
    }


def main():
    mp.dps = 55
    iv.dps = 50
    t0 = time.time()
    p1, s1, _hashes = p1b_inputs.read_pair()
    bw = iv.mpf(124) / iv.mpf(100)
    res = certify_profile_c4_and_d3_5panel_iv(p1, s1, bw)
    elapsed = time.time() - t0
    fmt = _fmt_dec_directed
    print(f"[5-Panel C^4 Ball IV] PASS in {elapsed:.2f}s (directed decimal display)")
    print(f"  V_min_ball_lb >= {fmt(Fraction(lo(res['V_min_ball_lb'])), 6, upward=False)}")
    print(
        f"  gamma_3_lb    >= {fmt(Fraction(lo(res['gamma_3_lb'])), 6, upward=False)} "
        f"(d_D3w_ub <= {fmt(Fraction(hi(res['d_D3w_ub'])), 3, upward=True, sci=True)})"
    )
    print(
        f"  ||eta1''||_w2 in [{fmt(Fraction(lo(res['n_eta1_pp'])), 6, upward=False)}, "
        f"{fmt(Fraction(hi(res['n_eta1_pp'])), 6, upward=True)}]"
    )
    print(
        f"  ||eta0''||_w2 in [{fmt(Fraction(lo(res['n_eta0_pp'])), 6, upward=False)}, "
        f"{fmt(Fraction(hi(res['n_eta0_pp'])), 6, upward=True)}]"
    )
    print(
        f"  center defects: R0<={fmt(Fraction(hi(res['center_defects']['R0_V_glob'])), 3, upward=True, sci=True)}, "
        f"R1<={fmt(Fraction(hi(res['center_defects']['R1_glob'])), 3, upward=True, sci=True)}, "
        f"R2w1<={fmt(Fraction(hi(res['center_defects']['R2_w1_glob'])), 3, upward=True, sci=True)}, "
        f"R3_p0<={fmt(Fraction(hi(res['center_defects']['R3_p0'])), 3, upward=True, sci=True)}"
    )
    print(
        f"  contractions  : C2_p0<={fmt(Fraction(hi(res['ball_errors']['C2_p0'])), 4, upward=True)} < 1, "
        f"C4_p0<={fmt(Fraction(hi(res['ball_errors']['C4_p0'])), 4, upward=True)} < 1"
    )


if __name__ == "__main__":
    main()
