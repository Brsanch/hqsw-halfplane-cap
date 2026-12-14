"""Explicit low-side inflow into the finite compression in the reference x space."""

from mpmath import iv

import analytic_iv_bounds as aib


def left_cut(ivp, tau):
    """Bracket the exact left endpoint by monotonicity on the first panel."""
    target = iv.exp(ivp["tct_bar_iv"] * iv.mpf(float(tau)))
    upper = 2 * target
    if not 0 < upper.b < ivp["edges_iv"][1].a:
        raise ValueError("left cut outside first panel")
    # Theta = x f.  The lower enclosure of f over this bracket certifies
    # that the right end is beyond the target, even near x = 0.
    dc = ivp["d_panels_iv"][0]
    h = ivp["edges_iv"][1]
    f = aib.eval_cheb_01_box_iv(dc[0], dc[1], dc[2], iv.mpf(0), (upper / h).b)
    if not f.a > iv.mpf("0.5"):
        raise ValueError("left bracket does not cover target")
    return target / f


def _gaussian_tail(centers, sig, cu, cv, shift, tau):
    """Triangle bound on the L2 Gaussian dictionary beyond the left cut.

    For a = (center - tau)/sig > 0, int_a^inf exp(-s²) ds
    <= int_a^inf (s/a) exp(-s²) ds = exp(-a²)/(2a).
    """
    if not sig > 0 or cu.shape != cv.shape or cu.shape != (len(centers), 2):
        raise ValueError("expected two Gaussian coefficient columns")
    whole = iv.sqrt(sig * iv.sqrt(iv.pi))
    tails = []
    for c in centers:
        a = (iv.mpf(float(c)) - tau) / sig
        if not a.a > 0:
            raise ValueError("Gaussian center left of cut")
        tails.append(iv.sqrt(sig * iv.exp(-a*a) / (2*a)))
    total = iv.mpf(0)
    for j in range(2):
        u = sum(t * abs(float(x)) for t, x in zip(tails, cu[:, j]))
        for k in range(2):
            v = sum(whole * abs(float(x)) for x in cv[:, k])
            total += abs(float(shift[j, k])) * u * v
    return total


def certify_inflow(ivp, gb, system):
    """Bound ||P R chi_- K_def P|| for Re z >= -7/200 by the rank-one split.

    The kernel coefficients below are in dx, before the two sqrt(v)
    Jacobians. Only the fixed Gaussian dictionary is measured in d tau.
    """
    if not ivp.get("is_c3_zref") or iv.dps < 30:
        raise ValueError("inflow needs the localized reference and at least 30 digits")
    t = iv.mpf(float(system["tau_breaks"][0]))
    cut = left_cut(ivp, float(t))
    x = iv.mpf([0, cut.b])
    ref = dict(ivp, tct_iv=ivp["tct_bar_iv"])
    _, th1, th2, th3, _, _, v2 = aib.eval_panel_finite_iv(ref, 0, x)
    if not th1.a > 0:
        raise ValueError("first panel is not increasing")
    bw = iv.mpf(31) / 25
    w = (1 + x*x) ** (bw/2)
    pref = abs(ivp["pref_bar_iv"])
    a = iv.mpf(cut.b)
    # Integral of (1+x²)^(-bw), bounded separately on [0,1] and [1,inf).
    i1 = 1 + 1/(2*bw-1)
    parts = {
        "K1": abs(w*v2) * iv.sqrt(a*i1),
        "K2": pref * abs(w*th1) * iv.sqrt(8*iv.sqrt(2)*a),
        "K3": 2*pref * abs(w*th2) * iv.sqrt(a*(16*a**2/3 + 32/(2*bw-2))),
        "K4": pref * abs(w*th3) * iv.sqrt(64*(a**5/15 + a**3/(3*(2*bw-2)))),
        "F2": _gaussian_tail(system["centers"], iv.mpf(float(system["sig_g"])),
                             system["C_u"], system["C_v"], system["D_shift"], t),
    }
    bounds = {name: aib.fl_up(x) for name, x in parts.items()}
    total = aib.fl_up(sum(iv.mpf(v) for v in bounds.values()))
    gap = iv.mpf(float(gb["gap0_lb"]))
    if not gap.a > 0:
        raise ValueError("nonpositive dissipation gap")
    return {"x_min_iv": [aib.fl_dn(cut), aib.fl_up(cut)], "parts_ub": bounds,
            "source_ub": total, "gap_lb": float(gap),
            "iota_ub": aib.fl_up(iv.mpf(total)/(2*gap))}
