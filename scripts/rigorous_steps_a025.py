#!/usr/bin/env python3
"""
Quadrature rules and rigorous remainder bounds for the ODE steps of the alpha = 1/4
collocation map (python-flint / Arb).

The collocation map integrates, on each Lobatto step [t_i, t_{i+1}] of a panel, an integrand
built from the degree-N interpolants p_u, p_V of u and V.  The map is defined with the exact
step integrals.  The certifier evaluates them with a Gauss-Legendre rule (`step_rule`) and adds
the remainder bound computed here:

  Trefethen, Approximation Theory and Approximation Practice, Thm 19.3: if phi is analytic in
  the open Bernstein ellipse E_rho of [alpha, beta] and |phi| <= M there, the n-point
  Gauss-Legendre error is at most (64/15) M rho^(-2n) / (rho^2 - 1) * (beta - alpha)/2.

M is bounded by evaluating phi in Arb on complex balls that cover the boundary of E_rho
(maximum modulus principle).  Analyticity inside E_rho is checked by evaluating every
denominator on balls that cover the filled ellipse and requiring that none contains 0, and
by requiring Re y > 0 for the far-panel power y^(1/beta).  Removable singularities (1/x at
x = 0 on panel 0, 1/y at y = 0 on the far panel) are written as difference quotients that
are polynomials, so they are analytic by construction.

Far-panel step 0 contains y = 0, where y^(1/beta) is not analytic.  Its rule is graded
toward y = 0 (pieces y1 [2^-(j+1), 2^-j], j < J, and an innermost piece [0, y1 2^-J]).  On
the innermost piece the integrand is B(y) / (1 - y^g/R) = B + B eps, eps = y^g / (R - y^g):
B is analytic (ellipse bound) and |int B eps - GL(B eps)| <= 2 len sup|B| eps(len).
"""
from __future__ import annotations

from flint import acb, arb, ctx

from rigorous_kernels_a025 import gl_nodes

N_GL = 24
GRADE_J = 30
RHO_TRY = (12, 8, 5, 3.5, 2.5, 1.8, 1.4)


# ------------------------------------------------------------------ conversion
def _tup2arb(t):
    s, m, e, bc = t
    if m == 0 and (e != 0 or bc != 0):
        raise ValueError("infinite or nan interval endpoint")
    v = arb(m) * arb(2) ** e if m else arb(0)
    return -v if s else v


def iv2arb(x):
    """mpmath iv.mpf -> arb ball containing it."""
    lo, hi = x._mpi_
    L, H = _tup2arb(lo), _tup2arb(hi)
    mid = (L + H) / 2
    rad = (H - L) / 2 + mid.rad()
    return arb(mid.mid(), rad.upper())


def clenshaw(c, z):
    """sum_k c_k T_k(z), Clenshaw (arb coefficients, acb or arb argument)."""
    b1 = z * 0
    b2 = z * 0
    for ck in reversed(c[1:]):
        b1, b2 = 2 * z * b1 - b2 + ck, b1
    return z * b1 - b2 + c[0]


def cheb_T_list(c, K):
    T = [c * 0 + 1, c]
    for _ in range(2, K + 1):
        T.append(2 * c * T[-1] - T[-2])
    return T[: K + 1]


def _ellipse_R(w):
    """R >= 1 with w (a ball) inside the closed Chebyshev ellipse E_R = {|w-1|+|w+1| <= R+1/R}."""
    a = (abs(w - 1).upper() + abs(w + 1).upper()) / 2
    if not (a > 1):
        a = arb(1)
    return (a + (a * a - 1).sqrt()).upper()


def poly_enclose(c, w):
    """Enclosure of p(w) = sum_k c_k T_k(w) over the ball w, without Clenshaw wrapping:
    p(w) in p(w0) + |w - w0| * sup|p'| on the ball, and for w' in E_R (convex, contains the
    ball and the segment to w0), |T_k'(w')| = k |U_{k-1}(w')| <= k^2 R^(k-1)."""
    w0 = w.mid()
    r = abs(w - w0).upper()
    R = _ellipse_R(w)
    D = arb(0)
    Rk = arb(1)
    for k in range(1, len(c)):
        D += abs(c[k]).upper() * k * k * Rk
        Rk = Rk * R
    e = (r * D).upper()
    return clenshaw(c, w0) + acb(arb(0, e), arb(0, e))


def T_bounds(w, K, removable=False):
    """Upper bounds on |T_k(w)| (k = 0..K) over the ball w: |T_k| <= R^k on E_R.  With
    removable=True: bounds on |(T_k(w) - T_k(-1)) / (w + 1)| <= k^2 R^(k-1) (mean value along
    the segment from -1 to w, which lies in the convex set E_R)."""
    R = _ellipse_R(w)
    out = []
    Rk = arb(1)
    for k in range(K + 1):
        if removable:
            out.append(arb(0) if k == 0 else (k * k * Rk / R).upper())
        else:
            out.append(Rk)
        Rk = (Rk * R).upper()
    return out


# ------------------------------------------------------------------ geometry
def ellipse_boundary_boxes(alpha, beta, rho, nb=48):
    """acb balls covering the boundary of the Bernstein ellipse E_rho of [alpha, beta]."""
    mid = (alpha + beta) / 2
    hl = (beta - alpha) / 2
    rho = arb(rho)
    A = (rho + 1 / rho) / 2 * hl
    B = (rho - 1 / rho) / 2 * hl
    out = []
    pi = arb.pi()
    for j in range(nb):
        th = arb(2 * j + 1) * pi / nb               # centre angle of the arc
        dth = pi / nb                                # half-width of the arc
        thb = arb(th.mid(), dth.upper())             # ball containing the arc's angles
        z = acb(mid + A * thb.cos(), B * thb.sin())
        out.append(z)
    return out


def ellipse_filled_boxes(alpha, beta, rho, g=8):
    """acb balls covering the filled ellipse E_rho (grid boxes that meet the ellipse)."""
    mid = (alpha + beta) / 2
    hl = (beta - alpha) / 2
    rho = arb(rho)
    A = (rho + 1 / rho) / 2 * hl
    B = (rho - 1 / rho) / 2 * hl
    out = []
    for i in range(g):
        for j in range(g):
            # box [x0, x1] x [y0, y1] in units of (A, B)
            x0, x1 = -1 + 2 * arb(i) / g, -1 + 2 * arb(i + 1) / g
            y0, y1 = -1 + 2 * arb(j) / g, -1 + 2 * arb(j + 1) / g
            nx = arb(0) if (x0 < 0 and x1 > 0) else min(abs(x0), abs(x1), key=lambda v: float(v.mid()))
            ny = arb(0) if (y0 < 0 and y1 > 0) else min(abs(y0), abs(y1), key=lambda v: float(v.mid()))
            if float((nx * nx + ny * ny).mid()) > 1.0 + 1e-12:
                continue
            cx = mid + A * (x0 + x1) / 2
            cy = B * (y0 + y1) / 2
            rx = (A * (x1 - x0) / 2).upper()
            ry = (B * (y1 - y0) / 2).upper()
            out.append(acb(arb(cx.mid(), rx + cx.rad()), arb(cy.mid(), ry + cy.rad())))
    return out


def gl_bound_factor(rho, n, alpha, beta):
    rho = arb(rho)
    return arb(64) / 15 * rho ** (-2 * n) / (rho * rho - 1) * (beta - alpha) / 2


# ------------------------------------------------------------------ rules
class StepRules:
    """Quadrature pieces for every step: list of (alpha, beta, n) in the step variable."""

    def __init__(self, N_list, P_fin, n=N_GL, grade_J=GRADE_J):
        self.N_list = N_list
        self.P_fin = P_fin
        self.n = n
        self.grade_J = grade_J
        self.gx, self.gw = gl_nodes(n)

    @staticmethod
    def lob(N, i):
        if i == 0:
            return arb(0)
        if i == N:
            return arb(1)
        return (1 - (arb.pi() * i / N).cos()) / 2

    def pieces(self, panel, i):
        N = self.N_list[panel]
        a, b = self.lob(N, i), self.lob(N, i + 1)
        if panel < self.P_fin:
            return [(a, b, True)]
        if i == 0:
            out = []
            hi = b
            for _ in range(self.grade_J):
                lo = hi / 2
                out.append((lo, hi, True))
                hi = lo
            out.append((arb(0), hi, False))        # innermost piece, contains y = 0
            return list(reversed(out))
        out = []
        lo = a
        while float((b / lo).mid()) > 2.0 + 1e-12:   # split to ratio <= 2
            out.append((lo, 2 * lo, True))
            lo = 2 * lo
        out.append((lo, b, True))
        return out

    def nodes(self, panel, i):
        """[(node, weight)] as arb balls for the composite rule on step i of `panel`."""
        res = []
        for lo, hi, _ in self.pieces(panel, i):
            half = (hi - lo) / 2
            mid = (hi + lo) / 2
            for x, w in zip(self.gx, self.gw):
                res.append((mid + half * x, half * w))
        return res


# ------------------------------------------------------------------ remainders
def _amax(m, v):
    """max of two exact (radius-0) arb upper bounds."""
    v = v.upper()
    return v if v > m else m


def _sup_abs(vals):
    m = arb(0)
    for v in vals:
        a = abs(v)
        if not a.is_finite():
            return None
        m = _amax(m, a)
    return m


def _best_bound(eval_on_boundary, check_filled, alpha, beta, n, n_fam):
    """Try several rho; return (rho, [bound per family]) with the smallest total, or raise."""
    best = None
    for rho in RHO_TRY:
        if not check_filled(ellipse_filled_boxes(alpha, beta, rho)):
            continue
        sups = eval_on_boundary(ellipse_boundary_boxes(alpha, beta, rho))
        if sups is None:
            continue
        fac = gl_bound_factor(rho, n, alpha, beta)
        bnds = [fac * s for s in sups]
        tot = float(sum(bnds, arb(0)).upper())
        if best is None or tot < best[0]:
            best = (tot, rho, bnds, sups)
    if best is None:
        raise RuntimeError(f"no admissible ellipse on [{alpha}, {beta}]")
    return best[1], best[2], best[3]


def finite_step_pads(panel, i, rules: StepRules, u_c, v_c, U0, lam0, a_e, h_e, want_c=True):
    """Remainder bounds for step i of finite panel `panel` (variable t in [0, 1]).

    Families (integrals over the step in t, each including the factor h_e = dx/dt):
      int : h lam0 (p_u - U0) / (x p_V)
      lam : h (p_u - U0) / (x p_V^2)
      c   : h lam0 T~_c / (x p_V^2), c = 0..N   (T~_c = T_c(2t-1), or (T_c(2t-1) - T_c(-1))
            on panel 0, where x = h t and the per-mode 1/x is removable; see the certifier)
    Returns dict with 'int', 'lam' (arb) and 'c' (list of arb)."""
    N = len(u_c) - 1
    removable = (panel == 0)          # x = h t on panel 0: use difference quotients on every step
    pu0 = clenshaw(u_c, arb(-1))
    out_int = arb(0)
    out_lam = arb(0)
    out_c = [arb(0)] * (N + 1)
    for lo, hi, analytic_piece in rules.pieces(panel, i):
        def check(boxes):
            for z in boxes:
                pv = poly_enclose(v_c, 2 * z - 1)
                if pv.contains(0) or not pv.is_finite():
                    return False
                if not removable:
                    x = a_e + h_e * z
                    if x.contains(0):
                        return False
            return True

        def ev(boxes):
            s_int, s_lam, s_fac = [], [], []
            tau = [arb(0)] * (N + 1)
            for z in boxes:
                c = 2 * z - 1
                pu = poly_enclose(u_c, c)
                pv = poly_enclose(v_c, c)
                if removable:
                    # x = h t; (p_u - p_u(0))/x is a polynomial: enclose it via the mean-value
                    # form of (T_k(c) - T_k(-1))/(c + 1), with 1/x = 2/(h (c+1))
                    Tb = T_bounds(c, N, removable=True)
                    qb = sum((abs(u_c[k]).upper() * Tb[k] for k in range(1, N + 1)), arb(0))
                    q = acb(arb(0, (2 * qb / h_e).upper()), arb(0, (2 * qb / h_e).upper()))
                    s_int.append(h_e * lam0 * q / pv)
                    s_lam.append(h_e * q / (pv * pv))
                    s_fac.append(h_e * lam0 / (pv * pv))
                    Tm = [(2 * b / h_e).upper() for b in Tb] if want_c else []
                else:
                    x = a_e + h_e * z
                    s_int.append(h_e * lam0 * (pu - U0) / (x * pv))
                    s_lam.append(h_e * (pu - U0) / (x * pv * pv))
                    s_fac.append(h_e * lam0 / (x * pv * pv))
                    Tm = T_bounds(c, N) if want_c else []
                for k in range(len(Tm)):
                    if not Tm[k].is_finite():
                        return None
                    tau[k] = _amax(tau[k], Tm[k])
            S = [_sup_abs(s_int), _sup_abs(s_lam), _sup_abs(s_fac)]
            if any(v is None for v in S):
                return None
            return S + [S[2] * t for t in tau]

        _, bnds, _ = _best_bound(ev, check, lo, hi, rules.n, N + 4)
        out_int += bnds[0]
        out_lam += bnds[1]
        out_c = [p + q for p, q in zip(out_c, bnds[3:])]
    return {"int": out_int, "lam": out_lam, "c": out_c}


def far_step_pads(i, rules: StepRules, u_c, v_c, U0, lam0, p, c_l, R, want_c=True):
    """Remainder bounds for far step i (variable y in [0, 1]).  The p-hat term
    p_hat y^g / (R denom) is integrated exactly by the certifier, so only the u-part
    families are quadrature-approximated:
      int : lam0 p_u / (c_l p_V denom)
      u0  : lam0^2 p_u (p_V + c_l) / (c_l^2 p_V^2 denom)
      lam : (p_u c_l p_V - lam0 p_u dcV) / (c_l^2 p_V^2 denom),  dcV = -U0 p_V + c_l (p_u - U0)
      c   : lam0 T~_c / (p_V^2 denom)
    with denom = 2 beta y (1 - y^g / R), g = 1/beta.  On step 0, p_u(0) = 0 and the
    certifier uses T~_c = T_c(2y-1) - T_c(-1), so p_u / y and T~_c / y are polynomials."""
    N = len(u_c) - 1
    beta = (p - arb(1) / 2) / 2
    g = 1 / beta
    pu0 = clenshaw(u_c, arb(-1))
    out = {"int": arb(0), "u0": arb(0), "lam": arb(0), "c": [arb(0)] * (N + 1)}
    for lo, hi, analytic_piece in rules.pieces(4, i):
        step0 = (i == 0)

        def parts(z):
            c = 2 * z - 1
            pu = poly_enclose(u_c, c)
            pv = poly_enclose(v_c, c)
            if step0:
                # p_u(0) = 0: p_u / y = 2 (p_u(c) - p_u(-1)) / (c + 1), a polynomial
                Tb = T_bounds(c, N, removable=True)
                qb = 2 * sum((abs(u_c[k]).upper() * Tb[k] for k in range(1, N + 1)), arb(0))
                qy = acb(arb(0, qb.upper()), arb(0, qb.upper()))
                Tm = [(2 * b).upper() for b in Tb] if want_c else []
            else:
                qy = pu / z
                az = abs(z).lower()
                Tm = [(b / az).upper() for b in T_bounds(c, N)] if want_c else []
            return pu, pv, qy, Tm

        def check(boxes):
            for z in boxes:
                pv = poly_enclose(v_c, 2 * z - 1)
                if pv.contains(0) or not pv.is_finite():
                    return False
                if not step0 and abs(z).lower() == 0:
                    return False
                if analytic_piece:
                    if not (z.real > 0):
                        return False
                    yg = z.pow(g, analytic=True)
                    om = 1 - yg / R
                    if not om.is_finite() or om.contains(0):
                        return False
            return True

        def ev(boxes):
            S = [[], [], [], []]
            tau = [arb(0)] * (N + 1)
            for z in boxes:
                pu, pv, qy, Tm = parts(z)
                if analytic_piece:
                    yg = z.pow(g, analytic=True)
                    om = 1 - yg / R
                else:
                    om = acb(1)                          # B-part only (see module docstring)
                inv_d = 1 / (2 * beta * om)              # denom / y
                dcV = -U0 * pv + c_l * (pu - U0)
                S[0].append(lam0 * qy / (c_l * pv) * inv_d)
                S[1].append(lam0 * lam0 * qy * (pv + c_l) / (c_l * c_l * pv * pv) * inv_d)
                S[2].append((qy * c_l * pv - lam0 * qy * dcV) / (c_l * c_l * pv * pv) * inv_d)
                S[3].append(lam0 / (pv * pv) * inv_d)
                for k in range(len(Tm)):
                    if not Tm[k].is_finite():
                        return None
                    tau[k] = _amax(tau[k], Tm[k])
            sups = [_sup_abs(s) for s in S]
            if any(v is None for v in sups):
                return None
            return sups[:3] + [sups[3] * t for t in tau]

        _, bnds, sups = _best_bound(ev, check, lo, hi, rules.n, N + 4)
        extra = [arb(0)] * len(bnds)
        if not analytic_piece:
            # innermost piece [0, hi]: |int B eps - GL(B eps)| <= 2 len sup|B| eps(len);
            # sup|B| on [0, hi] <= sup over the ellipse boundary used for the B bound.
            hg = hi ** g
            eps = hg / (R - hg)
            for j, supB in enumerate(sups):          # sup|B| on the ellipse >= sup on [0, hi]
                extra[j] = 2 * (hi - lo) * supB * eps
        tot = [b + e for b, e in zip(bnds, extra)]
        out["int"] += tot[0]
        out["u0"] += tot[1]
        out["lam"] += tot[2]
        out["c"] = [p_ + q for p_, q in zip(out["c"], tot[3:])]
    return out
