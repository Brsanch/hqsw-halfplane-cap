#!/usr/bin/env python3
"""
Rigorous ball-arithmetic enclosures of the nodal velocity matrix M for the alpha = 1/4
five-panel profile operator (python-flint / Arb).

Row i of M maps the coefficient vector a to u(x_i), the velocity at collocation node x_i:

    u(x) = -(C_hp / x) * sum_panels int K_odd(x, xi) Theta(xi) dxi,   x > 0,
    u(0) = -C_hp * sum_panels int xi^(-1/2) f(xi) dxi,                 (limit x -> 0)
    K_odd(x, xi) = |x - xi|^(-1/2) - (x + xi)^(-1/2),  Theta(xi) = xi f(xi),

with f = sum_k a_{m,k} T_k(2t - 1) on finite panel m (t affine in xi) and
f = (1 + xi^2)^(-p/2) g(y), g = sum_k a_{4,k} T_k(2y - 1), y = ((1 + xi^2)/17)^(-beta),
beta = (p - 1/2)/2, on the far panel [4, inf).  The far row at y = 0 (x = inf) is zero.

Every entry is returned as an Arb ball that contains the exact value:

* Finite panels.  After xi = x -+ s^2 (or xi = s^2 - x for the image term) every integrand
  is a polynomial in s of degree 2(k + 1) <= 130.  A 68-point Gauss-Legendre rule
  integrates it exactly, and Arb encloses the nodes and weights, so the ball sum encloses
  the integral.  There is no truncation error.
* Far panel.  Each basis integral is computed with Arb's rigorous integrator acb.integral
  (adaptive Gauss-Legendre with error bounds from complex-ball evaluation; every
  branch-cut function receives the `analytic` flag).  The substitutions remove the
  |x - xi|^(-1/2) singularity.  On the end piece w in [0, delta] of the w-variable
  integral, where w^(1/(2 beta)) is not analytic, the integral is bounded by
  delta * sup|integrand|, with the sup bound derived in `_far_w_piece` / `far_part_x0`.

This replaces the 80-point Gauss-Jacobi quadratures of the original certifier, whose only
error term was an eps_q = 1e-45 pad; one far-panel row was off by 1.1e-6 relative.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from flint import acb, arb, ctx

DEFAULT_PREC = 256
DEFAULT_TOL_BITS = 160


def gl_nodes(n: int):
    """Gauss-Legendre nodes and weights on [-1, 1] as Arb balls."""
    out = [arb.legendre_p_root(n, k, weight=True) for k in range(n)]
    return [x for x, _ in out], [w for _, w in out]


def cheb_T_list(c, K: int):
    """T_0(c), ..., T_K(c) by the three-term recurrence (arb or acb argument)."""
    T = [c * 0 + 1, c]
    for _ in range(2, K + 1):
        T.append(2 * c * T[-1] - T[-2])
    return T[: K + 1]


def lobatto01(N: int, i: int):
    """(1 - cos(pi i / N)) / 2 with exact endpoints."""
    if i == 0:
        return arb(0)
    if i == N:
        return arb(1)
    return (1 - (arb.pi() * i / N).cos()) / 2


class KernelRows:
    def __init__(self, edges_frac, N_list, p_str, prec: int = DEFAULT_PREC,
                 tol_bits: int = DEFAULT_TOL_BITS, delta_bits: int = 220):
        ctx.prec = prec
        self.prec = prec
        self.tol = arb(2) ** (-tol_bits)
        self.delta = arb(2) ** (-delta_bits)
        self.edges = [arb(n) / d for n, d in edges_frac]
        self.N_list = list(N_list)
        self.P_fin = len(self.edges) - 1
        self.X = self.edges[-1]
        self.R = 1 + self.X * self.X
        self.p = arb(p_str) if isinstance(p_str, str) else p_str
        self.beta = (self.p - arb(1) / 2) / 2
        self.ib = 1 / self.beta
        self.kexp = 1 / (2 * self.beta)
        self.c0 = arb(2) ** (arb(-1) / 2) * (arb(5) / 4).gamma() / (arb.pi() * (arb(3) / 4).gamma())
        self.C_hp = 4 * self.c0
        n_gl = max(self.N_list[: self.P_fin]) + 4          # 68 >= (2 (N+1) + 1)/2 for N <= 64
        self.gl_x, self.gl_w = gl_nodes(n_gl)

    # ------------------------------------------------------------------ nodes
    def node_x(self, panel: int, i: int):
        """Collocation node x (arb).  None for the far node y = 0 (x = inf)."""
        N = self.N_list[panel]
        if panel < self.P_fin:
            a, b = self.edges[panel], self.edges[panel + 1]
            if i == 0:
                return a
            if i == N:
                return b
            return a + (b - a) * lobatto01(N, i)
        if i == 0:
            return None
        if i == N:
            return self.X
        return (self.R * lobatto01(N, i) ** (-self.ib) - 1).sqrt()

    # ------------------------------------------------------------ finite part
    def _poly_s_integral(self, panel: int, s0, s1, xi_of_s, unit_weight=False):
        """Exact int_{s0}^{s1} 2 * w(s) * T_k(c(xi(s))) ds, k = 0..N_m, where w = xi(s)
        (or 1 if unit_weight) and c = 2 (xi - a)/h - 1.  The integrand is a polynomial in s
        of degree <= 2(N_m + 1); the Gauss-Legendre rule is exact for it."""
        a, b = self.edges[panel], self.edges[panel + 1]
        h = b - a
        Nm = self.N_list[panel]
        half = (s1 - s0) / 2
        mid = (s1 + s0) / 2
        res = [arb(0)] * (Nm + 1)
        for xg, wg in zip(self.gl_x, self.gl_w):
            s = mid + half * xg
            xi = xi_of_s(s)
            T = cheb_T_list(2 * (xi - a) / h - 1, Nm)
            fac = 2 * half * wg * (1 if unit_weight else xi)
            for k in range(Nm + 1):
                res[k] += fac * T[k]
        return res

    def finite_part(self, panel: int, x, edge=None):
        """J_{panel,k}(x) = int_panel K_odd(x, xi) xi T_k dxi for x > 0 (exact).
        `edge` is the index of the panel edge that x equals (None if x is not an edge); it is
        passed by index because 1/20 is not a dyadic number, so ball equality cannot detect it."""
        a, b = self.edges[panel], self.edges[panel + 1]
        zero = arb(0)
        if edge is not None:
            where = "a" if edge == panel else "b" if edge == panel + 1 else "left" if edge < panel else "right"
        elif x < a:
            where = "left"
        elif x > b:
            where = "right"
        elif x > a and x < b:
            where = "in"
        else:
            raise ValueError("node ball straddles a panel edge")
        if where == "a":
            A = self._poly_s_integral(panel, zero, (b - x).sqrt(), lambda s: x + s * s)
        elif where == "b":
            A = self._poly_s_integral(panel, zero, (x - a).sqrt(), lambda s: x - s * s)
        elif where == "left":       # x < a
            A = self._poly_s_integral(panel, (a - x).sqrt(), (b - x).sqrt(), lambda s: x + s * s)
        elif where == "right":      # x > b
            A = self._poly_s_integral(panel, (x - b).sqrt(), (x - a).sqrt(), lambda s: x - s * s)
        else:
            A1 = self._poly_s_integral(panel, zero, (x - a).sqrt(), lambda s: x - s * s)
            A2 = self._poly_s_integral(panel, zero, (b - x).sqrt(), lambda s: x + s * s)
            A = [p + q for p, q in zip(A1, A2)]
        B = self._poly_s_integral(panel, (x + a).sqrt(), (x + b).sqrt(), lambda s: s * s - x)
        return [p - q for p, q in zip(A, B)]

    def finite_part_x0(self, panel: int):
        """int_panel xi^(-1/2) T_k dxi = 2 int_{sqrt a}^{sqrt b} T_k(c(s^2)) ds (exact)."""
        a, b = self.edges[panel], self.edges[panel + 1]
        return self._poly_s_integral(panel, a.sqrt(), b.sqrt(), lambda s: s * s, unit_weight=True)

    # --------------------------------------------------------------- far part
    def _theta_far(self, xi, a, k):
        q = 1 + xi * xi
        y = (q / self.R).pow(-self.beta, analytic=a)
        return xi * q.pow(-self.p / 2, analytic=a) * cheb_T_list(2 * y - 1, k)[k]

    def _integral(self, f, lo, hi):
        return acb.integral(f, acb(lo), acb(hi), rel_tol=self.tol, abs_tol=self.tol * self.tol,
                            eval_limit=10 ** 8)

    def _far_w_piece(self, X, L, k):
        """int_{xi >= L} K_odd(X, xi) Theta_k(xi) dxi with xi = L w^(-kexp), 0 < X <= L/2.
        Integrand = kexp L^(3/2-p) (X/L) * Dr(r) * (1 + xi^-2)^(-p/2) * T_k(2y - 1),
        Dr(r) = D(r)/r = 2 / (sqrt(1-r^2)(sqrt(1+r)+sqrt(1-r))), r = (X/L) w^kexp in [0, 1/2].
        On w in [0, delta]: 0 < Dr(r) <= Dr(1/2) (Dr is increasing on [0, 1)),
        0 < (1+xi^-2)^(-p/2) <= 1 and |T_k| <= 1 (y in [0, 1]), so that end piece lies in
        [-E, E] with E = delta * |pref| * Dr(1/2)."""
        kexp, p = self.kexp, self.p
        Xa, La = acb(X), acb(L)
        pref = kexp * L ** (arb(3) / 2 - p) * (X / L)

        def f(w, a):
            wk = w.pow(kexp, analytic=a)
            r = (Xa / La) * wk
            Dr = 2 / ((1 - r * r).sqrt(analytic=a) * ((1 + r).sqrt(analytic=a) + (1 - r).sqrt(analytic=a)))
            xi = La / wk
            q = 1 + xi * xi
            y = (q / self.R).pow(-self.beta, analytic=a)
            return pref * Dr * (1 + 1 / (xi * xi)).pow(-p / 2, analytic=a) * cheb_T_list(2 * y - 1, k)[k]

        main = self._integral(f, self.delta, arb(1))
        half = arb(1) / 2
        Dr_half = 2 / ((1 - half * half).sqrt() * ((1 + half).sqrt() + (1 - half).sqrt()))
        end = self.delta * abs(pref) * Dr_half
        return main.real + arb(0, end.upper()), abs(main.imag)

    def far_part(self, x, k):
        """J_{far,k}(x) = int_4^inf K_odd(x, xi) Theta_k(xi) dxi for x > 0 (rigorous)."""
        X4 = self.X
        Xa = acb(x)
        tot = arb(0)
        imag = arb(0)

        def acc(v):
            nonlocal tot, imag
            tot += v.real
            imag += abs(v.imag)

        if x == X4 or x < X4:
            # xi in [4, 8]: xi = x + s^2; K_odd dxi = 2 * 2x/(r(r+s)) ds, r = sqrt(2x + s^2)
            def fA(s, a):
                r = (2 * Xa + s * s).sqrt(analytic=a)
                return 2 * (2 * Xa) / (r * (r + s)) * self._theta_far(Xa + s * s, a, k)
            lo = arb(0) if x == X4 else (X4 - x).sqrt()
            acc(self._integral(fA, lo, (2 * X4 - x).sqrt()))
            re, im = self._far_w_piece(x, 2 * X4, k)
        elif x > X4:
            if x > 2 * X4:   # log-xi piece on [4, x/2]
                def f1(t, a):
                    xi = t.exp()
                    sd = (Xa - xi).sqrt(analytic=a)
                    ss = (Xa + xi).sqrt(analytic=a)
                    return 2 * xi / (sd * ss * (ss + sd)) * self._theta_far(xi, a, k) * xi
                acc(self._integral(f1, X4.log(), (x / 2).log()))
                top = (x / 2).sqrt()
            else:
                top = (x - X4).sqrt()

            def f2(s, a):   # xi = x - s^2; K_odd dxi = 2 (2x - 2 s^2)/(r(r+s)) ds, r = sqrt(2x - s^2)
                r = (2 * Xa - s * s).sqrt(analytic=a)
                return 2 * (2 * Xa - 2 * s * s) / (r * (r + s)) * self._theta_far(Xa - s * s, a, k)
            acc(self._integral(f2, arb(0), top))

            def f3(s, a):   # xi = x + s^2 in [x, 2x]
                r = (2 * Xa + s * s).sqrt(analytic=a)
                return 2 * (2 * Xa) / (r * (r + s)) * self._theta_far(Xa + s * s, a, k)
            acc(self._integral(f3, arb(0), x.sqrt()))
            re, im = self._far_w_piece(x, 2 * x, k)
        else:
            raise ValueError("far-panel node ball straddles x = 4")
        return tot + re, imag + im

    def far_part_x0(self, k):
        """int_4^inf xi^(-1/2) (1+xi^2)^(-p/2) T_k(2y-1) dxi with xi = 4 w^(-kexp):
        integrand 4 kexp 4^(-1/2-p) (1 + xi^-2)^(-p/2) T_k(2y - 1); the end piece
        w in [0, delta] lies in [-E, E], E = delta * 4 kexp 4^(-1/2-p)."""
        kexp, p = self.kexp, self.p
        X4 = self.X
        pref = 4 * kexp * X4 ** (-arb(1) / 2 - p)

        def f(w, a):
            wk = w.pow(kexp, analytic=a)
            xi = acb(X4) / wk
            q = 1 + xi * xi
            y = (q / self.R).pow(-self.beta, analytic=a)
            return pref * (1 + 1 / (xi * xi)).pow(-p / 2, analytic=a) * cheb_T_list(2 * y - 1, k)[k]

        v = self._integral(f, self.delta, arb(1))
        end = self.delta * pref
        return v.real + arb(0, end.upper()), abs(v.imag)

    # ------------------------------------------------------------------ rows
    def row(self, panel: int, i: int):
        """Row of M for node (panel, i): all columns (panel-major), as arb balls."""
        n_far = self.N_list[self.P_fin] + 1
        if panel == self.P_fin and i == 0:
            return [arb(0)] * sum(N + 1 for N in self.N_list), arb(0)
        imag = arb(0)
        vals = []
        if panel == 0 and i == 0:
            pref = -self.C_hp
            for q in range(self.P_fin):
                vals += self.finite_part_x0(q)
            for k in range(n_far):
                v, im = self.far_part_x0(k)
                vals.append(v)
                imag += im
        else:
            x = self.node_x(panel, i)
            pref = -self.C_hp / x
            edge = None
            if panel < self.P_fin and i == 0:
                edge = panel
            elif panel < self.P_fin and i == self.N_list[panel]:
                edge = panel + 1
            elif panel == self.P_fin and i == self.N_list[panel]:
                edge = self.P_fin
            for q in range(self.P_fin):
                vals += self.finite_part(q, x, edge=edge)
            for k in range(n_far):
                v, im = self.far_part(x, k)
                vals.append(v)
                imag += im
        return [pref * v for v in vals], imag


def arb_to_pair(v: arb):
    """Exact dyadic endpoints [[lo_man, lo_exp], [hi_man, hi_exp]]."""
    return [[int(t) for t in v.lower().mid().man_exp()], [int(t) for t in v.upper().mid().man_exp()]]


def _worker(args):
    edges_frac, N_list, p_str, prec, tol_bits, panel, i, cache = args
    if cache:
        cf = Path(cache) / f"row_{panel}_{i}.json"
        if cf.exists():
            return tuple(json.loads(cf.read_text()))
    K = KernelRows(edges_frac, N_list, p_str, prec=prec, tol_bits=tol_bits)
    vals, imag = K.row(panel, i)
    bad = [j for j, v in enumerate(vals) if not v.is_finite()]
    if bad:
        raise RuntimeError(f"non-finite entries in row ({panel},{i}) at columns {bad[:5]}")
    relw = 0.0
    for v in vals:
        if v.mid() != 0:
            relw = max(relw, float((v.rad() / abs(v.mid())).upper()))
    res = (panel, i, [arb_to_pair(v) for v in vals], float(imag.upper()), relw)
    if cache:
        cf.write_text(json.dumps(res))
    return res


def build_rows(edges_frac, N_list, p_str, prec=DEFAULT_PREC, tol_bits=DEFAULT_TOL_BITS,
               workers=1, progress=None, cache=None):
    from multiprocessing import Pool
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
        meta_f = Path(cache) / "params.json"
        params = {"edges_frac": edges_frac, "N_list": N_list, "p_str": p_str, "prec": prec, "tol_bits": tol_bits}
        if meta_f.exists():
            assert json.loads(meta_f.read_text()) == params, "cache directory holds a different build"
        else:
            meta_f.write_text(json.dumps(params))
    tasks = [(edges_frac, N_list, p_str, prec, tol_bits, m, i, cache)
             for m, N in enumerate(N_list) for i in range(N + 1)]
    tasks.sort(key=lambda t: -(t[5] == len(N_list) - 1))   # (index 5 = panel)   # far rows (slowest) first
    out = {}
    pool = Pool(workers) if workers > 1 else None
    it = pool.imap_unordered(_worker, tasks) if pool else map(_worker, tasks)
    for n_done, (m, i, pairs, imag, relw) in enumerate(it, 1):
        out[(m, i)] = (pairs, imag, relw)
        if progress:
            progress(n_done, len(tasks), m, i, imag, relw)
    if pool:
        pool.close()
        pool.join()
    rows = [out[(m, i)][0] for m, N in enumerate(N_list) for i in range(N + 1)]
    meta = {"max_imag_part": max(v[1] for v in out.values()),
            "max_rel_width": max(v[2] for v in out.values())}
    return rows, meta


def load_rows_iv(path, iv):
    """Load a build_rows JSON into a list of rows of mpmath iv.mpf (exact endpoints)."""
    from mpmath import mpf, mp
    d = json.loads(Path(path).read_text())

    def conv(me):   # exact: work at a precision that holds the whole mantissa
        man, exp = int(me[0]), int(me[1])
        with mp.workprec(max(64, abs(man).bit_length() + 8)):
            return mpf((man, exp))
    return [[iv.mpf([conv(lo), conv(hi)]) for lo, hi in row] for row in d["rows"]], d


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True, help="Newton seed JSON (edges, N_list, p_str)")
    ap.add_argument("--p", default=None, help="override p (decimal string)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--prec", type=int, default=DEFAULT_PREC)
    ap.add_argument("--tol-bits", type=int, default=DEFAULT_TOL_BITS)
    ap.add_argument("--only", default=None, help="debug: comma list panel:node")
    ap.add_argument("--cache", default=None, help="directory for per-row results (restartable)")
    args = ap.parse_args()
    seed = json.loads(Path(args.seed).read_text())
    p_str = args.p or seed["p_str"]
    t0 = time.time()
    if args.only:
        K = KernelRows(seed["edges_frac"], seed["N_list"], p_str, prec=args.prec, tol_bits=args.tol_bits)
        for spec in args.only.split(","):
            m, i = map(int, spec.split(":"))
            vals, imag = K.row(m, i)
            print(m, i, "imag<=", imag.upper().str(3), "first", vals[0].str(25, radius=True),
                  "far0", vals[-33].str(25, radius=True), f"{time.time()-t0:.1f}s", flush=True)
        return 0

    def prog(n, tot, m, i, imag, relw):
        print(f"  row {n}/{tot} (panel {m}, node {i}) imag<={imag:.1e} relw<={relw:.1e} "
              f"[{time.time()-t0:.0f}s]", flush=True)

    rows, meta = build_rows(seed["edges_frac"], seed["N_list"], p_str, prec=args.prec,
                            tol_bits=args.tol_bits, workers=args.workers, progress=prog, cache=args.cache)
    out = {"p_str": p_str, "edges_frac": seed["edges_frac"], "N_list": seed["N_list"],
           "prec": args.prec, "tol_bits": args.tol_bits,
           "format": "rows of [[lo_man, lo_exp], [hi_man, hi_exp]] (exact dyadic endpoints)",
           "meta": meta, "rows": rows, "elapsed_sec": time.time() - t0}
    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out} ({time.time()-t0:.0f}s) meta={meta}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
