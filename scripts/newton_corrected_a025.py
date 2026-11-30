#!/usr/bin/env python3
"""
Newton re-solve of the corrected alpha = 1/4 collocation map (collocation_rigorous_a025.py)
from the published seed.  This produces the centre only; no rigor is needed or claimed here.

M depends on p.  Given rigorous builds M(p_a) and M(p_b), Newton uses the linear model
M(p) = M(p_a) + (p - p_a) (M(p_b) - M(p_a)) / (p_b - p_a).  With --fix-p the parameter p is
held at p_a (only the coefficients and lambda_0 move), so that the final centre's p equals
the p of a rigorous M build exactly; the p equation is then left with a small residual.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mpmath import iv, mp, mpf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collocation_rigorous_a025 import RigorousCollocationIV  # noqa: E402
from rigorous_kernels_a025 import load_rows_iv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--Ma", required=True)
    ap.add_argument("--Mb", default=None)
    ap.add_argument("--fix-p", action="store_true")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed = json.loads(Path(args.seed).read_text())
    cap = RigorousCollocationIV([tuple(e) for e in seed["edges_frac"]], seed["N_list"],
                                pin_panel=int(seed["pin_panel"]), dps=60)
    mp.dps = 70
    Ma, da = load_rows_iv(args.Ma, iv)
    pa = mpf(da["p_str"])
    if args.Mb:
        Mb, db = load_rows_iv(args.Mb, iv)
        pb = mpf(db["p_str"])
        dM = [[(Mb[i][j] - Ma[i][j]) / iv.mpf(pb - pa) for j in range(cap.n_coeff)] for i in range(cap.n_coeff)]
    else:
        dM = None
    n = cap.n_coeff

    def M_of(p):
        if dM is None:
            return Ma
        t = iv.mpf(mpf(p.mid) - pa)
        return [[Ma[i][j] + t * dM[i][j] for j in range(n)] for i in range(n)]

    c_pin = iv.mpf(seed["c_pin_frac"][0]) / iv.mpf(seed["c_pin_frac"][1])
    z = [mpf(s) for s in seed["a_str"]] + [mpf(seed["p_str"]), mpf(seed["lam0_str"])]
    if args.fix_p:
        z[n] = pa
    hist = []
    for it in range(args.iters):
        t0 = time.time()
        zi = [iv.mpf(v) for v in z]
        M = M_of(zi[n])
        F, J, _ = cap.eval_F_and_J_rig(zi, c_pin, M, pads=False)
        h = iv.mpf("1e-25")
        zp, zm = list(zi), list(zi)
        zp[n] += h
        zm[n] -= h
        Fp, _, _ = cap.eval_F_and_J_rig(zp, c_pin, M_of(zp[n]), F_only=True, pads=False)
        Fm, _, _ = cap.eval_F_and_J_rig(zm, c_pin, M_of(zm[n]), F_only=True, pads=False)
        for r in range(cap.dim):
            J[r][n] = (Fp[r] - Fm[r]) / (2 * h)
        Fm_ = [mpf(v.mid) for v in F]
        res = sum(abs(v) for v in Fm_)
        Jm = mp.matrix([[mpf(J[i][j].mid) for j in range(cap.dim)] for i in range(cap.dim)])
        if args.fix_p:
            # drop the p unknown: least squares is not needed; solve the 214 x 214 system
            # obtained by removing column p and row p (the p row keeps a residual)
            keep = [k for k in range(cap.dim) if k != n]
            Jr = mp.matrix([[Jm[i, j] for j in keep] for i in keep])
            d = mp.lu_solve(Jr, mp.matrix([Fm_[i] for i in keep]))
            for idx, k in enumerate(keep):
                z[k] -= d[idx]
        else:
            d = mp.lu_solve(Jm, mp.matrix(Fm_))
            for k in range(cap.dim):
                z[k] -= d[k]
        step = sum(abs(d[k]) for k in range(len(d)))
        far0 = cap.offsets[4][0]
        far_step = sum(abs(d[k]) for k in range(far0, far0 + 33)) if not args.fix_p else None
        print(f"iter {it}: ||F||_1 = {mp.nstr(res, 4)}, ||step||_1 = {mp.nstr(step, 4)}, "
              f"far-panel part {mp.nstr(far_step, 4) if far_step is not None else '-'}, "
              f"p row {mp.nstr(Fm_[n], 3)} ({time.time()-t0:.0f}s)", flush=True)
        hist.append({"iter": it, "res_l1": float(res), "step_l1": float(step)})
    out = dict(seed)
    out["tier"] = "heuristic (centre only)"
    out["a_str"] = [mp.nstr(v, 55, strip_zeros=False) for v in z[:n]]
    # with --fix-p keep the M build's p string verbatim, so that the centre's p is exactly
    # the p at which M was enclosed
    out["p_str"] = da["p_str"] if args.fix_p else mp.nstr(z[n], 55, strip_zeros=False)
    out["lam0_str"] = mp.nstr(z[n + 1], 55, strip_zeros=False)
    out["history_corrected"] = hist
    out["note"] = ("Zero of the corrected collocation map (rigorous M, exact far p-hat integrals, "
                   "graded far steps); computed by Newton from the published seed.")
    for k in ("res_l1", "res_inf", "history", "elapsed_sec", "abs_diff_p_vs_step1_n96",
              "panel_last4_abs", "beta_inf_str", "tilde_c_l_str"):
        out.pop(k, None)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
