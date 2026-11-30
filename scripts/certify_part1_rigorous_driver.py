#!/usr/bin/env python3
"""
Driver for the rebuilt alpha = 1/4 Part-I Newton-Kantorovich certificate (entry point:
`python3 scripts/certify_part1_pointwise_a025.py --centre ... --M ... --Mp ... --Mm ...`).

Inputs
  --centre  Newton centre JSON (scripts/a025_centre_corrected.json)
  --M, --Mp, --Mm   rigorous Arb builds of the nodal matrix M at p, p + h, p - h
                    (scripts/rigorous_kernels_a025.py; large, not stored in the repository)
  --h       the step h used for the p +- h builds

Outputs (certs/)
  a025_multipanel_cap_v3.json          bounds, verdicts, and the list of non-rigorous pieces
  a025_part1_finite_data.json.gz       A_S, J boxes, F boxes and the scalars entering (Q1)-(Q4),
                                       as integers at fixed decimal scales, for
                                       scripts/check_q1_q4_a025.py

Every bound is labelled `rigorous` (an enclosure, for the corrected collocation map), or
`estimate`.  The certificate's `gaps` list states, in plain words, what is not established.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

from mpmath import iv, mp, mpf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hqsw_interval import hi, lo, upper, lower, encode, l1  # noqa: E402
from certify_part1_pointwise_a025 import (  # noqa: E402
    invert_J_mid_mp, iv_matvec, iv_lobatto_01, iv_dct_lobatto_mat, iv_cheb_eval,
    compute_continuum_Z1_iv,
)
from collocation_rigorous_a025 import RigorousCollocationIV  # noqa: E402
from rigorous_kernels_a025 import load_rows_iv  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SCALE = {"A": 30, "J": 40, "F": 50, "S": 30}   # decimal places of the stored fixed-point data


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- fixed-point export
def _floor_int(x: mpf, d: int) -> int:
    return int(mp.floor(x * mpf(10) ** d))


def _ceil_int(x: mpf, d: int) -> int:
    return int(mp.ceil(x * mpf(10) ** d))


def export_box(v, d):
    """iv.mpf -> (mid, rad) integers at scale 10^-d with [mid - rad, mid + rad] ⊇ v."""
    old = mp.prec
    mp.prec = 400
    a, b = mp.make_mpf(v._mpi_[0]), mp.make_mpf(v._mpi_[1])
    m = int(mp.nint((a + b) / 2 * mpf(10) ** d))
    rad = max(m - _floor_int(a, d), _ceil_int(b, d) - m)
    mp.prec = old
    return m, rad


def export_point(v, d):
    old = mp.prec
    mp.prec = 400
    a, b = mp.make_mpf(v._mpi_[0]), mp.make_mpf(v._mpi_[1])
    m = int(mp.nint((a + b) / 2 * mpf(10) ** d))
    mp.prec = old
    return m


def export_upper(v, d):
    old = mp.prec
    mp.prec = 400
    m = _ceil_int(mp.make_mpf(v._mpi_[1]) if hasattr(v, "_mpi_") else mpf(v), d)
    mp.prec = old
    return m


# ---------------------------------------------------------------- pieces
def leak_columns(cap, info, M_iv, lam0, p, du_p=None, ext=None):
    """Per-column tail estimate (the 2.0.x H^1/H^2 method, extended to the p and lambda_0
    columns).  ESTIMATE: Riemann sums with factors 1.1 / 1.15, nodal data only."""
    beta_inf = (p - iv.mpf(1) / 2) / 2
    inv_b = 1 / beta_inf
    c_l_hat = info["c_l_hat"]
    Up0 = info["Up0"]
    N_list = cap.N_list
    f_l1 = [l1(info["a_fp"][r0:r1]) for r0, r1 in cap.offsets]
    fp_dth = [sum((k * abs(info["a_fp"][r0 + k]) for k in range(1, r1 - r0)), iv.mpf(0)) for r0, r1 in cap.offsets]

    def tail_from_vals(qm, vals):
        Nq = N_list[qm]
        dth = iv.pi / Nq
        H1 = iv.sqrt(sum((v * v for v in vals), iv.mpf(0)) * dth) * iv.mpf("1.1")
        H2 = iv.sqrt(sum((((vals[i + 1] - vals[i]) / dth) ** 2 for i in range(Nq)), iv.mpf(0)) * dth) * iv.mpf("1.15")
        b1 = iv.sqrt(iv.mpf(2) / (iv.pi * Nq)) * (f_l1[qm] + 2 * fp_dth[qm]) * H1
        b2 = iv.sqrt(iv.mpf(2) / (3 * iv.pi * (Nq ** 3))) * (f_l1[qm] * H2 + 4 * fp_dth[qm] * H1)
        return b1 if hi(b1) <= hi(b2) else b2

    def col_vals(col_kind, col):
        out = []
        for qm in range(cap.P):
            r0, r1 = cap.offsets[qm]
            Nq = N_list[qm]
            vals = [iv.mpf(0)] * (Nq + 1)
            for i in range(1, Nq):
                sin_th = iv.sin(iv.pi * i / Nq)
                ui = info["u_all"][r0 + i]
                vi = info["V_all"][r0 + i]
                if qm < cap.P_fin:
                    aq, bq = cap.edges[qm], cap.edges[qm + 1]
                    hq = bq - aq
                    xi = aq + hq * cap.t_nodes[qm][i]
                    jac = hq * sin_th / (2 * xi)
                    if col_kind == "a":
                        vals[i] = -(lam0 / (vi * vi)) * (M_iv[r0 + i][col] - M_iv[0][col]) * jac
                    elif col_kind == "lam":
                        vals[i] = -((ui - Up0) / (vi * vi)) * jac
                    else:  # p: through the change of u at the nodes
                        vals[i] = -(lam0 / (vi * vi)) * (du_p[r0 + i] - du_p[0]) * jac
                else:
                    ys = cap.t_nodes[4][i]
                    ysb_R = (ys ** inv_b) / cap.R
                    denom = 2 * beta_inf * ys * (1 - ysb_R)
                    if col_kind == "a":
                        m0 = M_iv[0][col]
                        vals[i] = (1 / denom) * ((lam0 / (vi * vi)) * M_iv[r0 + i][col]
                                                 + (lam0 / (c_l_hat * c_l_hat)) * m0 * (-ysb_R + lam0 * ui * (vi + c_l_hat) / (vi * vi))) * (sin_th / 2)
                    elif col_kind == "lam":
                        d_cV = -Up0 * vi + c_l_hat * (ui - Up0)
                        d1 = (ui * c_l_hat * vi - lam0 * ui * d_cV) / (c_l_hat * c_l_hat * vi * vi)
                        vals[i] = (1 / denom) * (d1 - Up0 / (c_l_hat * c_l_hat) * ysb_R) * (sin_th / 2)
                    else:
                        vals[i] = ext[i] * (sin_th / 2)
            out.append(tail_from_vals(qm, vals))
        return sum(out, iv.mpf(0))

    leaks = [col_vals("a", c) for c in range(cap.n_coeff)]
    leaks.append(col_vals("p", None))
    leaks.append(col_vals("lam", None))
    return leaks


def far_q_nodes(cap, u_all, V_all, Up0, lam0, p):
    """Far-panel ODE integrand q(y_i) at the interior far nodes (for the p-column leak)."""
    beta_inf = (p - iv.mpf(1) / 2) / 2
    inv_b = 1 / beta_inf
    c_l = 1 - lam0 * Up0
    p_hat = -lam0 * Up0 / c_l
    r0, _ = cap.offsets[4]
    out = [iv.mpf(0)] * (cap.N_list[4] + 1)
    for i in range(1, cap.N_list[4]):
        ys = cap.t_nodes[4][i]
        ysb_R = (ys ** inv_b) / cap.R
        denom = 2 * beta_inf * ys * (1 - ysb_R)
        out[i] = (lam0 * u_all[r0 + i] / (c_l * V_all[r0 + i]) + p_hat * ysb_R) / denom
    return out


def y_tail_estimate(cap, info, z, n_over=16):
    """2.0.x oversampling estimate of sum_{k > N} |c_k| (ESTIMATE): the map re-run on N + 16
    Lobatto nodes with the same degree-N interpolants of u, V, plus 4 * (last four) + 1e-20."""
    lam0 = z[cap.n_coeff + 1]
    p = z[cap.n_coeff]
    beta_inf = (p - iv.mpf(1) / 2) / 2
    inv_b = 1 / beta_inf
    Up0, c_l, p_hat = info["Up0"], info["c_l_hat"], info["p_hat"]
    out = []
    log_f_cur = iv.mpf(0)
    for pm in range(cap.P):
        r0, r1 = cap.offsets[pm]
        Nm = cap.N_list[pm]
        Nov = Nm + n_over
        u_c = iv_matvec(cap.T_inv[pm], info["u_all"][r0:r1])
        v_c = iv_matvec(cap.T_inv[pm], info["V_all"][r0:r1])
        t_ov = iv_lobatto_01(Nov)
        T_ov = iv_dct_lobatto_mat(Nov)
        logs = [iv.mpf(0)] * (Nov + 1)
        if pm < cap.P_fin:
            a_e, b_e = cap.edges[pm], cap.edges[pm + 1]
            h_e = b_e - a_e
            logs[0] = log_f_cur
            for i in range(Nov):
                ta, tb = t_ov[i], t_ov[i + 1]
                hd, md = (tb - ta) / 2, (ta + tb) / 2
                s = iv.mpf(0)
                for q in range(cap.nq_int):
                    ts = md + hd * cap.tg_int[q]
                    xs = a_e + h_e * ts
                    us, vs = iv_cheb_eval(u_c, ts), iv_cheb_eval(v_c, ts)
                    s += cap.wg_int[q] * (lam0 * (us - Up0) / (xs * vs))
                logs[i + 1] = logs[i] - (h_e * hd) * s
            log_f_cur = logs[-1]
        else:
            logs[Nov] = log_f_cur + (p / 2) * iv.log(cap.R)
            for i in range(Nov - 1, -1, -1):
                ya, yb = t_ov[i], t_ov[i + 1]
                hd, md = (yb - ya) / 2, (ya + yb) / 2
                s = iv.mpf(0)
                for q in range(cap.nq_int):
                    ys = md + hd * cap.tg_int[q]
                    us, vs = iv_cheb_eval(u_c, ys), iv_cheb_eval(v_c, ys)
                    ysb_R = (ys ** inv_b) / cap.R
                    s += cap.wg_int[q] * (lam0 * us / (c_l * vs)) / (2 * beta_inf * ys * (1 - ysb_R))
                la = iv.mpf(0) if i == 0 else iv.log(1 - (ya ** inv_b) / cap.R)
                lb = iv.log(1 - (yb ** inv_b) / cap.R)
                logs[i] = logs[i + 1] - hd * s + p_hat * (lb - la) / 2   # s_int includes p_hat * Lambda, Lambda = -(lb - la)/2
        a_ov = iv_matvec(T_ov, [iv.exp(v) for v in logs])
        t_mid = sum((abs(a_ov[k]) for k in range(Nm + 1, Nov + 1)), iv.mpf(0))
        t_rem = 4 * sum((abs(a_ov[k]) for k in range(Nov - 3, Nov + 1)), iv.mpf(0)) + iv.mpf("1e-20")
        out.append(t_mid + t_rem)
    return out


def radii_window(Y, Z, Z2, r_max):
    """Admissible r with Y/r + Z + Z2 r < 1, from the roots of Z2 r^2 - (1-Z) r + Y."""
    m = 1 - Z
    disc = m * m - 4 * Y * Z2
    if disc <= 0:
        return None
    sq = mp.sqrt(disc)
    return (m - sq) / (2 * Z2), min((m + sq) / (2 * Z2), r_max)


def nice_up(x, digits=2):
    e = int(mp.floor(mp.log10(x)))
    m = mp.ceil(x / mpf(10) ** (e - digits + 1))
    return m * mpf(10) ** (e - digits + 1)


def nice_down(x, digits=2):
    e = int(mp.floor(mp.log10(x)))
    m = mp.floor(x / mpf(10) ** (e - digits + 1))
    return m * mpf(10) ** (e - digits + 1)


# ---------------------------------------------------------------- driver
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--centre", default=str(REPO / "scripts" / "a025_centre_corrected.json"))
    ap.add_argument("--M", required=True)
    ap.add_argument("--Mp", required=True)
    ap.add_argument("--Mm", required=True)
    ap.add_argument("--h", required=True)
    ap.add_argument("--measured", default=None,
                    help="optional JSON with measured true-operator numbers (independent evaluator)")
    ap.add_argument("--out", default=str(REPO / "certs" / "a025_multipanel_cap_v3.json"))
    ap.add_argument("--data-out", default=str(REPO / "certs" / "a025_part1_finite_data.json.gz"))
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--legacy"])
    t0 = time.time()
    mp.dps = 70
    seed = json.loads(Path(args.centre).read_text())
    cap = RigorousCollocationIV([tuple(e) for e in seed["edges_frac"]], seed["N_list"],
                                pin_panel=int(seed["pin_panel"]), dps=60)
    n, dim = cap.n_coeff, cap.dim
    M0, d0 = load_rows_iv(args.M, iv)
    Mp, dp = load_rows_iv(args.Mp, iv)
    Mm, dm = load_rows_iv(args.Mm, iv)
    h = mpf(args.h)
    assert mpf(d0["p_str"]) == mpf(seed["p_str"]), "M build p does not match the centre's p"
    tol_p = mpf(10) ** -60
    assert abs(mpf(dp["p_str"]) - (mpf(seed["p_str"]) + h)) < tol_p
    assert abs(mpf(dm["p_str"]) - (mpf(seed["p_str"]) - h)) < tol_p
    # the iv evaluations at p +- h use the build's own p string, so F(p +- h) is exactly the
    # map at the p of the M build; the quotient divides by the exact difference of those p's
    h = (mpf(dp["p_str"]) - mpf(dm["p_str"])) / 2
    for d in (d0, dp, dm):
        assert d["N_list"] == seed["N_list"] and d["edges_frac"] == seed["edges_frac"]
    c_pin = iv.mpf(seed["c_pin_frac"][0]) / iv.mpf(seed["c_pin_frac"][1])
    z = [iv.mpf(s) for s in seed["a_str"]] + [iv.mpf(seed["p_str"]), iv.mpf(seed["lam0_str"])]
    print(f"=== alpha = 1/4 Part-I NK, corrected collocation map (rigorous M) ===", flush=True)

    # 1. F and J (coefficient and lambda_0 columns), with remainder pads
    F, J, info = cap.eval_F_and_J_rig(z, c_pin, M0, pads=True)
    print(f"  F, J in {time.time()-t0:.0f}s; ||F||_1 <= {hi(l1(F)):.3e}; "
          f"V_min (rigorous, interpolant) = {[round(lo(v), 5) for v in info['V_min_by_panel']]}", flush=True)
    # 2. p column (difference quotient, rigorous F at p +- h)
    hp = iv.mpf(h)
    assert abs(mpf(seed["p_str"]) - (mpf(dp["p_str"]) + mpf(dm["p_str"])) / 2) < tol_p
    qcol, Fp, Fm = cap.p_column(z, c_pin, Mp, Mm, iv.mpf(dp["p_str"]), iv.mpf(dm["p_str"]), pads=True)
    for r in range(dim):
        J[r][n] = qcol[r]
    print(f"  p column in {time.time()-t0:.0f}s; max width {max(float(v.delta) for v in qcol):.2e}", flush=True)

    # 3. A_S
    A = invert_J_mid_mp(J, dps=55)
    A_col = [l1([A[r][c] for r in range(dim)]) for c in range(dim)]
    a_bound = max(A_col, key=lambda v: hi(v))
    print(f"  A_S built; max column sum a <= {hi(a_bound):.4f} ({time.time()-t0:.0f}s)", flush=True)

    # 4. Z2 (2.0.x envelope formula: ESTIMATE) and C2
    lam0 = z[n + 1]
    p = z[n]
    c_l_hat = info["c_l_hat"]
    r_max = iv.mpf("1e-6")
    M_inf = max(upper(abs(M0[r][c])) for r in range(n) for c in range(n)) * iv.mpf("1.1")
    V_min_all = min(lower(v) for v in info["V_min_by_panel"])
    kappa_V = 2 * lam0 * (M_inf + 2) + 4
    V_ball_min = V_min_all - kappa_V * r_max
    c_l_ball_min = lower(c_l_hat) - (lam0 * (M_inf + 2) + 3) * r_max
    assert lo(V_ball_min) > 0 and lo(c_l_ball_min) > 0
    f_l1_panel = [l1(info["a_fp"][r0:r1]) for r0, r1 in cap.offsets]
    C2_p = 2 * ((lam0 * M_inf + 3) ** 2) / (c_l_ball_min ** 3)
    C_L1 = 20 * (lam0 * (M_inf + 2) + 3) / (V_ball_min ** 2)
    C_L2 = 60 * ((lam0 * (M_inf + 2) + 3) ** 2) / (V_ball_min ** 3)
    C2_a = sum(f_l1_panel, iv.mpf(0)) * (C_L1 * C_L1 + C_L2) * 2
    C2 = C2_a + C2_p
    Z2_paper = (hi(a_bound) + 1) * C2
    Z2_lean = max(hi(a_bound), 1) * C2

    # widen the p column by C2 h / 2 (conditional on E6)
    fd_err = C2 * hp / 2
    for r in range(dim):
        J[r][n] = J[r][n] + iv.mpf([-hi(fd_err), hi(fd_err)])

    # 5. S-block column norms (Q2 without the leak), rigorous given the J boxes
    t5 = time.time()
    Zfin_cols = []
    for col in range(dim):
        s = iv.mpf(0)
        for row in range(dim):
            v = sum((A[row][k] * J[k][col] for k in range(dim)), iv.mpf(0))
            if row == col:
                v = 1 - v
            s += abs(v)
        Zfin_cols.append(s)
    Z0_fin = max(Zfin_cols, key=lambda v: hi(v))
    print(f"  Z0_fin <= {hi(Z0_fin):.3e} ({time.time()-t5:.0f}s)", flush=True)

    # 6. leak (ESTIMATE), now including the p and lambda_0 columns
    up_, um_ = iv_matvec(Mp, z[:n]), iv_matvec(Mm, z[:n])
    du_p = [(a_ - b_) / (2 * hp) for a_, b_ in zip(up_, um_)]
    Vp = [1 + lam0 * (u - up_[0]) for u in up_]
    Vm = [1 + lam0 * (u - um_[0]) for u in um_]
    qp = far_q_nodes(cap, up_, Vp, up_[0], lam0, p + hp)
    qm = far_q_nodes(cap, um_, Vm, um_[0], lam0, p - hp)
    ext = [(a_ - b_) / (2 * hp) for a_, b_ in zip(qp, qm)]
    leaks = leak_columns(cap, info, M0, lam0, p, du_p=du_p, ext=ext)
    leak = max(leaks, key=lambda v: hi(v))
    print(f"  leak (estimate) <= {hi(leak):.5f}; p column {hi(leaks[n]):.3e}, lambda_0 column {hi(leaks[n+1]):.3e}", flush=True)
    Z0 = hi(Z0_fin) + hi(leak)

    # 7. Y
    AF = iv_matvec(A, F)
    Y_fin = l1(AF)
    Yt = y_tail_estimate(cap, info, z)
    Y_tail = sum(Yt, iv.mpf(0))
    Y = hi(Y_fin) + hi(Y_tail)
    print(f"  Y_fin <= {hi(Y_fin):.3e} (rigorous, collocation map); Y_tail ~ {hi(Y_tail):.3e} (estimate)", flush=True)

    # 8. Z1 (2.0.x continuum analysis: ESTIMATE pieces, see gaps)
    Z1_total, Z1_breakdown, aux = compute_continuum_Z1_iv(cap, A, info, z)
    Z1 = mpf(Z1_total)
    Z_lean = max(mpf(Z0), Z1)
    Z_paper = mpf(Z0) + Z1
    print(f"  Z0 = {mp.nstr(mpf(Z0), 6)}, Z1 = {mp.nstr(Z1, 6)}; Lean Z = max = {mp.nstr(Z_lean, 6)}, "
          f"paper Z = sum = {mp.nstr(Z_paper, 6)}; Z2 (Lean) = {mp.nstr(mpf(hi(Z2_lean)), 5)}", flush=True)

    # 9. radii
    win = {}
    for label, Zv, Z2v in (("lean_form", Z_lean, mpf(hi(Z2_lean))), ("paper_form", Z_paper, mpf(hi(Z2_paper)))):
        w = radii_window(mpf(Y), Zv, Z2v, mpf("1e-6"))
        S = lambda r: mpf(Y) / r + Zv + Z2v * r
        entry = {"Y": float(Y), "Z": float(Zv), "Z2": float(Z2v),
                 "published": {"r_lo": "1.2e-12", "r_hi": "1.8e-9",
                               "S_r_lo": float(S(mpf("1.2e-12"))), "S_r_hi": float(S(mpf("1.8e-9")))}}
        if w is not None:
            rl, rh = nice_up(w[0] * mpf("1.25")), nice_down(w[1] * mpf("0.8"))
            entry["window_roots"] = [float(w[0]), float(w[1])]
            if rl < rh:
                entry["chosen"] = {"r_lo": mp.nstr(rl, 3), "r_hi": mp.nstr(rh, 3),
                                   "S_r_lo": float(S(rl)), "S_r_hi": float(S(rh))}
        win[label] = entry
    print(f"  window: {json.dumps(win, indent=1)}", flush=True)

    # 10. finite data export (integers at fixed scales) for the exact Q1-Q4 checker
    dA, dJ, dF = SCALE["A"], SCALE["J"], SCALE["F"]
    A_int = [[export_point(A[r][c], dA) for c in range(dim)] for r in range(dim)]
    Jm, Jr = [], []
    for r in range(dim):
        rowm, rowr = [], []
        for c in range(dim):
            m_, r_ = export_box(J[r][c], dJ)
            rowm.append(m_)
            rowr.append(r_)
        Jm.append(rowm)
        Jr.append(rowr)
    Fm_, Fr_ = zip(*[export_box(v, dF) for v in F])
    dS = SCALE["S"]
    data = {
        "format": "integers; value = int * 10^-scale; boxes are mid +- rad",
        "scales": SCALE,
        "index_order": "panel 0 k=0..64, panel 1 k=0..32, panel 2 k=0..32, panel 3 k=0..48, far k=0..32, p, lambda_0",
        "A_S": A_int, "J_mid": Jm, "J_rad": Jr, "F_mid": list(Fm_), "F_rad": list(Fr_),
        "Y_tail_upper": export_upper(Y_tail, dS),
        "leak_upper": export_upper(leak, dS),
        "Z1_upper": export_upper(iv.mpf(Z1), dS),
        "C2_upper": export_upper(C2, dS),
        "labels": {"Y_tail": "estimate", "leak": "estimate", "Z1": "estimate (see gaps)",
                   "C2": "estimate (2.0.x envelope constants)",
                   "J_boxes": "rigorous for the corrected collocation map; the p column is widened by C2 h/2, valid if E6 holds",
                   "F_boxes": "rigorous for the corrected collocation map"},
    }
    raw = json.dumps(data).encode()
    with open(args.data_out, "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
            fh.write(raw)

    def pk(x):
        return {"exact_iv": encode(x), "lo": lo(x), "hi": hi(x)} if hasattr(x, "a") else float(x)

    measured = json.loads(Path(args.measured).read_text()) if args.measured else None
    # Constants of lean/HqswHalfplaneCap/A025Reduction.lean (unchanged from 2.0.x); the exact
    # checker scripts/check_q1_q4_a025.py tests (Q1)-(Q5) against these.
    claims = {"Y": "115e-15", "Z": "755e-3", "Z2": "56e6", "r_lo": "12e-13", "r_hi": "18e-10"}
    Sl = lambda r: mpf(Y) / mpf(r) + Z_lean + mpf(hi(Z2_lean)) * mpf(r)
    window_holds = (mpf(Y) <= mpf(claims["Y"]) and hi(Z0_fin) + hi(leak) <= 0.755 and Z1 <= mpf("0.755")
                    and mpf(hi(Z2_lean)) <= mpf(claims["Z2"]))
    verdict = ("WINDOW_HOLDS_WITH_ESTIMATES_NOT_A_PROOF" if window_holds else "WINDOW_FAILS")
    gaps = [
        "OPERATOR (largest gap). The enclosures are for the corrected collocation map: u is interpolated "
        "between collocation nodes inside the ODE, and the output is the Lobatto interpolant, not the "
        "Chebyshev projection. The paper's operator is the projection of the exact ODE solution with exact u. "
        "No bound on F - F_coll or DF - J_coll is proved, so (E1) and (E3) are not established for the paper's operator. "
        "See measured_true_operator for converged, non-rigorous numbers.",
        "E2 (Y tail): oversampling estimate (N+16 nodes, 4 * sum of last four + 1e-20). Not a bound. On the far "
        "panel g is not analytic at y = 0 (terms y^(1/beta), 1/beta irrational); a bound needs a singular-term "
        "expansion or a bounded-variation argument with enclosed derivative variation.",
        "E4 (leak): H^1/H^2 Riemann and finite-difference sums on nodal data with factors 1.1 and 1.15; now also "
        "covers the p and lambda_0 columns, but by the same estimate (p column through a finite difference). Not a bound. "
        "The product factor (||f||_1 + 2 sum k|f_k|) has no lemma in Lean.",
        "E5 (Z1): the 2.0.x continuum analysis, unchanged: Gauss quadratures with no remainder in the Bessel "
        "L^2 tails (plus a 1e-12 cushion), 1.02/1.05 factors on 16/32-point theta integrals, and the collocation "
        "u interpolant on the far panel.",
        "E6 (Z2, C2): envelope constants 20, 60 and M_inf * 1.1 with no derivation in the repository; whether "
        "C2 covers the p and lambda_0 second derivatives is not established. The p column of J is a rigorous "
        "difference quotient; its distance to dF_coll/dp is bounded by C2 h / 2 only if C2 is a Lipschitz "
        "constant of DF_coll in p on [p - h, p + h] (the analogue of E6 for the collocation map; not established).",
        "MEASURED CONTRADICTION of the paper's sum-form Z: with the paper's operator, the measured "
        "max_j ||A_S (J_coll - J_true) e_j||_1 is 0.072 (panel 0, k = 64), so the measured Z0 is about 0.078, "
        "not 0.0157, and Z0 + Z1 is about 0.817 > 0.755. The Lean column-max form max(Z0, Z1) is about 0.739 "
        "and still passes. The paper's Theorem 3.2 states Z0 <= 0.01567 and Z <= 0.754494 in sum form.",
        "Arb-to-mpmath conversions are exact (no rounding); pads and M radii are outward. The interval "
        "arithmetic after conversion is mpmath iv at 60 digits.",
        "V_min is a rigorous lower bound for the interpolant p_V; the exact V differs by the u interpolation error.",
        "Not formalised: that a zero of F is a self-similar profile; the parameter enclosures; the alpha-box theorem.",
    ]
    out = {
        "mission": "alpha = 1/4 Part-I NK: rebuilt certifier (rigorous nodal M, rigorous step remainders)",
        "tier": "partial: rigorous for the corrected collocation map; see gaps",
        "verdict": verdict,
        "claims": claims,
        "gaps": gaps,
        "rigorous": [
            "M (u at every collocation node): Arb enclosures (exact polynomial quadrature on finite panels, "
            "acb.integral with an explicit end bound on the far panel), relative width <= 8e-30",
            "the step integrals of the collocation map: composite Gauss-Legendre plus Trefethen Thm 19.3 "
            "remainders from Arb box evaluations; far p-hat term in closed form",
            "F_coll(zbar') and J_coll(zbar') boxes for the coefficient and lambda_0 columns; Z0_fin given the J "
            "boxes (the p column is conditional, see gaps); A_S is a chosen matrix, used exactly as stored",
            "Q1-Q5 checked exactly from certs/a025_part1_finite_data.json.gz by scripts/check_q1_q4_a025.py "
            "(this checks the algebra; whether the boxes enclose the paper's operator is the OPERATOR gap)",
        ],
        "alpha": "1/4",
        "edges_frac": seed["edges_frac"], "N_list": seed["N_list"], "pin_panel": seed["pin_panel"],
        "c_pin_frac": seed["c_pin_frac"],
        "centre": {"p_str": seed["p_str"], "lam0_str": seed["lam0_str"],
                   "file": "scripts/a025_centre_corrected.json", "sha256": sha(args.centre)},
        "M_builds": {k: {"p_str": d["p_str"], "prec": d["prec"], "tol_bits": d["tol_bits"],
                         "max_rel_width": d["meta"]["max_rel_width"], "sha256": sha(path)}
                     for k, d, path in (("p", d0, args.M), ("p+h", dp, args.Mp), ("p-h", dm, args.Mm))},
        "h_p": args.h,
        "bounds": {
            "Y_fin": {**pk(Y_fin), "label": "rigorous (collocation map)"},
            "Y_tail": {**pk(Y_tail), "label": "estimate", "by_panel": [hi(v) for v in Yt]},
            "Y": {"hi": float(Y), "label": "estimate (Y_tail)"},
            "Z0_fin": {**pk(Z0_fin), "label": "rigorous (collocation J); p column conditional on E6"},
            "leak": {**pk(leak), "label": "estimate", "p_column": hi(leaks[n]), "lam0_column": hi(leaks[n + 1]),
                     "max_coefficient_column": max(hi(v) for v in leaks[:n])},
            "Z0": {"hi": float(Z0)},
            "Z1": {"hi": float(Z1), "label": "estimate (2.0.x continuum analysis)",
                   "by_panel": [hi(b["total"]) for b in Z1_breakdown]},
            "Z_lean_max": float(Z_lean), "Z_paper_sum": float(Z_paper),
            "C2": {**pk(C2), "label": "estimate (envelope constants 20, 60, M_inf*1.1)"},
            "a_colsum_A": pk(a_bound),
            "Z2_lean": pk(Z2_lean), "Z2_paper": pk(Z2_paper),
            "p_column_fd_error_C2h_over_2": pk(fd_err),
        },
        "V_min_by_panel_rigorous_interpolant": [lo(v) for v in info["V_min_by_panel"]],
        "radii": win,
        "measured_true_operator": measured,
        "finite_data": {"file": "certs/" + Path(args.data_out).name, "sha256": sha(args.data_out),
                        "checker": "scripts/check_q1_q4_a025.py"},
        "source_hashes": {f: sha(REPO / "scripts" / f) for f in (
            "certify_part1_pointwise_a025.py", "certify_part1_rigorous_driver.py",
            "collocation_rigorous_a025.py", "rigorous_kernels_a025.py", "rigorous_steps_a025.py",
            "newton_corrected_a025.py")},
        "elapsed_sec": time.time() - t0,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} and {args.data_out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
