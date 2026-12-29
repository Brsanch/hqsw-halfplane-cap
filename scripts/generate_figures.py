#!/usr/bin/env python3
"""Generate both publication PDF figures directly from the authenticated certificates in certs/."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
CERTS = REPO / "certs"
FIG_DIR = REPO / "paper/figures"


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)


def fmt_directed(val: float, places: int = 3, upward: bool = True, sci: bool = False) -> str:
    """Exact directed decimal formatter from Fraction(val): never understates uppers or overstates lowers."""
    q = Fraction(val)
    if not sci:
        scale = 10 ** places
        scaled = q * scale
        k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
        sign = "-" if k < 0 else ""
        ak = abs(k)
        whole, frac = divmod(ak, scale)
        return f"{sign}{whole}.{frac:0{places}d}" if places > 0 else f"{sign}{whole}"
    exp = math.floor(math.log10(float(q)))
    while q >= Fraction(10) ** (exp + 1):
        exp += 1
    while q < Fraction(10) ** exp:
        exp -= 1
    scale = 10 ** places
    scaled = q * (10 ** (places - exp)) if places >= exp else q / (10 ** (exp - places))
    k = -((-scaled.numerator) // scaled.denominator) if upward else (scaled.numerator // scaled.denominator)
    if k >= 10 * scale:
        k //= 10
        exp += 1
    whole, frac = divmod(k, scale)
    return f"{whole}.{frac:0{places}d}e{exp:+d}" if places > 0 else f"{whole}e{exp:+d}"


def fmt_upper(val: float, decimals: int = 3) -> str:
    if val >= 0.01:
        return fmt_directed(val, decimals, upward=True, sci=False)
    return fmt_directed(val, 1, upward=True, sci=True)


def make_fig1(t1: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)

    # Panel (a): Revised cross-term vs. additive weighted exterior bound on the solution ball
    radii = [12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30]
    add_vals = [t1["exterior_ball_radii_primary"][str(r)][1] for r in radii]
    rev_vals = [t1["exterior_ball_radii_primary"][str(r)][3] for r in radii]

    ax1.plot(radii, add_vals, "o--", color="#B22222", linewidth=1.8, markersize=5, label="Additive estimate (fails at $R=20$)")
    ax1.plot(radii, rev_vals, "s-", color="#1B4F72", linewidth=2.0, markersize=5.5, label="Revised cross-term + $P_0$ estimate")
    ax1.axhline(0.95, color="#2E7D32", linestyle=":", linewidth=1.4, label="Primary threshold ($0.95$)")
    ax1.axhline(1.00, color="#555555", linestyle="-.", linewidth=1.0, label="Contraction barrier ($1.00$)")
    ax1.axvline(19, color="#1B4F72", linestyle=":", alpha=0.55, linewidth=1.1)
    r19_lbl = fmt_directed(rev_vals[radii.index(19)], 4, upward=True)
    r20_add_ub_lbl = fmt_directed(add_vals[radii.index(20)], 4, upward=True)
    r20_add_lb_lbl = fmt_directed(t1["exterior_additive_obstruction_lower_R20"], 4, upward=False)
    ax1.annotate(
        f"$R=19$: $\\leq {r19_lbl} < 0.95$",
        xy=(19, rev_vals[radii.index(19)]),
        xytext=(12.2, 0.62),
        fontsize=8.3,
        color="#1B4F72",
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.95),
    )
    ax1.annotate(
        f"$R=20$: $\\leq {r20_add_ub_lbl}$ (lb $\\geq {r20_add_lb_lbl}$)",
        xy=(20, add_vals[radii.index(20)]),
        xytext=(20.6, 1.63),
        fontsize=7.9,
        color="#B22222",
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=0.9),
    )
    ax1.set_xlabel("Shifted exterior radius $R = |z + 7/200|$")
    ax1.set_ylabel("Weighted exterior bound $\\Phi_W(R)$")
    ax1.set_title("(a) Outer Half-Plane Contraction on Solution Ball", fontsize=10.5)
    ax1.set_xlim(11.5, 30.8)
    ax1.set_ylim(0.50, 2.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
    style_axes(ax1)

    # Panel (b): Peak Woodbury small-matrix relative error q across all five contour families
    keys = ["count", "energy", "zero", "one", "outside"]
    labels = ["Count line\n$[0, 80]$", "Energy line\n$[0, 100]$", "Circle $\\Gamma_0$\n($0.02, 0.05$)", "Circle $\\Gamma_1$\n($1, 0.35$)", "Outside\n($R{=}19$ / $60$)"]
    p_vals = [t1["systems"]["primary"]["woodbury"]["peak_q"][k] for k in keys]
    a_vals = [t1["systems"]["auxiliary"]["woodbury"]["peak_q"][k] for k in keys]

    x = np.arange(len(keys))
    w = 0.34
    dx = 0.19
    b1 = ax2.bar(x - dx, p_vals, width=w, color="#1B4F72", label="Primary deflation ($R_{\\mathrm{out}}=19$)")
    b2 = ax2.bar(x + dx, a_vals, width=w, color="#D48806", label="Auxiliary (IIIa) deflation ($R_{\\mathrm{out}}=60$)")
    ax2.axhline(0.70, color="#B22222", linestyle="--", linewidth=1.3, label="Woodbury threshold ($q < 0.70$)")
    ax2.set_yscale("log")
    ax2.set_ylim(5e-6, 3.0)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        txt = fmt_upper(h, 3)
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.22,
            txt,
            ha="center",
            va="bottom",
            fontsize=6.7,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylabel("Peak small-matrix error $q = \\|B\\|_F$ (log scale)")
    ax2.set_title("(b) Dual-System Undeflated Woodbury Margins", fontsize=10.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)
    style_axes(ax2)

    fig.savefig(FIG_DIR / "fig1_exterior_and_woodbury.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(t2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)

    widths = [2, 4, 8, 16, 24]
    counts = [t2["width_histogram"][str(k)] for k in widths]
    x = np.arange(len(widths))
    bars = ax1.bar(x, counts, width=0.58, color="#2471A3", edgecolor="#154360", linewidth=0.8)
    for bar, k, c in zip(bars, widths, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            c + 26,
            f"{c}\n({k * c:,} edges)",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$K = {k}$" for k in widths], fontsize=9.0)
    ax1.set_ylabel("Certified interior spans")
    ax1.set_ylim(0, 1400)
    ax1.set_title("(a) Track 2 Adaptive Span Widths on $[2, 24048]$", fontsize=10.5)
    ax1.text(
        0.03, 0.72,
        "1,538 spans · 0 failed splits\n24,046 interior + 18 boundary\n= 24,064 edges · 1,548 LU sites",
        transform=ax1.transAxes,
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#BDC3C7"),
    )
    style_axes(ax1)

    guards_order = [
        ("relative", "Small rel. ($<0.70$)", 0.70),
        ("d", "Comp. $d$ ($<0.90$)", 0.90),
        ("rho", "Schur $\\rho$ ($<0.95$)", 0.95),
        ("turn", "Turn ($<\\pi - 0.1$)", math.pi - 0.1),
        ("contraction", "Blend $q_b$ ($<0.65$)", 0.65),
        ("taylor_mass", "Taylor mass ($<0.75$)", 0.75),
        ("screen", "Det. screen ($<10^{-3}$)", 0.001),
        ("kato", "Kato ($<0.25$)", 0.25),
        ("perturbation", "Perturb. ($<0.25$)", 0.25),
    ]
    y = np.arange(len(guards_order))
    ratios = [t2["max_guards"][k] / lim for k, _, lim in guards_order]
    labels = [lbl for _, lbl, _ in guards_order]
    colors = ["#1F618D" if r > 0.2 else "#2E86C1" for r in ratios]

    hb = ax2.barh(y, ratios, height=0.62, color=colors, edgecolor="#154360", linewidth=0.7)
    ax2.axvline(1.0, color="#B22222", linestyle="--", linewidth=1.3, label="Limit ($1.00$)")
    for bar, r, (k, _, _) in zip(hb, ratios, guards_order):
        raw = t2["max_guards"][k]
        pct_s = f"{fmt_directed(r * 100.0, 1 if r >= 0.05 else 2, upward=True)}%"
        txt = f"{pct_s} ({fmt_upper(raw, 3)})"
        if r > 0.55:
            ax2.text(
                r - 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="right",
                color="white",
                fontweight="bold",
                fontsize=7.4,
            )
        else:
            ax2.text(
                r + 0.018,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                color="#1A1A1A",
                fontsize=7.4,
            )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Worst-case fraction of frozen threshold")
    ax2.set_title("(b) Track 2 Guard Margins Across 24,046 Interior Edges", fontsize=10.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)
    style_axes(ax2)

    fig.savefig(FIG_DIR / "fig2_track2_vertical_crosscheck.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t1 = json.loads((CERTS / "track1_continuum_dual_cert.json").read_text(encoding="utf-8"))
    t2 = json.loads((CERTS / "track2_primary_vertical_sweep_summary.json").read_text(encoding="utf-8"))
    make_fig1(t1)
    make_fig2(t2)
    print("Generated 2 publication figures in", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
