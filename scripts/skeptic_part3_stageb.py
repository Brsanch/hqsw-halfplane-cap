"""Check the proposed Part III closure against the two archived projections.

No producer imports. Bounds are compared as rationals, using the actual
archived energy constants and squared inequalities for square roots.
"""

from fractions import Fraction as Q
import hashlib
import json
from spectral_scope import require_scope
from pathlib import Path

CERTS = Path(__file__).resolve().parents[1] / "certs"


def check(condition, label):
    if not condition:
        raise ValueError(label)


def replay(stage, witness):
    require_scope(stage)
    require_scope(witness)
    check("conditional_on" not in witness, "unexpected legacy assumption")
    check(stage["beta"] == "0.03", "Lyapunov shift")
    lo = Q(stage["energy"]["c_P_lb"])
    hi = Q(stage["energy"]["C_P_ub"])
    psi = sum(Q(row["projection_ub"]) for row in stage["projections"])
    check(0 < lo < hi and 36 * lo >= 1 and hi <= 254**2 and 2 <= psi <= 42, "linear input")
    c = witness["closure"]
    u = witness["coupling"]
    init, radius, boot, k = (Q(c[key]) for key in ("delta_init", "r_a", "delta_boot", "kappa"))
    check(
        (init, radius, boot, k) == tuple(map(Q, ("3e-29", "1e-26", "1e-23", "1e-26"))),
        "theorem parameters",
    )
    gap, cross = Q(u["effective_gap_lb"]), u["linear_cross_ub"]
    check(Q(witness["profile"]["D3_ub"]) <= -gap - Q(".001") and gap <= Q(".024"), "D3")
    check(cross >= 10**11 and k * cross**2 <= 2 * gap - Q(".045"), "linear square")
    scale = c["S"]
    check(scale > 6 and k * (scale - 6) ** 2 >= 1, "norm conversion")
    h = boot * scale
    e = witness["evolution"]
    check(e["analytic_proof"] == "Proposition 5.5 (manuscript)", "analytic proof scope")
    b = Q(e["weight"])
    check(b == Q("1.24"), "Sobolev weight")
    check(0 < Q(e["tail_margin"]) <= b - 1, "far kernel")
    check(0 < Q(e["origin_margin"]) <= 1 + (Q(".5") - b), "odd kernel")
    threshold = Q(e["H_threshold"])
    check(threshold == Q("0.0001"), "local neighborhood")
    check(504 * threshold <= Q(e["local_inverse_perturbation_ub"]) < Q(".5"), "local inverse")
    check(0 < Q(e["continuation_gap_lb"]) <= threshold - h, "continuation gap")
    inv = Q(c["inverse_perturbation_ub"])
    check(12 * psi * h <= inv < Q("1e-7"), "modulation inverse")
    rate = c["C_mod"]
    n = u["quadratic_ub"]
    check(n >= 150 and rate > 0 and (rate * (1 - inv)) ** 2 >= 32 * (psi * n) ** 2, "rates")
    residual = (1 + psi) * (n + 3 * rate * h)
    third = u["cubic_unmodulated_ub"]
    check(third >= 2000, "unmodulated pairing")
    third += rate * (4 * 10**9 + 7 * h)
    # Divide out 2 A H sqrt(V). The remaining bound must dominate
    # sqrt(hi) residual + sqrt(k) third.
    budget = Q(c["C_cubic"], 12 * scale) - third * Q("1e-13")
    check(budget > 0 and budget**2 >= hi * residual**2, "energy forcing")
    check(Q(".0129") <= Q(c["margin_lb"]) <= Q(".015") - boot * c["C_cubic"], "margin")
    check(
        6 * rate * scale * boot**2 <= Q(".03") * Q(c["integrated_rates_ub"]) < Q("6e-28"), "clock"
    )
    lip = Q(c["contraction_ub"])
    check(4 * (4 * psi * init + 10**12 * radius) <= lip <= Q("5e-14"), "Newton contraction")
    check(lip + 4 * psi * init / radius <= Q(c["image_ratio_ub"]) < Q(".505"), "Newton ball")
    start = Q(c["initial_energy_sqrt_ratio_ub"])
    left = boot * start - Q("1e-13") * (2 * init + 10**10 * radius)
    right = (1 + psi) * (2 * init + 10**12 * radius**2 / 2)
    check(start <= Q(".066") and left > 0 and left**2 >= hi * right**2, "initial energy")


if __name__ == "__main__":
    raw = (CERTS / "part2_stageb_energy.json").read_bytes()
    proof = json.loads((CERTS / "part3_stageb.json").read_bytes())
    check(
        proof["input_sha256"]["part2_stageb_energy.json"] == hashlib.sha256(raw).hexdigest(),
        "energy provenance",
    )
    replay(json.loads(raw), proof)
    print("[CONDITIONAL PASS] Degree-24 nonlinear inequalities and continuation gap checked.")
