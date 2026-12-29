#!/usr/bin/env python3
"""
HQSW Option P1-B Part-IIIb — Conditional Nonlinear Dynamic-Rescaling Blowup
Closure & Quantitative 2D IFT at alpha = 1/4, beta_w = 31/25, wired directly
to the Track-1 dual-system whole-line Woodbury continuum bundle (zero legacy
float64 smooth-kernel grid auxiliaries).

Consumes (all pinned by exact SHA-256):
  - certs/upstream/a025_multipanel_cap.json          (repaired 5-panel Part-I ball: z_bar_exact, r_lo = 5.9e-15)
  - certs/upstream/step1_multipanel_newton50.json    (panel layout & SHA-256 provenance only)
  - certs/upstream/continuum-morse0.json             (Track-1 unified dual-system continuum bundle)
  - certs/upstream/track1_continuum_dual_cert.json   (pinned Track-1 contour/exterior/vertical/Woodbury summary)

Explicit conditional scope (preserved in certificate metadata and status):
  - Upstream continuum bundle flags (`conditional=True`, `complete=False`,
    `official=False`, `open=[8, 4, 1]`, `producer_state="unresolved"`) are
    preserved verbatim. The `[8, 4, 1]` declarations belong to frozen legacy
    Stage-B/IIIa scripts superseded mathematically on the continuum by Track 1.
  - Nonlinear closure is conditional on:
      (1) Part-I discretization-to-continuum hypotheses (E1)-(E6),
      (2) Track-1 analytical/operator-domain lemmas including exact-profile
          symmetry-mode domain membership and eigenvalue identification
          (eta_1 = T*Theta - l*x*Theta', eta_0 = x*Theta' - 0.5*Theta,
          h_j = w_2^{1/2} eta_j'' in Dom(L_u^*) = H^1(R), L_u^* h_1 = h_1,
          L_u^* h_0 = 0), which together with Track-1 ball-uniform [2, 1, 1]
          counts on B_{r_ref}(z_join) supset B_{r_lo}(z_bar) implies exact
          solution-space Riesz biorthogonality <psi_j^*, e_hat_k> = delta_{jk}
          (rho_mod_residual = 0),
      (3) Weighted-H^4_w local well-posedness and H^3_w => H^4_w continuation
          (Hypothesis 2),
      (4) Directed-interval C++/MPFR/binary64 Track-1 TCB and pure 50/60-dps
          mpmath.iv arithmetic.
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
import tempfile
import time
from typing import Any

for _env_k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

if not __debug__:
    raise RuntimeError("certify_part3_track1_nonlinear_blowup.py must run without Python -O")

from mpmath import iv, mp

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
UPSTREAM_DIR = REPO_ROOT / "certs" / "upstream"
CERT_DIR = REPO_ROOT / "certs"
sys.path.insert(0, str(SCRIPTS_DIR))

from hqsw_interval import encode, hi, lo
import p1b_inputs as roots
from p1b_inputs import require
from part3_c4_ball_5panel_iv import (
    K_mellin_iv,
    _gamma_iv_exact,
    _iv_lb_min,
    _iv_ub_max,
    certify_profile_c4_and_d3_5panel_iv,
)

EXPECTED_CONTINUUM_BUNDLE_SHA = "500ff78f5e8dc7534c4ec3c487040ec25f9b34f08655c330631833020f4011fc"
EXPECTED_DUAL_CERT_SHA = "34088bfedbee0e9a66ca997de5331dc9367238e8e3042f201be126c77d6d0ff0"
EXPECTED_REFERENCE_SHA = "4eaa6743b621377c4023113a93f73e8e3d2975b4331c636ce586b67959902219"
EXPECTED_PRIMARY_DEFLATION_SHA = "0cd42e3dd58fcf2ddb49d815b1661bb4f295c134666e9e3dea03a6c3c43c8de9"
EXPECTED_AUXILIARY_DEFLATION_SHA = "cf4456581594b0bb519332b3e3665f0c7443a9b1201a14ea644b871986065b56"

PRODUCER_FILES = (
    "a025_center.py",
    "hqsw_interval.py",
    "p1b_inputs.py",
    "part3_c4_ball_5panel_iv.py",
    "certify_part3_track1_nonlinear_blowup.py",
)

CONDITIONAL_PREMISES = [
    "Part-I discretization-to-continuum hypotheses (E1)-(E6) and C^4 profile regularity (Hypothesis 1): lifting the five-panel Q1-Q5 fixed-point ball B_{5.9e-15}(z_bar) to an odd positive classical solution Theta* in C^4([0,inf)) with Theta*(0)=Theta*''(0+)=Theta*^(4)(0+)=0, Theta*'(0)=1, bounded origin quotients Theta*''/x and Theta*^(4)/x on (0, 1/20], and algebraic tail decay |Theta*^(k)(x)| = O(x^{1-p*-k}) for 0 <= k <= 4.",
    "Track-1 analytical/operator-domain lemmas including exact-profile symmetry-mode domain membership and eigenvalue identification (h_1 = w_2^{1/2} eta_1'', h_0 = w_2^{1/2} eta_0'' in Dom(L_u^*) = H^1(R) with L_u^* h_1 = h_1, L_u^* h_0 = 0), yielding exact solution-space Riesz biorthogonality <psi_j^*, e_hat_k> = delta_{jk} on B_{r_lo}(z_bar) subset B_{r_ref}(z_join).",
    "Weighted-H^4_w local well-posedness, energy-differentiation regularity, and H^3_w => H^4_w continuation for the odd dynamic-rescaling PDE (Hypothesis 2).",
    "Directed-interval C++/MPFR and binary64 Track-1 upstream verification TCB (including the C^3-joined reference trace construction, exterior composite bounds, 64-dim surrogate homotopy, primary zero-producer-import spatial-Gram/172-vector audit, and pinned pointwise spatial residuals in the full upstream replay archive) plus pure 50/60-digit mpmath.iv arithmetic.",
]


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _pack_iv(x_iv: iv.mpf) -> dict[str, Any]:
    return {
        "lo": lo(x_iv),
        "hi": hi(x_iv),
        "exact_iv": list(encode(x_iv)),
    }


def _require_strict_int(val: Any, label: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{label} must be an exact int, got {type(val).__name__}: {val!r}")
    return val


def _require_finite_float(val: Any, label: str, positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{label} must be a real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite")
    if positive and f <= 0.0:
        raise ValueError(f"{label} must be strictly positive, got {f}")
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
    if q <= 0:
        raise ValueError(f"scientific directed formatter requires q > 0, got {q}")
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


def _derive_unique_integer(lo_f: Fraction, hi_f: Fraction, label: str) -> int:
    require(lo_f <= hi_f, f"{label}: inverted interval")
    n_lo = math.ceil(lo_f)
    n_hi = math.floor(hi_f)
    require(n_lo == n_hi, f"{label}: interval [{float(lo_f)}, {float(hi_f)}] does not isolate a unique integer")
    return n_lo


def load_and_validate_track1_inputs(upstream_dir: Path) -> dict[str, Any]:
    """Authenticate and cross-validate all pinned upstream Part-I and Track-1 certificates."""
    cap_raw = (upstream_dir / "a025_multipanel_cap.json").read_bytes()
    seed_raw = (upstream_dir / "step1_multipanel_newton50.json").read_bytes()
    bundle_raw = (upstream_dir / "continuum-morse0.json").read_bytes()
    dual_raw = (upstream_dir / "track1_continuum_dual_cert.json").read_bytes()

    cap, seed, p1_hashes = roots.verify_pair(cap_raw, seed_raw)
    bundle_sha = _sha256_bytes(bundle_raw)
    dual_sha = _sha256_bytes(dual_raw)
    require(bundle_sha == EXPECTED_CONTINUUM_BUNDLE_SHA, f"continuum-morse0.json SHA mismatch: {bundle_sha}")
    require(dual_sha == EXPECTED_DUAL_CERT_SHA, f"track1_continuum_dual_cert.json SHA mismatch: {dual_sha}")

    bundle = roots.record(bundle_raw)
    dual = roots.record(dual_raw)

    require(bundle.get("schema") == "HQSW/private/continuum-morse0-bundle/1", "bad continuum bundle schema")
    require(bundle.get("skeptic_replayed") is True, "continuum bundle skeptic_replayed != True")
    audit = bundle["audit"]
    require(audit.get("schema") == "HQSW/private/continuum-dual-audit/1", "bad continuum audit schema")
    require(audit.get("track1_dual_closed") is True, "track1_dual_closed != True")
    require(audit.get("skeptic_replayed") is True, "audit skeptic_replayed != True")
    require(audit.get("part1_witness") == "Q1_Q5_EXACT_RATIONAL_PASS", "part1_witness != Q1_Q5_EXACT_RATIONAL_PASS")
    require(audit.get("reference_sha") == EXPECTED_REFERENCE_SHA, "audit reference_sha mismatch")
    require(_require_strict_int(audit.get("self_attacks_rejected"), "self_attacks_rejected") == 39, "self_attacks != 39")
    require(audit.get("audit_scope") == "gram_bernstein_interpolation_and_row_summary_exact_rational", "bad audit_scope")
    require(
        audit.get("spatial_certification") == "wood_paths_exact_rational_gram__wood_model_residuals_pinned_producer",
        "bad spatial_certification",
    )
    require(audit["deflations"]["primary"] == EXPECTED_PRIMARY_DEFLATION_SHA, "primary deflation SHA mismatch")
    require(audit["deflations"]["IIIa"] == EXPECTED_AUXILIARY_DEFLATION_SHA, "IIIa deflation SHA mismatch")

    upstream_status = {
        "conditional": bool(bundle["conditional"]),
        "complete": bool(bundle["complete"]),
        "official": bool(bundle["official"]),
        "open_legacy_obligations": list(bundle["open"]),
        "legacy_refusals": list(audit["legacy_refusals"]),
        "producer_state": str(audit["producer_state"]),
        "audit_scope": str(audit["audit_scope"]),
        "spatial_certification": str(audit["spatial_certification"]),
    }

    # Cross-bind pinned track1_continuum_dual_cert.json to continuum-morse0.json
    require(dual.get("schema") == "HQSW/linear-spectral-preprint/track1-continuum-dual/1", "bad dual cert schema")
    require(dual.get("source_bundle_sha256") == bundle_sha, "dual cert source_bundle_sha256 mismatch")
    require(dual["upstream_provenance"]["continuum_morse0_sha256"] == bundle_sha, "dual provenance bundle SHA mismatch")
    require(dual["upstream_provenance"]["track1_stage_digests"] == bundle["track1_stage_digests"], "stage digests mismatch")
    require(dual.get("reference_joined_sha256") == EXPECTED_REFERENCE_SHA, "dual reference SHA mismatch")
    require(dual.get("weight_exponent_frac") == [31, 25], "weight_exponent_frac != [31, 25]")
    require(dual.get("spectral_gap_frac") == [7, 200], "spectral_gap_frac != [7, 200]")
    require(dual.get("lyapunov_shift_frac") == [3, 100], "lyapunov_shift_frac != [3, 100]")

    # Verify exact ball inclusion B_{r_lo}(z_bar) subset B_{r_ref}(z_join)
    bi = dual["ball_inclusion"]
    require(bi.get("reference_sha256") == EXPECTED_REFERENCE_SHA, "ball_inclusion reference_sha mismatch")
    r_lo_exact = Fraction(*cap["lean_rationals"]["r_lo"])
    r_hi_exact = Fraction(*cap["lean_rationals"]["r_hi"])
    r_lo_ub_f = Fraction(_require_finite_float(bi["r_lo_ub"], "ball_inclusion.r_lo_ub", positive=True))
    delta_join_f = Fraction(_require_finite_float(bi["delta_join_l1_ub"], "ball_inclusion.delta_join_l1_ub", positive=True))
    r_ref_ub_f = Fraction(_require_finite_float(bi["r_ref_ub"], "ball_inclusion.r_ref_ub", positive=True))
    require(r_lo_ub_f >= r_lo_exact, "ball_inclusion r_lo_ub < exact r_lo")
    require(r_ref_ub_f >= r_lo_ub_f + delta_join_f, "ball_inclusion r_ref_ub < r_lo_ub + delta_join_l1_ub")
    require(r_ref_ub_f < r_hi_exact, "ball_inclusion r_ref_ub >= uniqueness radius r_hi")

    # Verify exact Track-1 nonlocal and deflated operator bounds ||K_nl^*|| < 7.782, ||K_d^*|| < 4.091
    kb = dual["kernel_operator_bounds"]
    nonlocal_B = Fraction(_require_finite_float(kb["contour_nonlocalB_ub"], "contour_nonlocalB_ub", positive=True))
    K0_ub = Fraction(_require_finite_float(kb["contour_K0_ub"], "contour_K0_ub", positive=True))
    B0_ub = Fraction(_require_finite_float(kb["contour_B0_ub"], "contour_B0_ub", positive=True))
    omissions = Fraction(_require_finite_float(kb["omissions_ub"], "omissions_ub", positive=True))
    delta_K = Fraction(_require_finite_float(kb["exterior_delta_K_op_ub"], "exterior_delta_K_op_ub", positive=True))
    require(kb["nonlocal_K_nl_cap_frac"] == [7782, 1000], "nonlocal_K_nl_cap_frac != [7782, 1000]")
    require(kb["deflated_K_d_cap_frac"] == [4091, 1000], "deflated_K_d_cap_frac != [4091, 1000]")
    K_nl_exact_sum = nonlocal_B + K0_ub + omissions + delta_K
    K_d_exact_sum = B0_ub + K0_ub + omissions + delta_K
    K_nl_cap_frac = Fraction(7782, 1000)
    K_d_cap_frac = Fraction(4091, 1000)
    require(Fraction(0) < K_nl_exact_sum < K_nl_cap_frac, f"K_nl sum {float(K_nl_exact_sum)} >= 7.782")
    require(Fraction(0) < K_d_exact_sum < K_d_cap_frac, f"K_d sum {float(K_d_exact_sum)} >= 4.091")

    sys_inputs: dict[str, dict[str, Any]] = {}
    for sys_name, audit_key, exp_defl in (
        ("primary", "primary", EXPECTED_PRIMARY_DEFLATION_SHA),
        ("auxiliary", "IIIa", EXPECTED_AUXILIARY_DEFLATION_SHA),
    ):
        a_sys = audit[audit_key]
        d_sys = dual["systems"][sys_name]
        require(d_sys["deflation_sha256"] == exp_defl, f"{sys_name}: deflation SHA mismatch")

        w_iv = audit["deflated_ccw"][audit_key]
        require(w_iv == d_sys["deflated_winding_ccw_interval"], f"{sys_name}: deflated_ccw mismatch")
        w_lo = Fraction(_require_finite_float(w_iv[0], f"{sys_name}.deflated_ccw[0]"))
        w_hi = Fraction(_require_finite_float(w_iv[1], f"{sys_name}.deflated_ccw[1]"))
        require(w_hi - w_lo < Fraction(1, 1000), f"{sys_name}: deflated winding interval too wide")
        defl_wind = _derive_unique_integer(w_lo, w_hi, f"{sys_name}.deflated_winding")
        require(defl_wind == 0, f"{sys_name}: nonzero deflated winding {defl_wind}")

        counts = a_sys["conditional_windings"]
        require(isinstance(counts, list) and len(counts) == 3, f"{sys_name}: bad conditional_windings")
        n_half, n_one, n_zero = (_require_strict_int(c, f"{sys_name}.count[{i}]") for i, c in enumerate(counts))
        require(n_half == n_one + n_zero == 2 and n_one == 1 and n_zero == 1, f"{sys_name}: counts != [2, 1, 1]")
        if sys_name == "primary":
            require(a_sys["outer_r19_windings"] == [2, 1, 1], "primary outer_r19_windings != [2, 1, 1]")
            require(_require_strict_int(a_sys["vectors_authenticated"], "vectors_authenticated") == 172, "vectors != 172")
            require(_require_strict_int(a_sys["direct_vector_rows_checked"], "direct_vector_rows") == 28, "direct_rows != 28")
            require(a_sys["analytic_gram_checked"] is True and a_sys["bernstein_exact_proved"] is True, "gram/bernstein false")

        peaks = a_sys["peak"]
        require(peaks == d_sys["woodbury"]["peak_q"], f"{sys_name}: peak_q mismatch")
        for pk_name in ("count", "energy", "one", "zero", "outside"):
            qv = Fraction(_require_finite_float(peaks[pk_name], f"{sys_name}.peak.{pk_name}", positive=True))
            require(qv < Fraction(7, 10), f"{sys_name}: peak.{pk_name} >= 0.70")

        projs = a_sys["projections"]
        require(projs == d_sys["woodbury"]["projections"], f"{sys_name}: projections mismatch")
        p1_f = _require_finite_float(projs[0], f"{sys_name}.P1", positive=True)
        p0_f = _require_finite_float(projs[1], f"{sys_name}.P0", positive=True)
        ps_f = _require_finite_float(a_sys["stable"], f"{sys_name}.stable", positive=True)
        require(ps_f == d_sys["woodbury"]["stable_projection_upper"], f"{sys_name}: stable projection mismatch")
        require(Fraction(ps_f) >= Fraction(1) + Fraction(p1_f) + Fraction(p0_f), f"{sys_name}: stable < 1 + P1 + P0")

        e_lo_f = _require_finite_float(a_sys["energy_lower"], f"{sys_name}.energy_lower", positive=True)
        e_hi_f = _require_finite_float(a_sys["energy_upper"], f"{sys_name}.energy_upper", positive=True)
        require(e_lo_f == d_sys["woodbury"]["energy_lower"], f"{sys_name}: energy_lower mismatch")
        require(e_hi_f == d_sys["woodbury"]["energy_upper"], f"{sys_name}: energy_upper mismatch")
        kato_f = _require_finite_float(d_sys["kato_ball_transfer_upper"], f"{sys_name}.kato_ball_transfer_upper", positive=True)
        require(Fraction(kato_f) < Fraction(1, 4), f"{sys_name}: kato >= 0.25")
        r_hp_f = _require_finite_float(d_sys["deflated_halfplane_resolvent_upper"], f"{sys_name}.r_hp", positive=True)
        r_cap_f = _require_finite_float(d_sys["deflated_halfplane_cap"], f"{sys_name}.r_cap", positive=True)
        require(Fraction(r_hp_f) < Fraction(r_cap_f), f"{sys_name}: deflated resolvent >= cap")

        psi_sum_exact = Fraction(p1_f) + Fraction(p0_f)
        psi_sum_ub_f = hi(iv.mpf(p1_f) + iv.mpf(p0_f))
        require(Fraction(psi_sum_ub_f) >= psi_sum_exact, f"{sys_name}: psi_sum float rounding failed")

        sys_inputs[sys_name] = {
            "deflation_sha256": exp_defl,
            "deflated_winding": defl_wind,
            "n_unstable_modes": n_half,
            "gamma1_winding": n_one,
            "gamma0_winding": n_zero,
            "psi1_riesz_ub": p1_f,
            "psi0_riesz_ub": p0_f,
            "psi_sum_riesz_ub": psi_sum_ub_f,
            "P_s_norm_ub": ps_f,
            "C_P_ub": e_hi_f,
            "track1_c_P_lb": e_lo_f,
            "K_nl_op_ub_exact_frac": [7782, 1000],
            "K_nl_op_ub": 7.782,
            "kato_ball_transfer_upper": kato_f,
            "deflated_halfplane_resolvent_upper": r_hp_f,
            "deflated_halfplane_cap": r_cap_f,
            "peak_q_max": max(float(peaks[k]) for k in ("count", "energy", "one", "zero", "outside")),
            "beta_lyap_frac": [3, 100],
            "beta_w_frac": [31, 25],
            "gamma_sep_frac": [7, 200],
        }

    hashes = {
        **p1_hashes,
        "continuum-morse0.json": bundle_sha,
        "track1_continuum_dual_cert.json": dual_sha,
        **{fn: _sha256_bytes((SCRIPTS_DIR / fn).read_bytes()) for fn in PRODUCER_FILES},
    }
    return {
        "cap": cap,
        "seed": seed,
        "bundle": bundle,
        "dual": dual,
        "upstream_status": upstream_status,
        "systems": sys_inputs,
        "ball_inclusion": {
            "r_lo_exact_frac": list(cap["lean_rationals"]["r_lo"]),
            "r_hi_exact_frac": list(cap["lean_rationals"]["r_hi"]),
            "r_lo_ub": bi["r_lo_ub"],
            "delta_join_l1_ub": bi["delta_join_l1_ub"],
            "r_ref_ub": bi["r_ref_ub"],
            "reference_joined_sha256": EXPECTED_REFERENCE_SHA,
        },
        "kernel_bounds": {
            "contour_nonlocalB_ub": kb["contour_nonlocalB_ub"],
            "contour_K0_ub": kb["contour_K0_ub"],
            "contour_B0_ub": kb["contour_B0_ub"],
            "omissions_ub": kb["omissions_ub"],
            "exterior_delta_K_op_ub": kb["exterior_delta_K_op_ub"],
            "K_nl_exact_sum_ub": hi(iv.mpf(K_nl_exact_sum.numerator) / iv.mpf(K_nl_exact_sum.denominator)),
            "K_nl_cap_frac": [7782, 1000],
            "K_d_exact_sum_ub": hi(iv.mpf(K_d_exact_sum.numerator) / iv.mpf(K_d_exact_sum.denominator)),
            "K_d_cap_frac": [4091, 1000],
        },
        "input_hashes": hashes,
    }


def compute_u3_ibp_bounds_iv(r0_val: iv.mpf, p_val: iv.mpf, bw: iv.mpf) -> dict[str, iv.mpf]:
    """Exact x-dependent smooth-cutoff IBP decomposition for w_3^{1/2}(x) (1+x^2)^{-p/2} d_x U_2[g](x)."""
    assert lo(p_val) > 0.5 and hi(p_val) <= 1.0
    assert lo(bw) > 1.0 and hi(bw) < 1.5
    assert hi(r0_val * iv.sqrt(iv.mpf(2))) < 0.5, f"r_0={r0_val} overlaps Set B"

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
        "r0": r0_val,
        "p_val": p_val,
        "near_schur": iv.mpf(hi(near_schur)),
        "c_bdry": iv.mpf(hi(c_bdry)),
        "c_setA": iv.mpf(hi(c_setA)),
        "B1_near": iv.mpf(hi(B1_near)),
        "B1_far": iv.mpf(hi(B1_far)),
        "B2_near": iv.mpf(hi(B2_near)),
        "B2_far": iv.mpf(hi(B2_far)),
        "c_setB": iv.mpf(hi(c_setB)),
        "far_h2": iv.mpf(hi(c_bdry + c_setA + c_setB)),
    }


def compute_analytic_nonlinear_constants_iv(c4: dict[str, Any], bw: iv.mpf) -> dict[str, Any]:
    """Compute 60-dps iv Hardy, weighted Sobolev, Mellin-Schur, subcritical IBP, and nonlinear constants."""
    C_hp_eff = c4["C_hp_eff_ball"]
    p_eff = c4["p_eff"]
    s2 = iv.sqrt(iv.mpf(2))

    C_H1 = iv.mpf(2) / (iv.mpf(2) * bw - iv.mpf(1))
    I_bw = iv.sqrt(iv.pi) * _gamma_iv_exact(bw - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(bw))
    C_etap_inf = iv.sqrt(I_bw)
    C_etap_decay = iv.sqrt(iv.mpf(1) / (iv.mpf(2) * bw - iv.mpf(1)))
    C_etap_w = (iv.mpf(2) ** ((bw - iv.mpf("0.5")) / iv.mpf(2))) * _iv_ub_max(C_etap_inf, C_etap_decay)

    s_g = bw + iv.mpf("0.5")
    C_sob = _iv_ub_max(s2 * (iv.mpf("0.5") + iv.mpf("0.5") * s_g), s2 * iv.mpf("0.5"))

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
    C_w1_U2_inf = C_hp_eff * C_sob * _iv_ub_max(s2 * I_riesz_g2, c_far_1 + c_far_2)
    C_etap_w2m1 = (
        C_etap_inf * iv.sqrt(iv.mpf(2) ** (bw - iv.mpf(1)))
        + (iv.mpf(2) ** ((bw - iv.mpf(1)) / iv.mpf(2))) * C_H1
    )

    r0_cut = iv.mpf(3) / iv.mpf(100000)
    ibp_lin = compute_u3_ibp_bounds_iv(r0_cut, p_eff, bw)
    eps_3_cert = iv.mpf(hi(C_hp_eff * c4["sup_th1_p_ub"] * ibp_lin["near_schur"]))
    gamma_3_eff_lb = c4["gamma_3_lb"] - eps_3_cert
    assert lo(gamma_3_eff_lb) > 0.15, f"gamma_3_eff_lb <= 0.15: {gamma_3_eff_lb}"
    C_K33_far_h2 = iv.mpf(hi(C_hp_eff * c4["sup_th1_p_ub"] * ibp_lin["far_h2"]))

    M_U2_hs = iv.sqrt(iv.mpf(8) / ((iv.mpf(2) + iv.mpf(2) * bw) * (iv.mpf(2) ** (iv.mpf(2) + iv.mpf(2) * bw))))
    M_U2_mellin = K_mellin_iv(bw + iv.mpf("1.5"))
    C_U2_L2_p = C_hp_eff * (iv.mpf(2) ** ((bw - iv.mpf("0.75")) / iv.mpf(2))) * (iv.mpf(4) + M_U2_hs + M_U2_mellin)

    a_m = iv.mpf(1) + p_eff - bw
    assert lo(a_m) > 0.5
    norm_L2_bw_mp = iv.sqrt(
        iv.sqrt(iv.pi) * _gamma_iv_exact(a_m - iv.mpf("0.5")) / (iv.mpf(2) * _gamma_iv_exact(a_m))
    )

    C_32_lin = iv.mpf(hi(
        iv.mpf(3) * c4["sup_w1_v2_ub"]
        + c4["sup_w2_v3_ub"] * C_etap_w2m1
        + iv.mpf(3) * c4["sup_th2_p_ub"] * C_U2_L2_p
        + iv.mpf(3) * c4["sup_th3_p_ub"] * norm_L2_bw_mp * C_U1_inf
        + c4["sup_th4_p_ub"] * norm_L2_bw_mp * C_U0_over_x_inf
        + C_K33_far_h2
    ))

    C_N2_max = _iv_ub_max(
        iv.mpf(2) * C_U1_inf + C_w1_U2_inf * C_etap_w2m1,
        C_U0_over_x_inf + C_w1_U2_inf * C_etap_w2m1,
    )

    r0_nl = iv.mpf(1) / iv.mpf(4)
    p_nl = bw - iv.mpf("0.5")
    ibp_nl = compute_u3_ibp_bounds_iv(r0_nl, p_nl, bw)
    C_U3_nl_near = iv.mpf(hi(C_hp_eff * C_etap_w * ibp_nl["near_schur"]))
    C_U3_nl_far = iv.mpf(hi(C_hp_eff * C_etap_w * ibp_nl["far_h2"]))

    return {
        "C_H1": C_H1,
        "C_etap_inf": C_etap_inf,
        "C_etap_decay": C_etap_decay,
        "C_etap_w": C_etap_w,
        "C_sob": C_sob,
        "C_U1_inf": C_U1_inf,
        "C_U0_over_x_inf": C_U0_over_x_inf,
        "C_w1_U2_inf": C_w1_U2_inf,
        "C_etap_w2m1": C_etap_w2m1,
        "r0_cut": r0_cut,
        "ibp_lin": ibp_lin,
        "eps_3_cert": eps_3_cert,
        "gamma_3_eff_lb": gamma_3_eff_lb,
        "C_K33_far_h2": C_K33_far_h2,
        "C_U2_L2_p": C_U2_L2_p,
        "norm_L2_bw_mp": norm_L2_bw_mp,
        "C_32_lin": C_32_lin,
        "C_N2_max": C_N2_max,
        "r0_nl": r0_nl,
        "p_nl": p_nl,
        "ibp_nl": ibp_nl,
        "C_U3_nl_near": C_U3_nl_near,
        "C_U3_nl_far": C_U3_nl_far,
    }


def _close_nonlinear_for_system(
    sys_name: str,
    sys_in: dict[str, Any],
    c4: dict[str, Any],
    nl: dict[str, Any],
    bw: iv.mpf,
) -> dict[str, Any]:
    """Close modulation Jacobian, coercivity, nonlinear bootstrap, and 2D IFT for one Track-1 system."""
    tct_ball = c4["tct_ball"]
    tcl_ball = c4["tcl_ball"]
    det_T = tct_ball - iv.mpf("0.5") * tcl_ball
    assert lo(det_T) <= -1 <= hi(det_T), f"{sys_name}: det_T does not enclose -1: {det_T}"

    n1 = c4["n_eta1_pp"]
    n0 = c4["n_eta0_pp"]
    assert lo(n1) > 0.0 and lo(n0) > 0.0
    m_inv_00 = tct_ball / n1
    m_inv_01 = -iv.mpf("0.5") / n0
    m_inv_10 = tcl_ball / n1
    m_inv_11 = -iv.mpf(1) / n0
    # Conditional on Proposition 6.4 (exact-profile symmetry-mode identification & domain membership),
    # <psi_j^*, e_hat_k> = delta_{jk} identically for every exact solution z^* in B_{r_lo}(z_bar).
    M_mod_inv_norm_ub = iv.sqrt(m_inv_00**2 + m_inv_01**2 + m_inv_10**2 + m_inv_11**2)

    psi1_ub = iv.mpf(sys_in["psi1_riesz_ub"])
    psi0_ub = iv.mpf(sys_in["psi0_riesz_ub"])
    psi_sum_ub = psi1_ub + psi0_ub
    P_s_norm_ub = _iv_ub_max(iv.mpf(1) + psi_sum_ub, iv.mpf(sys_in["P_s_norm_ub"]))
    K_op_ub = iv.mpf(sys_in["K_nl_op_ub_exact_frac"][0]) / iv.mpf(sys_in["K_nl_op_ub_exact_frac"][1])
    C_P_ub = iv.mpf(sys_in["C_P_ub"])
    beta_lyap = iv.mpf(sys_in["beta_lyap_frac"][0]) / iv.mpf(sys_in["beta_lyap_frac"][1])

    M_diss_ub = c4["neg_D2_max_ub"] + K_op_ub
    c_P_lb = iv.mpf(1) / (iv.mpf(2) * (M_diss_ub + beta_lyap))
    assert lo(c_P_lb) > sys_in["track1_c_P_lb"], f"{sys_name}: sharpened c_P_lb did not beat Track-1 coarse c_P_lb"

    C_N2_max = nl["C_N2_max"]
    C_dM_mod = iv.mpf(2) * iv.sqrt(iv.mpf(2)) * psi_sum_ub
    C_mod = iv.mpf(2) * iv.sqrt(iv.mpf(2)) * M_mod_inv_norm_ub * psi_sum_ub * C_N2_max
    C_R2_quad = P_s_norm_ub * (C_N2_max + iv.mpf(2) * C_mod)

    C_mod_vec_3 = _iv_ub_max(c4["n_th3_w3_ub"], c4["n_xth1_ppp_w3_ub"])
    C_N3_cub = (
        (iv.mpf("4.5") + bw) * nl["C_U1_inf"]
        + iv.mpf(3) * nl["C_w1_U2_inf"]
        + (nl["C_U3_nl_near"] + nl["C_U3_nl_far"])
        + C_mod * C_mod_vec_3
        + (iv.mpf("5.5") + bw) * C_mod
    )

    beta_lin = iv.mpf(3) / iv.mpf(4) * beta_lyap
    beta_nl = iv.mpf("0.5") * beta_lyap
    beta_margin = beta_lin - beta_nl
    assert lo(nl["gamma_3_eff_lb"] - beta_lin) > 0.1

    kappa_raw = iv.mpf("0.5") * (nl["gamma_3_eff_lb"] - beta_lin) / (nl["C_32_lin"] ** 2)
    kappa = iv.mpf(lo(kappa_raw))
    assert lo(kappa) > 0.0 and lo(iv.mpf(2) * (nl["gamma_3_eff_lb"] - beta_lin) - kappa * (nl["C_32_lin"] ** 2)) > 0.0

    S_norm = iv.mpf(1) / iv.sqrt(c_P_lb) + iv.mpf(1) / iv.sqrt(kappa)
    C_cub_2 = iv.mpf(2) * C_P_ub * (iv.mpf(1) / iv.sqrt(c_P_lb)) * C_R2_quad * (S_norm ** 2)
    C_cub_3 = iv.mpf(2) * kappa * C_N3_cub * (S_norm ** 3)
    C_cub_tot = C_cub_2 + C_cub_3

    d1 = (iv.mpf(2) * beta_margin) / C_cub_tot
    d2 = iv.mpf("0.5") / (M_mod_inv_norm_ub * C_dM_mod * S_norm)
    d3 = iv.mpf("0.5") / S_norm
    d4 = iv.sqrt(iv.mpf("0.25") * iv.mpf(2) * beta_nl / (C_mod * (S_norm ** 2)))
    delta_boot_raw = iv.mpf("0.5") * _iv_lb_min(d1, d2, d3, d4)
    delta_boot = iv.mpf(lo(delta_boot_raw))
    assert lo(delta_boot) > 0.0

    margin_nl = iv.mpf(2) * beta_margin - C_cub_tot * delta_boot
    mod_invert_ratio = M_mod_inv_norm_ub * C_dM_mod * S_norm * delta_boot
    blowup_int = C_mod * (S_norm ** 2) * (delta_boot ** 2) / (iv.mpf(2) * beta_nl)
    assert lo(margin_nl) > 0.0, f"{sys_name}: margin_nl <= 0: {margin_nl}"
    assert hi(mod_invert_ratio) < 0.5, f"{sys_name}: mod_invert_ratio >= 0.5: {mod_invert_ratio}"
    assert hi(blowup_int) < 0.25, f"{sys_name}: blowup_int >= 0.25: {blowup_int}"

    C_J0 = iv.mpf(4) * psi_sum_ub
    h4_sum_4 = (
        c4["n_th2_w2_ub"]
        + c4["n_xth1_pp_w2_ub"]
        + c4["n_th3_w3_ub"]
        + c4["n_xth1_ppp_w3_ub"]
        + iv.mpf(1)
    )
    L_IFT = iv.mpf(8) * psi_sum_ub * (h4_sum_4 + c4["n_th4_w4_ub"])
    C_shift = iv.mpf(4) * h4_sum_4

    r_a_raw = _iv_lb_min(
        iv.mpf("0.4") * delta_boot / (iv.sqrt(C_P_ub + kappa) * C_shift),
        iv.mpf("0.25") / (M_mod_inv_norm_ub * L_IFT),
        iv.mpf(1) / iv.mpf(10000),
    )
    r_a = iv.mpf(lo(r_a_raw))
    assert lo(r_a) > 0.0 and hi(iv.exp((bw + iv.mpf("4.5")) * iv.sqrt(iv.mpf(2)) * r_a)) < 1.01

    delta_init_raw = _iv_lb_min(
        iv.mpf("0.4") * r_a / (M_mod_inv_norm_ub * psi_sum_ub),
        iv.mpf("0.2") * delta_boot / iv.sqrt(C_P_ub + kappa),
        iv.mpf("0.1") / (M_mod_inv_norm_ub * C_J0),
        iv.mpf(1) / iv.mpf(5),
    )
    delta_init_H4 = iv.mpf(lo(delta_init_raw))
    assert lo(delta_init_H4) > 0.0 and hi(iv.mpf(5) * delta_init_H4) <= 1.0

    ift_self_map = M_mod_inv_norm_ub * (
        psi_sum_ub * delta_init_H4 + C_J0 * delta_init_H4 * r_a + iv.mpf("0.5") * L_IFT * (r_a ** 2)
    )
    ift_contraction = M_mod_inv_norm_ub * (C_J0 * delta_init_H4 + L_IFT * r_a)
    init_energy_sqrt_ub = iv.sqrt(C_P_ub + kappa) * (iv.mpf(2) * delta_init_H4 + C_shift * r_a)

    ift_self_map_ratio = ift_self_map / r_a
    init_energy_ratio = init_energy_sqrt_ub / delta_boot
    assert hi(ift_self_map_ratio) < 1.0, f"{sys_name}: 2D IFT self-map failed: {ift_self_map_ratio}"
    assert hi(ift_contraction) < 0.5, f"{sys_name}: 2D IFT contraction failed: {ift_contraction}"
    assert hi(init_energy_ratio) < 1.0, f"{sys_name}: initial energy ratio >= 1: {init_energy_ratio}"

    n_unstable_modes = _require_strict_int(sys_in["n_unstable_modes"], f"{sys_name}.n_unstable_modes")
    require(sys_in["gamma1_winding"] == 1 and sys_in["gamma0_winding"] == 1, f"{sys_name}: circle counts != 1")
    n_modulation_params = 2
    assert math.isfinite(hi(M_mod_inv_norm_ub))
    codimension = n_unstable_modes - n_modulation_params
    require(codimension == 0, f"{sys_name}: nonzero codimension {codimension}")

    return {
        "deflation_sha256": sys_in["deflation_sha256"],
        "track1_linear_inputs": {
            "deflated_winding": sys_in["deflated_winding"],
            "undeflated_counts": [sys_in["n_unstable_modes"], sys_in["gamma1_winding"], sys_in["gamma0_winding"]],
            "psi1_riesz_ub": sys_in["psi1_riesz_ub"],
            "psi0_riesz_ub": sys_in["psi0_riesz_ub"],
            "psi_sum_riesz_ub": hi(psi_sum_ub),
            "P_s_norm_ub": hi(P_s_norm_ub),
            "C_P_ub": sys_in["C_P_ub"],
            "track1_c_P_lb": sys_in["track1_c_P_lb"],
            "K_nl_op_ub_exact_frac": list(sys_in["K_nl_op_ub_exact_frac"]),
            "K_nl_op_ub": sys_in["K_nl_op_ub"],
            "kato_ball_transfer_upper": sys_in["kato_ball_transfer_upper"],
            "deflated_halfplane_resolvent_upper": sys_in["deflated_halfplane_resolvent_upper"],
            "deflated_halfplane_cap": sys_in["deflated_halfplane_cap"],
            "peak_q_max": sys_in["peak_q_max"],
            "beta_lyap_frac": list(sys_in["beta_lyap_frac"]),
        },
        "modulation_and_lyapunov": {
            "modulation_jacobian_mode": "exact_solution_riesz_biorthogonality",
            "symmetry_mode_identification_premise": "conditional_on_exact_profile_equation_and_domain_membership_lemma",
            "rho_mod_residual": 0.0,
            "M_mod_inv_norm_ub": hi(M_mod_inv_norm_ub),
            "c_P_lb": lo(c_P_lb),
            "C_dM_mod_ub": hi(C_dM_mod),
            "C_mod_ub": hi(C_mod),
            "C_R2_quad_ub": hi(C_R2_quad),
            "C_N3_cub_ub": hi(C_N3_cub),
            "exact_iv": {
                "M_mod_inv_norm_ub": list(encode(M_mod_inv_norm_ub)),
                "c_P_lb": list(encode(c_P_lb)),
                "C_mod_ub": list(encode(C_mod)),
                "C_R2_quad_ub": list(encode(C_R2_quad)),
                "C_N3_cub_ub": list(encode(C_N3_cub)),
            },
        },
        "bootstrap_closure": {
            "kappa": lo(kappa),
            "beta_lin_frac": [9, 400],
            "beta_nl_frac": [3, 200],
            "beta_margin_frac": [3, 400],
            "beta_lin": 0.0225,
            "beta_nl": 0.015,
            "beta_margin": 0.0075,
            "S_norm_ub": hi(S_norm),
            "C_cub_tot_ub": hi(C_cub_tot),
            "delta_boot": lo(delta_boot),
            "margin_nl_lb": lo(margin_nl),
            "mod_invert_ratio_ub": hi(mod_invert_ratio),
            "blowup_int_ub": hi(blowup_int),
            "n_unstable_modes": n_unstable_modes,
            "n_modulation_params": n_modulation_params,
            "codimension": codimension,
            "conditional_finite_time_blowup_closed": True,
            "exact_iv": {
                "kappa": list(encode(kappa)),
                "S_norm_ub": list(encode(S_norm)),
                "C_cub_tot_ub": list(encode(C_cub_tot)),
                "delta_boot": list(encode(delta_boot)),
                "margin_nl_lb": list(encode(margin_nl)),
                "mod_invert_ratio_ub": list(encode(mod_invert_ratio)),
                "blowup_int_ub": list(encode(blowup_int)),
            },
        },
        "quantitative_2d_ift": {
            "initial_data_space": "H^4_weighted (odd perturbations)",
            "C_J0_ub": hi(C_J0),
            "L_IFT_ub": hi(L_IFT),
            "C_shift_ub": hi(C_shift),
            "r_a": lo(r_a),
            "delta_init_H4": lo(delta_init_H4),
            "ift_self_map_ub": hi(ift_self_map),
            "ift_self_map_ratio_ub": hi(ift_self_map_ratio),
            "ift_contraction_ub": hi(ift_contraction),
            "init_energy_sqrt_ub": hi(init_energy_sqrt_ub),
            "init_energy_sqrt_over_delta_boot_ub": hi(init_energy_ratio),
            "exact_iv": {
                "r_a": list(encode(r_a)),
                "delta_init_H4": list(encode(delta_init_H4)),
                "ift_self_map_ub": list(encode(ift_self_map)),
                "ift_self_map_ratio_ub": list(encode(ift_self_map_ratio)),
                "ift_contraction_ub": list(encode(ift_contraction)),
                "init_energy_sqrt_ub": list(encode(init_energy_sqrt_ub)),
                "init_energy_sqrt_over_delta_boot_ub": list(encode(init_energy_ratio)),
            },
        },
    }


def run_part3_track1(upstream_dir: Path = UPSTREAM_DIR) -> dict[str, Any]:
    mp.dps = 55
    iv.dps = 50
    bw = iv.mpf(31) / iv.mpf(25)

    up = load_and_validate_track1_inputs(upstream_dir)
    mp.dps, iv.dps = 55, 50
    c4 = certify_profile_c4_and_d3_5panel_iv(up["cap"], up["seed"], bw)

    # ED-10 #11: Persist-first upward binary64 rounding on scalar primitive suprema
    # before downstream 60-dps algebraic composition for zero-epsilon persisted replay.
    mp.dps, iv.dps = 70, 60
    bw = iv.mpf(31) / iv.mpf(25)
    for _k in (
        "sup_f_ub",
        "sup_v1_ub",
        "sup_w1_v2_ub",
        "sup_w2_v3_ub",
        "sup_th1_p_ub",
        "sup_th2_p_ub",
        "sup_th3_p_ub",
        "sup_th4_p_ub",
        "n_th2_w2_ub",
        "n_xth1_pp_w2_ub",
        "n_th3_w3_ub",
        "n_xth1_ppp_w3_ub",
        "n_th4_w4_ub",
    ):
        c4[_k] = iv.mpf(hi(c4[_k]))
    nl = compute_analytic_nonlinear_constants_iv(c4, bw)

    systems_out = {
        sys_name: _close_nonlinear_for_system(sys_name, up["systems"][sys_name], c4, nl, bw)
        for sys_name in ("primary", "auxiliary")
    }

    return {
        "schema": "HQSW/part3b-track1-nonlinear-blowup/1",
        "status": "PART3-TRACK1-5PANEL-NONLINEAR-BLOWUP-CONDITIONAL-PASS",
        "conditional": True,
        "conditional_premises": list(CONDITIONAL_PREMISES),
        "upstream_continuum_status": up["upstream_status"],
        "tier": "50dps_mpmath_iv_with_track1_continuum_dual",
        "alpha": "1/4",
        "beta_w_frac": [31, 25],
        "beta_w": float(Fraction(31, 25)),
        "iv_dps": 50,
        "closure_iv_dps": 60,
        "zero_magic_constants": True,
        "zero_float64_smooth_kernel_grid_auxiliaries": True,
        "input_hashes": up["input_hashes"],
        "ball_inclusion": up["ball_inclusion"],
        "track1_kernel_bounds": up["kernel_bounds"],
        "level3_dissipativity": {
            "D2_ball_ub": hi(c4["D2_ball_ub"]),
            "D3_ball_ub": hi(c4["D3_ball_ub"]),
            "gamma_3_lb": lo(c4["gamma_3_lb"]),
            "d_D2w_ub": hi(c4["d_D2w_ub"]),
            "d_D3w_ub": hi(c4["d_D3w_ub"]),
            "neg_D2_max_ub": hi(c4["neg_D2_max_ub"]),
            "sup_f_ub": hi(c4["sup_f_ub"]),
            "sup_v1_ub": hi(c4["sup_v1_ub"]),
            "sup_w1_v2_ub": hi(c4["sup_w1_v2_ub"]),
            "sup_w2_v3_ub": hi(c4["sup_w2_v3_ub"]),
            "sup_th1_p_ub": hi(c4["sup_th1_p_ub"]),
            "sup_th2_p_ub": hi(c4["sup_th2_p_ub"]),
            "sup_th3_p_ub": hi(c4["sup_th3_p_ub"]),
            "sup_th4_p_ub": hi(c4["sup_th4_p_ub"]),
            "exact_iv": {
                "D2_ball_ub": list(encode(c4["D2_ball_ub"])),
                "gamma_3_lb": list(encode(c4["gamma_3_lb"])),
                "D3_ball_ub": list(encode(c4["D3_ball_ub"])),
                "neg_D2_max_ub": list(encode(c4["neg_D2_max_ub"])),
            },
        },
        "profile_modes_and_H4_norms": {
            "norm_eta1_pp_iv": _pack_iv(c4["n_eta1_pp"]),
            "norm_eta0_pp_iv": _pack_iv(c4["n_eta0_pp"]),
            "H4_weighted_norms": {
                "n_th2_w2_ub": hi(c4["n_th2_w2_ub"]),
                "n_xth1_pp_w2_ub": hi(c4["n_xth1_pp_w2_ub"]),
                "n_th3_w3_ub": hi(c4["n_th3_w3_ub"]),
                "n_xth1_ppp_w3_ub": hi(c4["n_xth1_ppp_w3_ub"]),
                "n_th4_w4_ub": hi(c4["n_th4_w4_ub"]),
            },
        },
        "center_defects": {k: hi(v) for k, v in c4["center_defects"].items()},
        "ball_errors": {k: hi(v) for k, v in c4["ball_errors"].items()},
        "analytic_nonlinear_constants": {
            "r0_cut_frac": [3, 100000],
            "r0_cut": float(Fraction(3, 100000)),
            "eps_3_cert_ub": hi(nl["eps_3_cert"]),
            "gamma_3_eff_lb": lo(nl["gamma_3_eff_lb"]),
            "C_loc_ibp_ub": hi(nl["ibp_lin"]["c_bdry"] + nl["ibp_lin"]["c_setA"]),
            "C_setB_ibp_ub": hi(nl["ibp_lin"]["c_setB"]),
            "C_K33_far_h2_ub": hi(nl["C_K33_far_h2"]),
            "C_U2_L2_p_ub": hi(nl["C_U2_L2_p"]),
            "norm_L2_bw_mp_ub": hi(nl["norm_L2_bw_mp"]),
            "C_32_lin_ub": hi(nl["C_32_lin"]),
            "C_N2_max_ub": hi(nl["C_N2_max"]),
            "r0_nl_frac": [1, 4],
            "r0_nl": float(Fraction(1, 4)),
            "p_nl_frac": [37, 50],
            "p_nl": float(Fraction(37, 50)),
            "C_U3_nl_near_ub": hi(nl["C_U3_nl_near"]),
            "C_U3_nl_far_ub": hi(nl["C_U3_nl_far"]),
        },
        "systems": systems_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HQSW Option P1-B Part-IIIb Track-1 Conditional Nonlinear Blowup Certifier")
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM_DIR)
    parser.add_argument("--out", type=Path, default=CERT_DIR / "part3_track1_nonlinear_blowup_cert.json")
    args = parser.parse_args(argv)

    t0 = time.time()
    res = run_part3_track1(args.upstream_dir)
    elapsed_sec = time.time() - t0
    _atomic_write_text(args.out, json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")

    print(f"[Part-IIIb Track-1 CONDITIONAL PASS] -> {args.out} in {elapsed_sec:.2f}s (directed decimal display)")
    l3 = res["level3_dissipativity"]
    an = res["analytic_nonlinear_constants"]
    print(
        f"  D2_ball_ub <= {_fmt_dec_directed(Fraction(l3['D2_ball_ub']), 6, upward=True)} < -0.15, "
        f"neg_D2_max_ub <= {_fmt_dec_directed(Fraction(l3['neg_D2_max_ub']), 6, upward=True)}"
    )
    print(
        f"  gamma_3_lb >= {_fmt_dec_directed(Fraction(l3['gamma_3_lb']), 6, upward=False)} > 0.34, "
        f"gamma_3_eff_lb >= {_fmt_dec_directed(Fraction(an['gamma_3_eff_lb']), 6, upward=False)} > 0.15"
    )
    for sname in ("primary", "auxiliary"):
        s = res["systems"][sname]
        ml, bs, ift = s["modulation_and_lyapunov"], s["bootstrap_closure"], s["quantitative_2d_ift"]
        print(
            f"  [{sname:9s}] c_P>={_fmt_dec_directed(Fraction(ml['c_P_lb']), 6, upward=False)}, "
            f"|M^-1|<={_fmt_dec_directed(Fraction(ml['M_mod_inv_norm_ub']), 6, upward=True)}, "
            f"delta_boot>={_fmt_dec_directed(Fraction(bs['delta_boot']), 4, upward=False, sci=True)}, "
            f"delta_init_H4>={_fmt_dec_directed(Fraction(ift['delta_init_H4']), 4, upward=False, sci=True)}, "
            f"r_a>={_fmt_dec_directed(Fraction(ift['r_a']), 4, upward=False, sci=True)}, "
            f"codim={bs['codimension']} (conditional)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
