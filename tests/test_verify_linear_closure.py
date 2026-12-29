"""Fail-closed Gate 0.5 mutation-attack test suite for verify_linear_closure.py."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verify"))
import verify_linear_closure as vlc  # noqa: E402


def _write_manifest(certs_dir: Path) -> None:
    lines = []
    for fname in vlc.EXPECTED_CERT_FILES:
        p = certs_dir / fname
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {fname}")
    (certs_dir / "SHA256SUMS-linear.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestLinearClosureVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.certs = Path(self._tmp.name) / "certs"
        shutil.copytree(REPO_ROOT / "certs", self.certs)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _mutate_json(self, fname: str, mutator, update_manifest: bool = True) -> None:
        p = self.certs / fname
        data = json.loads(p.read_text(encoding="utf-8"))
        mutator(data)
        p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if update_manifest:
            _write_manifest(self.certs)

    def _assert_full_rejected(self, expected_substr: str = "") -> None:
        with self.assertRaises(ValueError) as ctx:
            vlc.verify_all(self.certs)
        if expected_substr:
            self.assertIn(expected_substr, str(ctx.exception))
        proc = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "verify/verify_linear_closure.py"), "--certs-dir", str(self.certs)],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0, "CLI exited 0 on tampered certificate!")

    def _assert_payload_rejected(self, expected_substr: str) -> None:
        manifest, buffers = vlc.verify_sha256_manifest_and_read_buffers(self.certs)
        with self.assertRaises(ValueError) as ctx:
            vlc._verify_loaded_linear_buffers(manifest, buffers)
        self.assertIn(expected_substr, str(ctx.exception))
        self._assert_full_rejected("pinned linear certificate SHA mismatch")

    def test_clean_positive_control_and_cli(self) -> None:
        rep = vlc.verify_all(self.certs)
        self.assertEqual(rep["track1_continuum_dual"]["primary"]["deflated_winding"], 0)
        self.assertEqual(rep["track1_continuum_dual"]["primary"]["undeflated_counts"], [2, 1, 1])
        self.assertEqual(rep["track1_continuum_dual"]["auxiliary"]["deflated_winding"], 0)
        self.assertEqual(rep["track1_continuum_dual"]["auxiliary"]["undeflated_counts"], [2, 1, 1])
        self.assertTrue(rep["track2_vertical_crosscheck"]["s0_strictly_enclosed"])
        self.assertLess(rep["track2_vertical_crosscheck"]["cross_track_midpoint_diff_rad"], 2e-5)

        cmd = [sys.executable, "-B", str(REPO_ROOT / "verify/verify_linear_closure.py"), "--certs-dir", str(self.certs)]
        parsed = json.loads(subprocess.check_output([*cmd, "--json"], text=True))
        output = subprocess.check_output(cmd, text=True)
        self.assertEqual(parsed["track2_vertical_crosscheck"]["total_edges"], 24064)
        self.assertIs(parsed["conditional"], True)
        self.assertIn("CONDITIONAL", parsed["verdict"])
        self.assertIn("CONDITIONAL", output)
        premises = parsed["conditional_premises"]
        for term in ("continuum reduction", "profile regularity", "symmetry modes", "complementary block", "binary64"):
            self.assertIn(term, " ".join(premises))
        for premise in premises:
            self.assertIn(premise, output)
        upstream = parsed["upstream_global_check"]
        self.assertEqual(upstream["status"], "REJECTED")
        self.assertEqual(upstream["open"], [8, 4, 1])
        self.assertIs(upstream["replayed_here"], False)
        self.assertIn("REJECTED with open=[8, 4, 1]", output)

        # Compare binary64 values parsed from CLI JSON to exact certificate arithmetic.
        witness = json.loads((self.certs / "part1_a025_pointwise_witness.json").read_text())
        q = {k: Fraction(*v) for k, v in witness["lean_rationals"].items()}
        p1 = parsed["part1_pointwise"]
        for end in ("lo", "hi"):
            r = q[f"r_{end}"]
            s = q["Y"] / r + q["Z"] + q["Z2"] * r
            self.assertGreaterEqual(Fraction(p1[f"S_r_{end}_nominal"]), s)
            if end == "hi":
                self.assertGreaterEqual(Fraction(p1["S_r_hi_inflated_1pct"]), Fraction(101, 100) * s)
        self.assertLessEqual(Fraction(p1["radius_ratio"]), q["r_hi"] / q["r_lo"])
        systems = json.loads((self.certs / "track1_continuum_dual_cert.json").read_text())["systems"]
        for name in ("primary", "auxiliary"):
            row = parsed["track1_continuum_dual"][name]
            wb = systems[name]["woodbury"]
            cap = Fraction(systems[name]["deflated_halfplane_cap"])
            self.assertGreaterEqual(Fraction(row["poisson_tail_upper"]), cap / (10 * vlc.PI_LO))
            self.assertGreaterEqual(Fraction(row["peak_q_max"]), max(map(Fraction, wb["peak_q"].values())))
            self.assertLessEqual(Fraction(row["energy_lower"]), Fraction(wb["energy_lower"]))
            self.assertGreaterEqual(Fraction(row["energy_upper"]), Fraction(wb["energy_upper"]))

    def test_from_scratch_exact_proofs_and_negative_controls(self) -> None:
        st = vlc.prove_cardinal_stencil_symbols()
        self.assertTrue(st["mass_quotient_verified"])
        self.assertLess(st["lebesgue_exact_upper"], 2.31)
        self.assertLess(st["lag_exact_upper"], 0.02)
        self.assertLess(st["derivative_exact_upper"], 0.055)
        self.assertLess(st["pairing_exact_upper"], 0.01)
        # Verify outward ceiling float serialization never understates exact rationals
        for k_flt, k_fr in (
            ("lebesgue_exact_upper", "lebesgue_exact_frac"),
            ("product_exact_upper", "product_exact_frac"),
            ("derivative_exact_upper", "derivative_exact_frac"),
            ("pairing_exact_upper", "pairing_exact_frac"),
            ("lag_exact_upper", "lag_exact_frac"),
        ):
            self.assertGreaterEqual(Fraction(st[k_flt]), Fraction(st[k_fr]))
        self.assertGreaterEqual(Fraction(st["pairing_exact_upper"]), Fraction(124496, 13305600))

        be = vlc.prove_bernstein_degree7_interpolation(depth=6)
        self.assertEqual(be["subintervals"], 64)
        self.assertLess(be["lebesgue_upper"], 2.5)
        self.assertLess(be["monic_upper"], 1.0 / 3000.0)
        self.assertGreaterEqual(Fraction(be["lebesgue_upper"]), Fraction(be["lebesgue_exact_frac"]))
        self.assertGreaterEqual(Fraction(be["monic_upper"]), Fraction(be["monic_exact_frac"]))

        with self.assertRaises(ValueError):
            vlc.prove_bernstein_degree7_interpolation(depth=0)

        lo, hi = vlc.compute_exact_s0_phase_0_19()
        self.assertLess(lo, hi)
        self.assertLess(abs(float(lo) - (-6.17798570606886)), 1e-13)
        self.assertLess(hi - lo, Fraction(1, 10**50))
        self.assertLess(vlc.PI_HI - vlc.PI_LO, Fraction(1, 10**65))

        rep = vlc.verify_all(self.certs)
        s0_rep = rep["from_scratch_exact_proofs"]
        d_lo, d_hi = s0_rep["analytic_s0_phase_0_19_rad_dec50"]
        self.assertNotEqual(d_lo, d_hi)
        self.assertLessEqual(Fraction(d_lo), lo)
        self.assertGreaterEqual(Fraction(d_hi), hi)
        f_lo, f_hi = s0_rep["analytic_s0_phase_0_19_rad_float_enclosure"]
        self.assertLess(f_lo, f_hi)
        self.assertLessEqual(Fraction(f_lo), lo)
        self.assertGreaterEqual(Fraction(f_hi), hi)

    def test_manifest_tampered_without_refresh_rejected(self) -> None:
        self._mutate_json("part1_a025_pointwise_witness.json", lambda d: d.__setitem__("pin_panel", 2), update_manifest=False)
        self._assert_full_rejected("SHA-256 mismatch")

    def test_tampered_cert_with_refreshed_manifest_rejected_by_hard_pin(self) -> None:
        self._mutate_json("part1_a025_pointwise_witness.json", lambda d: d.__setitem__("pin_panel", 2), update_manifest=True)
        self._assert_full_rejected("pinned linear certificate SHA mismatch")

    def test_manifest_missing_file_rejected(self) -> None:
        (self.certs / "track2_primary_vertical_sweep_summary.json").unlink()
        self._assert_full_rejected("unexpected/missing JSON")

    def test_manifest_extra_unpinned_file_rejected(self) -> None:
        (self.certs / "rogue.json").write_text("{}\n", encoding="utf-8")
        self._assert_full_rejected("unexpected/missing JSON")

    def test_part1_mutations_rejected(self) -> None:
        self._mutate_json("part1_a025_pointwise_witness.json", lambda d: d["lean_rationals"].__setitem__("Z", [True, 1000]))
        self._assert_payload_rejected("expected int")

    def test_part1_q5_breach_rejected(self) -> None:
        self._mutate_json("part1_a025_pointwise_witness.json", lambda d: d["lean_rationals"].__setitem__("Z", [995, 1000]))
        self._assert_payload_rejected("Q5")

    def test_part1_parameter_identity_breach_rejected(self) -> None:
        self._mutate_json("part1_a025_pointwise_witness.json", lambda d: d["certified_parameters"]["tilde_c_l"].__setitem__("hi", 2.64779614959917))
        self._assert_payload_rejected("tilde_c_l")

    def test_part1_lam0_shifted_off_z_bar_center_rejected(self) -> None:
        # Shifting lam0 to another ordered interval inside (3, 4) must be caught by z_bar_p_lam0_exact binding
        def shift_lam0(d):
            d["certified_parameters"]["lam0"] = {
                "exact_iv": [[0, 7, -1, 3], [0, 15, -2, 4]],
                "lo": 3.5,
                "hi": 3.75,
            }
        self._mutate_json("part1_a025_pointwise_witness.json", shift_lam0)
        self._assert_payload_rejected("lam0 interval misses z_bar_lam0")

    def test_track1_noncircular_s0_model_winding_and_frozen_shifts(self) -> None:
        # Moving the first deflation shift from 3/2 to 1/4 moves lambda_1 from 1 to -1/4 < -7/200,
        # changing the derived model winding from [2, 1, 1] to [1, 0, 1] (non-circular).
        self.assertEqual(
            vlc._derive_s0_model_winding((Fraction(1, 4), Fraction(1, 2)), Fraction(7, 200), Fraction(80)),
            [1, 0, 1],
        )
        # Replacing 3/2 with 7/5 preserves [2, 1, 1] but changes S_0 phase and must be rejected by frozen-shift binding!
        self.assertEqual(
            vlc._derive_s0_model_winding((Fraction(7, 5), Fraction(1, 2)), Fraction(7, 200), Fraction(80)),
            [2, 1, 1],
        )
        s0_alt_lo, s0_alt_hi = vlc.compute_exact_s0_phase_0_19((Fraction(7, 5), Fraction(1, 2)), Fraction(7, 200))
        s0_std_lo, _ = vlc.compute_exact_s0_phase_0_19((Fraction(3, 2), Fraction(1, 2)), Fraction(7, 200))
        self.assertGreater(abs(float(s0_alt_lo - s0_std_lo)), 1e-3)
        self._mutate_json(
            "track1_continuum_dual_cert.json",
            lambda d: d.__setitem__("deflation_shifts_frac", [[7, 5], [1, 2]]),
        )
        self._assert_payload_rejected("deflation_shifts_frac != [(3,2), (1,2)]")

    def test_track1_individual_outer_rows_and_arc19_bound_enforced(self) -> None:
        # Preserves peak_q summary maxima while violating auxiliary outer_by_R[80].qD >= 0.50
        self._mutate_json(
            "track1_continuum_dual_cert.json",
            lambda d: d["systems"]["auxiliary"]["woodbury"]["outer_by_R"]["80"].__setitem__("qD", 0.5001),
        )
        self._assert_payload_rejected("auxiliary.outer_by_R[80].qD >= 0.50")

        # Reset and test primary outer_by_R[60].R below exterior resolvent lower bound
        shutil.copytree(REPO_ROOT / "certs", self.certs, dirs_exist_ok=True)
        self._mutate_json(
            "track1_continuum_dual_cert.json",
            lambda d: d["systems"]["primary"]["woodbury"]["outer_by_R"]["60"].__setitem__("R", 12.0),
        )
        self._assert_payload_rejected("primary.outer_by_R[60].R below exterior")

        # Reset and test arc19_phase_error_upper = truncated lower Taylor bound < 2*arcsin(q19)
        shutil.copytree(REPO_ROOT / "certs", self.certs, dirs_exist_ok=True)
        def set_under_2asin(d):
            q19 = Fraction(d["systems"]["primary"]["woodbury"]["outer_by_R"]["19"]["q"])
            # Strictly greater than 2*q19, yet strictly below 2*arcsin(q19) because q^5/q^7/tail omitted
            under = 2 * q19 + (q19 ** 3) / 3
            d["systems"]["primary"]["woodbury"]["arc19_phase_error_upper"] = float(under)
        self._mutate_json("track1_continuum_dual_cert.json", set_under_2asin)
        self._assert_payload_rejected("arc19_phase_error_upper below rigorous 2*arcsin")

        # Reset and distinguish degree-7 truncation from the positive geometric remainder upper enclosure
        shutil.copytree(REPO_ROOT / "certs", self.certs, dirs_exist_ok=True)
        def set_deg7_trunc_without_tail(d):
            # Exact binary64 witness with q < 0.01 where deg7(q) < Fraction(cand) < two_asin_ub(q):
            # a defective degree-7 truncation check would accept cand, while the remainder check rejects it.
            qf = 0.00493526
            q = Fraction(qf)
            deg7 = 2 * q + (q ** 3) / 3 + Fraction(3, 20) * (q ** 5) + Fraction(5, 56) * (q ** 7)
            ub = deg7 + Fraction(35, 576) * (q ** 9) / (Fraction(1) - q * q)
            cand = 0.009870560069471743
            self.assertGreater(Fraction(cand), deg7)
            self.assertLess(Fraction(cand), ub)
            self.assertLess(Fraction(cand), Fraction(1, 100))
            d["systems"]["primary"]["woodbury"]["outer_by_R"]["19"]["q"] = qf
            d["systems"]["primary"]["woodbury"]["peak_q"]["outside"] = qf
            d["systems"]["primary"]["woodbury"]["arc19_phase_error_upper"] = cand
        self._mutate_json("track1_continuum_dual_cert.json", set_deg7_trunc_without_tail)
        self._assert_payload_rejected("arc19_phase_error_upper below rigorous 2*arcsin")

        # Reset and test tail_M exceeding energy_integrals[4]
        shutil.copytree(REPO_ROOT / "certs", self.certs, dirs_exist_ok=True)
        self._mutate_json(
            "track1_continuum_dual_cert.json",
            lambda d: d["systems"]["auxiliary"]["woodbury"].__setitem__("tail_M", 1.5),
        )
        self._assert_payload_rejected("energy_integrals[4] below tail_M formula")

    def test_track1_swapped_system_labels_rejected(self) -> None:
        def swap(d):
            d["systems"]["primary"], d["systems"]["auxiliary"] = (
                copy.deepcopy(d["systems"]["auxiliary"]),
                copy.deepcopy(d["systems"]["primary"]),
            )
        self._mutate_json("track1_continuum_dual_cert.json", swap)
        self._assert_payload_rejected("deflation SHA mismatch")

    def test_track1_nonzero_or_ambiguous_deflated_winding_rejected(self) -> None:
        self._mutate_json("track1_continuum_dual_cert.json", lambda d: d["systems"]["primary"].__setitem__("deflated_winding_ccw_interval", [0.9999, 1.0001]))
        self._assert_payload_rejected("nonzero deflated winding")

    def test_track1_peak_q_breach_rejected(self) -> None:
        self._mutate_json("track1_continuum_dual_cert.json", lambda d: d["systems"]["primary"]["woodbury"]["peak_q"].__setitem__("energy", 0.700001))
        self._assert_payload_rejected("peak_q.energy")

    def test_track1_energy_sum_exceeding_upper_rejected(self) -> None:
        self._mutate_json("track1_continuum_dual_cert.json", lambda d: d["systems"]["auxiliary"]["woodbury"].__setitem__("energy_upper", 126734.0))
        self._assert_payload_rejected("exceeds energy_upper")

    def test_track1_conservative_energy_lower_breach_rejected(self) -> None:
        self._mutate_json("track1_continuum_dual_cert.json", lambda d: d["systems"]["primary"]["woodbury"].__setitem__("energy_lower", 0.06))
        self._assert_payload_rejected("exceeds conservative lower bound")

    def test_track1_riesz_projection_triangle_breach_rejected(self) -> None:
        self._mutate_json("track1_continuum_dual_cert.json", lambda d: d["systems"]["primary"]["woodbury"].__setitem__("stable_projection_upper", 30.0))
        self._assert_payload_rejected("violates 1 + P1 + P0")

    def test_track2_shifted_histogram_count_preserving_total_spans_rejected(self) -> None:
        def shift(d):
            d["width_histogram"]["16"] -= 1
            d["width_histogram"]["24"] += 1
        self._mutate_json("track2_primary_vertical_sweep_summary.json", shift)
        self._assert_payload_rejected("histogram edge sum")

    def test_track2_guard_breach_rejected(self) -> None:
        self._mutate_json("track2_primary_vertical_sweep_summary.json", lambda d: d["max_guards"].__setitem__("screen", 0.001))
        self._assert_payload_rejected("guard screen breached")

    def test_track2_inward_rounded_summed_rad_rejected(self) -> None:
        def round_inward(d):
            rec = d["combined_0_19_totals"]["solution"]["small"]
            rec["summed_rad"][0] = rec["summed_rad"][0] + 1e-15
        self._mutate_json("track2_primary_vertical_sweep_summary.json", round_inward)
        self._assert_payload_rejected("summed_rad lower rounds inward")

    def test_track2_s0_outside_small_argument_rejected(self) -> None:
        def shift_arg(d):
            rec = d["combined_0_19_totals"]["solution"]["small"]
            rec["interior_2_24048_rad"] = [-6.10, -6.09]
            ex_lo = Fraction(rec["prefix_0_2_rad"][0]) + Fraction(-6.10) + Fraction(rec["suffix_24048_24064_rad"][0])
            ex_hi = Fraction(rec["prefix_0_2_rad"][1]) + Fraction(-6.09) + Fraction(rec["suffix_24048_24064_rad"][1])
            rec["summed_rad"] = [vlc._frac_floor_float(ex_lo), vlc._frac_ceil_float(ex_hi)]
            rec["summed_width_rad"] = vlc._frac_ceil_float(Fraction(rec["summed_rad"][1]) - Fraction(rec["summed_rad"][0]))
        self._mutate_json("track2_primary_vertical_sweep_summary.json", shift_arg)
        self._assert_payload_rejected("outside Track 2 solution.small")

    def test_track2_nonunique_sheet_width_rejected(self) -> None:
        def widen(d):
            rec = d["combined_0_19_totals"]["solution"]["compression"]
            rec["interior_2_24048_rad"] = [-3.5, 3.5]
            ex_lo = Fraction(rec["prefix_0_2_rad"][0]) + Fraction(-3.5) + Fraction(rec["suffix_24048_24064_rad"][0])
            ex_hi = Fraction(rec["prefix_0_2_rad"][1]) + Fraction(3.5) + Fraction(rec["suffix_24048_24064_rad"][1])
            rec["summed_rad"] = [vlc._frac_floor_float(ex_lo), vlc._frac_ceil_float(ex_hi)]
            rec["summed_width_rad"] = vlc._frac_ceil_float(Fraction(rec["summed_rad"][1]) - Fraction(rec["summed_rad"][0]))
        self._mutate_json("track2_primary_vertical_sweep_summary.json", widen)
        self._assert_payload_rejected("sheet not unique")


if __name__ == "__main__":
    unittest.main()
