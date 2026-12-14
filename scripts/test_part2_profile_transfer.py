"""Regression checks for the scope and arithmetic of the archived comparisons."""
import json
import unittest
from unittest.mock import patch
from copy import deepcopy

from mpmath import iv, mp

import verify_all as verify
from hqsw_interval import encode, hi


def record(name):
    return json.loads((verify.CERT_DIR / name).read_text())


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.old_precision = iv.dps, mp.dps
        iv.dps, mp.dps = 60, 70
        self.pc = record("coupled_a025_profile_stability_cert.json")
        self.ref = record("step3_dwr_iv_cert.json")

    def tearDown(self):
        iv.dps, mp.dps = self.old_precision

    def test_displayed_bounds(self):
        self.assertEqual(verify.verify_finite_comparison(self.pc, self.ref), (-0.161991, 53.971, 59.898))

    def test_requires_finite_scope_and_assumption(self):
        for field, value in (("tier", "interval_cap"), ("conditional_on", None),
                             ("scope_note", "Unconditional"), ("N_galerkin", 1725),
                             ("unverified_transfer_inputs", ["raw_center_integral_velocity_and_joins"])):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify.verify_finite_comparison({**self.pc, field: value}, self.ref)

    def test_rejects_collapsed_constant_enclosures(self):
        for key in ("c0", "C_hp", "B_beta", "odd_kernel"):
            pc = deepcopy(self.pc)
            endpoints = pc["constant_enclosures"][key]
            endpoints[1] = endpoints[0]
            with self.subTest(constant=key), self.assertRaises(AssertionError):
                verify.verify_kernel_constants(pc)

    def test_rejects_mixed_or_mislabelled_reference(self):
        for field, value in (("N", 399), ("rank_r", 47), ("deflation_shift", -1.0)):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify.verify_finite_reference(self.pc, {**self.ref, field: value})
        for section, name in (("input_hashes", "scan_beta.py"),
                              ("input_hashes", "step3_dwr_iv_cert.py"), ("matrix_sha256", "F2")):
            ref = deepcopy(self.ref)
            ref[section][name] = "1" * 64
            with self.subTest(field=name), self.assertRaises(AssertionError):
                verify.verify_finite_reference(self.pc, ref)
        self.ref["dwr_iv_60dps"]["t0"]["z"][1] = 0.12
        with self.assertRaises(AssertionError):
            verify.verify_finite_reference(self.pc, self.ref)

    def test_rejects_self_consistent_d2_only_substitution(self):
        budget = self.pc["operator_perturbation_bounds"]
        result = self.pc["coupled_stability_certificate"]
        d2 = (1 + iv.mpf("1e-10")) * iv.mpf(budget["dD2_diagnostic_ub"])
        alt = iv.mpf(self.ref["rump_cholesky_dissipativity"]["sym_max_A0_ub"]) + d2
        budget.update(dA0_sym_iv=encode(d2), dA0_sym_ub=hi(d2))
        result.update(sym_max_A0_true_iv=encode(alt), sym_max_A0_true_ub=hi(alt))
        with self.assertRaises(AssertionError):
            verify.verify_finite_comparison(self.pc, self.ref)

    def test_rejects_stale_summary_or_wrong_frequency(self):
        for field, value in (("direct_true_profile_ub", 53.99), ("z", [-0.035, 0.12]),
                             ("inverse_residual_ub", 1.0), ("woodbury_neumann_q_ub", 0.0)):
            pc = deepcopy(self.pc)
            points = pc["coupled_stability_certificate"]["resolvent_bounds_true_profile"]
            points["t0"][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify.verify_finite_comparison(pc, self.ref)

    def test_profile_endpoints_and_grid(self):
        cap = record("a025_multipanel_cap.json")
        stage_b = record("part2_unconditional_morse0_cert.json")
        verify.verify_profile_endpoints(cap)
        verify.verify_transport_domain(cap, stage_b)
        stage_b["reference_deltas_iv"]["y_c_pow"] = 160
        with self.assertRaises(AssertionError):
            verify.verify_transport_domain(cap, stage_b)
        cap["z_bar_exact"][180][0] ^= 1
        with self.assertRaises(AssertionError):
            verify.verify_profile_endpoints(cap)

    def test_isolated_finite_run_never_falls_back_to_archived_reference(self):
        import certify_coupled_a025 as producer
        import skeptic_verify_coupled as checker
        import os
        missing = verify.CERT_DIR / "missing-reference"
        # Fail fast even on regression, before matrix assembly or any writes.
        with patch.dict(os.environ, {"HQSW_CERT_DIR": str(missing)}), \
             patch.object(producer, "load_step1_profile", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError) as error:
                producer.main()
            self.assertEqual(error.exception.filename, str(missing / "step3_dwr_iv_cert.json"))
        with patch.object(checker, "OUT_DIR", missing), \
             patch.object(checker, "build_5panel_float_evaluator", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError) as error:
                checker.main()
            self.assertEqual(error.exception.filename, str(missing / "step3_dwr_iv_cert.json"))

    def test_box_rejects_quarter_alpha_shortcut(self):
        from hqsw_interval import decode, lo
        box = record("a025_box_continuation_cert.json")
        params = box["estimated_parameters"]
        wrong = decode(params["tilde_c_l"]["exact_iv"]) / 2 - 1
        params["tilde_c_theta"] = {"exact_iv": encode(wrong), "lo": lo(wrong), "hi": hi(wrong)}
        with self.assertRaises(AssertionError):
            verify.verify_box_scaling(box)

    def test_legacy_box_is_diagnostic(self):
        box = record("a025_box_continuation_cert.json")
        report = record("skeptic_part1_box.json")
        verify.verify_legacy_box(box, report)
        box["tier"] = "interval_cap"
        with self.assertRaises(AssertionError):
            verify.verify_legacy_box(box, report)

    def test_legacy_helper_imports_and_small_collocation(self):
        import certify_part1_alpha_box as legacy
        seed = json.loads((verify.SCRIPTS_DIR / "box_anchor50.json").read_text())
        model = legacy.MultiPanelBoxIV(seed["edges_frac"], [4]*5, nq_smooth=4, nq_int=4)
        self.assertEqual(model.dim, 27)
        x = iv.mpf("0.25")
        self.assertIn(iv.mpf("1.5"), legacy.iv_cheb_eval([iv.mpf(2), iv.mpf(1)], x))
        self.assertEqual(legacy.invert_J_mid_mp([[iv.mpf(2)]])[0][0], iv.mpf("0.5"))
        self.assertEqual(len(legacy.make_bj_evaluator([iv.mpf(1)], 3, True)(x)), 4)
