"""Boundary and tamper tests for the true-profile nonlinear estimates."""

from fractions import Fraction as F
import json
import unittest
from unittest.mock import patch

import certify_part3_stageb as producer
import skeptic_part3_stageb as skeptic


class StageBTests(unittest.TestCase):
    def setUp(self):
        self.stage = json.loads(producer.ENERGY.read_bytes())
        self.proof = json.loads(producer.ARCHIVE.read_bytes())

    def test_required_spectral_assumptions(self):
        from spectral_scope import require_scope
        for item in (self.stage, self.proof):
            self.assertEqual(item["spectral_scope"]["theorem_status"], "conditional")
            self.assertEqual(set(item["spectral_scope"]["assumptions"]), {"weighted_K2", "reference_transfer"})
            for missing in ("weighted_K2", "reference_transfer"):
                scope = item["spectral_scope"]
                reduced = {k: v for k, v in scope["assumptions"].items() if k != missing}
                with patch.dict(scope, {"assumptions": reduced}), self.assertRaisesRegex(ValueError, "spectral"):
                    skeptic.replay(self.stage, self.proof)
        with self.assertRaisesRegex(ValueError, "spectral"):
            require_scope({})
        with self.assertRaisesRegex(ValueError, "spectral"):
            require_scope({"spectral_scope": {"theorem_status": "unconditional"}})

    def test_rebuild(self):
        self.assertEqual(self.proof, producer.verify(self.stage))
        skeptic.replay(self.stage, self.proof)

    def test_compatibility_record_unused(self):
        del self.stage["part3_compatibility"]
        self.assertEqual(self.proof, producer.verify(self.stage))

    def test_no_legacy_projection_or_energy(self):
        for rows, key, bad in (
            (self.stage["projections"][0], "projection_ub", "47.059"),
            (self.stage["projections"][1], "projection_ub", "24.464"),
            (self.stage["energy"], "C_P_ub", "185829.55"),
            (self.stage["energy"], "c_P_lb", ".03299999999999999999999999"),
            (self.stage, "beta", ".035"),
        ):
            with self.subTest(key=key), patch.dict(rows, {key: bad}), self.assertRaises(ValueError):
                producer.derive(self.stage)

    def test_dyadic_center_and_radius(self):
        cap = json.loads(producer.PROFILE.read_bytes())
        # A single coefficient below 1.01, but the exact radius makes
        # the claimed panel norm false even with every other entry zero.
        cap["z_bar_exact"][:65] = [[0, (101 << 80) // 100, -80]] + [[0, 0, 0]] * 64
        with self.assertRaisesRegex(ValueError, "panel l1"):
            producer.inputs(cap, self.stage)

    def test_adverse_radii(self):
        for case in [
            dict(init=F("1e-28")),
            dict(boot=F("1e-22")),
            dict(boot=F("1e-25")),
            dict(kappa=F("2e-13")),
        ]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                producer.closure(**case)

    def test_strict_integrability_window(self):
        for weight in (F(1), F(3, 2)):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "integrability"):
                producer.evolution(weight, F("1e-10"))
        data = producer.evolution(F(31, 25), F("1e-10"))
        self.assertEqual(F(data["origin_margin"]), F("0.26"))
        self.assertEqual(F(data["tail_margin"]), F("0.24"))

    def test_strict_continuation_gap(self):
        threshold = F("1e-4")
        with self.assertRaisesRegex(ValueError, "continuation threshold"):
            producer.evolution(producer.WEIGHT, threshold)
        h = threshold - F("1e-49")
        data = producer.evolution(producer.WEIGHT, h)
        self.assertEqual(F(data["continuation_gap_lb"]), F("1e-49"))

    def test_evolution_margins_outward(self):
        e = self.proof["evolution"]
        c = self.proof["closure"]
        gap = F("1e-4") - c["S"] * F(c["delta_boot"])
        self.assertLessEqual(F(e["continuation_gap_lb"]), gap)
        self.assertGreaterEqual(F(e["local_inverse_perturbation_ub"]), 504 * F("1e-4"))
        for key, direction in (
            ("local_inverse_perturbation_ub", -1),
            ("continuation_gap_lb", 1),
            ("tail_margin", 1),
            ("origin_margin", 1),
            ("weight", 1),
            ("H_threshold", 1),
        ):
            bad = str(F(e[key]) + direction * F("1e-44"))
            with self.subTest(key=key), patch.dict(e, {key: bad}), self.assertRaises(ValueError):
                skeptic.replay(self.stage, self.proof)

    def test_tampered_archive(self):
        for group, key, bad in (
            ("closure", "initial_energy_sqrt_ratio_ub", ".064"),
            ("closure", "integrated_rates_ub", "1e-26"),
            ("closure", "image_ratio_ub", ".49"),
            ("closure", "margin_lb", ".0129000000000000000001"),
            ("closure", "C_cubic", 10**20),
            ("coupling", "linear_cross_ub", 10**12),
            ("coupling", "effective_gap_lb", ".025"),
            ("profile", "D3_ub", "-.024999999999999999999999"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(self.proof[group], {key: bad}),
                self.assertRaises(ValueError),
            ):
                skeptic.replay(self.stage, self.proof)
        self.proof["conditional_on"] = ["Hypothesis 1"]
        with self.assertRaisesRegex(ValueError, "legacy assumption"):
            skeptic.replay(self.stage, self.proof)


if __name__ == "__main__":
    unittest.main()
