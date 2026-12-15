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
        self.proof["conditional_on"] = []
        with self.assertRaisesRegex(ValueError, "hypothesis"):
            skeptic.replay(self.stage, self.proof)


if __name__ == "__main__":
    unittest.main()
