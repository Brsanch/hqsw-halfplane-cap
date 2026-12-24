"""The historical degree-27 calculation can only support an arithmetic diagnostic."""
from fractions import Fraction
import json
import unittest

from check_q1_q4_a025 import dyadic_to_fraction
import certify_part2_continuum_morse0 as driver
import skeptic_part2_continuum_morse0 as replay


class HybridScopeTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((replay.CERT_DIR / "part2_continuum_morse0_cert.json").read_bytes())
        self.report = json.loads((replay.CERT_DIR / "skeptic_part2_continuum.json").read_bytes())

    def test_record_and_replay_are_diagnostic(self):
        replay.require_diagnostic_scope(self.record, self.report)
        for obj in (self.record, self.report):
            self.assertEqual(obj["tier"], "diagnostic")
            self.assertIn("100, 50 and 10", " ".join(obj["unverified_assumptions"]))

    def test_reject_proof_labels_or_missing_assumptions(self):
        for obj, key in ((self.record, "verdict"), (self.report, "skeptic_verdict")):
            for change in ({"tier": "interval_cap"}, {key: "CERTIFIED_PASS"},
                           {"mission": "Spectral proof"}, {"theorem_status": "computer_assisted"},
                           {"unverified_assumptions": obj["unverified_assumptions"][1:]}):
                with self.subTest(record=key, change=change), self.assertRaises(ValueError):
                    replay.require_diagnostic_scope(
                        self.record | change if obj is self.record else self.record,
                        self.report | change if obj is self.report else self.report,
                    )

    def test_reject_different_degree(self):
        self.record["discretization"]["p_max"] = 24
        with self.assertRaises(ValueError):
            replay.require_diagnostic_scope(self.record, self.report)

    def test_radius_covers_exact_upper_endpoint(self):
        profile = json.loads((replay.CERT_DIR / "a025_multipanel_cap.json").read_bytes())
        raw = profile["radii_check"]["r_lo"]["exact_iv"]
        self.assertGreaterEqual(Fraction(self.record["discretization"]["r_lo_ub"]),
                                dyadic_to_fraction(raw[1], size=4))

    def test_strict_interval_decoders(self):
        raw = [[0, 1, 0, 1], [0, 2**301 + 1, -301, 302]]
        for decode in (driver.decode_exact_iv, replay.decode_iv):
            self.assertEqual(decode({"exact_iv": raw})._mpi_, tuple(map(tuple, raw)))
            for malformed in (raw[::-1], [[False, 1, 0, 1], raw[1]], [raw[0], [0, 1, 1, 3]]):
                with self.assertRaises(ValueError):
                    decode({"exact_iv": malformed})

    def test_invalid_angles(self):
        for pair in ([True, 1], [0, float("inf")], [1, 0], [0, 1, 2]):
            with self.assertRaises(ValueError):
                replay.angle(pair)


if __name__ == "__main__":
    unittest.main()
