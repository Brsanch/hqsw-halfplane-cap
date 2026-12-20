"""Check Part I input formats independently of the continuum reconstruction."""
from copy import deepcopy
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_q1_q4_a025 as check


CAP = "a025_multipanel_cap.json"


def read_cap():
    return json.loads((Path(__file__).resolve().parent.parent / "certs" / CAP).read_bytes())


class ExactInputs(unittest.TestCase):
    def test_two_dyadic_encodings(self):
        for t, expected in (([1, 3, -2], Fraction(-3, 4)), ([0, 5, 3], 40), ([0, 0, 0], 0)):
            endpoint = t + [t[1].bit_length()]
            self.assertEqual(check.dyadic_to_fraction(t), expected)
            self.assertEqual(check.dyadic_to_fraction(endpoint), expected)
            with self.assertRaises(ValueError):
                check._scale_dyadic_vec([endpoint])
            with self.assertRaises(ValueError):
                check._scale_dyadic_mat([[endpoint]])
        self.assertEqual(check._scale_dyadic_vec([[1, 3, -2], [0, 1, 1]]), ([-3, 8], -2))

    def test_exact_integer_types_before_conversion(self):
        for decode, valid in ((check.dyadic_to_fraction, [0, 1, 0, 1]),
                              (check.rat_pair_to_fraction, [0, 1])):
            for i, v in enumerate(valid):
                for impostor in (bool(v), str(v), float(v), v + 0.99, None):
                    bad = valid.copy()
                    bad[i] = impostor
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        decode(bad)
        for bad in ([0, 0.99, 0], [False, 1, 0], [0, "1", 0], [1, 1, 0.0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check._scale_dyadic_vec([bad])
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check._scale_dyadic_mat([[bad]])

    def test_canonical_finite_dyadics(self):
        for bad in ([1, 3], [1, 3, 0, 2, 0], [2, 1, 0], [0, -1, 0], [0, 2, -1],
                    [1, 0, 0], [0, 0, 1], [0, 0, -123, -1], [0, 0, -456, -2],
                    [0, 3, 0, 1], [0, 0, 0, 1], [0, 1, -1000000000], "010"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.dyadic_to_fraction(bad)

    def test_ordered_libmp_pair_only(self):
        lo, hi = [1, 1, 0, 1], [0, 0, 0, 0]
        self.assertEqual(check._exact_interval([lo, hi]), (-1, 0))
        for bad in ([lo], [lo, hi, hi], [hi, lo], [lo[:3], hi], [lo, hi[:3]], [lo, hi + [0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check._exact_interval(bad)

    def test_reduced_rational_pairs(self):
        self.assertEqual(check.rat_pair_to_fraction([-3, 4]), Fraction(-3, 4))
        for bad in ([1], [1, 2, 3], [1, 0], [1, -1], [6, 4], [0, 2], "01"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.rat_pair_to_fraction(bad)


class WitnessPins(unittest.TestCase):
    """Clip the fixture to the header consumed before matrix arithmetic."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "scripts").mkdir()
        (self.root / "certs").mkdir()
        self.cap = read_cap()
        self.center = deepcopy(self.cap["z_bar_exact"])
        self.seed = {k: self.cap[k] for k in ("N_list", "pin_panel", "edges_frac", "c_pin_frac", "alpha")}
        self.fdata = {"dim": 231, "schema": "hqsw_a025_part1_finite_data_v1",
                      "N_list": self.cap["N_list"].copy(), "z_bar": deepcopy(self.center)}
        self.write_inputs()

    def write_inputs(self):
        # Re-pin mutations to exercise the schema checks beyond the digest comparison.
        files = {
            check._CENTER: json.dumps(self.center).encode(),
            check._SEED: json.dumps(self.seed).encode(),
            check._WITNESS: gzip.compress(json.dumps(self.fdata).encode()),
        }
        hashes = {}
        for name in check._SOURCES:
            data = files.get(name, b"")
            (self.root / ("certs" if name == check._WITNESS else "scripts") / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        self.cap["source_hashes"] = hashes

    def read(self):
        (self.root / "certs" / CAP).write_text(json.dumps(self.cap))
        return check._read_witness(self.root)

    def test_complete_pins_and_digest(self):
        self.assertEqual(self.read()[0], self.fdata)
        hashes = self.cap["source_hashes"]
        for name in ("a025_center_dyadics.json", "step1_multipanel_newton50.json", "hqsw_interval.py"):
            expected = hashes.pop(name)
            with self.subTest(missing=name), self.assertRaises(ValueError):
                self.read()
            hashes[name] = "0" * 64
            with self.subTest(changed=name), self.assertRaisesRegex(AssertionError, "SHA-256"):
                self.read()
            hashes[name] = expected

    def test_witness_and_summary_cannot_replace_the_center(self):
        self.fdata["z_bar"][0][0] ^= 1
        self.cap["z_bar_exact"][0][0] ^= 1
        self.write_inputs()
        with self.assertRaisesRegex(AssertionError, "dyadic center"):
            self.read()

    def test_equal_boolean_in_any_center(self):
        for center in (self.cap["z_bar_exact"], self.fdata["z_bar"], self.center):
            sign = center[0][0]
            center[0][0] = bool(sign)
            self.write_inputs()
            with self.assertRaises(ValueError):
                self.read()
            center[0][0] = sign

    def test_metadata_types(self):
        for record, key, value in ((self.fdata, "dim", 231.0), (self.fdata, "schema", "v2"),
                                   (self.fdata["N_list"], 0, 64.0), (self.cap, "pin_panel", "3"),
                                   (self.seed, "c_pin_frac", [30647394, 100000000.0])):
            original = record[key]
            record[key] = value
            self.write_inputs()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read()
            record[key] = original


class SummaryInputs(unittest.TestCase):
    def test_display_bounds_and_both_endpoints(self):
        cap = read_cap()
        check._check_summary(cap)
        for entry in (cap["bounds"]["Y"], cap["radii_check"]["r_lo"],
                      cap["certified_parameters"]["lam0"], cap["Z1_by_panel"][0]["total"]):
            for endpoint in entry["exact_iv"]:
                bits = endpoint.pop()
                with self.assertRaises(ValueError):
                    check._check_summary(cap)
                endpoint.append(bits)
        for hi in (False, 0.0, float("nan"), float("inf")):
            cap["bounds"]["Y"]["hi"] = hi
            with self.subTest(hi=hi), self.assertRaises(ValueError):
                check._check_summary(cap)

    def test_corresponding_scalar_endpoints(self):
        cap = read_cap()
        intervals = check._check_summary(cap)
        bounds = cap["bounds"]
        fields = {"Y_tail": "Y_tail", "leak": "Z0_leak", "Z1": "Z1", "C2": "C2", "a": "A_l1"}
        data = {k: bounds[v]["exact_iv"][1][:3] for k, v in fields.items()}
        data["r_max"] = cap["radii_check"]["r_max"]["exact_iv"][0][:3]
        check._scalar_bounds(data, intervals)
        for key, triple in data.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check._scalar_bounds({**data, key: triple + [triple[1].bit_length()]}, intervals)
        data["r_max"] = cap["radii_check"]["r_max"]["exact_iv"][1][:3]
        with self.assertRaises(AssertionError):
            check._scalar_bounds(data, intervals)

    def test_each_lean_pair_is_validated(self):
        cap = read_cap()
        check._lean_bounds(cap)
        for pair in cap["lean_rationals"].values():
            den = pair[1]
            pair[1] = float(den)
            with self.assertRaises(ValueError):
                check._lean_bounds(cap)
            pair[1] = den


class DirectedSummary(unittest.TestCase):
    def test_upper_binary64(self):
        import math
        for x in [Fraction(3, 10), Fraction(1, 10), Fraction(1, 8), Fraction(1, 10**400)]:
            y = check.upper_float(x)
            self.assertGreaterEqual(y, x)
            self.assertLess(math.nextafter(y, -math.inf), x)


class ProfileClaims(unittest.TestCase):
    def test_exact_profile_projection(self):
        import verify_all as verify
        from a025_center import certified_center_strs
        cap = read_cap()
        verify.verify_profile_identity(cap)
        verify.verify_profile_limits(cap)
        coeffs, p, lam = certified_center_strs(cap)
        self.assertEqual(list(map(Fraction, coeffs + [p, lam])),
                         list(map(check.dyadic_to_fraction, cap["z_bar_exact"])))
        cap["z_bar_exact"][0][0] = False
        with self.assertRaises(ValueError):
            certified_center_strs(cap)
        with self.assertRaises(AssertionError):
            verify.verify_profile_identity(cap)

    def test_inward_component_with_unchanged_totals(self):
        root = Path(__file__).resolve().parent.parent
        data, original, digest = check._read_witness(root)
        for key in ("Y_fin", "Z0_fin", "Z0"):
            cap = deepcopy(original)
            zero = [0, 0, 0, 0]
            cap["bounds"][key] = {"exact_iv": [zero, zero], "lo": 0, "hi": 0}
            with self.subTest(field=key), patch.object(
                check, "_read_witness", return_value=(data, cap, digest)
            ), self.assertRaisesRegex(AssertionError, key + " upper endpoint"):
                check.verify_q1_q4(root, verbose=False)

    def test_claims_reject_changed_upper_bounds(self):
        import verify_all as verify
        for name in ("bounds", "Z1_by_panel", "certified_parameters", "radii_check"):
            cap = read_cap()
            fields = {"bounds": cap["bounds"]["Y"], "Z1_by_panel": cap["Z1_by_panel"][1]["total"],
                      "certified_parameters": cap["certified_parameters"]["p"],
                      "radii_check": cap["radii_check"]["S_r_hi"]}
            fields[name]["exact_iv"][1] = [0, 1, 0, 1]
            with self.subTest(name=name), self.assertRaises(AssertionError):
                verify.verify_profile_limits(cap)


if __name__ == "__main__":
    unittest.main()
