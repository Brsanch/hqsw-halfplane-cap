"""Standalone checks. Only the center is used from v3, no trial witness."""

import hashlib
import json
from second.inputs import blob, V3
import unittest
from fractions import Fraction as Q
from math import comb
from pathlib import Path

if __package__:
    from . import bounds as b
else:
    import bounds as b


def center_fixture():
    raw = blob(
        Path(__file__).resolve().parents[1], V3, "scripts/a025_center_dyadics.json"
    )
    if (
        hashlib.sha256(raw).hexdigest()
        != "b9c35d50b7e1663bb31f6bb771c365290a5beadaf7ba8f75b4bc8c54ca859e46"
    ):
        raise ValueError("v3 center bytes")
    return [(-1) ** s * m * Q(2) ** e for s, m, e in json.loads(raw)]


class BoundsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.center = center_fixture()

    def setUp(self):
        self.panels, self.p, self.lam = b.split(self.center)
        # Synthetic envelopes exercise the inequalities and are not joined trials.
        self.trial = [
            list(map(abs, row)) + [Q(0)] * n
            for row, n in zip(self.panels, (2, 2, 2, 2, 64))
        ]

    def test_outward(self):
        for x in (Q(0), Q(1, 4), Q(2), Q(1, 3), Q("1e-90")):
            lo, hi = b.sqrt_bounds(x)
            self.assertLessEqual(lo * lo, x)
            self.assertGreaterEqual(hi * hi, x)
            self.assertLessEqual(hi - lo, Q(1, 2**96))
        self.assertEqual(b.sqrt_bounds(Q(4)), (2, 2))
        lo, hi = b.exp_bounds(Q(1))
        self.assertTrue(Q("2.71828") < lo < hi < Q("2.71829"))
        self.assertEqual(b.units_up(Q(1, 3), 100), 34)
        self.assertEqual(b.units_up(Q(1, 4), 100), 25)
        for bad in (Q(-1), Q(42)):
            with self.assertRaises(ValueError):
                b.exp_bounds(bad)

    def test_pin_and_exponents(self):
        edit = self.center.copy()
        edit[131] += Q(1, 2**400)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            b.verify(edit, self.trial)
        with self.assertRaisesRegex(ValueError, "shape"):
            b.split(self.center[:-1])
        for value in (Q(".877") + b.SHIFT, Q(".878") - b.SHIFT):
            with self.assertRaisesRegex(ValueError, "shifted"):
                b.complex_ball(self.panels, value, self.lam)

    def test_elevation(self):
        # Compare with the three-term Chebyshev recurrence before elevation.
        row = self.panels[1]
        coefficients = b.bernstein(row, 1)
        for t in (Q(0), Q(1, 7), Q(3, 5), Q(1)):
            z = 2 * t - 1
            prev, cur = Q(1), z
            direct = row[0]
            for value in row[1:25]:
                direct += value * cur
                prev, cur = cur, 2 * z * cur - prev
            elevated = sum(
                c * comb(24, i) * t**i * (1 - t) ** (24 - i)
                for i, c in enumerate(coefficients)
            )
            self.assertEqual(elevated, direct + b.EPS * (13 - t) / 16)

    def test_positive_failures(self):
        for i, k, offset, reason in (
            (0, 1, Q(".1"), "descent"),
            (0, 25, b.EPS, "finite margin"),
            (2, 0, b.EPS, "left join"),
            (4, 0, Q(".01"), "far join"),
            (4, 48, Q(".01"), "far amplitude"),
        ):
            with self.subTest(reason=reason):
                changed = [row.copy() for row in self.panels]
                changed[i][k] += offset
                with self.assertRaisesRegex(ValueError, reason):
                    b.positivity(changed, self.p, self.lam)

    def test_bad_envelopes(self):
        for bad in (Q(-1), 0.1, True):
            self.trial[4][-1] = bad
            with self.assertRaisesRegex(ValueError, "magnitudes"):
                b.projection(self.trial)
        self.trial[4].pop()
        with self.assertRaisesRegex(ValueError, "length"):
            b.projection(self.trial)

    def test_last_mode_and_change_of_weight(self):
        self.trial[4][-1] = Q("1.419e-17")
        extra, prices = b.projection(self.trial)
        self.assertEqual(extra, 19 * Q("1.419e-17"))
        self.assertLess(b.weighted_residual(extra, prices), Q("3.5e-16"))
        self.trial[4][-1] = Q(0)
        self.trial[0][-1] = Q("1.419e-17")
        with self.assertRaisesRegex(ValueError, "weighted residual"):
            b.verify(self.center, self.trial)
        self.trial[0][-1] = Q("1.42e-17")
        with self.assertRaisesRegex(ValueError, "trial budgets"):
            b.projection(self.trial)

    def test_degree_thirteen_leaks(self):
        self.trial[0][13] += Q(".001")
        with self.assertRaisesRegex(ValueError, "omitted source 0"):
            b.verify(self.center, self.trial)

    def test_conditional_arithmetic(self):
        result = b.verify(self.center, self.trial)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["omitted_start"], [65, 33, 33, 49, 49])
        self.assertEqual(result["omitted_weights"], [100, 100, 100, 100, 20])
        upper = result["normalized_omitted_le_1e-12"]
        self.assertEqual(len(upper), 5)
        for cost, lo, hi in zip(
            upper,
            (729504, 694566, 631024, 390528, 440506),
            (729505, 694567, 631026, 390529, 440507),
        ):
            self.assertTrue(lo * 10**6 < cost < hi * 10**6)
        self.assertEqual(Q(result["image_ratio_le"]), Q(".98475"))
        self.assertEqual(Q(result["target_image_ratio_le"]), Q(27711, 31000))
        self.assertEqual(Q(result["ordinary_ball_weighted_lipschitz_le"]), Q(".95"))


if __name__ == "__main__":
    unittest.main()
