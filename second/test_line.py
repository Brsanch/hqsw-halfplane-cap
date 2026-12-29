"""Tests of log-line bin indexing, arithmetic enclosures, and exact Schur rejection."""

import unittest
from unittest.mock import patch
from fractions import Fraction as Q
from math import factorial

from second import line
from second.test_join import center_v3


class TestLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.center = center_v3()

    def test_abscissa(self):
        part = sum(Q(1, factorial(i)) for i in range(70))
        lo, hi = line._exp(4096)
        self.assertLessEqual(Q(lo, line.GRID), part)
        self.assertGreaterEqual(Q(hi, line.GRID), part + Q(2, factorial(70)))
        self.assertLess(hi - lo, 1 << 30)
        t = Q(7, 17)
        self.assertEqual(
            line._value([Q(1), Q(2), Q(3), Q(4)], t),
            1 + 2 * t + 3 * (2 * t * t - 1) + 4 * (4 * t**3 - 3 * t),
        )

    def test_left_and_right_clamping(self):
        # Enumerate every possible source cell by varying both starting cell
        # (including outside the finite grid) and the endpoint of each lag.
        v = [5, 2, 11, 3, 7, 1]
        n = len(v) - 1

        def clamp(k):
            return min(n, max(k, 0))

        for b in (list(range(2, 2 * n + 2)), list(range(2 * n, 0, -1))):
            expected = []
            for row in range(n + 1):
                ans = 9 * max(v)
                for lag, mass in enumerate(b, -n):
                    values = [
                        v[clamp(k + lag + d)]
                        for k in range(-n, 2 * n + 1)
                        if clamp(k) == row
                        for d in (0, 1)
                    ]
                    ans += mass * max(values)
                expected.append(ans)
            self.assertEqual(line._convolve(v, b, 9), expected)

    def test_first_panel_tail(self):
        # exp(-95/32) lies beyond the first panel endpoint 1/20.
        with patch.object(line, "START", -96):
            with self.assertRaisesRegex(ValueError, "first panel tail"):
                line._coefficients(self.center)

    def test_strict_ratio(self):
        # Constant unit multipliers and weights give exactly sum(b) + tail in UNITs.
        a = [line.UNIT] * 577
        b = [1] * 1152
        w = [1] * 577
        tail = 7 * line.UNIT // 5 - sum(b)
        good = line._certify(a, a, b, tail - 1, w)
        self.assertEqual(good, [Q(7, 5) - Q(1, line.UNIT)] * 577)
        with self.assertRaisesRegex(ValueError, "7/5"):
            line._certify(a, a, b, tail, w)
        with self.assertRaisesRegex(ValueError, "positive"):
            line._certify(a, a, b, tail - 1, w[:-1] + [0])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            line._certify(a, a, b[1:], tail - 1, w)

    def test_reject_bad_parameters(self):
        with self.assertRaisesRegex(ValueError, "subdivisions"):
            line._masses(24)
        for index, value in ((-2, Q(7, 8)), (-1, Q(318, 100)), (0, Q(4)), (180, Q(1))):
            changed = self.center.copy()
            changed[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                line._coefficients(changed)

    def test_replay(self):
        for parts in (16, 32):
            with self.subTest(parts=parts):
                report = line.verify(self.center, parts)
                self.assertEqual(report["rows"], 577)
                self.assertEqual(report["signed_bins"], 1152)
                self.assertEqual(len(report["weights"]), 577)
                score = Q(report["max_ratio"])
                self.assertLessEqual(score, Q(report["max_ratio_upper"]))
                self.assertLess(score, Q(7, 5))
                self.assertTrue(all(Q(x) <= score for x in report["tail_ratios"]))
                self.assertEqual(len(report["tail_ratios"]), 2)
                self.assertGreater(min(report["weights"]), 0)
                self.assertLess(Q(report["joint_lag_tail"]), Q("0.000247"))


if __name__ == "__main__":
    unittest.main()
