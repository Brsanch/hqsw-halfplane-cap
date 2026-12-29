"""Small analytic cases and rejection tests independent of the archived blob."""

import unittest
from fractions import Fraction as F

if __package__:
    from . import blocks as b
else:
    import blocks as b


class BlockTests(unittest.TestCase):
    def encloses(self, interval, x):
        lo, hi = interval.bounds()
        self.assertLessEqual(lo, x)
        self.assertLessEqual(x, hi)
        self.assertLess(hi - lo, F("1e-80"))

    def test_exact_encoding(self):
        self.assertEqual(b._entry([1, 7, -4]), F(-7, 16))
        for invalid in (
            [0, 2, -3],
            [True, 1, -3],
            [0, 0, -1],
            [0, 1, -513],
            [1, 2],
            [1, 0, 0],
        ):
            with self.assertRaises(ValueError):
                b._entry(invalid)

    def test_signed_product_and_identity(self):
        a = b._Matrix([[F(1, 3), F(2, 7)], [F(-1, 6), F(1, 7)]])
        v = [F(-3), F(7, 2)]
        self.assertEqual(a.weights, [F(1, 2), F(3, 7)])
        self.assertEqual(a.norm(v), 1)
        self.assertEqual(a.norm(v, 1), 0)
        self.assertEqual(a.norm(v, 0), 2)
        with self.assertRaises(ValueError):
            a.norm(v[:-1])

    def test_outward_signs_and_constants(self):
        self.encloses(b._box(F(-1, 3)) * b._box(F(-7, 3)), F(7, 9))
        self.encloses(b._box(F(1, 13)).inverse(), 13)
        self.encloses(b._box(F(4, 9)).root(), F(2, 3))
        self.encloses(b._exp_negative(b._log_ratio(F(1, 3))), F(1, 2))
        lo, hi = b._pi().bounds()
        self.assertLess(F(103993, 33102), lo)
        self.assertLess(hi, F(355, 113))
        with self.assertRaises(ValueError):
            b._I(-1, 1).inverse()
        with self.assertRaises(ValueError):
            b._I(-1, 1).root()

    def test_finite_moments(self):
        # x = cos^2(theta/2) gives 2/(1-4k^2) on [0,1].
        for k, value in enumerate(b._finite(F(0), F(1), 64)):
            self.encloses(value, F(2, 1 - 4 * k * k))
        vals = b._finite(F(1), F(4), 1)
        self.encloses(vals[0], 2)
        self.encloses(vals[1], F(-2, 9))

    def test_mellin_and_parameter_derivative(self):
        self.assertEqual(b._chebyshev(2), (1, -8, 8))
        polys = [b._chebyshev(j) for j in range(3)]
        known = [(1, -1), (0, F(1, 2)), (F(-1, 3), F(1, 9))]
        for (v, dv), (exact, slope) in zip(b._mellin(F(0), polys), known, strict=True):
            self.encloses(v, exact)
            self.encloses(dv, slope)
        v, dv = next(b._mellin(F(3, 7), polys))
        self.encloses(v, F(7, 10))
        self.encloses(dv, F(-49, 100))

    def test_scalar_projection_and_mutations(self):
        # Constant 7/8 on [0,4], zero beyond. Integral 7/2 is p-independent.
        z = [F(0)] * b.SIZE
        for start in b.OFFSETS[:-1]:
            z[start] = F(7, 8)
        z[-2:] = [F(".8775"), F("3.15")]
        _, f, j = b._scalar_rows(z)
        self.encloses(f[1], F(7, 8) - b.PIN)
        self.encloses(j[0][229], 1)
        self.assertEqual(j[1], [b._box(int(i == 131)) for i in range(b.SIZE)])

        def box_data(row):
            intervals = [value.bounds() for value in row]
            return [(x + y) / 2 for x, y in intervals], [
                (y - x) / 2 for x, y in intervals
            ]

        fm, fr = box_data(f)
        jm, jr = map(list, zip(*(box_data(row) for row in j), strict=True))
        result = b._check_scalars(z, fm, jm, fr, jr)
        self.assertEqual(result["jacobian_entries"], 462)
        jm[1][-1] = F(1, 10**60)
        with self.assertRaisesRegex(ValueError, "Jacobian 1,230"):
            b._check_scalars(z, fm, jm, fr, jr)
        jm[1][-1] = F(0)
        fm[0] += F(1, 10**35)
        with self.assertRaisesRegex(ValueError, "residual 0"):
            b._check_scalars(z, fm, jm, fr, jr)

    def test_trial_mode_cancellation(self):
        coeffs = [F(1), F(1), F(-2)]
        self.assertEqual(b._multiply_mode(coeffs, 1), [F(1, 2), 0, F(1, 2), -1])

    def test_trial_mode_crossings(self):
        # 2I on retained modes, I elsewhere. Test exactly at 12/13, 64/65
        # and 66/67 for a retained T_32 and omitted t*T_34 on panel 1.
        class Scaled:
            weights = [F(2)] * b.SIZE

            def norm(self, v):
                return 2 * sum(map(abs, v))

        t = F(1, 100)
        signed = [F(0)] * 32 + [F(1)]
        moduli = signed + [F(0), t]
        actual = b._cost_squared(Scaled(), 1, signed, moduli, t)
        expected = (1 + t) ** 2 / 66
        for k in range(1, 67):
            c = F(3, 2) if k <= 64 else F(1)
            c += 45 * t if k <= 12 else F(3, 2) * t
            expected += (c / k) ** 2
        self.assertEqual(actual, expected)

    def test_trial_requires_upper_bounds(self):
        trial = [[F(0)] * (n + 1) for n in b.TRIAL]
        zero = [F(0)] * b.SIZE
        z = zero.copy()
        z[228] = F(1)
        with self.assertRaisesRegex(ValueError, "retained trial mismatch"):
            b._comparison(None, z, zero, trial)
        trial[-1][-1] = F("1.42e-17")
        with self.assertRaisesRegex(ValueError, "trial tail"):
            b._comparison(None, zero, zero, trial)


if __name__ == "__main__":
    unittest.main()
