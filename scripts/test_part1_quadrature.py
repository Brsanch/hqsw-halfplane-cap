"""Regression checks for the profile rules, directed endpoints and fixed budgets."""
from fractions import Fraction
from unittest import TestCase, mock

from mpmath import iv, mp

import certify_part1_pointwise_a025 as driver
import rigorous_part1_velocity as v
from rigorous_part1_bounds import _get_B_antideriv_table


class ProfileQuadrature(TestCase):
    def setUp(self):
        self.addCleanup(setattr, iv, "dps", iv.dps)
        self.addCleanup(setattr, mp, "dps", mp.dps)
        iv.dps, mp.dps = 38, 90

    def test_exact_center_and_constant(self):
        z = driver.frozen_center()
        self.assertEqual(len(z), 231)
        self.assertTrue(all(a.a == a.b for a in z))
        # The proof uses the AGM bracket, this is a high precision cross-check.
        self.assertIn(mp.gamma(mp.mpf(1) / 4)**2 / (2 * mp.pi**2), driver.kernel_constant())

    def test_directed_acos(self):
        for s in ("-1", "-0.9999999999999999999999999999", "-0.23", "0", "0.51", "1"):
            self.assertIn(mp.acos(mp.mpf(s)), v.iv_acos_nowrap(iv.mpf(s)))
        self.assertIn(mp.pi, v.iv_acos_nowrap(iv.mpf([-2, -1])))
        with self.assertRaises(ValueError):
            v.iv_acos_nowrap(iv.mpf([2, 3]))

    def test_owner(self):
        for a, b, node in (("2.9", "3", "2.99"), ("2.9", "3.1", "2.999"),
                           ("3.94", "3.96", "3.949"), ("3.96", "3.999", "3.99"), ("4", "4", "4")):
            box = iv.mpf([a, b])
            self.assertEqual(v._rule_owner(None, iv.mpf(node), box), v._rule_owner(None, box, None))
        for node, box in ((2, [1, 1.5]), (0, [0, 1]), (4, [3, 4]), (4, [4, 5])):
            with self.assertRaises(ValueError):
                v._rule_owner(None, iv.mpf(node), iv.mpf(box))
        for bad in ([0, .125], [.5, 2]):
            with self.assertRaises(ValueError):
                v._rule_owner(iv.mpf(bad), None, None)
        self.assertEqual(v._rule_owner(None, iv.mpf([0, .25]), None), 3)

    def test_far_junction_cell_and_last_sliver(self):
        lo = iv.mpf(".25") + (iv.pi - iv.mpf(".5")) * 11 / 24
        hi = iv.mpf(".25") + (iv.pi - iv.mpf(".5")) * 12 / 24
        box = iv.sin(iv.mpf([lo.a, hi.b]) / 2)**2
        for x in v.iv_gl_certified(80, dps=38)[0]:
            y = iv.sin((lo + hi + x * (hi - lo)) / 4)**2
            self.assertLess(2 * y.b, 1)
            self.assertEqual(v._far_target_split(v._rule_owner(y, None, box)), 1)
        top = 1 - iv.mpf(2)**-55
        self.assertEqual(v._far_c2_points(top), [top, iv.mpf(1)])
        self.assertEqual(v._far_c2_points(iv.mpf(1)), [iv.mpf(1)])

    def test_production_split_both_inner_integrators(self):
        z = driver.frozen_center()
        p = z[-2]
        args = (v.iv_gl_certified(42, dps=38), v.iv_gl_certified(26, dps=38), driver.kernel_constant())
        y, box = iv.mpf(".48"), iv.mpf([".445", ".5"])
        with mock.patch.object(v, "_far_target_split", wraps=v._far_target_split) as split:
            v.far_panel_basis_row_iv(y, None, p, 48, *args, certify_rem=False, owner=box)
            v.eval_u_far_poly_dual_p(y, None, v.DualIV(p, iv.mpf(1)), z[180:229],
                                    *args, certify_rem=False, owner=box)
            self.assertEqual(split.call_args_list, [mock.call(box), mock.call(box)])

    def test_antiderivative_cache(self):
        coeffs = [iv.mpf(1)]
        self.assertEqual(_get_B_antideriv_table(coeffs, 0)[0][0], 1)
        coeffs[0] = iv.mpf(2)
        self.assertEqual(_get_B_antideriv_table(coeffs, 0)[0][0], 2)

    def test_rational_limits(self):
        args = list(map(iv.mpf, ("2.25e-16", ".87", "4.82e7", "1e-6")))
        y, z, z2, lo, hi = driver.choose_lean_rationals(*args)
        self.assertEqual((lo, hi), (Fraction("3.1e-15"), Fraction("1.8e-9")))
        for r in (lo, hi):
            self.assertLess(Fraction(101, 100) * (y / r + z + z2 * r), 1)
        for i, bad in enumerate(("2.32000000000000000001e-16", ".88000000000000000001",
                                 "49600000.000000000001", "1.79e-9")):
            with self.subTest(i=i), self.assertRaises(ValueError):
                driver.choose_lean_rationals(*args[:i], iv.mpf(bad), *args[i+1:])

    def test_arcsine_candidates_and_secant_range(self):
        from rigorous_part1_bounds import _iv_asin_full, _pow_secant_dual
        x = iv.mpf([".1", ".3"])
        for seed in (4, -5, None):
            fn = mp.asin if seed is None else lambda z: mp.mpf(seed)
            with mock.patch.object(mp, "asin", side_effect=fn):
                result = _iv_asin_full(x)
            self.assertIn(mp.asin(mp.mpf(".1")), result)
            self.assertIn(mp.asin(mp.mpf(".3")), result)
        with self.assertRaises(AssertionError):
            _pow_secant_dual(v.DualIV(iv.mpf(".00001")), iv.mpf("3.99"))
