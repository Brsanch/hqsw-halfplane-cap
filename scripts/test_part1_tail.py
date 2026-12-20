"""Regression checks for E5 self-panel weights and E6 parameter derivatives."""
import unittest

from mpmath import iv, mp

import rigorous_part1_bounds as bounds


Q = iv.mpf
Jet = bounds.BiDualIV


class TailTests(unittest.TestCase):
    def setUp(self):
        self.previous = mp.dps, iv.dps
        mp.dps, iv.dps = 50, 35

    def tearDown(self):
        mp.dps, iv.dps = self.previous

    def assert_contains(self, outer, inner):
        self.assertLessEqual(outer.a, inner.a)
        self.assertGreaterEqual(outer.b, inner.b)

    def test_panel_zero_signed_near_integral(self):
        # Both signs of phi-theta=h*u² give cos(65*phi)=cos(u²)>=1/2.
        # Also |s-t|<=h*u²/2, so |dphi|/sqrt(|s-t|)>=2*sqrt(2*h) du.
        h = Q(1) / 65
        theta = 32 * iv.pi / 65
        phi = theta + Q([-1, 1]) * h
        s, t = iv.sin(theta / 2) ** 2, iv.sin(phi / 2) ** 2
        ss = iv.sqrt(s + t)
        common = t * min(Q(1), (t / s).a) * iv.sin(phi) / (ss * (ss + iv.sqrt(h / 2)))
        lower = (2 * iv.sqrt(2 * h) * common).a
        self.assertGreater(lower, Q(".15477"))

        # The original panel-zero box had a spurious upper bound below .02427.
        a = Q(".25")
        cell = a + (iv.pi - a) * Q([28, 29]) / 64
        self.assert_contains(cell, theta)
        for angle in (theta, cell):
            upper = bounds._finite_self_near(angle, h, Q(0), Q(1)).b
            self.assertGreaterEqual(upper, lower)
            self.assertLess(upper, Q(".36"))

    def test_endpoint_jacobians(self):
        # At either endpoint the surviving side integrates |dt|/sqrt(|s-t|)
        # exactly to 2*sin(h/2). In particular u=0 has no 0/0 singularity.
        h = Q(1) / 49
        exact = 2 * iv.sin(h / 2)
        for theta in (Q(0), iv.pi):
            weights = [w for _, _, _, w in bounds._self_near_geometry(theta, h)]
            total = sum(weights, Q(0))
            self.assertGreaterEqual(total.b, exact.b)
            self.assertLess(total.b, Q("1.4") * exact.a)

    def test_finite_near_against_exact_constant_input(self):
        # Integrate xi*((|x-xi|)^(-1/2)-(x+xi)^(-1/2))/x by primitives.
        for a, b, k in [("0", "1", 65), (".05", ".25", 33), (".25", "1", 33), ("1", "4", 49)]:
            width = Q(b) - Q(a)
            theta, h = iv.pi / 2, Q(1) / k
            x = Q(a) + width / 2

            def primitive(sign):
                xi = Q(a) + width * iv.sin((theta + sign * h) / 2) ** 2
                d = sign * (xi - x)
                return (2 * iv.sqrt(d) * (sign * x + d / 3)
                        + 2 * iv.sqrt(x + xi) * (x - (x + xi) / 3)) / x

            exact = primitive(1) - primitive(-1)
            upper = bounds._finite_self_near(theta, h, Q(a), width).b
            self.assertGreater(exact.a, 0)
            self.assertGreaterEqual(upper, exact.b)
            self.assertLess(upper, Q("1.05") * exact.a)

    def test_far_spacing_and_positive_near_subintervals(self):
        theta, h, q = iv.pi / 2, Q(1) / 49, Q("5.3")
        y = Q(".5")
        x = iv.sqrt(17 * y ** (-q) - 1)
        self.assert_contains(bounds._far_spacing_factor(y, y, 2 * x, q),
                             17 * q * y ** (-q - 1) / (2 * x))
        lower = Q(0)
        for sign in (-1, 1):
            # Integrate only the outer half on either side. No singular point
            # is included, so direct interval evaluation suffices.
            phi = theta + sign * h * Q([".5", 1])
            t = iv.sin(phi / 2) ** 2
            xi = iv.sqrt(17 * t ** (-q) - 1)
            kernel = 1 / iv.sqrt(abs(x - xi)) - 1 / iv.sqrt(x + xi)
            lower += (h * iv.sin(phi) * t ** (-3 * q / 4) * kernel / 4).a
        self.assertGreater(lower.a, 0)
        self.assertGreaterEqual(bounds._far_self_near(theta, h, q, Q(1)).b, lower.a)

    def test_joint_weight(self):
        # Index 1 has already been charged as a low mode.
        weight = bounds._cs_high_and_tail([Q(0), Q(99), Q(1), Q(3)], 1)
        iv.dps = 65
        self.assert_contains(weight, iv.sqrt((Q(2) / iv.pi) * (Q(5) / 4 + Q(1) / 3)))

    def test_mixed_collar_derivatives(self):
        p = Q(".87767257881668")
        d0 = Q(2) ** (-30)
        for d1, d2 in [(0, 1), (1, 0), (1, 7)]:
            wide = Jet(p + Q([-1, 1]) * Q("1e-6"), d1, d2)
            gamma = ((wide - Q(".5")) / 2).inv() - 1
            bound = bounds._mono_pow_zero_collar_bd(d0, gamma, Q(17))
            exact_gamma = ((Jet(p, d1, d2) - Q(".5")) / 2).inv() - 1
            exact = Jet(d0).pow_iv(exact_gamma) / 17
            for field in ("v", "d1", "d2", "d12"):
                self.assert_contains(getattr(bound, field), getattr(exact, field))
            if d1 == 0:
                self.assertGreater(exact.d2.a, Q("2.76e-38"))
                self.assertEqual(bound.d1.b, 0)

    def test_signed_finite_source(self):
        y = Q(".76")
        q = ((Jet(Q(".87767257881668"), 1, 1) - Q(".5")) / 2).inv()
        x = (Jet(y).pow_iv(-q) * 17 - 1).sqrt()
        factor = (x * y).inv()

        def kernel(xi):
            return ((x - xi).sqrt().inv() - (x + xi).sqrt().inv()) * xi * factor

        self.assertLess(kernel(Q("1.5")).d12.b, 0)
        self.assertGreater(kernel(Q("2.75")).d12.a, 0)

        def primitive(xi):
            a, b = x - xi, x + xi
            return (a.sqrt() * (a / 3 - x) + b.sqrt() * (x - b / 3)) * 2

        # The profile perturbation may have opposite signs on [0,2] and
        # [2,4]. Its negative is admissible too. Test all four components.
        exact = (primitive(4) - primitive(2) * 2 + primitive(0)) * factor
        u = 1 - y
        bound = bounds._finite_source_jet_bd(x, (x - 4) / u, u) * factor
        for field in ("v", "d1", "d2", "d12"):
            outer, inner = getattr(bound, field), getattr(exact, field)
            self.assert_contains(outer, inner)
            self.assert_contains(outer, -inner)
            self.assertEqual(outer.a, -outer.b)


if __name__ == "__main__":
    unittest.main()
