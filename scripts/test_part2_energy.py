"""Checks for the Stage B adjoint, residues and line transfer."""

from fractions import Fraction
import json
import unittest

from mpmath import iv, mp
import numpy as np

import certify_part2_energy as ce
import part2_adjoint as adj
from part2_real_boxes import Box


class EnergyTests(unittest.TestCase):
    def setUp(self):
        self.old = mp.dps, iv.dps
        mp.dps, iv.dps = 90, 75
        self.cert = json.loads(ce.ARCHIVE.read_bytes())
        self.ext = json.loads(ce.sr.RESULT.read_bytes())

    def tearDown(self):
        mp.dps, iv.dps = self.old

    def test_adjoint_poles_are_ordered_and_typed(self):
        rows = self.cert["adjoint"]
        ce.adjoint_lines(rows)
        with self.assertRaises(ValueError):
            ce.adjoint_lines([rows[1], rows[0], *rows[2:]])
        for key, value in (("order", True), ("order", 1.0), ("left", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ce.adjoint_lines([{**rows[0], key: value}, *rows[1:]])

    def test_log_kernel_scaling_and_orientation(self):
        for sign in (-1, 1):
            for t in [2.0**-95, 2.0**-9, 0.125, 0.25, 4.0, 20.0]:
                u = sign * mp.mpf(t)
                x = mp.exp(u)
                g = abs(x - 1)
                H = [
                    int(sign < 0),
                    1 / mp.sqrt(g) - 1 / mp.sqrt(x + 1),
                    2 * (mp.sqrt(x + 1) - sign * mp.sqrt(g)),
                    4 * ((x + 1) ** 1.5 - g**1.5) / 3,
                ]
                for j, k in enumerate(adj.kernels(Box(t), sign)):
                    exact = H[j] * mp.exp((adj.ALPHA[j] - adj.DEGREE[j]) * u)
                    self.assertLessEqual(float(k.l), exact)
                    self.assertGreaterEqual(float(k.h), exact)

    def test_integrated_hats(self):
        # Include the asymmetric indicator and the singular central hat.
        n = 9
        weights = adj.weights(n)
        h = mp.mpf(adj.H)
        for m in (-7, -3, -1, 0, 1):
            q = weights[0][n - 1 + m]
            exact = (
                0
                if m > 0
                else mp.quad(
                    lambda x: mp.exp(x / 2) * (1 - abs(x / h - m)),
                    [(m - 1) * h, m * h, min(m + 1, 0) * h],
                )
            )
            self.assertLessEqual(float(q.l), exact)
            self.assertGreaterEqual(float(q.h), exact)

        def tip(u, sign):
            if abs(u) < mp.mpf("1e-35"):
                return 2
            x = sign * u * u
            return (
                2
                * u
                * mp.exp(mp.mpf(".875") * x)
                * (1 - u * u / h)
                * (1 / mp.sqrt(abs(mp.expm1(x))) - 1 / mp.sqrt(1 + mp.exp(x)))
            )

        exact = sum(mp.quad(lambda u: tip(u, sign), [0, mp.sqrt(h)]) for sign in (-1, 1))
        q = weights[1][n - 1]
        self.assertLessEqual(float(q.l), exact)
        self.assertGreaterEqual(float(q.h), exact)

    def test_toeplitz_product(self):
        k = Box([1.0, -1.0, 0.75, 2.0, 5.0], [1.0, -1.0, 0.751, 2.0, 5.0])
        f = Box([[-1.0], [3.0], [4.0]], [[-0.99], [3.0], [4.0]])
        actual = adj.apply_hat(k, f)
        for a in (k.l, k.h):
            for b in (f.l, f.h):
                for i in range(3):
                    exact = sum(Fraction(a[2 + j - i]) * Fraction(b[j, 0]) for j in range(3))
                    self.assertLessEqual(Fraction(actual.l[i, 0]), exact)
                    self.assertGreaterEqual(Fraction(actual.h[i, 0]), exact)

    def test_hermite_interior_and_join(self):
        # The linear interpolant vanishes at both endpoints.
        u, v, d = adj.hermite(Box([0.0, 0.0]), Box([1.0, -1.0]))
        self.assertGreaterEqual(u.h[0], adj.H / 4)
        self.assertLessEqual(d.l[0], -2 / adj.H)
        self.assertGreaterEqual(d.h[0], -2 / adj.H)
        # A corner has zero second derivative on either open side.
        m = (Box([1.0]), Box([0.0]), Box([0.0]))
        q = (Box([0.0]), Box([-1.0], [1.0]), Box([0.0]))
        self.assertGreaterEqual(adj.interpolation(m, q, False).h[0], adj.H / 2)

    def test_shift_error_covers_both_cells(self):
        f = np.zeros(14)
        f[6] = 1.0
        bound = adj.stencil(Box(f), Box(np.zeros(len(f) - 1)))
        for i in range(12):
            # At the two half offsets the product interpolant differs by
            # one fourth of the second difference.
            e = abs(f[i] - 2 * f[i + 1] + f[i + 2]) / 4
            self.assertGreaterEqual(min(bound.h[i : i + 2]), e)

    def test_adjoint_cover_and_outward_export(self):
        rows = self.cert["adjoint"]
        vals = [[float(Fraction(row[k]) * Fraction(9, 10)) for k in ce.KEYS] for row in rows]
        ce.check_trials(rows, vals)
        for j in range(len(rows)):
            for i, k in enumerate(ce.KEYS):
                original = vals[j][i]
                vals[j][i] = float(np.nextafter(float(rows[j][k]), np.inf))
                with self.assertRaises(ValueError):
                    ce.check_trials(rows, vals)
                vals[j][i] = original
        with self.assertRaises(ValueError):
            ce.adjoint_lines(rows[1:])
        rows[-1]["left"] = 0.8
        with self.assertRaises(ValueError):
            ce.adjoint_lines(rows)

    def test_printed_boundary_sum_and_line_transfer(self):
        # Reconstruct the boundary total before either factor is rounded to print.
        stage = json.loads(ce.sr.SOURCE.read_bytes())
        winding = json.loads(ce.cw.ARCHIVE.read_bytes())
        _, low, _, multiplier = ce.vertical(stage, winding, ce.adjoint_lines(self.cert["adjoint"]))
        k = iv.mpf(".999999999")
        self.assertEqual(ce.upper(low), self.cert["low_band_ub"])
        self.assertEqual(ce.upper(multiplier), self.cert["high_multiplier_ub"])
        boundary = low + iv.mpf(multiplier)**2 / (2*k)
        band = self.cert["energy"]
        self.assertEqual(ce.upper(boundary), band["boundary_band_ub"])
        self.assertEqual((band["boundary_band_ub"], band["poisson_spill_ub"]),
                         ("42443.31598", "2364.26810"))
        subtotal = Fraction(band["boundary_band_ub"]) + Fraction(band["poisson_spill_ub"])
        self.assertEqual(subtotal, Fraction("44807.58408"))
        self.assertLess(subtotal, Fraction("44807.585"))
        # Independent positive formula for the two L2 pole corrections.
        total = iv.sqrt(iv.mpf("44807.58408"))
        for j, row in enumerate(self.cert["projections"]):
            a, b = j + iv.mpf(".03"), j + iv.mpf(".04")
            total += iv.mpf(row["projection_ub"])*(b-a) / iv.sqrt(2*a*b*(a+b))
        self.assertLess((total**2).b, iv.mpf("53003.587"))
        paper = (ce.sr.ROOT / "paper/hqsw_halfplane_a025_cap.tex").read_text()
        for text in (self.cert["low_band_ub"], self.cert["high_multiplier_ub"],
                     "42443.31598+2364.26810=44807.58408<44807.585",
                     "53003.587+19031.925", "44807.585+19031.925"):
            self.assertIn(text, paper)
        for stale in ("26409.724", "42444.777"):
            self.assertNotIn(stale, paper)

    def test_finite_transfer_and_single_tail(self):
        result = ce.energy_bounds(iv.mpf(100), self.cert["projections"], self.ext)
        h = mp.mpf(".005")
        base = 100 + 383**2 * h * (1 + mp.log(46 / h)) / mp.pi
        exact = mp.sqrt(base)
        for j, row in enumerate(self.cert["projections"]):
            a, b = mp.mpf(".03") + j, mp.mpf(".04") + j
            exact += mp.mpf(row["projection_ub"]) * (b - a) / mp.sqrt(2 * a * b * (a + b))
        tail = mp.mpf(self.ext["woodbury"]["two_sided_integral_ub"])
        for k, v in [
            ("finite_ub", exact**2),
            ("whole_line_ub", exact**2 + tail),
            ("stable_finite_ub", base),
            ("C_P_ub", base + tail),
        ]:
            diff = mp.mpf(result[k]) - v
            self.assertGreaterEqual(diff, 0)
            self.assertLess(diff, 0.000011)
        self.ext["woodbury"]["radius"] = 100
        with self.assertRaises(ValueError):
            ce.energy_bounds(iv.mpf(100), self.cert["projections"], self.ext)

    def test_residue_and_damped_tail_rounding(self):
        rows = self.cert["adjoint"]
        results = ce.projections(rows, [[iv.mpf(1), iv.mpf(".25")]] * 2)
        for j, row in enumerate(results):
            p = mp.mpf(".035") + j
            mass = 2 * p * (6 + p) ** 2 / (3 * mp.pi * 23**3)
            self.assertGreaterEqual(mp.mpf(row["leading_ub"]), 1 + 11 * mass)
            self.assertGreaterEqual(mp.mpf(row["error_ub"]), mp.mpf(".25") + 110 * mass)
            a, b = [mp.mpf(v.b) for v in ce.dual(rows[j], iv.mpf("240.26"))]
            exact = (1 + 11 * mass) * (mp.sqrt(2) * b if j == 0 else a + b) + (j + 0.5) * (
                0.25 + 110 * mass
            ) * mp.sqrt(a**2 + b**2)
            self.assertGreaterEqual(mp.mpf(row["projection_ub"]), exact)

    def test_part3_is_a_real_threshold(self):
        data = self.cert
        check = ce.p3.margins(data["projections"], data["energy"], iv.mpf(".033"))
        self.assertEqual(check, data["part3_compatibility"])
        for k in ("C_P_ub", "projection_ub"):
            with self.assertRaises(ValueError):
                ce.p3.margins(
                    [dict(p, **{k: "1e10"}) for p in data["projections"]],
                    dict(data["energy"], **{k: "1e10"}),
                    iv.mpf(".033"),
                )
