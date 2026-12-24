"""Boundary and arithmetic checks for the Stage B winding certificate."""
from fractions import Fraction
import json
import unittest

from mpmath import iv, mp
import numpy as np

import certify_part2_winding as cw
import part2_winding_space as ws
from part2_real_boxes import Box


class WindingTests(unittest.TestCase):
    def setUp(self):
        self.old = iv.dps, mp.dps
        iv.dps, mp.dps = 60, 80
        self.cert = json.loads(cw.ARCHIVE.read_text())

    def tearDown(self):
        iv.dps, mp.dps = self.old

    def test_published_mesh_and_typed_counts(self):
        cw.check_record(self.cert)
        for key, value in (("quadrature_nodes", 251599), ("quadrature_nodes", 251601),
                           ("columns", "560"), ("original_count", 2.0),
                           ("radius", 22), ("radius", 24)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                cw.check_record({**self.cert, key: value})
        self.cert["segments"][0]["left"] = False
        with self.assertRaises(ValueError):
            cw.check_record(self.cert)

    def test_no_gap_or_shortcut(self):
        segments = self.cert["segments"]
        with self.assertRaises(ValueError):
            cw.summary(segments[:-1])
        segments[-1]["right"] = 20
        with self.assertRaises(ValueError):
            cw.summary(segments)

    def test_error_terms_cannot_be_dropped(self):
        row = self.cert["segments"][0]
        for key in cw.FIELDS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                cw.margin(0, row["right"], {**row, key: "500"})
            with self.assertRaises(ValueError):
                cw.margin(0, row["right"], {**row, key: "-0.001"})

    def test_archive_reconstruction_guard(self):
        rows = self.cert["segments"]
        vals = [np.array([float(row[k])*.5 for row in rows]) for k in cw.FIELDS]
        cw.check_bounds(self.cert, (self.cert["quadrature_nodes"], *vals))
        with self.assertRaises(ValueError):
            cw.check_bounds(self.cert, (1, *vals))
        vals[2][-1] = 1
        with self.assertRaises(ValueError):
            cw.check_bounds(self.cert, (self.cert["quadrature_nodes"], *vals))

    def test_rounding(self):
        for x in [1.e-28, .1, .9999999999999999, 1.e-5]:
            self.assertGreaterEqual(Fraction(cw.coarse(x)), Fraction(x)*6/5)

    def test_product_includes_cross_uncertainties(self):
        a = Box([[1., -2.]], [[1.00001, -1.9999]])
        b = Box([[2.], [1.]], [[2.0001], [1.1]])
        z = ws.dot(a, b)
        for aa in (a.l, a.h):
            for bb in (b.l, b.h):
                value = sum(Fraction(x)*Fraction(y) for x,y in zip(aa[0], bb[:,0]))
                self.assertLessEqual(Fraction(z.l.item()), value)
                self.assertGreaterEqual(Fraction(z.h.item()), value)

    def test_multiply_z_keeps_highest_mode(self):
        c = np.array([1., 0., 2., 0.], dtype=complex).reshape(1,1,4,1)
        zc = ws.multiply_z(Box(ws.pack(c)), np.array([1., 3.]))
        # (2+s)(1+2T2) has coefficients 2, 2, 4, 1.
        self.assertTrue(np.all(zc.l[0,0,:,0,1] <= [2,2,4,1]))
        self.assertTrue(np.all(zc.h[0,0,:,0,1] >= [2,2,4,1]))
        c[0,0,-1,0] = 1j
        with self.assertRaises(ValueError):
            ws.multiply_z(Box(ws.pack(c)), np.array([1., 3.]))

    def test_odd_kernel_powers(self):
        s = np.array([2.**-32, .125, .75, 1., 4., 2.**24])
        cols = ws.shapes(Box(s))
        for i, v in enumerate(s):
            t = mp.mpf(float(v))
            b = 1/(1-1j*t)
            exact = [(b**4).imag, 4*t*(b**5).real, (b**3).real,
                     (b**3.5).imag, (b**2.5).real, (b**1.5).imag]
            for field, q in zip(cols, exact):
                self.assertTrue(float(field.l[i]) <= q <= float(field.h[i]))

    def test_real_kernel_integrals(self):
        # Direct quadrature only as a diagnostic against sign or scale errors.
        t = mp.mpf(".75")
        b = 1/(1-1j*t)
        k = 5*mp.pi*mp.sqrt(2)/16
        def g(y):
            return (1/(1-1j*y)**4).imag
        def kernels(y):
            d = abs(t-y)
            return (1/mp.sqrt(d)-1/mp.sqrt(t+y),
                    2*(mp.sqrt(t+y)+mp.sign(y-t)*mp.sqrt(d)),
                    4*((t+y)**1.5-d**1.5)/3)
        exact = [k*(b**3.5).imag, k*(b**2.5).real/2.5, k*(b**1.5).imag/3.75]
        with mp.workdps(38):
            self.assertLess(abs(mp.quad(g, [t,mp.inf]) - (b**3).real/3), 1.e-15)
            for j, value in enumerate(exact):
                approx = mp.quad(lambda y: kernels(y)[j]*g(y), [0,t,2,mp.inf])
                self.assertLess(abs(approx-value), 1.e-15)
