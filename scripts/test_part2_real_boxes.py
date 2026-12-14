"""Regression cases for the real-cell primitives and singular blocks."""
import math
import unittest

import numpy as np
from mpmath import iv

from part2_real_boxes import Box, panel_width, cheb_jet, gaussian_jets
from part2_integrals import Sums, _pair, propagation, span_tables


class BoxTests(unittest.TestCase):
    def setUp(self):
        iv.dps = 50

    def assert_contains(self,box,value):
        self.assertLessEqual(iv.mpf(float(box.l)),value.a)
        self.assertGreaterEqual(iv.mpf(float(box.h)),value.b)

    def test_elementary(self):
        for x in [-800.,-744.,-321.,-10.,-.3465,0.,.001,1.,21.,280.]:
            self.assert_contains(Box(x).exp(),iv.exp(x))
        for x in [1e-201,1e-96,.01,.5,1.,2.,3.99,1e200]:
            self.assert_contains(Box(x).log(),iv.log(x))
            self.assert_contains(Box(x).sqrt(),iv.sqrt(x))
        with self.assertRaises(ZeroDivisionError):
            1/Box(-1,1)

    def test_unequal_widths(self):
        x = Box([-3.,-2.1,-2.,-.5,.8,1.2],[ -2.5,-2.,-2.,.5,1.2,2.])
        a = panel_width(x,[-3.,-2.,1.])
        np.testing.assert_array_equal(a[:5],np.nextafter([1.,3.,3.,3.,3.],np.inf))
        self.assertEqual(a[-1],0.)

    def test_shifted_chebyshev_endpoints(self):
        # T2(2t-1) = 8t^2-8t+1. Jets use ordinary Taylor coefficients.
        dc = [[iv.mpf(0),iv.mpf(0),iv.mpf(1)],[iv.mpf(0),iv.mpf(8)],
              [iv.mpf(16)]]+[[iv.mpf(0)]]*5
        for x in (0.,.5,.875,1.):
            a = cheb_jet(dc,Box(x))
            self.assert_contains(a[0],iv.mpf(8*x*x-8*x+1))
            self.assert_contains(a[1],iv.mpf(16*x-8))
            self.assert_contains(a[2],iv.mpf(8))

    def test_gaussian_cancellation(self):
        sys = dict(centers=np.array([-1.,1.]),sig_g=1.5,
                   C_u=np.array([[1.,1.],[-1.,1.]]),C_v=np.eye(2),
                   D_shift=np.diag([1.5,.5]))
        a = gaussian_jets(Box(np.array([0.])),sys)
        self.assert_contains(a["U0"][0],iv.mpf(0))
        self.assert_contains(a["dU0"][0],-2*iv.exp(-iv.mpf(1)/4.5)/2.25)

    def test_span_and_propagation(self):
        x = Box(np.array([1.,6.,3.,2.,3.]))
        d = dict(v=x, v1=x, al=x, dal=x, W=Box(np.ones(5)),
                 t=Box(np.arange(5),np.arange(1,6)))
        self.assertEqual(dict(span_tables(d))["v"][2,0].h,6.)
        p = propagation(d,4.)
        for i in range(4):
            self.assertGreaterEqual(iv.mpf(float(p.h[i])),iv.exp(i-3))

    def test_touching_cells_both_orientations(self):
        # x(t)=1+t, v=1, odd kernel with unit coefficients. Compare
        # each block with its integral on normalized constant functions.
        t = Box([0., .0625], [.0625, .1875])
        zero, one = Box(np.zeros(2)), Box(np.ones(2))
        d = {name: zero for name in (
            "a1 a3 a4 d1 d3 d4 e1 e3 e4 dal eal db eb D dD v1 xv2 "
            "U0 U1 V0 V1 dU0 dU1 dV0 dV1 ddU0 ddU1 ddV0 ddV1"
        ).split()}
        d.update(x=1+t, t=t, v=one, W=one, H=one, al=one, be=one,
                 n=1/(1+t), loc=one)
        d["spans"] = dict(span_tables(d))
        widths = [.0625, .125]
        sums = Sums(np.array(widths))
        _pair(d, slice(0, 2), slice(0, 2), sums, 0., {})
        def power(x):
            return x*iv.sqrt(x)
        for i, a in enumerate(widths):
            for j, b in enumerate(widths):
                u = 2 + float(t.l[i]) + float(t.l[j])
                singular = 2*power(a) if i == j else power(a+b)-power(a)-power(b)
                regular = power(u+a+b)-power(u+a)-power(u+b)+power(u)
                exact = 4*(singular-regular)/(3*iv.sqrt(a*b))
                entry = float(sums.compare["K2"][i,j])
                self.assertTrue(math.isfinite(entry))
                self.assertGreaterEqual(iv.mpf(entry), exact.b)

    def test_schur_weights_both_directions(self):
        s = Sums(np.array([1.,4.]))
        for j in (0,1):
            s.begin(slice(j,j+1),slice(1-j,2-j))
            s.add("off",Box(np.array([[2.]])))
        # The two blocks both have norm 4. Scalar Schur uses
        # max weighted row and column sums equal to 8.
        self.assertGreaterEqual(s.finish()["off"],8.)
        self.assertLess(s.finish()["off"],8.00000001)


if __name__ == "__main__":
    unittest.main()
