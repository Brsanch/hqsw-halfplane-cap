"""Interval quadrature data tests."""
import unittest
import numpy as np
from mpmath import iv
from part2_real_boxes import Box
import part2_node_bounds as nb
import part2_b1_truncation as b1


class Nodes(unittest.TestCase):
    def setUp(self):
        iv.dps = 50

    def test_rule(self):
        t,w,b = nb.main_rule(8,3,np.array([-1.,1.,3.]))
        self.assertTrue(np.all(np.diff(t.l)>0))
        self.assertEqual(b.l.shape,(2,8,4))
        self.assertTrue(np.all(w.l>0))

    def test_angular_interpolator(self):
        x,w,E,t,wg = nb.angle_rule(8,6,6)
        for i in range(8):
            for j in range(6):
                q = sum(E[i,j,k] for k in range(8))
                self.assertTrue(q.l<=1<=q.h)

    def test_basis(self):
        u = np.array([[-1.,.25,1.]])
        x = nb.basis_box(Box(u),24,Box(1))
        for j,a in enumerate(u[0]):
            for k,q in enumerate(nb.sequence(iv.mpf(float(a)),24)):
                y = q*iv.sqrt(iv.mpf(2*k+1)/2)
                self.assertTrue(iv.mpf(float(x.l[0,j,k]))<=y.a and iv.mpf(float(x.h[0,j,k]))>=y.b)

    def test_complex_self_integral(self):
        from part2_zref_deltas import _self_ellipse_radius
        left,right = iv.mpf(1),iv.mpf(4)
        u = iv.mpc("0.95","0.1")
        z = left+(right-left)*(1+u)/2
        rho = _self_ellipse_radius(z,left,right)
        self.assertGreater(float(rho.a),1.28)
        for x in (left,right):
            for k in range(17):
                w = z+(x-z)*(iv.mpf(k)/16)**2
                t = 2*(w-left)/(right-left)-1
                a,b = iv.mpc(1),t
                for n in range(2,33):
                    a,b = b,2*t*b-a
                    self.assertLess(float(abs(b).b),float((rho**n).a))

    def test_ellipse_and_fold(self):
        t = b1._ellipse(128)
        for k,x in ((0,iv.mpf(41)/40),(-1,-iv.mpf(41)/40)):
            self.assertTrue(t.il[k]<=0<=t.ih[k])
            self.assertTrue(iv.mpf(float(t.rl[k]))<=x.a and iv.mpf(float(t.rh[k]))>=x.b)
        eligible = b1._original_sheet(t)
        self.assertFalse(eligible[0] or eligible[-1])
        self.assertTrue(eligible[64])
        self.assertFalse(b1._original_sheet(b1.CBox(-1.,-.99,.1,.2)))

    def test_angular_coefficients(self):
        t,c = nb.angular_transform(12)
        # Constant nodal data have normalized constant coefficient
        # sqrt(2) and all other Legendre coefficients zero.
        for j in range(12):
            a = sum(c[j,k] for k in range(12))
            x = iv.sqrt(2) if not j else iv.mpf(0)
            self.assertTrue(iv.mpf(float(a.l))<=x.a and iv.mpf(float(a.h))>=x.b)

    def test_common_inverse_domain(self):
        d = b1._RootDomain()
        d.add(b1.CBox(-2.,-1.,-.125,.25))
        d.add(b1.CBox(1.,2.,-.25,.125))
        d.add(b1.CBox(-.25,.25,-.5,.375))
        self.assertEqual(d.hull(),[(-1024,128),(-128,256),(128,256),(1024,128)])
        with self.assertRaises(ArithmeticError):
            d.add(b1.CBox(0.,0.,-1.6,.1))

    def test_complex_exp_and_log(self):
        for x in (-15.,-.2,0.,2.,59.):
            for y in (-1.35,-.4,0.,.71,1.25):
                z = b1.CBox.from_complex(complex(x,y))
                w = z.exp()
                a = iv.exp(iv.mpc(x,y))
                for l,h,t in ((w.rl,w.rh,a.real),(w.il,w.ih,a.imag)):
                    self.assertTrue(iv.mpf(float(l))<=t.a and iv.mpf(float(h))>=t.b)
                r = w.log_rhp()
                self.assertTrue(r.rl<=x<=r.rh and r.il<=y<=r.ih)

    def test_cis(self):
        d = np.array([-31.,-4.,0.,.78,1.,9.,31.])
        c,s = nb.cis_bounds(Box(d))
        for j,x in enumerate(d):
            for f,y in ((iv.cos,c),(iv.sin,s)):
                z = f(float(x))
                self.assertTrue(iv.mpf(float(y.l[j]))<=z.a and iv.mpf(float(y.h[j]))>=z.b)


if __name__=="__main__":
    unittest.main()
