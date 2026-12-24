"""Small exact and adversarial checks of the contour witnesses."""
import json
import math
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from mpmath import iv

import part2_matrix_bounds as mb


class MatrixTests(unittest.TestCase):
    def setUp(self):
        iv.dps = 50

    def test_difference_rounding(self):
        x = np.array([[1+1j, 1j*2.**-600], [1.25, -2j]], dtype=complex)
        y = np.full_like(x, -2.**-54)
        sq = sum((Fraction(float(a))-Fraction(float(b)))**2
                 for a, b in zip(x.view(float).flat, y.view(float).flat))
        self.assertGreaterEqual(Fraction(mb.diff_up(x, y))**2, sq)
        self.assertGreater(mb.fro_up(np.array([2.**-600])), 0)
        for bad in [math.inf, math.nan]:
            with self.assertRaises(ValueError):
                mb.fro_up(np.array([bad]))

    def test_bad_factor_cannot_validate_low_svd(self):
        x = np.diag([3.+4j, 1.])
        self.assertGreaterEqual(mb.spectral_up(x), 5)
        with patch.object(mb, "svdvals", return_value=[1.]), \
             patch.object(np.linalg, "cholesky", return_value=np.zeros_like(x)):
            self.assertGreaterEqual(mb.spectral_up(x), 5)

    def test_full_turn_hidden_by_endpoint_wrapping(self):
        n = 128
        x = np.eye(n, dtype=complex)
        # (1+i/20)^128 makes a full positive turn along this chord.
        # Both principal endpoint arguments look close to zero.
        left = dict(M=x, R=x, inv_rump=1., eps_tot=0., rho_inv=0., arg_iv=iv.mpf(0))
        right = dict(M=x+.05j*x, inv_rump=1., eps_tot=0.,
                     arg_iv=n*iv.atan2(iv.mpf(.05), 1)-2*iv.pi)
        step = mb.polygon_step(left, right, 0.)
        self.assertEqual(step["shift"], -1)
        self.assertLess(step["sigma"], 1)
        with self.assertRaises(ArithmeticError):
            mb.polygon_step(left, right, 1.)
        with self.assertRaises(ArithmeticError):
            mb.phase_shift(left["arg_iv"], right["arg_iv"], iv.mpf([-7, 7]))

    def test_phase_on_imaginary_left_matrix(self):
        a = np.array([[1j]])
        b = a+.02
        left = dict(M=a, R=-a, inv_rump=1., eps_tot=0., rho_inv=0., arg_iv=iv.pi/2)
        right = dict(M=b, inv_rump=1., eps_tot=0., arg_iv=iv.atan2(1,iv.mpf(.02)))
        step = mb.polygon_step(left,right,0.)
        self.assertLess(step["phase_iv"][1],0.)
        self.assertEqual(step["shift"],0)

    def test_exact_parity_and_real_corners(self):
        self.assertEqual(mb.parity(np.eye(3)[[2, 0, 1]]), 1)
        self.assertEqual(mb.parity(np.eye(3)[[1, 0, 2]]), -1)
        with self.assertRaises(ValueError):
            mb.parity(np.ones((2, 2)))
        self.assertEqual(mb.count_turns(iv.pi, iv.mpf(0), [{"shift": 0}]), 1)
        with self.assertRaises(ArithmeticError):
            mb.count_turns(iv.pi/2, iv.mpf(0), [{"shift": 0}])

    def test_missing_segment_or_bad_transfer_fails(self):
        p = dict(delta_fro=.1,inv_end=1.,eps_end=.01,remainder=.01,
                 q=.1,sigma=.022,shift=0,phase_iv=[-.05,.05])
        a = dict(p,a=1.,b=0.,seg_c=.1,wpp=.5)
        row = dict(ta=0.,tb=20.,ok=True,inv_seg=2.,b_seg=.3,c_seg=.3,rho_seg=.3,d_seg=.25,seg_c=.3,polygon=p)
        cs = dict(arc_steps=[a],node_args=[[0.,0.]]*3,n_vert_points=2,n_vert_segments=1,
                  n_arc_points=2,n_arc_segments=1,R_c_star=20.,winding_count=0)
        tail = dict(vert_nodes_table=[dict(t=0.),dict(t=20.)],vert_segments_table=[row],iota_inflow=.005)
        cert = dict(contour_summary=cs,piece2_continuum_tail=tail)
        self.assertTrue(mb.replay_contour(cert))
        for record, field, value in (
            (row, "ok", "false"), (row, "ok", 1),
            (p, "shift", 0.0), (p, "shift", False), (a, "shift", False),
            (cs, "n_vert_points", 2.0), (cs, "n_arc_segments", True),
            (cs, "winding_count", False),
        ):
            with self.subTest(field=field, value=value), patch.dict(record, {field: value}):
                with self.assertRaises(ValueError):
                    mb.replay_contour(cert)
        for record,field,value in ((row,"tb",19.),(p,"shift",1),(p,"sigma",.001),
                                   (a,"a",.9),(row,"d_seg",.91),(row,"rho_seg",.2),(p,"eps_end",.003)):
            with patch.dict(record,{field:value}), self.assertRaises(ValueError):
                mb.replay_contour(cert)

    def test_archive_rejects_stale_module_and_missing_inflow(self):
        from check_part2_unconditional_morse0 import CERT_DIR, v6_stage_a_pins
        cert = json.loads((CERT_DIR / "part2_unconditional_morse0_cert.json").read_bytes())
        self.assertTrue(all(v6_stage_a_pins(cert).values()))
        with patch.dict(cert["input_hashes"], {"part2_integrals.py": "0"*64}):
            self.assertFalse(v6_stage_a_pins(cert)["module_hashes"])
        q3 = cert["piece3_interval_quadrature"]
        with patch.dict(q3,{"max_eps_total_vert":q3["max_eps_rump_vert"]}):
            self.assertFalse(v6_stage_a_pins(cert)["endpoint_maxima"])
        with patch.dict(q3["inverse_domains"][2],{"derivative_real_lb":0.}):
            self.assertFalse(v6_stage_a_pins(cert)["mesh_and_rules"])
        inflow = cert["piece2_continuum_tail"]["v6_constants"]["inflow"]
        del inflow["parts_ub"]["K1"]
        self.assertFalse(v6_stage_a_pins(cert)["inflow_split"])

    def test_arc_curvature(self):
        cost = mb.interpolation_remainder(1., .99, 1., 2., 20.)
        angle = .01*math.pi/2
        self.assertGreaterEqual(cost, 2*(20*angle**2/8+(20*angle)**2/4))


if __name__ == "__main__":
    unittest.main()
