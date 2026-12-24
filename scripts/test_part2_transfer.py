"""Boundary cases for the joined-reference and positive-matrix estimates."""
from fractions import Fraction as F
import json
import math
import unittest
from unittest.mock import patch

from mpmath import iv, mp
import numpy as np

import analytic_iv_bounds as aib
import check_part2_transfer as transfer
import certify_part2_lyapunov_riesz as lr
import part2_zref_deltas as joined
from part2_integrals import Sums, _pair, span_tables, weighted_norm
from part2_real_boxes import Box
from part2_matrix_bounds import replay_contour


class TransferChecks(unittest.TestCase):
    def setUp(self):
        self.precision = iv.dps, mp.dps
        iv.dps, mp.dps = 40, 55

    def tearDown(self):
        iv.dps, mp.dps = self.precision

    def test_exact_parameters_beyond_working_precision(self):
        cap = json.loads(aib.A025_CERT_PATH.read_bytes())
        data = [*cap["certified_parameters"].values(), cap["radii_check"]["r_lo"]]
        for entry in data:
            if isinstance(entry, dict) and "exact_iv" in entry:
                actual = aib.decode_exact_iv(entry)
                self.assertEqual([list(x) for x in actual._mpi_], entry["exact_iv"])

    def test_adjacent_binary_endpoints(self):
        a, b = .5, math.nextafter(.5, 1)
        result = aib.eval_cheb_01_box_iv([iv.mpf(0), iv.mpf(1)], [iv.mpf(2)],
                                         [iv.mpf(0)], a, b)
        self.assertLessEqual(result.a, 0)
        self.assertGreaterEqual(result.b, 2*iv.mpf(b)-1)
        with self.assertRaises(ValueError):
            aib.eval_cheb_01_box_iv([], [], [], -2, -1)

    def test_velocity_extrema_before_binary_rounding(self):
        # These endpoints differ by less than one ulp of the binary64 export.
        step = iv.mpf(2)**-80
        a, b = 1 + step, 1 + 2*step
        self.assertEqual(lr.hi(a), lr.hi(b))
        self.assertEqual(lr.lo(a), lr.lo(b))
        for cells in ([a, b], [b, a]):
            self.assertEqual(lr.velocity_extrema(cells), (a.a, b.b))

    def test_velocity_cell_selection(self):
        cap = json.loads(aib.A025_CERT_PATH.read_bytes())
        stage = json.loads(transfer.SOURCE.read_bytes())
        profile = joined.build_ivp_from_zref(cap, joined.build_localized_c3_zref(cap), dps=40)
        gb = aib.certify_global_profile_bounds_iv(profile, n_sub=120)
        with patch.object(lr, "velocity_extrema", wraps=lr.velocity_extrema) as select:
            ball = lr.compute_iv_profile_ball_bounds(
                dict(cap=cap, ivp=profile, gb=gb, deltas=stage["reference_deltas_iv"]))
        select.assert_called_once()
        cells, = select.call_args.args
        self.assertEqual(len(cells), 4*80 + 120)
        low, high = lr.velocity_extrema(cells)
        self.assertTrue(all(low <= x.a and high >= x.b for x in cells))
        self.assertEqual(lr.lo(low), ball["v_over_x_min_lb"])
        self.assertEqual(ball["delta_K_op_ub"], stage["ball_perturbation_lr"]["delta_K_op_ub"])

    def test_normalized_nonnegative_gram(self):
        m = np.array([[0, 3], [4, 0]], dtype=np.float32)
        witness = {}
        norm = weighted_norm(m, np.array([1., 4.]), witness)
        self.assertGreaterEqual(norm, 4)
        self.assertLess(norm, 4.01)
        for a, b, r in zip(witness["weight"], witness["gram_upper"], [16,9]):
            self.assertLessEqual(r*F(a), F(b))
            self.assertLessEqual(F(b), F(norm)**2*F(a))
        for bad in (0, -1, math.nan, math.inf):
            with self.assertRaises(ArithmeticError):
                weighted_norm(m, np.array([bad, 1.]))
        with self.assertRaises(ArithmeticError):
            weighted_norm(-m, np.ones(2))

    def test_independent_cells_and_gram(self):
        d = {"x": Box([1, 2, 3], [2, 3, 5]), "v": Box([1, 1, 1]),
             "al": Box([1, 1, 1]), "be": Box([1, 1, 1]), "dt": Box([1, 1, 2])}
        ids = np.arange(3)
        blocks = transfer.positive_blocks(d, ids, ids)
        self.assertGreaterEqual(blocks[0, 0], math.sqrt(8))
        self.assertGreaterEqual(blocks[2, 2], 4)
        self.assertGreaterEqual(blocks[0, 2], math.sqrt(2)*(1-1/math.sqrt(5)))
        w = dict(weight=[1., 2., 3.], gram_upper=[1000.]*3)
        transfer.check_gram(d, w, chunk=2)
        w["gram_upper"][1] = 0
        with self.assertRaisesRegex(ValueError, "Gram image"):
            transfer.check_gram(d, w, chunk=2)

    def test_touching_blocks_collect_singular_coefficient_last(self):
        # A regular positive term and an inverse square root share a
        # multiplier in [1,2]. A large negative regular term follows.
        # The norm bound must use 1 for the first term and 2 for the root.
        zero, one = Box([0.]), Box([1.])
        d = {name: zero for name in (
            "a1 d1 d3 d4 e1 e3 e4 dal eal db eb D dD v1 xv2 "
            "U1 V0 V1 dU0 dU1 dV1 ddU0 ddU1 ddV0 ddV1"
        ).split()}
        h = 1/64
        t = Box([0.], [h])
        d.update(x=1+t, t=t, v=one, W=one, H=one, al=one, be=Box([1.],[2.]),
                 n=1/(1+t), loc=one, U0=2*one, dV0=400*one, a3=one, a4=100*one)
        d["spans"] = dict(span_tables(d))
        sums = Sums(np.array([h]))
        _pair(d, slice(0,1), slice(0,1), sums, 0., {})
        regular = 1200 - (1/math.sqrt(2+2*h) + 200*(math.sqrt(2)-math.sqrt(h)))
        self.assertGreaterEqual(sums.sc["dk_one"][0][0]/h,
                                regular+2*math.sqrt(8/h)-1e-10)

    def test_exterior_and_contour_table(self):
        stage = json.loads(transfer.SOURCE.read_bytes())
        p = stage["piece1_outer_half_plane"]
        q = stage["piece2_continuum_tail"]
        e = stage["piece3_interval_quadrature"]
        c = stage["contour_summary"]
        r = json.loads(transfer.SOURCE.with_name("part2_stageb_resolvent.json").read_bytes())
        self.assertEqual((c["n_vert_segments"], c["n_arc_segments"]), (294, 30))
        self.assertEqual(r["deflated"]["schur_segments"], 285)
        self.assertEqual([F(r["deflated"]["exterior_radius"]), F(p["R_c_star"]),
                          F(r["woodbury"]["radius"]), F(r["energy_tail"]["min_abs_t"])],
                         [F("19.375"), 20, 23, 100])
        for values, limits in (
            (p["exterior_transfer"], dict(fixed_error="9.405e-6")),
            (p, dict(c1_num_O1_over_z="8.718084", c2_num_O1_over_z2="23.057695",
                     Phi_W_at_Rc_star="0.94050")),
            (r["deflated"], dict(exterior_phi_ub="0.96716", schur_resolvent_ub="207.35")),
            (r["woodbury"], dict(phi_ub="0.83500", Yt_R_def_X_ub="0.88587")),
            (r["energy_tail"], dict(phi_ub="0.27993")),
            (c, dict(max_seg_contraction="0.64809", max_arc_seg_contraction="0.15567",
                     sup_inv_seg_ub="32.433")),
            (q, dict(max_rho_schur_seg="0.91705", max_tQQ_seg="0.69016",
                     iota_inflow="0.005212105")),
            (e, dict(max_eps_rump_vert="1.213e-5", max_eps_total_vert="0.00522423",
                     max_rump_eps_det="0.00015617")),
        ):
            for key, upper in limits.items():
                with self.subTest(key=key):
                    self.assertGreater(F(values[key]), 0)
                    self.assertLessEqual(F(values[key]), F(upper))
        lo, hi = map(F, c["winding_iv"])
        self.assertTrue(-F("0.07293") <= lo <= 0 <= hi <= F("0.07293"))

    def test_transferred_energy_budgets(self):
        data = json.loads(transfer.SOURCE.with_name("part2_stageb_energy.json").read_bytes())
        band = data["energy"]
        self.assertEqual(band["tail_from"], 23)
        self.assertLessEqual(F(band["tail_ub"]), F("19031.925"))
        for key, finite, total, budget in (
            ("finite_ub", "53003.587", "72035.512", 72243),
            ("stable_finite_ub", "44807.585", "63839.510", 64047),
        ):
            with self.subTest(band=key):
                self.assertLessEqual(F(band[key]), F(finite))
                self.assertEqual(F(finite) + F("19031.925"), F(total))
                self.assertLess(F(total), budget)

    def test_exact_replay_rejects_inward_bounds(self):
        stage = json.loads(transfer.SOURCE.read_bytes())
        transfer.check_arithmetic(stage)
        b = stage["ball_perturbation_lr"]
        p = stage["piece1_outer_half_plane"]
        for key in ("delta_K_op_ub", "kappa_K_ub", "rho_star_ub",
                    "eps_prof_at_0", "eps_prof_at_Rc_star"):
            with self.subTest(key=key), patch.dict(b, {key: 0.}), self.assertRaises(ValueError):
                transfer.check_arithmetic(stage)
        w = p["K2_comparison"]
        for key, value in (("weight", w["weight"][:-1]),
                           ("weight", [0., *w["weight"][1:]]),
                           ("gram_upper", [1e50, *w["gram_upper"][1:]]),
                           ("norm_upper", w["norm_upper"]*.99)):
            with patch.dict(w, {key: value}), self.assertRaises(ValueError):
                transfer.check_arithmetic(stage)
        with patch.dict(stage["contour_summary"], winding_count=False), self.assertRaises(ValueError):
            replay_contour(stage)


if __name__ == "__main__":
    unittest.main()
