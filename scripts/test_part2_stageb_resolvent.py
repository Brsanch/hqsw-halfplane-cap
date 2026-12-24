"""Failures at the boundary of the degree-24 resolvent argument."""
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

from mpmath import iv

import part2_stageb_resolvent as sr


class ResolventTests(unittest.TestCase):
    def setUp(self):
        self.old = iv.dps
        iv.dps = 50
        self.source = json.loads(sr.SOURCE.read_bytes())
        self.tail = self.source["piece2_continuum_tail"]
        self.ball = self.source["ball_perturbation_lr"]

    def tearDown(self):
        iv.dps = self.old

    def test_chord_is_sharp_for_opposite_phases(self):
        # Scalar endpoints sqrt(3)/2 +/- i/2 with a one-eighth perturbation.
        # The complementary block is the identity and contributes 1 in square.
        row = {"polygon": {"inv_end": 1, "delta_fro": 1, "eps_end": .125, "remainder": 0},
               "b_seg": 0, "c_seg": 0, "d_seg": 0}
        endpoint = {"eps_tot": .125}
        n = sr.schur(row, endpoint, endpoint)
        expected = iv.sqrt(1 + 1/(iv.sqrt(3)/2 - iv.mpf(".125"))**2)
        self.assertTrue(n.a <= expected.b and n.b >= expected.a)
        row["b_seg"] = row["c_seg"] = 1
        with self.assertRaisesRegex(ValueError, "Schur"):
            sr.schur(row, endpoint, endpoint)

    def test_missing_inflow(self):
        row = self.tail["vert_segments_table"][0]
        row["polygon"]["eps_end"] -= self.tail["iota_inflow"]
        with self.assertRaisesRegex(ValueError, "endpoint errors"):
            sr.schur(row, *self.tail["vert_nodes_table"][:2])

    def test_gap_at_switch(self):
        rows = self.tail["vert_segments_table"]
        next(row for row in rows if row["ta"] == sr.CUT)["ta"] += .001
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            sr.contour(self.tail, iv.mpf(".97"), iv.mpf(".126"))

    def test_singular_exterior(self):
        with self.assertRaisesRegex(ValueError, "weighted exterior"):
            sr.contour(self.tail, iv.mpf(1), iv.mpf(".126"))

    def test_changed_shape_or_width(self):
        for key, value in (("sig_g", 1), ("C_u", [[1, 2]]), ("D_shift", [[.5, 0], [0, 1.5]])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr.frozen_system({**self.source["deflation"], key: value})

    def test_rebuild_with_archived_columns(self):
        from certify_part2_unconditional_morse0 import archived_columns
        columns = archived_columns(sr.SOURCE)
        for key, values in zip(("C_u", "C_v"), columns, strict=True):
            self.assertEqual(values.tolist(), self.source["deflation"][key])

    def test_numeric_types_in_stored_columns(self):
        data = self.source["deflation"]
        for value in (True, "1.0", None, float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                data["C_u"][0][0] = value
                sr.frozen_system(data)

    def test_exact_gram(self):
        system = sr.frozen_system(self.source["deflation"])
        # One Gaussian at each of two neighboring centers, in the first column.
        system["C_u"][:] = 0
        system["C_v"][:] = 0
        system["C_u"][0, 0] = system["C_v"][1, 0] = 1
        val = sr.pairing(system)
        expected = iv.mpf(9)/4 * iv.sqrt(2*iv.pi)*iv.exp(-iv.mpf(1)/9)
        self.assertTrue(val.a <= expected.b and val.b >= expected.a)

    def test_transfer_must_cover_adjoint(self):
        tr = sr.transport(self.ball)
        self.assertGreater(tr[3].a, 2*iv.mpf(self.ball["d_D2_ub"]))
        self.ball["d_D2_ub"] = 1e-9
        with self.assertRaisesRegex(ValueError, "shifted transport"):
            sr.transport(self.ball)

    def test_exterior_and_energy_are_separate(self):
        tr = sr.transport(self.ball)
        data = json.loads(sr.RESULT.read_bytes())["gaussian_norms_ub"]
        x, y = ({key: iv.mpf(v) for key, v in data[tag].items()} for tag in ("X", "Y"))
        with self.assertRaisesRegex(ValueError, "Woodbury matrix"):
            sr.woodbury(x, y, iv.mpf(data["Yt_X"]), tr, iv.mpf("3.956"), iv.mpf(".9"))
        with self.assertRaisesRegex(ValueError, "energy tail contraction"):
            sr.energy_tail(x, y, tr, iv.mpf(".99"))

    def test_reject_wrong_source_and_overstatement(self):
        for key in ("input_sha256", "woodbury"):
            changed = json.loads(sr.RESULT.read_bytes())
            if key == "input_sha256":
                changed[key] = "0"*64
            else:
                changed[key]["radius"] = 20
            with patch.object(sr, "derive", return_value=changed):
                with self.assertRaisesRegex(ValueError, "replay mismatch"):
                    sr.verify()

    def test_upper_rounds_out(self):
        val = iv.mpf(".8858700000000000001")
        self.assertGreaterEqual(Fraction(sr.upper(val)), Fraction(".8858700000000000001"))
