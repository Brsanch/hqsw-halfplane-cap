"""Regression tests for interval input validation and reuse of far-panel tables."""
import unittest
from unittest.mock import patch

from mpmath import iv

import hqsw_interval
import rigorous_part1_velocity as velocity
import verify_all


class Transport(unittest.TestCase):
    def test_exact_endpoints_at_lower_working_precision(self):
        raw = [[0, 1, 0, 1], [0, 2**300 + 1, -300, 301]]
        self.addCleanup(setattr, iv, "prec", iv.prec)
        iv.prec = 60
        for read in (hqsw_interval.decode, verify_all.decode_iv_tuple):
            self.assertEqual(hqsw_interval.encode(read(raw)), raw)

    def test_noncanonical_and_reversed_intervals(self):
        zero, one = [0, 0, 0, 0], [0, 1, 0, 1]
        for raw in (None, [], [zero], [zero, one, one], [one, zero],
                    [[False, 1, 0, 1], one], [zero, [0, True, 0, 1]],
                    [zero, [0, 1, 0, 9]], [zero, [0, 2, -1, 2]],
                    [[1, 0, 0, 0], one], [[0, 0, -123, -1], one],
                    [zero, [0, 1, "0", 1]], [zero, [0, 1, 0.5, 1]],
                    [zero, [0, 1, 0, 1, 0]], [zero, [0, 1, 10**9, 1]]):
            for read in (hqsw_interval.decode, verify_all.decode_iv_tuple):
                with self.subTest(raw=raw, read=read), self.assertRaises(ValueError):
                    read(raw)


class TableIdentity(unittest.TestCase):
    def test_complex_far_center_changes_in_both_orders(self):
        self.addCleanup(setattr, iv, "prec", iv.prec)
        iv.dps = 60
        with patch.dict(velocity._COMPLEX_FAR_ETA_CACHE, clear=True):
            p = iv.mpf("0.8777")
            coeffs = [iv.mpf(0)] * 49

            def weights(coefficient):
                coeffs[1] = iv.mpf(coefficient)
                tables = velocity._get_complex_far_eta_table(p, coeffs, iv.mpf(1))
                return tuple(table[0][1].real._mpi_ for table in tables)

            fresh = {}
            for value in (0, 1):
                velocity._COMPLEX_FAR_ETA_CACHE.clear()
                fresh[value] = weights(value)
            for zero, positive in zip(fresh[0], fresh[1], strict=True):
                self.assertEqual(iv.make_mpf(zero), 0)
                self.assertGreater(iv.make_mpf(positive).a, 0)
            for order in ((0, 1), (1, 0)):
                velocity._COMPLEX_FAR_ETA_CACHE.clear()
                for value in order:
                    self.assertEqual(weights(value), fresh[value])
            self.assertNotIn(weights([0, 1]), fresh.values())

    def test_quadrature_key_uses_every_node_and_weight(self):
        key = velocity._rule_key
        nodes = [iv.mpf(-1), iv.mpf(1)]
        weights = [iv.mpf(1), iv.mpf(1)]
        base = key((nodes, weights))
        nodes[1] = iv.mpf([1, 2])
        self.assertNotEqual(base, key((nodes, weights)))
        nodes[1] = iv.mpf(1)
        weights[0] = iv.mpf([0, 1])
        self.assertNotEqual(base, key((nodes, weights)))
        with self.assertRaises(ValueError):
            key((nodes, weights[:1]))
