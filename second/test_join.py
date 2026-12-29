"""Focused exact tests loading only the four pinned inputs."""

import copy
import unittest
from decimal import Decimal
from fractions import Fraction as Q
from pathlib import Path
from unittest.mock import patch

from second import inputs, join


def _read(index):
    ref, name, digest = inputs.OBJECTS[index]
    raw = inputs.blob(Path(__file__).resolve().parents[1], ref, name)
    return inputs.parse(raw, digest)


def center_v3():
    return list(map(inputs.value, _read(0)))


class TestJoin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = [center_v3(), _read(3), _read(4), _read(5)]

    def test_fixture_hash_before_decode(self):
        for index in (0, 3, 4, 5):
            with (
                self.subTest(name=inputs.OBJECTS[index][1]),
                patch.object(inputs, "blob", return_value=b"[[0,1,1024]]"),
                patch.object(inputs.json, "loads") as decode,
            ):
                with self.assertRaisesRegex(ValueError, "input hash"):
                    if index == 0:
                        center_v3()
                    else:
                        _read(index)
                decode.assert_not_called()

    def test_center_exponent_limit(self):
        with patch.object(inputs, "parse", return_value=[[0, 1, 1024]]):
            with self.assertRaisesRegex(ValueError, "dyadic encoding"):
                center_v3()

    def test_reference(self):
        data = join.verify(*self.inputs)
        self.assertEqual(data["traces"], 17)
        self.assertEqual(
            data["reference_sha256"],
            "4eaa6743b621377c4023113a93f73e8e3d2975b4331c636ce586b67959902219",
        )
        self.assertLess(Q(data["joined_bound"]), Q("2.2381e-15"))
        self.assertGreater(Q(data["third_panel_deficit"]), 0)

    def test_bad_coordinates(self):
        args = copy.deepcopy(self.inputs)
        args[1]["z_bar_exact"][120][0] ^= 1
        with self.assertRaisesRegex(ValueError, "center distance"):
            join.verify(*args)

    def test_bad_allowance(self):
        args = copy.deepcopy(self.inputs)
        args[2]["delta_join_l1_by_panel"][0] = Decimal("0.0")
        with self.assertRaisesRegex(ValueError, "join coefficient allowance"):
            join.verify(*args)

    def test_mixed_join(self):
        args = copy.deepcopy(self.inputs)
        args[3]["ball_inclusion"]["reference_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "joined reference digest"):
            join.verify(*args)

    def test_patch(self):
        # Explicitly evaluate at left and right after correcting a test cubic.
        jump = [Q(i, 7) for i in (2, -1, 4, 5)]
        patch = join._patch(jump, Q(3, 4), 32)
        self.assertEqual(join._jet(patch, Q(3, 4), True), jump)
        self.assertEqual(join._jet(patch, Q(3, 4), False), [Q(0)] * 4)


if __name__ == "__main__":
    unittest.main()
