"""Mutate inputs, numerical limits, native projections and coverage."""

import copy
from fractions import Fraction as Q
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from second import check, inputs, join


class Wiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z, cls.data, cls.b, cls.w, cls.linear = inputs.read(check.HERE.parent)
        cls.trial, cls.mods = inputs.proposal(cls.z, cls.data)
        cls.packet = inputs.payload(cls.z, cls.data, cls.trial, cls.mods)

    def test_payload(self):
        a = self.packet.splitlines()
        self.assertEqual(hashlib.sha256(self.packet).hexdigest(), check.PACKET)
        self.assertEqual(len(a), 231 + sum(map(len, self.mods)) + 229 * 231)
        for i, j in [(0, 0), (98, 45), (18, 202), (228, 230)]:
            expected = inputs.value(self.data["J_mid"][i][j])
            self.assertEqual(Q(a[-229 * 231 + 229 * j + i].decode()), expected)
        self.assertNotEqual(
            hashlib.sha256(self.packet + b"0\n").hexdigest(), check.PACKET
        )

    def test_trial(self):
        left = 1
        for row in self.trial[:4]:
            self.assertEqual(sum(a * (-1) ** i for i, a in enumerate(row)), left)
            left = sum(row)
        self.assertGreater(self.mods[-1][-1], 0)
        changed = dict(self.data, f_mid=list(self.data["f_mid"]))
        changed["f_mid"][0] = [0, 1, 0]
        with self.assertRaises(ValueError):
            inputs.proposal(self.z, changed)

    def test_digest_rejection(self):
        for tag, name, digest in inputs.OBJECTS:
            buf = inputs.blob(check.HERE.parent, tag, name)
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "input hash"),
            ):
                inputs.parse(
                    buf[:-1] + bytes([buf[-1] ^ 1]), digest, name.endswith(".gz")
                )

    def test_total_allowance(self):
        # Strictly between the true correction cost and the sum of decimal ceilings.
        for witness in [True, False]:
            w, linear = copy.deepcopy(self.w), copy.deepcopy(self.linear)
            target = w if witness else linear["ball_inclusion"]
            from decimal import Decimal

            target["delta_join_l1_ub"] = Decimal("6.3776950018570098e-16")
            with self.assertRaises(ValueError):
                join.verify(self.z, self.b, w, linear)

    def test_padding(self):
        for n in [0, 128]:
            check.analytic(n)
        with self.assertRaises(ValueError):
            check.analytic(-1)

    def test_ellipse_constants(self):
        check.ellipse_constants(160)
        with self.assertRaisesRegex(ValueError, "moment growth"):
            check.ellipse_constants(170)

    def test_bad_native_records(self):
        # This fixture tests the parser. Only a freshly compiled child can feed the gate.
        example = (
            ["MODEL 0"] * 3 + ["RULES 4096 1216"] + [f"CELL {i}" for i in range(47)]
        )
        example += [f"RESIDUAL {i} 1" for i in range(5)]
        example += [f"COLUMN {i} 4 5 3" for i in range(231)] + ["VERIFIED 47 5 231"]
        self.assertEqual(
            len(check.collect("\n".join(example), 0)["columns_upper_1e12"]), 231
        )
        for k, val in [
            (1, ""),
            (3, "RULES 1200 1216"),
            (4, "CELL 1"),
            (51, "RESIDUAL 0 99600"),
            (56, "COLUMN 0 342000000 4 3"),
            (56, "COLUMN 0 9 6520000000 3"),
            (57, example[56]),
            (-1, "OK"),
        ]:
            f = list(example)
            f[k] = val
            with self.subTest(k=k), self.assertRaises(ValueError):
                check.collect("\n".join(f), 0)
        with self.assertRaises(ValueError):
            check.collect("\n".join(example[:-2] + example[-1:]), 0)

    def test_loader(self):
        ok = {"libmpfr.6.dylib", "libgmp.10.dylib"}
        self.assertEqual(check.verify_libraries(ok), sorted(ok))
        for bad in [
            set(),
            {"libgmp.so.10"},
            ok | {"libflint.23.dylib"},
            ok | {"libarb.so"},
        ]:
            with self.subTest(names=bad), self.assertRaises(ValueError):
                check.verify_libraries(bad)

    def test_native_primitives(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            exe = Path(tmp) / "focus"
            check.compile_native("test_native.cpp", exe)
            subprocess.run([str(exe)], check=True)
