#!/usr/bin/env python3
"""End-to-end tests for the unified verify/verify_all.py entry point."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verify"))
import verify_all as vall  # noqa: E402


class TestUnifiedVerifier(unittest.TestCase):
    def test_zero_producer_imports_ast(self) -> None:
        forbidden = {
            "part3_c4_ball_5panel_iv",
            "certify_part3_track1_nonlinear_blowup",
            "p1b_inputs",
            "hqsw_interval",
            "a025_center",
            "scipy",
            "numpy",
        }
        for fname in ("verify_all.py", "verify_linear_closure.py", "verify_part3_track1.py"):
            tree = ast.parse((REPO_ROOT / "verify" / fname).read_text(encoding="utf-8"))
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertEqual(imported & forbidden, set(), f"{fname} imported forbidden modules: {imported & forbidden}")

    def test_unified_positive_control_and_cli(self) -> None:
        rep = vall.verify_unified(REPO_ROOT, with_spot_checks=True)
        self.assertEqual(rep["verdict"], "UNIFIED_HQSW_A025_CONDITIONAL_VERIFIED_PASS")
        self.assertTrue(rep["conditional"])
        self.assertTrue(rep["zero_producer_imports"])
        self.assertEqual(len(rep["conditional_premises"]), 4)
        self.assertIsNotNone(rep["part3b_nonlinear_blowup"]["spot_checks"])

        proc_text = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "verify" / "verify_all.py"), "--skip-spot-checks"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("declared assumptions recognized", proc_text.stdout)
        self.assertNotIn("premises (4/4 verified)", proc_text.stdout)
        for prem in rep["conditional_premises"]:
            self.assertIn(prem, proc_text.stdout)

        proc = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "verify" / "verify_all.py"), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["verdict"], "UNIFIED_HQSW_A025_CONDITIONAL_VERIFIED_PASS")

    def test_unified_rejects_divergent_dual_cert_or_tamper(self) -> None:
        # 1) Divergent dual certificate between certs/ and certs/upstream/ (isolated cross-layer check)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(REPO_ROOT / "certs", root / "certs")
            shutil.copytree(REPO_ROOT / "scripts", root / "scripts")
            up_dual = root / "certs" / "upstream" / "track1_continuum_dual_cert.json"
            up_dual.write_text(up_dual.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "track1_continuum_dual_cert.json differs"):
                vall.verify_unified(root, with_spot_checks=False)

        # 2) Divergent Part-I center scalars between part1 witness and upstream a025_multipanel_cap.json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(REPO_ROOT / "certs", root / "certs")
            shutil.copytree(REPO_ROOT / "scripts", root / "scripts")
            up_cap = root / "certs" / "upstream" / "a025_multipanel_cap.json"
            cap_obj = json.loads(up_cap.read_text(encoding="utf-8"))
            cap_obj["z_bar_exact"][-1][1] += 2
            up_cap.write_text(json.dumps(cap_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "z_bar_p_lam0_exact differs"):
                vall.verify_unified(root, with_spot_checks=False)

        # 3) Tampered Part-IIIb certificate rejected both programmatically and via CLI
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(REPO_ROOT / "certs", root / "certs")
            shutil.copytree(REPO_ROOT / "scripts", root / "scripts")
            p3 = root / "certs" / "part3_track1_nonlinear_blowup_cert.json"
            p3.write_text(p3.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                vall.verify_unified(root, with_spot_checks=False)
            proc = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "verify" / "verify_all.py"), "--repo-root", str(root), "--skip-spot-checks"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
