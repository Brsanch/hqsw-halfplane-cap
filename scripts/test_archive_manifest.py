"""Corrupt only disposable fixtures. The real gate must reject them before running tests."""
from functools import partial
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rebuild
from archive_manifest import EXPECTED, MANIFEST, ROOT, verify


class ManifestTests(unittest.TestCase):
    def test_complete_archive(self):
        self.assertEqual(verify(), len(EXPECTED))
        self.assertEqual({str(f.relative_to(ROOT)) for f in (ROOT / "scripts").glob("test_*.py")},
                         {name for name in EXPECTED if name.startswith("scripts/test_")})

    def test_rebuild_gate_keeps_the_producer_interpreter(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            scripts = dest / "scripts"
            scripts.mkdir()
            (dest / "certs").mkdir()
            shutil.copy2(ROOT / "scripts/gate.sh", scripts)
            for name in ("archive_manifest", "verify_all", "skeptic_part2_continuum_morse0",
                         "check_part2_unconditional_morse0", "skeptic_part3_stageb",
                         "skeptic_part3_nonlinear_blowup"):
                (scripts / (name + ".py")).touch()
            (scripts / "test_interpreter.py").write_text(
                "import os, sys, unittest\n"
                "class InterpreterTest(unittest.TestCase):\n"
                "    def test_path(self):\n"
                "        self.assertEqual(sys.executable, os.environ['HQSW_PYTHON'])\n"
            )
            wrong = dest / "python3"
            wrong.write_text("#!/bin/sh\nexit 71\n")
            wrong.chmod(0o755)
            # Capture the fixture's gate output so only the real gate announces success.
            quiet_run = partial(subprocess.run, capture_output=True)
            with (patch.dict(os.environ, PATH=str(dest) + os.pathsep + os.environ["PATH"],
                             HQSW_PYTHON=str(wrong)),
                  patch.object(rebuild, "EXPECTED", {"scripts/gate.sh"}),
                  patch.object(subprocess, "run", quiet_run)):
                rebuild.finish(dest)

    def test_gate_rejects_corrupted_manifests(self):
        # Use a complete synthetic list so the mutation checks do not depend on
        # whether the release manifest has already been regenerated.
        lines = [b"0"*64 + b"  " + name.encode("ascii") for name in sorted(EXPECTED)]
        self.assertGreater(len(lines), 1)
        first = min(EXPECTED)
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            (dest / "scripts").mkdir()
            (dest / "certs").mkdir()
            for path in ("scripts/gate.sh", "scripts/archive_manifest.py"):
                shutil.copy2(ROOT / path, dest / path)
            # All rows are parsed before any digest is checked. Alter the first file
            # in verification order and require its specific error on a valid list.
            (dest / first).write_bytes(b"altered")
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            for rows, reason in (
                ([], "Missing manifest paths"),
                (lines[1:], "Missing manifest paths"),
                ([lines[1], *lines[1:]], "Duplicate manifest path"),
                ([*lines, lines[0]], "Duplicate manifest path"),
                ([b"bad row", *lines[1:]], "Malformed SHA-256 record"),
                ([lines[0][:66] + b"../elsewhere", *lines[1:]], "Unexpected manifest path"),
                (lines, f"SHA-256 mismatch for {first}"),
            ):
                with self.subTest(reason=reason):
                    (dest / MANIFEST).write_bytes(b"\n".join(rows))
                    result = subprocess.run(["bash", "scripts/gate.sh"], cwd=dest, env=env,
                                            capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"Manifest check failed. {reason}", result.stderr)
                    self.assertNotIn("GATE PASS", result.stdout)
