#!/usr/bin/env python3
"""Comprehensive producer unit tests & zero-import verifier mutation tests for Part-IIIb Track-1 closure."""
from __future__ import annotations

import ast
import contextlib
import copy
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from mpmath import iv, mp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verify"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import verify_part3_track1 as vp3  # noqa: E402
import part3_c4_ball_5panel_iv as c4mod  # noqa: E402
import certify_part3_track1_nonlinear_blowup as prod  # noqa: E402


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _rewrite_manifest(manifest_path: Path, cert_path: Path, upstream_dir: Path, scripts_dir: Path) -> None:
    entries = [
        ("certs/upstream/a025_multipanel_cap.json", upstream_dir / "a025_multipanel_cap.json"),
        ("certs/upstream/step1_multipanel_newton50.json", upstream_dir / "step1_multipanel_newton50.json"),
        ("certs/upstream/continuum-morse0.json", upstream_dir / "continuum-morse0.json"),
        ("certs/upstream/track1_continuum_dual_cert.json", upstream_dir / "track1_continuum_dual_cert.json"),
        *((f"scripts/{fn}", scripts_dir / fn) for fn in vp3.PRODUCER_FILES),
        (f"certs/{cert_path.name}", cert_path),
    ]
    manifest_path.write_text(
        "\n".join(f"{_sha256_bytes(p.read_bytes())}  {rel}" for rel, p in entries) + "\n",
        encoding="utf-8",
    )


class TestPart3Track1ProducerUnitChecks(unittest.TestCase):
    """Focused unit tests on certified interval primitives, directed display, and CLI safety."""

    def test_gl_roots_and_precision_restoration(self) -> None:
        mp.dps = 55
        iv.dps = 50
        xs, ws = c4mod.iv_roots_gl(32)
        self.assertEqual(mp.dps, 55)
        self.assertEqual(iv.dps, 50)
        self.assertEqual(len(xs), 32)
        self.assertEqual(len(ws), 32)
        wsum = sum(ws, iv.mpf(0))
        self.assertLessEqual(c4mod.lo(wsum), 2.0)
        self.assertGreaterEqual(c4mod.hi(wsum), 2.0)
        for i in range(31):
            self.assertLess(c4mod.hi(xs[i]), c4mod.lo(xs[i + 1]))

    def test_iv_ub_min_selects_directed_upper_not_lower(self) -> None:
        a = iv.mpf(["1.0", "2.0"])
        b = iv.mpf(["1.5", "1.8"])
        res = c4mod._iv_ub_min(a, b)
        self.assertGreaterEqual(c4mod.lo(res), 1.8 - 1e-15)
        self.assertGreaterEqual(c4mod.hi(res), 1.8)

    def test_gamma_iv_exact_certified_enclosure(self) -> None:
        iv.dps = 60
        z = iv.mpf(["0.74", "0.75"])
        g = c4mod._gamma_iv_exact(z)
        g_v = vp3._gamma_iv_exact(z)
        g75 = iv.gamma(iv.mpf("0.75"))
        g74 = iv.gamma(iv.mpf("0.74"))
        self.assertLessEqual(c4mod.lo(g), c4mod.lo(g75))
        self.assertGreaterEqual(c4mod.hi(g), c4mod.hi(g74))
        self.assertLessEqual(vp3._iv_lo_float(g_v), vp3._iv_lo_float(g75))
        self.assertGreaterEqual(vp3._iv_hi_float(g_v), vp3._iv_hi_float(g74))

        z_neg = iv.mpf(["-0.75", "-0.75"])
        gn = c4mod._gamma_iv_exact(z_neg)
        gn_v = vp3._gamma_iv_exact(z_neg)
        gn_ref = iv.gamma(iv.mpf("0.25")) / iv.mpf("-0.75")
        self.assertLessEqual(c4mod.lo(gn), c4mod.lo(gn_ref))
        self.assertGreaterEqual(c4mod.hi(gn), c4mod.hi(gn_ref))
        self.assertLessEqual(vp3._iv_lo_float(gn_v), vp3._iv_lo_float(gn_ref))
        self.assertGreaterEqual(vp3._iv_hi_float(gn_v), vp3._iv_hi_float(gn_ref))

        with self.assertRaises(AssertionError):
            c4mod._gamma_iv_exact(iv.mpf(["-1.1", "-0.9"]))
        with self.assertRaises(ValueError):
            vp3._gamma_iv_exact(iv.mpf(["-0.1", "0.1"]))

    def test_finite_panel_neg_d2_adds_lipschitz_allowance(self) -> None:
        # Exercises the actual producer helper used inside the finite-panel scan loop
        D2m = iv.mpf("-0.5")
        d2_lip = iv.mpf("0.05")
        D2_ub, neg_D2_ub = c4mod._finite_panel_d2_bounds(D2m, d2_lip)
        self.assertAlmostEqual(c4mod.hi(D2_ub), -0.45, places=14)
        self.assertAlmostEqual(c4mod.hi(neg_D2_ub), 0.55, places=14)

    def test_panel0_normalized_jump_bound_and_p1b_read_pair(self) -> None:
        # Unit jump at a_1 = 0.05 averages to 2*sqrt(2)/sqrt(0.05) = 4*sqrt(10) ~= 12.64911, not 4*sqrt(0.05) ~= 0.8944
        junctions = [iv.mpf(1) / iv.mpf(20), iv.mpf(1) / iv.mpf(4), iv.mpf(1), iv.mpf(4)]
        j0 = c4mod._panel0_normalized_jump_bound([iv.mpf("1e-3"), iv.mpf(0), iv.mpf(0), iv.mpf(0)], junctions)
        self.assertGreater(c4mod.lo(j0), 0.012649)
        self.assertLess(c4mod.hi(j0), 0.012650)

        # Verify actual defect-assembly helpers propagate j_norm_p0[0], j_norm_p0[1], j_norm_p0[2], and R_v1_at_0
        u_base = c4mod._extrapolate_u1_at_0(iv.mpf("1.0"), iv.mpf("1e-3"), iv.mpf("0.7"), iv.mpf("2.0"), iv.mpf("1.0"), iv.mpf(0), iv.mpf(0))
        u_with_j = c4mod._extrapolate_u1_at_0(iv.mpf("1.0"), iv.mpf("1e-3"), iv.mpf("0.7"), iv.mpf("2.0"), iv.mpf("1.0"), j0, iv.mpf("10.0"))
        # Adding j0 (~0.012649) and j1=10 increases radius by 0.7*(0.012649 + 0.01) ~= 0.01585
        self.assertGreater(c4mod.hi(u_with_j) - c4mod.hi(u_base), 0.015)

        r0_zero = c4mod._assemble_panel0_r0_v(iv.mpf("1e-4"), iv.mpf("1.0"), iv.mpf("0.5"), iv.mpf(0), iv.mpf(0))
        r0_jump = c4mod._assemble_panel0_r0_v(iv.mpf("1e-4"), iv.mpf("1.0"), iv.mpf("0.5"), j0, iv.mpf(0))
        r0_orig = c4mod._assemble_panel0_r0_v(iv.mpf("1e-4"), iv.mpf("1.0"), iv.mpf("0.5"), iv.mpf(0), iv.mpf("2e-3"))
        self.assertAlmostEqual(c4mod.hi(r0_jump) - c4mod.hi(r0_zero), 2.0 * c4mod.hi(j0), places=12)
        self.assertAlmostEqual(c4mod.hi(r0_orig) - c4mod.hi(r0_zero), 4e-3, places=12)

        r3_zero = c4mod._assemble_panel0_r3_tilde(iv.mpf("0.1"), iv.mpf("1.0"), iv.mpf("0.0"), iv.mpf("0.0"), iv.mpf(0))
        r3_jump = c4mod._assemble_panel0_r3_tilde(iv.mpf("0.1"), iv.mpf("1.0"), iv.mpf("0.0"), iv.mpf("0.0"), j0)
        self.assertAlmostEqual(c4mod.hi(r3_jump) - c4mod.hi(r3_zero), c4mod.hi(j0), places=12)

        import p1b_inputs
        cap, seed, hashes = p1b_inputs.read_pair()
        self.assertEqual(hashes[p1b_inputs.CAP], p1b_inputs.CAP_SHA)
        self.assertEqual(hashes[p1b_inputs.SEED], p1b_inputs.SEED_SHA)
        self.assertEqual(cap["verdict"], "CERTIFIED_NK_CAP_PASS")
        self.assertEqual(cap["N_list"], seed["N_list"])

        # Narrowed parameter interval must be rejected by load_5panel_part1_data
        bad_cap = copy.deepcopy(cap)
        bad_cap["certified_parameters"]["p"]["exact_iv"][0] = bad_cap["certified_parameters"]["p"]["exact_iv"][1]
        with self.assertRaises(ValueError):
            c4mod.load_5panel_part1_data(bad_cap, seed)

        # Standalone c4mod.main() must reject tampered upstream pair via p1b_inputs.read_pair() before certifying
        with tempfile.TemporaryDirectory() as td:
            fake_certs = Path(td) / "certs"
            shutil.copytree(REPO_ROOT / "certs" / "upstream", fake_certs / "upstream")
            cap_path = fake_certs / "upstream" / p1b_inputs.CAP
            cap_path.write_text(cap_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            cert_called = False

            def _must_not_run(*_args, **_kwargs):
                nonlocal cert_called
                cert_called = True
                raise AssertionError("certification must not start when upstream pair is rejected")

            with mock.patch.object(p1b_inputs, "CERTS", fake_certs), mock.patch.object(
                c4mod, "certify_profile_c4_and_d3_5panel_iv", side_effect=_must_not_run
            ):
                with self.assertRaisesRegex(ValueError, "P1-B CAP bytes"):
                    c4mod.main()
            self.assertFalse(cert_called)

        # Direct outward sliver width never erases a positive 1e-30 sliver near non-binary sa = 1/20
        iv.dps = 50
        sa = iv.mpf(1) / iv.mpf(20)
        sb = iv.mpf(1) / iv.mpf(4)
        x0_near = sa + iv.mpf("1e-30")
        gw = c4mod._omitted_sliver_width(x0_near, sa, sb, left_integrated=False, right_integrated=True)
        self.assertGreater(c4mod.hi(gw), 0.0)
        self.assertGreaterEqual(c4mod.hi(gw), 1e-30)

    def test_directed_decimal_formatter_never_overclaims(self) -> None:
        samples = [
            (Fraction(0.35256485704545404), 6, False, False, "0.352564"),
            (Fraction(-0.15537085908344947), 6, True, False, "-0.155370"),
            (Fraction(5.686986204688923e-37), 4, False, True, "5.6869e-37"),
            (Fraction(5.686986204688923e-37), 4, True, True, "5.6870e-37"),
            (Fraction(9.999999e-10), 4, True, True, "1.0000e-09"),
        ]
        for q, places, up, sci, expected in samples:
            for fn in (prod._fmt_dec_directed, vp3._fmt_dec_directed, c4mod._fmt_dec_directed):
                s = fn(q, places, upward=up, sci=sci)
                self.assertEqual(s, expected)
                parsed = Fraction(s)
                if up:
                    self.assertGreaterEqual(parsed, q)
                else:
                    self.assertLessEqual(parsed, q)

        # Exercise standalone c4mod.main() output directly with exact endpoints that move inward under nearest rounding
        iv.dps = 50
        stub_res = {
            "V_min_ball_lb": iv.mpf("0.9999987"),
            "gamma_3_lb": iv.mpf("0.3525647188162546"),
            "d_D3w_ub": iv.mpf("0.01097903495795074"),
            "n_eta1_pp": iv.mpf(["2.6566549", "6.2230081"]),
            "n_eta0_pp": iv.mpf(["0.6956728986775923", "2.191305188160417"]),
            "center_defects": {
                "R0_V_glob": iv.mpf("0.0003158344686830271"),
                "R1_glob": iv.mpf("0.002171283422242692"),
                "R2_w1_glob": iv.mpf("0.11647095687688387"),
                "R3_p0": iv.mpf("0.14763293143493925"),
            },
            "ball_errors": {
                "C2_p0": iv.mpf("0.46716052355924054"),
                "C4_p0": iv.mpf("0.23971196897526875"),
            },
        }
        buf = io.StringIO()
        with mock.patch.object(c4mod, "certify_profile_c4_and_d3_5panel_iv", return_value=stub_res):
            with contextlib.redirect_stdout(buf):
                c4mod.main()
        out = buf.getvalue()
        self.assertIn("directed decimal display", out)

        def _extract(pattern: str) -> list[str]:
            m = re.search(pattern, out)
            self.assertIsNotNone(m, f"missing pattern {pattern!r} in standalone main() output:\n{out}")
            return list(m.groups())

        v_min_s, = _extract(r"V_min_ball_lb >= ([0-9.eE+-]+)")
        g3_s, dd3_s = _extract(r"gamma_3_lb\s+>= ([0-9.eE+-]+) \(d_D3w_ub <= ([0-9.eE+-]+)\)")
        e1_lo_s, e1_hi_s = _extract(r"\|\|eta1''\|\|_w2 in \[([0-9.eE+-]+), ([0-9.eE+-]+)\]")
        e0_lo_s, e0_hi_s = _extract(r"\|\|eta0''\|\|_w2 in \[([0-9.eE+-]+), ([0-9.eE+-]+)\]")
        r0_s, r1_s, r2_s, r3_s = _extract(
            r"center defects: R0<=([0-9.eE+-]+), R1<=([0-9.eE+-]+), R2w1<=([0-9.eE+-]+), R3_p0<=([0-9.eE+-]+)"
        )
        c2_s, c4_s = _extract(r"contractions\s+: C2_p0<=([0-9.eE+-]+) < 1, C4_p0<=([0-9.eE+-]+) < 1")

        # Lower bounds must round DOWN (never inward)
        self.assertLessEqual(Fraction(v_min_s), Fraction(c4mod.lo(stub_res["V_min_ball_lb"])))
        self.assertLessEqual(Fraction(g3_s), Fraction(c4mod.lo(stub_res["gamma_3_lb"])))
        self.assertEqual(g3_s, "0.352564")
        self.assertLessEqual(Fraction(e1_lo_s), Fraction(c4mod.lo(stub_res["n_eta1_pp"])))
        self.assertLessEqual(Fraction(e0_lo_s), Fraction(c4mod.lo(stub_res["n_eta0_pp"])))
        self.assertEqual(e0_lo_s, "0.695672")

        # Upper bounds must round UP (never inward)
        self.assertGreaterEqual(Fraction(dd3_s), Fraction(c4mod.hi(stub_res["d_D3w_ub"])))
        self.assertGreaterEqual(Fraction(e1_hi_s), Fraction(c4mod.hi(stub_res["n_eta1_pp"])))
        self.assertGreaterEqual(Fraction(e0_hi_s), Fraction(c4mod.hi(stub_res["n_eta0_pp"])))
        self.assertEqual(e0_hi_s, "2.191306")
        self.assertGreaterEqual(Fraction(r0_s), Fraction(c4mod.hi(stub_res["center_defects"]["R0_V_glob"])))
        self.assertGreaterEqual(Fraction(r1_s), Fraction(c4mod.hi(stub_res["center_defects"]["R1_glob"])))
        self.assertGreaterEqual(Fraction(r2_s), Fraction(c4mod.hi(stub_res["center_defects"]["R2_w1_glob"])))
        self.assertGreaterEqual(Fraction(r3_s), Fraction(c4mod.hi(stub_res["center_defects"]["R3_p0"])))
        self.assertGreaterEqual(Fraction(c2_s), Fraction(c4mod.hi(stub_res["ball_errors"]["C2_p0"])))
        self.assertGreaterEqual(Fraction(c4_s), Fraction(c4mod.hi(stub_res["ball_errors"]["C4_p0"])))

    def test_custom_out_never_touches_repo_manifest(self) -> None:
        manifest_path = REPO_ROOT / "certs" / "SHA256SUMS.txt"
        before_bytes = manifest_path.read_bytes()
        sample_cert = json.loads((REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            custom_out = Path(td) / "custom_cert.json"
            orig_run = prod.run_part3_track1
            try:
                prod.run_part3_track1 = lambda _up: sample_cert
                rc = prod.main(["--out", str(custom_out)])
            finally:
                prod.run_part3_track1 = orig_run
            self.assertEqual(rc, 0)
            self.assertTrue(custom_out.is_file())
            self.assertEqual(json.loads(custom_out.read_text(encoding="utf-8")), sample_cert)
        self.assertEqual(manifest_path.read_bytes(), before_bytes)


class TestPart3Track1Verifier(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.upstream = root / "upstream"
        shutil.copytree(REPO_ROOT / "certs" / "upstream", self.upstream)
        self.scripts = root / "scripts"
        self.scripts.mkdir()
        for fn in vp3.PRODUCER_FILES:
            shutil.copy2(REPO_ROOT / "scripts" / fn, self.scripts / fn)
        self.cert_path = root / "part3_track1_nonlinear_blowup_cert.json"
        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self.manifest_path = root / "SHA256SUMS.txt"
        shutil.copy2(REPO_ROOT / "certs" / "SHA256SUMS.txt", self.manifest_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _mutate_cert(self, mutator, update_manifest: bool = True) -> None:
        data = json.loads(self.cert_path.read_text(encoding="utf-8"))
        mutator(data)
        self.cert_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if update_manifest:
            _rewrite_manifest(self.manifest_path, self.cert_path, self.upstream, self.scripts)

    def _assert_full_rejected(self, expected_substr: str = "") -> None:
        """Assert top-level pinned verify_all AND CLI both reject."""
        with self.assertRaises(ValueError) as ctx:
            vp3.verify_all(self.cert_path, self.upstream, self.scripts, self.manifest_path, with_spot_checks=False)
        if expected_substr:
            self.assertIn(expected_substr, str(ctx.exception))
        proc = subprocess.run(
            [
                sys.executable, "-B", str(REPO_ROOT / "verify" / "verify_part3_track1.py"),
                "--cert", str(self.cert_path), "--upstream-dir", str(self.upstream),
                "--scripts-dir", str(self.scripts), "--manifest", str(self.manifest_path),
            ],
            capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0, "CLI exited 0 on tampered input!")

    def _assert_payload_rejected(self, expected_substr: str) -> None:
        """Defense-in-depth check: isolate downstream mathematical rejection via _verify_loaded_buffers
        AND confirm full pinned CLI also rejects the tampered certificate."""
        hashes, buffers = vp3._verify_manifest_and_read_buffers(
            self.manifest_path, self.cert_path, self.upstream, self.scripts
        )
        with self.assertRaises(ValueError) as ctx:
            vp3._verify_loaded_buffers(hashes, buffers, f"certs/{self.cert_path.name}", with_spot_checks=False)
        self.assertIn(expected_substr, str(ctx.exception))
        self._assert_full_rejected("pinned certificate SHA mismatch")

    def test_01_clean_positive_control_directed_report_premises_and_spot_checks(self) -> None:
        rep = vp3.verify_all(self.cert_path, self.upstream, self.scripts, self.manifest_path, with_spot_checks=True)
        self.assertEqual(rep["verdict"], "ZERO_IMPORT_PART3_TRACK1_CONDITIONAL_VERIFIED_PASS")
        self.assertTrue(rep["conditional"])
        self.assertEqual(rep["conditional_premises"], list(vp3.REQUIRED_CONDITIONAL_PREMISES))
        self.assertTrue(rep["zero_producer_imports"])
        self.assertEqual(rep["manifest_verified_files"], 10)
        self.assertGreater(rep["gamma_3_lb"], 0.34)
        self.assertLess(rep["D2_ball_ub"], -0.15)
        self.assertLess(rep["spot_checks"]["center_D3_max_spot_ub"], -0.35)
        self.assertLess(rep["spot_checks"]["center_D2_max_spot_ub"], -0.15)

        cert = json.loads(self.cert_path.read_text(encoding="utf-8"))
        self.assertNotIn("elapsed_sec", cert)
        _, g3_lo_q, _ = vp3._decode_exact_iv(cert["level3_dissipativity"]["exact_iv"]["gamma_3_lb"], "g3")
        _, _, d2_hi_q = vp3._decode_exact_iv(cert["level3_dissipativity"]["exact_iv"]["D2_ball_ub"], "d2")
        self.assertLessEqual(Fraction(rep["gamma_3_lb"]), g3_lo_q)
        self.assertGreaterEqual(Fraction(rep["D2_ball_ub"]), d2_hi_q)

        # Verify CLI human output uses directed decimal formatting and includes conditional premises
        proc_txt = subprocess.run(
            [
                sys.executable, "-B", str(REPO_ROOT / "verify" / "verify_part3_track1.py"),
                "--cert", str(self.cert_path), "--upstream-dir", str(self.upstream),
                "--scripts-dir", str(self.scripts), "--manifest", str(self.manifest_path),
            ],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("Premise 1:", proc_txt.stdout)
        self.assertIn("Premise 4:", proc_txt.stdout)
        m_g3 = re.search(r"gamma_3_lb>=([0-9.]+)", proc_txt.stdout)
        m_d2 = re.search(r"D2_ball_ub<=(-?[0-9.]+)", proc_txt.stdout)
        self.assertIsNotNone(m_g3)
        self.assertIsNotNone(m_d2)
        self.assertLessEqual(Fraction(m_g3.group(1)), g3_lo_q)
        self.assertGreaterEqual(Fraction(m_d2.group(1)), d2_hi_q)

        proc_json = subprocess.run(
            [
                sys.executable, "-B", str(REPO_ROOT / "verify" / "verify_part3_track1.py"),
                "--cert", str(self.cert_path), "--upstream-dir", str(self.upstream),
                "--scripts-dir", str(self.scripts), "--manifest", str(self.manifest_path), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        parsed = json.loads(proc_json.stdout)
        self.assertEqual(parsed["conditional_premises"], list(vp3.REQUIRED_CONDITIONAL_PREMISES))

    def test_02_zero_producer_imports_enforced_by_ast(self) -> None:
        tree = ast.parse((REPO_ROOT / "verify" / "verify_part3_track1.py").read_text(encoding="utf-8"))
        forbidden = {
            "part3_c4_ball_5panel_iv",
            "certify_part3_track1_nonlinear_blowup",
            "p1b_inputs",
            "hqsw_interval",
            "a025_center",
            "scipy",
            "numpy",
        }
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), f"Forbidden imports found: {imported & forbidden}")

    def test_03_manifest_tamper_on_cert_rejected(self) -> None:
        self.cert_path.write_text(self.cert_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self._assert_full_rejected("manifest SHA-256 mismatch")

    def test_04_tampered_cert_with_refreshed_manifest_rejected_by_hard_pin(self) -> None:
        # Even reducing sup_th1_p_ub and refreshing SHA256SUMS.txt MUST be rejected by hard-pinned EXPECTED_CERT_SHA
        self._mutate_cert(lambda d: d["level3_dissipativity"].__setitem__("sup_th1_p_ub", 0.5), update_manifest=True)
        self._assert_full_rejected("pinned certificate SHA mismatch")

    def test_05_tampered_producer_helper_with_refreshed_manifest_rejected_by_hard_pin(self) -> None:
        p = self.scripts / "hqsw_interval.py"
        p.write_text(p.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        new_sha = _sha256_bytes(p.read_bytes())
        self._mutate_cert(lambda d: d["input_hashes"].__setitem__("hqsw_interval.py", new_sha), update_manifest=True)
        self._assert_full_rejected("pinned producer SHA mismatch")

    def test_06_tampered_dual_summary_sha_rejected_even_with_refreshed_manifest(self) -> None:
        p = self.upstream / "track1_continuum_dual_cert.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        _rewrite_manifest(self.manifest_path, self.cert_path, self.upstream, self.scripts)
        hashes, buffers = vp3._verify_manifest_and_read_buffers(self.manifest_path, self.cert_path, self.upstream, self.scripts)
        with self.assertRaises(ValueError) as ctx:
            vp3._verify_loaded_buffers(hashes, buffers, f"certs/{self.cert_path.name}")
        self.assertIn("Track-1 dual summary SHA mismatch", str(ctx.exception))
        self._assert_full_rejected("Track-1 dual summary SHA mismatch")

    def test_07_tampered_bundle_sha_rejected_even_with_refreshed_manifest(self) -> None:
        p = self.upstream / "continuum-morse0.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        _rewrite_manifest(self.manifest_path, self.cert_path, self.upstream, self.scripts)
        hashes, buffers = vp3._verify_manifest_and_read_buffers(self.manifest_path, self.cert_path, self.upstream, self.scripts)
        with self.assertRaises(ValueError) as ctx:
            vp3._verify_loaded_buffers(hashes, buffers, f"certs/{self.cert_path.name}")
        self.assertIn("Track-1 bundle SHA mismatch", str(ctx.exception))
        self._assert_full_rejected("Track-1 bundle SHA mismatch")

    def test_08_conditional_premises_replacement_rejected(self) -> None:
        self._mutate_cert(lambda d: d.__setitem__("conditional_premises", ["a", "b", "c", "d"]))
        self._assert_payload_rejected("conditional_premises mismatch")

    def test_09_public_beta_w_and_cutoff_parameters_rejected(self) -> None:
        self._mutate_cert(lambda d: d.__setitem__("beta_w", 2.0))
        self._assert_payload_rejected("beta_w: float")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["analytic_nonlinear_constants"].__setitem__("r0_cut", 1.0))
        self._assert_payload_rejected("r0_cut: float")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["analytic_nonlinear_constants"].__setitem__("r0_cut_frac", [2, 5]))
        self._assert_payload_rejected("r0_cut outside separation domain")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["analytic_nonlinear_constants"].__setitem__("p_nl", 0.9))
        self._assert_payload_rejected("p_nl: float")

    def test_10_gamma3_exceeds_neg_d3_by_2_pow_minus_140_rejected(self) -> None:
        def bump_gamma3_tiny(d):
            l3 = d["level3_dissipativity"]
            g_lo, g_hi = l3["exact_iv"]["gamma_3_lb"]
            # Increase gamma_3_lo by 2^-140 (invisible in binary64 float, must still fail zero-tolerance check)
            q_new = vp3._dyadic_tuple_to_frac(g_lo, "g_lo") + Fraction(1, 1 << 140)
            # Encode exact dyadic q_new = num / 2^140
            m = q_new.numerator * (1 << (140 - (q_new.denominator.bit_length() - 1)))
            l3["exact_iv"]["gamma_3_lb"] = [[0, m, -140, m.bit_length()], [0, m, -140, m.bit_length()]]
        self._mutate_cert(bump_gamma3_tiny)
        self._assert_payload_rejected("gamma_3_lb exceeds -D3_ball_ub")

    def test_11_tampered_upstream_status_rejected(self) -> None:
        self._mutate_cert(lambda d: d["upstream_continuum_status"].__setitem__("official", True))
        self._assert_payload_rejected("upstream_continuum_status mismatch")

    def test_12_swapped_primary_and_auxiliary_systems_rejected(self) -> None:
        def swap(d):
            d["systems"]["primary"], d["systems"]["auxiliary"] = (
                copy.deepcopy(d["systems"]["auxiliary"]),
                copy.deepcopy(d["systems"]["primary"]),
            )
        self._mutate_cert(swap)
        self._assert_payload_rejected("deflation SHA mismatch")

    def test_13_ball_inclusion_decoupled_from_pinned_witness_rejected(self) -> None:
        self._mutate_cert(lambda d: d["ball_inclusion"].__setitem__("delta_join_l1_ub", 1e-30))
        self._assert_payload_rejected("ball_inclusion not bound")

    def test_14_k_nl_and_k_d_caps_tamper_rejected(self) -> None:
        self._mutate_cert(lambda d: d["track1_kernel_bounds"].__setitem__("K_nl_cap_frac", [1, 1]))
        self._assert_payload_rejected("||K_nl^*|| cap failed")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["track1_kernel_bounds"].__setitem__("K_d_cap_frac", [1, 1]))
        self._assert_payload_rejected("||K_d^*|| cap failed")

    def test_15_kato_transfer_and_C_P_ub_tamper_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["track1_linear_inputs"].__setitem__("kato_ball_transfer_upper", 0.5))
        self._assert_payload_rejected("kato mismatch")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["systems"]["primary"]["track1_linear_inputs"].__setitem__("C_P_ub", 10.0))
        self._assert_payload_rejected("Track-1 energy mismatch")

    def test_16_c_P_lb_M_mod_inv_and_nonzero_rho_mod_residual_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["modulation_and_lyapunov"].__setitem__("rho_mod_residual", 1e-6))
        self._assert_payload_rejected("nonzero rho_mod_residual")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["systems"]["primary"]["modulation_and_lyapunov"].__setitem__("M_mod_inv_norm_ub", 1.0))
        self._assert_payload_rejected("M_mod_inv")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["systems"]["primary"]["modulation_and_lyapunov"].__setitem__("c_P_lb", 0.9))
        self._assert_payload_rejected("c_P_lb")

    def test_17_bool_coercion_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["bootstrap_closure"].__setitem__("codimension", False))
        self._assert_payload_rejected("expected strict int")

    def test_18_nonzero_codimension_or_wrong_mode_count_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["bootstrap_closure"].__setitem__("n_unstable_modes", 3))
        self._assert_payload_rejected("codimension derivation mismatch")

    def test_19_gamma3_directional_upward_shift_rejected(self) -> None:
        def bump(d):
            g = d["level3_dissipativity"]["gamma_3_lb"]
            d["level3_dissipativity"]["gamma_3_lb"] = math.nextafter(g, math.inf)
        self._mutate_cert(bump)
        self._assert_payload_rejected("gamma_3_lb")

    def test_20_public_r_a_and_kappa_decoupled_from_exact_iv_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["quantitative_2d_ift"].__setitem__("r_a", 1e-100))
        self._assert_payload_rejected("r_a must equal exact public binary64 witness")

        shutil.copy2(REPO_ROOT / "certs" / "part3_track1_nonlinear_blowup_cert.json", self.cert_path)
        self._mutate_cert(lambda d: d["systems"]["primary"]["bootstrap_closure"].__setitem__("kappa", 1e-20))
        self._assert_payload_rejected("kappa must equal exact public binary64 witness")

    def test_21_beta_nl_tamper_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["auxiliary"]["bootstrap_closure"].__setitem__("beta_nl", 1.0))
        self._assert_payload_rejected("beta_nl mismatch")

    def test_22_s_norm_ub_underreported_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["bootstrap_closure"].__setitem__("S_norm_ub", 1.0))
        self._assert_payload_rejected("S_norm_ub")

    def test_23_public_mod_invert_ratio_underreported_rejected(self) -> None:
        def shave_mod_inv(d):
            bs = d["systems"]["primary"]["bootstrap_closure"]
            m_lo, m_hi = bs["exact_iv"]["mod_invert_ratio_ub"]
            f_smaller = math.nextafter(bs["mod_invert_ratio_ub"], 0.0)
            iv_s = iv.mpf(f_smaller)
            enc = list(vp3._decode_exact_iv([[int(iv_s._mpi_[0][0]), int(iv_s._mpi_[0][1]), int(iv_s._mpi_[0][2]), int(iv_s._mpi_[0][3])], [int(iv_s._mpi_[1][0]), int(iv_s._mpi_[1][1]), int(iv_s._mpi_[1][2]), int(iv_s._mpi_[1][3])]], "s"))
            _ = enc
            bs["exact_iv"]["mod_invert_ratio_ub"] = [
                [int(iv_s._mpi_[0][0]), int(iv_s._mpi_[0][1]), int(iv_s._mpi_[0][2]), int(iv_s._mpi_[0][3])],
                [int(iv_s._mpi_[1][0]), int(iv_s._mpi_[1][1]), int(iv_s._mpi_[1][2]), int(iv_s._mpi_[1][3])],
            ]
            bs["mod_invert_ratio_ub"] = f_smaller
        self._mutate_cert(shave_mod_inv)
        self._assert_payload_rejected("mod_invert_ratio failed")

    def test_24_symmetry_mode_premise_missing_rejected(self) -> None:
        self._mutate_cert(lambda d: d["systems"]["primary"]["modulation_and_lyapunov"].__setitem__("symmetry_mode_identification_premise", ""))
        self._assert_payload_rejected("missing symmetry-mode premise")

    def test_25_underreported_c32_lin_rejected(self) -> None:
        self._mutate_cert(lambda d: d["analytic_nonlinear_constants"].__setitem__("C_32_lin_ub", 100.0))
        self._assert_payload_rejected("C_32_lin_ub under-reported")

    def test_26_quadratic_completion_breach_rejected(self) -> None:
        def blow_kappa(d):
            bs = d["systems"]["primary"]["bootstrap_closure"]
            t0, t1 = bs["exact_iv"]["kappa"]
            bs["exact_iv"]["kappa"] = [[t0[0], t0[1], t0[2] + 4, t0[3]], [t1[0], t1[1], t1[2] + 4, t1[3]]]
            bs["kappa"] = bs["kappa"] * 16.0
        self._mutate_cert(blow_kappa)
        self._assert_payload_rejected("quadratic completion failed")

    def test_27_margin_nl_breach_rejected(self) -> None:
        def blow_dboot(d):
            bs = d["systems"]["auxiliary"]["bootstrap_closure"]
            t0, t1 = bs["exact_iv"]["delta_boot"]
            bs["exact_iv"]["delta_boot"] = [[t0[0], t0[1], t0[2] + 3, t0[3]], [t1[0], t1[1], t1[2] + 3, t1[3]]]
            bs["delta_boot"] = bs["delta_boot"] * 8.0
        self._mutate_cert(blow_dboot)
        self._assert_payload_rejected("margin_nl failed")

    def test_28_ift_self_map_and_ratio_breach_rejected(self) -> None:
        def blow_dinit_only(d):
            ift = d["systems"]["primary"]["quantitative_2d_ift"]
            t0, t1 = ift["exact_iv"]["delta_init_H4"]
            ift["exact_iv"]["delta_init_H4"] = [[t0[0], t0[1], t0[2] + 2, t0[3]], [t1[0], t1[1], t1[2] + 2, t1[3]]]
            ift["delta_init_H4"] = ift["delta_init_H4"] * 4.0
        self._mutate_cert(blow_dinit_only)
        self._assert_payload_rejected("ift_self_map_ub invalid")

        def bump_self_map_only(d):
            ift = d["systems"]["primary"]["quantitative_2d_ift"]
            s0, s1 = ift["exact_iv"]["ift_self_map_ub"]
            ns0, ns1 = [s0[0], s0[1], s0[2] + 3, s0[3]], [s1[0], s1[1], s1[2] + 3, s1[3]]
            ift["exact_iv"]["ift_self_map_ub"] = [ns0, ns1]
            ift["ift_self_map_ub"] = vp3._iv_hi_float(iv.make_mpf((tuple(ns0), tuple(ns1))))
        self._mutate_cert(bump_self_map_only)
        self._assert_payload_rejected("IFT self-map ratio failed")


if __name__ == "__main__":
    unittest.main()
