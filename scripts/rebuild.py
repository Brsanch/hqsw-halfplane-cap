#!/usr/bin/env python3
"""Reconstruct all numerical records in a new directory, leaving the archive intact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from archive_manifest import EXPECTED, MANIFEST, ROOT, verify


def prepare(dest):
    dest.mkdir()
    for name in sorted(EXPECTED):
        if name.startswith("certs/") and name != "certs/profile_transfer_provenance.json":
            continue
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / name, target)
    (dest / "certs").mkdir(exist_ok=True)


def run(dest, script, *args, product=None):
    cmd = [sys.executable, f"scripts/{script}.py", *args]
    print("Running", *cmd, flush=True)
    if product is None:
        subprocess.run(cmd, cwd=dest, check=True)
        return
    # Only the derived records use --emit. Install each before computing its descendants.
    result = subprocess.run([*cmd, "--emit"], cwd=dest, check=True, stdout=subprocess.PIPE)
    if not isinstance(json.loads(result.stdout), dict):
        raise ValueError(f"Expected a JSON object from {script}")
    (dest / "certs" / product).write_bytes(result.stdout)
    subprocess.run(cmd, cwd=dest, check=True)


def profile(dest):
    run(dest, "certify_part1_pointwise_a025")
    run(dest, "check_q1_q4_a025")
    run(dest, "skeptic_part1_pointwise_a025", "--write-json", "certs/skeptic_part1_pointwise.json")


def spectrum(dest, refit):
    args = [] if refit else ["--fixed-deflation", ROOT / "certs/part2_unconditional_morse0_cert.json"]
    run(dest, "certify_part2_unconditional_morse0", *args)
    run(dest, "check_part2_unconditional_morse0")
    run(dest, "part2_stageb_resolvent", product="part2_stageb_resolvent.json")
    run(dest, "certify_part2_winding", product="part2_stageb_winding.json")
    run(dest, "certify_part2_energy", product="part2_stageb_energy.json")
    run(dest, "certify_part3_stageb", product="part3_stageb.json")
    run(dest, "skeptic_part3_stageb")


def comparisons(dest):
    """Reproduce the historical diagnostics and conditional comparisons."""
    for script in ("step3_dwr_iv_cert", "certify_coupled_a025", "skeptic_verify_coupled",
                   "certify_part2_continuum_morse0", "skeptic_part2_continuum_morse0",
                   "certify_part2_lyapunov_riesz", "certify_part3_nonlinear_blowup",
                   "skeptic_part3_nonlinear_blowup"):
        run(dest, script)
    run(dest, "certify_part1_alpha_box", "1", "100000000")
    run(dest, "skeptic_part1_alpha_box")


def finish(dest):
    # A fresh computation has new timings and dependent hashes. Never replace an old manifest.
    with (dest / MANIFEST).open("x", encoding="ascii") as output:
        for name in sorted(EXPECTED):
            digest = hashlib.sha256((dest / name).read_bytes()).hexdigest()
            print(f"{digest}  {name}", file=output)
    subprocess.run(["bash", "scripts/gate.sh"], cwd=dest, check=True,
                   env={**os.environ, "HQSW_PYTHON": sys.executable})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory under an existing parent")
    parser.add_argument("--refit", action="store_true", help="fit new degree-24 Gaussian columns")
    args = parser.parse_args()
    dest = args.destination.absolute()
    verify()
    prepare(dest)
    os.environ.pop("HQSW_CERT_DIR", None)
    os.environ["PYTHONPATH"] = str(dest / "scripts")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    profile(dest)
    spectrum(dest, args.refit)
    comparisons(dest)
    finish(dest)


if __name__ == "__main__":
    main()
