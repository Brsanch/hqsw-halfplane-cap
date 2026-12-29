"""Integrated second verifier. Always compile and run the native calculation."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from . import blocks, bounds, inputs, join, line
from .inputs import check

HERE = Path(__file__).resolve().parent
PACKET = "bc950a99b1730674fd6b2d36aa1aadaf180f794c91adb97a892fd0029e1cb4d4"


def ellipse_constants(max_mode=160):
    """Rational margins in Lemmas 3.3 and 3.4, after the analytic reductions."""

    def sinh_upper(x):
        # Each successive term ratio is at most x^2/6.
        check(0 < x < 1, "hyperbolic argument")
        return x / (1 - x**2 / 6)

    def exp_upper(x):
        # exp(x) <= (1 - x/n)^(-n), from 1-u <= exp(-u).
        check(0 < x < 8192, "exponential argument")
        return (1 - x / 8192) ** -8192

    pi = Q(22, 7)
    height = 5 * pi / 24
    excursion = sinh_upper(height / 2) ** 2
    check(excursion < Q(".12") and 4 + 3 * excursion < 5, "finite ellipse")
    # On the first boundary |s/2| >= pi/48. If |Im(s/2)| <= .03,
    # then .05 < |Re(s/2)| < pi-.05, so use sin(.05) >= .05-.05^3/6.
    a = Q(".05")
    check(
        (Q("3.14") / 48) ** 2 > a**2 + Q(".03") ** 2
        and 25 * pi / 48 < Q("3.14") - a
        and a - a**3 / 6 > Q(".03")
        and a * Q(".03") ** 2 > Q("1e-5")
        and all(
            left - excursion * (right - left) > Q("1e-5")
            for left, right in zip(bounds.END[1:], bounds.END[2:])
        ),
        "finite boundary",
    )
    # Re y >= (1+cos(25/24))/2. The alternating series ends below.
    t = Q(25, 24)
    re_y = 1 - t**2 / 4 + t**4 / 48 - t**6 / 1440
    check(
        re_y > Q(".75")
        and 1 + sinh_upper(Q(5, 48)) ** 2 < Q("1.02")
        and sinh_upper(Q(5, 24)) / (2 * re_y) < Q(".2"),
        "compact logarithm",
    )
    check(
        5 < 2 / Q(".378") < 2 / Q(".377") < 6
        and 6 * Q(".2") < Q("3.14")
        and 17 / Q("1.02") ** 6 - 1 > 3**2
        and 17 / Q(".75") ** 6 + 1 < 10**2,
        "compact far roots",
    )
    # Six pieces with four endpoint terms each. |xi| <= 16,
    # 2 sqrt(segment length) <= 12. The remote series uses |x/16|^2 < 1/2.
    finite = Q("1.1") * 803**64
    patch = 10**51 * ((3**360 - 1) // 2)
    remote = 2 * 2 * 10**43 * 2 / Q(".377")
    check(
        Q(10, 16) ** 2 < Q(1, 2)
        and 10 * 50 + 4 * (24 * 12 * 16 * max(finite, patch) + 10 * remote) < 10**230,
        "endpoint primitives",
    )
    # sin(t) <= t-t^3/6+t^5/120 for 0 <= t <= 13(pi-1)/24 < pi/2.
    t = 13 * (pi - 1) / 24
    y = (t - t**3 / 6 + t**5 / 120) ** 2 + sinh_upper((pi - 1) / 8) ** 2
    check(
        t < Q("3.14") / 2 and y < Q(".93") and 16 * y**5 / (17 - y**5) < Q(".75"),
        "outer ellipse",
    )
    check((pi - 1) / 4 < height, "common strip")
    check(Q("1.1") * 113 * exp_upper(112 * height) < 10**36, "trial growth")
    check(exp_upper(max_mode * height) < 10**47, "moment growth")


def analytic(offset):
    """Exact margins in the angular quadrature section, downstream of the analytic bounds."""
    check(offset in (0, 128), "rule increment")
    ellipse_constants()
    for n, rho, lim, m in [
        (4096 + offset, Q(3, 2), 510, 1190),
        (1216 + offset, Q(2), 165, 612),
    ]:
        factor = 10**lim * 10**4 * rho**448
        check(max((1 + factor) ** 2, factor * 10**47) < 10**m, "ellipse bounds")
        check(8 * 10**m * rho ** (-2 * n) / (1 - 1 / rho) < Q("1e-116"), "Gauss error")
    check(10**21 * 2**10 * Q(8, 7) * Q(1, 8) ** 80 < Q("1e-48"), "center truncation")
    check(10**39 * 2**10 * Q(8, 7) * Q(1, 8) ** 80 < Q("1e-29"), "source truncation")
    check(2 * 10**51 * Q(1, 2) ** 360 * 4 < Q("1e-48"), "Taylor remainder")
    check(28 * Q(84, 160) ** 280 < Q("1e-75"), "remote truncation")
    for e, cut in [(25, "1e-57"), (43, "1e-40")]:
        check(2 * (2 + 10**e) * Q(1, 4) ** 140 * Q(4, 3) < Q(cut), "outer truncation")
    # Ratios and inverse norms on the real cells.
    check(Q("3.1") + 1 + 112 * Q("1.1") / Q(".11") < 10**5, "angular defect")
    error = Q("2e-28")
    check(10**10 * (Q("1e-66") + Q("1e-116")) < error**2, "inverse error")
    check(2 * error + Q("1e-58") < Q("1e-26"), "norm difference")
    for norm, pad in [(2, "1e-22"), (300000, "1e-16")]:
        check(19 * 2 * (2 * error * norm + Q("1e-116")) < Q(pad), "moment error")
    t = Q(15, 7) / 3**42
    check(t < Q("2e-20") and Q(22, 7) * 10**10 * t**3 / 12 < Q("2e-25") ** 2, "collar")
    check(Q(22, 7) * Q("1e-40") + Q("2e-25") < Q("1e-24"), "residual allowance")
    check(
        Q(15, 7) / 3**18 < Q("6e-9") and 21000**2 * Q("6e-9") ** 3 / 3 < Q("6e-9") ** 2,
        "derivative collar",
    )
    check(
        Q("1.1") * Q("4e-8") + Q("1.22e-17") * (10**6 + Q("4e-8")) < Q("1e-7"),
        "product error",
    )


def collect(text, offset):
    """Sanity-check a fresh child process, including complete index coverage."""
    lines = text.splitlines()
    check(lines[-1:] == ["VERIFIED 47 5 231"], "incomplete native calculation")
    check(len(lines) == 3 + 1 + 47 + 5 + 231 + 1, "unexpected output length")
    check(all(s.startswith("MODEL ") for s in lines[:3]), "three centers")
    check(lines[3] == f"RULES {4096 + offset} {1216 + offset}", "quadrature order")
    cells = lines[4:51]
    check(
        all(s.startswith("CELL ") for s in cells)
        and sorted(int(s.split()[1]) for s in cells) == list(range(47)),
        "cells",
    )
    r = []
    for i, s in enumerate(lines[51:56]):
        col = s.split()
        check(col[:2] == ["RESIDUAL", str(i)], "residual panel")
        v = Q(int(col[2]), 10**24)
        check(0 < v < bounds.SLOPE[i], "panel norm")
        r.append(v)
    cost = sum(a * b for a, b in zip(bounds.COST, r, strict=True))
    check(cost < Q("3.18e-17") and sum(r) < Q("8.67e-18"), "residual total")
    rows = []
    for j, s in enumerate(lines[56:-1]):
        col = s.split()
        check(col[:2] == ["COLUMN", str(j)] and len(col) == 5, "retained index")
        u, v, e = map(int, col[2:])
        check(0 < e <= min(u, v) and u < 342000000 and v < 6520000000, "column limits")
        rows.append([u, v, e])
    maxima = [max(col) for col in zip(*rows, strict=True)]
    return dict(
        orders=[4096 + offset, 1216 + offset],
        cell_count=47,
        residual_upper_1e24=[int(x * 10**24) for x in r],
        residual_cost=str(cost),
        columns_upper_1e12=rows,
        maxima_upper_1e12=maxima,
        model_diagnostics=lines[:3],
        cell_diagnostics=sorted(cells, key=lambda s: int(s.split()[1])),
    )


def packages():
    backend = os.environ.get("HQSW_BACKEND", "mpfr")
    check(backend == "mpfr", "this companion requires MPFR")
    return ["mpfr", "gmpxx", "gmp"]


def compile_native(source, out):
    deps = packages()
    flags = ["-pthread"] if sys.platform.startswith("linux") else []
    for flag in shlex.split(
        subprocess.check_output(["pkg-config", "--cflags", "--libs", *deps], text=True)
    ):
        # Treat third-party headers as system headers for compiler diagnostics.
        if flag.startswith("-I") and len(flag) > 2:
            flags.extend(["-isystem", flag[2:]])
        else:
            flags.append(flag)
    compiler = os.environ.get("CXX", "c++")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(HERE / source),
            *flags,
            "-o",
            str(out),
        ],
        check=True,
    )
    return subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]


def verify_libraries(names):
    check(any(s.startswith("libmpfr.") for s in names), "MPFR missing")
    check(any(s.startswith("libgmp.") for s in names), "GMP missing")
    check(
        not any(s.startswith(("libflint", "libarb")) for s in names),
        "unexpected FLINT or Arb",
    )
    return sorted(
        s for s in names if s.startswith(("libmpfr.", "libgmp.", "libgmpxx."))
    )


def execute(exe, threads, offset, packet):
    argv = [str(exe), str(threads), str(offset)]
    if sys.platform == "darwin":
        result = subprocess.run(
            argv,
            env=dict(os.environ, DYLD_PRINT_LIBRARIES="1"),
            input=packet,
            capture_output=True,
        )
        diag = result.stderr.decode(errors="replace").splitlines()
        for s in diag:
            if not s.startswith("dyld["):
                print(s, file=sys.stderr)
        result.check_returncode()
        names = {Path(s).name.lower() for s in diag if s.startswith("dyld[")}
        return result.stdout, verify_libraries(names)
    check(
        sys.platform.startswith("linux"), "library inspection requires Darwin or Linux"
    )
    deps = subprocess.check_output(["ldd", str(exe)], text=True)
    names = {Path(s.split()[0]).name.lower() for s in deps.splitlines() if s.strip()}
    libs = verify_libraries(names)
    return subprocess.check_output(argv, input=packet), libs


def calculate(threads, offset):
    check(type(threads) is int and 1 <= threads <= 6, "threads")
    analytic(offset)
    z, block, b, w, linear = inputs.read(HERE.parent)
    rows, mods = inputs.proposal(z, block)
    packet = inputs.payload(z, block, rows, mods)
    check(sha256(packet).hexdigest() == PACKET, "native input")
    joined = join.verify(z, b, w, linear)
    finite = blocks.verify(block, mods)
    scratch = Path(os.environ["TMPDIR"])
    check(scratch.is_absolute() and scratch.is_dir(), "temporary directory")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        exe = Path(tmp) / "verify"
        compiler = compile_native("verify.cpp", exe)
        log, libraries = execute(exe, threads, offset, packet)
        native = collect(log.decode("ascii"), offset)
    profile = bounds.verify(z, mods)
    check(
        Q(profile["weighted_radius"]) == Q("1.6e-15")
        and Q(profile["image_ratio_le"]) < 1
        and Q(profile["weighted_lipschitz_le"]) < 1,
        "profile prerequisite",
    )
    check(line.EPS == Q(profile["weighted_radius"]), "Schur profile radius")
    for k, lo, hi in [
        (-2, ".8776725788166753", ".8776725788166786"),
        (-1, "3.1358625517798357", "3.1358625517798390"),
    ]:
        check(
            Q(lo) < z[k] - line.EPS and z[k] + line.EPS < Q(hi), "theorem scalar bounds"
        )
    spectra = [line.verify(z, n) for n in (16, 32)]
    check(
        all(Q(s["max_ratio"]) < Q(7, 5) < Q(3, 2) for s in spectra), "Schur comparison"
    )
    return dict(
        scope="All numerical prerequisites of the qualitative 1D theorem. Requires the accompanying analysis.",
        kernel_formalized=False,
        packet_sha256=PACKET,
        objects=inputs.OBJECTS,
        tail_sha256=inputs.TAIL,
        compiler=compiler,
        backend=os.environ.get("HQSW_BACKEND", "mpfr"),
        versions={
            name: subprocess.check_output(
                ["pkg-config", "--modversion", name], text=True
            ).strip()
            for name in packages()
        },
        checked_libraries=libraries,
        native=native,
        transfer=joined,
        finite=finite,
        profile=profile,
        schur=spectra,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--refine", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            calculate(args.threads, 128 if args.refine else 0), indent=2, sort_keys=True
        )
    )
