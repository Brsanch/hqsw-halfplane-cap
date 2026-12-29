"""The six immutable Git objects and one untrusted comparison polynomial."""

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

V3 = "084788c39499dcdeebf78800b42b85b67ab06918"
V4 = "fe1bd1dbfd71195c5f1188dbcfac128cc4c7f9bd"
OBJECTS = (
    (
        V3,
        "scripts/a025_center_dyadics.json",
        "b9c35d50b7e1663bb31f6bb771c365290a5beadaf7ba8f75b4bc8c54ca859e46",
    ),
    (
        V3,
        "certs/a025_multipanel_cap.json",
        "39222e295b7810a346f570a719f06e4381e1ec51a6f114a224aa4a0f54d258ce",
    ),
    (
        V3,
        "certs/a025_part1_finite_data.json.gz",
        "be1ae1a0fc6119f47987e742f43a6238e07a4005d1f3a9b69c82b9f0506d4ac7",
    ),
    (
        V4,
        "certs/upstream/a025_multipanel_cap.json",
        "687b791bb9be05596f3f5043996906b3bd66626e3e9462510cdefacd8b014aea",
    ),
    (
        V4,
        "certs/part1_a025_pointwise_witness.json",
        "c775c2cb2e8c33dffcbe7bb292049498da984ae92eb7174b91fb62fc0a815924",
    ),
    (
        V4,
        "certs/track1_continuum_dual_cert.json",
        "34088bfedbee0e9a66ca997de5331dc9367238e8e3042f201be126c77d6d0ff0",
    ),
)
TAIL = "72c9b1552a07c9fedc168fe86be86de75ea011eeee435b588bc26d0c7fead1b0"
START = (0, 65, 98, 131, 180, 229)


def check(test, label):
    if not test:
        raise ValueError(label)


def value(t):
    check(
        type(t) is list and len(t) == 3 and all(type(k) is int for k in t),
        "invalid triple",
    )
    s, m, e = t
    check(
        s in (0, 1)
        and 0 <= m < 2**512
        and abs(e) < 1024
        and (m % 2 or s == m == e == 0),
        "dyadic encoding",
    )
    return (-1) ** s * m * F(2) ** e


def parse(b, digest, compressed=False):
    check(hashlib.sha256(b).hexdigest() == digest, "input hash")
    return json.loads(gzip.decompress(b) if compressed else b, parse_float=Decimal)


def blob(repo, tag, name):
    objects = Path(repo) / "pinned"
    if objects.is_dir():
        return (objects / tag / name).read_bytes()
    return subprocess.check_output(
        [
            "git",
            "--no-lazy-fetch",
            "--no-replace-objects",
            "-C",
            str(repo),
            "cat-file",
            "blob",
            tag + ":" + name,
        ]
    )


def read(repo):
    def get(tag, name, h):
        return parse(blob(repo, tag, name), h, name.endswith(".gz"))

    driver, cap, block, b, w, linear = (get(*o) for o in OBJECTS)
    check(
        driver == cap["z_bar_exact"] == block["z_bar"] and len(driver) == 231,
        "center mismatch",
    )
    check(
        cap["source_hashes"]["a025_center_dyadics.json"] == OBJECTS[0][2]
        and cap["source_hashes"]["a025_part1_finite_data.json.gz"] == OBJECTS[2][2],
        "block binding",
    )
    for c in (cap, b):
        check(
            c["alpha"] == "1/4"
            and c["pin_panel"] == 3
            and c["c_pin_frac"] == [30647394, 100000000]
            and c["N_list"] == [64, 32, 32, 48, 48]
            and c["edges_frac"] == [[0, 1], [1, 20], [1, 4], [1, 1], [4, 1]],
            "coordinate system",
        )
    return list(map(value, driver)), block, b, w, linear


def factor(p):
    # Decimal ln and exp are correctly rounded to nearest. Widen each by one ulp.
    nearest = Context(prec=110)
    arg = nearest.ln(Decimal(17))
    ans = []
    for mode, step in [
        (ROUND_FLOOR, nearest.next_minus),
        (ROUND_CEILING, nearest.next_plus),
    ]:
        ctx = Context(prec=110, rounding=mode)
        t = ctx.divide(
            ctx.multiply(step(arg), Decimal(p.numerator)), Decimal(2 * p.denominator)
        )
        ans.append(F(step(nearest.exp(t))))
    return ans


def proposal(z, data):
    tail = parse(Path(__file__).with_name("tail.json").read_bytes(), TAIL)
    check(len(tail) == 63 and all(type(t) is int for t in tail), "tail format")
    h = [u - value(v) for u, v in zip(z, data["f_mid"], strict=True)]
    rows = [h[j:k] for j, k in zip(START, START[1:])]
    left = F(1)
    for row in rows[:4]:
        correction = (left - sum(row[::2]) + sum(row[1::2])) / 2
        row.extend([-correction, correction])
        check(sum(row[::2]) - sum(row[1::2]) == left, "endpoint")
        left = sum(row)
    rows[-1].extend(F(t, 2**125) for t in tail)
    # The native stage completes the last coefficient symbolically. Send a
    # strict bound for that value, including the uncertainty in the power.
    last = max(abs(left * f - sum(rows[-1])) for f in factor(z[-2])) + F(1, 10**95)
    mods = [list(map(abs, r)) for r in rows]
    mods[-1].append(last)
    check([len(r) for r in mods] == [67, 35, 35, 51, 113], "degrees")
    check(
        sum(map(sum, mods)) < F("4.22") and max(map(sum, mods)) < F("1.1"), "trial mass"
    )
    for i, r in enumerate(mods):
        check(
            rows[i][0] - sum(r[1:]) > F(".65" if i == 4 else ".11"),
            f"trial minimum {i}",
        )
    check(
        sum(sum(r[START[i + 1] - START[i] :]) for i, r in enumerate(mods))
        < F("1.42e-17"),
        "trial omission",
    )
    return rows, mods


def payload(z, data, rows, mods):
    mat = data["J_mid"]
    check(len(mat) == 231 and all(len(r) == 231 for r in mat), "matrix size")
    col = [value(mat[i][j]) for j in range(231) for i in range(229)]
    v = z + sum(rows, []) + [mods[-1][-1]] + col
    return ("\n".join(map(str, v)) + "\n").encode("ascii")
