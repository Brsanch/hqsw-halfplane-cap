"""Verify the distribution inventory and SHA-256 digests using the standard library."""
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "certs/SHA256SUMS.txt"

# Independent of both the manifest and the files still present on disk.
# Keep the list explicit so deleting a file and its digest cannot silently pass.
EXPECTED = frozenset("""
CITATION.cff
LICENSE
README.md
certs/a025_box_continuation_cert.json
certs/a025_multipanel_cap.json
certs/a025_part1_finite_data.json.gz
certs/check_part2_unconditional.json
certs/coupled_a025_profile_stability_cert.json
certs/part2_continuum_morse0_cert.json
certs/part2_lyapunov_riesz_cert.json
certs/part2_stageb_energy.json
certs/part2_stageb_resolvent.json
certs/part2_stageb_winding.json
certs/part2_unconditional_morse0_cert.json
certs/part3_nonlinear_blowup_cert.json
certs/part3_stageb.json
certs/profile_transfer_provenance.json
certs/skeptic_part1_box.json
certs/skeptic_part1_pointwise.json
certs/skeptic_part2_continuum.json
certs/skeptic_part3_nonlinear_blowup.json
certs/skeptic_verify_coupled.json
certs/step3_dwr_iv_cert.json
lean/HqswHalfplaneCap.lean
lean/HqswHalfplaneCap/A025Backbone.lean
lean/HqswHalfplaneCap/A025Reduction.lean
lean/HqswHalfplaneCap/ChebTail.lean
lean/HqswHalfplaneCap/FixedPointPrelude.lean
lean/HqswHalfplaneCap/NKReduction.lean
lean/HqswHalfplaneCap/NKReductionMain.lean
lean/REDUCTION_STATUS.md
lean/lakefile.toml
lean/lean-toolchain
lean/tail_lemma/Audit.lean
lean/tail_lemma/HQSWTailLemma.lean
lean/tail_lemma/HQSWTailLemma/Lemmas.lean
lean/tail_lemma/HQSWTailLemma/OrderedField.lean
lean/tail_lemma/HQSWTailLemma/RatQ.lean
lean/tail_lemma/HQSWTailLemma/SymbolicInterface.lean
lean/tail_lemma/HQSWTailLemma/Witnesses.lean
lean/tail_lemma/lakefile.toml
lean/tail_lemma/lean-toolchain
llms.txt
paper/hqsw_halfplane_a025_cap.pdf
paper/hqsw_halfplane_a025_cap.tex
pyproject.toml
scripts/a025_center.py
scripts/a025_center_dyadics.json
scripts/analytic_iv_bounds.py
scripts/archive_manifest.py
scripts/box_anchor50.json
scripts/certify_coupled_a025.py
scripts/certify_part1_alpha_box.py
scripts/certify_part1_pointwise_a025.py
scripts/certify_part2_continuum_morse0.py
scripts/certify_part2_energy.py
scripts/certify_part2_lyapunov_riesz.py
scripts/certify_part2_unconditional_morse0.py
scripts/certify_part2_winding.py
scripts/certify_part3_nonlinear_blowup.py
scripts/certify_part3_stageb.py
scripts/check_part2_transfer.py
scripts/check_part2_unconditional_morse0.py
scripts/check_q1_q4_a025.py
scripts/gate.sh
scripts/hqsw_interval.py
scripts/multipanel_f64.py
scripts/multipanel_hp_ac.py
scripts/part2_adjoint.py
scripts/part2_b1_truncation.py
scripts/part2_collars.py
scripts/part2_inflow.py
scripts/part2_integrals.py
scripts/part2_matrix_bounds.py
scripts/part2_node_bounds.py
scripts/part2_real_boxes.py
scripts/part2_stageb_resolvent.py
scripts/part2_winding_space.py
scripts/part2_zref_deltas.py
scripts/part3_c4_ball_5panel_iv.py
scripts/part3_stageb_check.py
scripts/rebuild.py
scripts/rigorous_part1_bounds.py
scripts/rigorous_part1_velocity.py
scripts/scan_beta.py
scripts/skeptic_part1_alpha_box.py
scripts/skeptic_part1_pointwise_a025.py
scripts/skeptic_part2_continuum_morse0.py
scripts/skeptic_part3_nonlinear_blowup.py
scripts/skeptic_part3_stageb.py
scripts/skeptic_verify_coupled.py
scripts/spectral_scope.py
scripts/step1_box_anchor50.py
scripts/step1_hp_newton.json
scripts/step1_multipanel_newton50.json
scripts/step1_multipanel_newton50.py
scripts/step3_dwr_iv_cert.py
scripts/test_archive_manifest.py
scripts/test_hybrid_scope.py
scripts/test_part1_finite.py
scripts/test_part1_quadrature.py
scripts/test_part1_tail.py
scripts/test_part1_transport.py
scripts/test_part2_energy.py
scripts/test_part2_matrix_bounds.py
scripts/test_part2_node_bounds.py
scripts/test_part2_profile_transfer.py
scripts/test_part2_real_boxes.py
scripts/test_part2_stageb_resolvent.py
scripts/test_part2_transfer.py
scripts/test_part2_winding.py
scripts/test_part3_stageb.py
scripts/verify_all.py
""".split())


def verify(root=ROOT):
    entries = {}
    for index, line in enumerate((root / MANIFEST).read_bytes().splitlines(), 1):
        match = re.fullmatch(rb"([a-f0-9]{64})  ([A-Za-z0-9_./-]+)", line)
        if match is None:
            raise ValueError(f"Malformed SHA-256 record at line {index}")
        name = match[2].decode("ascii")
        if name not in EXPECTED:
            raise ValueError(f"Unexpected manifest path {name}")
        if name in entries:
            raise ValueError(f"Duplicate manifest path {name}")
        entries[name] = match[1].decode("ascii")
    missing = EXPECTED.difference(entries)
    if missing:
        raise ValueError(f"Missing manifest paths {sorted(missing)}")
    for name in sorted(EXPECTED):
        file = root / name
        if file.resolve() != file or not file.is_file():
            raise ValueError(f"Expected a regular file at {name}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != entries[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return len(entries)


if __name__ == "__main__":
    try:
        print(f"[PASS] SHA-256 manifest verified ({verify()} files pinned in {MANIFEST})")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Manifest check failed. {error}") from error
