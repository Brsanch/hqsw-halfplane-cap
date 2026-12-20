"""Scope of the degree-24 numerical evidence used in Sections 4 and 5."""

VERDICT = "INTERVAL_CAP_CONTINUUM_MORSE0_PASS"


def spectral_scope():
    """The archive records numerical evidence. Operator proofs are in Section 4."""
    return {
        "theorem_status": "computer_assisted",
        "applies_to": [
            "degree_24_deflation",
            "original_count",
            "riesz_and_energy",
            "part_iii"
        ],
        "section_4": {
            "weighted_K2": "Positive direct-sum comparison and a componentwise Gram bound.",
            "reference_transfer": "Joined reference defects, profile ball and fixed physical deflation.",
        },
        "computational_inputs": [
            "five_panel_profile_enclosure",
            "interval_kernel_and_quadrature_bounds",
            "binary_matrix_error_bounds",
        ],
    }


def require_scope(record):
    if record.get("spectral_scope") != spectral_scope():
        raise ValueError("Missing or changed Section 4 spectral evidence")
