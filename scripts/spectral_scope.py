"""Standing analytic assumptions for the degree-24 computation and its consequences."""

VERDICT = "CONDITIONAL_INTERVAL_CAP_CONTINUUM_MORSE0_PASS"


def spectral_scope():
    """A fresh copy for each record. The arithmetic tier describes the computation."""
    return {
        "theorem_status": "conditional",
        "applies_to": ["degree_24_deflation", "original_count", "riesz_and_energy", "part_iii"],
        "assumptions": {
            "weighted_K2": "The continuum kernel estimates hold, including the weighted block bound for K2.",
            "reference_transfer": "The reference operator estimates transfer to the enclosed profile in the stated spaces.",
        },
    }


def require_scope(record):
    if record.get("spectral_scope") != spectral_scope():
        raise ValueError("Missing or changed Section 4 spectral assumptions")
