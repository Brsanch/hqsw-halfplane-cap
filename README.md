# Computer-Assisted Enclosure, Weighted-$L^2$ Stability, and Nonlinear Blowup for Half-Plane 1D-gSQG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634322.svg)](https://doi.org/10.5281/zenodo.24634322)

**Preprint.**

**Version scope.** The $1.2\times10^{-12}$ enclosure in the v3.0.0 manuscript was withdrawn after an error was found in the old center. The pointwise certificate below uses a rebuilt center and a different five-panel approximation. Its radii belong to that new center.

This revision accompanies the preprint

> B. Sanchez, *Computer-Assisted Enclosure, Weighted-$L^2$ Stability, and Nonlinear Blowup for Half-Plane 1D-gSQG* (2026, revised preprint).

Existence of a finite-time self-similar blowup solution for the half-plane 1D-gSQG reduction, for every $\alpha \in (0, 1/2)$, is due to Hou, Qin, Sire, and Wu (arXiv:2603.11301). At $\alpha = 1/4$ this archive studies an enclosed self-similar profile. The continuum count below applies to one specific deflated operator. The nonlinear stability and blowup calculations depend on the additional hypotheses in items 5–6. Identification with the profile constructed in Hou–Qin–Sire–Wu remains open. The revised manuscript uses the current pointwise certificate. Some downstream Lean witnesses use earlier numerical inputs. See [the reduction and center comparison](lean/REDUCTION_STATUS.md) for the scope of the formal result.

## Overview of Results

1. **Pointwise profile at $\alpha=1/4$** (`certs/a025_multipanel_cap.json`).

   The Newton–Kantorovich calculation uses a main precision of 60 digits, degrees $(64,32,32,48,48)$ and dimension 231. It gives $Y\le 2.248\times10^{-16}$ and $Z\le 0.758966<1$. The radii polynomial passes at the two test radii $3.10\times10^{-15}$ and $1.80\times10^{-9}$. The parameter intervals imply

   - $p^* \in [0.87767257881667,\,0.87767257881669]$,
   - $\tilde c_\ell^* \in [2.64779614959918,\,2.64779614959923]$,
   - $\tilde c_\theta^* \in [0.32389807479959,\,0.32389807479962]$.

2. **Separate parameter-box experiment** (`certs/a025_box_continuation_cert.json`).

   The box $[0.24994999,0.24995001]$ excludes $1/4$. This older collocation calculation has heuristic endpoint and midpoint checks. It supplies no uniform continuum enclosure.

3. **Conditional finite Galerkin transfer** (`certs/coupled_a025_profile_stability_cert.json`).

   This calculation uses the smaller test radius from item 1 for $N=400$ and $\beta_w=31/25$. The eigenvector correction is fixed at the finite reference matrix. Applying the reported bounds to the true profile assumes the budgets cover both the raw center’s nonlocal velocity defects and its join errors (assumption G). Under this assumption the perturbation is bounded by $1.405\times10^{-6}$. The respective direct resolvent bounds at $-0.035$ and $-0.035+0.12i$ are 53.971 and 59.898. For the finite transport matrix the manuscript uses the full advection and local perturbation norms, giving a symmetric-part upper bound of $-0.161991$. The sharper value in the archived record would require a discrete integration-by-parts estimate.

4. **Weighted-$L^2$ continuum count for the Stage B deflation** (`certs/part2_unconditional_morse0_cert.json`, `interval_cap`).

   The joined reference defines $\tau_{\rm ref}=\log\Theta_{\rm ref}/\bar c_\theta$. The compression has 69 panels of degree 24 on $[-46,22]$, so $N=1725$. Each profile join uses the exact time of its shared spatial endpoint. The Gaussian columns and the compression use reference time. We pull the rank-two operator back to physical space and hold it fixed during transfer. This calculation is independent of assumption G.

   - The whole-line estimate gives $\Phi_W(20)\le 0.94050$ in the exterior of the half-disk centered at $-0.035$. Interval bounds on cells and analytic bounds on both infinite tails enter the kernel and derivative estimates.
   - The upper half-contour has 294 vertical and 30 circular segments. The corresponding contractions are at most 0.64809 and 0.15567. The vertical inverse bound is 32.433. The maximum Schur ratio and complementary-block bound on the Schur segments are at most 0.93378 and 0.69422.
   - The three quadrature orders are 104, 96 and 88. At $\rho=5/4$, 17,664 target arcs and all auxiliary inverse boxes are covered by five convex log-coordinate domains. Positivity of the real part of the coordinate derivative gives a single analytic inverse on each image. The argument principle extends boundary coverage to the filled ellipse.
   - The vertical endpoint error before inflow is at most $1.213\times10^{-5}$. Including inflow gives at most $0.00522423$. A homotopy including this full error transfers the count from the polygon of computed matrices. The determinant perturbation bound is $0.00015617$ and the winding interval lies in $[-0.07293,0.07293]$, giving count zero.

   The earlier hybrid continuum computation is preserved in `certs/part2_continuum_morse0_cert.json`.

5. **Conditional Lyapunov and Riesz bounds** (`certs/part2_lyapunov_riesz_cert.json`, `interval_cap_with_float64_auxiliaries`).

   This calculation uses degree 20 and constructs a separate rank-two deflation, held fixed in physical space using the LR reference coordinates. The winding of $\det S^*$ measures $N_{\rm un}-N_{\rm def,LR}$. Interpreting its value 2 as an absolute count requires a zero count for the LR deflation. The vertical resolvent and Kato transfer estimates alone do not establish that premise. The interior resolvent, circle estimates and Lyapunov bounds also assume that the LR compression errors cover low-side inflow and that the floating-point and complex quadrature estimates in the LR disclosure hold. The LR transfer from the raw profile also requires bounds covering its nonlocal velocity defects and join mismatches. The LR driver omits these terms. Its sampled characteristic identity holds by construction. The certificate records these conditions in `conditional_on`.

6. **Conditional nonlinear bootstrap and two-parameter implicit function theorem** (`certs/part3_nonlinear_blowup_cert.json`, `interval_cap_with_part2_auxiliaries`).

   Part III carries all four LR conditions into the energy and modulation estimates. Under those conditions the relative count gives two unstable modes. The two modulation parameters then yield codimension zero. The blowup conclusion further uses the manuscript's Hypothesis 1 on local well-posedness and continuation. The arithmetic replay in `certs/skeptic_part3_nonlinear_blowup.json` checks the resulting inequalities with these same inputs.

7. **Lean 4 Modules (`lean/`):**
   - `lean/HqswHalfplaneCap/A025Backbone.lean` (Lean 4 `v4.29.0`, Mathlib, standard axioms `propext`, `Classical.choice`, `Quot.sound`): checks quadratic radii-polynomial convexity, self-similar parameter identities, Neumann/Block-Schur monotonicity, linear homotopy contraction, Part-III Lyapunov square completion and norm bound, and rational closure witnesses for Parts I–IIIb (for Part III, these are rational-arithmetic checks on archived decimal bounds, not a PDE or blowup formalization). Additional modules (`NKReductionMain.lean`, `A025Reduction.lean`, `ChebTail.lean`) formalize the infinite-dimensional $\ell^1$ reduction modulo hypotheses `(E1)`–`(E6)` and `(Q1)`–`(Q4)` in `lean/REDUCTION_STATUS.md`.
   - `lean/tail_lemma/` (pure Lean 4 `v4.29.0`, zero Mathlib, `Audit.lean` verifies all 35 theorems depend only on `[]` or `[propext]`): formalizes the algebraic Mellin-tail inversion, Fubini remainder, block-triangular preconditioner, and non-calculus radii-convexity lemmas with typed interfaces for the analytic calculus steps.

## Repository Layout

- `scripts/` — Certification scripts (`certify_part2_lyapunov_riesz.py`, `part3_c4_ball_5panel_iv.py`, `certify_part3_nonlinear_blowup.py`, etc.), provenance and closure-inequality checker (`verify_all.py`), cross-check scripts (`check_part2_unconditional_morse0.py`, `skeptic_part3_nonlinear_blowup.py`), and `gate.sh`.
- `certs/` — Archived JSON certificates (`a025_multipanel_cap.json`, `a025_box_continuation_cert.json`, `coupled_a025_profile_stability_cert.json`, `part2_unconditional_morse0_cert.json`, `part2_lyapunov_riesz_cert.json`, `part3_nonlinear_blowup_cert.json`, etc.), cross-check reports, and `SHA256SUMS.txt`.
- `lean/` — Lean 4 algebraic & closure backbone (`HqswHalfplaneCap/`), `REDUCTION_STATUS.md`, and pure Lean 4 core (`tail_lemma/`).
- `paper/` — LaTeX manuscript (`hqsw_halfplane_a025_cap.tex`) and compiled PDF of this revision.
- `CITATION.cff`, `pyproject.toml`, `llms.txt` — Structured citation metadata, package metadata, and machine-readable theorem/artifact index.

## Reproduction

Requires Python 3.11+ with `numpy`, `scipy`, and `mpmath`.

Note on verification scope: `bash scripts/gate.sh` and `python3 scripts/verify_all.py` run a fast **SHA-256 provenance and closure-inequality consistency check** directly against the archived JSON certificates; they do **not** re-derive the Part-I, Part-II, Part-IIIa, or Part-IIIb certificates from scratch. Full regeneration from scratch is performed by the individual `certify_*.py` scripts below.

```bash
# Fast provenance & closure-inequality consistency gate on archived certificates
bash scripts/gate.sh

# Provenance, exact finite witness and closure inequalities
python3 scripts/verify_all.py

# Recompute Part-III 50-digit 5-panel C^4 cascade and Level-3 dissipativity from scratch (~4 min)
python3 scripts/skeptic_part3_nonlinear_blowup.py --check-c4-only

# Upstream certificates. The continuum stages take several hours.
python3 scripts/certify_part1_pointwise_a025.py
python3 scripts/certify_part1_alpha_box.py 1 100000000
python3 scripts/certify_part2_unconditional_morse0.py
python3 scripts/check_part2_unconditional_morse0.py
python3 scripts/certify_part2_lyapunov_riesz.py

# Full regeneration of Part IIIb nonlinear blowup certificate + cross-check (~4 min)
python3 scripts/certify_part3_nonlinear_blowup.py
python3 scripts/skeptic_part3_nonlinear_blowup.py

# Build all Lean 4 modules (rational closure witnesses + ell^1 NK reduction; Mathlib v4.29.0)
(cd lean && lake build)

# Build and audit the pure Lean 4 tail_lemma package (zero Mathlib)
cd lean/tail_lemma && lake build && lake env lean Audit.lean
```

## License

MIT License. See `LICENSE`.
