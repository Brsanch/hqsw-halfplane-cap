# Computer-Assisted Profile Enclosure, a Spectral Count, and Stable Blowup for Half-Plane 1D-gSQG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634322.svg)](https://doi.org/10.5281/zenodo.24634322)

**Working draft.** Section 4 gives the weighted block proof for $K_2$ and the transfer from the joined reference to the enclosed profile. These results use interval enclosures and finite matrix error bounds. Public release is on hold.

**Version scope.** The $1.2\times10^{-12}$ enclosure in the v3.0.0 manuscript was withdrawn after an error was found in the old center. The pointwise certificate below uses a rebuilt center and a different five-panel approximation. Its radii belong to that new center.

This revision accompanies the preprint

> B. Sanchez, *Computer-Assisted Profile Enclosure, a Spectral Count, and Stable Blowup for Half-Plane 1D-gSQG* (2026, revised preprint).

Existence of a finite-time self-similar blowup solution for the half-plane 1D-gSQG reduction, for every $\alpha \in (0, 1/2)$, is due to Hou, Qin, Sire, and Wu (arXiv:2603.11301). At $\alpha = 1/4$ this archive studies an enclosed self-similar profile. The continuum count gives exactly two simple symmetry eigenvalues, $0$ and $1$, for the original operator in $\operatorname{Re}z\ge-0.035$. Theorem 5.7 gives nonlinear stability and finite-time slope blowup using the degree-24 bounds. Proposition 5.5 proves the required weighted local well-posedness and continuation. Identification with the profile constructed in Hou–Qin–Sire–Wu remains open. The revised manuscript uses the current pointwise certificate. Some downstream Lean witnesses use earlier numerical inputs. See [the reduction and center comparison](lean/REDUCTION_STATUS.md) for the scope of the formal result.

## Overview of Results

1. **Pointwise profile at $\alpha=1/4$** (`certs/a025_multipanel_cap.json`).

   The Newton–Kantorovich calculation uses a main precision of 60 digits, degrees $(64,32,32,48,48)$ and dimension 231. It gives $Y\le 2.249\times10^{-16}$ and $Z\le 0.844207<1$. The radii polynomial passes at the two test radii $3.10\times10^{-15}$ and $1.80\times10^{-9}$. The parameter intervals imply

   - $p^* \in [0.87767257881667,\,0.87767257881669]$,
   - $\tilde c_\ell^* \in [2.64779614959918,\,2.64779614959923]$,
   - $\tilde c_\theta^* \in [0.32389807479959,\,0.32389807479962]$,
   - $\lambda_0^* \in [3.1358625517798,3.1358625517799]$,
   - $b_* \in [1.0156998433576,1.0156998433577]$.

2. **Separate parameter-box experiment** (`certs/a025_box_continuation_cert.json`).

   The box $[0.24994999,0.24995001]$ excludes $1/4$. The revised diagnostic evaluates $\tilde c_\theta=2\alpha\tilde c_\ell-1$ from the archived inputs, giving $[0.32386417,0.32386457]$ after outward rounding. The endpoint and midpoint checks are heuristic. It supplies no uniform continuum enclosure.

3. **Conditional finite Galerkin transfer** (`certs/coupled_a025_profile_stability_cert.json`).

   This calculation uses the smaller test radius from item 1 for $N=400$ and $\beta_w=31/25$. The eigenvector correction is fixed at the finite reference matrix. Assumption G requires the component budgets to cover the raw center’s integral velocity defects through two derivatives and all join errors. They must also absorb additive errors between the decimal $N=96$ reference and its binary64 assembly, including parameter rounding, jet evaluation, mass solves, matrix products and deflation subtraction. Both premises remain open. Under G the perturbation is bounded by $1.405\times10^{-6}$. The respective direct resolvent bounds at $-0.035$ and $-0.035+0.12i$ are 53.971 and 59.898. For the finite transport matrix the manuscript uses the full advection and local perturbation norms, giving a symmetric-part upper bound of $-0.161991$. The verifier reads the archived component bounds, adds the advection and local terms with the Cholesky allowance, and replays the two resolvent transfers. The producers compute the component norms and compare hashes of the four binary64 matrices used for the reference, transport, correction and deflated operator. The change of $D_2$ alone is diagnostic.

4. **Weighted-$L^2$ continuum counts for Stage B and the original operator** (`certs/part2_unconditional_morse0_cert.json`, `interval_cap`).

   The joined reference defines $\tau_{\rm ref}=\log\Theta_{\rm ref}/\bar c_\theta$. The compression has 69 panels of degree 24 on $[-46,22]$, so $N=1725$. Each profile join uses the exact time of its shared spatial endpoint. The Gaussian columns and the compression use reference time. We pull the rank-two operator back to physical space and hold it fixed during transfer. This calculation is independent of assumption G.

   - The positive block comparison gives $\|K_{2,\rm ref}\|\le0.662721$ including the tails. The norm of the full reference kernel after deflation is at most $3.952540$. The transfer changes this kernel by at most $1.194\times10^{-6}$ and the resolvent product by less than $9.43\times10^{-6}$ on the closed half-disk of radius 20.
   - The whole-line estimate gives $\Phi_W(20)\le 0.94050$ in the exterior of the half-disk centered at $-0.035$. Interval bounds on cells and analytic bounds on both infinite tails enter the kernel and derivative estimates.
   - The upper half-contour has 294 vertical and 30 circular segments. The corresponding contractions are at most 0.64809 and 0.15567. The vertical inverse bound is 32.433. The maximum Schur ratio and complementary-block bound on the Schur segments are at most 0.91705 and 0.69016.
   - The three quadrature orders are 104, 96 and 88. At $\rho=5/4$, 17,664 target arcs and all auxiliary inverse boxes are covered by five convex log-coordinate domains. Positivity of the real part of the coordinate derivative gives a single analytic inverse on each image. The argument principle extends boundary coverage to the filled ellipse.
   - The vertical endpoint error before inflow is at most $1.213\times10^{-5}$. Including inflow gives at most $0.00522423$. A homotopy including this full error transfers the count from the polygon of computed matrices. The determinant perturbation bound is $0.00015617$ and the winding interval lies in $[-0.07293,0.07293]$, giving count zero. The exact finite determinant is holomorphic. The maximum principle bounds the inverse throughout the half-disk at each invertible step of the homotopy, so finitely many Neumann steps give invertibility for the full deflated operator.

   **Resolvent and original spectrum.** Theorem 4.7 and `certs/part2_stageb_resolvent.json` use the same degree-24 columns. In $\operatorname{Re}z\ge-0.035$ the deflated resolvent norm is at most 240.26. For $|z+0.035|\ge23$ in this half-plane, the Woodbury contraction is at most 0.88587 and the original resolvent norm is at most 383. On the line $\operatorname{Re}z=-0.03$, the two-sided Plancherel integral divided by $2\pi$ is bounded by $19238\|h\|^2$ for $|t|\ge23$ and $9.91\|h\|^2$ for $|t|\ge100$. The second range is contained in the first.

   **The original count.** Theorem 4.8 compares the Stage B determinant with $z(z-1)/(z+1/2)^2$. Whole-line rational trial functions enclose the two resolvent columns on 17 frequency intervals and their reflections. The largest error divided by the lower bound for the comparison matrix's least singular value is at most 0.34970. The outer arc closes by Theorem 4.7. Thus the only spectrum of the original operator in the stated half-plane is the pair of simple symmetry eigenvalues $0,1$. The gate checks the archived comparison inequalities in `certs/part2_stageb_winding.json`. The full command below regenerates the trial solutions and checks the spatial estimates at 251,600 quadrature nodes with analytic remainders for the cells and both infinite tails.

   **Projection norms and energy.** Theorem 4.9 and `certs/part2_stageb_energy.json` use the same degree-24 columns. The individual projections satisfy $\|P_0\|\le23.933$ and $\|P_1\|\le17.444$. On $\operatorname{Re}z=-0.03$, the normalized two-sided integral for $|t|<23$ is at most $53006\|h\|^2$ for all data and $44810\|h\|^2$ on the stable space. Adding the tail at 23 once gives a stable upper bound of $44807.585+19031.925=63839.510$. Part III uses the bounds $0.033$ and $64047$. The Poisson transfer accounts for the poles at zero and one. The separate scalar comparison in the energy archive uses earlier radii and is included only for reproducibility.

   The earlier hybrid continuum computation is preserved in `certs/part2_continuum_morse0_cert.json`.

5. **Historical degree-20 Lyapunov and Riesz comparison** (`certs/part2_lyapunov_riesz_cert.json`, `interval_cap_with_float64_auxiliaries`).

   This calculation uses degree 20 and constructs a separate rank-two deflation, held fixed in physical space using the LR reference coordinates. The winding of $\det S^*$ measures $N_{\rm un}-N_{\rm def,LR}$. Interpreting its value 2 as an absolute count requires a zero count for the LR deflation. The vertical resolvent and Kato transfer estimates alone do not establish that premise. The interior resolvent, circle estimates and Lyapunov bounds also assume that the LR compression errors cover low-side inflow and that the floating-point and complex quadrature estimates in the LR disclosure hold. The LR transfer from the raw profile also requires bounds covering its nonlocal velocity defects and join mismatches. The LR driver omits these terms. Its sampled characteristic identity holds by construction. The certificate records these conditions in `conditional_on`.

6. **Nonlinear stability and finite-time blowup** ($\alpha=1/4$, [rational certificate](certs/part3_stageb.json)).

   Part III uses the two projections and stable energy from item 4 at the enclosed profile. The profile equation and the odd kernel give the derivative estimates. The linear part of the initial change of scale lies in the two symmetry directions and disappears under the stable projection. The energy estimate keeps one level-two norm in the nonlinear terms. For every odd $H^4_w$ perturbation of norm at most $3\cdot10^{-29}$, the initial energy square root is at most $0.066$ times the bootstrap radius $10^{-23}$ after modulation. The dissipation margin is at least $0.0129$.

   Proposition 5.5 evolves the full rescaled field $f$ in $y=\operatorname{arsinh} x$. The unknown $(1+x^2)^{(b+1/2)/2} f^{\prime\prime}$ satisfies a transport equation on the line. Odd kernel cancellation gives the fourth velocity derivative estimate for $1<b<3/2$, including $b=31/25$. The order-three bound then gives continuation in $H^4_w$. The rescaled perturbation decays in $H^3_w$ and the physical slope diverges in finite time. Conditions (L1)–(L4) apply only to item 5 and the older calculation in [the LR nonlinear archive](certs/part3_nonlinear_blowup_cert.json).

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

The gate checks archived hashes, arithmetic and witness data. It rebuilds the degree-24 Part III scalar bounds with exact rational arithmetic, including the integrability margins and the gap to the continuation threshold. The PDE argument is in the [manuscript](paper/hqsw_halfplane_a025_cap.pdf). Its computer-assisted inputs include the continuum estimates (E1)–(E6) and the archived linear enclosures. The two full commands below regenerate the spatial trial estimates for Theorems 4.8 and 4.9. The certificate producers perform the numerical enclosures. The alpha-box calculation is a historical diagnostic. Its original producer is unavailable, so the diagnostic report identifies the seed hash it can verify and records the missing producer separately.

The degree-24 records use the field `spectral_scope` to identify the analytic estimates in Section 4 and the computational inputs. The historical filenames containing `unconditional` are retained for compatibility. The manuscript gives the operator arguments. The numerical checks use outward interval arithmetic, IEEE binary64 with gradual underflow and classical matrix products.

**Kernel and reference replay.** Run `python3 scripts/check_part2_transfer.py` to reconstruct the real cells, all 5,148 weighted inequalities and the transfer from archived nonlocal velocity defects. The replay applies both positive matrix products with directed sums, independently of the binary32 table and BLAS. Add `--full` to recompute the spatial defects as well. Rebuilding the entire contour requires the degree-24 producer below.

**Rebuilding Part I.** Run `python3 scripts/certify_part1_pointwise_a025.py` in a clean source export with a writable `certs/` directory. This reconstructs (E1)–(E6), writes the pointwise certificate and compressed finite witness, then checks (Q1)–(Q5). The 231 center coordinates come from `scripts/a025_center_dyadics.json` as exact dyadic triples. Only the layout and pin are taken from `step1_multipanel_newton50.json`. The proof no longer depends on reproducing a floating-point Newton step. Allow several hours with two workers.

**Exact replay.** Run `python3 scripts/check_q1_q4_a025.py` to check source hashes, the center, all stored matrix entries and the rational inequalities, including a 1% increase of all three budgets at both radii. This fast check assumes the continuum enclosures. The Lean reduction assumes differentiability, (E1)–(E6) and the finite inequalities. The analytic estimates and the implementation of interval arithmetic in Python and mpmath remain external to Lean.

**Revision of the profile bounds.** The earlier five-panel proof used inconsistent inner meshes, omitted the singular change of variables in a near integral and gave an incomplete mixed derivative bound. The corrected proof fixes each nested mesh on its outer cell, includes the full Jacobian and uses independent tangents and sign intervals. Its omitted-column estimate controls high retained modes and the remaining tail in one Cauchy–Schwarz inequality. The old witness is superseded.

For an isolated finite comparison set `HQSW_CERT_DIR` to the same output directory for the three finite scripts below, starting with `step3_dwr_iv_cert.py`. The Step 1 inputs and pointwise enclosure come from the repository. Use a separate copy for full regeneration. Timings and hashes in a fresh run differ from this archived snapshot.

```bash
# Fast provenance & closure-inequality consistency gate on archived certificates
bash scripts/gate.sh

# Provenance, exact finite witness and closure inequalities
python3 scripts/verify_all.py

# Replay Theorem 4.7 from the degree-24 archive, or print the derived JSON with --emit
python3 scripts/part2_stageb_resolvent.py

# Regenerate and check all spatial bounds for Theorem 4.8 (about three minutes)
python3 scripts/certify_part2_winding.py --full

# Rebuild the adjoint trials and the C^4 inputs to the scalar comparison.
# This and the winding command both use the checked degree-24 archive.
python3 scripts/certify_part2_energy.py --full

# Rebuild current Part III scalar estimates from checked degree-24 inputs
python3 scripts/certify_part3_stageb.py
python3 scripts/skeptic_part3_stageb.py

# Historical C^4 comparison only (~4 min)
python3 scripts/skeptic_part3_nonlinear_blowup.py --check-c4-only

# Upstream certificates. The continuum stages take several hours.
python3 scripts/certify_part1_pointwise_a025.py
python3 scripts/step3_dwr_iv_cert.py
python3 scripts/certify_coupled_a025.py
python3 scripts/skeptic_verify_coupled.py
python3 scripts/certify_part2_unconditional_morse0.py
python3 scripts/check_part2_unconditional_morse0.py
python3 scripts/certify_part2_lyapunov_riesz.py

# Historical nonlinear calculation under (L1)-(L4) and its cross-check (~4 min)
python3 scripts/certify_part3_nonlinear_blowup.py
python3 scripts/skeptic_part3_nonlinear_blowup.py

# Optional historical collocation diagnostic only
python3 scripts/certify_part1_alpha_box.py 1 100000000
python3 scripts/skeptic_part1_alpha_box.py

# Build all Lean 4 modules (rational closure witnesses + ell^1 NK reduction; Mathlib v4.29.0)
(cd lean && lake build)

# Build and audit the pure Lean 4 tail_lemma package (zero Mathlib)
cd lean/tail_lemma && lake build && lake env lean Audit.lean
```

## License

MIT License. See `LICENSE`.
