# What the Lean files prove about the α = 1/4 profile certificate, and what they do not

Build: `cd lean && lakelock lake build` (Lean 4.29.0, Mathlib v4.29.0). Every theorem named below
depends only on the standard axioms `propext`, `Classical.choice` and `Quot.sound` (`#print axioms`).

## Proved in Lean

| File | Content |
|---|---|
| `NKReduction.lean` | On `ℓ¹(ι)` for any index type: column criterion for the operator norm (`opNorm_le_of_col`), `‖v‖ = ∑_{i∈S}|vᵢ| + tailNorm S v`, the splice operator `A = A_S ⊕ I` (`blockOp`) and its coordinates. |
| `NKReductionMain.lean` | `nk_unique_zero_of_finite_data`: hypotheses (E1)–(E6) on `F` and finite inequalities (Q1)–(Q5) imply that `F` has a zero in `closedBall z̄ r_lo` and no other zero in `closedBall z̄ r_hi`. Includes `‖A‖ ≤ max(a, 1)`, the column bound for `I - A·DF(z̄)`, the midpoint–radius bound, and injectivity of `A` (from `‖I - A·DF(z̄)‖ < 1`), so a fixed point of `z ↦ z - A F(z)` is a zero of `F`. |
| `FixedPointPrelude.lean` | Adapted from the author's CAP library and reproduced in full: radii inequality ⇒ unique fixed point, via Mathlib's `ContractingWith`. |
| `A025Backbone.lean` | Quadratic radii-polynomial convexity (`quadRadiiRatio_endpoint_to_interval`) and monotonicity, plus both nominal and 1%-inflated rational interval witnesses (`pointwise_a025_nominal_interval`, `pointwise_a025_inflated_1pct_interval`) for the rebuilt α = 1/4 five-panel certificate (`Y = 647/10¹³`, `Z = 815/1000`, `Z₂ = 496·10⁵`, `[r_lo, r_hi] = [55/10¹¹, 24/10¹⁰]`, ratio `48/11 > 4`). |
| `A025Reduction.lean` | The instance `a025_unique_zero_of_finite_data` for the five-panel certificate: `ι = (Fin 5 × ℕ) ⊕ Fin 2`, finite modes `k ≤ N_m` with `N = (64, 32, 32, 48, 32)` plus `p, λ₀` (`card_finS : |S| = 215`), instantiated at the rebuilt certified constants `Y = 6.47·10⁻¹¹`, `Z = 0.815`, `Z₂ = 4.96·10⁷`, `[r_lo, r_hi] = [5.5·10⁻¹⁰, 2.4·10⁻⁹]` with `(Q5)` discharged in Lean. |
| `ChebTail.lean` | Chebyshev–Parseval tail and Poincaré bounds. Sequence forms: `tail_l1_le_H1` (`∑_{k>N}|a_k| ≤ √(1/N)·√(∑_{k>N}(k a_k)²)`) and `tail_l1_le_H2` (`≤ √(1/(3N³))·√(∑_{k>N}(k² a_k)²)`). Periodic Fourier forms on `[a,b]`: `fourier_tail_le` (`H¹`), `fourier_tail_le_H2` (`H²`), and `fourier_poincare_le` (zero-mean Wirtinger/Poincaré inequality). |

## Hypotheses of `a025_unique_zero_of_finite_data` and how they are verified outside Lean

`a025_unique_zero_of_finite_data` reduces existence and local uniqueness of a zero of the continuum fixed-point residual `F : ℓ¹(Idx) → ℓ¹(Idx)` at `α = 1/4` to hypotheses `(E1)–(E6)` and `(Q1)–(Q4)` (with `(Q5)` proved in Lean):

### 1. Finite inequalities `(Q1)–(Q5)` — exact rational verification from stored certificate artifacts

- **(Q1)–(Q4)** are stated over `ℝ` in Lean (`A025Reduction.lean`). Because Lean's kernel cannot reduce `215³` products of 60-digit dyadic rationals without `native_decide`, the complete `215`-mode witness (`z_bar`, `f_mid`, `f_rad`, `A_S`, `J_mid`, `J_rad`, `Y_tail`, `leak`, `Z1`, `C2`, `a`, `r_max`, and `lean_rationals`) is exported deterministically as lossless `[sign, mantissa, exp2]` dyadic tuples in `certs/a025_part1_finite_data.json.gz` (pinned by SHA-256 inside `certs/a025_multipanel_cap.json`).
- `scripts/check_q1_q4_a025.py` independently verifies `(Q1)–(Q5)` (plus 1%-inflated `(Q5)` and SHA-256 provenance) using **only** Python standard-library exact integer and `fractions.Fraction` arithmetic (zero floating-point operations in any inequality check):
  - `(Q1)`: `Y_lhs ≤ 6.276428·10⁻¹¹ ≤ 647 / 10¹³` (`Y_fin ≤ 4.3382·10⁻¹⁴`, `Y_tail ≤ 6.2721·10⁻¹¹`),
  - `(Q2)`: `Z0_lhs ≤ 0.007377 ≤ 815 / 1000` (`Z0_fin ≤ 6.7191·10⁻⁶`, `leak ≤ 0.007370`),
  - `(Q3)`: `Z1 ≤ 0.762059 ≤ 815 / 1000` (and paper sum `Z0 + Z1 ≤ 0.769436 ≤ 815 / 1000`),
  - `(Q4a)/(Q4)`: `‖A_S‖₁ ≤ 44.233394` (`= a`) and `max(a, 1)·C2 ≤ 4.813648·10⁷ ≤ 496·10⁵`,
  - `(Q5)`: `S(r_lo) ≤ 0.959917 < 1`, `S(r_hi) ≤ 0.960999 < 1` (1%-inflated: `≤ 0.969516 < 1`, `≤ 0.970609 < 1`; also proved directly in Lean by `pointwise_a025_nominal_interval` and `pointwise_a025_inflated_1pct_interval`).

### 2. Continuum operator hypotheses `(E1)–(E6)` — 60-digit outward-rounded interval enclosures

All six soundness gaps identified in the earlier Lobatto-collocation certifier have been eliminated in the rebuilt continuum certifier (`scripts/certify_part1_pointwise_a025.py`, `scripts/rigorous_part1_velocity.py`, `scripts/rigorous_part1_bounds.py`), using 60-digit outward-rounded `mpmath.iv` interval arithmetic with zero heuristic multipliers and zero unproved quadrature cushions:

1. **Reproducibility & provenance (former #1):** `certs/a025_multipanel_cap.json` records exact SHA-256 hashes of `certify_part1_pointwise_a025.py`, `rigorous_part1_velocity.py`, `rigorous_part1_bounds.py`, `check_q1_q4_a025.py`, `step1_multipanel_newton50.json`, and `a025_part1_finite_data.json.gz`, verified by both `check_q1_q4_a025.py` and `skeptic_part1_pointwise_a025.py`.
2. **True continuum coordinates vs. Lobatto collocation (`(E1)` & `(E3)`, former #2):** After 1-step centre refinement to an exact zero-width dyadic vector `z̄` (`dz_inf ≤ 5.271·10⁻¹¹`), `F(z̄)|_S` and `DF(z̄)|_{S×S}` are enclosed directly as continuum Chebyshev–Fourier integrals (via Fubini projection against exact closed-form trigonometric antiderivatives `B_{q,r}^± ± √π ‖E_q‖_{L²}`, complex Bernstein-ellipse Gauss–Legendre remainders, cancellation-free `O(x²)` far-panel difference near `x = 0`, outward-rounded midpoint–radius extraction `_iv_mid_rad`, and `DualIV` automatic differentiation + Cauchy `p`-disk remainders on the `p` and `λ₀` columns), giving `‖f_mid‖₁ ≤ 2.455·10⁻¹⁵`, `‖f_rad‖₁ ≤ 1.703·10⁻¹⁴`, and `max(J_rad) ≤ 2.795·10⁻⁸` (zero collocation aliasing).
3. **Rigorous Chebyshev–Parseval `Y_tail` (`(E2)`, former #3):** Across all 5 panels (including Far Panel 4), `G_q(θ) = Φ_q(cos θ)` is approximated by a concrete zero-width degree-`(N_q + 20)` cosine polynomial `P_q(θ)`, `‖G'_q - P'_q‖_{L²(0,π)}` is enclosed with Bernstein-ellipse GL remainders and FTC endpoint collars, and modes `> N_q + 20` are bounded via `ChebTail.fourier_tail_le`. Direct continuum measurement revealed that on Far Panel 4 (`W_4(y) = u(x(y))/y ~ y^{3/(4β)-1} = y^{2.9717} ~ θ^{5.9434}`), the algebraic Chebyshev tail `~ k^{-6.94}` has true sum `≈ 6.21·10⁻¹¹` above `N_4 = 32` (certified `Y_tail ≤ 6.2721·10⁻¹¹`), whereas the legacy `4·∑(last 4) + 10⁻²⁰` heuristic (`1.15·10⁻¹³`) underestimated the tail due to a sign change near `a_{4,32}`.
4. **All-column continuum `leak` (`(E4)`, former #4):** For all `215` columns `j ∈ S` (explicitly including the `p` and `λ₀` columns: `leak_p ≤ 7.54·10⁻⁴`, `leak_lam0 ≤ 2.11·10⁻⁵`), `G_q(θ) I_{q,j}(θ)` is split as `P_q I_{q,j} + E_q I_{q,j}`, a concrete zero-width degree-`(N_q + 20)` cosine polynomial `Q_{q,j}` is subtracted from `P_q I_{q,j}`, `‖(P_q I_{q,j} - Q_{q,j})'‖_{L²(0,π)}` is enclosed via exact degree-`(n_g - 1)` Gauss–Legendre `L²` interpolation + Bernstein remainders + endpoint collars, and the cosine tail on `[0, π]` is bounded via integration by parts (`sin(0) = sin(rπ) = 0`) + sine-system Bessel inequality + `ChebTail.tail_l1_le_H1`, certifying `leak ≤ 0.007370`.
5. **Cushion-free all-`k` `Z₁` (`(E5)`, former #5):** Every `1e-12` cushion and unproved Gauss sum is replaced by rigorous `DualIV`/`BiDualIV` Mean-Value and order-2 midpoint Taylor Bessel `L²` enclosures, MVT trigonometric bin-hull tables on `[0, π]`, off-panel Fubini 1D Bessel projections, cancellation-free `R_0(φ)` decomposition on Panel 0, and contiguous real-box Darboux upper sums, certifying `Z₁ ≤ 0.762059` across all 5 panels (`[0.762059, 0.689154, 0.369499, 0.097377, 0.361279]`).
6. **Operator-derived `C₂` covering `(a, p, λ₀)` (`(E6)`, former #6):** `compute_rigorous_C2_iv` propagates `BiDualIV` second derivatives directly through every finite-panel and far-panel kernel integral (including fixed-`η` and fixed-`ξ` kernel decompositions near `x = 4`, analytic monotone zero-collars, and the exact 6-block-pair bilinear `ℓ¹` supremum over `(I_a, {p}, {λ₀})²` on `closedBall(z̄, 10⁻⁶)`), certifying `C₂ ≤ 1.088239·10⁶` and `Z₂ = max(a, 1)·C₂ ≤ 4.813648·10⁷` with zero ad-hoc envelope constants.

## What remains outside Lean

1. **Interval-code-to-Lean bridge for `(E1)–(E6)` and kernel check of `(Q1)–(Q4)`:** `(E1)–(E6)` are established by the 60-digit outward-rounded Python/`mpmath.iv` certifier rather than inside Lean, and `(Q1)–(Q4)` are verified in exact `fractions.Fraction` arithmetic by `scripts/check_q1_q4_a025.py` rather than inside Lean's kernel.
2. **PDE / ODE model equivalence and α-box continuation:** That `F(z) = 0` is equivalent to a classical solution of the self-similar HQSW half-plane profile equation (and the physical parameter enclosures deduced from `z ∈ closedBall(z̄, r_lo)`), as well as the α-interval continuation certificate (Theorem 3.3, whose script was outside the scope of this pointwise α = 1/4 rebuild), are proved analytically / computationally outside Lean.
3. **α-box provenance (not a correctness gap).** `certs/a025_box_continuation_cert.json` records the pre-reorganization producer name `step3_certify_box_iv.py` (now `scripts/certify_part1_alpha_box.py`, run with CLI half-width `1 100000000` for $[0.24994999, 0.24995001]$) and the tracked `scripts/box_anchor50.json` seed hash. It was not regenerated in the α = 1/4 pointwise rebuild and still uses the legacy collocation certifier structure.

## How the Lean constants relate to the paper's

- **Z.** The paper uses `Z = Z_0 + Z_1` (`0.007377 + 0.762059 = 0.769436 ≤ 0.815`). Lean asks for less, a column maximum:
  - `(Q2)` for finite columns `j ∈ S`: `Z_0 = Z_{0,fin} + leak ≤ Z`;
  - `(Q3)` for tail columns `j ∉ S`: `Z_1 ≤ Z`.
  Both hold with `Z = 815 / 1000`.
- **Z₂.** Lean derives it as `max(a, 1)·C2` (`≤ 4.813648·10⁷ ≤ 496·10⁵`), where `a` is the `ℓ¹` column-sum bound of `A_S` and `C2` is the Fréchet-derivative Lipschitz constant of `F` on `closedBall(z̄, r_hi) ⊂ closedBall(z̄, 10⁻⁶)`.
