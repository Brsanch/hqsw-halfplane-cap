# The α = 1/4 profile certificate and its Lean reduction

Build with `cd lean && lake build` (Lean 4.29.0, Mathlib v4.29.0). Every theorem named below
depends only on the standard axioms `propext`, `Classical.choice` and `Quot.sound` (`#print axioms`).

## Proved in Lean

| File | Content |
|---|---|
| `NKReduction.lean` | On `ℓ¹(ι)` for any index type: column criterion for the operator norm (`opNorm_le_of_col`), `‖v‖ = ∑_{i∈S}∣vᵢ∣ + tailNorm S v`, the splice operator `A = A_S ⊕ I` (`blockOp`) and its coordinates. |
| `NKReductionMain.lean` | `nk_unique_zero_of_finite_data`: hypotheses (E1)–(E6) on `F` and finite inequalities (Q1)–(Q5) imply that `F` has a zero in `closedBall z̄ r_lo` and no other zero in `closedBall z̄ r_hi`. Includes `‖A‖ ≤ max(a, 1)`, the column bound for `I - A·DF(z̄)`, the midpoint–radius bound, and injectivity of `A` (from `‖I - A·DF(z̄)‖ < 1`), so a fixed point of `z ↦ z - A F(z)` is a zero of `F`. |
| `FixedPointPrelude.lean` | Adapted from the author's CAP library and reproduced in full: radii inequality ⇒ unique fixed point, via Mathlib's `ContractingWith`. |
| `A025Backbone.lean` | Convexity of the radii ratio and the nominal and 1% inflated rational inequalities for the whole test interval. The separate box and downstream witnesses check arithmetic for their own input constants. |
| `A025Reduction.lean` | `a025_unique_zero_of_finite_data` specializes the reduction to the five coefficient sequences and two scalars. The degrees are (64, 32, 32, 48, 48). `card_finS` gives 231 and Lean discharges (Q5). |
| `ChebTail.lean` | Chebyshev–Parseval tail and Poincaré bounds. Sequence forms: `tail_l1_le_H1` (`∑_{k>N}∣a_k∣ ≤ √(1/N)·√(∑_{k>N}(k a_k)²)`) and `tail_l1_le_H2` (`≤ √(1/(3N³))·√(∑_{k>N}(k² a_k)²)`). Periodic Fourier forms on `[a,b]`: `fourier_tail_le` (`H¹`), `fourier_tail_le_H2` (`H²`), and `fourier_poincare_le` (zero-mean Wirtinger/Poincaré inequality). |

## Which center is enclosed?

The active input is `z_bar_exact` in `certs/a025_multipanel_cap.json`. Each triple
`[s,m,e]` denotes (−1)ˢ m 2ᵉ. The last two coordinates are p and λ₀.
The Newton file supplies only the layout and normalization pin. The following history matters
because changing the center or the operator changes the meaning of a radius.

* **Withdrawn enclosure in v1.0.0, v1.0.1, v1.0.2, v2.0.0 and v2.0.1.** The original velocity quadrature lacked a remainder
  bound at the far nodes. The reported radius 1.2 × 10⁻¹² at the published
  center is withdrawn. For a direct comparison, read the decimal entries
  `a_str`, `p_str` and `lam0_str` of
  `7497b75:scripts/step1_multipanel_newton50.json` as rationals. Insert
  16 zero far coefficients before the two scalars. Summing the absolute
  coordinate differences from the current dyadics gives a distance strictly
  between 9.89784 × 10⁻¹⁰ and 9.89785 × 10⁻¹⁰. Thus the old and new existence
  balls are disjoint. Both lie in the current uniqueness ball since even the
  upper distance plus the old radius is below 1.80 × 10⁻⁹.
* **Corrected collocation experiment (7497b75).** The historical
  `certs/a025_multipanel_cap_v3.json` explicitly disclaims a proof. The radii
  test succeeded only with unproved estimates. Its corrected nodal matrix and
  step quadratures address the velocity error, but its output still interpolates
  nodal values. At that corrected center, `certs/a025_true_operator_measured.json`
  compares the interpolated and continuum derivatives. Column 64 gives a
  preconditioned discrepancy of about 0.07232. The resulting estimate
  Z₀ ≈ 0.07850 contradicts the earlier 0.01567 budget, and the estimated
  sum ≈ 0.81734 exceeds 0.754494. These diagnostics have no rigorous
  remainder. Neither that sum nor a smaller column maximum repairs the
  missing continuum enclosures. Both records and the experimental drivers
  remain available at that commit.
* **First continuum rebuild (7818e51).** All twelve changed files, including
  the finite data, were incorporated byte for byte in b0bb881. This run kept
  degree 32 on the far panel, dimension 215, Y ≤ 6.277 × 10⁻¹¹ and
  Z ≤ 0.769436. Its test radii were 5.5 × 10⁻¹⁰ and 2.4 × 10⁻⁹.
  The degree-48 far panel in the current computation replaces those data.

## External analytic inputs (E1)–(E6)

The Lean implication takes these bounds as hypotheses. The pointwise driver
`scripts/certify_part1_pointwise_a025.py` uses `rigorous_part1_velocity.py`
and `rigorous_part1_bounds.py` to enclose the continuum map directly.
The driver reads the 231 exact dyadic coordinates from
`scripts/a025_center_dyadics.json`. Here is how the computation treats
the issues raised by the collocation experiment.

| Input | Construction and scope |
|---|---|
| E1, E3 | Enclose the residual and finite Jacobian by integrating against the cosine basis. The inner partition is fixed on the target cell used for the remainder. Fubini projection, Gauss–Legendre remainders on complex ellipses and endpoint estimates replace interpolation. The derivative includes the p and λ₀ columns. |
| E2 | Subtract explicit cosine polynomials and bound the remaining tail by the derivative error in L² and a Fourier tail inequality, including the far endpoint. No extrapolation from the last four coefficients is used. Y_tail ≤ 4.587 × 10⁻¹⁷. |
| E4 | Bound the projected derivative tails for every finite column, including both scalars, by polynomial subtraction, interval integration and the H¹ tail bound. Leakage ≤ 0.007370. |
| E5 | Bound all omitted input columns using the singular Jacobian, a variation estimate, a joint high-mode and tail bound, Bessel estimates, interval Taylor remainders and real-box upper sums. Z₁ ≤ 0.836831. |
| E6 | Bound the second derivative over the radius-10⁻⁶ ball for coefficient, p and λ₀ directions and their mixed pairs. C₂ ≤ 1.088239 × 10⁶. |

These inputs depend on the analytic estimates, their implementation and the
interval arithmetic. Connecting a zero to the normalized profile ODE and
deducing the physical parameter intervals also take place outside Lean.

## Finite inequalities and replay

Run `python3 scripts/check_q1_q4_a025.py`. It checks provenance and evaluates
the finite inequalities with integers and rational arithmetic on
`certs/a025_part1_finite_data.json.gz`. It does not regenerate the analytic boxes.

| Check | Enclosure from the witness | Rational budget used in Lean |
|---|---|---|
| Q1 | Y_fin ≤ 1.791 × 10⁻¹⁶ and Y ≤ 2.249 × 10⁻¹⁶ | 232 / 10¹⁸ |
| Q2 | Z₀,fin ≤ 6.711 × 10⁻⁶ and Z₀ ≤ 0.007377 | 88 / 100 |
| Q3 | Z₁ ≤ 0.836831 | 88 / 100 |
| Q4a, Q4 | ‖A_S‖₁ ≤ 44.233394 and max(a, 1) C₂ ≤ 4.813648 × 10⁷ | 496 × 10⁵ for Z₂ |

Lean bounds the maximum of the finite and tail column estimates.
The checker also verifies Z₀ + Z₁ ≤ 0.844207 using the unrounded inputs.
At r_lo = 31 / 10¹⁶ and r_hi = 18 / 10¹⁰ the rational budgets give
S(r_lo) ≤ 0.954839 and S(r_hi) ≤ 0.969281. Inflating all three budgets by
1% gives upper bounds 0.964388 and 0.978973. Convexity gives (Q5)
throughout the interval. The zero lies in the smaller closed ball and is
unique in the larger one, conditional on the stated inputs.

## Separate parameter-box experiment

`certs/a025_box_continuation_cert.json` covers [0.24994999, 0.24995001],
which excludes 1/4. The original producer, `step3_certify_box_iv.py`,
is unavailable. The current record was regenerated with
`scripts/certify_part1_alpha_box.py`. Its digest identifies this
implementation of the legacy collocation calculation. The heuristic endpoint and midpoint checks in
`certs/skeptic_part1_box.json` cannot supply uniform continuum enclosures.
A uniform version of E1–E6 and the finite checks would be needed to
claim continuation. No pointwise result here depends on the box.
