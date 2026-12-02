# What the Lean files prove about the α = 1/4 profile certificate, and what they do not

Build: `cd lean && lakelock lake build` (Lean 4.29.0, Mathlib v4.29.0). Every theorem named below
depends only on the axioms `propext`, `Classical.choice` and `Quot.sound` (`#print axioms`).

## Proved in Lean

| File | Content |
|---|---|
| `NKReduction.lean` | On `ℓ¹(ι)` for any index type: column criterion for the operator norm (`opNorm_le_of_col`), `‖v‖ = ∑_{i∈S}|vᵢ| + tailNorm S v`, the splice operator `A = A_S ⊕ I` (`blockOp`) and its coordinates. |
| `NKReductionMain.lean` | `nk_unique_zero_of_finite_data`: hypotheses (E1)–(E6) on `F` and finite inequalities (Q1)–(Q5) imply that `F` has a zero in `closedBall z̄ r_lo` and no other zero in `closedBall z̄ r_hi`. Includes `‖A‖ ≤ max(a, 1)`, the column bound for `I - A·DF(z̄)`, the midpoint–radius bound, and injectivity of `A` (from `‖I - A·DF(z̄)‖ < 1`), so a fixed point of `z ↦ z - A F(z)` is a zero of `F`. |
| `FixedPointPrelude.lean` | Adapted from the author's unpublished CAP library and reproduced in full: radii inequality ⇒ unique fixed point, via Mathlib's `ContractingWith`. |
| `A025Reduction.lean` | The instance for the five-panel certificate: `ι = (Fin 5 × ℕ) ⊕ Fin 2`, finite modes `k ≤ N_m` with `N = (64, 32, 32, 48, 32)` plus `p, λ₀` (`card_finS : |S| = 215`), and the radii constants `Y = 1.15·10⁻¹³`, `Z = 0.755`, `Z₂ = 5.6·10⁷`, `[r_lo, r_hi] = [1.2·10⁻¹², 1.8·10⁻⁹]` with the radii inequality checked in Lean. |
| `ChebTail.lean` | Chebyshev–Parseval tail bound. Sequence form: `∑_{k>N}|a_k| ≤ √(1/N)·√(∑_{k>N}(k a_k)²)` and `≤ √(1/(3N³))·√(∑_{k>N}(k² a_k)²)`. Fourier form: for `f` with a two-sided derivative `f'` at every point of `[a,b]`, `f a = f b`, `f' ∈ L²`: `∑_{|n|>N}|f̂(n)| ≤ (L/2π)·√(2/N)·√(L⁻¹∫|f'|²)`, `L = b - a` (Mathlib's Parseval identity). |

## Hypotheses still outside Lean

`a025_unique_zero_of_finite_data` turns the existence claim of Theorem 3.2 into the following hypotheses. The Lean theorem says nothing about whether they hold.

About the operator `F` (an interval or analytic computation in `scripts/certify_part1_pointwise_a025.py`):

- **(E1)** For `i ∈ S`, `|F(z̄)ᵢ − f_mid,i| ≤ f_rad,i`.
- **(E2)** `∑_{i∉S} |F(z̄)ᵢ| ≤ Y_tail`.
- **(E3)** For `i, j ∈ S`, `|(DF(z̄) eⱼ)ᵢ − J_mid,ij| ≤ J_rad,ij`.
- **(E4)** For `j ∈ S`, `∑_{i∉S} |(DF(z̄) eⱼ)ᵢ| ≤ leak`.
- **(E5)** For `j ∉ S`, `∑_{i∈S} |∑_{k∈S} A_S,ik (DF(z̄) eⱼ)_k| + ∑_{i∉S} |(eⱼ − DF(z̄) eⱼ)ᵢ| ≤ Z1`.
- **(E6)** `F` is differentiable on `closedBall z̄ r_hi`, and `‖DF(z) − DF(z̄)‖ ≤ C2 ‖z − z̄‖` there.

Finite inequalities in the `215 × 215` matrix `A_S`, the boxes and the reals above:

- **(Q1)–(Q4)** These are stated exactly in Lean. They are not checked in Lean: the kernel cannot evaluate 215³ products of 60-digit rationals without `native_decide`, which would add an axiom.
- They are evaluated in interval arithmetic inside the certifier run.
- `A_S`, `J_mid/J_rad` and `f_mid/f_rad` are **not stored** in `certs/`, so Q1–Q4 cannot be re-checked from certificate data alone.
- **(Q5)** The radii inequality. It is checked in Lean.

## Known gaps in discharging E1–E6 with the current certifier

These were found while writing the reduction and confirmed by an independent read of the code. Line numbers refer to `scripts/certify_part1_pointwise_a025.py`. None of them is a defect in the Lean files; each is a reason the hypotheses above are not yet established.

1. **Reproducibility (not a correctness gap).** `certs/a025_multipanel_cap.json` records the SHA-256 of the original producer script (`step2_certify_a025_iv.py`). `scripts/certify_part1_pointwise_a025.py` is that script with three path lines changed for this repository, which is why its hash differs. The recorded seed hash matches the tracked `scripts/step1_multipanel_newton50.json`. Similarly, `certs/a025_box_continuation_cert.json` records the pre-reorganization producer name `step3_certify_box_iv.py` (now `scripts/certify_part1_alpha_box.py`, run with CLI half-width `1 100000000` for $[0.24994999, 0.24995001]$) and the tracked `scripts/box_anchor50.json` seed hash. Both scripts and their `skeptic_part1_*` companions read seeds from `scripts/`, where they are tracked.
2. **E1/E3, collocation versus coefficients.** `F_S` and `J_SS` are computed from Lobatto-node values by a discrete cosine transform. That gives interpolation coefficients, not the `S`-coordinates of `F(z̄)` and `DF(z̄)` in `ℓ¹`. The aliasing of tail modes into `k ≤ N` is not bounded, and the boxes carry only rounding-level radii (`eps_q = 1e-45`, line 191; finite-difference error `1e-30`, lines 678–683).
   - The independent read estimates that widening `J_rad` to cover aliasing could cost on the order of `‖A_S‖·leak ≈ 0.7`, against a margin `1 − Z ≈ 0.245`. This is an estimate, not a measurement.
3. **E2.** `Y` is essentially `Y_tail` (`Y_fin ≈ 3.4·10⁻³⁶`). `Y_tail` uses coefficients oversampled to `N + 16` plus the remainder `4·∑(last four) + 1e-20` (lines 1607, 1637). That remainder is an estimate, not a bound on the modes above `N + 16`.
4. **E4.**
   - The `H¹/H²` norms are Riemann and finite-difference sums multiplied by `1.1` and `1.15` (lines 1664–1665, 1686–1687), not enclosures of the integrals the tail bounds need. (`fourier_tail_le` covers the `H¹` branch; the `H²` branch, `√(2/(3πN³))`, has only the sequence form `tail_l1_le_H2` in Lean, and the product factors `‖f‖₁ + 2∑k|f_k|` that multiply both branches are not covered by any lemma.)
   - The leak loop covers the coefficient columns only (line 1648), not the `p` and `λ₀` columns.
5. **E5.** The Bessel `L²` tails use Gauss quadrature without a remainder term, plus a `1e-12` cushion (lines 934–947).
6. **E6.** `Z2` uses envelope constants (`20`, `60`, `M_inf·1.1`, lines 1705–1715) whose derivation is not in the repository. Whether `C2` covers the second derivatives in the `p` and `λ₀` directions is not established.

So the chain "(E1)–(E6) and finite data ⇒ unique zero of `F` in the ball" is a theorem. Not formalised: that `F` encodes the profile ODE (so that a zero of `F` is a self-similar profile), the parameter enclosures of Theorem 3.2, and the α-box Theorem 3.3, whose certifier shares the structure above. The step "the certifier establishes (E1)–(E6)" is the open part.

## How the Lean constants relate to the paper's

- **Z.** The paper uses `Z = Z_0 + Z_1`. Lean asks for less, a column maximum:
  - (Q2) for the finite columns: the `S×S` block bound plus `leak` (the paper's `Z_0 = Z_{0,fin} + Z_{0,leak}`) is at most `Z`;
  - (Q3) for the tail columns: `Z1` is at most `Z`.

  Any `Z ≥ Z_0 + Z_1` therefore satisfies both.
- **Z₂.** Lean derives it as `max(a, 1)·C2`, where `a` is the column-sum bound of `A_S` and `C2` the Lipschitz constant of `DF`. The certifier's `(‖A_S‖₁ + 1)·(C2_a + C2_p)` is at least that.
