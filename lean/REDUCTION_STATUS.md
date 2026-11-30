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
- Since the v3 rebuild (below), `A_S`, the `J` boxes, the `F` boxes and the scalars `Y_tail`, `leak`, `Z1`, `C2` are stored in `certs/a025_part1_finite_data.json.gz` as integers at fixed decimal scales. `scripts/check_q1_q4_a025.py` checks (Q1)–(Q5) against the constants of `A025Reduction.lean` in exact integer and rational arithmetic (about 2 s). All five hold.
- That check covers the finite algebra only. Whether the stored boxes and scalars satisfy (E1)–(E6) for the paper's operator is the open part (next sections).
- **(Q5)** The radii inequality. It is checked in Lean.

## The v3 rebuild of the certifier (2026-11-30, branch `claude/a025-rigorous-certifier`)

An independent recheck found that the 2.0.x certifier's nodal matrix `M` (u at the collocation nodes) is not an enclosure: its quadratures had no remainder, only an `eps_q = 1e-45` pad. At far node 1 the far-panel self-integral was off by 1.1·10⁻⁶ relative, outside the stored interval. The true residual at the published `z̄` is about 9.9·10⁻¹⁰, not 10⁻¹³, and no radii window exists there.

What v3 changes:
- **`M` is enclosed** (`scripts/rigorous_kernels_a025.py`, python-flint/Arb). On the finite panels the integrals are exact: after `ξ = x ∓ s²` the integrand is a polynomial and a 68-point Gauss–Legendre rule integrates it exactly. On the far panel they use `acb.integral` with an explicit bound for the non-analytic end piece. The relative width is ≤ 8·10⁻³⁰. Against the 2.0.x `M` the difference is ≤ 6·10⁻²⁴, except far node 2 (3.4·10⁻¹⁴) and far node 1 (5.0·10⁻⁹).
- **Step integrals.** The collocation map is defined with exact step integrals of the interpolated integrand. They are evaluated by composite Gauss–Legendre plus a remainder bound (`scripts/rigorous_steps_a025.py`: ATAP Thm 19.3, with sup bounds from Arb box evaluation). The far `p̂` term is integrated in closed form. The far step 0 is graded toward `y = 0`.
- **New centre.** Newton on the corrected map gives the centre `z̄'` (`scripts/a025_centre_corrected.json`). It lies 9.90·10⁻¹⁰ from `z̄` in ℓ¹, all of it on the far panel, with `p̄' − p̄ = 9.54·10⁻¹⁴`.
- **p column.** It is a rigorous difference quotient from separate enclosures of `M` at `p ± 10⁻¹⁸`, widened by `C2·h/2`. That widening is valid only if (E6) holds.
- **Leak.** The leak loop now covers the `p` and `λ₀` columns.
- **Output.** The certificate is `certs/a025_multipanel_cap_v3.json`. The 2.0.x `certs/a025_multipanel_cap.json` is unchanged, because every Part-II certificate pins its SHA-256.

Numbers at `z̄'`:

| quantity | value | status |
|---|---|---|
| `Y_fin` | ≤ 6.7·10⁻²⁶ | rigorous for the collocation map |
| `Y_tail` | ≈ 1.12·10⁻¹⁵ | estimate |
| `Z0_fin` | ≤ 3.4·10⁻¹⁰ | rigorous for the collocation `J` (p column conditional on E6) |
| `leak` | ≈ 0.01566 | estimate (p column 2.2·10⁻³, λ₀ column 7.3·10⁻⁴) |
| `Z1` | ≈ 0.73884 | estimate (2.0.x continuum analysis) |
| `a` (`A_S` column sum) | ≤ 44.2343 | rigorous |
| `C2` | ≈ 1.2375·10⁶ | estimate (2.0.x envelope constants) |
| Lean `Z = max(Z0, Z1)` | ≈ 0.7388 | |
| `max(a,1)·C2` | ≈ 5.474·10⁷ | |

Measured at `z̄'` for the paper's operator (`certs/a025_true_operator_measured.json`). These are converged high-precision evaluations, not bounds:
- `‖F − F_coll‖₁ ≈ 1.0·10⁻¹⁵`, true tail ≈ 1.0·10⁻¹⁵, `Y ≈ 2.0·10⁻¹⁵`.
- Over all 215 columns, `max_j ‖A_S (J_coll − J_true) e_j‖₁ = 0.072` (panel 0, `k = 64`), so the measured `Z0 ≈ 0.078`.
- The Lean form `max(Z0, Z1) ≈ 0.739` still holds. **The paper's sum form `Z0 + Z1 ≈ 0.817` exceeds its stated `Z ≤ 0.754494`, and its stated `Z0 ≤ 0.01567` fails, by measurement.**

Review form: one independent Claude agent (`memnet: off`, not the implementer) reviewed the v3 code. It found no S1 defect. It found four S3 issues: non-outward Arb→mpmath conversions at the 10⁻⁷¹ level, no guard for an infinite endpoint, a sign error in the `Y_tail` estimate, and a sign error in the far leak estimate. It also found documentation gaps. All of these were fixed before this version. No second review ran after the fixes.

With these numbers, (Q1)–(Q5) hold at the unchanged constants of `A025Reduction.lean`, with `S(r_lo) = 0.8509` and `S(r_hi) = 0.8559`, so the Lean file needs no change. **This is not a proof of the theorem.** The estimates in the table, and the operator gap below, are not bounds.

## Known gaps in discharging E1–E6 (2.0.x numbering; status after v3 in brackets)

These were found while writing the reduction and confirmed by an independent read of the code. Line numbers refer to `scripts/certify_part1_pointwise_a025.py`. None of them is a defect in the Lean files; each is a reason the hypotheses above are not yet established.

1. **Reproducibility (not a correctness gap).** `certs/a025_multipanel_cap.json` records the SHA-256 of the original producer script (`step2_certify_a025_iv.py`). `scripts/certify_part1_pointwise_a025.py` is that script with three path lines changed for this repository, which is why its hash differs. The recorded seed hash matches the tracked `scripts/step1_multipanel_newton50.json`. The script now reads the seed from `scripts/`, where it is tracked (earlier commits read it from `certs/`, where it is not).
0. **[Open, the largest gap] The operator.** v3 encloses the *collocation map*, in which u is interpolated between nodes inside the ODE and the output is the Lobatto interpolant. The paper's `F` is the Chebyshev projection of the exact ODE solution with exact u. No bound on `F − F_coll` or `DF − J_coll` is proved. The converged measurements at `z̄'` (independent evaluator, not rigorous) are in `certs/a025_true_operator_measured.json`.
2. **[Open; quadrature part fixed] E1/E3, collocation versus coefficients.** `F_S` and `J_SS` are computed from Lobatto-node values by a discrete cosine transform. That gives interpolation coefficients, not the `S`-coordinates of `F(z̄)` and `DF(z̄)` in `ℓ¹`. The aliasing of tail modes into `k ≤ N` is not bounded, and the boxes carry only rounding-level radii (`eps_q = 1e-45`, line 191; finite-difference error `1e-30`, lines 678–683).
   - The independent read estimates that widening `J_rad` to cover aliasing could cost on the order of `‖A_S‖·leak ≈ 0.7`, against a margin `1 − Z ≈ 0.245`. This is an estimate, not a measurement.
3. **[Open] E2.** `Y` is essentially `Y_tail` (`Y_fin ≈ 3.4·10⁻³⁶`). `Y_tail` uses coefficients oversampled to `N + 16` plus the remainder `4·∑(last four) + 1e-20` (lines 1607, 1637). That remainder is an estimate, not a bound on the modes above `N + 16`.
4. **[Open; p and λ₀ columns now included, same estimate] E4.**
   - The `H¹/H²` norms are Riemann and finite-difference sums multiplied by `1.1` and `1.15` (lines 1664–1665, 1686–1687), not enclosures of the integrals the tail bounds need. (`fourier_tail_le` covers the `H¹` branch; the `H²` branch, `√(2/(3πN³))`, has only the sequence form `tail_l1_le_H2` in Lean, and the product factors `‖f‖₁ + 2∑k|f_k|` that multiply both branches are not covered by any lemma.)
   - The leak loop covers the coefficient columns only (line 1648), not the `p` and `λ₀` columns.
5. **[Open] E5.** The Bessel `L²` tails use Gauss quadrature without a remainder term, plus a `1e-12` cushion (lines 934–947).
6. **[Open] E6.** `Z2` uses envelope constants (`20`, `60`, `M_inf·1.1`, lines 1705–1715) whose derivation is not in the repository. Whether `C2` covers the second derivatives in the `p` and `λ₀` directions is not established.

So the chain "(E1)–(E6) and finite data ⇒ unique zero of `F` in the ball" is a theorem. Not formalised: that `F` encodes the profile ODE (so that a zero of `F` is a self-similar profile), the parameter enclosures of Theorem 3.2, and the α-box Theorem 3.3, whose certifier shares the structure above. The step "the certifier establishes (E1)–(E6)" is the open part.

## How the Lean constants relate to the paper's

- **Z.** The paper uses `Z = Z_0 + Z_1`. Lean asks for less, a column maximum:
  - (Q2) for the finite columns: the `S×S` block bound plus `leak` (the paper's `Z_0 = Z_{0,fin} + Z_{0,leak}`) is at most `Z`;
  - (Q3) for the tail columns: `Z1` is at most `Z`.

  Any `Z ≥ Z_0 + Z_1` therefore satisfies both.
- **Z₂.** Lean derives it as `max(a, 1)·C2`, where `a` is the column-sum bound of `A_S` and `C2` the Lipschitz constant of `DF`. The certifier's `(‖A_S‖₁ + 1)·(C2_a + C2_p)` is at least that.
