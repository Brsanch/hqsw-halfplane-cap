import HqswHalfplaneCap.NKReductionMain

/-!
# The reduction instantiated for the α = 1/4 five-panel certificate

Index set `ι = (Fin 5 × ℕ) ⊕ Fin 2`: the Chebyshev coefficient `a_{m,k}` of panel `m` sits at
`inl (m, k)`; the scalars `p` and `λ₀` sit at `inr 0` and `inr 1`. The space is unweighted
`ℓ¹(ι)`, as in Section 3 of the paper. The finite modes are `k ≤ N_m` with
`N = (64, 32, 32, 48, 32)`, together with both scalars: `|S| = 215`.

`a025_unique_zero_of_finite_data` fixes the radii constants of Theorem 3.2 as rationals
(`Y ≤ 1.15·10⁻¹³`, `Z ≤ 0.755`, `Z₂ ≤ 5.6·10⁷`, `r ∈ [1.2·10⁻¹², 1.8·10⁻⁹]`) and discharges the
radii inequality in Lean (`pointwise_a025_nominal_interval`). What is left as hypotheses is listed
in `lean/REDUCTION_STATUS.md`: (E1)–(E6) about the operator `F`, and the finite inequalities
(Q1)–(Q4) in the `215 × 215` matrix `A_S` and the box data.
-/

namespace HqswHalfplaneCap.A025

open Metric NK

/-- Truncation degrees `N_m` of the five panels. -/
def truncDeg : Fin 5 → ℕ := ![64, 32, 32, 48, 32]

/-- Index set: panel coefficients `(m, k)` and the two scalars `p`, `λ₀`. -/
abbrev Idx := (Fin 5 × ℕ) ⊕ Fin 2

/-- The finite modes: `k ≤ N_m` on every panel, and both scalars. -/
def finS : Finset Idx :=
  ((Finset.univ : Finset (Fin 5)).sigma (fun m => Finset.range (truncDeg m + 1))).map
      ⟨fun x => Sum.inl (x.1, x.2), fun x y h => by
        simp only [Sum.inl.injEq, Prod.mk.injEq] at h
        exact Sigma.ext h.1 (heq_of_eq h.2)⟩ ∪
    (Finset.univ : Finset (Fin 2)).map ⟨Sum.inr, Sum.inr_injective⟩

theorem mem_finS_inl (m : Fin 5) (k : ℕ) : Sum.inl (m, k) ∈ finS ↔ k ≤ truncDeg m := by
  simp [finS]

theorem mem_finS_inr (s : Fin 2) : (Sum.inr s : Idx) ∈ finS := by
  simp [finS]

theorem card_finS : finS.card = 215 := by
  have hdisj : Disjoint
      (((Finset.univ : Finset (Fin 5)).sigma (fun m => Finset.range (truncDeg m + 1))).map
        ⟨fun x => (Sum.inl (x.1, x.2) : Idx), fun x y h => by
          simp only [Sum.inl.injEq, Prod.mk.injEq] at h
          exact Sigma.ext h.1 (heq_of_eq h.2)⟩)
      ((Finset.univ : Finset (Fin 2)).map ⟨Sum.inr, Sum.inr_injective⟩) := by
    rw [Finset.disjoint_left]
    intro x hx hx'
    simp only [Finset.mem_map, Function.Embedding.coeFn_mk] at hx hx'
    obtain ⟨_, _, rfl⟩ := hx
    obtain ⟨_, _, h⟩ := hx'
    exact Sum.inr_ne_inl h
  rw [finS, Finset.card_union_of_disjoint hdisj, Finset.card_map, Finset.card_sigma,
    Finset.card_map]
  simp [truncDeg, Fin.sum_univ_five]

/-- **α = 1/4, pointwise certificate.** If the operator `F` on `ℓ¹(Idx)` and the finite data
satisfy (E1)–(E6) and (Q1)–(Q4) with the stated rational constants, then `F` has a zero within
`1.2·10⁻¹²` of `z̄`, and no other zero within `1.8·10⁻⁹`. -/
theorem a025_unique_zero_of_finite_data
    (F : L1 Idx → L1 Idx) (zbar : L1 Idx) (AS : Idx → Idx → ℝ)
    (fmid frad : Idx → ℝ) (Jmid Jrad : Idx → Idx → ℝ) (Ytail leak Z1 C2 a : ℝ)
    (hE1 : ∀ i ∈ finS, |F zbar i - fmid i| ≤ frad i)
    (hE2 : tailNorm finS (F zbar) ≤ Ytail)
    (hE3 : ∀ i ∈ finS, ∀ j ∈ finS, |fderiv ℝ F zbar (ebasis j) i - Jmid i j| ≤ Jrad i j)
    (hE4 : ∀ j ∈ finS, tailNorm finS (fderiv ℝ F zbar (ebasis j)) ≤ leak)
    (hE5 : ∀ j, j ∉ finS → ∑ i ∈ finS, |∑ k ∈ finS, AS i k * fderiv ℝ F zbar (ebasis j) k| +
      tailNorm finS (ebasis j - fderiv ℝ F zbar (ebasis j)) ≤ Z1)
    (hdiff : ∀ z ∈ closedBall zbar (18 / 10 ^ 10), DifferentiableAt ℝ F z)
    (hE6 : ∀ z ∈ closedBall zbar (18 / 10 ^ 10),
      ‖fderiv ℝ F z - fderiv ℝ F zbar‖ ≤ C2 * ‖z - zbar‖)
    (hQ1 : ∑ i ∈ finS, (|∑ j ∈ finS, AS i j * fmid j| + ∑ j ∈ finS, |AS i j| * frad j) +
      Ytail ≤ 115 / 10 ^ 15)
    (hQ2 : ∀ j ∈ finS, ∑ i ∈ finS,
      (|(if i = j then (1 : ℝ) else 0) - ∑ k ∈ finS, AS i k * Jmid k j| +
        ∑ k ∈ finS, |AS i k| * Jrad k j) + leak ≤ 755 / 1000)
    (hQ3 : Z1 ≤ 755 / 1000)
    (hQ4a : ∀ j ∈ finS, ∑ i ∈ finS, |AS i j| ≤ a) (hQ4 : max a 1 * C2 ≤ 56 * 10 ^ 6) :
    ∃ z, F z = 0 ∧ z ∈ closedBall zbar (12 / 10 ^ 13) ∧
      ∀ q ∈ closedBall zbar (18 / 10 ^ 10), F q = 0 → q = z :=
  nk_unique_zero_of_finite_data finS F zbar AS fmid frad Jmid Jrad Ytail leak Z1 C2 a
    (115 / 10 ^ 15) (755 / 1000) (56 * 10 ^ 6) (12 / 10 ^ 13) (18 / 10 ^ 10)
    hE1 hE2 hE3 hE4 hE5 hdiff hE6 hQ1 hQ2 hQ3 hQ4a hQ4
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (pointwise_a025_nominal_interval _ le_rfl (by norm_num))
    (pointwise_a025_nominal_interval _ (by norm_num) le_rfl)

end HqswHalfplaneCap.A025
