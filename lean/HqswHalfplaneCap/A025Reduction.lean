import HqswHalfplaneCap.NKReductionMain

/-!
# The reduction instantiated for the α = 1/4 five-panel certificate

Index set `ι = (Fin 5 × ℕ) ⊕ Fin 2`: the Chebyshev coefficient `a_{m,k}` of panel `m` sits at
`inl (m, k)`; the scalars `p` and `λ₀` sit at `inr 0` and `inr 1`. The space is unweighted
`ℓ¹(ι)`, as in Section 3 of the paper. The finite modes are `k ≤ N_m` with
`N = (64, 32, 32, 48, 48)`, together with both scalars: `|S| = 231`.

`a025_unique_zero_of_finite_data` fixes the certified radii constants of the rebuilt α = 1/4
pointwise CAP as exact rationals (`Y ≤ 2.32·10⁻¹⁶`, `Z ≤ 0.761`, `Z₂ ≤ 4.96·10⁷`,
`r ∈ [3.1·10⁻¹⁵, 1.8·10⁻⁹]`) and discharges the radii inequality in Lean
(`pointwise_a025_nominal_interval`). What remains outside Lean is listed in
`lean/REDUCTION_STATUS.md`: (E1)–(E6) about the continuum operator `F` (verified in 60-digit
outward-rounded interval arithmetic by `scripts/certify_part1_pointwise_a025.py`), and the finite
inequalities (Q1)–(Q4) in the `231 × 231` matrix `A_S` and box data (independently verified in
exact rational arithmetic from `certs/a025_part1_finite_data.json.gz` by
`scripts/check_q1_q4_a025.py`).
-/

namespace HqswHalfplaneCap.A025

open Metric NK

/-- Truncation degrees `N_m` of the five panels. -/
def truncDeg : Fin 5 → ℕ := ![64, 32, 32, 48, 48]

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

theorem card_finS : finS.card = 231 := by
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
`3.1·10⁻¹⁵` of `z̄`, and no other zero within `1.8·10⁻⁹`. -/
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
      Ytail ≤ 232 / 10 ^ 18)
    (hQ2 : ∀ j ∈ finS, ∑ i ∈ finS,
      (|(if i = j then (1 : ℝ) else 0) - ∑ k ∈ finS, AS i k * Jmid k j| +
        ∑ k ∈ finS, |AS i k| * Jrad k j) + leak ≤ 761 / 1000)
    (hQ3 : Z1 ≤ 761 / 1000)
    (hQ4a : ∀ j ∈ finS, ∑ i ∈ finS, |AS i j| ≤ a) (hQ4 : max a 1 * C2 ≤ 496 * 10 ^ 5) :
    ∃ z, F z = 0 ∧ z ∈ closedBall zbar (31 / 10 ^ 16) ∧
      ∀ q ∈ closedBall zbar (18 / 10 ^ 10), F q = 0 → q = z :=
  nk_unique_zero_of_finite_data finS F zbar AS fmid frad Jmid Jrad Ytail leak Z1 C2 a
    (232 / 10 ^ 18) (761 / 1000) (496 * 10 ^ 5) (31 / 10 ^ 16) (18 / 10 ^ 10)
    hE1 hE2 hE3 hE4 hE5 hdiff hE6 hQ1 hQ2 hQ3 hQ4a hQ4
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (pointwise_a025_nominal_interval _ le_rfl (by norm_num))
    (pointwise_a025_nominal_interval _ (by norm_num) le_rfl)

end HqswHalfplaneCap.A025
