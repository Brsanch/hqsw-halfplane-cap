import HqswHalfplaneCap.NKReduction
import HqswHalfplaneCap.FixedPointPrelude

/-!
# The Newton–Kantorovich reduction from finite data to a unique zero

`nk_unique_zero_of_finite_data` is the single theorem that goes from

* hypotheses (E1)–(E6) about the infinite-dimensional map `F` (box enclosures of the finite part of
  `F z̄` and of the `S × S` block of `DF z̄`, tail sums, the off-`S` column bound `Z1`, a Lipschitz
  bound for `DF`), and
* finite inequalities (Q1)–(Q5) in the matrix `A_S`, the box data and a handful of reals,

to: `F` has a zero in `closedBall z̄ r_lo`, and it is the only zero in `closedBall z̄ r_hi`.

The approximate inverse is the splice `A = A_S ⊕ I` (`blockOp`). The space is unweighted `ℓ¹(ι)`.
-/

namespace HqswHalfplaneCap.NK

open Metric

variable {ι : Type*} [DecidableEq ι]

/-- Midpoint–radius bound: if `|xₖ - mₖ| ≤ rₖ` on `s`, then
`|c - ∑ aₖ xₖ| ≤ |c - ∑ aₖ mₖ| + ∑ |aₖ| rₖ`. -/
theorem abs_sub_sum_le_midrad {κ : Type*} (s : Finset κ) (c : ℝ) (a x m r : κ → ℝ)
    (h : ∀ k ∈ s, |x k - m k| ≤ r k) :
    |c - ∑ k ∈ s, a k * x k| ≤ |c - ∑ k ∈ s, a k * m k| + ∑ k ∈ s, |a k| * r k := by
  have hd : c - ∑ k ∈ s, a k * x k =
      (c - ∑ k ∈ s, a k * m k) + ∑ k ∈ s, a k * (m k - x k) := by
    rw [Finset.sum_congr rfl (fun k _ => mul_sub (a k) (m k) (x k)), Finset.sum_sub_distrib]
    ring
  have hsum : |∑ k ∈ s, a k * (m k - x k)| ≤ ∑ k ∈ s, |a k| * r k := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k hk => ?_)
    rw [abs_mul, abs_sub_comm]
    exact mul_le_mul_of_nonneg_left (h k hk) (abs_nonneg _)
  rw [hd]
  linarith [abs_add_le (c - ∑ k ∈ s, a k * m k) (∑ k ∈ s, a k * (m k - x k))]

theorem blockOp_apply_of_mem (S : Finset ι) (AS : ι → ι → ℝ) (x : L1 ι) {i : ι} (hi : i ∈ S) :
    blockOp S AS x i = ∑ j ∈ S, AS i j * x j := by
  rw [blockOp_apply, if_pos hi]

theorem blockOp_apply_of_not_mem (S : Finset ι) (AS : ι → ι → ℝ) (x : L1 ι) {i : ι}
    (hi : i ∉ S) : blockOp S AS x i = x i := by
  rw [blockOp_apply, if_neg hi]

theorem tailNorm_blockOp (S : Finset ι) (AS : ι → ι → ℝ) (x : L1 ι) :
    tailNorm S (blockOp S AS x) = tailNorm S x :=
  tailNorm_congr S fun i hi => by rw [blockOp_apply_of_not_mem S AS x hi]

/-- `‖A_S ⊕ I‖ ≤ max(a, 1)` when every column sum of `|A_S|` over `S` is at most `a`. -/
theorem norm_blockOp_le (S : Finset ι) (AS : ι → ι → ℝ) {a : ℝ}
    (ha : ∀ j ∈ S, ∑ i ∈ S, |AS i j| ≤ a) : ‖blockOp S AS‖ ≤ max a 1 := by
  refine opNorm_le_of_col _ (le_max_of_le_right zero_le_one) fun j => ?_
  by_cases hj : j ∈ S
  · rw [norm_eq_sum_add_tailNorm S, tailNorm_blockOp]
    have htail : tailNorm S (ebasis j) = 0 := by
      unfold tailNorm
      refine (tsum_congr fun i => ?_).trans tsum_zero
      split_ifs with hi
      · rfl
      · rw [ebasis_apply, if_neg (fun (h : i = j) => hi (h ▸ hj))]; simp
    have hhead : ∀ i ∈ S, blockOp S AS (ebasis j) i = AS i j := by
      intro i hi
      rw [blockOp_apply_of_mem S AS _ hi, Finset.sum_eq_single_of_mem j hj]
      · simp [ebasis_apply]
      · intro k _ hk; simp [ebasis_apply, hk]
    rw [htail, add_zero, Finset.sum_congr rfl (fun i hi => by rw [hhead i hi])]
    exact (ha j hj).trans (le_max_left _ _)
  · have hfix : blockOp S AS (ebasis j) = ebasis j := by
      ext i
      by_cases hi : i ∈ S
      · rw [blockOp_apply_of_mem S AS _ hi, Finset.sum_eq_zero, ebasis_apply,
          if_neg (fun (h : i = j) => hj (h ▸ hi))]
        intro k hk
        rw [ebasis_apply, if_neg (fun (h : k = j) => hj (h ▸ hk)), mul_zero]
      · exact blockOp_apply_of_not_mem S AS _ hi
    rw [hfix, norm_ebasis]
    exact le_max_right _ _

/-- The column bound for `I - A ∘ D` on `ℓ¹`: finite columns from the box of the `S × S` block
plus the tail leak, infinite columns from `Z1`. -/
theorem norm_id_sub_blockOp_comp_le (S : Finset ι) (AS : ι → ι → ℝ) (D : L1 ι →L[ℝ] L1 ι)
    (Jmid Jrad : ι → ι → ℝ) (leak Z1 Z : ℝ)
    (hJ : ∀ i ∈ S, ∀ j ∈ S, |D (ebasis j) i - Jmid i j| ≤ Jrad i j)
    (hleak : ∀ j ∈ S, tailNorm S (D (ebasis j)) ≤ leak)
    (hZ1 : ∀ j, j ∉ S → ∑ i ∈ S, |∑ k ∈ S, AS i k * D (ebasis j) k| +
      tailNorm S (ebasis j - D (ebasis j)) ≤ Z1)
    (hQ2 : ∀ j ∈ S, ∑ i ∈ S, (|(if i = j then (1 : ℝ) else 0) - ∑ k ∈ S, AS i k * Jmid k j| +
      ∑ k ∈ S, |AS i k| * Jrad k j) + leak ≤ Z)
    (hQ3 : Z1 ≤ Z) (hZ : 0 ≤ Z) :
    ‖ContinuousLinearMap.id ℝ (L1 ι) - (blockOp S AS).comp D‖ ≤ Z := by
  refine opNorm_le_of_col _ hZ fun j => ?_
  set c := (ContinuousLinearMap.id ℝ (L1 ι) - (blockOp S AS).comp D) (ebasis j) with hc
  have hcapp : ∀ i, c i = ebasis j i - blockOp S AS (D (ebasis j)) i := fun i => by
    rw [hc]; rfl
  have htail : tailNorm S c = tailNorm S (ebasis j - D (ebasis j)) :=
    tailNorm_congr S fun i hi => by
      rw [hcapp, blockOp_apply_of_not_mem S AS _ hi]; rfl
  rw [norm_eq_sum_add_tailNorm S, htail]
  by_cases hj : j ∈ S
  · have htail' : tailNorm S (ebasis j - D (ebasis j)) = tailNorm S (D (ebasis j)) :=
      tailNorm_congr S fun i hi => by
        have : ebasis j i = 0 := by rw [ebasis_apply, if_neg (fun (h : i = j) => hi (h ▸ hj))]
        rw [lp.coeFn_sub, Pi.sub_apply, this, zero_sub, abs_neg]
    rw [htail']
    have hhead : ∀ i ∈ S, |c i| ≤ |(if i = j then (1 : ℝ) else 0) - ∑ k ∈ S, AS i k * Jmid k j| +
        ∑ k ∈ S, |AS i k| * Jrad k j := by
      intro i hi
      rw [hcapp, blockOp_apply_of_mem S AS _ hi, ebasis_apply]
      exact abs_sub_sum_le_midrad S _ (AS i) (fun k => D (ebasis j) k) (fun k => Jmid k j)
        (fun k => Jrad k j) (fun k hk => hJ k hk j hj)
    have := Finset.sum_le_sum hhead
    linarith [hleak j hj, hQ2 j hj]
  · have hhead : ∀ i ∈ S, |c i| = |∑ k ∈ S, AS i k * D (ebasis j) k| := by
      intro i hi
      rw [hcapp, blockOp_apply_of_mem S AS _ hi, ebasis_apply,
        if_neg (fun (h : i = j) => hj (h ▸ hi)), zero_sub, abs_neg]
    rw [Finset.sum_congr rfl hhead]
    exact (hZ1 j hj).trans hQ3

/-- A surjective splice `A_S ⊕ I` is injective (finite dimension on `S`, identity off `S`). -/
theorem blockOp_injective_of_surjective (S : Finset ι) (AS : ι → ι → ℝ)
    (h : Function.Surjective (blockOp S AS)) : Function.Injective (blockOp S AS) := by
  let M : (S → ℝ) →ₗ[ℝ] (S → ℝ) := Matrix.mulVecLin (fun i j : S => AS i j)
  have hMapp : ∀ (x : L1 ι) (i : S), M (fun j : S => x j) i = blockOp S AS x i := by
    intro x i
    rw [blockOp_apply_of_mem S AS x i.2]
    simp only [M, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct]
    exact Finset.sum_coe_sort S (fun j => AS i j * x j)
  have hMsurj : Function.Surjective M := by
    intro w
    obtain ⟨x, hx⟩ := h (∑ i : S, w i • ebasis (i : ι))
    refine ⟨fun j : S => x j, funext fun i => ?_⟩
    rw [hMapp, hx, sum_apply]
    simp only [lp.coeFn_smul, Pi.smul_apply, ebasis_apply, smul_eq_mul, mul_ite, mul_one,
      mul_zero]
    rw [Finset.sum_eq_single i]
    · simp
    · intro k _ hk; rw [if_neg (fun h => hk (Subtype.ext h).symm)]
    · simp
  have hMinj : Function.Injective M := LinearMap.injective_iff_surjective.mpr hMsurj
  intro x y hxy
  have h0 : blockOp S AS (x - y) = 0 := by rw [map_sub, hxy, sub_self]
  have hcoord : ∀ i, (x - y) i = 0 := by
    intro i
    by_cases hi : i ∈ S
    · have hv : M (fun j : S => (x - y) j) = M 0 := by
        funext k
        rw [hMapp, h0, map_zero]
        rfl
      have := congrFun (hMinj hv) ⟨i, hi⟩
      simpa using this
    · rw [← blockOp_apply_of_not_mem S AS _ hi, h0]; rfl
  have : x - y = 0 := by ext i; exact hcoord i
  exact sub_eq_zero.mp this

/-- **The reduction.** From (E1)–(E6) about `F` and the finite inequalities (Q1)–(Q5): `F` has a
zero in `closedBall z̄ r_lo`, and no other zero in `closedBall z̄ r_hi`.

(E1) `F z̄` restricted to `S` lies in the box `fmid ± frad`. (E2) its tail sum is `≤ Ytail`.
(E3) the `S × S` block of `DF z̄` lies in the box `Jmid ± Jrad`. (E4) the tail sum of every finite
column `DF z̄ eⱼ`, `j ∈ S`, is `≤ leak`. (E5) every infinite column `j ∉ S` of `I - A DF z̄` has
norm `≤ Z1`, written out as `∑_{i∈S} |(A_S (DF z̄ eⱼ)|_S)ᵢ| + tail(eⱼ - DF z̄ eⱼ)`.
(E6) `F` is differentiable on `closedBall z̄ r_hi` and `‖DF z - DF z̄‖ ≤ C2 ‖z - z̄‖` there.
(Q1)–(Q4) are finite sums in `AS` and the box data; (Q5) is the radii inequality at both radii. -/
theorem nk_unique_zero_of_finite_data
    (S : Finset ι) (F : L1 ι → L1 ι) (zbar : L1 ι) (AS : ι → ι → ℝ)
    (fmid frad : ι → ℝ) (Jmid Jrad : ι → ι → ℝ)
    (Ytail leak Z1 C2 a Y Z Z2 r_lo r_hi : ℝ)
    (hE1 : ∀ i ∈ S, |F zbar i - fmid i| ≤ frad i)
    (hE2 : tailNorm S (F zbar) ≤ Ytail)
    (hE3 : ∀ i ∈ S, ∀ j ∈ S, |fderiv ℝ F zbar (ebasis j) i - Jmid i j| ≤ Jrad i j)
    (hE4 : ∀ j ∈ S, tailNorm S (fderiv ℝ F zbar (ebasis j)) ≤ leak)
    (hE5 : ∀ j, j ∉ S → ∑ i ∈ S, |∑ k ∈ S, AS i k * fderiv ℝ F zbar (ebasis j) k| +
      tailNorm S (ebasis j - fderiv ℝ F zbar (ebasis j)) ≤ Z1)
    (hdiff : ∀ z ∈ closedBall zbar r_hi, DifferentiableAt ℝ F z)
    (hE6 : ∀ z ∈ closedBall zbar r_hi,
      ‖fderiv ℝ F z - fderiv ℝ F zbar‖ ≤ C2 * ‖z - zbar‖)
    (hQ1 : ∑ i ∈ S, (|∑ j ∈ S, AS i j * fmid j| + ∑ j ∈ S, |AS i j| * frad j) + Ytail ≤ Y)
    (hQ2 : ∀ j ∈ S, ∑ i ∈ S, (|(if i = j then (1 : ℝ) else 0) - ∑ k ∈ S, AS i k * Jmid k j| +
      ∑ k ∈ S, |AS i k| * Jrad k j) + leak ≤ Z)
    (hQ3 : Z1 ≤ Z)
    (hQ4a : ∀ j ∈ S, ∑ i ∈ S, |AS i j| ≤ a) (hQ4 : max a 1 * C2 ≤ Z2)
    (hr_lo : 0 < r_lo) (h_le : r_lo ≤ r_hi) (hZ : 0 ≤ Z) (hZ2 : 0 ≤ Z2)
    (hS_lo : quadRadiiRatio Y Z Z2 r_lo < 1) (hS_hi : quadRadiiRatio Y Z Z2 r_hi < 1) :
    ∃ z, F z = 0 ∧ z ∈ closedBall zbar r_lo ∧
      ∀ q ∈ closedBall zbar r_hi, F q = 0 → q = z := by
  set A := blockOp S AS with hA
  set T : L1 ι → L1 ι := fun z => z - A (F z) with hT
  -- Y bound
  have hYA : ‖A (F zbar)‖ ≤ Y := by
    rw [norm_eq_sum_add_tailNorm S, hA, tailNorm_blockOp]
    have hhead : ∀ i ∈ S, |blockOp S AS (F zbar) i| ≤
        |∑ j ∈ S, AS i j * fmid j| + ∑ j ∈ S, |AS i j| * frad j := by
      intro i hi
      rw [blockOp_apply_of_mem S AS _ hi]
      have := abs_sub_sum_le_midrad S 0 (AS i) (fun j => F zbar j) fmid frad hE1
      simpa [zero_sub, abs_neg] using this
    have := Finset.sum_le_sum hhead
    linarith
  have hY0 : 0 ≤ Y := (norm_nonneg _).trans hYA
  have hTY : ‖T zbar - zbar‖ ≤ Y := by
    simp only [hT, sub_sub_cancel_left, norm_neg]; exact hYA
  -- derivative of T
  have hTderiv : ∀ z ∈ closedBall zbar r_hi,
      HasFDerivAt T (ContinuousLinearMap.id ℝ (L1 ι) - A.comp (fderiv ℝ F z)) z := fun z hz =>
    (hasFDerivAt_id z).sub (A.hasFDerivAt.comp z (hdiff z hz).hasFDerivAt)
  have hAnorm : ‖A‖ ≤ max a 1 := norm_blockOp_le S AS hQ4a
  have hD0 : ‖ContinuousLinearMap.id ℝ (L1 ι) - A.comp (fderiv ℝ F zbar)‖ ≤ Z :=
    norm_id_sub_blockOp_comp_le S AS _ Jmid Jrad leak Z1 Z hE3 hE4 hE5 hQ2 hQ3 hZ
  have hD : ∀ z ∈ closedBall zbar r_hi, ‖fderiv ℝ T z‖ ≤ Z + Z2 * ‖z - zbar‖ := by
    intro z hz
    rw [(hTderiv z hz).fderiv]
    have hsplit : ContinuousLinearMap.id ℝ (L1 ι) - A.comp (fderiv ℝ F z) =
        (ContinuousLinearMap.id ℝ (L1 ι) - A.comp (fderiv ℝ F zbar)) -
          A.comp (fderiv ℝ F z - fderiv ℝ F zbar) := by
      rw [ContinuousLinearMap.comp_sub]; abel
    rw [hsplit]
    have h1 := norm_sub_le (ContinuousLinearMap.id ℝ (L1 ι) - A.comp (fderiv ℝ F zbar))
      (A.comp (fderiv ℝ F z - fderiv ℝ F zbar))
    have h2 := A.opNorm_comp_le (fderiv ℝ F z - fderiv ℝ F zbar)
    have h3 := hE6 z hz
    have hn : 0 ≤ ‖z - zbar‖ := norm_nonneg _
    have h4 : ‖A‖ * ‖fderiv ℝ F z - fderiv ℝ F zbar‖ ≤ max a 1 * (C2 * ‖z - zbar‖) :=
      mul_le_mul hAnorm h3 (norm_nonneg _) (le_max_of_le_right zero_le_one)
    have h5 : max a 1 * (C2 * ‖z - zbar‖) ≤ Z2 * ‖z - zbar‖ := by
      rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hQ4 hn
    linarith
  obtain ⟨p, hpfix, hp, huniq⟩ :=
    radii_fixedPoint_interval_of_fderiv T zbar Y Z Z2 r_lo r_hi hr_lo h_le hZ hZ2 hTY
      (fun z hz => (hTderiv z hz).differentiableAt) hD hS_lo hS_hi
  -- `Z < 1`, hence `A ∘ DF z̄` is invertible, hence `A` is surjective, hence injective.
  have hZ1lt : Z < 1 := by
    have : 0 ≤ Y / r_lo := div_nonneg hY0 hr_lo.le
    have : 0 ≤ Z2 * r_lo := mul_nonneg hZ2 hr_lo.le
    unfold quadRadiiRatio at hS_lo
    linarith
  have hAsurj : Function.Surjective A := by
    set B := A.comp (fderiv ℝ F zbar) with hB
    have hnorm : ‖(1 : L1 ι →L[ℝ] L1 ι) - B‖ < 1 := lt_of_le_of_lt hD0 hZ1lt
    let u := Units.oneSub ((1 : L1 ι →L[ℝ] L1 ι) - B) hnorm
    have hu : (u : L1 ι →L[ℝ] L1 ι) = B := by
      change 1 - (1 - B) = B
      abel
    intro y
    refine ⟨fderiv ℝ F zbar ((↑u⁻¹ : L1 ι →L[ℝ] L1 ι) y), ?_⟩
    have : (u : L1 ι →L[ℝ] L1 ι) ((↑u⁻¹ : L1 ι →L[ℝ] L1 ι) y) = y := by
      rw [← ContinuousLinearMap.mul_apply, Units.mul_inv]; rfl
    rw [hu] at this
    exact this
  have hAinj : Function.Injective A := blockOp_injective_of_surjective S AS hAsurj
  have hzero : ∀ q, T q = q ↔ F q = 0 := by
    intro q
    constructor
    · intro hq
      have h1 : A (F q) = A 0 := by
        rw [map_zero]
        have : q - A (F q) = q := hq
        simpa using this
      exact hAinj h1
    · intro hq
      change q - A (F q) = q
      rw [hq, map_zero, sub_zero]
  refine ⟨p, (hzero p).mp hpfix, hp, fun q hq hFq => huniq q hq ((hzero q).mpr hFq)⟩

end HqswHalfplaneCap.NK
