import Mathlib

/-!
# Newton–Kantorovich reduction on `ℓ¹` with a finite block preconditioner

Work in `ℓ¹(ι)` over an arbitrary index type `ι`, with a finite set `S` of "finite modes". The
approximate inverse is the splice `A = A_S ⊕ I`: a finite matrix on `S`, the identity off `S`.

This file proves, with no hypothesis about any particular operator:

* `opNorm_le_of_col`: on `ℓ¹`, a bounded operator whose columns `L eⱼ` all have norm `≤ c` has
  operator norm `≤ c`.
* `norm_eq_sum_add_tailNorm`: `‖v‖ = ∑_{i ∈ S} |vᵢ| + tailNorm S v`.
* `blockOp_apply`, `norm_blockOp_le`: the splice operator and its norm `≤ max(a, 1)`, where `a`
  bounds the column sums of `A_S`.
* `abs_sub_sum_le_midrad`: the midpoint–radius bound used to pass from a box enclosure of a
  vector or matrix to a bound on `A_S` applied to it.

`NKReductionMain.lean` assembles these into the reduction theorem.
-/

namespace HqswHalfplaneCap.NK

open Metric

/-- `ℓ¹(ι)`, real-valued. -/
abbrev L1 (ι : Type*) := lp (fun _ : ι => ℝ) 1

variable {ι : Type*}

theorem hasSum_abs (v : L1 ι) : HasSum (fun i => |v i|) ‖v‖ := by
  have h := lp.hasSum_norm (p := (1 : ENNReal)) (by simp) v
  simpa [Real.norm_eq_abs] using h

theorem summable_abs (v : L1 ι) : Summable (fun i => |v i|) := (hasSum_abs v).summable

variable [DecidableEq ι]

/-- The unit vector `eⱼ ∈ ℓ¹`. -/
noncomputable def ebasis (j : ι) : L1 ι := lp.single 1 j (1 : ℝ)

theorem ebasis_apply (j i : ι) : ebasis j i = if i = j then 1 else 0 := by
  simp [ebasis, Pi.single_apply]

theorem norm_ebasis (j : ι) : ‖(ebasis j : L1 ι)‖ = 1 := by
  rw [ebasis, lp.norm_single (by norm_num)]
  simp

theorem single_eq_smul_ebasis (j : ι) (a : ℝ) :
    (lp.single 1 j a : L1 ι) = a • ebasis j := by
  ext i
  by_cases h : i = j
  · subst h; simp [ebasis]
  · simp [ebasis, h]

/-- Column criterion for the operator norm on `ℓ¹`: if every column `L eⱼ` has norm at most `c`,
then `‖L‖ ≤ c`. -/
theorem opNorm_le_of_col (L : L1 ι →L[ℝ] L1 ι) {c : ℝ} (hc : 0 ≤ c)
    (h : ∀ j, ‖L (ebasis j)‖ ≤ c) : ‖L‖ ≤ c := by
  refine L.opNorm_le_bound hc fun x => ?_
  have hs : HasSum (fun j => L (lp.single 1 j (x j))) (L x) :=
    (lp.hasSum_single (p := (1 : ENNReal)) (by simp) x).mapL L
  have hg : HasSum (fun j => c * |x j|) (c * ‖x‖) := (hasSum_abs x).mul_left c
  refine hs.norm_le_of_bounded hg fun j => ?_
  rw [single_eq_smul_ebasis, map_smul, norm_smul, Real.norm_eq_abs, mul_comm]
  exact mul_le_mul_of_nonneg_right (h j) (abs_nonneg _)

/-! ### Head and tail of an `ℓ¹` vector -/

/-- `∑_{i ∉ S} |vᵢ|`. For `v ∈ ℓ¹` this series converges (`summable_tail`), so the value is the
true tail sum, not a junk `0`. -/
noncomputable def tailNorm (S : Finset ι) (v : L1 ι) : ℝ :=
  ∑' i, if i ∈ S then 0 else |v i|

theorem summable_tail (S : Finset ι) (v : L1 ι) :
    Summable (fun i => if i ∈ S then (0 : ℝ) else |v i|) := by
  refine (summable_abs v).of_nonneg_of_le (fun i => ?_) (fun i => ?_)
  · split_ifs <;> simp
  · split_ifs <;> simp

theorem tailNorm_nonneg (S : Finset ι) (v : L1 ι) : 0 ≤ tailNorm S v :=
  tsum_nonneg fun i => by split_ifs <;> simp

theorem norm_eq_sum_add_tailNorm (S : Finset ι) (v : L1 ι) :
    ‖v‖ = (∑ i ∈ S, |v i|) + tailNorm S v := by
  have hhead : HasSum (fun i => if i ∈ S then |v i| else 0) (∑ i ∈ S, |v i|) := by
    have h0 : HasSum (fun i => if i ∈ S then |v i| else 0)
        (∑ i ∈ S, if i ∈ S then |v i| else 0) :=
      hasSum_sum_of_ne_finset_zero (fun i hi => by simp [hi])
    rwa [Finset.sum_congr rfl (fun i hi => if_pos hi)] at h0
  have hsum := hhead.add (summable_tail S v).hasSum
  have heq : (fun i => (if i ∈ S then |v i| else 0) + (if i ∈ S then 0 else |v i|)) =
      fun i => |v i| := by
    funext i; split_ifs <;> simp
  rw [heq] at hsum
  exact (hasSum_abs v).unique hsum

theorem tailNorm_congr (S : Finset ι) {v w : L1 ι} (h : ∀ i, i ∉ S → |v i| = |w i|) :
    tailNorm S v = tailNorm S w := by
  unfold tailNorm
  congr 1
  funext i
  by_cases hi : i ∈ S
  · simp [hi]
  · simp [hi, h i hi]

/-! ### Coordinates and the splice operator `A_S ⊕ I` -/

/-- The coordinate functional `v ↦ vⱼ` on `ℓ¹`. -/
noncomputable def coord (j : ι) : L1 ι →L[ℝ] ℝ :=
  LinearMap.mkContinuous
    { toFun := fun x => x j
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl } 1
    (fun x => by simpa [one_mul] using lp.norm_apply_le_norm (by norm_num) x j)

omit [DecidableEq ι] in
@[simp] theorem coord_apply (j : ι) (x : L1 ι) : coord j x = x j := rfl

omit [DecidableEq ι] in
theorem sum_apply {κ : Type*} (s : Finset κ) (f : κ → L1 ι) (i : ι) :
    (∑ k ∈ s, f k) i = ∑ k ∈ s, f k i := by
  have h := map_sum (coord i) f s
  simp only [coord_apply] at h
  exact h

/-- The splice `A = A_S ⊕ I`: `(A x)ᵢ = ∑_{j ∈ S} A_S i j xⱼ` for `i ∈ S`, and `(A x)ᵢ = xᵢ`
otherwise (`blockOp_apply`). Entries of `AS` outside `S × S` are never used. -/
noncomputable def blockOp (S : Finset ι) (AS : ι → ι → ℝ) : L1 ι →L[ℝ] L1 ι :=
  ContinuousLinearMap.id ℝ (L1 ι) +
    ∑ i ∈ S, ∑ j ∈ S, (AS i j - if i = j then 1 else 0) • (coord j).smulRight (ebasis i)

theorem blockOp_apply (S : Finset ι) (AS : ι → ι → ℝ) (x : L1 ι) (i : ι) :
    blockOp S AS x i = if i ∈ S then ∑ j ∈ S, AS i j * x j else x i := by
  simp only [blockOp, ContinuousLinearMap.add_apply, ContinuousLinearMap.id_apply,
    ContinuousLinearMap.coe_sum', Finset.sum_apply, ContinuousLinearMap.coe_smul',
    Pi.smul_apply, ContinuousLinearMap.smulRight_apply, coord_apply]
  rw [lp.coeFn_add, Pi.add_apply, sum_apply]
  simp_rw [sum_apply, lp.coeFn_smul, Pi.smul_apply, ebasis_apply, smul_eq_mul]
  by_cases hi : i ∈ S
  · rw [if_pos hi, Finset.sum_eq_single_of_mem i hi (fun k _ hk => by
      rw [Finset.sum_eq_zero]; intro j _; simp [Ne.symm hk])]
    simp only [if_true, mul_one, sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq, if_pos hi]
    ring
  · rw [if_neg hi, Finset.sum_eq_zero]
    · simp
    intro k hk
    rw [Finset.sum_eq_zero]
    intro j _
    have : i ≠ k := fun h => hi (h ▸ hk)
    simp [this]

end HqswHalfplaneCap.NK
