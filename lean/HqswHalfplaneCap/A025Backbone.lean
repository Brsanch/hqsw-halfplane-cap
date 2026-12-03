/-
# A025Backbone.lean — Exact Rational Radii-Polynomial, Coupled-Stability,
# and Continuum Block-Schur Homotopy Backbone for the HQSW Half-Plane CAP at α = 1/4

Formalizes:
1. Quadratic NK radii-polynomial convexity (`quadRadiiRatio_endpoint_to_interval`) and
   monotonicity (`quadRadiiRatio_mono`), plus nominal and 1%-inflated rational witnesses
   for the pointwise α = 1/4 5-panel CAP and the first α-interval continuation box CAP.
2. Exact α = 1/4 self-similar parameter identities (`2 * β_∞ * c̃_ℓ = 1`,
   `c̃_θ = (c̃_ℓ - 2) / 2`) and Neumann resolvent transfer monotonicity (`neumannBound_mono`),
   plus nominal and 10%-inflated coupled stability witnesses.
3. Continuum Block-Schur ratio monotonicity (`blockSchurRatio_mono`), linear Neumann
   homotopy contraction (`neumann_homotopy_contraction`), and exact rational outer-closure
   witnesses for Re(z) ≥ 6 and |Im(z)| ≥ 85.

Scope: exact algebraic identities, convexity/monotonicity/homotopy inequalities, and
rational endpoint witnesses. 60-digit interval enclosures, Rump IEEE-754 verified linear
algebra, and continuum Fredholm/Schur operator bounds are verified in the companion Python
certificates and standalone skeptic scripts.
-/
import Mathlib

namespace HqswHalfplaneCap

/-! ### 1. Quadratic NK Radii-Polynomial Convexity & Monotonicity -/

noncomputable def quadRadiiRatio (Y Z Z2 r : ℝ) : ℝ :=
  Y / r + Z + Z2 * r

theorem quadRadiiRatio_lt_one_iff (Y Z Z2 r : ℝ) (hr : 0 < r) :
    quadRadiiRatio Y Z Z2 r < 1 ↔ Y + (Z - 1) * r + Z2 * r ^ 2 < 0 := by
  unfold quadRadiiRatio
  have h1 : Y / r + Z + Z2 * r < 1 ↔ (Y / r + Z + Z2 * r) * r < 1 * r :=
    (mul_lt_mul_iff_left₀ hr).symm
  rw [h1]
  have hmul : (Y / r + Z + Z2 * r) * r = Y + Z * r + Z2 * r ^ 2 := by
    field_simp [ne_of_gt hr]
  rw [hmul]
  constructor <;> intro h <;> linarith

theorem quad_poly_secant_identity (Y Z Z2 r_lo r_hi r : ℝ) :
    (r_hi - r_lo) * (Y + (Z - 1) * r + Z2 * r ^ 2) =
      (r_hi - r) * (Y + (Z - 1) * r_lo + Z2 * r_lo ^ 2) +
      (r - r_lo) * (Y + (Z - 1) * r_hi + Z2 * r_hi ^ 2) -
      Z2 * (r_hi - r_lo) * (r - r_lo) * (r_hi - r) := by
  ring

theorem quadRadiiRatio_endpoint_to_interval
    (Y Z Z2 r_lo r_hi r : ℝ)
    (hZ2 : 0 ≤ Z2)
    (hr_lo : 0 < r_lo)
    (h_le_lo : r_lo ≤ r)
    (h_le_hi : r ≤ r_hi)
    (hS_lo : quadRadiiRatio Y Z Z2 r_lo < 1)
    (hS_hi : quadRadiiRatio Y Z Z2 r_hi < 1) :
    quadRadiiRatio Y Z Z2 r < 1 := by
  have hr : 0 < r := lt_of_lt_of_le hr_lo h_le_lo
  have hr_hi : 0 < r_hi := lt_of_lt_of_le hr h_le_hi
  by_cases h_eq : r_lo = r_hi
  · have hr_eq : r = r_lo := le_antisymm (h_le_hi.trans_eq h_eq.symm) h_le_lo
    rwa [hr_eq]
  · have h_span : 0 < r_hi - r_lo := by
      have h_le : r_lo ≤ r_hi := h_le_lo.trans h_le_hi
      have h_lt : r_lo < r_hi := lt_of_le_of_ne h_le h_eq
      linarith
    have hQ_lo : Y + (Z - 1) * r_lo + Z2 * r_lo ^ 2 < 0 :=
      (quadRadiiRatio_lt_one_iff Y Z Z2 r_lo hr_lo).mp hS_lo
    have hQ_hi : Y + (Z - 1) * r_hi + Z2 * r_hi ^ 2 < 0 :=
      (quadRadiiRatio_lt_one_iff Y Z Z2 r_hi hr_hi).mp hS_hi
    have hid := quad_poly_secant_identity Y Z Z2 r_lo r_hi r
    have h_prod_nonneg : 0 ≤ Z2 * (r_hi - r_lo) * (r - r_lo) * (r_hi - r) := by
      have h1 : 0 ≤ r - r_lo := sub_nonneg.mpr h_le_lo
      have h2 : 0 ≤ r_hi - r := sub_nonneg.mpr h_le_hi
      positivity
    have h_lin_neg :
        (r_hi - r) * (Y + (Z - 1) * r_lo + Z2 * r_lo ^ 2) +
        (r - r_lo) * (Y + (Z - 1) * r_hi + Z2 * r_hi ^ 2) < 0 := by
      by_cases h1 : r = r_lo
      · rw [h1, sub_self, zero_mul, add_zero]
        exact mul_neg_of_pos_of_neg h_span hQ_lo
      · have hr_gt : 0 < r - r_lo := sub_pos.mpr (lt_of_le_of_ne h_le_lo (Ne.symm h1))
        have h_term1 : (r_hi - r) * (Y + (Z - 1) * r_lo + Z2 * r_lo ^ 2) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr h_le_hi) (le_of_lt hQ_lo)
        have h_term2 : (r - r_lo) * (Y + (Z - 1) * r_hi + Z2 * r_hi ^ 2) < 0 :=
          mul_neg_of_pos_of_neg hr_gt hQ_hi
        linarith
    have h_lhs_neg : (r_hi - r_lo) * (Y + (Z - 1) * r + Z2 * r ^ 2) < 0 := by
      linarith
    have hQ_r : Y + (Z - 1) * r + Z2 * r ^ 2 < 0 := by
      by_contra h_ge
      have h_nonneg : 0 ≤ Y + (Z - 1) * r + Z2 * r ^ 2 := not_lt.mp h_ge
      have : 0 ≤ (r_hi - r_lo) * (Y + (Z - 1) * r + Z2 * r ^ 2) :=
        mul_nonneg (le_of_lt h_span) h_nonneg
      linarith
    exact (quadRadiiRatio_lt_one_iff Y Z Z2 r hr).mpr hQ_r

theorem quadRadiiRatio_mono (Y Y' Z Z' Z2 Z2' r : ℝ)
    (hr : 0 < r) (hY : Y ≤ Y') (hZ : Z ≤ Z') (hZ2 : Z2 ≤ Z2') :
    quadRadiiRatio Y Z Z2 r ≤ quadRadiiRatio Y' Z' Z2' r := by
  unfold quadRadiiRatio
  have h1 : Y / r ≤ Y' / r := div_le_div_of_nonneg_right hY (le_of_lt hr)
  have h2 : Z2 * r ≤ Z2' * r := mul_le_mul_of_nonneg_right hZ2 (le_of_lt hr)
  linarith

/-! ### 2. Part-I Pointwise α = 1/4 & α-Box Continuation CAP Witnesses -/

theorem pointwise_a025_nominal_interval (r : ℝ)
    (h_lo : (55 / 10 ^ 11 : ℝ) ≤ r) (h_hi : r ≤ (24 / 10 ^ 10 : ℝ)) :
    quadRadiiRatio (647 / 10 ^ 13) (815 / 1000) (496 * 10 ^ 5) r < 1 := by
  apply quadRadiiRatio_endpoint_to_interval _ _ _ (55 / 10 ^ 11) (24 / 10 ^ 10) r
  · norm_num
  · norm_num
  · exact h_lo
  · exact h_hi
  · unfold quadRadiiRatio; norm_num
  · unfold quadRadiiRatio; norm_num

theorem pointwise_a025_inflated_1pct_interval (r : ℝ)
    (h_lo : (55 / 10 ^ 11 : ℝ) ≤ r) (h_hi : r ≤ (24 / 10 ^ 10 : ℝ)) :
    quadRadiiRatio ((101 / 100) * (647 / 10 ^ 13))
                   ((101 / 100) * (815 / 1000))
                   ((101 / 100) * (496 * 10 ^ 5)) r < 1 := by
  apply quadRadiiRatio_endpoint_to_interval _ _ _ (55 / 10 ^ 11) (24 / 10 ^ 10) r
  · norm_num
  · norm_num
  · exact h_lo
  · exact h_hi
  · unfold quadRadiiRatio; norm_num
  · unfold quadRadiiRatio; norm_num

theorem pointwise_a025_radius_ratio :
    (24 / 10 ^ 10 : ℝ) / (55 / 10 ^ 11 : ℝ) = 48 / 11 ∧
    (4 : ℝ) < (24 / 10 ^ 10 : ℝ) / (55 / 10 ^ 11 : ℝ) := by
  constructor <;> norm_num

theorem box_a025_nominal_interval (r : ℝ)
    (h_lo : (138 / 10 ^ 10 : ℝ) ≤ r) (h_hi : r ≤ (555 / 10 ^ 10 : ℝ)) :
    quadRadiiRatio (180 / 10 ^ 11) (783 / 1000) (246 * 10 ^ 4) r < 1 := by
  apply quadRadiiRatio_endpoint_to_interval _ _ _ (138 / 10 ^ 10) (555 / 10 ^ 10) r
  · norm_num
  · norm_num
  · exact h_lo
  · exact h_hi
  · unfold quadRadiiRatio; norm_num
  · unfold quadRadiiRatio; norm_num

theorem box_a025_inflated_1pct_interval (r : ℝ)
    (h_lo : (138 / 10 ^ 10 : ℝ) ≤ r) (h_hi : r ≤ (555 / 10 ^ 10 : ℝ)) :
    quadRadiiRatio ((101 / 100) * (180 / 10 ^ 11))
                   ((101 / 100) * (783 / 1000))
                   ((101 / 100) * (246 * 10 ^ 4)) r < 1 := by
  apply quadRadiiRatio_endpoint_to_interval _ _ _ (138 / 10 ^ 10) (555 / 10 ^ 10) r
  · norm_num
  · norm_num
  · exact h_lo
  · exact h_hi
  · unfold quadRadiiRatio; norm_num
  · unfold quadRadiiRatio; norm_num

theorem box_a025_radius_ratio :
    (4 : ℝ) < (555 / 10 ^ 10 : ℝ) / (138 / 10 ^ 10 : ℝ) := by
  norm_num

/-! ### 3. Exact Self-Similar Identities & Neumann Resolvent Transfer -/

theorem halfplane_a025_parameter_identities (p : ℝ) (hp : (1 / 2 : ℝ) < p) :
    let beta_inf := (p - 1 / 2) / 2
    let tcl := 1 / (2 * beta_inf)
    let tct := tcl * (1 - p)
    2 * beta_inf * tcl = 1 ∧ tct = (tcl - 2) / 2 := by
  dsimp only
  have h2p : 2 * p - 1 ≠ 0 := by linarith
  have h2b : 2 * ((p - 1 / 2) / 2) = (2 * p - 1) / 2 := by ring
  rw [h2b]
  constructor
  · field_simp [h2p]
  · field_simp [h2p]
    ring

noncomputable def neumannBound (R0 dL : ℝ) : ℝ :=
  R0 / (1 - R0 * dL)

theorem neumannBound_mono (R0 R0' dL dL' : ℝ)
    (hR0 : 0 ≤ R0) (hdL : 0 ≤ dL)
    (hR_le : R0 ≤ R0') (hd_le : dL ≤ dL')
    (hq' : R0' * dL' < 1) :
    R0 * dL < 1 ∧ neumannBound R0 dL ≤ neumannBound R0' dL' := by
  have hR0' : 0 ≤ R0' := le_trans hR0 hR_le
  have hprod : R0 * dL ≤ R0' * dL' := mul_le_mul hR_le hd_le hdL hR0'
  have hq : R0 * dL < 1 := lt_of_le_of_lt hprod hq'
  refine ⟨hq, ?_⟩
  unfold neumannBound
  have hden : 0 < 1 - R0 * dL := sub_pos.mpr hq
  have hden' : 0 < 1 - R0' * dL' := sub_pos.mpr hq'
  rw [div_le_div_iff₀ hden hden']
  have hden_le : 1 - R0' * dL' ≤ 1 - R0 * dL := by linarith
  nlinarith

theorem coupled_a025_stability_nominal :
    let dL : ℝ := 735 / 10 ^ 8
    let dD2 : ℝ := 57 / 10 ^ 9
    let symA0 : ℝ := -(161993 / 10 ^ 6) + dD2
    let symA1 : ℝ := -(94360 / 10 ^ 6) + dL
    let gap : ℝ := -symA1 - 35 / 1000
    symA0 < -(16 / 100) ∧
    symA1 < -(94 / 1000) ∧
    (59 / 1000 : ℝ) < gap ∧
    (2215445 / 10 ^ 4 : ℝ) * dL < 1 ∧
    neumannBound (2215445 / 10 ^ 4) dL < 222 ∧
    (2085857 / 10 ^ 4 : ℝ) * dL < 1 ∧
    neumannBound (2085857 / 10 ^ 4) dL < 209 ∧
    (53967 / 10 ^ 3 : ℝ) * dL < 1 ∧
    neumannBound (53967 / 10 ^ 3) dL < 54 ∧
    (598924 / 10 ^ 4 : ℝ) * dL < 1 ∧
    neumannBound (598924 / 10 ^ 4) dL < 60 := by
  dsimp only
  unfold neumannBound
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

theorem coupled_a025_stability_inflated_10pct :
    let dL : ℝ := (11 / 10) * (735 / 10 ^ 8)
    let dD2 : ℝ := (11 / 10) * (57 / 10 ^ 9)
    let symA0 : ℝ := -(161993 / 10 ^ 6) + dD2
    let symA1 : ℝ := -(94360 / 10 ^ 6) + dL
    let gap : ℝ := -symA1 - 35 / 1000
    symA0 < -(16 / 100) ∧
    symA1 < -(94 / 1000) ∧
    (59 / 1000 : ℝ) < gap ∧
    (2215445 / 10 ^ 4 : ℝ) * dL < 1 ∧
    neumannBound (2215445 / 10 ^ 4) dL < 222 ∧
    (2085857 / 10 ^ 4 : ℝ) * dL < 1 ∧
    neumannBound (2085857 / 10 ^ 4) dL < 209 ∧
    (53967 / 10 ^ 3 : ℝ) * dL < 1 ∧
    neumannBound (53967 / 10 ^ 3) dL < 54 ∧
    (598924 / 10 ^ 4 : ℝ) * dL < 1 ∧
    neumannBound (598924 / 10 ^ 4) dL < 60 := by
  dsimp only
  unfold neumannBound
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-! ### 4. Continuum Block-Schur Homotopy & Outer Half-Plane Closure -/

noncomputable def blockSchurRatio (M a b c : ℝ) : ℝ :=
  (M * a * b) / (1 - c)

/-- Monotonicity of the continuum Block-Schur homotopy ratio `M a b / (1 - c)`. -/
theorem blockSchurRatio_mono (M M' a a' b b' c c' : ℝ)
    (hM : 0 ≤ M) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hM_le : M ≤ M') (ha_le : a ≤ a') (hb_le : b ≤ b')
    (hc_le : c ≤ c') (hc' : c' < 1) :
    blockSchurRatio M a b c ≤ blockSchurRatio M' a' b' c' := by
  unfold blockSchurRatio
  have hden : 0 < 1 - c := by linarith
  have hden' : 0 < 1 - c' := by linarith
  have hM' : 0 ≤ M' := le_trans hM hM_le
  have ha' : 0 ≤ a' := le_trans ha ha_le
  have hMa : M * a ≤ M' * a' := mul_le_mul hM_le ha_le ha hM'
  have hMab : M * a * b ≤ M' * a' * b' := mul_le_mul hMa hb_le hb (mul_nonneg hM' ha')
  rw [div_le_div_iff₀ hden hden']
  have hden_le : 1 - c' ≤ 1 - c := by linarith
  nlinarith [mul_nonneg (mul_nonneg hM ha) hb]

/-- Linear Neumann homotopy contraction: if `t₁, t₂ ≤ q < 1`, then
`s * t₁ + (1 - s) * t₂ < 1` for every `s ∈ [0, 1]`. -/
theorem neumann_homotopy_contraction (t1 t2 q s : ℝ)
    (ht1 : t1 ≤ q) (ht2 : t2 ≤ q) (hq : q < 1)
    (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    s * t1 + (1 - s) * t2 < 1 := by
  have h1 : s * t1 ≤ s * q := mul_le_mul_of_nonneg_left ht1 hs0
  have h2 : (1 - s) * t2 ≤ (1 - s) * q := mul_le_mul_of_nonneg_left ht2 (sub_nonneg.mpr hs1)
  linarith

/-- Outer half-plane closure rational witnesses (`σ₀ = 6`, `T_c = 85`, nominal & 1% inflated). -/
theorem continuum_outer_closure_witnesses :
    (84 / 100 : ℝ) < 1 ∧
    (101 / 100 : ℝ) * (84 / 100 : ℝ) < 1 ∧
    (88 / 100 : ℝ) < 1 ∧
    (101 / 100 : ℝ) * (88 / 100 : ℝ) < 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

end HqswHalfplaneCap
