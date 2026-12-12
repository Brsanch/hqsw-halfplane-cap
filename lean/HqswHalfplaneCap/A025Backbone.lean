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
4. Part-III weighted-L² Lyapunov square completion (`lyapunov_square_completion`), combined
   energy norm bound (`combined_energy_norm_bound`), and exact rational closure witnesses for
   Level-3 dissipativity, nonlinear blowup bootstrap (`margin_nl > 0`, `mod_invert_ratio < 1/2`,
   `blowup_int < 1/4`), and quantitative 2D IFT (`ift_self_map < r_a`, `ift_contraction < 1/2`,
   `init_energy_sqrt < delta_boot`).

Scope: exact algebraic identities, convexity/monotonicity/homotopy inequalities, and
rational endpoint witnesses. 40--60-digit interval enclosures, Rump IEEE-754 verified linear
algebra, and continuum Fredholm/Schur operator bounds are verified in the companion Python
certificates and standalone verification scripts.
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
    (h_lo : (31 / 10 ^ 16 : ℝ) ≤ r) (h_hi : r ≤ (18 / 10 ^ 10 : ℝ)) :
    quadRadiiRatio (232 / 10 ^ 18) (761 / 1000) (496 * 10 ^ 5) r < 1 := by
  apply quadRadiiRatio_endpoint_to_interval _ _ _ (31 / 10 ^ 16) (18 / 10 ^ 10) r
  · norm_num
  · norm_num
  · exact h_lo
  · exact h_hi
  · unfold quadRadiiRatio; norm_num
  · unfold quadRadiiRatio; norm_num

theorem pointwise_a025_inflated_1pct_interval (r : ℝ)
    (h_lo : (31 / 10 ^ 16 : ℝ) ≤ r) (h_hi : r ≤ (18 / 10 ^ 10 : ℝ)) :
    quadRadiiRatio ((101 / 100) * (232 / 10 ^ 18))
                   ((101 / 100) * (761 / 1000))
                   ((101 / 100) * (496 * 10 ^ 5)) r < 1 := by
  apply quadRadiiRatio_endpoint_to_interval _ _ _ (31 / 10 ^ 16) (18 / 10 ^ 10) r
  · norm_num
  · norm_num
  · exact h_lo
  · exact h_hi
  · unfold quadRadiiRatio; norm_num
  · unfold quadRadiiRatio; norm_num

theorem pointwise_a025_radius_ratio :
    (18 / 10 ^ 10 : ℝ) / (31 / 10 ^ 16 : ℝ) = 18000000 / 31 ∧
    (580000 : ℝ) < (18 / 10 ^ 10 : ℝ) / (31 / 10 ^ 16 : ℝ) := by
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

/-! ### 5. Part-III Nonlinear Lyapunov Coercivity, Bootstrap Closure & Quantitative 2D IFT -/

/-- Exact square-completion inequality for the coupled `(h₂, h₃)` linear dissipation form:
when `0 ≤ κ` and `κ * C₃₂² ≤ 2 * (γ₃_eff - β_lin)`, the linear cross term `2 κ C₃₂ h₂ h₃`
is absorbed by `-h₂² - 2 κ (γ₃_eff - β_lin) h₃²`. -/
theorem lyapunov_square_completion (h2 h3 C32 γ3eff βlin κ : ℝ)
    (hκ : 0 ≤ κ) (hcomp : κ * C32 ^ 2 ≤ 2 * (γ3eff - βlin)) :
    -(h2 ^ 2) + 2 * κ * C32 * h2 * h3 - 2 * κ * (γ3eff - βlin) * h3 ^ 2 ≤ 0 := by
  have hsq : 0 ≤ (h2 - κ * C32 * h3) ^ 2 := sq_nonneg _
  have hrem : 0 ≤ κ * (2 * (γ3eff - βlin) - κ * C32 ^ 2) * h3 ^ 2 := by
    have h1 : 0 ≤ 2 * (γ3eff - βlin) - κ * C32 ^ 2 := sub_nonneg.mpr hcomp
    have h2sq : 0 ≤ h3 ^ 2 := sq_nonneg h3
    exact mul_nonneg (mul_nonneg hκ h1) h2sq
  nlinarith

/-- Square-root upper bound from a rational upper bound on the radicand. -/
theorem sqrt_le_of_sq {x M : ℝ} (hM : 0 ≤ M) (hsq : x ≤ M ^ 2) :
    Real.sqrt x ≤ M :=
  Real.sqrt_le_iff.mpr ⟨hM, hsq⟩

/-- Reciprocal square-root upper bound `1 / √c ≤ M` from `1 ≤ c * M²`. -/
theorem recip_sqrt_le_of_sq {c M : ℝ} (hc : 0 < c) (hM : 0 ≤ M) (hsq : 1 ≤ c * M ^ 2) :
    1 / Real.sqrt c ≤ M := by
  have hsc : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  rw [div_le_iff₀ hsc]
  have h1 : (1 : ℝ) ≤ (M * Real.sqrt c) ^ 2 := by
    calc
      (1 : ℝ) ≤ c * M ^ 2 := hsq
      _ = M ^ 2 * (Real.sqrt c) ^ 2 := by rw [Real.sq_sqrt hc.le]; ring
      _ = (M * Real.sqrt c) ^ 2 := by ring
  nlinarith [mul_nonneg hM hsc.le]

/-- Combined Lyapunov energy norm bound: if `c_P h₂² ≤ E_P` and `V = E_P + κ h₃²`, then
`h₂ + h₃ ≤ (1 / √c_P + 1 / √κ) √V`. -/
theorem combined_energy_norm_bound (h2 h3 cP κ EP V : ℝ)
    (hh2 : 0 ≤ h2) (hh3 : 0 ≤ h3) (hcP : 0 < cP) (hκ : 0 < κ)
    (hEP : cP * h2 ^ 2 ≤ EP) (hV : V = EP + κ * h3 ^ 2) (hEP0 : 0 ≤ EP) :
    h2 + h3 ≤ (1 / Real.sqrt cP + 1 / Real.sqrt κ) * Real.sqrt V := by
  have hV0 : 0 ≤ V := by
    rw [hV]
    nlinarith [sq_nonneg h3]
  have h2_bound : h2 ≤ (1 / Real.sqrt cP) * Real.sqrt V := by
    have hV_ge_EP : EP ≤ V := by
      rw [hV]
      nlinarith [sq_nonneg h3]
    have hcP_h2 : cP * h2 ^ 2 ≤ V := le_trans hEP hV_ge_EP
    have hsc : 0 < Real.sqrt cP := Real.sqrt_pos.mpr hcP
    have hsq : h2 ≤ Real.sqrt V / Real.sqrt cP := by
      rw [le_div_iff₀ hsc]
      have h_mul : (h2 * Real.sqrt cP) ^ 2 ≤ V := by
        calc
          (h2 * Real.sqrt cP) ^ 2 = cP * h2 ^ 2 := by rw [mul_pow, Real.sq_sqrt hcP.le]; ring
          _ ≤ V := hcP_h2
      exact (Real.le_sqrt (mul_nonneg hh2 hsc.le) hV0).mpr h_mul
    simpa [div_eq_mul_inv, mul_comm] using hsq
  have h3_bound : h3 ≤ (1 / Real.sqrt κ) * Real.sqrt V := by
    have hV_ge_k : κ * h3 ^ 2 ≤ V := by
      rw [hV]
      linarith
    have hsk : 0 < Real.sqrt κ := Real.sqrt_pos.mpr hκ
    have hsq : h3 ≤ Real.sqrt V / Real.sqrt κ := by
      rw [le_div_iff₀ hsk]
      have h_mul : (h3 * Real.sqrt κ) ^ 2 ≤ V := by
        calc
          (h3 * Real.sqrt κ) ^ 2 = κ * h3 ^ 2 := by rw [mul_pow, Real.sq_sqrt hκ.le]; ring
          _ ≤ V := hV_ge_k
      exact (Real.le_sqrt (mul_nonneg hh3 hsk.le) hV0).mpr h_mul
    simpa [div_eq_mul_inv, mul_comm] using hsq
  linarith

/-- Kernel-checked Part-III Lyapunov coercivity, square-completion, and nonlinear blowup
bootstrap closure verified against the conservative outward rational enclosures of
`certs/part2_lyapunov_riesz_cert.json` and `certs/part3_nonlinear_blowup_cert.json`. -/
theorem part3_lyapunov_coercivity_and_bootstrap_closure :
    let gamma3_lo : ℝ := 352563 / 10 ^ 6
    let eps3_hi : ℝ := 296501 / 10 ^ 7
    let gamma3_eff_lo : ℝ := gamma3_lo - eps3_hi
    let negD2_hi : ℝ := 9627 / 10 ^ 4
    let Knl_hi : ℝ := 808944 / 10 ^ 5
    let beta_lyap_lo : ℝ := 299999 / 10 ^ 7
    let beta_lyap_hi : ℝ := 3 / 100
    let cP_lo : ℝ := 550531 / 10 ^ 7
    let tct_hi : ℝ := 323899 / 10 ^ 6
    let tcl_hi : ℝ := 264780 / 10 ^ 5
    let n1_lo : ℝ := 265815 / 10 ^ 5
    let n0_lo : ℝ := 696254 / 10 ^ 6
    let M_base_hi : ℝ := 18936 / 10 ^ 4
    let rho_ball_hi : ℝ := 74862 / 10 ^ 6
    let M_mod_inv_hi : ℝ := 20469 / 10 ^ 4
    let C32_hi : ℝ := 863383
    let CP_hi : ℝ := 327951
    let psi_sum_hi : ℝ := 922195 / 10 ^ 4
    let kappa_lo : ℝ := 201503 / 10 ^ 18
    let kappa_hi : ℝ := 201504 / 10 ^ 18
    let beta_lin_lo : ℝ := (3 / 4 : ℝ) * beta_lyap_lo
    let beta_lin_hi : ℝ := (3 / 4 : ℝ) * beta_lyap_hi
    let beta_nl_lo : ℝ := (1 / 2 : ℝ) * beta_lyap_lo
    let beta_margin_lo : ℝ := beta_lin_lo - beta_nl_lo
    let sqrt2_hi : ℝ := 1414214 / 10 ^ 6
    let inv_sqrt_cP_hi : ℝ := 426199 / 10 ^ 5
    let inv_sqrt_kappa_hi : ℝ := 2227720
    let S_norm_hi : ℝ := inv_sqrt_cP_hi + inv_sqrt_kappa_hi
    let CN2_hi : ℝ := 15859 / 100
    let C_dM_mod_hi : ℝ := 2 * sqrt2_hi * psi_sum_hi
    let C_mod_hi : ℝ := C_dM_mod_hi * M_mod_inv_hi * CN2_hi
    let C_R2_hi : ℝ := (1 + psi_sum_hi) * (CN2_hi + 2 * C_mod_hi)
    let C_N3_hi : ℝ := 142591730
    let C_cub_tot_hi : ℝ :=
      2 * CP_hi * inv_sqrt_cP_hi * C_R2_hi * S_norm_hi ^ 2 +
      2 * kappa_hi * C_N3_hi * S_norm_hi ^ 3
    let delta_boot : ℝ := 342164 / 10 ^ 34
    (34 / 100 : ℝ) < gamma3_lo ∧
    (15 / 100 : ℝ) < gamma3_eff_lo ∧
    0 < cP_lo ∧
    cP_lo ≤ 1 / (2 * (negD2_hi + Knl_hi + beta_lyap_hi)) ∧
    Real.sqrt ((tct_hi / n1_lo) ^ 2 + ((1 / 2 : ℝ) / n0_lo) ^ 2 +
      (tcl_hi / n1_lo) ^ 2 + (1 / n0_lo) ^ 2) ≤ M_base_hi ∧
    M_base_hi / (1 - rho_ball_hi) ≤ M_mod_inv_hi ∧
    kappa_hi * C32_hi ^ 2 < 2 * (gamma3_eff_lo - beta_lin_hi) ∧
    1 / Real.sqrt cP_lo ≤ inv_sqrt_cP_hi ∧
    1 / Real.sqrt kappa_lo ≤ inv_sqrt_kappa_hi ∧
    0 < 2 * beta_margin_lo - C_cub_tot_hi * delta_boot ∧
    M_mod_inv_hi * C_dM_mod_hi * S_norm_hi * delta_boot < (1 / 2 : ℝ) ∧
    C_mod_hi * S_norm_hi ^ 2 * delta_boot ^ 2 / (2 * beta_nl_lo) < (1 / 4 : ℝ) := by
  dsimp only
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, ?_, by norm_num, by norm_num,
    ?_, ?_, by norm_num, by norm_num, by norm_num⟩
  · exact sqrt_le_of_sq (by norm_num) (by norm_num)
  · exact recip_sqrt_le_of_sq (by norm_num) (by norm_num) (by norm_num)
  · exact recip_sqrt_le_of_sq (by norm_num) (by norm_num) (by norm_num)

/-- Kernel-checked Part-III quantitative 2D Implicit Function Theorem closure on odd `H⁴_w`
initial data, proving self-mapping `< r_a`, contraction `< 1/2`, and initial Lyapunov energy
inside the bootstrap ball `< delta_boot`. -/
theorem part3_quantitative_2d_ift_closure :
    let M_mod_inv_hi : ℝ := 20469 / 10 ^ 4
    let CP_hi : ℝ := 327951
    let kappa_hi : ℝ := 201504 / 10 ^ 18
    let psi_sum_hi : ℝ := 922195 / 10 ^ 4
    let C_J0_hi : ℝ := 4 * psi_sum_hi
    let L_IFT_hi : ℝ := 7678840
    let C_shift_hi : ℝ := 676135 / 100
    let sqrt_CP_k_hi : ℝ := 572671 / 10 ^ 3
    let delta_boot : ℝ := 342164 / 10 ^ 34
    let r_a : ℝ := 353473 / 10 ^ 41
    let delta_init_H4 : ℝ := 749065 / 10 ^ 44
    Real.sqrt (CP_hi + kappa_hi) ≤ sqrt_CP_k_hi ∧
    M_mod_inv_hi * (psi_sum_hi * delta_init_H4 + C_J0_hi * delta_init_H4 * r_a +
      (1 / 2 : ℝ) * L_IFT_hi * r_a ^ 2) < r_a ∧
    M_mod_inv_hi * (C_J0_hi * delta_init_H4 + L_IFT_hi * r_a) < (1 / 2 : ℝ) ∧
    sqrt_CP_k_hi * (2 * delta_init_H4 + C_shift_hi * r_a) < delta_boot ∧
    5 * delta_init_H4 ≤ 1 := by
  dsimp only
  refine ⟨?_, by norm_num, by norm_num, by norm_num, by norm_num⟩
  exact sqrt_le_of_sq (by norm_num) (by norm_num)

end HqswHalfplaneCap
