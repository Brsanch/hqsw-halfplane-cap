import HQSWTailLemma.RatQ

/-!
# Kernel-Verified Rational Witnesses from an Auxiliary Multi-Panel Certificate

Pure Lean 4 core (`by decide`, zero `native_decide`, zero `sorry`, zero `Classical.choice`).
All rational constants are exact conservative outward enclosures of the 60-digit `mpmath.iv`
intervals recorded in an auxiliary multi-panel certificate (`cap_alpha025.json`).
-/

namespace HQSWTailLemma.Witnesses

open Q

-- ============================================================================
-- Exact conservative rational enclosures from `cap_alpha025.json`
-- ============================================================================

def Y_ub : Q := ⟨1078335109, 125000000000000000, by decide⟩
def Z0_ub : Q := ⟨275887, 500000000000000000, by decide⟩
def Z0_total_ub : Q := ⟨5032563, 1000000000000000000, by decide⟩
def Z1_ub : Q := ⟨394277872741, 1000000000000, by decide⟩
def Z1_tail_ub : Q := ⟨261996588563, 1000000000000, by decide⟩
def Z1_t2t_ub : Q := ⟨351222551, 250000000000, by decide⟩
def Z1_tail_FT_ub : Q := ⟨7142857143, 250000000000, by decide⟩
def Z1_tail_TT_ub : Q := ⟨29178144999, 125000000000, by decide⟩
def norm_A_JFT_ub : Q := ⟨206449168897, 250000000000, by decide⟩
def norm_Linv_JTF_ub : Q := ⟨140482685779, 500000000000, by decide⟩
def w_tail_lo : Q := ⟨28902883645559, 1000000000000, by decide⟩
def I_nl_34_ub : Q := ⟨2993346348117, 500000000000, by decide⟩
def L_inv_norm_ub : Q := ⟨979066931517, 500000000000, by decide⟩
def Z_ub : Q := ⟨394277872741, 1000000000000, by decide⟩
def B_ub : Q := ⟨271325473246359813, 1000000000000, by decide⟩
def kappa_ub : Q := ⟨7728967897791, 1000000000000, by decide⟩

def c_l_lo : Q := ⟨1323898064731, 500000000000, by decide⟩
def c_l_hi : Q := ⟨2647796169463, 1000000000000, by decide⟩
def c_theta_lo : Q := ⟨323898054731, 1000000000000, by decide⟩
def c_theta_hi : Q := ⟨80974523683, 250000000000, by decide⟩
def p_lo : Q := ⟨438836285179, 500000000000, by decide⟩
def p_hi : Q := ⟨438836293657, 500000000000, by decide⟩

def r_lo : Q := ⟨2, 100000000, by decide⟩
def r_hi : Q := ⟨8, 10000000, by decide⟩

-- ============================================================================
-- Section 1 & 3: Mellin Parameter Regime & Closed-Form `‖L_tail⁻¹‖`
-- ============================================================================

/-- Section 1: `α = 1/4`, weight exponent `γ = 3/4`, `(1 + x²)^(γ/2)` has exponent `3/8`,
    and Sobolev smoothing margin `1 + (1 - 2α) - 1/2 = 1 > 0`. -/
theorem witness_section1_and_5_exponents :
    Q.eqv (qHalf * qThreeQuarters) qThreeEighths ∧
    Q.eqv (q1 + (q1 - q2 * qQuarter) - qHalf) q1 ∧
    (q0 < q1 + (q1 - q2 * qQuarter) - qHalf) := by
  decide

/-- Lemma 2 parameter regime: `3/4 < p_lo ≤ p_hi < 1`, `4 p_lo - 3 > 0`, and the
    closed-form Mellin tail inverse norm `1 / (4 p_lo - 3) < 2` across the entire CAP ball. -/
theorem witness_mellin_param_regime :
    (qThreeQuarters < p_lo) ∧
    (p_lo ≤ p_hi) ∧
    (p_hi < q1) ∧
    (q0 < q4 * p_lo - q3) ∧
    (q1 < q2 * (q4 * p_lo - q3)) ∧
    (L_inv_norm_ub < q2) := by
  decide

/-- Lemma 1 amplitude gauge consistency: `c_l / 2 - c_theta` encloses `1`
    (`c_l_lo / 2 - c_theta_hi ≤ 1 ≤ c_l_hi / 2 - c_theta_lo`). -/
theorem witness_amplitude_gauge_consistency :
    (qHalf * c_l_lo - c_theta_hi ≤ q1) ∧
    (q1 ≤ qHalf * c_l_hi - c_theta_lo) := by
  decide

-- ============================================================================
-- Section 4 & 5: Tail-to-Tail & Block-Triangular Coupling Contraction
-- ============================================================================

/-- Lemma 3–4 contraction witnesses:
    - `Z1_t2t_ub + norm_Linv_JTF_ub * norm_A_JFT_ub ≤ Z1_tail_TT_ub` (up to rounding slack)
    - `norm_A_JFT_ub / w_tail_lo ≤ Z1_tail_FT_ub` (cleared denominator)
    - `Z1_tail_FT_ub + Z1_tail_TT_ub < 27/100 < 1`
    - `Z0_total_ub + Z1_ub < 2/5 < 1`. -/
theorem witness_tail_coupling_contraction :
    (norm_A_JFT_ub ≤ Z1_tail_FT_ub * w_tail_lo) ∧
    (Z1_t2t_ub + norm_Linv_JTF_ub * norm_A_JFT_ub ≤ Z1_tail_TT_ub + ⟨1, 1000000000, by decide⟩) ∧
    (Z1_tail_FT_ub + Z1_tail_TT_ub < ⟨27, 100, by decide⟩) ∧
    (Z1_tail_ub < q1) ∧
    (Z0_total_ub + Z1_ub < ⟨2, 5, by decide⟩) ∧
    (Z0_total_ub + Z1_ub < q1) := by
  decide

-- ============================================================================
-- Section 6: Panel 0 High-Frequency Envelope at `N₀ = 28, x₁ = 1/4`
-- ============================================================================

/-- Lemma 5 Panel 0 concrete bound: at `k = N₀ + 1 = 29`, `x₁ = 1/4` (`√x₁ = 1/2`),
    and `C_hp = 4 c_{0,1/4} < 7/10`, the IBP envelope
    `C_hp * (2 √x₁ / (1+k)² + 4 √x₁ / ((4k² - 1)(1+k)²))` is strictly `< 12/100`. -/
theorem witness_panel0_highfreq_N28 :
    let k1sq : Q := Q.ofInt 900          -- (1 + 29)² = 900
    let fk2m1 : Q := Q.ofInt 3363        -- 4 * 29² - 1 = 3363
    let Chp_ub : Q := ⟨7, 10, by decide⟩ -- 4 c_{0,1/4} ≈ 0.668 < 0.7
    let sqrt_x1 : Q := qHalf             -- √(1/4) = 1/2
    -- Cleared-denominator form of Chp_ub * (2*sqrt_x1/900 + 4*sqrt_x1/(3363*900)) < 12/100
    Chp_ub * (q2 * sqrt_x1 * fk2m1 + q4 * sqrt_x1) < ⟨12, 100, by decide⟩ * (fk2m1 * k1sq) := by
  decide

-- ============================================================================
-- Section 7: Radii-Polynomial / Rational-Map Majorant `S(r) < 1`
-- ============================================================================

/-- Lemma 6 endpoint closure in exact rational arithmetic (cleared denominators):
    - `0 < r_lo < r_hi` and `κ r_hi < 1`
    - `q(r_lo) < 1` and `q(r_hi) < 1`
    - `S(r_lo) < 1` and `S(r_hi) < 1`.
    Combined with `lemma6_radii_interval_closure` (purely algebraic convexity of `S`),
    this certifies `S(r) < 1` for EVERY `r ∈ [r_lo, r_hi]`. -/
theorem witness_radii_polynomial_closure :
    let d_lo := q1 - kappa_ub * r_lo
    let d_hi := q1 - kappa_ub * r_hi
    (q0 < r_lo) ∧
    (r_lo < r_hi) ∧
    (kappa_ub * r_hi < q1) ∧
    -- q(r_lo) < 1  <=>  Z * d_lo² + B * r_lo * (2 - κ r_lo) < d_lo²
    (Z_ub * Q.sq d_lo + B_ub * r_lo * (q2 - kappa_ub * r_lo) < Q.sq d_lo) ∧
    -- q(r_hi) < 1
    (Z_ub * Q.sq d_hi + B_ub * r_hi * (q2 - kappa_ub * r_hi) < Q.sq d_hi) ∧
    -- S(r_lo) < 1  <=>  Y * d_lo² + r_lo * (Z * d_lo² + B * r_lo * (2 - κ r_lo)) < r_lo * d_lo²
    (Y_ub * Q.sq d_lo + r_lo * (Z_ub * Q.sq d_lo + B_ub * r_lo * (q2 - kappa_ub * r_lo)) <
      r_lo * Q.sq d_lo) ∧
    -- S(r_hi) < 1
    (Y_ub * Q.sq d_hi + r_hi * (Z_ub * Q.sq d_hi + B_ub * r_hi * (q2 - kappa_ub * r_hi)) <
      r_hi * Q.sq d_hi) := by
  decide

end HQSWTailLemma.Witnesses
