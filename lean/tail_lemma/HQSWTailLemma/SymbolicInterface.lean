import HQSWTailLemma.OrderedField

/-!
# Explicit Symbolic Analytic Interface for `tail_lemma.md`

Every calculus, integration, ODE-uniqueness, Fubini, IBP, or Banach-contraction step in
`tail_lemma.md` is isolated here as an explicit, typed hypothesis structure.
There are **9** symbolic hypotheses in total across Lemmas 1–6 (29.0% of all 31 steps);
all remaining 22 algebraic, rational, monotonicity, convexity, and closure steps (71.0%)
are proved directly in the Lean 4 kernel in `Lemmas.lean` and `Witnesses.lean`.

Zero `axiom` declarations are used — every symbolic fact is passed explicitly as a
typed hypothesis to the corresponding assembly theorem.
-/

namespace HQSWTailLemma

open LOF

/-- **Symbolic Hypothesis 1–2 (Lemma 1):**
    - `H_L1_ode_deriv`: FTC + chain rule on `[0, x₁]` giving `(x f̃(x))' = (V(0)/V(x)) f̃(x)`
      and `Θ(x) = x f̃(x)`.
    - `H_L1_continuity`: Continuity of `Ω = (c_θ/V)(Θ/x)` across panel interfaces from
      `Θ, V ∈ C⁰` and `V > 0`. -/
structure Panel0ODEHypothesis (R : Type) [LinearOrderedField R] where
  V0 : R
  Vx : R
  c_theta : R
  x : R
  f_tilde : R
  Theta : R
  Omega0 : R
  hVx_pos : (0 : R) < Vx
  hx_pos : (0 : R) < x
  hFeig : V0 - c_theta = 0
  h_deriv : Omega0 = (V0 / Vx) * f_tilde
  h_Theta : Theta = x * f_tilde

/-- **Symbolic Hypothesis 3–4 (Lemma 2):**
    - `H_L2_integrating_factor`: Integrating-factor ODE solution & uniqueness for
      `H'(x) - ((1 - p̄)/x) H(x) = w(x)⁻¹ g(x)`, `H(X_far) = 0`.
    - `H_L2_power_integral`: Elementary power-rule integral bound
      `x^(3/4 - p̄) ∫_{X_far}^x s^(p̄ - 7/4) ds = (1 - (X_far/x)^(p̄ - 3/4)) / (p̄ - 3/4)`
      with `(X_far/x)^(p̄ - 3/4) ≥ 0`. -/
structure MellinTailInverseHypothesis (R : Type) [LinearOrderedField R] where
  p_bar : R
  norm_g : R
  abs_g_x : R
  abs_Linv_g_x : R
  power_integral_val : R
  tail_ratio_term : R
  hp_lo : threeQuarters < p_bar
  hp_hi : p_bar < 1
  hnorm_g : (0 : R) ≤ norm_g
  hg_le : abs_g_x ≤ norm_g
  h_tri_and_weight :
    abs_Linv_g_x ≤ abs_g_x + ((1 : R) - p_bar) * norm_g * power_integral_val
  h_power_eval :
    power_integral_val = ((1 : R) - tail_ratio_term) / (p_bar - threeQuarters)
  h_tail_ratio_nonneg : (0 : R) ≤ tail_ratio_term

/-- **Symbolic Hypothesis 5–6 (Lemma 3):**
    - `H_L3_primitive_integral`: `∫_{X_far}^ξ s^(-3/4) ds = 4 (ξ^(1/4) - X_far^(1/4)) ≤ 4 ξ^(1/4)`.
    - `H_L3_mellin_integral`: Mellin kernel integral enclosure `I_nl(3/4) ≤ I_nl_ub` and
      change-of-variables bound `|U[H_tail](x)| / x ≤ 4 C_hp I_nl_ub x^(-1/4)`. -/
structure NonlocalMellinHypothesis (R : Type) [LinearOrderedField R] where
  p_bar : R
  c_theta : R
  c_l : R
  V_min : R
  u_max : R
  C_hp : R
  I_nl : R
  M_Omega : R
  X_decay : R            -- represents `X_far^(1/2 - p̄)`
  weight_factor : R      -- represents `(1 + X_far^(-2))^(3/8)`
  norm_Linv : R
  norm_KTT : R
  norm_Linv_KTT : R
  hp_lo : threeQuarters < p_bar
  hp_hi : p_bar < 1
  hc_theta : (0 : R) ≤ c_theta
  hc_l : (0 : R) < c_l
  hV_min : (0 : R) < V_min
  hu_max : (0 : R) ≤ u_max
  hC_hp : (0 : R) ≤ C_hp
  hI_nl : (0 : R) ≤ I_nl
  hM_Omega : (0 : R) ≤ M_Omega
  hX_decay : (0 : R) ≤ X_decay
  hweight : (0 : R) ≤ weight_factor
  h_KTT_nonneg : (0 : R) ≤ norm_KTT
  h_Linv_bound : norm_Linv ≤ (1 : R) + ((1 : R) - p_bar) / (p_bar - threeQuarters)
  h_submult : norm_Linv_KTT ≤ norm_Linv * norm_KTT
  h_KTT_decomp :
    norm_KTT ≤ (four * c_theta * u_max) / (c_l * V_min) +
      weight_factor * ((four * C_hp * I_nl * M_Omega) / V_min) * X_decay

/-- **Symbolic Hypothesis 7 (Lemma 4):**
    - `H_L4_fubini_antideriv`: Fubini theorem + improper antiderivative
      `∫_s^∞ ((ξ - x)^(-1/2) - (ξ + x)^(-1/2)) dξ = 4x / (√(s+x) + √(s-x))`
      and `∫_{X_far}^∞ (1/2) s^(-5/4) ds = 2 X_far^(-1/4)`. -/
structure FubiniCouplingHypothesis (R : Type) [LinearOrderedField R] where
  w_tail : R
  norm_A_JFT : R
  norm_Linv_JTF : R
  Z1_t2t : R
  Z1_tail_FT : R
  Z1_tail_TT : R
  Z1_tail : R
  hw_pos : (0 : R) < w_tail
  h_FT : Z1_tail_FT ≤ norm_A_JFT / w_tail
  h_TT : Z1_tail_TT ≤ Z1_t2t + norm_Linv_JTF * norm_A_JFT
  h_sum : Z1_tail ≤ Z1_tail_FT + Z1_tail_TT

/-- **Symbolic Hypothesis 8 (Lemma 5):**
    - `H_L5_chebyshev_ibp`: Chebyshev integration-by-parts envelopes on Panels `1..M-1`
      and Panel `0`. Captured via the rational envelope bounds proved in `Lemmas.lean`
      and `Witnesses.lean`. -/
structure ChebyshevIBPHypothesis (R : Type) [LinearOrderedField R] where
  c0 : R
  sqrt_x1 : R
  k_sq_plus_1 : R        -- `(1 + k)²`
  four_k_sq_m1 : R       -- `4 k² - 1`
  abs_Uprime_0 : R
  hc0 : (0 : R) ≤ c0
  h_ibp_panel0 :
    abs_Uprime_0 ≤ four * c0 * (two * sqrt_x1 / k_sq_plus_1 +
      four * sqrt_x1 / (four_k_sq_m1 * k_sq_plus_1))

/-- **Symbolic Hypothesis 9 (Lemma 6):**
    - `H_L6_banach_fixed_point`: Banach contraction principle + Fréchet derivative majorant
      `Z₂(r) = B / (1 - κ r)²` on `B(z̄, r)` for `κ r < 1`. -/
structure RadiiContractionHypothesis (R : Type) [LinearOrderedField R] where
  Y : R
  Z : R
  B : R
  kappa : R
  r_lo : R
  r_hi : R
  hY : (0 : R) ≤ Y
  hB : (0 : R) ≤ B
  hkappa : (0 : R) < kappa
  hr_lo_pos : (0 : R) < r_lo
  hr_ord : r_lo ≤ r_hi
  hkr_hi : kappa * r_hi < 1

end HQSWTailLemma
