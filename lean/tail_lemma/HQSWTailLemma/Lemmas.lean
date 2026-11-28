import HQSWTailLemma.OrderedField
import HQSWTailLemma.SymbolicInterface

/-!
# Algebraic & Assembly Formalization of `tail_lemma.md` (Lemmas 1–6)

Pure Lean 4 core (zero Mathlib, zero `sorry`, zero `native_decide`, zero `Classical.choice`).
Every theorem holds over any `LinearOrderedField R` (in particular `ℝ`), taking the 9
analytic/calculus steps from `SymbolicInterface.lean` as explicit typed hypotheses and
proving all algebraic, rational, monotonicity, remainder, convexity, and assembly
steps directly in the Lean 4 kernel.
-/

namespace HQSWTailLemma

open LOF

section Lemmas

variable {R : Type} [F : LinearOrderedField R]

-- ============================================================================
-- Helper field & order lemmas
-- ============================================================================

private theorem mul_right_cancel {a b c : R} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  have h1 := congrArg (fun x => x * inv c) h
  simp only at h1
  rw [F.mul_assoc, F.mul_inv_cancel c hc, mul_one,
      F.mul_assoc, F.mul_inv_cancel c hc, mul_one] at h1
  exact h1

private theorem mul_left_cancel {a b c : R} (hc : c ≠ 0) (h : c * a = c * b) : a = b := by
  rw [F.mul_comm c a, F.mul_comm c b] at h
  exact mul_right_cancel hc h

private theorem three_add_one : (three : R) + 1 = four := by
  unfold four three two
  rw [F.add_assoc]

private theorem two_mul_half : (two : R) * half = 1 := by
  unfold half
  rw [div_eq_mul_inv, F.mul_comm, F.mul_assoc, inv_mul_cancel (ne_of_gt two_pos), mul_one]

private theorem half_mul_two : (half : R) * two = 1 := by
  rw [F.mul_comm, two_mul_half]

private theorem half_add_half : (half : R) + half = 1 := by
  have h : (half : R) + half = two * half := by
    unfold two
    rw [right_distrib, F.one_mul]
  rw [h, two_mul_half]

private theorem one_sub_half : (1 : R) - half = half := by
  apply add_right_cancel (c := (half : R))
  rw [sub_add_cancel, half_add_half]

private theorem four_mul_quarter : (four : R) * quarter = 1 := by
  unfold quarter
  rw [div_eq_mul_inv, F.mul_comm, F.mul_assoc, inv_mul_cancel (ne_of_gt four_pos), mul_one]

private theorem four_mul_threeQuarters : (four : R) * threeQuarters = three := by
  unfold threeQuarters
  rw [F.mul_comm, div_mul_cancel (ne_of_gt four_pos)]

private theorem one_sub_threeQuarters : (1 : R) - threeQuarters = quarter := by
  apply mul_right_cancel (ne_of_gt four_pos)
  rw [sub_mul, F.one_mul, F.mul_comm threeQuarters four, four_mul_threeQuarters,
      F.mul_comm quarter four, four_mul_quarter]
  apply add_right_cancel (c := (three : R))
  rw [sub_add_cancel, F.add_comm, three_add_one]

private theorem threeQuarters_sub_quarter : (threeQuarters : R) - quarter = half := by
  apply mul_right_cancel (ne_of_gt four_pos)
  rw [sub_mul, F.mul_comm threeQuarters four, four_mul_threeQuarters,
      F.mul_comm quarter four, four_mul_quarter]
  have hhalf4 : (half : R) * four = two := by
    unfold four
    rw [F.left_distrib, half_mul_two]
    rfl
  rw [hhalf4]
  apply add_right_cancel (c := (1 : R))
  rw [sub_add_cancel]
  rfl

private theorem half_lt_threeQuarters : (half : R) < threeQuarters := by
  apply lt_of_sub_pos
  have h : (threeQuarters : R) - half = quarter := by
    apply add_right_cancel (c := (half : R))
    rw [sub_add_cancel]
    have h1 := threeQuarters_sub_quarter (R := R)
    rw [← h1, F.add_comm, sub_add_cancel]
  rw [h]
  exact div_pos F.zero_lt_one four_pos

private theorem abs_neg_eq (a : R) : abs (-a) = abs a := by
  have h1 : abs (-a) ≤ abs a := by
    rw [F.abs_le_iff]
    have ha : abs a ≤ abs a := F.le_refl _
    rw [F.abs_le_iff] at ha
    exact ⟨neg_le_neg ha.2, by rw [← neg_neg (abs a)]; exact neg_le_neg ha.1⟩
  have h2 : abs a ≤ abs (-a) := by
    have h1' : abs (-(-a)) ≤ abs (-a) := by
      rw [F.abs_le_iff]
      have ha : abs (-a) ≤ abs (-a) := F.le_refl _
      rw [F.abs_le_iff] at ha
      exact ⟨neg_le_neg ha.2, by rw [← neg_neg (abs (-a))]; exact neg_le_neg ha.1⟩
    rw [neg_neg] at h1'
    exact h1'
  exact F.le_antisymm _ _ h1 h2

/-- Constructive square-root monotonicity: if `0 < b`, `0 ≤ a`, and `a² ≤ b²`, then `a ≤ b`. -/
theorem le_of_sq_le_sq_pos {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) < b)
    (h : sq a ≤ sq b) : a ≤ b := by
  rcases F.le_total a b with hle | hge
  · exact hle
  · have hsq_ge : sq b ≤ sq a := sq_le_sq_of_nonneg (le_of_lt hb) hge
    have hsq_eq : sq a = sq b := F.le_antisymm _ _ h hsq_ge
    have hprod : (a - b) * (a + b) = 0 := by
      have heq : (a - b) * (a + b) = sq a - sq b := by
        unfold sq
        rw [sub_mul, F.left_distrib, F.left_distrib, F.mul_comm b a]
        rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, F.add_assoc,
            ← F.add_assoc (a * b) (-(a * b)), F.add_neg_cancel, F.zero_add]
      rw [heq, hsq_eq, sub_self]
    have hab_pos : (0 : R) < a + b := lt_of_lt_of_le hb (by
      have h1 := add_le_add_right b ha
      rw [F.zero_add] at h1
      exact h1)
    have hsub0 : a - b = 0 := mul_right_cancel (ne_of_gt hab_pos) (by rw [hprod, zero_mul])
    have heq : a = b := by
      have h1 := congrArg (fun x => x + b) hsub0
      simp only at h1
      rw [sub_add_cancel, F.zero_add] at h1
      exact h1
    rw [heq]
    exact F.le_refl b

-- ============================================================================
-- Section 2: Lemma 1 (ODE Equivalence & Amplitude Gauge Identity)
-- ============================================================================

/-- **Lemma 1 (Part 1, algebraic assembly):**
    Given `F_eig = V(0) - c_θ = 0`, `V(x) > 0`, `x > 0`, `Ω₀(x) = (V(0)/V(x)) f̃(x)`,
    and `Θ(x) = x f̃(x)`, deduce `Ω₀(x) = (c_θ / V(x)) * (Θ(x) / x)`. -/
theorem lemma1_panel0_ode_algebra (h : Panel0ODEHypothesis R) :
    h.Omega0 = (h.c_theta / h.Vx) * (h.Theta / h.x) := by
  have hV0 : h.V0 = h.c_theta := by
    have h1 := congrArg (fun t => t + h.c_theta) h.hFeig
    simp only at h1
    rw [sub_add_cancel, F.zero_add] at h1
    exact h1
  have hTx : h.Theta / h.x = h.f_tilde := by
    rw [h.h_Theta, F.mul_comm h.x h.f_tilde, mul_div_cancel (ne_of_gt h.hx_pos)]
  rw [h.h_deriv, hV0, hTx]

/-- **Lemma 1 (Part 2, classical ODE equivalence):**
    When `V = c_l + U / x` with `x ≠ 0` and `V ≠ 0`,
    `Ω = (c_θ / V) * (Θ / x) ↔ (c_l * x + U) * Ω = c_θ * Θ`. -/
theorem lemma1_classical_ode_equiv (c_l c_theta x U V Theta Omega : R)
    (hx : x ≠ 0) (hV : V ≠ 0) (hVdef : V = c_l + U / x) :
    Omega = (c_theta / V) * (Theta / x) ↔ (c_l * x + U) * Omega = c_theta * Theta := by
  have hVx : V * x = c_l * x + U := by
    rw [hVdef, right_distrib, div_mul_cancel hx]
  have hVx_ne : V * x ≠ 0 := by
    intro h0
    have h1 : V = 0 := mul_right_cancel hx (by rw [h0, zero_mul])
    exact hV h1
  constructor
  · intro hOm
    rw [← hVx, hOm, div_mul_div (hb := hV) (hd := hx)]
    rw [F.mul_comm (V * x), div_mul_cancel hVx_ne]
  · intro hode
    rw [← hVx] at hode
    rw [div_mul_div (hb := hV) (hd := hx)]
    apply mul_right_cancel hVx_ne
    rw [div_mul_cancel hVx_ne, F.mul_comm Omega (V * x)]
    exact hode

/-- **Lemma 1 (Part 2, exact amplitude-exponent identity):**
    From `F_amp = (1/2) c_l - c_θ - 1 = 0`, `c_l ≠ 0`, `p = 1 - c_θ / c_l`, and
    `β_inf = (p - 1/2) / 2`, prove `2 β_inf c_l = 1`. -/
theorem lemma1_beta_inf_identity (c_l c_theta p beta_inf : R)
    (hcl : c_l ≠ 0)
    (hamp : half * c_l - c_theta - 1 = 0)
    (hp : p = 1 - c_theta / c_l)
    (hbeta : beta_inf = (p - half) / two) :
    two * beta_inf * c_l = 1 := by
  have hamp1 : half * c_l - c_theta = 1 := by
    have h1 := congrArg (fun t => t + 1) hamp
    simp only at h1
    rw [sub_add_cancel, F.zero_add] at h1
    exact h1
  have h2b : two * beta_inf = p - half := by
    rw [hbeta, F.mul_comm, div_mul_cancel (ne_of_gt two_pos)]
  rw [h2b, hp]
  have hsub : ((1 : R) - c_theta / c_l) - half = half - c_theta / c_l := by
    rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc, F.add_comm (-(c_theta / c_l)) (-half),
        ← F.add_assoc, ← sub_eq_add_neg (1 : R) half, one_sub_half, ← sub_eq_add_neg]
  rw [hsub, sub_mul, div_mul_cancel hcl, hamp1]

-- ============================================================================
-- Section 3: Lemma 2 (Exact Inversion of the C⁰_{3/4} Mellin Tail Operator)
-- ============================================================================

/-- **Lemma 2 (Closed-form constant identity):**
    For `p̄ > 3/4`, `1 + (1 - p̄) / (p̄ - 3/4) = 1 / (4 p̄ - 3)`. -/
theorem lemma2_mellin_norm_closed_form (p_bar : R) (hp : threeQuarters < p_bar) :
    (1 : R) + ((1 : R) - p_bar) / (p_bar - threeQuarters) =
      (1 : R) / (four * p_bar - three) := by
  have hd_pos : (0 : R) < p_bar - threeQuarters := sub_pos_of_lt hp
  have hd_ne : p_bar - threeQuarters ≠ 0 := ne_of_gt hd_pos
  have h4d : four * (p_bar - threeQuarters) = four * p_bar - three := by
    rw [mul_sub, four_mul_threeQuarters]
  have h4d_ne : four * p_bar - three ≠ 0 := by
    rw [← h4d]
    exact ne_of_gt (mul_pos four_pos hd_pos)
  apply mul_right_cancel h4d_ne
  rw [div_mul_cancel h4d_ne, ← h4d]
  rw [F.mul_comm _ (four * (p_bar - threeQuarters)), F.mul_assoc,
      F.mul_comm (p_bar - threeQuarters), right_distrib, F.one_mul,
      div_mul_cancel hd_ne]
  have hsum : (p_bar - threeQuarters) + ((1 : R) - p_bar) = quarter := by
    calc (p_bar - threeQuarters) + ((1 : R) - p_bar)
        = (p_bar + -threeQuarters) + (1 + -p_bar) := rfl
      _ = (p_bar + -p_bar) + (1 + -threeQuarters) := by
          rw [F.add_assoc, ← F.add_assoc (-threeQuarters) 1 (-p_bar),
              F.add_comm (-threeQuarters) 1, F.add_assoc 1 (-threeQuarters) (-p_bar),
              F.add_comm (-threeQuarters) (-p_bar), ← F.add_assoc 1 (-p_bar) (-threeQuarters),
              F.add_comm 1 (-p_bar), F.add_assoc (-p_bar) 1 (-threeQuarters),
              ← F.add_assoc p_bar (-p_bar)]
      _ = 0 + (1 - threeQuarters) := by rw [F.add_neg_cancel, ← sub_eq_add_neg]
      _ = quarter := by rw [F.zero_add, one_sub_threeQuarters]
  rw [hsum, four_mul_quarter]

/-- **Lemma 2 (Norm strictly > 1):**
    For `p̄ ∈ (3/4, 1)`, `1 < 1 + (1 - p̄) / (p̄ - 3/4)`. -/
theorem lemma2_mellin_norm_gt_one (p_bar : R)
    (hp_lo : threeQuarters < p_bar) (hp_hi : p_bar < 1) :
    (1 : R) < (1 : R) + ((1 : R) - p_bar) / (p_bar - threeQuarters) := by
  have hpos : (0 : R) < ((1 : R) - p_bar) / (p_bar - threeQuarters) :=
    div_pos (sub_pos_of_lt hp_hi) (sub_pos_of_lt hp_lo)
  have h1 := add_lt_add_left (1 : R) hpos
  rw [add_zero] at h1
  exact h1

/-- **Lemma 2 (Purely algebraic weight monotonicity):**
    For `0 ≤ s ≤ x`, `(1 + x²)³ s⁶ ≤ (1 + s²)³ x⁶`, which is the exact 8th-power
    form of `w(x) / w(s) ≤ (x / s)^(3/4)` for `w(x) = (1 + x²)^(3/8)`. Zero calculus! -/
theorem lemma2_weight_ratio_poly (s x : R) (hs : (0 : R) ≤ s) (hsx : s ≤ x) :
    cube ((1 : R) + sq x) * pow6 s ≤ cube ((1 : R) + sq s) * pow6 x := by
  have hcube_mul : ∀ a b : R, cube a * cube b = cube (a * b) := by
    intro a b
    unfold cube
    calc (a * a * a) * (b * b * b)
        = (a * a) * (a * (b * b * b)) := F.mul_assoc _ _ _
      _ = (a * a) * ((b * b) * (a * b)) := by
          congr 1
          rw [F.mul_comm a (b * b * b), F.mul_assoc (b * b) b a, F.mul_comm b a]
      _ = ((a * a) * (b * b)) * (a * b) := (F.mul_assoc _ _ _).symm
      _ = ((a * b) * (a * b)) * (a * b) := by
          congr 1
          rw [F.mul_assoc a a (b * b), ← F.mul_assoc a b b, F.mul_comm a b,
              F.mul_assoc b a b, ← F.mul_assoc a b (a * b), F.mul_comm a b]
  have hpow6 : ∀ t : R, pow6 t = cube (sq t) := by
    intro t
    unfold pow6 sq cube
    calc (t * t * t) * (t * t * t)
        = (t * t) * (t * (t * (t * t))) := by
          rw [F.mul_assoc (t * t) t, F.mul_assoc t t t]
      _ = (t * t) * ((t * t) * (t * t)) := by
          rw [← F.mul_assoc t t (t * t)]
      _ = (t * t) * (t * t) * (t * t) := (F.mul_assoc _ _ _).symm
  rw [hpow6 s, hpow6 x, hcube_mul, hcube_mul]
  have hsq : sq s ≤ sq x := sq_le_sq_of_nonneg hs hsx
  have h_inner : ((1 : R) + sq x) * sq s ≤ ((1 : R) + sq s) * sq x := by
    rw [right_distrib, right_distrib, F.one_mul, F.one_mul, F.mul_comm (sq s) (sq x)]
    exact add_le_add_right (sq x * sq s) hsq
  have h_nonneg : (0 : R) ≤ ((1 : R) + sq x) * sq s :=
    F.mul_nonneg _ _ (add_nonneg (le_of_lt F.zero_lt_one) (sq_nonneg x)) (sq_nonneg s)
  exact cube_le_cube_of_nonneg h_nonneg h_inner

/-- **Lemma 2 (Operator formula algebraic substitution):**
    From `H' - ((1 - p̄)/x) H = g / w` and `h = w H'` (`w ≠ 0`),
    deduce `h = g + (1 - p̄) * (w / x) * H`. -/
theorem lemma2_operator_formula_algebra (p_bar x w g H H_prime h : R)
    (hw : w ≠ 0)
    (hode : H_prime - ((1 : R) - p_bar) / x * H = g / w)
    (hh : h = w * H_prime) :
    h = g + ((1 : R) - p_bar) * (w / x) * H := by
  have hHp : H_prime = g / w + ((1 : R) - p_bar) / x * H := by
    have h1 := congrArg (fun t => t + ((1 : R) - p_bar) / x * H) hode
    simp only at h1
    rw [sub_add_cancel] at h1
    exact h1
  rw [hh, hHp, F.left_distrib, F.mul_comm w (g / w), div_mul_cancel hw]
  congr 1
  rw [div_eq_mul_inv, div_eq_mul_inv]
  calc w * (((1 : R) - p_bar) * inv x * H)
      = (w * (((1 : R) - p_bar) * inv x)) * H := (F.mul_assoc _ _ _).symm
    _ = (((1 : R) - p_bar) * (w * inv x)) * H := by
        congr 1
        rw [← F.mul_assoc w ((1 : R) - p_bar) (inv x), F.mul_comm w ((1 : R) - p_bar),
            F.mul_assoc]

/-- **Lemma 2 (Full algebraic assembly of exact norm bound):**
    Given `MellinTailInverseHypothesis R`, prove both
    `|(L_tail⁻¹ g)(x)| ≤ (1 + (1 - p̄)/(p̄ - 3/4)) ‖g‖_{C⁰}` and
    `|(L_tail⁻¹ g)(x)| ≤ (1 / (4 p̄ - 3)) ‖g‖_{C⁰}`. -/
theorem lemma2_tail_inverse_norm_bound (h : MellinTailInverseHypothesis R) :
    h.abs_Linv_g_x ≤ ((1 : R) + ((1 : R) - h.p_bar) / (h.p_bar - threeQuarters)) * h.norm_g ∧
    h.abs_Linv_g_x ≤ ((1 : R) / (four * h.p_bar - three)) * h.norm_g := by
  have hd_pos : (0 : R) < h.p_bar - threeQuarters := sub_pos_of_lt h.hp_lo
  have h1mp : (0 : R) ≤ (1 : R) - h.p_bar := le_of_lt (sub_pos_of_lt h.hp_hi)
  have h_int_le : h.power_integral_val ≤ (1 : R) / (h.p_bar - threeQuarters) := by
    rw [h.h_power_eval]
    apply div_le_div_of_nonneg_right _ hd_pos
    have h1 := add_le_add_right (1 : R) (neg_le_neg h.h_tail_ratio_nonneg)
    rw [neg_zero, F.zero_add, F.add_comm, ← sub_eq_add_neg] at h1
    exact h1
  have h_term : ((1 : R) - h.p_bar) * h.norm_g * h.power_integral_val ≤
      (((1 : R) - h.p_bar) / (h.p_bar - threeQuarters)) * h.norm_g := by
    have hmul := mul_le_mul_of_nonneg_left h_int_le (F.mul_nonneg _ _ h1mp h.hnorm_g)
    have hrhs : ((1 : R) - h.p_bar) * h.norm_g * ((1 : R) / (h.p_bar - threeQuarters)) =
        (((1 : R) - h.p_bar) / (h.p_bar - threeQuarters)) * h.norm_g := by
      rw [div_eq_mul_inv, div_eq_mul_inv, F.one_mul, F.mul_assoc, F.mul_comm h.norm_g, ← F.mul_assoc]
    rw [hrhs] at hmul
    exact hmul
  have h_main : h.abs_Linv_g_x ≤
      ((1 : R) + ((1 : R) - h.p_bar) / (h.p_bar - threeQuarters)) * h.norm_g := by
    have hsum' : h.abs_g_x + ((1 : R) - h.p_bar) * h.norm_g * h.power_integral_val ≤
        ((1 : R) + ((1 : R) - h.p_bar) / (h.p_bar - threeQuarters)) * h.norm_g := by
      rw [right_distrib, F.one_mul]
      exact add_le_add h.hg_le h_term
    exact F.le_trans _ _ _ h.h_tri_and_weight hsum'
  refine ⟨h_main, ?_⟩
  rw [← lemma2_mellin_norm_closed_form h.p_bar h.hp_lo]
  exact h_main

-- ============================================================================
-- Section 4: Lemma 3 (Nonlocal Mellin Constant & Tail-to-Tail Contraction)
-- ============================================================================

/-- **Lemma 3 (Kernel positivity):**
    For all `t > 0`, `|1 - t| < 1 + t`, establishing `|1 - t|⁻¹/² - (1 + t)⁻¹/² > 0`
    (for `t ≠ 1`). -/
theorem lemma3_kernel_positivity (t : R) (ht : (0 : R) < t) :
    abs ((1 : R) - t) < (1 : R) + t := by
  rcases F.le_total t 1 with hle | hge
  · have hnn : (0 : R) ≤ (1 : R) - t := sub_nonneg_of_le hle
    unfold abs
    rw [F.abs_of_nonneg _ hnn]
    apply lt_of_sub_pos
    have h : ((1 : R) + t) - ((1 : R) - t) = t + t := by
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg,
          F.add_assoc, ← F.add_assoc t (-1 : R) t, F.add_comm t (-1 : R),
          F.add_assoc (-1 : R) t t, ← F.add_assoc (1 : R) (-1 : R),
          F.add_neg_cancel, F.zero_add]
    rw [h]
    exact add_pos ht ht
  · have hnn : (0 : R) ≤ t - 1 := sub_nonneg_of_le hge
    have hneg : (1 : R) - t = -(t - 1) := by
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, F.add_comm]
    rw [hneg, abs_neg_eq]
    unfold abs
    rw [F.abs_of_nonneg _ hnn]
    apply lt_of_sub_pos
    have h : ((1 : R) + t) - (t - 1) = two := by
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg,
          F.add_assoc, ← F.add_assoc t (-t) 1, F.add_neg_cancel, F.zero_add]
      rfl
    rw [h]
    exact two_pos

/-- **Lemma 3 (Weight lower bound):**
    For `s ≥ 0`, `s⁶ ≤ (1 + s²)³`, the exact 8th-power form of `w(s)⁻¹ ≤ s^(-3/4)`. -/
theorem lemma3_weight_lower_bound (s : R) :
    pow6 s ≤ cube ((1 : R) + sq s) := by
  have hpow6 : pow6 s = cube (sq s) := by
    unfold pow6 sq cube
    calc (s * s * s) * (s * s * s)
        = (s * s) * (s * (s * (s * s))) := by
          rw [F.mul_assoc (s * s) s, F.mul_assoc s s s]
      _ = (s * s) * ((s * s) * (s * s)) := by
          rw [← F.mul_assoc s s (s * s)]
      _ = (s * s) * (s * s) * (s * s) := (F.mul_assoc _ _ _).symm
  rw [hpow6]
  have hle : sq s ≤ (1 : R) + sq s := by
    have h1 := add_le_add_right (sq s) (le_of_lt F.zero_lt_one)
    rw [F.zero_add] at h1
    exact h1
  exact cube_le_cube_of_nonneg (sq_nonneg s) hle

/-- **Lemma 3 (Velocity-deviation exact rational identity):**
    Given `V = c_l + u` with `c_l ≠ 0` and `V ≠ 0`,
    `c_θ / V - c_θ / c_l = -(c_θ * u) / (c_l * V)`. -/
theorem lemma3_velocity_deviation_identity (c_theta c_l V u : R)
    (hcl : c_l ≠ 0) (hV : V ≠ 0) (hVdef : V = c_l + u) :
    c_theta / V - c_theta / c_l = -(c_theta * u) / (c_l * V) := by
  have hclV : c_l * V ≠ 0 := by
    intro h0
    exact hV (mul_left_cancel hcl (by rw [h0, mul_zero]))
  apply mul_right_cancel hclV
  rw [div_mul_cancel hclV, sub_mul]
  have t1 : (c_theta / V) * (c_l * V) = c_theta * c_l := by
    rw [F.mul_comm c_l V, ← F.mul_assoc, F.mul_comm (c_theta / V) V,
        F.mul_comm V (c_theta / V), div_mul_cancel hV]
  have t2 : (c_theta / c_l) * (c_l * V) = c_theta * V := by
    rw [← F.mul_assoc, div_mul_cancel hcl]
  rw [t1, t2, hVdef, F.left_distrib]
  rw [sub_eq_add_neg, neg_add, ← F.add_assoc, F.add_neg_cancel, F.zero_add]

/-- **Lemma 3 (Nonlocal decay exponent is strictly negative):**
    For `p̄ > 3/4`, `3/4 - p̄ - 1/4 = 1/2 - p̄ < 0`, guaranteeing `x^(1/2 - p̄) ≤ X_far^(1/2 - p̄)`
    for all `x ≥ X_far > 0`. -/
theorem lemma3_nonlocal_exponent_neg (p_bar : R) (hp : threeQuarters < p_bar) :
    (threeQuarters - p_bar) - quarter = half - p_bar ∧ half - p_bar < 0 := by
  refine ⟨?_, ?_⟩
  · rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc, F.add_comm (-p_bar) (-quarter),
        ← F.add_assoc, ← sub_eq_add_neg threeQuarters quarter, threeQuarters_sub_quarter,
        ← sub_eq_add_neg]
  · have hlt : (half : R) < p_bar := lt_trans half_lt_threeQuarters hp
    have hpos : (0 : R) < p_bar - half := sub_pos_of_lt hlt
    apply lt_of_sub_pos
    have h0 : (0 : R) - (half - p_bar) = p_bar - half := by
      rw [sub_eq_add_neg, F.zero_add, sub_eq_add_neg, neg_add, neg_neg, F.add_comm]
      rfl
    rw [h0]
    exact hpos

/-- **Lemma 3 (Full algebraic assembly of `Z_1^{t2t}`):**
    Combines Lemma 2's closed-form `‖L_tail⁻¹‖ ≤ 1/(4p̄ - 3)` with the velocity-deviation
    and nonlocal perturbation bounds to prove `‖L_tail⁻¹ K_TT‖ ≤ Z_1^{t2t}`. -/
theorem lemma3_Z1_t2t_assembly (h : NonlocalMellinHypothesis R) :
    h.norm_Linv_KTT ≤
      ((1 : R) / (four * h.p_bar - three)) *
        ((four * h.c_theta * h.u_max) / (h.c_l * h.V_min) +
         h.weight_factor * ((four * h.C_hp * h.I_nl * h.M_Omega) / h.V_min) * h.X_decay) := by
  have h_Linv : h.norm_Linv ≤ (1 : R) / (four * h.p_bar - three) := by
    rw [← lemma2_mellin_norm_closed_form h.p_bar h.hp_lo]
    exact h.h_Linv_bound
  have h_rhs_nonneg : (0 : R) ≤
      (four * h.c_theta * h.u_max) / (h.c_l * h.V_min) +
      h.weight_factor * ((four * h.C_hp * h.I_nl * h.M_Omega) / h.V_min) * h.X_decay := by
    apply add_nonneg
    · exact div_nonneg (F.mul_nonneg _ _ (F.mul_nonneg _ _ (le_of_lt four_pos) h.hc_theta) h.hu_max)
        (mul_pos h.hc_l h.hV_min)
    · exact F.mul_nonneg _ _ (F.mul_nonneg _ _ h.hweight
        (div_nonneg (F.mul_nonneg _ _ (F.mul_nonneg _ _ (F.mul_nonneg _ _ (le_of_lt four_pos) h.hC_hp) h.hI_nl) h.hM_Omega)
          h.hV_min)) h.hX_decay
  have h_Linv_rhs_pos : (0 : R) < (1 : R) / (four * h.p_bar - three) := by
    rw [← lemma2_mellin_norm_closed_form h.p_bar h.hp_lo]
    exact lt_trans F.zero_lt_one (lemma2_mellin_norm_gt_one h.p_bar h.hp_lo h.hp_hi)
  have h_prod := mul_le_mul h_Linv h.h_KTT_decomp h.h_KTT_nonneg (le_of_lt h_Linv_rhs_pos)
  exact F.le_trans _ _ _ h.h_submult h_prod

-- ============================================================================
-- Section 5: Lemma 4 (Block-Triangular Preconditioner & Exact Fubini Bound)
-- ============================================================================

/-- Minimal noncommutative ring of bounded linear operators for exact block-triangular
    identities in Lemma 4. -/
class OpRing (Op : Type) where
  zero : Op
  one : Op
  add : Op → Op → Op
  neg : Op → Op
  mul : Op → Op → Op
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_neg_cancel : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  mul_one : ∀ a, mul a one = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)
  mul_neg : ∀ a b, mul a (neg b) = neg (mul a b)
  neg_mul : ∀ a b, mul (neg a) b = neg (mul a b)

/-- **Lemma 4 (Block-triangular `(T, F)` identity):**
    In any noncommutative operator ring,
    `(I - A · DF)_{TF} = 0 - ((-L⁻¹ J_TF A_FF) J_FF + L⁻¹ J_TF) = -(L⁻¹ J_TF (I - A_FF J_FF))`
    (hence `‖(I - A · DF)_{TF}‖ = ‖L⁻¹ J_TF (I - A_FF J_FF)‖ ≤ ‖L⁻¹ J_TF‖ · Z₀`). -/
theorem lemma4_block_triangular_TF {Op : Type} [O : OpRing Op]
    (Linv JTF AFF JFF : Op) :
    O.add O.zero (O.neg (O.add (O.mul (O.mul (O.mul (O.neg Linv) JTF) AFF) JFF) (O.mul Linv JTF))) =
      O.neg (O.mul (O.mul Linv JTF) (O.add O.one (O.neg (O.mul AFF JFF)))) := by
  rw [O.zero_add, O.left_distrib, O.mul_one, O.mul_neg, ← O.mul_assoc (O.mul Linv JTF) AFF JFF,
      O.neg_mul, O.neg_mul, O.neg_mul, O.add_comm]

/-- **Lemma 4 (Block-triangular `(T, T)` identity):**
    In any noncommutative operator ring with `L⁻¹ · L = I`,
    `(I - A · DF)_{TT} = I - ((-L⁻¹ J_TF A_FF) J_FT + L⁻¹ (L + K_TT))
                       = -(L⁻¹ K_TT) + L⁻¹ J_TF A_FF J_FT`. -/
theorem lemma4_block_triangular_TT {Op : Type} [O : OpRing Op]
    (Linv L JTF AFF JFT KTT : Op) (hLinvL : O.mul Linv L = O.one) :
    O.add O.one (O.neg (O.add (O.mul (O.mul (O.mul (O.neg Linv) JTF) AFF) JFT)
                              (O.mul Linv (O.add L KTT)))) =
      O.add (O.neg (O.mul Linv KTT)) (O.mul (O.mul (O.mul Linv JTF) AFF) JFT) := by
  have hneg_add : ∀ x y : Op, O.neg (O.add x y) = O.add (O.neg x) (O.neg y) := by
    intro x y
    have hsum : O.add (O.add x y) (O.add (O.neg x) (O.neg y)) = O.zero := by
      calc O.add (O.add x y) (O.add (O.neg x) (O.neg y))
          = O.add x (O.add y (O.add (O.neg y) (O.neg x))) := by
            rw [O.add_assoc, O.add_comm (O.neg x) (O.neg y)]
        _ = O.add x (O.add (O.add y (O.neg y)) (O.neg x)) := by
            rw [← O.add_assoc y (O.neg y) (O.neg x)]
        _ = O.add x (O.add O.zero (O.neg x)) := by rw [O.add_neg_cancel]
        _ = O.add x (O.neg x) := by rw [O.zero_add]
        _ = O.zero := O.add_neg_cancel x
    have h1 := congrArg (fun z => O.add (O.neg (O.add x y)) z) hsum
    simp only at h1
    rw [← O.add_assoc, O.add_comm (O.neg (O.add x y)) (O.add x y), O.add_neg_cancel,
        O.zero_add, O.add_comm _ O.zero, O.zero_add] at h1
    exact h1.symm
  have hneg_neg : ∀ x : Op, O.neg (O.neg x) = x := by
    intro x
    have h1 := congrArg (fun z => O.add x z) (O.add_neg_cancel (O.neg x))
    simp only at h1
    rw [← O.add_assoc, O.add_neg_cancel, O.zero_add, O.add_comm x O.zero, O.zero_add] at h1
    exact h1
  rw [O.left_distrib, hLinvL, hneg_add, hneg_add, O.neg_mul, O.neg_mul, O.neg_mul, hneg_neg]
  let P := O.mul (O.mul (O.mul Linv JTF) AFF) JFT
  let Q := O.neg (O.mul Linv KTT)
  calc O.add O.one (O.add P (O.add (O.neg O.one) Q))
      = O.add O.one (O.add (O.neg O.one) (O.add P Q)) := by
          rw [← O.add_assoc P (O.neg O.one) Q, O.add_comm P (O.neg O.one), O.add_assoc]
    _ = O.add (O.add O.one (O.neg O.one)) (O.add P Q) := (O.add_assoc _ _ _).symm
    _ = O.add O.zero (O.add P Q) := by rw [O.add_neg_cancel]
    _ = O.add P Q := O.zero_add _
    _ = O.add Q P := O.add_comm _ _

/-- **Lemma 4 (Exact Fubini rationalization):**
    Given `a² = s + x`, `b² = s - x`, and `a + b ≠ 0`,
    `2 (a - b) = (4 x) / (a + b)`. -/
theorem lemma4_fubini_rationalization (s x a b : R)
    (ha : sq a = s + x) (hb : sq b = s - x) (hab : a + b ≠ 0) :
    two * (a - b) = (four * x) / (a + b) := by
  apply mul_right_cancel hab
  rw [div_mul_cancel hab, F.mul_assoc]
  have hdiff : (a - b) * (a + b) = two * x := by
    have h1 : (a - b) * (a + b) = sq a - sq b := by
      unfold sq
      rw [sub_mul, F.left_distrib, F.left_distrib, F.mul_comm b a]
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, F.add_assoc,
          ← F.add_assoc (a * b) (-(a * b)), F.add_neg_cancel, F.zero_add]
    rw [h1, ha, hb]
    rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg,
        F.add_assoc, ← F.add_assoc x (-s) x, F.add_comm x (-s),
        F.add_assoc (-s) x x, ← F.add_assoc s (-s), F.add_neg_cancel, F.zero_add]
    unfold two
    rw [right_distrib, F.one_mul]
  rw [hdiff, ← F.mul_assoc]
  have h22 : (two : R) * two = four := by
    unfold four two
    rw [F.left_distrib, mul_one]
  rw [h22]

/-- **Lemma 4 (Purely algebraic lower bound `R(ρ) ≥ 0`):**
    For `ρ ∈ [0, 1]`, `a > 0`, `b ≥ 0`, `a² = 1 + ρ`, `b² = 1 - ρ`,
    setting `u = a + b`, we have `0 ≤ 1/u - 1/2`. -/
theorem lemma4_remainder_R_nonneg (rho a b : R)
    (ha_pos : (0 : R) < a) (hb_nn : (0 : R) ≤ b)
    (ha : sq a = 1 + rho) (hb : sq b = 1 - rho) :
    (0 : R) ≤ (1 : R) / (a + b) - half := by
  have hu_pos : (0 : R) < a + b := lt_of_lt_of_le ha_pos (by
    have h1 := F.add_le_add_left 0 b a hb_nn
    rw [add_zero] at h1
    exact h1)
  -- Show u ≤ 2 via u² = 2 + 2ab ≤ 4 (since (ab)² = 1 - ρ² ≤ 1 => ab ≤ 1)
  have hc_nn : (0 : R) ≤ a * b := F.mul_nonneg a b (le_of_lt ha_pos) hb_nn
  have hc_sq : sq (a * b) = 1 - sq rho := by
    unfold sq
    unfold sq at ha hb
    calc (a * b) * (a * b)
        = (a * a) * (b * b) := by
          rw [F.mul_assoc, ← F.mul_assoc b a b, F.mul_comm b a, F.mul_assoc a b b, ← F.mul_assoc]
      _ = (1 + rho) * (1 - rho) := by rw [ha, hb]
      _ = 1 - rho * rho := by
          rw [right_distrib, mul_sub, mul_sub, F.one_mul, mul_one, F.one_mul rho]
          rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc, ← F.add_assoc (-rho) rho,
              neg_add_cancel, F.zero_add]
          rfl
  have hc_sq_le : sq (a * b) ≤ sq (1 : R) := by
    rw [hc_sq]
    unfold sq
    rw [F.one_mul]
    have h1 := add_le_add_right (1 : R) (neg_le_neg (sq_nonneg rho))
    rw [neg_zero, F.zero_add, F.add_comm, ← sub_eq_add_neg] at h1
    exact h1
  have hc_le1 : a * b ≤ 1 := le_of_sq_le_sq_pos hc_nn F.zero_lt_one hc_sq_le
  have hu_sq : sq (a + b) = two + two * (a * b) := by
    unfold sq
    rw [right_distrib, F.left_distrib, F.left_distrib, F.mul_comm b a]
    have hab2 : a * b + a * b = two * (a * b) := by
      unfold two
      rw [right_distrib, F.one_mul]
    have ha' : a * a = 1 + rho := ha
    have hb' : b * b = 1 - rho := hb
    calc (a * a + a * b) + (a * b + b * b)
        = (a * a + b * b) + (a * b + a * b) := by
          rw [F.add_assoc, ← F.add_assoc (a * b) (a * b) (b * b),
              F.add_comm (a * b + a * b) (b * b), ← F.add_assoc]
      _ = ((1 + rho) + (1 - rho)) + two * (a * b) := by rw [ha', hb', hab2]
      _ = two + two * (a * b) := by
          congr 1
          rw [sub_eq_add_neg, F.add_assoc, ← F.add_assoc rho 1 (-rho),
              F.add_comm rho 1, F.add_assoc 1 rho (-rho), F.add_neg_cancel, add_zero]
          rfl
  have hu_sq_le : sq (a + b) ≤ sq (two : R) := by
    rw [hu_sq]
    have h2sq : sq (two : R) = two + two * 1 := by
      unfold sq
      rw [mul_one]
      unfold two
      rw [F.left_distrib, mul_one]
    rw [h2sq]
    exact F.add_le_add_left _ _ two (mul_le_mul_of_nonneg_left hc_le1 (le_of_lt two_pos))
  have hu_le2 : a + b ≤ two := le_of_sq_le_sq_pos (le_of_lt hu_pos) two_pos hu_sq_le
  have hinv : half ≤ (1 : R) / (a + b) := by
    unfold half
    exact div_le_div_of_nonneg_left (le_of_lt F.zero_lt_one) hu_pos hu_le2
  exact sub_nonneg_of_le hinv

/-- **Lemma 4 (Purely algebraic upper bound `R(ρ) ≤ ((√2 - 1)/2) ρ²`):**
    For `ρ ∈ [0, 1]`, `a > 0`, `b ≥ 0`, `a² = 1 + ρ`, `b² = 1 - ρ`, `s2 > 0`, `s2² = 2`,
    prove `1/(a + b) - 1/2 ≤ ((s2 - 1)/2) * ρ²` with ZERO calculus! -/
theorem lemma4_remainder_R_upper (rho a b s2 : R)
    (ha_pos : (0 : R) < a) (hb_nn : (0 : R) ≤ b)
    (ha : sq a = 1 + rho) (hb : sq b = 1 - rho)
    (hs2_pos : (0 : R) < s2) (hs2 : sq s2 = two) :
    (1 : R) / (a + b) - half ≤ ((s2 - 1) / two) * sq rho := by
  let u := a + b
  let c := a * b
  have hu_pos : (0 : R) < u := lt_of_lt_of_le ha_pos (by
    have h1 := F.add_le_add_left 0 b a hb_nn
    rw [add_zero] at h1
    exact h1)
  have hc_nn : (0 : R) ≤ c := F.mul_nonneg a b (le_of_lt ha_pos) hb_nn
  have hc_sq : sq c = 1 - sq rho := by
    unfold sq
    unfold sq at ha hb
    calc (a * b) * (a * b)
        = (a * a) * (b * b) := by
          rw [F.mul_assoc, ← F.mul_assoc b a b, F.mul_comm b a, F.mul_assoc a b b, ← F.mul_assoc]
      _ = (1 + rho) * (1 - rho) := by rw [ha, hb]
      _ = 1 - rho * rho := by
          rw [right_distrib, mul_sub, mul_sub, F.one_mul, mul_one, F.one_mul rho]
          rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc, ← F.add_assoc (-rho) rho,
              neg_add_cancel, F.zero_add]
          rfl
  have hu_sq : sq u = two + two * c := by
    unfold sq
    rw [right_distrib, F.left_distrib, F.left_distrib, F.mul_comm b a]
    have hab2 : a * b + a * b = two * c := by
      unfold two
      rw [right_distrib, F.one_mul]
    have ha' : a * a = 1 + rho := ha
    have hb' : b * b = 1 - rho := hb
    calc (a * a + a * b) + (a * b + b * b)
        = (a * a + b * b) + (a * b + a * b) := by
          rw [F.add_assoc, ← F.add_assoc (a * b) (a * b) (b * b),
              F.add_comm (a * b + a * b) (b * b), ← F.add_assoc]
      _ = ((1 + rho) + (1 - rho)) + two * c := by rw [ha', hb', hab2]
      _ = two + two * c := by
          congr 1
          rw [sub_eq_add_neg, F.add_assoc, ← F.add_assoc rho 1 (-rho),
              F.add_comm rho 1, F.add_assoc 1 rho (-rho), F.add_neg_cancel, add_zero]
          rfl
  -- Step 1: s2 ≤ u since s2² = 2 ≤ 2 + 2c = u²
  have hs2_le_u : s2 ≤ u := by
    apply le_of_sq_le_sq_pos (le_of_lt hs2_pos) hu_pos
    rw [hs2, hu_sq]
    have h1 := F.add_le_add_left 0 (two * c) two (F.mul_nonneg two c (le_of_lt two_pos) hc_nn)
    rw [add_zero] at h1
    exact h1
  -- Step 2: Key exact identity: (1/u - 1/2) * (u * (2 + u) * (1 + c)) = ρ²
  have hden_pos : (0 : R) < u * (two + u) * (1 + c) :=
    mul_pos (mul_pos hu_pos (add_pos two_pos hu_pos))
      (lt_of_lt_of_le F.zero_lt_one (by
        have h1 := F.add_le_add_left 0 c 1 hc_nn
        rw [add_zero] at h1
        exact h1))
  have hR_ident : ((1 : R) / u - half) * (u * (two + u) * (1 + c)) = sq rho := by
    have h1 : ((1 : R) / u - half) * (two * u) = two - u := by
      rw [sub_mul]
      have t1 : ((1 : R) / u) * (two * u) = two := by
        rw [F.mul_comm two u, ← F.mul_assoc, div_mul_cancel (ne_of_gt hu_pos), F.one_mul]
      have t2 : half * (two * u) = u := by
        rw [← F.mul_assoc, half_mul_two, F.one_mul]
      rw [t1, t2]
    have h2 : (two - u) * (two + u) = two * (1 - c) := by
      have hd : (two - u) * (two + u) = sq (two : R) - sq u := by
        unfold sq
        rw [sub_mul, F.left_distrib two two u, F.left_distrib u two u, F.mul_comm u two]
        rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, F.add_assoc,
            ← F.add_assoc (two * u) (-(two * u)), F.add_neg_cancel, F.zero_add]
      rw [hd, hu_sq]
      have h4 : sq (two : R) = two + two := by
        unfold sq two
        rw [F.left_distrib, mul_one]
      rw [h4, mul_sub, mul_one]
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, F.add_assoc,
          ← F.add_assoc two (-two), F.add_neg_cancel, F.zero_add]
    have h3 : (1 - c) * (1 + c) = sq rho := by
      have hd : (1 - c) * (1 + c) = sq (1 : R) - sq c := by
        unfold sq
        rw [sub_mul, F.left_distrib (1 : R) 1 c, F.left_distrib c 1 c, F.mul_comm c 1]
        rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, F.add_assoc,
            ← F.add_assoc ((1 : R) * c) (-((1 : R) * c)), F.add_neg_cancel, F.zero_add]
      rw [hd, hc_sq]
      unfold sq
      rw [F.one_mul, sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg,
          ← F.add_assoc, F.add_neg_cancel, F.zero_add]
    -- Multiply both sides by 2
    apply mul_left_cancel (ne_of_gt two_pos)
    calc two * (((1 : R) / u - half) * (u * (two + u) * (1 + c)))
        = (((1 : R) / u - half) * (two * u)) * (two + u) * (1 + c) := by
          rw [← F.mul_assoc two ((1 : R) / u - half), F.mul_comm two ((1 : R) / u - half),
              F.mul_assoc ((1 : R) / u - half) two,
              ← F.mul_assoc two (u * (two + u)) (1 + c),
              ← F.mul_assoc two u (two + u),
              ← F.mul_assoc ((1 : R) / u - half) (two * u * (two + u)) (1 + c),
              ← F.mul_assoc ((1 : R) / u - half) (two * u) (two + u)]
      _ = ((two - u) * (two + u)) * (1 + c) := by rw [h1]
      _ = (two * (1 - c)) * (1 + c) := by rw [h2]
      _ = two * ((1 - c) * (1 + c)) := F.mul_assoc _ _ _
      _ = two * sq rho := by rw [h3]
  -- Step 3: Lower bound on denominator: s2 * (2 + s2) ≤ u * (2 + u) * (1 + c)
  have hs2_den_le : s2 * (two + s2) ≤ u * (two + u) * (1 + c) := by
    have h2u : two + s2 ≤ two + u := F.add_le_add_left s2 u two hs2_le_u
    have hmul1 : s2 * (two + s2) ≤ u * (two + u) :=
      mul_le_mul hs2_le_u h2u (le_of_lt (add_pos two_pos hs2_pos)) (le_of_lt hu_pos)
    have h1c : (1 : R) ≤ 1 + c := by
      have h1 := F.add_le_add_left 0 c 1 hc_nn
      rw [add_zero] at h1
      exact h1
    have hmul2 : u * (two + u) * 1 ≤ u * (two + u) * (1 + c) :=
      mul_le_mul_of_nonneg_left h1c (le_of_lt (mul_pos hu_pos (add_pos two_pos hu_pos)))
    rw [mul_one] at hmul2
    exact F.le_trans _ _ _ hmul1 hmul2
  -- Step 4: Exact reciprocal: (s2 * (2 + s2)) * ((s2 - 1) / 2) = 1
  have hrecip : (s2 * (two + s2)) * ((s2 - 1) / two) = 1 := by
    have h1 : (s2 * (two + s2)) * (s2 - 1) = two := by
      unfold sq at hs2
      rw [F.left_distrib, hs2]
      -- (s2 * 2 + 2) * (s2 - 1) = 2 * (s2 + 1) * (s2 - 1) = 2 * (s2² - 1) = 2
      have hf : s2 * two + two = two * (s2 + 1) := by
        rw [F.left_distrib, mul_one, F.mul_comm s2 two]
      rw [hf, F.mul_assoc]
      have hd : (s2 + 1) * (s2 - 1) = 1 := by
        rw [right_distrib, mul_sub, mul_sub, F.one_mul, mul_one, F.one_mul (1 : R)]
        have hs2' : s2 * s2 = two := hs2
        rw [hs2']
        rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc, ← F.add_assoc (-s2) s2,
            neg_add_cancel, F.zero_add]
        unfold two
        rw [F.add_assoc, F.add_neg_cancel, add_zero]
      rw [hd, mul_one]
    rw [div_eq_mul_inv, ← F.mul_assoc, h1, F.mul_inv_cancel two (ne_of_gt two_pos)]
  -- Step 5: Combine!
  have hs2_den_pos : (0 : R) < s2 * (two + s2) := mul_pos hs2_pos (add_pos two_pos hs2_pos)
  have hinv_le : inv (u * (two + u) * (1 + c)) ≤ inv (s2 * (two + s2)) :=
    inv_le_inv_of_le hs2_den_pos hs2_den_le
  have hinv_eq : inv (s2 * (two + s2)) = (s2 - 1) / two := by
    apply mul_left_cancel (ne_of_gt hs2_den_pos)
    rw [F.mul_inv_cancel _ (ne_of_gt hs2_den_pos), hrecip]
  have hR_eq : (1 : R) / u - half = sq rho * inv (u * (two + u) * (1 + c)) := by
    apply mul_right_cancel (ne_of_gt hden_pos)
    rw [hR_ident, F.mul_assoc, inv_mul_cancel (ne_of_gt hden_pos), mul_one]
  rw [hR_eq, F.mul_comm ((s2 - 1) / two) (sq rho), ← hinv_eq]
  exact mul_le_mul_of_nonneg_left hinv_le (sq_nonneg rho)

/-- **Lemma 4 (Weighted tail-norm assembly):**
    `Z_1^{tail} ≤ ‖A_FF J_FT‖ / w_tail + Z_1^{t2t} + ‖L_tail⁻¹ J_TF‖ · ‖A_FF J_FT‖`. -/
theorem lemma4_weighted_tail_norm_assembly (h : FubiniCouplingHypothesis R) :
    h.Z1_tail ≤ h.norm_A_JFT / h.w_tail + (h.Z1_t2t + h.norm_Linv_JTF * h.norm_A_JFT) :=
  F.le_trans _ _ _ h.h_sum (add_le_add h.h_FT h.h_TT)

-- ============================================================================
-- Section 6: Lemma 5 (All-k Finite-Panel High-Frequency Bounds)
-- ============================================================================

/-- **Lemma 5 (IBP denominator positivity):**
    For every mode `k ≥ 3` (in particular all `k ≥ N_m + 1 ≥ 23`), every Chebyshev IBP
    denominator `k - 1`, `k² - 1`, `k² - 4`, `4k² - 1` is strictly positive. -/
theorem lemma5_panel_denoms_pos (k : Nat) (hk : 3 ≤ k) :
    0 < k - 1 ∧ 0 < k * k - 1 ∧ 0 < k * k - 4 ∧ 0 < 4 * k * k - 1 := by
  have hkk : 9 ≤ k * k := Nat.mul_le_mul hk hk
  have h4kk : 36 ≤ 4 * k * k := by
    rw [Nat.mul_assoc]
    exact Nat.mul_le_mul_left 4 hkk
  exact ⟨Nat.sub_pos_of_lt (Nat.lt_of_lt_of_le (by decide : 1 < 3) hk),
         Nat.sub_pos_of_lt (Nat.lt_of_lt_of_le (by decide : 1 < 9) hkk),
         Nat.sub_pos_of_lt (Nat.lt_of_lt_of_le (by decide : 4 < 9) hkk),
         Nat.sub_pos_of_lt (Nat.lt_of_lt_of_le (by decide : 1 < 36) h4kk)⟩

/-- **Lemma 5 (Panel 0 IBP bound monotonicity):**
    If the Chebyshev IBP envelope is bounded by `B_env`, then `|U'[Θ[ẽ_{0,k}]](0)| ≤ B_env`. -/
theorem lemma5_panel0_ibp_bound (h : ChebyshevIBPHypothesis R) (B_env : R)
    (hB : four * h.c0 * (two * h.sqrt_x1 / h.k_sq_plus_1 +
          four * h.sqrt_x1 / (h.four_k_sq_m1 * h.k_sq_plus_1)) ≤ B_env) :
    h.abs_Uprime_0 ≤ B_env :=
  F.le_trans _ _ _ h.h_ibp_panel0 hB

-- ============================================================================
-- Section 7: Lemma 6 (Radii-Polynomial / Rational-Map Majorant `S(r) < 1`)
-- ============================================================================

/-- **Lemma 6 (Exact denominator Taylor expansion):**
    For `V ≠ 0` and `V + dV ≠ 0`,
    `1 / (V + dV) = 1 / V - dV / V² + dV² / (V² (V + dV))`. -/
theorem lemma6_denominator_taylor_identity (V dV : R)
    (hV : V ≠ 0) (hVdV : V + dV ≠ 0) :
    (1 : R) / (V + dV) = (1 : R) / V - dV / sq V + sq dV / (sq V * (V + dV)) := by
  have hV2 : sq V ≠ 0 := by
    intro h0
    exact hV (mul_right_cancel hV (by unfold sq at h0; rw [h0, zero_mul]))
  have hD : sq V * (V + dV) ≠ 0 := by
    intro h0
    exact hVdV (mul_left_cancel hV2 (by rw [h0, mul_zero]))
  apply mul_right_cancel hD
  have hL : ((1 : R) / (V + dV)) * (sq V * (V + dV)) = sq V := by
    rw [F.mul_comm (sq V) (V + dV), ← F.mul_assoc, div_mul_cancel hVdV, F.one_mul]
  have hR1 : ((1 : R) / V) * (sq V * (V + dV)) = V * (V + dV) := by
    unfold sq
    rw [F.mul_assoc V V (V + dV), ← F.mul_assoc ((1 : R) / V) V (V * (V + dV)),
        div_mul_cancel hV, F.one_mul]
  have hR2 : (dV / sq V) * (sq V * (V + dV)) = dV * (V + dV) := by
    rw [← F.mul_assoc, div_mul_cancel hV2]
  have hR3 : (sq dV / (sq V * (V + dV))) * (sq V * (V + dV)) = sq dV :=
    div_mul_cancel hD
  rw [hL, right_distrib, sub_mul, hR1, hR2, hR3]
  -- Now prove: V*(V + dV) - dV*(V + dV) + dV² = V²
  rw [F.left_distrib, F.left_distrib, F.mul_comm dV V]
  unfold sq
  symm
  rw [sub_eq_add_neg, neg_add, F.add_assoc (V * V + V * dV) (-(V * dV) + -(dV * dV)) (dV * dV),
      F.add_assoc (-(V * dV)) (-(dV * dV)) (dV * dV), neg_add_cancel, add_zero,
      F.add_assoc (V * V) (V * dV) (-(V * dV)), F.add_neg_cancel, add_zero]

/-- **Lemma 6 (Positivity of perturbed denominator under `κ r < 1`):**
    If `V > 0`, `|dV| ≤ κ r V`, and `κ r < 1`, then `0 < (1 - κ r) V ≤ V + dV`. -/
theorem lemma6_denominator_lower_bound (V dV kappa r : R)
    (hV : (0 : R) < V) (hdV : abs dV ≤ kappa * r * V) (hkr : kappa * r < 1) :
    (0 : R) < ((1 : R) - kappa * r) * V ∧ ((1 : R) - kappa * r) * V ≤ V + dV := by
  refine ⟨mul_pos (sub_pos_of_lt hkr) hV, ?_⟩
  rw [F.abs_le_iff] at hdV
  have h1 := F.add_le_add_left (-(kappa * r * V)) dV V hdV.1
  have h2 : V + -(kappa * r * V) = ((1 : R) - kappa * r) * V := by
    rw [sub_mul, F.one_mul, sub_eq_add_neg]
  rw [h2] at h1
  exact h1

/-- **Lemma 6 (Exact algebraic rewrite of rational majorant):**
    For `κ ≠ 0` and `1 - κ r ≠ 0`,
    `r (2 - κ r) / (1 - κ r)² = (1 / (1 - κ r)² - 1) / κ`. -/
theorem lemma6_majorant_rational_rewrite (kappa r : R)
    (hk : kappa ≠ 0) (hu : (1 : R) - kappa * r ≠ 0) :
    (r * (two - kappa * r)) / sq ((1 : R) - kappa * r) =
      (sq (inv ((1 : R) - kappa * r)) - 1) / kappa := by
  let u := (1 : R) - kappa * r
  have hu2 : sq u ≠ 0 := by
    intro h0
    exact hu (mul_right_cancel hu (by unfold sq at h0; rw [h0, zero_mul]))
  have hkr : kappa * r = 1 - u := by
    apply add_right_cancel (c := u)
    rw [sub_add_cancel, F.add_comm, sub_add_cancel]
  have h2kr : two - kappa * r = 1 + u := by
    rw [hkr]
    unfold two
    rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, F.add_assoc,
        ← F.add_assoc (1 : R) (-1 : R) u, F.add_neg_cancel, F.zero_add]
  -- Multiply both sides by `kappa * sq u`
  have hD : kappa * sq u ≠ 0 := by
    intro h0
    exact hu2 (mul_left_cancel hk (by rw [h0, mul_zero]))
  apply mul_right_cancel hD
  have hL : ((r * (two - kappa * r)) / sq u) * (kappa * sq u) = (1 - u) * (1 + u) := by
    rw [F.mul_comm kappa (sq u), ← F.mul_assoc, div_mul_cancel hu2,
        F.mul_comm _ kappa, ← F.mul_assoc, h2kr, hkr]
  have hR : ((sq (inv u) - 1) / kappa) * (kappa * sq u) = 1 - sq u := by
    rw [← F.mul_assoc, div_mul_cancel hk, sub_mul, F.one_mul]
    have hinv2 : sq (inv u) * sq u = 1 := by
      unfold sq
      calc (inv u * inv u) * (u * u)
          = (inv u * u) * (inv u * u) := by
            rw [F.mul_assoc, ← F.mul_assoc (inv u) u u, F.mul_comm (inv u) u,
                F.mul_assoc u (inv u) u, F.mul_comm u (inv u), ← F.mul_assoc]
        _ = 1 * 1 := by rw [inv_mul_cancel hu]
        _ = 1 := F.one_mul 1
    rw [hinv2]
  rw [hL, hR]
  unfold sq
  rw [sub_mul, F.left_distrib (1 : R) 1 u, F.left_distrib u 1 u, F.one_mul, mul_one, F.one_mul u]
  rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, F.add_assoc,
      ← F.add_assoc u (-u), F.add_neg_cancel, F.zero_add]

/-- Self-mapping majorant `S(r) = Y/r + Z + B r (2 - κ r) / (1 - κ r)²`. -/
def S_maj (h : RadiiContractionHypothesis R) (r : R) : R :=
  h.Y / r + (h.Z + h.B * ((r * (two - h.kappa * r)) / sq ((1 : R) - h.kappa * r)))

/-- **Lemma 6 (Purely algebraic convexity of `S(r)` on `[r_lo, r_hi]`):**
    Zero derivatives, zero calculus! Uses `convex_inv` and `convex_inv_sq` via
    `lemma6_majorant_rational_rewrite`. -/
theorem lemma6_S_convex (h : RadiiContractionHypothesis R) (t : R)
    (ht0 : (0 : R) ≤ t) (ht1 : t ≤ 1) :
    S_maj h (((1 : R) - t) * h.r_lo + t * h.r_hi) ≤
      ((1 : R) - t) * S_maj h h.r_lo + t * S_maj h h.r_hi := by
  let r := ((1 : R) - t) * h.r_lo + t * h.r_hi
  have h1mt : (0 : R) ≤ (1 : R) - t := sub_nonneg_of_le ht1
  have hr_hi_pos : (0 : R) < h.r_hi := lt_of_lt_of_le h.hr_lo_pos h.hr_ord
  have hr_le_hi : r ≤ h.r_hi := by
    have hhi_eq : h.r_hi = ((1 : R) - t) * h.r_hi + t * h.r_hi := by
      rw [← right_distrib, sub_add_cancel, F.one_mul]
    rw [hhi_eq]
    exact add_le_add_right _ (mul_le_mul_of_nonneg_left h.hr_ord h1mt)
  have hkr_lo : h.kappa * h.r_lo < 1 :=
    lt_of_le_of_lt (mul_le_mul_of_nonneg_left h.hr_ord (le_of_lt h.hkappa)) h.hkr_hi
  have hkr_r : h.kappa * r < 1 :=
    lt_of_le_of_lt (mul_le_mul_of_nonneg_left hr_le_hi (le_of_lt h.hkappa)) h.hkr_hi
  have hu_lo : (0 : R) < (1 : R) - h.kappa * h.r_lo := sub_pos_of_lt hkr_lo
  have hu_hi : (0 : R) < (1 : R) - h.kappa * h.r_hi := sub_pos_of_lt h.hkr_hi
  have hu_r : (0 : R) < (1 : R) - h.kappa * r := sub_pos_of_lt hkr_r
  -- Affine preservation: 1 - κ r = (1 - t)(1 - κ r_lo) + t(1 - κ r_hi)
  have hu_aff : (1 : R) - h.kappa * r =
      ((1 : R) - t) * ((1 : R) - h.kappa * h.r_lo) + t * ((1 : R) - h.kappa * h.r_hi) := by
    rw [mul_sub, mul_sub, mul_one, mul_one]
    rw [F.left_distrib h.kappa]
    have t1 : h.kappa * (((1 : R) - t) * h.r_lo) = ((1 : R) - t) * (h.kappa * h.r_lo) := by
      rw [← F.mul_assoc, F.mul_comm h.kappa (1 - t), F.mul_assoc]
    have t2 : h.kappa * (t * h.r_hi) = t * (h.kappa * h.r_hi) := by
      rw [← F.mul_assoc, F.mul_comm h.kappa t, F.mul_assoc]
    rw [t1, t2]
    have h1t : (1 : R) = ((1 : R) - t) + t := (sub_add_cancel 1 t).symm
    calc (1 : R) - (((1 : R) - t) * (h.kappa * h.r_lo) + t * (h.kappa * h.r_hi))
        = (((1 : R) - t) + t) + (-(((1 : R) - t) * (h.kappa * h.r_lo)) + -(t * (h.kappa * h.r_hi))) := by
          rw [sub_eq_add_neg, neg_add, ← h1t]
      _ = (((1 : R) - t) - ((1 : R) - t) * (h.kappa * h.r_lo)) + (t - t * (h.kappa * h.r_hi)) := by
          let A := (1 : R) - t
          let B := t
          let C := -(A * (h.kappa * h.r_lo))
          let D := -(B * (h.kappa * h.r_hi))
          rw [sub_eq_add_neg, sub_eq_add_neg]
          calc (A + B) + (C + D)
              = A + (B + (C + D)) := F.add_assoc _ _ _
            _ = A + ((C + B) + D) := by rw [← F.add_assoc B C D, F.add_comm B C]
            _ = A + (C + (B + D)) := by rw [F.add_assoc C B D]
            _ = (A + C) + (B + D) := (F.add_assoc _ _ _).symm
  -- Convexity of Y/r
  have hY_conv : h.Y / r ≤ ((1 : R) - t) * (h.Y / h.r_lo) + t * (h.Y / h.r_hi) := by
    have hinv := convex_inv h.r_lo h.r_hi t h.hr_lo_pos hr_hi_pos ht0 ht1
    have hmul := mul_le_mul_of_nonneg_left hinv h.hY
    rw [F.left_distrib] at hmul
    rw [div_eq_mul_inv, div_eq_mul_inv, div_eq_mul_inv]
    have p1 : h.Y * (((1 : R) - t) * inv h.r_lo) = ((1 : R) - t) * (h.Y * inv h.r_lo) := by
      rw [← F.mul_assoc, F.mul_comm h.Y (1 - t), F.mul_assoc]
    have p2 : h.Y * (t * inv h.r_hi) = t * (h.Y * inv h.r_hi) := by
      rw [← F.mul_assoc, F.mul_comm h.Y t, F.mul_assoc]
    rw [p1, p2] at hmul
    exact hmul
  -- Convexity of B * (1/(1-κr)² - 1) / κ
  have hB_conv :
      h.B * ((r * (two - h.kappa * r)) / sq ((1 : R) - h.kappa * r)) ≤
      ((1 : R) - t) * (h.B * ((h.r_lo * (two - h.kappa * h.r_lo)) / sq ((1 : R) - h.kappa * h.r_lo))) +
      t * (h.B * ((h.r_hi * (two - h.kappa * h.r_hi)) / sq ((1 : R) - h.kappa * h.r_hi))) := by
    rw [lemma6_majorant_rational_rewrite h.kappa r (ne_of_gt h.hkappa) (ne_of_gt hu_r),
        lemma6_majorant_rational_rewrite h.kappa h.r_lo (ne_of_gt h.hkappa) (ne_of_gt hu_lo),
        lemma6_majorant_rational_rewrite h.kappa h.r_hi (ne_of_gt h.hkappa) (ne_of_gt hu_hi)]
    have hinv2 := convex_inv_sq ((1 : R) - h.kappa * h.r_lo) ((1 : R) - h.kappa * h.r_hi) t
      hu_lo hu_hi ht0 ht1
    rw [← hu_aff] at hinv2
    have hsub : sq (inv ((1 : R) - h.kappa * r)) - 1 ≤
        ((1 : R) - t) * (sq (inv ((1 : R) - h.kappa * h.r_lo)) - 1) +
        t * (sq (inv ((1 : R) - h.kappa * h.r_hi)) - 1) := by
      have h1 := add_le_add_right (-1 : R) hinv2
      rw [mul_sub, mul_sub, mul_one, mul_one]
      have h1t : (-1 : R) = -((1 : R) - t) + -t := by
        rw [← neg_add, sub_add_cancel]
      rw [sub_eq_add_neg, h1t] at h1
      let X := ((1 : R) - t) * sq (inv ((1 : R) - h.kappa * h.r_lo))
      let Y := t * sq (inv ((1 : R) - h.kappa * h.r_hi))
      let P := -((1 : R) - t)
      let Q := -t
      have hre : (X + Y) + (P + Q) = (X + P) + (Y + Q) := by
        calc (X + Y) + (P + Q)
            = X + (Y + (P + Q)) := F.add_assoc _ _ _
          _ = X + ((P + Y) + Q) := by rw [← F.add_assoc Y P Q, F.add_comm Y P]
          _ = X + (P + (Y + Q)) := by rw [F.add_assoc P Y Q]
          _ = (X + P) + (Y + Q) := (F.add_assoc _ _ _).symm
      rw [hre, ← h1t, ← sub_eq_add_neg] at h1
      exact h1
    have hBk_nn : (0 : R) ≤ h.B / h.kappa := div_nonneg h.hB h.hkappa
    have hmul := mul_le_mul_of_nonneg_left hsub hBk_nn
    rw [F.left_distrib (h.B / h.kappa)] at hmul
    have hrew : ∀ w : R, h.B * (w / h.kappa) = (h.B / h.kappa) * w := by
      intro w
      rw [div_eq_mul_inv, div_eq_mul_inv, F.mul_assoc, F.mul_comm w (inv h.kappa), ← F.mul_assoc]
    rw [hrew, hrew, hrew]
    have p1 : (h.B / h.kappa) * (((1 : R) - t) * (sq (inv ((1 : R) - h.kappa * h.r_lo)) - 1)) =
        ((1 : R) - t) * ((h.B / h.kappa) * (sq (inv ((1 : R) - h.kappa * h.r_lo)) - 1)) := by
      rw [← F.mul_assoc, F.mul_comm (h.B / h.kappa) (1 - t), F.mul_assoc]
    have p2 : (h.B / h.kappa) * (t * (sq (inv ((1 : R) - h.kappa * h.r_hi)) - 1)) =
        t * ((h.B / h.kappa) * (sq (inv ((1 : R) - h.kappa * h.r_hi)) - 1)) := by
      rw [← F.mul_assoc, F.mul_comm (h.B / h.kappa) t, F.mul_assoc]
    rw [p1, p2] at hmul
    exact hmul
  -- Combine Y/r + Z + B*(...)
  unfold S_maj
  have hZ_le : h.Z ≤ ((1 : R) - t) * h.Z + t * h.Z := by
    have hZ_eq : h.Z = ((1 : R) - t) * h.Z + t * h.Z := by
      rw [← right_distrib, sub_add_cancel, F.one_mul]
    rw [← hZ_eq]
    exact F.le_refl h.Z
  have hsum1 := add_le_add hY_conv (add_le_add hZ_le hB_conv)
  -- Reassociate RHS
  rw [F.left_distrib (1 - t), F.left_distrib (1 - t), F.left_distrib t, F.left_distrib t]
  let A1 := ((1 : R) - t) * (h.Y / h.r_lo)
  let A2 := t * (h.Y / h.r_hi)
  let B1 := ((1 : R) - t) * h.Z
  let B2 := t * h.Z
  let C1 := ((1 : R) - t) * (h.B * ((h.r_lo * (two - h.kappa * h.r_lo)) / sq ((1 : R) - h.kappa * h.r_lo)))
  let C2 := t * (h.B * ((h.r_hi * (two - h.kappa * h.r_hi)) / sq ((1 : R) - h.kappa * h.r_hi)))
  have hre : (A1 + A2) + ((B1 + B2) + (C1 + C2)) = (A1 + (B1 + C1)) + (A2 + (B2 + C2)) := by
    have hBC : (B1 + B2) + (C1 + C2) = (B1 + C1) + (B2 + C2) := by
      calc (B1 + B2) + (C1 + C2)
          = B1 + (B2 + (C1 + C2)) := F.add_assoc _ _ _
        _ = B1 + ((C1 + B2) + C2) := by rw [← F.add_assoc B2 C1 C2, F.add_comm B2 C1]
        _ = B1 + (C1 + (B2 + C2)) := by rw [F.add_assoc C1 B2 C2]
        _ = (B1 + C1) + (B2 + C2) := (F.add_assoc _ _ _).symm
    rw [hBC]
    calc (A1 + A2) + ((B1 + C1) + (B2 + C2))
        = A1 + (A2 + ((B1 + C1) + (B2 + C2))) := F.add_assoc _ _ _
      _ = A1 + (((B1 + C1) + A2) + (B2 + C2)) := by
          rw [← F.add_assoc A2 (B1 + C1) (B2 + C2), F.add_comm A2 (B1 + C1)]
      _ = A1 + ((B1 + C1) + (A2 + (B2 + C2))) := by rw [F.add_assoc (B1 + C1) A2 (B2 + C2)]
      _ = (A1 + (B1 + C1)) + (A2 + (B2 + C2)) := (F.add_assoc _ _ _).symm
  rw [← hre]
  exact hsum1

/-- **Lemma 6 (Full interval closure `S(r) < 1` on `[r_lo, r_hi]`):**
    From the two endpoint checks `S(r_lo) < 1` and `S(r_hi) < 1` (with `r_lo < r_hi`),
    prove `κ r < 1` and `S(r) < 1` for EVERY `r ∈ [r_lo, r_hi]` constructively. -/
theorem lemma6_radii_interval_closure (h : RadiiContractionHypothesis R)
    (hr_strict : h.r_lo < h.r_hi)
    (hS_lo : S_maj h h.r_lo < 1) (hS_hi : S_maj h h.r_hi < 1)
    (r : R) (hr1 : h.r_lo ≤ r) (hr2 : r ≤ h.r_hi) :
    h.kappa * r < 1 ∧ S_maj h r < 1 := by
  refine ⟨lt_of_le_of_lt (mul_le_mul_of_nonneg_left hr2 (le_of_lt h.hkappa)) h.hkr_hi, ?_⟩
  have hlen_pos : (0 : R) < h.r_hi - h.r_lo := sub_pos_of_lt hr_strict
  let t := (r - h.r_lo) / (h.r_hi - h.r_lo)
  have ht0 : (0 : R) ≤ t := div_nonneg (sub_nonneg_of_le hr1) hlen_pos
  have ht1 : t ≤ 1 := by
    have h1 : r - h.r_lo ≤ h.r_hi - h.r_lo := add_le_add_right (-h.r_lo) hr2
    have h2 := div_le_div_of_nonneg_right h1 hlen_pos
    rw [div_self (ne_of_gt hlen_pos)] at h2
    exact h2
  have hr_eq : ((1 : R) - t) * h.r_lo + t * h.r_hi = r := by
    have h1 : ((1 : R) - t) * h.r_lo + t * h.r_hi = h.r_lo + t * (h.r_hi - h.r_lo) := by
      rw [sub_mul, F.one_mul, mul_sub]
      rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc, F.add_comm (-(t * h.r_lo)) (t * h.r_hi)]
    rw [h1, div_mul_cancel (ne_of_gt hlen_pos), F.add_comm, sub_add_cancel]
  have hconv := lemma6_S_convex h t ht0 ht1
  rw [hr_eq] at hconv
  -- Show (1 - t) * S(r_lo) + t * S(r_hi) < 1
  -- Take M = max(S(r_lo), S(r_hi)) via le_total: both are < 1, so (1-t)*S_lo + t*S_hi ≤ M < 1!
  rcases F.le_total (S_maj h h.r_lo) (S_maj h h.r_hi) with hle | hge
  · have hbound : ((1 : R) - t) * S_maj h h.r_lo + t * S_maj h h.r_hi ≤ S_maj h h.r_hi := by
      calc ((1 : R) - t) * S_maj h h.r_lo + t * S_maj h h.r_hi
          ≤ ((1 : R) - t) * S_maj h h.r_hi + t * S_maj h h.r_hi :=
            add_le_add_right _ (mul_le_mul_of_nonneg_left hle (sub_nonneg_of_le ht1))
        _ = S_maj h h.r_hi := by rw [← right_distrib, sub_add_cancel, F.one_mul]
    exact lt_of_le_of_lt (F.le_trans _ _ _ hconv hbound) hS_hi
  · have hbound : ((1 : R) - t) * S_maj h h.r_lo + t * S_maj h h.r_hi ≤ S_maj h h.r_lo := by
      calc ((1 : R) - t) * S_maj h h.r_lo + t * S_maj h h.r_hi
          ≤ ((1 : R) - t) * S_maj h h.r_lo + t * S_maj h h.r_lo :=
            F.add_le_add_left _ _ _ (mul_le_mul_of_nonneg_left hge ht0)
        _ = S_maj h h.r_lo := by rw [← right_distrib, sub_add_cancel, F.one_mul]
    exact lt_of_le_of_lt (F.le_trans _ _ _ hconv hbound) hS_lo

end Lemmas

end HQSWTailLemma

