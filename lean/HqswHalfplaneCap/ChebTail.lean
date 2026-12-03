import Mathlib

/-!
# Chebyshev–Parseval tail bounds

The certificate bounds the `ℓ¹` tail `∑_{k > N} |a_k|` of a Chebyshev series by an `L²` norm of a
derivative. This file proves the two ingredients.

* Sequence form (`tail_l1_le_H1`, `tail_l1_le_H2`): Cauchy–Schwarz with
  `∑_{k>N} k⁻² ≤ 1/N` and `∑_{k>N} k⁻⁴ ≤ 1/(3N³)`:
  `∑_{k>N} |a_k| ≤ √(1/N) · √(∑_{k>N} (k a_k)²)` and
  `∑_{k>N} |a_k| ≤ √(1/(3N³)) · √(∑_{k>N} (k² a_k)²)`.
* Fourier form (`fourier_tail_le`, `fourier_tail_le_H2`, `fourier_poincare_le`): for `f` with a
  derivative at every point of `[a, b]`, `f a = f b`, and `f' ∈ L²(a, b)`, with `L = b - a`,
  `∑_{|n|>N} |f̂(n)| ≤ (L / 2π) · √(2/N) · √(L⁻¹ ∫_a^b |f'|²)`; if `f'` also has a derivative
  `f'' ∈ L²(a, b)` with `f' a = f' b`, then
  `∑_{|n|>N} |f̂(n)| ≤ (L / 2π)² · √(2/(3N³)) · √(L⁻¹ ∫_a^b |f''|²)`; and if `f ∈ L²(a, b)` has
  zero mean (`f̂(0) = 0`), then `∫_a^b |f|² ≤ (L / 2π)² ∫_a^b |f'|²`.
  This uses Mathlib's Parseval identity (`hasSum_sq_fourierCoeffOn`) and its
  integration-by-parts formula (`fourierCoeffOn_of_hasDerivAt`).

Chebyshev reading (not formalised here): for `G(θ) = g(cos θ)` on `[-π, π]` (even, real), the
Chebyshev coefficients are `a_k = 2 Ĝ(k)` for `k ≥ 1`, so `∑_{k>N} |a_k| = ∑_{|n|>N} |Ĝ(n)|`.
With `L = 2π`, `∫_{-π}^{π} |G'|² = 2 ∫_0^π |G'|²` and `∫_{-π}^{π} |G''|² = 2 ∫_0^π |G''|²`, the
bounds read `∑_{k>N} |a_k| ≤ √(2/(πN)) · ‖G'‖_{L²(0,π)}` and
`∑_{k>N} |a_k| ≤ √(2/(3πN³)) · ‖G''‖_{L²(0,π)}`. Extending `g̃` on `[0, π]` with `g̃(0) = 0`
evenly across `π` and oddly across `0` to `[-2π, 2π]` (`L = 4π`, zero mean) gives the half-range
Wirtinger bound `‖g̃‖_{L²(0,π)} ≤ 2 ‖g̃'‖_{L²(0,π)}`.
-/

namespace HqswHalfplaneCap.ChebTail

open Finset Real

/-! ### Sequence form -/

/-- Telescoping bound: if `0 ≤ f k ≤ g (k - 1) - g k` for every `k > N` and `g ≥ 0`, then every
finite partial sum of `f` over indices `> N` is at most `g N`. -/
theorem sum_tail_le_of_telescope (f g : ℕ → ℝ) (N : ℕ) (hg : ∀ k, 0 ≤ g k)
    (hf0 : ∀ k, 0 ≤ f k) (hf : ∀ k, N < k → f k ≤ g (k - 1) - g k) (s : Finset ℕ) :
    ∑ k ∈ s.filter (N < ·), f k ≤ g N := by
  have hIoc : ∀ M, N ≤ M → ∑ k ∈ Ioc N M, f k ≤ g N - g M := by
    intro M hM
    induction M, hM using Nat.le_induction with
    | base => simp
    | succ M hNM ih =>
      rw [sum_Ioc_succ_top hNM]
      have := hf (M + 1) (Nat.lt_succ_of_le hNM)
      simp only [Nat.add_sub_cancel] at this
      linarith
  set M := max N (s.sup id) with hMdef
  have hsub : s.filter (N < ·) ⊆ Ioc N M := by
    intro k hk
    rw [mem_filter] at hk
    rw [mem_Ioc]
    exact ⟨hk.2, le_trans (le_sup (f := id) hk.1) (le_max_right _ _)⟩
  calc ∑ k ∈ s.filter (N < ·), f k ≤ ∑ k ∈ Ioc N M, f k :=
        sum_le_sum_of_subset_of_nonneg hsub fun k _ _ => hf0 k
    _ ≤ g N - g M := hIoc M (le_max_left _ _)
    _ ≤ g N := by linarith [hg M]

theorem sum_inv_sq_tail_le (N : ℕ) (hN : 1 ≤ N) (s : Finset ℕ) :
    ∑ k ∈ s.filter (N < ·), 1 / ((k : ℝ) ^ 1) ^ 2 ≤ 1 / (N : ℝ) := by
  refine sum_tail_le_of_telescope (fun k => 1 / ((k : ℝ) ^ 1) ^ 2) (fun k => 1 / (k : ℝ)) N
    (fun k => by positivity) (fun k => by positivity) (fun k hk => ?_) s
  dsimp only
  have hk1 : 1 ≤ k - 1 := by omega
  have hcast : ((k - 1 : ℕ) : ℝ) = (k : ℝ) - 1 := by
    rw [Nat.cast_sub (by omega : 1 ≤ k)]; simp
  rw [hcast]
  have hx : (1 : ℝ) ≤ (k : ℝ) - 1 := by
    have : ((1 : ℕ) : ℝ) ≤ ((k - 1 : ℕ) : ℝ) := by exact_mod_cast hk1
    rw [hcast] at this; simpa using this
  set x : ℝ := (k : ℝ) - 1 with hxdef
  have hk : (k : ℝ) = x + 1 := by rw [hxdef]; ring
  rw [hk, pow_one, div_sub_div _ _ (by positivity) (by positivity),
    div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_pos (by linarith : (0 : ℝ) < x) (by linarith : (0 : ℝ) < x + 1)]

theorem sum_inv_fourth_tail_le (N : ℕ) (hN : 1 ≤ N) (s : Finset ℕ) :
    ∑ k ∈ s.filter (N < ·), 1 / ((k : ℝ) ^ 2) ^ 2 ≤ 1 / (3 * (N : ℝ) ^ 3) := by
  refine sum_tail_le_of_telescope (fun k => 1 / ((k : ℝ) ^ 2) ^ 2)
    (fun k => 1 / (3 * (k : ℝ) ^ 3)) N
    (fun k => by positivity) (fun k => by positivity) (fun k hk => ?_) s
  dsimp only
  have hk1 : 1 ≤ k - 1 := by omega
  have hcast : ((k - 1 : ℕ) : ℝ) = (k : ℝ) - 1 := by
    rw [Nat.cast_sub (by omega : 1 ≤ k)]; simp
  rw [hcast]
  have hx : (1 : ℝ) ≤ (k : ℝ) - 1 := by
    have : ((1 : ℕ) : ℝ) ≤ ((k - 1 : ℕ) : ℝ) := by exact_mod_cast hk1
    rw [hcast] at this; simpa using this
  set x : ℝ := (k : ℝ) - 1 with hxdef
  have hk : (k : ℝ) = x + 1 := by rw [hxdef]; ring
  have hx0 : 0 < x := by linarith
  rw [hk, div_sub_div _ _ (by positivity) (by positivity),
    div_le_div_iff₀ (by positivity) (by positivity)]
  -- `3 x³ (x+1)³ · 3 ≤ ((x+1)³ - x³)·3 · (x+1)⁴`, i.e. `3x³ ≤ (x+1)((x+1)³ - x³)`.
  have key : 3 * x ^ 3 ≤ (x + 1) * ((x + 1) ^ 3 - x ^ 3) := by nlinarith [sq_nonneg x]
  have hpos : 0 ≤ 9 * (x + 1) ^ 3 := by positivity
  nlinarith [mul_le_mul_of_nonneg_left key hpos]

/-- Cauchy–Schwarz on a finite set of indices `> N`, with weight `k^m`. -/
theorem sum_abs_le_sqrt_mul_sqrt (a : ℕ → ℝ) (N m : ℕ) (s : Finset ℕ) :
    ∑ k ∈ s.filter (N < ·), |a k| ≤
      √(∑ k ∈ s.filter (N < ·), 1 / ((k : ℝ) ^ m) ^ 2) *
        √(∑ k ∈ s.filter (N < ·), ((k : ℝ) ^ m * a k) ^ 2) := by
  have hrw : ∀ k ∈ s.filter (N < ·), |a k| = (1 / (k : ℝ) ^ m) * |(k : ℝ) ^ m * a k| := by
    intro k hk
    have hk0 : (0 : ℝ) < (k : ℝ) ^ m := by
      have : 0 < k := by rw [mem_filter] at hk; omega
      positivity
    rw [abs_mul, abs_of_pos hk0]
    field_simp
  rw [sum_congr rfl hrw, ← sqrt_mul (sum_nonneg fun _ _ => by positivity)]
  refine le_sqrt_of_sq_le ?_
  have := sum_mul_sq_le_sq_mul_sq (s.filter (N < ·)) (fun k => 1 / (k : ℝ) ^ m)
    (fun k => |(k : ℝ) ^ m * a k|)
  rw [show (∑ k ∈ s.filter (N < ·), |(k : ℝ) ^ m * a k| ^ 2) =
      ∑ k ∈ s.filter (N < ·), ((k : ℝ) ^ m * a k) ^ 2 from
    sum_congr rfl fun _ _ => sq_abs _] at this
  simpa only [div_pow, one_pow] using this

/-- **Lemma P, sequence form.** If every finite partial sum over `k > N` of `1/(k^m)²` is at most
`B` and of `(k^m a_k)²` is at most `C`, then `∑_{k>N} |a_k| ≤ √B √C`. The hypothesis on `C` holds
exactly when `∑_{k>N} (k^m a_k)²` converges with sum at most `C`. -/
theorem tail_l1_le (a : ℕ → ℝ) (N m : ℕ) (B C : ℝ)
    (hB : ∀ s : Finset ℕ, ∑ k ∈ s.filter (N < ·), 1 / ((k : ℝ) ^ m) ^ 2 ≤ B)
    (hC : ∀ s : Finset ℕ, ∑ k ∈ s.filter (N < ·), ((k : ℝ) ^ m * a k) ^ 2 ≤ C) :
    ∑' k, (if N < k then |a k| else 0) ≤ √B * √C := by
  refine Real.tsum_le_of_sum_le (fun k => by split_ifs <;> simp) fun s => ?_
  rw [← sum_filter]
  exact (sum_abs_le_sqrt_mul_sqrt a N m s).trans
    (mul_le_mul (sqrt_le_sqrt (hB s)) (sqrt_le_sqrt (hC s)) (sqrt_nonneg _) (sqrt_nonneg _))

theorem tail_l1_le_H1 (a : ℕ → ℝ) (N : ℕ) (hN : 1 ≤ N) (C : ℝ)
    (hC : ∀ s : Finset ℕ, ∑ k ∈ s.filter (N < ·), ((k : ℝ) * a k) ^ 2 ≤ C) :
    ∑' k, (if N < k then |a k| else 0) ≤ √(1 / (N : ℝ)) * √C :=
  tail_l1_le a N 1 _ C (sum_inv_sq_tail_le N hN) (by simpa using hC)

theorem tail_l1_le_H2 (a : ℕ → ℝ) (N : ℕ) (hN : 1 ≤ N) (C : ℝ)
    (hC : ∀ s : Finset ℕ, ∑ k ∈ s.filter (N < ·), ((k : ℝ) ^ 2 * a k) ^ 2 ≤ C) :
    ∑' k, (if N < k then |a k| else 0) ≤ √(1 / (3 * (N : ℝ) ^ 3)) * √C :=
  tail_l1_le a N 2 _ C (sum_inv_fourth_tail_le N hN) hC

/-! ### Fourier form -/

/-- `∑_{n ∈ s, |n| > N} 1/n² ≤ 2/N` for every finite `s ⊆ ℤ`. -/
theorem sum_inv_sq_int_tail_le (N : ℕ) (hN : 1 ≤ N) (s : Finset ℤ) :
    ∑ n ∈ s.filter (fun n => (N : ℤ) < |n|), 1 / ((n : ℝ) ^ 1) ^ 2 ≤ 2 / (N : ℝ) := by
  set t := s.filter (fun n => (N : ℤ) < |n|) with ht
  have hval : ∀ n : ℤ, 1 / ((n : ℝ) ^ 1) ^ 2 = 1 / (((n.natAbs : ℕ) : ℝ) ^ 1) ^ 2 := by
    intro n
    have h : ((n.natAbs : ℕ) : ℝ) = |(n : ℝ)| := by rw [Nat.cast_natAbs, Int.cast_abs]
    rw [h, pow_one, pow_one, sq_abs]
  rw [sum_congr rfl (fun n _ => hval n),
    sum_comp (fun b : ℕ => 1 / (((b : ℕ) : ℝ) ^ 1) ^ 2) Int.natAbs]
  set u := t.image Int.natAbs with hu
  have hfib : ∀ b ∈ u, (t.filter (fun n => n.natAbs = b)).card ≤ 2 := by
    intro b _
    have hsub : t.filter (fun n => n.natAbs = b) ⊆ {(b : ℤ), -(b : ℤ)} := by
      intro n hn
      rw [mem_filter] at hn
      rcases Int.natAbs_eq n with h | h
      · rw [hn.2] at h; simp [h]
      · rw [hn.2] at h; simp [h]
    exact (card_le_card hsub).trans (card_insert_le _ _)
  have hu_filter : u.filter (N < ·) = u := by
    rw [filter_eq_self]
    intro b hb
    rw [hu, mem_image] at hb
    obtain ⟨n, hn, rfl⟩ := hb
    rw [ht, mem_filter] at hn
    have := hn.2
    rw [Int.abs_eq_natAbs] at this
    exact_mod_cast this
  calc ∑ b ∈ u, (t.filter (fun n => n.natAbs = b)).card • (1 / (((b : ℕ) : ℝ) ^ 1) ^ 2)
      ≤ ∑ b ∈ u, 2 * (1 / (((b : ℕ) : ℝ) ^ 1) ^ 2) := by
        refine sum_le_sum fun b hb => ?_
        rw [nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast hfib b hb) (by positivity)
    _ = 2 * ∑ b ∈ u.filter (N < ·), 1 / (((b : ℕ) : ℝ) ^ 1) ^ 2 := by
        rw [hu_filter, mul_sum]
    _ ≤ 2 * (1 / (N : ℝ)) := by
        gcongr
        exact sum_inv_sq_tail_le N hN u
    _ = 2 / (N : ℝ) := by ring

open MeasureTheory Complex in
/-- **Lemma P, Fourier form.** If `f` is differentiable on `[a, b]` with `f a = f b` and
`f' ∈ L²(a, b)`, then with `L = b - a`,
`∑_{|n| > N} |f̂(n)| ≤ (L / 2π) · √(2/N) · √(L⁻¹ ∫_a^b |f'|²)`. -/
theorem fourier_tail_le {a b : ℝ} (hab : a < b) {f f' : ℝ → ℂ}
    (hf : ∀ x ∈ Set.uIcc a b, HasDerivAt f (f' x) x) (hper : f a = f b)
    (hL2 : MemLp f' 2 (volume.restrict (Set.Ioc a b))) (N : ℕ) (hN : 1 ≤ N) :
    ∑' n : ℤ, (if (N : ℤ) < |n| then ‖fourierCoeffOn hab f n‖ else 0) ≤
      (b - a) / (2 * π) * √(2 / (N : ℝ)) * √((b - a)⁻¹ * ∫ x in a..b, ‖f' x‖ ^ 2) := by
  haveI : IsFiniteMeasure (volume.restrict (Set.Ioc a b)) :=
    isFiniteMeasure_restrict.mpr measure_Ioc_lt_top.ne
  have hint : IntervalIntegrable f' volume a b :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le hab.le).mpr (hL2.integrable (by norm_num))
  have hpars := hasSum_sq_fourierCoeffOn hab hL2
  set E : ℝ := (b - a)⁻¹ * ∫ x in a..b, ‖f' x‖ ^ 2 with hE
  have hpars' : HasSum (fun n : ℤ => ‖fourierCoeffOn hab f' n‖ ^ 2) E := by
    simpa [smul_eq_mul] using hpars
  set c : ℝ := (b - a) / (2 * π) with hc
  have hc0 : 0 ≤ c := div_nonneg (by linarith) (by positivity)
  have hcoef : ∀ n : ℤ, n ≠ 0 →
      ‖fourierCoeffOn hab f n‖ = c * (1 / |(n : ℝ)|) * ‖fourierCoeffOn hab f' n‖ := by
    intro n hn
    rw [fourierCoeffOn_of_hasDerivAt hab hn hf hint, ← hper, sub_self, mul_zero, zero_sub]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    have hba : 0 < b - a := by linarith
    rw [show ((b : ℂ) - a) = ((b - a : ℝ) : ℂ) by push_cast; ring]
    rw [norm_mul, norm_neg, norm_mul, norm_div, norm_one]
    simp only [norm_mul, norm_neg, Complex.norm_ofNat, Complex.norm_real, Complex.norm_I,
      Complex.norm_intCast, Real.norm_eq_abs, abs_of_pos pi_pos, abs_of_pos hba, hc]
    field_simp
    try ring
  refine Real.tsum_le_of_sum_le (fun n => by split_ifs <;> positivity) fun s => ?_
  rw [← sum_filter]
  set t := s.filter (fun n => (N : ℤ) < |n|) with ht
  have hne : ∀ n ∈ t, n ≠ 0 := by
    intro n hn h
    rw [ht, mem_filter, h] at hn
    have h2 := hn.2
    simp at h2
    omega
  rw [sum_congr rfl (fun n hn => hcoef n (hne n hn))]
  simp_rw [mul_assoc]
  rw [← mul_sum]
  refine mul_le_mul_of_nonneg_left ?_ hc0
  have hcs := sum_mul_sq_le_sq_mul_sq t (fun n : ℤ => 1 / |(n : ℝ)|)
    (fun n => ‖fourierCoeffOn hab f' n‖)
  have h1 : ∑ n ∈ t, (1 / |(n : ℝ)|) ^ 2 ≤ 2 / (N : ℝ) := by
    have := sum_inv_sq_int_tail_le N hN s
    rw [← ht] at this
    refine le_trans (le_of_eq (sum_congr rfl fun n _ => ?_)) this
    rw [div_pow, one_pow, sq_abs, pow_one, one_div]
  have h2 : ∑ n ∈ t, ‖fourierCoeffOn hab f' n‖ ^ 2 ≤ E :=
    sum_le_hasSum t (fun _ _ => by positivity) hpars'
  rw [← sqrt_mul (by positivity)]
  refine le_sqrt_of_sq_le (hcs.trans ?_)
  exact mul_le_mul h1 h2 (sum_nonneg fun _ _ => by positivity) (by positivity)

/-- `∑_{n ∈ s, |n| > N} 1/n⁴ ≤ 2/(3N³)` for every finite `s ⊆ ℤ`. -/
theorem sum_inv_fourth_int_tail_le (N : ℕ) (hN : 1 ≤ N) (s : Finset ℤ) :
    ∑ n ∈ s.filter (fun n => (N : ℤ) < |n|), 1 / ((n : ℝ) ^ 2) ^ 2 ≤
      2 / (3 * (N : ℝ) ^ 3) := by
  set t := s.filter (fun n => (N : ℤ) < |n|) with ht
  have hval : ∀ n : ℤ, 1 / ((n : ℝ) ^ 2) ^ 2 = 1 / (((n.natAbs : ℕ) : ℝ) ^ 2) ^ 2 := by
    intro n
    have h : ((n.natAbs : ℕ) : ℝ) = |(n : ℝ)| := by rw [Nat.cast_natAbs, Int.cast_abs]
    rw [h, sq_abs]
  rw [sum_congr rfl (fun n _ => hval n),
    sum_comp (fun b : ℕ => 1 / (((b : ℕ) : ℝ) ^ 2) ^ 2) Int.natAbs]
  set u := t.image Int.natAbs with hu
  have hfib : ∀ b ∈ u, (t.filter (fun n => n.natAbs = b)).card ≤ 2 := by
    intro b _
    have hsub : t.filter (fun n => n.natAbs = b) ⊆ {(b : ℤ), -(b : ℤ)} := by
      intro n hn
      rw [mem_filter] at hn
      rcases Int.natAbs_eq n with h | h
      · rw [hn.2] at h; simp [h]
      · rw [hn.2] at h; simp [h]
    exact (card_le_card hsub).trans (card_insert_le _ _)
  have hu_filter : u.filter (N < ·) = u := by
    rw [filter_eq_self]
    intro b hb
    rw [hu, mem_image] at hb
    obtain ⟨n, hn, rfl⟩ := hb
    rw [ht, mem_filter] at hn
    have := hn.2
    rw [Int.abs_eq_natAbs] at this
    exact_mod_cast this
  calc ∑ b ∈ u, (t.filter (fun n => n.natAbs = b)).card • (1 / (((b : ℕ) : ℝ) ^ 2) ^ 2)
      ≤ ∑ b ∈ u, 2 * (1 / (((b : ℕ) : ℝ) ^ 2) ^ 2) := by
        refine sum_le_sum fun b hb => ?_
        rw [nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast hfib b hb) (by positivity)
    _ = 2 * ∑ b ∈ u.filter (N < ·), 1 / (((b : ℕ) : ℝ) ^ 2) ^ 2 := by
        rw [hu_filter, mul_sum]
    _ ≤ 2 * (1 / (3 * (N : ℝ) ^ 3)) := by
        gcongr
        exact sum_inv_fourth_tail_le N hN u
    _ = 2 / (3 * (N : ℝ) ^ 3) := by ring

open MeasureTheory Complex in
/-- **Lemma P, second-derivative Fourier form.** If `f` and `f'` are differentiable on `[a, b]`
with `f a = f b`, `f' a = f' b`, `f' ∈ L¹(a, b)` and `f'' ∈ L²(a, b)`, then with `L = b - a`,
`∑_{|n| > N} |f̂(n)| ≤ (L / 2π)² · √(2/(3N³)) · √(L⁻¹ ∫_a^b |f''|²)`. -/
theorem fourier_tail_le_H2 {a b : ℝ} (hab : a < b) {f f' f'' : ℝ → ℂ}
    (hf : ∀ x ∈ Set.uIcc a b, HasDerivAt f (f' x) x)
    (hf' : ∀ x ∈ Set.uIcc a b, HasDerivAt f' (f'' x) x)
    (hper : f a = f b) (hper' : f' a = f' b)
    (hint1 : IntervalIntegrable f' volume a b)
    (hL2 : MemLp f'' 2 (volume.restrict (Set.Ioc a b))) (N : ℕ) (hN : 1 ≤ N) :
    ∑' n : ℤ, (if (N : ℤ) < |n| then ‖fourierCoeffOn hab f n‖ else 0) ≤
      ((b - a) / (2 * π)) ^ 2 * √(2 / (3 * (N : ℝ) ^ 3)) *
        √((b - a)⁻¹ * ∫ x in a..b, ‖f'' x‖ ^ 2) := by
  haveI : IsFiniteMeasure (volume.restrict (Set.Ioc a b)) :=
    isFiniteMeasure_restrict.mpr measure_Ioc_lt_top.ne
  have hint2 : IntervalIntegrable f'' volume a b :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le hab.le).mpr (hL2.integrable (by norm_num))
  have hpars := hasSum_sq_fourierCoeffOn hab hL2
  set E : ℝ := (b - a)⁻¹ * ∫ x in a..b, ‖f'' x‖ ^ 2 with hE
  have hpars' : HasSum (fun n : ℤ => ‖fourierCoeffOn hab f'' n‖ ^ 2) E := by
    simpa [smul_eq_mul] using hpars
  set c : ℝ := (b - a) / (2 * π) with hc
  have hc2 : 0 ≤ c ^ 2 := sq_nonneg c
  have hstep : ∀ {g g' : ℝ → ℂ}, (∀ x ∈ Set.uIcc a b, HasDerivAt g (g' x) x) →
      g a = g b → IntervalIntegrable g' volume a b → ∀ n : ℤ, n ≠ 0 →
      ‖fourierCoeffOn hab g n‖ = c * (1 / |(n : ℝ)|) * ‖fourierCoeffOn hab g' n‖ := by
    intro g g' hg hpg hig n hn
    rw [fourierCoeffOn_of_hasDerivAt hab hn hg hig, ← hpg, sub_self, mul_zero, zero_sub]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    have hba : 0 < b - a := by linarith
    rw [show ((b : ℂ) - a) = ((b - a : ℝ) : ℂ) by push_cast; ring]
    rw [norm_mul, norm_neg, norm_mul, norm_div, norm_one]
    simp only [norm_mul, norm_neg, Complex.norm_ofNat, Complex.norm_real, Complex.norm_I,
      Complex.norm_intCast, Real.norm_eq_abs, abs_of_pos pi_pos, abs_of_pos hba, hc]
    field_simp
    try ring
  have hcoef : ∀ n : ℤ, n ≠ 0 →
      ‖fourierCoeffOn hab f n‖ = c ^ 2 * (1 / (n : ℝ) ^ 2) * ‖fourierCoeffOn hab f'' n‖ := by
    intro n hn
    rw [hstep hf hper hint1 n hn, hstep hf' hper' hint2 n hn]
    have : |(n : ℝ)| ^ 2 = (n : ℝ) ^ 2 := sq_abs _
    calc c * (1 / |(n : ℝ)|) * (c * (1 / |(n : ℝ)|) * ‖fourierCoeffOn hab f'' n‖)
        = c ^ 2 * (1 / |(n : ℝ)| ^ 2) * ‖fourierCoeffOn hab f'' n‖ := by ring
      _ = c ^ 2 * (1 / (n : ℝ) ^ 2) * ‖fourierCoeffOn hab f'' n‖ := by rw [this]
  refine Real.tsum_le_of_sum_le (fun n => by split_ifs <;> positivity) fun s => ?_
  rw [← sum_filter]
  set t := s.filter (fun n => (N : ℤ) < |n|) with ht
  have hne : ∀ n ∈ t, n ≠ 0 := by
    intro n hn h
    rw [ht, mem_filter, h] at hn
    have h2 := hn.2
    simp at h2
    omega
  rw [sum_congr rfl (fun n hn => hcoef n (hne n hn))]
  simp_rw [mul_assoc]
  rw [← mul_sum]
  refine mul_le_mul_of_nonneg_left ?_ hc2
  have hcs := sum_mul_sq_le_sq_mul_sq t (fun n : ℤ => 1 / (n : ℝ) ^ 2)
    (fun n => ‖fourierCoeffOn hab f'' n‖)
  have h1 : ∑ n ∈ t, (1 / (n : ℝ) ^ 2) ^ 2 ≤ 2 / (3 * (N : ℝ) ^ 3) := by
    have := sum_inv_fourth_int_tail_le N hN s
    rw [← ht] at this
    refine le_trans (le_of_eq (sum_congr rfl fun n _ => ?_)) this
    rw [div_pow, one_pow]
  have h2 : ∑ n ∈ t, ‖fourierCoeffOn hab f'' n‖ ^ 2 ≤ E :=
    sum_le_hasSum t (fun _ _ => by positivity) hpars'
  rw [← sqrt_mul (by positivity)]
  refine le_sqrt_of_sq_le (hcs.trans ?_)
  exact mul_le_mul h1 h2 (sum_nonneg fun _ _ => by positivity) (by positivity)

open MeasureTheory Complex in
/-- **Zero-mean Fourier Poincaré / Wirtinger inequality.** If `f` is differentiable on `[a, b]`
with `f a = f b`, `f̂(0) = 0`, and `f, f' ∈ L²(a, b)`, then
`∫_a^b ‖f x‖² dx ≤ ((b - a) / (2π))² ∫_a^b ‖f' x‖² dx`. -/
theorem fourier_poincare_le {a b : ℝ} (hab : a < b) {f f' : ℝ → ℂ}
    (hf : ∀ x ∈ Set.uIcc a b, HasDerivAt f (f' x) x) (hper : f a = f b)
    (hmean : fourierCoeffOn hab f 0 = 0)
    (hL2f : MemLp f 2 (volume.restrict (Set.Ioc a b)))
    (hL2f' : MemLp f' 2 (volume.restrict (Set.Ioc a b))) :
    ∫ x in a..b, ‖f x‖ ^ 2 ≤ ((b - a) / (2 * π)) ^ 2 * ∫ x in a..b, ‖f' x‖ ^ 2 := by
  haveI : IsFiniteMeasure (volume.restrict (Set.Ioc a b)) :=
    isFiniteMeasure_restrict.mpr measure_Ioc_lt_top.ne
  have hint : IntervalIntegrable f' volume a b :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le hab.le).mpr (hL2f'.integrable (by norm_num))
  have hba : 0 < b - a := by linarith
  have hpf : HasSum (fun n : ℤ => ‖fourierCoeffOn hab f n‖ ^ 2)
      ((b - a)⁻¹ * ∫ x in a..b, ‖f x‖ ^ 2) := by
    simpa [smul_eq_mul] using hasSum_sq_fourierCoeffOn hab hL2f
  have hpf' : HasSum (fun n : ℤ => ((b - a) / (2 * π)) ^ 2 * ‖fourierCoeffOn hab f' n‖ ^ 2)
      (((b - a) / (2 * π)) ^ 2 * ((b - a)⁻¹ * ∫ x in a..b, ‖f' x‖ ^ 2)) :=
    (by simpa [smul_eq_mul] using hasSum_sq_fourierCoeffOn hab hL2f' :
      HasSum (fun n : ℤ => ‖fourierCoeffOn hab f' n‖ ^ 2) _).mul_left _
  have hterm : ∀ n : ℤ,
      ‖fourierCoeffOn hab f n‖ ^ 2 ≤ ((b - a) / (2 * π)) ^ 2 * ‖fourierCoeffOn hab f' n‖ ^ 2 := by
    intro n
    by_cases hn : n = 0
    · subst hn; rw [hmean, norm_zero, zero_pow two_ne_zero]; positivity
    · rw [fourierCoeffOn_of_hasDerivAt hab hn hf hint, ← hper, sub_self, mul_zero, zero_sub]
      rw [show ((b : ℂ) - a) = ((b - a : ℝ) : ℂ) by push_cast; ring]
      rw [norm_mul, norm_neg, norm_mul, norm_div, norm_one]
      simp only [norm_mul, norm_neg, Complex.norm_ofNat, Complex.norm_real, Complex.norm_I,
        Complex.norm_intCast, Real.norm_eq_abs, abs_of_pos pi_pos, abs_of_pos hba]
      have hn1 : (1 : ℝ) ≤ |(n : ℝ)| := by
        have : (1 : ℤ) ≤ |n| := Int.one_le_abs hn
        exact_mod_cast this
      have hdiv : (b - a) / (2 * π * |(n : ℝ)|) ≤ (b - a) / (2 * π) := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        exact mul_le_mul_of_nonneg_left (le_mul_of_one_le_right (by positivity) hn1) hba.le
      have hle : (b - a) / (2 * π * |(n : ℝ)|) * ‖fourierCoeffOn hab f' n‖ ≤
          (b - a) / (2 * π) * ‖fourierCoeffOn hab f' n‖ :=
        mul_le_mul_of_nonneg_right hdiv (norm_nonneg _)
      have hsq := sq_le_sq' (by linarith [
        show 0 ≤ (b - a) / (2 * π * |(n : ℝ)|) * ‖fourierCoeffOn hab f' n‖ by positivity,
        show 0 ≤ (b - a) / (2 * π) * ‖fourierCoeffOn hab f' n‖ by positivity]) hle
      simpa [mul_pow, div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using hsq
  have hle_sum := hasSum_le hterm hpf hpf'
  have hmul := mul_le_mul_of_nonneg_left hle_sum hba.le
  calc ∫ x in a..b, ‖f x‖ ^ 2
      = (b - a) * ((b - a)⁻¹ * ∫ x in a..b, ‖f x‖ ^ 2) := by field_simp [hba.ne']
    _ ≤ (b - a) * (((b - a) / (2 * π)) ^ 2 * ((b - a)⁻¹ * ∫ x in a..b, ‖f' x‖ ^ 2)) := hmul
    _ = ((b - a) / (2 * π)) ^ 2 * ∫ x in a..b, ‖f' x‖ ^ 2 := by field_simp [hba.ne']

end HqswHalfplaneCap.ChebTail
