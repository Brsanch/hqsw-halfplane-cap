import HqswHalfplaneCap.A025Backbone

/-!
# Fixed-point prelude

Adapted from the author's unpublished computer-assisted-proof library and reproduced in full, so
this repository builds on its own. `quadRadiiRatio` is the definition in `A025Backbone.lean`.

From the radii inequality to a fixed point. If `T` moves the centre `x0` by at most `Y`, is
Lipschitz on `closedBall x0 r` with constant `Z + Z2 * r`, and `Y / r + Z + Z2 * r < 1`, then `T`
maps that ball into itself and contracts it, so it has exactly one fixed point there. The
contraction-mapping step is Mathlib's `ContractingWith.exists_fixedPoint'`; it is not reproved.

`radii_fixedPoint_interval` combines two radii `r_lo ≤ r_hi`: the fixed point is unique in the
large ball and lies in the small one. `radii_fixedPoint_interval_of_fderiv` takes the hypothesis
in the form a computer-assisted proof bounds it, `‖DT (x)‖ ≤ Z + Z2 * ‖x - x0‖` on the large ball.

The metric version needs both Lipschitz bounds: the one on the large ball does not give the one
on the small ball with its smaller constant. The derivative version is over `ℝ`; for a complex
space supply the real Fréchet derivative (its norm equals the complex one for a `ℂ`-differentiable
map). For a Newton operator `T x = x - A (F x)`, a fixed point of `T` is a zero of `F` only once
`A` is shown injective; that lemma is not here.

What these theorems do not know: whether a particular `T`, `x0`, `Y`, `Z`, `Z2` satisfy their
hypotheses. For a generated file, that is the interval computation recorded in the certificate.
-/

namespace HqswHalfplaneCap

theorem radii_fixedPoint {α : Type*} [MetricSpace α] [CompleteSpace α]
    (T : α → α) (x0 : α) (Y Z Z2 r : ℝ)
    (hr : 0 < r)
    (hK : 0 ≤ Z + Z2 * r)
    (hY : dist (T x0) x0 ≤ Y)
    (hLip : ∀ x ∈ Metric.closedBall x0 r, ∀ y ∈ Metric.closedBall x0 r,
      dist (T x) (T y) ≤ (Z + Z2 * r) * dist x y)
    (hS : quadRadiiRatio Y Z Z2 r < 1) :
    ∃! p, p ∈ Metric.closedBall x0 r ∧ T p = p := by
  set K : ℝ := Z + Z2 * r with hKdef
  have hY0 : 0 ≤ Y := le_trans dist_nonneg hY
  have hYr : 0 ≤ Y / r := div_nonneg hY0 hr.le
  have hS' : Y / r + K < 1 := by
    have : quadRadiiRatio Y Z Z2 r = Y / r + K := by
      unfold quadRadiiRatio; rw [hKdef]; ring
    linarith
  have hK1 : K < 1 := by linarith
  -- `Y + K r < r`, i.e. the image of the ball stays inside it.
  have hYK : Y + K * r < r := by
    have h := (mul_lt_mul_iff_left₀ hr).mpr hS'
    have hexp : (Y / r + K) * r = Y + K * r := by field_simp
    rw [hexp, one_mul] at h
    exact h
  have hx0 : x0 ∈ Metric.closedBall x0 r := Metric.mem_closedBall_self hr.le
  have hmaps : Set.MapsTo T (Metric.closedBall x0 r) (Metric.closedBall x0 r) := by
    intro x hx
    rw [Metric.mem_closedBall] at hx ⊢
    have h1 : dist (T x) x0 ≤ dist (T x) (T x0) + dist (T x0) x0 := dist_triangle _ _ _
    have h2 : dist (T x) (T x0) ≤ K * dist x x0 := hLip x (by simpa using hx) x0 hx0
    have h3 : K * dist x x0 ≤ K * r := mul_le_mul_of_nonneg_left hx hK
    linarith
  let Knn : NNReal := ⟨K, hK⟩
  have hcontr : ContractingWith Knn (hmaps.restrict T _ _) := by
    refine ⟨?_, ?_⟩
    · show (⟨K, hK⟩ : NNReal) < 1
      exact_mod_cast hK1
    · refine LipschitzWith.of_dist_le_mul fun x y => ?_
      simp only [Subtype.dist_eq, Set.MapsTo.val_restrict_apply]
      exact hLip x x.2 y y.2
  obtain ⟨p, hp, hfix, -, -⟩ :=
    hcontr.exists_fixedPoint' (Metric.isClosed_closedBall.isComplete) hmaps hx0 (edist_ne_top _ _)
  refine ⟨p, ⟨hp, hfix⟩, ?_⟩
  rintro q ⟨hq, hqfix⟩
  have hd : dist q p ≤ K * dist q p := by
    have := hLip q hq p hp
    rwa [hqfix, show T p = p from hfix] at this
  have hd0 : dist q p ≤ 0 := by nlinarith [dist_nonneg (x := q) (y := p)]
  exact dist_le_zero.mp hd0

theorem radii_fixedPoint_interval {α : Type*} [MetricSpace α] [CompleteSpace α]
    (T : α → α) (x0 : α) (Y Z Z2 r_lo r_hi : ℝ)
    (hr_lo : 0 < r_lo) (h_le : r_lo ≤ r_hi)
    (hZ : 0 ≤ Z) (hZ2 : 0 ≤ Z2)
    (hY : dist (T x0) x0 ≤ Y)
    (hLip_lo : ∀ x ∈ Metric.closedBall x0 r_lo, ∀ y ∈ Metric.closedBall x0 r_lo,
      dist (T x) (T y) ≤ (Z + Z2 * r_lo) * dist x y)
    (hLip_hi : ∀ x ∈ Metric.closedBall x0 r_hi, ∀ y ∈ Metric.closedBall x0 r_hi,
      dist (T x) (T y) ≤ (Z + Z2 * r_hi) * dist x y)
    (hS_lo : quadRadiiRatio Y Z Z2 r_lo < 1)
    (hS_hi : quadRadiiRatio Y Z Z2 r_hi < 1) :
    ∃ p, T p = p ∧ p ∈ Metric.closedBall x0 r_lo ∧
      ∀ q ∈ Metric.closedBall x0 r_hi, T q = q → q = p := by
  have hr_hi : 0 < r_hi := lt_of_lt_of_le hr_lo h_le
  obtain ⟨p, ⟨hp, hpfix⟩, -⟩ :=
    radii_fixedPoint T x0 Y Z Z2 r_lo hr_lo (by positivity) hY hLip_lo hS_lo
  obtain ⟨p', ⟨-, -⟩, huniq⟩ :=
    radii_fixedPoint T x0 Y Z Z2 r_hi hr_hi (by positivity) hY hLip_hi hS_hi
  have hp_hi : p ∈ Metric.closedBall x0 r_hi := Metric.closedBall_subset_closedBall h_le hp
  have hpp' : p = p' := huniq p ⟨hp_hi, hpfix⟩
  refine ⟨p, hpfix, hp, fun q hq hqfix => ?_⟩
  rw [hpp']
  exact huniq q ⟨hq, hqfix⟩

/-- Lipschitz bound on a ball from the derivative bound `‖DT x‖ ≤ Z + Z2 * ‖x - x0‖`
(mean value inequality, `Convex.norm_image_sub_le_of_norm_fderiv_le`). -/
theorem radii_lipschitz_of_fderiv {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (T : E → E) (x0 : E) (Z Z2 r : ℝ) (hZ2 : 0 ≤ Z2)
    (hdiff : ∀ x ∈ Metric.closedBall x0 r, DifferentiableAt ℝ T x)
    (hD : ∀ x ∈ Metric.closedBall x0 r, ‖fderiv ℝ T x‖ ≤ Z + Z2 * ‖x - x0‖) :
    ∀ x ∈ Metric.closedBall x0 r, ∀ y ∈ Metric.closedBall x0 r,
      dist (T x) (T y) ≤ (Z + Z2 * r) * dist x y := by
  intro x hx y hy
  have hbound : ∀ z ∈ Metric.closedBall x0 r, ‖fderiv ℝ T z‖ ≤ Z + Z2 * r := by
    intro z hz
    have hz' : ‖z - x0‖ ≤ r := by rw [← dist_eq_norm]; exact hz
    have := hD z hz
    nlinarith [mul_le_mul_of_nonneg_left hz' hZ2]
  have h := (convex_closedBall x0 r).norm_image_sub_le_of_norm_fderiv_le hdiff hbound hy hx
  rw [dist_eq_norm, dist_eq_norm]
  exact h

theorem radii_fixedPoint_interval_of_fderiv {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [CompleteSpace E]
    (T : E → E) (x0 : E) (Y Z Z2 r_lo r_hi : ℝ)
    (hr_lo : 0 < r_lo) (h_le : r_lo ≤ r_hi)
    (hZ : 0 ≤ Z) (hZ2 : 0 ≤ Z2)
    (hY : ‖T x0 - x0‖ ≤ Y)
    (hdiff : ∀ x ∈ Metric.closedBall x0 r_hi, DifferentiableAt ℝ T x)
    (hD : ∀ x ∈ Metric.closedBall x0 r_hi, ‖fderiv ℝ T x‖ ≤ Z + Z2 * ‖x - x0‖)
    (hS_lo : quadRadiiRatio Y Z Z2 r_lo < 1)
    (hS_hi : quadRadiiRatio Y Z Z2 r_hi < 1) :
    ∃ p, T p = p ∧ p ∈ Metric.closedBall x0 r_lo ∧
      ∀ q ∈ Metric.closedBall x0 r_hi, T q = q → q = p := by
  have hsub : Metric.closedBall x0 r_lo ⊆ Metric.closedBall x0 r_hi :=
    Metric.closedBall_subset_closedBall h_le
  refine radii_fixedPoint_interval T x0 Y Z Z2 r_lo r_hi hr_lo h_le hZ hZ2
    (by rw [dist_eq_norm]; exact hY) ?_ ?_ hS_lo hS_hi
  · exact radii_lipschitz_of_fderiv T x0 Z Z2 r_lo hZ2 (fun x hx => hdiff x (hsub hx))
      (fun x hx => hD x (hsub hx))
  · exact radii_lipschitz_of_fderiv T x0 Z Z2 r_hi hZ2 hdiff hD

end HqswHalfplaneCap
