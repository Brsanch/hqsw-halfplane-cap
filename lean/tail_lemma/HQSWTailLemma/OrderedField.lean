/-!
# Self-Contained Linearly Ordered Field Kernel

Pure Lean 4 core (zero Mathlib, zero `sorry`, zero `Classical.choice`).
Provides the algebraic and order-theoretic lemmas over any linearly ordered field `R`
(in particular `ℝ`) needed for the symbolic-factored formalization of `tail_lemma.md`,
including purely algebraic convexity of `r ↦ 1/r` and `r ↦ 1/r²` on `(0, ∞)`.
-/

namespace HQSWTailLemma

class LinearOrderedField (R : Type) extends Zero R, One R, Add R, Neg R, Mul R, LE R, LT R where
  inv : R → R
  abs : R → R
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, (0 : R) + a = a
  add_neg_cancel : ∀ a : R, a + (-a) = 0
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, (1 : R) * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  mul_inv_cancel : ∀ a : R, a ≠ 0 → a * inv a = 1
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ a b c : R, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ a b : R, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a
  lt_iff_le_not_ge : ∀ a b : R, a < b ↔ (a ≤ b ∧ ¬ (b ≤ a))
  add_le_add_left : ∀ a b c : R, a ≤ b → c + a ≤ c + b
  mul_nonneg : ∀ a b : R, (0 : R) ≤ a → (0 : R) ≤ b → (0 : R) ≤ a * b
  zero_lt_one : (0 : R) < 1
  abs_nonneg : ∀ a : R, (0 : R) ≤ abs a
  abs_le_iff : ∀ a b : R, abs a ≤ b ↔ (-b ≤ a ∧ a ≤ b)
  abs_mul : ∀ a b : R, abs (a * b) = abs a * abs b
  abs_add_le : ∀ a b : R, abs (a + b) ≤ abs a + abs b
  abs_of_nonneg : ∀ a : R, (0 : R) ≤ a → abs a = a

namespace LOF

variable {R : Type} [F : LinearOrderedField R]

instance : Sub R := ⟨fun a b => a + (-b)⟩
instance : Div R := ⟨fun a b => a * F.inv b⟩

abbrev inv (a : R) : R := F.inv a
abbrev abs (a : R) : R := F.abs a

def two : R := (1 : R) + 1
def three : R := two + 1
def four : R := two + two
def threeQuarters : R := three / four
def half : R := (1 : R) / two
def quarter : R := (1 : R) / four
def sq (a : R) : R := a * a
def cube (a : R) : R := a * a * a
def pow6 (a : R) : R := sq (cube a)

-- Basic ring identities

theorem add_zero (a : R) : a + 0 = a := by
  rw [F.add_comm, F.zero_add]

theorem neg_add_cancel (a : R) : -a + a = 0 := by
  rw [F.add_comm, F.add_neg_cancel]

theorem mul_one (a : R) : a * 1 = a := by
  rw [F.mul_comm, F.one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [F.mul_comm, F.left_distrib, F.mul_comm c a, F.mul_comm c b]

theorem sub_eq_add_neg (a b : R) : a - b = a + -b := rfl

theorem div_eq_mul_inv (a b : R) : a / b = a * inv b := rfl

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : -a + (a + b) = -a + (a + c) := congrArg (fun x => -a + x) h
  rw [← F.add_assoc, ← F.add_assoc, neg_add_cancel, F.zero_add, F.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : a + c = b + c) : a = b := by
  rw [F.add_comm a c, F.add_comm b c] at h
  exact add_left_cancel h

theorem neg_zero : -(0 : R) = 0 := by
  apply add_left_cancel (a := (0 : R))
  rw [F.add_neg_cancel, add_zero]

theorem neg_neg (a : R) : -(-a) = a := by
  apply add_left_cancel (a := -a)
  rw [F.add_neg_cancel, neg_add_cancel]

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  apply add_left_cancel (a := a + b)
  rw [F.add_neg_cancel]
  symm
  calc (a + b) + (-a + -b)
      = a + (b + (-b + -a)) := by rw [F.add_assoc, F.add_comm (-a) (-b)]
    _ = a + ((b + -b) + -a) := by rw [← F.add_assoc b (-b) (-a)]
    _ = a + (0 + -a) := by rw [F.add_neg_cancel]
    _ = a + -a := by rw [F.zero_add]
    _ = 0 := F.add_neg_cancel a

theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (a := a * 0)
  rw [← F.left_distrib, add_zero, add_zero]

theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [F.mul_comm, mul_zero]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  apply add_left_cancel (a := a * b)
  rw [← F.left_distrib, F.add_neg_cancel, mul_zero, F.add_neg_cancel]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [F.mul_comm, mul_neg, F.mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [sub_eq_add_neg, F.left_distrib, mul_neg, ← sub_eq_add_neg]

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib, neg_mul, ← sub_eq_add_neg]

theorem sub_self (a : R) : a - a = 0 := F.add_neg_cancel a

theorem add_sub_cancel (a b : R) : (a + b) - b = a := by
  rw [sub_eq_add_neg, F.add_assoc, F.add_neg_cancel, add_zero]

theorem sub_add_cancel (a b : R) : (a - b) + b = a := by
  rw [sub_eq_add_neg, F.add_assoc, neg_add_cancel, add_zero]

theorem inv_mul_cancel {a : R} (ha : a ≠ 0) : inv a * a = 1 := by
  rw [F.mul_comm, F.mul_inv_cancel a ha]

theorem div_self {a : R} (ha : a ≠ 0) : a / a = 1 := F.mul_inv_cancel a ha

theorem div_mul_cancel {a b : R} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [div_eq_mul_inv, F.mul_assoc, inv_mul_cancel hb, mul_one]

theorem mul_div_cancel {a b : R} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [div_eq_mul_inv, F.mul_assoc, F.mul_inv_cancel b hb, mul_one]

theorem mul_div_assoc (a b c : R) : a * (b / c) = (a * b) / c := by
  rw [div_eq_mul_inv, div_eq_mul_inv, F.mul_assoc]

theorem div_mul_div (a b c d : R) {hb : b ≠ 0} {hd : d ≠ 0} :
    (a / b) * (c / d) = (a * c) / (b * d) := by
  have hbd : b * d ≠ 0 := by
    intro h0
    have h1 : (b * d) * (inv b * inv d) = 0 := by rw [h0, zero_mul]
    have h2 : (b * d) * (inv b * inv d) = 1 := by
      calc (b * d) * (inv b * inv d)
          = (b * inv b) * (d * inv d) := by
            rw [F.mul_assoc, ← F.mul_assoc d (inv b) (inv d), F.mul_comm d (inv b),
                F.mul_assoc (inv b) d (inv d), ← F.mul_assoc]
        _ = 1 * 1 := by rw [F.mul_inv_cancel b hb, F.mul_inv_cancel d hd]
        _ = 1 := F.one_mul 1
    have h01 : (0 : R) = 1 := h1.symm.trans h2
    have hlt := F.zero_lt_one
    rw [F.lt_iff_le_not_ge] at hlt
    exact hlt.2 (by rw [h01]; exact F.le_refl 1)
  have hinv : inv b * inv d = inv (b * d) := by
    have h1 : (b * d) * (inv b * inv d) = (b * d) * inv (b * d) := by
      rw [F.mul_inv_cancel (b * d) hbd]
      calc (b * d) * (inv b * inv d)
          = (b * inv b) * (d * inv d) := by
            rw [F.mul_assoc, ← F.mul_assoc d (inv b) (inv d), F.mul_comm d (inv b),
                F.mul_assoc (inv b) d (inv d), ← F.mul_assoc]
        _ = 1 * 1 := by rw [F.mul_inv_cancel b hb, F.mul_inv_cancel d hd]
        _ = 1 := F.one_mul 1
    have h2 := congrArg (fun x => inv (b * d) * x) h1
    simp only at h2
    rw [← F.mul_assoc (inv (b * d)) (b * d) (inv b * inv d),
        ← F.mul_assoc (inv (b * d)) (b * d) (inv (b * d)),
        inv_mul_cancel hbd, F.one_mul, F.one_mul] at h2
    exact h2
  rw [div_eq_mul_inv, div_eq_mul_inv, div_eq_mul_inv, ← hinv]
  rw [F.mul_assoc, ← F.mul_assoc (inv b) c (inv d), F.mul_comm (inv b) c,
      F.mul_assoc c (inv b) (inv d), ← F.mul_assoc]

-- Basic order lemmas

theorem le_of_lt {a b : R} (h : a < b) : a ≤ b := (F.lt_iff_le_not_ge a b).mp h |>.1

theorem not_le_of_lt {a b : R} (h : a < b) : ¬ (b ≤ a) := (F.lt_iff_le_not_ge a b).mp h |>.2

theorem ne_of_lt {a b : R} (h : a < b) : a ≠ b := by
  intro heq
  exact not_le_of_lt h (by rw [heq]; exact F.le_refl b)

theorem ne_of_gt {a b : R} (h : b < a) : a ≠ b := fun heq => ne_of_lt h heq.symm

theorem lt_irrefl (a : R) : ¬ (a < a) := fun h => not_le_of_lt h (F.le_refl a)

theorem lt_of_le_of_lt {a b c : R} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [F.lt_iff_le_not_ge]
  refine ⟨F.le_trans a b c hab (le_of_lt hbc), ?_⟩
  intro hca
  exact not_le_of_lt hbc (F.le_trans c a b hca hab)

theorem lt_of_lt_of_le {a b c : R} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [F.lt_iff_le_not_ge]
  refine ⟨F.le_trans a b c (le_of_lt hab) hbc, ?_⟩
  intro hca
  exact not_le_of_lt hab (F.le_trans b c a hbc hca)

theorem lt_trans {a b c : R} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab (le_of_lt hbc)

theorem add_le_add_right {a b : R} (c : R) (h : a ≤ b) : a + c ≤ b + c := by
  rw [F.add_comm a c, F.add_comm b c]
  exact F.add_le_add_left a b c h

theorem add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  F.le_trans _ (b + c) _ (add_le_add_right c h1) (F.add_le_add_left c d b h2)

theorem add_lt_add_left {a b : R} (c : R) (h : a < b) : c + a < c + b := by
  rw [F.lt_iff_le_not_ge]
  refine ⟨F.add_le_add_left a b c (le_of_lt h), ?_⟩
  intro hge
  have hba := F.add_le_add_left (c + b) (c + a) (-c) hge
  rw [← F.add_assoc, ← F.add_assoc, neg_add_cancel, F.zero_add, F.zero_add] at hba
  exact not_le_of_lt h hba

theorem add_lt_add_right {a b : R} (c : R) (h : a < b) : a + c < b + c := by
  rw [F.add_comm a c, F.add_comm b c]
  exact add_lt_add_left c h

theorem add_lt_add {a b c d : R} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  lt_trans (add_lt_add_right c h1) (add_lt_add_left b h2)

theorem add_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a + b := by
  have h := add_lt_add ha hb
  rw [add_zero] at h
  exact h

theorem add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h := add_le_add ha hb
  rw [add_zero] at h
  exact h

theorem sub_nonneg_of_le {a b : R} (h : b ≤ a) : (0 : R) ≤ a - b := by
  have h1 := add_le_add_right (-b) h
  rw [F.add_neg_cancel] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ a - b) : b ≤ a := by
  have h1 := add_le_add_right b h
  rw [F.zero_add, sub_add_cancel] at h1
  exact h1

theorem sub_pos_of_lt {a b : R} (h : b < a) : (0 : R) < a - b := by
  have h1 := add_lt_add_right (-b) h
  rw [F.add_neg_cancel] at h1
  exact h1

theorem lt_of_sub_pos {a b : R} (h : (0 : R) < a - b) : b < a := by
  have h1 := add_lt_add_right b h
  rw [F.zero_add, sub_add_cancel] at h1
  exact h1

theorem neg_le_neg {a b : R} (h : a ≤ b) : -b ≤ -a := by
  apply le_of_sub_nonneg
  rw [sub_eq_add_neg, neg_neg, F.add_comm]
  exact sub_nonneg_of_le h

theorem neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : (0 : R) ≤ -a := by
  have h1 := neg_le_neg h
  rw [neg_zero] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) :
    c * a ≤ c * b := by
  apply le_of_sub_nonneg
  rw [← mul_sub]
  exact F.mul_nonneg c (b - a) hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) :
    a * c ≤ b * c := by
  rw [F.mul_comm a c, F.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_le_mul {a b c d : R} (hab : a ≤ b) (hcd : c ≤ d) (hc : (0 : R) ≤ c) (hb : (0 : R) ≤ b) :
    a * c ≤ b * d :=
  F.le_trans _ (b * c) _ (mul_le_mul_of_nonneg_right hab hc) (mul_le_mul_of_nonneg_left hcd hb)

theorem mul_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  rw [F.lt_iff_le_not_ge]
  refine ⟨F.mul_nonneg a b (le_of_lt ha) (le_of_lt hb), ?_⟩
  intro hle
  have h0 : a * b = 0 := F.le_antisymm _ _ hle (F.mul_nonneg a b (le_of_lt ha) (le_of_lt hb))
  have ha0 : a ≠ 0 := ne_of_gt ha
  have hb0 : b = 0 := by
    calc b = 1 * b := (F.one_mul b).symm
      _ = (inv a * a) * b := by rw [inv_mul_cancel ha0]
      _ = inv a * (a * b) := F.mul_assoc _ _ _
      _ = inv a * 0 := by rw [h0]
      _ = 0 := mul_zero _
  exact ne_of_gt hb hb0

theorem mul_lt_mul_of_pos_left {a b c : R} (h : a < b) (hc : (0 : R) < c) :
    c * a < c * b := by
  apply lt_of_sub_pos
  rw [← mul_sub]
  exact mul_pos hc (sub_pos_of_lt h)

theorem mul_lt_mul_of_pos_right {a b c : R} (h : a < b) (hc : (0 : R) < c) :
    a * c < b * c := by
  rw [F.mul_comm a c, F.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem inv_pos {a : R} (ha : (0 : R) < a) : (0 : R) < inv a := by
  rcases F.le_total 0 (inv a) with hpos | hneg
  · rw [F.lt_iff_le_not_ge]
    refine ⟨hpos, ?_⟩
    intro hle
    have h0 : inv a = 0 := F.le_antisymm _ _ hle hpos
    have h1 : a * inv a = 1 := F.mul_inv_cancel a (ne_of_gt ha)
    rw [h0, mul_zero] at h1
    exact ne_of_lt F.zero_lt_one h1
  · exfalso
    have hna : (0 : R) ≤ -(inv a) := neg_nonneg_of_nonpos hneg
    have hmul : (0 : R) ≤ a * (-(inv a)) := F.mul_nonneg a _ (le_of_lt ha) hna
    rw [mul_neg, F.mul_inv_cancel a (ne_of_gt ha)] at hmul
    have h1 : (1 : R) ≤ 0 := by
      have h2 := add_le_add_right (1 : R) hmul
      rw [F.zero_add, neg_add_cancel] at h2
      exact h2
    exact not_le_of_lt F.zero_lt_one h1

theorem inv_nonneg {a : R} (ha : (0 : R) < a) : (0 : R) ≤ inv a := le_of_lt (inv_pos ha)

theorem div_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a / b :=
  mul_pos ha (inv_pos hb)

theorem div_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) < b) : (0 : R) ≤ a / b :=
  F.mul_nonneg a (inv b) ha (inv_nonneg hb)

theorem inv_le_inv_of_le {a b : R} (ha : (0 : R) < a) (hab : a ≤ b) : inv b ≤ inv a := by
  have hb : (0 : R) < b := lt_of_lt_of_le ha hab
  have h1 := mul_le_mul_of_nonneg_left hab (inv_nonneg ha)
  have h2 := mul_le_mul_of_nonneg_right h1 (inv_nonneg hb)
  rw [inv_mul_cancel (ne_of_gt ha), F.one_mul, F.mul_assoc, F.mul_inv_cancel b (ne_of_gt hb), mul_one] at h2
  exact h2

theorem div_le_div_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : (0 : R) < c) :
    a / c ≤ b / c :=
  mul_le_mul_of_nonneg_right hab (inv_nonneg hc)

theorem div_le_div_of_nonneg_left {a b c : R} (ha : (0 : R) ≤ a) (hb : (0 : R) < b) (hbc : b ≤ c) :
    a / c ≤ a / b :=
  mul_le_mul_of_nonneg_left (inv_le_inv_of_le hb hbc) ha

theorem sq_nonneg (a : R) : (0 : R) ≤ sq a := by
  rcases F.le_total 0 a with ha | ha
  · exact F.mul_nonneg a a ha ha
  · have hna : (0 : R) ≤ -a := neg_nonneg_of_nonpos ha
    have h := F.mul_nonneg (-a) (-a) hna hna
    rw [neg_mul_neg] at h
    exact h

theorem two_pos : (0 : R) < two := add_pos F.zero_lt_one F.zero_lt_one
theorem three_pos : (0 : R) < three := add_pos two_pos F.zero_lt_one
theorem four_pos : (0 : R) < four := add_pos two_pos two_pos

theorem sq_le_sq_of_nonneg {a b : R} (ha : (0 : R) ≤ a) (hab : a ≤ b) : sq a ≤ sq b :=
  mul_le_mul hab hab ha (F.le_trans _ _ _ ha hab)

theorem cube_le_cube_of_nonneg {a b : R} (ha : (0 : R) ≤ a) (hab : a ≤ b) : cube a ≤ cube b := by
  have hb : (0 : R) ≤ b := F.le_trans _ _ _ ha hab
  have hsq : sq a ≤ sq b := sq_le_sq_of_nonneg ha hab
  exact mul_le_mul hsq hab ha (F.mul_nonneg b b hb hb)

-- Purely algebraic convexity of `x ↦ x²`, `x ↦ 1/x`, and `x ↦ 1/x²` on `(0, ∞)`!

/-- Algebraic Jensen inequality for `x ↦ x²`: for `t ∈ [0, 1]`,
    `((1 - t) x + t y)² ≤ (1 - t) x² + t y²`. -/
theorem convex_sq (x y t : R) (ht0 : (0 : R) ≤ t) (ht1 : t ≤ 1) :
    sq ((1 - t) * x + t * y) ≤ (1 - t) * sq x + t * sq y := by
  apply le_of_sub_nonneg
  have hdiff : ((1 - t) * sq x + t * sq y) - sq ((1 - t) * x + t * y) =
      t * (1 - t) * sq (x - y) := by
    have h1mt : (1 - t) - sq (1 - t) = t * (1 - t) := by
      unfold sq
      calc (1 - t) - (1 - t) * (1 - t)
          = (1 - t) * 1 - (1 - t) * (1 - t) := by rw [mul_one]
        _ = (1 - t) * (1 - (1 - t)) := (mul_sub _ _ _).symm
        _ = (1 - t) * t := by
            congr 1
            rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, ← F.add_assoc,
                F.add_neg_cancel, F.zero_add]
        _ = t * (1 - t) := F.mul_comm _ _
    have ht_eq : t - sq t = t * (1 - t) := by
      unfold sq
      rw [mul_sub, mul_one]
    unfold sq
    -- Expand both sides via distributivity
    have hL : ((1 - t) * x + t * y) * ((1 - t) * x + t * y) =
        ((1 - t) * (1 - t)) * (x * x) + ((1 - t) * t) * (x * y) +
        ((1 - t) * t) * (x * y) + (t * t) * (y * y) := by
      rw [right_distrib, F.left_distrib, F.left_distrib]
      have p1 : (1 - t) * x * ((1 - t) * x) = ((1 - t) * (1 - t)) * (x * x) := by
        rw [F.mul_assoc, ← F.mul_assoc x (1 - t) x, F.mul_comm x (1 - t),
            F.mul_assoc (1 - t) x x, ← F.mul_assoc]
      have p2 : (1 - t) * x * (t * y) = ((1 - t) * t) * (x * y) := by
        rw [F.mul_assoc, ← F.mul_assoc x t y, F.mul_comm x t, F.mul_assoc t x y, ← F.mul_assoc]
      have p3 : t * y * ((1 - t) * x) = ((1 - t) * t) * (x * y) := by
        rw [F.mul_comm (t * y) ((1 - t) * x)]
        exact p2
      have p4 : t * y * (t * y) = (t * t) * (y * y) := by
        rw [F.mul_assoc, ← F.mul_assoc y t y, F.mul_comm y t, F.mul_assoc t y y, ← F.mul_assoc]
      rw [p1, p2, p3, p4, ← F.add_assoc]
    have hR : t * (1 - t) * ((x - y) * (x - y)) =
        t * (1 - t) * (x * x) - t * (1 - t) * (x * y) -
        t * (1 - t) * (x * y) + t * (1 - t) * (y * y) := by
      have hxy : (x - y) * (x - y) = (x * x - x * y) - x * y + y * y := by
        rw [sub_mul, mul_sub, mul_sub, F.mul_comm y x]
        rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, ← F.add_assoc]
        rfl
      rw [hxy, F.left_distrib, mul_sub, mul_sub]
    rw [hL, hR]
    -- Show LHS - RHS = 0 by rearranging
    apply add_right_cancel (c := ((1 - t) * (1 - t)) * (x * x) + ((1 - t) * t) * (x * y) +
        ((1 - t) * t) * (x * y) + (t * t) * (y * y))
    rw [sub_add_cancel]
    have h1mt' : t * (1 - t) + (1 - t) * (1 - t) = 1 - t := by
      unfold sq at h1mt
      rw [← h1mt, sub_add_cancel]
    have ht' : t * (1 - t) + t * t = t := by
      unfold sq at ht_eq
      rw [← ht_eq, sub_add_cancel]
    have hcomm : (1 - t) * t = t * (1 - t) := F.mul_comm _ _
    rw [hcomm]
    -- Cancel the two `- t*(1-t)*(x*y)` against the two `+ t*(1-t)*(x*y)`
    have hcancel : ∀ u v w : R, (u - v - v + w) + (v + v) = u + w := by
      intro u v w
      calc (u - v - v + w) + (v + v)
          = (u + (-v + -v) + w) + (v + v) := by
            rw [sub_eq_add_neg, sub_eq_add_neg, F.add_assoc u (-v) (-v)]
        _ = u + w + ((-v + -v) + (v + v)) := by
            rw [F.add_assoc u (-v + -v) w, F.add_comm (-v + -v) w, ← F.add_assoc u w (-v + -v),
                F.add_assoc (u + w) (-v + -v) (v + v)]
        _ = u + w + 0 := by
            congr 1
            rw [F.add_assoc (-v) (-v) (v + v), ← F.add_assoc (-v) v v, neg_add_cancel,
                F.zero_add, neg_add_cancel]
        _ = u + w := add_zero _
    -- Group terms
    have hgrp :
        (t * (1 - t) * (x * x) - t * (1 - t) * (x * y) - t * (1 - t) * (x * y) + t * (1 - t) * (y * y)) +
        ((1 - t) * (1 - t) * (x * x) + t * (1 - t) * (x * y) + t * (1 - t) * (x * y) + t * t * (y * y))
      = (t * (1 - t) + (1 - t) * (1 - t)) * (x * x) + (t * (1 - t) + t * t) * (y * y) := by
      let A := t * (1 - t) * (x * x)
      let B := t * (1 - t) * (x * y)
      let C := t * (1 - t) * (y * y)
      let D := (1 - t) * (1 - t) * (x * x)
      let E := t * t * (y * y)
      have h2 : D + B + B + E = (D + E) + (B + B) := by
        calc D + B + B + E
            = D + (B + B) + E := by rw [F.add_assoc D B B]
          _ = D + ((B + B) + E) := F.add_assoc _ _ _
          _ = D + (E + (B + B)) := by rw [F.add_comm (B + B) E]
          _ = (D + E) + (B + B) := (F.add_assoc _ _ _).symm
      change (A - B - B + C) + (D + B + B + E) = _
      rw [h2]
      calc (A - B - B + C) + ((D + E) + (B + B))
          = ((A - B - B + C) + (B + B)) + (D + E) := by
            rw [F.add_comm (D + E) (B + B), ← F.add_assoc]
        _ = (A + C) + (D + E) := by rw [hcancel A B C]
        _ = (A + D) + (C + E) := by
            rw [F.add_assoc A C (D + E), ← F.add_assoc C D E, F.add_comm C D,
                F.add_assoc D C E, ← F.add_assoc A D (C + E)]
        _ = (t * (1 - t) + (1 - t) * (1 - t)) * (x * x) + (t * (1 - t) + t * t) * (y * y) := by
            rw [← right_distrib (t * (1 - t)) ((1 - t) * (1 - t)) (x * x),
                ← right_distrib (t * (1 - t)) (t * t) (y * y)]
    rw [hgrp, h1mt', ht']
  rw [hdiff]
  exact F.mul_nonneg _ _ (F.mul_nonneg t (1 - t) ht0 (sub_nonneg_of_le ht1)) (sq_nonneg (x - y))

/-- Purely algebraic convexity of `x ↦ 1/x` on `(0, ∞)`:
    for `a, b > 0` and `t ∈ [0, 1]`, `1 / ((1 - t) a + t b) ≤ (1 - t)/a + t/b`. -/
theorem convex_inv (a b t : R) (ha : (0 : R) < a) (hb : (0 : R) < b)
    (ht0 : (0 : R) ≤ t) (ht1 : t ≤ 1) :
    inv ((1 - t) * a + t * b) ≤ (1 - t) * inv a + t * inv b := by
  have h1mt : (0 : R) ≤ 1 - t := sub_nonneg_of_le ht1
  have hab_pos : (0 : R) < (1 - t) * a + t * b := by
    rcases F.le_total a b with hle | hle
    · have h1 : a ≤ (1 - t) * a + t * b := by
        calc a = (1 - t) * a + t * a := by rw [← right_distrib, sub_add_cancel, F.one_mul]
          _ ≤ (1 - t) * a + t * b := F.add_le_add_left _ _ _ (mul_le_mul_of_nonneg_left hle ht0)
      exact lt_of_lt_of_le ha h1
    · have h1 : b ≤ (1 - t) * a + t * b := by
        calc b = (1 - t) * b + t * b := by rw [← right_distrib, sub_add_cancel, F.one_mul]
          _ ≤ (1 - t) * a + t * b := add_le_add_right _ (mul_le_mul_of_nonneg_left hle h1mt)
      exact lt_of_lt_of_le hb h1
  -- Equivalent to: 1 ≤ ((1-t)a + tb) * ((1-t)/a + t/b)
  have hprod : (1 : R) ≤ ((1 - t) * a + t * b) * ((1 - t) * inv a + t * inv b) := by
    -- ((1-t)a + tb)*((1-t)/a + t/b) - 1 = t(1-t) * (a - b)² / (a*b) ≥ 0
    have hden_pos : (0 : R) < a * b := mul_pos ha hb
    have hdiff : ((1 - t) * a + t * b) * ((1 - t) * inv a + t * inv b) - 1 =
        t * (1 - t) * sq (a - b) * inv (a * b) := by
      have ha0 : a ≠ 0 := ne_of_gt ha
      have hb0 : b ≠ 0 := ne_of_gt hb
      have hab0 : a * b ≠ 0 := ne_of_gt hden_pos
      -- Multiply both sides by (a * b)
      have hmul : (((1 - t) * a + t * b) * ((1 - t) * inv a + t * inv b) - 1) * (a * b) =
          (t * (1 - t) * sq (a - b) * inv (a * b)) * (a * b) := by
        rw [F.mul_assoc _ (inv (a * b)) (a * b), inv_mul_cancel hab0, mul_one]
        rw [sub_mul, F.one_mul]
        -- ((1-t)a + tb) * (((1-t)/a + t/b) * (ab)) = ((1-t)a + tb) * ((1-t)b + ta)
        have hrhs : ((1 - t) * inv a + t * inv b) * (a * b) = (1 - t) * b + t * a := by
          rw [right_distrib]
          have t1 : (1 - t) * inv a * (a * b) = (1 - t) * b := by
            rw [F.mul_assoc (1 - t) (inv a) (a * b), ← F.mul_assoc (inv a) a b,
                inv_mul_cancel ha0, F.one_mul]
          have t2 : t * inv b * (a * b) = t * a := by
            rw [F.mul_comm a b, F.mul_assoc t (inv b) (b * a), ← F.mul_assoc (inv b) b a,
                inv_mul_cancel hb0, F.one_mul]
          rw [t1, t2]
        rw [F.mul_assoc, hrhs]
        -- Now prove: ((1-t)a + tb)*((1-t)b + ta) - ab = t(1-t)(a-b)²
        have h1 : ((1 - t) * a + t * b) * ((1 - t) * b + t * a) =
            ((1 - t) * (1 - t) + t * t) * (a * b) + t * (1 - t) * (a * a + b * b) := by
          rw [right_distrib, F.left_distrib, F.left_distrib]
          have p1 : (1 - t) * a * ((1 - t) * b) = ((1 - t) * (1 - t)) * (a * b) := by
            rw [F.mul_assoc, ← F.mul_assoc a (1 - t) b, F.mul_comm a (1 - t),
                F.mul_assoc (1 - t) a b, ← F.mul_assoc]
          have p2 : (1 - t) * a * (t * a) = t * (1 - t) * (a * a) := by
            rw [F.mul_assoc, ← F.mul_assoc a t a, F.mul_comm a t, F.mul_assoc t a a,
                ← F.mul_assoc, F.mul_comm (1 - t) t]
          have p3 : t * b * ((1 - t) * b) = t * (1 - t) * (b * b) := by
            rw [F.mul_assoc, ← F.mul_assoc b (1 - t) b, F.mul_comm b (1 - t),
                F.mul_assoc (1 - t) b b, ← F.mul_assoc]
          have p4 : t * b * (t * a) = (t * t) * (a * b) := by
            rw [F.mul_assoc, ← F.mul_assoc b t a, F.mul_comm b t, F.mul_assoc t b a,
                F.mul_comm b a, ← F.mul_assoc]
          rw [p1, p2, p3, p4, right_distrib, F.left_distrib]
          let X1 := (1 - t) * (1 - t) * (a * b)
          let X2 := t * (1 - t) * (a * a)
          let X3 := t * (1 - t) * (b * b)
          let X4 := t * t * (a * b)
          change (X1 + X2) + (X3 + X4) = (X1 + X4) + (X2 + X3)
          calc (X1 + X2) + (X3 + X4)
              = X1 + (X2 + (X3 + X4)) := F.add_assoc _ _ _
            _ = X1 + ((X2 + X3) + X4) := by rw [← F.add_assoc X2 X3 X4]
            _ = X1 + (X4 + (X2 + X3)) := by rw [F.add_comm (X2 + X3) X4]
            _ = (X1 + X4) + (X2 + X3) := (F.add_assoc _ _ _).symm
        have h2 : (1 - t) * (1 - t) + t * t - 1 = -(t * (1 - t) + t * (1 - t)) := by
          have hs : (1 - t) + t = 1 := sub_add_cancel 1 t
          have hsq1 : ((1 - t) + t) * ((1 - t) + t) = 1 := by rw [hs, F.one_mul]
          rw [right_distrib, F.left_distrib, F.left_distrib, F.mul_comm (1 - t) t] at hsq1
          -- ((1-t)² + t(1-t)) + (t(1-t) + t²) = 1
          have hre : ((1 - t) * (1 - t) + t * t) + (t * (1 - t) + t * (1 - t)) = 1 := by
            let U := (1 - t) * (1 - t)
            let V := t * (1 - t)
            let W := t * t
            change (U + W) + (V + V) = 1
            calc (U + W) + (V + V)
                = U + (W + (V + V)) := F.add_assoc _ _ _
              _ = U + ((V + V) + W) := by rw [F.add_comm W (V + V)]
              _ = U + (V + (V + W)) := by rw [F.add_assoc V V W]
              _ = (U + V) + (V + W) := (F.add_assoc _ _ _).symm
              _ = 1 := hsq1
          apply add_right_cancel (c := t * (1 - t) + t * (1 - t))
          rw [neg_add_cancel]
          rw [sub_eq_add_neg, F.add_assoc, F.add_comm (-1 : R), ← F.add_assoc, hre, F.add_neg_cancel]
        rw [h1]
        have hsub : ((1 - t) * (1 - t) + t * t) * (a * b) + t * (1 - t) * (a * a + b * b) - a * b =
            (((1 - t) * (1 - t) + t * t) - 1) * (a * b) + t * (1 - t) * (a * a + b * b) := by
          rw [sub_mul ((1 - t) * (1 - t) + t * t) 1 (a * b), F.one_mul,
              sub_eq_add_neg, sub_eq_add_neg (((1 - t) * (1 - t) + t * t) * (a * b)) (a * b),
              F.add_assoc, F.add_comm (t * (1 - t) * (a * a + b * b)) (-(a * b)), ← F.add_assoc]
        rw [hsub, h2, neg_mul, right_distrib]
        unfold sq
        have hab2 : (a - b) * (a - b) = (a * a + b * b) + (-(a * b) + -(a * b)) := by
          rw [sub_mul, mul_sub, mul_sub, F.mul_comm b a]
          rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg]
          let P := a * a
          let Q := -(a * b)
          let S := b * b
          change (P + Q) + (Q + S) = (P + S) + (Q + Q)
          calc (P + Q) + (Q + S)
              = P + (Q + (Q + S)) := F.add_assoc _ _ _
            _ = P + ((Q + Q) + S) := by rw [← F.add_assoc Q Q S]
            _ = P + (S + (Q + Q)) := by rw [F.add_comm (Q + Q) S]
            _ = (P + S) + (Q + Q) := (F.add_assoc _ _ _).symm
        rw [hab2, F.left_distrib (t * (1 - t)) (a * a + b * b),
            F.left_distrib (t * (1 - t)) (-(a * b)) (-(a * b)), mul_neg, neg_add, F.add_comm]
      have hmul2 := congrArg (fun x => x * inv (a * b)) hmul
      simp only at hmul2
      rw [F.mul_assoc, F.mul_inv_cancel (a * b) hab0, mul_one,
          F.mul_assoc, F.mul_inv_cancel (a * b) hab0, mul_one] at hmul2
      exact hmul2
    apply le_of_sub_nonneg
    rw [hdiff]
    exact F.mul_nonneg _ _ (F.mul_nonneg _ _ (F.mul_nonneg t (1 - t) ht0 h1mt) (sq_nonneg (a - b)))
      (inv_nonneg hden_pos)
  have hfinal := mul_le_mul_of_nonneg_left hprod (inv_nonneg hab_pos)
  rw [mul_one, ← F.mul_assoc, inv_mul_cancel (ne_of_gt hab_pos), F.one_mul] at hfinal
  exact hfinal

/-- Purely algebraic convexity of `x ↦ 1/x²` on `(0, ∞)`:
    for `a, b > 0` and `t ∈ [0, 1]`, `1 / ((1 - t) a + t b)² ≤ (1 - t)/a² + t/b²`. -/
theorem convex_inv_sq (a b t : R) (ha : (0 : R) < a) (hb : (0 : R) < b)
    (ht0 : (0 : R) ≤ t) (ht1 : t ≤ 1) :
    sq (inv ((1 - t) * a + t * b)) ≤ (1 - t) * sq (inv a) + t * sq (inv b) := by
  have h1 := convex_inv a b t ha hb ht0 ht1
  have h1mt : (0 : R) ≤ 1 - t := sub_nonneg_of_le ht1
  have hab_pos : (0 : R) < (1 - t) * a + t * b := by
    rcases F.le_total a b with hle | hle
    · exact lt_of_lt_of_le ha (by
        calc a = (1 - t) * a + t * a := by rw [← right_distrib, sub_add_cancel, F.one_mul]
          _ ≤ (1 - t) * a + t * b := F.add_le_add_left _ _ _ (mul_le_mul_of_nonneg_left hle ht0))
    · exact lt_of_lt_of_le hb (by
        calc b = (1 - t) * b + t * b := by rw [← right_distrib, sub_add_cancel, F.one_mul]
          _ ≤ (1 - t) * a + t * b := add_le_add_right _ (mul_le_mul_of_nonneg_left hle h1mt))
  have hsq1 : sq (inv ((1 - t) * a + t * b)) ≤ sq ((1 - t) * inv a + t * inv b) :=
    sq_le_sq_of_nonneg (inv_nonneg hab_pos) h1
  have hsq2 : sq ((1 - t) * inv a + t * inv b) ≤ (1 - t) * sq (inv a) + t * sq (inv b) :=
    convex_sq (inv a) (inv b) t ht0 ht1
  exact F.le_trans _ _ _ hsq1 hsq2

end LOF

end HQSWTailLemma
