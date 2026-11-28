/-!
# Exact Positive-Denominator Rational Arithmetic (`Q`)

Pure Lean 4 core (zero Mathlib, zero `native_decide`, zero `sorry`, zero `Classical.choice`).
Used for kernel-verified (`decide`) concrete rational witness checks from `cap_alpha025.json`
and explicit Mellin exponent / Panel-0 high-frequency envelope inequalities.
-/

namespace HQSWTailLemma

/-- Exact positive-denominator rational number reducing directly in the Lean 4 `Int` kernel. -/
structure Q where
  num : Int
  den : Int
  hden : den > 0

namespace Q

def add (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.hden b.hden⟩

def neg (a : Q) : Q :=
  ⟨-a.num, a.den, a.hden⟩

def sub (a b : Q) : Q :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.hden b.hden⟩

def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.hden b.hden⟩

/-- Division by a strictly positive rational `b` (`b.num > 0`). -/
def divPos (a b : Q) (hb : b.num > 0) : Q :=
  ⟨a.num * b.den, a.den * b.num, Int.mul_pos a.hden hb⟩

def sq (a : Q) : Q := mul a a

def lt (a b : Q) : Prop := a.num * b.den < b.num * a.den
def le (a b : Q) : Prop := a.num * b.den ≤ b.num * a.den
def eqv (a b : Q) : Prop := a.num * b.den = b.num * a.den

instance : Add Q := ⟨Q.add⟩
instance : Neg Q := ⟨Q.neg⟩
instance : Sub Q := ⟨Q.sub⟩
instance : Mul Q := ⟨Q.mul⟩
instance : LT Q := ⟨Q.lt⟩
instance : LE Q := ⟨Q.le⟩

instance (a b : Q) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.num * b.den < b.num * a.den))

instance (a b : Q) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.num * b.den ≤ b.num * a.den))

instance (a b : Q) : Decidable (Q.eqv a b) :=
  inferInstanceAs (Decidable (a.num * b.den = b.num * a.den))

def ofInt (n : Int) : Q := ⟨n, 1, by decide⟩
def q0 : Q := ofInt 0
def q1 : Q := ofInt 1
def q2 : Q := ofInt 2
def q3 : Q := ofInt 3
def q4 : Q := ofInt 4
def qHalf : Q := ⟨1, 2, by decide⟩
def qQuarter : Q := ⟨1, 4, by decide⟩
def qThreeQuarters : Q := ⟨3, 4, by decide⟩
def qThreeEighths : Q := ⟨3, 8, by decide⟩

end Q

end HQSWTailLemma
