import bench.tilelang.examples.families.Layout

/-! C2. Execute the actual increasing sequence of pair updates. In-place
mode reads the current row. The proof shows that every pair is still fresh
at the time it is read, even with an interleaved layout. -/
namespace VeriTile.Bench.TileLang.Examples.Families
noncomputable section

def pairStep (ip il conj : Bool) (h rows pos k : Nat)
    (x : Nat → ℝ) (cos sin : Nat → Nat → ℝ) (prev : Nat → ℝ) (col : Nat) : ℝ :=
  let v := pairValues il conj h rows pos k (if ip then prev else x) cos sin
  if col = left il k then v.1 else if col = right il h k then v.2 else prev col

def runPairs (ip il conj : Bool) (h rows pos : Nat)
    (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ) : Nat → Nat → ℝ
  | 0 => entry
  | k+1 => pairStep ip il conj h rows pos k x cos sin (runPairs ip il conj h rows pos x entry cos sin k)

theorem runPairs_prefix (ip il conj : Bool) (h rows pos : Nat)
    (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ)
    (hAlias : ip = Bool.true → entry = x) (k : Nat) (hk : k ≤ h) (col : Nat) :
    runPairs ip il conj h rows pos x entry cos sin k col =
      if col < 2*h ∧ pairAt il h col < k then rotaryRow il conj h rows pos x entry cos sin col
      else entry col := by
  induction k generalizing col with
  | zero => simp [runPairs]
  | succ k ih =>
    obtain ⟨hl, hr, hne, pl, pr⟩ := pair_bounds il h k hk
    have fresh (j : Nat) (pj : pairAt il h j = k) :
        (if ip then runPairs ip il conj h rows pos x entry cos sin k else x) j = x j := by
      cases ip
      · rfl
      · simp only [↓reduceIte]
        rw [ih (by omega) j]
        simp [pj, hAlias rfl]
    rw [runPairs, pairStep]
    have h1 := fresh _ pl
    have h2 := fresh _ pr
    by_cases l : col = left il k
    · subst col
      simp only [pairValues, h1, h2, hl, pl, rotaryRow, hne.symm, ↓reduceIte, Nat.lt_succ_self,
        and_self]
    by_cases r : col = right il h k
    · subst col
      simp only [pairValues, h1, h2, hr, pr, rotaryRow, l, ↓reduceIte, Nat.lt_succ_self, and_self]
    have unchanged : (col < 2*h ∧ pairAt il h col < k+1) ↔ (col < 2*h ∧ pairAt il h col < k) := by
      by_cases hc : col < 2*h
      · have p : pairAt il h col ≠ k := by
          intro eq
          obtain ⟨_, a, b⟩ := pair_partition il h col hc
          rw [eq] at a b
          by_cases second : isSecond il h col
          · exact r (a.mp second).symm
          · exact l (b.mp second).symm
        omega
      · simp [hc]
    simp only [l, r, ↓reduceIte, ih (by omega) col, unchanged]

/-- Both metadata channels are interpreted after decoding the signed words.
Fixed batches and scalar shifts use no metadata read. Empty batches have no
valid row. Every active row retains the entry suffix and gives the same
result as simultaneous reads from the initial tensor. -/
theorem rotary_dispatch (ip il conj : Bool) (h rows fixed scalar b row head total : Nat)
    (cu shifts : Option (Nat → Nat)) (x entry : Nat → Nat → Nat → ℝ)
    (cos sin : Nat → Nat → ℝ) (hAlias : ip = Bool.true → entry = x)
    (active : row < startAt cu fixed (b+1) - startAt cu fixed b)
    (bound : startAt cu fixed (b+1) ≤ total) (col : Nat) :
    let token := startAt cu fixed b + row
    let pos := row + shiftAt shifts scalar b
    token < total ∧
    runPairs ip il conj h rows pos (x token head) (entry token head) cos sin h col =
      rotaryRow il conj h rows pos (x token head) (entry token head) cos sin col := by
  intro token pos
  have ha : ip = Bool.true → entry token head = x token head := fun h => by rw [hAlias h]
  refine ⟨by unfold token; omega, ?_⟩
  rw [runPairs_prefix ip il conj _ _ _ _ _ _ _ ha _ le_rfl]
  by_cases hc : col < 2*h
  · rw [if_pos ⟨hc, (pair_partition il h col hc).1⟩]
  · simp [hc, rotaryRow]

#axiomsClean rotary_dispatch
end
end VeriTile.Bench.TileLang.Examples.Families
