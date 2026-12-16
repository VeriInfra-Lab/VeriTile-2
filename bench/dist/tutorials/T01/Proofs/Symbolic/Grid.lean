import bench.dist.tutorials.T01.Proofs.Symbolic.SourceCursor
import bench.dist.tutorials.T01.Proofs.Symbolic.Payload

/-! #1809. The phase map uses the predecessor rank and the actual number of items visiting each slot. -/

namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open VeriTile.Bench.T01.Fixed.SlotProtocol (Cursors Ordered copies)

variable {g : Cfg}

/-- The unique producer CTA targeting slot `p` on destination rank `d`. -/
def prodCTA (d : Fin g.n) (p : Fin slots) : CTA g :=
  (prevRank g d,
   ⟨p.val % producers, Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < producers)) (by decide : producers < producers + consumers)⟩)

/-- The unique consumer CTA serving slot `p` on destination rank `d`. -/
def consCTA (d : Fin g.n) (p : Fin slots) : CTA g :=
  (d, ⟨producers + p.val % consumers, by
    have h : p.val % consumers < consumers := Nat.mod_lt _ (by decide : 0 < consumers)
    unfold producers consumers at h ⊢; omega⟩)

theorem prodCTA_isProd (d : Fin g.n) (p : Fin slots) : isProd (prodCTA d p) = Bool.true := by
  simp [isProd, prodCTA, producers]
  omega

theorem consCTA_isProd (d : Fin g.n) (p : Fin slots) : isProd (consCTA d p) = Bool.false := by
  simp [isProd, consCTA, producers]

theorem prodCTA_dest (d : Fin g.n) (p : Fin slots) : destRank (prodCTA d p) = d := by
  have hp : p.val % producers < producers := Nat.mod_lt _ (by decide)
  simp [destRank, prodCTA, hp, nextRank_prevRank]

theorem consCTA_dest (d : Fin g.n) (p : Fin slots) : destRank (consCTA d p) = d := by
  apply Fin.ext
  simp [destRank, consCTA, producers]

theorem prodCTA_owns (d : Fin g.n) (p : Fin slots) :
    p.val % strideOf (prodCTA d p) = rolePid (prodCTA d p) := by
  have hp : p.val % producers < producers := Nat.mod_lt _ (by decide)
  simp [strideOf, rolePid, prodCTA, hp]

theorem consCTA_owns (d : Fin g.n) (p : Fin slots) :
    p.val % strideOf (consCTA d p) = rolePid (consCTA d p) := by
  have hp : p.val % consumers < consumers := Nat.mod_lt _ (by decide)
  simp [strideOf, rolePid, consCTA, producers]

theorem prodCTA_of_cta {q : CTA g} (hp : isProd q = Bool.true) (j : Nat) :
    prodCTA (destRank q) ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ = q := by
  have hlt : q.2.val < producers := by simpa [isProd] using hp
  apply Prod.ext
  · simp [destRank, hlt, prodCTA, prevRank_nextRank]
  · apply Fin.ext
    simp only [prodCTA, itemOf, rolePid, strideOf, producers, slots] at hlt ⊢
    simp [hlt]

theorem consCTA_of_cta {q : CTA g} (hp : isProd q = Bool.false) (j : Nat) :
    consCTA (destRank q) ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ = q := by
  have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hp
  have hlt : q.2.val < producers + consumers := q.2.isLt
  rcases q with ⟨⟨r, hr⟩, ⟨pid, hpid⟩⟩
  simp only [consCTA, destRank, itemOf, rolePid, strideOf, producers, consumers, slots] at hge hlt ⊢
  ext
  · simp [hge]
  · simp [hge]; omega

/-- Role-local cursor count projected for slot `p < 32` from CTA `q`'s discrete phase. -/
def slotCursor (q : CTA g) (ph : Phase) (p : Nat) : Nat :=
  match ph with
  | .entry => 0
  | .done => 3 * ((g.D + 31 - p) / 32)
  | .iter j k =>
    let i := itemOf q j
    let curSlot := i % 32
    let g := i / 32
    if p = curSlot then
      match k with
      | .waitWait => 3 * g
      | .waitReady => 3 * g + 1
      | .setReady => 3 * (g + 1)
      | _ => 3 * g + 2
    else
      3 * (if p < curSlot then g + 1 else g)

/-- Project the CTA phases onto the per-rank slot grid. -/
def gridOf (ph : CTA g → Phase) : Grid g := fun (d, p) =>
  if h : p < slots then
    ⟨slotCursor (prodCTA d ⟨p, h⟩) (ph (prodCTA d ⟨p, h⟩)) p,
     slotCursor (consCTA d ⟨p, h⟩) (ph (consCTA d ⟨p, h⟩)) p⟩
  else ⟨0, 0⟩

theorem gridOf_init : gridOf (g := g) (fun _ => .entry) = fun _ => ⟨0, 0⟩ := by
  funext ⟨d, p⟩
  by_cases h : p < slots <;> simp [gridOf, slotCursor, h]

theorem gridOf_done (ph : CTA g → Phase) (hall : ∀ q, ph q = .done) (d : Fin g.n) (p : Fin slots) :
    gridOf ph (d, p.val) = ⟨3 * ((g.D + 31 - p.val) / 32), 3 * ((g.D + 31 - p.val) / 32)⟩ := by
  simp [gridOf, p.isLt, hall, slotCursor]

theorem slotCursor_entry_to_wait0 (q : CTA g) {p : Nat} (hp : p < 32)
    (hown : p % strideOf q = rolePid q) :
    slotCursor q (.iter 0 .waitWait) p = slotCursor q .entry p := by
  have hq := q.2.isLt
  unfold rolePid strideOf producers consumers at hown
  unfold slotCursor itemOf rolePid strideOf producers consumers
  by_cases hlt : q.2.val < 16
  · simp only [hlt, ite_true] at hown ⊢
    split <;> (try split) <;> omega
  · simp only [hlt, ite_false] at hown ⊢
    split <;> (try split) <;> omega

theorem slotCursor_setReady_to_next (q : CTA g) {j : Nat} (_hnext : j + 1 < iterCount q)
    {p : Nat} (hp : p < 32) (hown : p % strideOf q = rolePid q) :
    slotCursor q (.iter (j + 1) .waitWait) p = slotCursor q (.iter j .setReady) p := by
  have hq := q.2.isLt
  unfold rolePid strideOf producers consumers at hown
  unfold slotCursor itemOf rolePid strideOf producers consumers
  by_cases hlt : q.2.val < 16
  · simp only [hlt, ite_true] at hown ⊢
    split <;> split <;> (try split) <;> (try split) <;> omega
  · simp only [hlt, ite_false] at hown ⊢
    split <;> split <;> (try split) <;> (try split) <;> omega

theorem slotCursor_setReady_to_done (q : CTA g) {j : Nat} (hlast : j + 1 = iterCount q)
    {p : Nat} (hp : p < 32) (hown : p % strideOf q = rolePid q) :
    slotCursor q .done p = slotCursor q (.iter j .setReady) p := by
  have hq := q.2.isLt
  have hcnt := hlast
  unfold iterCount rolePid strideOf producers consumers at hcnt
  unfold rolePid strideOf producers consumers at hown
  unfold slotCursor itemOf rolePid strideOf producers consumers
  by_cases hlt : q.2.val < 16
  · simp only [hlt, ite_true] at hcnt hown ⊢
    split <;> (try split) <;> omega
  · simp only [hlt, ite_false] at hcnt hown ⊢
    split <;> (try split) <;> omega

theorem gridOf_update_same (ph : CTA g → Phase) (q : CTA g) (ph' : Phase)
    (hsame : ∀ p : Nat, p < 32 → p % strideOf q = rolePid q → slotCursor q ph' p = slotCursor q (ph q) p) :
    gridOf (Function.update ph q ph') = gridOf ph := by
  funext ⟨d, p⟩
  by_cases h : p < slots
  · simp only [gridOf, h, dite_true]
    have hp32 : p < 32 := h
    congr 1
    · by_cases eq : prodCTA d ⟨p, h⟩ = q
      · rw [eq, Function.update_self]; exact hsame p hp32 (eq ▸ prodCTA_owns d ⟨p, h⟩)
      · rw [Function.update_of_ne eq]
    · by_cases eq : consCTA d ⟨p, h⟩ = q
      · rw [eq, Function.update_self]; exact hsame p hp32 (eq ▸ consCTA_owns d ⟨p, h⟩)
      · rw [Function.update_of_ne eq]
  · simp [gridOf, h]

theorem gridOf_update_atSlot_prod (ph : CTA g → Phase) (q : CTA g) (hp : isProd q = Bool.true)
    (j : Nat) (k1 k2 : StepKind) (hq : ph q = .iter j k1)
    (hadv : slotCursor q (.iter j k2) (itemOf q j % 32) = slotCursor q (.iter j k1) (itemOf q j % 32) + 1) :
    let d := destRank q
    let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    gridOf (Function.update ph q (.iter j k2)) =
      Function.update (gridOf ph) (d, pos.val) { gridOf ph (d, pos.val) with producer := (gridOf ph (d, pos.val)).producer + 1 } := by
  dsimp only
  let d := destRank q
  let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  funext ⟨r, p⟩
  by_cases hkey : (r, p) = (d, pos.val)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hkey
    have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
    have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ ≠ q := by
      intro eq; have h1 := consCTA_isProd d ⟨pos.val, h⟩; rw [eq, hp] at h1; cases h1
    have hkeyEq : (d, pos.val) = (destRank q, itemOf q j % slots) := rfl
    rw [hkeyEq, Function.update_self, ← hkeyEq]
    simp only [gridOf, pos.isLt, dite_true]
    rw [hpc pos.isLt, Function.update_self, Function.update_of_ne (hcc pos.isLt), hq]
    have h1 : slotCursor q (.iter j k2) pos.val = slotCursor q (.iter j k1) pos.val + 1 := hadv
    rw [h1]
  · rw [Function.update_of_ne hkey]
    by_cases h : p < slots
    · simp only [gridOf, h, dite_true]
      congr 1
      · by_cases eq : prodCTA r ⟨p, h⟩ = q
        · rw [eq, Function.update_self, hq]
          have hne : p ≠ itemOf q j % 32 := by
            intro hp_eq
            apply hkey
            have hrd : r = d := by rw [← prodCTA_dest r ⟨p, h⟩, eq]
            exact Prod.ext hrd hp_eq
          simp [slotCursor, hne]
        · rw [Function.update_of_ne eq]
      · have hne : consCTA r ⟨p, h⟩ ≠ q := by
          intro eq; have h1 := consCTA_isProd r ⟨p, h⟩; rw [eq, hp] at h1; cases h1
        rw [Function.update_of_ne hne]
    · simp [gridOf, h]

theorem gridOf_update_atSlot_cons (ph : CTA g → Phase) (q : CTA g) (hp : isProd q = Bool.false)
    (j : Nat) (k1 k2 : StepKind) (hq : ph q = .iter j k1)
    (hadv : slotCursor q (.iter j k2) (itemOf q j % 32) = slotCursor q (.iter j k1) (itemOf q j % 32) + 1) :
    let d := destRank q
    let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    gridOf (Function.update ph q (.iter j k2)) =
      Function.update (gridOf ph) (d, pos.val) { gridOf ph (d, pos.val) with consumer := (gridOf ph (d, pos.val)).consumer + 1 } := by
  dsimp only
  let d := destRank q
  let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  funext ⟨r, p⟩
  by_cases hkey : (r, p) = (d, pos.val)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hkey
    have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hp j
    have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ ≠ q := by
      intro eq; have h1 := prodCTA_isProd d ⟨pos.val, h⟩; rw [eq, hp] at h1; cases h1
    have hkeyEq : (d, pos.val) = (destRank q, itemOf q j % slots) := rfl
    rw [hkeyEq, Function.update_self, ← hkeyEq]
    simp only [gridOf, pos.isLt, dite_true]
    rw [hcc pos.isLt, Function.update_self, Function.update_of_ne (hpc pos.isLt), hq]
    have h1 : slotCursor q (.iter j k2) pos.val = slotCursor q (.iter j k1) pos.val + 1 := hadv
    rw [h1]
  · rw [Function.update_of_ne hkey]
    by_cases h : p < slots
    · simp only [gridOf, h, dite_true]
      congr 1
      · have hne : prodCTA r ⟨p, h⟩ ≠ q := by
          intro eq; have h1 := prodCTA_isProd r ⟨p, h⟩; rw [eq, hp] at h1; cases h1
        rw [Function.update_of_ne hne]
      · by_cases eq : consCTA r ⟨p, h⟩ = q
        · rw [eq, Function.update_self, hq]
          have hne : p ≠ itemOf q j % 32 := by
            intro hp_eq
            apply hkey
            have hrd : r = d := by rw [← consCTA_dest r ⟨p, h⟩, eq]
            exact Prod.ext hrd hp_eq
          simp [slotCursor, hne]
        · rw [Function.update_of_ne eq]
    · simp [gridOf, h]

#axiomsClean prodCTA_isProd
#print_trust_assumptions prodCTA_isProd
#axiomsClean consCTA_isProd
#print_trust_assumptions consCTA_isProd
#axiomsClean prodCTA_dest
#print_trust_assumptions prodCTA_dest
#axiomsClean consCTA_dest
#print_trust_assumptions consCTA_dest
#axiomsClean prodCTA_owns
#print_trust_assumptions prodCTA_owns
#axiomsClean consCTA_owns
#print_trust_assumptions consCTA_owns
#axiomsClean prodCTA_of_cta
#print_trust_assumptions prodCTA_of_cta
#axiomsClean consCTA_of_cta
#print_trust_assumptions consCTA_of_cta
#axiomsClean gridOf_init
#print_trust_assumptions gridOf_init
#axiomsClean gridOf_done
#print_trust_assumptions gridOf_done
#axiomsClean slotCursor_entry_to_wait0
#print_trust_assumptions slotCursor_entry_to_wait0
#axiomsClean slotCursor_setReady_to_next
#print_trust_assumptions slotCursor_setReady_to_next
#axiomsClean slotCursor_setReady_to_done
#print_trust_assumptions slotCursor_setReady_to_done
#axiomsClean gridOf_update_same
#print_trust_assumptions gridOf_update_same
#axiomsClean gridOf_update_atSlot_prod
#print_trust_assumptions gridOf_update_atSlot_prod
#axiomsClean gridOf_update_atSlot_cons
#print_trust_assumptions gridOf_update_atSlot_cons

end VeriTile.Bench.T01.Symbolic
