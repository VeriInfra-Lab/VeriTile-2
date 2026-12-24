import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.MemCut

/-! UNSIGNED (#2804 F2). Pin readings and thresholds for the `T.wait_*` cut arms of the
TileScale cursor (`Cursor.resolveCut`).

**The two pins.**
- `71e71457` (`sync.py:28–131`): `wait_<rel>(value, expected, peer=-1, *, scope="sys",
  semantics="acquire")`. `_enum_value` reads the two strings (`Comm.waitMode`), and
  `expected` is cast to the word's dtype.
- `9ba8a605`, the DeepEP pin (`distributed/common.py:130–157`): `wait_<rel>(value, expected,
  peer=-1)`, with no scope or semantics. `tl::wait_<rel>` (`src/tl_templates/cuda/sync.h:187–245`)
  spins on `ld_volatile_global`, a signed 32-bit volatile load. With no further assumption
  this is the `VOLATILE` reading, a poll by plain loads (W1).
- A6 (`deepep_v1_wait_scope_order`, registered 2026-11-13) reads `wait_ge` and `wait_ne` of
  the DeepEP port as `scope="sys"`, `semantics="acquire"`, and assumes nothing for the
  other four. A launch states A6 with the binding `a6Name`, under a name that no Python
  identifier can spell, as `MemCut` does for the pin tag.

**The threshold.** The word is an int32 signal word in its counting view: a projected
natural below `2^31` (`SignalRegion.Reading.int32`). The source compares signed 32-bit
values. A threshold `e ≥ 0` is the same comparison on naturals. A negative threshold
makes `ge`, `gt` and `ne` always hold, which is `ge 0`. For `eq`, `le` and `lt` it never
holds; that wait is refused rather than read as a wait that never returns (DL-112).
`threshold_holds` states the agreement. -/

namespace VeriTile.TileLang.Scale.WaitCut
open Lean VeriTile.Dist

/-- Not a Python identifier. `True` states A6 for the launch. -/
def a6Name : Name := .str .anonymous "#deepep_v1_wait_scope_order"

def declareA6 : Statement := .assign (.variable a6Name) (.boolean Bool.true)

def a6 (names : List (Name × Expr.Scalar)) : Bool :=
  match names.lookup a6Name with
  | some (.boolean Bool.true) => Bool.true
  | _ => Bool.false

/-- The scope and semantics strings of a wait. At `9ba8a605` a keyword is a Python
`TypeError`; the strings are A6's for `ge`/`ne` when A6 is stated, else the volatile poll
of `sync.h`. At `71e71457` they are the literal keywords, defaulting to `"sys"`/`"acquire"`. -/
def strings (names : List (Name × Expr.Scalar)) (rel : Comm.Relation) (scope sem : Option Value) :
    Except String (String × String) :=
  match MemCut.sourceOf names with
  | .deepEPIntranode9ba8a605 =>
    match scope, sem with
    | none, none => match rel, a6 names with
      | .ge, Bool.true | .ne, Bool.true => .ok ("sys", "acquire")
      | _, _ => .ok ("sys", "volatile")
    | _, _ => .error "9ba8a605 waits take no scope or semantics"
  | .tileScale71e7145 =>
    match scope.getD (.string "sys"), sem.getD (.string "acquire") with
    | .string s, .string m => .ok (s, m)
    | _, _ => .error "expected a literal wait scope and semantics"

/-- The source comparison of a signed word `v` with the signed threshold `e`. -/
def Holds : Comm.Relation → Int → Int → Prop
  | .eq, v, e => v = e
  | .ne, v, e => v ≠ e
  | .ge, v, e => e ≤ v
  | .le, v, e => v ≤ e
  | .gt, v, e => e < v
  | .lt, v, e => v < e

/-- The relation and natural threshold of the counting-view wait. -/
def threshold (rel : Comm.Relation) (e : Int) : Except String (Comm.Relation × Nat) :=
  if e < -2^31 ∨ 2^31 ≤ e then .error "wait threshold outside int32"
  else if 0 ≤ e then .ok (rel, e.toNat)
  else match rel with
    | .ge | .gt | .ne => .ok (.ge, 0)
    | _ => .error "negative wait threshold never holds"

/-- **Threshold.** The counting-view wait holds exactly when the source comparison does,
for every non-negative (counting-view) word value. -/
theorem threshold_holds {rel r : Comm.Relation} {e : Int} {n : Nat}
    (h : threshold rel e = .ok (r, n)) (v : Nat) : r.cmp.holds v n ↔ Holds rel v e := by
  unfold threshold at h
  split at h
  · cases h
  split at h
  · cases h
    obtain ⟨m, rfl⟩ := Int.eq_ofNat_of_zero_le ‹0 ≤ e›
    cases rel <;> simp [Comm.Relation.cmp, Cmp.holds, Holds]
  · cases rel <;> simp at h <;> obtain ⟨rfl, rfl⟩ := h <;>
      simp [Comm.Relation.cmp, Cmp.holds, Holds] <;> omega

/-- **Pin reading.** At `9ba8a605` a wait is a volatile poll (`.plain`), except `ge`/`ne`
under A6, which are system-scope acquires. -/
theorem strings_deepEP {names : List (Name × Expr.Scalar)} {rel : Comm.Relation}
    {scope sem : Option Value} {s m : String}
    (hs : MemCut.sourceOf names = .deepEPIntranode9ba8a605)
    (h : strings names rel scope sem = .ok (s, m)) :
    (scope = none ∧ sem = none) ∧
      (Comm.waitMode s m = some .plain ∨
        (a6 names = Bool.true ∧ (rel = .ge ∨ rel = .ne) ∧
          Comm.waitMode s m = some (.atomic .sys .acquire))) := by
  unfold strings at h
  rw [hs] at h
  simp only at h
  split at h
  · refine ⟨⟨rfl, rfl⟩, ?_⟩
    split at h <;> cases h
    · exact .inr ⟨‹_›, .inl rfl, rfl⟩
    · exact .inr ⟨‹_›, .inr rfl, rfl⟩
    · exact .inl rfl
  · cases h

end VeriTile.TileLang.Scale.WaitCut
