import VeriTile.TileLang.Scale.Uint32GuardCut
import VeriTile.TileLang.Scale.MemCutMeta

/-! UNSIGNED (#2596). Additive `uint32` (`TileDType.nat`) global signal-word `T.st` cut bridge
for TileScale cursors, nested-branch walks, and per-thread launches, leaving `Cursor.lean`,
`CursorNested.lean`, `CursorLoop.lean`, `MemCut.lean`, `ResolverProgram.lean`,
`Uint32GuardCut.lean`, and every frozen definition untouched.

Admits `T.st(dst[idx], val, scope=..., sem=..., na=..., dst_pe=...)` when `dst` is a declared
single-cell global `uint32` (`.nat`, `!int64`) signal word without a signed signal-region layout:

1. **Fail-closed `uint32` store value validation (`Uint32StoreCut.uint32StoreCell`)**: accepts
   `.integer i` in `[-2^31, 2^32)`, storing `MemCell.of .nat (BitVec.ofInt 32 i).toNat` (the
   counting-view representation already used by `MemCut.signalCell`, agreeing identically with
   `MemCut.signalCell` on all of `[-2^31, 2^31)` and storing `i.toNat` on `[0, 2^32)`). For
   negative 32-bit integers `i ∈ [-2^31, -1]`, `(BitVec.ofInt 32 i).toNat = (i + 2^32).toNat`
   (two's-complement wrap modulo `2^32`, e.g. `-1 ↦ 2^32 - 1` and `-2^31 ↦ 2^31`). Refuses
   `.integer i` with `i < -2^31` or `i ≥ 2^32` with `"uint32 T.st value outside [-2^31, 2^32)"`,
   refuses every `.int64 _` fail-closed with `"int64 T.st value lowers to a 64-bit store"`, and
   refuses non-integer scalars with `"expected an integer uint32 T.st value"`.
   - **Pin lowering (`71e7145`)**: at `tilelang/language/distributed/comm.py:104-119`,
     `src/op/remote_copy.cc:240-266`, and `src/tl_templates/cuda/distributed/ldst.h:32-67, 199-212`,
     `T.st` emits `tl::st<sem, scope, na>(dst, value)` with `T` inferred from `value`. For 4-byte
     integers (`int32_t` or `uint32_t`, `sizeof(T) == 4`), `StImpl` emits `st...b32 [%0], %1` with
     `"r"(value)`, writing the raw 32-bit two's-complement bit pattern into the destination word
     (so negative `int32_t` values wrap modulo `2^32` when read as `uint32`). For 8-byte integers
     (`int64_t`, `sizeof(T) == 8`), `StImpl` emits an 8-byte `.b64` store rather than one `uint32`
     cell, so every `.int64 _` remains refused fail-closed.
   - **Scalar dtype boundary**: `Expr.Scalar` (`DSL/Expr.lean`) admits only 32-bit `.integer` and
     64-bit `.int64` integers (`Expr.region` excludes `int8`/`int16`/`uint8`/`uint16`/`uint64`),
     and `Expr.eval` rejects bare literals `≥ 2^31` (`-2^31` is formed via `int32` arithmetic
     `(-2147483647) - 1` or a lexical binding, preserving 4-byte `int32_t` width in C++).
2. **Global `uint32` signal-word `T.st` cut (`Cursor.resolveUint32St`)**: checks the exact same
   `T.st` argument signature, literal `scope`/`sem`/`na`, lexical `value`, peer mapping
   (`MemCut.peer`), and `Mem.lower` order/scope rules as frozen `Cursor.resolveSt`, plus requires
   a declared single-cell global `.nat` signal word with `(layout p).isNone`.
3. **Exact fallback & composition (`Cursor.resolveCutWithUint32Store`,
   `Cursor.resolveCutWithUint32GuardAndStore`, `Nested.programWithUint32GuardAndStore`,
   `Nested.threadLaunchAtWithUint32GuardAndStore`)**: for every non-`T.st` statement (including
   `T.atom_add`, `T.wait_*`, `T.ld`, `uint32` cast guards) and every `T.st` whose destination is
   not a declared `.nat` signal buffer (including `.int` `T.st` and non-signal `.nat` `T.st`),
   delegates unchanged to frozen `Cursor.resolveCut` / `Cursor.resolveCutWithUint32Guard`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

namespace Uint32StoreCut

/-! ## 1. Argument lookup, `uint32` value validation, and dispatch predicates -/

/-- UNSIGNED (#2596). Look up a `T.st` call argument by positional index or keyword name,
matching TileScale Python argument binding once `TileSignature.binds` succeeds. -/
def stArg? (args : List Argument) (key : Name) (index : Nat) : Option Value :=
  match args[index]? with
  | some (.pos v) => some v
  | _ => args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

/-- Validate a scalar integer for storage into a `uint32` (`.nat`) signal word.
Accepts `.integer i` in `[-2^31, 2^32)` as `MemCell.of .nat (BitVec.ofInt 32 i).toNat`, matching
TileScale pin `71e7145` (`src/op/remote_copy.cc:240-266`, `ldst.h:32-67, 199-212`): 4-byte integers
(`int32_t`/`uint32_t`) lower to `st...b32`, so non-negative values store `i.toNat` and negative
`int32` values in `[-2^31, -1]` wrap modulo `2^32` to `(i + 2^32).toNat`. Refuses `.integer` values
outside `[-2^31, 2^32)` fail-closed, refuses `.int64` values fail-closed because `tl::st` infers
`T` from `value` and lowers `int64` to an 8-byte `.b64` store, and refuses non-integer scalars. -/
def uint32StoreCell (v : Expr.Scalar) : Except String MemCell :=
  match v with
  | .integer i =>
    if -2^31 ≤ i ∧ i < 2^32 then .ok (.of .nat (BitVec.ofInt 32 i).toNat)
    else .error "uint32 T.st value outside [-2^31, 2^32)"
  | .int64 _ => .error "int64 T.st value lowers to a 64-bit store"
  | _ => .error "expected an integer uint32 T.st value"

/-- On any `n < 2^32`, `uint32StoreCell (.integer n)` returns `.ok (.of .nat n)`. -/
theorem uint32StoreCell_ok_nat {n : Nat} (hn : n < 2^32) :
    uint32StoreCell (.integer n) = .ok (.of .nat n) := by
  have h : -(2^31 : Int) ≤ (n : Int) ∧ (n : Int) < 2^32 := ⟨by omega, Int.ofNat_lt.mpr hn⟩
  unfold uint32StoreCell; dsimp only
  rw [if_pos h]
  congr 2
  rw [BitVec.ofInt_natCast, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt hn

/-- On any negative `int32` value `i ∈ [-2^31, -1]`, `uint32StoreCell (.integer i)` wraps modulo
`2^32` to `.ok (.of .nat (i + 2^32).toNat)` (matching `tl::st` `.b32` two's-complement bits at
`ldst.h:44-55, 199-212`). -/
theorem uint32StoreCell_neg_wrap {i : Int} (hlo : -2^31 ≤ i) (hhi : i < 0) :
    uint32StoreCell (.integer i) = .ok (.of .nat (i + 2^32).toNat) := by
  have h : -(2^31 : Int) ≤ i ∧ i < 2^32 := ⟨hlo, by omega⟩
  unfold uint32StoreCell; dsimp only
  rw [if_pos h]
  congr 2
  rw [BitVec.toNat_ofInt]
  have hmod : i % ((2^32 : Nat) : Int) = i + 2^32 := by
    change i % (4294967296 : Int) = i + 4294967296
    omega
  rw [hmod]

/-- Probe: `-1` wraps modulo `2^32` to `2^32 - 1` (`4294967295`). -/
theorem uint32StoreCell_neg_one :
    uint32StoreCell (.integer (-1)) = .ok (.of .nat (2^32 - 1)) := by
  exact uint32StoreCell_neg_wrap (by omega) (by omega)

/-- Probe: `-2^31` (`-2147483648`) wraps modulo `2^32` to `2^31` (`2147483648`). -/
theorem uint32StoreCell_min_int32 :
    uint32StoreCell (.integer (-(2^31))) = .ok (.of .nat (2^31)) := by
  exact uint32StoreCell_neg_wrap (by omega) (by omega)

/-- Values `< -2^31` (`.integer`) fail closed with `"uint32 T.st value outside [-2^31, 2^32)"`. -/
theorem uint32StoreCell_lt {i : Int} (hi : i < -2^31) :
    uint32StoreCell (.integer i) = .error "uint32 T.st value outside [-2^31, 2^32)" := by
  have hnot : ¬ (-(2^31 : Int) ≤ i ∧ i < 2^32) := by omega
  unfold uint32StoreCell; dsimp only
  rw [if_neg hnot]

/-- Values `≥ 2^32` (`.integer`) fail closed with `"uint32 T.st value outside [-2^31, 2^32)"`. -/
theorem uint32StoreCell_ge {i : Int} (hi : 2^32 ≤ i) :
    uint32StoreCell (.integer i) = .error "uint32 T.st value outside [-2^31, 2^32)" := by
  have hnot : ¬ (-(2^31 : Int) ≤ i ∧ i < 2^32) := by omega
  unfold uint32StoreCell; dsimp only
  rw [if_neg hnot]

/-- Every `.int64` value fails closed with `"int64 T.st value lowers to a 64-bit store"`, because
`tl::st` (`ldst.h:199-212`) infers `T` from `value` and emits an 8-byte `.b64` store rather than
one `uint32` cell. -/
theorem uint32StoreCell_int64_refused (i : Int) :
    uint32StoreCell (.int64 i) = .error "int64 T.st value lowers to a 64-bit store" := rfl

/-- On all signed `int32` values `[-2^31, 2^31)`, `uint32StoreCell` produces the exact same
counting-view `MemCell.of .nat` word as `MemCut.signalCell`. -/
theorem uint32StoreCell_eq_signalCell_int32 {i : Int} (hlo : -2^31 ≤ i) (hhi : i < 2^31) :
    uint32StoreCell (.integer i) = MemCut.signalCell (.integer i) := by
  have hlt32 : i < 2^32 := by omega
  simp only [uint32StoreCell, MemCut.signalCell, hlo, hlt32, hhi, and_self, ↓reduceIte]

/-- On `[0, 2^31)`, `uint32StoreCell` produces the exact same counting-view `MemCell.of .nat` word
as `MemCut.signalCell`. -/
theorem uint32StoreCell_eq_signalCell {i : Int} (h0 : 0 ≤ i) (h1 : i < 2^31) :
    uint32StoreCell (.integer i) = MemCut.signalCell (.integer i) :=
  uint32StoreCell_eq_signalCell_int32 (by omega) h1

/-- Complete characterization of `uint32StoreCell`:
1. Exact `.of .nat i.toNat` on `.integer i` with `0 ≤ i < 2^32`.
2. Modulo-`2^32` two's-complement wrap `.of .nat (i + 2^32).toNat` on `.integer i` with `-2^31 ≤ i < 0`.
3. Fail-closed `"uint32 T.st value outside [-2^31, 2^32)"` on `.integer i` with `i < -2^31 ∨ 2^32 ≤ i`.
4. Fail-closed `"int64 T.st value lowers to a 64-bit store"` on every `.int64 i`.
5. Fail-closed `"expected an integer uint32 T.st value"` on non-integer scalars. -/
theorem uint32StoreCell_sound :
    (∀ i : Int, 0 ≤ i → i < 2^32 →
      uint32StoreCell (.integer i) = .ok (.of .nat i.toNat)) ∧
    (∀ i : Int, -2^31 ≤ i → i < 0 →
      uint32StoreCell (.integer i) = .ok (.of .nat (i + 2^32).toNat)) ∧
    (∀ i : Int, i < -2^31 ∨ 2^32 ≤ i →
      uint32StoreCell (.integer i) = .error "uint32 T.st value outside [-2^31, 2^32)") ∧
    (∀ i : Int,
      uint32StoreCell (.int64 i) = .error "int64 T.st value lowers to a 64-bit store") ∧
    (∀ v : Expr.Scalar, (∀ i, v ≠ .integer i) → (∀ i, v ≠ .int64 i) →
      uint32StoreCell v = .error "expected an integer uint32 T.st value") := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro i h0 h1
    have hnat : (i.toNat : Int) = i := Int.toNat_of_nonneg h0
    have hlt : i.toNat < 2^32 := (Int.toNat_lt h0).mpr h1
    simpa [hnat] using uint32StoreCell_ok_nat hlt
  · intro i hlo hhi
    exact uint32StoreCell_neg_wrap hlo hhi
  · intro i h
    have hnot : ¬ (-(2^31 : Int) ≤ i ∧ i < 2^32) := by omega
    unfold uint32StoreCell; dsimp only; rw [if_neg hnot]
  · intro i; rfl
  · intro v h1 h2
    cases v with
    | integer i => exact absurd rfl (h1 i)
    | int64 i => exact absurd rfl (h2 i)
    | _ => rfl

private theorem uint32StoreCell_ok_elim {v : Expr.Scalar} {cell : MemCell}
    (h : uint32StoreCell v = .ok cell) : ∃ k, k < 2^32 ∧ cell = .of .nat k := by
  cases v with
  | integer i =>
    unfold uint32StoreCell at h; dsimp only at h
    split at h
    · cases h
      exact ⟨(BitVec.ofInt 32 i).toNat, (BitVec.ofInt 32 i).isLt, rfl⟩
    · cases h
  | _ => cases h

/-- UNSIGNED (#2596). Whether a `T.st` call targets a declared `uint32` (`.nat`) signal buffer in
cursor `q`. Non-signal destinations, `.int` destinations, and malformed destinations return
`false`, causing fallback to frozen `Cursor.resolveSt`. -/
def isUint32SignalSt (q : Cursor) (args : List Argument) : Bool :=
  match stArg? args `dst 0 with
  | some (.index n _) =>
    if q.signals.contains n then
      match q.names.lookup n with
      | some (.region view) => view.dtype == .nat
      | _ => Bool.false
    else Bool.false
  | _ => Bool.false

/-- UNSIGNED (#2596). Whether `signals` includes any `.nat` (`T.uint32`) region bound in `names`. -/
def hasUint32Signal (signals : List Name) (names : List (Name × Expr.Scalar)) : Bool :=
  signals.any fun n =>
    match names.lookup n with
    | some (.region view) => view.dtype == .nat
    | _ => Bool.false

/-- UNSIGNED (#2596). If no declared signal in `q.signals` has dtype `.nat`, `isUint32SignalSt` is
`false` for every `T.st` argument list. -/
theorem isUint32SignalSt_false_of_not_hasUint32Signal {q : Cursor} {args : List Argument}
    (h : hasUint32Signal q.signals q.names = Bool.false) :
    isUint32SignalSt q args = Bool.false := by
  unfold isUint32SignalSt
  cases stArg? args `dst 0 with
  | none => rfl
  | some v =>
    cases v with
    | index n cs =>
      dsimp only
      by_cases hsig : q.signals.contains n = Bool.true
      · rw [if_pos hsig]
        have hmem : n ∈ q.signals := List.contains_iff_mem.mp hsig
        have hall : ∀ m ∈ q.signals,
            (match q.names.lookup m with
              | some (.region view) => view.dtype == .nat
              | _ => Bool.false) = Bool.false := by
          simpa [hasUint32Signal, List.any_eq_false] using h
        exact hall n hmem
      · rw [if_neg hsig]
    | _ => rfl

mutual
/-- UNSIGNED (#2596). Whether a statement contains any `T.st` invocation. -/
def hasSt : Statement → Bool
  | .invoke `T.st _ => Bool.true
  | .branch _ yes no => hasStList yes || hasStList no
  | .whileLoop _ body | .loop _ _ _ body | .kernel _ _ body | .role _ body => hasStList body
  | _ => Bool.false

/-- UNSIGNED (#2596). Whether any statement in a list contains a `T.st` invocation. -/
def hasStList : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasSt s || hasStList ss
end

/-- UNSIGNED (#2596). `hasStList` distributes over list append. -/
theorem hasStList_append (a b : List Statement) :
    hasStList (a ++ b) = (hasStList a || hasStList b) := by
  induction a with
  | nil => rfl
  | cons s ss ih => simp [hasStList, ih, Bool.or_assoc]

end Uint32StoreCut

/-! ## 2. Global `uint32` signal-word `T.st` cut (`Cursor` layer) -/

namespace Cursor

/-- UNSIGNED (#2596). Resolve one global `uint32` (`.nat`, `!int64`) declared signal cell with
lexical indices only. -/
noncomputable def uint32SignalCell (q : Cursor) (v : Value) : Except String Expr.Region := do
  let .index n cs := v | throw "expected an indexed cell"
  unless q.signals.contains n do throw "expected a declared uint32 signal"
  unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do throw "expected scalar cell indices"
  let some (.region view) := q.names.lookup n | throw "unbound buffer"
  let r ← view.select (← Expr.subscripts (q.frame (.single default)) cs)
  unless r.axes.isEmpty && r.dtype == .nat && !r.int64 do throw "expected one uint32 signal cell"
  match r.base.space with
  | .global _ => return r
  | _ => throw "expected a global uint32 signal word"

/-- `T.st(dst, value, scope="gpu", sem="weak", na=False, dst_pe=-1)` on a declared global `uint32`
(`.nat`) signal word with `(layout p).isNone`. Validates the scalar value in `[-2^31, 2^32)` via
`Uint32StoreCut.uint32StoreCell`, storing `MemCell.of .nat (BitVec.ofInt 32 i).toNat` (the
counting-view cell representation shared with `MemCut.signalCell`, `T.atom_add`, and
`Uint32GuardCut`). -/
noncomputable def resolveUint32St (q : Cursor) (a : Agent) (args : List Argument)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) := do
  unless (TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args) do
    throw "invalid st arguments"
  let some dst := Uint32StoreCut.stArg? args `dst 0 | throw "missing st destination"
  let some value := Uint32StoreCut.stArg? args `value 1 | throw "missing st value"
  let .string scope := (Uint32StoreCut.stArg? args `scope 2).getD (.string "gpu")
    | throw "expected a literal st scope"
  let .string sem := (Uint32StoreCut.stArg? args `sem 3).getD (.string "weak")
    | throw "expected a literal st order"
  unless MemCut.naLiteral (Uint32StoreCut.stArg? args `na 4) do
    throw "expected a literal st na"
  unless (Params.valueNames value).isEmpty do throw "st value reads memory"
  let r ← q.uint32SignalCell dst
  let p ← MemCut.peer a q.names r.base (← q.peArg (Uint32StoreCut.stArg? args `dst_pe 5))
  unless (layout p).isNone do throw "uint32 conflicts with a signed signal layout"
  let cell ← Uint32StoreCut.uint32StoreCell (← Expr.eval (q.frame (.single default)) value)
  let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf q.names) .st scope sem (MemCut.args a p)
    | throw "unsupported st order or scope"
  return .emitGroup ⟨a, e, .store cell⟩ [] fun _ => .ok q

/-- UNSIGNED (#2596). ValidWork for `resolveUint32St`: every successful `uint32` signal `T.st` cut
emits one store by `a` to the peer-resolved global `uint32` signal cell `p` with `(layout p).isNone`
and a `.nat` cell value `< 2^32`, and continues with cursor `q`. -/
theorem resolveUint32St_emit {q : Cursor} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (h : q.resolveUint32St a args layout = .ok n) :
    ∃ dst r pe p m k,
      Uint32StoreCut.stArg? args `dst 0 = some dst ∧
      q.uint32SignalCell dst = .ok r ∧
      MemCut.peer a q.names r.base pe = .ok p ∧
      (layout p).isNone = Bool.true ∧
      k < 2^32 ∧
      n = .emitGroup ⟨a, .access .store p m, .store (.of .nat k)⟩ [] (fun _ => .ok q) := by
  unfold resolveUint32St at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  obtain ⟨m, rfl⟩ := lower_st ‹Mem.lower _ .st _ _ _ = some _›
  obtain ⟨k, hklt, rfl⟩ := Uint32StoreCut.uint32StoreCell_ok_elim ‹Uint32StoreCut.uint32StoreCell _ = .ok _›
  cases h
  exact ⟨_, _, _, _, m, k, ‹Uint32StoreCut.stArg? args `dst 0 = some _›,
    ‹q.uint32SignalCell _ = .ok _›, ‹MemCut.peer a q.names _ _ = .ok _›,
    by simpa using ‹(layout _).isNone = Bool.true›, hklt, rfl⟩

/-- UNSIGNED (#2596). Additive cut resolver extending frozen `Cursor.resolveCut` with global `uint32`
signal-word `T.st`. All other statements (including `.int` `T.st` and non-signal `.nat` `T.st`)
delegate unchanged to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithUint32Store (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.st args =>
    if Uint32StoreCut.isUint32SignalSt q args then
      q.resolveUint32St a args layout
    else q.resolveCut s a layout
  | _ => q.resolveCut s a layout

/-- UNSIGNED (#2596). Additive cut resolver composing `Cursor.resolveCutWithUint32Guard` with
global `uint32` signal-word `T.st`. All other statements delegate unchanged to
`Cursor.resolveCutWithUint32Guard`. -/
noncomputable def resolveCutWithUint32GuardAndStore (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.st args =>
    if Uint32StoreCut.isUint32SignalSt q args then
      q.resolveUint32St a args layout
    else q.resolveCutWithUint32Guard s a layout
  | _ => q.resolveCutWithUint32Guard s a layout

/-- UNSIGNED (#2596). `Cursor.cutAfterWith` instantiated with `resolveCutWithUint32Store`. -/
noncomputable abbrev cutAfterWithUint32Store (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithUint32Store ctx layout f

/-- UNSIGNED (#2596). `Cursor.checkedEffectWith` instantiated with `resolveCutWithUint32Store`. -/
noncomputable abbrev checkedEffectWithUint32Store (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithUint32Store ctx layout lib

/-- UNSIGNED (#2596). `Cursor.programWith` instantiated with `resolveCutWithUint32Store`. -/
noncomputable abbrev programWithUint32Store (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithUint32Store ctx layout lib

/-- UNSIGNED (#2596). `Cursor.cutAfterWith` instantiated with `resolveCutWithUint32GuardAndStore`. -/
noncomputable abbrev cutAfterWithUint32GuardAndStore (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout f

/-- UNSIGNED (#2596). `Cursor.checkedEffectWith` instantiated with `resolveCutWithUint32GuardAndStore`. -/
noncomputable abbrev checkedEffectWithUint32GuardAndStore (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithUint32GuardAndStore ctx layout lib

/-- UNSIGNED (#2596). `Cursor.programWith` instantiated with `resolveCutWithUint32GuardAndStore`. -/
noncomputable abbrev programWithUint32GuardAndStore (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithUint32GuardAndStore ctx layout lib

/-- UNSIGNED (#2596). Generic frame theorem for `Cursor.programWith res`: stepping a segment
preserves every cell outside `segment.writes`, preserves read/write footprints, depends only on
`segment.reads` and `SameLocal ctx.agent`, and `next` agrees across matching states. -/
theorem programWith_frame (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWith res ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn (((programWith res ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWith res ctx layout lib).segment (.ok p)).writes σ → σ'.cell q = σ.cell q) ∧
    ((programWith res ctx layout lib).segment (.ok p)).reads τ =
      ((programWith res ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWith res ctx layout lib).segment (.ok p)).writes τ =
      ((programWith res ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWith res ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn (((programWith res ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWith res ctx layout lib).next (.ok p) τ =
      (programWith res ctx layout lib).next (.ok p) σ := by
  have hsound := programWith_sound_lib res hk ha layout (.ok p) (fun _ hp => by cases hp; exact hs)
  have heff := p.checkedEffectWith_sound_lib res hk ha layout
  obtain ⟨hr, hw, hdet⟩ := hsound.reads_determine σ τ hag hl
  obtain ⟨p', f, hp, hf, hmem, hcut⟩ := programWith_run res hrun
  cases hp
  have hchk : (p.checkedEffectWith res ctx layout lib).run (p.frame σ) = .ok f := by
    show (p.effect ctx lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (p.cutAfterWith res ctx layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet'⟩ := heff.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -, -⟩ := hdet' f hchk
  have hfr : { p.frame σ with memory := τ } = p.frame τ := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  refine ⟨fun q hq => hsound.frame σ σ' hrun q hq, hr, hw, hdet σ' hrun, ?_⟩
  show ((p.effect ctx lib).run (p.frame τ) >>= p.cutAfterWith res ctx layout).toOption.getD .finish =
    ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWith res ctx layout).toOption.getD .finish
  rw [hx', hf]
  rfl

/-- UNSIGNED (#2596). Footprint soundness of `Cursor.programWithUint32Store`. -/
theorem programWithUint32Store_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32Store ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithUint32Store hk ha layout pc hs

/-- UNSIGNED (#2596). Default-library footprint soundness of `Cursor.programWithUint32Store`. -/
theorem programWithUint32Store_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32Store ctx layout).segment pc).FootprintSound :=
  programWithUint32Store_sound_lib (contractsSound ctx) ha layout pc hs

/-- UNSIGNED (#2596). Frame theorem for `Cursor.programWithUint32Store`. -/
theorem programWithUint32Store_frame {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithUint32Store ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn (((programWithUint32Store ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithUint32Store ctx layout lib).segment (.ok p)).writes σ → σ'.cell q = σ.cell q) ∧
    ((programWithUint32Store ctx layout lib).segment (.ok p)).reads τ =
      ((programWithUint32Store ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithUint32Store ctx layout lib).segment (.ok p)).writes τ =
      ((programWithUint32Store ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithUint32Store ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn (((programWithUint32Store ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithUint32Store ctx layout lib).next (.ok p) τ =
      (programWithUint32Store ctx layout lib).next (.ok p) σ :=
  programWith_frame Cursor.resolveCutWithUint32Store hk ha hs hrun hag hl

/-- UNSIGNED (#2596). Footprint soundness of `Cursor.programWithUint32GuardAndStore`. -/
theorem programWithUint32GuardAndStore_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32GuardAndStore ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithUint32GuardAndStore hk ha layout pc hs

/-- UNSIGNED (#2596). Default-library footprint soundness of `Cursor.programWithUint32GuardAndStore`. -/
theorem programWithUint32GuardAndStore_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32GuardAndStore ctx layout).segment pc).FootprintSound :=
  programWithUint32GuardAndStore_sound_lib (contractsSound ctx) ha layout pc hs

/-- UNSIGNED (#2596). Frame theorem for `Cursor.programWithUint32GuardAndStore`. -/
theorem programWithUint32GuardAndStore_frame {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn
      (((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ →
      σ'.cell q = σ.cell q) ∧
    ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).reads τ =
      ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes τ =
      ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        (((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithUint32GuardAndStore ctx layout lib).next (.ok p) τ =
      (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ :=
  programWith_frame Cursor.resolveCutWithUint32GuardAndStore hk ha hs hrun hag hl

/-! ### Exact fallback / agreement theorems on `Cursor` -/

/-- UNSIGNED (#2596). On any non-`T.st` statement, `resolveCutWithUint32Store` agrees identically
with frozen `Cursor.resolveCut`. -/
theorem resolveCutWithUint32Store_of_not_st (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : ∀ args, s ≠ .invoke `T.st args) :
    q.resolveCutWithUint32Store s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke n args =>
    by_cases hn : n = `T.st
    · subst hn; exact absurd rfl (h args)
    · unfold resolveCutWithUint32Store
      split
      · rename_i args' heq
        cases heq
        exact absurd rfl hn
      · rfl
  | _ => rfl

/-- UNSIGNED (#2596). On any `T.st` whose destination is not a declared `.nat` signal buffer
(including `.int` `T.st` and non-signal `.nat` `T.st`), `resolveCutWithUint32Store` agrees
identically with frozen `Cursor.resolveCut`. -/
theorem resolveCutWithUint32Store_of_not_uint32SignalSt (q : Cursor) (args : List Argument)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32StoreCut.isUint32SignalSt q args = Bool.false) :
    q.resolveCutWithUint32Store (.invoke `T.st args) a layout =
      q.resolveCut (.invoke `T.st args) a layout := by
  simp [resolveCutWithUint32Store, h]

/-- UNSIGNED (#2596). On any non-`T.st` statement, `resolveCutWithUint32GuardAndStore` agrees
identically with `Cursor.resolveCutWithUint32Guard`. -/
theorem resolveCutWithUint32GuardAndStore_of_not_st (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : ∀ args, s ≠ .invoke `T.st args) :
    q.resolveCutWithUint32GuardAndStore s a layout = q.resolveCutWithUint32Guard s a layout := by
  cases s with
  | invoke n args =>
    by_cases hn : n = `T.st
    · subst hn; exact absurd rfl (h args)
    · unfold resolveCutWithUint32GuardAndStore
      split
      · rename_i args' heq
        cases heq
        exact absurd rfl hn
      · rfl
  | _ => rfl

/-- UNSIGNED (#2596). On any `T.st` whose destination is not a declared `.nat` signal buffer
(including `.int` `T.st` and non-signal `.nat` `T.st`), `resolveCutWithUint32GuardAndStore` agrees
identically with `Cursor.resolveCutWithUint32Guard`. -/
theorem resolveCutWithUint32GuardAndStore_of_not_uint32SignalSt (q : Cursor) (args : List Argument)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32StoreCut.isUint32SignalSt q args = Bool.false) :
    q.resolveCutWithUint32GuardAndStore (.invoke `T.st args) a layout =
      q.resolveCutWithUint32Guard (.invoke `T.st args) a layout := by
  simp [resolveCutWithUint32GuardAndStore, h]

/-- UNSIGNED (#2596). On any statement without `T.st`, `resolveCutWithUint32Store` agrees with
frozen `Cursor.resolveCut`. -/
theorem resolveCutWithUint32Store_of_not_hasSt (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32StoreCut.hasSt s = Bool.false) :
    q.resolveCutWithUint32Store s a layout = q.resolveCut s a layout :=
  resolveCutWithUint32Store_of_not_st q s a layout fun args hs => by
    subst hs; simp [Uint32StoreCut.hasSt] at h

/-- UNSIGNED (#2596). On any statement without `T.st`, `resolveCutWithUint32GuardAndStore` agrees
with `Cursor.resolveCutWithUint32Guard`. -/
theorem resolveCutWithUint32GuardAndStore_of_not_hasSt (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32StoreCut.hasSt s = Bool.false) :
    q.resolveCutWithUint32GuardAndStore s a layout = q.resolveCutWithUint32Guard s a layout :=
  resolveCutWithUint32GuardAndStore_of_not_st q s a layout fun args hs => by
    subst hs; simp [Uint32StoreCut.hasSt] at h

/-- UNSIGNED (#2596). At any frame `f` with no declared `.nat` signal in `p.signals` (including
every `.int` signal `T.st`), `cutAfterWithUint32GuardAndStore` agrees identically with
`cutAfterWithUint32Guard`. -/
theorem cutAfterWithUint32GuardAndStore_of_not_hasUint32Signal (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : Uint32StoreCut.hasUint32Signal p.signals f.names = Bool.false) :
    p.cutAfterWithUint32GuardAndStore ctx layout f = p.cutAfterWithUint32Guard ctx layout f := by
  unfold cutAfterWithUint32GuardAndStore cutAfterWithUint32Guard Cursor.cutAfterWith
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases p.rest with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases s with
      | invoke n args =>
        by_cases hn : n = `T.st
        · subst hn
          exact resolveCutWithUint32GuardAndStore_of_not_uint32SignalSt _ args ctx.agent layout
            (Uint32StoreCut.isUint32SignalSt_false_of_not_hasUint32Signal h)
        · exact resolveCutWithUint32GuardAndStore_of_not_st _ _ ctx.agent layout fun _ heq => by
            cases heq; exact hn rfl
      | _ => rfl

/-- UNSIGNED (#2596). On any cursor whose statements contain no `T.st`, `cutAfterWithUint32Store`
agrees with frozen `Cursor.cutAfter`. -/
theorem cutAfterWithUint32Store_of_not_hasSt (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : Uint32StoreCut.hasStList p.todo = Bool.false) :
    p.cutAfterWithUint32Store ctx layout f = p.cutAfter ctx layout f := by
  have hrest : Uint32StoreCut.hasStList p.rest = Bool.false := by
    rw [Cursor.todo_split p, Uint32StoreCut.hasStList_append] at h
    exact (Bool.or_eq_false_iff.mp h).2
  unfold cutAfterWithUint32Store Cursor.cutAfterWith Cursor.cutAfter
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      rw [hr] at hrest
      have hs : Uint32StoreCut.hasSt s = Bool.false := (Bool.or_eq_false_iff.mp hrest).1
      exact resolveCutWithUint32Store_of_not_hasSt _ s ctx.agent layout hs

/-- UNSIGNED (#2596). On any cursor whose statements contain no `T.st`,
`cutAfterWithUint32GuardAndStore` agrees with `cutAfterWithUint32Guard`. -/
theorem cutAfterWithUint32GuardAndStore_of_not_hasSt (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : Uint32StoreCut.hasStList p.todo = Bool.false) :
    p.cutAfterWithUint32GuardAndStore ctx layout f = p.cutAfterWithUint32Guard ctx layout f := by
  have hrest : Uint32StoreCut.hasStList p.rest = Bool.false := by
    rw [Cursor.todo_split p, Uint32StoreCut.hasStList_append] at h
    exact (Bool.or_eq_false_iff.mp h).2
  unfold cutAfterWithUint32GuardAndStore cutAfterWithUint32Guard Cursor.cutAfterWith
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      rw [hr] at hrest
      have hs : Uint32StoreCut.hasSt s = Bool.false := (Bool.or_eq_false_iff.mp hrest).1
      exact resolveCutWithUint32GuardAndStore_of_not_hasSt _ s ctx.agent layout hs

/-- UNSIGNED (#2596). On any cursor with no `T.st`, `Cursor.programWithUint32Store` agrees with
frozen `Cursor.program`. -/
theorem programWithUint32Store_of_not_hasSt (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Uint32StoreCut.hasStList p.todo = Bool.false) :
    (programWithUint32Store ctx layout lib).segment (.ok p) =
        (Cursor.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithUint32Store ctx layout lib).next (.ok p) σ =
        (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWith Cursor.resolveCutWithUint32Store ctx layout =
      p.cutAfter ctx layout :=
    funext fun f => cutAfterWithUint32Store_of_not_hasSt ctx p layout f h
  refine ⟨?_, fun σ => ?_⟩
  · show (p.checkedEffectWith Cursor.resolveCutWithUint32Store ctx layout lib).segment ctx
        (p.frame (.single default)) =
      (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
    simp only [Cursor.checkedEffectWith, Cursor.checkedEffect, hcut]
  · show ((p.effect ctx lib).run (p.frame σ) >>=
        p.cutAfterWith Cursor.resolveCutWithUint32Store ctx layout).toOption.getD .finish =
      ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfter ctx layout).toOption.getD .finish
    rw [hcut]

/-- UNSIGNED (#2596). On any cursor with no `T.st`, `Cursor.programWithUint32GuardAndStore` agrees
with `Cursor.programWithUint32Guard`. -/
theorem programWithUint32GuardAndStore_of_not_hasSt (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Uint32StoreCut.hasStList p.todo = Bool.false) :
    (programWithUint32GuardAndStore ctx layout lib).segment (.ok p) =
        (programWithUint32Guard ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ =
        (programWithUint32Guard ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout =
      p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout :=
    funext fun f => cutAfterWithUint32GuardAndStore_of_not_hasSt ctx p layout f h
  refine ⟨?_, fun σ => ?_⟩
  · show (p.checkedEffectWith Cursor.resolveCutWithUint32GuardAndStore ctx layout lib).segment ctx
        (p.frame (.single default)) =
      (p.checkedEffectWith Cursor.resolveCutWithUint32Guard ctx layout lib).segment ctx
        (p.frame (.single default))
    simp only [Cursor.checkedEffectWith, hcut]
  · show ((p.effect ctx lib).run (p.frame σ) >>=
        p.cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout).toOption.getD .finish =
      ((p.effect ctx lib).run (p.frame σ) >>=
        p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout).toOption.getD .finish
    rw [hcut]

end Cursor

/-! ## 3. Composed `Nested` layer (`Uint32GuardCut` + `Uint32StoreCut`) -/

namespace Nested

private def blockedUint32Store (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- UNSIGNED (#2596). Cursor walk composing `Nested.walkLWithUint32Guard` (thread-private explicit
`uint32 → int32` cast branch guards) with `Cursor.resolveCutWithUint32GuardAndStore` (global
`uint32` signal guards and global `uint32` signal `T.st`). -/
noncomputable def walkWithUint32GuardAndStore (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code ||
      Uint32GuardCut.hasUint32GuardList p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithUint32Guard ctx p.signals
        (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p) p.todo []
        (.leaf (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p []) []) lib)
  else flatWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p lib

/-- UNSIGNED (#2596). Nested-branch `AgentProgram` composing explicit `uint32 → int32` cast guards
with global `uint32` signal-word `T.st`. -/
noncomputable def programWithUint32GuardAndStore (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p =>
      (walkWithUint32GuardAndStore ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
        fr.1).toOption.getD .finish

/-- UNSIGNED (#2596). Per-thread TileScale launch with `Nested.programWithUint32GuardAndStore` and
`Ops.threadLibraryAt`, preserving `Nested.threadLaunchAt`'s `start`. -/
noncomputable def threadLaunchAtWithUint32GuardAndStore (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Nested.threadLaunchAt plan env σ threads body signals floats
  { base with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then
          programWithUint32GuardAndStore a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
        else blockedUint32Store actor
      | none => blockedUint32Store actor }

/-! ### Soundness, cut invariants, determinism, frame, and agreement -/

private theorem fx_ext_u32s {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem flatWith_fx_u32s (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    (flatWith res ctx layout p lib).fx = p.checkedEffectWith res ctx layout lib :=
  fx_ext_u32s (fun f => by
    simp only [Walk.fx, flatWith]
    cases (p.checkedEffectWith res ctx layout lib).run f <;> rfl) rfl rfl

private theorem checkWith_memory_u32s (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) (σ : DistState) :
    checkWith res ctx layout p r { f with memory := σ } = checkWith res ctx layout p r f := rfl

private theorem leaf_ok_u32s {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_u32s {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem resume_rest_u32s (p : Cursor) : (resume p p.rest).rest = p.rest := by
  cases h : p.rest with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])

private theorem resume_cutWith_u32s (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.rest).cutAfterWith res ctx layout f = p.cutAfterWith res ctx layout f := by
  unfold Cursor.cutAfterWith
  rw [resume_rest_u32s]
  rfl

/-- UNSIGNED (#2596). Footprint soundness of `Nested.walkWithUint32GuardAndStore`. -/
theorem walkWithUint32GuardAndStore_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithUint32GuardAndStore ctx layout p lib).Sound ctx := by
  unfold walkWithUint32GuardAndStore
  split
  · refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithUint32Guard_rec_lib ctx p.signals
      (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWith_memory_u32s _ ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ g _ _ _ _ k _ hb hP => ?_)
      p.todo [] _
      (Walk.leaf_sound (checkWith_memory_u32s _ ctx layout p _) _)
    · refine Walk.cond_sound
        (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb]; exact hP b
      · rw [hv v fun b h => hv' ⟨b, h⟩]
        exact Walk.fail_sound _ _
    · refine Walk.cond_sound
        (fun f σ h => Uint32GuardCut.evalLocalUint32CastCond_congr ctx f σ g h) fun b => ?_
      rw [hb]; exact hP b
  · have hs := p.checkedEffectWith_sound_lib Cursor.resolveCutWithUint32GuardAndStore hk ha layout
    refine ⟨by rw [flatWith_fx_u32s]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$>
      (p.checkedEffectWith Cursor.resolveCutWithUint32GuardAndStore ctx layout lib).run
        { f with memory := σ } = _
    rw [hτ]; rfl

/-- UNSIGNED (#2596). Footprint soundness of `Nested.programWithUint32GuardAndStore` for any sound
library. -/
theorem programWithUint32GuardAndStore_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32GuardAndStore ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithUint32GuardAndStore]
  | ok p => exact (walkWithUint32GuardAndStore_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

/-- UNSIGNED (#2596). Default-library footprint soundness of
`Nested.programWithUint32GuardAndStore`. -/
theorem programWithUint32GuardAndStore_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32GuardAndStore ctx layout).segment pc).FootprintSound :=
  programWithUint32GuardAndStore_sound_lib (contractsSound ctx) ha layout pc hs

/-- UNSIGNED (#2596). Footprint soundness for every actor of
`Nested.threadLaunchAtWithUint32GuardAndStore`. -/
theorem threadLaunchAtWithUint32GuardAndStore_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithUint32GuardAndStore plan env σ threads body signals floats).program
      actor).segment pc).FootprintSound := by
  simp only [threadLaunchAtWithUint32GuardAndStore]
  cases h : threads actor with
  | none => constructor <;> simp [blockedUint32Store]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithUint32GuardAndStore_sound_lib (contractsSoundAt_threadLibraryAt a.worker plan)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedUint32Store]

/-- UNSIGNED (#2596). Participating-thread program of
`Nested.threadLaunchAtWithUint32GuardAndStore`. -/
theorem threadLaunchAtWithUint32GuardAndStore_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithUint32GuardAndStore plan env σ threads body signals floats).program
        a.threadAgent =
      programWithUint32GuardAndStore a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [threadLaunchAtWithUint32GuardAndStore, h, if_true]

/-- UNSIGNED (#2596). A successful `walkWithUint32GuardAndStore` stops only at a resolved site
(or `[]`). -/
theorem walkWithUint32GuardAndStore_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithUint32GuardAndStore ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true := by
  unfold walkWithUint32GuardAndStore at h
  split at h
  · have key := walkLWithUint32Guard_rec_lib ctx p.signals
      (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout g =
            .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u32s h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c _ _ _ _ k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_u32s hv h
        rw [hb] at h; exact hP b f g r h)
      (fun _ _ _ _ _ _ k _ hb hP f g r h => by
        obtain ⟨b, -, h⟩ := Expr.bind_ok h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u32s h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h
  · obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨x, hx, h1⟩ := Expr.bind_ok hrun
    obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
    cases h2
    exact ⟨⟨e, by rw [resume_cutWith_u32s]; exact he⟩, fun s ss h => Cursor.rest_head h⟩

/-- UNSIGNED (#2596). Every executable segment of `Nested.programWithUint32GuardAndStore` resolves
its next event through `cutAfterWithUint32GuardAndStore`. -/
theorem programWithUint32GuardAndStore_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithUint32GuardAndStore ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧
      (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout f =
        .ok ((programWithUint32GuardAndStore ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hw : (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithUint32GuardAndStore_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>=
        fun fr =>
          (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
            fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx
        layout f).toOption.getD .finish)
      rw [he]; rfl

/-- UNSIGNED (#2596). Next-event determinism for `Nested.programWithUint32GuardAndStore`. -/
theorem nextWithUint32GuardAndStore_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithUint32GuardAndStore ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithUint32GuardAndStore ctx layout lib).next (.ok p) τ =
      (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ := by
  have hs := walkWithUint32GuardAndStore_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithUint32GuardAndStore ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithUint32GuardAndStore ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
        fr.1).toOption.getD .finish =
    ((walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
        fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

/-- UNSIGNED (#2596). Frame theorem for `Nested.programWithUint32GuardAndStore`: stepping a segment
preserves every cell outside `segment.writes`, preserves read/write footprints, depends only on
`segment.reads` and `SameLocal ctx.agent`, and `next` agrees across matching states. -/
theorem programWithUint32GuardAndStore_frame {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn
      (((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ →
      σ'.cell q = σ.cell q) ∧
    ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).reads τ =
      ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes τ =
      ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        (((programWithUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithUint32GuardAndStore ctx layout lib).next (.ok p) τ =
      (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ := by
  have hsound := programWithUint32GuardAndStore_sound_lib hk ha layout (.ok p)
    (fun _ hp => by cases hp; exact hs)
  obtain ⟨hr, hw, hdet⟩ := hsound.reads_determine σ τ hag hl
  obtain ⟨p', f, r, hp, hwalk, -, -⟩ := programWithUint32GuardAndStore_run_lib hrun
  cases hp
  have hnext := nextWithUint32GuardAndStore_determine_lib hk ha hag hl hwalk
  exact ⟨fun q hq => hsound.frame σ σ' hrun q hq, hr, hw, hdet σ' hrun, hnext⟩

private theorem walkLWithUint32Guard_eq_of_chk (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Uint32StoreCut.hasStList r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K, Uint32StoreCut.hasStList l = Bool.false →
      Uint32StoreCut.hasStList after = Bool.false →
      walkLWithUint32Guard ctx signals chk₁ l after K lib =
        walkLWithUint32Guard ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter
  cases l with
  | nil => rfl
  | cons s ss =>
    have hs_st : Uint32StoreCut.hasSt s = Bool.false := (Bool.or_eq_false_iff.mp hl).1
    have hss_st : Uint32StoreCut.hasStList ss = Bool.false := (Bool.or_eq_false_iff.mp hl).2
    have hss_eq : walkLWithUint32Guard ctx signals chk₁ ss after K lib =
        walkLWithUint32Guard ctx signals chk₂ ss after K lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
        hss_st hafter
    have htail_st : Uint32StoreCut.hasStList (s :: (ss ++ after)) = Bool.false := by
      simp [Uint32StoreCut.hasStList, Uint32StoreCut.hasStList_append, hs_st, hss_st, hafter]
    have hss_after_st : Uint32StoreCut.hasStList (ss ++ after) = Bool.false := by
      simp [Uint32StoreCut.hasStList_append, hss_st, hafter]
    show walkSWithUint32Guard ctx signals chk₁ s (ss ++ after)
        (walkLWithUint32Guard ctx signals chk₁ ss after K lib) lib =
      walkSWithUint32Guard ctx signals chk₂ s (ss ++ after)
        (walkLWithUint32Guard ctx signals chk₂ ss after K lib) lib
    rw [hss_eq]
    cases s with
    | branch c yes no =>
      have hy_st : Uint32StoreCut.hasStList yes = Bool.false := by
        simp [Uint32StoreCut.hasSt] at hs_st; exact hs_st.1
      have hno_st : Uint32StoreCut.hasStList no = Bool.false := by
        simp [Uint32StoreCut.hasSt] at hs_st; exact hs_st.2
      have hy_lt : sizeOf yes < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hno_lt : sizeOf no < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hy_eq := ih _ hy_lt yes rfl (ss ++ after)
        (walkLWithUint32Guard ctx signals chk₂ ss after K lib) hy_st hss_after_st
      have hno_eq := ih _ hno_lt no rfl (ss ++ after)
        (walkLWithUint32Guard ctx signals chk₂ ss after K lib) hno_st hss_after_st
      simp only [walkSWithUint32Guard]
      split
      · rw [hchk _ htail_st]
      · cases Uint32GuardCut.uint32CastGuard? c with
        | some g =>
          dsimp only
          congr 1; funext b; cases b <;> simp [hy_eq, hno_eq]
        | none =>
          dsimp only
          split
          · congr 1; funext v
            cases v with
            | boolean b => cases b <;> simp [hy_eq, hno_eq]
            | _ => rfl
          · rfl
    | _ =>
      simp only [walkSWithUint32Guard, Nested.plain]
      split
      · rw [hchk _ htail_st]
      · rfl

private theorem walkWithUint32Guard_rest_noSt {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (hno : Uint32StoreCut.hasStList p.todo = Bool.false)
    (hw : (walkWithUint32Guard ctx layout p lib).run f = .ok (g, r)) :
    Uint32StoreCut.hasStList r = Bool.false := by
  unfold walkWithUint32Guard at hw
  split at hw
  · have key := walkLWithUint32Guard_rec_lib ctx p.signals
      (checkWith Cursor.resolveCutWithUint32Guard ctx layout p) lib
      (fun W list => Uint32StoreCut.hasStList list = Bool.false →
        ∀ f g r, W.run f = .ok (g, r) → Uint32StoreCut.hasStList r = Bool.false)
      (fun s after _ hl f g r h => by
        obtain ⟨-, -, rfl⟩ := leaf_ok_u32s h; exact hl)
      (fun _ _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK hl f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK (Bool.or_eq_false_iff.mp hl).2 g₁ g r h)
      (fun c yes no after _ k hb hv hP hl f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_u32s hv h
        rw [hb] at h
        have h1 : Uint32StoreCut.hasSt (.branch c yes no) = Bool.false :=
          (Bool.or_eq_false_iff.mp hl).1
        have h2 : Uint32StoreCut.hasStList after = Bool.false :=
          (Bool.or_eq_false_iff.mp hl).2
        simp only [Uint32StoreCut.hasSt, Bool.or_eq_false_iff] at h1
        have hbr : Uint32StoreCut.hasStList ((if b then yes else no) ++ after) = Bool.false := by
          cases b <;> simp [Uint32StoreCut.hasStList_append, h1.1, h1.2, h2]
        exact hP b hbr f g r h)
      (fun c _ yes no after _ k _ hb hP hl f g r h => by
        obtain ⟨b, -, h⟩ := Expr.bind_ok h
        rw [hb] at h
        have h1 : Uint32StoreCut.hasSt (.branch c yes no) = Bool.false :=
          (Bool.or_eq_false_iff.mp hl).1
        have h2 : Uint32StoreCut.hasStList after = Bool.false :=
          (Bool.or_eq_false_iff.mp hl).2
        simp only [Uint32StoreCut.hasSt, Bool.or_eq_false_iff] at h1
        have hbr : Uint32StoreCut.hasStList ((if b then yes else no) ++ after) = Bool.false := by
          cases b <;> simp [Uint32StoreCut.hasStList_append, h1.1, h1.2, h2]
        exact hP b hbr f g r h)
      p.todo [] (.leaf (checkWith Cursor.resolveCutWithUint32Guard ctx layout p []) [])
      (fun _ _ _ _ h => by
        obtain ⟨-, -, rfl⟩ := leaf_ok_u32s h; rfl)
    obtain ⟨g₁, -, hw⟩ := Expr.bind_ok hw
    exact key (by simpa using hno) g₁ g r hw
  · obtain ⟨g₀, -, hg⟩ := Walk.map_ok hw
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    rw [Cursor.todo_split p, Uint32StoreCut.hasStList_append] at hno
    exact (Bool.or_eq_false_iff.mp hno).2

/-- UNSIGNED (#2596). On any cursor whose statements contain no `T.st`,
`Nested.walkWithUint32GuardAndStore` equals `Nested.walkWithUint32Guard`. -/
theorem walkWithUint32GuardAndStore_of_not_hasSt (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : Uint32StoreCut.hasStList p.todo = Bool.false) :
    walkWithUint32GuardAndStore ctx layout p lib = walkWithUint32Guard ctx layout p lib := by
  have hchk : ∀ r, Uint32StoreCut.hasStList r = Bool.false →
      checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p r =
        checkWith Cursor.resolveCutWithUint32Guard ctx layout p r := by
    intro r hr
    funext f
    simp only [checkWith]
    congr 1
    exact Cursor.cutAfterWithUint32GuardAndStore_of_not_hasSt ctx (resume p r) layout f hr
  unfold walkWithUint32GuardAndStore walkWithUint32Guard
  split
  · rw [hchk [] rfl]
    congr 1
    exact walkLWithUint32Guard_eq_of_chk ctx p.signals _ _ lib hchk p.todo [] _ h rfl
  · have hcut : p.cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout =
        p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout :=
      funext fun f => Cursor.cutAfterWithUint32GuardAndStore_of_not_hasSt ctx p layout f h
    simp only [flatWith, Cursor.checkedEffectWith, hcut]

/-- UNSIGNED (#2596). On any cursor whose statements contain no `T.st`,
`Nested.programWithUint32GuardAndStore` agrees with `Nested.programWithUint32Guard`. -/
theorem programWithUint32GuardAndStore_of_not_hasSt (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Uint32StoreCut.hasStList p.todo = Bool.false) :
    (programWithUint32GuardAndStore ctx layout lib).segment (.ok p) =
        (programWithUint32Guard ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ =
        (programWithUint32Guard ctx layout lib).next (.ok p) σ := by
  have hw := walkWithUint32GuardAndStore_of_not_hasSt ctx layout p lib h
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithUint32GuardAndStore ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (walkWithUint32Guard ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hw]
  · show ((walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
          fr.1).toOption.getD .finish =
      ((walkWithUint32Guard ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout
          fr.1).toOption.getD .finish
    rw [hw]
    cases hrun : (walkWithUint32Guard ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr := walkWithUint32Guard_rest_noSt h hrun
      have hcut' : (resume p r).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout g =
          (resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout g :=
        Cursor.cutAfterWithUint32GuardAndStore_of_not_hasSt ctx (resume p r) layout g hr
      show ((resume p r).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
          g).toOption.getD .finish =
        ((resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout
          g).toOption.getD .finish
      rw [hcut']

/-- UNSIGNED (#2596). On any cursor with neither an explicit `uint32 → int32` cast guard nor a
`T.st` invocation, `Nested.programWithUint32GuardAndStore` agrees with frozen `Nested.program`. -/
theorem programWithUint32GuardAndStore_of_not_guard_and_st (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (hg : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false)
    (hst : Uint32StoreCut.hasStList p.todo = Bool.false) :
    (programWithUint32GuardAndStore ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  have h1 := programWithUint32GuardAndStore_of_not_hasSt ctx layout lib hst
  have h2 := programWithUint32Guard_of_not_hasUint32Guard ctx layout lib hg
  exact ⟨h1.1.trans h2.1, fun σ => (h1.2 σ).trans (h2.2 σ)⟩

/-- UNSIGNED (#2596). On any cursor with neither an explicit `uint32 → int32` cast guard nor a
`T.st` invocation (and no loop hiding a communication site),
`Nested.threadLaunchAtWithUint32GuardAndStore` agrees with frozen `Nested.threadLaunchAt`. -/
theorem threadLaunchAtWithUint32GuardAndStore_of_not_guard_and_st {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (ht : threads a.threadAgent = some a) {p : Cursor}
    (hg : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false)
    (hst : Uint32StoreCut.hasStList p.todo = Bool.false)
    (hloop : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((threadLaunchAtWithUint32GuardAndStore plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p) =
      ((Nested.threadLaunchAt plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p) ∧
    ∀ τ, ((threadLaunchAtWithUint32GuardAndStore plan env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ =
      ((Nested.threadLaunchAt plan env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ := by
  have hbase := Nested.threadLaunchAt_program_nested (plan := plan) (env := env) (σ := σ)
    (body := body) (signals := signals) (floats := floats) ht hloop
  have hprog := programWithUint32GuardAndStore_of_not_guard_and_st a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) hg hst
  rw [threadLaunchAtWithUint32GuardAndStore_program ht]
  exact ⟨hprog.1.trans hbase.1.symm, fun τ => (hprog.2 τ).trans (hbase.2 τ).symm⟩

end Nested
end VeriTile.TileLang.Scale
