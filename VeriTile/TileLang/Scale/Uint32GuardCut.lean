import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.Mem

/-! UNSIGNED (#2596). Additive `uint32` (`TileDType.nat`) explicit-cast guard bridge for
TileScale cursors, nested-branch walks, and per-thread launches, leaving `Cursor.lean`,
`CursorNested.lean`, `CursorLoop.lean`, `DSL/Expr.lean`, `ResolverProgram.lean`, and every frozen
definition untouched.

Closes the `T.atom_add` → explicit `int32` cast guard gap on thread-private indexed `uint32`
cells in K19 (`gemm_rs_producer.py:64`:
`if T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1:`), plus explicit-cast guards on
global `uint32` signal words (the pinned D4/D5 scalar-variable shape
`old_cnt = T.atom_add(...); if T.cast(old_cnt, "int32") == ...` binds `.integer` via frozen
`Cursor.atomCut` and belongs to the scalar `CastRewrite` pass rather than this module):

1. **Syntactic recognition (`Uint32GuardCut.uint32CastGuard?`)**: matches comparisons
   `cmp ∈ {.eq, .ne, .lt, .le, .gt, .ge}` where one side is `T.Cast(T.int32, n[cs])`,
   `T.Cast("int32", n[cs])`, `T.cast(n[cs], "int32")`, or `T.cast(n[cs], T.int32)` and the other
   side is a pure scalar expression (`(Params.valueNames other).isEmpty`), flipping the comparison
   operator when the cast sits on the right. Bare uncast `uint32` guards (`if val[0] == rhs:`)
   remain unmatched so they continue to fail closed.
2. **Fail-closed `uint32 → int32` evaluation (`Uint32GuardCut.evalUint32CastCond`)**: resolves
   `n[cs]` to a scalar `.nat` cell, requires `MemCell.readAs .nat = some k` (else
   `"expected a uint32 cell value"`), requires `k < 2^31` (else
   `"uint32 value outside signed int32 range"` — never wrapping the upper half of `uint32`),
   evaluates the scalar `rhs` via `Expr.eval`, and compares `(k : Int)` against it. Read footprint
   is `guardReads f g` (which reduces to `{r.base} ∪ Expr.evalReads f g.rhs` for scalar indices)
   and write footprint is `∅`.
3. **Local thread-private `uint32` result-cell branch (`Nested.walkWithUint32Guard`,
   `Nested.programWithUint32Guard`, `Nested.threadLaunchAtWithUint32Guard`)**: evaluates
   `evalLocalUint32CastCond` inside the local `Walk` after `LocalWord.writeback` writes `pending`
   into the thread-private `.local ctx.cta t` result cell, branching directly into `yes` or `no`.
4. **Global `uint32` signal-word guard cut (`Cursor.resolveUint32GuardCut`,
   `Cursor.resolveCutWithUint32Guard`, `Cursor.programWithUint32Guard`)**: for a declared global
   `uint32` signal word (`r.base.space = .global _`, `r.dtype = .nat`, `(layout r.base).isNone`),
   emits a plain load `.access .load r.base .plain` (which grants no `SyncEdge`) and validates the
   loaded `.nat` cell (`< 2^31`) in the continuation before selecting the branch arm or unfolding
   the loop. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

namespace Uint32GuardCut

/-! ## 1. Explicit `uint32 → int32` cast comparison syntax -/

/-- UNSIGNED (#2596). Ordering comparison operators admitted in explicit `uint32 → int32` guards. -/
inductive CmpOp where
  | eq | ne | lt | le | gt | ge
  deriving Repr, BEq, DecidableEq

/-- UNSIGNED (#2596). Map a TileLang binary comparison operator to `CmpOp`. -/
def CmpOp.ofBinary? : Binary → Option CmpOp
  | .eq => some .eq
  | .ne => some .ne
  | .lt => some .lt
  | .le => some .le
  | .gt => some .gt
  | .ge => some .ge
  | _ => none

/-- UNSIGNED (#2596). Flip a comparison operator when swapping operands. -/
def CmpOp.flip : CmpOp → CmpOp
  | .eq => .eq
  | .ne => .ne
  | .lt => .gt
  | .le => .ge
  | .gt => .lt
  | .ge => .le

/-- UNSIGNED (#2596). Exact signed integer comparison. -/
def CmpOp.eval (op : CmpOp) (a b : Int) : Bool :=
  match op with
  | .eq => decide (a = b)
  | .ne => decide (a ≠ b)
  | .lt => decide (a < b)
  | .le => decide (a ≤ b)
  | .gt => decide (a > b)
  | .ge => decide (a ≥ b)

/-- UNSIGNED (#2596). Swapping operands and flipping `op` preserves the comparison result. -/
theorem CmpOp.eval_flip (op : CmpOp) (a b : Int) : op.flip.eval b a = op.eval a b := by
  cases op <;> simp only [flip, eval]
  · exact decide_eq_decide.mpr eq_comm
  · exact decide_eq_decide.mpr ne_comm

/-- UNSIGNED (#2596). Whether a TileLang dtype operand names signed `int32`. -/
def isInt32DType : Value → Bool
  | .ident `T.int32 | .string "int32" => Bool.true
  | _ => Bool.false

/-- UNSIGNED (#2596). Recognize an explicit `int32` cast of an indexed buffer element:
`T.Cast(T.int32, n[cs])`, `T.Cast("int32", n[cs])`, `T.cast(n[cs], "int32")`, or
`T.cast(n[cs], T.int32)`. Bare uncast reads and casts to other dtypes return `none`. -/
def extractUint32Int32Cast? : Value → Option (Name × List Index)
  | .call `T.Cast [.pos ty, .pos (.index n cs)] =>
    if isInt32DType ty then some (n, cs) else none
  | .call `T.cast [.pos (.index n cs), .pos ty] =>
    if isInt32DType ty then some (n, cs) else none
  | _ => none

/-- UNSIGNED (#2596). Parsed explicit `uint32 → int32` cast comparison, normalized with the cast
operand on the left (`op` flipped if the cast originally stood on the right). -/
structure Uint32CastGuard where
  op : CmpOp
  buf : Name
  coords : List Index
  rhs : Value
  deriving Repr, BEq

/-- UNSIGNED (#2596). Recognize an explicit `uint32 → int32` cast guard comparison. Leaves bare
uncast comparisons (`val[0] == rhs`) unmatched. -/
def uint32CastGuard? : Value → Option Uint32CastGuard
  | .binary b lhs rhs =>
    match CmpOp.ofBinary? b with
    | none => none
    | some op =>
      match extractUint32Int32Cast? lhs with
      | some (n, cs) =>
        if (Params.valueNames rhs).isEmpty then some ⟨op, n, cs, rhs⟩ else none
      | none =>
        match extractUint32Int32Cast? rhs with
        | some (n, cs) =>
          if (Params.valueNames lhs).isEmpty then some ⟨op.flip, n, cs, lhs⟩ else none
        | none => none
  | _ => none

/-- UNSIGNED (#2596). Bare uncast indexed comparison on the left is never matched when the right
side is a pure scalar expression. -/
theorem uint32CastGuard_bare_left (op : Binary) (n : Name) (cs : List Index) (rhs : Value)
    (hr : extractUint32Int32Cast? rhs = none) :
    uint32CastGuard? (.binary op (.index n cs) rhs) = none := by
  unfold uint32CastGuard?
  cases h : CmpOp.ofBinary? op with
  | none => simp [h]
  | some c =>
    dsimp only
    rw [show extractUint32Int32Cast? (.index n cs) = none from rfl, h, hr]

/-- UNSIGNED (#2596). Bare uncast indexed comparison on the right is never matched when the left
side is not an explicit `int32` cast. -/
theorem uint32CastGuard_bare_right (op : Binary) (lhs : Value) (n : Name) (cs : List Index)
    (hl : extractUint32Int32Cast? lhs = none) :
    uint32CastGuard? (.binary op lhs (.index n cs)) = none := by
  unfold uint32CastGuard?
  cases h : CmpOp.ofBinary? op with
  | none => simp [h]
  | some c => simp [h, hl]; rfl

/-- UNSIGNED (#2596). A pure scalar expression (`(Params.valueNames v).isEmpty`) is never an
explicit `T.Cast`/`T.cast` call. -/
theorem extractUint32Int32Cast_of_pure {v : Value} (h : (Params.valueNames v).isEmpty = Bool.true) :
    extractUint32Int32Cast? v = none := by
  cases v with
  | call c args => simp [Params.valueNames] at h
  | _ => rfl

mutual
/-- UNSIGNED (#2596). Whether a statement contains any explicit `uint32 → int32` cast guard. -/
def hasUint32Guard : Statement → Bool
  | .branch c yes no =>
    (uint32CastGuard? c).isSome || hasUint32GuardList yes || hasUint32GuardList no
  | .whileLoop c body =>
    (uint32CastGuard? c).isSome || hasUint32GuardList body
  | .loop _ _ _ body | .kernel _ _ body | .role _ body =>
    hasUint32GuardList body
  | _ => Bool.false

/-- UNSIGNED (#2596). Whether any statement in a list contains an explicit `uint32 → int32` cast
guard. -/
def hasUint32GuardList : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasUint32Guard s || hasUint32GuardList ss
end

/-- UNSIGNED (#2596). `hasUint32GuardList` distributes over list append. -/
theorem hasUint32GuardList_append (a b : List Statement) :
    hasUint32GuardList (a ++ b) = (hasUint32GuardList a || hasUint32GuardList b) := by
  induction a with
  | nil => rfl
  | cons s ss ih => simp [hasUint32GuardList, ih, Bool.or_assoc]

/-! ## 2. Fail-closed `uint32 → int32` cell evaluation & footprint soundness -/

/-- UNSIGNED (#2596). Look up a bound buffer region in `f`. -/
def lookupRegion (f : Expr.Frame) (n : Name) : Except String Expr.Region :=
  match f.names.lookup n with
  | some (.region view) => .ok view
  | _ => .error s!"unknown buffer {n}"

/-- UNSIGNED (#2596). Resolve `n[cs]` in `f` to a single scalar `uint32` (`.nat`) cell region. -/
def resolveUint32Cell (f : Expr.Frame) (n : Name) (cs : List Index) : Except String Expr.Region := do
  let view ← lookupRegion f n
  let r ← view.select (← Expr.subscripts f cs)
  unless r.axes.isEmpty && r.dtype == .nat do
    throw "expected a scalar uint32 cell"
  return r

/-- UNSIGNED (#2596). Read a `uint32` (`.nat`) cell as a signed `int32`, failing closed on
non-`.nat` cells and on upper-half values `n ≥ 2^31`. -/
def readUint32AsInt32 (cell : MemCell) : Except String Int := do
  let some n := cell.readAs .nat | throw "expected a uint32 cell value"
  unless n < 2^31 do throw "uint32 value outside signed int32 range"
  return (n : Int)

/-- UNSIGNED (#2596). Evaluate the scalar comparison right-hand side to an integer in signed `int32`
range. -/
def evalSignedRhs (f : Expr.Frame) (rhs : Value) : Except String Int := do
  match ← Expr.eval f rhs with
  | .integer k => return k
  | .int64 k =>
    if -2^31 ≤ k ∧ k < 2^31 then return k
    else throw "rhs int64 value outside signed int32 range"
  | _ => throw "expected an integer comparison operand"

/-- UNSIGNED (#2596). Fail-closed `uint32 → int32` cast guard evaluator. -/
def evalUint32CastCond (f : Expr.Frame) (g : Uint32CastGuard) : Except String Bool := do
  let r ← resolveUint32Cell f g.buf g.coords
  let lhsVal ← readUint32AsInt32 (f.memory.cell r.base)
  let rhsVal ← evalSignedRhs f g.rhs
  return g.op.eval lhsVal rhsVal

/-- UNSIGNED (#2596). Thread-private `uint32 → int32` cast guard evaluator for local branches:
requires a thread worker and a `.local ctx.cta t` cell before reading via `readUint32AsInt32`. -/
def evalLocalUint32CastCond (ctx : Worker) (f : Expr.Frame) (g : Uint32CastGuard) :
    Except String Bool := do
  let some (_, t) := ctx.thread | throw "uint32 local guard needs a thread"
  let r ← resolveUint32Cell f g.buf g.coords
  unless r.base.space = .local ctx.cta t do
    throw "uint32 local guard requires a thread-private uint32 cell"
  let lhsVal ← readUint32AsInt32 (f.memory.cell r.base)
  let rhsVal ← evalSignedRhs f g.rhs
  return g.op.eval lhsVal rhsVal

/-- UNSIGNED (#2596). Address of the cell selected by `n[cs]` in `f`, if it resolves. -/
def cellReadAddr (f : Expr.Frame) (n : Name) (cs : List Index) : Set Addr :=
  match (do let view ← lookupRegion f n; view.select (← Expr.subscripts f cs)) with
  | .ok r => {r.base}
  | .error _ => ∅

/-- UNSIGNED (#2596). Exact read footprint of an explicit `uint32 → int32` cast guard in `f`. -/
def guardReads (f : Expr.Frame) (g : Uint32CastGuard) : Set Addr :=
  Expr.indexReads f g.coords ∪ cellReadAddr f g.buf g.coords ∪ Expr.evalReads f g.rhs

/-- UNSIGNED (#2596). For scalar index coordinates (`Expr.indexReads f g.coords = ∅`), `guardReads`
simplifies to `{r.base} ∪ Expr.evalReads f g.rhs`. -/
theorem guardReads_eq_of_scalar {f : Expr.Frame} {g : Uint32CastGuard} {r : Expr.Region}
    (hidx : Expr.indexReads f g.coords = ∅)
    (hres : resolveUint32Cell f g.buf g.coords = .ok r) :
    guardReads f g = {r.base} ∪ Expr.evalReads f g.rhs := by
  unfold resolveUint32Cell at hres
  obtain ⟨view, hview, hres⟩ := Expr.bind_ok hres
  obtain ⟨subs, hsubs, hres⟩ := Expr.bind_ok hres
  obtain ⟨r', hsel, hres⟩ := Expr.bind_ok hres
  have hr : r' = r := by
    simp only [bind, Except.bind, pure, Except.pure] at hres
    split at hres
    · cases hres; rfl
    · cases hres
  subst hr
  have hcell : cellReadAddr f g.buf g.coords = {r'.base} := by
    simp [cellReadAddr, hview, hsubs, hsel, bind, Except.bind]
  simp [guardReads, hidx, hcell]

private theorem agree_mono {S T : Set Addr} {σ₁ σ₂ : DistState} (h : S ⊆ T)
    (ht : DistState.AgreesOn T σ₁ σ₂) : DistState.AgreesOn S σ₁ σ₂ :=
  fun p hp => ht p (h hp)

/-- UNSIGNED (#2596). Subscripts depend only on `Expr.indexReads`, proved using public
`Expr.eval_congr`. -/
theorem subscripts_congr (f : Expr.Frame) (σ : DistState) :
    ∀ (coords : List Index),
      DistState.AgreesOn (Expr.indexReads f coords) f.memory σ →
      Expr.subscripts { f with memory := σ } coords = Expr.subscripts f coords ∧
        Expr.indexReads { f with memory := σ } coords = Expr.indexReads f coords
  | [], _ => ⟨by simp [Expr.subscripts], rfl⟩
  | .atIndex x :: xs, h => by
    have hx := Expr.eval_congr f σ x (agree_mono (fun p hp => Or.inl hp) h)
    have hxs := subscripts_congr f σ xs (agree_mono (fun p hp => Or.inr hp) h)
    refine ⟨?_, ?_⟩
    · simp only [Expr.subscripts, hx.1, hxs.1]
    · simp only [Expr.indexReads, hx.2, hxs.2]
  | .slice lo hi :: xs, h => by
    have hopt : ∀ o : Option Value,
        DistState.AgreesOn (Expr.optReads f o) f.memory σ →
        o.map (Expr.eval { f with memory := σ }) = o.map (Expr.eval f) ∧
          Expr.optReads { f with memory := σ } o = Expr.optReads f o := by
      intro o hag
      cases o with
      | none => exact ⟨rfl, rfl⟩
      | some x =>
        have hx := Expr.eval_congr f σ x hag
        exact ⟨by simp [hx.1], hx.2⟩
    have hlo := hopt lo (agree_mono (fun p hp => Or.inl (Or.inl hp)) h)
    have hhi := hopt hi (agree_mono (fun p hp => Or.inl (Or.inr hp)) h)
    have hxs := subscripts_congr f σ xs (agree_mono (fun p hp => Or.inr hp) h)
    refine ⟨?_, ?_⟩
    · cases lo <;> cases hi <;> simp_all [Expr.subscripts]
    · simp only [Expr.indexReads, hlo.2, hhi.2, hxs.2]

private theorem lookupRegion_memory (f : Expr.Frame) (σ : DistState) (n : Name) :
    lookupRegion { f with memory := σ } n = lookupRegion f n := rfl

private theorem resolveUint32Cell_congr (f : Expr.Frame) (σ : DistState) (n : Name)
    (cs : List Index) (h : DistState.AgreesOn (Expr.indexReads f cs) f.memory σ) :
    resolveUint32Cell { f with memory := σ } n cs = resolveUint32Cell f n cs ∧
      cellReadAddr { f with memory := σ } n cs = cellReadAddr f n cs := by
  have hsub := (subscripts_congr f σ cs h).1
  refine ⟨?_, ?_⟩
  · simp only [resolveUint32Cell, lookupRegion_memory, hsub]
  · simp only [cellReadAddr, lookupRegion_memory, hsub]

/-- UNSIGNED (#2596). Read-footprint determinism for `evalUint32CastCond`: two states agreeing on
`guardReads f g` give the same read footprint and the same evaluation outcome. -/
theorem evalUint32CastCond_congr (f : Expr.Frame) (σ : DistState) (g : Uint32CastGuard)
    (h : DistState.AgreesOn (guardReads f g) f.memory σ) :
    guardReads { f with memory := σ } g = guardReads f g ∧
      evalUint32CastCond { f with memory := σ } g = evalUint32CastCond f g := by
  have hidx := subscripts_congr f σ g.coords
    (agree_mono (fun p hp => Or.inl (Or.inl hp)) h)
  have hres := resolveUint32Cell_congr f σ g.buf g.coords
    (agree_mono (fun p hp => Or.inl (Or.inl hp)) h)
  have hrhs := Expr.eval_congr f σ g.rhs
    (agree_mono (fun p hp => Or.inr hp) h)
  refine ⟨by simp only [guardReads, hidx.2, hres.2, hrhs.2], ?_⟩
  unfold evalUint32CastCond
  rw [hres.1]
  cases hr : resolveUint32Cell f g.buf g.coords with
  | error e => rfl
  | ok r =>
    have hmem : r.base ∈ cellReadAddr f g.buf g.coords := by
      unfold resolveUint32Cell at hr
      obtain ⟨view, hview, hr⟩ := Expr.bind_ok hr
      obtain ⟨subs, hsubs, hr⟩ := Expr.bind_ok hr
      obtain ⟨r', hsel, hr⟩ := Expr.bind_ok hr
      have hreq : r' = r := by
        simp only [bind, Except.bind, pure, Except.pure] at hr
        split at hr
        · cases hr; rfl
        · cases hr
      subst hreq
      simp only [cellReadAddr, hview, hsubs, hsel, bind, Except.bind]
      rfl
    have hcell : σ.cell r.base = f.memory.cell r.base :=
      (h r.base (Or.inl (Or.inr hmem))).symm
    simp only [bind, Except.bind, hcell, evalSignedRhs, hrhs.1]

/-- UNSIGNED (#2596). Read-footprint determinism for `evalLocalUint32CastCond`. -/
theorem evalLocalUint32CastCond_congr (ctx : Worker) (f : Expr.Frame) (σ : DistState)
    (g : Uint32CastGuard) (h : DistState.AgreesOn (guardReads f g) f.memory σ) :
    guardReads { f with memory := σ } g = guardReads f g ∧
      evalLocalUint32CastCond ctx { f with memory := σ } g = evalLocalUint32CastCond ctx f g := by
  have hidx := subscripts_congr f σ g.coords
    (agree_mono (fun p hp => Or.inl (Or.inl hp)) h)
  have hres := resolveUint32Cell_congr f σ g.buf g.coords
    (agree_mono (fun p hp => Or.inl (Or.inl hp)) h)
  have hrhs := Expr.eval_congr f σ g.rhs
    (agree_mono (fun p hp => Or.inr hp) h)
  refine ⟨by simp only [guardReads, hidx.2, hres.2, hrhs.2], ?_⟩
  unfold evalLocalUint32CastCond
  cases hth : ctx.thread with
  | none => rfl
  | some wt =>
    rw [hres.1]
    cases hr : resolveUint32Cell f g.buf g.coords with
    | error e => rfl
    | ok r =>
      have hmem : r.base ∈ cellReadAddr f g.buf g.coords := by
        unfold resolveUint32Cell at hr
        obtain ⟨view, hview, hr⟩ := Expr.bind_ok hr
        obtain ⟨subs, hsubs, hr⟩ := Expr.bind_ok hr
        obtain ⟨r', hsel, hr⟩ := Expr.bind_ok hr
        have hreq : r' = r := by
          simp only [bind, Except.bind, pure, Except.pure] at hr
          split at hr
          · cases hr; rfl
          · cases hr
        subst hreq
        simp only [cellReadAddr, hview, hsubs, hsel, bind, Except.bind]
        rfl
      have hcell : σ.cell r.base = f.memory.cell r.base :=
        (h r.base (Or.inl (Or.inr hmem))).symm
      simp only [bind, Except.bind, hcell, evalSignedRhs, hrhs.1]

/-- UNSIGNED (#2596). Guard-evaluator effect reading `guardReads · g` and writing `∅`. -/
def guardFx (g : Uint32CastGuard) : Fx :=
  Fx.cond (evalUint32CastCond · g) (guardReads · g) (fun _ => Fx.ok)

/-- UNSIGNED (#2596). `guardFx` has sound footprints (`Fx.Sound`) in every worker context. -/
theorem guardFx_sound (ctx : Worker) (g : Uint32CastGuard) : (guardFx g).Sound ctx :=
  Fx.cond_sound (fun f σ h => evalUint32CastCond_congr f σ g h) (fun _ _ => Fx.ok_sound ctx)

/-- UNSIGNED (#2596). The S3 segment of `guardFx` has `FootprintSound` at every scoped frame. -/
theorem guardSegment_sound {ctx : Worker} {f : Expr.Frame} (hs : Expr.Scoped ctx.agent f.names)
    (g : Uint32CastGuard) : ((guardFx g).segment ctx f).FootprintSound :=
  (guardFx_sound ctx g).segment f hs

/-- UNSIGNED (#2596). Complete soundness characterization of `evalUint32CastCond`:
1. Exact agreement with `g.op.eval (n : Int) k` for every `n < 2^31`.
2. Fail-closed `"uint32 value outside signed int32 range"` for every `n ≥ 2^31`.
3. Fail-closed `"expected a uint32 cell value"` for every non-`.nat` cell.
4. Read-footprint determinism on `guardReads f g`. -/
theorem evalUint32CastCond_sound (f : Expr.Frame) (g : Uint32CastGuard) :
    (∀ r n k, resolveUint32Cell f g.buf g.coords = .ok r →
      f.memory.cell r.base = .of .nat n → n < 2^31 →
      evalSignedRhs f g.rhs = .ok k →
      evalUint32CastCond f g = .ok (g.op.eval (n : Int) k)) ∧
    (∀ r n, resolveUint32Cell f g.buf g.coords = .ok r →
      f.memory.cell r.base = .of .nat n → 2^31 ≤ n →
      evalUint32CastCond f g = .error "uint32 value outside signed int32 range") ∧
    (∀ r, resolveUint32Cell f g.buf g.coords = .ok r →
      (f.memory.cell r.base).readAs .nat = none →
      evalUint32CastCond f g = .error "expected a uint32 cell value") ∧
    (∀ σ, DistState.AgreesOn (guardReads f g) f.memory σ →
      guardReads { f with memory := σ } g = guardReads f g ∧
        evalUint32CastCond { f with memory := σ } g = evalUint32CastCond f g) := by
  refine ⟨?_, ?_, ?_, fun σ h => evalUint32CastCond_congr f σ g h⟩
  · intro r n k hres hcell hlt hrhs
    have hlt' : (n : Nat) < 2147483648 := hlt
    simp [evalUint32CastCond, hres, hcell, readUint32AsInt32, hlt', hrhs,
      bind, Except.bind, pure, Except.pure]
  · intro r n hres hcell hge
    have hnot : ¬ (n : Nat) < 2147483648 := Nat.not_lt.mpr hge
    simp [evalUint32CastCond, hres, hcell, readUint32AsInt32, hnot,
      bind, Except.bind]
  · intro r hres hnone
    simp [evalUint32CastCond, hres, readUint32AsInt32, hnone,
      bind, Except.bind]

/-- UNSIGNED (#2596). Guard continuation predicate for a loaded global `uint32` signal cell. -/
def uint32GuardTest (op : CmpOp) (rhsVal : Int) (old : MemCell) : Except String Bool := do
  let lhsVal ← readUint32AsInt32 old
  return op.eval lhsVal rhsVal

end Uint32GuardCut

/-! ## 3. Mode 2: Global `uint32` signal-word guard cut (`Cursor` layer) -/

namespace Cursor

/-- UNSIGNED (#2596). Extract `(cond, yes, no)` from a branch or while-loop guard statement. -/
def guardShape? : Statement → Option (Value × List Statement × List Statement)
  | .branch cond yes no => some (cond, yes, no)
  | s@(.whileLoop cond body) => some (cond, body ++ [s], [])
  | _ => none

/-- UNSIGNED (#2596). Global `uint32` signal-word explicit-cast guard cut.
For a declared global `uint32` signal (`r.base.space = .global _`, `r.dtype = .nat`,
`(layout r.base).isNone`) under explicit `T.Cast(T.int32, sig[i]) <cmp> rhs` or
`T.cast(sig[i], "int32") <cmp> rhs`, emits `.access .load r.base .plain` and checks
`old = .of .nat n` with `n < 2^31` in the continuation before selecting `yes`/`no` (for `.branch`)
or repeating/exiting (for `.whileLoop`). -/
noncomputable def resolveUint32GuardCut (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match guardShape? s with
  | none => .error "expected a uint32 signal guard"
  | some (cond, yes, no) =>
    match Uint32GuardCut.uint32CastGuard? cond with
    | none => .error "expected an explicit uint32 cast guard"
    | some g =>
      if !q.signals.contains g.buf then .error "expected a declared signal"
      else if g.coords.isEmpty || !(Params.indicesNames g.coords).isEmpty then
        .error "expected scalar signal indices"
      else
        match q.names.lookup g.buf with
        | some (.region view) =>
          match Expr.subscripts (q.frame (.single default)) g.coords with
          | .error e => .error e
          | .ok subs =>
            match view.select subs with
            | .error e => .error e
            | .ok r =>
              if !(r.axes.isEmpty && r.dtype == .nat && !r.int64) then
                .error "expected one uint32 signal cell"
              else
                match r.base.space with
                | .global _ =>
                  if !(layout r.base).isNone then
                    .error "uint32 conflicts with a signed signal layout"
                  else
                    match Uint32GuardCut.evalSignedRhs (q.frame (.single default)) g.rhs with
                    | .error e => .error e
                    | .ok rhsVal =>
                      .ok (CursorEvent.signalGuard a r.base .plain
                        (Uint32GuardCut.uint32GuardTest g.op rhsVal)
                        fun b => .ok { q with todo := (if b then yes else no) ++ q.todo })
                | _ => .error "expected a global uint32 signal word"
        | _ => .error "unbound signal"

/-- UNSIGNED (#2596). Additive cut resolver extending `Cursor.resolveCut` with explicit
`uint32 → int32` cast guards on global `uint32` signal words. Bare uncast guards and every other
statement delegate unchanged to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithUint32Guard (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .branch cond .. | .whileLoop cond _ =>
    match Uint32GuardCut.uint32CastGuard? cond with
    | some _ => q.resolveUint32GuardCut s a layout
    | none => q.resolveCut s a layout
  | _ => q.resolveCut s a layout

/-- UNSIGNED (#2596). `Cursor.cutAfterWith` instantiated with `resolveCutWithUint32Guard`. -/
noncomputable abbrev cutAfterWithUint32Guard (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout f

/-- UNSIGNED (#2596). `Cursor.checkedEffectWith` instantiated with `resolveCutWithUint32Guard`. -/
noncomputable abbrev checkedEffectWithUint32Guard (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithUint32Guard ctx layout lib

/-- UNSIGNED (#2596). `Cursor.programWith` instantiated with `resolveCutWithUint32Guard`. -/
noncomputable abbrev programWithUint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithUint32Guard ctx layout lib

/-- UNSIGNED (#2596). Footprint soundness of `Cursor.programWithUint32Guard`. -/
theorem programWithUint32Guard_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32Guard ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithUint32Guard hk ha layout pc hs

/-- UNSIGNED (#2596). Default-library footprint soundness of `Cursor.programWithUint32Guard`. -/
theorem programWithUint32Guard_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32Guard ctx layout).segment pc).FootprintSound :=
  programWithUint32Guard_sound_lib (contractsSound ctx) ha layout pc hs

/-- UNSIGNED (#2596). Every successful `resolveUint32GuardCut` emits a single plain load of a
global `uint32` word, which grants no `SyncEdge` on either side. -/
theorem resolveUint32GuardCut_no_syncEdge {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {m : Emission} {gs : List Emission} {k : List (Option MemCell) → Except String Cursor}
    (h : q.resolveUint32GuardCut s a layout = .ok (.emitGroup m gs k))
    (reach : ShmemReach) (addr : Addr) (x y : Agent × Event) :
    (∃ p, m = ⟨a, .access .load p .plain, .noValue⟩ ∧ gs = []) ∧
      ¬ SyncEdge reach addr (m.actor, m.event) y ∧
      ¬ SyncEdge reach addr x (m.actor, m.event) := by
  unfold resolveUint32GuardCut at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; swap; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; swap; · cases h
  split at h; · cases h
  split at h; · cases h
  simp only [CursorEvent.signalGuard, Except.ok.injEq, Next.emitGroup.injEq] at h
  obtain ⟨hm, hgs, -⟩ := h
  subst hm; subst hgs
  refine ⟨⟨_, rfl, rfl⟩, ?_, ?_⟩
  · rintro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  · exact not_syncEdge_of_plain (c := .word _) (.inr rfl)

/-- UNSIGNED (#2596). On any statement without an explicit `uint32 → int32` cast guard,
`resolveCutWithUint32Guard` agrees identically with frozen `Cursor.resolveCut`. -/
theorem resolveCutWithUint32Guard_of_not_hasUint32Guard (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32GuardCut.hasUint32Guard s = Bool.false) :
    q.resolveCutWithUint32Guard s a layout = q.resolveCut s a layout := by
  cases s with
  | branch c yes no =>
    have hnone : Uint32GuardCut.uint32CastGuard? c = none := by
      simp [Uint32GuardCut.hasUint32Guard] at h
      exact h.1.1
    simp [resolveCutWithUint32Guard, hnone]
  | whileLoop c body =>
    have hnone : Uint32GuardCut.uint32CastGuard? c = none := by
      simp [Uint32GuardCut.hasUint32Guard] at h
      exact h.1
    simp [resolveCutWithUint32Guard, hnone]
  | _ => rfl

/-- UNSIGNED (#2596). On any cursor whose statements contain no explicit `uint32 → int32` cast
guard, `cutAfterWithUint32Guard` agrees with frozen `Cursor.cutAfter`. -/
theorem cutAfterWithUint32Guard_of_not_hasUint32Guard (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false) :
    p.cutAfterWithUint32Guard ctx layout f = p.cutAfter ctx layout f := by
  have hrest : Uint32GuardCut.hasUint32GuardList p.rest = Bool.false := by
    rw [Cursor.todo_split p, Uint32GuardCut.hasUint32GuardList_append] at h
    exact (Bool.or_eq_false_iff.mp h).2
  unfold cutAfterWithUint32Guard Cursor.cutAfterWith Cursor.cutAfter
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      rw [hr] at hrest
      have hs : Uint32GuardCut.hasUint32Guard s = Bool.false :=
        (Bool.or_eq_false_iff.mp hrest).1
      exact resolveCutWithUint32Guard_of_not_hasUint32Guard _ s ctx.agent layout hs

/-- UNSIGNED (#2596). On any cursor with no explicit `uint32 → int32` cast guard,
`Cursor.programWithUint32Guard` agrees with frozen `Cursor.program`. -/
theorem programWithUint32Guard_of_not_hasUint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false) :
    (programWithUint32Guard ctx layout lib).segment (.ok p) =
        (Cursor.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithUint32Guard ctx layout lib).next (.ok p) σ =
        (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout =
      p.cutAfter ctx layout :=
    funext fun f => cutAfterWithUint32Guard_of_not_hasUint32Guard ctx p layout f h
  refine ⟨?_, fun σ => ?_⟩
  · show (p.checkedEffectWith Cursor.resolveCutWithUint32Guard ctx layout lib).segment ctx
        (p.frame (.single default)) =
      (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
    simp only [Cursor.checkedEffectWith, Cursor.checkedEffect, hcut]
  · show ((p.effect ctx lib).run (p.frame σ) >>=
        p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout).toOption.getD .finish =
      ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfter ctx layout).toOption.getD .finish
    rw [hcut]

/-- UNSIGNED (#2596). Bare uncast `uint32` branch guards (`if sig[i] <op> rhs:`) are NOT matched by
`uint32CastGuard?`, delegate to `Cursor.resolveCut`, and fail closed with
`"uint32 guard requires an explicit conversion"`. -/
theorem resolveCutWithUint32Guard_bare_uint32_refused
    {q : Cursor} {op : Binary} {n : Name} {cs : List Index} {rhs : Value}
    {yes no : List Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {view r : Expr.Region} {subs : List Expr.Subscript}
    (hsig : q.signals.contains n = Bool.true)
    (hcs : (!cs.isEmpty && (Params.indicesNames cs).isEmpty) = Bool.true)
    (hrhs : (Params.valueNames rhs).isEmpty = Bool.true)
    (hlookup : q.names.lookup n = some (.region view))
    (hsubs : Expr.subscripts (q.frame (.single default)) cs = .ok subs)
    (hsel : view.select subs = .ok r)
    (haxes : r.axes.isEmpty = Bool.true)
    (hnat : r.dtype = .nat) :
    Uint32GuardCut.uint32CastGuard? (.binary op (.index n cs) rhs) = none ∧
      q.resolveCutWithUint32Guard (.branch (.binary op (.index n cs) rhs) yes no) a layout =
        .error "uint32 guard requires an explicit conversion" := by
  have hnone : Uint32GuardCut.uint32CastGuard? (.binary op (.index n cs) rhs) = none :=
    Uint32GuardCut.uint32CastGuard_bare_left op n cs rhs
      (Uint32GuardCut.extractUint32Int32Cast_of_pure hrhs)
  refine ⟨hnone, ?_⟩
  simp only [resolveCutWithUint32Guard, hnone]
  dsimp only [Cursor.resolveCut]
  unfold_private VeriTile.TileLang.Scale.Cursor VeriTile.TileLang.Scale.Cursor.resolveGuard
  unfold_private VeriTile.TileLang.Scale.Cursor VeriTile.TileLang.Scale.Cursor.wordAt
  have hmem : n ∈ q.signals := List.contains_iff_mem.mp hsig
  simp [hrhs, hmem, hcs, hlookup, hsubs, hsel, haxes, hnat,
    bind, Except.bind, pure, Except.pure]

end Cursor

/-! ## 4. Mode 1: Local thread-private `uint32` result-cell branch (`Nested` layer) -/

namespace Nested

private def blockedUint32 (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

mutual
/-- UNSIGNED (#2596). Statement walker extending `Nested.walkS` with thread-private explicit
`uint32 → int32` cast branch guards. A declared signal guard (`Cursor.site`) still stops the walk
so `Cursor.resolveCutWithUint32Guard` resolves it as a distributed load cut. -/
noncomputable def walkSWithUint32Guard : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.site signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else
      match Uint32GuardCut.uint32CastGuard? c with
      | some g =>
        .cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
          (Uint32GuardCut.guardReads · g) fun
            | Bool.true => walkLWithUint32Guard yes after K lib
            | Bool.false => walkLWithUint32Guard no after K lib
      | none =>
        if Macro.anyNestedList (Cursor.site signals) yes ||
            Macro.anyNestedList (Cursor.site signals) no ||
            Uint32GuardCut.hasUint32GuardList yes ||
            Uint32GuardCut.hasUint32GuardList no then
          .cond (Expr.eval · c) (Expr.evalReads · c) fun
            | .boolean Bool.true => walkLWithUint32Guard yes after K lib
            | .boolean Bool.false => walkLWithUint32Guard no after K lib
            | _ => .fail "expected a boolean condition"
        else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    Nested.plain ctx signals chk s after K lib

/-- UNSIGNED (#2596). Statement-list walker extending `Nested.walkL` with thread-private explicit
`uint32 → int32` cast branch guards. -/
noncomputable def walkLWithUint32Guard : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithUint32Guard s (ss ++ after) (walkLWithUint32Guard ss after K lib) lib
end

/-- UNSIGNED (#2596). Induction principle for `walkLWithUint32Guard`. -/
theorem walkLWithUint32Guard_rec_lib (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.site signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithUint32Guard ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithUint32Guard ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (uint32Branch : ∀ c g yes no after K (k : Bool → Walk),
      Uint32GuardCut.uint32CastGuard? c = some g →
      (∀ b : Bool, k b =
        walkLWithUint32Guard ctx signals chk (if b then yes else no) after K lib) →
      (∀ b : Bool, P (walkLWithUint32Guard ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
        (Uint32GuardCut.guardReads · g) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkLWithUint32Guard ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithUint32Guard ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithUint32Guard ctx signals chk s (ss ++ after)
      (walkLWithUint32Guard ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithUint32Guard]
      split
      · exact leaf _ _ (by assumption)
      · cases hg : Uint32GuardCut.uint32CastGuard? c with
        | some g =>
          dsimp only
          refine uint32Branch c g yes no _ _ _ hg (fun b => by cases b <;> rfl) (fun b => ?_)
          have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
        | none =>
          dsimp only
          split
          · refine branch c yes no _ _ _ (fun b => by cases b <;> rfl)
              (fun v hv => ?_) (fun b => ?_)
            · cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl
            · have hy : sizeOf yes < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              have hno : sizeOf no < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              cases b
              · exact ih _ hno no rfl _ _ hss
              · exact ih _ hy yes rfl _ _ hss
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithUint32Guard, Nested.plain]
      split
      · exact leaf _ _ (by assumption)
      split
      · exact fail _ _
      · exact step _ _ _ hss

end

/-- UNSIGNED (#2596). Cursor walk supporting both nested communication sites and thread-private
explicit `uint32 → int32` cast branch guards (evaluated after `LocalWord.writeback`). -/
noncomputable def walkWithUint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code ||
      Uint32GuardCut.hasUint32GuardList p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithUint32Guard ctx p.signals
        (checkWith Cursor.resolveCutWithUint32Guard ctx layout p) p.todo []
        (.leaf (checkWith Cursor.resolveCutWithUint32Guard ctx layout p []) []) lib)
  else flatWith Cursor.resolveCutWithUint32Guard ctx layout p lib

/-- UNSIGNED (#2596). Nested-branch `AgentProgram` with both local and global explicit
`uint32 → int32` cast guard support. -/
noncomputable def programWithUint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithUint32Guard ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithUint32Guard ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout fr.1).toOption.getD
      .finish

/-- UNSIGNED (#2596). Per-thread TileScale launch with `Nested.programWithUint32Guard` and
`Ops.threadLibraryAt`, preserving `Nested.threadLaunchAt`'s `start` (`ThreadReturn.uniformCheck` +
`Nested.generatedStart`). -/
noncomputable def threadLaunchAtWithUint32Guard (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Nested.threadLaunchAt plan env σ threads body signals floats
  { base with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then
          programWithUint32Guard a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
        else blockedUint32 actor
      | none => blockedUint32 actor }

/-! ## 5. Soundness, cut invariants, and agreement with frozen `Nested` -/

private theorem fx_ext_u32 {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem flatWith_fx_u32 (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    (flatWith res ctx layout p lib).fx = p.checkedEffectWith res ctx layout lib :=
  fx_ext_u32 (fun f => by
    simp only [Walk.fx, flatWith]
    cases (p.checkedEffectWith res ctx layout lib).run f <;> rfl) rfl rfl

private theorem checkWith_memory_u32 (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) (σ : DistState) :
    checkWith res ctx layout p r { f with memory := σ } = checkWith res ctx layout p r f := rfl

private theorem leaf_ok_u32 {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_u32 {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem resume_rest_u32 (p : Cursor) : (resume p p.rest).rest = p.rest := by
  cases h : p.rest with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])

private theorem resume_cutWith_u32 (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.rest).cutAfterWith res ctx layout f = p.cutAfterWith res ctx layout f := by
  unfold Cursor.cutAfterWith
  rw [resume_rest_u32]
  rfl

/-- UNSIGNED (#2596). Footprint soundness of `Nested.walkWithUint32Guard`. -/
theorem walkWithUint32Guard_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithUint32Guard ctx layout p lib).Sound ctx := by
  unfold walkWithUint32Guard
  split
  · refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithUint32Guard_rec_lib ctx p.signals
      (checkWith Cursor.resolveCutWithUint32Guard ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWith_memory_u32 _ ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ g _ _ _ _ k _ hb hP => ?_)
      p.todo [] _
      (Walk.leaf_sound (checkWith_memory_u32 _ ctx layout p _) _)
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
  · have hs := p.checkedEffectWith_sound_lib Cursor.resolveCutWithUint32Guard hk ha layout
    refine ⟨by rw [flatWith_fx_u32]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$>
      (p.checkedEffectWith Cursor.resolveCutWithUint32Guard ctx layout lib).run
        { f with memory := σ } = _
    rw [hτ]; rfl

/-- UNSIGNED (#2596). Footprint soundness of `Nested.programWithUint32Guard` for any sound library. -/
theorem programWithUint32Guard_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32Guard ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithUint32Guard]
  | ok p => exact (walkWithUint32Guard_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

/-- UNSIGNED (#2596). Default-library footprint soundness of `Nested.programWithUint32Guard`. -/
theorem programWithUint32Guard_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithUint32Guard ctx layout).segment pc).FootprintSound :=
  programWithUint32Guard_sound_lib (contractsSound ctx) ha layout pc hs

/-- UNSIGNED (#2596). Footprint soundness for every actor of `Nested.threadLaunchAtWithUint32Guard`. -/
theorem threadLaunchAtWithUint32Guard_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithUint32Guard plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchAtWithUint32Guard]
  cases h : threads actor with
  | none => constructor <;> simp [blockedUint32]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithUint32Guard_sound_lib (contractsSoundAt_threadLibraryAt a.worker plan)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedUint32]

/-- UNSIGNED (#2596). Participating-thread program of `Nested.threadLaunchAtWithUint32Guard`. -/
theorem threadLaunchAtWithUint32Guard_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithUint32Guard plan env σ threads body signals floats).program a.threadAgent =
      programWithUint32Guard a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [threadLaunchAtWithUint32Guard, h, if_true]

/-- UNSIGNED (#2596). A successful `walkWithUint32Guard` stops only at a resolved site (or `[]`). -/
theorem walkWithUint32Guard_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithUint32Guard ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true := by
  unfold walkWithUint32Guard at h
  split at h
  · have key := walkLWithUint32Guard_rec_lib ctx p.signals
      (checkWith Cursor.resolveCutWithUint32Guard ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u32 h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c _ _ _ _ k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_u32 hv h
        rw [hb] at h; exact hP b f g r h)
      (fun _ _ _ _ _ _ k _ hb hP f g r h => by
        obtain ⟨b, -, h⟩ := Expr.bind_ok h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWith Cursor.resolveCutWithUint32Guard ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u32 h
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
    exact ⟨⟨e, by rw [resume_cutWith_u32]; exact he⟩, fun s ss h => Cursor.rest_head h⟩

/-- UNSIGNED (#2596). Every executable segment of `Nested.programWithUint32Guard` resolves its
next event through `cutAfterWithUint32Guard`. -/
theorem programWithUint32Guard_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithUint32Guard ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithUint32Guard ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout f =
        .ok ((programWithUint32Guard ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithUint32Guard ctx layout p lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hw : (walkWithUint32Guard ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithUint32Guard_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithUint32Guard ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout fr.1).toOption.getD
        .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout
        f).toOption.getD .finish)
      rw [he]; rfl

/-- UNSIGNED (#2596). Next-event determinism for `Nested.programWithUint32Guard`. -/
theorem nextWithUint32Guard_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithUint32Guard ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithUint32Guard ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithUint32Guard ctx layout lib).next (.ok p) τ =
      (programWithUint32Guard ctx layout lib).next (.ok p) σ := by
  have hs := walkWithUint32Guard_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithUint32Guard ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithUint32Guard ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithUint32Guard ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout fr.1).toOption.getD
      .finish =
    ((walkWithUint32Guard ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout fr.1).toOption.getD
      .finish
  rw [hτ, h, hg]; rfl

private theorem walkLWithUint32Guard_eq_walkL (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Uint32GuardCut.hasUint32GuardList r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K, Uint32GuardCut.hasUint32GuardList l = Bool.false →
      Uint32GuardCut.hasUint32GuardList after = Bool.false →
      walkLWithUint32Guard ctx signals chk₁ l after K lib =
        Nested.walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss_g : Uint32GuardCut.hasUint32GuardList ss = Bool.false :=
      (Bool.or_eq_false_iff.mp hl).2
    have hs_g : Uint32GuardCut.hasUint32Guard s = Bool.false :=
      (Bool.or_eq_false_iff.mp hl).1
    have hss_eq : walkLWithUint32Guard ctx signals chk₁ ss after K lib =
        Nested.walkL ctx signals chk₂ ss after K lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
        hss_g hafter
    have htail_g : Uint32GuardCut.hasUint32GuardList (s :: (ss ++ after)) = Bool.false := by
      simp [Uint32GuardCut.hasUint32GuardList, Uint32GuardCut.hasUint32GuardList_append,
        hs_g, hss_g, hafter]
    have hss_after_g : Uint32GuardCut.hasUint32GuardList (ss ++ after) = Bool.false := by
      simp [Uint32GuardCut.hasUint32GuardList_append, hss_g, hafter]
    show walkSWithUint32Guard ctx signals chk₁ s (ss ++ after)
        (walkLWithUint32Guard ctx signals chk₁ ss after K lib) lib =
      Nested.walkS ctx signals chk₂ s (ss ++ after)
        (Nested.walkL ctx signals chk₂ ss after K lib) lib
    rw [hss_eq]
    cases s with
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_g
        exact hs_g.1.1
      have hy_g : Uint32GuardCut.hasUint32GuardList yes = Bool.false := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_g; exact hs_g.1.2
      have hno_g : Uint32GuardCut.hasUint32GuardList no = Bool.false := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_g; exact hs_g.2
      have hy_lt : sizeOf yes < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hno_lt : sizeOf no < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hy_eq : walkLWithUint32Guard ctx signals chk₁ yes (ss ++ after)
          (Nested.walkL ctx signals chk₂ ss after K lib) lib =
          Nested.walkL ctx signals chk₂ yes (ss ++ after)
            (Nested.walkL ctx signals chk₂ ss after K lib) lib :=
        ih _ hy_lt yes rfl (ss ++ after) _ hy_g hss_after_g
      have hno_eq : walkLWithUint32Guard ctx signals chk₁ no (ss ++ after)
          (Nested.walkL ctx signals chk₂ ss after K lib) lib =
          Nested.walkL ctx signals chk₂ no (ss ++ after)
            (Nested.walkL ctx signals chk₂ ss after K lib) lib :=
        ih _ hno_lt no rfl (ss ++ after) _ hno_g hss_after_g
      simp only [walkSWithUint32Guard, Nested.walkS, hbc, hy_g, hno_g, Bool.or_false]
      split
      · rw [hchk _ htail_g]
      · split
        · congr 1
          funext v
          cases v with
          | boolean b => cases b <;> simp [hy_eq, hno_eq]
          | _ => rfl
        · rfl
    | _ =>
      simp only [walkSWithUint32Guard, Nested.walkS, Nested.plain]
      split
      · rw [hchk _ htail_g]
      · rfl

private theorem walk_rest_noGuard {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (hno : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false)
    (hw : (Nested.walk ctx layout p lib).run f = .ok (g, r)) :
    Uint32GuardCut.hasUint32GuardList r = Bool.false := by
  unfold Nested.walk at hw
  split at hw
  · have key := Nested.walkL_rec_lib ctx p.signals (Nested.check ctx layout p) lib
      (fun W list => Uint32GuardCut.hasUint32GuardList list = Bool.false →
        ∀ f g r, W.run f = .ok (g, r) → Uint32GuardCut.hasUint32GuardList r = Bool.false)
      (fun s after _ hl f g r h => by
        obtain ⟨-, -, rfl⟩ := leaf_ok_u32 h; exact hl)
      (fun _ _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK hl f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK (Bool.or_eq_false_iff.mp hl).2 g₁ g r h)
      (fun c yes no after _ k hb hv hP hl f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_u32 hv h
        rw [hb] at h
        have h1 : Uint32GuardCut.hasUint32Guard (.branch c yes no) = Bool.false :=
          (Bool.or_eq_false_iff.mp hl).1
        have h2 : Uint32GuardCut.hasUint32GuardList after = Bool.false :=
          (Bool.or_eq_false_iff.mp hl).2
        simp only [Uint32GuardCut.hasUint32Guard, Bool.or_eq_false_iff] at h1
        have hbr : Uint32GuardCut.hasUint32GuardList ((if b then yes else no) ++ after) = Bool.false := by
          cases b <;> simp [Uint32GuardCut.hasUint32GuardList_append, h1.1.2, h1.2, h2]
        exact hP b hbr f g r h)
      p.todo [] (.leaf (Nested.check ctx layout p []) [])
      (fun _ _ _ _ h => by
        obtain ⟨-, -, rfl⟩ := leaf_ok_u32 h; rfl)
    obtain ⟨g₁, -, hw⟩ := Expr.bind_ok hw
    exact key (by simpa using hno) g₁ g r hw
  · obtain ⟨g₀, -, hg⟩ := Walk.map_ok hw
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    rw [Cursor.todo_split p, Uint32GuardCut.hasUint32GuardList_append] at hno
    exact (Bool.or_eq_false_iff.mp hno).2

/-- UNSIGNED (#2596). On any cursor with no explicit `uint32 → int32` cast guard,
`Nested.walkWithUint32Guard` equals frozen `Nested.walk`. -/
theorem walkWithUint32Guard_of_not_hasUint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false) :
    walkWithUint32Guard ctx layout p lib = Nested.walk ctx layout p lib := by
  have hcode : Uint32GuardCut.hasUint32GuardList p.code = Bool.false := by
    rw [Cursor.todo_split p, Uint32GuardCut.hasUint32GuardList_append] at h
    exact (Bool.or_eq_false_iff.mp h).1
  have hchk : ∀ r, Uint32GuardCut.hasUint32GuardList r = Bool.false →
      checkWith Cursor.resolveCutWithUint32Guard ctx layout p r = Nested.check ctx layout p r := by
    intro r hr
    funext f
    simp only [checkWith, Nested.check]
    congr 1
    exact Cursor.cutAfterWithUint32Guard_of_not_hasUint32Guard ctx (resume p r) layout f hr
  unfold walkWithUint32Guard Nested.walk
  simp only [hcode, Bool.or_false]
  split
  · rw [hchk [] rfl]
    congr 1
    exact walkLWithUint32Guard_eq_walkL ctx p.signals _ _ lib hchk p.todo [] _ h rfl
  · have hcut : p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout =
        p.cutAfter ctx layout :=
      funext fun f => Cursor.cutAfterWithUint32Guard_of_not_hasUint32Guard ctx p layout f h
    simp only [flatWith, Nested.flat, Cursor.checkedEffectWith, Cursor.checkedEffect, hcut]

/-- UNSIGNED (#2596). On any cursor with no explicit `uint32 → int32` cast guard,
`Nested.programWithUint32Guard` agrees with frozen `Nested.program`. -/
theorem programWithUint32Guard_of_not_hasUint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false) :
    (programWithUint32Guard ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithUint32Guard ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithUint32Guard_of_not_hasUint32Guard ctx layout p lib h
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithUint32Guard ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hw]
  · show ((walkWithUint32Guard ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout fr.1).toOption.getD
        .finish =
      ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    rw [hw]
    cases hrun : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr := walk_rest_noGuard h hrun
      have hcut' : (resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout g =
          (resume p r).cutAfter ctx layout g :=
        Cursor.cutAfterWithUint32Guard_of_not_hasUint32Guard ctx (resume p r) layout g hr
      show ((resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout g).toOption.getD
          .finish =
        ((resume p r).cutAfter ctx layout g).toOption.getD .finish
      rw [hcut']

/-- UNSIGNED (#2596). On any cursor with no explicit `uint32 → int32` cast guard and no loop hiding
a communication site, `Nested.threadLaunchAtWithUint32Guard` agrees with frozen
`Nested.threadLaunchAt`. -/
theorem threadLaunchAtWithUint32Guard_of_not_hasUint32Guard {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (ht : threads a.threadAgent = some a) {p : Cursor}
    (hno : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false)
    (hloop : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((threadLaunchAtWithUint32Guard plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p) =
      ((Nested.threadLaunchAt plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p) ∧
    ∀ τ, ((threadLaunchAtWithUint32Guard plan env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ =
      ((Nested.threadLaunchAt plan env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ := by
  have hbase := Nested.threadLaunchAt_program_nested (plan := plan) (env := env) (σ := σ)
    (body := body) (signals := signals) (floats := floats) ht hloop
  have hprog := programWithUint32Guard_of_not_hasUint32Guard a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) hno
  rw [threadLaunchAtWithUint32Guard_program ht]
  exact ⟨hprog.1.trans hbase.1.symm, fun τ => (hprog.2 τ).trans (hbase.2 τ).symm⟩

end Nested
end VeriTile.TileLang.Scale
