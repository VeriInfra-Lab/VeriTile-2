import VeriTile.TileLang.Scale.ResolverProgram

/-! UNSIGNED (#2596). Additive TileScale cursor cut for `T.multimem_ld_reduce` and
`T.multimem_st` (`DL-98`), built on `Scale.Mem.lowerMultimem` and `ScaleArgs.multimemArgs`,
leaving `Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`, `ResolverProgram.lean`,
`Mem.lean`, `Args.lean`, and every frozen definition untouched.

At the TileScale pin `71e71457` (`tilelang/language/distributed/multimem.py:15-105`,
`examples/distributed/allreduce/example_multimem_allreduce.py:48-91`, PrimitiveSources §5.5):
- `T.multimem_ld_reduce(src, dst, reduce_op=T.MultimemReduceOp.ADD)` reads every peer replica
  `r ∈ 0 .. numRanks - 1` of the symmetric global slice `src` via `Scale.Mem.lowerMultimem`
  (W1 plain per-replica loads; every non-`ADD` `reduce_op` is refused fail-closed) and writes
  the accumulated sum into the agent-local destination region `dst`.
- `T.multimem_st(src, dst)` reads each element of the agent-local source region `src` via a
  plain load and broadcasts it via `Scale.Mem.lowerMultimem .st` as W1 plain per-replica
  stores to every peer replica `r ∈ 0 .. numRanks - 1` of the symmetric global slice `dst`.

Exact carrier & ordering boundary (no over-claiming):
- Every emitted group is a singleton (`tail = []`, satisfying `CASGroup` and `SoundLaunch.groups`),
  and every emitted access has `.plain` mode (W1: zero `SyncEdge`, no S6 collective on
  `multimem_ld_reduce` per `#65`).
- Floating-point accumulation for `.real`, `.fp32`, `.fp16`, and `.bf16` uses exact addition on
  the `WithBot ℝ` carrier (`WithBot.realAdd`, matching `RoundingModel.triv` and `CursorPilot.lean`);
  no hardware IEEE-754 rounding or associativity order is claimed.
- Signed `int32` accumulation (`.int` with `int64 = false`) uses checked signed 32-bit addition
  (`-2^31 ≤ s ∧ s < 2^31`), failing closed on overflow.

Per-call progress lives in three reserved cursor bindings whose names no Python identifier can
spell (`elemName`, `rankName`, `accName`), while the call remains at the head of `todo` until
its final element completes, at which point all three reserved bindings are cleared. -/

namespace VeriTile.TileLang.Scale.MultimemCut
open Lean VeriTile.Dist
open VeriTile.Triton (FloatDType MemCell TileDType WithBot.realAdd)

/-! ## Reserved cursor state bindings -/

/-- Not a Python identifier, so no source name collides with it. Current element index `j`. -/
def elemName : Name := .str .anonymous "#multimem_elem"

/-- Not a Python identifier. Current replica phase `q`. -/
def rankName : Name := .str .anonymous "#multimem_rank"

/-- Not a Python identifier. Running reduction accumulator or loaded broadcast value. -/
def accName : Name := .str .anonymous "#multimem_acc"

/-- Predicate recognizing the three reserved multimem progress bindings. -/
def reserved (n : Name) : Bool :=
  n == elemName || n == rankName || n == accName

/-- Drop all reserved multimem progress bindings from a cursor binding list. -/
def clear (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun x => !reserved x.1

/-- Record element index `j`, replica phase `q`, and optional scalar `v` in front of `names`. -/
def bindState (j q : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    List (Name × Expr.Scalar) :=
  (elemName, .integer j) :: (rankName, .integer q) ::
    match v with
    | some w => (accName, w) :: names
    | none => names

/-- Read the current element index `j` from cursor bindings (defaults to `0`). -/
def elemOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup elemName with
  | none => .ok 0
  | some (.integer j) =>
    if 0 ≤ j then .ok j.toNat else .error "negative multimem element index"
  | some _ => .error "multimem element index is not an integer"

/-- Read the current replica phase `q` from cursor bindings (defaults to `0`). -/
def rankOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup rankName with
  | none => .ok 0
  | some (.integer q) =>
    if 0 ≤ q then .ok q.toNat else .error "negative multimem rank phase"
  | some _ => .error "multimem rank phase is not an integer"

/-! ## Argument parsing and operand classification -/

/-- Python-style argument lookup (positional at `index` or keyword `key`), without `open private`. -/
def arg? (args : List Argument) (key : Name) (index : Nat) : Option Value :=
  match args[index]? with
  | some (.pos v) => some v
  | _ => args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

/-- Parse the `reduce_op` argument of `T.multimem_ld_reduce`, accepting either the enum spelling
`T.MultimemReduceOp.<OP>` (verbatim `oneShotProgram` / `twoShotProgram`) or the string literal
`"<OP>"`. Unknown spellings or non-literal expressions are refused fail-closed. -/
def parseReduceOp : Option Value → Except String Mem.MultimemReduceOp
  | none => .ok .add
  | some (.ident (.str (.str `T "MultimemReduceOp") s)) =>
    match Mem.parseMultimemReduceOp s with
    | some op => .ok op
    | none => .error "invalid multimem_ld_reduce reduce_op"
  | some (.string s) =>
    match Mem.parseMultimemReduceOp s with
    | some op => .ok op
    | none => .error "invalid multimem_ld_reduce reduce_op"
  | some _ => .error "expected a literal multimem_ld_reduce reduce_op"

/-- Check whether `sp` is local to and accessible by agent `a` without peer remapping. -/
def isLocalSpace (a : Agent) : Space → Bool
  | .global r => r == a.rankOf
  | .shared c | .fragment c | .barrier c | .tmem c => a.cta? == some c
  | .local c t =>
    match a with
    | .thread c' _ t' => c == c' && t == t'
    | _ => Bool.false

/-- Physical replica addresses of a global cell `p` across all ranks `0 .. numRanks - 1`. -/
def replicaAddrs (p : Addr) (numRanks : Nat) : List Addr :=
  (List.range numRanks).map fun r => { p with space := .global r }

/-- Primitive arguments for one symmetric cell `p` across `numRanks` peers, matching
`ScaleArgs.multimemArgs`. -/
def primArgs (a : Agent) (p : Addr) (numRanks : Nat) : Primitive.Args :=
  { issuer := a
    cells := replicaAddrs p numRanks
    src := []
    dst := []
    word := p
    targetRank := a.rankOf }

/-- Extract the single W1 event from one replica lane returned by `Scale.Mem.lowerMultimem`. -/
def extractLaneEvent : List Event → Except String Event
  | [e] => .ok e
  | _ => .error "unexpected multimem lane shape"

/-- Lower one multimem cell operation through `Scale.Mem.lowerMultimem` and extract its ordered
per-replica W1 plain events across `0 .. numRanks - 1`. Refuses non-`ADD` reduce ops fail-closed
whenever `Scale.Mem.lowerMultimem` returns `none`. -/
def lowerReplicaEvents (op : Mem.MultimemOp) (a : Agent) (p : Addr) (numRanks : Nat) :
    Except String (List Event) := do
  unless 0 < numRanks do throw "multimem needs a positive world size"
  match Mem.lowerMultimem op (primArgs a p numRanks) with
  | some (.lanes lanes) => lanes.mapM extractLaneEvent
  | some _ => throw "unexpected multimem row instance"
  | none => throw "unsupported multimem_ld_reduce reduce_op"

/-! ## Cell value reduction and typed storage -/

/-- Floating dtypes supported by `T.multimem_ld_reduce` exact-`WithBot ℝ` sum accumulation. -/
def floatOfTile : TileDType → Option FloatDType
  | .real => some .real
  | .fp32 => some .fp32
  | .fp16 => some .fp16
  | .bf16 => some .bf16
  | _ => none

/-- Dtypes admitted by `T.multimem_ld_reduce`: floating channels (`.real`, `.fp32`, `.fp16`, `.bf16`)
and signed `int32` (`.int` with `int64 = false`). -/
def reduceSupported (dtype : TileDType) (int64 : Bool) : Bool :=
  match dtype with
  | .real | .fp32 | .fp16 | .bf16 => Bool.true
  | .int => !int64
  | _ => Bool.false

/-- Read one loaded replica cell at expected dtype `dtype` for `T.multimem_ld_reduce`. -/
def readReduceCell (dtype : TileDType) (cell : MemCell) : Except String Expr.Scalar :=
  match dtype with
  | .int =>
    match cell.readAs .int with
    | some i =>
      if -2^31 ≤ i ∧ i < 2^31 then .ok (.integer i)
      else .error "multimem_ld_reduce int32 value out of range"
    | none => .error "multimem_ld_reduce loaded cell dtype mismatch"
  | d =>
    match floatOfTile d with
    | some fd =>
      match cell.readAs fd.toTileDType with
      | some x => .ok (.float fd (fd.toWithBot x))
      | none => .error "multimem_ld_reduce loaded cell dtype mismatch"
    | none => .error "unsupported multimem_ld_reduce dtype"

/-- Accumulate a newly loaded replica cell into the running sum (`acc = none` on replica 0).
Floating dtypes accumulate via exact `WithBot.realAdd`; signed `int32` accumulates with
overflow checking at `[-2^31, 2^31)`. -/
def accumulateCell (dtype : TileDType) (acc : Option Expr.Scalar) (cell : MemCell) :
    Except String Expr.Scalar := do
  let cur ← readReduceCell dtype cell
  match acc with
  | none => return cur
  | some prev =>
    match prev, cur with
    | .integer a, .integer b =>
      let s := a + b
      if -2^31 ≤ s ∧ s < 2^31 then .ok (.integer s)
      else .error "multimem_ld_reduce signed int32 overflow"
    | .float fd a, .float fd' b =>
      if fd == fd' then .ok (.float fd (WithBot.realAdd a b))
      else .error "multimem_ld_reduce accumulator dtype mismatch"
    | _, _ => .error "multimem_ld_reduce accumulator dtype mismatch"

/-- Convert a scalar binding to a `MemCell` of expected dtype `dtype`. -/
def storeCellOf (dtype : TileDType) (v : Expr.Scalar) : Except String MemCell :=
  match PutCut.ofScalar v with
  | some c =>
    if c.1 == dtype then .ok c else .error "multimem stored value dtype mismatch"
  | none => .error "unsupported multimem stored value"

/-- Convert a loaded cell for `T.multimem_st` to a scalar binding, checking its dtype. -/
def loadStoreCell (dtype : TileDType) (cell : MemCell) : Except String Expr.Scalar :=
  if cell.1 == dtype then
    match PutCut.toScalar cell with
    | some v => .ok v
    | none => .error "unsupported multimem_st cell"
  else .error "multimem_st loaded cell dtype mismatch"

/-! ## Lowered call plans and single-event steppers -/

/-- Validated per-call plan for `T.multimem_ld_reduce(src, dst, reduce_op=...)`. -/
structure LdReducePlan where
  srcAddrs : List Addr
  dstAddrs : List Addr
  dtype : TileDType
  numRanks : Nat
  reduceOp : Mem.MultimemReduceOp

/-- Validated per-call plan for `T.multimem_st(src, dst)`. -/
structure StPlan where
  srcAddrs : List Addr
  dstAddrs : List Addr
  dtype : TileDType
  numRanks : Nat

/-- One singleton event of `T.multimem_ld_reduce` at element `j`, phase `q`:
- `q < P.numRanks`: W1 plain load of replica `q` of `P.srcAddrs[j]`, read directly off
  `Scale.Mem.lowerMultimem (.ldReduce P.reduceOp)`, accumulating the returned cell;
- `q = P.numRanks`: plain store of the reduced sum into local `P.dstAddrs[j]`, advancing to
  element `j + 1` or resuming `done`. -/
def stepLdReduce {α : Type} (a : Agent) (P : LdReducePlan) (j q : Nat)
    (acc : Option Expr.Scalar) (again : Nat → Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let some srcAddr := P.srcAddrs[j]? | throw "multimem_ld_reduce element index out of bounds"
  let some dstAddr := P.dstAddrs[j]? | throw "multimem_ld_reduce destination index out of bounds"
  let events ← lowerReplicaEvents (.ldReduce P.reduceOp) a srcAddr P.numRanks
  if q < P.numRanks then
    let some ev := events[q]? | throw "multimem_ld_reduce replica index out of bounds"
    return .emitGroup ⟨a, ev, .noValue⟩ [] fun
      | [some cell] => do
        let acc' ← accumulateCell P.dtype acc cell
        return again j (q + 1) (some acc')
      | _ => .error "expected a single multimem_ld_reduce load result"
  else if q = P.numRanks then
    let some v := acc | throw "missing multimem_ld_reduce accumulated value"
    let c ← storeCellOf P.dtype v
    return .emitGroup ⟨a, .access .store dstAddr .plain, .store c⟩ [] fun _ =>
      .ok (if j + 1 < P.srcAddrs.length then again (j + 1) 0 none else done)
  else
    throw "multimem_ld_reduce rank phase out of bounds"

/-- One singleton event of `T.multimem_st` at element `j`, phase `q`:
- `q = 0`: plain load of local `P.srcAddrs[j]`;
- `1 ≤ q ≤ P.numRanks`: W1 plain store of the loaded value to replica `q - 1` of `P.dstAddrs[j]`,
  read directly off `Scale.Mem.lowerMultimem .st`. -/
def stepSt {α : Type} (a : Agent) (P : StPlan) (j q : Nat)
    (val : Option Expr.Scalar) (again : Nat → Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let some srcAddr := P.srcAddrs[j]? | throw "multimem_st element index out of bounds"
  let some dstAddr := P.dstAddrs[j]? | throw "multimem_st destination index out of bounds"
  let events ← lowerReplicaEvents .st a dstAddr P.numRanks
  if q = 0 then
    return .emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ [] fun
      | [some cell] => do
        let v ← loadStoreCell P.dtype cell
        return again j 1 (some v)
      | _ => .error "expected a single multimem_st load result"
  else if q ≤ P.numRanks then
    let some ev := events[q - 1]? | throw "multimem_st replica index out of bounds"
    let some v := val | throw "missing multimem_st loaded value"
    let c ← storeCellOf P.dtype v
    return .emitGroup ⟨a, ev, .store c⟩ [] fun _ =>
      .ok (if q < P.numRanks then again j (q + 1) (some v)
           else if j + 1 < P.srcAddrs.length then again (j + 1) 0 none
           else done)
  else
    throw "multimem_st rank phase out of bounds"

/-! ## Core algebraic lemmas -/

theorem reserved_elemName : reserved elemName = Bool.true := by decide
theorem reserved_rankName : reserved rankName = Bool.true := by decide
theorem reserved_accName : reserved accName = Bool.true := by decide

theorem clear_clear (names : List (Name × Expr.Scalar)) : clear (clear names) = clear names := by
  simp [clear, List.filter_filter]

theorem clear_bindState (j q : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    clear (bindState j q v names) = clear names := by
  cases v <;>
    simp [bindState, clear, reserved_elemName, reserved_rankName, reserved_accName]

theorem elemOf_bindState (j q : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    elemOf (bindState j q v names) = .ok j := by
  simp [elemOf, bindState]

theorem rankOf_bindState (j q : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    rankOf (bindState j q v names) = .ok q := by
  have h : (rankName == elemName) = Bool.false := by decide
  simp [rankOf, bindState, List.lookup, h]

theorem lookup_acc_bindState (j q : Nat) (v : Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    (bindState j q (some v) names).lookup accName = some v := by
  have h1 : (accName == elemName) = Bool.false := by decide
  have h2 : (accName == rankName) = Bool.false := by decide
  simp [bindState, List.lookup, h1, h2]

private theorem mapM_extractLaneEvent_map {α : Type} (f : α → Event) (xs : List α) :
    (xs.map fun x => [f x]).mapM extractLaneEvent = .ok (xs.map f) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.mapM_cons, extractLaneEvent, bind, Except.bind, pure,
      Except.pure]
    rw [ih]

/-- For `ADD` and `0 < numRanks`, `lowerReplicaEvents` produces the exact W1 plain loads for
every rank `0 .. numRanks - 1`. -/
theorem lowerReplicaEvents_ldReduce_add (a : Agent) (p : Addr) {numRanks : Nat}
    (hpos : 0 < numRanks) :
    lowerReplicaEvents (.ldReduce .add) a p numRanks =
      .ok ((List.range numRanks).map fun r => .access .load { p with space := .global r } .plain) := by
  unfold lowerReplicaEvents
  simp only [hpos, ↓reduceIte, Mem.lowerMultimem_ldReduce_add_eq, primArgs, replicaAddrs,
    List.map_map, Function.comp_def]
  exact mapM_extractLaneEvent_map (fun r => Event.access .load { p with space := .global r } .plain)
    (List.range numRanks)

/-- Every non-`ADD` reduce op is refused fail-closed by `lowerReplicaEvents`. -/
theorem lowerReplicaEvents_ldReduce_nonAdd {op : Mem.MultimemReduceOp} (hop : op ≠ .add)
    (a : Agent) (p : Addr) {numRanks : Nat} (hpos : 0 < numRanks) :
    lowerReplicaEvents (.ldReduce op) a p numRanks =
      .error "unsupported multimem_ld_reduce reduce_op" := by
  unfold lowerReplicaEvents
  simp [hpos, Mem.lowerMultimem_ldReduce_nonAdd_none hop, throw, throwThe, MonadExceptOf.throw]

/-- For `0 < numRanks`, `lowerReplicaEvents .st` produces the exact W1 plain stores for every
rank `0 .. numRanks - 1`. -/
theorem lowerReplicaEvents_st (a : Agent) (p : Addr) {numRanks : Nat}
    (hpos : 0 < numRanks) :
    lowerReplicaEvents .st a p numRanks =
      .ok ((List.range numRanks).map fun r => .access .store { p with space := .global r } .plain) := by
  unfold lowerReplicaEvents
  simp only [hpos, ↓reduceIte, Mem.lowerMultimem_st_eq, primArgs, replicaAddrs,
    List.map_map, Function.comp_def]
  exact mapM_extractLaneEvent_map (fun r => Event.access .store { p with space := .global r } .plain)
    (List.range numRanks)

/-- `stepLdReduce` at replica `q < P.numRanks` emits the W1 plain load of replica `q`. -/
theorem stepLdReduce_load {α : Type} {a : Agent} {P : LdReducePlan} {j q : Nat}
    {srcAddr dstAddr : Addr} {acc : Option Expr.Scalar}
    {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hop : P.reduceOp = .add) (hq : q < P.numRanks) :
    stepLdReduce a P j q acc again done =
      .ok (.emitGroup ⟨a, .access .load { srcAddr with space := .global q } .plain, .noValue⟩ []
        fun
          | [some cell] => do
            let acc' ← accumulateCell P.dtype acc cell
            return again j (q + 1) (some acc')
          | _ => .error "expected a single multimem_ld_reduce load result") := by
  have hpos : 0 < P.numRanks := Nat.lt_of_le_of_lt (Nat.zero_le q) hq
  have hget : ((List.range P.numRanks).map fun r =>
      Event.access .load { srcAddr with space := .global r } .plain)[q]? =
      some (.access .load { srcAddr with space := .global q } .plain) := by
    simp [List.getElem?_range hq]
  simp only [stepLdReduce, hsrc, hdst, hop, lowerReplicaEvents_ldReduce_add a srcAddr hpos,
    bind, Except.bind, pure, Except.pure, hq, ↓reduceIte, hget]

/-- `stepLdReduce` at phase `q = P.numRanks` emits the plain store of the accumulated value to
`dstAddr`. -/
theorem stepLdReduce_store {α : Type} {a : Agent} {P : LdReducePlan} {j : Nat}
    {srcAddr dstAddr : Addr} {v : Expr.Scalar} {c : MemCell}
    {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hop : P.reduceOp = .add) (hpos : 0 < P.numRanks) (hc : storeCellOf P.dtype v = .ok c) :
    stepLdReduce a P j P.numRanks (some v) again done =
      .ok (.emitGroup ⟨a, .access .store dstAddr .plain, .store c⟩ [] fun _ =>
        .ok (if j + 1 < P.srcAddrs.length then again (j + 1) 0 none else done)) := by
  simp only [stepLdReduce, hsrc, hdst, hop, lowerReplicaEvents_ldReduce_add a srcAddr hpos,
    bind, Except.bind, pure, Except.pure, Nat.lt_irrefl, ↓reduceIte, hc]

/-- `stepSt` at phase `0` emits the plain load of local `srcAddr`. -/
theorem stepSt_load {α : Type} {a : Agent} {P : StPlan} {j : Nat}
    {srcAddr dstAddr : Addr} {val : Option Expr.Scalar}
    {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hpos : 0 < P.numRanks) :
    stepSt a P j 0 val again done =
      .ok (.emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ [] fun
        | [some cell] => do
          let v ← loadStoreCell P.dtype cell
          return again j 1 (some v)
        | _ => .error "expected a single multimem_st load result") := by
  simp only [stepSt, hsrc, hdst, lowerReplicaEvents_st a dstAddr hpos,
    bind, Except.bind, pure, Except.pure, ↓reduceIte]

/-- `stepSt` at phase `r + 1` (`r < P.numRanks`) emits the W1 plain store of `c` to replica `r`. -/
theorem stepSt_store {α : Type} {a : Agent} {P : StPlan} {j r : Nat}
    {srcAddr dstAddr : Addr} {v : Expr.Scalar} {c : MemCell}
    {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hr : r < P.numRanks) (hc : storeCellOf P.dtype v = .ok c) :
    stepSt a P j (r + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store { dstAddr with space := .global r } .plain, .store c⟩ []
        fun _ => .ok (if r + 1 < P.numRanks then again j (r + 2) (some v)
                      else if j + 1 < P.srcAddrs.length then again (j + 1) 0 none
                      else done)) := by
  have hpos : 0 < P.numRanks := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have hle : r + 1 ≤ P.numRanks := hr
  have hget : ((List.range P.numRanks).map fun k =>
      Event.access .store { dstAddr with space := .global k } .plain)[r]? =
      some (.access .store { dstAddr with space := .global r } .plain) := by
    simp [List.getElem?_range hr]
  simp only [stepSt, hsrc, hdst, lowerReplicaEvents_st a dstAddr hpos,
    bind, Except.bind, pure, Except.pure, Nat.add_one_ne_zero, ↓reduceIte, hle,
    Nat.add_sub_cancel, hget, hc]

end VeriTile.TileLang.Scale.MultimemCut

/-! ## Cursor cut resolvers and `ResolverProgram` instantiations -/

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Evaluate a whole-buffer (`buf`) or indexed/sliced (`buf[lo:hi, ...]`) multimem operand from
lexical cursor bindings only (no `DistState` read). -/
noncomputable def evalMultimemRegion (q : Cursor) : Value → Except String Expr.Region
  | .ident n =>
    match q.names.lookup n with
    | some (.region r) => .ok r
    | _ => .error s!"unknown multimem buffer {n}"
  | .index n cs => do
    unless (Params.indicesNames cs).isEmpty do
      throw "multimem operand indices must be lexical"
    let some (.region view) := q.names.lookup n
      | throw s!"unknown multimem buffer {n}"
    view.select (← Expr.subscripts (q.frame (.single default)) cs)
  | _ => .error "expected a buffer or slice multimem operand"

/-- Validate and plan `T.multimem_ld_reduce(src, dst, reduce_op=T.MultimemReduceOp.ADD)` from
lexical cursor bindings only. -/
noncomputable def multimemLdReducePlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String MultimemCut.LdReducePlan := do
  unless TileSignature.binds ⟨[`src, `dst, `reduce_op], 2, 3⟩ args do
    throw "invalid multimem_ld_reduce arguments"
  let some srcExpr := MultimemCut.arg? args `src 0 | throw "missing multimem_ld_reduce source"
  let some dstExpr := MultimemCut.arg? args `dst 1 | throw "missing multimem_ld_reduce destination"
  let reduceOp ← MultimemCut.parseReduceOp (MultimemCut.arg? args `reduce_op 2)
  let numRanks ← MemCut.ranksOf q.names
  unless a.rankOf < numRanks do throw "multimem actor rank outside world size"
  let src ← q.evalMultimemRegion srcExpr
  let dst ← q.evalMultimemRegion dstExpr
  unless src.base.space == .global a.rankOf do
    throw "multimem_ld_reduce source must be a global buffer on the local rank"
  unless MultimemCut.isLocalSpace a dst.base.space do
    throw "multimem_ld_reduce destination is not accessible to this agent"
  unless src.extents == dst.extents do
    throw "multimem source and destination shapes differ"
  unless decide (src.dtype = dst.dtype) && src.int64 == dst.int64 do
    throw "multimem source and destination dtypes differ"
  unless MultimemCut.reduceSupported src.dtype src.int64 do
    throw "unsupported multimem_ld_reduce dtype"
  let srcAddrs := src.addrs
  let dstAddrs := dst.addrs
  unless !srcAddrs.isEmpty do throw "multimem operand is empty"
  return ⟨srcAddrs, dstAddrs, src.dtype, numRanks, reduceOp⟩

/-- Validate and plan `T.multimem_st(src, dst)` from lexical cursor bindings only. -/
noncomputable def multimemStPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String MultimemCut.StPlan := do
  unless TileSignature.binds ⟨[`src, `dst], 2, 2⟩ args do
    throw "invalid multimem_st arguments"
  let some srcExpr := MultimemCut.arg? args `src 0 | throw "missing multimem_st source"
  let some dstExpr := MultimemCut.arg? args `dst 1 | throw "missing multimem_st destination"
  let numRanks ← MemCut.ranksOf q.names
  unless a.rankOf < numRanks do throw "multimem actor rank outside world size"
  let src ← q.evalMultimemRegion srcExpr
  let dst ← q.evalMultimemRegion dstExpr
  unless MultimemCut.isLocalSpace a src.base.space do
    throw "multimem_st source is not accessible to this agent"
  unless dst.base.space == .global a.rankOf do
    throw "multimem_st destination must be a global buffer on the local rank"
  unless src.extents == dst.extents do
    throw "multimem source and destination shapes differ"
  unless decide (src.dtype = dst.dtype) && src.int64 == dst.int64 do
    throw "multimem source and destination dtypes differ"
  unless PutCut.supported src.dtype do
    throw "unsupported multimem_st dtype"
  let srcAddrs := src.addrs
  let dstAddrs := dst.addrs
  unless !srcAddrs.isEmpty do throw "multimem operand is empty"
  return ⟨srcAddrs, dstAddrs, src.dtype, numRanks⟩

/-- Keep `s` at the head of `todo` with updated multimem progress bindings `(j, qRank, v)`. -/
def multimemNext (q : Cursor) (s : Statement) (j qRank : Nat) (v : Option Expr.Scalar) : Cursor :=
  { q with
    names := MultimemCut.bindState j qRank v (MultimemCut.clear q.names)
    todo := s :: q.todo }

/-- Clear all reserved multimem progress bindings and resume the statements after the call. -/
def multimemDone (q : Cursor) : Cursor :=
  { q with names := MultimemCut.clear q.names }

/-- UNSIGNED (#2596). Resolve one singleton event of `T.multimem_ld_reduce` from cursor `q`. -/
noncomputable def resolveMultimemLdReduce (q : Cursor) (s : Statement) (a : Agent)
    (args : List Argument) : Except String (Next (Except String Cursor)) := do
  let P ← q.multimemDone.multimemLdReducePlan a args
  let j ← MultimemCut.elemOf q.names
  let qRank ← MultimemCut.rankOf q.names
  MultimemCut.stepLdReduce a P j qRank (q.names.lookup MultimemCut.accName)
    (q.multimemNext s) q.multimemDone

/-- UNSIGNED (#2596). Resolve one singleton event of `T.multimem_st` from cursor `q`. -/
noncomputable def resolveMultimemSt (q : Cursor) (s : Statement) (a : Agent)
    (args : List Argument) : Except String (Next (Except String Cursor)) := do
  let P ← q.multimemDone.multimemStPlan a args
  let j ← MultimemCut.elemOf q.names
  let qRank ← MultimemCut.rankOf q.names
  MultimemCut.stepSt a P j qRank (q.names.lookup MultimemCut.accName)
    (q.multimemNext s) q.multimemDone

/-- UNSIGNED (#2596). Additive cut resolver extending untouched `Cursor.resolveCut` with
`T.multimem_ld_reduce` and `T.multimem_st`. Every other site delegates identically to
`Cursor.resolveCut`. -/
noncomputable def resolveCutWithMultimem (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.multimem_ld_reduce args => q.resolveMultimemLdReduce s a args
  | .invoke `T.multimem_st args => q.resolveMultimemSt s a args
  | _ => q.resolveCut s a layout

/-- On every non-multimem statement, `resolveCutWithMultimem` agrees with `Cursor.resolveCut`. -/
theorem resolveCutWithMultimem_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hLd : ∀ args, s ≠ .invoke `T.multimem_ld_reduce args)
    (hSt : ∀ args, s ≠ .invoke `T.multimem_st args) :
    q.resolveCutWithMultimem s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.multimem_ld_reduce
    · exact absurd (by subst h1; rfl) (hLd args)
    · by_cases h2 : fn = `T.multimem_st
      · exact absurd (by subst h2; rfl) (hSt args)
      · unfold resolveCutWithMultimem; simp
  | _ => rfl

/-! ### `Cursor` `Multimem` instantiations (via `ResolverProgram`) -/

noncomputable abbrev cutAfterWithMultimem (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout f

noncomputable abbrev checkedEffectWithMultimem (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithMultimem ctx layout lib

noncomputable abbrev programWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithMultimem ctx layout lib

end VeriTile.TileLang.Scale.Cursor

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ### `Nested` `Multimem` instantiations (via `ResolverProgram`) -/

noncomputable abbrev walkWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithMultimem ctx layout p lib

noncomputable abbrev programWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithMultimem ctx layout lib

noncomputable abbrev threadLaunchWithMultimem (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :=
  threadLaunchWith Cursor.resolveCutWithMultimem env σ threads body signals floats lib

noncomputable abbrev threadLaunchAtWithMultimem (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :=
  threadLaunchAtWith Cursor.resolveCutWithMultimem plan env σ threads body signals floats

end VeriTile.TileLang.Scale.Nested

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ### `Unroll` `Multimem` instantiations (via `ResolverProgram`) -/

noncomputable abbrev cutInWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :=
  cutInWith Cursor.resolveCutWithMultimem ctx layout p f

noncomputable abbrev walkWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithMultimem ctx layout p lib

noncomputable abbrev programWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithMultimem ctx layout lib

noncomputable abbrev threadLaunchWithMultimem (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :=
  threadLaunchWith Cursor.resolveCutWithMultimem env σ threads body signals floats

noncomputable abbrev threadLaunchLibWithMultimem (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :=
  threadLaunchLibWith Cursor.resolveCutWithMultimem env σ threads body signals floats lib

end VeriTile.TileLang.Scale.Unroll
