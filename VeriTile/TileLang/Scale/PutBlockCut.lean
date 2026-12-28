import VeriTile.TileLang.Scale.Cursor

/-! UNSIGNED (#2774). Per-thread element ownership and one event for the `T.put_block` cut
arm of the TileScale cursor (`Cursor.resolvePutBlock`), plus the additive resolver
`Cursor.resolveCutWithPutBlock` leaving `Cursor.lean` and every `#2887`-frozen definition
untouched.

At the tutorial pin `71e71457`, `put_block` lowers to `tl::cp_block<N>` (`remote_copy.cc:94–118`),
which calls `threadgroup_cp<N>(dst, src, thread_id, block_size)` (`copy.h:74–147`). With both
bases 16-byte aligned, thread `t` of a `B`-thread block copies the whole 16-byte chunks `j` with
`j % B = t`; the bytes after the last whole chunk are copied in pieces of 8, 4, 2 and 1 bytes,
at most one of each, all by thread 0. On elements, with `c = 16 / sizeof(dtype)` elements per
chunk: element `i` belongs to thread `(i / c) % B` if `i < (N / c) * c`, and to thread 0
otherwise (`owner`).

As for `T.put_warp` (`PutCut`), a thread issues its elements in increasing order, each as one
plain load of the source element and then one plain store of the loaded cell to the
destination element, read off the signed row `Rows.TileScale.«put_block»`. A 16-byte access is
modelled as separate element accesses, and the region bases are assumed 16-byte aligned (as in
DL-157); the cursor checks only that both start offsets are multiples of `c`. The progress
bindings are `PutCut.stepName` and `PutCut.valueName`. -/

namespace VeriTile.TileLang.Scale.PutBlockCut
open Lean VeriTile.Dist

/-- The thread of a `B`-thread block that copies element `i` of an `n`-element `cp_block`
whose 16-byte chunks hold `c` elements. -/
def owner (B c n i : Nat) : Nat := if i < n / c * c then i / c % B else 0

/-- The elements thread `t` copies, in the order it copies them. -/
def elems (B c n t : Nat) : List Nat := (List.range n).filter fun i => owner B c n i == t

/-- Event `k` of a thread whose elements are `es`: the load (even `k`) or the store (odd `k`)
of element `es[k / 2]`. After a store, `again` continues with the next element, or `done`
resumes after the last. A thread with no element is refused: the cursor has no event to
emit for it (#2774). -/
def step {α : Type} (a : Agent) (P : PutCut.Plan) (es : List Nat) (k : Nat)
    (value : Option Expr.Scalar) (again : Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let some i := es[k / 2]? | throw "put_block thread has no element"
  let some (.lanes [[ld, st]]) := Primitive.Rows.TileScale.«put_block».instantiate (P.args a i)
    | throw "unexpected put_block row instance"
  if k % 2 = 0 then
    return .emitGroup ⟨a, ld, .noValue⟩ [] (PutCut.loadResult (again (k + 1)))
  else
    let some v := value | throw "missing put_block value"
    let some c := PutCut.ofScalar v | throw "unsupported put_block value"
    return .emitGroup ⟨a, st, .store c⟩ [] fun _ =>
      .ok (if k / 2 + 1 < es.length then again (k + 1) none else done)

/-- The row's one lane is the plain load of the source cell and the plain store of the
destination cell. -/
theorem row_args (P : PutCut.Plan) (a : Agent) (i : Nat) :
    Primitive.Rows.TileScale.«put_block».instantiate (P.args a i) =
      some (.lanes [[.access .load (PutCut.shift P.src i) .plain,
        .access .store (PutCut.shift P.dst i) .plain]]) :=
  rfl

/-- Every element has exactly one owner, and it is a thread of the block. -/
theorem owner_lt {B c n i : Nat} (hB : 0 < B) : owner B c n i < B := by
  unfold owner
  split
  · exact Nat.mod_lt _ hB
  · exact hB

/-- **Partition.** Element `i < n` is copied by thread `t` exactly when `t` is its owner. -/
theorem mem_elems {B c n t i : Nat} : i ∈ elems B c n t ↔ i < n ∧ owner B c n i = t := by
  simp [elems]

end VeriTile.TileLang.Scale.PutBlockCut

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist
open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-- Pure closed integer expressions over literals and launch-bound `fixed` identifiers
(such as `M_PER_RANK * N` in K2 and `EXPERTS_PER_RANK + 1` in K6). -/
def isStaticSizeExpr (fixed : List Name) : Value → Bool
  | .integer _ => Bool.true
  | .ident h => fixed.contains h
  | .neg x => isStaticSizeExpr fixed x
  | .binary op x y =>
    match op with
    | .add | .sub | .mul | .floorDiv | .mod =>
      isStaticSizeExpr fixed x && isStaticSizeExpr fixed y
    | _ => Bool.false
  | _ => Bool.false

/-- UNSIGNED (#2774). Template `size` operand of `T.put_block`: a literal, a launch-bound
natural, or a closed arithmetic expression over literals and launch-bound `q.fixed` identifiers
(`M_PER_RANK * N`, `EXPERTS_PER_RANK + 1`). Evaluates via `Expr.eval` on a memory-free frame
without modifying frozen `Cursor.putSize` or `Params.dim`. -/
noncomputable def putBlockSize (q : Cursor) : Option Value → Except String Nat
  | some (.integer n) => .ok n
  | some (.ident h) =>
    if h ∈ q.fixed then
      match q.names.lookup h with
      | some (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative put_block size"
      | _ => .error "unbound put_block size"
    else .error "unbound put_block size"
  | some v =>
    if isStaticSizeExpr q.fixed v then
      match Expr.eval (q.frame (.single default)) v with
      | .ok (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative put_block size"
      | .ok _ => .error "expected an integer put_block size"
      | .error e => .error e
    else .error "expected a literal or launch-bound put_block size"
  | none => .error "expected a literal or launch-bound put_block size"

/-- UNSIGNED (#2774). `T.put_block(src, dst, size, dst_pe=-1)`
(`tilelang/language/distributed/common.py` at `71e71457`, lowered to `tl::cp_block<size>`):
the source range on this rank, the destination range moved to the peer, and the chunk length
`16 / sizeof(dtype)`. `size` is a template argument evaluated by `putBlockSize`, and positive.
Both start offsets must be chunk-aligned (the bases are assumed 16-byte aligned, `PutBlockCut`),
and the two ranges disjoint. -/
noncomputable def putBlockPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (PutCut.Plan × Nat) := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩ args) do
    throw "invalid put_block arguments"
  let some src := scaleArg? args `src 0 | throw "missing put_block source"
  let some dst := scaleArg? args `dst 1 | throw "missing put_block destination"
  let n ← q.putBlockSize (scaleArg? args `size 2)
  unless 0 < n do throw "put_block size must be positive"
  let s ← PutCut.range (q.frame (.single default)) src n
  let d ← PutCut.range (q.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "put_block source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported put_block dtype"
  let s0 ← MemCut.peer a q.names s.base none
  let peerArg := scaleArg? args `dst_pe 3
  let pe ← q.peArg peerArg
  -- `PutOpNode::is_distributed`: only the literal `-1` is local.
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let d0 ← MemCut.peer a q.names d.base pe
  unless s0.offset % c = 0 && d0.offset % c = 0 do throw "put_block range is not 16-byte aligned"
  unless PutCut.disjoint s0 d0 n do throw "put_block ranges are not disjoint"
  return (⟨s0, d0, n⟩, c)

/-- UNSIGNED (#2774). One event of thread `t`'s elements (`PutBlockCut.owner`) in a block of
`SyncCut.threadsOf` threads. The reserved bindings and the resumption are those of
`resolvePutWarp`. -/
noncomputable def resolvePutBlock (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "put_block needs a thread agent"
  let B ← SyncCut.threadsOf q.names
  unless t < B do throw "put_block thread outside the block"
  let (P, c) ← q.putDone.putBlockPlan a args
  PutBlockCut.step a P (PutBlockCut.elems B c P.size t) (← PutCut.stepOf q.names)
    (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone

/-- UNSIGNED (#2774). Additive cut resolver extending untouched `Cursor.resolveCut` with
`T.put_block` (`resolvePutBlock`). Every non-`T.put_block` statement delegates directly to
`Cursor.resolveCut`. -/
noncomputable def resolveCutWithPutBlock (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.put_block args => q.resolvePutBlock s a args
  | _ => q.resolveCut s a layout

/-- On every non-`T.put_block` statement, `resolveCutWithPutBlock` agrees with `Cursor.resolveCut`. -/
theorem resolveCutWithPutBlock_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : ∀ args, s ≠ .invoke `T.put_block args) :
    q.resolveCutWithPutBlock s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.put_block
    · exact absurd (by subst hfn; rfl) (h args)
    · unfold resolveCutWithPutBlock; simp [hfn]
  | _ => rfl

end VeriTile.TileLang.Scale.Cursor
