import VeriTile.TileLang.Scale.PutVecCut

/-! UNSIGNED (#2774). Per-thread element ownership and one event for the `T.put_block` cut
arm of the TileScale cursor (`Cursor.resolvePutBlock`).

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
