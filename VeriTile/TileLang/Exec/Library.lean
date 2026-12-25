import VeriTile.TileLang.Exec.Signature
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm

/-! Local calls for the Program executor (#2594). The builders reuse the A5
contracts. TileScale checks narrow their domain at the source boundary. -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist Expr
open VeriTile.Triton (RoundingModel)

private def copyOperand (names : List (Name × Scalar)) : Option Value → Except String Region
  | some (.ident n) => do
    let some (.region r) := names.lookup n | throw s!"T.copy: unknown buffer {n}"
    return r
  | some (.index n indices) => do
    let some (.region r) := names.lookup n | throw s!"T.copy: unknown buffer {n}"
    r.select (← evalSubscripts names indices)
  | _ => .error "T.copy: expected a buffer name or slice"

private def originRanges (names : List (Name × Scalar)) :
    List Index → List Nat → Except String (List Subscript)
  | [], [] => .ok []
  | .atIndex x :: xs, n :: ns => do
    let i ← evalIndexInt names x
    return .range (some i) (some (i + n)) :: (← originRanges names xs ns)
  | _, _ => .error "T.copy: tile origin rank mismatch"

/-- A point list opposite a whole tile is its origin. Keep the indexed buffer's
strides and check the full half-open ranges before running the copy. -/
def copySide (mode : Mode) (names : List (Name × Scalar)) (arg other : Option Value) :
    Except String Region := do
  if mode == .tileLang then
    if let some (.index n indices) := arg then
      if indices.all (fun | .atIndex _ => true | _ => false) then
        if let some (.ident _) := other then
          let tile ← copyOperand names other
          let buf ← copyOperand names (some (.ident n))
          return ← buf.select (← originRanges names indices tile.extents)
  copyOperand names arg

/-- Bind copy operands using the pure A5.3 index language (integer expressions
over names, without memory reads). Peer copies are communication, never A5.2. -/
def copyBuilder (mode : Mode) (R : RoundingModel) : Builder := fun agent names c => do
  if (c.operand? `src_pe).isSome || (c.operand? `dst_pe).isSome then
    throw "T.copy: peer transfer requires a communication step"
  let src ← copySide mode names (c.operand? `src) (c.operand? `dst)
  let dst ← copySide mode names (c.operand? `dst) (c.operand? `src)
  if mode == .tileScale && src.axes.isEmpty && dst.axes.isEmpty &&
      (src.dtype != dst.dtype || src.int64 != dst.int64) then
    throw "T.copy: TileScale scalar copy requires the same dtype"
  return copyContract R agent src dst

-- gemm_op.py:71,104–105 check the source rank and offsets before point
-- indices disappear from the selected Region.
private def checkMatrix (names : List (Name × Scalar)) (operand : Option Value)
    (output : Bool) : Except String Unit := do
  let some (.index _ indices) := operand | return ()
  if output then
    unless indices.length == 2 do throw "T.gemm: TileScale C must have rank two"
  else
    let subs ← evalSubscripts names indices
    let col :: row :: rest := subs.reverse | throw "T.gemm: expected two matrix axes"
    let .range start _ := row | throw "T.gemm: expected a row range"
    let .range _ _ := col | throw "T.gemm: expected a column range"
    unless start.getD 0 == 0 do throw "T.gemm: nonzero TileScale row offset"
    unless rest.all (fun | .point _ => true | _ => false) do
      throw "T.gemm: only point indices may precede the matrix axes"

/-- TileScale source restrictions, including the fragment/clear exclusion
from owner list 72. This is a source check, not a hardware verdict. -/
def checkScaleGemm (names : List (Name × Scalar)) (c : TileOpCall) : Except String Unit := do
  let clear ← gemmBoolOperand names false (c.operand? `clear_accum)
  for key in [`A, `B] do
    let arg := c.operand? key
    checkMatrix names arg false
    let (r, _) ← gemmOperand names arg
    if clear && fragmentSpace r.base.space then
      throw "T.gemm: TileScale fragment input with clear_accum=True"
  checkMatrix names (c.operand? `C) true

private def scaleBuilder (build : Builder) : Builder := fun agent names c => do
  match c.contract with
  | `T.gemm => checkScaleGemm names c
  | `T.reduce_max | `T.reduce_min | `T.reduce_sum | `T.reduce_absmax | `T.reduce_abssum =>
    for key in [`buffer, `out] do
      let some (.ident n) := c.operand? key | throw "TileScale reduction needs whole buffers"
      let some (.region r) := names.lookup n | throw s!"unknown buffer {n}"
      unless tileSpace r.base.space do throw "TileScale reduction needs shared or fragment buffers"
  | _ => pure ()
  build agent names c

/-- #2804 P6. `T.sync_warp()` on one thread: `__syncwarp()` (TileScale `9ba8a605`,
`src/target/codegen_cuda.cc:2752-2753`), whose mask is the default full warp `0xffffffff`. It makes
the thread wait until every lane of its warp has reached a `__syncwarp()`, and orders memory among
them; it reads and writes nothing. So on the thread's own executor it always succeeds and changes
nothing. The wait and the ordering between lanes are not this contract's: the TileScale cursor cuts
at the call (`Cursor.site`) and refuses it, since there is no warp-barrier event. -/
def syncWarpContract (a : Agent) : Contract :=
  { agent := a, pre := fun _ => True, reads := fun _ => ∅, writes := fun _ => ∅, effect := id }

/-- Resolve a call from `Statement.tileOpAt` to the pinned local A5 library.
The arithmetic parameters are explicit. No unrecognised call is a skip. -/
noncomputable def libraryAt (mode : Mode) (support : GemmSupport) (R : RoundingModel) : Library
  | `T.copy => some (copyBuilder mode R)
  | `T.sync_warp => some fun a _ _ => .ok (syncWarpContract a)
  | n => do
    let build ← gemmLibrary support n <|> reduceLibrary n
    return if mode == .tileScale then scaleBuilder build else build

end VeriTile.TileLang.Ops
