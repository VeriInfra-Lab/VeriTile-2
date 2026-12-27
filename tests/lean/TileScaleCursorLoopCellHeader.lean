import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #2804 P5 gap 3: F14 scalar-cell reads (`name[0]`) in `Unroll.dynamicCells?` loop headers
after `Scale.scopedBody` (K25.19/20 `DD:481`, K26.18/19 `DD:722`; K28 `DC:310/321/330` is shape
only, as the quoted K28 is refused earlier by `Scale.scopedBody`).

A loop header may read 0-indexed thread-private scalar cells (`T.alloc_var` or 1-element
`T.alloc_local` in `ctx.allocs`, which live in `Space.local c t`) provided no statement in the
loop body writes to any cell read by the header (`Unroll.headerAdmitted`).

Refusal controls:
- cell written in the loop body by `.assign`, `.update`, `T.ld` (including inside a branch),
  RHS call (`old = T.atomic_add(n[0], 1)`, `old = T.atom_add(n[0], 1)`), keyword destination
  operand (`T.copy(dst=n[0], src=src[0])`, `T.fill(value=0, buffer=n[0])`,
  `T.atomic_add(value=1, dst=n[0])`), or any argument of `T.get_warp`;
- shared / global / undeclared buffer `buf[0]` not in `threadScalarCells ctx.allocs`;
- non-zero or dynamic index (`cell[1]`, `cell[k]`) on an otherwise valid scalar cell. -/

namespace TileScaleCursorLoopCellHeaderTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta : Cta := ⟨0, [0]⟩
private def int32Var (n : Name) : Allocation := ⟨n, .var (.string "int32") none⟩
private def int64Local1 (n : Name) : Allocation := ⟨n, .local (.list [.integer 1]) (.string "int64")⟩
private def sharedBuf (n : Name) : Allocation := ⟨n, .shared (.list [.integer 8]) (.string "int32")⟩

private def mkWorker (allocs : List Allocation) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
     allocs := allocs, cta := cta }, some (0, 0)⟩

private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

private noncomputable def walkWith (allocs : List Allocation) (l : List Statement)
    (f : Expr.Frame) : Except String (List Statement) :=
  ((Unroll.walkL (mkWorker allocs) [] okChk l [] (.leaf (okChk []) [])).run f).map Prod.snd

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)
private def cell (n : Name) : Value := idx n [.integer 0]

private def cellRegion (slot : Nat) : Expr.Scalar :=
  .region { base := ⟨.local cta 0, ⟨"cells"⟩, slot⟩, axes := Expr.denseAxes [1], dtype := .int }

private def frameWithCells (vals : List (Name × Int)) (extra : List (Name × Expr.Scalar) := []) :
    Expr.Frame :=
  let mem : Addr → VeriTile.Triton.MemCell := fun p =>
    match vals[p.offset]? with
    | some (_, v) => VeriTile.Triton.MemCell.of .int v
    | none => VeriTile.Triton.MemCell.of .int (0 : Int)
  let σ : DistState := ⟨1, mem, (DistState.single default).context⟩
  let cellNames := (vals.zipIdx).map fun ((n, _), slot) => (n, cellRegion slot)
  ⟨σ, cellNames ++ extra, [], none⟩

private def stSite : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `chunk_idx]), .pos (.integer 1), .keyword `dst_pe (.integer 0)]

private def ldSite (dst : Value) : Statement :=
  .invoke `T.ld [.pos (idx `src [.ident `chunk_idx]), .pos dst, .keyword `nc (.boolean Bool.true)]

/-! ## Positive tests: K25.19/20 (`DD:481`), K26.18/19 (`DD:722`), K28 (`DC:310/321/330`) shapes -/

/-- K25.19/20 (`DD:481`) / K26.18/19 (`DD:722`) loop after `Scale.scopedBody`:
`for chunk_idx in T.serial(cached_channel_head_idx[0] + recv_thread_id_in_rank, cached_channel_tail_idx[0], 96):`
with `local_src_idx = T.alloc_var("int32"); T.ld(..., local_src_idx[0]); recv_src_idx[... - cached_channel_head_idx[0]] = local_src_idx[0]`.
The header cells `cached_channel_head_idx` and `cached_channel_tail_idx` are only read in the body, never written. -/
private def k25dd481Body : List Statement :=
  [.assign (.variable `local_src_idx) (.call `T.alloc_var []),
   ldSite (cell `local_src_idx),
   .assign (.index `recv_src_idx [.atIndex (.binary .sub (.binary .add (cell `total_offset) (.ident `chunk_idx))
     (cell `cached_channel_head_idx))]) (cell `local_src_idx)]

private def k25dd481Loop : Statement :=
  .loop [`chunk_idx] `T.serial
    [.pos (.binary .add (cell `cached_channel_head_idx) (.ident `recv_thread_id_in_rank)),
     .pos (cell `cached_channel_tail_idx),
     .pos (.integer 96)]
    k25dd481Body

private def k25Allocs : List Allocation :=
  [int32Var `cached_channel_head_idx, int32Var `cached_channel_tail_idx,
   int32Var `total_offset, int32Var `local_src_idx]

/-- K28 `DC:310` loop after `Scale.scopedBody`:
`for j in T.serial(num_topk_ranks[0]): T.ld(channel_x_buffers[j], recv_value[j], nc=True)`. -/
private def k28dc310Loop : Statement :=
  .loop [`j] `T.serial [.pos (cell `num_topk_ranks)]
    [.invoke `T.ld [.pos (idx `channel_x_buffers [.ident `j]), .pos (idx `recv_value [.ident `j]),
      .keyword `nc (.boolean Bool.true)]]

private def k28Allocs : List Allocation := [int32Var `num_topk_ranks]

-- `dynamicCells?` admits K25/K26 `DD:481`/`DD:722` and K28 `DC:310` when the header cells are
-- declared in `threadScalarCells`, while plain `dynamic?` (with `cells = []`) stays conservative.
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells k25Allocs) [] k25dd481Loop).isSome
#guard (Unroll.dynamic? [] k25dd481Loop).isNone
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells k28Allocs) [] k28dc310Loop).isSome
#guard (Unroll.dynamic? [] k28dc310Loop).isNone

-- 1-element `T.alloc_local([1], "int64")` cells are also thread-private and admitted.
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int64Local1 `num_topk_ranks]) [] k28dc310Loop).isSome

-- Live walk of K25 `DD:481` header with `cached_channel_head_idx[0] = 10`,
-- `recv_thread_id_in_rank = 3`, `cached_channel_tail_idx[0] = 200`, step `96` (and body reading
-- `cached_channel_head_idx[0]` without writing it): evaluates header to iterations `13` and `109`.
private def k25dd481BodyNoAlloc : List Statement :=
  [ldSite (cell `local_src_idx),
   .assign (.index `recv_src_idx [.atIndex (.binary .sub (.binary .add (cell `total_offset) (.ident `chunk_idx))
     (cell `cached_channel_head_idx))]) (cell `local_src_idx)]

private def k25dd481LoopNoAlloc : Statement :=
  .loop [`chunk_idx] `T.serial
    [.pos (.binary .add (cell `cached_channel_head_idx) (.ident `recv_thread_id_in_rank)),
     .pos (cell `cached_channel_tail_idx),
     .pos (.integer 96)]
    k25dd481BodyNoAlloc

example : walkWith k25Allocs [k25dd481LoopNoAlloc]
    (frameWithCells [(`cached_channel_head_idx, 10), (`cached_channel_tail_idx, 200), (`total_offset, 0)]
      [(`recv_thread_id_in_rank, .integer 3)]) =
    .ok [Unroll.unit `chunk_idx 13 k25dd481BodyNoAlloc,
         Unroll.unit `chunk_idx 109 k25dd481BodyNoAlloc] := by rfl'

-- Live walk of K28 `DC:310` shape with `num_topk_ranks[0] = 3`:
-- evaluates header to iterations `0, 1, 2`.
private def k28dc310Body : List Statement :=
  [.invoke `T.ld [.pos (idx `channel_x_buffers [.ident `j]), .pos (idx `recv_value [.ident `j]),
    .keyword `nc (.boolean Bool.true)]]

example : walkWith k28Allocs [k28dc310Loop] (frameWithCells [(`num_topk_ranks, 3)]) =
    .ok [Unroll.unit `j 0 k28dc310Body,
         Unroll.unit `j 1 k28dc310Body,
         Unroll.unit `j 2 k28dc310Body] := by rfl'

-- Live walk combining `#2994` (`constantStep`) + `#2999` (`dynamicCells?`):
-- K25 `DD:481` with non-literal step `num_threads_per_rank = 96`.
private def k25dd481LoopDynStep : Statement :=
  .loop [`chunk_idx] `T.serial
    [.pos (.binary .add (cell `cached_channel_head_idx) (.ident `recv_thread_id_in_rank)),
     .pos (cell `cached_channel_tail_idx),
     .pos (.ident `num_threads_per_rank)]
    k25dd481BodyNoAlloc

example : walkWith k25Allocs [k25dd481LoopDynStep]
    (frameWithCells [(`cached_channel_head_idx, 10), (`cached_channel_tail_idx, 200), (`total_offset, 0)]
      [(`recv_thread_id_in_rank, .integer 3), (`num_threads_per_rank, .integer 96)]) =
    .ok [Unroll.unit `chunk_idx 13 k25dd481BodyNoAlloc,
         Unroll.unit `chunk_idx 109 k25dd481BodyNoAlloc] := by rfl'

-- Zero iterations (`num_topk_ranks[0] = 0`): walk finishes past the loop.
example : walkWith k28Allocs [k28dc310Loop] (frameWithCells [(`num_topk_ranks, 0)]) = .ok [] := by
  rfl'

/-! ## Refusal controls -/

-- 1. Cell written by `.assign` inside the loop body: refused!
private def loopWritesAssign : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .assign (.index `n [.atIndex (.integer 0)]) (.integer 0)]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesAssign).isNone
example : walkWith [int32Var `n] [loopWritesAssign] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'

-- 2. Cell written by `.update` (`n[0] += 1`) inside a branch in the loop body: refused!
private def loopWritesUpdateBranch : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .branch (.boolean Bool.true)
      [.update (.index `n [.atIndex (.integer 0)]) .add (.integer 1)] []]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesUpdateBranch).isNone
example : walkWith [int32Var `n] [loopWritesUpdateBranch] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'

-- 3. Cell written by `T.ld(src[chunk_idx], n[0])` inside the loop body: refused!
private def loopWritesLd : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)] [ldSite (cell `n)]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesLd).isNone
example : walkWith [int32Var `n] [loopWritesLd] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'

-- 4. Shared buffer `shared_n[0]` (even when unwritten in this thread's body): refused because
-- another thread in the CTA can mutate a shared buffer across the communication site!
private def loopReadsShared : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `shared_n)] [stSite]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [sharedBuf `shared_n]) [] loopReadsShared).isNone
example : walkWith [sharedBuf `shared_n] [loopReadsShared] (frameWithCells [(`shared_n, 2)]) =
    .error Nested.loopRefusal := by rfl'

-- 5. Non-zero or dynamic index (`n[1]`, `n[k]`) on a scalar cell: refused!
private def loopNonZeroIdx : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (idx `n [.integer 1])] [stSite]
private def loopDynIdx : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (idx `n [.ident `k])] [stSite]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopNonZeroIdx).isNone
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopDynIdx).isNone

-- 6. Cell written by a call in an assignment's RHS (`old = T.atomic_add(n[0], 1)` and
--    `old = T.atom_add(n[0], 1)` inside a branch): refused!
private def loopWritesRhsAtomicAdd : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .assign (.variable `old) (.call `T.atomic_add [.pos (cell `n), .pos (.integer 1)])]

private def loopWritesRhsAtomAddBranch : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .branch (.boolean Bool.true)
      [.assign (.variable `old) (.call `T.atom_add [.pos (cell `n), .pos (.integer 1)])] []]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesRhsAtomicAdd).isNone
example : walkWith [int32Var `n] [loopWritesRhsAtomicAdd] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesRhsAtomAddBranch).isNone

-- 7. Cell touched by ANY argument of `T.get_warp` (argument 0 or argument 2, not only argument 1):
--    refused!
private def loopWritesGetWarpArg0 : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .invoke `T.get_warp [.pos (cell `n), .pos (idx `src [.integer 0]), .pos (.integer 1)]]

private def loopWritesGetWarpArg2 : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .invoke `T.get_warp [.pos (idx `src [.integer 0]), .pos (idx `dst [.integer 0]), .pos (cell `n)]]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesGetWarpArg0).isNone
example : walkWith [int32Var `n] [loopWritesGetWarpArg0] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesGetWarpArg2).isNone

-- 8. Keyword destination operands on narrowed calls (#2999 review 8111175033):
--    `T.copy(dst=n[0], src=src[0])`, `T.fill(value=0, buffer=n[0])`, and
--    `T.atomic_add(value=1, dst=n[0])` are all refused!
private def loopWritesCopyKwDst : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .invoke `T.copy [.keyword `dst (cell `n), .keyword `src (idx `src [.integer 0])]]

private def loopWritesFillKwBuf : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .invoke `T.fill [.keyword `value (.integer 0), .keyword `buffer (cell `n)]]

private def loopWritesAtomicAddKwDst : Statement :=
  .loop [`chunk_idx] `T.serial [.pos (cell `n)]
    [stSite, .invoke `T.atomic_add [.keyword `value (.integer 1), .keyword `dst (cell `n)]]

#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesCopyKwDst).isNone
example : walkWith [int32Var `n] [loopWritesCopyKwDst] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesFillKwBuf).isNone
example : walkWith [int32Var `n] [loopWritesFillKwBuf] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'
#guard (Unroll.dynamicCells? (Unroll.threadScalarCells [int32Var `n]) [] loopWritesAtomicAddKwDst).isNone
example : walkWith [int32Var `n] [loopWritesAtomicAddKwDst] (frameWithCells [(`n, 2)]) =
    .error Nested.loopRefusal := by rfl'

/-! ## Axiom audit -/

#axiomsClean Unroll.threadScalarCells_thread_local
#axiomsClean Unroll.dynamicCells_shape
#axiomsClean Unroll.dynamicCells_run
#axiomsClean Unroll.walk_stmts
#axiomsClean Unroll.program_sound_lib

#print axioms Unroll.dynamicCells_run
#print axioms Unroll.threadScalarCells_thread_local

end TileScaleCursorLoopCellHeaderTests
