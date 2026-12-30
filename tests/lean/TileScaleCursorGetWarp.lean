import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.GetWarpCutMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Concrete positive witnesses, metatheorem instantiations, agreement
witnesses with frozen `Cursor`/`Nested`/`Unroll`, and negative controls for `GetWarpCut`,
`GetWarpCutMeta`, `Cursor.resolveCutWithGetWarp`, `Cursor.programWithGetWarp`,
`Nested.programWithGetWarp`, `Nested.threadLaunchWithGetWarp`,
`Nested.threadLaunchAtWithGetWarp`, `Unroll.programWithGetWarp`,
`Unroll.threadLaunchWithGetWarp`, and `Unroll.threadLaunchLibWithGetWarp`:
- **DL-157 16-byte chunk warp partition**: `lane 0` owning multi-chunk wrap (`size = 132`,
  chunks 0 and 32 = elements `0..3` and `128..131`), `lane 1` and warp 1 thread 33
  (`lane = 33 % 32 = 1`) owning chunk 1 (`elements 4..7`), single-chunk positive control
  (`lane 0` owns `0..3` on `size = 4`), and single-chunk empty-lane negative probe (`lane 1`
  owns nothing on `size = 4`).
- **Transfer direction (remote `src` on `src_pe` → local `dst` on caller rank / CTA)**:
  peer-rank pull (`src_pe=peer_rank`), local pull (`src_pe=-1` literal and omitted `src_pe`),
  self-rank pull, optional `unroll_factor` & `enable_aggressive_vectorize=False`, shared
  destination staging pull, and arithmetic `getWarpSize` folding.
- **Program & launch layers**: `Cursor.programWithGetWarp`, `Nested.programWithGetWarp`,
  `Nested.threadLaunchWithGetWarp`, `Nested.threadLaunchAtWithGetWarp`,
  `Unroll.programWithGetWarp`, `Unroll.threadLaunchWithGetWarp`,
  `Unroll.threadLaunchLibWithGetWarp` (with a concrete `Expr.Scoped` proof), and agreement with
  frozen `Cursor.program`, `Nested.program`, and `Unroll.program` when no `T.get_warp` occurs.
- **Metatheorem instantiations**: symbolic `getWarp_pair`, `getWarpPlan_direction`,
  `resolveGetWarp_no_syncEdge`, `resolveCutWithGetWarp_other`, `programWithGetWarp_frame`,
  `resolveGetWarp_keeps`, `resolveGetWarp_readFree`, `resolveGetWarp_scoped`.
- **Negative controls (exact refusal strings)**: non-whole-chunk sizes (`size = 3`, `size = 34`
  on `.int`, `size = 4` on `.bf16`), lane-1 empty-lane probe on `size = 4` `.int`, unaligned
  start offset, non-positive / negative / non-fixed size, out-of-range / negative / non-literal
  `-1` `src_pe`, missing `T.address_of` / wrong arity / `enable_aggressive_vectorize=True` /
  bad `unroll_factor`, shared `src` with remote `src_pe`, dtype mismatch / unsupported dtype,
  overlapping local ranges, and thread/warp preconditions (empty lane, missing thread count,
  non-warp block size, thread outside block, non-thread agent). -/

namespace VeriTile.Tests.TileScaleCursorGetWarp
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (t / 32, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def shared (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.shared cta, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, a block of `threads` threads (default 64 = 2 warps), with launch-bound
constants plus local global & shared buffers. -/
def frame (dtype : TileDType) (threads : Option Nat := some 64) : Expr.Frame :=
  { memory := .single default,
    fixed := [`M_PER_RANK, `K, `BLOCK_M, `BLOCK_N, `WARP_CHUNK],
    floats := none,
    names := (match threads with
        | some n => [(SyncCut.threadsName, Expr.Scalar.integer n)]
        | none => []) ++
      [(`M_PER_RANK, .integer 2), (`K, .integer 32),
       (`BLOCK_M, .integer 1), (`BLOCK_N, .integer 2), (`WARP_CHUNK, .integer 132),
       (`dyn_sz, .integer 32), (`neg_sz, .integer (-4)),
       (`peer_rank, .integer 2), (`self_rank, .integer 1),
       (`oob_rank, .integer 99), (`neg_rank, .integer (-2)),
       (`m1, .integer (-1)), (`q, .integer 1),
       (MemCut.ranksName, .integer 4),
       (`a, global "a" [160] dtype), (`b, global "b" [160] dtype),
       (`y, global "y" [160] .bf16),
       (`symm_src, global "symm_src" [4, 64] dtype),
       (`peer_stage, shared "peer_stage" [1, 64] dtype),
       (`sh_src, shared "sh_src" [64] dtype),
       (`signal_buf, global "signal_buf" [2] .int)] }

def addr1 (b : Name) (i : Value) : Value := .call `T.address_of [.pos (.index b [.atIndex i])]

def addr2 (b : Name) (r c : Value) : Value :=
  .call `T.address_of [.pos (.index b [.atIndex r, .atIndex c])]

/-- `T.get_warp(T.address_of(a[s]), T.address_of(b[d]), n, src_pe=pe)`. -/
def getStmt (s d n : Nat) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.get_warp [.pos (addr1 `a (.integer s)), .pos (addr1 `b (.integer d)),
    .pos (.integer n), .keyword `src_pe pe]

def getExpr (s d : Nat) (sz : Value) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.get_warp [.pos (addr1 `a (.integer s)), .pos (addr1 `b (.integer d)),
    .pos sz, .keyword `src_pe pe]

def z1 : Statement := .assign (.variable `z) (.integer 1)

def syncStmt : Statement := .invoke `T.sync_threads []

/-- Drive the cursor of thread `t` through `Cursor.cutAfterWithGetWarp`. -/
noncomputable def trace (t : Nat) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithGetWarp (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def intCell (i : Int) : Option MemCell := some (.of .int i)

/-! ## DL-157 16-Byte Chunk Warp Partition (`c = 4` for `int32`/`fp32`) -/

theorem elems_warp_partition :
    GetWarpCut.elems 4 132 0 = [0, 1, 2, 3, 128, 129, 130, 131] ∧
    GetWarpCut.elems 4 132 1 = [4, 5, 6, 7] ∧
    GetWarpCut.elems 4 16 0 = [0, 1, 2, 3] ∧
    GetWarpCut.elems 4 16 1 = [4, 5, 6, 7] ∧
    GetWarpCut.elems 4 16 2 = [8, 9, 10, 11] ∧
    GetWarpCut.elems 4 16 3 = [12, 13, 14, 15] ∧
    GetWarpCut.elems 4 4 0 = [0, 1, 2, 3] ∧
    GetWarpCut.elems 4 4 1 = [] := by
  decide

/-! ## Positive Witnesses: Multi-Chunk Wrap, Lane 0, Lane 1, Warp 1, Local/Self/Shared Pull -/

/-- Lane 0 (`t = 0`) on rank 1 pulls 33 whole 16-byte chunks (`size = 132 = 33 * 4`, `.int`):
lane 0 owns chunk 0 (elements `0..3`) AND chunk 32 (elements `128..131`) of `a` from peer
rank 2 into local `b` on rank 1, then resumes at `z = 1` with reserved bindings cleared. -/
theorem get_warp_lane0_peer :
    trace 0 [[intCell 10], [], [intCell 11], [], [intCell 12], [], [intCell 13], [],
             [intCell 20], [], [intCell 21], [], [intCell 22], [], [intCell 23], []]
        (Cursor.start (frame .int) [getStmt 0 0 132, z1]) =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 2⟩ .plain, .store (.of .int 12)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 3⟩ .plain, .store (.of .int 13)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 128⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 128⟩ .plain, .store (.of .int 20)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 129⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 129⟩ .plain, .store (.of .int 21)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 130⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 130⟩ .plain, .store (.of .int 22)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 131⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 131⟩ .plain, .store (.of .int 23))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Single-chunk positive control: on `getStmt 0 0 4` with `.int` (1 chunk = 4 elements = 16
bytes), lane 0 (`t = 0`) owns and copies all 4 elements `0, 1, 2, 3` and resumes at `z = 1`. -/
theorem get_warp_single_chunk_lane0 :
    trace 0 [[intCell 1], [], [intCell 2], [], [intCell 3], [], [intCell 4], []]
        (Cursor.start (frame .int) [getStmt 0 0 4, z1]) =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 1)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 2)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 2⟩ .plain, .store (.of .int 3)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 3⟩ .plain, .store (.of .int 4))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Lane 1 (`t = 1`) and warp 1's lane 1 (`t = 33`, `33 % 32 = 1`) pull chunk 1 (elements
`4, 5, 6, 7`) from peer rank 2 into local `b[4..7]` on `size = 16`, with `unroll_factor=4`
and `enable_aggressive_vectorize=False`. -/
theorem get_warp_lane1_and_warp1 :
    let stmt : Statement := .invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 16), .keyword `src_pe (.ident `peer_rank),
       .keyword `unroll_factor (.integer 4),
       .keyword `enable_aggressive_vectorize (.boolean Bool.false)]
    let expected :=
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 12)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 13)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 14))],
       some ([z1], Bool.false))
    trace 1 [[intCell 11], [], [intCell 12], [], [intCell 13], [], [intCell 14], []]
        (Cursor.start (frame .int) [stmt, z1]) = expected ∧
    trace 33 [[intCell 11], [], [intCell 12], [], [intCell 13], [], [intCell 14], []]
        (Cursor.start (frame .int) [stmt, z1]) = expected := by
  refine ⟨by rfl', by rfl'⟩

/-- Literal `src_pe = -1` keeps `src` on rank 1 (local copy, 1 chunk of `.int`). -/
theorem get_warp_local_neg1 :
    (trace 0 [[intCell 9], [], [intCell 10], [], [intCell 11], [], [intCell 12], []]
        (Cursor.start (frame .int) [getStmt 0 8 4 (.neg (.integer 1))])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 9)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 9⟩ .plain, .store (.of .int 10)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 2⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 10⟩ .plain, .store (.of .int 11)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 3⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 11⟩ .plain, .store (.of .int 12))] := by
  rfl'

/-- Omitted `src_pe` (3 positional arguments) keeps `src` on rank 1 (local copy, 2 chunks of
`.int`: lane 1 owns chunk 1 = elements `4..7`). -/
theorem get_warp_local_omitted :
    let stmt : Statement := .invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 8)), .pos (.integer 8)]
    (trace 1 [[intCell 17], [], [intCell 18], [], [intCell 19], [], [intCell 20], []]
        (Cursor.start (frame .int) [stmt])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 12⟩ .plain, .store (.of .int 17)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 5⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 13⟩ .plain, .store (.of .int 18)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 6⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 14⟩ .plain, .store (.of .int 19)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 7⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 15⟩ .plain, .store (.of .int 20))] := by
  rfl'

/-- Self-rank `src_pe = 1` pulls from rank 1 `a` into disjoint rank 1 `b` (1 chunk of `.int`). -/
theorem get_warp_self_rank :
    (trace 0 [[intCell 21], [], [intCell 22], [], [intCell 23], [], [intCell 24], []]
        (Cursor.start (frame .int) [getStmt 0 8 4 (.ident `self_rank)])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 21)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 9⟩ .plain, .store (.of .int 22)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 2⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 10⟩ .plain, .store (.of .int 23)),
       (.access .load ⟨.global 1, ⟨"a"⟩, 3⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 11⟩ .plain, .store (.of .int 24))] := by
  rfl'

/-- Shared destination staging pull: remote global `symm_src` on peer rank 2 into local CTA
shared buffer `peer_stage` on rank 1, using arithmetic size `M_PER_RANK * K = 64` (16 chunks
of `.int`: lane 1 owns chunk 1 = elements `4..7`). -/
theorem get_warp_shared_dst_staging :
    let stmt : Statement := .invoke `T.get_warp
      [.pos (addr2 `symm_src (.integer 1) (.integer 0)),
       .pos (addr2 `peer_stage (.integer 0) (.integer 0)),
       .pos (.binary .mul (.ident `M_PER_RANK) (.ident `K)),
       .pos (.ident `peer_rank)]
    trace 1 [[intCell 70], [], [intCell 71], [], [intCell 72], [], [intCell 73], []]
        (Cursor.start (frame .int) [stmt, syncStmt]) =
      ([(.access .load ⟨.global 2, ⟨"symm_src"⟩, 68⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 4⟩ .plain, .store (.of .int 70)),
        (.access .load ⟨.global 2, ⟨"symm_src"⟩, 69⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 5⟩ .plain, .store (.of .int 71)),
        (.access .load ⟨.global 2, ⟨"symm_src"⟩, 70⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 6⟩ .plain, .store (.of .int 72)),
        (.access .load ⟨.global 2, ⟨"symm_src"⟩, 71⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 7⟩ .plain, .store (.of .int 73))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-! ## `Cursor`, `Nested`, and `Unroll` Program & Launch Layers -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Top-level `T.get_warp` resolves through `Cursor.programWithGetWarp` (lane 1 loads chunk 1
element `a[4]`). -/
theorem cursor_program_get_warp :
    headEmission ((Cursor.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [getStmt 0 0 16]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- Branch-nested `T.get_warp` resolves through `Nested.programWithGetWarp`. -/
theorem nested_branch_get_warp :
    headEmission ((Nested.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [.branch (.boolean Bool.true) [getStmt 0 0 16] []]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-nested `T.get_warp` resolves through `Unroll.programWithGetWarp`. -/
theorem unroll_loop_get_warp :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [getStmt 0 0 16]
    headEmission ((Unroll.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- Loop-and-branch nested `T.get_warp` resolves through `Unroll.programWithGetWarp`. -/
theorem unroll_loop_branch_get_warp :
    let loopStmt : Statement := .loop [`step] `T.serial [.pos (.integer 1)]
      [.branch (.boolean Bool.true) [getStmt 0 0 16] []]
    headEmission ((Unroll.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

private def sampleArgs : ScaleArgs :=
  { rank := 1, numRanks := 4, cta := cta, grid := [1], threads := [64, 1, 1],
    threadCoord := [1, 0, 0], signalRegion := layout, support := Ops.supportConservative }

private def sampleThreads : Agent → Option ScaleArgs :=
  fun ag => if ag == sampleArgs.threadAgent then some sampleArgs else none

private theorem frame_scoped_sample :
    Expr.Scoped sampleArgs.threadAgent
      (Cursor.start (frame .int) [getStmt 0 0 16, syncStmt]).names := by
  intro n r hm
  simp only [Cursor.start, frame, global, shared, List.cons_append, List.nil_append,
    List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, or_false, false_or,
    List.not_mem_nil] at hm
  rcases hm with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩
  all_goals cases h; decide

/-- Concrete launch-level `FootprintSound` instantiation for `Nested.threadLaunchWithGetWarp`,
`Unroll.threadLaunchWithGetWarp`, and `Nested.threadLaunchAtWithGetWarp`, discharging the
`Expr.Scoped` hypothesis on a concrete cursor rather than leaving it as an open premise. -/
theorem launch_footprints_witness (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState) :
    let body := [getStmt 0 0 16, syncStmt]
    let pc : Except String Cursor := .ok (Cursor.start (frame .int) body)
    (((Nested.threadLaunchWithGetWarp env σ sampleThreads body []).program
        sampleArgs.threadAgent).segment pc).FootprintSound ∧
    (((Unroll.threadLaunchWithGetWarp env σ sampleThreads body []).program
        sampleArgs.threadAgent).segment pc).FootprintSound ∧
    (((Nested.threadLaunchAtWithGetWarp plan env σ sampleThreads body []).program
        sampleArgs.threadAgent).segment pc).FootprintSound := by
  have hs : ∀ a p, sampleThreads sampleArgs.threadAgent = some a →
      (Except.ok (Cursor.start (frame .int) [getStmt 0 0 16, syncStmt]) : Except String Cursor) = .ok p →
      Expr.Scoped a.threadAgent p.names := by
    intro a p ha hp
    simp only [sampleThreads, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at ha
    cases ha
    cases hp
    exact frame_scoped_sample
  exact ⟨Nested.threadLaunchWithGetWarp_footprints_lib sampleArgs.threadAgent _
      (fun a _ => contractsSoundAt_libraryAt a.worker) hs,
    Unroll.threadLaunchWithGetWarp_footprints sampleArgs.threadAgent _ hs,
    Nested.threadLaunchAtWithGetWarp_footprints sampleArgs.threadAgent _ hs⟩

/-- `Nested.threadLaunchAtWithGetWarp` selects `Unroll.programWithGetWarp` at the thread
library for every registered thread agent. -/
theorem threadLaunchAt_program_witness (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (a : ScaleArgs) (h : threads a.threadAgent = some a) :
    (Nested.threadLaunchAtWithGetWarp plan env σ threads body signals).program a.threadAgent =
      Unroll.programWithGetWarp a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Nested.threadLaunchAtWithGetWarp_program h

/-! ## `GetWarpCutMeta` Symbolic & Agreement Instantiations -/

private def get16Args : List Argument :=
  [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
   .pos (.integer 16), .keyword `src_pe (.ident `peer_rank)]

private theorem plan16_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).putDone.getWarpPlan (.thread cta 0 1) get16Args =
      .ok (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 16⟩, 4) := by
  rfl'

/-- Symbolic `Cursor.getWarp_pair` witness: for every fp32 value `v`, lane 1 loads chunk 1's
first element `a[4]` from rank 2 and stores `v` to `b[4]` on rank 1, advancing step to `2`. -/
theorem getWarp_pair_fp32_symbolic (v : WithBot ℝ) :
    let body := [getStmt 0 0 16, syncStmt]
    ∃ k1, (Cursor.start (frame .fp32) body).cutAfterWithGetWarp (ctx 1) layout (frame .fp32) =
        .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithGetWarp (ctx 1) layout (p1.frame σ) =
          .ok (.emitGroup ⟨.thread cta 0 1, .access .store ⟨.global 1, ⟨"b"⟩, 4⟩ .plain,
            .store ⟨.fp32, v⟩⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = body ∧ PutCut.stepOf p2.names = .ok 2 := by
  obtain ⟨k1, h1, h2⟩ := Cursor.getWarp_pair (ctx := ctx 1) (layout := layout)
    (f := frame .fp32) (p := Cursor.start (frame .fp32) [getStmt 0 0 16, syncStmt])
    (ss := [syncStmt]) (B := 64) (j := 0) (c := 4) (i := 4)
    rfl rfl rfl (by rfl') (by omega) (by omega) plan16_fp32 (by rfl') (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.fp32, v⟩ (.float .fp32 v) rfl
  refine ⟨k1, h1, p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, -, -, -, -, -, -, hnext⟩ := h4 ws
  have hlt : 0 + 1 < (GetWarpCut.elems 4 16 (1 % 32)).length := by decide
  rw [if_pos hlt] at hnext
  exact ⟨p2, hp2, hnext.1, hnext.2⟩

/-- Transfer direction (`getWarpPlan_direction`) and W1 no-`SyncEdge` (`resolveGetWarp_no_syncEdge`)
witness for `T.get_warp`. -/
theorem direction_and_no_syncEdge_witness :
    let q := Cursor.start (frame .fp32) [syncStmt] []
    (∃ P c, GetWarpCut.getWarpPlan q.putDone (.thread cta 0 1) get16Args = .ok (P, c) ∧
      c = 4 ∧ P.src.space = .global 2 ∧ P.dst.space = .global 1) ∧
    (∃ k1, q.resolveGetWarp (getStmt 0 0 16) (.thread cta 0 1) get16Args =
      .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue⟩ [] k1) ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain) x ∧
        ¬ SyncEdge reach p x (.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain)) := by
  let q := Cursor.start (frame .fp32) [syncStmt] []
  have hdir := Cursor.getWarpPlan_direction plan16_fp32
  have hsrc : (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 16⟩ : PutCut.Plan).src.space = .global 2 :=
    hdir.2.1 2 (by omega) (by rfl')
  have hdst : (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 16⟩ : PutCut.Plan).dst.space = .global 1 :=
    congrArg Space.global hdir.1
  have hstep : q.resolveGetWarp (getStmt 0 0 16) (.thread cta 0 1) get16Args =
      .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext (getStmt 0 0 16) 1))) := by
    have hB : SyncCut.threadsOf q.names = .ok 64 := by rfl'
    have hP : q.putDone.getWarpPlan (.thread cta 0 1) get16Args =
        .ok (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 16⟩, 4) := plan16_fp32
    have hk : PutCut.stepOf q.names = .ok 0 := by rfl'
    simp only [Cursor.resolveGetWarp, hB, show (64 : Nat) % 32 = 0 by omega,
      show (1 : Nat) < 64 by omega, ↓reduceIte, hP, hk,
      bind, Except.bind, pure, Except.pure]
    exact GetWarpCut.step_load (j := 0) (i := 4) (by decide)
  obtain ⟨-, -, hno⟩ := Cursor.resolveGetWarp_no_syncEdge hstep
  exact ⟨⟨_, _, plan16_fp32, rfl, hsrc, hdst⟩, ⟨_, hstep, hno⟩⟩

/-- Non-`T.get_warp` delegation (`resolveCutWithGetWarp_other`) and full agreement with frozen
`Cursor.program`, `Nested.program`, and `Unroll.program` when no `T.get_warp` occurs. -/
theorem non_getWarp_delegation_and_frozen_agreement :
    let q := Cursor.start (frame .int) [z1, syncStmt] [`signal_buf]
    let stStmt : Statement := .invoke `T.st
      [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 3),
       .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)]
    let lib := Ops.libraryAt (ctx 1).mode (ctx 1).support (ctx 1).rounding
    q.resolveCutWithGetWarp stStmt (.thread cta 0 1) layout =
      q.resolveCut stStmt (.thread cta 0 1) layout ∧
    (Cursor.programWithGetWarp (ctx 1) layout lib).segment (.ok q) =
      (Cursor.program (ctx 1) layout lib).segment (.ok q) ∧
    (Nested.programWithGetWarp (ctx 1) layout lib).segment (.ok q) =
      (Nested.program (ctx 1) layout lib).segment (.ok q) ∧
    (Unroll.programWithGetWarp (ctx 1) layout lib).segment (.ok q) =
      (Unroll.program (ctx 1) layout lib).segment (.ok q) := by
  have hno : GetWarpCut.noGetWarpList [z1, syncStmt] :=
    ⟨trivial, show `T.sync_threads ≠ `T.get_warp by decide, trivial⟩
  refine ⟨Cursor.resolveCutWithGetWarp_other _ _ _ _ (fun _ h => by
        injection h with h1 _; exact absurd h1 (by decide)),
    (Cursor.programWithGetWarp_eq_program_of_noGetWarp _ _ _ hno).1,
    (Nested.programWithGetWarp_eq_program_of_noGetWarp _ _ _ hno).1,
    (Unroll.programWithGetWarp_eq_program_of_noGetWarp _ _ _ hno).1⟩

/-! ## Negative Controls (Exact Refusal Strings) -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (a : Agent := .thread cta 0 1) :
    Except String Unit :=
  match (Cursor.start f [] [`signal_buf]).resolveCutWithGetWarp s a layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-- Negative control 1 (DL-157 non-whole-chunk sizes): `size = 3` (12 bytes, 0 chunks) and
`size = 34` (136 bytes, non-multiple of 16) on `.int`, plus `size = 4` (8 bytes) on `.bf16`,
are all refused fail-closed with `"get_warp size is not a multiple of 16 bytes"`. -/
theorem neg_non_chunk_size :
    cutOf (frame .int) (getStmt 0 0 3) (.thread cta 0 0) =
      .error "get_warp size is not a multiple of 16 bytes" ∧
    cutOf (frame .int) (getStmt 0 0 34) (.thread cta 0 0) =
      .error "get_warp size is not a multiple of 16 bytes" ∧
    cutOf (frame .bf16) (getStmt 0 0 4) (.thread cta 0 0) =
      .error "get_warp size is not a multiple of 16 bytes" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 2 (DL-157 chunk-lane ownership probe): on `getStmt 0 0 4` with `.int`
(1 chunk = 4 elements = 16 bytes, all owned by lane 0), lane 1 (`t = 1`) owns NO elements and
fails closed with `"get_warp lane has no element"` (emitting no `load a[1]` / `store b[1]`). -/
theorem neg_lane1_single_chunk_probe :
    cutOf (frame .int) (getStmt 0 0 4) (.thread cta 0 1) =
      .error "get_warp lane has no element" ∧
    trace 1 [[intCell 99], []] (Cursor.start (frame .int) [getStmt 0 0 4]) = ([], none) := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 3: unaligned start offset (`1` or `2` not divisible by `c = 4`) is refused. -/
theorem neg_unaligned_start :
    cutOf (frame .int) (getStmt 1 0 16) = .error "get_warp range is not 16-byte aligned" ∧
    cutOf (frame .int) (getStmt 0 2 16) = .error "get_warp range is not 16-byte aligned" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 4: zero, negative, and non-fixed size expressions are refused cleanly. -/
theorem neg_invalid_size :
    cutOf (frame .int) (getStmt 0 0 0) = .error "get_warp size must be positive" ∧
    (Cursor.start (frame .int) []).getWarpSize
      (some (.binary .mul (.ident `dyn_sz) (.integer 1))) =
        .error "expected a literal or launch-bound get_warp size" ∧
    (Cursor.start (frame .int) []).getWarpSize
      (some (.binary .sub (.ident `M_PER_RANK) (.ident `K))) =
        .error "negative get_warp size" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 5: out-of-range `src_pe`, negative `src_pe < -1`, and non-literal `-1`
are all refused cleanly. -/
theorem neg_src_pe_invalid :
    cutOf (frame .int) (getStmt 0 0 16 (.ident `oob_rank)) =
      .error "peer rank outside world size" ∧
    cutOf (frame .int) (getStmt 0 0 16 (.ident `neg_rank)) =
      .error "invalid negative peer rank" ∧
    cutOf (frame .int) (getStmt 0 0 16 (.ident `m1)) =
      .error "non-literal peer -1" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 6: missing `T.address_of`, wrong arity, unknown keyword `dst_pe`,
`enable_aggressive_vectorize=True`, and non-positive `unroll_factor` are all refused cleanly. -/
theorem neg_malformed_args :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (.index `a [.atIndex (.integer 0)]), .pos (addr1 `b (.integer 0)),
       .pos (.integer 16), .keyword `src_pe (.ident `peer_rank)]) =
      .error "expected T.address_of of one buffer element" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0))]) =
      .error "invalid get_warp arguments" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 16), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "invalid get_warp arguments" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 16), .keyword `src_pe (.ident `peer_rank),
       .keyword `enable_aggressive_vectorize (.boolean Bool.true)]) =
      .error "aggressive vectorization for get_warp is not modelled" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 16), .keyword `src_pe (.ident `peer_rank),
       .keyword `unroll_factor (.integer 0)]) =
      .error "expected a positive unroll factor" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 7: non-global (shared) `src` buffer with remote `src_pe` is refused. -/
theorem neg_shared_remote_src :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `sh_src (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 16), .keyword `src_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" := by
  rfl'

/-- Negative control 8: mismatched source/destination dtypes and unsupported dtypes are refused. -/
theorem neg_dtype_mismatch :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `y (.integer 0)),
       .pos (.integer 16), .keyword `src_pe (.ident `peer_rank)]) =
      .error "get_warp source and destination dtypes differ" ∧
    cutOf (frame .nat) (getStmt 0 0 16) =
      .error "unsupported get_warp dtype" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 9: overlapping local ranges (`src_pe` omitted, same buffer) are refused. -/
theorem neg_overlapping_local_ranges :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `a (.integer 4)),
       .pos (.integer 8)]) =
      .error "get_warp ranges are not disjoint" := by
  rfl'

/-- Negative control 10: thread and warp preconditions — empty lane (`lane 2` on `size = 8`,
2 chunks), missing block thread count, non-warp block size (`16`), thread outside block
(`t = 64`), and non-thread agent (`.cta`) are all refused cleanly. -/
theorem neg_thread_warp_preconditions :
    cutOf (frame .int) (getStmt 0 0 8) (.thread cta 0 2) =
      .error "get_warp lane has no element" ∧
    cutOf (frame .int none) (getStmt 0 0 16) =
      .error "sync_threads needs the block thread count" ∧
    cutOf (frame .int (some 16)) (getStmt 0 0 16) =
      .error "get_warp needs a block of whole warps" ∧
    cutOf (frame .int (some 64)) (getStmt 0 0 16) (.thread cta 2 64) =
      .error "get_warp thread outside the block" ∧
    cutOf (frame .int) (getStmt 0 0 16) (.cta cta) =
      .error "get_warp needs a thread agent" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.elems_warp_partition
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_lane0_peer
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_single_chunk_lane0
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_lane1_and_warp1
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_local_neg1
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_local_omitted
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_self_rank
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_shared_dst_staging
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.cursor_program_get_warp
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.nested_branch_get_warp
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.unroll_loop_get_warp
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.unroll_loop_branch_get_warp
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.launch_footprints_witness
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.threadLaunchAt_program_witness
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.getWarp_pair_fp32_symbolic
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.direction_and_no_syncEdge_witness
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.non_getWarp_delegation_and_frozen_agreement
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_non_chunk_size
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_lane1_single_chunk_probe
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_unaligned_start
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_invalid_size
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_src_pe_invalid
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_malformed_args
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_shared_remote_src
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_dtype_mismatch
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_overlapping_local_ranges
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.neg_thread_warp_preconditions

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetWarp.get_warp_lane0_peer:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetWarp.get_warp_lane0_peer

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetWarp.get_warp_shared_dst_staging:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetWarp.get_warp_shared_dst_staging

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetWarp.getWarp_pair_fp32_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetWarp.getWarp_pair_fp32_symbolic

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetWarp.direction_and_no_syncEdge_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetWarp.direction_and_no_syncEdge_witness

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetWarp.non_getWarp_delegation_and_frozen_agreement:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetWarp.non_getWarp_delegation_and_frozen_agreement

/--
info: Trust assumptions used by Cursor.getWarpPlan_direction:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.getWarpPlan_direction

/--
info: Trust assumptions used by Cursor.resolveGetWarp_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveGetWarp_no_syncEdge

/--
info: Trust assumptions used by Cursor.programWithGetWarp_frame:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.programWithGetWarp_frame

end VeriTile.Tests.TileScaleCursorGetWarp
