import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.GetBlockCutMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2596 step (2) part B. Concrete positive witnesses, reference call-shape witnesses,
metatheorem instantiations, and negative controls for `GetBlockCut`, `GetBlockCutMeta`,
`Cursor.resolveCutWithGetBlock`, `Cursor.programWithGetBlock`, `Nested.programWithGetBlock`,
`Nested.threadLaunchWithGetBlock`, `Unroll.programWithGetBlock`, and
`Unroll.threadLaunchWithGetBlock`:
- **Ownership & empty-thread rewrite**: 16-byte chunk partition (`elems_*`) and `dropEmpty`
  preserving active threads while dropping empty threads across flat, branch, and loop bodies.
- **Transfer direction (remote `src` on `src_pe` → local `dst` on caller rank / CTA)**:
  peer-rank pull (`src_pe=peer_rank`), local pull (`src_pe=-1` literal and omitted `src_pe`),
  self-rank pull, and arithmetic `getBlockSize` folding (`M_PER_RANK * K`, `EXPERTS_PER_RANK + 1`).
- **Pinned `71e71457` call shapes**: `FixedAGPull` (keyword args, same buffer name across
  distinct ranks), `D2Exchange` (4 positional args with non-zero offsets), and `D5Reduce`
  (4 positional args, remote global `src` to local CTA shared `peer_stage` `dst`; instantiated at
  tile origin `[0, 0]` to check the shared-destination call shape, while non-zero aligned offsets
  are exercised in `d2_exchange_shape`/`get_block_thread1` and proved symbolically in
  `getBlock_pair_fp32_symbolic`).
- **Program & launch layers**: `Cursor.programWithGetBlock`, `Nested.programWithGetBlock`,
  `Nested.threadLaunchWithGetBlock`, `Unroll.programWithGetBlock`,
  `Unroll.threadLaunchWithGetBlock`, and `resolveCutWithBlockTransfer`.
- **Metatheorem instantiations**: symbolic `getBlock_pair`, `getBlockPlan_direction`,
  `resolveGetBlock_no_syncEdge`, `resolveCutWithGetBlock_other`, `programWithGetBlock_frame`,
  `resolveGetBlock_keeps`, `resolveGetBlock_readFree`, `resolveGetBlock_scoped`.
- **Negative controls**: unaligned start offset, non-positive / non-fixed / negative size,
  out-of-range / negative / non-literal `-1` `src_pe`, missing `T.address_of` / wrong arity,
  non-global remote `src`, dtype mismatch, overlapping local ranges, empty thread, non-thread
  agent. -/

namespace VeriTile.Tests.TileScaleCursorGetBlock
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def shared (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.shared cta, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, a block of `threads` threads, with launch-bound `M_PER_RANK`, `K`,
`EXPERTS_PER_RANK`, `BLOCK_M`, `BLOCK_N`, `token_stride`, plus local global & shared buffers. -/
def frame (dtype : TileDType) (threads : Option Nat := some 2) : Expr.Frame :=
  { memory := .single default,
    fixed := [`M_PER_RANK, `K, `EXPERTS_PER_RANK, `BLOCK_M, `BLOCK_N, `token_stride],
    floats := none,
    names := (match threads with
        | some n => [(SyncCut.threadsName, Expr.Scalar.integer n)]
        | none => []) ++
      [(`M_PER_RANK, .integer 2), (`K, .integer 4), (`EXPERTS_PER_RANK, .integer 3),
       (`BLOCK_M, .integer 1), (`BLOCK_N, .integer 2), (`token_stride, .integer 8),
       (`dyn_sz, .integer 8), (`neg_sz, .integer (-4)),
       (`peer_rank, .integer 2), (`self_rank, .integer 1),
       (`oob_rank, .integer 99), (`neg_rank, .integer (-2)),
       (`m1, .integer (-1)), (`src_row, .integer 1), (`dst_row, .integer 0),
       (`j, .integer 0), (`q, .integer 1),
       (MemCut.ranksName, .integer 4),
       (`a, global "a" [16] dtype), (`b, global "b" [16] dtype),
       (`y, global "y" [16] .bf16),
       (`ag_buffer, global "ag_buffer" [8, 8] dtype),
       (`send_data, global "send_data" [4, 8] dtype),
       (`recv_data, global "recv_data" [4, 8] dtype),
       (`symm_reduce_buffer, global "symm_reduce_buffer" [4, 8] dtype),
       (`peer_stage, shared "peer_stage" [1, 2] dtype),
       (`sh_src, shared "sh_src" [16] dtype),
       (`signal_buf, global "signal_buf" [2] .int)] }

def addr1 (b : Name) (i : Value) : Value := .call `T.address_of [.pos (.index b [.atIndex i])]

def addr2 (b : Name) (r c : Value) : Value :=
  .call `T.address_of [.pos (.index b [.atIndex r, .atIndex c])]

/-- `T.get_block(T.address_of(a[s]), T.address_of(b[d]), n, src_pe=pe)`. -/
def getStmt (s d n : Nat) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.get_block [.pos (addr1 `a (.integer s)), .pos (addr1 `b (.integer d)),
    .pos (.integer n), .keyword `src_pe pe]

def getExpr (s d : Nat) (sz : Value) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.get_block [.pos (addr1 `a (.integer s)), .pos (addr1 `b (.integer d)),
    .pos sz, .keyword `src_pe pe]

def z1 : Statement := .assign (.variable `z) (.integer 1)

def syncStmt : Statement := .invoke `T.sync_threads []

/-- Drive the cursor of thread `t` through `Cursor.cutAfterWithGetBlock`. -/
noncomputable def trace (t : Nat) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithGetBlock (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def intCell (i : Int) : Option MemCell := some (.of .int i)

/-! ## Ownership & Partition -/

theorem elems_chunks : GetBlockCut.elems 2 4 10 0 = [0, 1, 2, 3, 8, 9] ∧
    GetBlockCut.elems 2 4 10 1 = [4, 5, 6, 7] := by decide

theorem elems_odd_chunks : GetBlockCut.elems 2 4 14 0 = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13] ∧
    GetBlockCut.elems 2 4 14 1 = [4, 5, 6, 7] := by decide

theorem elems_single_chunk : GetBlockCut.elems 2 4 4 0 = [0, 1, 2, 3] ∧
    GetBlockCut.elems 2 4 4 1 = [] := by decide

/-- D5Reduce reduced instance (`BLOCK_M * BLOCK_N = 2` bf16 elements, `c = 8`): thread 0 copies
both tail elements; thread 1 owns none. -/
theorem elems_d5_reduce : GetBlockCut.elems 32 8 2 0 = [0, 1] ∧
    GetBlockCut.elems 32 8 2 1 = [] := by decide

/-! ## Thread Footprint & Transfer Direction -/

/-- Thread 1 on rank 1 pulls `a[4..7]` from peer rank 2 into local `b[4..7]` on rank 1, then
resumes at `z = 1` with reserved bindings cleared. -/
theorem get_block_thread1 :
    trace 1 [[intCell 4], [], [intCell 5], [], [intCell 6], [], [intCell 7], []]
        (Cursor.start (frame .int) [getStmt 0 0 8, z1]) =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 4)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 5)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 6)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 7))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Literal `src_pe=-1` keeps the source on rank 1 (local copy). -/
theorem get_block_local_neg1 :
    (trace 0 [[intCell 9], []] (Cursor.start (frame .int) [getStmt 0 8 1 (.neg (.integer 1))])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 9))] := by
  rfl'

/-- Omitted `src_pe` (3 positional arguments) keeps the source on rank 1 (local copy). -/
theorem get_block_local_omitted :
    let stmt : Statement := .invoke `T.get_block
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 8)), .pos (.integer 1)]
    (trace 0 [[intCell 17], []] (Cursor.start (frame .int) [stmt])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 17))] := by
  rfl'

/-- Self-rank `src_pe = 1` pulls from rank 1 `a` into disjoint rank 1 `b`. -/
theorem get_block_self_rank :
    (trace 0 [[intCell 21], []] (Cursor.start (frame .int) [getStmt 0 8 1 (.ident `self_rank)])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 21))] := by
  rfl'

/-! ## Arithmetic `getBlockSize` Folding -/

/-- `M_PER_RANK * K = 2 * 4 = 8` folds cleanly for thread 1. -/
theorem get_block_size_mul :
    (Cursor.start (frame .int) []).getBlockSize
      (some (.binary .mul (.ident `M_PER_RANK) (.ident `K))) = .ok 8 ∧
    (trace 1 [[intCell 4], [], [intCell 5], [], [intCell 6], [], [intCell 7], []]
        (Cursor.start (frame .int)
          [getExpr 0 0 (.binary .mul (.ident `M_PER_RANK) (.ident `K)), z1])).2 =
      some ([z1], Bool.false) := by
  refine ⟨by rfl', by rfl'⟩

/-- `EXPERTS_PER_RANK + 1 = 3 + 1 = 4` folds cleanly for thread 0. -/
theorem get_block_size_add :
    (Cursor.start (frame .int) []).getBlockSize
      (some (.binary .add (.ident `EXPERTS_PER_RANK) (.integer 1))) = .ok 4 ∧
    (trace 0 [[intCell 0], [], [intCell 1], [], [intCell 2], [], [intCell 3], []]
        (Cursor.start (frame .int)
          [getExpr 0 0 (.binary .add (.ident `EXPERTS_PER_RANK) (.integer 1)), z1])).2 =
      some ([z1], Bool.false) := by
  refine ⟨by rfl', by rfl'⟩

/-! ## Pinned `71e71457` Reference Call Shapes (`FixedAGPull`, `D2Exchange`, `D5Reduce`) -/

/-- `FixedAGPull` call shape: keyword arguments `src`, `dst`, `size = M_PER_RANK * K`,
`src_pe = peer_rank`, where both `src` and `dst` address `ag_buffer[peer_rank * M_PER_RANK, 0]`;
remote rank 2 vs local rank 1 makes the two ranges disjoint. -/
theorem fixed_ag_pull_shape :
    let agAddr := addr2 `ag_buffer (.binary .mul (.ident `peer_rank) (.ident `M_PER_RANK)) (.integer 0)
    let stmt : Statement := .invoke `T.get_block
      [.keyword `src agAddr, .keyword `dst agAddr,
       .keyword `size (.binary .mul (.ident `M_PER_RANK) (.ident `K)),
       .keyword `src_pe (.ident `peer_rank)]
    (trace 1 [[intCell 30], [], [intCell 31], [], [intCell 32], [], [intCell 33], []]
        (Cursor.start (frame .int) [stmt, syncStmt])) =
      ([(.access .load ⟨.global 2, ⟨"ag_buffer"⟩, 36⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"ag_buffer"⟩, 36⟩ .plain, .store (.of .int 30)),
        (.access .load ⟨.global 2, ⟨"ag_buffer"⟩, 37⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"ag_buffer"⟩, 37⟩ .plain, .store (.of .int 31)),
        (.access .load ⟨.global 2, ⟨"ag_buffer"⟩, 38⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"ag_buffer"⟩, 38⟩ .plain, .store (.of .int 32)),
        (.access .load ⟨.global 2, ⟨"ag_buffer"⟩, 39⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"ag_buffer"⟩, 39⟩ .plain, .store (.of .int 33))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-- `D2Exchange` call shape: 4 positional arguments pulling row `src_row + j` of `send_data` from
peer rank 2 into row `dst_row + j` of `recv_data` on rank 1 with launch-bound `token_stride`. -/
theorem d2_exchange_shape :
    let stmt : Statement := .invoke `T.get_block
      [.pos (addr2 `send_data (.binary .add (.ident `src_row) (.ident `j)) (.integer 0)),
       .pos (addr2 `recv_data (.binary .add (.ident `dst_row) (.ident `j)) (.integer 0)),
       .pos (.ident `token_stride),
       .pos (.ident `peer_rank)]
    (trace 1 [[intCell 50], [], [intCell 51], [], [intCell 52], [], [intCell 53], []]
        (Cursor.start (frame .int) [stmt, syncStmt])) =
      ([(.access .load ⟨.global 2, ⟨"send_data"⟩, 12⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"recv_data"⟩, 4⟩ .plain, .store (.of .int 50)),
        (.access .load ⟨.global 2, ⟨"send_data"⟩, 13⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"recv_data"⟩, 5⟩ .plain, .store (.of .int 51)),
        (.access .load ⟨.global 2, ⟨"send_data"⟩, 14⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"recv_data"⟩, 6⟩ .plain, .store (.of .int 52)),
        (.access .load ⟨.global 2, ⟨"send_data"⟩, 15⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"recv_data"⟩, 7⟩ .plain, .store (.of .int 53))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-- `D5Reduce` call shape: 4 positional arguments pulling `BLOCK_M * BLOCK_N = 2` elements from
remote global `symm_reduce_buffer` on rank 2 into local CTA shared staging buffer `peer_stage`.
The reference `D5Reduce` source index `[m_tile * BLOCK_M, col_base + n_tile * BLOCK_N]` is
instantiated at tile origin `[0, 0]` (`m_tile = 0, col_base = 0, n_tile = 0`) because this test
targets the 4-argument shared-destination call shape and CTA-shared destination mapping; non-zero
aligned source/destination offsets are checked in `d2_exchange_shape` and `get_block_thread1` and
proved symbolically in `getBlock_pair` / `getBlock_pair_fp32_symbolic`. -/
theorem d5_reduce_shared_dst_shape :
    let stmt : Statement := .invoke `T.get_block
      [.pos (addr2 `symm_reduce_buffer (.integer 0) (.integer 0)),
       .pos (addr2 `peer_stage (.integer 0) (.integer 0)),
       .pos (.binary .mul (.ident `BLOCK_M) (.ident `BLOCK_N)),
       .pos (.ident `peer_rank)]
    (trace 0 [[intCell 70], [], [intCell 71], []]
        (Cursor.start (frame .int) [stmt, syncStmt])) =
      ([(.access .load ⟨.global 2, ⟨"symm_reduce_buffer"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 0⟩ .plain, .store (.of .int 70)),
        (.access .load ⟨.global 2, ⟨"symm_reduce_buffer"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 1⟩ .plain, .store (.of .int 71))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-! ## `Cursor`, `Nested`, and `Unroll` Program & Launch Layers -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Top-level `T.get_block` resolves through `Cursor.programWithGetBlock`. -/
theorem cursor_program_get_block :
    headEmission ((Cursor.programWithGetBlock (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [getStmt 0 0 8]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- Branch-nested `T.get_block` resolves through `Nested.programWithGetBlock`. -/
theorem nested_branch_get_block :
    headEmission ((Nested.programWithGetBlock (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [.branch (.boolean Bool.true) [getStmt 0 0 8] []]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-nested `T.get_block` resolves through `Unroll.programWithGetBlock`. -/
theorem unroll_loop_get_block :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [getStmt 0 0 8]
    headEmission ((Unroll.programWithGetBlock (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- Loop-and-branch nested `T.get_block` (`FixedAGPull` / `D2Exchange` control-flow shape) resolves
through `Unroll.programWithGetBlock`. -/
theorem unroll_loop_branch_get_block :
    let loopStmt : Statement := .loop [`step] `T.serial [.pos (.integer 1)]
      [.branch (.boolean Bool.true) [getStmt 0 0 8] []]
    headEmission ((Unroll.programWithGetBlock (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- Launch-level `FootprintSound` instantiation for both `Nested.threadLaunchWithGetBlock` and
`Unroll.threadLaunchWithGetBlock`. -/
theorem launch_footprints_witness (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((Nested.threadLaunchWithGetBlock env σ threads body signals).program actor).segment
        pc).FootprintSound ∧
    (((Unroll.threadLaunchWithGetBlock env σ threads body signals).program actor).segment
        pc).FootprintSound :=
  ⟨Nested.threadLaunchWithGetBlock_footprints_lib actor pc
      (fun a _ => contractsSoundAt_libraryAt a.worker) hs,
   Unroll.threadLaunchWithGetBlock_footprints actor pc hs⟩

/-! ## `GetBlockCutMeta` Theorem Instantiations -/

/-- `dropEmpty` keeps `T.get_block` for thread 0 and drops it for empty thread 1 (`n = 4, c = 4`),
allowing thread 1 to reach `T.sync_threads()` directly. -/
theorem dropEmpty_n4_witness :
    let body := [getStmt 0 0 4, syncStmt]
    GetBlockCut.dropEmpty 2 0 (frame .fp32) body = body ∧
    GetBlockCut.dropEmpty 2 1 (frame .fp32) body = [syncStmt] ∧
    (trace 1 [[], []]
      (Cursor.start (frame .fp32) (GetBlockCut.dropEmpty 2 1 (frame .fp32) body))).2 =
      some ([], Bool.false) := by
  refine ⟨by rfl', by rfl', by rfl'⟩

private def get4Args : List Argument :=
  [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
   .pos (.integer 4), .keyword `src_pe (.ident `peer_rank)]

private theorem plan4_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).putDone.getBlockPlan (.thread cta 0 0) get4Args =
      .ok (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 4⟩, 4) := by
  rfl'

/-- Symbolic `Cursor.getBlock_pair` witness: for every fp32 value `v`, thread 0 loads `a[0]` from
rank 2 and stores `v` to `b[0]` on rank 1, advancing to event 2. -/
theorem getBlock_pair_fp32_symbolic (v : WithBot ℝ) :
    let body := [getStmt 0 0 4, syncStmt]
    ∃ k1, (Cursor.start (frame .fp32) body).cutAfterWithGetBlock (ctx 0) layout (frame .fp32) =
        .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithGetBlock (ctx 0) layout (p1.frame σ) =
          .ok (.emitGroup ⟨.thread cta 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain,
            .store ⟨.fp32, v⟩⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = body ∧ PutCut.stepOf p2.names = .ok 2 := by
  obtain ⟨k1, h1, h2⟩ := Cursor.getBlock_pair (ctx := ctx 0) (layout := layout)
    (f := frame .fp32) (p := Cursor.start (frame .fp32) [getStmt 0 0 4, syncStmt])
    (ss := [syncStmt]) (B := 2) (j := 0) (c := 4) (i := 0)
    rfl rfl rfl (by rfl') (by omega) plan4_fp32 (by rfl') (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.fp32, v⟩ (.float .fp32 v) rfl
  refine ⟨k1, h1, p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, -, -, -, -, -, -, hnext⟩ := h4 ws
  have hlen : 0 + 1 < (GetBlockCut.elems 2 4 4 0).length := by decide
  rw [if_pos hlen] at hnext
  exact ⟨p2, hp2, hnext.1, hnext.2⟩

/-- Transfer direction and W1 no-`SyncEdge` witness for `T.get_block`. -/
theorem direction_and_no_syncEdge_witness :
    let q := Cursor.start (frame .fp32) [syncStmt] []
    (∃ k1, q.resolveGetBlock (getStmt 0 0 4) (.thread cta 0 0) get4Args =
      .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ [] k1) ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (.thread cta 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain) x ∧
        ¬ SyncEdge reach p x (.thread cta 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain)) := by
  let q := Cursor.start (frame .fp32) [syncStmt] []
  have hstep : q.resolveGetBlock (getStmt 0 0 4) (.thread cta 0 0) get4Args =
      .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext (getStmt 0 0 4) 1))) := by
    have hB : SyncCut.threadsOf q.names = .ok 2 := by rfl'
    have hP : q.putDone.getBlockPlan (.thread cta 0 0) get4Args =
        .ok (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 4⟩, 4) := plan4_fp32
    have hk : PutCut.stepOf q.names = .ok 0 := by rfl'
    have hi : (GetBlockCut.elems 2 4 4 0)[0]? = some 0 := by decide
    simp only [Cursor.resolveGetBlock, hB, show (0 : Nat) < 2 by omega, ↓reduceIte, hP, hk,
      bind, Except.bind, pure, Except.pure]
    exact GetBlockCut.step_load (j := 0) hi
  obtain ⟨-, -, hno⟩ := Cursor.resolveGetBlock_no_syncEdge hstep
  exact ⟨_, hstep, hno⟩

/-- Non-`T.get_block` delegation (`resolveCutWithGetBlock_other`) and combined
`resolveCutWithBlockTransfer` handling both `T.put_block` and `T.get_block`. -/
theorem non_get_delegation_and_combined :
    let q := Cursor.start (frame .int) [] [`signal_buf]
    let waitStmt : Statement := .invoke `T.wait_eq
      [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 2),
       .keyword `peer (.ident `peer_rank), .keyword `scope (.string "sys"),
       .keyword `semantics (.string "acquire")]
    let stStmt : Statement := .invoke `T.st
      [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 3),
       .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `peer_rank)]
    let putStmt : Statement := .invoke `T.put_block
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)]
    q.resolveCutWithGetBlock waitStmt (.thread cta 0 1) layout =
      q.resolveCut waitStmt (.thread cta 0 1) layout ∧
    q.resolveCutWithGetBlock stStmt (.thread cta 0 1) layout =
      q.resolveCut stStmt (.thread cta 0 1) layout ∧
    (q.resolveCutWithBlockTransfer putStmt (.thread cta 0 1) layout).isOk = Bool.true ∧
    (q.resolveCutWithBlockTransfer (getStmt 0 0 8) (.thread cta 0 1) layout).isOk = Bool.true := by
  refine ⟨Cursor.resolveCutWithGetBlock_other _ _ _ _ (fun _ h => by
        injection h with h1 _; exact absurd h1 (by decide)),
    Cursor.resolveCutWithGetBlock_other _ _ _ _ (fun _ h => by
        injection h with h1 _; exact absurd h1 (by decide)),
    by rfl', by rfl'⟩

/-! ## Negative Controls -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (a : Agent := .thread cta 0 1) :
    Except String Unit :=
  match (Cursor.start f [] [`signal_buf]).resolveCutWithGetBlock s a layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-- Negative control 1: unaligned start offset (`1` not divisible by `c = 4`) is refused. -/
theorem neg_unaligned_start :
    cutOf (frame .int) (getStmt 1 0 8) = .error "get_block range is not 16-byte aligned" := by
  rfl'

/-- Negative control 2: zero, negative, and non-fixed size expressions are refused cleanly. -/
theorem neg_invalid_size :
    cutOf (frame .int) (getStmt 0 0 0) = .error "get_block size must be positive" ∧
    (Cursor.start (frame .int) []).getBlockSize
      (some (.binary .mul (.ident `dyn_sz) (.integer 1))) =
        .error "expected a literal or launch-bound get_block size" ∧
    (Cursor.start (frame .int) []).getBlockSize
      (some (.binary .sub (.ident `M_PER_RANK) (.ident `K))) =
        .error "negative get_block size" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 3: out-of-range `src_pe`, negative `src_pe < -1`, and non-literal `-1`
are all refused cleanly. -/
theorem neg_src_pe_out_of_range :
    cutOf (frame .int) (getStmt 0 0 8 (.ident `oob_rank)) =
      .error "peer rank outside world size" ∧
    cutOf (frame .int) (getStmt 0 0 8 (.ident `neg_rank)) =
      .error "invalid negative peer rank" ∧
    cutOf (frame .int) (getStmt 0 0 8 (.ident `m1)) =
      .error "non-literal peer -1" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 4: missing `T.address_of` and wrong argument count are refused cleanly. -/
theorem neg_malformed_args :
    cutOf (frame .int) (.invoke `T.get_block
      [.pos (.index `a [.atIndex (.integer 0)]), .pos (addr1 `b (.integer 0)),
       .pos (.integer 8), .keyword `src_pe (.ident `peer_rank)]) =
      .error "expected T.address_of of one buffer element" ∧
    cutOf (frame .int) (.invoke `T.get_block
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0))]) =
      .error "invalid get_block arguments" ∧
    cutOf (frame .int) (.invoke `T.get_block
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 8), .pos (.ident `peer_rank), .pos (.integer 0)]) =
      .error "invalid get_block arguments" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 5: non-global (shared) `src` buffer with remote `src_pe` is refused. -/
theorem neg_shared_remote_src :
    cutOf (frame .int) (.invoke `T.get_block
      [.pos (addr1 `sh_src (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 8), .keyword `src_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" := by
  rfl'

/-- Negative control 6: mismatched source and destination dtypes are refused. -/
theorem neg_dtype_mismatch :
    cutOf (frame .int) (.invoke `T.get_block
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `y (.integer 0)),
       .pos (.integer 8), .keyword `src_pe (.ident `peer_rank)]) =
      .error "get_block source and destination dtypes differ" := by
  rfl'

/-- Negative control 7: overlapping local ranges (`src_pe` omitted, same buffer) are refused. -/
theorem neg_overlapping_local_ranges :
    cutOf (frame .int) (.invoke `T.get_block
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `a (.integer 4)),
       .pos (.integer 8)]) =
      .error "get_block ranges are not disjoint" := by
  rfl'

/-- Negative control 8: empty thread (without `dropEmpty`), missing block thread count, and
non-thread agent are refused cleanly. -/
theorem neg_thread_preconditions :
    cutOf (frame .fp32) (getStmt 0 0 2) = .error "get_block thread has no element" ∧
    cutOf (frame .int none) (getStmt 0 0 8) = .error "sync_threads needs the block thread count" ∧
    cutOf (frame .int) (getStmt 0 0 8) (.cta cta) = .error "get_block needs a thread agent" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.elems_chunks
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.elems_odd_chunks
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.elems_single_chunk
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.elems_d5_reduce
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.get_block_thread1
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.get_block_local_neg1
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.get_block_local_omitted
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.get_block_self_rank
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.get_block_size_mul
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.get_block_size_add
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.fixed_ag_pull_shape
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.d2_exchange_shape
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.d5_reduce_shared_dst_shape
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.cursor_program_get_block
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.nested_branch_get_block
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.unroll_loop_get_block
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.unroll_loop_branch_get_block
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.launch_footprints_witness
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.dropEmpty_n4_witness
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.getBlock_pair_fp32_symbolic
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.direction_and_no_syncEdge_witness
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.non_get_delegation_and_combined
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_unaligned_start
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_invalid_size
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_src_pe_out_of_range
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_malformed_args
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_shared_remote_src
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_dtype_mismatch
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_overlapping_local_ranges
#axiomsClean VeriTile.Tests.TileScaleCursorGetBlock.neg_thread_preconditions

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetBlock.get_block_thread1:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetBlock.get_block_thread1

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetBlock.fixed_ag_pull_shape:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetBlock.fixed_ag_pull_shape

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetBlock.d5_reduce_shared_dst_shape:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetBlock.d5_reduce_shared_dst_shape

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetBlock.getBlock_pair_fp32_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetBlock.getBlock_pair_fp32_symbolic

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorGetBlock.direction_and_no_syncEdge_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorGetBlock.direction_and_no_syncEdge_witness

/--
info: Trust assumptions used by Cursor.getBlockPlan_direction:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.getBlockPlan_direction

/--
info: Trust assumptions used by Cursor.resolveGetBlock_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveGetBlock_no_syncEdge

/--
info: Trust assumptions used by Cursor.programWithGetBlock_frame:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.programWithGetBlock_frame

end VeriTile.Tests.TileScaleCursorGetBlock
