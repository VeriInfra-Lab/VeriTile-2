import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.GetWarpCutMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Concrete positive witnesses, metatheorem instantiations, agreement
witnesses with frozen `Cursor`/`Nested`/`Unroll`, and negative controls for `GetWarpCut`,
`GetWarpCutMeta`, `Cursor.resolveCutWithGetWarp`, `Cursor.programWithGetWarp`,
`Nested.programWithGetWarp`, `Nested.threadLaunchWithGetWarp`,
`Nested.threadLaunchAtWithGetWarp`, `Unroll.programWithGetWarp`,
`Unroll.threadLaunchWithGetWarp`, and `Unroll.threadLaunchLibWithGetWarp`:
- **32-lane warp partition**: `lane 0`, `lane 1`, warp 1 thread 33 (`lane = 33 % 32 = 1`),
  and empty lane (`lane 2` on a 2-element copy).
- **Transfer direction (remote `src` on `src_pe` → local `dst` on caller rank / CTA)**:
  peer-rank pull (`src_pe=peer_rank`), local pull (`src_pe=-1` literal and omitted `src_pe`),
  self-rank pull, optional `unroll_factor` & `enable_aggressive_vectorize=False`, shared
  destination staging pull, and arithmetic `getWarpSize` folding.
- **Program & launch layers**: `Cursor.programWithGetWarp`, `Nested.programWithGetWarp`,
  `Nested.threadLaunchWithGetWarp`, `Nested.threadLaunchAtWithGetWarp`,
  `Unroll.programWithGetWarp`, `Unroll.threadLaunchWithGetWarp`,
  `Unroll.threadLaunchLibWithGetWarp`, and agreement with frozen `Cursor.program`,
  `Nested.program`, and `Unroll.program` when no `T.get_warp` occurs.
- **Metatheorem instantiations**: symbolic `getWarp_pair`, `getWarpPlan_direction`,
  `resolveGetWarp_no_syncEdge`, `resolveCutWithGetWarp_other`, `programWithGetWarp_frame`,
  `resolveGetWarp_keeps`, `resolveGetWarp_readFree`, `resolveGetWarp_scoped`.
- **Negative controls (exact refusal strings)**: unaligned start offset, non-positive /
  negative / non-fixed size, out-of-range / negative / non-literal `-1` `src_pe`, missing
  `T.address_of` / wrong arity / `enable_aggressive_vectorize=True` / bad `unroll_factor`,
  shared `src` with remote `src_pe`, dtype mismatch / unsupported dtype, overlapping local
  ranges, and thread/warp preconditions (empty lane, missing thread count, non-warp block size,
  thread outside block, non-thread agent). -/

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
       (`BLOCK_M, .integer 1), (`BLOCK_N, .integer 2), (`WARP_CHUNK, .integer 34),
       (`dyn_sz, .integer 32), (`neg_sz, .integer (-4)),
       (`peer_rank, .integer 2), (`self_rank, .integer 1),
       (`oob_rank, .integer 99), (`neg_rank, .integer (-2)),
       (`m1, .integer (-1)), (`q, .integer 1),
       (MemCut.ranksName, .integer 4),
       (`a, global "a" [128] dtype), (`b, global "b" [128] dtype),
       (`y, global "y" [128] .bf16),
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

/-! ## 32-Lane Warp Partition (`lane 0`, `lane 1`, Empty Lane) -/

theorem elems_warp_partition :
    GetWarpCut.elems 64 0 = [0, 32] ∧
    GetWarpCut.elems 64 1 = [1, 33] ∧
    GetWarpCut.elems 34 0 = [0, 32] ∧
    GetWarpCut.elems 34 1 = [1, 33] ∧
    GetWarpCut.elems 34 2 = [2] ∧
    GetWarpCut.elems 2 0 = [0] ∧
    GetWarpCut.elems 2 1 = [1] ∧
    GetWarpCut.elems 2 2 = [] := by
  decide

/-! ## Positive Witnesses: Lane 0, Lane 1, Warp 1, Peer Pull, Local Pull, Self Pull, Shared Dst -/

/-- Lane 0 (`t = 0`) on rank 1 pulls elements `0` and `32` of `a` from peer rank 2 into local
`b[0]` and `b[32]` on rank 1 (`size = 34`), then resumes at `z = 1` with reserved bindings
cleared. -/
theorem get_warp_lane0_peer :
    trace 0 [[intCell 10], [], [intCell 20], []]
        (Cursor.start (frame .int) [getStmt 0 0 34, z1]) =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 32⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 32⟩ .plain, .store (.of .int 20))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Lane 1 (`t = 1`) and warp 1's lane 1 (`t = 33`, `33 % 32 = 1`) pull elements `1` and `33`
from peer rank 2 into local `b[1]` and `b[33]`, with `unroll_factor=4` and
`enable_aggressive_vectorize=False`. -/
theorem get_warp_lane1_and_warp1 :
    let stmt : Statement := .invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 34), .keyword `src_pe (.ident `peer_rank),
       .keyword `unroll_factor (.integer 4),
       .keyword `enable_aggressive_vectorize (.boolean Bool.false)]
    trace 1 [[intCell 11], [], [intCell 21], []] (Cursor.start (frame .int) [stmt, z1]) =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 33⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 33⟩ .plain, .store (.of .int 21))],
       some ([z1], Bool.false)) ∧
    trace 33 [[intCell 11], [], [intCell 21], []] (Cursor.start (frame .int) [stmt, z1]) =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 33⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 33⟩ .plain, .store (.of .int 21))],
       some ([z1], Bool.false)) := by
  refine ⟨by rfl', by rfl'⟩

/-- Literal `src_pe = -1` keeps `src` on rank 1 (local copy). -/
theorem get_warp_local_neg1 :
    (trace 0 [[intCell 9], []] (Cursor.start (frame .int) [getStmt 0 8 2 (.neg (.integer 1))])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 9))] := by
  rfl'

/-- Omitted `src_pe` (3 positional arguments) keeps `src` on rank 1 (local copy). -/
theorem get_warp_local_omitted :
    let stmt : Statement := .invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 8)), .pos (.integer 2)]
    (trace 1 [[intCell 17], []] (Cursor.start (frame .int) [stmt])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 9⟩ .plain, .store (.of .int 17))] := by
  rfl'

/-- Self-rank `src_pe = 1` pulls from rank 1 `a` into disjoint rank 1 `b`. -/
theorem get_warp_self_rank :
    (trace 0 [[intCell 21], []] (Cursor.start (frame .int) [getStmt 0 8 2 (.ident `self_rank)])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 21))] := by
  rfl'

/-- Shared destination staging pull: remote global `symm_src` on peer rank 2 into local CTA
shared buffer `peer_stage` on rank 1, using arithmetic size `M_PER_RANK * K = 64`. -/
theorem get_warp_shared_dst_staging :
    let stmt : Statement := .invoke `T.get_warp
      [.pos (addr2 `symm_src (.integer 1) (.integer 0)),
       .pos (addr2 `peer_stage (.integer 0) (.integer 0)),
       .pos (.binary .mul (.ident `M_PER_RANK) (.ident `K)),
       .pos (.ident `peer_rank)]
    trace 1 [[intCell 70], [], [intCell 71], []]
        (Cursor.start (frame .int) [stmt, syncStmt]) =
      ([(.access .load ⟨.global 2, ⟨"symm_src"⟩, 65⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 1⟩ .plain, .store (.of .int 70)),
        (.access .load ⟨.global 2, ⟨"symm_src"⟩, 97⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"peer_stage"⟩, 33⟩ .plain, .store (.of .int 71))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-! ## `Cursor`, `Nested`, and `Unroll` Program & Launch Layers -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Top-level `T.get_warp` resolves through `Cursor.programWithGetWarp`. -/
theorem cursor_program_get_warp :
    headEmission ((Cursor.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [getStmt 0 0 34]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue) := by
  rfl'

/-- Branch-nested `T.get_warp` resolves through `Nested.programWithGetWarp`. -/
theorem nested_branch_get_warp :
    headEmission ((Nested.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [.branch (.boolean Bool.true) [getStmt 0 0 34] []]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-nested `T.get_warp` resolves through `Unroll.programWithGetWarp`. -/
theorem unroll_loop_get_warp :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [getStmt 0 0 34]
    headEmission ((Unroll.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue) := by
  rfl'

/-- Loop-and-branch nested `T.get_warp` resolves through `Unroll.programWithGetWarp`. -/
theorem unroll_loop_branch_get_warp :
    let loopStmt : Statement := .loop [`step] `T.serial [.pos (.integer 1)]
      [.branch (.boolean Bool.true) [getStmt 0 0 34] []]
    headEmission ((Unroll.programWithGetWarp (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue) := by
  rfl'

/-- Launch-level `FootprintSound` instantiation for `Nested.threadLaunchWithGetWarp`,
`Unroll.threadLaunchWithGetWarp`, and `Nested.threadLaunchAtWithGetWarp`. -/
theorem launch_footprints_witness (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((Nested.threadLaunchWithGetWarp env σ threads body signals).program actor).segment
        pc).FootprintSound ∧
    (((Unroll.threadLaunchWithGetWarp env σ threads body signals).program actor).segment
        pc).FootprintSound ∧
    (((Nested.threadLaunchAtWithGetWarp plan env σ threads body signals).program actor).segment
        pc).FootprintSound :=
  ⟨Nested.threadLaunchWithGetWarp_footprints_lib actor pc
      (fun a _ => contractsSoundAt_libraryAt a.worker) hs,
   Unroll.threadLaunchWithGetWarp_footprints actor pc hs,
   Nested.threadLaunchAtWithGetWarp_footprints actor pc hs⟩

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

private def get34Args : List Argument :=
  [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
   .pos (.integer 34), .keyword `src_pe (.ident `peer_rank)]

private theorem plan34_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).putDone.getWarpPlan (.thread cta 0 1) get34Args =
      .ok ⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 34⟩ := by
  rfl'

/-- Symbolic `Cursor.getWarp_pair` witness: for every fp32 value `v`, lane 1 loads `a[1]` from
rank 2 and stores `v` to `b[1]` on rank 1, advancing step to `2`. -/
theorem getWarp_pair_fp32_symbolic (v : WithBot ℝ) :
    let body := [getStmt 0 0 34, syncStmt]
    ∃ k1, (Cursor.start (frame .fp32) body).cutAfterWithGetWarp (ctx 1) layout (frame .fp32) =
        .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithGetWarp (ctx 1) layout (p1.frame σ) =
          .ok (.emitGroup ⟨.thread cta 0 1, .access .store ⟨.global 1, ⟨"b"⟩, 1⟩ .plain,
            .store ⟨.fp32, v⟩⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = body ∧ PutCut.stepOf p2.names = .ok 2 := by
  obtain ⟨k1, h1, h2⟩ := Cursor.getWarp_pair (ctx := ctx 1) (layout := layout)
    (f := frame .fp32) (p := Cursor.start (frame .fp32) [getStmt 0 0 34, syncStmt])
    (ss := [syncStmt]) (B := 64) (j := 0)
    rfl rfl rfl (by rfl') (by omega) (by omega) plan34_fp32 (by rfl') (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.fp32, v⟩ (.float .fp32 v) rfl
  refine ⟨k1, h1, p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, -, -, -, -, -, -, hnext⟩ := h4 ws
  have hlt : 1 % 32 + 32 * 0 + 32 < 34 := by omega
  rw [if_pos hlt] at hnext
  exact ⟨p2, hp2, hnext.1, hnext.2⟩

/-- Transfer direction (`getWarpPlan_direction`) and W1 no-`SyncEdge` (`resolveGetWarp_no_syncEdge`)
witness for `T.get_warp`. -/
theorem direction_and_no_syncEdge_witness :
    let q := Cursor.start (frame .fp32) [syncStmt] []
    (∃ P, GetWarpCut.getWarpPlan q.putDone (.thread cta 0 1) get34Args = .ok P ∧
      P.src.space = .global 2 ∧ P.dst.space = .global 1) ∧
    (∃ k1, q.resolveGetWarp (getStmt 0 0 34) (.thread cta 0 1) get34Args =
      .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue⟩ [] k1) ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain) x ∧
        ¬ SyncEdge reach p x (.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain)) := by
  let q := Cursor.start (frame .fp32) [syncStmt] []
  have hdir := Cursor.getWarpPlan_direction plan34_fp32
  have hsrc : (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 34⟩ : PutCut.Plan).src.space = .global 2 :=
    hdir.2.1 2 (by omega) (by rfl')
  have hdst : (⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 34⟩ : PutCut.Plan).dst.space = .global 1 :=
    congrArg Space.global hdir.1
  have hstep : q.resolveGetWarp (getStmt 0 0 34) (.thread cta 0 1) get34Args =
      .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext (getStmt 0 0 34) 1))) := by
    have hB : SyncCut.threadsOf q.names = .ok 64 := by rfl'
    have hP : q.putDone.getWarpPlan (.thread cta 0 1) get34Args =
        .ok ⟨⟨.global 2, ⟨"a"⟩, 0⟩, ⟨.global 1, ⟨"b"⟩, 0⟩, 34⟩ := plan34_fp32
    have hk : PutCut.stepOf q.names = .ok 0 := by rfl'
    simp only [Cursor.resolveGetWarp, hB, show (64 : Nat) % 32 = 0 by omega,
      show (1 : Nat) < 64 by omega, ↓reduceIte, hP, hk,
      bind, Except.bind, pure, Except.pure]
    exact GetWarpCut.step_load (j := 0) (by decide)
  obtain ⟨-, -, hno⟩ := Cursor.resolveGetWarp_no_syncEdge hstep
  exact ⟨⟨_, plan34_fp32, hsrc, hdst⟩, ⟨_, hstep, hno⟩⟩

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

/-- Negative control 1: unaligned start offset (`1` not divisible by `c = 4`) is refused. -/
theorem neg_unaligned_start :
    cutOf (frame .int) (getStmt 1 0 34) = .error "get_warp range is not 16-byte aligned" ∧
    cutOf (frame .int) (getStmt 0 2 34) = .error "get_warp range is not 16-byte aligned" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 2: zero, negative, and non-fixed size expressions are refused cleanly. -/
theorem neg_invalid_size :
    cutOf (frame .int) (getStmt 0 0 0) = .error "get_warp size must be positive" ∧
    (Cursor.start (frame .int) []).getWarpSize
      (some (.binary .mul (.ident `dyn_sz) (.integer 1))) =
        .error "expected a literal or launch-bound get_warp size" ∧
    (Cursor.start (frame .int) []).getWarpSize
      (some (.binary .sub (.ident `M_PER_RANK) (.ident `K))) =
        .error "negative get_warp size" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 3: out-of-range `src_pe`, negative `src_pe < -1`, and non-literal `-1`
are all refused cleanly. -/
theorem neg_src_pe_invalid :
    cutOf (frame .int) (getStmt 0 0 34 (.ident `oob_rank)) =
      .error "peer rank outside world size" ∧
    cutOf (frame .int) (getStmt 0 0 34 (.ident `neg_rank)) =
      .error "invalid negative peer rank" ∧
    cutOf (frame .int) (getStmt 0 0 34 (.ident `m1)) =
      .error "non-literal peer -1" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 4: missing `T.address_of`, wrong arity, unknown keyword `dst_pe`,
vectorized flag `True`, and non-positive `unroll_factor` are all refused cleanly. -/
theorem neg_malformed_args :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (.index `a [.atIndex (.integer 0)]), .pos (addr1 `b (.integer 0)),
       .pos (.integer 34), .keyword `src_pe (.ident `peer_rank)]) =
      .error "expected T.address_of of one buffer element" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0))]) =
      .error "invalid get_warp arguments" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 34), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "invalid get_warp arguments" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 34), .keyword `src_pe (.ident `peer_rank),
       .keyword `enable_aggressive_vectorize (.boolean Bool.true)]) =
      .error "vectorized get_warp is not modelled (DL-113)" ∧
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 34), .keyword `src_pe (.ident `peer_rank),
       .keyword `unroll_factor (.integer 0)]) =
      .error "expected a positive unroll factor" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 5: non-global (shared) `src` buffer with remote `src_pe` is refused. -/
theorem neg_shared_remote_src :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `sh_src (.integer 0)), .pos (addr1 `b (.integer 0)),
       .pos (.integer 34), .keyword `src_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" := by
  rfl'

/-- Negative control 6: mismatched source/destination dtypes and unsupported dtypes are refused. -/
theorem neg_dtype_mismatch :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `y (.integer 0)),
       .pos (.integer 34), .keyword `src_pe (.ident `peer_rank)]) =
      .error "get_warp source and destination dtypes differ" ∧
    cutOf (frame .nat) (getStmt 0 0 34) =
      .error "unsupported get_warp dtype" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 7: overlapping local ranges (`src_pe` omitted, same buffer) are refused. -/
theorem neg_overlapping_local_ranges :
    cutOf (frame .int) (.invoke `T.get_warp
      [.pos (addr1 `a (.integer 0)), .pos (addr1 `a (.integer 4)),
       .pos (.integer 8)]) =
      .error "get_warp ranges are not disjoint" := by
  rfl'

/-- Negative control 8: thread and warp preconditions — empty lane (`lane 2` on `size = 2`),
missing block thread count, non-warp block size (`16`), thread outside block (`t = 64`), and
non-thread agent (`.cta`) are all refused cleanly. -/
theorem neg_thread_warp_preconditions :
    cutOf (frame .int) (getStmt 0 0 2) (.thread cta 0 2) =
      .error "get_warp lane has no element" ∧
    cutOf (frame .int none) (getStmt 0 0 34) =
      .error "sync_threads needs the block thread count" ∧
    cutOf (frame .int (some 16)) (getStmt 0 0 34) =
      .error "get_warp needs a block of whole warps" ∧
    cutOf (frame .int (some 64)) (getStmt 0 0 34) (.thread cta 2 64) =
      .error "get_warp thread outside the block" ∧
    cutOf (frame .int) (getStmt 0 0 34) (.cta cta) =
      .error "get_warp needs a thread agent" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.elems_warp_partition
#axiomsClean VeriTile.Tests.TileScaleCursorGetWarp.get_warp_lane0_peer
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
