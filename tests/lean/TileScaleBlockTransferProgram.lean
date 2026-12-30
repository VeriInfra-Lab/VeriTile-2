import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.BlockTransferProgramMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2596. Concrete multi-step positive witnesses, launch-level end-to-end tests, metatheorem
instantiations, and negative controls for `BlockTransferProgram` and `BlockTransferProgramMeta`:

- **Mixed top-level sequential kernels (`Cursor.programWithBlockTransfer`)**:
  1. `T.put_block` (remote push to peer rank) followed by `T.get_block` (remote pull from peer
     rank) executing both push load+store events and pull load+store events in one trace on the
     same cursor.
  2. Reverse order (`T.get_block` followed by `T.put_block`, pull-then-push pattern) executing
     all pull and push events in one trace on the same cursor.
- **Mixed branch-nested kernels (`Nested.programWithBlockTransfer`)**:
  - `if cond: T.put_block(...) else: T.get_block(...)` verified on BOTH arms (`cond = true`
    executes the remote push; `cond = false` executes the remote pull).
- **Mixed `T.serial` loop kernels (`Unroll.programWithBlockTransfer` &
  `Nested.threadLaunchAtWithBlockTransfer`)**:
  - Full multi-step traces stepping through BOTH `T.put_block` and `T.get_block` inside a
    `T.serial` loop, including an end-to-end `Nested.threadLaunchAtWithBlockTransfer` launch run
    starting from `launch.start` and stepping `launch.program`, plus launch `FootprintSound`
    instantiations.
- **Symbolic metatheorem & agreement witnesses**:
  - `Cursor.putBlock_then_getBlock_pair` and `Cursor.getBlock_then_putBlock_pair`,
  - agreement with frozen `Cursor.program` / `Nested.program` / `Unroll.program`, with
    `GetBlockCut`, and with `PutBlockCut`.
- **Negative controls (exact refusal strings & W1 no-`SyncEdge`)**:
  1. Valid `T.put_block` followed by invalid `T.get_block` (out-of-range `src_pe` / unaligned
     start) fails closed with exact `GetBlockCut` refusal strings.
  2. Valid `T.get_block` followed by invalid `T.put_block` (out-of-range `dst_pe` / zero size)
     fails closed with exact `PutBlockCut` refusal strings.
  3. Mixed kernel with an unsupported communication site fails closed with
     `"unsupported communication site"`.
  4. Explicit W1 no-`SyncEdge` witness for both `T.put_block` and `T.get_block`. -/

namespace VeriTile.Tests.TileScaleBlockTransferProgram
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

private def thread (t : Nat) : Agent := .thread cta 0 t

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, a 2-thread block, with global buffers `a`, `b`, `c`, `d` and peer bindings. -/
def frame (dtype : TileDType) : Expr.Frame :=
  { memory := .single default,
    fixed := [`M_PER_RANK, `K],
    floats := none,
    names := [(SyncCut.threadsName, Expr.Scalar.integer 2),
      (`M_PER_RANK, .integer 2), (`K, .integer 4),
      (`peer_rank, .integer 2), (`other_peer, .integer 3),
      (`oob_rank, .integer 99),
      (MemCut.ranksName, .integer 4),
      (`a, global "a" [16] dtype), (`b, global "b" [16] dtype),
      (`c, global "c" [16] dtype), (`d, global "d" [16] dtype),
      (`signal_buf, global "signal_buf" [2] .int)] }

def addr1 (b : Name) (i : Value) : Value := .call `T.address_of [.pos (.index b [.atIndex i])]

def putStmt (srcBuf dstBuf : Name) (s d n : Nat) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.put_block [.pos (addr1 srcBuf (.integer s)), .pos (addr1 dstBuf (.integer d)),
    .pos (.integer n), .keyword `dst_pe pe]

def getStmt (srcBuf dstBuf : Name) (s d n : Nat) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.get_block [.pos (addr1 srcBuf (.integer s)), .pos (addr1 dstBuf (.integer d)),
    .pos (.integer n), .keyword `src_pe pe]

def z1 : Statement := .assign (.variable `z) (.integer 1)

def syncStmt : Statement := .invoke `T.sync_threads []

def intCell (i : Int) : Option MemCell := some (.of .int i)

/-- Drive any `AgentProgram (Except String Cursor)` step-by-step on empty memory, collecting all
emitted `(Event, AccessValue)` pairs and the final cursor remainder + active-step flag. -/
noncomputable def traceProg (prog : AgentProgram (Except String Cursor)) :
    List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match prog.next (.ok p) (.single default) with
    | .emitGroup ⟨_, e, d⟩ [] k =>
      match k vs with
      | .ok p' => let r := traceProg prog rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

/-- Drive `Cursor.cutAfterWithBlockTransfer` for `n` steps and return the resulting cursor or error
at step `n + 1` (used for negative controls on mixed kernels). -/
noncomputable def stepCut (t : Nat) : List (List (Option MemCell)) → Cursor → Except String Cursor
  | [], p => .ok p
  | vs :: rest, p =>
    match p.cutAfterWithBlockTransfer (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup _ [] k) =>
      match k vs with
      | .ok p' => stepCut t rest p'
      | .error e => .error e
    | .ok _ => .error "unexpected non-single event"
    | .error e => .error e

/-- Inspect the error or event emitted at the next `cutAfterWithBlockTransfer` cut. -/
noncomputable def cutResult (t : Nat) (p : Cursor) : Except String Unit :=
  match p.cutAfterWithBlockTransfer (ctx t) layout (p.frame (.single default)) with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-! ## Positive Test 1: Top-level Sequential `T.put_block` then `T.get_block` -/

/-- Thread 0 on rank 1 pushes `a[0..1]` to remote `b[0..1]` on rank 2 via `T.put_block` and then
pulls `c[0..1]` from remote rank 3 into local `d[0..1]` on rank 1 via `T.get_block` in one
continuous `Cursor.programWithBlockTransfer` run, resuming at `z = 1` with reserved bindings
cleared. -/
theorem mixed_put_then_get_cursor :
    let body := [putStmt `a `b 0 0 2 (.ident `peer_rank),
                 getStmt `c `d 0 0 2 (.ident `other_peer), z1]
    traceProg (Cursor.programWithBlockTransfer (ctx 0) layout)
        [[intCell 10], [], [intCell 11], [], [intCell 20], [], [intCell 21], []]
        (Cursor.start (frame .int) body) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"d"⟩, 0⟩ .plain, .store (.of .int 20)),
        (.access .load ⟨.global 3, ⟨"c"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"d"⟩, 1⟩ .plain, .store (.of .int 21))],
       some ([z1], Bool.false)) := by
  rfl'

/-! ## Positive Test 2: Top-level Reverse Order `T.get_block` then `T.put_block` -/

/-- Thread 0 on rank 1 pulls `c[0..1]` from remote rank 3 into local `d[0..1]` via `T.get_block`
and then pushes local `a[0..1]` to remote `b[0..1]` on rank 2 via `T.put_block` on the same
`Cursor.programWithBlockTransfer` cursor. -/
theorem mixed_get_then_put_cursor :
    let body := [getStmt `c `d 0 0 2 (.ident `other_peer),
                 putStmt `a `b 0 0 2 (.ident `peer_rank), z1]
    traceProg (Cursor.programWithBlockTransfer (ctx 0) layout)
        [[intCell 30], [], [intCell 31], [], [intCell 40], [], [intCell 41], []]
        (Cursor.start (frame .int) body) =
      ([(.access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"d"⟩, 0⟩ .plain, .store (.of .int 30)),
        (.access .load ⟨.global 3, ⟨"c"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"d"⟩, 1⟩ .plain, .store (.of .int 31)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 40)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 41))],
       some ([z1], Bool.false)) := by
  rfl'

/-! ## Positive Test 3: Mixed `T.put_block` + `T.get_block` Inside a Local Branch (Both Arms) -/

/-- `if cond: T.put_block(...) else: T.get_block(...)` via `Nested.programWithBlockTransfer`:
the `true` arm executes the full `T.put_block` push trace (local `a` -> remote `b` on rank 2)
and the `false` arm executes the full `T.get_block` pull trace (remote `c` on rank 3 -> local `d`). -/
theorem mixed_branch_both_arms :
    let body (b : Bool) : List Statement :=
      [.branch (.boolean b)
        [putStmt `a `b 0 0 2 (.ident `peer_rank)]
        [getStmt `c `d 0 0 2 (.ident `other_peer)],
       z1]
    traceProg (Nested.programWithBlockTransfer (ctx 0) layout)
        [[intCell 50], [], [intCell 51], []]
        (Cursor.start (frame .int) (body Bool.true)) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 50)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 51))],
       some ([z1], Bool.false)) ∧
    traceProg (Nested.programWithBlockTransfer (ctx 0) layout)
        [[intCell 60], [], [intCell 61], []]
        (Cursor.start (frame .int) (body Bool.false)) =
      ([(.access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"d"⟩, 0⟩ .plain, .store (.of .int 60)),
        (.access .load ⟨.global 3, ⟨"c"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"d"⟩, 1⟩ .plain, .store (.of .int 61))],
       some ([z1], Bool.false)) := by
  refine ⟨by rfl', by rfl'⟩

/-! ## Positive Test 4: Mixed `T.put_block` + `T.get_block` Inside `T.serial` Loops & Full Launch -/

/-- A `T.serial` loop containing BOTH `T.put_block` and `T.get_block` executes the complete
push-then-pull trace through `Unroll.programWithBlockTransfer`. -/
theorem mixed_serial_loop_unroll :
    let loopBody : List Statement :=
      [putStmt `a `b 0 0 1 (.ident `peer_rank),
       getStmt `c `d 0 0 1 (.ident `other_peer)]
    let body : List Statement :=
      [.loop [`i] `T.serial [.pos (.integer 1)] loopBody]
    (traceProg (Unroll.programWithBlockTransfer (ctx 0) layout)
        [[intCell 70], [], [intCell 71], []]
        (Cursor.start (frame .int) body)).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 70)),
       (.access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"d"⟩, 0⟩ .plain, .store (.of .int 71))] := by
  rfl'

private def launchArgs (t : Nat) : ScaleArgs where
  rank := 1
  numRanks := 4
  cta := cta
  grid := [1]
  binders := [`bx]
  threads := [2, 1, 1]
  threadCoord := [t, 0, 0]
  signalRegion := layout
  tensors :=
    [(`a, global "a" [16] .int), (`b, global "b" [16] .int),
     (`c, global "c" [16] .int), (`d, global "d" [16] .int)]
  support := Ops.supportConservative

private def launchThreads (a : Agent) : Option ScaleArgs :=
  if a = thread 0 then some (launchArgs 0)
  else if a = thread 1 then some (launchArgs 1)
  else none

private def launchPlan : Ops.FillPlan := fun _ => (0, 2, 1)

private def state4 : DistState := { DistState.single default with numRanks := 4 }

/-- End-to-end `Nested.threadLaunchAtWithBlockTransfer` run: starting from `launch.start (thread 0)`
and stepping `launch.program (thread 0)` executes BOTH `T.put_block` and `T.get_block` inside a
`T.serial` loop (plus local branch) and produces the exact push+pull trace. -/
theorem mixed_serial_loop_threadLaunchAt (env : Dist.Launch Unit) :
    let body : List Statement :=
      [.assign (.variable SyncCut.threadsName) (.integer 2),
       .assign (.variable MemCut.ranksName) (.integer 4),
       .loop [`i] `T.serial [.pos (.integer 1)]
        [putStmt `a `b 0 0 1 (.integer 2),
         .branch (.boolean Bool.true) [getStmt `c `d 0 0 1 (.integer 3)] []]]
    let launch := Nested.threadLaunchAtWithBlockTransfer launchPlan env state4
      launchThreads body []
    (match launch.start (thread 0) with
      | some (.ok p0) =>
        (traceProg (launch.program (thread 0)) [[intCell 80], [], [intCell 81], []] p0).1
      | _ => []) =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 80)),
       (.access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"d"⟩, 0⟩ .plain, .store (.of .int 81))] := by
  simp only [Nested.threadLaunchAtWithBlockTransfer, Unroll.threadLaunchLibWithBlockTransfer,
    launchThreads, if_true]
  rfl'

/-- Launch-level `FootprintSound` instantiation for `Nested.threadLaunchWithBlockTransfer`,
`Unroll.threadLaunchWithBlockTransfer`, and `Nested.threadLaunchAtWithBlockTransfer`. -/
theorem launch_footprints_witness (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((Nested.threadLaunchWithBlockTransfer env σ threads body signals).program actor).segment
        pc).FootprintSound ∧
    (((Unroll.threadLaunchWithBlockTransfer env σ threads body signals).program actor).segment
        pc).FootprintSound ∧
    (((Nested.threadLaunchAtWithBlockTransfer plan env σ threads body signals).program actor).segment
        pc).FootprintSound :=
  ⟨Nested.threadLaunchWithBlockTransfer_footprints_lib actor pc
      (fun a _ => contractsSoundAt_libraryAt a.worker) hs,
   Unroll.threadLaunchWithBlockTransfer_footprints actor pc hs,
   Nested.threadLaunchAtWithBlockTransfer_footprints actor pc hs⟩

/-! ## Symbolic Sequential Transition & Agreement Witnesses -/

private def put1Args : List Argument :=
  [.pos (addr1 `a (.integer 0)), .pos (addr1 `b (.integer 0)),
   .pos (.integer 1), .keyword `dst_pe (.ident `peer_rank)]

private def get1Args : List Argument :=
  [.pos (addr1 `c (.integer 0)), .pos (addr1 `d (.integer 0)),
   .pos (.integer 1), .keyword `src_pe (.ident `other_peer)]

private theorem put1_plan_fp32 :
    (Cursor.start (frame .fp32) [getStmt `c `d 0 0 1 (.ident `other_peer), syncStmt] []).putDone.putBlockPlan
      (thread 0) put1Args =
      .ok (⟨⟨.global 1, ⟨"a"⟩, 0⟩, ⟨.global 2, ⟨"b"⟩, 0⟩, 1⟩, 4) := by
  rfl'

private theorem get1_plan_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).putDone.getBlockPlan (thread 0) get1Args =
      .ok (⟨⟨.global 3, ⟨"c"⟩, 0⟩, ⟨.global 1, ⟨"d"⟩, 0⟩, 1⟩, 4) := by
  rfl'

/-- Symbolic instantiation of `Cursor.putBlock_then_getBlock_pair`: for every pair of `fp32` values
`(v1, v2)`, thread 0 pushes `a[0]` (rank 1) -> `b[0]` (rank 2) and immediately pulls `c[0]`
(rank 3) -> `d[0]` (rank 1) on the same cursor. -/
theorem symbolic_put_then_get_fp32 (v1 v2 : WithBot ℝ) :
    let body := [putStmt `a `b 0 0 1 (.ident `peer_rank),
                 getStmt `c `d 0 0 1 (.ident `other_peer), syncStmt]
    ∃ k1, (Cursor.start (frame .fp32) body).cutAfterWithBlockTransfer (ctx 0) layout (frame .fp32) =
        .ok (.emitGroup ⟨thread 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v1⟩] = .ok p1 ∧ ∀ σ1, ∃ k2,
        p1.cutAfterWithBlockTransfer (ctx 0) layout (p1.frame σ1) =
          .ok (.emitGroup ⟨thread 0, .access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain,
            .store ⟨.fp32, v1⟩⟩ [] k2) ∧
        ∀ ws1, ∃ p2, k2 ws1 = .ok p2 ∧ ∀ σ2, ∃ k3,
          p2.cutAfterWithBlockTransfer (ctx 0) layout (p2.frame σ2) =
            .ok (.emitGroup ⟨thread 0, .access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue⟩ [] k3) ∧
          ∃ p3, k3 [some ⟨.fp32, v2⟩] = .ok p3 ∧ ∀ σ3, ∃ k4,
            p3.cutAfterWithBlockTransfer (ctx 0) layout (p3.frame σ3) =
              .ok (.emitGroup ⟨thread 0, .access .store ⟨.global 1, ⟨"d"⟩, 0⟩ .plain,
                .store ⟨.fp32, v2⟩⟩ [] k4) := by
  obtain ⟨k1, hk1, h1⟩ := Cursor.putBlock_then_getBlock_pair (ctx := ctx 0) (layout := layout)
    (f := frame .fp32)
    (p := Cursor.start (frame .fp32)
      [putStmt `a `b 0 0 1 (.ident `peer_rank),
       getStmt `c `d 0 0 1 (.ident `other_peer), syncStmt])
    (tail := [syncStmt]) (B := 2) (j₁ := 0) (c₁ := 4) (i₁ := 0) (c₂ := 4) (i₂ := 0)
    rfl rfl rfl (by rfl') (by omega) put1_plan_fp32 (by rfl') (by decide) (by decide)
    get1_plan_fp32 (by decide)
  obtain ⟨p1, hp1, h2⟩ := h1 ⟨.fp32, v1⟩ (.float .fp32 v1) rfl
  refine ⟨k1, hk1, p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, h3⟩ := h2 σ1
  refine ⟨k2, hk2, fun ws1 => ?_⟩
  obtain ⟨p2, hp2, -, -, h4⟩ := h3 ws1
  refine ⟨p2, hp2, fun σ2 => ?_⟩
  obtain ⟨k3, hk3, h5⟩ := h4 σ2
  obtain ⟨p3, hp3, h6⟩ := h5 ⟨.fp32, v2⟩ (.float .fp32 v2) rfl
  exact ⟨k3, hk3, p3, hp3, h6⟩

/-- Agreement witness: on a plain sync body containing neither `T.put_block` nor `T.get_block`,
all three combined programs agree with frozen `Cursor.program`, `Nested.program`, and
`Unroll.program`; on a get-only body the `Cursor` and `Nested` programs agree with `GetBlockCut`;
on a put-only body the `Cursor` and `Nested` programs agree with `PutBlockCut`. -/
theorem agreement_witness (σ : DistState) :
    let pPlain := Cursor.start (frame .int) [z1, syncStmt]
    let pGet := Cursor.start (frame .int) [getStmt `c `d 0 0 2 (.ident `other_peer), syncStmt]
    let pPut := Cursor.start (frame .int) [putStmt `a `b 0 0 2 (.ident `peer_rank), syncStmt]
    ((Cursor.programWithBlockTransfer (ctx 0) layout).next (.ok pPlain) σ =
      (Cursor.program (ctx 0) layout).next (.ok pPlain) σ) ∧
    ((Nested.programWithBlockTransfer (ctx 0) layout).next (.ok pPlain) σ =
      (Nested.program (ctx 0) layout).next (.ok pPlain) σ) ∧
    ((Unroll.programWithBlockTransfer (ctx 0) layout).next (.ok pPlain) σ =
      (Unroll.program (ctx 0) layout).next (.ok pPlain) σ) ∧
    ((Cursor.programWithBlockTransfer (ctx 0) layout).next (.ok pGet) σ =
      (Cursor.programWithGetBlock (ctx 0) layout).next (.ok pGet) σ) ∧
    ((Nested.programWithBlockTransfer (ctx 0) layout).next (.ok pGet) σ =
      (Nested.programWithGetBlock (ctx 0) layout).next (.ok pGet) σ) ∧
    ((Cursor.programWithBlockTransfer (ctx 0) layout).next (.ok pPut) σ =
      (Cursor.programWithPutBlock (ctx 0) layout).next (.ok pPut) σ) ∧
    ((Nested.programWithBlockTransfer (ctx 0) layout).next (.ok pPut) σ =
      (Nested.programWithPutBlock (ctx 0) layout).next (.ok pPut) σ) :=
  ⟨(Cursor.programWithBlockTransfer_eq_program (ctx 0) layout (hnoPut := rfl) (hnoGet := rfl)).2 σ,
   (Nested.programWithBlockTransfer_eq_program (ctx 0) layout (hnoPut := rfl) (hnoGet := rfl)).2 σ,
   (Unroll.programWithBlockTransfer_eq_program (ctx 0) layout (hnoPut := rfl) (hnoGet := rfl)).2 σ,
   (Cursor.programWithBlockTransfer_eq_getBlock (ctx 0) layout (hno := rfl)).2 σ,
   (Nested.programWithBlockTransfer_eq_getBlock (ctx 0) layout (hno := rfl)).2 σ,
   (Cursor.programWithBlockTransfer_eq_putBlock (ctx 0) layout (hno := rfl)).2 σ,
   (Nested.programWithBlockTransfer_eq_putBlock (ctx 0) layout (hno := rfl)).2 σ⟩

/-! ## Negative Controls & W1 No-SyncEdge Witness -/

/-- Negative control 1: mixed kernel where `T.put_block` is valid (and completes) and the following
`T.get_block` has out-of-range `src_pe` or unaligned start offset fails closed with the exact
`GetBlockCut` refusal strings. -/
theorem neg_mixed_valid_put_invalid_get :
    let bodyOob := [putStmt `a `b 0 0 1 (.ident `peer_rank),
                    getStmt `c `d 0 0 4 (.ident `oob_rank)]
    let bodyUnaligned := [putStmt `a `b 0 0 1 (.ident `peer_rank),
                          getStmt `c `d 1 0 4 (.ident `other_peer)]
    (stepCut 0 [[intCell 1], []] (Cursor.start (frame .int) bodyOob) >>= cutResult 0) =
      .error "peer rank outside world size" ∧
    (stepCut 0 [[intCell 1], []] (Cursor.start (frame .int) bodyUnaligned) >>= cutResult 0) =
      .error "get_block range is not 16-byte aligned" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 2: mixed kernel where `T.get_block` is valid (and completes) and the following
`T.put_block` has out-of-range `dst_pe` or zero size fails closed with the exact `PutBlockCut`
refusal strings. -/
theorem neg_mixed_valid_get_invalid_put :
    let bodyOob := [getStmt `c `d 0 0 1 (.ident `other_peer),
                    putStmt `a `b 0 0 4 (.ident `oob_rank)]
    let bodyZero := [getStmt `c `d 0 0 1 (.ident `other_peer),
                     putStmt `a `b 0 0 0 (.ident `peer_rank)]
    (stepCut 0 [[intCell 2], []] (Cursor.start (frame .int) bodyOob) >>= cutResult 0) =
      .error "peer rank outside world size" ∧
    (stepCut 0 [[intCell 2], []] (Cursor.start (frame .int) bodyZero) >>= cutResult 0) =
      .error "put_block size must be positive" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 3: mixed kernel followed by an unsupported communication site
(`T.multimem_st`) fails closed with `"unsupported communication site"`. -/
theorem neg_mixed_unsupported_site :
    let unsupported : Statement := .invoke `T.multimem_st []
    let body := [putStmt `a `b 0 0 1 (.ident `peer_rank),
                 getStmt `c `d 0 0 1 (.ident `other_peer),
                 unsupported]
    (stepCut 0 [[intCell 3], [], [intCell 4], []] (Cursor.start (frame .int) body) >>=
        cutResult 0) =
      .error "unsupported communication site" := by
  rfl'

/-- Negative control 4 (W1 No-SyncEdge): explicit witness that neither `T.put_block` nor
`T.get_block` resolved through `resolveCutWithBlockTransfer` emits any `SyncEdge`. -/
theorem neg_no_syncEdge_both :
    let qPut := Cursor.start (frame .fp32) [getStmt `c `d 0 0 1 (.ident `other_peer), syncStmt] []
    let qGet := Cursor.start (frame .fp32) [syncStmt] []
    (∃ k1, qPut.resolveCutWithBlockTransfer (putStmt `a `b 0 0 1 (.ident `peer_rank))
        (thread 0) layout =
        .ok (.emitGroup ⟨thread 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ [] k1) ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (thread 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain) x ∧
        ¬ SyncEdge reach p x (thread 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain)) ∧
    (∃ k2, qGet.resolveCutWithBlockTransfer (getStmt `c `d 0 0 1 (.ident `other_peer))
        (thread 0) layout =
        .ok (.emitGroup ⟨thread 0, .access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue⟩ [] k2) ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (thread 0, .access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain) x ∧
        ¬ SyncEdge reach p x (thread 0, .access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain)) := by
  let qPut := Cursor.start (frame .fp32) [getStmt `c `d 0 0 1 (.ident `other_peer), syncStmt] []
  let qGet := Cursor.start (frame .fp32) [syncStmt] []
  have hput : qPut.resolveCutWithBlockTransfer (putStmt `a `b 0 0 1 (.ident `peer_rank))
      (thread 0) layout =
      .ok (.emitGroup ⟨thread 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ []
        (PutCut.loadResult (qPut.putNext (putStmt `a `b 0 0 1 (.ident `peer_rank)) 1))) := by
    have hB : SyncCut.threadsOf qPut.names = .ok 2 := by rfl'
    have hk : PutCut.stepOf qPut.names = .ok 0 := by rfl'
    have hi : (PutBlockCut.elems 2 4 1 0)[0]? = some 0 := by decide
    have hP : qPut.putDone.putBlockPlan (thread 0) put1Args =
        .ok (⟨⟨.global 1, ⟨"a"⟩, 0⟩, ⟨.global 2, ⟨"b"⟩, 0⟩, 1⟩, 4) := put1_plan_fp32
    simp only [put1Args, thread] at hP
    simp only [putStmt, Cursor.resolveCutWithBlockTransfer_putBlock, Cursor.resolvePutBlock,
      thread, hB, show (0 : Nat) < 2 by omega, ↓reduceIte, hP, hk, bind, Except.bind,
      pure, Except.pure]
    exact PutBlockCut.step_load (j := 0) hi
  have hget : qGet.resolveCutWithBlockTransfer (getStmt `c `d 0 0 1 (.ident `other_peer))
      (thread 0) layout =
      .ok (.emitGroup ⟨thread 0, .access .load ⟨.global 3, ⟨"c"⟩, 0⟩ .plain, .noValue⟩ []
        (PutCut.loadResult (qGet.putNext (getStmt `c `d 0 0 1 (.ident `other_peer)) 1))) := by
    have hB : SyncCut.threadsOf qGet.names = .ok 2 := by rfl'
    have hk : PutCut.stepOf qGet.names = .ok 0 := by rfl'
    have hi : (GetBlockCut.elems 2 4 1 0)[0]? = some 0 := by decide
    have hP : qGet.putDone.getBlockPlan (thread 0) get1Args =
        .ok (⟨⟨.global 3, ⟨"c"⟩, 0⟩, ⟨.global 1, ⟨"d"⟩, 0⟩, 1⟩, 4) := get1_plan_fp32
    simp only [get1Args, thread] at hP
    simp only [getStmt, Cursor.resolveCutWithBlockTransfer_getBlock, Cursor.resolveGetBlock,
      thread, hB, show (0 : Nat) < 2 by omega, ↓reduceIte, hP, hk, bind, Except.bind,
      pure, Except.pure]
    exact GetBlockCut.step_load (j := 0) hi
  obtain ⟨-, -, hnoPut⟩ := Cursor.resolveCutWithBlockTransfer_putBlock_no_syncEdge hput
  obtain ⟨-, -, hnoGet⟩ := Cursor.resolveCutWithBlockTransfer_getBlock_no_syncEdge hget
  exact ⟨⟨_, hput, hnoPut⟩, ⟨_, hget, hnoGet⟩⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.mixed_put_then_get_cursor
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.mixed_get_then_put_cursor
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.mixed_branch_both_arms
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.mixed_serial_loop_unroll
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.mixed_serial_loop_threadLaunchAt
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.launch_footprints_witness
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.symbolic_put_then_get_fp32
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.agreement_witness
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.neg_mixed_valid_put_invalid_get
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.neg_mixed_valid_get_invalid_put
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.neg_mixed_unsupported_site
#axiomsClean VeriTile.Tests.TileScaleBlockTransferProgram.neg_no_syncEdge_both

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleBlockTransferProgram.mixed_put_then_get_cursor:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleBlockTransferProgram.mixed_put_then_get_cursor

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleBlockTransferProgram.mixed_serial_loop_threadLaunchAt:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleBlockTransferProgram.mixed_serial_loop_threadLaunchAt

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleBlockTransferProgram.symbolic_put_then_get_fp32:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleBlockTransferProgram.symbolic_put_then_get_fp32

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleBlockTransferProgram.neg_no_syncEdge_both:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleBlockTransferProgram.neg_no_syncEdge_both

/--
info: Trust assumptions used by Cursor.resolveCutWithBlockTransfer_blockTransfer_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveCutWithBlockTransfer_blockTransfer_no_syncEdge

/--
info: Trust assumptions used by Unroll.programWithBlockTransfer_eq_program:
  none
-/
#guard_msgs in #print_trust_assumptions Unroll.programWithBlockTransfer_eq_program

end VeriTile.Tests.TileScaleBlockTransferProgram
