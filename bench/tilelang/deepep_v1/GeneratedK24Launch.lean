import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatch
import bench.tilelang.deepep_v1.NotifyRepairContract

/-! # #2597 K24: the generated per-thread launch of `cached_notify_dispatch_main` (stacked)

UNSIGNED. Stacked on the not-yet-landed #2804 features F10/F10b, F1, F4, F7a/b and F9; not for
landing before they land.

The generated launch is `Scale.threadLaunchAt` (F10b) on the quoted reference
`References.CachedNotifyDispatch` (`DD:200`–`DD:208` at TileScale `9ba8a605`, the unpatched
source), with one CTA of 128 threads per rank. The launch facts of F4 (rendezvous key `0` and
`128 * N` arrivals per epoch: every thread of every rank's CTA arrives) are bound by
`BlocksCut.declare` ahead of the body, as DL-140 describes.

What is proved here, symbolically in the rank count `N`, the channel count `C`, the rank `r`
and the thread `tx`:

- `genK24_start`: every thread of the launch starts on the reference body.
- `genK24_dd201`: the first event of every thread is the plain `DD:201` arrival on the
  rendezvous counter, then the plain return at `128 * N` arrivals.
- `genK24_dd208`: after its share of the four clears, every thread issues the system-scope
  release arrival of `DD:208`, with one word release into `barrier_signal[r]` of rank `tx` if
  `tx < N` (DL-140), then the plain return at `2 * (128 * N)` arrivals, then finishes.
- `genK24_dd208_arrival_eq_hand`, `genK24_dd208_exit_eq_unrepaired`: the `DD:208` arrival is the
  hand `.barrierArrive` event of `NotifyRepairContract.k24Next`, and the return has the exit mode
  of the hand's unrepaired variant (`unrepairedBarrierVariant`), not of the repaired one.

Not proved here (see the #2597 hand-back): the simulation relation onto `repairedK24Launch`.
The positive bundle needs a patched K24 reference, which no F9 row quotes, and the patched lines
need the nested cursor (F7b) together with the per-thread library (F10b), which do not compose
today (`Nested.threadLaunch` has no library parameter). -/

namespace VeriTile.Bench.DeepEP.GeneratedK24
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open private assign from VeriTile.TileLang.DSL.Expr
open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract

/-! ## The generated launch -/

/-- The kernel body of the quoted reference (`DD:201`–`DD:208`). -/
def k24Body : List Statement :=
  match VeriTile.Bench.References.CachedNotifyDispatch.program.definition with
  | .factory _ _ ⟨_, _, [.kernel _ _ body]⟩ _ => body
  | _ => []

/-- `T.clear(n)`. -/
def clearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]

/-- The four clears `DD:203`–`DD:206`. -/
def k24Clears : List Statement :=
  [clearCall `channel_start_offset, clearCall `channel_end_offset, clearCall `channel_head_idx,
   clearCall `channel_tail_idx]

/-- The body is `DD:201`, the four clears and `DD:208`. -/
theorem k24Body_eq : k24Body =
    Cursor.rendezvousCall Bool.false `barrier_signal ::
      (k24Clears ++ [Cursor.rendezvousCall Bool.true `barrier_signal]) := rfl

/-- `barrier_signal: T.Tensor((num_ranks,), "int32")` on rank `r`. -/
def barrierView (N r : Nat) : Expr.Region :=
  ⟨⟨.global r, "barrier_signal", 0⟩, [⟨N, 1⟩], .int, Bool.false⟩

/-- A `T.Tensor([num_channels, num_ranks], "int32")` control tensor on rank `r`. Its cell
`[0, s]` is the hand model's address (`startOff s r` and so on). -/
def ctrlView (C N r : Nat) (region : String) : Expr.Region :=
  { base := ⟨.global r, ⟨region⟩, 0⟩, axes := Expr.denseAxes [C, N], dtype := .int }

/-- The tensor bindings of rank `r`. -/
def tensors (C N r : Nat) : List (Name × Expr.Scalar) :=
  [(`barrier_signal, .region (barrierView N r)),
   (`channel_start_offset, .region (ctrlView C N r "channel_start_offset")),
   (`channel_end_offset, .region (ctrlView C N r "channel_end_offset")),
   (`channel_head_idx, .region (ctrlView C N r "channel_head_idx")),
   (`channel_tail_idx, .region (ctrlView C N r "channel_tail_idx"))]

/-- Thread `tx` of the only CTA (`T.Kernel(1, threads=128) as unused_pid`) on rank `r`. -/
def genArgs (C N r tx : Nat) : ScaleArgs where
  rank := r
  numRanks := N
  cta := ⟨r, [0]⟩
  grid := [1]
  binders := [`unused_pid]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := tensors C N r
  support := Ops.supportConservative

/-- The thread agent of thread `tx` on rank `r`. -/
def genAgent (r tx : Nat) : Agent := .thread ⟨r, [0]⟩ (tx / 32) tx

theorem genArgs_agent (C N r tx : Nat) : (genArgs C N r tx).threadAgent = genAgent r tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, genArgs, genAgent,
    warpSize]

/-- The participating threads: 128 per rank `r < N`. -/
def genThreads (C N : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [0]⟩ _ tx => if r < N ∧ tx < 128 then some (genArgs C N r tx) else none
  | _ => none

/-- The F4 launch facts, then the reference body. -/
def genBody (N : Nat) : List Statement :=
  BlocksCut.declare `barrier_signal 0 (128 * N) ++ k24Body

/-- UNSIGNED (#2597). The generated K24 launch: the per-thread library of F10b with the fill
plan `plan` (DL-130), no signal words. -/
noncomputable def genK24Launch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : Dist.Launch (Except String Cursor) :=
  threadLaunchAt plan env σ₀ (genThreads C N) (genBody N) []

/-- The library of thread `tx` on rank `r`. -/
noncomputable def genLib (plan : Ops.FillPlan) (C N r tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (genArgs C N r tx).worker.mode (genArgs C N r tx).worker.support
    (genArgs C N r tx).worker.rounding plan

/-- The launch frame of rank `r`. -/
def frame0 (C N r : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`unused_pid, .integer 0)] ++ tensors C N r,
    (tensors C N r).map Prod.fst ++ [`unused_pid], none⟩

theorem genArgs_valid {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) :
    (genArgs C N r tx).valid = Bool.true := by
  have hnd : ((tensors C N r).map Prod.fst ++ [`unused_pid]).Nodup := by
    first | decide | simp [tensors]
  rw [ScaleArgs.valid_iff]
  refine ⟨hr, hN, rfl, by simp [genArgs], by simp [genArgs], rfl, rfl,
    by simp [genArgs, int32Limit], rfl, rfl, rfl, by simp [genArgs, int32Limit],
    by simp [genArgs, int32Limit], ?_, hnd, ?_, ?_, by simp [genArgs]⟩
  · simp [genArgs, Expr.inBounds, htx]
  · intro e he; simp [genArgs, tensors] at he; rcases he with rfl | rfl | rfl | rfl | rfl <;> rfl
  · intro b hb; simp only [genArgs, List.mem_singleton] at hb; subst hb; decide

/-! ## The per-thread run -/

/-- The program of thread `tx` on rank `r` is its cursor program with the per-thread library. -/
theorem genK24_program (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {C N r tx : Nat} (hr : r < N) (htx : tx < 128) :
    (genK24Launch plan env σ₀ C N).program (genAgent r tx) =
      (genArgs C N r tx).agentProgram (genLib plan C N r tx) := by
  have ha := (genArgs_agent C N r tx).symm
  simp only [genK24Launch, threadLaunchAt, threadLaunch, genThreads, genAgent, hr, htx, and_self,
    if_true]
  split
  · rfl
  · rename_i h; exact absurd ha h

/-- **Start.** Every thread starts on the launch facts and the reference body. -/
theorem genK24_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128)
    (hσ : σ₀.numRanks = N) :
    (genK24Launch plan env σ₀ C N).start (genAgent r tx) =
      some (.ok (Cursor.start (frame0 C N r σ₀) (genBody N) [])) := by
  have ha := (genArgs_agent C N r tx).symm
  simp only [genK24Launch, threadLaunchAt, threadLaunch, genThreads, genAgent, hr, htx, and_self,
    if_true, Option.map_some, Option.some.injEq]
  split
  swap
  · rename_i h; exact absurd ha h
  have hv := genArgs_valid (C := C) hr hN htx
  simp only [ScaleArgs.initialCursor, ScaleArgs.toExecFrame, hv]
  simp only [Bool.not_true, Bool.false_eq_true, if_false, genArgs, hσ, bne_self_eq_false]
  simp [genBody, k24Body_eq, k24Clears, clearCall, Cursor.rendezvousCall, BlocksCut.declare,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs, bind, Except.bind,
    pure, Except.pure, frame0]

/-- The frame after the launch facts. -/
def frame1 (C N r : Nat) (σ : DistState) : Expr.Frame :=
  {frame0 C N r σ with
    names := (BlocksCut.countName `barrier_signal, .integer ((128 * N : Nat) : Int)) ::
      (BlocksCut.keyName `barrier_signal, .integer ((0 : Nat) : Int)) :: (frame0 C N r σ).names}

/-- The local prefix of the start cursor is the two launch-fact bindings. -/
theorem genK24_start_prefix (C N r : Nat) (σ' : DistState) :
    (Cursor.start (frame0 C N r σ') (genBody N) []).localPrefix =
      .ok (BlocksCut.declare `barrier_signal 0 (128 * N)) := rfl

/-! Name facts for the lookups below: the launch-fact names differ from every source name. -/

@[local simp] private theorem nameNe1 : (`barrier_signal == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe2 : (`barrier_signal == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe3 : (`barrier_signal == `unused_pid) = Bool.false := by decide
@[local simp] private theorem nameNe4 : (`barrier_signal == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem nameNe5 : (`barrier_signal == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem nameNe6 : (`barrier_signal == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem nameNe7 : (`barrier_signal == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem nameNe8 : (BlocksCut.keyName `barrier_signal == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe9 : (BlocksCut.keyName `barrier_signal == `unused_pid) = Bool.false := by decide
@[local simp] private theorem nameNe10 : (BlocksCut.keyName `barrier_signal == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe11 : (BlocksCut.keyName `barrier_signal == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem nameNe12 : (BlocksCut.keyName `barrier_signal == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem nameNe13 : (BlocksCut.keyName `barrier_signal == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem nameNe14 : (BlocksCut.keyName `barrier_signal == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem nameNe15 : (BlocksCut.countName `barrier_signal == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe16 : (BlocksCut.countName `barrier_signal == `unused_pid) = Bool.false := by decide
@[local simp] private theorem nameNe17 : (BlocksCut.countName `barrier_signal == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe18 : (BlocksCut.countName `barrier_signal == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem nameNe19 : (BlocksCut.countName `barrier_signal == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem nameNe20 : (BlocksCut.countName `barrier_signal == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem nameNe21 : (BlocksCut.countName `barrier_signal == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem nameNe22 : (BlocksCut.phaseName `barrier_signal == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe23 : (BlocksCut.phaseName `barrier_signal == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe24 : (BlocksCut.phaseName `barrier_signal == `unused_pid) = Bool.false := by decide
@[local simp] private theorem nameNe25 : (BlocksCut.phaseName `barrier_signal == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem nameNe26 : (BlocksCut.phaseName `barrier_signal == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem nameNe27 : (BlocksCut.phaseName `barrier_signal == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem nameNe28 : (BlocksCut.phaseName `barrier_signal == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem nameNe29 : (BlocksCut.phaseName `barrier_signal == `channel_tail_idx) = Bool.false := by decide

/-- The launch facts run as two scalar bindings. -/
theorem genK24_declare_after (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat}
    (hcount : 128 * N < 2 ^ 31) (σ σ' : DistState) :
    (Cursor.start (frame0 C N r σ') (genBody N) []).after (genArgs C N r tx).worker σ
        (genLib plan C N r tx) = .ok (frame1 C N r σ) := by
  simp only [Cursor.after, Cursor.effect, genK24_start_prefix]
  simp [Cursor.start, LocalWord.writeback, BlocksCut.declare, Exec.stmtsFx, Exec.stmtFx,
    Exec.stepFx, Fx.seq, Fx.ok, Expr.step, Expr.eval, assign, Cursor.frame, frame0, frame1,
    tensors, bind, Except.bind, pure, Except.pure, BlocksCut.keyName, BlocksCut.countName]
  have hc' : 128 * N < 2147483648 := by omega
  have hk : ∀ n ∈ [`unused_pid, `barrier_signal, `channel_start_offset, `channel_end_offset,
      `channel_head_idx, `channel_tail_idx], (`barrier_signal.«#rendezvous_key» == n) = Bool.false ∧
        (`barrier_signal.«#rendezvous_count» == n) = Bool.false := by decide
  have hkc : (`barrier_signal.«#rendezvous_count» == `barrier_signal.«#rendezvous_key») = Bool.false :=
    by decide
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hk
  simp [List.lookup, hc', hk, hkc]

theorem genWorker_agent (C N r tx : Nat) : (genArgs C N r tx).worker.agent = genAgent r tx := by
  rw [ScaleArgs.worker_agent, genArgs_agent]

/-- A cursor with no local prefix has the same post-segment frame under every library. -/
theorem after_lib_of_code_nil {ctx : Worker} {p : Cursor} (h : p.code = []) (σ : DistState)
    (lib : Ops.Library) : p.after ctx σ lib = p.after ctx σ := by
  simp [Cursor.after, Cursor.effect, Cursor.localPrefix, h, Exec.stmtsFx, Macro.anyNestedList]

/-- The `DD:208` and later statements. -/
def k24Tail : List Statement := k24Clears ++ [Cursor.rendezvousCall Bool.true `barrier_signal]

/-- **`DD:201`.** After the launch facts, every thread issues the plain arrival on the
rendezvous counter of key `0`, then the plain return at `128 * N` arrivals, and continues with
the four clears and `DD:208`, at rendezvous phase 2. -/
theorem genK24_dd201 (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat} (hr : r < N)
    (hcount : 128 * N < 2 ^ 31) (σ σ' : DistState) :
    ∃ k1, ((genArgs C N r tx).agentProgram (genLib plan C N r tx)).next
        (.ok (Cursor.start (frame0 C N r σ') (genBody N) [])) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2,
      ((genArgs C N r tx).agentProgram (genLib plan C N r tx)).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = k24Tail ∧ p2.signals = [] ∧ p2.pending = none ∧
        p2.terminal = none ∧ p2.fixed = (frame0 C N r σ').fixed ∧ p2.floats = none ∧
        p2.names.lookup `barrier_signal = some (.region (barrierView N r)) ∧
        BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0 ∧
        BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N) ∧
        BlocksCut.phaseOf p2.names `barrier_signal = .ok 2 ∧
        BlocksCut.wordsOf p2.names `barrier_signal = 0 := by
  have hN0 : 0 < N := by omega
  have hag := genWorker_agent C N r tx
  obtain ⟨k1, h1, hk⟩ := Cursor.rendezvous_round (m := 0) (release := Bool.false)
    (ds := if tx < N then [tx] else []) (ctx := (genArgs C N r tx).worker)
    (layout := (genArgs C N r tx).signalRegion) (p := Cursor.start (frame0 C N r σ') (genBody N) [])
    (f := frame1 C N r σ) (ss := k24Tail) (view := barrierView N r) (extent := N) (stride := 1)
    (key := 0) (count := 128 * N) rfl rfl
    (by simp [frame1, frame0, tensors, List.lookup]) rfl rfl rfl (by rw [hag]; rfl)
    (by rw [hag]; exact hr) (by simp [BlocksCut.natOf, frame1, List.lookup])
    (by
      have h : ((128 : Int) * N).toNat = 128 * N := by omega
      simp [BlocksCut.countOf, BlocksCut.natOf, frame1, hN0, h, bind, Except.bind, pure,
        Except.pure])
    (by simp [BlocksCut.phaseOf, frame1, frame0, tensors, List.lookup])
    (by unfold BlocksCut.wordsOf; first | rfl | decide) (by rw [hag]; rfl)
  have hnext : ((genArgs C N r tx).agentProgram (genLib plan C N r tx)).next
      (.ok (Cursor.start (frame0 C N r σ') (genBody N) [])) σ =
      ((Cursor.start (frame0 C N r σ') (genBody N) []).cutAfter (genArgs C N r tx).worker
        (genArgs C N r tx).signalRegion (frame1 C N r σ)).toOption.getD .finish := by
    simp only [ScaleArgs.agentProgram, Cursor.program, genK24_declare_after plan C r tx hcount σ σ',
      bind, Except.bind]
  refine ⟨k1, ?_, fun vs => ?_⟩
  · rw [hnext, h1, hag]; simp [Except.toOption, BlocksCut.arrivalMode]
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := hk vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw⟩ := h2 σ1
  refine ⟨k2, ?_, fun ws => ?_⟩
  · simp only [ScaleArgs.agentProgram, Cursor.program, after_lib_of_code_nil hc1, ha1, bind,
      Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p2, hp2, ht, hsig, hfix, hfl, hpend, hterm, hv, hkey, hc, hph, hwd⟩ := hw ws
  exact ⟨p2, hp2, ht, hsig, hpend, hterm, hfix, hfl, hv, hkey, hc, hph, hwd⟩

/-- A tile-operation call changes only memory. -/
theorem invokeFx_names {ctx : Worker} {lib : Ops.Library} {n : Name} {args : List Argument}
    {f f' : Expr.Frame} (h : (Exec.invokeFx ctx (.invoke n args) lib).run f = .ok f') :
    f'.names = f.names := by
  simp only [Exec.invokeFx, Exec.applyContract] at h
  obtain ⟨k, -, h⟩ := Expr.bind_ok h
  cases hk : k.run f.memory with
  | none => simp [hk] at h
  | some m => simp [hk, pure, Except.pure] at h; cases h; rfl

/-- A run of the clears keeps the bindings. -/
theorem clears_names {ctx : Worker} {lib : Ops.Library} {f f' : Expr.Frame}
    (h : (Exec.stmtsFx ctx k24Clears lib).run f = .ok f') : f'.names = f.names := by
  simp only [k24Clears, clearCall, Exec.stmtsFx, Fx.seq, Fx.ok] at h
  obtain ⟨g1, h1, h⟩ := Expr.bind_ok h
  obtain ⟨g2, h2, h⟩ := Expr.bind_ok h
  obtain ⟨g3, h3, h⟩ := Expr.bind_ok h
  obtain ⟨g4, h4, h⟩ := Expr.bind_ok h
  cases h
  rw [invokeFx_names h4, invokeFx_names h3, invokeFx_names h2, invokeFx_names h1]

/-- The segment before `DD:208` is the four clears, and a run of it keeps the bindings. -/
theorem dd208_after_names (ctx : Worker) (lib : Ops.Library) {p2 : Cursor}
    (ht : p2.todo = k24Tail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (σ : DistState) {f : Expr.Frame} (hf : p2.after ctx σ lib = .ok f) : f.names = p2.names := by
  have hl : p2.localPrefix = .ok k24Clears := by
    simp only [Cursor.localPrefix, Cursor.code, ht, hsig]; rfl
  simp only [Cursor.after, Cursor.effect, hl, hpend, LocalWord.writeback, Fx.seq, Fx.ok] at hf
  exact (clears_names hf).trans rfl

/-- **`DD:208`** (restated for #2804 F21). From the `DD:201` continuation, once the thread's
segment of the four clears has run (to some frame `f`; the run keeps the bindings,
`dd208_after_names`), the thread's next step is the cut after `f`, and that cut issues, each as a
group of its own followed by an empty segment, the word release into `barrier_signal[r]` of rank
`tx` if `tx < N` (DL-140); then the system-scope release arrival as a singleton group, then the
plain return at `2 * (128 * N)` arrivals, and then the thread finishes. -/
theorem genK24_dd208 (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat} (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k24Tail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (hw : BlocksCut.wordsOf p2.names `barrier_signal = 0)
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgs C N r tx).worker σ (genLib plan C N r tx) = .ok f) :
    ((genArgs C N r tx).agentProgram (genLib plan C N r tx)).next (.ok p2) σ =
      (p2.cutAfter (genArgs C N r tx).worker (genArgs C N r tx).signalRegion f).toOption.getD
        .finish ∧
    Cursor.Chain (genArgs C N r tx).worker (genArgs C N r tx).signalRegion
      ((if tx < N then [tx] else []).map fun d =>
        ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩)
      (p2.cutAfter (genArgs C N r tx).worker (genArgs C N r tx).signalRegion f) fun res =>
    ∃ k1, res = .ok (.emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1,
        .atomic .sys .release⟩, .noValue⟩ [] k1) ∧
    ∀ vs, ∃ p3, k1 vs = .ok p3 ∧ ∀ σ1, ∃ k2,
      ((genArgs C N r tx).agentProgram (genLib plan C N r tx)).next (.ok p3) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p4, k2 ws = .ok p4 ∧ ∀ σ2,
        ((genArgs C N r tx).agentProgram (genLib plan C N r tx)).next (.ok p4) σ2 = .finish := by
  have hag := genWorker_agent C N r tx
  have hfn := dd208_after_names _ _ ht hsig hpend σ hf
  have hrest : p2.rest = Cursor.rendezvousCall Bool.true `barrier_signal :: [] := by
    simp only [Cursor.rest, ht, hsig]; rfl
  have hk := Cursor.rendezvous_round (m := 1) (release := Bool.true)
    (ds := if tx < N then [tx] else []) (ctx := (genArgs C N r tx).worker)
    (layout := (genArgs C N r tx).signalRegion) (p := p2) (f := f) (ss := []) (view := barrierView N r)
    (extent := N) (stride := 1) (key := 0) (count := 128 * N) hterm hrest (hfn ▸ hv) rfl rfl rfl
    (by rw [hag]; rfl) (by rw [hag]; exact hr) (hfn ▸ hkey) (hfn ▸ hc) (hfn ▸ hph) (hfn ▸ hw)
    (by rw [hag]; rfl)
  refine ⟨by simp only [ScaleArgs.agentProgram, Cursor.program, hf, bind, Except.bind], ?_⟩
  have hL : ∀ x : List Emission, (if Bool.true = Bool.true then x else []) = x := fun _ => rfl
  have hR : (BlocksCut.Site.mk (barrierView N r) N 1 0 (128 * N) (2 * 1)
        (if tx < N then [tx] else [])).releases (genArgs C N r tx).worker.agent =
      ((if tx < N then [tx] else []).map fun d =>
        (⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩ : Emission)) := by
    simp only [BlocksCut.Site.releases, hag]; rfl
  rw [hL, hR] at hk
  refine Cursor.Chain.mono (fun res ⟨k1, h1, hk1⟩ => ⟨k1, ?_, fun vs => ?_⟩) hk
  · rw [h1, hag]; rfl
  obtain ⟨p3, hp3, hc3, ha3, h2⟩ := hk1 vs
  refine ⟨p3, hp3, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw2⟩ := h2 σ1
  refine ⟨k2, ?_, fun ws => ?_⟩
  · simp only [ScaleArgs.agentProgram, Cursor.program, after_lib_of_code_nil hc3, ha3, bind,
      Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p4, hp4, ht4, hsig4, -, -, hpend4, hterm4, -⟩ := hw2 ws
  refine ⟨p4, hp4, fun σ2 => ?_⟩
  have hcode : p4.code = [] := by simp [Cursor.code, ht4]
  have hrest4 : p4.rest = [] := by simp [Cursor.rest, ht4]
  simp only [ScaleArgs.agentProgram, Cursor.program, after_lib_of_code_nil hcode, bind, Except.bind]
  simp [Cursor.after, Cursor.effect, Cursor.localPrefix, hcode, hpend4, LocalWord.writeback,
    Exec.stmtsFx, Macro.anyNestedList, Cursor.cutAfter, hterm4, hrest4, Fx.seq, Fx.ok,
    Except.toOption]
  all_goals rfl

/-! ## The events against the hand model -/

/-- The `DD:208` arrival is the hand `.barrierArrive` event (`k24Next`): the counter of key `0`
is `notifyBarrierCounter`, with the same system-scope release. -/
theorem genK24_dd208_arrival_eq_hand :
    (Event.bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩) =
      .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := rfl

/-- The `DD:208` return of the generated launch has the exit mode of the hand's unrepaired
variant, not of the repaired one, and waits for `2 * (128 * N)` thread arrivals where the hand
waits for `1 * N` CTA arrivals (the shared `DD:201` key and the per-thread roster, DL-140). -/
theorem genK24_dd208_exit_eq_unrepaired (N : Nat) :
    (Event.wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain) =
        .wait notifyBarrierCounter .ge (2 * (128 * N)) unrepairedBarrierVariant.barrierExitMode ∧
      unrepairedBarrierVariant.barrierExitMode ≠ repairedNotifyVariant.barrierExitMode :=
  ⟨rfl, by decide⟩

/-! ## Axiom audit -/

#axiomsClean k24Body_eq
#axiomsClean genArgs_agent
#axiomsClean genArgs_valid
#axiomsClean genK24_program
#axiomsClean genK24_start
#axiomsClean genK24_start_prefix
#axiomsClean genK24_declare_after
#axiomsClean genWorker_agent
#axiomsClean after_lib_of_code_nil
#axiomsClean genK24_dd201
#axiomsClean invokeFx_names
#axiomsClean clears_names
#axiomsClean dd208_after_names
#axiomsClean genK24_dd208
#axiomsClean genK24_dd208_arrival_eq_hand
#axiomsClean genK24_dd208_exit_eq_unrepaired
#print axioms genK24_start
#print axioms genK24_dd201
#print axioms genK24_dd208

end VeriTile.Bench.DeepEP.GeneratedK24
