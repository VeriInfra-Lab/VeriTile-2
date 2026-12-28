import bench.tilelang.deepep_v1.GeneratedK22DrfTransfer

/-! # K22: completion transfer and the scope of footprint soundness (#2597)

UNSIGNED. For the pinned nine-CTA table the current `GenK22Correct` cannot hold.
`ImplementsAll` requires `SoundLaunch` even at PCs outside the reachable set. A one-store
cursor in the generated program can name another thread's local cell. The assignment succeeds
but is not confined to the agent. This is a counterexample at the launch interface, **not**
evidence of a cross-thread local write in the source.

On runs from the actual start we prove ready-segment footprint soundness, absence of pending
transfers and agreement on completion with the simulated hand run. As in the DRF transfer the
inputs are signed 32-bit top-k entries for 64 tokens, eight choices each, 32 experts and eight
ranks, with rank 0 represented and both barrier repairs. The result for values is on the hand
memory only. Every prefix extends to a terminal state which is either complete or faulted. Faults are
exactly failed segment evaluations. Full fault freedom and generated output values remain open.
The unwrapped counterexample is a finding about the candidate's universal quantifier, not a
model defect or a limit on a wrapper restricted to reachable states.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Correct

open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale

/-- The witness cell belongs to CTA 0, thread 1. -/
def otherCell : Addr := ⟨.local ⟨0, [0]⟩ 1, "other", 0⟩

/-- A single store, using neither barriers nor the K22 source program. -/
def writeOther : Scale.Cursor where
  names := [(`other, .region ⟨otherCell, [], .bool, Bool.false⟩)]
  fixed := [`other]
  floats := none
  todo := [.assign (.index `other []) (.boolean Bool.true)]

open private assign from VeriTile.TileLang.DSL.Expr in
/-- The whole-program counter type admits an unscoped frame. The checked effect writes a
cell in thread 1's local space, even when the program belongs to thread 0. -/
private theorem writeOther_run (a : ScaleArgs) (lib : Ops.Library) (σ : DistState) :
    ((Unroll.program a.worker a.signalRegion lib).segment (.ok writeOther)).run σ =
      some (σ.putCell otherCell (.of .bool Bool.true)) := by
  have he : (Exec.stmtsFx a.worker writeOther.todo lib).run (writeOther.frame σ) =
      .ok (writeOther.frame (σ.putCell otherCell (.of .bool Bool.true))) := by
    simp only [writeOther, Exec.stmtsFx, Exec.stmtFx, Exec.Fx.seq, Exec.stepFx, Expr.step,
      Expr.eval, assign, Expr.subscripts, bind, Except.bind, pure, Except.pure]
    rfl
  have haf : (writeOther.checkedEffect a.worker a.signalRegion lib).run (writeOther.frame σ) =
      .ok (writeOther.frame (σ.putCell otherCell (.of .bool Bool.true))) := by
    change ((Exec.stmtsFx a.worker writeOther.todo lib).run (writeOther.frame σ) >>= _) = _
    rw [he]
    rfl
  change ((Prod.fst <$> ((fun f => (f, writeOther.rest)) <$>
    (writeOther.checkedEffect a.worker a.signalRegion lib).run (writeOther.frame σ))).toOption.map
      (fun x => x.memory)) = _
  rw [haf]
  rfl

/-- The universal segment obligation fails on an arbitrary PC. The PC in this witness is
not asserted to be reachable from any kernel's start. -/
private theorem writeOther_not_confined (a : ScaleArgs)
    (ha : a.threadAgent = .thread ⟨0, [0]⟩ 0 0) (lib : Ops.Library) :
    ¬ ((Unroll.program a.worker a.signalRegion lib).segment (.ok writeOther)).FootprintSound := by
  intro h
  let σ := (DistState.single default).putCell otherCell (.of .bool Bool.false)
  obtain ⟨⟨b, hb⟩, -⟩ := h.confined _ _ (writeOther_run a lib σ)
  change σ.putCell otherCell (.of .bool Bool.true) = σ.setView a.worker.agent b at hb
  rw [ScaleArgs.worker_agent, ha] at hb
  have hc := congrArg (fun s : DistState => s.cell otherCell) hb
  change (σ.putCell otherCell (.of .bool Bool.true)).cell otherCell =
    (σ.setSubView (.thread ⟨0, [0]⟩ 0 0) b).cell otherCell at hc
  rw [DistState.cell_setSubView_of_not_visible _ _ _ _ (by decide), DistState.cell_putCell] at hc
  have hread := congrArg (fun v : VeriTile.Triton.MemCell => v.readAs .bool) hc
  simp [σ] at hread

open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams K22PC K22BarrierCfg)

/-- UNSIGNED. The very same PC has sound footprints on the participating owner thread.
This checks that changing the agent alone removes the witness. -/
theorem k22_owner_footprint (env : Dist.Launch Unit) (σ : DistState)
    (vals : List (Lean.Name × Int)) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    (((genLaunchC env σ k22WThreadsF vals cfg clearCfg).program (k22WArgsT 0 1).threadAgent).segment
      (.ok writeOther)).FootprintSound := by
  have ht : k22WThreadsF (k22WArgsT 0 1).threadAgent = some (k22WArgsT 0 1) :=
    k22WThreadsS_self rfl (by decide) (by decide)
  rw [genLaunchC_program ht]
  apply Unroll.program_sound_lib (Exec.contractsSoundAt_threadLibraryAt _ _)
    (k22Worker_allocsScoped _)
  intro p hp n r hr
  cases hp
  simp only [writeOther, List.mem_singleton, Prod.mk.injEq, Expr.Scalar.region.injEq] at hr
  obtain ⟨-, rfl⟩ := hr
  rw [ScaleArgs.worker_agent, k22WArgsT_agent]
  decide

/-- UNSIGNED. `SoundLaunch.footprints` is universal over PCs. At the participating thread 0
of CTA 0 it includes the cross-thread write, independently of K22's input and barrier settings. -/
theorem k22_table_not_sound (env : Dist.Launch Unit) (σ : DistState)
    (vals : List (Lean.Name × Int)) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    ¬ SoundLaunch (genLaunchC env σ k22WThreadsF vals cfg clearCfg) := by
  intro h
  have ht : k22WThreadsF (k22WArgsT 0 0).threadAgent = some (k22WArgsT 0 0) :=
    k22WThreadsS_self rfl (by decide) (by decide)
  have hf := h.footprints (k22WArgsT 0 0).threadAgent (.ok writeOther)
  rw [genLaunchC_program ht] at hf
  exact writeOther_not_confined _ (k22WArgsT_agent 0 0) _ hf

/-- UNSIGNED. The candidate for the barrier-inserted table requires `SoundLaunch` via
`ImplementsAll` and `Safe`, even without a top-level soundness conjunct. Neither a choice of
output maps nor an output proof can discharge the false universal footprint obligation. -/
theorem k22_table_not_correct (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit)
    (σ : DistState) (vals : List (Lean.Name × Int)) (φ : Addr → Addr)
    (ψ : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell) (σ₀ : DistState) :
    ¬ GenK22Correct L rank k22WCfg k22WClear env σ k22WThreadsF vals φ ψ σ₀ := by
  intro h
  have hI := (h Layout.dl85CompilerBarrier_satisfiable ⟨rfl⟩).2.2.2.2
  exact k22_table_not_sound _ _ _ _ _ hI.1.1

/-- UNSIGNED. A simulated pair never drops one PC before the other. In particular the hand
thread between barrier halves is still at a ready or waiting cursor. -/
theorem pc_done_iff {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {L : LayoutParams}
    {rank : Rank} {h : List Occurrence} {c : Cta} {tx : Nat}
    {gc : Option (Dist.Cursor (Except String Scale.Cursor))} {hc : Option (Dist.Cursor K22PC)}
    (hT : K22ThreadSim cfg clearCfg L rank h c tx gc hc) :
    gc = none ↔ hc = none := by
  rcases hT with ⟨rfl, rfl⟩ | ⟨bx, body, -, hcur, -⟩
  · simp
  cases hcur <;> simp
  rename_i hh
  rcases hh with rfl | ⟨_, _, rfl, -⟩ <;> simp

/-- UNSIGNED. Completion agrees on simulated pairs, including the generated-to-hand warp
renaming and the pending-transfer condition. This does not construct a completing schedule. -/
theorem complete_iff {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {L : LayoutParams}
    {rank : Rank} {initH : DistState} {s : Config (Except String Scale.Cursor)} {u : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH s u) :
    Complete s ↔ Complete u := by
  constructor
  · intro hs
    refine ⟨fun a => ?_, by simp [hR.pendU]⟩
    cases hp : u.pc a with
    | none => rfl
    | some x =>
      obtain ⟨c, tx, rfl⟩ := hR.pcDomH a (by rw [hp]; rfl)
      exact hp.symm.trans ((pc_done_iff (hR.pcSim c tx)).mp (hs.1 _))
  · intro hu
    refine ⟨fun a => ?_, by simp [hR.pendG]⟩
    cases hp : s.pc a with
    | none => rfl
    | some x =>
      obtain ⟨c, tx, rfl⟩ := hR.pcDomG a (by rw [hp]; rfl)
      exact hp.symm.trans ((pc_done_iff (hR.pcSim c tx)).mpr (hu.1 _))

/-- UNSIGNED. The actual phase count decides whether a well-formed barrier singleton can
fire. An unsatisfied return is a blocked group under the signed fault rule. -/
private theorem half_ok {P : Type} (l : Dist.Launch P) {s : Config P}
    (hp : s.pending = []) {c : Cta} {g tx n : Nat}
    {k : List (Option VeriTile.Triton.MemCell) → P}
    (hpc : s.pc (.thread c g tx) = some (.waiting
      ⟨.thread c g tx, SyncCut.half c 256 n, .noValue⟩ [] k)) :
    (∃ next, step l s (.agent (.thread c g tx)) next) ∨
      BlockedGroup l (.thread c g tx) s.toMachine
        [⟨.thread c g tx, SyncCut.half c 256 n, .noValue⟩] := by
  let old := Counter.value l.initialCount s.trace (SyncCut.phaseObject c 256)
  have hcount : s.count? l.initialCount (SyncCut.phaseObject c 256) = some old := rfl
  unfold SyncCut.half at hpc ⊢
  split at hpc <;> rename_i he
  · left
    exact ⟨_, .fire hpc (by simp [Agent.within])
      (.cons (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject])
        (by simp [Event.accesses, Bump.accesses, SyncCut.phaseObject])
        (by simp [PendingFence, hp])
        (.bump _ _ old (fun _ => hcount)) (.nil _))⟩
  · by_cases hen : Cmp.ge.holds old ((n / 2 + 1) * 256)
    · left
      exact ⟨_, .fire hpc (by simp [Agent.within])
        (.cons (by simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject])
          (by simp [Event.accesses, SyncCut.phaseObject]) (by simp [PendingFence, hp])
          (.wait _ _ _ _ _ old hcount hen) (.nil _))⟩
    · right
      rw [if_neg he]
      exact ⟨[], _, [], _, _, rfl, .nil _, by simp [Event.AccessibleBy, Event.accesses,
        SyncCut.phaseObject], by simp [Event.accesses, SyncCut.phaseObject],
        .inr ⟨_, _, _, _, old, rfl, rfl, hcount, hen⟩⟩

/-- UNSIGNED. The remaining fault surface of the simulation. A fault must be a stuck
non-error segment or a barrier half with wrong actor or payload. No pending delivery,
multi-emission group, refused cursor or ordinary blocked barrier can witness it. -/
theorem fault_cases {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {L : LayoutParams}
    {rank : Rank} {initH : DistState} {s : Config (Except String Scale.Cursor)} {u : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH s u)
    {l : Dist.Launch (Except String Scale.Cursor)} (hf : Fault l s) :
    ∃ bx tx, bx < L.numSMs ∧ tx < L.threads ∧
      let c := Layout.layoutCta rank bx
      let a := Agent.thread c (tx / 32) tx
      (¬ ∃ next, step l s (.agent a) next) ∧
      ((∃ p, s.pc a = some (.ready (.ok p))) ∨
       ∃ e k, s.pc a = some (.waiting e [] k) ∧
         e.event = SyncCut.half c 256 (seenOf s.history a) ∧
         (e.actor ≠ a ∨ e.data ≠ .noValue)) := by
  rcases hf with ⟨a, cur, hat, hstuck, hbad⟩ | ⟨o, hmem, -⟩
  · obtain ⟨c, tx, rfl⟩ := hR.pcDomG a (by rw [hat]; rfl)
    have hT := hR.pcSim c tx
    have hsome : (u.pc (.thread c 0 tx)).isSome := by
      cases hh : u.pc (.thread c 0 tx) with
      | some => rfl
      | none => rw [hat] at hT; cases (pc_done_iff hT).mpr hh
    obtain ⟨_, hru⟩ := hR.handRun
    obtain ⟨bx, rfl, hb, ht⟩ := k22Hand_pc_dom hru hsome
    refine ⟨bx, tx, hb, ht, hstuck, ?_⟩
    rw [hat] at hT
    rcases hT with ⟨h, -⟩ | ⟨bx', _, _, hcur, hseen⟩
    · cases h
    generalize u.pc _ = hc at hcur hseen
    cases cur with
    | ready pc =>
      cases pc with
      | error => cases hcur
      | ok p => exact .inl ⟨p, hat⟩
    | waiting e t k =>
      have hhalf : t = [] ∧ e.event = SyncCut.half (Layout.layoutCta rank bx) 256
          (seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) := by
        cases hcur with
        | atClearBarrier => exact ⟨rfl, (hseen.2.1 e k rfl rfl).2⟩
        | atBarrier _ e' _ hk _ _ => exact ⟨rfl, (hseen.2.2.2.1 e k e' hk rfl rfl).2⟩
      obtain ⟨rfl, he⟩ := hhalf
      refine .inr ⟨e, k, hat, he, ?_⟩
      by_contra! h
      obtain ⟨ha, hd⟩ := h
      cases e with
      | mk actor event data =>
        dsimp at ha hd he
        subst actor data event
        exact hbad ⟨by simp [Agent.within], (half_ok l hR.pendG hat).resolve_left hstuck⟩
  · simp [hR.pendG] at hmem

/-- UNSIGNED. For a run of the generated whole table at the K22 roster, every ready segment
has sound footprints and no transfer is pending. The matched hand run is complete exactly
when the generated one is, and on completion the **hand** memory satisfies the layout spec.
The premises are those of the pinned simulation. No value correspondence is assumed or proved. -/
theorem k22_run (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : GeneratedLayout.DL135StepScoped) {sched : Schedule}
    {s : Config (Except String Scale.Cursor)}
    (hrun : Run (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) sched s) :
    s.pending = [] ∧
    (∀ a p, s.pc a = some (.ready p) →
      (((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).program a).segment
        p).FootprintSound) ∧
    ∃ cs u, Run (Layout.k22Launch (k22WL tk) 0 {})
        ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) cs u ∧
      K22SimRel k22WCfg k22WClear (k22WL tk) 0 initH s u ∧
      (Complete s ↔ Complete u) ∧
      (Complete s → Layout.K22LayoutPost (k22WL tk) 0 initH u) := by
  have hR0 := k22WF_simRel_init tk (k22WEnvR env0) (k22WMemTk_numRanks tk) k22WCfg
    k22WClear hc initH (k22WMemTk tk)
  obtain ⟨cs, u, hru, hR, hreach⟩ := genK22C_sim_run_fwdR _ _ _ _ _ _ _ initH
    (k22WFR_localStepR_pinnedBWB tk hrng env0 initH hc hesc hDL) hR0 hrun
  refine ⟨hR.pendG, ?_, cs, u, hru, hR, complete_iff hR, ?_⟩
  · have hsc := k22Reach_scoped_ofDL135 hDL (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF
      k22WVals k22WCfg k22WClear (k22WL tk) 0 initH (k22WMemTk tk) (k22WThreadsS_wf _)
      (fun a _ => k22Worker_allocsScoped a)
      (k22WS_hsc00 _ _ (k22WMemTk_numRanks tk) _ _ _ hc) hreach
    exact fun _ _ hp => genK22C_segment_footprintSound _ _ _ _ _ hsc hp
  · intro hs
    exact (Layout.k22_implementsAll (k22WL tk) 0 {} Layout.dl85CompilerBarrier_satisfiable
      initH).2 cs u hru ((complete_iff hR).mp hs)

/-! ## Actual barrier groups -/

private def readyOK (cfg : K22BarrierCfg) (cc : Layout.K22ClearCfg)
    (l : Dist.Launch (Except String Scale.Cursor)) (a : Agent) (pc : Except String Scale.Cursor) :=
  k22WalkG cfg cc pc ∧
    ((∀ p, l.start a = some (.ok p) → Expr.Home l.symm a p.names) →
      ∀ p, pc = .ok p → Expr.Home l.symm a p.names)

private def cutOK (cfg : K22BarrierCfg) (cc : Layout.K22ClearCfg)
    (l : Dist.Launch (Except String Scale.Cursor)) (a : Agent) :
    Option (Dist.Cursor (Except String Scale.Cursor)) → Prop
  | none => True
  | some (.ready pc) => readyOK cfg cc l a pc
  | some (.waiting e t k) =>
    e.actor = a ∧ e.data = .noValue ∧ t = [] ∧ ∀ vs, readyOK cfg cc l a (k vs)

private theorem segment_cut (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Lean.Name × Int)}
    (cfg : K22BarrierCfg) (cc : Layout.K22ClearCfg)
    {a : Agent} {pc : Except String Scale.Cursor} {m m' : DistState}
    (hg : readyOK cfg cc (genLaunchC env σ threads vals cfg cc) a pc)
    (hr : (((genLaunchC env σ threads vals cfg cc).program a).segment pc).run m = some m') :
    cutOK cfg cc (genLaunchC env σ threads vals cfg cc) a (((genLaunchC env σ threads vals cfg cc).program a).next pc m).cursor := by
  by_cases hm : K22Matched threads a
  · obtain ⟨x, hx, rfl⟩ := hm
    cases pc with
    | error _ => rw [k22NF_seg_error hx] at hr; cases hr
    | ok p =>
      obtain ⟨hs, hn⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals)
        (cfg := cfg) (clearCfg := cc) hx (.inl (k22WalkG_noLoopHide cfg cc p hg.1))
      rw [hs] at hr
      rw [hn m]
      obtain ⟨_, f, rest, hp, hw, -, hcut⟩ := Nested.program_run_lib hr
      cases hp
      obtain ⟨ht, -, hsync⟩ := k22WalkSync_of_walkFacts threads cfg cc x hx p m f rest hg.1 hw
      have hrest : (Nested.resume p rest).rest = rest := by
        cases rest with
        | nil => rfl
        | cons _ _ => simp [Scale.Cursor.rest, Nested.resume, Nested.walk_rest_site_lib hw]
      have ht' : (Nested.resume p rest).terminal = none := ht
      unfold Scale.Cursor.cutAfter at hcut
      rw [ht', hrest] at hcut
      cases rest with
      | nil =>
        rw [← Except.ok.inj hcut]
        trivial
      | cons s ss =>
        obtain ⟨rfl, -, hG⟩ := hsync s ss rfl
        simp only at hcut
        rw [Scale.Cursor.resolveCut_syncThreads] at hcut
        obtain ⟨_, _, _, _, j, -, -, -, -, he⟩ := Scale.Cursor.resolveBlockBarrier_spec hcut
        rw [he, ScaleArgs.worker_agent]
        refine ⟨rfl, rfl, rfl, fun _ => ⟨hG j, ?_⟩⟩
        intro hstart q hq
        cases hq
        have hhome := hg.2 hstart p rfl
        rw [← ScaleArgs.worker_agent] at hhome ⊢
        rw [← Unroll.walk_eq_nested _ _ _ (.inl (k22WalkG_noLoopHide cfg cc p hg.1))] at hw
        have hf := (Unroll.walk_home
          (Exec.threadLibraryAt_contractsHome (genLaunchC env σ threads vals cfg cc).symm
            x.worker x.worker.mode x.worker.support x.worker.rounding k22Plan)
          (k22Worker_allocsScoped x) x.signalRegion p).keeps (p.frame m) f hhome
            (by simp only [Walk.fx, hw]; rfl)
        intro n r hmem
        simp only [Scale.Cursor.barrierNext, Scale.Cursor.start, List.mem_cons, Prod.mk.injEq,
          reduceCtorEq, and_false, false_or] at hmem
        exact hf n r hmem
  · rw [genLaunchC_segment_unmatched env σ threads cfg cc hm] at hr
    cases hr

private theorem run_cut (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Lean.Name × Int)}
    (cfg : K22BarrierCfg) (cc : Layout.K22ClearCfg) {m : DistState} {sched : Schedule}
    {s : Config (Except String Scale.Cursor)}
    (hr : Run (genLaunchC env σ threads vals cfg cc)
      ((genLaunchC env σ threads vals cfg cc).initial m) sched s)
    (a : Agent) : cutOK cfg cc (genLaunchC env σ threads vals cfg cc) a (s.pc a) := by
  let l := genLaunchC env σ threads vals cfg cc
  have inv : ∀ {x y : Config (Except String Scale.Cursor)} {cs}, Run l x cs y →
      cutOK cfg cc l a (x.pc a) → cutOK cfg cc l a (y.pc a) := by
    intro x y cs run
    induction run with
    | nil => exact id
    | cons st _ ih =>
      intro h
      apply ih
      cases st with
      | @segment b pc seg mem hat code _ _ hs =>
        subst seg
        by_cases hab : a = b
        · subst b; rw [hat] at h
          simp only [Function.update_self]
          exact segment_cut env σ threads cfg cc h hs
        · simpa only [Function.update_of_ne hab] using h
      | @fire b e t k _ vs hat _ _ =>
        by_cases hab : a = b
        · subst b; rw [hat] at h
          simp only [Function.update_self]
          exact h.2.2.2 vs
        · simpa only [Function.update_of_ne hab] using h
      | deliver => exact h
  have h0 : cutOK cfg cc l a ((l.initial m).pc a) := by
    simp only [Launch.initial]
    cases hstart : l.start a with
    | none => trivial
    | some pc =>
      refine ⟨(genK22C_startPhase env σ threads (vals := vals) cfg cc
        (c := Layout.layoutCta 0 0) (members := []) a pc hstart).1, ?_⟩
      rintro h p rfl
      exact h p hstart
  exact inv hr h0

/-- UNSIGNED. Every waiting cursor in an actual generated run is an owned singleton with
no payload. This uses the K22 walk and cut semantics, independently of the hand run. -/
theorem k22_waiting (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Lean.Name × Int)}
    (cfg : K22BarrierCfg) (cc : Layout.K22ClearCfg) {m : DistState} {sched : Schedule}
    {s : Config (Except String Scale.Cursor)}
    (hr : Run (genLaunchC env σ threads vals cfg cc)
      ((genLaunchC env σ threads vals cfg cc).initial m) sched s)
    {a e t k} (hp : s.pc a = some (.waiting e t k)) :
    e.actor = a ∧ e.data = .noValue ∧ t = [] := by
  have h := run_cut env σ threads cfg cc hr a
  rw [hp] at h
  exact ⟨h.1, h.2.1, h.2.2.1⟩

/-- UNSIGNED. Along a simulation chain starting at the actual generated launch, the
only possible faults are stuck non-error ready cursors. -/
theorem k22_fault_iff (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Lean.Name × Int)}
    (cfg : K22BarrierCfg) (cc : Layout.K22ClearCfg) {L : LayoutParams}
    {rank : Rank} {initH m : DistState} {u0 u : Config K22PC} {s : Config (Except String Scale.Cursor)}
    (hr : K22Reach env σ threads vals cfg cc L rank initH
      ((genLaunchC env σ threads vals cfg cc).initial m) u0 s u) :
    Fault (genLaunchC env σ threads vals cfg cc) s ↔
      ∃ bx tx, bx < L.numSMs ∧ tx < L.threads ∧
        let a := Agent.thread (Layout.layoutCta rank bx) (tx / 32) tx
        (∃ p, s.pc a = some (.ready (.ok p))) ∧
          ¬ ∃ y, step (genLaunchC env σ threads vals cfg cc) s (.agent a) y := by
  constructor
  · intro hf
    obtain ⟨bx, tx, hb, ht, hn, hc⟩ := fault_cases (simReach_rel hr) hf
    refine ⟨bx, tx, hb, ht, ?_, hn⟩
    rcases hc with h | ⟨e, k, hp, -, hbad⟩
    · exact h
    obtain ⟨ha, hd, -⟩ := k22_waiting env σ threads cfg cc (simReach_runs hr).1.choose_spec hp
    exact False.elim (hbad.elim (· ha) (· hd))
  · rintro ⟨bx, tx, -, -, ⟨p, hp⟩, hn⟩
    exact .inl ⟨_, _, hp, hn, trivial⟩

/-! ## Barrier progress on the nine-CTA launch -/

open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
  (k22WF_rosterAll k22W_phase k22_generated_drf)

private abbrev PC := Except String Scale.Cursor
private abbrev TK := Fin 64 → Fin 8 → Int
private noncomputable abbrev table (tk : TK) (env : Dist.Launch Unit) :=
  genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear

private abbrev chain (tk : TK) (env : Dist.Launch Unit) (initH : DistState)
    (s : Config PC) (u : Config K22PC) :=
  K22Reach (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
    (k22WL tk) 0 initH ((table tk env).initial (k22WMemTk tk))
    ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u

variable {tk : TK} {env : Dist.Launch Unit} {initH : DistState} {s : Config PC} {u : Config K22PC}

private theorem live (hr : chain tk env initH s u) {a : Agent} {cur : Dist.Cursor PC}
    (hp : s.pc a = some cur) :
    ∃ bx tx, bx < 9 ∧ tx < 256 ∧ a = .thread (Layout.layoutCta 0 bx) (tx / 32) tx := by
  have hR := simReach_rel hr
  obtain ⟨c, tx, rfl⟩ := hR.pcDomG a (by rw [hp]; rfl)
  have hu : (u.pc (.thread c 0 tx)).isSome := by
    apply Option.isSome_iff_ne_none.mpr
    intro h
    have := (pc_done_iff (hR.pcSim c tx)).mpr h
    rw [hp] at this; cases this
  obtain ⟨bx, rfl, hb, ht⟩ := k22Hand_pc_dom hR.handRun.choose_spec hu
  rw [k22WL_numSMs] at hb
  exact ⟨bx, tx, hb, ht, rfl⟩

private theorem waiting_half (hr : chain tk env initH s u) {bx tx e t k}
    (hp : s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.waiting e t k)) :
    let c := Layout.layoutCta 0 bx
    let a := Agent.thread c (tx / 32) tx
    let n := seenOf s.history a
    t = [] ∧ e = ⟨a, SyncCut.half c 256 n, .noValue⟩ ∧ n < 2 * k22J (k22WL tk) bx + 2 := by
  obtain ⟨ha, hd, rfl⟩ := k22_waiting _ _ _ _ _ (simReach_runs hr).1.choose_spec hp
  cases e with
  | mk actor event data =>
    dsimp at ha hd
    subst actor data
    have hT := (simReach_rel hr).pcSim (Layout.layoutCta 0 bx) tx
    rw [hp] at hT
    rcases hT with ⟨h, -⟩ | ⟨bx', body, hc, hcur, hseen⟩
    · cases h
    have hb : bx = bx' := by simpa [Layout.layoutCta] using hc
    subst bx'
    generalize u.pc _ = hu at hcur hseen
    dsimp
    cases hcur with
    | atClearBarrier =>
      obtain ⟨h, he⟩ := hseen.2.1 _ _ rfl rfl
      exact ⟨rfl, by rw [← he], by omega⟩
    | atBarrier _ _ _ _ _ _ =>
      obtain ⟨h, he⟩ := hseen.2.2.2.1 _ _ _ _ rfl rfl
      exact ⟨rfl, by rw [← he], by omega⟩

private theorem roster_sum_ge (m : Nat) (f : Agent → Nat) (xs : List Agent)
    (h : ∀ x ∈ xs, m ≤ f x) : m * xs.length ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.length_cons, Nat.mul_succ, List.map_cons, List.sum_cons, Nat.add_comm]
    exact Nat.add_le_add (h x List.mem_cons_self) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

open private k22_value_eq_sum from bench.tilelang.deepep_v1.GeneratedK22Drf in
private theorem wait_threshold (hr : chain tk env initH s u) (hc : LoweredAllocs k22WCfg)
    {bx n : Nat} (hb : bx < 9) (hn : n < 2 * k22J (k22WL tk) bx + 2) (ho : n % 2 ≠ 0)
    (hmin : ∀ a, s.pc a ≠ none → n ≤ seenOf s.history a) :
    (n / 2 + 1) * 256 ≤ Counter.value (table tk env).initialCount s.trace
      (k22Phase (Layout.layoutCta 0 bx)) := by
  let c := Layout.layoutCta 0 bx
  have hph : K22PhaseProgram s.trace c (k22RosterOf c) := (k22W_phase tk env initH hr bx).1
  obtain ⟨-, hlen, hnd, -⟩ := k22WF_rosterAll env bx
  have adds : ∀ z ∈ s.trace, ∀ b, z.2.bump? = some b → b.counter = k22Phase c →
      z.1 ∈ k22RosterOf c ∧ b.op = .add ∧ b.amount = 1 := by
    intro z hz b hz' hc'
    obtain ⟨hm, hh⟩ := hph.bump hz hz' hc'
    rw [hh] at hz'; cases hz'
    exact ⟨hm, rfl, rfl⟩
  rw [k22_value_eq_sum hnd adds]
  apply le_trans _ (Nat.le_add_left _ _)
  rw [← hlen]
  apply roster_sum_ge
  intro a ha
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp ha
  have hm : K22Matched k22WThreadsF (.thread (Layout.layoutCta 0 bx) (t / 32) t) :=
    k22WThreadsS_matched.mpr ⟨rfl, hb, List.mem_range.mp ht⟩
  have hseen : n ≤ seenOf s.history (.thread c (t / 32) t) := by
    by_cases h : s.pc (.thread c (t / 32) t) = none
    · exact hn.le.trans (k22_noEarlyFinish tk env initH hc hr hm h)
    · exact hmin _ h
  have heq := genK22C_seen_eq_phaseCountR _ _ _ _ _ _ _ _ hr hph (t / 32) t s.history.length
  rw [List.take_length] at heq
  rw [heq] at hseen
  rw [hph.arrivals]
  change n ≤ phaseCount s.trace c (.thread c (t / 32) t) at hseen
  change n / 2 + 1 ≤ (phaseCount s.trace c (.thread c (t / 32) t) + 1) / 2
  omega

/-- A minimally advanced waiting thread can always fire. In a return phase, each member
of its CTA has already contributed the corresponding arrival, including finished members. -/
private theorem waiting_step (hr : chain tk env initH s u) (hc : LoweredAllocs k22WCfg)
    {a : Agent} {e t k} (hp : s.pc a = some (.waiting e t k))
    (hmin : ∀ b, s.pc b ≠ none → seenOf s.history a ≤ seenOf s.history b) :
    ∃ y, step (table tk env) s (.agent a) y := by
  obtain ⟨bx, tx, hb, ht, rfl⟩ := live hr hp
  obtain ⟨rfl, rfl, hn⟩ := waiting_half hr hp
  let c := Layout.layoutCta 0 bx
  let old := Counter.value (table tk env).initialCount s.trace (SyncCut.phaseObject c 256)
  have hcount : s.count? (table tk env).initialCount (SyncCut.phaseObject c 256) = some old := rfl
  have hpend := (simReach_rel hr).pendG
  unfold SyncCut.half at hp
  split at hp <;> rename_i he
  · exact ⟨_, .fire hp (by simp [Agent.within])
      (.cons (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject])
        (by simp [Event.accesses, Bump.accesses, SyncCut.phaseObject])
        (by simp [PendingFence, hpend])
        (.bump _ _ old (fun _ => hcount)) (.nil _))⟩
  · exact ⟨_, .fire hp (by simp [Agent.within])
      (.cons (by simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject])
        (by simp [Event.accesses, SyncCut.phaseObject]) (by simp [PendingFence, hpend])
        (.wait _ _ _ _ _ old hcount (wait_threshold hr hc hb hn he hmin)) (.nil _))⟩

private theorem ready_bound (hr : chain tk env initH s u)
    {a : Agent} {pc} (hp : s.pc a = some (.ready pc)) : seenOf s.history a ≤ 4 := by
  obtain ⟨c, t, rfl⟩ := (simReach_rel hr).pcDomG _ (by rw [hp]; rfl)
  have hT := (simReach_rel hr).pcSim c t
  rw [hp] at hT
  rcases hT with ⟨h, -⟩ | ⟨bx, body, -, hcur, hseen⟩
  · cases h
  have hj : k22J (k22WL tk) bx ≤ 1 := by unfold k22J; split <;> decide
  generalize u.pc _ = hu at hcur hseen
  cases hcur with
  | start p _ =>
    have := hseen.2.2.2.2.2.2.2.2.1 p rfl rfl
    omega
  | betweenHalves p _ _ _ _ _ _ _ hh =>
    have := hseen.2.2.1 p rfl hh
    omega
  | afterExpBarrier p _ _ _ | afterBarrier p _ =>
    have := hseen.2.2.2.2.1 p rfl rfl
    omega

/-- Count a ready segment and a fire separately. A live thread has at most four
barrier halves and one final segment. -/
private def remaining (x : Config PC) (a : Agent) : Nat :=
  match x.pc a with
  | none => 0
  | some (.ready _) => 9 - 2 * seenOf x.history a
  | some (.waiting ..) => 8 - 2 * seenOf x.history a

private def agents : List Agent :=
  (List.range 9).flatMap fun b => k22RosterOf (Layout.layoutCta 0 b)

private def budget (x : Config PC) : Nat := (agents.map (remaining x)).sum

private theorem sum_decrease (xs : List Agent) {f g : Agent → Nat} {a : Agent}
    (ha : a ∈ xs) (hlt : f a < g a) (heq : ∀ b, b ≠ a → f b = g b) :
    (xs.map f).sum < (xs.map g).sum := by
  have mono : ∀ ys : List Agent, (ys.map f).sum ≤ (ys.map g).sum := by
    intro ys
    induction ys with
    | nil => exact le_rfl
    | cons b ys ih =>
      rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
      exact Nat.add_le_add (if h : b = a then h ▸ hlt.le else (heq b h).le) ih
  induction xs with
  | nil => cases ha
  | cons b xs ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
    by_cases h : b = a
    · subst b; exact Nat.add_lt_add_of_lt_of_le hlt (mono xs)
    · rw [heq b h]
      exact Nat.add_lt_add_left (ih ((List.mem_cons.mp ha).resolve_left (Ne.symm h))) _

private theorem budget_step (hr : chain tk env initH s u) {y : Config PC} {ch}
    (st : step (table tk env) s ch y) : budget y < budget s := by
  cases ch with
  | delivery _ =>
    cases st with
    | deliver ho => rw [(simReach_rel hr).pendG] at ho; simp at ho
  | agent a =>
    apply sum_decrease (a := a)
    · have hsome : ∃ cur, s.pc a = some cur := by
        cases st with
        | segment hp | fire hp => exact ⟨_, hp⟩
      obtain ⟨_, hp⟩ := hsome
      obtain ⟨bx, tx, hb, ht, rfl⟩ := live hr hp
      exact List.mem_flatMap.mpr ⟨bx, List.mem_range.mpr hb,
        List.mem_map.mpr ⟨tx, List.mem_range.mpr ht, rfl⟩⟩
    · have st' := st
      cases st with
      | @segment _ pc seg mem hp =>
        have hb := ready_bound hr hp
        simp only [remaining, Function.update_self, hp, seenOf_seg]
        cases (table tk env).program a |>.next pc s.mem <;> simp only [Next.cursor] <;> omega
      | @fire _ e t k fin vs hp =>
        have hlt := k22_step_fire_seen st' hp
        obtain ⟨bx, tx, _, _, rfl⟩ := live hr hp
        have hn := (waiting_half hr hp).2.2
        have hj : k22J (k22WL tk) bx ≤ 1 := by unfold k22J; split <;> decide
        dsimp only at hlt hn
        simp only [remaining, Function.update_self, hp]
        omega
    · intro b hba
      obtain ⟨h1, h2⟩ := k22NF_step_other _ _ _ _ _ _ _ _ (simReach_rel hr) st
        (A := b) (by simp [Ne.symm hba])
      unfold remaining
      rw [h1, h2]

private theorem terminal (hr : chain tk env initH s u) (hc : LoweredAllocs k22WCfg)
    (hstop : ∀ ch y, ¬ step (table tk env) s ch y) :
    Complete s ∨ Fault (table tk env) s := by
  classical
  by_cases hdone : ∀ a, s.pc a = none
  · exact .inl ⟨hdone, by simp [(simReach_rel hr).pendG]⟩
  let Q : Nat → Prop := fun n => ∃ a, s.pc a ≠ none ∧ seenOf s.history a = n
  have hex : ∃ n, Q n := by
    obtain ⟨a, ha⟩ := not_forall.mp hdone
    exact ⟨_, a, ha, rfl⟩
  obtain ⟨a, ha, he⟩ := Nat.find_spec hex
  have hmin : ∀ b, s.pc b ≠ none → seenOf s.history a ≤ seenOf s.history b :=
    fun b hb => he.symm ▸ Nat.find_min' hex ⟨b, hb, rfl⟩
  cases hp : s.pc a with
  | none => exact absurd hp ha
  | some cur =>
    cases cur with
    | ready pc => exact .inr (.inl ⟨_, _, hp, fun ⟨_, st⟩ => hstop _ _ st, trivial⟩)
    | waiting e t k =>
      obtain ⟨_, st⟩ := waiting_step hr hc hp hmin
      exact False.elim (hstop _ _ st)

private theorem run_chain (tk : TK)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) (hc : LoweredAllocs k22WCfg)
    (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped) {sched : Schedule}
    (hrun : Run (table tk env) ((table tk env).initial (k22WMemTk tk)) sched s) :
    ∃ u, chain tk env initH s u := by
  have hR0 := k22WF_simRel_init tk (k22WEnvR env) (k22WMemTk_numRanks tk) k22WCfg
    k22WClear hc initH (k22WMemTk tk)
  obtain ⟨_, u, _, _, hr⟩ := genK22C_sim_run_fwdR _ _ _ _ _ _ _ initH
    (k22WFR_localStepR_pinnedBWB tk hrng env initH hc hesc hDL) hR0 hrun
  exact ⟨u, hr⟩

/-- UNSIGNED. Every prefix extends to a terminal configuration. At that endpoint either
all threads have finished or a ready segment is stuck. Waiting alone cannot deadlock K22. -/
theorem k22_terminal_extension (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) (hc : LoweredAllocs k22WCfg)
    (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped) {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (hrun : Run (genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      ((genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) sched f) :
    let l := genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
    ∃ rest g, Run l f rest g ∧ (∀ ch y, ¬ step l g ch y) ∧
      ¬ DataRace l g.history ∧ (Complete g ∨ Fault l g) := by
  classical
  let Q : Nat → Prop := fun n => ∃ rest g, Run (table tk env) f rest g ∧ budget g = n
  have hex : ∃ n, Q n := ⟨_, [], f, .nil _, rfl⟩
  obtain ⟨rest, g, hrest, he⟩ := Nat.find_spec hex
  have hfull := run_append' hrun hrest
  obtain ⟨u, hr⟩ := run_chain tk hrng env initH hc hesc hDL hfull
  have hstop : ∀ ch y, ¬ step (table tk env) g ch y := by
    intro ch y st
    have hle := Nat.find_min' hex (m := budget y) ⟨_, _, k22_run_snoc hrest st, rfl⟩
    exact (budget_step hr st).not_ge (Nat.le_trans he.le hle)
  exact ⟨rest, g, hrest, hstop, k22_generated_drf tk hrng env initH hc hesc hDL _ _ hfull,
    terminal hr hc hstop⟩

/-! ## Segment accessibility and the remaining execution checks -/

private theorem start_home (tk : TK) (env : Dist.Launch Unit) (a : Agent) (p : Scale.Cursor)
    (hp : (table tk env).start a = some (.ok p)) : Expr.Home (table tk env).symm a p.names := by
  rcases genLaunchC_start_cases _ _ _ _ _ hp with ⟨_, h⟩ | ⟨x, f, tx, hx, ha, hf, he⟩
  · cases h
  cases he
  rw [ha] at hx
  obtain ⟨bx, t, _, _, _, rfl⟩ := k22WThreadsS_eq hx
  rw [k22WDims_eq] at hf
  apply Expr.home_of_homeB
  change Expr.homeB _ _ f.names = Bool.true
  rw [(k22WT_frame hf).1, ha, k22WArgsT_agent]
  rfl

private theorem no_inflight (hr : chain tk env initH s u) (q : Addr) : ¬ InFlight s.trace q := by
  rintro ⟨tf, htf, -⟩
  have hz : s.trace.countP (fun x => x.2 = .initiate tf) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp
    obtain ⟨o, ho, hox⟩ := List.mem_filterMap.mp hx
    cases o with
    | segment => cases hox
    | delivered => cases hox; simp
    | issued a e =>
      cases hox
      obtain ⟨w, hw⟩ := List.mem_iff_getElem?.1 ho
      obtain ⟨-, _, _, _, -, he⟩ :=
        genK22C_issued_halfR _ _ _ _ _ _ _ _ hr (by simp [Launch.initial]) hw
      exact fun h => half_not_initiate (he.symm.trans h)
  simp [Transfer.pending, hz] at htf

private theorem ready_step (hr : chain tk env initH s u) {a : Agent} {p : Scale.Cursor}
    (hp : s.pc a = some (.ready (.ok p))) {mem}
    (hs : (((table tk env).program a).segment (.ok p)).run s.mem = some mem) :
    ∃ y, step (table tk env) s (.agent a) y := by
  obtain ⟨bx, tx, hb, ht, rfl⟩ := live hr hp
  obtain ⟨x, hx, ha⟩ := (k22WThreadsS_matched (S := fun _ => Bool.true)).mpr ⟨rfl, hb, ht⟩
  rw [← ha] at hp hs ⊢
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec x.threadAgent
  rw [hp] at h
  have hhome := h.2 (start_home tk env _) p rfl
  rw [← ScaleArgs.worker_agent] at hhome
  refine ⟨_, .segment hp rfl ?_ ?_ hs⟩
  · rw [genLaunchC_program hx]
    exact ScaleArgs.worker_agent _
  · intro q hq
    refine ⟨?_, no_inflight hr q⟩
    rw [genLaunchC_program hx] at hq
    rw [← ScaleArgs.worker_agent]
    exact Unroll.program_segment_home (Exec.threadLibraryAt_contractsHome _ _ _ _ _ _)
      (k22Worker_allocsScoped _) _ _ hhome _ q hq

/-- UNSIGNED. On the pinned launch, an actual fault is exactly a failed segment evaluation.
The generated cut preserves accessible names and no initiation can occur. -/
theorem k22_fault_segment (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) (hc : LoweredAllocs k22WCfg)
    (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped) {sched : Schedule}
    {f : Config (Except String Scale.Cursor)}
    (hrun : Run (genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      ((genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) sched f) :
    let l := genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
    Fault l f ↔ ∃ a p, f.pc a = some (.ready (.ok p)) ∧
      ((l.program a).segment (.ok p)).run f.mem = none := by
  obtain ⟨u, hr⟩ := run_chain tk hrng env initH hc hesc hDL hrun
  constructor
  · intro hf
    obtain ⟨_, _, _, _, ⟨p, hp⟩, hn⟩ := (k22_fault_iff _ _ _ _ _ hr).mp hf
    refine ⟨_, p, hp, ?_⟩
    by_contra h
    obtain ⟨mem, hs⟩ := Option.ne_none_iff_exists'.mp h
    exact hn (ready_step hr hp hs)
  · rintro ⟨a, p, hp, hs⟩
    refine .inl ⟨_, _, hp, ?_, trivial⟩
    rintro ⟨_, st⟩
    cases st with
    | segment hat hcode _ _ hrun' =>
      rw [hp] at hat; cases hat
      rw [hcode, hs] at hrun'
      cases hrun'
    | fire hat => rw [hp] at hat; cases hat

private theorem mid_step (hr : chain tk env initH s u) {bx tx k : Nat} {p : Scale.Cursor}
    (hp : s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hm : K22Matched k22WThreadsF (.thread (Layout.layoutCta 0 bx) (tx / 32) tx))
    (hc : p.code = []) (hpend : p.pending = none) (ht : p.terminal = none)
    {ss} (hrest : p.rest = Scale.Cursor.syncThreads :: ss)
    (hn : SyncCut.threadsOf p.names = .ok 256) (hk : SyncCut.phaseOf p.names = .ok k)
    (ho : k % 2 = 1) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)) y := by
  obtain ⟨x, hx, ha⟩ := hm
  refine ready_step hr hp (mem := s.mem) ?_
  rw [← ha, (genLaunchC_program_nested hx (.inr (by rw [hc]; rfl))).1]
  obtain ⟨_, hcut, -⟩ := GeneratedLayout.Cursor.cut_mid_resume
    (layout := x.signalRegion) ((ScaleArgs.worker_agent x).trans ha) ht hrest hn hk ho s.mem
  simp only [Scale.Cursor.frame] at hcut
  have hl : p.localPrefix = .ok [] := by simp [Scale.Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Nested.program, Nested.walk, hc, Macro.anyNestedList, Nested.flat, Walk.fx, Exec.Fx.segment,
    Scale.Cursor.checkedEffect, Scale.Cursor.effect, hl, hpend, LocalWord.writeback, Exec.Fx.seq,
    Exec.Fx.ok, Exec.Fx.cond, Exec.stmtsFx, Scale.Cursor.frame, hcut, bind, Except.bind, Functor.map, Except.map,
    Except.toOption]

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Correct
