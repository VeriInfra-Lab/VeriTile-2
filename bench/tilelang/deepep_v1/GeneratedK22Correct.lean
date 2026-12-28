import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Scale.StepScoped
import bench.tilelang.deepep_v1.GeneratedK22DrfTransfer
import bench.tilelang.deepep_v1.GeneratedK22WrapperRank

/-! # K22: completion transfer and the scope of footprint soundness (#2597)

UNSIGNED. For the pinned nine-CTA table the current `GenK22Correct` cannot hold.
`ImplementsAll` requires `SoundLaunch` even at PCs outside the reachable set. A one-store
cursor in the generated program can name another thread's local cell. The assignment succeeds
but is not confined to the agent. This candidate finding concerns the launch interface alone.
It provides no evidence of a cross-thread local write in the source.

On runs from the actual start we prove ready-segment footprint soundness, absence of pending
transfers and agreement on completion with the simulated hand run. As in the DRF transfer the
inputs are signed 32-bit top-k entries for 64 tokens, eight choices each, 32 experts and eight
ranks, with rank 0 represented and both barrier repairs. The result for values is on the hand
memory only. Every prefix extends to a race-free complete run. We prove fault freedom by running each
reachable segment and checking the generated barriers. Output correspondence remains open.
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
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams K22PC K22BarrierCfg k22StartPC)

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

/-- UNSIGNED candidate finding. `SoundLaunch.footprints` is universal over PCs. At the participating thread 0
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
      ∀ p, pc = .ok p → Expr.Home l.symm a p.names) ∧
    (∀ p q, pc = .ok p → l.start a = some (.ok q) → ∀ n,
      (n == SyncCut.phaseName) = Bool.false →
      (∀ tx, n ∉ Macro.rebindsList (k22LowBody cfg cc tx)) →
      p.names.lookup n = q.names.lookup n)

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
        refine ⟨rfl, rfl, rfl, fun _ => ⟨hG j, ?_, ?_⟩⟩
        · intro hstart q hq
          cases hq
          have hhome := hg.2.1 hstart p rfl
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
        · intro p' q hp' hq n hn hfree
          cases hp'
          have hnr : n ∉ Macro.rebindsList p.todo := by
            obtain ⟨-, -, tx, hs⟩ := hg.1
            rcases hs with heq | ⟨hl, -⟩
            · rw [heq]; exact hfree tx
            · have h0 : Leaves (k22LowBody cfg cc tx) ((k22LowBody cfg cc tx).drop 1) :=
                .drop (.refl _)
              exact fun h => hfree tx ((h0.trans hl).rebindsList _ h)
          simp only [Scale.Cursor.barrierNext, Scale.Cursor.start, lookup_cons_ne hn]
          exact (Nested.walk_lookup hw hnr).trans (hg.2.2 p q rfl hq n hn hfree)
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
        (c := Layout.layoutCta 0 0) (members := []) a pc hstart).1, ?_, ?_⟩
      · rintro h p rfl
        exact h p hstart
      · rintro p q rfl hq _ _ _
        cases hstart.symm.trans hq
        rfl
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
  have hhome := h.2.1 (start_home tk env _) p rfl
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

/-! ## Execution before the last barrier -/

open Lean VeriTile.TileLang.Exec

private theorem topk_stable (hr : chain tk env initH s u) (o : Nat) :
    s.mem.cell ⟨.global 0, "topk_idx", o⟩ = (k22WMemTk tk).cell ⟨.global 0, "topk_idx", o⟩ :=
  run_cell_keep (simReach_runs hr).1.choose_spec
    (genK22C_topkG_start _ _ _ _ _ (k22WThreadsF_tensorsAvoid_topk o))
    (genK22C_cellKeepCut _ _ _ _ _ (k22WalkSync_topkG _ _ _ rfl)
      (k22WalkKeeps_topkG _ _ _ rfl) (fun q hq => k22WalkG_noLoopHide _ _ q hq.1))

private theorem walk_step (hr : chain tk env initH s u) {a : ScaleArgs}
    (ha : k22WThreadsF a.threadAgent = some a) {p : Scale.Cursor}
    (hp : s.pc a.threadAgent = some (.ready (.ok p))) {f : Expr.Frame} {r}
    (hw : (Nested.walk a.worker a.signalRegion p
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok (f, r)) :
    ∃ y, step (table tk env) s (.agent a.threadAgent) y := by
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec a.threadAgent
  rw [hp] at h
  refine ready_step hr hp (mem := f.memory) ?_
  rw [(genLaunchC_program_nested ha (.inl (k22WalkG_noLoopHide _ _ p h.1))).1]
  change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run
    (p.frame s.mem)).toOption.map (·.memory) = _
  rw [hw]
  rfl

private theorem start_step (hr : chain tk env initH s u)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped)
    {bx tx : Nat} {p : Scale.Cursor}
    (hp : s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (k22StartPC (k22WL tk) bx tx)))
    (hfirst : bx < (k22WL tk).smBegin ∨
      seenOf s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = 0) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)) y := by
  obtain ⟨hb, ht⟩ := k22Hand_range (simReach_rel hr).handRun.choose_spec (by rw [hu]; rfl)
  rw [k22WL_numSMs] at hb
  have htx : tx < 256 := ht
  obtain ⟨a, hth, ha⟩ := (k22WThreadsS_matched (S := fun _ => Bool.true)).mpr ⟨rfl, hb, htx⟩
  obtain ⟨hstartE, hstartR⟩ := k22WS_startTables tk (fun _ => Bool.true) (k22WEnvR env)
    (k22WMemTk_numRanks tk) (k22WMemTk tk) k22WCfg k22WClear hc
  have h0 := (k22Reach_start_eq hr hp hu hfirst).symm.trans hp
  rw [← ha] at h0
  have hag := (ScaleArgs.worker_agent a).trans ha
  rcases Nat.lt_or_ge bx (k22WL tk).smBegin with hsm | hsm
  · obtain ⟨f0, hf0, _, _, _, _, _, _, _, _, _, _, _, _, hph, -⟩ := hstartE hsm hth ha
    have hn : p.names.lookup SyncCut.phaseName = none := by
      cases hf0.symm.trans h0
      exact hph
    obtain ⟨h256, hB, hEPS, -, hS, -⟩ := k22WF_expPairPrems tk hrng env initH
      (u0 := (Layout.k22Launch (k22WL tk) 0 {}).initial initH) hc hesc hDL
    obtain ⟨x, q, ne, hx, -, hagt, ht', he, hctx, hkc, _, htodo, hsig, hpend, hf, hbx, heps,
      hne, hth256, hnt, hfi, hfj, htopk, _, hNE, hb', hner, hexp⟩ := hS hr hsm hp hu
    cases he
    have hterm : p.terminal = none := by
      have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec
        (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)
      rw [hp] at h
      exact h.1.1
    obtain ⟨hcta, -⟩ := k22Worker_of_agent hagt
    have hag' : x.worker.agent = .thread x.worker.cta (tx / 32) tx := by
      rw [ScaleArgs.worker_agent, hagt, hcta]
    obtain ⟨g1, h1, g2, h2, -⟩ := genK22_expertSeg_handCounts k22WCfg k22WClear (k22WL tk) 0 bx tx
      (tx / 32) x.worker ht' hctx hkc hag' (k22Worker_tid x) (k22Worker_storage_ne x)
      (k22Worker_storage_exp x).1 (k22Worker_storage_exp x).2 _ hf hbx heps hne hth256 hnt hfi hfj
      htopk h256 hB hEPS hNE hb' hner
    obtain ⟨g1', h1', hb1, he1, hth1, hph1, -⟩ := genK22_lowHead8_ok k22WCfg k22WClear
      ht' x.worker hctx hkc hag' (k22Worker_tid x) (k22Worker_storage_ne x) _
      hf hbx heps hne ⟨by omega, hb'⟩ hner
    cases h1.symm.trans h1'
    have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
      rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
    obtain ⟨hn2, -, -⟩ := dl95C_take1_fields k22WCfg k22WClear x.worker _ h2
    have hthr : SyncCut.threadsOf g2.names = .ok 256 := by rw [hn2]; exact hth1
    have hk0 : SyncCut.phaseOf g2.names = .ok 0 := by
      rw [hn2, hph1]
      show SyncCut.phaseOf p.names = _
      simp [SyncCut.phaseOf, hn]
    rw [← hagt] at hp ⊢
    exact walk_step hr hx hp (genK22C_expertBarrier_walkRun k22WCfg k22WClear ⟨rfl⟩ rfl rfl
      x.worker x.signalRegion p htodo hsig hpend hterm hag' s.mem h1 hg1 h2 hthr hk0)
  · obtain ⟨f0, hp0, σ1, args, ne, nr, hf0, hbs, hfc, hlc, -, hctx, hcta, -, -, hf, hph, hbx,
      hne, hnr, hb31, hner, hnrr, hrb, hrank⟩ := hstartR hsm hth ha
    cases hp0.symm.trans h0
    have hk : K22Consts a.consts := k22Consts_of_captures k22WCfg args (hlc _ a hth)
    obtain ⟨heps, hrps, hne', hnr', -⟩ := k22Frame_of_captures_dyn hf0 hbs hfc hk
    have hag' : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hcta]; exact hag
    have hst2 : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx := by
      show (`rank_begin_idx : Name).toString (escape := Bool.false) ≠
        (`rank_end_idx : Name).toString (escape := Bool.false)
      decide
    obtain ⟨g1, g2, g3, h1, hg1, h2, hg2, h3, hn, hk0⟩ := genK22C_headRuns_of_frame
      k22WCfg k22WClear ⟨rfl⟩ bx tx (tx / 32) a.worker htx hctx (by rw [k22Worker_consts]; exact hk)
      hag' (k22Worker_tid a) (k22Worker_storage_ne a) hst2
      ((Scale.Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) hf hph hbx heps
      (hne' hne) hrps (hnr' hnr) hb31 hner hnrr hrb hrank
    rw [← ha] at hp ⊢
    exact walk_step hr hth hp (genK22C_clearBarrier_walkRun k22WCfg k22WClear ⟨rfl⟩ rfl rfl
      a.worker a.signalRegion _ rfl rfl rfl rfl hag s.mem h1 hg1 h2 hg2 h3 hn hk0)

private theorem output_dtype (hr : chain tk env initH s u) (hc : LoweredAllocs k22WCfg)
    {bx tx : Nat} {p : Scale.Cursor}
    (hp : s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)))
    {n : Name} (hn : n = `num_tokens_per_expert ∨ n = `num_tokens_per_rank) {r : Expr.Region}
    (hl : p.names.lookup n = some (.region r)) : r.dtype = .int ∧ r.int64 = Bool.false := by
  obtain ⟨b, t, hb, ht, he⟩ := live hr hp
  simp [Layout.layoutCta] at he
  obtain ⟨rfl, _, rfl⟩ := he
  have hs := genLaunchC_start_lowered (k22WEnvR env) (k22WMemTk tk) k22WThreadsF
    (vals := k22WVals) k22WCfg k22WClear hc (k22WThreadsS_self rfl hb ht)
    (evalQueryNat_tx (k22WArgsT bx tx) rfl rfl ht)
  obtain ⟨f0, hf0⟩ := k22WT_frame_ok hb ht (k22WMemTk_numRanks tk)
  rw [k22WDims_eq, hf0, k22WArgsT_agent] at hs
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec
    (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)
  rw [hp] at h
  have heq := h.2.2 p _ rfl hs n (by rcases hn with rfl | rfl <;> decide)
    (by intro t; rw [k22Low_rebinds]; rcases hn with rfl | rfl <;> decide +kernel)
  rw [heq] at hl
  change f0.names.lookup n = _ at hl
  rw [(k22WT_frame hf0).1] at hl
  rcases hn with rfl | rfl
  · change some (Expr.Scalar.region ⟨⟨.global 0, "num_tokens_per_expert", 0⟩,
      Expr.denseAxes [32], .int, Bool.false⟩) = _ at hl
    cases hl; exact ⟨rfl, rfl⟩
  · change some (Expr.Scalar.region ⟨⟨.global 0, "num_tokens_per_rank", 0⟩,
      Expr.denseAxes [8], .int, Bool.false⟩) = _ at hl
    cases hl; exact ⟨rfl, rfl⟩

/-! ## Reduction on expert CTAs

The loop and final store below adapt the sibling #2597 negative example's execution
proof (2cf1363aa, GeneratedK22Refute.lean) to the barrier-inserted launch. -/

open private assign lookupView narrow from VeriTile.TileLang.DSL.Expr in
private theorem store1 {f : Expr.Frame} {n : Name} {x y : Value} {r : Expr.Region} {N a : Nat}
    {v : Int} (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [N])
    (hd : r.dtype = .int) (h64 : r.int64 = Bool.false) (hx : Expr.eval f x = .ok (.integer a))
    (ha : a < N) (hy : Expr.eval f y = .ok (.integer v)) (hv : -2^31 ≤ v ∧ v < 2^31) :
    ∃ g, Expr.step f (.assign (.index n [.atIndex x]) y) = .ok g ∧
      g.memory = f.memory.putCell (inCell r a) (.of .int v) ∧ g.names = f.names := by
  have hs : Expr.subscripts f [.atIndex x] = .ok [.point a] := by
    simp [Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hn : (Int32.ofInt v).toInt = v := narrow_self hv
  rw [Int32.toInt_ofInt] at hn
  simp only [Expr.step, hy, assign, lookupView, hl, hs, select_one r N a hax ha, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn, pure, Except.pure, inCell]

-- Carry the partial sums through DL:106 and execute DL:108. The footprint
-- lemma genK22C_expRed_hits stops before the store.
open private intBound from VeriTile.TileLang.Exec.Stmt in
private theorem expert_reduce (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx N : Nat}
    {bv ev : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N)
    (hG : bv + tx < ev) (htx4 : tx < 4) (hod : rout.dtype = .int)
    (ho64 : rout.int64 = Bool.false) (v : Nat → Int)
    (hcv : ∀ i < 256, f.memory.cell (rowCell rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31)
    (hsum : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31) :
    ∃ g, (stmtsFx ctx ((armOf (dl95C k22WCfg k22WClear)).drop 2)
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g ∧
      g.memory.cell (inCell rout (bv + tx).toNat) = .of .int (((List.range 256).map v).sum) ∧
      (∀ n, (n == `sum) = Bool.false → g.names.lookup n = f.names.lookup n) ∧
      ∀ p, p ∉ regionSet (k22Var ctx `sum) → p ≠ inCell rout (bv + tx).toNat →
        g.memory.cell p = f.memory.cell p := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  have hgv : Expr.eval f redGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
  have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
    rw [hn1]; simp [List.lookup]
  have hl1 : ∀ n, (n == `sum) = Bool.false → f1.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn1, lookup_cons_ne h]
  have h0 : Expr.eval f1 (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, pure, Except.pure]
    rfl
  obtain ⟨f2, h2''⟩ := step_sc_store_ok (x := .integer 0) hs1 rfl rfl rfl h0
  have h2 : (stmtFx ctx redInit lib).run f1 = .ok f2 := by
    simpa only [redInit, stmtFx, stepFx] using h2''
  obtain ⟨hn2, hsum2⟩ := eval_sc_store hs1 rfl rfl rfl h0 (by norm_num) h2''
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2'').1
  have hfl2 : f2.floats = f1.floats := (step_fields h2'').2
  have hfr2 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f2.memory.cell p = f.memory.cell p :=
    fun p hp => ((stepFx_sound ctx redInit).frame f1 f2 h2'' p fun h => hp (hloc hs1 h)).trans
      (by rw [hm1])
  have hl2 : ∀ n, (n == `sum) = Bool.false → f2.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn2]; exact hl1 n h
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  have hif : f2.fixed.contains `i = Bool.false := by
    rw [hfx2, hfx1]; simpa using hfi
  have hth2 : f2.names.lookup `threads = some (.integer 256) := (hl2 _ (by decide)).trans hth
  have hz : intBound f2 (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hTb : intBound f2 (.ident `threads) = .ok 256 := by
    simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
  have h1b : intBound f2 (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ =
      .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hif hz hTb h1b [redAdd]]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hrun3 := stmtFx_loop_run ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [redAdd])
    (l := ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩) rfl f2
  rw [hplan] at hrun3
  set gI : Nat → List (Name × Expr.Scalar) :=
    fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))] with hgI
  set kI : List (Name × Expr.Scalar) → Fx := fun b => Fx.scope b (stmtsFx ctx [redAdd] lib) with hkI
  set S : Nat → Int := fun m => ((List.range m).map v).sum with hSdef
  let I : Nat → Expr.Frame → Prop := fun m F => ∃ σ, F = expFrame f2 σ [] ∧
    Expr.eval F (sc `sum) = .ok (.integer (S m)) ∧
    ∀ p, p ∉ regionSet (k22Var ctx `sum) → σ.cell p = f.memory.cell p
  have hk : ∀ m F, m < 256 → I m F →
      ∃ F', (kI (gI m)).run F = .ok F' ∧ I (m + 1) F' := by
    rintro m F hm ⟨σ, rfl, hsS, hσ⟩
    set F' := expFrame f2 σ (gI m ++ []) with hF'
    have hFn : ∀ n, (n == `i) = Bool.false → F'.names.lookup n = f2.names.lookup n := fun n h => by
      show ((`i, _) :: f2.names).lookup n = _
      rw [lookup_cons_ne h]
    have hshF : F'.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
      rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
    have hiF : Expr.eval F' (.ident `i) = .ok (.integer (m : Nat)) := by
      apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
    have htxF : Expr.eval F' (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
    have hsF : F'.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hFn _ (by decide)]; exact hs2
    · have hsS' : Expr.eval F' (sc `sum) = .ok (.integer (S m)) := by
        rw [eval_sc_congr (f := expFrame f2 σ []) (hFn _ (by decide)) rfl rfl]; exact hsS
      have hcF : F'.memory.cell { rsh.base with offset := rsh.base.offset + m * 4 + tx } =
          .of .int (v m) := (hσ _ (hshs m)).trans (hcv m hm).1
      have hxF := eval_index2 hshF hshax hshd hsh64 hiF htxF hm htx4 hcF (hcv m hm).2
      have hSm : S (m + 1) = S m + v m := by
        simp only [hSdef, List.range_succ, List.map_append, List.sum_append, List.map_cons,
          List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      obtain ⟨g, hg, hgn, hgf, hgs⟩ := step_add_sc_ok hsF rfl rfl rfl hsS' hxF
        (by rw [← hSm]; exact hsum (m + 1) (by omega))
      have hg' : (stmtFx ctx redAdd lib).run F' = .ok g := by
        simpa only [redAdd, stmtFx, stepFx] using hg
      refine ⟨expFrame f2 g.memory [], ?_, g.memory, rfl, ?_, fun p hp => ?_⟩
      · show (Fx.scope (gI m) (stmtsFx ctx [redAdd] lib)).run (expFrame f2 σ []) = _
        rw [scope_expFrame]
        simp only [stmtsFx, Fx.seq, Fx.ok]
        rw [show (stmtFx ctx redAdd lib).run (expFrame f2 σ (gI m ++ [])) = .ok g from hg']
        rfl
      · rw [hSm, ← hgs]
        refine eval_sc_congr ?_ rfl hgf.symm
        show f2.names.lookup `sum = g.names.lookup `sum
        rw [hgn, hsF, hs2]
      · refine ((stepFx_sound ctx redAdd).frame F' g hg p fun h => hp ?_).trans (hσ p hp)
        exact hloc hsF (by simpa only [redAdd, stepFx, Expr.stepWrites] using h)
  have hI0 : I 0 f2 := ⟨f2.memory, rfl, by simpa [hSdef] using hsum2, hfr2⟩
  obtain ⟨f3, e3, σ3, rfl, hs3, hσ3⟩ := Fx.iter_range'_ok gI kI I 256
    (fun m F hm hF => hk m F hm hF) 256 0 f2 (by omega) hI0
  have h3 : (stmtFx ctx redLoop lib).run f2 = .ok (expFrame f2 σ3 []) := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    rw [List.range_eq_range']
    exact e3
  have hl3 : ∀ n, (n == `sum) = Bool.false →
      (expFrame f2 σ3 []).names.lookup n = f.names.lookup n := fun n h => hl2 n h
  have heb3 : Expr.eval (expFrame f2 σ3 []) (sc `expert_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
      (by show f2.floats = _; rw [hfl2, hfl1]) hσ3]
    exact hvb
  have hix : Expr.eval (expFrame f2 σ3 []) (.binary .add (sc `expert_begin_idx) (.ident `tx)) =
      .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
    rw [Int.toNat_of_nonneg (by omega)]
    exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
  obtain ⟨g, e, mem, names⟩ := store1 ((hl3 _ (by decide)).trans hout) hoax hod ho64 hix
    (by omega) hs3 (hsum 256 le_rfl)
  have h4 : (stmtFx ctx redStore lib).run (expFrame f2 σ3 []) = .ok g := by
    simpa only [redStore, stmtFx, stepFx] using e
  refine ⟨g, ?_, ?_, fun n h => by rw [names]; exact hl3 n h, fun p hp hq => ?_⟩
  · rw [dl95C_drop2 k22WCfg k22WClear rfl]
    simp only [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, decide_eq_true hG, if_true,
      e1', h2, h3, h4, Fx.ok, bind, Except.bind]
  · rw [mem, DistState.cell_putCell]
  · rw [mem, DistState.cell_putCell_ne _ hq]
    exact hσ3 p hp

private theorem rank_facts (tk : TK) (env : Dist.Launch Unit) (initH : DistState)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped) :
    (∀ {s u bx tx a p}, chain tk env initH s u → (k22WL tk).smBegin ≤ bx →
      k22WThreadsF (ScaleArgs.threadAgent a) = some a →
      a.threadAgent = .thread (Layout.layoutCta 0 bx) (tx / 32) tx →
      s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)) →
      u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (k22StartPC (k22WL tk) bx tx)) →
      seenOf s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = 2 →
      K22RankSegAt k22WCfg k22WClear (k22WL tk) 0 a bx tx p s.mem) ∧
    (∀ {s u bx tx p}, chain tk env initH s u → (k22WL tk).smBegin ≤ bx →
      s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)) →
      u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (afterWaitPC (k22WL tk) bx tx)) →
      Expr.eval (p.frame s.mem) (sc `rank_begin_idx) = .ok (.integer ((k22WL tk).rankBegin bx)) ∧
      Expr.eval (p.frame s.mem) (sc `rank_end_idx) =
        .ok (.integer ((k22WL tk).rankBegin bx + (k22WL tk).rankCount bx)) ∧
      (tx < (k22WL tk).rankCount bx → ∀ rsh, (p.frame s.mem).names.lookup
        `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame s.mem).memory)) := by
  let l := k22WEnvR env
  let σ := k22WMemTk tk
  let L := k22WL tk
  let u0 := (Layout.k22Launch L 0 {}).initial initH
  obtain ⟨hh, h256, h8e, hEPS, hTK, hREb, -, -⟩ := k22W_initCasesRP_args tk (Or.inl rfl) k22WCfg
  obtain ⟨-, _, hal, htkA⟩ := k22WS_args tk (fun _ => Bool.true) k22WCfg
  obtain ⟨hstartE, hstartR⟩ := k22WS_startTables tk (fun _ => Bool.true) l
    (k22WMemTk_numRanks tk) σ k22WCfg k22WClear hc
  have hscSW := genK22C_hscSW hDL l σ k22WThreadsF k22WVals k22WCfg k22WClear
    (k22WThreadsS_wf _) (fun a _ => k22Worker_allocsScoped a)
  have hsc00 := GeneratedLayout.scopedCursorsW_initial (k22WS_hsc00 (fun _ => Bool.true) l
    (k22WMemTk_numRanks tk) σ k22WCfg k22WClear hc)
  have hP := k22WFR_hP tk l σ k22WCfg k22WClear hc hstartR
    (fun _ _ => k22StorageP18_of hesc _)
  have hros := k22WFR_hros tk env hc hesc
  have hinitK := genK22C_hinitK_of_hinit (L := L)
    (k22WEnvR_roster_hinit env σ k22WThreadsF k22WVals k22WCfg k22WClear L 0).2
  have hall := k22WFR_hall tk
  have hviews := @k22WS_hviews tk (fun _ => Bool.true) k22WCfg k22WClear
  have hLb := k22WL_hLb tk
  have hs0 := k22ThrInv_initial l σ k22WThreadsF k22WVals k22WCfg k22WClear σ
  have hz := @genK22C_hzCBW l σ k22WThreadsF k22WVals k22WCfg k22WClear hh rfl rfl L 0 initH
    h256 h8e.le hscSW u0 hsc00 hros hinitK hP hall
  have htkN := @genK22C_htkN_ofArgs l σ k22WThreadsF k22WVals k22WCfg k22WClear hh rfl L 0 initH
    _ u0 hs0 hstartE hstartR htkA
  have hseg := @genK22C_rankSegAt_ofTopkBG l σ k22WThreadsF k22WVals k22WCfg k22WClear hh rfl rfl
    L 0 initH _ u0 h256 hEPS h8e hTK hREb hal hstartR (fun _ => rfl) hviews hz
    (k22WS_htkC tk hrng _ _ _ _ _) htkN
  have hsegU := fun {x : Config PC} {v : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
      {p : Scale.Cursor} (hr : chain tk env initH x v) =>
    hseg (bx := bx) (tx := tx) (a := a) (p := p) hr (topk_stable hr)
  have hNT := genK22C_numTokens_of_viewsB (k22WL_hSM tk) hstartR hall hviews
  refine ⟨hsegU, ?_⟩
  exact genK22C_hmemRGXBW l σ k22WThreadsF k22WCfg k22WClear hh rfl rfl L 0 initH h256 h8e.le
    hstartR hsegU hscSW hsc00 hros hinitK hP hall hNT
    (genK22C_dt4RXBW l σ k22WThreadsF k22WCfg k22WClear hh rfl rfl L 0 initH h256 h8e.le hstartR
      hsegU hscSW hsc00 hros hinitK hP hall hviews)
    (genK22C_cellsRXBW l σ k22WThreadsF k22WCfg k22WClear hh rfl rfl L 0 initH h256 h8e.le hstartR
      hsegU hscSW hsc00 hros hinitK hP hall hLb hviews hNT)

private theorem rank_step (hr : chain tk env initH s u)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped)
    {bx tx : Nat} {p : Scale.Cursor} (hsm : (k22WL tk).smBegin ≤ bx)
    (hp : s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : (u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (k22StartPC (k22WL tk) bx tx)) ∧
        seenOf s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = 2) ∨
      u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (afterWaitPC (k22WL tk) bx tx))) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)) y := by
  have hR := simReach_rel hr
  obtain ⟨hb, ht⟩ := k22Hand_range (bx := bx) (tx := tx) hR.handRun.choose_spec
    (by rcases hu with ⟨h, -⟩ | h <;> rw [h] <;> rfl)
  obtain ⟨a, ha, hagt⟩ := (k22WThreadsS_matched (S := fun _ => Bool.true)).mpr
    ⟨rfl, by rwa [k22WL_numSMs] at hb, ht⟩
  obtain ⟨hseg, hmem⟩ := rank_facts tk env initH hrng hc hesc hDL
  rcases hu with ⟨hu, hseen⟩ | hu
  · obtain ⟨hsig, hpend, hterm, -, -, -, g, hg, hn, hk, -⟩ := hseg hr hsm ha hagt hp hu hseen
    have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hp]; rfl)
    rw [hp, hu] at hS
    have htodo := (hS.1 p rfl rfl).2 hseen (by simp [k22J, Nat.not_lt.mpr hsm])
    have hw := genK22C_rankSeg_walkRun k22WCfg k22WClear ⟨rfl⟩ rfl a.worker a.signalRegion p
      ((genBodyC k22WCfg k22WClear).drop 16) htodo hsig hpend hterm
      ((ScaleArgs.worker_agent a).trans hagt) s.mem hg hn hk
    rw [← hagt] at hp ⊢
    exact walk_step hr ha hp hw
  · obtain ⟨hvb, hve, hsums⟩ := hmem hr hsm hp hu
    obtain ⟨hb31, hc8, hcN⟩ := k22WL_hLb tk bx hsm hb
    have hpin := k22Seen_rankPostPin hR hsm hp hu
    obtain ⟨_, _, hw⟩ := genK22C_rankPost_run k22WCfg k22WClear ⟨rfl⟩ rfl (k22WL tk) 0 a.worker
      ((k22WS_args tk (fun _ => Bool.true) k22WCfg).2.1 a ha) (k22Worker_tid a)
      (k22Worker_allocsScoped a) a.signalRegion rfl hb31 hc8 hcN ht (k22RankPostPin_fields hpin)
      s.mem (k22TailInv_of_rankPostPin (k22WL tk) 0 s.mem hagt hpin hvb hve) hsums
      (fun _ hl => output_dtype hr hc hp (.inr rfl) hl)
    rw [← hagt] at hp ⊢
    exact walk_step hr ha hp hw

private theorem expert_counts (hr : chain tk env initH s u)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped)
    {bx tx : Nat} (hsm : bx < (k22WL tk).smBegin)
    (hu : u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (afterWaitPC (k22WL tk) bx tx)))
    (htxc : tx < (k22WL tk).expertCount bx) (i : Nat) (hi : i < 256) :
    s.mem.cell (φSh 4 (Layout.shExpertAddr 0 bx i tx)) =
      .of .int ((k22WL tk).threadExpertCount bx i tx) := by
  let l := k22WEnvR env
  let σ := k22WMemTk tk
  obtain ⟨h256, hB, hEPS, -, hS, hP⟩ := k22WF_expPairPrems tk hrng env initH
    (u0 := (Layout.k22Launch (k22WL tk) 0 {}).initial initH) hc hesc hDL
  have hscSW := genK22C_hscSW hDL l σ k22WThreadsF k22WVals k22WCfg k22WClear
    (k22WThreadsS_wf _) (fun a _ => k22Worker_allocsScoped a)
  have hsc00 := GeneratedLayout.scopedCursorsW_initial (k22WS_hsc00 (fun _ => Bool.true) l
    (k22WMemTk_numRanks tk) σ k22WCfg k22WClear hc)
  obtain ⟨hstartE, -⟩ := k22WS_startTables tk (fun _ => Bool.true) l
    (k22WMemTk_numRanks tk) σ k22WCfg k22WClear hc
  have hrows := genK22C_rowsRWA_chain l σ k22WThreadsF k22WCfg k22WClear ⟨rfl⟩ rfl rfl
    (k22WL tk) 0 initH h256 hB hEPS (k22ThrInv_initial _ _ _ _ _ _ _) hstartE
    (k22WF_hmatch tk) hscSW hsc00 (fun hx => topk_stable hx)
    (fun hx _ => hS hx) hP hr hsm hu htxc
  exact genK22C_counts_rowsRWA l σ k22WThreadsF k22WCfg k22WClear (k22WL tk) 0 initH
    hscSW hrows i hi

private theorem expert_tail (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Scale.Cursor}
    (htodo : p.todo = k22ExpPost k22WCfg k22WClear) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (σ : DistState)
    {g : Expr.Frame}
    (hgr : (stmtFx ctx (.branch redGuard [redAlloc, redInit, redLoop, redStore] []) lib).run
      (p.frame σ) = .ok g) {bx ne nr : Int} (hg : K22RankHeadIn g bx ne nr) :
    ∃ f r, (Nested.walk ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
  have hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.true := by
    rw [Scale.Cursor.code, htodo, hsig]
    exact k22ExpPost_nested k22WCfg k22WClear ⟨rfl⟩ rfl
  obtain ⟨hbx, heps, hne, hrps, hnr, hner, hnrr, hrb, hexp⟩ := hg
  obtain ⟨g', e', hrb', hre', -⟩ := genK22_rankHead6_ok ctx lib hctx htid hst g hbx heps hne hrps
    hnr hner hnrr hrb
  obtain ⟨-, -, -, -, -, -, hb118, -, hs118, -⟩ :=
    genK22C_body_split k22WCfg k22WClear ⟨rfl⟩ rfl rfl
  have hneg : ¬ ((bx - (ne + 3) / 4) * 8 ≥ 0) := by omega
  refine ⟨g', [], ?_⟩
  unfold Nested.walk
  rw [if_pos hnest, hpend, hsig, htodo, k22ExpPost_eq k22WCfg k22WClear rfl, Nested.walkL,
    walkS_plain ctx [] _ lib (by decide +kernel)]
  simp only [Walk.seq, LocalWord.writeback, Fx.ok, hgr, bind, Except.bind]
  rw [genBodyC_drop9 k22WCfg k22WClear ⟨rfl⟩, walkL_append,
    walkL_plain ctx [] _ lib _ _ _ (by decide +kernel), e']
  rw [Nested.walkL, Nested.walkS, if_neg (by rw [hs118]; decide), if_pos hb118]
  simp only [Walk.cond, eval_rankGuard hrb' hre', decide_eq_false hneg, Bool.false_and,
    bind, Except.bind, genBodyC_drop16 k22WCfg k22WClear ⟨rfl⟩, Nested.walkL]
  simp [Walk.leaf, Nested.check, Scale.Cursor.cutAfter, Nested.resume, Scale.Cursor.rest, hterm]

private theorem expert_step (hr : chain tk env initH s u)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped)
    {bx tx : Nat} {p : Scale.Cursor} (hsm : bx < (k22WL tk).smBegin)
    (hp : s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.ready (afterWaitPC (k22WL tk) bx tx))) :
    ∃ y, step (table tk env) s (.agent (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)) y := by
  obtain ⟨h256, hB, hEPS, -, -, hP⟩ := k22WF_expPairPrems tk hrng env initH
    (u0 := (Layout.k22Launch (k22WL tk) 0 {}).initial initH) hc hesc hDL
  obtain ⟨a, q, ha, hagt, he, hctx, hpin, hvb, hve⟩ := hP hr hsm hp hu
  cases he
  obtain ⟨htodo, hsig, hpend, hterm, ns, hns, htx1, hth1, hfi1,
    ⟨rsh, hsh1, hshax, hshd, hsh64, hbase⟩, ⟨rout, hout1, hoax, -⟩,
    ⟨rb, re, hlb1, -, -, -, hrbS, -, -⟩,
    ⟨ne, nr, hbx1, heps1, hne1, hrps1, hnr1, hner, hnrr, hrb, hexp, hNE, hbt⟩, -⟩ := hpin
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan
  have hF : ∀ n, (n == SyncCut.phaseName) = Bool.false →
      (p.frame s.mem).names.lookup n = ns.lookup n := fun n hn => by
    show p.names.lookup n = _
    rw [hns, lookup_cons_ne hn, lookup_cons_ne hn]
  have hltx := (hF `tx (by decide)).trans htx1
  have hthF := (hF `threads (by decide)).trans hth1
  have hshF := (hF `tokens_per_expert_per_thread (by decide)).trans hsh1
  have houtF := (hF `num_tokens_per_expert (by decide)).trans hout1
  have hlbF := (hF `expert_begin_idx (by decide)).trans hlb1
  have hve' : Expr.eval (p.frame s.mem) (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)) := by
    rw [← hNE]; exact hve
  have hbt' : -2^31 ≤ (bx : Int) * 4 + tx ∧ (bx : Int) * 4 + tx < 2^31 := ⟨by omega, hbt⟩
  have hgv : Expr.eval (p.frame s.mem) redGuard =
      .ok (.boolean (decide ((bx : Int) * 4 + tx < min ((bx : Int) * 4 + 4) ne))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt') hve'
  have success : ∃ g, (stmtFx a.worker (.branch redGuard [redAlloc, redInit, redLoop, redStore] [])
      lib).run (p.frame s.mem) = .ok g := by
    by_cases hG : (bx : Int) * 4 + tx < min ((bx : Int) * 4 + 4) ne
    · have htxc : tx < (k22WL tk).expertCount bx := by
        simp only [LayoutParams.expertCount, LayoutParams.expertEnd, LayoutParams.expertBegin, hEPS]
        omega
      have hcnt : ∀ i < 256, (p.frame s.mem).memory.cell (rowCell rsh i tx) =
          .of .int ((k22WL tk).threadExpertCount bx i tx) := by
        intro i hi
        rw [rowCell_shExp hbase (k22WL tk), k22φ_shExp_φSh]
        exact expert_counts hr hrng hc hesc hDL hsm hu htxc i hi
      obtain ⟨v, hv, hsum⟩ := K22RedSums_of_counts (k22WL tk) hB h256 hcnt
      have hrbs : ∀ q ∈ regionSet rb, q ∉ regionSet (k22Var a.worker `sum) :=
        fun q hq hq' => hrbS (hq.2.symm.trans hq'.2)
      have hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var a.worker `sum) := fun i h => by
        obtain ⟨c, t, hsp⟩ := k22Var_local a.worker _ h
        simp [rowCell, hbase] at hsp
      obtain ⟨hd, h64⟩ := output_dtype hr hc hp (.inl rfl) houtF
      obtain ⟨g, hg, -⟩ := expert_reduce a.worker hctx (k22Worker_tid a) hltx hthF hfi1 hshF
        hshax hshd hsh64 hshs houtF hoax hlbF hrbs hvb hve' hbt' (by omega)
        (by rw [hNE]; exact min_le_right _ _) hG (by omega) hd h64 v hv hsum
      rw [dl95C_drop2 k22WCfg k22WClear rfl] at hg
      obtain ⟨g', hg', -⟩ := stmtsFx_cons_inv _ _ hg
      exact ⟨g', hg'⟩
    · rw [stmtFx_branch_run a.worker lib hgv, decide_eq_false hG, if_neg (by decide)]
      simp only [stmtsFx, Fx.ok]
      exact ⟨_, rfl⟩
  obtain ⟨g, hg⟩ := success
  have hG : ∀ n, n ≠ `sum → (n == SyncCut.phaseName) = Bool.false →
      g.names.lookup n = ns.lookup n := fun n hn hn' =>
    ((genK22C_expRed_namesExt a.worker hctx (k22Worker_tid a) lib hgv hg).lookup
      (by simpa using hn)).trans (hF n hn')
  have hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx := by
    show (`rank_begin_idx : Name).toString (escape := Bool.false) ≠
      (`rank_end_idx : Name).toString (escape := Bool.false)
    decide
  have hhead : K22RankHeadIn g bx ne nr :=
    ⟨(hG `bx (by decide) (by decide)).trans hbx1,
      (hG `experts_per_sm (by decide) (by decide)).trans heps1,
      (hG `num_experts (by decide) (by decide)).trans hne1,
      (hG `ranks_per_sm (by decide) (by decide)).trans hrps1,
      (hG `num_ranks (by decide) (by decide)).trans hnr1, hner, hnrr, hrb, hexp⟩
  obtain ⟨_, _, hw⟩ := expert_tail a.worker hctx (k22Worker_tid a) hst a.signalRegion lib
    htodo hsig hpend hterm s.mem hg hhead
  rw [hagt] at hp ⊢
  exact walk_step hr ha hp hw

/-- The pinned compiler output is checked in the kernel using the structural lowering from #3025. -/
theorem pinnedAllocs : LoweredAllocs k22WCfg := by
  obtain ⟨b, hb, ha⟩ := Program.threadBody_ok_allocs_of_eq
    (p := genProgram k22WCfg) (expected := k22Allocs) (by decide +kernel)
  unfold LoweredAllocs genLowered
  rw [hb]
  exact ha

/-- Both rank-bound variable names print literally. -/
theorem pinnedEscape : K22EscapeLabels :=
  ⟨DSL.atomicName_toString_eq, DSL.atomicName_toString_eq⟩

/-- UNSIGNED. All generated control paths of the pinned table are fault free. Each ready
cursor takes its own segment, including at an expert or rank reduction. Unsatisfied barrier
returns satisfy the signed blocked-group rule. -/
theorem k22_no_fault (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) (sched : Schedule)
    (f : Config (Except String Scale.Cursor))
    (hrun : Run (genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      ((genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) sched f) :
    ¬ Fault (genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear) f := by
  have hc := pinnedAllocs
  have hesc := pinnedEscape
  have hDL : GeneratedLayout.DL135StepScoped := Scale.Nested.dl135StepScoped
  intro hf
  obtain ⟨u, hr⟩ := run_chain tk hrng env initH hc hesc hDL hrun
  obtain ⟨bx, tx, hb, ht, ⟨p, hp⟩, hn⟩ := (k22_fault_iff _ _ _ _ _ hr).mp hf
  apply hn
  rw [k22WL_numSMs] at hb
  have hm : K22Matched k22WThreadsF (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) :=
    k22WThreadsS_matched.mpr ⟨rfl, hb, ht⟩
  have hT := (simReach_rel hr).pcSim (Layout.layoutCta 0 bx) tx
  rw [hp] at hT
  rcases hT with ⟨h, -⟩ | ⟨bx', body, he, hcur, hS⟩
  · cases h
  have he' : bx = bx' := by simpa [Layout.layoutCta] using he
  subst bx'
  generalize hu : u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = v at hcur hS
  cases hcur with
  | start =>
    rcases Nat.lt_or_ge bx (k22WL tk).smBegin with hsm | hsm
    · exact start_step hr hrng hc hesc hDL hp hu (.inl hsm)
    have hj : k22J (k22WL tk) bx = 1 := by simp [k22J, Nat.not_lt.mpr hsm]
    have h9 := hS.2.2.2.2.2.2.2.2.1 p rfl rfl
    rw [hj] at h9
    have hcns : seenOf f.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = 0 ∨
        seenOf f.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = 1 ∨
        seenOf f.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = 2 := by omega
    rcases hcns with h0 | h1 | h2
    · exact start_step hr hrng hc hesc hDL hp hu (.inr h0)
    · obtain ⟨hcode, hpend, hterm, -, hrest, hthreads, hk⟩ :=
        (hS.2.2.2.2.2.2.2.2.2.1 hj).2.2.2.2.2.2.1 p rfl rfl h1
      exact mid_step hr hp hm hcode hpend hterm hrest hthreads hk rfl
    · exact rank_step hr hrng hc hesc hDL hsm hp (.inl ⟨hu, h2⟩)
  | betweenHalves _ _ hcode hpend hterm hrest hthreads hk _ =>
    obtain ⟨ss, hss⟩ := hrest
    exact mid_step hr hp hm hcode hpend hterm hss hthreads hk (by omega)
  | afterExpBarrier | afterBarrier =>
    rcases Nat.lt_or_ge bx (k22WL tk).smBegin with hsm | hsm
    · exact expert_step hr hrng hc hesc hDL hsm hp hu
    · exact rank_step hr hrng hc hesc hDL hsm hp (.inr hu)

/-- UNSIGNED. Every generated prefix extends to completion. The empty prefix gives a
completing race-free run. No scheduler fairness assumption is required. -/
theorem k22_completion (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) :
    let l := genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
    CanCompleteFromEveryPrefix l (k22WMemTk tk) ∧ Completes l (k22WMemTk tk) := by
  have hc := pinnedAllocs
  have hesc := pinnedEscape
  have hDL : GeneratedLayout.DL135StepScoped := Scale.Nested.dl135StepScoped
  have hcan : CanCompleteFromEveryPrefix (table tk env) (k22WMemTk tk) := by
    intro sched f hrun
    obtain ⟨rest, g, hg, -, -, hend⟩ := k22_terminal_extension tk hrng env initH hc hesc hDL hrun
    exact ⟨rest, g, hg, hend.resolve_right
      (k22_no_fault tk hrng env initH _ _ (run_append' hrun hg))⟩
  obtain ⟨sched, f, hrun, hdone⟩ := hcan [] _ (.nil _)
  exact ⟨hcan, sched, f, hrun, hdone, k22_generated_drf tk hrng env initH hc hesc hDL _ _ hrun⟩

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Correct
