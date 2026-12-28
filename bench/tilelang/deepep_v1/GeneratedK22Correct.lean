import bench.tilelang.deepep_v1.GeneratedK22Drf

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
memory only. No proof of generated progress, absence of all faults or output values is claimed.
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

/-- The whole-program counter type admits an unscoped frame. The checked effect writes a
cell in thread 1's local space, even when the program belongs to thread 0. -/
private theorem writeOther_run (a : ScaleArgs) (lib : Ops.Library) (σ : DistState) :
    ((Unroll.program a.worker a.signalRegion lib).segment (.ok writeOther)).run σ =
      some (σ.putCell otherCell (.of .bool Bool.true)) := by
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

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Correct
