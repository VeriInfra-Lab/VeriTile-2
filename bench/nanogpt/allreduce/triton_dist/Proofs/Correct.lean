import bench.nanogpt.allreduce.triton_dist.Proofs.Step
import VeriTile.Dist.FiniteRuns

/-!
# Correctness Proofs for Repaired One-Shot & One-Shot TMA AllReduce (K-N.23, #220)

Proves the full VeriTile Dist judgment suite for the Q1(a)-repaired one-shot push
intra-node allreduce kernels (`OneShot` with `nbi = false` and 1D tiling, and
`OneShot_TMA` with `nbi = true` and 2D tiling, selected on two H800 PCIe GPUs
under Q2(b)):

- `soundLaunch` (`SoundLaunch`)
- `noFault` (no reachable `Fault`, including no `PendingFault`)
- `canComplete` (`CanCompleteFromEveryPrefix`, via `canComplete_of_bounded`)
- `drf` (`DRF`, using only PO, `RoundEdge`, delivery, and `SyncEdge.hb_of_readsFrom` —
  zero `CountingEdge`s, zero `.sys` transfers, zero trust assumptions)
- `safe` (`Safe`)
- `completes` (`Completes`)
- `implementsAll` (`ImplementsAll` against `allReduce (fun r _ => ringOrder G.W r)`
  = `∑ q, x q e` via `ring_allReduce_eq_sum`, plus `ddpMean_eq` corollary)
- Specialized theorems for `OneShot` (`oneShot_repaired_implementsAll`) and
  `OneShot_TMA` (`oneShotTMA_repaired_implementsAll`), plus concrete non-vacuous
  2-rank (two-H800) witnesses.
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

noncomputable section

/-! ## SoundLaunch -/

theorem soundLaunch (G : Geom) (nbi : Bool) (w : CellWrites) :
    SoundLaunch (launch G nbi w) where
  localNext := launch_localNext G nbi w
  footprints := launch_footprints G nbi w
  pidLength := launch_pidLength G nbi w
  groups := launch_groups G nbi w
  nestedPath := (launch_nestedPath_uniqueThreadPath G nbi w).1
  uniqueThreadPath := (launch_nestedPath_uniqueThreadPath G nbi w).2
  rosters := fun _ _ _ run => let ⟨_, _, inv⟩ := inv_run run; inv.rosterDisc

/-! ## Step Enablement Helpers (Shared by `noFault` and `canComplete`) -/

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Every ready cursor of a reachable configuration can execute `step.segment`. -/
theorem ready_has_step {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {r : Fin G.W} {pid : Fin G.numCtas} {pc : PC G}
    (hpc : s.pc (agent G r pid) = some (.ready pc)) :
    ∃ next, step (launch G nbi w) s (.agent (agent G r pid)) next := by
  have hcur : cursorAt G nbi r pid (st r pid) = some (.ready pc) := by
    rw [← inv.pcActive r pid]; exact hpc
  obtain ⟨_, _, hcases⟩ := cursorAt_segment_next (σ := s.mem) (inv.stBounds r pid) hcur
  rcases hcases with ⟨_, rfl, rfl⟩ | ⟨hstRed, rfl⟩ | ⟨hidle, _⟩
  · -- resetSig
    refine ⟨_, step.segment (seg := resetSigSeg G r) hpc (by simp [launch, who?_agent, ctaProgram]) rfl ?_ rfl⟩
    intro p hp
    simp only [resetSigSeg, mkGlobalSeg, Set.mem_union, Set.mem_empty_iff_false, false_or,
      Set.mem_setOf_eq] at hp
    obtain ⟨src, rfl⟩ := isResetSigCell_iff.mp hp
    exact ⟨by simp [AccessibleAt, Accessible, symmSigAddr, agent, cta, Agent.rankOf],
      inv_not_inFlight_nonBuf inv (fun s' d' e => (symmBufAddr_ne_symmSigAddr s' d' r src e).symm)⟩
  · -- reduce
    have hallDeliv : ∀ src : Fin G.W, deliv src r = true := fun src =>
      inv.waitSigMono r src pid (by unfold waitDoneStage; have := src.isLt; omega)
    refine ⟨_, step.segment (seg := reduceSeg G r pid) hpc (by simp [launch, who?_agent, ctaProgram]) rfl ?_ rfl⟩
    intro p hp
    simp only [reduceSeg, mkGlobalSeg, Set.mem_union, Set.mem_setOf_eq] at hp
    rcases hp with hread | hwrite
    · obtain ⟨src, e, _, rfl⟩ := hread
      exact ⟨by simp [AccessibleAt, Accessible, symmBufAddr, agent, cta, Agent.rankOf],
        inv_not_inFlight_symmBuf_of_deliv inv (hallDeliv src)⟩
    · obtain ⟨e, _, rfl⟩ := isOwnedOutCell_iff.mp hwrite
      exact ⟨by simp [AccessibleAt, Accessible, outputAddr, agent, cta, Agent.rankOf],
        inv_not_inFlight_nonBuf inv (fun s' d' e' => (symmBufAddr_ne_outputAddr s' d' r e' e).symm)⟩
  · -- idleSeg
    refine ⟨_, step.segment (seg := idleSeg (agent G r pid)) (mem := s.mem) hpc
      (by simp only [launch, who?_agent]; exact hidle.symm) rfl
      (fun p hp => by simp [idleSeg] at hp) rfl⟩

/-- No pending transfer in a reachable configuration has an earlier shmem fence. -/
private theorem no_shmem_fence_in_history {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    (i : Nat) (a : Agent) (m : MemOrder) :
    (s.history[i]? >>= Occurrence.event?) ≠ some (a, .fence (.shmem m)) := by
  intro h
  obtain ⟨oc, hoc, hev⟩ := Option.bind_eq_some_iff.mp h
  rcases inv.validHist i oc hoc with
    ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
    ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
  all_goals simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
    putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev

/-- Helper: `¬ PendingFence` for any non-barAllArrive emission (or barAllArrive when `st = 1`). -/
private theorem not_pendingFence_of_no_shmem_bump {G : Geom} {nbi : Bool} {w : CellWrites}
    {init : DistState} {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    (x : Emission)
    (hnoPA : ∀ n o, x.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) :
    ¬ PendingFence s.toMachine x := by
  rintro (⟨_, _, i, mode, _, _, _, _, _, _, hfence, _⟩ | ⟨⟨n, o, hev⟩, _⟩)
  · exact no_shmem_fence_in_history inv i x.actor mode hfence
  · exact hnoPA n o hev

/-- Helper: build a singleton `step.fire` from a single `Fire` step. -/
private theorem mk_singleton_fire_step {P : Type} {l : Launch P} {s : Config P}
    {a : Agent} {h : Emission} {k : List (Option MemCell) → P}
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting h [] k))
    (hact : h.actor = a)
    (hacc : h.event.AccessibleBy l.symm h.actor)
    (hfree : ∀ k' p m, (k', p, m) ∈ h.event.accesses → ¬ InFlight s.trace p)
    (hord : ¬ PendingFence s.toMachine h)
    (hfire : Fire l s.toMachine h mem' pend' v) :
    ∃ next, step l s (.agent a) next :=
  ⟨_, step.fire atPC (fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; rw [hact]; exact agent_within_self a)
    (FireGroup.cons hacc hfree hord hfire (FireGroup.nil _))⟩

/-- Helper: build a singleton `BlockedGroup` when a wait condition does not hold. -/
private theorem mk_singleton_blocked {P : Type} {l : Launch P} {s : Config P}
    {a : Agent} {h : Emission} {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode} {actual : Nat}
    (hact : h.actor = a)
    (hacc : h.event.AccessibleBy l.symm h.actor)
    (hfree : ∀ k' p m', (k', p, m') ∈ h.event.accesses → ¬ InFlight s.trace p)
    (hdata : h.data = .noValue)
    (hev : h.event = .wait c cmp n m)
    (hread : s.toMachine.count? l.initialCount c = some actual)
    (hnot : ¬ cmp.holds actual n) :
    (∀ x ∈ [h], x.actor.within a) ∧ BlockedGroup l a s.toMachine [h] :=
  ⟨fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rw [hact]; exact agent_within_self a,
   ⟨[], h, [], s.toMachine, [], rfl, FireGroup.nil _,
    ⟨hacc, hfree, Or.inr ⟨c, cmp, n, m, actual, hdata, hev, hread, hnot⟩⟩⟩⟩

/-- Every waiting cursor either steps by `step.fire` or is a valid `BlockedGroup`
(with explicit characterization of when it steps). -/
theorem waiting_step_or_blocked {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {r : Fin G.W} {pid : Fin G.numCtas} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → PC G}
    (hpc : s.pc (agent G r pid) = some (.waiting h t k)) :
    (∃ next, step (launch G nbi w) s (.agent (agent G r pid)) next) ∨
    ((∀ x ∈ h :: t, x.actor.within (agent G r pid)) ∧
      BlockedGroup (launch G nbi w) (agent G r pid) s.toMachine (h :: t)) := by
  have hcur : cursorAt G nbi r pid (st r pid) = some (.waiting h t k) := by
    rw [← inv.pcActive r pid]; exact hpc
  obtain ⟨rfl, _, _, hcases⟩ := cursorAt_waiting_cases (inv.stBounds r pid) hcur
  rcases hcases with ⟨hst1, rfl, rfl⟩ | ⟨hst3, rfl, rfl⟩ | ⟨hst5, rfl⟩ | ⟨hst7, rfl⟩ |
    ⟨idx, hidx, hstPut, rfl⟩ | ⟨hst9, rfl⟩ | ⟨hst11, rfl⟩ | ⟨idx, hidx, hstWait, rfl⟩ |
    ⟨hst13, rfl⟩ | ⟨hst15, rfl⟩
  · -- 1. barAllArrive (always fires: no pending transfer from cta0 when st = 1)
    left
    refine mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, barAllArriveEv, barAllCounter, barAllCounter])
      (by simp [Event.accesses, Bump.accesses, barAllArriveEv, barAllCounter]) ?_
      (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount s.trace barAllCounter)
        (fun _ => by simp [Machine.count?, barAllCounter]))
    rintro (⟨_, _, i, mode, _, _, _, _, _, _, hfence, _⟩ | ⟨_, old, hold, hown, _⟩)
    · exact no_shmem_fence_in_history inv i _ mode hfence
    · obtain ⟨s', d', hown', _, hinit, _, _, _⟩ := inv.pendShape old hold
      rw [hown'] at hown
      obtain ⟨rfl, hpid⟩ := agent_inj hown
      rw [hpid] at hinit; unfold putDoneStage at hinit; omega
  · -- 2. barAllWait
    set cnt := Counter.value (launch G nbi w).initialCount s.trace barAllCounter
    have hread : s.toMachine.count? (launch G nbi w).initialCount barAllCounter = some cnt := by
      simp [Machine.count?, barAllCounter, cnt]
    by_cases henab : Cmp.ge.holds cnt G.W
    · left
      exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, barAllWaitEv, barAllCounter, barAllCounter])
        (by simp [Event.accesses, barAllWaitEv, barAllCounter])
        (not_pendingFence_of_no_shmem_bump inv _ (by simp [barAllWaitEv]))
        (Fire.wait _ _ _ _ _ cnt hread henab)
    · right
      exact mk_singleton_blocked rfl (by simp [Event.AccessibleBy, Event.accesses, barAllWaitEv, barAllCounter, barAllCounter])
        (by simp [Event.accesses, barAllWaitEv, barAllCounter]) rfl rfl hread henab
  · -- 3. gridArrive (always fires)
    left
    exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, gridArriveEv, gridBarCounter, gridBarCounter])
      (by simp [Event.accesses, Bump.accesses, gridArriveEv, gridBarCounter])
      (not_pendingFence_of_no_shmem_bump inv _ (by simp [gridArriveEv]))
      (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount s.trace (gridBarCounter r))
        (fun _ => by simp [Machine.count?, gridBarCounter]))
  · -- 4. gridWait
    set cnt := Counter.value (launch G nbi w).initialCount s.trace (gridBarCounter r)
    have hread : s.toMachine.count? (launch G nbi w).initialCount (gridBarCounter r) = some cnt := by
      simp [Machine.count?, gridBarCounter, cnt]
    by_cases henab : Cmp.ge.holds cnt G.numCtas
    · left
      exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, gridWaitEv, gridBarCounter, gridBarCounter])
        (by simp [Event.accesses, gridWaitEv, gridBarCounter])
        (not_pendingFence_of_no_shmem_bump inv _ (by simp [gridWaitEv]))
        (Fire.wait _ _ _ _ _ cnt hread henab)
    · right
      exact mk_singleton_blocked rfl (by simp [Event.AccessibleBy, Event.accesses, gridWaitEv, gridBarCounter, gridBarCounter])
        (by simp [Event.accesses, gridWaitEv, gridBarCounter]) rfl rfl hread henab
  · -- 5. put (always fires)
    left
    set peer := (putPeers G pid)[idx]'hidx
    refine mk_singleton_fire_step hpc rfl ?_ ?_
      (not_pendingFence_of_no_shmem_bump inv _ (by simp [putEv]))
      (Fire.initiate _ _ (by simp [putTransfer]))
    · intro k' p m hmem
      simp only [putEv, Event.accesses, putTransfer, List.map_map, Function.comp_def] at hmem
      cases nbi
      · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hmem
        obtain ⟨e, he⟩ := hmem; cases he
        simp [AccessibleAt, Accessible, inputAddr, putEv, agent, cta, Agent.rankOf]
      · simp at hmem
    · intro k' p m hmem
      simp only [putEv, Event.accesses, putTransfer, List.map_map, Function.comp_def] at hmem
      cases nbi
      · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hmem
        obtain ⟨e, he⟩ := hmem; cases he
        exact inv_not_inFlight_nonBuf inv (fun s' d' e' => inputAddr_ne_symmBufAddr r s' d' e e')
      · simp at hmem
  · -- 6. preWaitArrive (always fires)
    left
    exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, preWaitArriveEv, preWaitPhaseCounter, preWaitPhaseCounter])
      (by simp [Event.accesses, Bump.accesses, preWaitArriveEv, preWaitPhaseCounter])
      (not_pendingFence_of_no_shmem_bump inv _ (by simp [preWaitArriveEv]))
      (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount s.trace (preWaitPhaseCounter G r pid))
        (fun _ => by simp [Machine.count?, preWaitPhaseCounter]))
  · -- 7. preWaitWait (always fires, or blocked if < 1)
    set cnt := Counter.value (launch G nbi w).initialCount s.trace (preWaitPhaseCounter G r pid)
    have hread : s.toMachine.count? (launch G nbi w).initialCount (preWaitPhaseCounter G r pid) = some cnt := by
      simp [Machine.count?, preWaitPhaseCounter, cnt]
    by_cases henab : Cmp.ge.holds cnt 1
    · left
      exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, preWaitWaitEv, preWaitPhaseCounter, preWaitPhaseCounter])
        (by simp [Event.accesses, preWaitWaitEv, preWaitPhaseCounter])
        (not_pendingFence_of_no_shmem_bump inv _ (by simp [preWaitWaitEv]))
        (Fire.wait _ _ _ _ _ cnt hread henab)
    · right
      exact mk_singleton_blocked rfl (by simp [Event.AccessibleBy, Event.accesses, preWaitWaitEv, preWaitPhaseCounter, preWaitPhaseCounter])
        (by simp [Event.accesses, preWaitWaitEv, preWaitPhaseCounter]) rfl rfl hread henab
  · -- 8. waitSig
    set src : Fin G.W := ⟨idx, hidx⟩
    have h1r : 1 ≤ st r (cta0 G) := by
      have h6 := inv.gridBarMono r pid (by omega) (cta0 G); omega
    have hsigVal : s.mem.cell (symmSigAddr G r src) = .of .nat (if deliv src r = true then 1 else 0) := by
      have h := inv.symmSigMem r src
      cases hd : deliv src r <;> simp [hd, h1r] at h ⊢ <;> exact h
    set actual : Nat := if deliv src r = true then 1 else 0
    have hread : s.toMachine.count? (launch G nbi w).initialCount (.word (symmSigAddr G r src)) = some actual := by
      simp [Machine.count?, hsigVal, MemCell.readAs_of_same, actual]
    have hacc : (waitSigEv G r pid src).event.AccessibleBy (launch G nbi w).symm (agent G r pid) := by
      intro k' p m hmem
      simp only [waitSigEv, Event.accesses, List.mem_singleton] at hmem
      cases hmem
      simp [AccessibleAt, Accessible, symmSigAddr, agent, cta, Agent.rankOf]
    have hfree : ∀ k' p m, (k', p, m) ∈ (waitSigEv G r pid src).event.accesses → ¬ InFlight s.trace p := by
      intro k' p m hmem
      simp only [waitSigEv, Event.accesses, List.mem_singleton] at hmem
      cases hmem
      exact inv_not_inFlight_nonBuf inv (fun s' d' e' => (symmBufAddr_ne_symmSigAddr s' d' r src e').symm)
    by_cases henab : Cmp.eq.holds actual 1
    · left
      exact mk_singleton_fire_step hpc rfl hacc hfree
        (not_pendingFence_of_no_shmem_bump inv _ (by simp [waitSigEv]))
        (Fire.wait _ _ _ _ _ actual hread henab)
    · right
      exact mk_singleton_blocked rfl hacc hfree rfl rfl hread henab
  · -- 9. postWaitArrive (always fires)
    left
    exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, postWaitArriveEv, postWaitPhaseCounter, postWaitPhaseCounter])
      (by simp [Event.accesses, Bump.accesses, postWaitArriveEv, postWaitPhaseCounter])
      (not_pendingFence_of_no_shmem_bump inv _ (by simp [postWaitArriveEv]))
      (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount s.trace (postWaitPhaseCounter G r pid))
        (fun _ => by simp [Machine.count?, postWaitPhaseCounter]))
  · -- 10. postWaitWait
    set cnt := Counter.value (launch G nbi w).initialCount s.trace (postWaitPhaseCounter G r pid)
    have hread : s.toMachine.count? (launch G nbi w).initialCount (postWaitPhaseCounter G r pid) = some cnt := by
      simp [Machine.count?, postWaitPhaseCounter, cnt]
    by_cases henab : Cmp.ge.holds cnt 1
    · left
      exact mk_singleton_fire_step hpc rfl (by simp [Event.AccessibleBy, Event.accesses, postWaitWaitEv, postWaitPhaseCounter, postWaitPhaseCounter])
        (by simp [Event.accesses, postWaitWaitEv, postWaitPhaseCounter])
        (not_pendingFence_of_no_shmem_bump inv _ (by simp [postWaitWaitEv]))
        (Fire.wait _ _ _ _ _ cnt hread henab)
    · right
      exact mk_singleton_blocked rfl (by simp [Event.AccessibleBy, Event.accesses, postWaitWaitEv, postWaitPhaseCounter, postWaitPhaseCounter])
        (by simp [Event.accesses, postWaitWaitEv, postWaitPhaseCounter]) rfl rfl hread henab

/-! ## NoFault -/

theorem noFault (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    ∀ sched f, Run (launch G nbi w) ((launch G nbi w).initial init) sched f →
      ¬ Fault (launch G nbi w) f := by
  intro sched f run hfault
  obtain ⟨st, deliv, inv⟩ := inv_run run
  rcases hfault with ⟨a, cursor, hpc, hnostep, hnotblk⟩ | ⟨o, ho, hpf⟩
  · cases hw : who? G a with
    | none => rw [inv.pcInactive a hw] at hpc; cases hpc
    | some rp =>
      rcases rp with ⟨r, pid⟩
      have ha := eq_of_who? hw
      subst ha
      cases cursor with
      | ready pc => exact hnostep (ready_has_step inv hpc)
      | waiting h t k =>
        rcases waiting_step_or_blocked inv hpc with hstep | hblk
        · exact hnostep hstep
        · exact hnotblk hblk
  · obtain ⟨s', d', hown, htr, _, _, _, _⟩ := inv.pendShape o ho
    rcases hpf with hacc | ⟨k, p, m, hmem, hdead⟩ | ⟨b, hcomp, hop, _⟩ | ⟨b, p, hcomp, hword, hdst⟩
    · rw [hown, htr] at hacc
      exact hacc (putTransfer_accessibleBy G nbi s' d' (peerOwner G d'))
    · rw [htr] at hmem
      simp only [Event.accesses, putTransfer, List.mem_append, List.map_map, Function.comp_def, List.mem_map, List.mem_finRange,
        true_and] at hmem
      rcases hmem with (⟨e, he⟩ | hsrc) | hsig
      · obtain ⟨_, rfl, _⟩ := Prod.mk.inj he; exact hdead (by simp [symmBufAddr, Space.live])
      · cases nbi
        · simp at hsrc
        · simp only [↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hsrc
          obtain ⟨e, he⟩ := hsrc; obtain ⟨_, rfl, _⟩ := Prod.mk.inj he
          exact hdead (by simp [inputAddr, Space.live])
      · simp only [Option.map_some, Option.getD_some, Bump.accesses, List.mem_singleton] at hsig
        obtain ⟨_, rfl, _⟩ := Prod.mk.inj hsig
        exact hdead (by simp [symmSigAddr, Space.live])
    · rw [htr] at hcomp; simp [putTransfer] at hcomp; subst hcomp; cases hop
    · rw [htr] at hcomp hdst; simp [putTransfer] at hcomp hdst
      subst hcomp; simp only [Counter.word.injEq] at hword; subst hword
      obtain ⟨e, he⟩ := hdst
      exact symmBufAddr_ne_symmSigAddr d' s' d' s' e he

/-! ## Prefix Completion: `canComplete` -/

/-- `cursorAt` is injective on `[initStage G pid, maxStage G pid]`: two stages with the same
cursor must be equal. -/
private theorem cursorAt_inj {G : Geom} {nbi : Bool} {r : Fin G.W} {pid : Fin G.numCtas}
    {s₁ s₂ : Nat}
    (hb₁ : initStage G pid ≤ s₁ ∧ s₁ ≤ maxStage G pid)
    (hb₂ : initStage G pid ≤ s₂ ∧ s₂ ≤ maxStage G pid)
    (heq : cursorAt G nbi r pid s₁ = cursorAt G nbi r pid s₂) : s₁ = s₂ := by
  by_contra hne
  -- Compare cursor shapes: none iff s = maxStage; ready pc determines s; waiting h determines s.
  cases hc : cursorAt G nbi r pid s₁ with
  | none =>
    have hm₁ : s₁ = maxStage G pid := by
      by_contra hlt
      have hlt' : s₁ < maxStage G pid := by omega
      cases h' : cursorAt G nbi r pid s₁ with
      | none =>
        unfold cursorAt at h'; dsimp only at h'
        unfold maxStage at hlt'
        by_cases h0 : s₁ = 0; · simp [h0] at h'
        rw [if_neg h0] at h'
        by_cases h1 : s₁ = 1; · simp [h1] at h'
        rw [if_neg h1] at h'
        by_cases h2 : s₁ = 2; · simp [h2] at h'
        rw [if_neg h2] at h'
        by_cases h3 : s₁ = 3; · simp [h3] at h'
        rw [if_neg h3] at h'
        by_cases h4 : s₁ = 4; · simp [h4] at h'
        rw [if_neg h4] at h'
        by_cases h5 : s₁ = 5; · simp [h5] at h'
        rw [if_neg h5] at h'
        by_cases h6 : s₁ = 6; · simp [h6] at h'
        rw [if_neg h6] at h'
        by_cases h7 : s₁ = 7; · simp [h7] at h'
        rw [if_neg h7] at h'
        by_cases hp : 8 ≤ s₁ ∧ s₁ < 8 + 2 * (putPeers G pid).length
        · rw [dif_pos hp] at h'; split at h' <;> simp at h'
        rw [dif_neg hp] at h'
        by_cases h8 : s₁ = 8 + 2 * (putPeers G pid).length; · simp [h8] at h'
        rw [if_neg h8] at h'
        by_cases h9 : s₁ = 9 + 2 * (putPeers G pid).length; · simp [h9] at h'
        rw [if_neg h9] at h'
        by_cases h10 : s₁ = 10 + 2 * (putPeers G pid).length; · simp [h10] at h'
        rw [if_neg h10] at h'
        by_cases h11 : s₁ = 11 + 2 * (putPeers G pid).length; · simp [h11] at h'
        rw [if_neg h11] at h'
        by_cases hw : 12 + 2 * (putPeers G pid).length ≤ s₁ ∧ s₁ < 12 + 2 * (putPeers G pid).length + 2 * G.W
        · rw [dif_pos hw] at h'; split at h' <;> simp at h'
        rw [dif_neg hw] at h'
        by_cases h12 : s₁ = 12 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h12] at h'
        rw [if_neg h12] at h'
        by_cases h13 : s₁ = 13 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h13] at h'
        rw [if_neg h13] at h'
        by_cases h14 : s₁ = 14 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h14] at h'
        rw [if_neg h14] at h'
        by_cases h15 : s₁ = 15 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h15] at h'
        rw [if_neg h15] at h'
        by_cases h16 : s₁ = 16 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h16] at h'
        omega
      | some _ => rw [hc] at h'; cases h'
    have hc₂ : cursorAt G nbi r pid s₂ = none := heq.symm.trans hc
    have hm₂ : s₂ = maxStage G pid := by
      by_contra hlt
      have hlt' : s₂ < maxStage G pid := by omega
      unfold cursorAt at hc₂; dsimp only at hc₂
      unfold maxStage at hlt'
      by_cases h0 : s₂ = 0; · simp [h0] at hc₂
      rw [if_neg h0] at hc₂
      by_cases h1 : s₂ = 1; · simp [h1] at hc₂
      rw [if_neg h1] at hc₂
      by_cases h2 : s₂ = 2; · simp [h2] at hc₂
      rw [if_neg h2] at hc₂
      by_cases h3 : s₂ = 3; · simp [h3] at hc₂
      rw [if_neg h3] at hc₂
      by_cases h4 : s₂ = 4; · simp [h4] at hc₂
      rw [if_neg h4] at hc₂
      by_cases h5 : s₂ = 5; · simp [h5] at hc₂
      rw [if_neg h5] at hc₂
      by_cases h6 : s₂ = 6; · simp [h6] at hc₂
      rw [if_neg h6] at hc₂
      by_cases h7 : s₂ = 7; · simp [h7] at hc₂
      rw [if_neg h7] at hc₂
      by_cases hp : 8 ≤ s₂ ∧ s₂ < 8 + 2 * (putPeers G pid).length
      · rw [dif_pos hp] at hc₂; split at hc₂ <;> simp at hc₂
      rw [dif_neg hp] at hc₂
      by_cases h8 : s₂ = 8 + 2 * (putPeers G pid).length; · simp [h8] at hc₂
      rw [if_neg h8] at hc₂
      by_cases h9 : s₂ = 9 + 2 * (putPeers G pid).length; · simp [h9] at hc₂
      rw [if_neg h9] at hc₂
      by_cases h10 : s₂ = 10 + 2 * (putPeers G pid).length; · simp [h10] at hc₂
      rw [if_neg h10] at hc₂
      by_cases h11 : s₂ = 11 + 2 * (putPeers G pid).length; · simp [h11] at hc₂
      rw [if_neg h11] at hc₂
      by_cases hw : 12 + 2 * (putPeers G pid).length ≤ s₂ ∧ s₂ < 12 + 2 * (putPeers G pid).length + 2 * G.W
      · rw [dif_pos hw] at hc₂; split at hc₂ <;> simp at hc₂
      rw [dif_neg hw] at hc₂
      by_cases h12 : s₂ = 12 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h12] at hc₂
      rw [if_neg h12] at hc₂
      by_cases h13 : s₂ = 13 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h13] at hc₂
      rw [if_neg h13] at hc₂
      by_cases h14 : s₂ = 14 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h14] at hc₂
      rw [if_neg h14] at hc₂
      by_cases h15 : s₂ = 15 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h15] at hc₂
      rw [if_neg h15] at hc₂
      by_cases h16 : s₂ = 16 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h16] at hc₂
      omega
    exact hne (hm₁.trans hm₂.symm)
  | some cur =>
    cases cur with
    | ready pc =>
      let pcStage : PC G → Nat
        | .resetSig => 0
        | .barAllWait => 2
        | .gridArrive => 4
        | .gridWait => 6
        | .put idx => 8 + 2 * idx
        | .preWaitSyncArrive => 8 + 2 * (putPeers G pid).length
        | .preWaitSyncWait => 10 + 2 * (putPeers G pid).length
        | .waitSig idx => 12 + 2 * (putPeers G pid).length + 2 * idx
        | .postWaitSyncArrive => 12 + 2 * (putPeers G pid).length + 2 * G.W
        | .postWaitSyncWait => 14 + 2 * (putPeers G pid).length + 2 * G.W
        | .reduce => 16 + 2 * (putPeers G pid).length + 2 * G.W
      have hpcOf : ∀ s, initStage G pid ≤ s ∧ s ≤ maxStage G pid →
          cursorAt G nbi r pid s = some (.ready pc) → s = pcStage pc := by
        intro s hb hcs
        unfold cursorAt at hcs; dsimp only at hcs
        by_cases h0 : s = 0; · rw [if_pos h0] at hcs; cases hcs; exact h0
        rw [if_neg h0] at hcs
        by_cases h1 : s = 1; · rw [if_pos h1] at hcs; cases hcs
        rw [if_neg h1] at hcs
        by_cases h2 : s = 2; · rw [if_pos h2] at hcs; cases hcs; exact h2
        rw [if_neg h2] at hcs
        by_cases h3 : s = 3; · rw [if_pos h3] at hcs; cases hcs
        rw [if_neg h3] at hcs
        by_cases h4 : s = 4; · rw [if_pos h4] at hcs; cases hcs; exact h4
        rw [if_neg h4] at hcs
        by_cases h5 : s = 5; · rw [if_pos h5] at hcs; cases hcs
        rw [if_neg h5] at hcs
        by_cases h6 : s = 6; · rw [if_pos h6] at hcs; cases hcs; exact h6
        rw [if_neg h6] at hcs
        by_cases h7 : s = 7; · rw [if_pos h7] at hcs; cases hcs
        rw [if_neg h7] at hcs
        by_cases hp : 8 ≤ s ∧ s < 8 + 2 * (putPeers G pid).length
        · rw [dif_pos hp] at hcs
          by_cases hev : (s - 8) % 2 = 0
          · rw [if_pos hev] at hcs; cases hcs; simp only [pcStage]; omega
          · rw [if_neg hev] at hcs; cases hcs
        rw [dif_neg hp] at hcs
        by_cases h8 : s = 8 + 2 * (putPeers G pid).length; · rw [if_pos h8] at hcs; cases hcs; exact h8
        rw [if_neg h8] at hcs
        by_cases h9 : s = 9 + 2 * (putPeers G pid).length; · rw [if_pos h9] at hcs; cases hcs
        rw [if_neg h9] at hcs
        by_cases h10 : s = 10 + 2 * (putPeers G pid).length; · rw [if_pos h10] at hcs; cases hcs; exact h10
        rw [if_neg h10] at hcs
        by_cases h11 : s = 11 + 2 * (putPeers G pid).length; · rw [if_pos h11] at hcs; cases hcs
        rw [if_neg h11] at hcs
        by_cases hw : 12 + 2 * (putPeers G pid).length ≤ s ∧ s < 12 + 2 * (putPeers G pid).length + 2 * G.W
        · rw [dif_pos hw] at hcs
          by_cases hev : (s - (12 + 2 * (putPeers G pid).length)) % 2 = 0
          · rw [if_pos hev] at hcs; cases hcs; simp only [pcStage]; omega
          · rw [if_neg hev] at hcs; cases hcs
        rw [dif_neg hw] at hcs
        by_cases h12 : s = 12 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h12] at hcs; cases hcs; exact h12
        rw [if_neg h12] at hcs
        by_cases h13 : s = 13 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h13] at hcs; cases hcs
        rw [if_neg h13] at hcs
        by_cases h14 : s = 14 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h14] at hcs; cases hcs; exact h14
        rw [if_neg h14] at hcs
        by_cases h15 : s = 15 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h15] at hcs; cases hcs
        rw [if_neg h15] at hcs
        by_cases h16 : s = 16 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h16] at hcs; cases hcs; exact h16
        rw [if_neg h16] at hcs; cases hcs
      exact hne ((hpcOf s₁ hb₁ hc).trans (hpcOf s₂ hb₂ (heq.symm.trans hc)).symm)
    | waiting h t k =>
      obtain ⟨_, _, _, hc₁⟩ := cursorAt_waiting_cases hb₁ hc
      obtain ⟨_, _, _, hc₂⟩ := cursorAt_waiting_cases hb₂ (heq.symm.trans hc)
      rcases hc₁ with ⟨hs1, _, hh1⟩ | ⟨hs1, _, hh1⟩ | ⟨hs1, hh1⟩ | ⟨hs1, hh1⟩ |
        ⟨i1, hi1, hs1, hh1⟩ | ⟨hs1, hh1⟩ | ⟨hs1, hh1⟩ | ⟨i1, hi1, hs1, hh1⟩ | ⟨hs1, hh1⟩ | ⟨hs1, hh1⟩ <;>
        rcases hc₂ with ⟨hs2, _, hh2⟩ | ⟨hs2, _, hh2⟩ | ⟨hs2, hh2⟩ | ⟨hs2, hh2⟩ |
          ⟨i2, hi2, hs2, hh2⟩ | ⟨hs2, hh2⟩ | ⟨hs2, hh2⟩ | ⟨i2, hi2, hs2, hh2⟩ | ⟨hs2, hh2⟩ | ⟨hs2, hh2⟩
      all_goals try (exact hne (hs1.trans hs2.symm))
      all_goals rw [hh1] at hh2
      all_goals try (simp [barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv, putEv,
        preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
        barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hh2)
      · -- put vs put
        obtain ⟨_, hpeer⟩ := putTransfer_inj hh2
        have hp1 := (peerPos_putPeers_getElem hi1).2
        have hp2 := (peerPos_putPeers_getElem hi2).2
        rw [hpeer] at hp1
        exact hne (by omega)
      · -- waitSig vs waitSig
        obtain ⟨_, hsrc⟩ := symmSigAddr_inj hh2
        have : i1 = i2 := congrArg Fin.val hsrc
        exact hne (by omega)

/-- Ghost progress budget: remaining agent stage steps plus undelivered transfers. -/
private def remaining (G : Geom) (st : Fin G.W → Fin G.numCtas → Nat)
    (deliv : Fin G.W → Fin G.W → Bool) : Nat :=
  (∑ r : Fin G.W, ∑ pid : Fin G.numCtas, (maxStage G pid - st r pid)) +
  (∑ s' : Fin G.W, ∑ d' : Fin G.W, if deliv s' d' = true then 0 else 1)

private def totalBudget (G : Geom) : Nat :=
  remaining G (fun _ pid => initStage G pid) (fun _ _ => false)

private theorem sum_update_sub_lt {α : Type} [Fintype α] [DecidableEq α]
    (f g : α → Nat) (a : α) (hlt : f a < g a) :
    (∑ x : α, (g x - (if x = a then f a + 1 else f x))) < ∑ x : α, (g x - f x) := by
  have h1 : ∀ x : α, (g x - (if x = a then f a + 1 else f x)) ≤ (g x - f x) := by
    intro x; by_cases hx : x = a <;> (simp [hx]; try omega)
  have h2 : (g a - (if a = a then f a + 1 else f a)) < (g a - f a) := by simp; omega
  exact Finset.sum_lt_sum (fun x _ => h1 x) ⟨a, Finset.mem_univ a, h2⟩

private theorem sum_update_bool_lt {α : Type} [Fintype α] [DecidableEq α]
    (f : α → Bool) (a : α) (hf : f a = false) :
    (∑ x : α, if (if x = a then true else f x) = true then 0 else 1) <
      ∑ x : α, if f x = true then 0 else 1 := by
  have h1 : ∀ x : α, (if (if x = a then true else f x) = true then 0 else 1) ≤
      (if f x = true then 0 else 1) := by
    intro x; by_cases hx : x = a <;> simp [hx]
  have h2 : (if (if a = a then true else f a) = true then 0 else 1) <
      (if f a = true then 0 else 1) := by simp [hf]
  exact Finset.sum_lt_sum (fun x _ => h1 x) ⟨a, Finset.mem_univ a, h2⟩

/-- Every step from an `ARInvAt` configuration strictly decreases `remaining`. -/
private theorem inv_step_decreases {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s t : Config (PC G)} {c : Choice} {n : Nat}
    (hI : ∃ st deliv, ARInvAt G nbi w init s st deliv ∧ remaining G st deliv = n)
    (mv : step (launch G nbi w) s c t) :
    ∃ m < n, ∃ st' deliv', ARInvAt G nbi w init t st' deliv' ∧ remaining G st' deliv' = m := by
  obtain ⟨st, deliv, inv, rfl⟩ := hI
  obtain ⟨st', deliv', inv'⟩ := inv_step ⟨st, deliv, inv⟩ mv
  refine ⟨remaining G st' deliv', ?_, st', deliv', inv', rfl⟩
  cases mv with
  | @segment a pc seg mem atPC _ _ _ _ =>
    cases hw : who? G a with
    | none => rw [inv.pcInactive a hw] at atPC; cases atPC
    | some rp =>
      rcases rp with ⟨r, pid⟩
      have ha := eq_of_who? hw; subst ha
      have hcur : cursorAt G nbi r pid (st r pid) = some (.ready pc) := by rw [← inv.pcActive r pid]; exact atPC
      obtain ⟨hlt, hnext, _⟩ := cursorAt_segment_next (σ := s.mem) (inv.stBounds r pid) hcur
      have hst' : ∀ r' p', st' r' p' = if r' = r ∧ p' = pid then st r pid + 1 else st r' p' := by
        intro r' p'
        have hpc' := inv'.pcActive r' p'
        dsimp only at hpc'
        by_cases hsame : r' = r ∧ p' = pid
        · rcases hsame with ⟨rfl, rfl⟩
          simp only [Function.update_self, launch, who?_agent, hnext] at hpc'
          have := cursorAt_inj (inv'.stBounds r' p') (by have := inv.stBounds r' p'; omega) hpc'.symm
          simpa using this
        · have hne : agent G r' p' ≠ agent G r pid := fun h => hsame (agent_inj h)
          rw [Function.update_of_ne hne, inv.pcActive r' p'] at hpc'
          have := cursorAt_inj (inv'.stBounds r' p') (inv.stBounds r' p') hpc'.symm
          simpa [hsame] using this
      have hdel' : ∀ s' d', deliv' s' d' = deliv s' d' := by
        intro s' d'
        cases hd : deliv s' d' <;> cases hd' : deliv' s' d' <;> try rfl
        · obtain ⟨i, st0, _, _, hi⟩ := (inv'.delivPos s' d').1 hd'
          dsimp only at hi
          have ⟨_, hi'⟩ := snoc_eq_some_of_ne hi (by simp)
          have := ((inv.delivPos s' d').2 i st0 hi').1
          rw [hd] at this; cases this
        · obtain ⟨i, st0, _, _, hi⟩ := (inv.delivPos s' d').1 hd
          have := ((inv'.delivPos s' d').2 i st0 (snoc_lift hi)).1
          rw [hd'] at this; cases this
      unfold remaining
      have hsumD : (∑ s' : Fin G.W, ∑ d' : Fin G.W, if deliv' s' d' = true then 0 else 1) =
          (∑ s' : Fin G.W, ∑ d' : Fin G.W, if deliv s' d' = true then 0 else 1) := by
        refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun d' _ => by rw [hdel']
      rw [hsumD]
      apply Nat.add_lt_add_right
      refine Finset.sum_lt_sum (fun r' _ => ?_) ⟨r, Finset.mem_univ r, ?_⟩
      · by_cases hr : r' = r
        · subst hr
          refine Finset.sum_le_sum fun p' _ => ?_
          rw [hst' r' p']; by_cases hp : p' = pid <;> (simp [hp]; try omega)
        · refine le_of_eq (Finset.sum_congr rfl fun p' _ => ?_)
          rw [hst' r' p']; simp [hr]
      · have hinner : (∑ p' : Fin G.numCtas, (maxStage G p' - st' r p')) =
            (∑ p' : Fin G.numCtas, (maxStage G p' - (if p' = pid then st r pid + 1 else st r p'))) :=
          Finset.sum_congr rfl fun p' _ => by rw [hst' r p']; simp
        rw [hinner]
        exact sum_update_sub_lt (fun p' => st r p') (maxStage G) pid hlt
  | @fire a h t k final values atPC owned events =>
    cases hw : who? G a with
    | none => rw [inv.pcInactive a hw] at atPC; cases atPC
    | some rp =>
      rcases rp with ⟨r, pid⟩
      have ha := eq_of_who? hw; subst ha
      have hcur : cursorAt G nbi r pid (st r pid) = some (.waiting h t k) := by rw [← inv.pcActive r pid]; exact atPC
      obtain ⟨rfl, hcont, hlt, _⟩ := cursorAt_waiting_cases (inv.stBounds r pid) hcur
      obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv events
      have hst' : ∀ r' p', st' r' p' = if r' = r ∧ p' = pid then st r pid + 1 else st r' p' := by
        intro r' p'
        have hpc' := inv'.pcActive r' p'
        dsimp only at hpc'
        by_cases hsame : r' = r ∧ p' = pid
        · rcases hsame with ⟨rfl, rfl⟩
          rw [Function.update_self, hcont] at hpc'
          have := cursorAt_inj (inv'.stBounds r' p') (by have := inv.stBounds r' p'; omega) hpc'.symm
          simpa using this
        · have hne : agent G r' p' ≠ agent G r pid := fun h => hsame (agent_inj h)
          rw [Function.update_of_ne hne, inv.pcActive r' p'] at hpc'
          have := cursorAt_inj (inv'.stBounds r' p') (inv.stBounds r' p') hpc'.symm
          simpa [hsame] using this
      have hdel' : ∀ s' d', deliv' s' d' = deliv s' d' := by
        intro s' d'
        cases hd : deliv s' d' <;> cases hd' : deliv' s' d' <;> try rfl
        · obtain ⟨i, st0, _, _, hi⟩ := (inv'.delivPos s' d').1 hd'
          dsimp only at hi
          have ⟨_, hi'⟩ := snoc_eq_some_of_ne hi (by simp)
          have := ((inv.delivPos s' d').2 i st0 hi').1
          rw [hd] at this; cases this
        · obtain ⟨i, st0, _, _, hi⟩ := (inv.delivPos s' d').1 hd
          have := ((inv'.delivPos s' d').2 i st0 (snoc_lift hi)).1
          rw [hd'] at this; cases this
      unfold remaining
      have hsumD : (∑ s' : Fin G.W, ∑ d' : Fin G.W, if deliv' s' d' = true then 0 else 1) =
          (∑ s' : Fin G.W, ∑ d' : Fin G.W, if deliv s' d' = true then 0 else 1) := by
        refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun d' _ => by rw [hdel']
      rw [hsumD]
      apply Nat.add_lt_add_right
      refine Finset.sum_lt_sum (fun r' _ => ?_) ⟨r, Finset.mem_univ r, ?_⟩
      · by_cases hr : r' = r
        · subst hr
          refine Finset.sum_le_sum fun p' _ => ?_
          rw [hst' r' p']; by_cases hp : p' = pid <;> (simp [hp]; try omega)
        · refine le_of_eq (Finset.sum_congr rfl fun p' _ => ?_)
          rw [hst' r' p']; simp [hr]
      · have hinner : (∑ p' : Fin G.numCtas, (maxStage G p' - st' r p')) =
            (∑ p' : Fin G.numCtas, (maxStage G p' - (if p' = pid then st r pid + 1 else st r p'))) :=
          Finset.sum_congr rfl fun p' _ => by rw [hst' r p']; simp
        rw [hinner]
        exact sum_update_sub_lt (fun p' => st r p') (maxStage G) pid hlt
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    obtain ⟨s0, d0, hown, htr, _, hdelF, _, _⟩ := inv.pendShape o ho
    have hst' : ∀ r' p', st' r' p' = st r' p' := by
      intro r' p'
      have hpc' := inv'.pcActive r' p'
      dsimp only at hpc'
      rw [inv.pcActive r' p'] at hpc'
      exact cursorAt_inj (inv'.stBounds r' p') (inv.stBounds r' p') hpc'.symm
    have hdel' : ∀ s' d', deliv' s' d' = if s' = s0 ∧ d' = d0 then true else deliv s' d' := by
      intro s' d'
      by_cases hsd : s' = s0 ∧ d' = d0
      · rcases hsd with ⟨rfl, rfl⟩
        simp only [and_self, ↓reduceIte]
        have hi : (s.history ++ [.delivered o.owner o.transfer o.start])[s.history.length]? =
            some (.delivered (agent G s' (peerOwner G d')) (putTransfer G nbi s' d') o.start) := by
          rw [getElem?_snoc_eq, hown, htr]
        exact ((inv'.delivPos s' d').2 s.history.length o.start hi).1
      · simp only [hsd, ↓reduceIte]
        cases hd : deliv s' d' <;> cases hd' : deliv' s' d' <;> try rfl
        · obtain ⟨i, st0, _, _, hi⟩ := (inv'.delivPos s' d').1 hd'
          dsimp only at hi
          have hne : Occurrence.delivered o.owner o.transfer o.start ≠
              Occurrence.delivered (agent G s' (peerOwner G d')) (putTransfer G nbi s' d') st0 := by
            intro heq; simp only [Occurrence.delivered.injEq] at heq
            rw [htr] at heq; obtain ⟨hs, hd⟩ := putTransfer_inj heq.2.1; exact hsd ⟨hs.symm, hd.symm⟩
          have ⟨_, hi'⟩ := snoc_eq_some_of_ne hi hne
          have := ((inv.delivPos s' d').2 i st0 hi').1
          rw [hd] at this; cases this
        · obtain ⟨i, st0, _, _, hi⟩ := (inv.delivPos s' d').1 hd
          have := ((inv'.delivPos s' d').2 i st0 (snoc_lift hi)).1
          rw [hd'] at this; cases this
    unfold remaining
    have hsumS : (∑ r' : Fin G.W, ∑ p' : Fin G.numCtas, (maxStage G p' - st' r' p')) =
        (∑ r' : Fin G.W, ∑ p' : Fin G.numCtas, (maxStage G p' - st r' p')) := by
      refine Finset.sum_congr rfl fun r' _ => Finset.sum_congr rfl fun p' _ => by rw [hst']
    rw [hsumS]
    apply Nat.add_lt_add_left
    refine Finset.sum_lt_sum (fun s' _ => ?_) ⟨s0, Finset.mem_univ s0, ?_⟩
    · by_cases hs : s' = s0
      · subst hs
        refine Finset.sum_le_sum fun d' _ => ?_
        rw [hdel' s' d']; by_cases hd : d' = d0 <;> simp [hd]
      · refine le_of_eq (Finset.sum_congr rfl fun d' _ => ?_)
        rw [hdel' s' d']; simp [hs]
    · have hinner : (∑ d' : Fin G.W, if deliv' s0 d' = true then 0 else 1) =
          (∑ d' : Fin G.W, if (if d' = d0 then true else deliv s0 d') = true then 0 else 1) :=
        Finset.sum_congr rfl fun d' _ => by rw [hdel' s0 d']; simp
      rw [hinner]
      exact sum_update_bool_lt (fun d' => deliv s0 d') d0 hdelF

/-- No incomplete reachable configuration is terminal. -/
private theorem complete_of_terminal {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {cs : Schedule} {f : Config (PC G)}
    (run : Run (launch G nbi w) ((launch G nbi w).initial init) cs f)
    (term : ∀ c g, ¬ step (launch G nbi w) f c g) : Complete f := by
  obtain ⟨st, deliv, inv⟩ := inv_run run
  -- Step 1: pending must be empty, otherwise head can be delivered.
  have hpendEmpty : f.pending = [] := by
    cases hp : f.pending with
    | nil => rfl
    | cons o rest =>
      exfalso
      have ho : o ∈ f.pending := by rw [hp]; simp
      obtain ⟨s0, d0, hown, htr, hinit, hdelF, _, _⟩ := inv.pendShape o ho
      have hnoDup : ∀ other ∈ rest, other.transfer ≠ putTransfer G nbi s0 d0 := by
        intro other hmem heq
        have hcnt := inv.pendCount s0 d0
        have hge2 : 2 ≤ f.pending.countP (fun x => decide (x.transfer = putTransfer G nbi s0 d0)) := by
          rw [hp, List.countP_cons, if_pos (by simp [htr])]
          have hpos : 0 < rest.countP (fun x => decide (x.transfer = putTransfer G nbi s0 d0)) :=
            List.countP_pos_iff.mpr ⟨other, hmem, by simp [heq]⟩
          omega
        rw [hcnt] at hge2; split at hge2 <;> omega
      have hstep : step (launch G nbi w) f (.delivery o.start) _ :=
        step.deliver (pre := []) (post := rest) (o := o)
          (b := ⟨.word (symmSigAddr G d0 s0), .set, 1, .shmem .release⟩) (old := 0)
          hp (by rw [htr]; rfl) (fun h => by cases h)
          (fun prior _ hfb => by
            obtain ⟨caller, i, m, _, _, _, _, hfence⟩ := hfb.2.2.1
            exact no_shmem_fence_in_history inv i caller m hfence)
          (fun p hp' hdst => by
            rw [htr] at hdst; simp only [Counter.word.injEq] at hp'; subst hp'
            simp only [putTransfer, List.mem_map, List.mem_finRange, true_and] at hdst
            obtain ⟨e, he⟩ := hdst; exact symmBufAddr_ne_symmSigAddr d0 s0 d0 s0 e he)
          (by rw [hown, htr]; exact putTransfer_accessibleBy G nbi s0 d0 (peerOwner G d0))
          (fun k' p m hmem other hoth hdst => by
            have hoth' : other ∈ f.pending := by rw [hp]; exact List.mem_cons_of_mem o hoth
            obtain ⟨s1, d1, _, htr1, _, _, _, _⟩ := inv.pendShape other hoth'
            rw [htr1] at hdst
            simp only [putTransfer, List.mem_map, List.mem_finRange, true_and] at hdst
            obtain ⟨e1, rfl⟩ := hdst
            rw [htr] at hmem
            simp only [Event.accesses, putTransfer, List.mem_append, List.map_map, Function.comp_def, List.mem_map, List.mem_finRange,
              true_and] at hmem
            rcases hmem with (⟨e0, he0⟩ | hsrc) | hsig
            · have haddr := (Prod.mk.inj (Prod.mk.inj he0).2).1
              obtain ⟨hd', hs', _⟩ := symmBufAddr_inj haddr
              subst hd'; subst hs'
              exact hnoDup other hoth htr1
            · cases nbi
              · simp at hsrc
              · simp only [↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hsrc
                obtain ⟨e0, he0⟩ := hsrc
                have haddr := (Prod.mk.inj (Prod.mk.inj he0).2).1
                exact inputAddr_ne_symmBufAddr s0 d1 s1 e0 e1 haddr
            · simp only [Option.map_some, Option.getD_some, Bump.accesses, List.mem_singleton] at hsig
              have haddr := (Prod.mk.inj (Prod.mk.inj hsig).2).1
              exact symmBufAddr_ne_symmSigAddr d1 s1 d0 s0 e1 haddr)
      exact term _ _ hstep
  -- Step 2: no active agent can be at a ready cursor or an enabled waiting cursor.
  have hnotReady : ∀ r pid pc, f.pc (agent G r pid) ≠ some (.ready pc) := fun r pid pc hpc =>
    let ⟨g, hs⟩ := ready_has_step inv hpc; term _ _ hs
  have hnotEnabled : ∀ r pid h k, f.pc (agent G r pid) = some (.waiting h [] k) →
      BlockedGroup (launch G nbi w) (agent G r pid) f.toMachine [h] := fun r pid h k hpc => by
    rcases waiting_step_or_blocked inv hpc with ⟨g, hs⟩ | ⟨_, hblk⟩
    · exact (term _ _ hs).elim
    · exact hblk
  -- Helper: any stage < maxStage must be 3 (barAllWait), 7 (gridWait), or waitSig.
  have hstuck : ∀ r pid, st r pid = maxStage G pid ∨
      (st r pid = 3 ∧ pid = cta0 G) ∨
      st r pid = 7 ∨
      (∃ idx, idx < G.W ∧ st r pid = 12 + 2 * (putPeers G pid).length + 2 * idx + 1) := by
    intro r pid
    have hb := inv.stBounds r pid
    by_cases hm : st r pid = maxStage G pid; · exact Or.inl hm
    have hlt : st r pid < maxStage G pid := by omega
    cases hc : f.pc (agent G r pid) with
    | none =>
      exfalso
      rw [inv.pcActive r pid] at hc
      have := cursorAt_inj hb ⟨by unfold initStage maxStage; split <;> omega, le_refl _⟩
        (hc.trans (cursorAt_maxStage G nbi r pid).symm)
      exact hm this
    | some cur =>
      cases cur with
      | ready pc => exact (hnotReady r pid pc hc).elim
      | waiting h t k =>
        have hcur : cursorAt G nbi r pid (st r pid) = some (.waiting h t k) := by
          rw [← inv.pcActive r pid]; exact hc
        obtain ⟨rfl, _, _, hcases⟩ := cursorAt_waiting_cases hb hcur
        have hblk := hnotEnabled r pid h k hc
        rcases hcases with ⟨hst1, rfl, rfl⟩ | ⟨hst3, rfl, rfl⟩ | ⟨hst5, rfl⟩ | ⟨hst7, rfl⟩ |
          ⟨idx, hidx, hstPut, rfl⟩ | ⟨hst9, rfl⟩ | ⟨hst11, rfl⟩ | ⟨idx, hidx, hstWait, rfl⟩ |
          ⟨hst13, rfl⟩ | ⟨hst15, rfl⟩
        · exfalso
          exact term _ _ (mk_singleton_fire_step hc rfl
            (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, barAllArriveEv, barAllCounter, barAllCounter])
            (by simp [Event.accesses, Bump.accesses, barAllArriveEv, barAllCounter])
            (by rintro (⟨_, _, i, mode, _, _, _, _, _, _, hfence, _⟩ | ⟨_, old, hold, _⟩)
                · exact no_shmem_fence_in_history inv i _ mode hfence
                · rw [hpendEmpty] at hold; cases hold)
            (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount f.trace barAllCounter)
              (fun _ => by simp [Machine.count?, barAllCounter]))).choose_spec
        · exact Or.inr (Or.inl ⟨hst3, rfl⟩)
        · exfalso
          exact term _ _ (mk_singleton_fire_step hc rfl
            (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, gridArriveEv, gridBarCounter, gridBarCounter])
            (by simp [Event.accesses, Bump.accesses, gridArriveEv, gridBarCounter])
            (not_pendingFence_of_no_shmem_bump inv _ (by simp [gridArriveEv]))
            (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount f.trace (gridBarCounter r))
              (fun _ => by simp [Machine.count?, gridBarCounter]))).choose_spec
        · exact Or.inr (Or.inr (Or.inl hst7))
        · exfalso
          have := waiting_step_or_blocked inv hc
          -- put always fires
          set peer := (putPeers G pid)[idx]'hidx
          exact term _ _ (mk_singleton_fire_step hc rfl
            (fun k' p m hmem => by
              simp only [putEv, Event.accesses, putTransfer, List.map_map, Function.comp_def] at hmem
              cases nbi
              · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hmem
                obtain ⟨e, he⟩ := hmem; cases he
                simp [AccessibleAt, Accessible, inputAddr, putEv, agent, cta, Agent.rankOf]
              · simp at hmem)
            (fun k' p m hmem => by
              simp only [putEv, Event.accesses, putTransfer, List.map_map, Function.comp_def] at hmem
              cases nbi
              · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hmem
                obtain ⟨e, he⟩ := hmem; cases he
                exact inv_not_inFlight_nonBuf inv (fun s' d' e' => inputAddr_ne_symmBufAddr r s' d' e e')
              · simp at hmem)
            (not_pendingFence_of_no_shmem_bump inv _ (by simp [putEv]))
            (Fire.initiate _ _ (by simp [putTransfer]))).choose_spec
        · exfalso
          exact term _ _ (mk_singleton_fire_step hc rfl
            (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, preWaitArriveEv, preWaitPhaseCounter, preWaitPhaseCounter])
            (by simp [Event.accesses, Bump.accesses, preWaitArriveEv, preWaitPhaseCounter])
            (not_pendingFence_of_no_shmem_bump inv _ (by simp [preWaitArriveEv]))
            (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount f.trace (preWaitPhaseCounter G r pid))
              (fun _ => by simp [Machine.count?, preWaitPhaseCounter]))).choose_spec
        · exfalso -- preWaitWait has count = 1 >= 1!
          have hval : Counter.value (launch G nbi w).initialCount f.trace (preWaitPhaseCounter G r pid) = 1 := by
            rw [inv.preWaitVal r pid, if_pos (by omega)]
          exact term _ _ (mk_singleton_fire_step hc rfl
            (by simp [Event.AccessibleBy, Event.accesses, preWaitWaitEv, preWaitPhaseCounter, preWaitPhaseCounter])
            (by simp [Event.accesses, preWaitWaitEv, preWaitPhaseCounter])
            (not_pendingFence_of_no_shmem_bump inv _ (by simp [preWaitWaitEv]))
            (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, preWaitPhaseCounter]; exact hval) (by simp [Cmp.holds]))).choose_spec
        · exact Or.inr (Or.inr (Or.inr ⟨idx, hidx, hstWait⟩))
        · exfalso
          exact term _ _ (mk_singleton_fire_step hc rfl
            (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, postWaitArriveEv, postWaitPhaseCounter, postWaitPhaseCounter])
            (by simp [Event.accesses, Bump.accesses, postWaitArriveEv, postWaitPhaseCounter])
            (not_pendingFence_of_no_shmem_bump inv _ (by simp [postWaitArriveEv]))
            (Fire.bump _ _ (Counter.value (launch G nbi w).initialCount f.trace (postWaitPhaseCounter G r pid))
              (fun _ => by simp [Machine.count?, postWaitPhaseCounter]))).choose_spec
        · exfalso -- postWaitWait has count = 1 >= 1!
          have hval : Counter.value (launch G nbi w).initialCount f.trace (postWaitPhaseCounter G r pid) = 1 := by
            rw [inv.postWaitVal r pid, if_pos (by omega)]
          exact term _ _ (mk_singleton_fire_step hc rfl
            (by simp [Event.AccessibleBy, Event.accesses, postWaitWaitEv, postWaitPhaseCounter, postWaitPhaseCounter])
            (by simp [Event.accesses, postWaitWaitEv, postWaitPhaseCounter])
            (not_pendingFence_of_no_shmem_bump inv _ (by simp [postWaitWaitEv]))
            (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, postWaitPhaseCounter]; exact hval) (by simp [Cmp.holds]))).choose_spec
  -- Step 3: Rule out 3 (barAllWait)
  have hno3 : ∀ r, st r (cta0 G) ≠ 3 := by
    intro r h3
    have hall2 : ∀ q : Fin G.W, 2 ≤ st q (cta0 G) := fun q => by
      rcases hstuck q (cta0 G) with hm | ⟨hq3, _⟩ | hq7 | ⟨_, _, hqw⟩
      · unfold maxStage at hm; omega
      · omega
      · omega
      · omega
    have hval : Counter.value (launch G nbi w).initialCount f.trace barAllCounter = G.W := by
      rw [inv.barAllVal]
      have hcongr : (List.finRange G.W).countP (fun q => decide (2 ≤ st q (cta0 G))) =
          (List.finRange G.W).length := List.countP_eq_length.mpr (fun q _ => by simp [hall2 q])
      rw [hcongr, List.length_finRange]
    have hpc : f.pc (agent G r (cta0 G)) = some (.waiting (barAllWaitEv G r) [] (fun _ => .gridArrive)) := by
      rw [inv.pcActive r (cta0 G), h3]; simp [cursorAt]
    exact term _ _ (mk_singleton_fire_step hpc rfl
      (by simp [Event.AccessibleBy, Event.accesses, barAllWaitEv, barAllCounter, barAllCounter])
      (by simp [Event.accesses, barAllWaitEv, barAllCounter])
      (not_pendingFence_of_no_shmem_bump inv _ (by simp [barAllWaitEv]))
      (Fire.wait _ _ _ _ _ G.W (by simp [Machine.count?, barAllCounter]; exact hval) (by simp [Cmp.holds]))).choose_spec
  -- Step 4: Rule out 7 (gridWait)
  have hno7 : ∀ r pid, st r pid ≠ 7 := by
    intro r pid h7
    have hall6 : ∀ p' : Fin G.numCtas, 6 ≤ st r p' := fun p' => by
      rcases hstuck r p' with hm | ⟨hp3, hpid0⟩ | hp7 | ⟨_, _, hpw⟩
      · unfold maxStage at hm; omega
      · subst hpid0; exact (hno3 r hp3).elim
      · omega
      · omega
    have hval : Counter.value (launch G nbi w).initialCount f.trace (gridBarCounter r) = G.numCtas := by
      rw [inv.gridBarVal r]
      have hcongr : (List.finRange G.numCtas).countP (fun p => decide (6 ≤ st r p)) =
          (List.finRange G.numCtas).length := List.countP_eq_length.mpr (fun p _ => by simp [hall6 p])
      rw [hcongr, List.length_finRange]
    have hpc : f.pc (agent G r pid) = some (.waiting (gridWaitEv G r pid) [] (fun _ => nextPutPC G pid 0)) := by
      rw [inv.pcActive r pid, h7]; simp [cursorAt]
    exact term _ _ (mk_singleton_fire_step hpc rfl
      (by simp [Event.AccessibleBy, Event.accesses, gridWaitEv, gridBarCounter, gridBarCounter])
      (by simp [Event.accesses, gridWaitEv, gridBarCounter])
      (not_pendingFence_of_no_shmem_bump inv _ (by simp [gridWaitEv]))
      (Fire.wait _ _ _ _ _ G.numCtas (by simp [Machine.count?, gridBarCounter]; exact hval) (by simp [Cmp.holds]))).choose_spec
  -- Step 5: Every agent has passed putDoneStage, so with pending = [], all deliv = true!
  have hallDeliv : ∀ s' d', deliv s' d' = true := by
    intro s' d'
    have hge : putDoneStage G d' ≤ st s' (peerOwner G d') := by
      have hle := putDoneStage_le_preWait G d'
      rcases hstuck s' (peerOwner G d') with hm | ⟨h3, hp0⟩ | h7 | ⟨_, _, hw⟩
      · unfold maxStage at hm; omega
      · rw [hp0] at h3; exact (hno3 s' h3).elim
      · exact (hno7 s' (peerOwner G d') h7).elim
      · omega
    have hcnt := inv.pendCount s' d'
    rw [hpendEmpty] at hcnt
    simp only [List.countP_nil] at hcnt
    cases hd : deliv s' d' with
    | true => rfl
    | false => simp [hge, hd] at hcnt
  -- Step 6: Rule out waitSig, so every agent is at maxStage!
  have hallMax : ∀ r pid, st r pid = maxStage G pid := by
    intro r pid
    rcases hstuck r pid with hm | ⟨h3, hp0⟩ | h7 | ⟨idx, hidx, hw⟩
    · exact hm
    · subst hp0; exact (hno3 r h3).elim
    · exact (hno7 r pid h7).elim
    · exfalso
      set src : Fin G.W := ⟨idx, hidx⟩
      have hcur : cursorAt G nbi r pid (st r pid) =
          some (.waiting (waitSigEv G r pid src) [] (fun _ => nextWaitPC G (idx + 1))) := by
        rw [hw]; unfold cursorAt; dsimp only
        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
            if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
            dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
            if_neg (by omega), dif_pos (by omega), if_neg (by omega)]
        have hd2 : (12 + 2 * (putPeers G pid).length + 2 * idx + 1 - (12 + 2 * (putPeers G pid).length)) / 2 = idx := by omega
        simp only [hd2, src]
      have hpc : f.pc (agent G r pid) =
          some (.waiting (waitSigEv G r pid src) [] (fun _ => nextWaitPC G (idx + 1))) := by
        rw [inv.pcActive r pid]; exact hcur
      have hsig : f.mem.cell (symmSigAddr G r src) = .of .nat 1 := by
        have h := inv.symmSigMem r src; rw [hallDeliv src r] at h; simpa using h
      exact term _ _ (mk_singleton_fire_step hpc rfl
        (fun k' p m hmem => by
          simp only [waitSigEv, Event.accesses, List.mem_singleton] at hmem; cases hmem
          simp [AccessibleAt, Accessible, symmSigAddr, waitSigEv, agent, cta, Agent.rankOf])
        (fun k' p m hmem => by
          simp only [waitSigEv, Event.accesses, List.mem_singleton] at hmem; cases hmem
          exact inv_not_inFlight_nonBuf inv (fun s' d' e' => (symmBufAddr_ne_symmSigAddr s' d' r src e').symm))
        (not_pendingFence_of_no_shmem_bump inv _ (by simp [waitSigEv]))
        (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hsig, MemCell.readAs_of_same]) (by simp [Cmp.holds]))).choose_spec
  refine ⟨fun a => ?_, fun o ho => by rw [hpendEmpty] at ho; cases ho⟩
  cases hw : who? G a with
  | none => exact inv.pcInactive a hw
  | some rp =>
    rcases rp with ⟨r, pid⟩
    rw [eq_of_who? hw, inv.pcActive r pid, hallMax r pid, cursorAt_maxStage]

theorem canComplete (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (launch G nbi w) init :=
  canComplete_of_bounded (totalBudget G)
    (fun _ _ run =>
      Run.length_le_of_decreasing
        (fun s n => ∃ st deliv, ARInvAt G nbi w init s st deliv ∧ remaining G st deliv = n)
        (fun hI mv => inv_step_decreases hI mv)
        run ⟨fun _ pid => initStage G pid, fun _ _ => false, invAt_initial G nbi w init, rfl⟩)
    (fun _ _ run term => complete_of_terminal run term)

/-! ## Data-Race Freedom: `drf` -/

/-- Direct PO edge between two history positions belonging to the same CTA program. -/
private theorem hb_po {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

/-- Direct delivery edge from `initiate t` at `i` to `delivered a t i` at `j`. -/
private theorem hb_deliver {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {t : Transfer} {e : Emission}
    (hlt : i < j) (hi : h[i]? = some (.issued a e)) (he : e = ⟨a, .initiate t, .noValue⟩)
    (hj : h[j]? = some (.delivered a t i)) :
    HB l h p i j :=
  .single ⟨_, _, hi, hj, hlt, Or.inr (Or.inr (Or.inl ⟨a, t, by simp [Occurrence.event?, he], rfl⟩))⟩

/-- `RoundEdge` for `barAllCounter` between `barAllArrive` at `i` and `barAllWait` at `j`. -/
private theorem hb_round_barAll {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {p : Addr} {q₁ q₂ : Fin G.W} {i j : Nat}
    (hi : s.history[i]? = some (.issued (agent G q₁ (cta0 G)) (barAllArriveEv G q₁)))
    (hj : s.history[j]? = some (.issued (agent G q₂ (cta0 G)) (barAllWaitEv G q₂))) :
    HB (launch G nbi w) s.history p i j := by
  have hlt : i < j := inv.ordBarArrBarWait q₂ q₁ i j hi hj
  have h4 : 4 ≤ st q₂ (cta0 G) := (inv.barAllWaitPos q₂).2 j hj
  have hall2 : ∀ q : Fin G.W, 2 ≤ st q (cta0 G) := inv.barAllMono q₂ h4
  refine .single ⟨_, _, hi, hj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨barAllCounter, agent G q₁ (cta0 G), agent G q₂ (cta0 G), .shmem .release, .shmem .acquire,
    barAllRoster G, 1, trivial, rfl, barAllRoster_nodup G,
    List.mem_map.mpr ⟨q₁, List.mem_finRange q₁, rfl⟩,
    List.mem_map.mpr ⟨q₂, List.mem_finRange q₂, rfl⟩,
    rfl, Nat.zero_lt_one, hlt,
    by rw [hi]; rfl,
    by rw [hj]; simp [Occurrence.event?, barAllWaitEv, barAllRoster],
    ?_, ?_, by simp [launch, Mode.Pairs, MemOrder.releases, MemOrder.acquires]⟩
  · -- Only barAllArrive bumps barAllCounter
    intro x hx ae hae b hb hc
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp (List.mem_of_mem_take hx)
    have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
    rcases inv.validHist k _ hk' with
      ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨r', he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
      ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
    all_goals rw [he] at hae; simp only [Occurrence.event?, Option.mem_def, Option.some.injEq, reduceCtorEq] at hae
    all_goals subst hae
    all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv, putEv, putTransfer,
      preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
      barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hb
    all_goals subst hb
    all_goals simp [barAllCounter] at hc
    exact ⟨List.mem_map.mpr ⟨r', List.mem_finRange r', rfl⟩, rfl⟩
  · -- Arrivals count = 1 at i+1 for q₁, and ≥ 1 at j for every roster member
    have hcount_eq : ∀ (n : Nat) (who : Agent),
        ((s.history.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨barAllCounter, .add, 1, .shmem .release⟩)) =
        (s.history.take n).countP
          (fun oc => decide (∃ ae, oc.event? = some ae ∧ ae.1 = who ∧ ae.2.bump? = some ⟨barAllCounter, .add, 1, .shmem .release⟩)) := by
      intro n who
      generalize s.history.take n = l
      induction l with
      | nil => rfl
      | cons x xs ih =>
        cases hx : x.event? with
        | none =>
          simp only [List.filterMap_cons, hx, List.countP_cons, reduceCtorEq, false_and, exists_false,
            decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
          exact ih
        | some ae =>
          simp only [List.filterMap_cons, hx, List.countP_cons, Option.some.injEq, exists_eq_left', ih]
    constructor
    · dsimp only; rw [hcount_eq]
      have hlen : i < (s.history.take (i + 1)).length := by
        have := lt_length_of_getElem?_eq_some hi; simp [List.length_take]; omega
      refine countP_one_of_unique (s.history.take (i + 1)) _ i hlen ?_
      intro k oc hk
      have hlt_k : k < i + 1 := by
        have := lt_length_of_getElem?_eq_some hk; simp [List.length_take] at this; omega
      have hk' : s.history[k]? = some oc := by rwa [List.getElem?_take_of_lt hlt_k] at hk
      simp only [decide_eq_true_eq]
      constructor
      · rintro ⟨ae, hev, hact, hbmp⟩
        rcases inv.validHist k oc hk' with
          ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨r', rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
          ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
        all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
        all_goals subst hev
        all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv, putEv, putTransfer,
          preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
          barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
        obtain ⟨rfl, _⟩ := agent_inj hact
        exact inv.barAllArrUnique r' k i hk' hi
      · rintro rfl; rw [hi] at hk'; cases hk'; exact ⟨_, rfl, rfl, rfl⟩
    · intro who hwho
      obtain ⟨q', _, rfl⟩ := List.mem_map.mp hwho
      obtain ⟨idx, hidx⟩ := (inv.barAllArrPos q').1 (hall2 q')
      have hidx_lt : idx < j := inv.ordBarArrBarWait q₂ q' idx j hidx hj
      dsimp only; rw [hcount_eq]
      have hmem : Occurrence.issued (agent G q' (cta0 G)) (barAllArriveEv G q') ∈ s.history.take j := by
        have hget : (s.history.take j)[idx]? = some (Occurrence.issued (agent G q' (cta0 G)) (barAllArriveEv G q')) := by
          rw [List.getElem?_take_of_lt hidx_lt]; exact hidx
        exact List.mem_of_getElem? hget
      have hpos : 0 < (s.history.take j).countP
          (fun oc => decide (∃ ae, oc.event? = some ae ∧ ae.1 = agent G q' (cta0 G) ∧
            ae.2.bump? = some ⟨barAllCounter, .add, 1, .shmem .release⟩)) :=
        List.countP_pos_iff.mpr ⟨_, hmem, by simp [Occurrence.event?, Event.bump?, barAllArriveEv]⟩
      omega

/-- `RoundEdge` for `gridBarCounter r` between `gridArrive` at `i` and `gridWait` at `j`. -/
private theorem hb_round_gridBar {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {p : Addr} {r : Fin G.W} {p₁ p₂ : Fin G.numCtas} {i j : Nat}
    (hi : s.history[i]? = some (.issued (agent G r p₁) (gridArriveEv G r p₁)))
    (hj : s.history[j]? = some (.issued (agent G r p₂) (gridWaitEv G r p₂))) :
    HB (launch G nbi w) s.history p i j := by
  have hlt : i < j := inv.ordGridArrGridWait r p₁ p₂ i j hi hj
  have h8 : 8 ≤ st r p₂ := (inv.gridWaitPos r p₂).2 j hj
  have hall6 : ∀ p' : Fin G.numCtas, 6 ≤ st r p' := inv.gridBarMono r p₂ h8
  refine .single ⟨_, _, hi, hj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBarCounter r, agent G r p₁, agent G r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
    gridBarRoster G r, 1, trivial,
    by simp [launch, launchRoster, gridBarCounter, r.isLt],
    gridBarRoster_nodup G r,
    List.mem_map.mpr ⟨p₁, List.mem_finRange p₁, rfl⟩,
    List.mem_map.mpr ⟨p₂, List.mem_finRange p₂, rfl⟩,
    rfl, Nat.zero_lt_one, hlt,
    by rw [hi]; rfl,
    by rw [hj]; simp [Occurrence.event?, gridWaitEv, gridBarRoster],
    ?_, ?_,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, agent, cta, Agent.rankOf]⟩
  · intro x hx ae hae b hb hc
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp (List.mem_of_mem_take hx)
    have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
    rcases inv.validHist k _ hk' with
      ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨r', pid', he⟩ | ⟨_, _, he⟩ |
      ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
    all_goals rw [he] at hae; simp only [Occurrence.event?, Option.mem_def, Option.some.injEq, reduceCtorEq] at hae
    all_goals subst hae
    all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv, putEv, putTransfer,
      preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
      barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hb
    all_goals subst hb
    all_goals simp [gridBarCounter] at hc
    have hr' : r' = r := Fin.ext hc
    subst hr'
    exact ⟨List.mem_map.mpr ⟨pid', List.mem_finRange pid', rfl⟩, rfl⟩
  · have hcount_eq : ∀ (n : Nat) (who : Agent),
        ((s.history.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBarCounter r, .add, 1, .atomic .gpu .release⟩)) =
        (s.history.take n).countP
          (fun oc => decide (∃ ae, oc.event? = some ae ∧ ae.1 = who ∧ ae.2.bump? = some ⟨gridBarCounter r, .add, 1, .atomic .gpu .release⟩)) := by
      intro n who
      generalize s.history.take n = l
      induction l with
      | nil => rfl
      | cons x xs ih =>
        cases hx : x.event? with
        | none =>
          simp only [List.filterMap_cons, hx, List.countP_cons, reduceCtorEq, false_and, exists_false,
            decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
          exact ih
        | some ae =>
          simp only [List.filterMap_cons, hx, List.countP_cons, Option.some.injEq, exists_eq_left', ih]
    constructor
    · dsimp only; rw [hcount_eq]
      have hlen : i < (s.history.take (i + 1)).length := by
        have := lt_length_of_getElem?_eq_some hi; simp [List.length_take]; omega
      refine countP_one_of_unique (s.history.take (i + 1)) _ i hlen ?_
      intro k oc hk
      have hlt_k : k < i + 1 := by
        have := lt_length_of_getElem?_eq_some hk; simp [List.length_take] at this; omega
      have hk' : s.history[k]? = some oc := by rwa [List.getElem?_take_of_lt hlt_k] at hk
      simp only [decide_eq_true_eq]
      constructor
      · rintro ⟨ae, hev, hact, hbmp⟩
        rcases inv.validHist k oc hk' with
          ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨r', pid', rfl⟩ | ⟨_, _, rfl⟩ |
          ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
        all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
        all_goals subst hev
        all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv, putEv, putTransfer,
          preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
          barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
        obtain ⟨rfl, rfl⟩ := agent_inj hact
        exact inv.gridArrUnique r' pid' k i hk' hi
      · rintro rfl; rw [hi] at hk'; cases hk'; exact ⟨_, rfl, rfl, rfl⟩
    · intro who hwho
      obtain ⟨p', _, rfl⟩ := List.mem_map.mp hwho
      obtain ⟨idx, hidx⟩ := (inv.gridArrPos r p').1 (hall6 p')
      have hidx_lt : idx < j := inv.ordGridArrGridWait r p' p₂ idx j hidx hj
      dsimp only; rw [hcount_eq]
      have hmem : Occurrence.issued (agent G r p') (gridArriveEv G r p') ∈ s.history.take j := by
        have hget : (s.history.take j)[idx]? = some (Occurrence.issued (agent G r p') (gridArriveEv G r p')) := by
          rw [List.getElem?_take_of_lt hidx_lt]; exact hidx
        exact List.mem_of_getElem? hget
      have hpos : 0 < (s.history.take j).countP
          (fun oc => decide (∃ ae, oc.event? = some ae ∧ ae.1 = agent G r p' ∧
            ae.2.bump? = some ⟨gridBarCounter r, .add, 1, .atomic .gpu .release⟩)) :=
        List.countP_pos_iff.mpr ⟨_, hmem, by simp [Occurrence.event?, Event.bump?, gridArriveEv]⟩
      omega

/-- Ordering chain: `resetSig d` happens before `deliv src d` for any cell `p`. -/
private theorem hb_reset_deliv {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {p : Addr} {src dst : Fin G.W} {i j st0 : Nat}
    (hi : s.history[i]? = some (.segment (agent G dst (cta0 G)) ∅ {q | isResetSigCell G dst q = true}))
    (hj : s.history[j]? = some (.delivered (agent G src (peerOwner G dst)) (putTransfer G nbi src dst) st0)) :
    i < j ∧ HB (launch G nbi w) s.history p i j := by
  obtain ⟨hdel, hst0_lt, hput⟩ := (inv.delivPos src dst).2 j st0 hj
  have hput_ge : putDoneStage G dst ≤ st src (peerOwner G dst) := inv.delivImpliesInit src dst hdel
  have h8 : 8 ≤ st src (peerOwner G dst) := by unfold putDoneStage at hput_ge; omega
  obtain ⟨igw, hgw⟩ := (inv.gridWaitPos src (peerOwner G dst)).1 h8
  have h6 : 6 ≤ st src (cta0 G) := inv.gridBarMono src (peerOwner G dst) h8 (cta0 G)
  obtain ⟨iga, hga⟩ := (inv.gridArrPos src (cta0 G)).1 h6
  have h4 : 4 ≤ st src (cta0 G) := by omega
  obtain ⟨ibw, hbw⟩ := (inv.barAllWaitPos src).1 h4
  have h2 : 2 ≤ st dst (cta0 G) := inv.barAllMono src h4 dst
  obtain ⟨iba, hba⟩ := (inv.barAllArrPos dst).1 h2
  have h1 : i < iba := inv.ordResetBarArr dst i iba hi hba
  have h2' : iba < ibw := inv.ordBarArrBarWait src dst iba ibw hba hbw
  have h3 : ibw < iga := inv.ordBarWaitGridArr src ibw iga hbw hga
  have h4' : iga < igw := inv.ordGridArrGridWait src (cta0 G) (peerOwner G dst) iga igw hga hgw
  have h5 : igw < st0 := inv.ordGridWaitPut src dst igw st0 hgw hput
  have hlt : i < j := by omega
  have e1 : HB (launch G nbi w) s.history p i iba := hb_po h1 hi hba rfl rfl
  have e2 : HB (launch G nbi w) s.history p iba ibw := hb_round_barAll inv hba hbw
  have e3 : HB (launch G nbi w) s.history p ibw iga := hb_po h3 hbw hga rfl rfl
  have e4 : HB (launch G nbi w) s.history p iga igw := hb_round_gridBar inv hga hgw
  have e5 : HB (launch G nbi w) s.history p igw st0 := hb_po h5 hgw hput rfl rfl
  have e6 : HB (launch G nbi w) s.history p st0 j := hb_deliver hst0_lt hput rfl hj
  exact ⟨hlt, e1.trans (e2.trans (e3.trans (e4.trans (e5.trans e6))))⟩

/-- Ordering chain: `resetSig d` happens before `waitSig d pid src` for any cell `p`. -/
private theorem hb_reset_waitSig {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {p : Addr} {dst src : Fin G.W} {pid : Fin G.numCtas} {i j : Nat}
    (hi : s.history[i]? = some (.segment (agent G dst (cta0 G)) ∅ {q | isResetSigCell G dst q = true}))
    (hj : s.history[j]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src))) :
    i < j ∧ HB (launch G nbi w) s.history p i j := by
  have hwd : waitDoneStage G pid src ≤ st dst pid := (inv.waitSigPos dst pid src).2 j hj
  have h8 : 8 ≤ st dst pid := by unfold waitDoneStage at hwd; omega
  obtain ⟨igw, hgw⟩ := (inv.gridWaitPos dst pid).1 h8
  have h6 : 6 ≤ st dst (cta0 G) := inv.gridBarMono dst pid h8 (cta0 G)
  obtain ⟨iga, hga⟩ := (inv.gridArrPos dst (cta0 G)).1 h6
  have h4 : 4 ≤ st dst (cta0 G) := by omega
  obtain ⟨ibw, hbw⟩ := (inv.barAllWaitPos dst).1 h4
  have h2 : 2 ≤ st dst (cta0 G) := by omega
  obtain ⟨iba, hba⟩ := (inv.barAllArrPos dst).1 h2
  have h1 : i < iba := inv.ordResetBarArr dst i iba hi hba
  have h2' : iba < ibw := inv.ordBarArrBarWait dst dst iba ibw hba hbw
  have h3 : ibw < iga := inv.ordBarWaitGridArr dst ibw iga hbw hga
  have h4' : iga < igw := inv.ordGridArrGridWait dst (cta0 G) pid iga igw hga hgw
  have h5 : igw < j := inv.ordGridWaitWaitSig dst pid src igw j hgw hj
  have e1 : HB (launch G nbi w) s.history p i iga := hb_po (by omega) hi hga rfl rfl
  have e2 : HB (launch G nbi w) s.history p iga igw := hb_round_gridBar inv hga hgw
  have e3 : HB (launch G nbi w) s.history p igw j := hb_po h5 hgw hj rfl rfl
  exact ⟨by omega, e1.trans (e2.trans e3)⟩

/-- Ordering chain: `deliv src dst` happens before `waitSig dst pid src` on `symmBufAddr G dst src e`
via `SyncEdge.hb_of_readsFrom` (zero `CountingEdge`s). -/
private theorem hb_deliv_waitSig {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {src dst : Fin G.W} {pid : Fin G.numCtas} {e : Fin G.nElems} {i j st0 : Nat}
    (hi : s.history[i]? = some (.delivered (agent G src (peerOwner G dst)) (putTransfer G nbi src dst) st0))
    (hj : s.history[j]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src))) :
    HB (launch G nbi w) s.history (symmBufAddr G dst src e) i j := by
  have hlt : i < j := inv.ordDelivWaitSig dst pid src i j st0 hi hj
  have hedge : SyncEdge (launch G nbi w).reach (symmBufAddr G dst src e)
      (agent G src (peerOwner G dst), .complete (putTransfer G nbi src dst))
      (agent G dst pid, (waitSigEv G dst pid src).event) :=
    ⟨.word (symmSigAddr G dst src), .shmem .release, .shmem .acquire,
     by simp [Event.releaseOf?, putTransfer],
     by simp [Event.acquireOf?, waitSigEv],
     by simp [launch, Mode.Pairs, MemOrder.releases, MemOrder.acquires]⟩
  have hrf : ReadsFrom s.history i j (.word (symmSigAddr G dst src)) := by
    refine ⟨hlt, fun k oc hki hkj hk => ?_, by simp [Counter.IsBarrier]⟩
    -- Show oc cannot write symmSigAddr G dst src (so extendsRelease holds vacuously)
    intro kind mode hacc hwr
    exfalso
    rcases inv.validHist k oc hk with
      ⟨r', rfl⟩ | ⟨_, _, rfl⟩ | ⟨r', pid', rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
      ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨s', d', st', rfl⟩
    · cases kind <;> cases mode <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
      obtain ⟨s', hs'⟩ := isResetSigCell_iff.mp hacc
      obtain ⟨hr', _⟩ := symmSigAddr_inj hs'
      subst hr'
      have ⟨hki', _⟩ := hb_reset_deliv inv (p := symmSigAddr G dst src) hk hi
      omega
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
    · cases kind <;> cases mode <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
      obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp hacc
      exact symmSigAddr_ne_outputAddr dst src r' e' he
    · simp [Occurrence.access, Event.accesses, Bump.accesses, barAllArriveEv, barAllCounter] at hacc
    · simp [Occurrence.access, Event.accesses, barAllWaitEv, barAllCounter] at hacc
    · simp [Occurrence.access, Event.accesses, Bump.accesses, gridArriveEv, gridBarCounter] at hacc
    · simp [Occurrence.access, Event.accesses, gridWaitEv, gridBarCounter] at hacc
    · simp only [Occurrence.access, Event.accesses, putEv, putTransfer, List.map_map, Function.comp_def] at hacc
      cases nbi
      · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hacc
        obtain ⟨_, he⟩ := hacc; have hk := (Prod.mk.inj he).1; rw [← hk] at hwr; simp [AccessKind.writes] at hwr
      · simp at hacc
    · simp [Occurrence.access, Event.accesses, Bump.accesses, preWaitArriveEv, preWaitPhaseCounter] at hacc
    · simp [Occurrence.access, Event.accesses, preWaitWaitEv, preWaitPhaseCounter] at hacc
    · simp only [Occurrence.access, Event.accesses, waitSigEv, List.mem_singleton] at hacc
      have hk := (Prod.mk.inj hacc).1; rw [hk] at hwr; simp [AccessKind.writes] at hwr
    · simp [Occurrence.access, Event.accesses, Bump.accesses, postWaitArriveEv, postWaitPhaseCounter] at hacc
    · simp [Occurrence.access, Event.accesses, postWaitWaitEv, postWaitPhaseCounter] at hacc
    · simp only [Occurrence.access, Event.accesses, putTransfer, List.mem_append,
        List.map_map, Function.comp_def, List.mem_map, List.mem_finRange, true_and] at hacc
      rcases hacc with (⟨e', he'⟩ | hsrc) | hsig
      · have haddr := (Prod.mk.inj (Prod.mk.inj he').2).1
        exact symmBufAddr_ne_symmSigAddr d' s' dst src e' haddr
      · cases nbi
        · simp at hsrc
        · simp only [↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hsrc
          obtain ⟨_, he'⟩ := hsrc; have hk := (Prod.mk.inj he').1; rw [← hk] at hwr; simp [AccessKind.writes] at hwr
      · simp only [Option.map_some, Option.getD_some, Bump.accesses, List.mem_singleton] at hsig
        have haddr := (Prod.mk.inj (Prod.mk.inj hsig).2).1
        obtain ⟨hd', hs'⟩ := symmSigAddr_inj haddr
        subst hd'; subst hs'
        have := inv.delivUnique src dst k i st' st0 hk hi
        omega
  exact SyncEdge.hb_of_readsFrom (m := .shmem .release) hedge (by rw [hi]; rfl)
    (by rw [hj]; simp [Occurrence.event?, waitSigEv])
    (by simp [Event.releaseOf?, putTransfer]) hrf

/-- Classification of every memory access made by a valid occurrence in `s.history`. -/
private inductive OccAcc (G : Geom) (nbi : Bool) (oc : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop where
  | resetSig (dst src : Fin G.W) :
      oc = .segment (agent G dst (cta0 G)) ∅ {q | isResetSigCell G dst q = true} →
      p = symmSigAddr G dst src → k = .store → m = .plain → OccAcc G nbi oc p k m
  | reduceRead (dst src : Fin G.W) (pid : Fin G.numCtas) (e : Fin G.nElems) :
      oc = .segment (agent G dst pid) (reduceReadSet G dst pid) {q | isOwnedOutCell G dst pid q = true} →
      G.ownerCta e = pid → p = symmBufAddr G dst src e → k = .load → m = .plain → OccAcc G nbi oc p k m
  | reduceWrite (dst : Fin G.W) (pid : Fin G.numCtas) (e : Fin G.nElems) :
      oc = .segment (agent G dst pid) (reduceReadSet G dst pid) {q | isOwnedOutCell G dst pid q = true} →
      G.ownerCta e = pid → p = outputAddr G dst e → k = .store → m = .plain → OccAcc G nbi oc p k m
  | inputRead (src : Fin G.W) (e : Fin G.nElems) :
      p = inputAddr G src e → k = .load → OccAcc G nbi oc p k m
  | waitSig (dst src : Fin G.W) (pid : Fin G.numCtas) :
      oc = .issued (agent G dst pid) (waitSigEv G dst pid src) →
      p = symmSigAddr G dst src → k = .load → m = .shmem .acquire → OccAcc G nbi oc p k m
  | delivBuf (src dst : Fin G.W) (st0 : Nat) (e : Fin G.nElems) :
      oc = .delivered (agent G src (peerOwner G dst)) (putTransfer G nbi src dst) st0 →
      p = symmBufAddr G dst src e → k = .store → m = .plain → OccAcc G nbi oc p k m
  | delivSig (src dst : Fin G.W) (st0 : Nat) :
      oc = .delivered (agent G src (peerOwner G dst)) (putTransfer G nbi src dst) st0 →
      p = symmSigAddr G dst src → k = .store → m = .shmem .release → OccAcc G nbi oc p k m

private theorem classify_access {G : Geom} {nbi : Bool} {oc : Occurrence}
    {p : Addr} {k : AccessKind} {m : Mode}
    (hv : ValidOcc G nbi oc) (hacc : oc.access p k m) : OccAcc G nbi oc p k m := by
  rcases hv with
    ⟨dst, rfl⟩ | ⟨_, _, rfl⟩ | ⟨dst, pid, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
    ⟨src, dst, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨dst, src, pid, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
    ⟨src, dst, st0, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    obtain ⟨src, rfl⟩ := isResetSigCell_iff.mp hacc
    exact .resetSig dst src rfl rfl rfl rfl
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · obtain ⟨src, e, hown, rfl⟩ := hacc
      exact .reduceRead dst src pid e rfl hown rfl rfl rfl
    · obtain ⟨e, hown, rfl⟩ := isOwnedOutCell_iff.mp hacc
      exact .reduceWrite dst pid e rfl hown rfl rfl rfl
  · simp [Occurrence.access, Event.accesses, Bump.accesses, barAllArriveEv, barAllCounter] at hacc
  · simp [Occurrence.access, Event.accesses, barAllWaitEv, barAllCounter] at hacc
  · simp [Occurrence.access, Event.accesses, Bump.accesses, gridArriveEv, gridBarCounter] at hacc
  · simp [Occurrence.access, Event.accesses, gridWaitEv, gridBarCounter] at hacc
  · simp only [Occurrence.access, Event.accesses, putEv, putTransfer, List.map_map, Function.comp_def] at hacc
    cases nbi
    · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hacc
      obtain ⟨e, he⟩ := hacc; obtain ⟨rfl, rfl, _⟩ := Prod.mk.inj he
      exact .inputRead src e rfl rfl
    · simp at hacc
  · simp [Occurrence.access, Event.accesses, Bump.accesses, preWaitArriveEv, preWaitPhaseCounter] at hacc
  · simp [Occurrence.access, Event.accesses, preWaitWaitEv, preWaitPhaseCounter] at hacc
  · simp only [Occurrence.access, Event.accesses, waitSigEv, List.mem_singleton] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj hacc
    exact .waitSig dst src pid rfl rfl rfl rfl
  · simp [Occurrence.access, Event.accesses, Bump.accesses, postWaitArriveEv, postWaitPhaseCounter] at hacc
  · simp [Occurrence.access, Event.accesses, postWaitWaitEv, postWaitPhaseCounter] at hacc
  · simp only [Occurrence.access, Event.accesses, putTransfer, List.mem_append,
      List.map_map, Function.comp_def, List.mem_map, List.mem_finRange, true_and] at hacc
    rcases hacc with (⟨e, he⟩ | hsrc) | hsig
    · obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj he
      exact .delivBuf src dst st0 e rfl rfl rfl rfl
    · cases nbi
      · simp at hsrc
      · simp only [↓reduceIte, List.mem_map, List.mem_finRange, true_and] at hsrc
        obtain ⟨e, he⟩ := hsrc; obtain ⟨rfl, rfl, _⟩ := Prod.mk.inj he
        exact .inputRead src e rfl rfl
    · simp only [Option.map_some, Option.getD_some, Bump.accesses, List.mem_singleton] at hsig
      obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj hsig
      exact .delivSig src dst st0 rfl rfl rfl rfl

theorem drf (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    DRF (launch G nbi w) init := by
  intro sched f run hrace
  obtain ⟨st, deliv, inv⟩ := inv_run run
  obtain ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotA, hnotHB⟩ := hrace
  have cx := classify_access (inv.validHist i x hi) hax
  have cy := classify_access (inv.validHist j y hj) hay
  cases cx with
  | inputRead src e hp hk =>
    subst hp; subst hk
    cases cy with
    | resetSig dst' src' _ hp' _ _ => exact inputAddr_ne_symmSigAddr src dst' src' e hp'
    | reduceRead dst' src' _ e' _ _ hp' _ _ => exact (inputAddr_ne_symmBufAddr src dst' src' e e') hp'
    | reduceWrite dst' _ e' _ _ hp' _ _ => exact inputAddr_ne_outputAddr src dst' e e' hp'
    | inputRead _ _ _ hk' => subst hk'; simp [AccessKind.writes] at hwr
    | waitSig dst' src' _ _ hp' _ _ => exact inputAddr_ne_symmSigAddr src dst' src' e hp'
    | delivBuf src' dst' _ e' _ hp' _ _ => exact (inputAddr_ne_symmBufAddr src dst' src' e e') hp'
    | delivSig src' dst' _ _ hp' _ _ => exact inputAddr_ne_symmSigAddr src dst' src' e hp'
  | reduceWrite dst pid e hx hown hp hk hm =>
    subst hx; subst hp; subst hk; subst hm
    cases cy with
    | resetSig dst' src' _ hp' _ _ => exact (symmSigAddr_ne_outputAddr dst' src' dst e) hp'.symm
    | reduceRead dst' src' _ e' _ _ hp' _ _ => exact (symmBufAddr_ne_outputAddr dst' src' dst e' e) hp'.symm
    | reduceWrite dst' pid' e' hy hown' hp' _ _ =>
      subst hy
      obtain ⟨rfl, rfl⟩ := outputAddr_inj hp'
      have hpid : pid = pid' := hown.symm.trans hown'
      subst hpid
      have := inv.reduceUnique dst pid i j ⟨e, hown⟩ hi hj
      omega
    | inputRead src' e' hp' _ => exact inputAddr_ne_outputAddr src' dst e' e hp'.symm
    | waitSig dst' src' _ _ hp' _ _ => exact (symmSigAddr_ne_outputAddr dst' src' dst e) hp'.symm
    | delivBuf src' dst' _ e' _ hp' _ _ => exact (symmBufAddr_ne_outputAddr dst' src' dst e' e) hp'.symm
    | delivSig src' dst' _ _ hp' _ _ => exact (symmSigAddr_ne_outputAddr dst' src' dst e) hp'.symm
  | reduceRead dst src pid e hx hown hp hk hm =>
    subst hx; subst hp; subst hk; subst hm
    cases cy with
    | resetSig dst' src' _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst src dst' src' e hp'
    | reduceRead _ _ _ _ _ _ _ hk' _ => subst hk'; simp [AccessKind.writes] at hwr
    | reduceWrite dst' _ e' _ _ hp' _ _ => exact symmBufAddr_ne_outputAddr dst src dst' e e' hp'
    | inputRead src' e' hp' _ => exact (inputAddr_ne_symmBufAddr src' dst src e' e) hp'.symm
    | waitSig dst' src' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst src dst' src' e hp'
    | delivBuf src' dst' st0 e' hy hp' _ _ =>
      -- reduceRead at i < delivBuf at j is impossible: deliv < waitSig < reduce!
      subst hy
      obtain ⟨rfl, rfl, rfl⟩ := symmBufAddr_inj hp'
      have hmax : st dst pid = maxStage G pid := (inv.reducePos dst pid ⟨e, hown⟩).2 i hi
      have hwd : waitDoneStage G pid src ≤ st dst pid := by
        have := waitDoneStage_le_postWait G pid src; unfold maxStage at hmax; omega
      obtain ⟨iw, hiw⟩ := (inv.waitSigPos dst pid src).1 hwd
      have h1 : j < iw := inv.ordDelivWaitSig dst pid src j iw st0 hj hiw
      have h2 : iw < i := inv.ordWaitSigReduce dst pid src iw i ⟨e, hown⟩ hiw hi
      omega
    | delivSig src' dst' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst src dst' src' e hp'
  | delivBuf src dst st0 e hx hp hk hm =>
    subst hx; subst hp; subst hk; subst hm
    cases cy with
    | resetSig dst' src' _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst src dst' src' e hp'
    | reduceRead dst' src' pid e' hy hown hp' _ _ =>
      -- delivBuf at i →SyncEdge waitSig at iw →PO reduce at j
      subst hy
      obtain ⟨rfl, rfl, rfl⟩ := symmBufAddr_inj hp'
      have hmax : st dst pid = maxStage G pid := (inv.reducePos dst pid ⟨e, hown⟩).2 j hj
      have hwd : waitDoneStage G pid src ≤ st dst pid := by
        have := waitDoneStage_le_postWait G pid src; unfold maxStage at hmax; omega
      obtain ⟨iw, hiw⟩ := (inv.waitSigPos dst pid src).1 hwd
      have e1 : HB (launch G nbi w) f.history (symmBufAddr G dst src e) i iw := hb_deliv_waitSig inv hi hiw
      have h2 : iw < j := inv.ordWaitSigReduce dst pid src iw j ⟨e, hown⟩ hiw hj
      have e2 : HB (launch G nbi w) f.history (symmBufAddr G dst src e) iw j := hb_po h2 hiw hj rfl rfl
      exact hnotHB (e1.trans e2)
    | reduceWrite dst' _ e' _ _ hp' _ _ => exact symmBufAddr_ne_outputAddr dst src dst' e e' hp'
    | inputRead src' e' hp' _ => exact (inputAddr_ne_symmBufAddr src' dst src e' e) hp'.symm
    | waitSig dst' src' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst src dst' src' e hp'
    | delivBuf src' dst' st1 e' hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, rfl, rfl⟩ := symmBufAddr_inj hp'
      have := inv.delivUnique src dst i j st0 st1 hi hj
      omega
    | delivSig src' dst' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst src dst' src' e hp'
  | resetSig dst src hx hp hk hm =>
    subst hx; subst hp; subst hk; subst hm
    cases cy with
    | resetSig dst' src' hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, _⟩ := symmSigAddr_inj hp'
      have := inv.resetUnique dst i j hi hj
      omega
    | reduceRead dst' src' _ e' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst' src' dst src e' hp'.symm
    | reduceWrite dst' _ e' _ _ hp' _ _ => exact symmSigAddr_ne_outputAddr dst src dst' e' hp'
    | inputRead src' e' hp' _ => exact inputAddr_ne_symmSigAddr src' dst src e' hp'.symm
    | waitSig dst' src' pid hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, rfl⟩ := symmSigAddr_inj hp'
      exact hnotHB (hb_reset_waitSig inv hi hj).2
    | delivBuf src' dst' _ e' _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst' src' dst src e' hp'.symm
    | delivSig src' dst' st0 hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, rfl⟩ := symmSigAddr_inj hp'
      exact hnotHB (hb_reset_deliv inv hi hj).2
  | waitSig dst src pid hx hp hk hm =>
    subst hx; subst hp; subst hk; subst hm
    cases cy with
    | resetSig dst' src' hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, _⟩ := symmSigAddr_inj hp'
      have ⟨hji, _⟩ := hb_reset_waitSig inv (p := symmSigAddr G dst src) hj hi
      omega
    | reduceRead dst' src' _ e' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst' src' dst src e' hp'.symm
    | reduceWrite dst' _ e' _ _ hp' _ _ => exact symmSigAddr_ne_outputAddr dst src dst' e' hp'
    | inputRead src' e' hp' _ => exact inputAddr_ne_symmSigAddr src' dst src e' hp'.symm
    | waitSig _ _ _ _ _ hk' _ => subst hk'; simp [AccessKind.writes] at hwr
    | delivBuf src' dst' _ e' _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst' src' dst src e' hp'.symm
    | delivSig _ _ _ _ _ _ hm' => subst hm'; exact hnotA trivial
  | delivSig src dst st0 hx hp hk hm =>
    subst hx; subst hp; subst hk; subst hm
    cases cy with
    | resetSig dst' src' hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, _⟩ := symmSigAddr_inj hp'
      have ⟨hji, _⟩ := hb_reset_deliv inv (p := symmSigAddr G dst src) hj hi
      omega
    | reduceRead dst' src' _ e' _ _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst' src' dst src e' hp'.symm
    | reduceWrite dst' _ e' _ _ hp' _ _ => exact symmSigAddr_ne_outputAddr dst src dst' e' hp'
    | inputRead src' e' hp' _ => exact inputAddr_ne_symmSigAddr src' dst src e' hp'.symm
    | waitSig _ _ _ _ _ _ hm' => subst hm'; exact hnotA trivial
    | delivBuf src' dst' _ e' _ hp' _ _ => exact symmBufAddr_ne_symmSigAddr dst' src' dst src e' hp'.symm
    | delivSig src' dst' st1 hy hp' _ _ =>
      subst hy
      obtain ⟨rfl, rfl⟩ := symmSigAddr_inj hp'
      have := inv.delivUnique src dst i j st0 st1 hi hj
      omega

/-! ## Safe, Completes, and ImplementsAll against `ring_allReduce_eq_sum` / `ddpMean_eq` -/

theorem safe (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    Safe (launch G nbi w) init :=
  ⟨soundLaunch G nbi w, drf G nbi w init, noFault G nbi w init⟩

theorem completes (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    Completes (launch G nbi w) init := by
  obtain ⟨sched, final, run, done⟩ := canComplete G nbi w init [] _ (.nil _)
  exact ⟨sched, final, run, done, drf G nbi w init sched final run⟩

/-- Extract the input `RankTensor G.W (Fin G.nElems)` from `init`. -/
def inputTensor (G : Geom) (init : DistState) : RankTensor G.W (Fin G.nElems) :=
  fun r e => cellReal (init.cell (inputAddr G r e))

/-- Functional postcondition: on every rank `r` and element `e`, the output cell holds
the S7.3 allreduce sum `∑ q, inputTensor G init q e` (and dividing by `G.W` gives `ddpMean`). -/
def OutputSumSpec {P : Type} (G : Geom) (init : DistState) (final : Config P) : Prop :=
  ∀ (r : Fin G.W) (e : Fin G.nElems),
    final.mem.cell (outputAddr G r e) =
      MemCell.real (allReduce (fun q _ => ringOrder G.W q) (inputTensor G init) r e) ∧
    final.mem.cell (outputAddr G r e) =
      MemCell.real (∑ q : Fin G.W, inputTensor G init q e) ∧
    cellReal (final.mem.cell (outputAddr G r e)) / (G.W : ℝ) =
      ddpMean (inputTensor G init) r e

theorem implementsAll (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    ImplementsAll (launch G nbi w) init (OutputSumSpec G init) := by
  refine ⟨safe G nbi w init, fun sched final run done r e => ?_⟩
  obtain ⟨st, deliv, inv⟩ := inv_run run
  have hpc : final.pc (agent G r (G.ownerCta e)) = none := done.1 _
  rw [inv.pcActive r (G.ownerCta e)] at hpc
  have hmax : st r (G.ownerCta e) = maxStage G (G.ownerCta e) :=
    cursorAt_inj (inv.stBounds r (G.ownerCta e))
      ⟨by unfold initStage maxStage; split <;> omega, le_refl _⟩
      (hpc.trans (cursorAt_maxStage G nbi r (G.ownerCta e)).symm)
  have hout := inv.outputMem r e
  rw [hmax, if_pos rfl] at hout
  have hsum : ReduceOrder.eval (fun src => cellReal (init.cell (inputAddr G src e))) (ringOrder G.W r) =
      ∑ q : Fin G.W, inputTensor G init q e :=
    ring_allReduce_eq_sum (inputTensor G init) r e
  refine ⟨hout, by rw [hout, hsum], ?_⟩
  rw [hout, hsum, ddpMean_eq]
  rfl

/-! ## Specialized Headline Theorems for Q2(b) Methods (`OneShot` & `OneShot_TMA`) -/

/-- Repaired `OneShot` (`allreduce_one_shot_push_intra_node_kernel` with Q1(a) `__syncthreads()`,
`nbi = false`, 1D block tiling `Geom.oneShot1D W numCtas nElems blockSize`, selected on two H800 PCIe GPUs
for `nbytes ≥ 16 KiB`). -/
theorem oneShot_repaired_implementsAll (W numCtas nElems blockSize : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hElems : 0 < nElems) (hBlock : 0 < blockSize)
    (w : CellWrites) (init : DistState) :
    let G := Geom.oneShot1D W numCtas nElems blockSize hW hCtas hElems hBlock
    ImplementsAll (launch G false w) init (OutputSumSpec G init) ∧
    CanCompleteFromEveryPrefix (launch G false w) init ∧
    Completes (launch G false w) init :=
  let G := Geom.oneShot1D W numCtas nElems blockSize hW hCtas hElems hBlock
  ⟨implementsAll G false w init, canComplete G false w init, completes G false w init⟩

/-- Repaired `OneShot_TMA` (`allreduce_one_shot_tma_push_intra_node_kernel` with Q1(a) `__syncthreads()`,
`nbi = true`, 2D block tiling `Geom.oneShotTMA2D W numCtas M N blockM blockN`, selected on two H800 PCIe GPUs
for `nbytes < 16 KiB`). -/
theorem oneShotTMA_repaired_implementsAll (W numCtas M N blockM blockN : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hM : 0 < M) (hN : 0 < N)
    (hBM : 0 < blockM) (hBN : 0 < blockN) (w : CellWrites) (init : DistState) :
    let G := Geom.oneShotTMA2D W numCtas M N blockM blockN hW hCtas hM hN hBM hBN
    ImplementsAll (launch G true w) init (OutputSumSpec G init) ∧
    CanCompleteFromEveryPrefix (launch G true w) init ∧
    Completes (launch G true w) init :=
  let G := Geom.oneShotTMA2D W numCtas M N blockM blockN hW hCtas hM hN hBM hBN
  ⟨implementsAll G true w init, canComplete G true w init, completes G true w init⟩

/-! ## Concrete Non-Vacuous 2-H800 (`W = 2`) Witnesses -/

/-- Default empty per-agent context for concrete witness states. -/
def plainAgentCtx : AgentContext :=
  ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Standard `CellWrites` backed by `DistState.putCell`. -/
def plainCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Two-H800 (`W = 2`, 2 CTAs, 4 elements) concrete initial memory:
rank 0 holds gradient `1`, rank 1 holds gradient `3` (sum `4`, DDP mean `2`). -/
def twoH800Init (G : Geom) (_hW2 : G.W = 2) : DistState :=
  { numRanks := G.W
    cell := fun p =>
      if p.region = inputReg then
        if p.space = .global 0 then MemCell.real 1 else MemCell.real 3
      else MemCell.of .nat 0
    context := fun _ => plainAgentCtx }

/-- Concrete non-vacuous multi-CTA witness for `OneShot` on 2 H800s
(`Geom.oneShot1D 2 2 4 2`: `W = 2`, `numCtas = 2`, `nElems = 4`, `blockSize = 2`,
element owners `[0, 0, 1, 1]` so both CTA 0 and CTA 1 own output elements):
every completing run writes `4` (and DDP mean `2`) to every output cell on both ranks,
and a completing run exists. -/
theorem oneShot_twoH800_witness :
    let G := Geom.oneShot1D 2 2 4 2 (by omega) (by omega) (by omega) (by omega)
    let init := twoH800Init G rfl
    G.nElems = 4 ∧
    (List.finRange G.nElems).map (fun e => (G.ownerCta e).val) = [0, 0, 1, 1] ∧
    G.ownerCta ⟨0, by simp [G, Geom.oneShot1D]⟩ = ⟨0, by simp [G, Geom.oneShot1D]⟩ ∧
    G.ownerCta ⟨1, by simp [G, Geom.oneShot1D]⟩ = ⟨0, by simp [G, Geom.oneShot1D]⟩ ∧
    G.ownerCta ⟨2, by simp [G, Geom.oneShot1D]⟩ = ⟨1, by simp [G, Geom.oneShot1D]⟩ ∧
    G.ownerCta ⟨3, by simp [G, Geom.oneShot1D]⟩ = ⟨1, by simp [G, Geom.oneShot1D]⟩ ∧
    ImplementsAll (launch G false plainCellWrites) init (OutputSumSpec G init) ∧
    Completes (launch G false plainCellWrites) init ∧
    (∀ sched final, Run (launch G false plainCellWrites) ((launch G false plainCellWrites).initial init) sched final →
      Complete final → ∀ r e,
        final.mem.cell (outputAddr G r e) = MemCell.real 4 ∧
        cellReal (final.mem.cell (outputAddr G r e)) / 2 = 2) := by
  intro G init
  have ⟨himp, _, hcomp⟩ := oneShot_repaired_implementsAll 2 2 4 2
    (by omega) (by omega) (by omega) (by omega) plainCellWrites init
  refine ⟨rfl, by decide,
    Fin.ext (by simp [G, Geom.oneShot1D]), Fin.ext (by simp [G, Geom.oneShot1D]),
    Fin.ext (by simp [G, Geom.oneShot1D]), Fin.ext (by simp [G, Geom.oneShot1D]),
    himp, hcomp, fun sched final run done r e => ?_⟩
  have ⟨_, hsum, _⟩ := himp.2 sched final run done r e
  have h4 : (∑ q : Fin 2, inputTensor G init q e) = 4 := by
    rw [Fin.sum_univ_two]
    simp [inputTensor, init, twoH800Init, inputAddr, cellReal]
    norm_num
  have hval : final.mem.cell (outputAddr G r e) = MemCell.real 4 :=
    hsum.trans (congrArg MemCell.real h4)
  exact ⟨hval, by rw [hval]; simp [cellReal]; norm_num⟩

/-- Concrete non-vacuous multi-CTA witness for `OneShot_TMA` on 2 H800s
(`Geom.oneShotTMA2D 2 2 2 2 1 2`: `W = 2`, `numCtas = 2`, `M = 2`, `N = 2`,
`blockM = 1`, `blockN = 2`, `nElems = 4`, element owners `[0, 0, 1, 1]` so both CTA 0
and CTA 1 own output elements): every completing run writes `4` (and DDP mean `2`) to
every output cell on both ranks, and a completing run exists. -/
theorem oneShotTMA_twoH800_witness :
    let G := Geom.oneShotTMA2D 2 2 2 2 1 2 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    let init := twoH800Init G rfl
    G.nElems = 4 ∧
    (List.finRange G.nElems).map (fun e => (G.ownerCta e).val) = [0, 0, 1, 1] ∧
    G.ownerCta ⟨0, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨0, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    G.ownerCta ⟨1, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨0, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    G.ownerCta ⟨2, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨1, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    G.ownerCta ⟨3, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨1, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    ImplementsAll (launch G true plainCellWrites) init (OutputSumSpec G init) ∧
    Completes (launch G true plainCellWrites) init ∧
    (∀ sched final, Run (launch G true plainCellWrites) ((launch G true plainCellWrites).initial init) sched final →
      Complete final → ∀ r e,
        final.mem.cell (outputAddr G r e) = MemCell.real 4 ∧
        cellReal (final.mem.cell (outputAddr G r e)) / 2 = 2) := by
  intro G init
  have ⟨himp, _, hcomp⟩ := oneShotTMA_repaired_implementsAll 2 2 2 2 1 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) plainCellWrites init
  refine ⟨rfl, by decide,
    Fin.ext (by simp [G, Geom.oneShotTMA2D]), Fin.ext (by simp [G, Geom.oneShotTMA2D]),
    Fin.ext (by simp [G, Geom.oneShotTMA2D]), Fin.ext (by simp [G, Geom.oneShotTMA2D]),
    himp, hcomp, fun sched final run done r e => ?_⟩
  have ⟨_, hsum, _⟩ := himp.2 sched final run done r e
  have h4 : (∑ q : Fin 2, inputTensor G init q e) = 4 := by
    rw [Fin.sum_univ_two]
    simp [inputTensor, init, twoH800Init, inputAddr, cellReal]
    norm_num
  have hval : final.mem.cell (outputAddr G r e) = MemCell.real 4 :=
    hsum.trans (congrArg MemCell.real h4)
  exact ⟨hval, by rw [hval]; simp [cellReal]; norm_num⟩

end
end VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs
