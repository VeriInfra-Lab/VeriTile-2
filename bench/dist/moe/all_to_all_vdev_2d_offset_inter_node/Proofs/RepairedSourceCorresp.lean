-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: lockstep simulation (SliceSim) between the primitive-body launch (repairedSliceLaunchCore; not derived from the compiled slices, no theorem links them) and ForwardingNoIntraBar, unconditional 7-field SoundLaunch, and full judgment bundle (DRF, ¬Fault, Safe, CanCompleteFromEveryPrefix, Completes, P8, C8, ImplementsAll against signed S7 AllToAllV) under D3HostLaunch2x2 (explicit nnodes ≥ 1) (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceLaunch
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Primitive-Body Launch Correspondence & Model-Level Bundle Transfer (`#1534`)

This module establishes the bidirectional lockstep simulation `SliceSim` between
`repairedSliceLaunchCore dropRelay K reach p w` (`ForwardingNoIntraBar.fwdNoIntraBarLaunch`
re-expressed step by step with single-call front-end primitive bodies chosen from the model's
step kinds and `Params` via `VeriTile.Staging.Dist.agentProgramLocal`) and
`ForwardingNoIntraBar.fwdNoIntraBarLaunch` / `fwdNoIntraBarDropRelayWaitLaunch`.

**Scope note:** This transfers `ForwardingNoIntraBar`'s model-level bundle to the primitive-body
re-expression; no theorem connects the 14 compiled source slices (`RepairedSourceCuts.lean` §1) to
`repairedSliceLaunchCore` (the launch differs from the source in four ways: `ADD 1`/`GE 1` vs
`SET 1`/`EQ 1` forward signal, 8 split meta words vs one `exchange_meta_signal` counter
`EQ 2 * world_size`, invented separate signal regions vs single `signal_pad`, and block-level vs
warp-level metadata put). `#1534` acceptance sentence 1 remains open.

Using `SliceSim` (with zero `CountingEdge`s, zero `intraBar`, and zero trust assumptions):
1. **Unconditional 7-field `SoundLaunch`** (`repairedSliceLaunchCore_sound`, `repairedSliceLaunch_sound`,
   `repairedSliceDropRelayLaunch_sound`), including M2 `RosterDiscipline` on `peBar` and `gridBar 0..3`.
2. **Full judgment bundle on `repairedSliceLaunch K reach p w`** under `D3HostLaunch2x2` (carrying
   the owner-accepted plain hypothesis `hnnodes : nnodes ≥ 1` and host bounds, which are discharged
   at fixed `nnodes = 2` and unused by the proofs — only `host.fitsRelay` is used) and
   `ValidInit p init`, for arbitrary `reach : ShmemReach` (including the headline `reach = .ownRank`):
   - `repairedSlice_drf` (`DRF`)
   - `repairedSlice_no_fault` (`¬ Fault`)
   - `repairedSlice_safe` (`Safe`)
   - `repairedSlice_can_complete` (`CanCompleteFromEveryPrefix`)
   - `repairedSlice_completes` (`Completes`)
   - `repairedSlice_p8_complete` (P8 `CountsAgree` & `OffsetsAgree`)
   - `repairedSlice_c8_zeroing_shmem_only` (C8 shmem-only zeroing)
   - `repairedSlice_post` & `repairedSlice_implements_all` (against `Postcondition`, which includes
     signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)` per expert)
   - `repairedSlice_two_launch_reuse` (`K = 2` consecutive launch reuse) -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCorresp
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open private bumpMem deliverMemory from VeriTile.Dist.Exec

/-! ## 1. Launch Metadata Agreement & `HB` / `DataRace` / `RosterDiscipline` Congruence -/

theorem launch_meta_eq (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    let l₁ := repairedSliceLaunchCore dropRelay K reach p w
    let l₂ := refNoIntraLaunch dropRelay K reach p w
    l₁.start = l₂.start ∧ l₁.symm = l₂.symm ∧ l₁.reach = l₂.reach ∧
    l₁.gridRank = l₂.gridRank ∧ l₁.abstractInitial = l₂.abstractInitial ∧
    l₁.roster = l₂.roster ∧ l₁.cells = l₂.cells ∧ l₁.initialCount = l₂.initialCount := by
  cases dropRelay <;>
    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem hb_eq_of_meta {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hreach : l₁.reach = l₂.reach) (hroster : l₁.roster = l₂.roster)
    (hinit : l₁.initialCount = l₂.initialCount) (h : History) (p : Addr) :
    HB l₁ h p = HB l₂ h p := by
  have hd : DirectHB l₁ h p = DirectHB l₂ h p := by
    funext i j
    simp only [DirectHB, RoundEdge, CountingEdge, BarrierCompletionEdge, QuietCompletionEdge,
      hreach, hroster, hinit]
  unfold HB
  rw [hd]

theorem dataRace_eq_of_meta {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hreach : l₁.reach = l₂.reach) (hroster : l₁.roster = l₂.roster)
    (hinit : l₁.initialCount = l₂.initialCount) (h : History) :
    DataRace l₁ h = DataRace l₂ h := by
  simp only [DataRace, hb_eq_of_meta hreach hroster hinit]

theorem rosterDiscipline_eq_of_meta {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hroster : l₁.roster = l₂.roster) (hinit : l₁.initialCount = l₂.initialCount) (tr : Trace) :
    RosterDiscipline l₁ tr = RosterDiscipline l₂ tr := by
  simp only [RosterDiscipline, hroster, hinit]

/-! ## 2. Bidirectional Lockstep Simulation (`SliceSim`) -/

/-- Cell-level configuration simulation between `repairedSliceLaunchCore` (`s₁`) and
`refNoIntraLaunch` (`s₂`). Register-only updates executed by `agentProgramLocal` on compiled
slices may differ in `s₁.mem.context` vs `s₂.mem.context`, while every memory cell, history
occurrence, pending transfer list, and program counter stay identical. -/
structure SliceSim (s₁ s₂ : Config Nat) : Prop where
  cell_eq : s₁.mem.cell = s₂.mem.cell
  history_eq : s₁.history = s₂.history
  pending_eq : s₁.pending = s₂.pending
  pc_eq : s₁.pc = s₂.pc

theorem sliceSim_refl (s : Config Nat) : SliceSim s s :=
  ⟨rfl, rfl, rfl, rfl⟩

theorem sliceSim_symm {s₁ s₂ : Config Nat} (h : SliceSim s₁ s₂) : SliceSim s₂ s₁ :=
  ⟨h.cell_eq.symm, h.history_eq.symm, h.pending_eq.symm, h.pc_eq.symm⟩

theorem sliceSim_initial (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) (init : DistState) :
    SliceSim ((repairedSliceLaunchCore dropRelay K reach p w).initial init)
             ((refNoIntraLaunch dropRelay K reach p w).initial init) := by
  have hm := launch_meta_eq dropRelay K reach p w
  exact ⟨rfl, rfl, rfl, by simp [Launch.initial, hm.1]⟩

private theorem cellWrites_put_cell_eq (w : CellWrites) {σ₁ σ₂ : DistState}
    (hc : σ₁.cell = σ₂.cell) (p : Addr) (v : MemCell) :
    (w.put σ₁ p v).cell = (w.put σ₂ p v).cell := by
  funext q
  by_cases hq : q = p
  · subst hq; rw [w.read_same, w.read_same]
  · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq, hc]

private theorem foldl_put_cell_eq (w : CellWrites) (xs : List (Addr × MemCell))
    {σ₁ σ₂ : DistState} (hc : σ₁.cell = σ₂.cell) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ₁).cell =
      (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ₂).cell := by
  induction xs generalizing σ₁ σ₂ with
  | nil => exact hc
  | cons pv rest ih =>
    exact ih (cellWrites_put_cell_eq w hc pv.1 pv.2)

private theorem bumpMem_cell_eq (w : CellWrites) {σ₁ σ₂ : DistState}
    (hc : σ₁.cell = σ₂.cell) (b : Bump) (old : Nat) :
    (bumpMem w σ₁ b old).cell = (bumpMem w σ₂ b old).cell := by
  unfold bumpMem
  cases b.counter with
  | word p => exact cellWrites_put_cell_eq w hc p _
  | _ => exact hc

private theorem count?_eq_of_sim {m₁ m₂ : Machine} (hc : m₁.mem.cell = m₂.mem.cell)
    (hh : m₁.history = m₂.history) (init : Counter → Nat) (c : Counter) :
    m₁.count? init c = m₂.count? init c := by
  cases c <;> simp [Machine.count?, Machine.trace, hc, hh]

private theorem fire_transfer {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hinit : l₁.initialCount = l₂.initialCount) (hcells : l₁.cells = l₂.cells)
    {m₁ m₂ : Machine} (hc : m₁.mem.cell = m₂.mem.cell) (hh : m₁.history = m₂.history)
    (hp : m₁.pending = m₂.pending) {x : Emission} {mem₁ : DistState} {pend₁ : List Outstanding}
    {v : Option MemCell} (hf : Fire l₁ m₁ x mem₁ pend₁ v) :
    ∃ mem₂, Fire l₂ m₂ x mem₂ pend₁ v ∧ mem₁.cell = mem₂.cell := by
  cases hf with
  | load a p m =>
    refine ⟨m₂.mem, ?_, hc⟩
    rw [hc, hp]; exact Fire.load a p m
  | store a p m v =>
    refine ⟨l₂.cells.put m₂.mem p v, ?_, ?_⟩
    · rw [hp]; exact Fire.store a p m v
    · rw [hcells]; exact cellWrites_put_cell_eq l₂.cells hc p v
  | update a p m f =>
    refine ⟨l₂.cells.put m₂.mem p (f (m₂.mem.cell p)), ?_, ?_⟩
    · rw [hc, hp]; exact Fire.update a p m f
    · rw [hcells, show f (m₁.mem.cell p) = f (m₂.mem.cell p) by rw [hc]]
      exact cellWrites_put_cell_eq l₂.cells hc p _
  | fence a m =>
    refine ⟨m₂.mem, ?_, hc⟩
    rw [hp]; exact Fire.fence a m
  | wait a c cmp n m old hread hen =>
    refine ⟨m₂.mem, ?_, hc⟩
    rw [hp]
    exact Fire.wait a c cmp n m old
      (by rw [← hinit, ← count?_eq_of_sim hc hh]; exact hread) hen
  | bump a b old hread =>
    refine ⟨bumpMem l₂.cells m₂.mem b old, ?_, ?_⟩
    · rw [hp]
      exact Fire.bump a b old (fun h => by rw [← hinit, ← count?_eq_of_sim hc hh]; exact hread h)
    · rw [hcells]; exact bumpMem_cell_eq l₂.cells hc b old
  | discardAdd a p n m old hread =>
    refine ⟨l₂.cells.put m₂.mem p (.of .nat (old + n)), ?_, ?_⟩
    · rw [hp]
      exact Fire.discardAdd a p n m old
        (by rw [← hinit, ← count?_eq_of_sim hc hh]; exact hread)
    · rw [hcells]; exact cellWrites_put_cell_eq l₂.cells hc p _
  | initiate a t hs =>
    refine ⟨m₂.mem, ?_, hc⟩
    have hpend : (⟨a, t, m₁.history.length, if t.nbi then none else some (t.src.map m₁.mem.cell)⟩ :: m₁.pending) =
        (⟨a, t, m₂.history.length, if t.nbi then none else some (t.src.map m₂.mem.cell)⟩ :: m₂.pending) := by
      rw [hh, hc, hp]
    rw [hpend]
    exact Fire.initiate a t hs

private theorem fireGroup_transfer {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hsymm : l₁.symm = l₂.symm) (hinit : l₁.initialCount = l₂.initialCount) (hcells : l₁.cells = l₂.cells)
    {a : Agent} {m₁ m₂ final₁ : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hc : m₁.mem.cell = m₂.mem.cell) (hh : m₁.history = m₂.history) (hp : m₁.pending = m₂.pending)
    (hg : FireGroup l₁ a m₁ es final₁ vs) :
    ∃ final₂, FireGroup l₂ a m₂ es final₂ vs ∧
      final₁.mem.cell = final₂.mem.cell ∧ final₁.history = final₂.history ∧ final₁.pending = final₂.pending := by
  induction hg generalizing m₂ with
  | nil _ => exact ⟨m₂, .nil m₂, hc, hh, hp⟩
  | @cons _ x _ _ _ _ _ _ acc avail ord fire rest ih =>
    obtain ⟨mem₂, hfire₂, hcmem⟩ := fire_transfer hinit hcells hc hh hp fire
    obtain ⟨final₂, hrest₂, hcf, hhf, hpf⟩ :=
      ih (m₂ := { mem := mem₂, history := m₂.history ++ [.issued a x], pending := _ })
        hcmem (by simp [hh]) rfl
    refine ⟨final₂, .cons ?_ ?_ ?_ hfire₂ hrest₂, hcf, hhf, hpf⟩
    · rw [← hsymm]; exact acc
    · intro k p m hmem; simp only [Machine.trace, ← hh]; exact avail k p m hmem
    · intro hpf'; apply ord
      rcases hpf' with ⟨old, hold, i, mode, b, p, r, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ | ⟨h1, old, hold, h2, h3⟩
      · exact Or.inl ⟨old, hp ▸ hold, i, mode, b, p, r, h1, h2, h3, hh ▸ h4, h5, h6, h7, h8, h9⟩
      · exact Or.inr ⟨h1, old, hp ▸ hold, h2, h3⟩

/-- Forward single-step simulation: every `step` of `repairedSliceLaunchCore` is matched by an
identical-choice `step` of `refNoIntraLaunch` preserving `SliceSim`. -/
theorem sliceSim_step_fwd {dropRelay : Bool} {K : Nat} {reach : ShmemReach}
    {p : Params} {w : CellWrites} {s₁ s₂ s₁' : Config Nat} {c : Choice}
    (hsim : SliceSim s₁ s₂)
    (hstep : step (repairedSliceLaunchCore dropRelay K reach p w) s₁ c s₁') :
    ∃ s₂', step (refNoIntraLaunch dropRelay K reach p w) s₂ c s₂' ∧ SliceSim s₁' s₂' := by
  have hm := launch_meta_eq dropRelay K reach p w
  cases hstep with
  | @segment a pc seg₁ mem₁ atPC code owner access success =>
    have heq := repairedSliceLaunchCore_seg_equiv dropRelay K reach p w a pc
    rw [← code] at heq
    obtain ⟨mem₂, hrun₂, hcmem⟩ := heq.run_fwd s₁.mem s₂.mem mem₁ hsim.cell_eq success
    have hreads := heq.reads_eq s₁.mem s₂.mem hsim.cell_eq
    have hwrites := heq.writes_eq s₁.mem s₂.mem hsim.cell_eq
    have hnext := repairedSliceLaunchCore_next_eq dropRelay K reach p w a pc s₁.mem
    have hnext2 : ((refNoIntraLaunch dropRelay K reach p w).program a).next pc s₁.mem =
        ((refNoIntraLaunch dropRelay K reach p w).program a).next pc s₂.mem := by
      cases dropRelay <;> rfl
    have hstep₂ : step (refNoIntraLaunch dropRelay K reach p w) s₂ (.agent a)
        { s₂ with
          mem := mem₂
          history := s₂.history ++
            [.segment a ((((refNoIntraLaunch dropRelay K reach p w).program a).segment pc).reads s₂.mem)
                        ((((refNoIntraLaunch dropRelay K reach p w).program a).segment pc).writes s₂.mem)]
          pc := Function.update s₂.pc a (((refNoIntraLaunch dropRelay K reach p w).program a).next pc s₂.mem).cursor } := by
      refine step.segment (hsim.pc_eq ▸ atPC) rfl heq.agent₂ ?_ hrun₂
      intro q hq
      have hq' : q ∈ seg₁.reads s₁.mem ∪ seg₁.writes s₁.mem := by
        simpa only [hreads, hwrites] using hq
      obtain ⟨hacc, hnf⟩ := access q hq'
      exact ⟨hm.2.1 ▸ hacc, by simpa only [Machine.trace, hsim.history_eq] using hnf⟩
    exact ⟨_, hstep₂, ⟨hcmem, by simp [hsim.history_eq, hreads, hwrites], hsim.pending_eq,
      by rw [hsim.pc_eq, hnext, hnext2]⟩⟩
  | @fire a h t k final₁ values atPC owned events =>
    obtain ⟨final₂, hevents₂, hcf, hhf, hpf⟩ :=
      fireGroup_transfer hm.2.1 hm.2.2.2.2.2.2.2 hm.2.2.2.2.2.2.1
        hsim.cell_eq hsim.history_eq hsim.pending_eq events
    exact ⟨_, step.fire (hsim.pc_eq ▸ atPC) owned hevents₂,
      ⟨hcf, hhf, hpf, by rw [hsim.pc_eq]⟩⟩
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hdeliv := step.deliver (l := refNoIntraLaunch dropRelay K reach p w) (s := s₂) (old := old)
      (hsim.pending_eq ▸ outstanding) bound
      (fun hop => by rw [← hm.2.2.2.2.2.2.2, ← count?_eq_of_sim hsim.cell_eq hsim.history_eq]; exact counter hop)
      (fun prior hp hf => ordered prior hp (by
        rcases hf with ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hi⟩, h4⟩
        exact ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hsim.history_eq.symm ▸ hi⟩, h4⟩))
      disjointSignal (hm.2.1 ▸ access) free
    refine ⟨_, hdeliv, ⟨?_, by simp [hsim.history_eq], rfl, hsim.pc_eq⟩⟩
    unfold deliverMemory
    rw [hm.2.2.2.2.2.2.1]
    have hdata : o.values.getD (o.transfer.src.map s₁.mem.cell) =
        o.values.getD (o.transfer.src.map s₂.mem.cell) := by rw [hsim.cell_eq]
    rw [hdata]
    exact bumpMem_cell_eq _ (foldl_put_cell_eq _ _ hsim.cell_eq) b old

/-- Backward single-step simulation: every `step` of `refNoIntraLaunch` is matched by an
identical-choice `step` of `repairedSliceLaunchCore` preserving `SliceSim`. -/
theorem sliceSim_step_bwd {dropRelay : Bool} {K : Nat} {reach : ShmemReach}
    {p : Params} {w : CellWrites} {s₁ s₂ s₂' : Config Nat} {c : Choice}
    (hsim : SliceSim s₁ s₂)
    (hstep : step (refNoIntraLaunch dropRelay K reach p w) s₂ c s₂') :
    ∃ s₁', step (repairedSliceLaunchCore dropRelay K reach p w) s₁ c s₁' ∧ SliceSim s₁' s₂' := by
  have hm := launch_meta_eq dropRelay K reach p w
  cases hstep with
  | @segment a pc seg₂ mem₂ atPC code owner access success =>
    have heq := repairedSliceLaunchCore_seg_equiv dropRelay K reach p w a pc
    rw [← code] at heq
    obtain ⟨mem₁, hrun₁, hcmem⟩ := heq.run_bwd s₁.mem s₂.mem mem₂ hsim.cell_eq success
    have hreads := heq.reads_eq s₁.mem s₂.mem hsim.cell_eq
    have hwrites := heq.writes_eq s₁.mem s₂.mem hsim.cell_eq
    have hnext := repairedSliceLaunchCore_next_eq dropRelay K reach p w a pc s₁.mem
    have hnext2 : ((refNoIntraLaunch dropRelay K reach p w).program a).next pc s₁.mem =
        ((refNoIntraLaunch dropRelay K reach p w).program a).next pc s₂.mem := by
      cases dropRelay <;> rfl
    have hstep₁ : step (repairedSliceLaunchCore dropRelay K reach p w) s₁ (.agent a)
        { s₁ with
          mem := mem₁
          history := s₁.history ++
            [.segment a ((((repairedSliceLaunchCore dropRelay K reach p w).program a).segment pc).reads s₁.mem)
                        ((((repairedSliceLaunchCore dropRelay K reach p w).program a).segment pc).writes s₁.mem)]
          pc := Function.update s₁.pc a
            (((repairedSliceLaunchCore dropRelay K reach p w).program a).next pc s₁.mem).cursor } := by
      refine step.segment (hsim.pc_eq.symm ▸ atPC) rfl heq.agent₁ ?_ hrun₁
      intro q hq
      have hq' : q ∈ seg₂.reads s₂.mem ∪ seg₂.writes s₂.mem := by
        simpa only [← hreads, ← hwrites] using hq
      obtain ⟨hacc, hnf⟩ := access q hq'
      exact ⟨hm.2.1.symm ▸ hacc, by simpa only [Machine.trace, ← hsim.history_eq] using hnf⟩
    exact ⟨_, hstep₁, ⟨hcmem, by simp [hsim.history_eq, hreads, hwrites], hsim.pending_eq,
      by rw [hsim.pc_eq, hnext, hnext2]⟩⟩
  | @fire a h t k final₂ values atPC owned events =>
    obtain ⟨final₁, hevents₁, hcf, hhf, hpf⟩ :=
      fireGroup_transfer hm.2.1.symm hm.2.2.2.2.2.2.2.symm hm.2.2.2.2.2.2.1.symm
        hsim.cell_eq.symm hsim.history_eq.symm hsim.pending_eq.symm events
    exact ⟨_, step.fire (hsim.pc_eq.symm ▸ atPC) owned hevents₁,
      ⟨hcf.symm, hhf.symm, hpf.symm, by rw [hsim.pc_eq]⟩⟩
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hdeliv := step.deliver (l := repairedSliceLaunchCore dropRelay K reach p w) (s := s₁) (old := old)
      (hsim.pending_eq.symm ▸ outstanding) bound
      (fun hop => by rw [hm.2.2.2.2.2.2.2, count?_eq_of_sim hsim.cell_eq hsim.history_eq]; exact counter hop)
      (fun prior hp hf => ordered prior hp (by
        rcases hf with ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hi⟩, h4⟩
        exact ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hsim.history_eq ▸ hi⟩, h4⟩))
      disjointSignal (hm.2.1.symm ▸ access) free
    refine ⟨_, hdeliv, ⟨?_, by simp [hsim.history_eq], rfl, hsim.pc_eq⟩⟩
    unfold deliverMemory
    rw [hm.2.2.2.2.2.2.1]
    have hdata : o.values.getD (o.transfer.src.map s₁.mem.cell) =
        o.values.getD (o.transfer.src.map s₂.mem.cell) := by rw [hsim.cell_eq]
    rw [hdata]
    exact bumpMem_cell_eq _ (foldl_put_cell_eq _ _ hsim.cell_eq) b old

/-- Forward multi-step run simulation. -/
theorem sliceSim_run_fwd {dropRelay : Bool} {K : Nat} {reach : ShmemReach}
    {p : Params} {w : CellWrites} {s₁ s₂ f₁ : Config Nat} {sched : Schedule}
    (hsim : SliceSim s₁ s₂)
    (hrun : Run (repairedSliceLaunchCore dropRelay K reach p w) s₁ sched f₁) :
    ∃ f₂, Run (refNoIntraLaunch dropRelay K reach p w) s₂ sched f₂ ∧ SliceSim f₁ f₂ := by
  induction hrun generalizing s₂ with
  | nil _ => exact ⟨s₂, .nil s₂, hsim⟩
  | cons hstep _ ih =>
    obtain ⟨t₂, ht₂, hsim'⟩ := sliceSim_step_fwd hsim hstep
    obtain ⟨f₂, hf₂, hsimf⟩ := ih hsim'
    exact ⟨f₂, .cons ht₂ hf₂, hsimf⟩

/-- Backward multi-step run simulation. -/
theorem sliceSim_run_bwd {dropRelay : Bool} {K : Nat} {reach : ShmemReach}
    {p : Params} {w : CellWrites} {s₁ s₂ f₂ : Config Nat} {sched : Schedule}
    (hsim : SliceSim s₁ s₂)
    (hrun : Run (refNoIntraLaunch dropRelay K reach p w) s₂ sched f₂) :
    ∃ f₁, Run (repairedSliceLaunchCore dropRelay K reach p w) s₁ sched f₁ ∧ SliceSim f₁ f₂ := by
  induction hrun generalizing s₁ with
  | nil _ => exact ⟨s₁, .nil s₁, hsim⟩
  | cons hstep _ ih =>
    obtain ⟨t₁, ht₁, hsim'⟩ := sliceSim_step_bwd hsim hstep
    obtain ⟨f₁, hf₁, hsimf⟩ := ih hsim'
    exact ⟨f₁, .cons ht₁ hf₁, hsimf⟩

private theorem fault_fwd {dropRelay : Bool} {K : Nat} {reach : ShmemReach}
    {p : Params} {w : CellWrites} {s₁ s₂ : Config Nat}
    (hsim : SliceSim s₁ s₂)
    (hf : Fault (repairedSliceLaunchCore dropRelay K reach p w) s₁) :
    Fault (refNoIntraLaunch dropRelay K reach p w) s₂ := by
  have hm := launch_meta_eq dropRelay K reach p w
  rcases hf with ⟨a, cur, hpc, hnostep, hkind⟩ | ⟨o, ho, hpf⟩
  · left
    refine ⟨a, cur, hsim.pc_eq ▸ hpc, ?_, ?_⟩
    · rintro ⟨next₂, hstep₂⟩
      obtain ⟨next₁, hstep₁, _⟩ := sliceSim_step_bwd hsim hstep₂
      exact hnostep ⟨next₁, hstep₁⟩
    · cases cur with
      | ready _ => trivial
      | waiting h t k =>
        intro ⟨hown, hbg⟩
        apply hkind
        refine ⟨hown, ?_⟩
        obtain ⟨pre, x, post, mid₂, vs, heq, hfg₂, hacc₂, hav₂, hwhy₂⟩ := hbg
        obtain ⟨mid₁, hfg₁, hcm, hhm, hpm⟩ :=
          fireGroup_transfer hm.2.1.symm hm.2.2.2.2.2.2.2.symm hm.2.2.2.2.2.2.1.symm
            hsim.cell_eq.symm hsim.history_eq.symm hsim.pending_eq.symm hfg₂
        refine ⟨pre, x, post, mid₁, vs, heq, hfg₁, hm.2.1.symm ▸ hacc₂, ?_, ?_⟩
        · intro k' q m' hmem; simp only [Machine.trace, ← hhm]; exact hav₂ k' q m' hmem
        · rcases hwhy₂ with hpend | ⟨c, cmp, n, m', actual, hd, he, hcnt, hdis⟩
          · left
            rcases hpend with ⟨old, hold, i, mode, b, q, r, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ | ⟨h1, old, hold, h2, h3⟩
            · exact Or.inl ⟨old, hpm ▸ hold, i, mode, b, q, r, h1, h2, h3, hhm ▸ h4, h5, h6, h7, h8, h9⟩
            · exact Or.inr ⟨h1, old, hpm ▸ hold, h2, h3⟩
          · right
            refine ⟨c, cmp, n, m', actual, hd, he, ?_, hdis⟩
            rw [hm.2.2.2.2.2.2.2, count?_eq_of_sim hcm.symm hhm.symm]; exact hcnt
  · right
    refine ⟨o, hsim.pending_eq ▸ ho, ?_⟩
    rcases hpf with hacc | ⟨k, q, m, hmem, hdead⟩ | ⟨b, hcomp, hop, hcnt⟩ | ⟨b, q, hcomp, hwc, hdst⟩
    · exact Or.inl (by rw [← hm.2.1]; exact hacc)
    · refine Or.inr (Or.inl ⟨k, q, m, hmem, ?_⟩)
      have hrunEq : s₁.Running = s₂.Running := by
        funext c t; simp only [Config.Running, hsim.pc_eq]
      rwa [← hrunEq]
    · refine Or.inr (Or.inr (Or.inl ⟨b, hcomp, hop, ?_⟩))
      rw [← hm.2.2.2.2.2.2.2, ← count?_eq_of_sim hsim.cell_eq hsim.history_eq]
      exact hcnt
    · exact Or.inr (Or.inr (Or.inr ⟨b, q, hcomp, hwc, hdst⟩))

/-! ## 3. Unconditional 7-Field `SoundLaunch` (Both Repaired and Drop-Relay Launches) -/

/-- Unconditional 7-field `SoundLaunch` for `repairedSliceLaunchCore` (both `repairedSliceLaunch`
and `repairedSliceDropRelayLaunch`), including M2 `RosterDiscipline` on `peBar` and `gridBar 0..3`
(zero `intraBar`). -/
theorem repairedSliceLaunchCore_sound (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (repairedSliceLaunchCore dropRelay K reach p w) := by
  have href : SoundLaunch (refNoIntraLaunch dropRelay K reach p w) := by
    cases dropRelay
    · exact fwdNoIntraBar_sound K .repaired reach p w
    · exact fwdNoIntraBarDropRelay_sound K .repaired reach p w
  have hm := launch_meta_eq dropRelay K reach p w
  refine
    { localNext := fun a pc σ τ _ _ => by
        rw [repairedSliceLaunchCore_next_eq, repairedSliceLaunchCore_next_eq]
        cases dropRelay <;> rfl
      footprints := fun a pc =>
        (repairedSliceLaunchCore_seg_equiv dropRelay K reach p w a pc).sound₁
      pidLength := fun a c hs hcta => by
        rw [hm.1] at hs; rw [hm.2.2.2.1]; exact href.pidLength a c hs hcta
      groups := fun a pc σ h t k hnext => by
        rw [repairedSliceLaunchCore_next_eq] at hnext
        exact href.groups a pc σ h t k hnext
      nestedPath := fun init sched f hrun x hx y hy a hxa hya => by
        obtain ⟨f₂, hrun₂, hsim⟩ :=
          sliceSim_run_fwd (sliceSim_initial dropRelay K reach p w init) hrun
        exact href.nestedPath init sched f₂ hrun₂ x (hsim.history_eq ▸ hx) y (hsim.history_eq ▸ hy) a hxa hya
      uniqueThreadPath := fun init sched f hrun x hx y hy c g t hxo hyo a b hxa hyb => by
        obtain ⟨f₂, hrun₂, hsim⟩ :=
          sliceSim_run_fwd (sliceSim_initial dropRelay K reach p w init) hrun
        exact href.uniqueThreadPath init sched f₂ hrun₂ x (hsim.history_eq ▸ hx) y (hsim.history_eq ▸ hy)
          c g t hxo hyo a b hxa hyb
      rosters := fun init sched f hrun => by
        obtain ⟨f₂, hrun₂, hsim⟩ :=
          sliceSim_run_fwd (sliceSim_initial dropRelay K reach p w init) hrun
        rw [rosterDiscipline_eq_of_meta hm.2.2.2.2.2.1 hm.2.2.2.2.2.2.2]
        have htr : f.trace = f₂.trace := by simp [Machine.trace, hsim.history_eq]
        rw [htr]
        exact href.rosters init sched f₂ hrun₂ }

theorem repairedSliceLaunch_sound (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (repairedSliceLaunch K reach p w) :=
  repairedSliceLaunchCore_sound Bool.false K reach p w

theorem repairedSliceDropRelayLaunch_sound (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (repairedSliceDropRelayLaunch K reach p w) :=
  repairedSliceLaunchCore_sound Bool.true K reach p w

/-! ## 4. Full Transferred Judgment Bundle on `repairedSliceLaunch` under `D3HostLaunch2x2` -/

/-- `DRF` on `repairedSliceLaunch K reach p w` under `D3HostLaunch2x2` (carrying `hnnodes : 2 ≥ 1`
and `p.FitsRelay`) and `ValidInit p init`, for arbitrary `reach : ShmemReach` (including `.ownRank`). -/
theorem repairedSlice_drf (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    DRF (repairedSliceLaunch K reach p w) init := by
  have hm := launch_meta_eq Bool.false K reach p w
  intro sched f₁ hrun₁ hrace₁
  obtain ⟨f₂, hrun₂, hsim⟩ := sliceSim_run_fwd (sliceSim_initial Bool.false K reach p w init) hrun₁
  rw [dataRace_eq_of_meta hm.2.2.1 hm.2.2.2.2.2.1 hm.2.2.2.2.2.2.2, hsim.history_eq] at hrace₁
  exact fwdNoIntraBar_drf K reach p w host.fitsRelay hinit sched f₂ hrun₂ hrace₁

/-- `¬ Fault` on every reachable configuration of `repairedSliceLaunch K reach p w`. -/
theorem repairedSlice_no_fault (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (repairedSliceLaunch K reach p w)
      ((repairedSliceLaunch K reach p w).initial init) sched final →
      ¬ Fault (repairedSliceLaunch K reach p w) final := by
  intro sched f₁ hrun₁ hf₁
  obtain ⟨f₂, hrun₂, hsim⟩ := sliceSim_run_fwd (sliceSim_initial Bool.false K reach p w init) hrun₁
  exact fwdNoIntraBar_no_fault K reach p w host.fitsRelay hinit sched f₂ hrun₂ (fault_fwd hsim hf₁)

/-- `Safe` (`SoundLaunch ∧ DRF ∧ ¬ Fault`) on `repairedSliceLaunch K reach p w`. -/
theorem repairedSlice_safe (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    Safe (repairedSliceLaunch K reach p w) init :=
  ⟨repairedSliceLaunch_sound K reach p w,
   repairedSlice_drf K reach p w host hinit,
   repairedSlice_no_fault K reach p w host hinit⟩

/-- `CanCompleteFromEveryPrefix` on `repairedSliceLaunch K reach p w`. -/
theorem repairedSlice_can_complete (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (repairedSliceLaunch K reach p w) init := by
  intro sched f₁ hrun₁
  obtain ⟨f₂, hrun₂, hsim⟩ := sliceSim_run_fwd (sliceSim_initial Bool.false K reach p w init) hrun₁
  obtain ⟨rest, g₂, hrest₂, hcomp₂⟩ :=
    fwdNoIntraBar_can_complete K reach p w host.fitsRelay hinit sched f₂ hrun₂
  obtain ⟨g₁, hrest₁, hsimg⟩ := sliceSim_run_bwd (dropRelay := Bool.false) hsim hrest₂
  exact ⟨rest, g₁, hrest₁, ⟨by rw [hsimg.pc_eq]; exact hcomp₂.1, by rw [hsimg.pending_eq]; exact hcomp₂.2⟩⟩

/-- `Completes` on `repairedSliceLaunch K reach p w`. -/
theorem repairedSlice_completes (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    Completes (repairedSliceLaunch K reach p w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    repairedSlice_can_complete K reach p w host hinit [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, repairedSlice_drf K reach p w host hinit sched final run⟩

private theorem postcondition_of_cell_eq {K : Nat} {p : Params} {init : DistState}
    {f₁ f₂ : Config Nat} (hc : f₁.mem.cell = f₂.mem.cell)
    (hpost : Postcondition K p init f₂) : Postcondition K p init f₁ := by
  rcases hpost with ⟨hp8, hstg, hout, ha2a, hsig, hframe⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro l hl
    obtain ⟨hca, hoa⟩ := hp8 l hl
    exact ⟨fun d s => by simpa only [CountsAgree, hc] using hca d s,
           fun d s => by simpa only [OffsetsAgree, hc] using hoa d s⟩
  · intro l hl s d k hk; simpa only [hc] using hstg l hl s d k hk
  · intro s d k hk; simpa only [hc] using hout s d k hk
  · have ht : outputTensor p f₁.mem = outputTensor p f₂.mem := by
      funext d ij; simp only [outputTensor, hc]
    rwa [ht]
  · intro r idx; simpa only [hc] using hsig r idx
  · intro q hnw; simpa only [hc] using hframe q hnw

/-- Postcondition on every completing schedule of `repairedSliceLaunch K reach p w` (`K ≥ 1`),
including P8 `CountsAgree`/`OffsetsAgree`, signed S7 `AllToAllV p.compactLayout` per expert,
final signal state, and untouched-cell framing. -/
theorem repairedSlice_post (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (repairedSliceLaunch K reach p w)
      ((repairedSliceLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition K p init final := by
  obtain ⟨f₂, hrun₂, hsim⟩ := sliceSim_run_fwd (sliceSim_initial Bool.false K reach p w init) run
  have hcomp₂ : Complete f₂ := ⟨by rw [← hsim.pc_eq]; exact hcomp.1, by rw [← hsim.pending_eq]; exact hcomp.2⟩
  exact postcondition_of_cell_eq hsim.cell_eq
    (fwdNoIntraBar_post K hK reach p w host.fitsRelay hinit hrun₂ hcomp₂)

/-- **`ImplementsAll` on `repairedSliceLaunch K reach p w`** against `Postcondition K p init`
(including signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`),
under `D3HostLaunch2x2` (carrying `hnnodes : 2 ≥ 1`, H1/H2, cooperative grid, `MAJOR_ALIGN = 1`,
`p.FitsRelay`) and `ValidInit p init`, for arbitrary `reach : ShmemReach` (including `.ownRank`). -/
theorem repairedSlice_implements_all (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (repairedSliceLaunch K reach p w) init (Postcondition K p init) :=
  ⟨repairedSlice_safe K reach p w host hinit,
   fun _ _ run hcomp => repairedSlice_post K hK reach p w host hinit run hcomp⟩

/-- **P8 (`CountsAgree ∧ OffsetsAgree`)** on every completing run of `repairedSliceLaunch`. -/
theorem repairedSlice_p8_complete (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (repairedSliceLaunch K reach p w)
      ((repairedSliceLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree (K - 1) p final.mem ∧ OffsetsAgree (K - 1) p final.mem :=
  (repairedSlice_post K hK reach p w host hinit run hcomp).1 (K - 1) (by omega)

/-- **C8 shmem-only zeroing** on `repairedSliceLaunch`: no plain segment write ever touches any
signal word on any reachable run. -/
theorem repairedSlice_c8_zeroing_shmem_only (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (repairedSliceLaunch K reach p w)
        ((repairedSliceLaunch K reach p w).initial init) sched final →
      ∀ x ∈ final.history, ∀ (r : Fin 4) (idx : Fin 12),
        ¬ x.access (sigCellOf r idx) .store .plain := by
  intro sched f₁ hrun₁ x hx r idx hacc
  obtain ⟨f₂, hrun₂, hsim⟩ := sliceSim_run_fwd (sliceSim_initial Bool.false K reach p w init) hrun₁
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hx
  obtain ⟨o, ho⟩ := (fwdNoIntraBar_c8_zeroing_shmem_only K reach p w host.fitsRelay hinit).2
    sched f₂ hrun₂ i x (hsim.history_eq ▸ hi) r idx .store .plain hacc
  cases ho

/-- **Full `K = 1` single-launch bundle** on `repairedSliceSingleLaunch reach p w` (headline
`reach = .ownRank` or arbitrary `reach`). -/
theorem repairedSlice_single_bundle (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    SoundLaunch (repairedSliceSingleLaunch reach p w) ∧
    DRF (repairedSliceSingleLaunch reach p w) init ∧
    (∀ sched final, Run (repairedSliceSingleLaunch reach p w)
      ((repairedSliceSingleLaunch reach p w).initial init) sched final →
      ¬ Fault (repairedSliceSingleLaunch reach p w) final) ∧
    CanCompleteFromEveryPrefix (repairedSliceSingleLaunch reach p w) init ∧
    Completes (repairedSliceSingleLaunch reach p w) init ∧
    ImplementsAll (repairedSliceSingleLaunch reach p w) init (Postcondition 1 p init) :=
  ⟨repairedSliceLaunch_sound 1 reach p w,
   repairedSlice_drf 1 reach p w host hinit,
   repairedSlice_no_fault 1 reach p w host hinit,
   repairedSlice_can_complete 1 reach p w host hinit,
   repairedSlice_completes 1 reach p w host hinit,
   repairedSlice_implements_all 1 (by omega) reach p w host hinit⟩

/-- **`K = 2` sequential multi-launch reuse bundle** on `repairedSliceLaunch 2 reach p w`
(proving C8 shmem-only zeroing + opening/closing PE barriers support consecutive launches). -/
theorem repairedSlice_two_launch_reuse (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    SoundLaunch (repairedSliceLaunch 2 reach p w) ∧
    DRF (repairedSliceLaunch 2 reach p w) init ∧
    CanCompleteFromEveryPrefix (repairedSliceLaunch 2 reach p w) init ∧
    Completes (repairedSliceLaunch 2 reach p w) init ∧
    ImplementsAll (repairedSliceLaunch 2 reach p w) init (Postcondition 2 p init) :=
  ⟨repairedSliceLaunch_sound 2 reach p w,
   repairedSlice_drf 2 reach p w host hinit,
   repairedSlice_can_complete 2 reach p w host hinit,
   repairedSlice_completes 2 reach p w host hinit,
   repairedSlice_implements_all 2 (by omega) reach p w host hinit⟩

#axiomsClean repairedSliceLaunchCore_sound
#axiomsClean repairedSliceLaunch_sound
#axiomsClean repairedSliceDropRelayLaunch_sound
#axiomsClean repairedSlice_drf
#axiomsClean repairedSlice_no_fault
#axiomsClean repairedSlice_safe
#axiomsClean repairedSlice_can_complete
#axiomsClean repairedSlice_completes
#axiomsClean repairedSlice_post
#axiomsClean repairedSlice_implements_all
#axiomsClean repairedSlice_p8_complete
#axiomsClean repairedSlice_c8_zeroing_shmem_only
#axiomsClean repairedSlice_single_bundle
#axiomsClean repairedSlice_two_launch_reuse

#print_trust_assumptions repairedSliceLaunch_sound
#print_trust_assumptions repairedSlice_drf
#print_trust_assumptions repairedSlice_no_fault
#print_trust_assumptions repairedSlice_can_complete
#print_trust_assumptions repairedSlice_completes
#print_trust_assumptions repairedSlice_implements_all
#print_trust_assumptions repairedSlice_single_bundle
#print_trust_assumptions repairedSlice_two_launch_reuse

end VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCorresp
