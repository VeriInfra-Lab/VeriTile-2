-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: whole-launch transfer interface `LoweredSim` (generic SliceSim) from a lowered launch to the source-exact model, and the #1534 R1–R4 bundle carried across it for both `has_input_off` routes (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactCuts
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCorresp
import VeriTile.Meta.StatementAudit
import Aesop
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedHistOff
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Whole-Launch Transfer Interface `LoweredSim` and the R1–R4 Rows (`#1534`)

`RepairedSourceCompose.LaunchEqualsSourceExactModel` asks for an *equality* between a launch and
the hand-built model `sourceExactRepLaunch`; a launch lowered from `SourceCasesFixed.lean.in`
cannot meet it. This module replaces it with a simulation interface:

* `LoweredSim L M` — the `SliceSim` pattern of `RepairedSourceCorresp`, made generic: the two
  launches have the same metadata (`start`, `symm`, `reach`, `gridRank`, `abstractInitial`,
  `roster`, `cells`), the same control flow (`next`), and cell-equivalent segments
  (`SegCellEquiv`: same footprint, lockstep `run`). Register-only differences are allowed.
* Generic transfer: `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`
  and cell-determined postconditions move from `M` to `L` (`LoweredSim.sound`, `.drf`, ...).
* R1–R4 on any `L` with `LoweredSim L (sourceExactSingleLaunch reach p w)` under
  `D3HostLaunch2x2` and `ValidInit`: the `has_input_off = false` route.
* The `has_input_off = true` route (S3 (b), owner list 35): see §4.

R5 (the lowered launch *is* the front end's output for the repaired quotation, and it meets the
interface) waits for the quotation module (R0) and is not in this file. The R1–R4 theorems of
§4 and §5 are about an arbitrary `L` satisfying the interface: proved on an abstract model (S2, owner list 35).

**Sign candidates (owner list 41 item 1).** The `LoweredSim` and `LoweredSimOff` rows above carry
the interface premise and are not signed. The eight sign candidates are R1–R4 instantiated on the
source-exact model itself, with no arbitrary `L` and no simulation premise:
`d3Lowered_R{1,2,3,4}_*_onModel` on `sourceExactSingleLaunch` (`has_input_off = false`, §6) and
`d3LoweredCaller_R{1,2,3,4}_*_onCaller` on `sourceExactCallerLaunch` (`has_input_off = true`, §7).
Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA
proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by
the front end.

**Provisional interface.** `next_eq` asks `L`'s control flow and emissions to equal the model's in
every state, and the model's `next` is memory-free, so every `L` meeting `LoweredSim` or
`LoweredSimOff` has memory-free control flow (`LoweredSimOff.nextMemFree`). The lowered kernel
does not: on the `has_input_off = true` route its put source `input + offset_val` loads
`offset_val` from `in_offsets` (`fixed.py:223, 230`). No lowering of the kernel is known to meet
the interface. R5 is expected to restrict `next_eq` to reachable states; that changes the R1–R4
statements below, which are then re-signed. The only witnesses here are the model itself and a
one-segment variant of it (§6, §7).

**Trust.** Every R theorem takes A23 `d3_signal_wait_acquire` as a premise and reports it in
`#print_trust_assumptions` (signed A23 row, owner list 36 item 1). The model's waits W1–W4
(`fixed.py` L253, L290, L319, L320) are `.shmem .acquire` waits; on hardware that reading is what
A23 licenses (S6). No proof step uses its content. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCorresp
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactCuts
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open private bumpMem deliverMemory from VeriTile.Dist.Exec

/-! ## 1. The interface -/

/-- Lowered-launch simulation interface (`#1534` R1–R4). `L` is the lowered launch, `M` the model.
Metadata and control flow agree, and every segment of `L` is cell-equivalent to the segment of `M`
at the same agent and program point. -/
structure LoweredSim (L M : Launch Nat) : Prop where
  start_eq : L.start = M.start
  symm_eq : L.symm = M.symm
  reach_eq : L.reach = M.reach
  gridRank_eq : L.gridRank = M.gridRank
  abstractInitial_eq : L.abstractInitial = M.abstractInitial
  roster_eq : L.roster = M.roster
  cells_eq : L.cells = M.cells
  next_eq : ∀ a pc σ, (L.program a).next pc σ = (M.program a).next pc σ
  seg : ∀ a pc, SegCellEquiv a ((L.program a).segment pc) ((M.program a).segment pc)

/-- The model's control flow ignores memory (true of every `sourceExactLaunch`). -/
def NextMemFree (M : Launch Nat) : Prop :=
  ∀ a pc σ τ, (M.program a).next pc σ = (M.program a).next pc τ

theorem sourceExactLaunch_nextMemFree (K : Nat) (flags : SourceExactFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : NextMemFree (sourceExactLaunch K flags reach p w) :=
  fun _ _ _ _ => rfl

theorem LoweredSim.initialCount_eq {L M : Launch Nat} (h : LoweredSim L M) :
    L.initialCount = M.initialCount := by
  funext c; cases c <;> simp [Launch.initialCount, h.abstractInitial_eq]

theorem LoweredSim.initial {L M : Launch Nat} (h : LoweredSim L M) (init : DistState) :
    SliceSim (L.initial init) (M.initial init) :=
  ⟨rfl, rfl, rfl, by simp [Launch.initial, h.start_eq]⟩

/-! ## 2. Lockstep simulation (the `RepairedSourceCorresp` proofs, generic in the two launches) -/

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

private theorem deliver_cell_eq (w : CellWrites) {s₁ s₂ : Config Nat} (hc : s₁.mem.cell = s₂.mem.cell)
    (o : Outstanding) (b : Bump) (old : Nat) :
    (deliverMemory w s₁.toMachine o b old).cell = (deliverMemory w s₂.toMachine o b old).cell := by
  unfold deliverMemory
  have hdata : o.values.getD (o.transfer.src.map s₁.mem.cell) =
      o.values.getD (o.transfer.src.map s₂.mem.cell) := by rw [hc]
  rw [hdata]
  exact bumpMem_cell_eq _ (foldl_put_cell_eq _ _ hc) b old

/-- Forward step: every step of the lowered launch is matched by a step of the model. -/
theorem LoweredSim.step_fwd {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {s₁ s₂ s₁' : Config Nat} {c : Choice} (hrel : SliceSim s₁ s₂) (hstep : step L s₁ c s₁') :
    ∃ s₂', step M s₂ c s₂' ∧ SliceSim s₁' s₂' := by
  have hic := hsim.initialCount_eq
  cases hstep with
  | @segment a pc seg₁ mem₁ atPC code owner access success =>
    have heq := hsim.seg a pc
    rw [← code] at heq
    obtain ⟨mem₂, hrun₂, hcmem⟩ := heq.run_fwd s₁.mem s₂.mem mem₁ hrel.cell_eq success
    have hreads := heq.reads_eq s₁.mem s₂.mem hrel.cell_eq
    have hwrites := heq.writes_eq s₁.mem s₂.mem hrel.cell_eq
    have hstep₂ : step M s₂ (.agent a)
        { s₂ with
          mem := mem₂
          history := s₂.history ++
            [.segment a (((M.program a).segment pc).reads s₂.mem) (((M.program a).segment pc).writes s₂.mem)]
          pc := Function.update s₂.pc a ((M.program a).next pc s₂.mem).cursor } := by
      refine step.segment (hrel.pc_eq ▸ atPC) rfl heq.agent₂ ?_ hrun₂
      intro q hq
      have hq' : q ∈ seg₁.reads s₁.mem ∪ seg₁.writes s₁.mem := by
        simpa only [hreads, hwrites] using hq
      obtain ⟨hacc, hnf⟩ := access q hq'
      exact ⟨hsim.symm_eq ▸ hacc, by simpa only [Machine.trace, hrel.history_eq] using hnf⟩
    exact ⟨_, hstep₂, ⟨hcmem, by simp [hrel.history_eq, hreads, hwrites], hrel.pending_eq,
      by rw [hrel.pc_eq, hsim.next_eq, hM a pc s₁.mem s₂.mem]⟩⟩
  | @fire a h t k final₁ values atPC owned events =>
    obtain ⟨final₂, hevents₂, hcf, hhf, hpf⟩ :=
      fireGroup_transfer hsim.symm_eq hic hsim.cells_eq
        hrel.cell_eq hrel.history_eq hrel.pending_eq events
    exact ⟨_, step.fire (hrel.pc_eq ▸ atPC) owned hevents₂,
      ⟨hcf, hhf, hpf, by rw [hrel.pc_eq]⟩⟩
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hdeliv := step.deliver (l := M) (s := s₂) (old := old)
      (hrel.pending_eq ▸ outstanding) bound
      (fun hop => by rw [← hic, ← count?_eq_of_sim hrel.cell_eq hrel.history_eq]; exact counter hop)
      (fun prior hp hf => ordered prior hp (by
        rcases hf with ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hi⟩, h4⟩
        exact ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hrel.history_eq.symm ▸ hi⟩, h4⟩))
      disjointSignal (hsim.symm_eq ▸ access) free
    refine ⟨_, hdeliv, ⟨?_, by simp [hrel.history_eq], rfl, hrel.pc_eq⟩⟩
    rw [hsim.cells_eq]
    exact deliver_cell_eq M.cells hrel.cell_eq o b old

/-- Backward step: every step of the model is matched by a step of the lowered launch. -/
theorem LoweredSim.step_bwd {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {s₁ s₂ s₂' : Config Nat} {c : Choice} (hrel : SliceSim s₁ s₂) (hstep : step M s₂ c s₂') :
    ∃ s₁', step L s₁ c s₁' ∧ SliceSim s₁' s₂' := by
  have hic := hsim.initialCount_eq
  cases hstep with
  | @segment a pc seg₂ mem₂ atPC code owner access success =>
    have heq := hsim.seg a pc
    rw [← code] at heq
    obtain ⟨mem₁, hrun₁, hcmem⟩ := heq.run_bwd s₁.mem s₂.mem mem₂ hrel.cell_eq success
    have hreads := heq.reads_eq s₁.mem s₂.mem hrel.cell_eq
    have hwrites := heq.writes_eq s₁.mem s₂.mem hrel.cell_eq
    have hstep₁ : step L s₁ (.agent a)
        { s₁ with
          mem := mem₁
          history := s₁.history ++
            [.segment a (((L.program a).segment pc).reads s₁.mem) (((L.program a).segment pc).writes s₁.mem)]
          pc := Function.update s₁.pc a ((L.program a).next pc s₁.mem).cursor } := by
      refine step.segment (hrel.pc_eq.symm ▸ atPC) rfl heq.agent₁ ?_ hrun₁
      intro q hq
      have hq' : q ∈ seg₂.reads s₂.mem ∪ seg₂.writes s₂.mem := by
        simpa only [← hreads, ← hwrites] using hq
      obtain ⟨hacc, hnf⟩ := access q hq'
      exact ⟨hsim.symm_eq.symm ▸ hacc, by simpa only [Machine.trace, ← hrel.history_eq] using hnf⟩
    exact ⟨_, hstep₁, ⟨hcmem, by simp [hrel.history_eq, hreads, hwrites], hrel.pending_eq,
      by rw [hrel.pc_eq, hsim.next_eq, hM a pc s₁.mem s₂.mem]⟩⟩
  | @fire a h t k final₂ values atPC owned events =>
    obtain ⟨final₁, hevents₁, hcf, hhf, hpf⟩ :=
      fireGroup_transfer hsim.symm_eq.symm hic.symm hsim.cells_eq.symm
        hrel.cell_eq.symm hrel.history_eq.symm hrel.pending_eq.symm events
    exact ⟨_, step.fire (hrel.pc_eq.symm ▸ atPC) owned hevents₁,
      ⟨hcf.symm, hhf.symm, hpf.symm, by rw [hrel.pc_eq]⟩⟩
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hdeliv := step.deliver (l := L) (s := s₁) (old := old)
      (hrel.pending_eq.symm ▸ outstanding) bound
      (fun hop => by rw [hic, count?_eq_of_sim hrel.cell_eq hrel.history_eq]; exact counter hop)
      (fun prior hp hf => ordered prior hp (by
        rcases hf with ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hi⟩, h4⟩
        exact ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hrel.history_eq ▸ hi⟩, h4⟩))
      disjointSignal (hsim.symm_eq.symm ▸ access) free
    refine ⟨_, hdeliv, ⟨?_, by simp [hrel.history_eq], rfl, hrel.pc_eq⟩⟩
    rw [hsim.cells_eq]
    exact deliver_cell_eq M.cells hrel.cell_eq o b old

theorem LoweredSim.run_fwd {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {s₁ s₂ f₁ : Config Nat} {sched : Schedule} (hrel : SliceSim s₁ s₂) (hrun : Run L s₁ sched f₁) :
    ∃ f₂, Run M s₂ sched f₂ ∧ SliceSim f₁ f₂ := by
  induction hrun generalizing s₂ with
  | nil _ => exact ⟨s₂, .nil s₂, hrel⟩
  | cons hstep _ ih =>
    obtain ⟨t₂, ht₂, hrel'⟩ := hsim.step_fwd hM hrel hstep
    obtain ⟨f₂, hf₂, hrelf⟩ := ih hrel'
    exact ⟨f₂, .cons ht₂ hf₂, hrelf⟩

theorem LoweredSim.run_bwd {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {s₁ s₂ f₂ : Config Nat} {sched : Schedule} (hrel : SliceSim s₁ s₂) (hrun : Run M s₂ sched f₂) :
    ∃ f₁, Run L s₁ sched f₁ ∧ SliceSim f₁ f₂ := by
  induction hrun generalizing s₁ with
  | nil _ => exact ⟨s₁, .nil s₁, hrel⟩
  | cons hstep _ ih =>
    obtain ⟨t₁, ht₁, hrel'⟩ := hsim.step_bwd hM hrel hstep
    obtain ⟨f₁, hf₁, hrelf⟩ := ih hrel'
    exact ⟨f₁, .cons ht₁ hf₁, hrelf⟩

theorem LoweredSim.fault_fwd {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {s₁ s₂ : Config Nat} (hrel : SliceSim s₁ s₂) (hf : Fault L s₁) : Fault M s₂ := by
  have hic := hsim.initialCount_eq
  rcases hf with ⟨a, cur, hpc, hnostep, hkind⟩ | ⟨o, ho, hpf⟩
  · left
    refine ⟨a, cur, hrel.pc_eq ▸ hpc, ?_, ?_⟩
    · rintro ⟨next₂, hstep₂⟩
      obtain ⟨next₁, hstep₁, _⟩ := hsim.step_bwd hM hrel hstep₂
      exact hnostep ⟨next₁, hstep₁⟩
    · cases cur with
      | ready _ => trivial
      | waiting h t k =>
        intro ⟨hown, hbg⟩
        apply hkind
        refine ⟨hown, ?_⟩
        obtain ⟨pre, x, post, mid₂, vs, heq, hfg₂, hacc₂, hav₂, hwhy₂⟩ := hbg
        obtain ⟨mid₁, hfg₁, hcm, hhm, hpm⟩ :=
          fireGroup_transfer hsim.symm_eq.symm hic.symm hsim.cells_eq.symm
            hrel.cell_eq.symm hrel.history_eq.symm hrel.pending_eq.symm hfg₂
        refine ⟨pre, x, post, mid₁, vs, heq, hfg₁, hsim.symm_eq.symm ▸ hacc₂, ?_, ?_⟩
        · intro k' q m' hmem; simp only [Machine.trace, ← hhm]; exact hav₂ k' q m' hmem
        · rcases hwhy₂ with hpend | ⟨c, cmp, n, m', actual, hd, he, hcnt, hdis⟩
          · left
            rcases hpend with ⟨old, hold, i, mode, b, q, r, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ | ⟨h1, old, hold, h2, h3⟩
            · exact Or.inl ⟨old, hpm ▸ hold, i, mode, b, q, r, h1, h2, h3, hhm ▸ h4, h5, h6, h7, h8, h9⟩
            · exact Or.inr ⟨h1, old, hpm ▸ hold, h2, h3⟩
          · right
            refine ⟨c, cmp, n, m', actual, hd, he, ?_, hdis⟩
            rw [hic, count?_eq_of_sim hcm.symm hhm.symm]; exact hcnt
  · right
    refine ⟨o, hrel.pending_eq ▸ ho, ?_⟩
    rcases hpf with hacc | ⟨k, q, m, hmem, hdead⟩ | ⟨b, hcomp, hop, hcnt⟩ | ⟨b, q, hcomp, hwc, hdst⟩
    · exact Or.inl (by rw [← hsim.symm_eq]; exact hacc)
    · refine Or.inr (Or.inl ⟨k, q, m, hmem, ?_⟩)
      have hrunEq : s₁.Running = s₂.Running := by
        funext c t; simp only [Config.Running, hrel.pc_eq]
      rwa [← hrunEq]
    · refine Or.inr (Or.inr (Or.inl ⟨b, hcomp, hop, ?_⟩))
      rw [← hic, ← count?_eq_of_sim hrel.cell_eq hrel.history_eq]
      exact hcnt
    · exact Or.inr (Or.inr (Or.inr ⟨b, q, hcomp, hwc, hdst⟩))

/-! ## 3. Generic transfer of the judgments -/

theorem LoweredSim.sound {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    (href : SoundLaunch M) : SoundLaunch L where
  localNext a pc σ τ hag hloc := by
    rw [hsim.next_eq, hsim.next_eq]; exact hM a pc σ τ
  footprints a pc := (hsim.seg a pc).sound₁
  pidLength a c hs hcta := by
    rw [hsim.start_eq] at hs; rw [hsim.gridRank_eq]; exact href.pidLength a c hs hcta
  groups a pc σ h t k hnext := by
    rw [hsim.next_eq] at hnext
    exact href.groups a pc σ h t k hnext
  nestedPath init sched f hrun x hx y hy a hxa hya := by
    obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun
    exact href.nestedPath init sched f₂ hrun₂ x (hrel.history_eq ▸ hx) y (hrel.history_eq ▸ hy) a hxa hya
  uniqueThreadPath init sched f hrun x hx y hy c g t hxo hyo a b hxa hyb := by
    obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun
    exact href.uniqueThreadPath init sched f₂ hrun₂ x (hrel.history_eq ▸ hx) y (hrel.history_eq ▸ hy)
      c g t hxo hyo a b hxa hyb
  rosters init sched f hrun := by
    obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun
    rw [rosterDiscipline_eq_of_meta hsim.roster_eq hsim.initialCount_eq]
    have htr : f.trace = f₂.trace := by simp [Machine.trace, hrel.history_eq]
    rw [htr]
    exact href.rosters init sched f₂ hrun₂

theorem LoweredSim.drf {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {init : DistState} (href : DRF M init) : DRF L init := by
  intro sched f₁ hrun₁ hrace₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  rw [dataRace_eq_of_meta hsim.reach_eq hsim.roster_eq hsim.initialCount_eq, hrel.history_eq] at hrace₁
  exact href sched f₂ hrun₂ hrace₁

theorem LoweredSim.no_fault {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {init : DistState}
    (href : ∀ sched final, Run M (M.initial init) sched final → ¬ Fault M final) :
    ∀ sched final, Run L (L.initial init) sched final → ¬ Fault L final := by
  intro sched f₁ hrun₁ hf₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  exact href sched f₂ hrun₂ (hsim.fault_fwd hM hrel hf₁)

theorem LoweredSim.can_complete {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {init : DistState} (href : CanCompleteFromEveryPrefix M init) :
    CanCompleteFromEveryPrefix L init := by
  intro sched f₁ hrun₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  obtain ⟨rest, g₂, hrest₂, hcomp₂⟩ := href sched f₂ hrun₂
  obtain ⟨g₁, hrest₁, hrelg⟩ := hsim.run_bwd hM hrel hrest₂
  exact ⟨rest, g₁, hrest₁, ⟨by rw [hrelg.pc_eq]; exact hcomp₂.1, by rw [hrelg.pending_eq]; exact hcomp₂.2⟩⟩

theorem LoweredSim.completes {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {init : DistState} (hdrf : DRF M init) (href : CanCompleteFromEveryPrefix M init) :
    Completes L init := by
  obtain ⟨sched, final, run, hcomp⟩ := hsim.can_complete hM href [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, hsim.drf hM hdrf sched final run⟩

/-- A postcondition that only looks at final memory cells. -/
def CellDetermined (spec : Config Nat → Prop) : Prop :=
  ∀ f₁ f₂ : Config Nat, f₁.mem.cell = f₂.mem.cell → spec f₂ → spec f₁

theorem LoweredSim.implements_all {L M : Launch Nat} (hsim : LoweredSim L M) (hM : NextMemFree M)
    {init : DistState} {spec : Config Nat → Prop} (hspec : CellDetermined spec)
    (href : ImplementsAll M init spec) : ImplementsAll L init spec := by
  obtain ⟨⟨hsound, hdrf, hnf⟩, hpost⟩ := href
  refine ⟨⟨hsim.sound hM hsound, hsim.drf hM hdrf, hsim.no_fault hM hnf⟩, ?_⟩
  intro sched f₁ hrun₁ hcomp₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  have hcomp₂ : Complete f₂ :=
    ⟨by rw [← hrel.pc_eq]; exact hcomp₁.1, by rw [← hrel.pending_eq]; exact hcomp₁.2⟩
  exact hspec f₁ f₂ hrel.cell_eq (hpost sched f₂ hrun₂ hcomp₂)

theorem exactPostcondition_cellDetermined (K : Nat) (p : Params) (init : DistState) :
    CellDetermined (ExactPostcondition K p init) := by
  intro f₁ f₂ hc hpost
  rcases hpost with ⟨hp8, hstg, hout, ha2a, hsig, hframe⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro l hl
    obtain ⟨hca, hoa⟩ := hp8 l hl
    exact ⟨fun d s => by simpa only [ExactCountsAgree, hc] using hca d s,
           fun d s => by simpa only [ExactOffsetsAgree, hc] using hoa d s⟩
  · intro l hl s d k hk; simpa only [hc] using hstg l hl s d k hk
  · intro s d k hk; simpa only [hc] using hout s d k hk
  · have ht : outputTensor p f₁.mem = outputTensor p f₂.mem := by
      funext d ij; simp only [outputTensor, hc]
    rwa [ht]
  · intro r; simpa only [hc] using hsig r
  · intro q hnw; simpa only [hc] using hframe q hnw

/-! ## 4. R1–R4, `has_input_off = false` route

`D3HostLaunch2x2` pins `has_input_off = false` (`hasInputOffFalse`, `fixed.py:628`). -/

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R1 (`has_input_off = false`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. Every run of a launch `L` in `LoweredSim` with the
source-exact model is safe: `SoundLaunch`, `DRF`, no `Fault`. -/
theorem d3Lowered_R1_safe (L : Launch Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    SoundLaunch L ∧ DRF L init ∧
      (∀ sched final, Run L (L.initial init) sched final → ¬ Fault L final) := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨hs, hdrf, hnf, _, _, _⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact ⟨hsim.sound hM hs, hsim.drf hM hdrf, hsim.no_fault hM hnf⟩

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R2 (`has_input_off = false`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. `ImplementsAll` against `ExactPostcondition`, which includes
the signed S7 `AllToAllV p.compactLayout` per expert. -/
theorem d3Lowered_R2_implementsAll (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    ImplementsAll L init (ExactPostcondition 1 p init) := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨_, _, _, _, _, himp⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact hsim.implements_all hM (exactPostcondition_cellDetermined 1 p init) himp

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R3 (`has_input_off = false`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. A race-free completing run exists. -/
theorem d3Lowered_R3_completes (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    Completes L init := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨_, hdrf, _, hcc, _, _⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact hsim.completes hM hdrf hcc

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R4 (`has_input_off = false`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. Every reachable prefix extends to completion. -/
theorem d3Lowered_R4_canComplete (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    CanCompleteFromEveryPrefix L init := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨_, _, _, hcc, _, _⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact hsim.can_complete hM hcc

/-! ## 5. `has_input_off = true` route (S3 (b), owner list 35)

On this route the kernel skips scan 2 (`fixed.py:175-184`): `in_offsets = in_splits_offsets + nsplits`
(`fixed.py:127`) holds the caller's offsets and the kernel only reads them (`fixed.py:223`). A
lowered launch for this route therefore agrees with the source-exact model on every cell except the
16 `in_offsets` words, which the model fills with `Params.sendOffset` (scan 2) and the kernel never
writes. `LoweredSimOff InOffCells` is `LoweredSim` relaxed to exactly those cells. The relaxation is
sound because the model never reads or writes them in any emission or transfer
(`sourceExact_avoids_inOff`); its only reader is the read-only segment `readMetaForPushSeg`.

**Where the caller premise is used.** The model's puts take their source address from the static
`Params.sendOffset`, so R1–R4 below hold for every `L` in the relaxed simulation, with no premise
on `in_offsets`. The lowered kernel computes the put source as `input + offset_val`, with
`offset_val` loaded from `in_offsets` (`fixed.py:223, 230`). Matching that put to the model's put,
which is R5's job, needs the named premise `CallerInOffsetsExclusivePrefix`: the caller's offsets
are the exclusive prefix sum of the splits. `callerPrefix_eq_scan2` shows that the premise makes the
caller's words equal to what scan 2 writes on the `false` route.

**Segment footprints (S3 (b)).** `SegCellEquivOff` asks the lowered segment for the model's
footprint off `E` and for no more than the model's on `E`; histories are related by `HistEqOff`
(`RepairedHistOff`), under which every model `HB` edge is a lowered one and every lowered race a
model race. A launch whose scan 2 leaves `in_offsets` unwritten meets these footprint conditions:
`sourceExactCaller_loweredSimOff` (§7), while the strict `LoweredSim` rejects it
(`sourceExactCaller_not_loweredSim`). That witness still takes its put sources from the static
`Params.sendOffset`. A faithful `true`-route lowering loads `offset_val` from `in_offsets`
(`fixed.py:223, 230`), so its `next` depends on memory and it does not meet `next_eq`
(`LoweredSimOff.nextMemFree`); closing that is R5's change of the interface. -/

/-- The 16 `in_offsets` words of the 2 × 2 geometry. -/
def InOffCells (q : Addr) : Prop := ∃ r d : Fin 4, q = inOffCell r d

theorem not_inOffCells_of_region {q : Addr} (h : q.region ≠ "in_offsets") : ¬ InOffCells q := by
  rintro ⟨r, d, rfl⟩; exact h rfl

/-- **Named premise of the `has_input_off = true` route (S3 (b)).** The caller's offsets
`in_splits_offsets[nsplits : 2 * nsplits]` are the exclusive prefix sum of its splits. -/
def CallerInOffsetsExclusivePrefix (p : Params) (init : DistState) : Prop :=
  ∀ r d : Fin 4, init.cell (inOffCell r d) = .of .nat (p.sendOffset r d)

/-- Under the caller premise, the caller's `in_offsets` words equal what scan 2 writes on the
`has_input_off = false` route (`buildMetaSeg`, `fixed.py:176`). -/
theorem callerPrefix_eq_scan2 (p : Params) {init : DistState} (hinit : ValidInit p init)
    (hpre : CallerInOffsetsExclusivePrefix p init) (r d : Fin 4) :
    init.cell (inOffCell r d) = (buildMetaState r init).cell (inOffCell r d) := by
  rw [hpre r d, buildMetaState_inOff p r d init (fun k => hinit r k)]

/-- Memory agrees off the exempt cells `E`. -/
def AgreeOff (E : Addr → Prop) (σ₁ σ₂ : DistState) : Prop :=
  ∀ q, ¬ E q → σ₁.cell q = σ₂.cell q

/-- A transfer neither reads nor writes `E`, at initiation or at delivery. -/
def TransferAvoids (E : Addr → Prop) (t : Transfer) : Prop :=
  (∀ q ∈ t.src, ¬ E q) ∧ ∀ k q m, (k, q, m) ∈ (Event.complete t).accesses → ¬ E q

/-- An event does not touch `E`; an initiation also carries a transfer that does not. -/
def EventAvoids (E : Addr → Prop) (e : Event) : Prop :=
  (∀ k q m, (k, q, m) ∈ e.accesses → ¬ E q) ∧ ∀ t, e = .initiate t → TransferAvoids E t

/-- No emission of the model touches `E`. -/
def ModelAvoids (E : Addr → Prop) (M : Launch Nat) : Prop :=
  ∀ a pc σ h t k, (M.program a).next pc σ = .emitGroup h t k → ∀ x ∈ h :: t, EventAvoids E x.event

/-- `SegCellEquiv` relaxed to agreement off `E`. -/
structure SegCellEquivOff (E : Addr → Prop) (a : Agent) (seg₁ seg₂ : Segment) : Prop where
  agent₁ : seg₁.agent = a
  agent₂ : seg₂.agent = a
  sound₁ : seg₁.FootprintSound
  reads_off : ∀ σ₁ σ₂, AgreeOff E σ₁ σ₂ → ∀ q, ¬ E q → (q ∈ seg₁.reads σ₁ ↔ q ∈ seg₂.reads σ₂)
  writes_off : ∀ σ₁ σ₂, AgreeOff E σ₁ σ₂ → ∀ q, ¬ E q → (q ∈ seg₁.writes σ₁ ↔ q ∈ seg₂.writes σ₂)
  /-- On `E` the lowered segment reads and writes no more than the model's. -/
  reads_sub : ∀ σ₁ σ₂, AgreeOff E σ₁ σ₂ → ∀ q, E q → q ∈ seg₁.reads σ₁ → q ∈ seg₂.reads σ₂
  writes_sub : ∀ σ₁ σ₂, AgreeOff E σ₁ σ₂ → ∀ q, E q → q ∈ seg₁.writes σ₁ → q ∈ seg₂.writes σ₂
  run_fwd : ∀ σ₁ σ₂ σ₁', AgreeOff E σ₁ σ₂ → seg₁.run σ₁ = some σ₁' →
    ∃ σ₂', seg₂.run σ₂ = some σ₂' ∧ AgreeOff E σ₁' σ₂'
  run_bwd : ∀ σ₁ σ₂ σ₂', AgreeOff E σ₁ σ₂ → seg₂.run σ₂ = some σ₂' →
    ∃ σ₁', seg₁.run σ₁ = some σ₁' ∧ AgreeOff E σ₁' σ₂'

/-- `LoweredSim` relaxed to the exempt cells `E`, which the model never touches in an event. -/
structure LoweredSimOff (E : Addr → Prop) (L M : Launch Nat) : Prop where
  start_eq : L.start = M.start
  symm_eq : L.symm = M.symm
  reach_eq : L.reach = M.reach
  gridRank_eq : L.gridRank = M.gridRank
  abstractInitial_eq : L.abstractInitial = M.abstractInitial
  roster_eq : L.roster = M.roster
  cells_eq : L.cells = M.cells
  next_eq : ∀ a pc σ, (L.program a).next pc σ = (M.program a).next pc σ
  seg : ∀ a pc, SegCellEquivOff E a ((L.program a).segment pc) ((M.program a).segment pc)
  avoids : ModelAvoids E M
  /-- The model may access `E` from every agent (`in_offsets` is a symmetric buffer). -/
  exempt_accessible : ∀ a q, E q → AccessibleAt M.symm a q

/-- Every event of a history avoids `E`. -/
def HistAvoid (E : Addr → Prop) (h : History) : Prop :=
  ∀ x ∈ h, ∀ ae ∈ x.event?, EventAvoids E ae.2

theorem HistAvoid.snoc {E : Addr → Prop} {h : History} (hh : HistAvoid E h) {x : Occurrence}
    (hx : ∀ ae ∈ x.event?, EventAvoids E ae.2) : HistAvoid E (h ++ [x]) := by
  intro y hy
  rcases List.mem_append.mp hy with hy | hy
  · exact hh y hy
  · rw [List.mem_singleton] at hy; subst hy; exact hx

/-- No transfer of a history whose events avoid `E` has an `E` cell in flight. -/
theorem HistAvoid.not_inFlight {E : Addr → Prop} {h : History} (hh : HistAvoid E h) {q : Addr}
    (hq : E q) : ¬ InFlight (h.filterMap Occurrence.event?) q := by
  rintro ⟨t, hpos, hdst⟩
  unfold Transfer.pending at hpos
  have hcnt : 0 < (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) := by omega
  obtain ⟨ae, hae, heq⟩ := List.countP_pos_iff.mp hcnt
  rw [decide_eq_true_eq] at heq
  obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hae
  have ht := (hh occ hocc ae hev).2 t heq
  exact ht.2 .store q .plain (by simp [Event.accesses, hdst]) hq

private theorem segment_noEvent {E : Addr → Prop} (a : Agent) (r w : Set Addr) :
    ∀ ae ∈ (Occurrence.segment a r w).event?, EventAvoids E ae.2 := by
  intro ae hae; simp [Occurrence.event?] at hae

private theorem delivered_avoids {E : Addr → Prop} {o : Outstanding} (ho : TransferAvoids E o.transfer) :
    ∀ ae ∈ (Occurrence.delivered o.owner o.transfer o.start).event?, EventAvoids E ae.2 := by
  intro ae hae
  simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
  subst hae
  exact ⟨fun k q m h => ho.2 k q m h, fun t h => by cases h⟩

/-- Configurations agree off `E`, their histories are related by `HistEqOff`, and the model's
pending transfers, waiting groups and past events avoid `E`. -/
structure SimOff (E : Addr → Prop) (s₁ s₂ : Config Nat) : Prop where
  cell_off : AgreeOff E s₁.mem s₂.mem
  history_off : HistEqOff E s₁.history s₂.history
  pending_eq : s₁.pending = s₂.pending
  pc_eq : s₁.pc = s₂.pc
  pc_avoid : ∀ a h t k, s₂.pc a = some (.waiting h t k) → ∀ x ∈ h :: t, EventAvoids E x.event
  pending_avoid : ∀ o ∈ s₂.pending, TransferAvoids E o.transfer
  hist_avoid : HistAvoid E s₂.history

/-- **Boundary of the interface.** A launch meeting `LoweredSimOff` against a model whose control
flow is memory-free has memory-free control flow itself. -/
theorem LoweredSimOff.nextMemFree {E} {L M : Launch Nat} (h : LoweredSimOff E L M) (hM : NextMemFree M) :
    NextMemFree L := fun a pc σ τ => by rw [h.next_eq, h.next_eq]; exact hM a pc σ τ

theorem LoweredSimOff.initialCount_eq {E} {L M : Launch Nat} (h : LoweredSimOff E L M) :
    L.initialCount = M.initialCount := by
  funext c; cases c <;> simp [Launch.initialCount, h.abstractInitial_eq]

theorem LoweredSimOff.initial {E} {L M : Launch Nat} (h : LoweredSimOff E L M) (init : DistState) :
    SimOff E (L.initial init) (M.initial init) where
  cell_off _ _ := rfl
  history_off := HistEqOff.refl E _
  pending_eq := rfl
  pc_eq := by simp [Launch.initial, h.start_eq]
  pc_avoid a _ _ _ hpc := by simp [Launch.initial] at hpc
  pending_avoid o ho := by simp [Launch.initial] at ho
  hist_avoid x hx := by simp [Launch.initial] at hx

private theorem put_agreeOff {E : Addr → Prop} (w : CellWrites) {σ₁ σ₂ : DistState}
    (hc : AgreeOff E σ₁ σ₂) (p : Addr) (v : MemCell) : AgreeOff E (w.put σ₁ p v) (w.put σ₂ p v) := by
  intro q hq
  by_cases hqp : q = p
  · subst hqp; rw [w.read_same, w.read_same]
  · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hc q hq]

private theorem foldl_put_agreeOff {E : Addr → Prop} (w : CellWrites) (xs : List (Addr × MemCell))
    {σ₁ σ₂ : DistState} (hc : AgreeOff E σ₁ σ₂) :
    AgreeOff E (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ₁)
      (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ₂) := by
  induction xs generalizing σ₁ σ₂ with
  | nil => exact hc
  | cons pv rest ih => exact ih (put_agreeOff w hc pv.1 pv.2)

private theorem bumpMem_agreeOff {E : Addr → Prop} (w : CellWrites) {σ₁ σ₂ : DistState}
    (hc : AgreeOff E σ₁ σ₂) (b : Bump) (old : Nat) :
    AgreeOff E (bumpMem w σ₁ b old) (bumpMem w σ₂ b old) := by
  unfold bumpMem
  cases b.counter with
  | word p => exact put_agreeOff w hc p _
  | _ => exact hc

private theorem count?_eq_off {E : Addr → Prop} {m₁ m₂ : Machine} (hc : AgreeOff E m₁.mem m₂.mem)
    (hh : m₁.history.filterMap Occurrence.event? = m₂.history.filterMap Occurrence.event?)
    (init : Counter → Nat) (c : Counter) (hw : ∀ p, c = .word p → ¬ E p) :
    m₁.count? init c = m₂.count? init c := by
  cases c with
  | word p => simp [Machine.count?, hc p (hw p rfl)]
  | _ => simp [Machine.count?, Machine.trace, hh]

private theorem fire_transfer_off {E : Addr → Prop} {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (hinit : l₁.initialCount = l₂.initialCount) (hcells : l₁.cells = l₂.cells)
    {m₁ m₂ : Machine} (hc : AgreeOff E m₁.mem m₂.mem)
    (hh : m₁.history.filterMap Occurrence.event? = m₂.history.filterMap Occurrence.event?)
    (hlen : m₁.history.length = m₂.history.length)
    (hp : m₁.pending = m₂.pending) {x : Emission} (hx : EventAvoids E x.event)
    {mem₁ : DistState} {pend₁ : List Outstanding}
    {v : Option MemCell} (hf : Fire l₁ m₁ x mem₁ pend₁ v) :
    ∃ mem₂, Fire l₂ m₂ x mem₂ pend₁ v ∧ AgreeOff E mem₁ mem₂ := by
  cases hf with
  | load a p m =>
    have hp' : ¬ E p := hx.1 .load p m (by simp [Event.accesses])
    refine ⟨m₂.mem, ?_, hc⟩
    rw [hc p hp', hp]; exact Fire.load a p m
  | store a p m v =>
    refine ⟨l₂.cells.put m₂.mem p v, ?_, ?_⟩
    · rw [hp]; exact Fire.store a p m v
    · rw [hcells]; exact put_agreeOff l₂.cells hc p v
  | update a p m f =>
    have hp' : ¬ E p := hx.1 .update p m (by simp [Event.accesses])
    refine ⟨l₂.cells.put m₂.mem p (f (m₂.mem.cell p)), ?_, ?_⟩
    · rw [hc p hp', hp]; exact Fire.update a p m f
    · rw [hcells, show f (m₁.mem.cell p) = f (m₂.mem.cell p) by rw [hc p hp']]
      exact put_agreeOff l₂.cells hc p _
  | fence a m =>
    refine ⟨m₂.mem, ?_, hc⟩
    rw [hp]; exact Fire.fence a m
  | wait a c cmp n m old hread hen =>
    have hw : ∀ p, c = .word p → ¬ E p := by
      rintro p rfl; exact hx.1 .load p m (by simp [Event.accesses])
    refine ⟨m₂.mem, ?_, hc⟩
    rw [hp]
    exact Fire.wait a c cmp n m old
      (by rw [← hinit, ← count?_eq_off hc hh _ c hw]; exact hread) hen
  | bump a b old hread =>
    have hw : ∀ p, b.counter = .word p → ¬ E p := by
      intro p hb; exact hx.1 b.op.kind p b.mode (by simp [Event.accesses, Bump.accesses, hb])
    refine ⟨bumpMem l₂.cells m₂.mem b old, ?_, ?_⟩
    · rw [hp]
      exact Fire.bump a b old (fun h => by rw [← hinit, ← count?_eq_off hc hh _ _ hw]; exact hread h)
    · rw [hcells]; exact bumpMem_agreeOff l₂.cells hc b old
  | discardAdd a p n m old hread =>
    have hp' : ¬ E p := hx.1 SignalOp.add.kind p m (by simp [Event.accesses, Bump.accesses])
    refine ⟨l₂.cells.put m₂.mem p (.of .nat (old + n)), ?_, ?_⟩
    · rw [hp]
      exact Fire.discardAdd a p n m old
        (by rw [← hinit, ← count?_eq_off hc hh _ (.word p) (by rintro q ⟨⟩; exact hp')]; exact hread)
    · rw [hcells]; exact put_agreeOff l₂.cells hc p _
  | initiate a t hs =>
    refine ⟨m₂.mem, ?_, hc⟩
    have hsrc : t.src.map m₁.mem.cell = t.src.map m₂.mem.cell :=
      List.map_congr_left (fun q hq => hc q ((hx.2 t rfl).1 q hq))
    have hpend : (⟨a, t, m₁.history.length, if t.nbi then none else some (t.src.map m₁.mem.cell)⟩ :: m₁.pending) =
        (⟨a, t, m₂.history.length, if t.nbi then none else some (t.src.map m₂.mem.cell)⟩ :: m₂.pending) := by
      rw [hlen, hsrc, hp]
    rw [hpend]
    exact Fire.initiate a t hs

/-- A fired event keeps the model's pending transfers clear of `E`. -/
private theorem fire_pending_avoid {E : Addr → Prop} {P : Type} {l : Launch P} {m : Machine}
    {x : Emission} (hx : EventAvoids E x.event) {mem : DistState} {pend : List Outstanding}
    {v : Option MemCell} (hf : Fire l m x mem pend v)
    (hpa : ∀ o ∈ m.pending, TransferAvoids E o.transfer) :
    ∀ o ∈ pend, TransferAvoids E o.transfer := by
  cases hf with
  | initiate a t hs =>
    intro o ho
    rcases List.mem_cons.mp ho with rfl | ho
    · exact hx.2 t rfl
    · exact hpa o ho
  | _ => exact hpa

/-- A fired group keeps the model's past events clear of `E`. -/
private theorem fireGroup_histAvoid {E : Addr → Prop} {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hg : FireGroup l a m es final vs) (hes : ∀ x ∈ es, EventAvoids E x.event)
    (hh : HistAvoid E m.history) : HistAvoid E final.history := by
  induction hg with
  | nil _ => exact hh
  | @cons _ x _ _ _ _ _ _ _ _ _ _ _ ih =>
    refine ih (fun y hy => hes y (List.mem_cons_of_mem _ hy)) (hh.snoc ?_)
    intro ae hae
    simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
    subst hae; exact hes x (List.mem_cons_self ..)

/-- `R` is `HistEqOff E` in either direction, so the lemma serves both simulation directions. -/
private theorem fireGroup_transfer_off {E : Addr → Prop} {P Q : Type} {l₁ : Launch P} {l₂ : Launch Q}
    (R : History → History → Prop)
    (hR : ∀ {h₁ h₂}, R h₁ h₂ → h₁.filterMap Occurrence.event? = h₂.filterMap Occurrence.event? ∧
      h₁.length = h₂.length ∧ ∀ i : Nat, (h₁[i]? >>= Occurrence.event?) = (h₂[i]? >>= Occurrence.event?))
    (hsnoc : ∀ {h₁ h₂} x, R h₁ h₂ → R (h₁ ++ [x]) (h₂ ++ [x]))
    (hsymm : l₁.symm = l₂.symm) (hinit : l₁.initialCount = l₂.initialCount) (hcells : l₁.cells = l₂.cells)
    {a : Agent} {m₁ m₂ final₁ : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hes : ∀ x ∈ es, EventAvoids E x.event)
    (hc : AgreeOff E m₁.mem m₂.mem) (hh : R m₁.history m₂.history) (hp : m₁.pending = m₂.pending)
    (hpa : ∀ o ∈ m₂.pending, TransferAvoids E o.transfer)
    (hg : FireGroup l₁ a m₁ es final₁ vs) :
    ∃ final₂, FireGroup l₂ a m₂ es final₂ vs ∧
      AgreeOff E final₁.mem final₂.mem ∧ R final₁.history final₂.history ∧
      final₁.pending = final₂.pending ∧ ∀ o ∈ final₂.pending, TransferAvoids E o.transfer := by
  induction hg generalizing m₂ with
  | nil _ => exact ⟨m₂, .nil m₂, hc, hh, hp, hpa⟩
  | @cons _ x _ _ _ _ _ _ acc avail ord fire rest ih =>
    have hx := hes x (List.mem_cons_self ..)
    obtain ⟨htr, hlen, hev⟩ := hR hh
    obtain ⟨mem₂, hfire₂, hcmem⟩ := fire_transfer_off hinit hcells hc htr hlen hp hx fire
    have hpa' := fire_pending_avoid hx hfire₂ hpa
    obtain ⟨final₂, hrest₂, hcf, hhf, hpf, hpaf⟩ :=
      ih (fun y hy => hes y (List.mem_cons_of_mem _ hy))
        (m₂ := { mem := mem₂, history := m₂.history ++ [.issued a x], pending := _ })
        hcmem (hsnoc _ hh) rfl hpa'
    refine ⟨final₂, .cons ?_ ?_ ?_ hfire₂ hrest₂, hcf, hhf, hpf, hpaf⟩
    · rw [← hsymm]; exact acc
    · intro k p m hmem; simp only [Machine.trace, ← htr]; exact avail k p m hmem
    · intro hpf'; apply ord
      rcases hpf' with ⟨old, hold, i, mode, b, p, r, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ | ⟨h1, old, hold, h2, h3⟩
      · exact Or.inl ⟨old, hp ▸ hold, i, mode, b, p, r, h1, h2, h3, (hev i).trans h4, h5, h6, h7, h8, h9⟩
      · exact Or.inr ⟨h1, old, hp ▸ hold, h2, h3⟩

private theorem deliver_agreeOff {E : Addr → Prop} (w : CellWrites) {s₁ s₂ : Config Nat}
    (hc : AgreeOff E s₁.mem s₂.mem) (o : Outstanding) (ho : TransferAvoids E o.transfer)
    (b : Bump) (old : Nat) :
    AgreeOff E (deliverMemory w s₁.toMachine o b old) (deliverMemory w s₂.toMachine o b old) := by
  unfold deliverMemory
  have hdata : o.values.getD (o.transfer.src.map s₁.mem.cell) =
      o.values.getD (o.transfer.src.map s₂.mem.cell) := by
    rw [List.map_congr_left (fun q hq => hc q (ho.1 q hq))]
  simp only [hdata]
  exact bumpMem_agreeOff _ (foldl_put_agreeOff _ _ hc) b old

private theorem deliver_counter_off {E : Addr → Prop} {o : Outstanding} {b : Bump}
    (ho : TransferAvoids E o.transfer) (hb : o.transfer.completion = some b) :
    ∀ p, b.counter = .word p → ¬ E p := by
  intro p hp
  exact ho.2 b.op.kind p b.mode (by simp [Event.accesses, Bump.accesses, hb, hp])

theorem LoweredSimOff.step_fwd {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {s₁ s₂ s₁' : Config Nat} {c : Choice} (hrel : SimOff E s₁ s₂) (hstep : step L s₁ c s₁') :
    ∃ s₂', step M s₂ c s₂' ∧ SimOff E s₁' s₂' := by
  have hic := hsim.initialCount_eq
  cases hstep with
  | @segment a pc seg₁ mem₁ atPC code owner access success =>
    have heq := hsim.seg a pc
    rw [← code] at heq
    obtain ⟨mem₂, hrun₂, hcmem⟩ := heq.run_fwd s₁.mem s₂.mem mem₁ hrel.cell_off success
    have hro := heq.reads_off s₁.mem s₂.mem hrel.cell_off
    have hwo := heq.writes_off s₁.mem s₂.mem hrel.cell_off
    have hrs := heq.reads_sub s₁.mem s₂.mem hrel.cell_off
    have hws := heq.writes_sub s₁.mem s₂.mem hrel.cell_off
    have htr := hrel.history_off.filterMap_event
    have hstep₂ : step M s₂ (.agent a)
        { s₂ with
          mem := mem₂
          history := s₂.history ++
            [.segment a (((M.program a).segment pc).reads s₂.mem) (((M.program a).segment pc).writes s₂.mem)]
          pc := Function.update s₂.pc a ((M.program a).next pc s₂.mem).cursor } := by
      refine step.segment (hrel.pc_eq ▸ atPC) rfl heq.agent₂ ?_ hrun₂
      intro q hq
      by_cases hE : E q
      · exact ⟨hsim.exempt_accessible a q hE, hrel.hist_avoid.not_inFlight hE⟩
      have hq' : q ∈ seg₁.reads s₁.mem ∪ seg₁.writes s₁.mem := by
        rcases (Set.mem_union _ _ _).mp hq with hq | hq
        · exact Set.mem_union_left _ ((hro q hE).mpr hq)
        · exact Set.mem_union_right _ ((hwo q hE).mpr hq)
      obtain ⟨hacc, hnf⟩ := access q hq'
      exact ⟨hsim.symm_eq ▸ hacc, by simpa only [Machine.trace, htr] using hnf⟩
    refine ⟨_, hstep₂, ⟨hcmem,
      hrel.history_off.append (.cons (Or.inr ⟨a, _, _, _, _, rfl, rfl, hro, hwo, hrs, hws⟩) .nil),
      hrel.pending_eq, by rw [hrel.pc_eq, hsim.next_eq, hM a pc s₁.mem s₂.mem], ?_, hrel.pending_avoid,
      hrel.hist_avoid.snoc (segment_noEvent _ _ _)⟩⟩
    intro a' h t k hpc
    by_cases ha : a' = a
    · subst ha
      simp only [Function.update_self] at hpc
      cases hn : (M.program a').next pc s₂.mem with
      | finish => simp [hn, Next.cursor] at hpc
      | emitGroup h' t' k' =>
        simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        exact hsim.avoids a' pc s₂.mem h' t' k' hn
    · simp only [Function.update_of_ne ha] at hpc
      exact hrel.pc_avoid a' h t k hpc
  | @fire a h t k final₁ values atPC owned events =>
    have hav := hrel.pc_avoid a h t k (hrel.pc_eq ▸ atPC)
    obtain ⟨final₂, hevents₂, hcf, hhf, hpf, hpaf⟩ :=
      fireGroup_transfer_off (HistEqOff E)
        (fun hh => ⟨hh.filterMap_event, hh.length_eq, hh.event_at⟩) (fun x hh => hh.snoc x)
        hsim.symm_eq hic hsim.cells_eq hav
        hrel.cell_off hrel.history_off hrel.pending_eq hrel.pending_avoid events
    refine ⟨_, step.fire (hrel.pc_eq ▸ atPC) owned hevents₂,
      ⟨hcf, hhf, hpf, by rw [hrel.pc_eq], ?_, hpaf,
        fireGroup_histAvoid hevents₂ hav hrel.hist_avoid⟩⟩
    intro a' h' t' k' hpc
    by_cases ha : a' = a
    · subst ha; simp at hpc
    · simp only [Function.update_of_ne ha] at hpc
      exact hrel.pc_avoid a' h' t' k' hpc
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have ho : TransferAvoids E o.transfer :=
      hrel.pending_avoid o (by rw [← hrel.pending_eq, outstanding]; simp)
    have hdeliv := step.deliver (l := M) (s := s₂) (old := old)
      (hrel.pending_eq ▸ outstanding) bound
      (fun hop => by
        rw [← hic, ← count?_eq_off hrel.cell_off hrel.history_off.filterMap_event _ _
          (deliver_counter_off ho bound)]
        exact counter hop)
      (fun prior hp hf => ordered prior hp (by
        rcases hf with ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hi⟩, h4⟩
        exact ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, (hrel.history_off.event_at i).trans hi⟩, h4⟩))
      disjointSignal (hsim.symm_eq ▸ access) free
    refine ⟨_, hdeliv, ⟨?_, hrel.history_off.snoc _, rfl, hrel.pc_eq, hrel.pc_avoid, ?_,
      hrel.hist_avoid.snoc (delivered_avoids ho)⟩⟩
    · rw [hsim.cells_eq]
      exact deliver_agreeOff M.cells hrel.cell_off o ho b old
    · intro o' ho'
      apply hrel.pending_avoid o'
      rw [← hrel.pending_eq, outstanding]
      simp only [List.mem_append, List.mem_cons] at ho' ⊢
      tauto

theorem LoweredSimOff.step_bwd {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {s₁ s₂ s₂' : Config Nat} {c : Choice} (hrel : SimOff E s₁ s₂) (hstep : step M s₂ c s₂') :
    ∃ s₁', step L s₁ c s₁' ∧ SimOff E s₁' s₂' := by
  have hic := hsim.initialCount_eq
  have hc' : AgreeOff E s₂.mem s₁.mem := fun q hq => (hrel.cell_off q hq).symm
  cases hstep with
  | @segment a pc seg₂ mem₂ atPC code owner access success =>
    have heq := hsim.seg a pc
    rw [← code] at heq
    obtain ⟨mem₁, hrun₁, hcmem⟩ := heq.run_bwd s₁.mem s₂.mem mem₂ hrel.cell_off success
    have hro := heq.reads_off s₁.mem s₂.mem hrel.cell_off
    have hwo := heq.writes_off s₁.mem s₂.mem hrel.cell_off
    have hrs := heq.reads_sub s₁.mem s₂.mem hrel.cell_off
    have hws := heq.writes_sub s₁.mem s₂.mem hrel.cell_off
    have htr := hrel.history_off.filterMap_event
    have hstep₁ : step L s₁ (.agent a)
        { s₁ with
          mem := mem₁
          history := s₁.history ++
            [.segment a (((L.program a).segment pc).reads s₁.mem) (((L.program a).segment pc).writes s₁.mem)]
          pc := Function.update s₁.pc a ((L.program a).next pc s₁.mem).cursor } := by
      refine step.segment (hrel.pc_eq.symm ▸ atPC) rfl heq.agent₁ ?_ hrun₁
      intro q hq
      have hq' : q ∈ seg₂.reads s₂.mem ∪ seg₂.writes s₂.mem := by
        by_cases hE : E q
        · rcases (Set.mem_union _ _ _).mp hq with hq | hq
          · exact Set.mem_union_left _ (hrs q hE hq)
          · exact Set.mem_union_right _ (hws q hE hq)
        · rcases (Set.mem_union _ _ _).mp hq with hq | hq
          · exact Set.mem_union_left _ ((hro q hE).mp hq)
          · exact Set.mem_union_right _ ((hwo q hE).mp hq)
      obtain ⟨hacc, hnf⟩ := access q hq'
      exact ⟨hsim.symm_eq.symm ▸ hacc, by simpa only [Machine.trace, htr] using hnf⟩
    refine ⟨_, hstep₁, ⟨hcmem,
      hrel.history_off.append (.cons (Or.inr ⟨a, _, _, _, _, rfl, rfl, hro, hwo, hrs, hws⟩) .nil),
      hrel.pending_eq, by rw [hrel.pc_eq, hsim.next_eq, hM a pc s₁.mem s₂.mem], ?_, hrel.pending_avoid,
      hrel.hist_avoid.snoc (segment_noEvent _ _ _)⟩⟩
    intro a' h t k hpc
    by_cases ha : a' = a
    · subst ha
      simp only [Function.update_self] at hpc
      cases hn : (M.program a').next pc s₂.mem with
      | finish => simp [hn, Next.cursor] at hpc
      | emitGroup h' t' k' =>
        simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        exact hsim.avoids a' pc s₂.mem h' t' k' hn
    · simp only [Function.update_of_ne ha] at hpc
      exact hrel.pc_avoid a' h t k hpc
  | @fire a h t k final₂ values atPC owned events =>
    have hav := hrel.pc_avoid a h t k atPC
    obtain ⟨final₁, hevents₁, hcf, hhf, hpf, hpa₁⟩ :=
      fireGroup_transfer_off (E := E) (fun h₁ h₂ => HistEqOff E h₂ h₁)
        (fun hh => ⟨hh.filterMap_event.symm, hh.length_eq.symm, fun i => (hh.event_at i).symm⟩)
        (fun x hh => hh.snoc x) hsim.symm_eq.symm hic.symm hsim.cells_eq.symm hav
        hc' hrel.history_off hrel.pending_eq.symm
        (fun o ho => hrel.pending_avoid o (hrel.pending_eq ▸ ho)) events
    have hpa₂ : ∀ o ∈ final₂.pending, TransferAvoids E o.transfer := by
      intro o ho; rw [hpf] at ho; exact hpa₁ o ho
    refine ⟨_, step.fire (hrel.pc_eq.symm ▸ atPC) owned hevents₁,
      ⟨fun q hq => (hcf q hq).symm, hhf, hpf.symm, by rw [hrel.pc_eq], ?_, hpa₂,
        fireGroup_histAvoid events hav hrel.hist_avoid⟩⟩
    intro a' h' t' k' hpc
    by_cases ha : a' = a
    · subst ha; simp at hpc
    · simp only [Function.update_of_ne ha] at hpc
      exact hrel.pc_avoid a' h' t' k' hpc
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have ho : TransferAvoids E o.transfer :=
      hrel.pending_avoid o (by rw [outstanding]; simp)
    have hdeliv := step.deliver (l := L) (s := s₁) (old := old)
      (hrel.pending_eq.symm ▸ outstanding) bound
      (fun hop => by
        rw [hic, count?_eq_off hrel.cell_off hrel.history_off.filterMap_event _ _
          (deliver_counter_off ho bound)]
        exact counter hop)
      (fun prior hp hf => ordered prior hp (by
        rcases hf with ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2, hi⟩, h4⟩
        exact ⟨h1, h2, ⟨caller, i, m, hc1, hc2, hlt1, hlt2,
          (hrel.history_off.event_at i).symm.trans hi⟩, h4⟩))
      disjointSignal (hsim.symm_eq.symm ▸ access) free
    refine ⟨_, hdeliv, ⟨?_, hrel.history_off.snoc _, rfl, hrel.pc_eq, hrel.pc_avoid, ?_,
      hrel.hist_avoid.snoc (delivered_avoids ho)⟩⟩
    · rw [hsim.cells_eq]
      exact deliver_agreeOff M.cells hrel.cell_off o ho b old
    · intro o' ho'
      apply hrel.pending_avoid o'
      rw [outstanding]
      simp only [List.mem_append, List.mem_cons] at ho' ⊢
      tauto

theorem LoweredSimOff.run_fwd {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {s₁ s₂ f₁ : Config Nat} {sched : Schedule} (hrel : SimOff E s₁ s₂) (hrun : Run L s₁ sched f₁) :
    ∃ f₂, Run M s₂ sched f₂ ∧ SimOff E f₁ f₂ := by
  induction hrun generalizing s₂ with
  | nil _ => exact ⟨s₂, .nil s₂, hrel⟩
  | cons hstep _ ih =>
    obtain ⟨t₂, ht₂, hrel'⟩ := hsim.step_fwd hM hrel hstep
    obtain ⟨f₂, hf₂, hrelf⟩ := ih hrel'
    exact ⟨f₂, .cons ht₂ hf₂, hrelf⟩

theorem LoweredSimOff.run_bwd {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {s₁ s₂ f₂ : Config Nat} {sched : Schedule} (hrel : SimOff E s₁ s₂) (hrun : Run M s₂ sched f₂) :
    ∃ f₁, Run L s₁ sched f₁ ∧ SimOff E f₁ f₂ := by
  induction hrun generalizing s₁ with
  | nil _ => exact ⟨s₁, .nil s₁, hrel⟩
  | cons hstep _ ih =>
    obtain ⟨t₁, ht₁, hrel'⟩ := hsim.step_bwd hM hrel hstep
    obtain ⟨f₁, hf₁, hrelf⟩ := ih hrel'
    exact ⟨f₁, .cons ht₁ hf₁, hrelf⟩

theorem LoweredSimOff.fault_fwd {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {s₁ s₂ : Config Nat} (hrel : SimOff E s₁ s₂) (hf : Fault L s₁) : Fault M s₂ := by
  have hic := hsim.initialCount_eq
  have hc' : AgreeOff E s₂.mem s₁.mem := fun q hq => (hrel.cell_off q hq).symm
  rcases hf with ⟨a, cur, hpc, hnostep, hkind⟩ | ⟨o, ho, hpf⟩
  · left
    refine ⟨a, cur, hrel.pc_eq ▸ hpc, ?_, ?_⟩
    · rintro ⟨next₂, hstep₂⟩
      obtain ⟨next₁, hstep₁, _⟩ := hsim.step_bwd hM hrel hstep₂
      exact hnostep ⟨next₁, hstep₁⟩
    · cases cur with
      | ready _ => trivial
      | waiting h t k =>
        intro ⟨hown, hbg⟩
        apply hkind
        refine ⟨hown, ?_⟩
        have hav := hrel.pc_avoid a h t k (hrel.pc_eq ▸ hpc)
        obtain ⟨pre, x, post, mid₂, vs, heq, hfg₂, hacc₂, hav₂, hwhy₂⟩ := hbg
        have hxav : EventAvoids E x.event := hav x (by rw [heq]; simp)
        obtain ⟨mid₁, hfg₁, hcm, hhm, hpm, _⟩ :=
          fireGroup_transfer_off (E := E) (fun h₁ h₂ => HistEqOff E h₂ h₁)
            (fun hh => ⟨hh.filterMap_event.symm, hh.length_eq.symm, fun i => (hh.event_at i).symm⟩)
            (fun x hh => hh.snoc x) hsim.symm_eq.symm hic.symm hsim.cells_eq.symm
            (fun y hy => hav y (by rw [heq]; simp [hy]))
            hc' hrel.history_off hrel.pending_eq.symm
            (fun o ho => hrel.pending_avoid o (hrel.pending_eq ▸ ho)) hfg₂
        refine ⟨pre, x, post, mid₁, vs, heq, hfg₁, hsim.symm_eq.symm ▸ hacc₂, ?_, ?_⟩
        · intro k' q m' hmem; simp only [Machine.trace, hhm.filterMap_event]; exact hav₂ k' q m' hmem
        · rcases hwhy₂ with hpend | ⟨c, cmp, n, m', actual, hd, he, hcnt, hdis⟩
          · left
            rcases hpend with ⟨old, hold, i, mode, b, q, r, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ | ⟨h1, old, hold, h2, h3⟩
            · exact Or.inl ⟨old, hpm ▸ hold, i, mode, b, q, r, h1, h2, h3, (hhm.event_at i).trans h4, h5, h6, h7, h8, h9⟩
            · exact Or.inr ⟨h1, old, hpm ▸ hold, h2, h3⟩
          · right
            have hw : ∀ p, c = .word p → ¬ E p := by
              rintro p rfl; exact hxav.1 .load p m' (by simp [he, Event.accesses])
            refine ⟨c, cmp, n, m', actual, hd, he, ?_, hdis⟩
            rw [hic, count?_eq_off (fun q hq => (hcm q hq).symm) hhm.filterMap_event _ c hw]; exact hcnt
  · right
    have ho₂ : o ∈ s₂.pending := hrel.pending_eq ▸ ho
    refine ⟨o, ho₂, ?_⟩
    rcases hpf with hacc | ⟨k, q, m, hmem, hdead⟩ | ⟨b, hcomp, hop, hcnt⟩ | ⟨b, q, hcomp, hwc, hdst⟩
    · exact Or.inl (by rw [← hsim.symm_eq]; exact hacc)
    · refine Or.inr (Or.inl ⟨k, q, m, hmem, ?_⟩)
      have hrunEq : s₁.Running = s₂.Running := by
        funext c t; simp only [Config.Running, hrel.pc_eq]
      rwa [← hrunEq]
    · refine Or.inr (Or.inr (Or.inl ⟨b, hcomp, hop, ?_⟩))
      rw [← hic, ← count?_eq_off hrel.cell_off hrel.history_off.filterMap_event _ _
        (deliver_counter_off (hrel.pending_avoid o ho₂) hcomp)]
      exact hcnt
    · exact Or.inr (Or.inr (Or.inr ⟨b, q, hcomp, hwc, hdst⟩))

theorem LoweredSimOff.sound {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    (href : SoundLaunch M) : SoundLaunch L where
  localNext a pc σ τ hag hloc := by
    rw [hsim.next_eq, hsim.next_eq]; exact hM a pc σ τ
  footprints a pc := (hsim.seg a pc).sound₁
  pidLength a c hs hcta := by
    rw [hsim.start_eq] at hs; rw [hsim.gridRank_eq]; exact href.pidLength a c hs hcta
  groups a pc σ h t k hnext := by
    rw [hsim.next_eq] at hnext
    exact href.groups a pc σ h t k hnext
  nestedPath init sched f hrun x hx y hy a hxa hya := by
    obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun
    obtain ⟨x', hx', hxx⟩ := hrel.history_off.mem hx
    obtain ⟨y', hy', hyy⟩ := hrel.history_off.mem hy
    rw [hxx.owner_eq, hyy.owner_eq]
    exact href.nestedPath init sched f₂ hrun₂ x' hx' y' hy' a (hxx.program?_eq.symm.trans hxa)
      (hyy.program?_eq.symm.trans hya)
  uniqueThreadPath init sched f hrun x hx y hy c g t hxo hyo a b hxa hyb := by
    obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun
    obtain ⟨x', hx', hxx⟩ := hrel.history_off.mem hx
    obtain ⟨y', hy', hyy⟩ := hrel.history_off.mem hy
    exact href.uniqueThreadPath init sched f₂ hrun₂ x' hx' y' hy' c g t (hxx.owner_eq.symm.trans hxo)
      (hyy.owner_eq.symm.trans hyo) a b (hxx.program?_eq.symm.trans hxa) (hyy.program?_eq.symm.trans hyb)
  rosters init sched f hrun := by
    obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun
    rw [rosterDiscipline_eq_of_meta hsim.roster_eq hsim.initialCount_eq]
    have htr : f.trace = f₂.trace := by simp only [Machine.trace, hrel.history_off.filterMap_event]
    rw [htr]
    exact href.rosters init sched f₂ hrun₂

theorem LoweredSimOff.drf {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {init : DistState} (href : DRF M init) : DRF L init := by
  intro sched f₁ hrun₁ hrace₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  rw [dataRace_eq_of_meta hsim.reach_eq hsim.roster_eq hsim.initialCount_eq] at hrace₁
  exact href sched f₂ hrun₂ (hrel.history_off.dataRace hrace₁)

theorem LoweredSimOff.no_fault {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {init : DistState}
    (href : ∀ sched final, Run M (M.initial init) sched final → ¬ Fault M final) :
    ∀ sched final, Run L (L.initial init) sched final → ¬ Fault L final := by
  intro sched f₁ hrun₁ hf₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  exact href sched f₂ hrun₂ (hsim.fault_fwd hM hrel hf₁)

theorem LoweredSimOff.can_complete {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M)
    (hM : NextMemFree M) {init : DistState} (href : CanCompleteFromEveryPrefix M init) :
    CanCompleteFromEveryPrefix L init := by
  intro sched f₁ hrun₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  obtain ⟨rest, g₂, hrest₂, hcomp₂⟩ := href sched f₂ hrun₂
  obtain ⟨g₁, hrest₁, hrelg⟩ := hsim.run_bwd hM hrel hrest₂
  exact ⟨rest, g₁, hrest₁, ⟨by rw [hrelg.pc_eq]; exact hcomp₂.1, by rw [hrelg.pending_eq]; exact hcomp₂.2⟩⟩

theorem LoweredSimOff.completes {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M) (hM : NextMemFree M)
    {init : DistState} (hdrf : DRF M init) (href : CanCompleteFromEveryPrefix M init) :
    Completes L init := by
  obtain ⟨sched, final, run, hcomp⟩ := hsim.can_complete hM href [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, hsim.drf hM hdrf sched final run⟩

/-- A postcondition that only looks at final memory cells outside `E`. -/
def CellDeterminedOff (E : Addr → Prop) (spec : Config Nat → Prop) : Prop :=
  ∀ f₁ f₂ : Config Nat, AgreeOff E f₁.mem f₂.mem → spec f₂ → spec f₁

theorem LoweredSimOff.implements_all {E} {L M : Launch Nat} (hsim : LoweredSimOff E L M)
    (hM : NextMemFree M) {init : DistState} {spec : Config Nat → Prop}
    (hspec : CellDeterminedOff E spec) (href : ImplementsAll M init spec) : ImplementsAll L init spec := by
  obtain ⟨⟨hsound, hdrf, hnf⟩, hpost⟩ := href
  refine ⟨⟨hsim.sound hM hsound, hsim.drf hM hdrf, hsim.no_fault hM hnf⟩, ?_⟩
  intro sched f₁ hrun₁ hcomp₁
  obtain ⟨f₂, hrun₂, hrel⟩ := hsim.run_fwd hM (hsim.initial init) hrun₁
  have hcomp₂ : Complete f₂ :=
    ⟨by rw [← hrel.pc_eq]; exact hcomp₁.1, by rw [← hrel.pending_eq]; exact hcomp₁.2⟩
  exact hspec f₁ f₂ hrel.cell_off (hpost sched f₂ hrun₂ hcomp₂)

/-! ### The source-exact model and its postcondition never look at `in_offsets` -/

theorem exactPostcondition_cellDeterminedOff (K : Nat) (p : Params) (init : DistState) :
    CellDeterminedOff InOffCells (ExactPostcondition K p init) := by
  intro f₁ f₂ hc hpost
  have hreg : ∀ {q : Addr}, q.region ≠ "in_offsets" → f₁.mem.cell q = f₂.mem.cell q :=
    fun h => hc _ (not_inOffCells_of_region h)
  rcases hpost with ⟨hp8, hstg, hout, ha2a, hsig, hframe⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro l hl
    obtain ⟨hca, hoa⟩ := hp8 l hl
    refine ⟨fun d s => ?_, fun d s => ?_⟩
    · rw [ExactCountsAgree] at hca
      rw [hreg (by simp [exactRecvSplitsCell]), hreg (by simp [outSplitsCell])]; exact hca d s
    · rw [ExactOffsetsAgree] at hoa
      rw [hreg (by simp [exactRecvOffsetsCell]), hreg (by simp [outOffCell])]; exact hoa d s
  · intro l hl s d k hk
    rw [hreg (by simp [Params.relayDataCell, relayCell]), hreg (by simp [Params.recvDataCell, recvCell])]
    exact hstg l hl s d k hk
  · intro s d k hk
    rw [hreg (by simp [Params.outputDataCell, outputCell])]; exact hout s d k hk
  · have ht : outputTensor p f₁.mem = outputTensor p f₂.mem := by
      funext d ij; simp only [outputTensor]; rw [hreg (by simp [outputCell])]
    rwa [ht]
  · intro r
    rw [hreg (by simp [metaSigPad])]
    refine ⟨(hsig r).1, fun sn => ?_, fun lr => ?_⟩
    · rw [hreg (by simp [relaySigPad])]; exact (hsig r).2.1 sn
    · rw [hreg (by simp [fwdSigPad])]; exact (hsig r).2.2 lr
  · intro q hnw
    have hq : ¬ InOffCells q := by
      rintro ⟨r, d, rfl⟩; exact hnw (Or.inl ⟨r, d, Or.inr (Or.inl rfl)⟩)
    rw [hc q hq]; exact hframe q hnw

/-- `EventAvoids` stated on regions, which `simp` decides from the cell definitions. -/
private def EventAvoidsRegion (e : Event) : Prop :=
  (∀ k q m, (k, q, m) ∈ e.accesses → q.region ≠ "in_offsets") ∧
  ∀ t, e = .initiate t → (∀ q ∈ t.src, q.region ≠ "in_offsets") ∧
    ∀ k q m, (k, q, m) ∈ (Event.complete t).accesses → q.region ≠ "in_offsets"

private theorem EventAvoidsRegion.avoids {e : Event} (h : EventAvoidsRegion e) :
    EventAvoids InOffCells e :=
  ⟨fun k q m hq => not_inOffCells_of_region (h.1 k q m hq),
   fun t ht => ⟨fun q hq => not_inOffCells_of_region ((h.2 t ht).1 q hq),
     fun k q m hq => not_inOffCells_of_region ((h.2 t ht).2 k q m hq)⟩⟩

set_option maxHeartbeats 1000000 in
private theorem exactMetaStep_avoids (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    EventAvoidsRegion (exactMetaStep .repaired p r l s).emit.event := by
  unfold exactMetaStep
  cases exactMetaStepKind s <;>
    simp [EventAvoidsRegion, mkStep, Event.accesses, Bump.accesses, exactSigCellOf_region, metaSigPad,
      relaySigPad, fwdSigPad, exactSplitPut, exactOffsetPut, fwdPut, dataPut, inSplitsCell,
      perNodeOffCell, exactRecvSplitsCell, exactRecvOffsetsCell, Params.sendDataCell, inputCell,
      Params.relayDataCell, Params.recvDataCell, relayCell, recvCell, SourceExactFlags.repaired,
      gridBar, peBar]
  all_goals (try (split <;> simp [EventAvoidsRegion, Event.accesses, Bump.accesses, exactSplitPut,
    exactOffsetPut]))
  all_goals aesop (add norm simp exactSigCellOf_region)

set_option maxHeartbeats 1000000 in
private theorem exactPushStep_avoids (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    EventAvoidsRegion (exactPushStep .repaired p r l s).emit.event := by
  unfold exactPushStep
  cases exactPushStepKind s <;>
    simp [EventAvoidsRegion, mkStep, Event.accesses, Bump.accesses, exactSigCellOf_region, metaSigPad,
      relaySigPad, fwdSigPad, exactSplitPut, exactOffsetPut, fwdPut, dataPut, inSplitsCell,
      perNodeOffCell, exactRecvSplitsCell, exactRecvOffsetsCell, Params.sendDataCell, inputCell,
      Params.relayDataCell, Params.recvDataCell, relayCell, recvCell, SourceExactFlags.repaired,
      gridBar, peBar]
  all_goals aesop (add norm simp exactSigCellOf_region)

private theorem exactPlan_avoids (K : Nat) (p : Params) (a : Agent) {st : PlanStep}
    (hst : st ∈ exactPlanOf K .repaired p a) : EventAvoids InOffCells st.emit.event := by
  unfold exactPlanOf at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; cases hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact (exactPushStep_avoids p r _ _).avoids
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact (exactMetaStep_avoids p r _ _).avoids

/-- Every event the source-exact model emits, and every transfer it initiates, avoids the
`in_offsets` region. -/
theorem sourceExact_avoids_inOff (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    ModelAvoids InOffCells (sourceExactRepLaunch K reach p w) := by
  intro a pc σ h t k hnext
  dsimp only [sourceExactRepLaunch, sourceExactLaunch] at hnext
  cases hg : (exactPlanOf K .repaired p a)[pc]? with
  | none => simp [hg] at hnext
  | some st =>
    simp only [hg, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, rfl, _⟩ := hnext
    intro x hx
    simp only [List.mem_singleton] at hx; subst hx
    exact exactPlan_avoids K p a (List.mem_of_getElem? hg)

/-! ### R1–R4, `has_input_off = true` route -/

/-- Host contract of the `has_input_off = true` route at the fixed 2 × 2 geometry
(`nnodes = 2`, `local_world_size = 2`, `world_size = 4`, one expert per rank, `nsplits = 4`,
2 CTAs per PE, `num_warps = 32`, `MAJOR_ALIGN = 1`, `rank_in_row = True`, cooperative grid,
`profiling = False`). It is `D3HostLaunch2x2` with `has_input_off = True` (`fixed.py:645`, the
row-name entry passes `has_input_offset=True`) in place of `hasInputOffFalse`; `D3HostLaunch`
cannot carry it because it fixes `has_input_off = False`. The geometry fields are literals and
are not repeated. As on the `false` route, the proofs use only `posTokenLen` and `fitsRelay`. -/
structure D3HostLaunch2x2Caller (p : Params) (splitMetaNumel signalBufNumel dataMetaNumel : Nat) :
    Prop where
  /-- Unchecked by host: positive token length (`token_len_elem > 0`). -/
  posTokenLen : 0 < p.H
  /-- Host-checked H1 (`fixed.py:396, 474`): `split_meta_buf.numel() ≥ 10 * nsplits`. -/
  splitMetaBound : splitMetaNumel ≥ 10 * 4
  /-- Host-checked (`fixed.py:398, 475`): `signal_buf.numel() ≥ 2 * nnodes + 2 * local_world_size`. -/
  signalBufBound : signalBufNumel ≥ 2 * 2 + 2 * 2
  /-- Host-checked H2 (`fixed.py:416, 489`). -/
  dataMetaBound : dataMetaNumel ≥ (2 + 1 + 4) * (p.maxNumToken * p.H)
  /-- Unchecked by host (owner list 42 item 1 (b), as `D3HostLaunch.offsetsFitI32`): the int32 token
  offsets (`fixed.py:140, 229, 297, 298, 337`) stay below `2^31` given P11;
  `max(nnodes + 1, world_size) · max_num_token ≤ 2^31 − 1` at `nnodes = 2`, `world_size = 4`. -/
  offsetsFitI32 : max (2 + 1) 4 * p.maxNumToken ≤ 2 ^ 31 - 1
  /-- P8: the relay slots fit (`max_num_token`). -/
  fitsRelay : p.FitsRelay

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R1 (`has_input_off = true`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. Every run of a launch `L` in `LoweredSimOff InOffCells`
with the source-exact model is safe: `SoundLaunch`, `DRF`, no `Fault`. -/
theorem d3LoweredCaller_R1_safe (L : Launch Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSimOff InOffCells L (sourceExactSingleLaunch reach p w)) :
    SoundLaunch L ∧ DRF L init ∧
      (∀ sched final, Run L (L.initial init) sched final → ¬ Fault L final) := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  exact ⟨hsim.sound hM (sourceExactRepLaunch_sound 1 reach p w),
    hsim.drf hM (sourceExact_single_drf reach p w hhost.fitsRelay hhost.posTokenLen hinit),
    hsim.no_fault hM (fun _ _ run =>
      sourceExact_no_fault 1 reach p w hhost.fitsRelay hhost.posTokenLen hinit run)⟩

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R2 (`has_input_off = true`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. `ImplementsAll` against `ExactPostcondition` (signed S7
`AllToAllV p.compactLayout` per expert). The postcondition never mentions `in_offsets`, and
`writes_sub` lets `L` write those words wherever the model's scan 2 does, so this row does not
certify that the kernel leaves the caller's `in_offsets` unchanged. -/
theorem d3LoweredCaller_R2_implementsAll (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSimOff InOffCells L (sourceExactSingleLaunch reach p w)) :
    ImplementsAll L init (ExactPostcondition 1 p init) :=
  hsim.implements_all (sourceExactLaunch_nextMemFree 1 .repaired reach p w)
    (exactPostcondition_cellDeterminedOff 1 p init)
    (sourceExact_single_implements_all reach p w hhost.fitsRelay hhost.posTokenLen hinit)

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R3 (`has_input_off = true`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. A race-free completing run exists. -/
theorem d3LoweredCaller_R3_completes (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSimOff InOffCells L (sourceExactSingleLaunch reach p w)) :
    Completes L init :=
  hsim.completes (sourceExactLaunch_nextMemFree 1 .repaired reach p w)
    (sourceExact_single_drf reach p w hhost.fitsRelay hhost.posTokenLen hinit)
    (sourceExact_can_complete 1 reach p w hhost.fitsRelay hhost.posTokenLen hinit)

-- A23 is a premise by the signed A23 row; no proof step uses its content.
set_option linter.unusedVariables false in
/-- **R4 (`has_input_off = true`).** Proved on an abstract model. **Provisional interface.** The interface requires `L`'s control flow and emissions to equal the model's in every state (`next_eq`), so every `L` meeting it has memory-free control flow; no lowering of the kernel is known to meet it. R5 is expected to restrict it to reachable states, which changes this statement and forces a re-sign. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. Every reachable prefix extends to completion. -/
theorem d3LoweredCaller_R4_canComplete (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire)
    (hsim : LoweredSimOff InOffCells L (sourceExactSingleLaunch reach p w)) :
    CanCompleteFromEveryPrefix L init :=
  hsim.can_complete (sourceExactLaunch_nextMemFree 1 .repaired reach p w)
    (sourceExact_can_complete 1 reach p w hhost.fitsRelay hhost.posTokenLen hinit)

/-- The strict interface is the relaxed one with nothing exempt. -/
theorem LoweredSim.toOff {L M : Launch Nat} (h : LoweredSim L M) :
    LoweredSimOff (fun _ => False) L M where
  start_eq := h.start_eq
  symm_eq := h.symm_eq
  reach_eq := h.reach_eq
  gridRank_eq := h.gridRank_eq
  abstractInitial_eq := h.abstractInitial_eq
  roster_eq := h.roster_eq
  cells_eq := h.cells_eq
  next_eq := h.next_eq
  seg a pc :=
    have hs := h.seg a pc
    have hc : ∀ {σ₁ σ₂ : DistState}, AgreeOff (fun _ => False) σ₁ σ₂ → σ₁.cell = σ₂.cell :=
      fun hag => funext fun q => hag q id
    { agent₁ := hs.agent₁
      agent₂ := hs.agent₂
      sound₁ := hs.sound₁
      reads_off := fun σ₁ σ₂ hag _ _ => by rw [hs.reads_eq σ₁ σ₂ (hc hag)]
      writes_off := fun σ₁ σ₂ hag _ _ => by rw [hs.writes_eq σ₁ σ₂ (hc hag)]
      reads_sub := fun _ _ _ _ hq => hq.elim
      writes_sub := fun _ _ _ _ hq => hq.elim
      run_fwd := fun σ₁ σ₂ σ₁' hag hr => by
        obtain ⟨σ₂', h2, he⟩ := hs.run_fwd σ₁ σ₂ σ₁' (hc hag) hr
        exact ⟨σ₂', h2, fun q _ => congrFun he q⟩
      run_bwd := fun σ₁ σ₂ σ₂' hag hr => by
        obtain ⟨σ₁', h1, he⟩ := hs.run_bwd σ₁ σ₂ σ₂' (hc hag) hr
        exact ⟨σ₁', h1, fun q _ => congrFun he q⟩ }
  avoids _ _ _ _ _ _ _ _ _ := ⟨fun _ _ _ _ h => h, fun _ _ => ⟨fun _ _ h => h, fun _ _ _ _ h => h⟩⟩
  exempt_accessible _ _ h := h.elim

/-! ## 6. Non-vacuity: the source-exact model meets `LoweredSim` with itself -/

private theorem segCellEquiv_of_cell {a : Agent} {seg : Segment} (hag : seg.agent = a)
    (hs : seg.FootprintSound)
    (hR : ∀ σ₁ σ₂ : DistState, σ₁.cell = σ₂.cell → seg.reads σ₁ = seg.reads σ₂)
    (hW : ∀ σ₁ σ₂ : DistState, σ₁.cell = σ₂.cell → seg.writes σ₁ = seg.writes σ₂)
    (f : DistState → DistState) (hrun : ∀ σ, seg.run σ = some (f σ))
    (hf : ∀ σ₁ σ₂ : DistState, σ₁.cell = σ₂.cell → (f σ₁).cell = (f σ₂).cell) :
    SegCellEquiv a seg seg where
  agent₁ := hag
  agent₂ := hag
  sound₁ := hs
  reads_eq := hR
  writes_eq := hW
  run_fwd σ₁ σ₂ σ₁' hc h := by
    rw [hrun] at h; cases h; exact ⟨f σ₂, hrun σ₂, hf σ₁ σ₂ hc⟩
  run_bwd σ₁ σ₂ σ₂' hc h := by
    rw [hrun] at h; cases h; exact ⟨f σ₁, hrun σ₁, hf σ₁ σ₂ hc⟩

private theorem segCellEquiv_idleSeg (a : Agent) : SegCellEquiv a (idleSeg a) (idleSeg a) :=
  segCellEquiv_of_cell rfl (idleSeg_footprintSound a) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
    id (fun _ => rfl) (fun _ _ h => h)

private theorem segCellEquiv_readMeta (r d : Fin 4) :
    SegCellEquiv (pushCta r) (readMetaForPushSeg r d) (readMetaForPushSeg r d) :=
  segCellEquiv_of_cell rfl (readOnlySeg_footprintSound _ _) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
    id (fun _ => rfl) (fun _ _ h => h)

private theorem segCellEquiv_buildMetaSeg (r : Fin 4) :
    SegCellEquiv (metaCta r) (buildMetaSeg r) (buildMetaSeg r) :=
  segCellEquiv_of_cell rfl (buildMetaSeg_footprintSound r) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
    (buildMetaState r) (fun _ => rfl)
    (fun _ _ h => by funext q; simp only [buildMetaState_cell, h])

private theorem segCellEquiv_exactComputeOut (l : Nat) (r : Fin 4) :
    SegCellEquiv (metaCta r) (exactComputeOutMetaSeg l r) (exactComputeOutMetaSeg l r) :=
  segCellEquiv_of_cell rfl (exactComputeOutMetaSeg_footprintSound l r) (fun _ _ _ => rfl)
    (fun _ _ _ => rfl) (exactComputeOutMetaState l r) (fun _ => rfl)
    (fun _ _ h => by funext q; simp only [exactComputeOutMetaState_cell, h])

private theorem segCellEquiv_localCopySeg (l : Nat) (p : Params) (r : Fin 4) (half : Fin 2) :
    SegCellEquiv (copyCtaOf r half) (localCopySeg l p r half) (localCopySeg l p r half) :=
  segCellEquiv_of_cell rfl (localCopySeg_footprintSound l p r half) (fun _ _ _ => rfl)
    (fun _ _ _ => rfl) (localCopyState l p r half) (fun _ => rfl)
    (fun _ _ h => by funext q; simp only [localCopyState_cell, h])

private theorem exactMetaStep_segEquiv (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    SegCellEquiv (metaCta r) (exactMetaStep .repaired p r l s).seg
      (exactMetaStep .repaired p r l s).seg := by
  rw [exactMetaStep_seg_eq]
  split_ifs
  · exact segCellEquiv_buildMetaSeg r
  · exact segCellEquiv_exactComputeOut l r
  · exact segCellEquiv_localCopySeg l p r 0
  · exact segCellEquiv_idleSeg _

private theorem exactPushStep_segEquiv (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    SegCellEquiv (pushCta r) (exactPushStep .repaired p r l s).seg
      (exactPushStep .repaired p r l s).seg := by
  rw [exactPushStep_seg_eq]
  split_ifs
  · exact segCellEquiv_readMeta r _
  · exact segCellEquiv_readMeta r _
  · exact segCellEquiv_readMeta r _
  · exact segCellEquiv_readMeta r _
  · exact segCellEquiv_localCopySeg l p r 1
  · exact segCellEquiv_idleSeg _

/-- The source-exact model meets `LoweredSim` with itself, so the interface is satisfiable and
R1–R4 on the `has_input_off = false` route are not vacuous. -/
theorem sourceExact_loweredSim_self (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    LoweredSim (sourceExactRepLaunch K reach p w) (sourceExactRepLaunch K reach p w) where
  start_eq := rfl
  symm_eq := rfl
  reach_eq := rfl
  gridRank_eq := rfl
  abstractInitial_eq := rfl
  roster_eq := rfl
  cells_eq := rfl
  next_eq _ _ _ := rfl
  seg a pc := by
    dsimp only [sourceExactRepLaunch, sourceExactLaunch]
    cases hg : (exactPlanOf K .repaired p a)[pc]? with
    | none => exact segCellEquiv_idleSeg a
    | some st =>
      have hst := List.mem_of_getElem? hg
      unfold exactPlanOf at hst
      cases hr : agentRole a with
      | none => rw [hr] at hst; cases hst
      | some pair =>
        rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        cases isMeta
        · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
          exact exactPushStep_segEquiv p r _ _
        · simp only [↓reduceIte] at ha; subst ha
          obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
          exact exactMetaStep_segEquiv p r _ _

/-- **R1 on the source model (`has_input_off = false`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. `sourceExactSingleLaunch` is safe: `SoundLaunch`, `DRF`, no `Fault` (`d3Lowered_R1_safe` at the model itself). -/
theorem d3Lowered_R1_safe_onModel (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire) :
    SoundLaunch (sourceExactSingleLaunch reach p w) ∧ DRF (sourceExactSingleLaunch reach p w) init ∧
      (∀ sched final, Run (sourceExactSingleLaunch reach p w)
        ((sourceExactSingleLaunch reach p w).initial init) sched final →
        ¬ Fault (sourceExactSingleLaunch reach p w) final) :=
  d3Lowered_R1_safe _ reach p w hhost hinit hA23 (sourceExact_loweredSim_self 1 reach p w)

/-- **R2 on the source model (`has_input_off = false`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. `ImplementsAll` against `ExactPostcondition`, which includes the signed S7 `AllToAllV p.compactLayout` per expert. -/
theorem d3Lowered_R2_implementsAll_onModel (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire) :
    ImplementsAll (sourceExactSingleLaunch reach p w) init (ExactPostcondition 1 p init) :=
  d3Lowered_R2_implementsAll _ reach p w hhost hinit hA23 (sourceExact_loweredSim_self 1 reach p w)

/-- **R3 on the source model (`has_input_off = false`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. A race-free completing run exists. -/
theorem d3Lowered_R3_completes_onModel (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire) :
    Completes (sourceExactSingleLaunch reach p w) init :=
  d3Lowered_R3_completes _ reach p w hhost hinit hA23 (sourceExact_loweredSim_self 1 reach p w)

/-- **R4 on the source model (`has_input_off = false`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. Every reachable prefix extends to completion. -/
theorem d3Lowered_R4_canComplete_onModel (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hA23 : Assumption.d3_signal_wait_acquire) :
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach p w) init :=
  d3Lowered_R4_canComplete _ reach p w hhost hinit hA23 (sourceExact_loweredSim_self 1 reach p w)

/-! ## 7. Caller-model witness for the `has_input_off = true` route

`sourceExactCallerLaunch` is the source-exact model with scan 2 replaced by the scan 2 of the
`has_input_off = true` code path (`fixed.py:645`): it writes `per_node_offsets` and leaves the
caller's `in_offsets` untouched. It is not the `true`-route lowering: its puts keep the model's
static `Params.sendOffset` source instead of loading `offset_val`. It meets `LoweredSimOff InOffCells` against the model
(`sourceExactCaller_loweredSimOff`), so R1–R4 of the `true` route apply to it
(`d3LoweredCaller_R1_safe_onCaller` … `d3LoweredCaller_R4_canComplete_onCaller`). The strict interface rejects it
(`sourceExactCaller_not_loweredSim`): its scan-2 segment does not declare the `in_offsets` writes. -/

open private plain_addr_cta write_two_regions_cell sameLocal_setView_other sameLocal_setView_pair
  from bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingBase

/-- Scan 2 on the `has_input_off = true` path: only `per_node_offsets` is written. The second
branch is unreachable; it keeps the two-region shape of `write_two_regions_cell`. -/
noncomputable def callerBuildMetaState (r : Fin 4) (σ : DistState) : DistState :=
  let cnt : Nat → Nat := fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0
  σ.setView (metaCta r) { σ.view (metaCta r) with
    mem := fun reg off =>
      if reg = "per_node_offsets" ∧ off < 4 then
        .of .nat (if off % 2 = 0 then 0 else cnt (off - 1))
      else if reg = "per_node_offsets" ∧ off < 4 then .of .nat 0
      else (σ.view (metaCta r)).mem reg off }

theorem callerBuildMetaState_cell (r : Fin 4) (σ : DistState) (q : Addr) :
    (callerBuildMetaState r σ).cell q =
      let cnt : Nat → Nat := fun k => if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0
      if q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4 then
        .of .nat (if q.offset % 2 = 0 then 0 else cnt (q.offset - 1))
      else if q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4 then .of .nat 0
      else σ.cell q := by
  unfold callerBuildMetaState
  have hfn : (fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0) =
      (fun k => if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0) := by
    funext k
    by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readNatOr0 (σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "in_splits" k)) = _
      rw [plain_addr_cta r 0 "in_splits" k (Or.inl rfl)]; rfl
    · simp [hk]
  simpa only [hfn] using
    write_two_regions_cell σ r (Or.inr (Or.inl rfl)) (Or.inr (Or.inl rfl)) _ _ q

def callerBuildMetaWrites (r : Fin 4) : Set Addr := { q | ∃ d : Fin 4, q = perNodeOffCell r d }

noncomputable def callerBuildMetaSeg (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (callerBuildMetaState r σ)
  reads _ := buildMetaReads r
  writes _ := callerBuildMetaWrites r

theorem callerBuildMetaSeg_footprintSound (r : Fin 4) : (callerBuildMetaSeg r).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    have hq' : q ∉ callerBuildMetaWrites r := hq
    show (callerBuildMetaState r σ).cell q = σ.cell q
    rw [callerBuildMetaState_cell]; dsimp only
    have c₁ : ¬ (q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4) := by
      intro c₁; apply hq'; refine ⟨⟨q.offset, c₁.2.2⟩, ?_⟩
      cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₁.1, c₁.2.1, rfl⟩
    rw [if_neg c₁, if_neg c₁]
  confined σ σ' hrun := by
    cases hrun
    exact ⟨⟨_, rfl⟩, fun a hna _ => sameLocal_setView_other σ r 0 _ a (fun heq => hna (heq ▸ rfl))⟩
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩; cases hrun
    refine ⟨callerBuildMetaState r σ₂, rfl, ?_, sameLocal_setView_pair σ₁ σ₂ r 0 _ _ hloc⟩
    intro q hq
    have hcnt : (fun k => if h : k < 4 then readNatOr0 (σ₁.cell (inSplitsCell r ⟨k, h⟩)) else 0) =
                (fun k => if h : k < 4 then readNatOr0 (σ₂.cell (inSplitsCell r ⟨k, h⟩)) else 0) := by
      funext k; by_cases hk : k < 4
      · simp only [hk, ↓reduceDIte]; rw [hag (inSplitsCell r ⟨k, hk⟩) ⟨⟨k, hk⟩, rfl⟩]
      · simp [hk]
    rw [callerBuildMetaState_cell, callerBuildMetaState_cell]; dsimp only
    rcases hq with ⟨d, rfl⟩
    simp only [perNodeOffCell, d.isLt, and_self, ↓reduceIte]
    have h1 := congrFun hcnt (d.val - 1); simp only [h1]

private theorem inSplits_agree {σ₁ σ₂ : DistState} (hag : AgreeOff InOffCells σ₁ σ₂) (r : Fin 4) :
    ∀ k (hk : k < 4), σ₁.cell (inSplitsCell r ⟨k, hk⟩) = σ₂.cell (inSplitsCell r ⟨k, hk⟩) :=
  fun _ _ => hag _ (not_inOffCells_of_region (by simp [inSplitsCell]))

private theorem inOff_of_cond {r : Fin 4} {q : Addr}
    (c : q.space = .global r.val ∧ q.region = "in_offsets" ∧ q.offset < 4) : InOffCells q := by
  refine ⟨r, ⟨q.offset, c.2.2⟩, ?_⟩
  cases q; exact Addr.mk.injEq .. |>.mpr ⟨c.1, c.2.1, rfl⟩

/-- The caller's scan 2 and the model's agree off `in_offsets`. -/
theorem callerBuildMetaState_agreeOff (r : Fin 4) {σ₁ σ₂ : DistState}
    (hag : AgreeOff InOffCells σ₁ σ₂) :
    AgreeOff InOffCells (callerBuildMetaState r σ₁) (buildMetaState r σ₂) := by
  intro q hq
  have hin := inSplits_agree hag r
  rw [callerBuildMetaState_cell, buildMetaState_cell]; dsimp only
  by_cases c₁ : q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4
  · rw [if_pos c₁, if_pos c₁]; simp only [hin]
  · rw [if_neg c₁, if_neg c₁, if_neg c₁]
    by_cases c₂ : q.space = .global r.val ∧ q.region = "in_offsets" ∧ q.offset < 4
    · exact absurd (inOff_of_cond c₂) hq
    · rw [if_neg c₂]; exact hag q hq

theorem callerBuildMetaSeg_equivOff (r : Fin 4) :
    SegCellEquivOff InOffCells (metaCta r) (callerBuildMetaSeg r) (buildMetaSeg r) where
  agent₁ := rfl
  agent₂ := rfl
  sound₁ := callerBuildMetaSeg_footprintSound r
  reads_off _ _ _ _ _ := Iff.rfl
  writes_off _ _ _ q hq := by
    show q ∈ callerBuildMetaWrites r ↔ q ∈ buildMetaWrites r
    constructor
    · rintro ⟨d, rfl⟩; exact ⟨d, Or.inl rfl⟩
    · rintro ⟨d, h | rfl⟩
      · exact ⟨d, h⟩
      · exact absurd ⟨r, d, rfl⟩ hq
  reads_sub _ _ _ _ _ h := h
  writes_sub _ _ _ _ _ := by rintro ⟨d, rfl⟩; exact ⟨d, Or.inl rfl⟩
  run_fwd σ₁ σ₂ σ₁' hag h := by
    cases h; exact ⟨_, rfl, callerBuildMetaState_agreeOff r hag⟩
  run_bwd σ₁ σ₂ σ₂' hag h := by
    cases h; exact ⟨_, rfl, callerBuildMetaState_agreeOff r hag⟩

/-- **Strict interface rejects the caller lowering.** `SegCellEquiv` asks for the model's exact
write footprint, which includes the `in_offsets` words the caller path never writes. -/
theorem callerBuildMetaSeg_not_strict (r : Fin 4) :
    ¬ SegCellEquiv (metaCta r) (callerBuildMetaSeg r) (buildMetaSeg r) := by
  intro h
  -- the write footprints do not depend on the state; any state will do
  let σ : DistState := ForwardingNoIntraBar.noIntraNegInit
  have hmem : inOffCell r 0 ∈ (buildMetaSeg r).writes σ := ⟨0, Or.inr rfl⟩
  rw [← h.writes_eq σ σ rfl] at hmem
  obtain ⟨d, hd⟩ := hmem
  simp [inOffCell, perNodeOffCell] at hd

/-- Model segments with themselves under agreement off `in_offsets`. -/
private theorem segOff_of_fn {a : Agent} {seg : Segment} (hag : seg.agent = a)
    (hs : seg.FootprintSound)
    (hR : ∀ σ₁ σ₂ : DistState, seg.reads σ₁ = seg.reads σ₂)
    (hW : ∀ σ₁ σ₂ : DistState, seg.writes σ₁ = seg.writes σ₂)
    (f : DistState → DistState) (hrun : ∀ σ, seg.run σ = some (f σ))
    (hf : ∀ σ₁ σ₂, AgreeOff InOffCells σ₁ σ₂ → AgreeOff InOffCells (f σ₁) (f σ₂)) :
    SegCellEquivOff InOffCells a seg seg where
  agent₁ := hag
  agent₂ := hag
  sound₁ := hs
  reads_off σ₁ σ₂ _ _ _ := by rw [hR σ₁ σ₂]
  writes_off σ₁ σ₂ _ _ _ := by rw [hW σ₁ σ₂]
  reads_sub σ₁ σ₂ _ _ _ h := hR σ₁ σ₂ ▸ h
  writes_sub σ₁ σ₂ _ _ _ h := hW σ₁ σ₂ ▸ h
  run_fwd σ₁ σ₂ σ₁' hc h := by
    rw [hrun] at h; cases h; exact ⟨f σ₂, hrun σ₂, hf σ₁ σ₂ hc⟩
  run_bwd σ₁ σ₂ σ₂' hc h := by
    rw [hrun] at h; cases h; exact ⟨f σ₁, hrun σ₁, hf σ₁ σ₂ hc⟩

private theorem segOff_idleSeg (a : Agent) : SegCellEquivOff InOffCells a (idleSeg a) (idleSeg a) :=
  segOff_of_fn rfl (idleSeg_footprintSound a) (fun _ _ => rfl) (fun _ _ => rfl) id (fun _ => rfl)
    (fun _ _ h => h)

private theorem segOff_readMeta (r d : Fin 4) :
    SegCellEquivOff InOffCells (pushCta r) (readMetaForPushSeg r d) (readMetaForPushSeg r d) :=
  segOff_of_fn rfl (readOnlySeg_footprintSound _ _) (fun _ _ => rfl) (fun _ _ => rfl) id
    (fun _ => rfl) (fun _ _ h => h)

private theorem segOff_buildMeta (r : Fin 4) :
    SegCellEquivOff InOffCells (metaCta r) (buildMetaSeg r) (buildMetaSeg r) :=
  segOff_of_fn rfl (buildMetaSeg_footprintSound r) (fun _ _ => rfl) (fun _ _ => rfl)
    (buildMetaState r) (fun _ => rfl) (fun σ₁ σ₂ hag q hq => by
      have hin := inSplits_agree hag r
      rw [buildMetaState_cell, buildMetaState_cell]; dsimp only
      by_cases c₁ : q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4
      · rw [if_pos c₁, if_pos c₁]; simp only [hin]
      · rw [if_neg c₁, if_neg c₁]
        by_cases c₂ : q.space = .global r.val ∧ q.region = "in_offsets" ∧ q.offset < 4
        · exact absurd (inOff_of_cond c₂) hq
        · rw [if_neg c₂, if_neg c₂]; exact hag q hq)

private theorem segOff_computeOut (l : Nat) (r : Fin 4) :
    SegCellEquivOff InOffCells (metaCta r) (exactComputeOutMetaSeg l r) (exactComputeOutMetaSeg l r) :=
  segOff_of_fn rfl (exactComputeOutMetaSeg_footprintSound l r) (fun _ _ => rfl) (fun _ _ => rfl)
    (exactComputeOutMetaState l r) (fun _ => rfl) (fun σ₁ σ₂ hag q hq => by
      have hrc : ∀ k (hk : k < 4), σ₁.cell (exactRecvSplitsCell l r ⟨k, hk⟩) =
          σ₂.cell (exactRecvSplitsCell l r ⟨k, hk⟩) :=
        fun _ _ => hag _ (not_inOffCells_of_region (by simp [exactRecvSplitsCell]))
      rw [exactComputeOutMetaState_cell, exactComputeOutMetaState_cell]; dsimp only
      split_ifs
      · exact hrc _ _
      · simp only [hrc]
      · exact hag q hq)

private theorem segOff_localCopy (l : Nat) (p : Params) (r : Fin 4) (half : Fin 2) :
    SegCellEquivOff InOffCells (copyCtaOf r half) (localCopySeg l p r half) (localCopySeg l p r half) :=
  segOff_of_fn rfl (localCopySeg_footprintSound l p r half) (fun _ _ => rfl) (fun _ _ => rfl)
    (localCopyState l p r half) (fun _ => rfl) (fun σ₁ σ₂ hag q hq => by
      have hrd : ∀ s d k, σ₁.cell (p.recvDataCell l s d k) = σ₂.cell (p.recvDataCell l s d k) :=
        fun _ _ _ => hag _ (not_inOffCells_of_region (by simp [Params.recvDataCell, recvCell]))
      rw [localCopyState_cell, localCopyState_cell]; dsimp only
      split_ifs
      · exact hrd _ _ _
      · exact hrd _ _ _
      · exact hag q hq
      · exact hag q hq)

private theorem exactMetaStep_segOff (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    SegCellEquivOff InOffCells (metaCta r) (exactMetaStep .repaired p r l s).seg
      (exactMetaStep .repaired p r l s).seg := by
  rw [exactMetaStep_seg_eq]
  split_ifs
  · exact segOff_buildMeta r
  · exact segOff_computeOut l r
  · exact segOff_localCopy l p r 0
  · exact segOff_idleSeg _

private theorem exactPushStep_segOff (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    SegCellEquivOff InOffCells (pushCta r) (exactPushStep .repaired p r l s).seg
      (exactPushStep .repaired p r l s).seg := by
  rw [exactPushStep_seg_eq]
  split_ifs
  · exact segOff_readMeta r _
  · exact segOff_readMeta r _
  · exact segOff_readMeta r _
  · exact segOff_readMeta r _
  · exact segOff_localCopy l p r 1
  · exact segOff_idleSeg _

private theorem sourceExact_segOff (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (a : Agent) (pc : Nat) :
    SegCellEquivOff InOffCells a (((sourceExactRepLaunch K reach p w).program a).segment pc)
      (((sourceExactRepLaunch K reach p w).program a).segment pc) := by
  dsimp only [sourceExactRepLaunch, sourceExactLaunch]
  cases hg : (exactPlanOf K .repaired p a)[pc]? with
  | none => exact segOff_idleSeg a
  | some st =>
    have hst := List.mem_of_getElem? hg
    unfold exactPlanOf at hst
    cases hr : agentRole a with
    | none => rw [hr] at hst; cases hst
    | some pair =>
      rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta
      · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
        exact exactPushStep_segOff p r _ _
      · simp only [↓reduceIte] at ha; subst ha
        obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
        exact exactMetaStep_segOff p r _ _

/-- The model may access every `in_offsets` word from every agent: `in_offsets` is symmetric. -/
theorem sourceExact_inOff_accessible (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    ∀ a q, InOffCells q → AccessibleAt (sourceExactRepLaunch K reach p w).symm a q := by
  rintro a q ⟨r, d, rfl⟩
  simp [AccessibleAt, Accessible, inOffCell, sourceExactRepLaunch, sourceExactLaunch, isExactSymm]

/-- The `has_input_off = true` lowering of the model: scan 2 replaced by `callerBuildMetaSeg`. -/
noncomputable def sourceExactCallerLaunch (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    Launch Nat :=
  { sourceExactRepLaunch K reach p w with
    program := fun a =>
      { (sourceExactRepLaunch K reach p w).program a with
        segment := fun pc => match agentRole a with
          | some (Bool.true, r) =>
            if pc < K * 42 ∧ pc % 42 = 8 then callerBuildMetaSeg r
            else ((sourceExactRepLaunch K reach p w).program a).segment pc
          | _ => ((sourceExactRepLaunch K reach p w).program a).segment pc } }

theorem sourceExact_seg_build (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (r : Fin 4) {pc : Nat} (hpc : pc < K * 42 ∧ pc % 42 = 8) :
    ((sourceExactRepLaunch K reach p w).program (metaCta r)).segment pc = buildMetaSeg r := by
  simp only [sourceExactRepLaunch, sourceExactLaunch, exactPlanOf, agentRole_metaCta,
    exactMetaPlan_getElem?, if_pos hpc.1]
  rw [exactMetaStep_seg_eq]
  simp [hpc.2]

theorem sourceExactCaller_loweredSimOff (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    LoweredSimOff InOffCells (sourceExactCallerLaunch K reach p w) (sourceExactRepLaunch K reach p w) where
  start_eq := rfl
  symm_eq := rfl
  reach_eq := rfl
  gridRank_eq := rfl
  abstractInitial_eq := rfl
  roster_eq := rfl
  cells_eq := rfl
  next_eq _ _ _ := rfl
  seg a pc := by
    have hmodel := sourceExact_segOff K reach p w a pc
    dsimp only [sourceExactCallerLaunch]
    cases hr : agentRole a with
    | none => exact hmodel
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      cases isMeta
      · exact hmodel
      · dsimp only
        by_cases hpc : pc < K * 42 ∧ pc % 42 = 8
        · rw [if_pos hpc]
          have ha : a = metaCta r := by simpa using agentRole_eq_some_iff.mp hr
          subst ha
          rw [sourceExact_seg_build K reach p w r hpc]
          exact callerBuildMetaSeg_equivOff r
        · rw [if_neg hpc]; exact hmodel
  avoids := sourceExact_avoids_inOff K reach p w
  exempt_accessible := sourceExact_inOff_accessible K reach p w

/-- **The strict interface rejects the caller lowering** (with at least one launch). -/
theorem sourceExactCaller_not_loweredSim (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) :
    ¬ LoweredSim (sourceExactCallerLaunch K reach p w) (sourceExactRepLaunch K reach p w) := by
  intro h
  have hpc : 8 < K * 42 ∧ 8 % 42 = 8 := ⟨by omega, rfl⟩
  have hs := h.seg (metaCta 0) 8
  have h₁ : ((sourceExactCallerLaunch K reach p w).program (metaCta 0)).segment 8 = callerBuildMetaSeg 0 := by
    simp only [sourceExactCallerLaunch, agentRole_metaCta]; exact if_pos ⟨hpc.1, trivial⟩
  rw [h₁, sourceExact_seg_build K reach p w 0 hpc] at hs
  exact callerBuildMetaSeg_not_strict 0 hs

-- `CallerInOffsetsExclusivePrefix` is a premise by owner list 42 item 1 (a); no proof step uses it.
set_option linter.unusedVariables false in
/-- **R1 on the source model (`has_input_off = true`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. On `sourceExactCallerLaunch`, the model with scan 2 replaced by the `has_input_off = true` scan 2 (`in_offsets` left to the caller, put sources still from `Params.sendOffset`). `CallerInOffsetsExclusivePrefix` is a premise (owner list 42 item 1 (a)): the kernel reads send offsets from `in_offsets`, the model does not, and the row states a result only for caller offsets that are an exclusive prefix sum, every run is safe: `SoundLaunch`, `DRF`, no `Fault`. -/
theorem d3LoweredCaller_R1_safe_onCaller (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hcaller : CallerInOffsetsExclusivePrefix p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    SoundLaunch (sourceExactCallerLaunch 1 reach p w) ∧ DRF (sourceExactCallerLaunch 1 reach p w) init ∧
      (∀ sched final, Run (sourceExactCallerLaunch 1 reach p w)
        ((sourceExactCallerLaunch 1 reach p w).initial init) sched final →
        ¬ Fault (sourceExactCallerLaunch 1 reach p w) final) :=
  d3LoweredCaller_R1_safe _ reach p w hhost hinit hA23 (sourceExactCaller_loweredSimOff 1 reach p w)

-- `CallerInOffsetsExclusivePrefix` is a premise by owner list 42 item 1 (a); no proof step uses it.
set_option linter.unusedVariables false in
/-- **R2 on the source model (`has_input_off = true`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. On `sourceExactCallerLaunch`, the model with scan 2 replaced by the `has_input_off = true` scan 2 (`in_offsets` left to the caller, put sources still from `Params.sendOffset`). `CallerInOffsetsExclusivePrefix` is a premise (owner list 42 item 1 (a)): the kernel reads send offsets from `in_offsets`, the model does not, and the row states a result only for caller offsets that are an exclusive prefix sum: `ImplementsAll` against `ExactPostcondition` (signed S7 `AllToAllV p.compactLayout` per expert). The postcondition never mentions `in_offsets`. -/
theorem d3LoweredCaller_R2_implementsAll_onCaller (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hcaller : CallerInOffsetsExclusivePrefix p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    ImplementsAll (sourceExactCallerLaunch 1 reach p w) init (ExactPostcondition 1 p init) :=
  d3LoweredCaller_R2_implementsAll _ reach p w hhost hinit hA23 (sourceExactCaller_loweredSimOff 1 reach p w)

-- `CallerInOffsetsExclusivePrefix` is a premise by owner list 42 item 1 (a); no proof step uses it.
set_option linter.unusedVariables false in
/-- **R3 on the source model (`has_input_off = true`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. On `sourceExactCallerLaunch`, the model with scan 2 replaced by the `has_input_off = true` scan 2 (`in_offsets` left to the caller, put sources still from `Params.sendOffset`). `CallerInOffsetsExclusivePrefix` is a premise (owner list 42 item 1 (a)): the kernel reads send offsets from `in_offsets`, the model does not, and the row states a result only for caller offsets that are an exclusive prefix sum: a race-free completing run exists. -/
theorem d3LoweredCaller_R3_completes_onCaller (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hcaller : CallerInOffsetsExclusivePrefix p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    Completes (sourceExactCallerLaunch 1 reach p w) init :=
  d3LoweredCaller_R3_completes _ reach p w hhost hinit hA23 (sourceExactCaller_loweredSimOff 1 reach p w)

-- `CallerInOffsetsExclusivePrefix` is a premise by owner list 42 item 1 (a); no proof step uses it.
set_option linter.unusedVariables false in
/-- **R4 on the source model (`has_input_off = true`; sign candidate, owner list 41 item 1).** Proved on an abstract model: 2 nodes × 2 ranks × 2 CTAs; the metadata put is issued by the CTA proxy, not a warp; the local compute segment is abstract; the launch is not derived from source by the front end. A23 `d3_signal_wait_acquire` is a premise (signed A23 row); no proof step uses its content. On `sourceExactCallerLaunch`, the model with scan 2 replaced by the `has_input_off = true` scan 2 (`in_offsets` left to the caller, put sources still from `Params.sendOffset`). `CallerInOffsetsExclusivePrefix` is a premise (owner list 42 item 1 (a)): the kernel reads send offsets from `in_offsets`, the model does not, and the row states a result only for caller offsets that are an exclusive prefix sum: every reachable prefix extends to completion. -/
theorem d3LoweredCaller_R4_canComplete_onCaller (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2Caller p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) (hcaller : CallerInOffsetsExclusivePrefix p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    CanCompleteFromEveryPrefix (sourceExactCallerLaunch 1 reach p w) init :=
  d3LoweredCaller_R4_canComplete _ reach p w hhost hinit hA23 (sourceExactCaller_loweredSimOff 1 reach p w)

/-! ## 8. Trust audits -/

#axiomsClean LoweredSim.sound
#axiomsClean LoweredSim.drf
#axiomsClean LoweredSim.implements_all
#axiomsClean LoweredSimOff.sound
#axiomsClean LoweredSimOff.drf
#axiomsClean LoweredSimOff.implements_all
#axiomsClean sourceExact_avoids_inOff
#axiomsClean exactPostcondition_cellDeterminedOff
#axiomsClean callerPrefix_eq_scan2
#axiomsClean d3Lowered_R1_safe
#axiomsClean d3Lowered_R2_implementsAll
#axiomsClean d3Lowered_R3_completes
#axiomsClean d3Lowered_R4_canComplete
#axiomsClean d3LoweredCaller_R1_safe
#axiomsClean d3LoweredCaller_R2_implementsAll
#axiomsClean d3LoweredCaller_R3_completes
#axiomsClean d3LoweredCaller_R4_canComplete
#axiomsClean sourceExact_loweredSim_self
#axiomsClean d3Lowered_R1_safe_onModel
#axiomsClean sourceExactCaller_loweredSimOff
#axiomsClean sourceExactCaller_not_loweredSim
#axiomsClean d3LoweredCaller_R1_safe_onCaller
#axiomsClean d3Lowered_R2_implementsAll_onModel
#axiomsClean d3Lowered_R3_completes_onModel
#axiomsClean d3Lowered_R4_canComplete_onModel
#axiomsClean d3LoweredCaller_R2_implementsAll_onCaller
#axiomsClean d3LoweredCaller_R3_completes_onCaller
#axiomsClean d3LoweredCaller_R4_canComplete_onCaller
#axiomsClean LoweredSimOff.nextMemFree

#print_trust_assumptions d3Lowered_R1_safe
#print_trust_assumptions d3Lowered_R2_implementsAll
#print_trust_assumptions d3Lowered_R3_completes
#print_trust_assumptions d3Lowered_R4_canComplete
#print_trust_assumptions d3LoweredCaller_R1_safe
#print_trust_assumptions d3LoweredCaller_R2_implementsAll
#print_trust_assumptions d3LoweredCaller_R3_completes
#print_trust_assumptions d3LoweredCaller_R4_canComplete
#print_trust_assumptions d3Lowered_R1_safe_onModel
#print_trust_assumptions d3Lowered_R2_implementsAll_onModel
#print_trust_assumptions d3Lowered_R3_completes_onModel
#print_trust_assumptions d3Lowered_R4_canComplete_onModel
#print_trust_assumptions d3LoweredCaller_R1_safe_onCaller
#print_trust_assumptions d3LoweredCaller_R2_implementsAll_onCaller
#print_trust_assumptions d3LoweredCaller_R3_completes_onCaller
#print_trust_assumptions d3LoweredCaller_R4_canComplete_onCaller

end VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3Lowered_R1_safe_onModel ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch.D3HostLaunch2x2,
   VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch.sourceExactSingleLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config,
   VeriTile.Dist.DRF,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Fault,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach,
   VeriTile.Dist.SoundLaunch]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3Lowered_R2_implementsAll_onModel ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch.D3HostLaunch2x2,
   VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch.ExactPostcondition,
   VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch.sourceExactSingleLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3Lowered_R3_completes_onModel ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch.D3HostLaunch2x2,
   VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch.sourceExactSingleLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3Lowered_R4_canComplete_onModel ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch.D3HostLaunch2x2,
   VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch.sourceExactSingleLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3LoweredCaller_R1_safe_onCaller ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.CallerInOffsetsExclusivePrefix,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.D3HostLaunch2x2Caller,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.sourceExactCallerLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config,
   VeriTile.Dist.DRF,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Fault,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach,
   VeriTile.Dist.SoundLaunch]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3LoweredCaller_R2_implementsAll_onCaller ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.CallerInOffsetsExclusivePrefix,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.D3HostLaunch2x2Caller,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.sourceExactCallerLaunch,
   VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch.ExactPostcondition,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3LoweredCaller_R3_completes_onCaller ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.CallerInOffsetsExclusivePrefix,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.D3HostLaunch2x2Caller,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.sourceExactCallerLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.d3LoweredCaller_R4_canComplete_onCaller ⊆
  [VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params,
   VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.ValidInit,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.CallerInOffsetsExclusivePrefix,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.D3HostLaunch2x2Caller,
   VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.sourceExactCallerLaunch,
   VeriTile.Dist.Assumption.d3_signal_wait_acquire,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]
