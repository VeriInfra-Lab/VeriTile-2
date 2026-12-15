-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: whole-launch transfer interface `LoweredSim` (generic SliceSim) from a lowered launch to the source-exact model, and the #1534 R1–R4 bundle carried across it for both `has_input_off` routes (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactCuts
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCorresp
import VeriTile.Meta.StatementAudit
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

R5 (the lowered launch *is* the front end's output for the repaired quotation, and it meets
`LoweredSim`) waits for the quotation module (R0) and is not in this file. Every theorem here is
about an arbitrary `L` satisfying the interface; it is proved on an abstract model. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCorresp
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactCuts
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

/-- **R1 (`has_input_off = false`).** Every run of a launch `L` in `LoweredSim` with the
source-exact model is safe: `SoundLaunch`, `DRF`, no `Fault`. -/
theorem d3Lowered_R1_safe (L : Launch Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    SoundLaunch L ∧ DRF L init ∧
      (∀ sched final, Run L (L.initial init) sched final → ¬ Fault L final) := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨hs, hdrf, hnf, _, _, _⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact ⟨hsim.sound hM hs, hsim.drf hM hdrf, hsim.no_fault hM hnf⟩

/-- **R2 (`has_input_off = false`).** `ImplementsAll` against `ExactPostcondition`, which includes
the signed S7 `AllToAllV p.compactLayout` per expert. -/
theorem d3Lowered_R2_implementsAll (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    ImplementsAll L init (ExactPostcondition 1 p init) := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨_, _, _, _, _, himp⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact hsim.implements_all hM (exactPostcondition_cellDetermined 1 p init) himp

/-- **R3 (`has_input_off = false`).** A race-free completing run exists. -/
theorem d3Lowered_R3_completes (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    Completes L init := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨_, hdrf, _, hcc, _, _⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact hsim.completes hM hdrf hcc

/-- **R4 (`has_input_off = false`).** Every reachable prefix extends to completion. -/
theorem d3Lowered_R4_canComplete (L : Launch Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    (hsim : LoweredSim L (sourceExactSingleLaunch reach p w)) :
    CanCompleteFromEveryPrefix L init := by
  have hM := sourceExactLaunch_nextMemFree 1 .repaired reach p w
  obtain ⟨_, _, _, hcc, _, _⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact hsim.can_complete hM hcc

end VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
