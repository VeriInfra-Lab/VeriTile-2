import VeriTile.TileLang.Ops.Contract
import VeriTile.Dist.Slice

/-! A5.5 (#99). Contracts that write a set of cells.

`writeContract` and `overlay` are frozen by the A5.5 rows (#99, owner list 52 item 8,
signed 2026-12-19; docstrings beginning "Frozen"). `Expr.indices` and `Expr.Region.extents`
are frozen first by the A5.3 rows (#97, owner list 48 item 3, O4), so a change to either needs
a re-sign of #97. Not signed: `writeContract_sound` and the other lemmas of this file.

`writeContract` is the shape of the A5.5 contracts: the precondition reads only the
operands, never memory; the read and write footprints are fixed sets of cells; the effect
replaces each cell of the write footprint by a value computed from the cells of the read
footprint (`overlay`). `writeContract_sound` proves footprint soundness from two side
conditions: when the precondition holds the agent lies in a CTA and sees every written cell,
and the written values depend only on the read footprint.

The cells of a region at a point index are `Region.pointAddr` (the base offset plus each index
times its axis stride, as `Region.select` computes it), and `Expr.indices` lists the point
indices of a region's extents in row-major order. -/
namespace VeriTile.TileLang
open VeriTile.Dist
open VeriTile.Triton (BlockState MemCell)

namespace Expr

/-- UNSIGNED. The point indices within `extents`, row-major (the last axis fastest). -/
def indices : List Nat → List (List Nat)
  | [] => [[]]
  | n :: ns => (List.range n).flatMap fun i => (indices ns).map (i :: ·)

/-- UNSIGNED. The extents of a region's axes. -/
def Region.extents (r : Region) : List Nat := r.axes.map (·.extent)

/-- Frozen (A5.5, #99). The cell of a region at a point index: the base offset plus each index times
the stride of its axis, as `Region.select` computes it. -/
def Region.pointAddr (r : Region) (idx : List Nat) : Addr :=
  { r.base with offset := r.base.offset + ((idx.zip r.axes).map fun x => x.1 * x.2.stride).sum }

/-- `Region.select` keeps the space, the region name and the dtype of the view. -/
theorem Region.select_base {v : Region} {subs : List Subscript} {d : Region}
    (h : v.select subs = .ok d) :
    d.base.space = v.base.space ∧ d.base.region = v.base.region ∧ d.dtype = v.dtype := by
  unfold Region.select at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (cases h; exact ⟨rfl, rfl, rfl⟩)
    | (simp at h)

/-- Every cell of a region lies in the space of its base. -/
theorem Region.space_of_mem_cells {r : Region} {p : Addr} (hp : p ∈ r.cells) :
    p.space = r.base.space := by
  obtain ⟨_, _, h, rfl⟩ := hp
  exact (Region.select_base h).1

end Expr

namespace Ops

/-- Frozen (A5.5, #99). `σ` with every cell of `W` replaced by `g` of it. -/
noncomputable def overlay (σ : DistState) (W : Set Addr) (g : Addr → MemCell) : DistState :=
  open Classical in { σ with cell := fun p => if p ∈ W then g p else σ.cell p }

theorem overlay_cell_of_mem (σ : DistState) {W : Set Addr} (g : Addr → MemCell) {p : Addr}
    (hp : p ∈ W) : (overlay σ W g).cell p = g p := by
  simp [overlay, hp]

theorem overlay_cell_of_not_mem (σ : DistState) {W : Set Addr} (g : Addr → MemCell) {p : Addr}
    (hp : p ∉ W) : (overlay σ W g).cell p = σ.cell p := by
  simp [overlay, hp]

/-- Frozen (A5.5, #99). The contract of agent `agent` that succeeds when `ok` holds (a condition on
the operands only), reads the cells `R`, and writes `g f p` into each cell `p` of `W`, where
`f` is the memory it starts in. -/
noncomputable def writeContract (agent : Agent) (ok : Prop) [Decidable ok] (R W : Set Addr)
    (g : (Addr → MemCell) → Addr → MemCell) : Contract where
  agent := agent
  pre _ := ok
  reads _ := R
  writes _ := W
  effect σ := overlay σ W (g σ.cell)

/-! ## Local states (as in `VeriTile.TileLang.Parallel`) -/

private theorem withMem_eq_iff {x y : BlockState} :
    { x with mem := y.mem } = y ↔
      x.regs = y.regs ∧ x.pids = y.pids ∧ x.undef = y.undef ∧ x.numPids = y.numPids := by
  cases x; cases y; simp

private theorem sameLocal_symm {a : Agent} {σ τ : DistState}
    (h : DistState.SameLocal a σ τ) : DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at *
  rw [withMem_eq_iff] at *
  obtain ⟨h₁, h₂, h₃, h₄⟩ := h
  exact ⟨h₁.symm, h₂.symm, h₃.symm, h₄.symm⟩

private theorem sameLocal_trans {a : Agent} {σ τ υ : DistState}
    (h : DistState.SameLocal a σ τ) (h' : DistState.SameLocal a τ υ) :
    DistState.SameLocal a σ υ := by
  unfold DistState.SameLocal at *
  rw [withMem_eq_iff] at *
  obtain ⟨h₁, h₂, h₃, h₄⟩ := h
  obtain ⟨h₁', h₂', h₃', h₄'⟩ := h'
  exact ⟨h₁.trans h₁', h₂.trans h₂', h₃.trans h₃', h₄.trans h₄'⟩

private theorem state_ext {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ
  simp only at hn hc hx
  subst hn hc hx
  rfl

private theorem numRanks_setView (σ : DistState) (a : Agent) (b : BlockState) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

private theorem context_setView_overlay (σ : DistState) (a : Agent) (b : BlockState)
    (W : Set Addr) (g : Addr → MemCell) :
    ((overlay σ W g).setView a b).context = (σ.setView a b).context := by
  cases a <;> rfl

private theorem sameLocal_overlay (σ : DistState) (W : Set Addr) (g : Addr → MemCell)
    (a : Agent) : DistState.SameLocal a σ (overlay σ W g) := by
  cases a <;> rfl

/-- Overwriting cells that agent `a` sees is a write back of `a`'s view. -/
private theorem setView_overlay {a : Agent} {c : Cta} (ha : a.cta? = some c) {W : Set Addr}
    (hv : ∀ p ∈ W, ViewName.Visible a p) (σ : DistState) (g : Addr → MemCell) :
    σ.setView a ((overlay σ W g).view a) = overlay σ W g := by
  conv => rhs; rw [← DistState.setView_view (overlay σ W g) a]
  apply state_ext
  · rw [numRanks_setView, numRanks_setView]; rfl
  · funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible a p
    · rw [DistState.cell_setSubView_of_visible _ ha _ _ hp,
        DistState.cell_setSubView_of_visible _ ha _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
        DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      exact (overlay_cell_of_not_mem σ g fun h => hp (hv p h)).symm
  · exact (context_setView_overlay σ a _ W g).symm

/-- UNSIGNED. A write contract is sound when, under its precondition, its agent lies in a
CTA and sees every cell it writes, and the value written into each cell depends only on the
cells it reads. -/
theorem writeContract_sound {agent : Agent} {ok : Prop} [Decidable ok] {R W : Set Addr}
    {g : (Addr → MemCell) → Addr → MemCell}
    (hv : ok → (∃ c, agent.cta? = some c) ∧ ∀ p ∈ W, ViewName.Visible agent p)
    (hg : ∀ f f' : Addr → MemCell, (∀ q ∈ R, f q = f' q) → ∀ p ∈ W, g f p = g f' p) :
    (writeContract agent ok R W g).Sound where
  frame σ σ' h p hp := by
    obtain ⟨-, rfl⟩ := (writeContract agent ok R W g).run_eq_some_iff.1 h
    exact overlay_cell_of_not_mem σ _ hp
  confined σ σ' h := by
    obtain ⟨hok, rfl⟩ := (writeContract agent ok R W g).run_eq_some_iff.1 h
    obtain ⟨⟨c, hc⟩, hvis⟩ := hv hok
    exact ⟨⟨_, (setView_overlay hc hvis σ _).symm⟩, fun b _ _ => sameLocal_overlay σ W _ b⟩
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    obtain ⟨hok, rfl⟩ := (writeContract agent ok R W g).run_eq_some_iff.1 h
    refine ⟨_, (writeContract agent ok R W g).run_eq_some_of_pre hok, fun p hp => ?_, ?_⟩
    · have hp' : p ∈ W := hp
      show (overlay σ₁ W (g σ₁.cell)).cell p = (overlay σ₂ W (g σ₂.cell)).cell p
      rw [overlay_cell_of_mem σ₁ _ hp', overlay_cell_of_mem σ₂ _ hp']
      exact hg _ _ hag p hp
    · exact sameLocal_trans (sameLocal_symm (sameLocal_overlay σ₁ W _ agent))
        (sameLocal_trans hl (sameLocal_overlay σ₂ W _ agent))

/-- A successful write contract ends in the overlay of its start state. -/
theorem writeContract_run {agent : Agent} {ok : Prop} [Decidable ok] {R W : Set Addr}
    {g : (Addr → MemCell) → Addr → MemCell} {σ σ' : DistState}
    (h : (writeContract agent ok R W g).run σ = some σ') :
    ok ∧ σ' = overlay σ W (g σ.cell) := by
  obtain ⟨hok, rfl⟩ := (writeContract agent ok R W g).run_eq_some_iff.1 h
  exact ⟨hok, rfl⟩

end Ops
end VeriTile.TileLang
