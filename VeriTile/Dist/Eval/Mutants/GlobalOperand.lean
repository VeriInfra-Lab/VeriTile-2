import VeriTile.Dist.Eval.Mutants.Queue
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import Mathlib.Data.List.Nodup

/-! The `global-operand` mutation of `tail_gemm` at tilelang_gemm.py:63.
The smoke-002 ss-m-tail-fp16-fp16 batch has 63 logical rows. The kernel
pads A to 64 rows and clears C separately before the GEMM. Here we check
the resolved GEMM contract only. A rejected precondition leaves its ready cursor unable to step. -/
namespace VeriTile.Dist.Eval.GlobalOperand
open VeriTile.TileLang.Expr VeriTile.TileLang.Ops

def cta : Cta := ⟨0, [0]⟩

private def fp16 (space : Space) (name : String) (m n : Nat) : Region :=
  { base := ⟨space, ⟨name⟩, 0⟩, axes := denseAxes [m, n], dtype := .fp16 }

def aTile := fp16 (.shared cta) "a_tile" 64 32
def bTile := fp16 (.shared cta) "b_tile" 32 128
def bGlobal := fp16 (.global 0) "b" 32 128
def cTile := fp16 (.fragment cta) "c_tile" 64 128

private theorem indices_nodup (shape : List Nat) : (indices shape).Nodup := by
  induction shape with
  | nil => simp [indices]
  | cons n ns ih =>
    rw [indices, List.nodup_flatMap]
    refine ⟨fun _ _ => ih.map (fun _ _ h => (List.cons.inj h).2), ?_⟩
    apply List.nodup_range.imp
    intro a b ne p ha hb
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp ha
    obtain ⟨_, _, eq⟩ := List.mem_map.mp hb
    exact ne (List.cons.inj eq).1.symm

private theorem coords {x : List Nat} (hx : x ∈ indices [64, 128]) :
    ∃ i j, x = [i, j] ∧ j < 128 := by
  rw [mem_indices] at hx
  match x with
  | [i, j] => exact ⟨i, j, rfl, by simp [inBounds] at hx; exact hx.2⟩
  | [] | [_] | _ :: _ :: _ :: _ => simp [inBounds] at hx

private theorem output_nodup : cTile.addrs.Nodup := by
  change ((indices [64, 128]).map cTile.addrAt).Nodup
  apply (indices_nodup _).map_on
  intro x hx y hy eq
  obtain ⟨i, j, rfl, hj⟩ := coords hx
  obtain ⟨k, l, rfl, hl⟩ := coords hy
  have off := congrArg Addr.offset eq
  simp [Region.addrAt, cTile, fp16, denseAxes, offsetOf] at off
  rw [show i = k by omega, show j = l by omega]

private theorem different_spaces {r s : Region} (h : r.base.space ≠ s.base.space)
    {p : Addr} (hp : p ∈ r.addrs) : p ∉ s.addrs := by
  intro hs
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
  obtain ⟨_, _, eq⟩ := List.mem_map.mp hs
  have space := congrArg Addr.space eq.symm
  exact h space

theorem admitted : gemmAdmits supportConservative (.cta cta) aTile bTile cTile
    aTile.extents bTile.extents cTile.extents false false = true := by
  unfold gemmAdmits
  simp only [Bool.and_eq_true]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨rfl, ⟨⟨rfl, rfl⟩, rfl⟩⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, ?_⟩,
    decide_eq_true output_nodup⟩
  apply List.all_eq_true.mpr
  intro p hp
  have ha : p ∉ aTile.addrs := different_spaces (by decide) hp
  have hb : p ∉ bTile.addrs := different_spaces (by decide) hp
  simp [ha, hb]

theorem baseline (σ : DistState) :
    ((gemmContract supportConservative (.cta cta) aTile bTile cTile
      aTile.extents bTile.extents cTile.extents false false false).run σ).isSome :=
  (gemmContract_run_isSome _ _ _ _ _ _ _ _ _ _ _ σ).trans admitted

theorem rejected (σ : DistState) :
    (gemmContract supportConservative (.cta cta) aTile bGlobal cTile
      aTile.extents bGlobal.extents cTile.extents false false false).run σ = none :=
  gemmContract_space_fails _ _ _ _ _ _ _ _ rfl σ

#axiomsClean baseline
#axiomsClean rejected

/-- One GEMM and no event groups. All footprints come from the contract. -/
noncomputable def launch (b : Region) : Launch Queue.PC where
  program a := ⟨fun _ => (gemmContract supportConservative a aTile b cTile
      aTile.extents b.extents cTile.extents false false false).segment,
                fun _ _ => .finish⟩
  start a := if a = .cta cta then some (0, none) else none
  symm _ := false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := (Queue.launch ⟨[], []⟩).cells

private theorem ready (b : Region) (σ : DistState) :
    ((launch b).initial σ).pc (.cta cta) = some (.ready (0, none)) := by
  simp [Launch.initial, launch]

theorem fault (σ : DistState) :
    Run (launch bGlobal) ((launch bGlobal).initial σ) [] ((launch bGlobal).initial σ) ∧
    Fault (launch bGlobal) ((launch bGlobal).initial σ) := by
  refine ⟨.nil _, .inl ⟨.cta cta, .ready (0, none), ready bGlobal σ, ?_, trivial⟩⟩
  rintro ⟨_, step⟩
  cases step with
  | segment _ code _ _ success =>
    rw [code] at success
    have bad := (rejected σ).symm.trans success
    cases bad
  | fire atPC _ _ => rw [ready] at atPC; cases atPC

theorem unsafe_global (σ : DistState) : ¬ Safe (launch bGlobal) σ :=
  fun safe => safe.2.2 [] _ (fault σ).1 (fault σ).2

theorem refutes (σ : DistState) (spec : Config Queue.PC → Prop) :
    ¬ ImplementsAll (launch bGlobal) σ spec :=
  fun ok => unsafe_global σ ok.1

private theorem space_of_cell {r : Region} {p : Addr} (h : p ∈ r.cells) :
    p.space = r.base.space := by
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp (mem_cells.mp h)
  rfl

private theorem baseline_access (σ : DistState) :
    let s := (launch bTile).initial σ
    let seg := ((launch bTile).program (.cta cta)).segment (0, none)
    ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt (launch bTile).symm (.cta cta) p ∧ ¬ InFlight s.trace p := by
  intro s seg p access
  refine ⟨?_, ?_⟩
  · have h : p ∈ aTile.cells ∪ bTile.cells ∪ cTile.cells := by
      rcases access with rd | wr
      · exact rd
      · exact Or.inr (gemmContract_writes_subset supportConservative (.cta cta) aTile bTile cTile
          aTile.extents bTile.extents cTile.extents false false false σ wr)
    unfold AccessibleAt
    rcases h with (a | b) | c
    · rw [space_of_cell a]
      exact ⟨accessible_shared_iff.mpr rfl, trivial⟩
    · rw [space_of_cell b]
      exact ⟨accessible_shared_iff.mpr rfl, trivial⟩
    · rw [space_of_cell c]
      exact ⟨accessible_fragment_iff.mpr rfl, trivial⟩
  · change ¬ InFlight [] p
    simp [InFlight, Transfer.pending]

private theorem segment_ok {k : Contract} {σ mem : DistState} (h : k.run σ = some mem) :
    k.segment.run σ = some mem := h

/-- The admitted call actually finishes in one scheduler choice. -/
theorem completed (σ : DistState) :
    ∃ f, Run (launch bTile) ((launch bTile).initial σ) [.agent (.cta cta)] f ∧
      Complete f ∧ ¬ DataRace (launch bTile) f.history := by
  obtain ⟨mem, ok⟩ := Option.isSome_iff_exists.mp (baseline σ)
  let k := gemmContract supportConservative (.cta cta) aTile bTile cTile
    aTile.extents bTile.extents cTile.extents false false false
  have result := segment_ok (k := k) (σ := σ) (mem := mem) ok
  have st := step.segment (l := launch bTile) (seg := k.segment) (ready bTile σ)
    rfl rfl (baseline_access σ) (mem := mem) result
  refine ⟨_, .cons st (.nil _), ⟨?_, ?_⟩, ?_⟩
  · intro a
    change Function.update ((launch bTile).initial σ).pc (.cta cta) none a = none
    by_cases eq : a = .cta cta
    · subst a
      rw [Function.update_self]
    · rw [Function.update_of_ne eq]
      simp [Launch.initial, launch, eq]
  · intro o ho
    exact False.elim (List.not_mem_nil ho)
  · rintro ⟨i, j, x, y, _, _, _, _, _, lt, _, atJ, _⟩
    have h := List.getElem?_eq_some_iff.mp atJ
    obtain ⟨hj, _⟩ := h
    change j < 1 at hj
    omega

#axiomsClean fault
#axiomsClean unsafe_global
#axiomsClean refutes
#axiomsClean completed

end VeriTile.Dist.Eval.GlobalOperand
