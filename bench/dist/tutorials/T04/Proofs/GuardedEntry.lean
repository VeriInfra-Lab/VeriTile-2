import bench.dist.tutorials.T04.Proofs.WholeSim
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K6 staging guard for two ranks (#1452)

The check only inspects CTA-local registers and geometry, the two cumsum
cells and (in combine) the return offset. Its read set is fixed even on
malformed inputs. No disjointness or rank-count premise is needed for locality.
-/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim

noncomputable section

def guardReads (c : Bool) (q : Route 2) : Set Addr :=
  {a | a = ViewName.address (agentOf q) ⟨"sum"⟩ q.2.val ∨
       a = ViewName.address (agentOf q) ⟨"sum"⟩ (q.2.val + 1) ∨
       c = Bool.true ∧ a = ViewName.address (agentOf q) ⟨"recv"⟩ q.2.val}

/-- The existential block supplies the untouched registers and memory.
Only the entry projection overwrites them. -/
def guardAccepts (c : Bool) (q : Route 2) (σ : DistState) : Prop :=
  ∃ bank count mst rows recv b, mst ≤ 4 ∧ rows ≤ 4 ∧ count < 2^64 ∧
    σ.view (agentOf q) = entry c q bank count mst rows recv b

theorem admissible_accepts {c : Bool} {bank count : Nat} {sizes : Nat → Nat → Nat}
    {σ : DistState} {w : CellWrites} (a : Admissible c bank count sizes σ w) (q : Route 2) :
    guardAccepts c q σ := by
  obtain ⟨b, hb⟩ := a.entry q
  obtain ⟨hm, hr⟩ := inputs_fit c bank count sizes a.fits q
  exact ⟨bank, count, _, _, _, b, hm, hr, a.bound, hb⟩

private theorem transfer_guard {c : Bool} {q : Route 2} {σ τ : DistState}
    (mem : DistState.AgreesOn (guardReads c q) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ)
    (ok : guardAccepts c q σ) : guardAccepts c q τ := by
  obtain ⟨bank, count, mst, rows, recv, b, hm, hr, hc, hb⟩ := ok
  have cell (r : RegionName) (i : Nat) (h : ViewName.address (agentOf q) r i ∈ guardReads c q) :
      (τ.view (agentOf q)).mem r i = (σ.view (agentOf q)).mem r i := by
    rw [view_mem, view_mem]
    exact (mem _ h).symm
  refine ⟨bank, count, mst, rows, recv, { b with mem := (τ.view (agentOf q)).mem }, hm, hr, hc, ?_⟩
  conv_lhs => rw [← loc, hb]
  apply entry_withMem
  · rw [cell _ _ (Or.inl rfl), hb]; simp [entry, BlockState.setReg]
  · rw [cell _ _ (Or.inr (Or.inl rfl)), hb]; simp [entry, BlockState.setReg]
  · intro h
    rw [cell _ _ (Or.inr (Or.inr ⟨h, rfl⟩)), hb]
    simp [entry, BlockState.setReg, h]

/-- In particular rejection is stable under changes outside the guard reads. -/
theorem guard_congr {c : Bool} {q : Route 2} {σ τ : DistState}
    (mem : DistState.AgreesOn (guardReads c q) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ) :
    guardAccepts c q σ ↔ guardAccepts c q τ := by
  refine ⟨transfer_guard mem loc, transfer_guard (fun p hp => (mem p hp).symm) ?_⟩
  unfold DistState.SameLocal at *
  rw [← loc]

/-- No write on rejection. In particular, a failed bound check still reads
both cumsum cells, even when the first cell is malformed. -/
def rejected (c : Bool) (q : Route 2) : Segment :=
  ⟨agentOf q, some, fun _ => guardReads c q, fun _ => ∅⟩

theorem rejected_sound (c : Bool) (q : Route 2) : (rejected c q).FootprintSound where
  frame _ _ h := by cases h; intros; rfl
  confined σ _ h := by
    cases h
    exact ⟨⟨_, (DistState.setView_view σ _).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ τ _ loc := by
    refine ⟨rfl, rfl, ?_⟩
    intro _ h
    cases h
    exact ⟨τ, rfl, fun _ h => h.elim, loc⟩

open Classical in
/-- Stage only after the entry check. The failing path leaves memory unchanged.
This is the segment of the initial PC, never a guard on resumed cursors. -/
def guardedStage (c : Bool) (q : Route 2) : Segment :=
  let src := (agentProgramLocal (args q)).segment (body c 2).start
  { agent := agentOf q
    run := fun σ => if guardAccepts c q σ then src.run σ else (rejected c q).run σ
    reads := fun σ => if guardAccepts c q σ then src.reads σ else (rejected c q).reads σ
    writes := fun σ => if guardAccepts c q σ then src.writes σ else (rejected c q).writes σ }

theorem guard_failure {c : Bool} {q : Route 2} {σ : DistState} (bad : ¬ guardAccepts c q σ) :
    (guardedStage c q).run σ = some σ ∧
    (guardedStage c q).reads σ = guardReads c q ∧ (guardedStage c q).writes σ = ∅ := by
  simp [guardedStage, bad, rejected]

open private prepareIn from VeriTile.Staging.Dist.TritonDistProgram in
theorem guard_success {c : Bool} {q : Route 2} {σ : DistState}
    (ok : guardAccepts c q σ) (ranks : σ.numRanks = 2) :
    let src := (agentProgram (args q)).segment (body c 2).start
    (guardedStage c q).run σ = src.run σ ∧
    (guardedStage c q).reads σ = src.reads σ ∧ (guardedStage c q).writes σ = src.writes σ := by
  have h : σ.numRanks = (args q).numRanks := ranks
  simp [guardedStage, ok, agentProgramLocal, agentProgram, prepareLocal_eq_prepareIn h]

open private isFence from bench.dist.tutorials.T04.Proofs.WholeLaunch in
open Classical in
/-- First transition only. On acceptance the controller splices the same
issuer quiet after a lone release fence as the original CTA. -/
def guardedNext (c : Bool) (q : Route 2) (σ : DistState) : Next PC :=
  if guardAccepts c q σ then
    match (agentProgramLocal (args q)).next (body c 2).start σ with
    | .finish => .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => .done)
    | .emitGroup h t k =>
      if Bool.true && isFence h && t.isEmpty then .emitGroup h t (fun vs => .quiet (k vs))
      else .emitGroup h t (fun vs => .src (k vs))
  else .finish

theorem guard_next_failure {c : Bool} {q : Route 2} {σ τ : DistState}
    (bad : ¬ guardAccepts c q σ)
    (mem : DistState.AgreesOn ((guardedStage c q).reads σ) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ) :
    guardedNext c q σ = .finish ∧ guardedNext c q τ = .finish := by
  rw [(guard_failure bad).2.1] at mem
  have bad' := mt (guard_congr mem loc).mpr bad
  simp [guardedNext, bad, bad']

theorem guard_next_success {c : Bool} {q : Route 2} {σ : DistState}
    (ok : guardAccepts c q σ) (ranks : σ.numRanks = 2) :
    guardedNext c q σ = (ctaProgram c q).next (.src (body c 2).start) σ := by
  have rank : σ.numRanks = (args q).numRanks := ranks
  simp only [guardedNext, if_pos ok, agentProgramLocal_next_eq_agentProgram rank, ctaProgram]
  cases (agentProgram (args q)).next (body c 2).start σ <;> rfl

#axiomsClean guard_next_failure
#axiomsClean guard_next_success
#print_trust_assumptions guard_next_success

#axiomsClean guard_failure
#axiomsClean guard_success
#print_trust_assumptions guard_success
#axiomsClean admissible_accepts
#axiomsClean guard_congr
#axiomsClean rejected_sound
#print_trust_assumptions guard_congr

end
end VeriTile.Bench.T04.WholeLaunch
