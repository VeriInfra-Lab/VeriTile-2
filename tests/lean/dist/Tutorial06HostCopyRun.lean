import bench.dist.tutorials.T06.Proofs.HostOrder
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06HostCopyRun
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open WorldBarrier LocalReduction HostOrder
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def word (n : Nat) := FP.round .bf16 .ieeeValue (n : Rat)
private def fixture := (handoff { (DistState.single default) with numRanks := 4 }
    (fun _ => (word 7,word 3))).putCell (ownSlot 3) (bf16Payload (word 19))

#guard (readBF16 (fixture.cell (ownSlot 3))).bind FP.Value.toRat? == some 19
#guard (readBF16 ((localCopy putCellWrites 3 fixture).cell (ownSlot 3))).bind FP.Value.toRat? == some 3

/-- Hoisting PE3's local copy changes its physical slot from 19 to 3.
The same four-rank choices still deliver 7 at all four cross-node destinations
and fire all four GE4s on the same history. -/
theorem nonzero_complete :
    ∃ cs f, Run (launch Bool.true putCellWrites) ((launch Bool.true putCellWrites).initial fixture) cs f ∧
      Complete f ∧ Run (launch Bool.true putCellWrites)
        ((launch Bool.true putCellWrites).initial (localCopy putCellWrites 3 fixture)) cs
        {f with mem := localCopy putCellWrites 3 f.mem} ∧
      Complete {f with mem := localCopy putCellWrites 3 f.mem} ∧
      readBF16 (f.mem.cell (ownSlot 3)) = some (word 19) ∧
      readBF16 ((localCopy putCellWrites 3 f.mem).cell (ownSlot 3)) = some (word 3) ∧
      (∀ q : Fin 4, readBF16 ((localCopy putCellWrites 3 f.mem).cell (dstOf q)) = some (word 7)) ∧
      ∀ q : Fin 4, (f.history[53+2*q.val]? >>= Occurrence.event?) = some (proxy q,waitAll) := by
  obtain ⟨cs,f,run,done_,copied,delivered,returned⟩ := localCopy_complete_world putCellWrites fixture 3
  obtain ⟨_,frame⟩ := all_completed_values run done_
  refine ⟨cs,f,run,done_,copied,done_,?_,?_,?_,returned⟩
  · rw [frame _ (by intro q; fin_cases q <;> decide)]
    exact read_written_word _
  · rw [localCopy,putCellWrites.read_same,frame _ (by intro q; fin_cases q <;> decide)]
    exact read_written_word _
  · intro q
    rw [delivered]
    fin_cases q <;> exact read_written_word _

#axiomsClean nonzero_complete
#print_trust_assumptions nonzero_complete

private def rawMem := ((DistState.single default).putCell (ownSlot 3) (.of .nat 0)).putCell
    (partialSlot 3 (node 3)) (.of .nat 1)
private def rawWait : Emission := ⟨issuer 3,.wait (.word (ownSlot 3)) .eq 0 (.atomic .gpu .acquire),.noValue⟩
private def rawCursor : Config Nat := { mem := rawMem, pc := fun _ => some (.waiting rawWait [] (fun _ => 0)) }

/-- An unsourced configuration can contain a wait on the host's own slot.
That wait on zero fires before T06:360 copies one into the slot and blocks after it. -/
theorem arbitrary_cursor_breaks_hoist :
    (∃ f, step (launch Bool.true putCellWrites) rawCursor (.agent (issuer 3)) f) ∧
    ¬ ∃ f, step (launch Bool.true putCellWrites)
      {rawCursor with mem := localCopy putCellWrites 3 rawMem} (.agent (issuer 3)) f := by
  have access : rawWait.event.AccessibleBy (launch Bool.true putCellWrites).symm rawWait.actor := by
    intro k p m hp
    change (k,p,m) ∈ [(.load,ownSlot 3,.atomic .gpu .acquire)] at hp
    simp at hp; obtain ⟨_,rfl,_⟩ := hp; exact ⟨trivial,Or.inl rfl⟩
  have free : ∀ p, ¬ InFlight rawCursor.trace p := by simp [rawCursor,Machine.trace,InFlight,Transfer.pending]
  constructor
  · refine ⟨_,step.fire (s := rawCursor) (a := issuer 3) (h := rawWait) (t := [])
      (k := fun _ => 0) rfl (by simp [rawWait]; decide) (.cons access (fun _ p _ _ => free p)
      (by simp [PendingFence,rawCursor]) (Fire.wait _ _ _ _ _ 0 rfl rfl) (.nil _))⟩
  · apply step_not_enabled_of_blocked (h := rawWait) (t := []) (k := fun _ => 0) rfl
    exact ⟨[],rawWait,[],_,[],rfl,.nil _,access,fun _ p _ _ => free p,
      Or.inr ⟨_,_,_,_,1,rfl,rfl,rfl,by change (1 : Nat) ≠ 0; decide⟩⟩

#axiomsClean arbitrary_cursor_breaks_hoist
end VeriTile.Tests.T06HostCopyRun
