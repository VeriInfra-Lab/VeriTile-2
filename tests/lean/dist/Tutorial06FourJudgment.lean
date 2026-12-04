import bench.dist.tutorials.T06.Proofs.FourJudgment
import tests.lean.dist.Tutorial06SourceStages
import tests.lean.dist.Tutorial06FourStream

namespace VeriTile.Tests.T06FourJudgment
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private inputs value init finite inner outer from tests.lean.dist.Tutorial06SignedOutputs
open private expectedWord from tests.lean.dist.Tutorial06SourceStages

/-- On each compiled dispatch, all four physical reads in one race-free
completion decode to 10, 20, 30 and 40. Each rank has exactly one final
write. Its own marker release and acquire precede that physical write. -/
theorem four_signed_reads (tma : Bool) :
    ∃ a b c s, SourceStages.Execution tma inputs putCellWrites (SourceStages.setup inputs init) a b c s ∧
      let l := FourStream.launch tma putCellWrites
      let m := SerialK12.late putCellWrites inputs (SerialK12.early inputs b.mem)
      ∃ cs f, Run l (l.initial m) cs f ∧ Complete f ∧ ¬DataRace l f.history ∧
        ∀ r : Fin 4, SignedOutputs.observation f r = some (SignedOutputs.reference value r) ∧
          (readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat? = some (((r.val+1)*10 : Nat) : Rat) ∧
          FourStream.writes r f.history = 1 ∧ ∃ (rel ac tile : Nat), rel < ac ∧ ac < tile ∧
            FourStream.ReleaseAt f.history r rel ∧ FourStream.AcquireAt f.history r ac ∧ FourStream.TileAt f.history r tile := by
  obtain ⟨a,b,c,s,source,all,cs,f,ran,done_,raceFree⟩ :=
    SourceStages.source_model tma inputs putCellWrites init value finite inner outer
  have ⟨fresh,values⟩ := source.reader_inputs (SourceStages.setup_markers inputs init)
  refine ⟨a,b,c,s,source,cs,f,ran,done_,raceFree,?_⟩
  intro r
  obtain ⟨rel,ac,tile,ra,at_,release,acq,write,count,raw⟩ :=
    FourStream.all_completed_outputs _ fresh values ran done_ r
  refine ⟨all.2 cs f ran done_ r,?_,count,rel,ac,tile,ra,at_,release,acq,write⟩
  rw [raw]; exact expectedWord r

open private fixture changed malformed liveMarker from tests.lean.dist.Tutorial06FourStream

/-- The executable client accepts only initial states admitting the signed
safety and physical-output judgment on the common launch. -/
private def checked (tma : Bool) (mem : DistState) : Option {v : Fin 4 → Word //
    let l := FourStream.launch tma putCellWrites
    ImplementsAll l mem (fun f => ∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (v r)) ∧ Completes l mem} := do
  if fresh : ∀ r, (mem.cell (FourStream.marker r)).readAs .nat = some 0 then
    let ⟨v,accepted⟩ ← FinalFour.values? tma mem
    return ⟨v,FourStream.four_implements fresh accepted⟩
  else none

private def readback (tma : Bool) (mem : DistState) := do
  let certificate ← checked tma mem
  return (List.finRange 4).map fun r => (certificate.val r).toRat?

#guard readback Bool.true fixture == some [some 31,some 42,some 13,some 24]
#guard readback Bool.false fixture == some [some 31,some 42,some 13,some 24]
#guard readback Bool.true changed == some [some 39,some 42,some 13,some 29]
#guard readback Bool.false changed == some [some 39,some 42,some 13,some 29]
#guard (readback Bool.true malformed).isNone
#guard (readback Bool.false malformed).isNone
#guard (readback Bool.true liveMarker).isNone
#guard (readback Bool.false liveMarker).isNone

example (tma : Bool) :
    let mem := fixture.putCell (FourStream.marker 2) (.of .bool Bool.false)
    let l := FourStream.launch tma putCellWrites
    ∃ cs f, Run l (l.initial mem) cs f ∧
      f.pc (WorldBarrier.issuer 2) = some (.waiting (FourStream.acquire 2) [] (fun _ => 2)) ∧ Fault l f := by
  exact FourStream.unreadable_marker_fault tma putCellWrites _ (2 : Fin 4) (by rw [DistState.cell_putCell]; rfl)

#axiomsClean four_signed_reads
#print_trust_assumptions four_signed_reads
end VeriTile.Tests.T06FourJudgment

namespace VeriTile.Tests.T06FourOwnership
open VeriTile.Dist VeriTile.Bench.T06 WorldBarrier FourStream
/-- Only the emitter of the source stream release is changed. -/
private def foreign (r : Fin 4) : Emission := {release r with actor := issuer r}
private def mutant (tma : Bool) (w : CellWrites) (r : Fin 4) : Launch Nat :=
  let base := FourStream.launch tma w
  let next (a : Agent) (pc : Nat) (mem : DistState) : Next Nat :=
    if a = WorldBarrier.proxy r ∧ pc = 6 then .emitGroup (foreign r) [] (fun _ => 7)
    else (base.program a).next pc mem
  {base with program := fun a => {base.program a with next := next a}}
theorem wrong_marker_actor_rejected (tma : Bool) (w : CellWrites) (r : Fin 4) :
    ¬ SoundLaunch (mutant tma w r) := by
  intro ok
  have bad := (ok.groups (proxy r) 6 (DistState.single default) (foreign r) [] (fun _ => 7) (by simp [mutant])).2
  exact (by fin_cases r <;> decide : ¬ (issuer r).within (proxy r)) (bad (foreign r) (by simp))
#axiomsClean wrong_marker_actor_rejected
end VeriTile.Tests.T06FourOwnership
