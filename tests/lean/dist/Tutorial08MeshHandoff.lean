import bench.dist.tutorials.T08.Proofs.MeshHandoff
import bench.dist.tutorials.T08.Proofs.ScatterBarrier
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T08MeshHandoff
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T08 MeshHandoff
noncomputable section

private def writer := FetchAddObservation.putCellWrites
private def memory : DistState :=
  let s := {DistState.single default with numRanks := 2}
  (((s.putCell privateWord (.of .nat 0)).putCell payload (.of .bf16 (some 37))).putCell
    Overlap.counter (.of .nat 0)).putCell ready (.of .nat 0)
private def initialMachine : Machine := ⟨memory,[],[]⟩
private def first (who : Bool) := K19Repair.afterAdd (launch writer) initialMachine who
private def second (who : Bool) := K19Repair.afterAdd (launch writer) (first who) (!who)
private def released (who : Bool) := writer.put (second who).mem ready (.of .nat 1)

/-- For either K19 writer order, the actual physical memory after the two RMWs
and ready SET starts the seven-step local handoff. Its final CE segment reads
the selected BF16 source word (37). Initially the typed ready wait is blocked. -/
theorem either_order (who : Bool) :
    (¬ ∃ m ps v, Fire (launch writer) initialMachine ⟨waiter,acquire,.noValue⟩ m ps v) ∧
    Fire (launch writer) initialMachine (K19Repair.rmw who) (first who).mem [] (some (.of .nat 0)) ∧
    Fire (launch writer) (first who) (K19Repair.rmw (!who)) (second who).mem [] (some (.of .nat 1)) ∧
    Fire (launch writer) (second who) (K19Repair.signal (!who)) (released who) [] none ∧
    ∃ cs f, cs.length = 7 ∧ Run (launch writer) ((launch writer).initial (released who)) cs f ∧
      f.history[1]? = some (.issued waiter ⟨waiter,acquire,.noValue⟩) ∧
      f.history[5]? = some (.issued engine ⟨engine,book.acquire,.noValue⟩) ∧
      f.history[6]? = some (.segment engine {payload} ∅) ∧ f.mem.cell payload = .of .bf16 (some 37) ∧
      (Assumption.same_rank_current_stream_order use_ → HB (launch writer) f.history payload 1 6) := by
  have rc : ready ≠ Overlap.counter := by decide
  have mc : privateWord ≠ Overlap.counter := by decide
  have mr : privateWord ≠ ready := by decide
  have md : privateWord ≠ payload := by decide
  have pc : payload ≠ Overlap.counter := by decide
  have pr : payload ≠ ready := by decide
  have z : initialMachine.mem.cell Overlap.counter = .of .nat 0 := by
    simp only [initialMachine,memory,DistState.cell_putCell_ne _ (Ne.symm rc),DistState.cell_putCell]
  obtain ⟨a,b,c,_,_,_,one⟩ := K19Repair.physical_two (launch writer) initialMachine who z
  have keep {p : Addr} (notReady : p ≠ ready) (notCounter : p ≠ Overlap.counter) :
      (released who).cell p = memory.cell p := by
    simp only [released,second,first,K19Repair.afterAdd,launch,writer,FetchAddObservation.putCellWrites,
      initialMachine,DistState.cell_putCell_ne _ notReady,DistState.cell_putCell_ne _ notCounter]
  have zeroMarker : ((released who).cell privateWord).readAs .nat = some 0 := by
    rw [keep mr mc]; simp only [memory,DistState.cell_putCell_ne _ mr,DistState.cell_putCell_ne _ mc,
      DistState.cell_putCell_ne _ md,DistState.cell_putCell]; rfl
  have nonzero : (released who).cell payload = .of .bf16 (some 37) := by
    rw [keep pr pc]; simp only [memory,DistState.cell_putCell_ne _ pr,DistState.cell_putCell_ne _ pc,DistState.cell_putCell]
  obtain ⟨cs,f,len,steps,w,_,ce,access,data,hb⟩ := committed writer (released who) zeroMarker (by
    change ((released who).cell ready).readAs .nat = some 1; change (released who).cell ready = .of .nat 1 at one; rw [one];rfl)
  refine ⟨zero_blocks _ _ ?_,a,b,c,cs,f,len,steps,w,ce,access,data.trans nonzero,hb⟩
  simp only [initialMachine,memory,DistState.cell_putCell];rfl

#axiomsClean either_order
#print_trust_assumptions either_order
end
end VeriTile.Tests.T08MeshHandoff
