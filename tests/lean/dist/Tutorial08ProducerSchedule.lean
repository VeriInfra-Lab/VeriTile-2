import bench.dist.tutorials.T08.Proofs.MeshPublication
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T08ProducerSchedule
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T08 K19Repair PublicationFootprint
noncomputable section

def tiles : Bool → Tile .bf16 [128,256] := fun second => ⟨fun _ => if second then some 41 else some 37⟩
private def w := FetchAddObservation.putCellWrites
private def initialCell (p : Addr) : MemCell :=
  if p.region = "c" then (.of .bf16 (some 19)) else (.of .nat 0)
private def memory : DistState := {DistState.single default with numRanks := 2, cell := initialCell}

theorem tile_bounds (σ : DistState) (which : Bool) :
    let m := atStoreCut σ tiles
    (∃ t, (storeSegment which).run m = some t) ∧
    payload which ∈ (storeSegment which).writes m ∧
    payload (!which) ∉ (storeSegment which).writes m ∧
    Overlap.dataCell (127*512 + (column which + 255)) ∈ (storeSegment which).writes m := by
  let h := (cut_locals σ tiles which).1
  exact ⟨runs h _ (cut_locals σ tiles which).2,representative h,other_absent h,
    (writes_iff h).2 ⟨127,255,rfl⟩⟩

/-- The real descriptor stores replace two physical BF16 sentinels in either
arrival order. The later local CE proxy declares C[0] in its read footprint
after its waits have actually fired. No peer write is modeled by this proxy. -/
theorem both_orders (q : Bool) :
    let start := atStoreCut memory tiles
    start.cell (payload Bool.false) = .of .bf16 (some 19) ∧
    start.cell (payload Bool.true) = .of .bf16 (some 19) ∧
    ∃ cs f ds g, cs.length = 6 ∧
      Run (Scheduled.launch storeSegment w) ((Scheduled.launch storeSegment w).initial start) cs f ∧
      HB (Scheduled.launch storeSegment w) f.history (payload q) 0 5 ∧
      HB (Scheduled.launch storeSegment w) f.history (payload (!q)) 2 5 ∧
      f.mem.cell (payload Bool.false) = .of .bf16 (some 37) ∧
      f.mem.cell (payload Bool.true) = .of .bf16 (some 41) ∧
      ds.length = 7 ∧ Run (MeshHandoff.launch w) ((MeshHandoff.launch w).initial f.mem) ds g ∧
      g.history[1]? = some (.issued MeshHandoff.waiter ⟨MeshHandoff.waiter,MeshHandoff.acquire,.noValue⟩) ∧
      g.history[5]? = some (.issued MeshHandoff.engine ⟨MeshHandoff.engine,MeshHandoff.book.acquire,.noValue⟩) ∧
      g.history[6]? = some (.segment MeshHandoff.engine {MeshHandoff.payload} ∅) ∧
      g.mem.cell MeshHandoff.payload = .of .bf16 (some 37) := by
  obtain ⟨cs,f,ds,g,len,run,_,ha,_,hb,dl,dr,acq,eng,read,vs,ce,_⟩ :=
    MeshPublication.scheduled_handoff w q memory tiles rfl rfl
  exact ⟨rfl,rfl,cs,f,ds,g,len,run,ha,hb,vs Bool.false,vs Bool.true,dl,dr,acq,eng,read,ce⟩

#axiomsClean both_orders
#axiomsClean tile_bounds
#print_trust_assumptions both_orders
end
end VeriTile.Tests.T08ProducerSchedule
