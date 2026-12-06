import bench.dist.tutorials.T07.Proofs.Routing
import bench.dist.tutorials.T07.Proofs.Publication
import VeriTile.Staging.Dist.ProtocolSpec
namespace VeriTile.Tests.T07DirectReturn
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Bench.T07
open Publication
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 2000000
abbrev body := Geometry.sourceBody Bool.true 768 256 1 0 6 128 256 64 8 132 1 2 (by decide)
abbrev sourceRow := Geometry.sourceSwizzle body (Geometry.rowEntry 6 2 0 2 6 1)
abbrev sourceInterval := Geometry.sourceInterval body (Geometry.intervalEntry 6 128 2 0)
abbrev selected (i : Fin 2) := Routing.sourcePeer wrBody (registers 6 2 128 2 i) = some 0

/-- Instantiate the general wait-coverage proof at PE0's actual tile ID 2.
Its first row is 256 and belongs to the only rank in the wait interval, PE2. -/
theorem selected_for_tile : sourceRow = some 2 ∧ sourceInterval = some (256,2,2) ∧
    ∃! i : Fin 2, selected i := by
  obtain ⟨p,g⟩ := Routing.producer_for_wait (n:=3) (l:=2) (rows:=128) (bm:=128) 0 (by decide) 256 1 256 64 8 132 1 0 (by decide)
  let tile : Fin (Geometry.cdiv (3*2*128) 128) := ⟨2,by decide⟩
  obtain ⟨sw,iv,covered⟩ := g tile
  have actual : sourceRow = some 2 := by
    calc sourceRow = some (Geometry.swizzle 6 2 128 128 0 2 : Int) :=
           Geometry.source_row Bool.true 6 2 128 128 0 256 1 256 64 8 132 1 2 (by decide)
         _ = _ := by decide
  have eq : (p tile).val = 2 := by
    have same : (some ((p tile).val : Int)) = some 2 := sw.symm.trans actual
    exact_mod_cast Option.some.inj same
  rw [eq] at iv covered
  have ⟨_,_,u⟩ := covered 256 (by decide) (by decide) (by decide) (by decide) (by decide)
  refine ⟨actual,?_,u⟩
  convert iv using 3

/-- The other launched CTA sends to PE4. It cannot satisfy the PE0 route. -/
theorem other_pid : ¬ selected 0 ∧
    emitted 6 2 128 2 0 Bool.true = some [⟨lane 2 0,.initiate (packet 2 4 128),.noValue⟩] := by
  constructor
  · rw [selected,Routing.source_peer (by decide)]; decide
  · rfl'

/-- The PID obtained from `producer_for_wait` is the issuing actor of the
actual packet in this six-PE run. PE0's complete K17 program parks first,
then PE2’s blocking put snapshots all 128 FP16 donor words. Delivery sets
ready[2] to one and enables K17's EQ1 continuation. The other K18 PID targets PE4. -/
theorem direct_return (w : CellWrites) :
    sourceRow = some 2 ∧ sourceInterval = some (256,2,2) ∧
    ∃ i : Fin 2, (∀ j : Fin 2, selected j ↔ j = i) ∧
      emitted 6 2 128 2 i Bool.true = some [⟨lane 2 i,.initiate transfer_,.noValue⟩] ∧
      ∃ f, Run (DirectGrid.stage .threeNodes w)
        ((DirectGrid.stage .threeNodes w).initial (DirectGrid.base .threeNodes))
        [.agent R,.agent (lane 2 i),.agent (lane 2 i),.delivery 2,.agent R] f ∧
        f.history = [.segment R ∅ ∅,.segment (lane 2 i) ∅ ∅,
          .issued (lane 2 i) ⟨lane 2 i,.initiate transfer_,.noValue⟩,
          .delivered (lane 2 i) transfer_ 2,.issued R wait_] ∧
        (f.mem.cell sig).readAs .nat = some 1 ∧
        (f.mem.cell (buffer 0 256)).readAs .fp16 = some (some 9) ∧
        HB (DirectGrid.stage .threeNodes w) f.history (buffer 0 256) 3 4 ∧
        ∃ rest, f.pc R = some (.ready (DirectGrid.ReaderCut.resumed .threeNodes rest 1)) ∧
          Concurrent.readiness (DirectGrid.ReaderCut.resumed .threeNodes rest 1)
            (DirectGrid.ReaderCut.innerStop .threeNodes).p.state = some Bool.true := by
  obtain ⟨row,interval,i,hit,only⟩ := selected_for_tile
  have correct : selected 1 := by rw [selected,Routing.source_peer (by decide)]; rfl
  have eq : i = 1 := (only 1 correct).symm
  subst i
  refine ⟨row,interval,1,fun j => ⟨only j,fun hj => hj ▸ correct⟩,?_,?_⟩
  · rfl'
  · obtain ⟨f,run,hist,word,copied,_,continued⟩ := DirectGrid.source_handoff .threeNodes w
    refine ⟨f,run,hist,?_,?_,(copied 0).2,continued⟩
    · rw [word]; rfl
    · rw [show f.mem.cell (buffer 0 256) = (DirectGrid.base .threeNodes).cell (buffer 2 256) from (copied 0).1]
      rfl

/-- The ordinary physical writer executes the model. The pending prefix still
has the old payload and zero ready word; at that point no acquire can fire. -/
theorem pending_wait : ∃ s,
    Run (DirectGrid.stage .threeNodes Protocol.Examples.writes)
      ((DirectGrid.stage .threeNodes Protocol.Examples.writes).initial (DirectGrid.base .threeNodes))
      [.agent R,.agent (lane 2 1),.agent (lane 2 1)] s ∧
    (s.mem.cell (buffer 0 256)).readAs .fp16 = some (some 7) ∧
    (s.mem.cell sig).readAs .nat = some 0 ∧
    ¬ ∃ m pending v, Fire (DirectGrid.stage .threeNodes Protocol.Examples.writes)
      s.toMachine wait_ m pending v := DirectGrid.before_delivery .threeNodes Protocol.Examples.writes

abbrev physical_return := direct_return Protocol.Examples.writes

#axiomsClean physical_return
#axiomsClean pending_wait
#axiomsClean direct_return
#print_trust_assumptions direct_return
#axiomsClean selected_for_tile
#axiomsClean other_pid
end
end VeriTile.Tests.T07DirectReturn
