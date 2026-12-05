import bench.dist.tutorials.T07.Proofs.Publication
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Read back both ends of one complete FP16 payload and the untouched neighbor
through the same two-CTA run of the repaired K17 and shared K18 quotation. -/
namespace VeriTile.Tests.T07Publication
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T07.Publication

theorem peer_data_and_acquire (w : CellWrites) : ∃ f,
    Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W,.delivery 2,.agent R] f ∧
    (f.mem.cell (ready 0 2)).readAs .nat = some 1 ∧
    (f.mem.cell (buffer 0 256)).readAs .fp16 = some (some 9) ∧
    (f.mem.cell (buffer 0 383)).readAs .fp16 = some (some 11) ∧
    (f.mem.cell (buffer 0 384)).readAs .fp16 = some (some 7) ∧
    HB (stage w) f.history (buffer 0 383) 3 4 := by
  obtain ⟨f,run,_,ready_,words,frame,_⟩ := source_handoff w
  refine ⟨f,run,by rw [ready_]; rfl,?_,?_,by rw [frame]; rfl,(words 127).2⟩
  · rw [show f.mem.cell (buffer 0 256) = base.cell (buffer 2 256) from (words 0).1]; rfl
  · rw [show f.mem.cell (buffer 0 383) = base.cell (buffer 2 383) from (words 127).1]; rfl

example : emitted 6 2 2 3 1 Bool.true =
    some [⟨lane 3 1,.initiate (packet 3 1 2),.noValue⟩] := source_grid.2.1
example : emitted 4 2 2 2 0 Bool.false = none := source_grid.2.2.2
/-- The signed public kernel entry still rejects the acquire immediately after
the put is enqueued. The destination lane and the signal have their old values. -/
example (w : CellWrites) : ∃ s,
    Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W] s ∧
    (s.mem.cell (buffer 0 256)).readAs .fp16 = some (some 7) ∧
    (s.mem.cell sig).readAs .nat = some 0 ∧
    ¬ ∃ m q v, Fire (stage w) s.toMachine wait_ m q v := before_delivery w

#axiomsClean peer_data_and_acquire
#print_trust_assumptions peer_data_and_acquire
end VeriTile.Tests.T07Publication
