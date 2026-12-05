import bench.dist.tutorials.T03.Proofs.Publication

namespace VeriTile.Bench.T03
open VeriTile.Triton VeriTile.Dist Publication

/-- On the real PE0→PE1 K3 two-byte sender/receiver communication projection,
the original source acquire returns and both receiver cells equal the signed
S7 allgather rows. The other peers and the K4 forwarding schedule are separate. -/
theorem first_chunk (w : CellWrites) (s : DistState) (x : Fin 4 → Fin 2 → Byte)
    (inputs : Inputs x s) (zero : (s.cell (signalAt 1 0)).readAs .nat = some 0) :
    ∃ pre f, Run (launch Bool.true w) ((launch Bool.true w).initial s) [.agent sender,.agent sender] pre ∧
      Run (launch Bool.true w) pre [.delivery 1,.agent receiver,.agent receiver] f ∧
      f.history.getLast? = some (.issued receiver poll) ∧
      ∀ i : Fin 2, ((f.mem.cell (byteAt 1 i)).readAs .int).map (fun z => (z : ℝ)) =
        some (allGather (tensor x) 1 (finProdFinEquiv ((0 : Fin 4),i),())) := by
  obtain ⟨pre,f,before,_,after_,observed,_,a,b⟩ := ordered_publication w s zero
  refine ⟨pre,f,before,after_,observed,?_⟩
  intro i
  have src : s.cell (byteAt 0 i) = byteCell (x 0 i) := by simpa using inputs 0 i
  have same : f.mem.cell (byteAt 1 i) = s.cell (byteAt 0 i) := by
    fin_cases i <;> assumption
  rw [same,src,allGather_apply]
  rfl

#axiomsClean first_chunk
#print_trust_assumptions first_chunk
end VeriTile.Bench.T03
