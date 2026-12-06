import bench.dist.tutorials.T06.Proofs.Shard
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06Shard
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06.Shard
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def seed : DistState :=
  { DistState.single default with numRanks := 4, cell := fun p =>
      match p.space with
      | .global 1 => if p.region.name = "rs_per_node" then .of .nat (0x3f80 + p.offset) else .of .nat 654
      | _ => .of .nat 654 }

/-- Six distinct BF16 encodings traverse PE1 to PE3. Read every physical
word, the first adjacent word, and the old peer before delivery on this run. -/
theorem six_words :
    ∃ mid final, Run (launch putCellWrites 1 6) ((launch putCellWrites 1 6).initial seed)
      [.agent (sender 1),.agent (sender 1)] mid ∧
      step (launch putCellWrites 1 6) mid (.delivery 1) final ∧
      (∀ j : Fin 6, (mid.mem.cell ⟨.global 3,"p2p",j⟩).readAs .nat = some 654 ∧
        (final.mem.cell ⟨.global 3,"p2p",j⟩).readAs .nat = some (0x3f86 + j.val)) ∧
      (final.mem.cell ⟨.global 3,"p2p",6⟩).readAs .nat = some 654 := by
  obtain ⟨mid,final,ran,old,delivery,words,frame,_⟩ := run_cells putCellWrites seed 1 6
  refine ⟨mid,final,ran,delivery,?_,?_⟩
  · intro j
    rw [old]; constructor
    · rfl
    · have addr : (⟨.global 3,"p2p",j⟩ : Addr) = dest 1 6 j := by fin_cases j <;> rfl
      rw [addr,words]; fin_cases j <;> rfl
  · rw [frame _ (by intro j; fin_cases j <;> decide)]; rfl

example (r : Fin 4) : sourceCut r 2 3 = some (some (.initiate (packet r 6))) :=
  (emitted r).1
example : elements 6 (source 1 6 0) none 13 = none ∧
    elements 6 (source 1 6 0) none 14 = none := by decide
#axiomsClean six_words
#print_trust_assumptions six_words
end VeriTile.Tests.T06Shard
