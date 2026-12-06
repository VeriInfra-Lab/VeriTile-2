import bench.dist.tutorials.T06.Proofs.ShardEmission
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

/-- A three-by-seven K12 shard from PE1 to PE3. The actual source quote emits
the packet whose signed delivery reads physical source offset 41. Column 20
changes on the peer, and the next address retains the independent initial fill. -/
theorem three_by_seven :
    sourceCut 1 3 7 = some (some (.initiate (packet 1 21))) ∧
    ∃ mid final, Run (launch putCellWrites 1 21) ((launch putCellWrites 1 21).initial seed)
      [.agent (sender 1),.agent (sender 1)] mid ∧
      step (launch putCellWrites 1 21) mid (.delivery 1) final ∧
      (mid.mem.cell ⟨.global 3,"p2p",20⟩).readAs .nat = some 654 ∧
      (final.mem.cell ⟨.global 3,"p2p",20⟩).readAs .nat = some 0x3fa9 ∧
      (final.mem.cell ⟨.global 3,"p2p",21⟩).readAs .nat = some 654 ∧
      (final.mem.cell ⟨.global 2,"p2p",20⟩).readAs .nat = some 654 := by
  refine ⟨emitted_general 1 3 7,?_⟩
  obtain ⟨mid,f,run,old,delivery,words,frame,_⟩ := run_cells putCellWrites seed 1 21
  refine ⟨mid,f,run,delivery,?_,?_,?_,?_⟩
  · rw [old]; rfl
  · change (f.mem.cell (dest 1 21 20)).readAs .nat = _
    rw [words ⟨20,by decide⟩]; rfl
  · rw [frame _ (by intro j h; have off := congrArg Addr.offset h; change 21 = 0+j.val at off; have lt := j.isLt; omega)]
    rfl
  · rw [frame _ (by
      intro j h
      have rank : Space.global 2 = .global 3 := congrArg Addr.space h
      exact (by decide : Space.global 2 ≠ .global 3) rank)]
    rfl

/-- A zero-row K12 source cut still emits an empty blocking transfer. Its
matching signed engine delivery clears the ticket, records delivery and
preserves every physical cell. -/
theorem zero_rows (r : Fin 4) (cols : Nat) :
    sourceCut r 0 cols = some (some (.initiate (packet r 0))) ∧
    (packet r 0).src = [] ∧ (packet r 0).dst = [] ∧
    ∃ mid final, Run (launch putCellWrites r 0) ((launch putCellWrites r 0).initial seed)
        [.agent (sender r),.agent (sender r)] mid ∧
      step (launch putCellWrites r 0) mid (.delivery 1) final ∧
      (∀ p, final.mem.cell p = seed.cell p) ∧
      final.history = mid.history ++ [.delivered (sender r) (packet r 0) 1] ∧ final.pending = [] := by
  have cut := emitted_general r 0 cols
  rw [Nat.zero_mul] at cut
  obtain ⟨mid,f,run,_,delivery,_,frame,log_,pending⟩ := run_cells putCellWrites seed r 0
  exact ⟨cut,rfl,rfl,mid,f,run,delivery,fun p => frame p (fun j => Fin.elim0 j),log_,pending⟩

#axiomsClean three_by_seven
#axiomsClean zero_rows
#print_trust_assumptions three_by_seven
#print_trust_assumptions zero_rows

end VeriTile.Tests.T06Shard
