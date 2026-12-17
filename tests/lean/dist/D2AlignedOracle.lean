import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedUniversal
import tests.lean.dist.D2AlignedPhase

/-! D2 #1530. Change a key unused by the launch and keep a real
execution. Changing the first indexed broadcast violates the premise. -/

namespace VeriTile.Tests.D2AlignedOracle
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedBatch OffsetLayout AlignedOracle AlignedRows
open AlignedExec (site)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.D2AlignedPhase (x ones fixture example_domain)

set_option maxRecDepth 16000
set_option maxHeartbeats 2000000

private def alt : AlignedLaunch.Shuffle
  | .up, s, t, j => if j = 0 then 73 else (oracle Bool.false x 5).shuffle .up s t j
  | .index, s, t, j => (oracle Bool.false x 5).shuffle .index s t j

private theorem distinct_answers :
    alt .up 0 0 0 ≠ (oracle Bool.false x 5).shuffle .up 0 0 0 := by decide

private theorem alt_keys : Keys Bool.false 5 x alt := by
  have canonical := canonical_keys Bool.false 5 x
  constructor
  · intro w j hj bound l
    simpa only [withShuffle,alt,↓reduceIte,show 1 + j ≠ 0 by omega] using canonical.first w j hj bound l
  · intro j hj bound l
    simpa only [withShuffle,alt,↓reduceIte,show 6 + j ≠ 0 by omega] using canonical.totals j hj bound l
  · have rows_eq (n : Nat) : rows 5 (withShuffle alt) (site Bool.false) 11 (raw x) n =
        rows 5 (oracle Bool.false x 5) (site Bool.false) 11 (raw x) n := by
      induction n with
      | zero => rfl
      | succ n ih => rw [rows,rows,ih]; rfl
    intro k
    rw [rows_eq]
    exact canonical.adjust k

theorem other_answers :
    let p : Route := ⟨17,32,Bool.true⟩
    let l := AlignedLaunch.launch 32 alt putCellWrites 5
    ∃ cs s ds u es f, Run l (l.initial fixture) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      ∀ k < 544, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec 5 (fun _ _ => 1) 0 k : Int) := by
  obtain ⟨h,mc,_,init⟩ := example_domain
  have head : AlignedBounds.Headroom 5 17 ones := by unfold AlignedBounds.Headroom; decide
  exact offsets_with_shuffle (by decide : 1 < 5) ⟨17,32,Bool.true⟩ (fun _ _ => 1) 0
    alt alt_keys putCellWrites h rfl mc head init

private def sentinel : DistState :=
  { fixture with cell := fun q =>
      if q.region = "out" then .of .int 1 else .of .int (-7) }

/-- The first offset of the second row is untouched through both waits,
then written. Check both first out-of-range cells and the same offset
on the other rank in the very same noncanonical execution. -/
theorem preserved_guards :
    let l := AlignedLaunch.launch 32 alt putCellWrites 5
    ∃ cs s ds u es f, Run l (l.initial sentinel) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      s.mem.cell ⟨.global 0,"loc",17⟩ = .of .int (-7) ∧
      u.mem.cell ⟨.global 0,"loc",17⟩ = .of .int (-7) ∧
      f.mem.cell ⟨.global 0,"loc",17⟩ = .of .int 20 ∧
      f.mem.cell ⟨.global 0,"loc",544⟩ = .of .int (-7) ∧
      f.mem.cell ⟨.global 0,"psum",32⟩ = .of .int (-7) ∧
      f.mem.cell ⟨.global 1,"loc",17⟩ = .of .int (-7) := by
  obtain ⟨h,mc,_,_⟩ := example_domain
  have init : Entry 17 x sentinel := by
    refine ⟨rfl,?_,fun _ _ => rfl⟩
    intro w i hi
    unfold x
    rw [if_pos hi]
    rfl
  have head : AlignedBounds.Headroom 5 17 ones := by unfold AlignedBounds.Headroom; decide
  obtain ⟨cs,s,ds,u,es,f,frame,a,one,b,two,c,done,stored⟩ :=
    offsets_with_shuffle_framed (by decide : 1 < 5) ⟨17,32,Bool.true⟩ (fun _ _ => 1) 0
      alt alt_keys putCellWrites h rfl mc head init
  refine ⟨cs,s,ds,u,es,f,a,one,b,two,c,done,?_,?_,stored 17 (by decide),?_,?_,?_⟩
  · exact frame.first ⟨.global 0,"loc",17⟩ (by intro i; simp [slotAddr])
  · exact frame.second ⟨.global 0,"loc",17⟩ (by intro i; simp [slotAddr])
  · exact frame.last ⟨.global 0,"loc",544⟩ (by intro i; simp [slotAddr]) (by
      intro k hk
      change k < 544 at hk
      simp [show 544 ≠ k by omega])
  · exact frame.last ⟨.global 0,"psum",32⟩ (by intro i; simp [slotAddr,show 32 ≠ i.val by omega])
      (by intros; simp)
  · exact frame.last ⟨.global 1,"loc",17⟩ (by intro i; simp [slotAddr]) (by intros; simp)

private def wrong : AlignedLaunch.Shuffle
  | .index, s, t, 11 => (oracle Bool.false x 5).shuffle .index s t 11 + 1
  | k, s, t, j => (oracle Bool.false x 5).shuffle k s t j

theorem wrong_source : ¬ Keys Bool.false 5 x wrong := by
  intro bad
  obtain ⟨h,mc,_,_⟩ := example_domain
  have head : AlignedBounds.Headroom 5 17 ones := by unfold AlignedBounds.Headroom; decide
  have bounds := (second_bounds (by decide : 1 < 5) h mc head).2.2.1.range 0 (by decide)
  have fits : ∀ l, ScanI32.FitsI32 (raw x l) := by rw [raw_eq h mc]; exact bounds
  have result := bad.adjust 0 fits 0
  change (oracle Bool.false x 5).shuffle .index (site Bool.false) 0 11 + 1 = raw x 0 at result
  have correct := (canonical_keys Bool.false 5 x).adjust 0 fits 0
  change (oracle Bool.false x 5).shuffle .index (site Bool.false) 0 11 = raw x 0 at correct
  omega

#axiomsClean distinct_answers
/--
info: Trust assumptions used by distinct_answers:
  none
-/
#guard_msgs in
#print_trust_assumptions distinct_answers

#axiomsClean alt_keys
/--
info: Trust assumptions used by alt_keys:
  none
-/
#guard_msgs in
#print_trust_assumptions alt_keys

#axiomsClean other_answers
/--
info: Trust assumptions used by other_answers:
  none
-/
#guard_msgs in
#print_trust_assumptions other_answers

#axiomsClean preserved_guards
/--
info: Trust assumptions used by preserved_guards:
  none
-/
#guard_msgs in
#print_trust_assumptions preserved_guards

#axiomsClean wrong_source
/--
info: Trust assumptions used by wrong_source:
  none
-/
#guard_msgs in
#print_trust_assumptions wrong_source

end VeriTile.Tests.D2AlignedOracle
