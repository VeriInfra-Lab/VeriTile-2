import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedComplete

/-! #1530. Universal shuffle parameter for the aligned D2 execution.
The launch supplies laneid directly and looks up only shuffle values. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile.Dist VeriTile.Triton
open OffsetLayout AlignedOracle

/-- The same arbitrary function supplies both up-shuffle loops and
the 32 indexed shuffles. Its unused answers are unconstrained. The run
starts after exchange. One schedule witnesses both waits, completion,
the offsets and the memory frame relative to the post-exchange state. -/
theorem offsets_with_shuffle_framed {A : Nat} (ha : 1 < A) (p : Route)
    (input : Nat → Nat → Nat) (d : Nat) {m : DistState} {x : Input}
    (sh : AlignedLaunch.Shuffle) (keys : Keys Bool.false A x sh)
    (cells : CellWrites) (h : Domain p.M x)
    (hn : p.nsplits = 32 * p.M) (mc : Represents p.M (p.outSplits input d) x)
    (head : AlignedBounds.Headroom A p.M (p.outSplits input d)) (init : Entry p.M x m) :
    let l := AlignedLaunch.launch 32 sh cells A
    ∃ cs s ds u es f, ScanFrame p.nsplits m s u f ∧
      Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      ∀ k < p.nsplits, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec A input d k : Int) := by
  exact complete_offsets_with_waits_framed (reading := ⟨sh,keys⟩) ha p input d cells h hn mc head init

theorem offsets_with_shuffle {A : Nat} (ha : 1 < A) (p : Route)
    (input : Nat → Nat → Nat) (d : Nat) {m : DistState} {x : Input}
    (sh : AlignedLaunch.Shuffle) (keys : Keys Bool.false A x sh)
    (cells : CellWrites) (h : Domain p.M x)
    (hn : p.nsplits = 32 * p.M) (mc : Represents p.M (p.outSplits input d) x)
    (head : AlignedBounds.Headroom A p.M (p.outSplits input d)) (init : Entry p.M x m) :
    let l := AlignedLaunch.launch 32 sh cells A
    ∃ cs s ds u es f, Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      ∀ k < p.nsplits, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec A input d k : Int) := by
  exact complete_offsets_with_waits (reading := ⟨sh,keys⟩) ha p input d cells h hn mc head init

#axiomsClean offsets_with_shuffle_framed
/--
info: Trust assumptions used by offsets_with_shuffle_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions offsets_with_shuffle_framed

#axiomsClean offsets_with_shuffle
/--
info: Trust assumptions used by offsets_with_shuffle:
  none
-/
#guard_msgs in
#print_trust_assumptions offsets_with_shuffle

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
