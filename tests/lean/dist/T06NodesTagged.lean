import tests.lean.dist.T06Nodes

/-! The rank tag and the offset both survive the three-way sum. Check
the ends of one shard and a different rank in the same completed run. -/
namespace VeriTile.Tests.T06Nodes
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06 VeriTile.Bench.T06.Nodes VeriTile.Bench.T06.Nodes.Grid
open VeriTile.Bench.T06.ShardReaders (offset)
open VeriTile.Bench.T05.BF16 (Word)
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section
variable {L : Nat}

private def tagged (L : Nat) : DistState where
  numRanks := 3*L
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" then .of .nat 0
    else if p.region = "rs_per_node" ∨ p.region = "p2p" then
      match p.space with
      | .global r => bf16Payload (word (10*r + p.offset + 1))
      | _ => bf16Payload (word 0)
    else bf16Payload (word 0)

private def tags (r : Fin (3*L)) (n : Fin 3) (j : Fin (2*3)) : Word :=
  word (10*(rankAt n (localRank r)).val + ((node r).val*6 + j.val) + 1)

private theorem tagged_valid (L : Nat) :
    ValidInit 2 3 (tagged L) (tags (L := L)) where
  fresh _ := rfl
  srcAt r i j := by
    unfold tags
    rw [peer_localRank, rankAt_node_localRank, peer_node]
    exact read_written_word _
  ownAt r j := by
    unfold tags
    rw [rankAt_node_localRank]
    exact read_written_word _

private def Samples (L : Nat) (r q : Fin (3*L)) (first last other : Rat) : Prop :=
  let l := launch 3 L Bool.false 2 3 putCellWrites
  ∃ cs f, Run l (l.initial (tagged L)) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
    let get := fun (k : Fin (3*L)) (u : Coordinate 2 3) =>
      (readBF16 (f.mem.cell (Readers.output k (offset u)))).bind FP.Value.toRat?
    get r (0,0) = some first ∧ get r (1,2) = some last ∧ get q (0,0) = some other

set_option maxRecDepth 18000 in
set_option maxHeartbeats 2400000 in
theorem tagged_readback :
    Samples 1 1 2 51 66 69 ∧ Samples 2 3 2 111 126 81 := by
  constructor
  · obtain ⟨impl, _, cs, f, run, done, drf⟩ :=
      whole_grid_implements_all (tma := Bool.false) (w := putCellWrites) (tagged_valid 1)
    have out := (impl.2 cs f run done).1
    refine ⟨cs,f,run,done,drf,?_⟩
    dsimp only
    rw [out, out, out]
    decide +kernel
  · obtain ⟨impl, _, cs, f, run, done, drf⟩ :=
      whole_grid_implements_all (tma := Bool.false) (w := putCellWrites) (tagged_valid 2)
    have out := (impl.2 cs f run done).1
    refine ⟨cs,f,run,done,drf,?_⟩
    dsimp only
    rw [out, out, out]
    decide +kernel

end

#axiomsClean tagged_valid
/--
info: Trust assumptions used by tagged_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions tagged_valid

#axiomsClean tagged_readback
/--
info: Trust assumptions used by tagged_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions tagged_readback

end VeriTile.Tests.T06Nodes
