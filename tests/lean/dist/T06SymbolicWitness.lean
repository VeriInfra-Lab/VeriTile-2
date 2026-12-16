import tests.lean.dist.T06SymbolicGrid

/-! Closed K12–K14 clients on two nodes with two and three ranks per node.
K14 also reads a tagged fixture, where swapping local ranks on the peer node
or changing the offset changes the expected sum. -/
namespace VeriTile.Tests.SymbolicT06
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06 (bf16Payload readBF16 read_written_word)
open VeriTile.Bench.T06.Symbolic
open VeriTile.Bench.T06.Symbolic.Grid
open VeriTile.Bench.T06.ShardReaders (offset index)
open VeriTile.Bench.T05.BF16 (Word addWords)
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private finite local_exact node_exact from tests.lean.dist.T06SymbolicGrid

noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 800000
variable {L : Nat}

/-- K12 emission in opposite directions, rank 1 to 3 and rank 4 to 1. -/
theorem emitted_both :
    sourceCut (L := 2) 1 2 2 = some (some (.initiate (T06Put.k12 1 4 2 0 4))) ∧
    sourceCut (L := 3) 4 2 3 = some (some (.initiate (T06Put.k12 4 6 3 0 6))) := by
  constructor <;> rw [emitted_general, packet_eq_k12] <;> rfl

/-- Keep source and local tags distinct. The packed offset includes the slice. -/
def tagged (L : Nat) : DistState where
  numRanks := 2*L
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" then .of .nat 0
    else match p.space with
    | .global r =>
      if p.region = "rs_per_node" then bf16Payload (word (20*r + p.offset + 1))
      else if p.region = "p2p" then bf16Payload (word (2*r + p.offset + 1))
      else bf16Payload (word 0)
    | _ => bf16Payload (word 0)

def sent (r : Fin (2*L)) (j : Fin (2*3)) : Word :=
  word (20*r.val + ((other (node r)).val*(2*3) + j.val) + 1)

def kept (r : Fin (2*L)) (j : Fin (2*3)) : Word :=
  word (2*r.val + ((node r).val*(2*3) + j.val) + 1)

private theorem tagged_valid (L : Nat) :
    ValidInit (L := L) 2 3 (tagged L) sent kept where
  fresh _ := rfl
  srcAt r j := by
    change readBF16 (bf16Payload (word (20*r.val + ((other (node r)).val*(2*3) + j.val) + 1))) = _
    exact read_written_word _
  ownAt r j := by
    change readBF16 (bf16Payload (word (2*r.val + ((node r).val*(2*3) + j.val) + 1))) = _
    exact read_written_word _

def Readback (L : Nat) (s : DistState) (src own : Fin (2*L) → Fin (2*3) → Word) : Prop :=
  let l := launch L Bool.false 2 3 putCellWrites
  ∃ cs f, Run l (l.initial s) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
    ∀ (r : Fin (2*L)) (u : Coordinate 2 3),
      readBF16 (f.mem.cell (Readers.output r (offset u))) =
        some (addWords [src (peer r) (index u), own r (index u)])

private theorem readback {s src own} (valid : ValidInit (L := L) 2 3 s src own) :
    Readback L s src own := by
  obtain ⟨impl, _, cs, f, run, done, drf⟩ :=
    whole_grid_implements_all (tma := Bool.false) (w := putCellWrites) valid
  exact ⟨cs, f, run, done, drf, (impl.2 cs f run done).1⟩

/-- Check two ranks on the same node and both ends of one rank's shard
in the very same K14 run. -/
def Samples (L : Nat) (r q : Fin (2*L)) (first last adjacent : Rat) : Prop :=
  let l := launch L Bool.false 2 3 putCellWrites
  ∃ cs f, Run l (l.initial (tagged L)) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
    let atCell := fun (k : Fin (2*L)) (u : Coordinate 2 3) =>
      (readBF16 (f.mem.cell (Readers.output k (offset u)))).bind Triton.FP.Value.toRat?
    atCell r (0,0) = some first ∧ atCell r (1,2) = some last ∧ atCell q (0,0) = some adjacent

theorem implements_all_both :
    Readback 2 (initial 2) (slice 2 6) (slice 2 6) ∧
    Readback 3 (initial 3) (slice 3 6) (slice 3 6) ∧
    Samples 2 3 2 40 50 18 ∧ Samples 3 1 0 84 94 62 := by
  refine ⟨readback (initial_valid 2 2 3), readback (initial_valid 3 2 3), ?_, ?_⟩
  · obtain ⟨cs,f,run,done,drf,out⟩ := readback (tagged_valid 2)
    refine ⟨cs,f,run,done,drf,?_⟩
    dsimp only
    rw [out, out, out]
    decide +kernel
  · obtain ⟨cs,f,run,done,drf,out⟩ := readback (tagged_valid 3)
    refine ⟨cs,f,run,done,drf,?_⟩
    dsimp only
    rw [out, out, out]
    decide +kernel

def S7Readback (L : Nat) : Prop :=
  let l := launch L Bool.true 257 65 putCellWrites
  ∃ cs f, Run l (l.initial (initial L)) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
    ∀ r u, observation f r u = some (reference (value L 257 65) r u)

private theorem s7_readback (size : L = 2 ∨ L = 3) : S7Readback L := by
  obtain ⟨impl, _, cs, f, run, done, drf⟩ :=
    whole_grid_implements_s7 (tma := Bool.true) (w := putCellWrites)
      (input L 257 65) (value L 257 65) finite (local_exact size) (node_exact size) (composed size)
  exact ⟨cs, f, run, done, drf, (impl.2 cs f run done).1⟩

/-- Every coordinate in each completed K13 witness matches the S7 reference,
starting from the concrete K10 postcondition memories. -/
theorem implements_s7_both : S7Readback 2 ∧ S7Readback 3 :=
  ⟨s7_readback (.inl rfl), s7_readback (.inr rfl)⟩

end

#axiomsClean emitted_both
/--
info: Trust assumptions used by emitted_both:
  none
-/
#guard_msgs in
#print_trust_assumptions emitted_both

#axiomsClean tagged_valid
/--
info: Trust assumptions used by tagged_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions tagged_valid

#axiomsClean readback
/--
info: Trust assumptions used by readback:
  none
-/
#guard_msgs in
#print_trust_assumptions readback

#axiomsClean implements_all_both
/--
info: Trust assumptions used by implements_all_both:
  none
-/
#guard_msgs in
#print_trust_assumptions implements_all_both

#axiomsClean s7_readback
/--
info: Trust assumptions used by s7_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions s7_readback

#axiomsClean implements_s7_both
/--
info: Trust assumptions used by implements_s7_both:
  none
-/
#guard_msgs in
#print_trust_assumptions implements_s7_both

end VeriTile.Tests.SymbolicT06
