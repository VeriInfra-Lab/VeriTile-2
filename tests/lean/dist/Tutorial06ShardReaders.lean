import bench.dist.tutorials.T06.Proofs.ShardReaders
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06ShardReaders
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open ShardReaders
set_option maxRecDepth 20000

private def word (n : Nat) := FP.round .bf16 .ieeeValue n
private def src (change : Bool) (j : Fin 6) := word (if change && j.val=1 then 8 else 2+j.val)
private def own (j : Fin 6) := word (7+j.val)
private def mem (change : Bool) : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    if p.space = .global 1 ∧ p.region = "rs_per_node" ∧ p.offset ≥ 6 ∧ p.offset-6 < 6 then
      srcCell change (p.offset-6)
    else if p.space = .global 3 ∧ p.region = "p2p" ∧ p.offset ≥ 6 then bf16Payload (word (7+(p.offset-6)))
    else bf16Payload (word 31)
where srcCell (ch : Bool) (j : Nat) := bf16Payload (word (if ch && j=1 then 8 else 2+j))

/-- A single real K12 issues and delivers six physical words from PE1 to PE3.
The selected source reader then retires and returns all six PE3 results,
including the perturbed second word, while preserving output[6]. -/
theorem two_by_three (tma ch : Bool) :
    let w := FetchAddObservation.putCellWrites
    let k := Shard.launch w 1 6
    let l := ShardReaders.launch tma 3 2 3 0 w
    ∃ m d f, Run k (k.initial (mem ch)) [.agent (Shard.sender 1),.agent (Shard.sender 1)] m ∧
      step k m (.delivery 1) d ∧ Run l (l.initial d.mem) [.agent (actor 3 0)] f ∧ Complete f ∧
      (∀ u : Coordinate 2 3, (readBF16 (f.mem.cell (output 3 (offset u)))).bind FP.Value.toRat? =
        some (if ch && offset u = 1 then 16 else (9 + 2*(offset u) : Nat))) ∧
      readBF16 (f.mem.cell (output 3 6)) = some (word 31) := by
  dsimp only
  let u : Coordinate 2 3 := (0,0)
  have id (v : Coordinate 2 3) : owner tma v = 0 := by
    rcases v with ⟨i,j⟩; cases tma <;> fin_cases i <;> fin_cases j <;> decide
  have srcAt (j : Fin 6) : readBF16 ((mem ch).cell (Shard.source (peer 3) 6 j)) = some (src ch j) := by
    fin_cases j <;> cases ch <;> apply read_written_word
  have ownAt (j : Fin 6) : readBF16 ((mem ch).cell (slot 3 (node 3) 6 j)) = some (own j) := by
    fin_cases j <;> apply read_written_word
  obtain ⟨m,d,f,start,delivered,_,_,old,run,done_,_,values,frame⟩ :=
    delivered_reader tma FetchAddObservation.putCellWrites 3 u (mem ch) (src ch) own srcAt ownAt
  rw [id u] at run values frame
  refine ⟨m,d,f,start,delivered,run,done_,?_,?_⟩
  · intro v; rw [values v (id v)]
    rcases v with ⟨i,j⟩
    fin_cases i <;> fin_cases j <;> cases ch <;> decide +kernel
  · have ext : output 3 6 ∉ writes tma 3 2 3 0 := by
      rintro ⟨v,_,ha⟩; have hv := congrArg Addr.offset ha; have lt := (index v).isLt
      change 6 = offset v at hv; change offset v < 6 at lt; omega
    rw [frame _ ext,old]
    · exact read_written_word _
    · intro _ h
      exact (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region h)

#axiomsClean two_by_three
#print_trust_assumptions two_by_three
private def tailMem : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p := bf16Payload (word (if p = slot 3 0 (257*65) (257*65-1) then 5
      else if p = slot 3 1 (257*65) (257*65-1) then 11 else 2))

/-- K13's bottom-right descriptor tile has one valid row and one valid
column. Its owner PID 3 reads the last word in each physical node slice. -/
theorem tma_tail : ∃ f, execute Bool.true 3 257 65 3 tailMem = some f ∧
    ((f.read "output" (257*65-1)).read .bf16).bind FP.Value.toRat? = some 16 := by
  let u : Coordinate 257 65 := (256,64)
  let operand (q : Fin 2) := word (if q = 0 then 5 else 11)
  have placed (q : Fin 2) : readBF16 (tailMem.cell (slot 3 q (257*65) (offset u))) = some (operand q) := by
    fin_cases q <;> apply read_written_word
  obtain ⟨f,ran,val⟩ := k13_output 3 u tailMem operand placed
  have id : owner Bool.true u = 3 := by decide +kernel
  rw [id] at ran
  refine ⟨f,ran,?_⟩
  change ((f.read "output" (offset u)).read .bf16).bind _ = _
  rw [val]
  decide +kernel

#axiomsClean tma_tail

/-- Starting the reader before K12 delivery consumes the stale remote
word 31 and returns 38. The delivered run returns 9 at this coordinate. -/
theorem before_delivery (tma : Bool) : ∃ f, execute tma 3 2 3 0 (mem Bool.false) = some f ∧
      ((f.read "output" 0).read .bf16).bind FP.Value.toRat? = some 38 := by
  let u : Coordinate 2 3 := (0,0)
  let operands (q : Fin 2) : Word := FP.round .bf16 .ieeeValue (if q=0 then 31 else 7)
  have placed (q : Fin 2) : readBF16 ((mem Bool.false).cell (slot 3 q (2*3) (offset u))) = some (operands q) := by
    fin_cases q <;> apply read_written_word
  have pid (b : Bool) : owner b u = 0 := by cases b <;> decide +kernel
  cases tma
  · obtain ⟨f,ran,val⟩ := k14_output 3 u _ operands placed
    rw [pid] at ran
    refine ⟨f,ran,?_⟩
    change ((f.read "output" (offset u)).read .bf16).bind _ = _
    rw [val]; decide +kernel
  · obtain ⟨f,ran,val⟩ := k13_output 3 u _ operands placed
    rw [pid] at ran
    refine ⟨f,ran,?_⟩
    change ((f.read "output" (offset u)).read .bf16).bind _ = _
    rw [val]; decide +kernel
#axiomsClean before_delivery
end VeriTile.Tests.T06ShardReaders

namespace VeriTile.Tests.T06FlatTail
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open private get_same get_other from bench.dist.tutorials.T05.Proofs.WordLoop
private def word (n : Int) := FP.round .bf16 .ieeeValue n

-- CTA 0 visits tile 0, then the final two live lanes of tile 16.
private def size := 16*32768+2
private def base : State (Option Word) := {
  init := fun reg i => .mk .bf16 (some (word (if reg ≠ "p2p" then 31
    else if i = size-1 then 5 else if i = size+size-1 then 11 else 2)))
  pids := fun _ => 0, numPids := fun _ => 16
  undef := fun d _ _ => FP.Structural.defaultValue d }
private def prepared := (base.setReg "elems_per_rank" .int [] (fun _ => (size : Int))).setReg "begin_idx" .int [] (fun _ => 1)
private theorem memory (i : Nat) : prepared.read "p2p" i = base.init "p2p" i := Std.HashMap.getD_empty
theorem masked_tail : ∃ f, interp (FPValue.partialAlgebra .bf16)
    (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768) prepared = some f ∧
    ((f.read "output" (size-1)).read .bf16).map FP.Value.toRat? = some (some 16) := by
  let j : Fin size := ⟨size-1, by decide +kernel⟩
  obtain ⟨f,run,read⟩ := FlatShard.flat_output prepared 1 size j (by decide +kernel) (by rfl)
    (by simp [prepared,get_same,get_other]) (by simp [prepared,get_same]) (word 5) (word 11) (by rw [memory]; decide +kernel) (by rw [memory]; decide +kernel)
  refine ⟨f,run,?_⟩
  change ((f.read "output" j).read .bf16).map _ = _
  rw [read]
  decide +kernel

#axiomsClean masked_tail
end VeriTile.Tests.T06FlatTail
