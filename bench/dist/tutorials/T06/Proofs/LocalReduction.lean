import bench.dist.tutorials.T06.Correct
import bench.dist.tutorials.T05.Proofs.WordOutput

namespace VeriTile.Bench.T06.LocalReduction
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.WorldBarrier
open VeriTile.Bench.T06.FinalOutput

/-- Two nodes, two local ranks, one row per rank and one column. Each PE has
a separate input for each final destination coordinate. -/
abbrev Inputs := Fin 4 → Fin 4 → Word

def node (r : Fin 4) : Fin 2 := ⟨r.val / 2, (Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).2 r.isLt⟩
def localRank (r : Fin 4) : Fin 2 := ⟨r.val%2, Nat.mod_lt _ (by decide)⟩
def rankAt (n l : Fin 2) : Fin 4 := ⟨2*n.val+l.val,by omega⟩
def target (r : Fin 4) (iteration : Fin 2) : Fin 2 := ⟨(node r + iteration.val + 1)%2,Nat.mod_lt _ (by decide)⟩

/-- T06:287–294. A sender takes the receiver's row from the target-node
input slice and writes it to the sender's own slot on the receiver. -/
def scatterCopy (x : Inputs) (sender : Fin 4) (toNode destLocal : Fin 2) : Addr × Word :=
  (⟨.global (rankAt (node sender) destLocal),"scatter",2*toNode.val+(localRank sender).val⟩,
   x sender (rankAt toNode destLocal))

/-- Physical successful copy-engine writes within one node. Memory order of
the two sources is immaterial because they own separate slots. -/
def placed (x : Inputs) (r : Fin 4) (t : Fin 2) (init : DistState) : DistState :=
  ([0,1] : List (Fin 2)).foldl (fun mem src =>
    let pair := scatterCopy x (rankAt (node r) src) t (localRank r)
    mem.putCell pair.1 (bf16Payload pair.2)) init

theorem scatter_read (x : Inputs) (r : Fin 4) (t q : Fin 2) (init : DistState) :
    (placed x r t init).cell ⟨.global r.val,"scatter",2*t.val+q.val⟩ =
       bf16Payload (x (rankAt (node r) q) (rankAt t (localRank r))) := by
  fin_cases r <;> fin_cases q <;> fin_cases t <;>
    simp +decide [placed,scatterCopy,rankAt,node,localRank,DistState.putCell,Function.update]

/-- Map the sliced scatter descriptor onto its physical rank-local word.
The sibling output is initialized to 19 to check the edge mask. -/
def kernelState (x : Inputs) (r : Fin 4) (t : Fin 2) (init : DistState) (grid pid : Nat) : State (Option Word) :=
  let mem := placed x r t init
  let s : State (Option Word) := {
    init := fun reg i => .mk .bf16 (if reg == "scatter" then
      readBF16 (mem.cell ⟨.global r.val,"scatter",2*t.val+i⟩)
      else some (FP.round .bf16 .ieeeValue 19))
    pids := fun _ => pid, numPids := fun _ => grid
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (s.setReg "elems_per_rank" .int [] (fun _ => 1)).setReg "begin_idx" .int [] (fun _ => (localRank r).val)

theorem kernel_reads (x : Inputs) (r : Fin 4) (t q : Fin 2) (init : DistState) (grid pid : Nat) :
    ((kernelState x r t init grid pid).read "scatter" q.val).read .bf16 =
      some (x (rankAt (node r) q) (rankAt t (localRank r))) := by
  let s := kernelState x r t init grid pid
  have untouched : s.read "scatter" q.val = s.init "scatter" q.val := Std.HashMap.getD_empty
  change (s.read "scatter" q.val).read .bf16 = _
  rw [untouched]
  change readBF16 ((placed x r t init).cell ⟨.global r.val,"scatter",2*t.val+q.val⟩) = _
  rw [scatter_read,read_written_word]

/-- T06:352 passes the configured SM budget to the nonlocal iteration;
the last iteration uses the default dispatch. For this coordinate, both
TMA grids have one CTA and the non-TMA grids have 15 and 16 CTAs. -/
def localGrid (tma : Bool) (iteration : Fin 2) : Nat :=
  if tma then 1 else if iteration.val = 1 then 16 else 15

def localBody (tma : Bool) (r : Fin 4) (iteration : Fin 2) : QKernel :=
  if tma then T05.ringAt.mirror "scatter" "output" 1 1 (localRank r).val 2 256
    (if iteration.val = 1 then 64 else 128)
  else FinalRead.kernel_ring_reduce_non_tma.mirror "scatter" "output" 2 32768

/-- Run the only CTA with an active output cell. Both readbacks are raw BF16
words, preserving arbitrary payloads across the following K12 transfer. -/
def localWordsAt (tma : Bool) (x : Inputs) (r : Fin 4) (iteration : Fin 2) (init : DistState) (pid : Nat) :
    Option (Word × Word) := do
  let s := kernelState x r (target r iteration) init (localGrid tma iteration) pid
  let f ← interp (FPValue.partialAlgebra .bf16) (localBody tma r iteration) s
  return (← (f.read "output" 0).read .bf16, ← (f.read "output" 1).read .bf16)

def localWords (tma : Bool) (x : Inputs) (r : Fin 4) (iteration : Fin 2) (init : DistState) :=
  localWordsAt tma x r iteration init 0

def expected (x : Inputs) (r : Fin 4) (iteration : Fin 2) : Word :=
  addWords ((senders (localRank r)).map fun src =>
    x (rankAt (node r) src) (rankAt (target r iteration) (localRank r)))

/-- The partial's math is the signed destination-local sender order used
by the inter-node spec, including on the other node's K12 iteration. -/
theorem expected_node (x : Inputs) (r : Fin 4) (n : Fin 2) :
    let dest := rankAt (target r n) (localRank r)
    expected x r n = nodeWord (locals := 2) (fun sender => x sender dest) dest (node r) := by
  fin_cases r <;> fin_cases n <;> rfl

/-- On the default TMA local-copy iteration the signed T05 source proof
applies to the actual 256×64 descriptor and the local sender rotation. -/
theorem local_default_value (x : Inputs) (r : Fin 4) (init : DistState) :
    let s := kernelState x r (target r 1) init (localGrid Bool.true 1) 0
    ∃ f, interp (FPValue.partialAlgebra .bf16) (localBody Bool.true r 1) s = some f ∧
      (f.read "output" 0).read .bf16 = some (expected x r 1) := by
  let rLocal := localRank r
  let t := target r 1
  let s := kernelState x r t init 1 0
  let u : Coordinate 1 1 := (0,0)
  let word (q : Fin 2) (_ : Fin (2*1) × Fin 1) := x (rankAt (node r) q) (rankAt t rLocal)
  have binding (q : Fin 2) : (s.read "scatter" ((q.val*1+u.1.val)*1+u.2.val)).read .bf16 =
      some (word q (finProdFinEquiv (rLocal,u.1),u.2)) := by
    simpa [u] using kernel_reads x r t q init 1 0
  exact valid_output_of_placement rLocal u s
    (by change 0 = tileIndex ((0,0) : Coordinate 1 1); decide +kernel)
    (by change 1 = Whole.tiles 1 1; decide +kernel) word binding

#axiomsClean scatter_read
#axiomsClean kernel_reads
#axiomsClean local_default_value
#axiomsClean expected_node


/-- Prepare one source-selected local buffer for every issuer. Each row
holds the K12 input from iteration zero and the local-copy input from
iteration one. A failed kernel execution propagates through this call. -/
abbrev Partials := Fin 4 → Word × Word

def localRow (tma : Bool) (x : Inputs) (r : Fin 4) (init : DistState) : Option (Word × Word) := do
  return ((← localWords tma x r 0 init).1, (← localWords tma x r 1 init).1)

def runLocal (tma : Bool) (x : Inputs) (init : DistState) : Option Partials := do
  let p0 ← localRow tma x 0 init
  let p1 ← localRow tma x 1 init
  let p2 ← localRow tma x 2 init
  let p3 ← localRow tma x 3 init
  return ![p0, p1, p2, p3]

theorem row_of_run {tma x init table} (ok : runLocal tma x init = some table) (r : Fin 4) :
    localRow tma x r init = some (table r) := by
  unfold runLocal at ok
  cases e0 : localRow tma x 0 init <;> simp [e0] at ok
  cases e1 : localRow tma x 1 init <;> simp [e1] at ok
  cases e2 : localRow tma x 2 init <;> simp [e2] at ok
  cases e3 : localRow tma x 3 init <;> simp [e3] at ok
  subst table
  fin_cases r <;> assumption

def partialSlot (r : Fin 4) (nodeId : Fin 2) : Addr := ⟨.global r.val,"rs_per_node",nodeId.val⟩
def ownSlot (r : Fin 4) : Addr := ⟨.global r.val,"p2p",(node r).val⟩

/-- T06:343–364 stores each returned word in its selected target-node
slice. The final iteration then copies from the real local rs_per_node slot
to the local p2p slot. Other cells retain their incoming values. -/
def writeRow (mem : DistState) (r : Fin 4) (pair : Word × Word) : DistState :=
  let mem := mem.putCell (partialSlot r (target r 0)) (bf16Payload pair.1)
  let mem := mem.putCell (partialSlot r (target r 1)) (bf16Payload pair.2)
  mem.putCell (ownSlot r) (mem.cell (partialSlot r (node r)))

def handoff (init : DistState) (table : Partials) : DistState :=
  (List.finRange 4).foldl (fun mem r => writeRow mem r (table r)) init

theorem source_slots (init : DistState) (table : Partials) (r : Fin 4) :
    readBF16 ((handoff init table).cell (srcOf r)) = some (table r).1 ∧
    readBF16 ((handoff init table).cell (ownSlot r)) = some (table r).2 := by
  fin_cases r <;> constructor <;>
    change readBF16 (bf16Payload _) = _ <;> apply read_written_word

/-- Actual physical communication may interleave differently on each run.
For every completion, its destination contains the first computed local word
and the same PE's own slot keeps its second word. -/
theorem completed_handoff (init : DistState) (table : Partials) (w : CellWrites) {sched f}
    (ran : Run (launch Bool.true w) ((launch Bool.true w).initial (handoff init table)) sched f)
    (complete : Complete f) (r : Fin 4) :
    readBF16 (f.mem.cell (dstOf r)) = some (table r).1 ∧
    readBF16 (f.mem.cell (ownSlot r)) = some (table r).2 := by
  obtain ⟨copied, other⟩ := all_completed_values ran complete
  have off : ∀ q : Fin 4, ownSlot r ≠ dstOf q := by
    intro q; fin_cases q <;> fin_cases r <;> decide
  rw [copied r,other _ off]
  exact source_slots init table r

/-- The computed words can enter a complete four-PE run in which each real
world-barrier wait fires. Every such completion reads the same two words. -/
theorem computed_complete (init : DistState) (w : CellWrites) {tma x table}
    (ok : runLocal tma x init = some table) :
    ∃ sched f, Run (launch Bool.true w) ((launch Bool.true w).initial (handoff init table)) sched f ∧
      Complete f ∧ (∀ r : Fin 4, localRow tma x r init = some (table r) ∧
        readBF16 (f.mem.cell (dstOf r)) = some (table r).1 ∧
        readBF16 (f.mem.cell (ownSlot r)) = some (table r).2) ∧
      ∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll) := by
  obtain ⟨cs,f,run,ret,_,_,waits,_⟩ := complete_world w (handoff init table)
  exact ⟨cs,f,run,ret,fun r => ⟨row_of_run ok r,completed_handoff init table w run ret r⟩,waits⟩

#axiomsClean computed_complete
#print_trust_assumptions computed_complete
#axiomsClean row_of_run
#axiomsClean completed_handoff
#print_trust_assumptions completed_handoff

end VeriTile.Bench.T06.LocalReduction
