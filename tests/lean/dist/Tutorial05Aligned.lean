import bench.dist.tutorials.T05.Proofs.WordOutput
import bench.dist.tutorials.T05.Proofs.PhysicalHistory

namespace VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Interp VeriTile.Tests.T05Pilot

private def alignedSeed (sender row col : Nat) : Nat :=
  if sender = 0 then 1 + row % 2 + col % 2 else 8 + 2 * (row % 3) + col % 4

/-- Run the complete quoted K10 on PID 1 of two: 256 whole rows and
72 columns, so its second 256×64 column tile contains eight valid columns.
Check both source shards, the last sender's data register, every accumulator
lane including the padded zeros, all 18,432 destination cells, and the
sentinel beyond the last physical row. -/
def alignedSourceTile (rank : Fin 2) : Bool := Id.run do
  let rows := 256
  let cols := 72
  let encode (v : Nat) := FP.round .bf16 .ieeeValue v
  let seed (i : Nat) := encode (alignedSeed (i / (rows * cols)) (i / cols % rows) (i % cols))
  let state : State (Option Word) := {
    init := fun r i => .mk .bf16 (some (if r == "scatter" then seed i else encode 31))
    pids := fun _ => 1
    numPids := fun _ => 2
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let kernel := ringAt.mirror "scatter" "out" rows cols rank 2 256 64
  let some final := interp (FPValue.partialAlgebra .bf16) kernel state | return Bool.false
  let some data := final.getReg .bf16 [256,64] "data" | return Bool.false
  let some accum := final.getReg .bf16 [256,64] "accum" | return Bool.false
  let raw (r : RegionName) (i : Nat) := ((final.read r i).read .bf16).map FP.Value.raw
  let check (w : Option Word) (v : Nat) := w.map FP.Value.raw == some (encode v).raw
  let expected (r c : Nat) := alignedSeed 0 r c + alignedSeed 1 r c
  let allLanes := (List.finRange 256).all fun row => (List.finRange 64).all fun lane =>
    let r := row.val
    let c := 64 + lane.val
    let valid := c < cols
    check (data (row,lane,PUnit.unit)) (if valid then alignedSeed rank r c else 0) &&
      check (accum (row,lane,PUnit.unit)) (if valid then expected r c else 0)
  let memory := (List.range rows).all fun row => (List.range cols).all fun col =>
    let i := row * cols + col
    raw "scatter" i == some (encode (alignedSeed 0 row col)).raw &&
      raw "scatter" (rows * cols + i) == some (encode (alignedSeed 1 row col)).raw &&
      raw "out" i == some (encode (if col < 64 then 31 else expected row col)).raw
  return allLanes && memory && raw "out" (rows * cols) == some (encode 31).raw

#guard alignedSourceTile 0
#guard alignedSourceTile 1

end VeriTile.Bench.T05.BF16

namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot

/-- In the last column block both source shards contribute column 71.
Offset 72 is the next row's column zero and belongs to the other CTA. -/
theorem last_column (s : BlockState) (id : s.pids 0 = 1) (grid : s.numPids 0 = 2) :
    let rank : Fin 2 := 0
    ⟨.global 0,"scatter",71⟩ ∈ sourceReads rank 256 72 1 s ∧
    ⟨.global 0,"scatter",256*72+71⟩ ∈ sourceReads rank 256 72 1 s ∧
    ⟨.global 0,"output",71⟩ ∈ sourceWrites rank 256 72 1 s ∧
    ⟨.global 0,"scatter",72⟩ ∉ sourceReads rank 256 72 1 s ∧
    ⟨.global 0,"output",72⟩ ∉ sourceWrites rank 256 72 1 s := by
  let rank : Fin 2 := 0
  let pid : Fin (Whole.tiles 256 72) := ⟨1,by decide⟩
  change _ ∈ sourceReads rank 256 72 pid s ∧ _ ∈ sourceReads rank 256 72 pid s ∧
    _ ∈ sourceWrites rank 256 72 pid s ∧ _ ∉ sourceReads rank 256 72 pid s ∧ _ ∉ sourceWrites rank 256 72 pid s
  rw [source_reads_exact rank (by decide) pid s id grid,source_writes_exact rank pid s id grid]
  refine ⟨⟨(0,71),0,rfl,rfl⟩,⟨(0,71),1,rfl,rfl⟩,⟨(0,71),rfl,rfl⟩,?_,?_⟩
  · rintro ⟨⟨i,j⟩,src,owns,addr⟩
    have off := congrArg Addr.offset addr
    have bound := j.isLt
    change i.val / 256 * 2 + j.val / 64 = 1 at owns
    change 72 = (src.val*256+i.val)*72+j.val at off
    omega
  · rintro ⟨⟨i,j⟩,owns,addr⟩
    have off := congrArg Addr.offset addr
    have bound := j.isLt
    change i.val / 256 * 2 + j.val / 64 = 1 at owns
    change 72 = i.val*72+j.val at off
    omega

/-- The tutorial’s own 256×64 shape has PID zero of one. The last
physical cell of each descriptor is present on both sides of the exact
set equalities for one concrete rank with two senders. -/
theorem default_shape :
    let r := (1 : Fin 2)
    let s := (default : BlockState)
    let reads := sourceReads r 256 64 0 s
    let writes := sourceWrites r 256 64 0 s
    reads = @readsOf 2 256 64 r 0 ∧ writes = @writesOf 2 256 64 r 0 ∧
      ⟨.global 1,"scatter",32767⟩ ∈ reads ∧ ⟨.global 1,"output",16383⟩ ∈ writes := by
  dsimp only
  let pid := (⟨0,by decide⟩ : Fin (Whole.tiles 256 64))
  let s := (default : BlockState)
  have hr := source_reads_exact (1 : Fin 2) (by decide : 256 ∣ 256) pid s rfl rfl
  have hw := source_writes_exact (1 : Fin 2) pid s rfl rfl
  refine ⟨hr,hw,?_,?_⟩
  · rw [hr]; exact ⟨(255,63),1,rfl,rfl⟩
  · rw [hw]; exact ⟨(255,63),rfl,rfl⟩

#axiomsClean default_shape
#axiomsClean last_column
#print_trust_assumptions last_column
end VeriTile.Bench.T05.Aligned

namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Interp

/-- The last column CTA starts with deliberately stale loop registers. Its
quoted prologue loads the real PID and grid, and its two senders contribute
three and five to the last word. The preceding column and exterior stay at 19. -/
private def lastCtaResult (stride : Nat) : Option (Nat × Nat × Nat) := do
  let encode (v : Nat) := FP.round .bf16 .ieeeValue v
  let s : State (Option BF16.Word) := {
    init := fun r i => .mk .bf16 (some (encode (if r == "scatter" then
      if i < 256 * 65 then 3 else 5 else 19)))
    pids := fun _ => 1
    numPids := fun _ => stride
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let stale := ((s.setReg "pid" .nat [] (fun _ => 0)).setReg "total_tiles" .nat []
    (fun _ => 0)).setReg "num_pid" .nat [] (fun _ => 0)
  let final ← interp (FPValue.partialAlgebra .bf16)
    (ringAt.mirror "scatter" "output" 256 65 1 2 256 64) stale
  let raw (i : Nat) := ((final.read "output" i).read .bf16).map FP.Value.raw
  return (← raw 63, ← raw (256 * 65 - 1), ← raw (256 * 65))

#guard lastCtaResult 2 == some ((FP.round .bf16 .ieeeValue 19).raw,
  (FP.round .bf16 .ieeeValue 8).raw, (FP.round .bf16 .ieeeValue 19).raw)
-- A zero launch stride executes no tile, so even the last valid output stays at 19.
#guard lastCtaResult 0 == some ((FP.round .bf16 .ieeeValue 19).raw,
  (FP.round .bf16 .ieeeValue 19).raw, (FP.round .bf16 .ieeeValue 19).raw)
end VeriTile.Bench.T05.Aligned

namespace VeriTile.Bench.T05.BF16.SourceReadback
open VeriTile.Interp VeriTile.Triton VeriTile.Tests.T05Pilot

private def sample : Coordinate 256 72 := (⟨7,by decide⟩,⟨70,by decide⟩)
private def oneHalf := FP.round .bf16 .ieeeValue (1/2)
private def oneEighth := FP.round .bf16 .ieeeValue (1/8)
private def sentinel := FP.round .bf16 .ieeeValue 19
private def sampleWord (q : Fin 2) (_ : Fin (2*256) × Fin 72) := if q.val = 0 then oneHalf else oneEighth
private def sampleState (second := oneEighth) : State (Option Word) where
  init := fun region at' => .mk .bf16 (some (if region = "scatter" then
    if at' = 574 then oneHalf else if at' = 19006 then second else FP.Value.zero .bf16 else sentinel))
  pids := fun _ => 1
  numPids := fun _ => 2
  undef := fun d _ _ => FP.Structural.defaultValue d

/-- Sender zero and sender one both contribute to the same word in the
short final column block. The theorem reads the physical destination. -/
theorem two_senders_tail_result :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "output" 256 72 1 2 256 64)
      (sampleState oneEighth) = some f ∧
      ((f.read "output" 574).read .bf16).bind FP.Value.toRat? = some (5/8 : Rat) := by
  have placed (q : Fin 2) :
      ((sampleState oneEighth).read "scatter" ((q.val*256+sample.1.val)*72+sample.2.val)).read .bf16 =
      some (sampleWord q (finProdFinEquiv ((1 : Fin 2),sample.1),sample.2)) := by
    have initial (region : RegionName) (at' : Nat) :
        (sampleState oneEighth).read region at' = (sampleState oneEighth).init region at' :=
      Std.HashMap.getD_empty
    rw [initial]
    fin_cases q <;> rfl
  obtain ⟨f,ran,result⟩ := source_output_of_placement (1 : Fin 2) sample (by decide) (sampleState oneEighth)
    rfl rfl sampleWord placed
  refine ⟨f,ran,?_⟩
  change (f.read "output" 574).read .bf16 = _ at result
  rw [result]
  decide +kernel

/-- Run the same public interpreter with a perturbed second sender and
check the neighboring row, inactive earlier tile and exterior sentinel. -/
private def observe (second : Word) (answer : Rat) : Bool := Id.run do
  let some f := interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "output" 256 72 1 2 256 64)
    (sampleState second) | return Bool.false
  let get (region : RegionName) (at' : Nat) := ((f.read region at').read .bf16).bind FP.Value.toRat?
  return get "output" 574 == some answer && get "output" 573 == some 0 &&
    get "output" 504 == some 19 && get "output" 18432 == some 19 &&
    get "scatter" 574 == some (1/2) && get "scatter" 19006 == second.toRat?

#guard observe oneEighth (5/8)
#guard observe (FP.round .bf16 .ieeeValue (1/4)) (3/4)
#axiomsClean two_senders_tail_result
#print_trust_assumptions two_senders_tail_result
end VeriTile.Bench.T05.BF16.SourceReadback

namespace VeriTile.Bench.T05.Aligned.EdgeOrder
open VeriTile.Dist

/-- The physical peer-copy word has a forward HB edge in a completed pilot
run. Reversing the two actual history indices is impossible in that run. -/
theorem forward_only :
    ∃ cs f, Run pilot (pilot.initial initial) cs f ∧ Complete f ∧
      ∃ i j, HB pilot f.history (⟨.global 0,"scatter",16448⟩ : Addr) i j ∧
        ¬ HB pilot f.history (⟨.global 0,"scatter",16448⟩ : Addr) j i := by
  obtain ⟨_,_,_,_,cs,f,run,done,_,i,j,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,hb⟩ := completed_edge_order
  exact ⟨cs,f,run,done,i,j,hb,fun reversed => Nat.lt_asymm hb.lt reversed.lt⟩

#axiomsClean forward_only
end VeriTile.Bench.T05.Aligned.EdgeOrder

namespace VeriTile.Bench.T05.Aligned.EdgeOrder
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- An external caller can distinguish the candidate segment from the old
pilot by an actual recorded address, while observing the valid output. -/
theorem candidate_records_extra_read :
    (initial.cell ⟨.global 0,"input",16384⟩).readAs .real = some (1 : WithBot ℝ) ∧
    (initial.cell ⟨.global 1,"input",16384⟩).readAs .real = some (2 : WithBot ℝ) ∧
    ∃ cs s f, Run pilot (pilot.initial initial) cs s ∧
      step (physicalLaunch 2 128 257 64 putCellWrites) s (.agent (Stream.tile 0 1)) f ∧
      ∃ rd wr, f.history = s.history ++ [.segment (Stream.tile 0 1) rd wr] ∧
        rd ≠ @readsOf 2 257 64 0 1 ∧
        (f.mem.cell ⟨.global 0,"output",16384⟩).readAs .real = some (3 : WithBot ℝ) := by
  obtain ⟨_,cs,s,f,run,_,_,_,_,st,rd,wr,hist,hit,_,result⟩ := physical_edge_step
  refine ⟨?_,?_,cs,s,f,run,st,rd,wr,hist,?_,result⟩
  · norm_num [initial,finiteCell]
  · norm_num [initial,finiteCell]
  · intro same
    exact BF16.outsidePilotReads (same ▸ hit)

#axiomsClean candidate_records_extra_read
#print_trust_assumptions candidate_records_extra_read
end VeriTile.Bench.T05.Aligned.EdgeOrder

namespace VeriTile.Bench.T05.Aligned.EdgeOrder
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private inputs starts rank tile cta block wait from bench.dist.tutorials.T05.Proofs.EdgeReadOrder
open private source_reads_descriptor from bench.dist.tutorials.T05.Proofs.AlignedFootprint

/-- On one completed run from the physical launch’s own initial state, all
128 arrivals precede the acquire and the acquire precedes the actual source
payload. The last tile records the copied scatter word and writes the sum at
the last valid row. Both actual footprints are read from that same history. -/
theorem complete_physical_edge :
    ∃ cs f, Run (physicalLaunch 2 128 257 64 putCellWrites)
        ((physicalLaunch 2 128 257 64 putCellWrites).initial initial) cs f ∧ Complete f ∧
      (∃ old, Run pilot (pilot.initial initial) cs old ∧ Complete old ∧ Physical.Correspond 2 257 64 old f) ∧
      (initial.cell BF16.edgeWord).readAs .real = some (0 : WithBot ℝ) ∧
      (f.mem.cell BF16.edgeWord).readAs .real = some (2 : WithBot ℝ) ∧
      (f.mem.cell ⟨.global 0,"output",16384⟩).readAs .real = some (3 : WithBot ℝ) ∧
      ∃ k j : Nat, k < j ∧ f.history[k]? = some (Occurrence.issued cta wait) ∧
        (∀ lane : Fin 128, ∃ m < k, f.history[m]? = some (arrival rank lane Bool.true)) ∧
        ∃ rd wr, f.history[j]? = some (.segment cta rd wr) ∧
          (⟨.global 0,"scatter",16448⟩ : Addr) ∈ rd ∧
          (⟨.global 0,"output",16384⟩ : Addr) ∈ wr ∧ BF16.edgeWord ∉ @readsOf 2 257 64 rank tile := by
  have fits : 2 ≤ 128 := by decide
  obtain ⟨_,source,omitted,zero,cs,old,run,complete,value,_⟩ := completed_edge_order
  obtain ⟨f,moved,rel⟩ := Physical.run_from_pilot run
  have done := rel.complete_iff.mp complete
  obtain ⟨k,j,before,fired,atTile⟩ := Physical.completed_payload moved done rank tile
  have onOld := rel.issued_iff.mpr fired
  have arrivals (lane : Fin 128) : ∃ m < k, f.history[m]? = some (arrival rank lane Bool.true) := by
    obtain ⟨m,lt,atM⟩ := everyLaneBefore run (r := rank) (post := Bool.true)
      (by intro p hp; cases hp; rfl) onOld rfl lane
    exact ⟨m,lt,rel.issued_iff.mp atM⟩
  let u : Coordinate 257 64 := (256,0)
  have own : tileIndex u = tile.val := by decide
  have placed := values_of_classified_run starts.inputs
    (fun pr st => classifyValueStep (reachableShape pr) st (copyBeforeTile starts fits pr)) run
  have output := placed.output rank u (complete.1 _)
  have sum : reduceScatter (fun q _ => shapeOrder (senders q)) inputs rank u = 3 := by
    rw [reduceScatter_eq_sum_of_covers _ _ _ u.1 u.2 (source_covers rank),Fin.sum_univ_two]
    norm_num [inputs]
  refine ⟨cs,f,moved,done,⟨old,run,complete,rel⟩,zero,rel.mem ▸ value,?_,k,j,before,fired,
    arrivals,_,_,atTile,source_reads_descriptor rank tile block rfl rfl ▸ source,⟨u,own,rfl⟩,omitted⟩
  change (f.mem.cell (outputSlot rank u.1 u.2)).readAs .real = _
  rw [← rel.mem,output,sum]; rfl

#axiomsClean complete_physical_edge
#print_trust_assumptions complete_physical_edge
end VeriTile.Bench.T05.Aligned.EdgeOrder
