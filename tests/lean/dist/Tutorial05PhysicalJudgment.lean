import tests.lean.dist.Tutorial05Aligned
import bench.dist.tutorials.T05.Correct

namespace VeriTile.Bench.T05.BF16.SourceReadback
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open private sample sampleWord sampleState oneEighth oneHalf from tests.lean.dist.Tutorial05Aligned

/-- The S7 rule itself yields 5/8 at the live, non-origin output word 574.
Both physical input shards contribute to that word. -/
theorem signed_tail_word :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "output" 256 72 1 2 256 64)
      (sampleState oneEighth) = some f ∧
      (((f.read "output" 574).read .bf16).bind FP.Value.toRat?).map (fun v : Rat => (v : ℝ)) =
        some (5/8 : ℝ) := by
  let vals (q : Fin 2) (_ : Fin (2*256) × Fin 72) : Rat := if q.val = 0 then 1/2 else 1/8
  have placed (q : Fin 2) :
      ((sampleState oneEighth).read "scatter" ((q.val*256+sample.1.val)*72+sample.2.val)).read .bf16 =
      some (sampleWord q (finProdFinEquiv ((1 : Fin 2),sample.1),sample.2)) := by
    have base (region : RegionName) (i : Nat) :
        (sampleState oneEighth).read region i = (sampleState oneEighth).init region i := Std.HashMap.getD_empty
    rw [base]; fin_cases q <;> rfl
  have finite (q : Fin 2) : (sampleWord q (finProdFinEquiv ((1 : Fin 2),sample.1),sample.2)).toRat? =
      some (vals q (finProdFinEquiv ((1 : Fin 2),sample.1),sample.2)) := by fin_cases q <;> decide +kernel
  have sums : ExactOrder ((senders (1 : Fin 2)).map (fun q => vals q (finProdFinEquiv ((1 : Fin 2),sample.1),sample.2))) := by
    change Representable ((1/2 : Rat) + 1/8) ∧ True
    exact ⟨fun z => by cases z <;> decide +kernel,trivial⟩
  obtain ⟨f,ran,word⟩ := source_output_s7 (1 : Fin 2) sample (by decide) (sampleState oneEighth)
    rfl rfl sampleWord vals placed finite sums
  refine ⟨f,ran,?_⟩
  rw [reduceScatter_eq_sum_of_covers _ _ _ sample.1 sample.2 (source_covers (1 : Fin 2)),Fin.sum_univ_two] at word
  norm_num [vals,sample] at word ⊢
  exact word

#axiomsClean signed_tail_word
end VeriTile.Bench.T05.BF16.SourceReadback

namespace VeriTile.Bench.T05.Aligned.EdgeOrder
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open private inputs starts rank tile cta block from bench.dist.tutorials.T05.Proofs.EdgeReadOrder

/-- The generic ready-read theorem finds the writer of the spilling word in
a real nonempty reachable pilot prefix. -/
theorem ready_spill_has_writer :
    ∃ cs f, Run pilot (pilot.initial initial) cs f ∧
      f.pc cta = some (.ready 1) ∧ BF16.edgeWord ∈ copyWrites 257 64 (1 : Fin 2) ∧
      CopyDone f (1 : Fin 2) ∧
      (f.mem.cell BF16.edgeWord).readAs .real = some (2 : WithBot ℝ) := by
  obtain ⟨_,cs,f,_,run,_,ready,_,val,_⟩ := physical_edge_step
  have access := (partial_rows_extra block rfl rfl).1
  obtain ⟨writer,u,addr,own,copied,_⟩ := source_read_at_ready starts (by decide : 2 ≤ 128) run rank tile ready
    block rfl rfl BF16.edgeWord access
  have edge : BF16.edgeWord = scatterSlot rank (1 : Fin 2) (0 : Fin 257) (0 : Fin 64) := rfl
  rw [edge] at own
  have same : (1 : Fin 2) = writer := (copy_writer (u := ((0,0) : Coordinate 257 64)) (peer := rank)).mp own
  subst writer
  exact ⟨cs,f,run,ready,by rwa [edge],copied,val⟩

#axiomsClean ready_spill_has_writer
end VeriTile.Bench.T05.Aligned.EdgeOrder

namespace VeriTile.Bench.T05.Aligned.EdgeOrder
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private inputs starts rank tile cta wait from bench.dist.tutorials.T05.Proofs.EdgeReadOrder

/-- On the real 257-row shape, both nonzero senders contribute to PE0's
first stored word of the last tile. The same complete run is race free. -/
theorem completed_tail_sum :
    let l := physicalLaunch 2 128 257 64 putCellWrites
    ∃ cs f, Run l (l.initial initial) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      (f.mem.cell ⟨.global 0,"output",16384⟩).readAs .real = some (3 : WithBot ℝ) ∧
      ∃ k j : Nat, k < j ∧ f.history[k]? = some (Occurrence.issued cta wait) ∧
        ∃ rd wr : Set Addr, f.history[j]? = some (Occurrence.segment cta rd wr) ∧ BF16.edgeWord ∈ rd := by
  obtain ⟨cs,f,run,done,_,_,_,_,k,j,before,fired,_,rd,wr,segment,hit,_,_⟩ := complete_physical_edge
  have model := (BF16.physical_model (w := putCellWrites) starts (by decide : 2 ≤ 128)).1
  let u : Coordinate 257 64 := (256,0)
  have out := model.2 cs f run done rank u
  have sum : reduceScatter (fun q _ => shapeOrder (senders q)) inputs rank u = 3 := by
    rw [reduceScatter_eq_sum_of_covers _ _ _ u.1 u.2 (source_covers rank),Fin.sum_univ_two]
    norm_num [inputs]
  refine ⟨cs,f,run,done,model.1.2.1 cs f run,?_,k,j,before,fired,rd,wr,segment,hit⟩
  change (f.mem.cell (outputSlot rank u.1 u.2)).readAs .real = _
  rw [out,sum]; rfl

#axiomsClean completed_tail_sum
#print_trust_assumptions completed_tail_sum
end VeriTile.Bench.T05.Aligned.EdgeOrder

namespace VeriTile.Bench.T05.BF16.PhysicalClient
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Bench.T05.Aligned (physicalLaunch)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def value (q : Fin 2) (_ : Fin (2*257) × Fin 64) : Rat :=
  if q.val = 0 then 1 else 2

private def word (q : Fin 2) (xy : Fin (2*257) × Fin 64) : Word :=
  FP.round .bf16 .ieeeValue (value q xy)

private theorem finite (q : Fin 2) (xy : Fin (2*257) × Fin 64) :
    (word q xy).toRat? = some (value q xy) := by
  fin_cases q <;> unfold word value <;> decide +kernel

private theorem exactSums (r : Fin 2) (u : Coordinate 257 64) :
    ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2))) := by
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> unfold value <;> decide +kernel)

open private inputs starts from bench.dist.tutorials.T05.Proofs.EdgeReadOrder in
private theorem initial : Initial (fun q xy => (value q xy : ℝ)) Aligned.EdgeOrder.initial := by
  have eqn : (fun (q : Fin 2) (xy : Fin (2*257) × Fin 64) => (value q xy : ℝ)) = inputs := by
    funext q xy
    fin_cases q <;> norm_num [inputs,value]
  rw [eqn]
  exact starts

private def ambient (_ : RegionName) (_ : Nat) : FP.Structural.Cell (Option Word) :=
  .mk .bf16 (some (FP.round .bf16 .ieeeValue 19))

private abbrev tail : Coordinate 257 64 := (256,0)
private abbrev owner : Fin 2 := 0
private abbrev target : Addr := ⟨.global 0,"output",16384⟩
private noncomputable abbrev candidate := physicalLaunch 2 128 257 64 putCellWrites
private abbrev source := placedWordState word owner (tileIndex tail) (tiles 257 64) ambient

/-- Execute the quoted edge CTA and read its target together with the first
masked-out output (whose ambient BF16 word is 19). -/
private def observe : Option (Option Rat × Option Rat) := do
  let f ← interp (FPValue.partialAlgebra .bf16) (quotedK10 2 257 64 0) source
  return (((f.read target.region target.offset).read .bf16).bind FP.Value.toRat?,
    ((f.read "output" (257*64)).read .bf16).bind FP.Value.toRat?)

#guard observe == some (some 3,some 19)

private theorem tail_sum : reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) owner tail = 3 := by
  change ((2 : Rat) : ℝ) + ((1 : Rat) : ℝ) = 3
  norm_num

/-- Two source ranks contribute BF16 words 1 and 2 to PE0, row 256, column 0.
The candidate with physical padded reads has a completed run from initially
zero scatter, and every completed run returns the actual quoted CTA's result
at global output address 16384. The registered invocation premises are shared
with the general theorem. -/
theorem tail_readback (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    (word (0 : Fin 2) (finProdFinEquiv (owner,tail.1),tail.2)).toRat? = some 1 ∧
    (word (1 : Fin 2) (finProdFinEquiv (owner,tail.1),tail.2)).toRat? = some 2 ∧
    (∃ cs last, Run candidate (candidate.initial Aligned.EdgeOrder.initial) cs last ∧ Complete last) ∧
    ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 2 257 64 0) source = some f ∧
      FP.Structural.exec (FPValue.partialAlgebra .bf16).lift (ringAt "scatter" "output" 257 64 0 2 256 64)
        source.lift = some f.lift ∧
      (sourceOutputValue f tail).map (fun q : Rat => (q : ℝ)) = some 3 ∧
      ∀ cs last, Run candidate (candidate.initial Aligned.EdgeOrder.initial) cs last → Complete last →
        last.mem.cell target = finiteCell 3 ∧
          (sourceOutputValue f tail).map (fun q : Rat => finiteCell (q : ℝ)) = some (last.mem.cell target) := by
  have inv : OrdinaryInvocation 2 128 257 64 putCellWrites _ := .pinned spin peer stream copy
  obtain ⟨completes,_,f,ran,structural,num,agrees⟩ :=
    valid_output_on_physical_completion word value inv initial (by decide) finite exactSums owner tail ambient
  rw [tail_sum] at num
  refine ⟨by decide +kernel,by decide +kernel,completes,f,ran,structural,num,?_⟩
  intro cs last run done_
  have a := agrees cs last run done_
  change (sourceOutputValue f tail).map (fun q : Rat => finiteCell (q : ℝ)) = some (last.mem.cell target) at a
  have b : (sourceOutputValue f tail).map (fun q : Rat => finiteCell (q : ℝ)) = some (finiteCell 3) := by
    simpa only [Option.map_map,Function.comp_def,Option.map_some] using congrArg (Option.map finiteCell) num
  exact ⟨Option.some.inj (a.symm.trans b),a⟩

#axiomsClean tail_readback
#print_trust_assumptions tail_readback

/-- The original pilot also completes from these concrete host inputs and
agrees with the quoted BF16 CTA at the first word of the partial row. -/
theorem pilot_tail_readback (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    let l := Aligned.EdgeOrder.pilot
    Completes l Aligned.EdgeOrder.initial ∧
      ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 2 257 64 0) source = some f ∧
        (sourceOutputValue f tail).map (fun x : Rat => (x : ℝ)) = some 3 ∧
        ∀ cs last, Run l (l.initial Aligned.EdgeOrder.initial) cs last → Complete last →
          (sourceOutputValue f tail).map (fun x : Rat => finiteCell (x : ℝ)) = some (last.mem.cell target) := by
  have inv : OrdinaryInvocation 2 128 257 64 putCellWrites _ := .pinned spin peer stream copy
  obtain ⟨completes,_,f,ran,_,numeric,agrees⟩ :=
    valid_output_on_completion word value inv initial (by decide) finite exactSums owner tail ambient
  exact ⟨completes,f,ran,tail_sum ▸ numeric,agrees⟩

#axiomsClean pilot_tail_readback
#print_trust_assumptions pilot_tail_readback

/-- Witness of `source_ordered_launch`: the concrete 2×257×64 BF16 words above
discharge all of its premises, so the quoted-source launch has a completed run
from this initial state, and every output cell of that run holds the BF16
sender fold of these words. -/
theorem tail_source_ordered (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    let l := SourceSegment.sourceLaunch 2 128 257 64 putCellWrites
    ∃ cs f, Run l (l.initial Aligned.EdgeOrder.initial) cs f ∧ Complete f ∧ WordOutput word f.mem := by
  obtain ⟨⟨_,all⟩,cs,f,run,done,_⟩ := source_ordered_launch (lanes := 128) (w := putCellWrites)
    word value spin peer stream copy initial (by decide) finite exactSums
  exact ⟨cs,f,run,done,(all cs f run done).2⟩

#axiomsClean tail_source_ordered
/--
info: Trust assumptions used by tail_source_ordered:
  p2p_native_atomic_supported (semantic source)
  spin_wait_one_blocking_event (semantic source)
  t05_current_stream_order (semantic source)
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tail_source_ordered
end VeriTile.Bench.T05.BF16.PhysicalClient
