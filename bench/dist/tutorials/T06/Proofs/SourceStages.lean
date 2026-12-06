import bench.dist.tutorials.T06.Proofs.ScatterRounds
import bench.dist.tutorials.T06.Proofs.OrderedK12
import bench.dist.tutorials.T06.Proofs.SignedStream
import bench.dist.tutorials.T06.Proofs.FourStream

namespace VeriTile.Bench.T06.SourceStages
open VeriTile.Dist VeriTile.Triton VeriTile.Interp LocalReduction WorldBarrier
open private appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private wordFrom from bench.dist.tutorials.T06.Proofs.FinalFour
open VeriTile.Bench.T05.BF16 VeriTile.Tests.T05Pilot VeriTile.Tests.T06Order

/-- Populate the four physical input allocations, the eight reused K11 flags and the four private final-stream markers.
Other cells and rank-local context are taken from the supplied initial state. -/
def setup (x : Inputs) (ambient : DistState) : DistState :=
  { ambient with numRanks := 4, cell := fun p =>
    match p.space with
    | .global rank =>
      if r : rank < 4 then
        if p.region.name = "input" then
          if d : p.offset < 4 then bf16Payload (x ⟨rank,r⟩ ⟨p.offset,d⟩) else ambient.cell p
        else if (p.region.name = "flag" ∧ p.offset < 2) ∨ (p.region.name = "T06.final.stream" ∧ p.offset = 0) then MemCell.of .nat (0 : Nat)
        else ambient.cell p
      else ambient.cell p
    | _ => ambient.cell p }

theorem setup_inputs (x : Inputs) (ambient : DistState) : SerialCopy.initialized x (setup x ambient) := by
  intro r d
  simp [setup,SerialCopy.input,r.isLt,d.isLt]

theorem setup_flags (x : Inputs) (ambient : DistState) : SerialCopy.flagsZero (setup x ambient) := by
  intro n d k
  have lt : 2*n.val+d.val < 4 := by omega
  simp [setup,NativeWorld.flag,NativeSite.word,NativeSite.rank,lt,show k.val ≤ 1 from by omega]

theorem setup_markers (x : Inputs) (ambient : DistState) (r : Fin 4) :
    ((setup x ambient).cell (FourStream.marker r)).readAs .nat = some 0 := by
  simp [setup,FourStream.marker,r.isLt]

/-- A non-overlapping schedule of the local source stages. Both main-stream K11 calls
can finish before the reduction stream executes. The first partial is written before
the four K12 puts; the second partial is read from the post-delivery scatter and copied
before GE4. The K12 prefix and tail preserve the same in-flight scheduler state. -/
structure Execution (tma : Bool) (x : Inputs) (w : CellWrites) (initial : DistState)
    (bank0 bank1 putEnd barrier : Config Nat) : Prop where
  native0 : SerialCopy.Round 0 w initial bank0
  native1 : SerialCopy.Round 1 w bank0.mem bank1
  reused : SerialCopy.flagsZero bank1.mem
  reduce0 : ∀ r : Fin 4, placed x r (target r 0) bank1.mem = bank1.mem ∧
    localWords tma x r 0 bank1.mem = some (expected x r 0,FP.round .bf16 .ieeeValue 19)
  puts : Run (launch Bool.true w) ((launch Bool.true w).initial (SerialK12.early x bank1.mem)) SerialK12.puts putEnd
  reduce1 : ∀ r : Fin 4, placed x r (target r 1) putEnd.mem = putEnd.mem ∧
    localWords tma x r 1 putEnd.mem = some (expected x r 1,FP.round .bf16 .ieeeValue 19)
  barrierRun : ∃ cs, Run (launch Bool.true w) {putEnd with mem := SerialK12.late w x putEnd.mem} cs barrier
  normalizedPuts : Run (launch Bool.true w)
    ((launch Bool.true w).initial (SerialK12.late w x (SerialK12.early x bank1.mem))) SerialK12.puts
    {putEnd with mem := SerialK12.late w x putEnd.mem}
  complete : Complete barrier
  waits : ∀ r : Fin 4, (barrier.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)
  inputs : ∀ r k, readBF16 (barrier.mem.cell (FinalFour.slot r k)) = some (SignedOutputs.nodeResult x r k)

private theorem signed_word {x : Inputs} {value : Fin 4 → Fin 4 → Rat}
    (finite : ∀ q r, (x q r).toRat? = some (value q r))
    (inner : SignedOutputs.LocalExact value) (outer : SignedOutputs.NodeExact value)
    (r : Fin 4) (f : Config Nat)
    (word : readBF16 (f.mem.cell (FinalFour.output r)) = some (SignedOutputs.result x r)) :
    SignedOutputs.observation f r = some (SignedOutputs.reference value r) := by
  simp only [SignedOutputs.observation,word]
  have eq : FinalFour.node r = ((@finProdFinEquiv 2 2).symm r).1 := by fin_cases r <;> rfl
  simp only [SignedOutputs.result,eq]
  exact FinalOutput.hierarchical_s7 (nodes := 2) (locals := 2) r (0 : Fin 1) (0 : Fin 1)
    (SignedOutputs.tensor value) (fun q => x q r) (fun q => value q r) (fun q => finite q r)
    (by intro q; simp [SignedOutputs.tensor]) (inner r) (outer r)

/-- Fixed repaired four-PE context, one BF16 word per destination shard.
For arbitrary input bits both rounds and all four K12 deliveries execute. For every
permutation of the four final PID-0 writers, the four physical words are the quoted
source folds. With finite, exact prefixes each equals the signed S7 destination value.
The shared-scheduler embedding of the four native invocations is tracked in #721 under #160. -/
theorem source_stages (tma : Bool) (x : Inputs) (w : CellWrites) (initial : DistState)
    (inputs : SerialCopy.initialized x initial) (z : SerialCopy.flagsZero initial) :
    ∃ a b c s, Execution tma x w initial a b c s ∧
      ∀ order : List (Fin 4), order.Perm FinalFour.allRanks →
        ∃ f, Run (FinalFour.launch tma w) (FinalFour.restart s) (order.map (fun r => .agent (FinalFour.actor r))) f ∧
          Complete f ∧ f.history = s.history ++ order.map FinalFour.occurrence ∧
          (∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (SignedOutputs.result x r)) ∧
          (∀ p, (∀ r, p ≠ FinalFour.output r) → f.mem.cell p = s.mem.cell p) ∧
          ∀ value : Fin 4 → Fin 4 → Rat, (∀ q r, (x q r).toRat? = some (value q r)) →
            SignedOutputs.LocalExact value → SignedOutputs.NodeExact value →
            ∀ r, SignedOutputs.observation f r = some (SignedOutputs.reference value r) := by
  obtain ⟨a,b,ra,rb,zb,placedB,reads⟩ := SerialCopy.two_rounds w initial x inputs z
  obtain ⟨c,cs,s,put,go,done_,copyFrame,normalized,waits,stored,frame⟩ := SerialK12.split w x b.mem
  have placedC : SerialCopy.placedIn x 1 c.mem := fun r q => (copyFrame _ rfl).trans (placedB 1 r q)
  have clear := FinalSchedule.phase_clear (appendRun normalized go) done_
  refine ⟨a,b,c,s,⟨ra,rb,zb,fun r => reads tma r 0,put,fun r =>
    ⟨SerialCopy.adapter_identity placedC r,(SerialCopy.source_on_return placedC tma r).2⟩,
    ⟨cs,go⟩,normalized,done_,waits,SerialK12.final_cells stored frame⟩,?_⟩
  intro order perm
  obtain ⟨f,run,doneF,hist,output,unchanged⟩ :=
    FinalFour.run_permutation (w := w) clear.2 clear.1 (SerialK12.final_payload stored frame tma) order perm
  refine ⟨f,run,doneF,hist,output,unchanged,?_⟩
  intro value finite inner outer r
  exact signed_word finite inner outer r f (output r)

/-- Source execution supplies all four fresh markers and all eight physical
input slots for the one common K12 and final-reader launch. -/
theorem Execution.reader_inputs {tma x w initial a b c s} (source : Execution tma x w initial a b c s)
    (fresh : ∀ r, (initial.cell (FourStream.marker r)).readAs .nat = some 0) :
    let m := SerialK12.late w x (SerialK12.early x b.mem)
    (∀ r, (m.cell (FourStream.marker r)).readAs .nat = some 0) ∧
      ∀ r, FinalFour.afterDelivery tma r m = some (SignedOutputs.result x r) := by
  dsimp only
  obtain ⟨cs,rest⟩ := source.barrierRun
  have normalized := appendRun source.normalizedPuts rest
  constructor
  · intro r
    have notFlag : (FourStream.marker r).region.name ≠ "flag" := by decide +revert
    have notScatter : (FourStream.marker r).region.name ≠ "scatter" := by decide +revert
    have before := (source.native1.outside _ notFlag notScatter).trans (source.native0.outside _ notFlag notScatter)
    rw [SerialK12.normalized_frame (p := FourStream.marker r) (by change "T06.final.stream" ≠ "p2p"; decide)
      (by change "T06.final.stream" ≠ "rs_per_node"; decide),before]
    exact fresh r
  · intro r
    have read : FinalFour.payload tma r s.mem = some (SignedOutputs.result x r) := by
      simp only [FinalFour.payload,wordFrom,source.inputs]
      exact SignedOutputs.final_fold tma _ _
    simpa only [FinalFour.payload,FinalFour.afterDelivery,FinalFour.completed_inputs normalized source.complete] using read

/-- The same post-K11 memory supplies the four normalized physical input
pairs for one unified K12/reader run. PE3 writes before PE0 returns from
GE4. The source-ordered K12 prefix reaches the normalized prefix's exact
configuration when the final local stores and copies have executed. -/
theorem stream_from_source {tma x w initial a b c s} (source : Execution tma x w initial a b c s)
    (fresh : ∀ r, (initial.cell (FourStream.marker r)).readAs .nat = some 0) :
    FourStream.RunWitness tma w (SerialK12.late w x (SerialK12.early x b.mem)) (SignedOutputs.result x) := by
  obtain ⟨zero,values⟩ := source.reader_inputs fresh
  exact FourStream.first_then_all tma w _ _ zero values

/-- In this one unified K12/four-reader execution the physical write before
PE0's return and all four final physical writes decode to the signed reference. -/
theorem early_signed {tma x w initial a b c s} (source : Execution tma x w initial a b c s)
    (fresh : ∀ r, (initial.cell (FourStream.marker r)).readAs .nat = some 0)
    {value : Fin 4 → Fin 4 → Rat} (finite : ∀ q r, (x q r).toRat? = some (value q r))
    (inner : SignedOutputs.LocalExact value) (outer : SignedOutputs.NodeExact value) :
    let l := FourStream.launch tma w
    let m := SerialK12.late w x (SerialK12.early x b.mem)
    ∃ cs ds mid f, Run l (l.initial m) cs mid ∧ mid.pc (proxy 0) = some (.ready 5) ∧
      SignedOutputs.observation mid 3 = some (SignedOutputs.reference value 3) ∧
      Run l mid ds f ∧ Run l (l.initial m) (cs ++ ds) f ∧ Complete f ∧
      ∀ r, SignedOutputs.observation f r = some (SignedOutputs.reference value r) := by
  obtain ⟨cs,ds,mid,f,atMid,paused,word,tail,wholeRun,_,_,done_,all⟩ := stream_from_source source fresh
  exact ⟨cs,ds,mid,f,atMid,paused,signed_word finite inner outer 3 mid word,tail,wholeRun,done_,
    fun r => signed_word finite inner outer r f (all r)⟩

#axiomsClean early_signed
#print_trust_assumptions early_signed
#axiomsClean stream_from_source
#print_trust_assumptions stream_from_source

#axiomsClean source_stages
#print_trust_assumptions source_stages
end VeriTile.Bench.T06.SourceStages
