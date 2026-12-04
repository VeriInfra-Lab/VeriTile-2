import bench.dist.tutorials.T06.Proofs.FourRace
import bench.dist.tutorials.T06.Proofs.FourSafety
import bench.dist.tutorials.T06.Proofs.SourceStages

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16

/-- The signed S4 judgment on the one common four-rank launch, for both
quoted final kernels. Every completion places all four raw results and
the constructed race-free completion runs the actual readers. -/
theorem four_implements {tma : Bool} {w : CellWrites} {init : DistState} {v : Fin 4 → Word}
    (fresh : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (values : ∀ r, FinalFour.afterDelivery tma r init = some (v r)) :
    ImplementsAll (launch tma w) init (fun f => ∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (v r)) ∧
      Completes (launch tma w) init := by
  have drf := four_drf (w := w) fresh values
  obtain ⟨cs,ds,mid,f,_,_,_,_,whole,_,_,done_,_⟩ := first_then_all tma w init v fresh values
  refine ⟨⟨⟨stream_sound tma w,drf,fun _ _ run => stream_no_fault fresh values run⟩,?_⟩,
    cs ++ ds,f,whole,done_,drf _ _ whole⟩
  intro ss final run allDone r
  obtain ⟨_,_,_,_,_,_,_,_,_,word⟩ := all_completed_outputs v fresh values run allDone r
  exact word

#axiomsClean four_implements
#print_trust_assumptions four_implements
end VeriTile.Bench.T06.FourStream

namespace VeriTile.Bench.T06.SourceStages
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 LocalReduction SignedOutputs
open private signed_word from bench.dist.tutorials.T06.Proofs.SourceStages

/-- On the repaired two-node, two-local-rank, one-word-per-shard source
geometry, the real two K11/copy rounds and quoted local reductions supply
the initial memory of the common K12-to-four-reader launch. All its finite
prefixes are safe, every completion satisfies the four S7 coordinates,
and a race-free completion exists. K11 calls use their invocation-local
CTA state and persistent physical flags as in Execution. -/
theorem source_model (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState)
    (value : Fin 4 → Fin 4 → Rat) (finite : ∀ q r, (x q r).toRat? = some (value q r))
    (inner : LocalExact value) (outer : NodeExact value) :
    ∃ a b c s, Execution tma x w (setup x ambient) a b c s ∧
      let l := FourStream.launch tma w
      let m := SerialK12.late w x (SerialK12.early x b.mem)
      ImplementsAll l m (fun f => ∀ r, observation f r = some (reference value r)) ∧ Completes l m := by
  obtain ⟨a,b,c,s,source,_⟩ := source_stages tma x w _ (setup_inputs x ambient) (setup_flags x ambient)
  obtain ⟨fresh,accepted⟩ := source.reader_inputs (setup_markers x ambient)
  obtain ⟨all,done_⟩ := FourStream.four_implements (w := w) fresh accepted
  exact ⟨a,b,c,s,source,⟨all.1,fun cs f run complete r =>
    signed_word finite inner outer r f (all.2 cs f run complete r)⟩,done_⟩

#axiomsClean source_model
#print_trust_assumptions source_model
end VeriTile.Bench.T06.SourceStages
