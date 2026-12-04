import bench.dist.tutorials.T06.Proofs.SignedOutputs
import bench.dist.tutorials.T06.Proofs.StreamCompletion

namespace VeriTile.Bench.T06.SignedOutputs
open VeriTile.Triton VeriTile.Dist VeriTile.Interp VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot VeriTile.Tests.T06Order
open ReturnToReader

/-- The private stream marker lies outside both host reduction buffers. -/
theorem handoff_marker (x : LocalReduction.Inputs) (init : DistState) :
    (LocalReduction.handoff init (localTable x)).cell marker = init.cell marker := by rfl'

/-- The eight computed local words supply the exact two physical operands
consumed by PE3's final program on either source branch. -/
theorem source_word (tma : Bool) (x : LocalReduction.Inputs) (init : DistState) :
    FinalSchedule.sourceAfterDelivery tma (LocalReduction.handoff init (localTable x)) = some (result x 3) := by
  have remote := (LocalReduction.source_slots init (localTable x) 1).1
  have localWord := (LocalReduction.source_slots init (localTable x) 3).2
  change readBF16 ((LocalReduction.handoff init (localTable x)).cell pe1Source) = some (nodeResult x 3 0) at remote
  change readBF16 ((LocalReduction.handoff init (localTable x)).cell pe3Local) = some (nodeResult x 3 1) at localWord
  simp only [FinalSchedule.sourceAfterDelivery,remote,localWord]
  exact final_fold tma 1 (nodeResult x 3)

/-- Local source evaluation, followed by the single K12/PE3 reader launch.
Every completing interleaving writes the original tensor's signed PE3
coordinate under the two-level exactness assumptions. -/
theorem stream_signed (tma : Bool) (x : LocalReduction.Inputs) (value : Fin 4 → Fin 4 → Rat)
    (finite : ∀ s d, (x s d).toRat? = some (value s d))
    (inner : LocalExact value) (outer : NodeExact value) (init : DistState) (w : CellWrites)
    (zero : (init.cell marker).readAs .nat = some 0) :
    LocalReduction.runLocal tma x init = some (localTable x) ∧
      let l := launch tma w
      let placed := LocalReduction.handoff init (localTable x)
      (∃ cs f, Run l (l.initial placed) cs f ∧ Complete f) ∧
      ∀ cs f, Run l (l.initial placed) cs f → Complete f →
        observation f 3 = some (reference value 3) ∧
        ∃ (j rd : Nat) (a : Agent) (n : Nat), f.history[j]? = some (.delivered a (WorldBarrier.transfer 1) n) ∧
          f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) ∧ HB l f.history pe3Remote j rd := by
  have zero' := (congrArg (fun c => c.readAs .nat) (handoff_marker x init)).trans zero
  have src := source_word tma x init
  obtain ⟨cs,f,run,done_,_⟩ := complete_reader (w := w) zero' src
  refine ⟨LocalReduction.runLocal_expected tma x init,⟨cs,f,run,done_⟩,?_⟩
  intro ss final phase fin
  obtain ⟨cell,_,_,_,rd,j,a,n,_,_,_,_,_,_,atR,atJ,hb⟩ := all_complete_reads zero' src phase fin
  refine ⟨?_,⟨j,rd,a,n,atJ,atR,hb⟩⟩
  change readBF16 (final.mem.cell (FinalFour.output 3)) = some (result x 3) at cell
  simp only [observation,cell]
  exact FinalOutput.hierarchical_s7 (nodes := 2) (locals := 2) 3 (0 : Fin 1) (0 : Fin 1)
    (tensor value) (fun q => x q 3) (fun q => value q 3) (fun q => finite q 3)
    (by intro q; simp [tensor]) (inner 3) (outer 3)

#axiomsClean stream_signed
#print_trust_assumptions stream_signed
end VeriTile.Bench.T06.SignedOutputs
