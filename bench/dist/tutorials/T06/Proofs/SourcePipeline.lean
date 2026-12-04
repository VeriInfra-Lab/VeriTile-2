import bench.dist.tutorials.T06.Proofs.LocalReduction
import bench.dist.tutorials.T06.Proofs.FinalSchedule

namespace VeriTile.Bench.T06.Pipeline
open VeriTile.Dist VeriTile.Triton VeriTile.Interp VeriTile.Bench.T05.BF16

/-- Run the selected local kernels from rank-indexed inputs, deliver their
computed words, and execute the same hardware-selected final branch at PE3.
The return value carries proofs of a complete physical run and of final
readback after any completion of the K12 phase. -/
def execute (tma : Bool) (x : LocalReduction.Inputs) (init : DistState) (w : CellWrites) :
    Option {v : Word // ∃ table, LocalReduction.runLocal tma x init = some table ∧
      let placed := LocalReduction.handoff init table
      let phase := WorldBarrier.launch Bool.true w
      (∀ cs f, Run phase (phase.initial placed) cs f → Complete f → FinalSchedule.FinalRun tma w f v) ∧
        ∃ cs f, Run phase (phase.initial placed) cs f ∧ Complete f ∧
          (∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) =
            some (WorldBarrier.proxy r,WorldBarrier.waitAll)) ∧ FinalSchedule.FinalRun tma w f v } :=
  match LocalReduction.runLocal tma x init with
  | none => none
  | some table =>
    (FinalSchedule.handoff tma w (LocalReduction.handoff init table)).map fun v =>
      ⟨v.val, table,rfl,v.property.1,by
        obtain ⟨cs,f,phase,done_,waits,_,finish_⟩ := v.property.2
        exact ⟨cs,f,phase,done_,waits,finish_⟩⟩


/-- The computed word fixes the actual PE3 output of *every* completing
final continuation of *every* completing phase in its certificate. The
final segment appends to the same history and preserves every other cell. -/
theorem all_readbacks {tma x init w} (value : Word) (table : LocalReduction.Partials)
    (localRun : LocalReduction.runLocal tma x init = some table)
    (finalSource : FinalSchedule.sourceAfterDelivery tma (LocalReduction.handoff init table) = some value)
    {cs mem ys final}
    (phase : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial (LocalReduction.handoff init table)) cs mem)
    (phaseDone : Complete mem)
    (finish_ : Run (FinalSchedule.launch tma w) (FinalSchedule.resume mem) ys final) (done_ : Complete final) :
    (∀ r, LocalReduction.localRow tma x r init = some (table r)) ∧
    readBF16 (final.mem.cell FinalSchedule.output) = some value ∧
    final.history = mem.history ++ [.segment FinalSchedule.actor FinalSchedule.reads FinalSchedule.writes] ∧
    ∀ p, p ≠ FinalSchedule.output → final.mem.cell p = mem.mem.cell p := by
  obtain ⟨_,hist,v,computed,cell,frame⟩ :=
    FinalSchedule.all_completed (FinalSchedule.phase_clear phase phaseDone).1 finish_ done_
  have fromSource := FinalSchedule.phase_inputs tma w (LocalReduction.handoff init table) phase phaseDone
  rw [finalSource,computed] at fromSource
  exact ⟨LocalReduction.row_of_run localRun,cell.trans fromSource,hist,frame⟩

#axiomsClean execute
#axiomsClean all_readbacks
#print_trust_assumptions all_readbacks
end VeriTile.Bench.T06.Pipeline
