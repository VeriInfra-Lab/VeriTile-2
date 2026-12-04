import bench.dist.tutorials.T06.Proofs.SignedOutputs
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06SignedOutputs
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open SignedOutputs

private def value (s d : Fin 4) : Rat := ((s.val+1)*(d.val+1) : Nat)
private def inputs (s d : Fin 4) : Word := FP.round .bf16 .ieeeValue (value s d)
private def init := { (DistState.single default) with numRanks := 4 }

private theorem finite (s d : Fin 4) : (inputs s d).toRat? = some (value s d) := by
  fin_cases s <;> fin_cases d <;> decide +kernel

private theorem inner : LocalExact value := by
  intro r n
  fin_cases r <;> fin_cases n <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem outer : NodeExact value := by
  intro r
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

/-- Four GE4 waits fire and the subsequent real stores decode to signed S7
on all four PEs in one completed successor execution, for either dispatch. -/
theorem client (tma : Bool) :
    ∃ cs s, Run (WorldBarrier.launch Bool.true putCellWrites)
        ((WorldBarrier.launch Bool.true putCellWrites).initial (LocalReduction.handoff init (localTable inputs))) cs s ∧
      Complete s ∧ (∀ r : Fin 4, (s.history[53+2*r.val]? >>= Occurrence.event?) =
        some (WorldBarrier.proxy r,WorldBarrier.waitAll)) ∧
      ∃ f, Run (FinalFour.launch tma putCellWrites) (FinalFour.restart s)
        (FinalFour.allRanks.map fun r => .agent (FinalFour.actor r)) f ∧
        Complete f ∧ ∀ r, observation f r = some (reference value r) := by
  obtain ⟨cs,s,phase,phaseDone,waits,orders⟩ := completes tma inputs init putCellWrites
  obtain ⟨f,finish,doneF,_,_,_⟩ := orders FinalFour.allRanks (.refl _)
  exact ⟨cs,s,phase,phaseDone,waits,f,finish,doneF,
    (every_signed_output tma inputs value finite inner outer init putCellWrites).2 cs s phase phaseDone _ _ finish doneF⟩

/-- Apply the universal classification to a client's actual completed phase
and any completed four-CTA continuation, preserving its whole physical frame. -/
example (tma : Bool) {cs s ys f}
    (phase : Run (WorldBarrier.launch Bool.true putCellWrites)
        ((WorldBarrier.launch Bool.true putCellWrites).initial (LocalReduction.handoff init (localTable inputs))) cs s)
    (phaseDone : Complete s) (finish : Run (FinalFour.launch tma putCellWrites) (FinalFour.restart s) ys f)
    (doneF : Complete f) :
    ∃ order : List (Fin 4), order.Perm FinalFour.allRanks ∧ ys = order.map (fun r => .agent (FinalFour.actor r)) ∧
      f.history = s.history ++ order.map FinalFour.occurrence ∧
      (∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (result inputs r)) ∧
      (∀ p, (∀ r, p ≠ FinalFour.output r) → f.mem.cell p = s.mem.cell p) :=
  FinalFour.all_completed (FinalSchedule.phase_clear phase phaseDone).1
    (actual_payload phase phaseDone tma) finish doneF

-- This invokes both source kernels through the input matrix and retains the
-- completed-run certificate attached to the physical final readback.
private def measured (tma : Bool) (x : LocalReduction.Inputs) : Option (List (Option Rat)) := do
  let table ← LocalReduction.runLocal tma x init
  let words ← FinalFour.handoff tma putCellWrites (LocalReduction.handoff init table)
  return (List.finRange 4).map fun r => (words.val r).toRat?

#guard measured Bool.true inputs == some [some 10,some 20,some 30,some 40]
#guard measured Bool.false inputs == some [some 10,some 20,some 30,some 40]

private def changed (s d : Fin 4) := if s=3 ∧ d=0 then FP.round .bf16 .ieeeValue 10 else inputs s d
#guard measured Bool.true changed == some [some 16,some 20,some 30,some 40]
#guard measured Bool.false changed == some [some 16,some 20,some 30,some 40]

-- Losing local prefix exactness changes destination three from rational 2 to BF16 1.
private def cancelled (s d : Fin 4) := if d=3 then
  FP.round .bf16 .ieeeValue (if s=0 then 256 else if s=2 then -256 else 1) else inputs s d
#guard measured Bool.true cancelled == some [some 10,some 20,some 30,some 1]
#guard measured Bool.false cancelled == some [some 10,some 20,some 30,some 1]
example : (VeriTile.Tests.T06Order.order (nodes := 2) (locals := 2) 3).eval
    (fun s => (if s=0 then 256 else if s=2 then -256 else 1 : Rat)) = 2 := by decide +kernel

#axiomsClean client
#print_trust_assumptions client
end VeriTile.Tests.T06SignedOutputs
