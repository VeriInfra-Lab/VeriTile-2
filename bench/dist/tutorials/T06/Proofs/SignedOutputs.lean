import bench.dist.tutorials.T06.Proofs.FinalFour
import bench.dist.tutorials.T06.Proofs.SourceWords

namespace VeriTile.Bench.T06.SignedOutputs
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot VeriTile.Tests.T06Order

def nodeResult (x : LocalReduction.Inputs) (r : Fin 4) (n : Fin 2) : Word :=
  FinalOutput.nodeWord (nodes := 2) (locals := 2) (fun q => x q r) r n

def result (x : LocalReduction.Inputs) (r : Fin 4) : Word :=
  addWords ((senders (FinalFour.node r)).map (nodeResult x r))

def localTable (x : LocalReduction.Inputs) : LocalReduction.Partials :=
  fun r => (LocalReduction.expected x r 0,LocalReduction.expected x r 1)

theorem phase_words {x : LocalReduction.Inputs} {init : DistState} {w : CellWrites} {cs f}
    (phase : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial (LocalReduction.handoff init (localTable x))) cs f)
    (complete : Complete f) (r : Fin 4) (k : Fin 2) :
    readBF16 (f.mem.cell (FinalFour.slot r k)) = some (nodeResult x r k) := by
  have h := LocalReduction.completed_handoff init (localTable x) w phase complete
  fin_cases r <;> fin_cases k <;>
    first | exact (h 0).1 | exact (h 0).2 | exact (h 1).1 | exact (h 1).2
          | exact (h 2).1 | exact (h 2).2 | exact (h 3).1 | exact (h 3).2

private theorem input_at (tma : Bool) (beg k : Fin 2) (words : Fin 2 → Word) :
    ((FinalSchedule.sourceState tma beg (words 0) (words 1)).read "p2p" k.val).read .bf16 = some (words k) := by
  let s := FinalSchedule.sourceState tma beg (words 0) (words 1)
  have base : s.read "p2p" k.val = s.init "p2p" k.val := Std.HashMap.getD_empty
  change (s.read "p2p" k.val).read .bf16 = _
  rw [base]
  fin_cases k <;> rfl

open private get_other get_same from bench.dist.tutorials.T05.Proofs.WordLoop in
/-- Both T06:405–406 quotations, specialized exactly as in the final
launch, return the raw BF16 cyclic fold of the two rank-local slots. -/
theorem final_fold (tma : Bool) (beg : Fin 2) (words : Fin 2 → Word) :
    (FinalSchedule.executeAt tma beg (words 0) (words 1)).bind (fun f => (f.read "output" 0).read .bf16) =
      some (addWords ((senders beg).map words)) := by
  let next : Fin 2 := ⟨(beg.val+1)%2, Nat.mod_lt _ (by decide)⟩
  have ring : (senders beg).map words = [words next,words beg] := by fin_cases beg <;> rfl
  rw [ring]
  cases tma with
  | «true» =>
    let s := FinalSchedule.sourceState Bool.true beg (words 0) (words 1)
    obtain ⟨f,run,out,_⟩ := LocalReduction.Wide.tma_of_reads "p2p" Bool.false s beg rfl rfl
      (words next) (words beg) (input_at _ beg next words) (input_at _ beg beg words)
    change (interp (FPValue.partialAlgebra .bf16) (T05.ringAt.mirror "p2p" "output" 1 1 beg.val 2 256 64) s).bind _ = _
    rw [show interp _ (T05.ringAt.mirror "p2p" "output" 1 1 beg.val 2 256 64) s = some f from run]
    exact out
  | «false» =>
    let s := FinalSchedule.sourceState Bool.false beg (words 0) (words 1)
    obtain ⟨f,run,out,_⟩ := LocalReduction.Flat.flat_of_reads "p2p" s beg 16 (by decide) rfl rfl
      (by simp [s,FinalSchedule.sourceState,get_other,get_same]) (by simp [s,FinalSchedule.sourceState,get_same]) (words next) (words beg) (input_at _ beg next words) (input_at _ beg beg words)
    change (interp (FPValue.partialAlgebra .bf16) (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768) s).bind _ = _
    rw [run]; exact out

open private wordFrom from bench.dist.tutorials.T06.Proofs.FinalFour in
theorem actual_payload {x : LocalReduction.Inputs} {init : DistState} {w : CellWrites} {cs f}
    (phase : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial (LocalReduction.handoff init (localTable x))) cs f)
    (complete : Complete f) (tma : Bool) (r : Fin 4) :
    FinalFour.payload tma r f.mem = some (result x r) := by
  simp only [FinalFour.payload,wordFrom,phase_words phase complete]
  exact final_fold tma _ _

#axiomsClean phase_words
#axiomsClean actual_payload

/-- The original 16 words determine all physical output bits of each completing
final schedule, on either of the source-selected branches. -/
theorem physical_words (tma : Bool) (x : LocalReduction.Inputs) (init : DistState) (w : CellWrites) :
    LocalReduction.runLocal tma x init = some (localTable x) ∧
    ∀ cs s, Run (WorldBarrier.launch Bool.true w)
        ((WorldBarrier.launch Bool.true w).initial (LocalReduction.handoff init (localTable x))) cs s →
      Complete s → ∀ ys f, Run (FinalFour.launch tma w) (FinalFour.restart s) ys f → Complete f →
      ∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (result x r) := by
  refine ⟨LocalReduction.runLocal_expected tma x init,?_⟩
  intro cs s phase doneP ys f finish doneF r
  have clear := FinalSchedule.phase_clear phase doneP
  obtain ⟨_,_,_,_,output,_⟩ := FinalFour.all_completed clear.1 (actual_payload phase doneP tma) finish doneF
  exact output r

/-- The signed S7 tensor has one coordinate per destination, indexed by the
original sender and the destination's flattened row in the host input. -/
def tensor (value : Fin 4 → Fin 4 → Rat) : RankTensor 4 (Fin (4*1) × Fin 1) :=
  fun sender ij => (value sender ((@finProdFinEquiv 4 1).symm ij.1).1 : ℝ)

def observation (f : Config Nat) (r : Fin 4) : Option ℝ :=
  ((readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat?).map (fun q : Rat => (q : ℝ))

noncomputable def reference (value : Fin 4 → Fin 4 → Rat) (r : Fin 4) : ℝ :=
  reduceScatter (fun q _ => order (nodes := 2) (locals := 2) q) (tensor value) r (0,0)

def LocalExact (value : Fin 4 → Fin 4 → Rat) : Prop := ∀ (r : Fin 4) (n : Fin 2),
  ExactOrder ((senders ((@finProdFinEquiv 2 2).symm r).2).map fun l => value (finProdFinEquiv (n,l)) r)

def NodeExact (value : Fin 4 → Fin 4 → Rat) : Prop := ∀ r : Fin 4,
  ExactOrder ((senders ((@finProdFinEquiv 2 2).symm r).1).map
    (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => value q r) r))

/-- Both real kernels agree at all four physical output addresses with the
signed S7 reduction of the 16 inputs. Finite decoding and exactness of
all local and node prefixes are the only numerical requirements. The statement
quantifies over every completed pair of the two indicated S4 launches. -/
theorem every_signed_output (tma : Bool) (x : LocalReduction.Inputs) (value : Fin 4 → Fin 4 → Rat)
    (finite : ∀ s d, (x s d).toRat? = some (value s d))
    (inner : LocalExact value) (outer : NodeExact value) (init : DistState) (w : CellWrites) :
    LocalReduction.runLocal tma x init = some (localTable x) ∧
    ∀ cs s, Run (WorldBarrier.launch Bool.true w)
        ((WorldBarrier.launch Bool.true w).initial (LocalReduction.handoff init (localTable x))) cs s →
      Complete s → ∀ ys f, Run (FinalFour.launch tma w) (FinalFour.restart s) ys f → Complete f →
      ∀ r, observation f r = some (reference value r) := by
  obtain ⟨localSource,all⟩ := physical_words tma x init w
  refine ⟨localSource,?_⟩
  intro cs s phase doneP ys f finish doneF r
  have v := all cs s phase doneP ys f finish doneF r
  simp only [observation,v]
  have eq : FinalFour.node r = ((@finProdFinEquiv 2 2).symm r).1 := by fin_cases r <;> rfl
  simp only [result,eq]
  apply FinalOutput.hierarchical_s7 (nodes := 2) (locals := 2) r (0 : Fin 1) (0 : Fin 1)
    (tensor value) (fun q => x q r) (fun q => value q r) (fun q => finite q r) _ (inner r) (outer r)
  intro q
  simp [tensor]

/-- For every raw input, including payloads outside the exact arithmetic
premises, the local and final source bodies successfully execute. One
K12/barrier run returns from all four GE4 waits. Every permutation of
the four final PIDs completes from it with the indicated physical words. -/
theorem completes (tma : Bool) (x : LocalReduction.Inputs) (init : DistState) (w : CellWrites) :
    ∃ cs s, Run (WorldBarrier.launch Bool.true w)
        ((WorldBarrier.launch Bool.true w).initial (LocalReduction.handoff init (localTable x))) cs s ∧
      Complete s ∧ (∀ r : Fin 4, (s.history[53+2*r.val]? >>= Occurrence.event?) =
        some (WorldBarrier.proxy r,WorldBarrier.waitAll)) ∧
      ∀ order : List (Fin 4), order.Perm FinalFour.allRanks →
        ∃ f, Run (FinalFour.launch tma w) (FinalFour.restart s) (order.map (fun r => .agent (FinalFour.actor r))) f ∧
          Complete f ∧ f.history = s.history ++ order.map FinalFour.occurrence ∧
          (∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (result x r)) ∧
          (∀ p, (∀ r, p ≠ FinalFour.output r) → f.mem.cell p = s.mem.cell p) := by
  obtain ⟨cs,s,phase,doneP,_,_,waits,_⟩ :=
    WorldBarrier.complete_world w (LocalReduction.handoff init (localTable x))
  refine ⟨cs,s,phase,doneP,waits,?_⟩
  have clear := FinalSchedule.phase_clear phase doneP
  exact FinalFour.run_permutation clear.2 clear.1 (actual_payload phase doneP tma)

#axiomsClean completes
#axiomsClean physical_words
#axiomsClean every_signed_output
#print_trust_assumptions every_signed_output

end VeriTile.Bench.T06.SignedOutputs
