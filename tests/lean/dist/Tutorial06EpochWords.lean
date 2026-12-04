import bench.dist.tutorials.T06.Proofs.EpochWords
import tests.lean.dist.Tutorial06NativeWorld

namespace VeriTile.Tests.T06EpochWords
open VeriTile.Dist VeriTile.Bench.T06 NativeBank NativeBank.Epochs
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private balance from bench.dist.tutorials.T06.Proofs.NativeBankWords
open private init zero from tests.lean.dist.Tutorial06NativeWorld

private theorem appendCalls [NativeSite.Placement] {w a b c xs ys}
    (r : RunCalls w a xs b) (t : RunCalls w b ys c) : RunCalls w a (xs++ys) c := by
  induction r with
  | nil => exact t
  | cons step _ ih => exact .cons step (ih t)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
private theorem observations (node : Fin 2) :
    letI : NativeSite.Placement := ⟨node⟩
    wordWrites (NativeSite.word 1 0) overlapPrefix = [Bool.true,Bool.false,Bool.true] ∧
      ∀ d s, wordWrites (NativeSite.word d s) (overlapPrefix ++ overlapTail) =
        [Bool.true,Bool.false,Bool.true,Bool.false] := by
  fin_cases node <;> refine ⟨by decide +kernel,?_⟩
  all_goals intro d s; fin_cases d <;> fin_cases s <;> decide +kernel

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- Thread 127 skipped both CAS loops. Its GE128 actually fires in the
second call, at its invocation-qualified phase on either physical node. -/
theorem last_lane_wait_fired (node : Fin 2) :
    letI : NativeSite.Placement := ⟨node⟩
    (NativeBank.actor 1 127,Event.wait (.phase (NativeSite.cta 1) 1) .ge 128 (.atomic .cta .acquire)) ∈
      visible (overlapPrefix ++ overlapTail) := by
  fin_cases node <;> decide +kernel

/-- On either node the second publication becomes visible while one PE is
still in its previous CTA phase. Both calls observe the same outstanding 1.
After the actual remaining GE128 returns, two publish/reset pairs are visible
on every flag and both physical views read back zero. -/
theorem overlap_client (node : Fin 2) :
    letI : NativeSite.Placement := ⟨node⟩
    ∃ mid f, RunCalls putCellWrites (initial putCellWrites init) overlapPrefix mid ∧
      RunCalls putCellWrites mid overlapTail f ∧ mid.entered 0 = Bool.true ∧ mid.entered 1 = Bool.false ∧
      (visible overlapPrefix).filterMap (flagEvent (NativeSite.word 1 0)) = [Bool.true,Bool.false,Bool.true] ∧
      (∀ e, ((mid.invocation e).mem.cell (NativeSite.word 1 0)).readAs .nat = some 1) ∧
      (∀ e, Complete (f.invocation e)) ∧
      (∀ d s, (visible (overlapPrefix ++ overlapTail)).filterMap (flagEvent (NativeSite.word d s)) =
        [Bool.true,Bool.false,Bool.true,Bool.false]) ∧
      ∀ d s e, wordState (NativeSite.word d s)
        {(f.invocation e) with history := qualifiedHistory (overlapPrefix ++ overlapTail)} ∧
        ((f.invocation e).mem.cell (NativeSite.word d s)).readAs .nat = some 0 := by
  letI : NativeSite.Placement := ⟨node⟩
  obtain ⟨mid,f,x,y,on,off,_,_,one0,one1,complete,_,_⟩ := overlap putCellWrites init (zero node)
  refine ⟨mid,f,x,y,on,off,(visible_writes _ _).trans (observations node).1,?_,complete,
    fun d s => (visible_writes _ _).trans ((observations node).2 d s),?_⟩
  · intro e; fin_cases e; exact one0; exact one1
  · intro d s e
    have rr := appendCalls x y
    obtain ⟨b,alt,m⟩ := Epochs.all_word_prefixes (zero node) rr d s
    rw [(observations node).2 d s] at alt
    refine ⟨wordState_of_run (zero node) rr d s e,?_⟩
    cases b
    · exact m e
    · have bad := balance alt
      simp at bad

/-- Delete precisely the old call's (destination 1, sender 0) reset.
The new publication would follow an unconsumed publication on the same
physical word. No execution of this schedule can reach the checkpoint. -/
def withoutReset : List Command := overlapPrefix.filter fun c =>
  match c with
  | .move e (.reset r t) => !(e == 0 && r == 1 && t == 0)
  | _ => Bool.true

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem missing_reset_blocked (node : Fin 2) :
    letI : NativeSite.Placement := ⟨node⟩
    ¬ ∃ mid, RunCalls putCellWrites (initial putCellWrites init) withoutReset mid := by
  letI : NativeSite.Placement := ⟨node⟩
  have twice : wordWrites (NativeSite.word 1 0) withoutReset = [Bool.true,Bool.true] := by
    fin_cases node <;> decide +kernel
  rintro ⟨mid,run⟩
  obtain ⟨bit,alt,_⟩ := Epochs.all_word_prefixes (zero node) run 1 0
  rw [twice] at alt
  have impossible := balance alt
  cases bit <;> simp at impossible

#axiomsClean last_lane_wait_fired
#axiomsClean missing_reset_blocked
example := overlap_client 0
example := overlap_client 1

#axiomsClean overlap_client
#print_trust_assumptions overlap_client
end VeriTile.Tests.T06EpochWords
