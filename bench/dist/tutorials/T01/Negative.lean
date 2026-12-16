import bench.dist.tutorials.T01.Proofs.OriginalRace
import tests.lean.dist.ScopeCheckTutorial01

/-! K-T01.3 (#150): negative results for the original T01 kernel.

1. **Compiled original, S5 check with the failing edge named.** On the twelve-choice run
   `runB` of `originalHostLaunch .eq physicalWriter` from `hostState` (#1375), the signed
   S5 extraction `ScopeCheckTutorial01.extract` finds exactly one scope reliance: PE0 CTA0's
   system-release SET 1 of PE1 `signal[0]` (T01:109-116), read by PE1 CTA16's gpu-acquire
   EQ1 wait (T01:126-133), relied on for PE1 `queue[0]`. The signed checker
   `scopeConsistent` rejects it. The same run has a data race at that edge
   (`OriginalRace.race_signal`). With Appendix A change 1 on the same edge (the wait at
   system scope) the checker admits it.
2. **Appendix A ablation on the signed hand trace** (`ScopeCheckTutorial01.variant`, EQ and
   GE). Without change 1 (waits back to `gpu`, fences kept) all three handoffs fail again.
   Without change 2 (no fence before the notifies, `sys` waits kept) all three still pass:
   W2 gives the helper no synchronization edge, so neither the checker nor the
   happens-before relation sees change 2. Change 3 (the store address through the
   token-consuming alias) emits no event and is not an HB edge, so it is not visible either.

Not shown here: a completed run of the original with a wrong final output. The S4 `step`
semantics interleaves with one value per cell, so a scope defect shows as a race or a failed
scope check, not as a different final state. The C-I2.1 explorer
(`tests/lean/DistExploreTutorial01.lean`, by `#guard`) finds only the correct final state for the
original on the one-slot hand instance. A data race of the CUDA C++ model is undefined behaviour,
which this model reports as an execution failure (`documents/dist/LitmusTable.md`, "Outcomes";
#14). So `original_negative` is the model's form of "the original may produce any output".
All results are for EQ on `hostState` (item 1) or the one-slot hand trace (item 2); they make
no hardware claim. -/
namespace VeriTile.Bench.T01.Negative
open VeriTile.Dist VeriTile.Bench.T01.Fixed Execution VeriTile.Bench.T01.Original
open VeriTile.Tests

/-- PE1 `queue[0]`, the payload cell of the first handoff (`Tutorial01.queue`). -/
def queue0 : Addr := ⟨.global 1, "queue", 0⟩

theorem queue0_eq : queue0 = Tutorial01.queue := rfl

/-- The word and phase events of `runB`, in order: the producer's wait for the empty slot,
its CTA barrier, its NVSHMEM fence and SET 1, then the consumer's wait for the full slot. -/
theorem c12_trace : c12.trace =
    [waitEmpty, arrive, awaitPhase, shmemFence, setFull, waitFull].map fun e => (e.actor, e.event) := by
  simp only [c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, trace_afterFire, trace_afterSeg]
  simp [c0, Launch.initial, Machine.trace, waitEmpty, arrive, awaitPhase, shmemFence, setFull,
    waitFull]

/-- The failing edge of the S5 check on the compiled original. -/
def failingEdge : ScopeReliance := ⟨queue0, (producer0, setFull.event), (consumer0, waitFull.event)⟩

/-- The original fails the S5 scope-consistency check on `runB`, and `failingEdge` is the
only reliance the extraction finds. The run ends right after the first full-slot handoff, and
the producer's EQ0 wait reads the initial zero with no writer, so this prefix contains one
reliance. The empty-slot edge (consumer to next producer) also fails, on the signed hand trace
(`ScopeCheckTutorial01.original_handoffs`). -/
theorem original_scope_edge :
    ScopeCheckTutorial01.extract queue0 [] c12.trace = some [failingEdge] ∧
      scopeConsistent .global [failingEdge] = Bool.false := by
  rw [c12_trace]
  exact ⟨rfl, by decide⟩

/-- One concrete interleaving that the model permits (`runB`, twelve choices): its only scope
reliance fails the S5 check and its history has a data race at the same edge. -/
theorem original_negative :
    Run (originalHostLaunch .eq ConsumerOutput.physicalWriter)
      ((originalHostLaunch .eq ConsumerOutput.physicalWriter).initial hostState)
      (List.replicate 10 (.agent producer0) ++ [.agent consumer0, .agent consumer0]) c12 ∧
    ScopeCheckTutorial01.extract queue0 [] c12.trace = some [failingEdge] ∧
    scopeConsistent .global [failingEdge] = Bool.false ∧
    DataRace (originalHostLaunch .eq ConsumerOutput.physicalWriter) c12.history :=
  ⟨runB, original_scope_edge.1, original_scope_edge.2, race_signal⟩

/-- Appendix A change 1 on the same edge: a system-scope wait is admitted. -/
theorem scope_fix_admits_edge :
    scopeConsistent .global
      [{ failingEdge with reader := (consumer0, .wait (.word peerSignal) .eq 1 (.atomic .sys .acquire)) }] =
      Bool.true := by
  decide

/-- Appendix A without change 1 (both waits back to `gpu`, the fences kept): all three
handoffs of the hand trace fail again, under EQ and GE. -/
theorem without_scope_fix : ∀ cmp ∈ [Cmp.eq, .ge],
    ScopeCheckTutorial01.results (ScopeCheckTutorial01.variant .gpu .gpu (ScopeCheckTutorial01.original cmp)) =
      some (ScopeCheckTutorial01.expected Bool.false Bool.false) := by
  decide

/-- Appendix A without change 2 (no fence before the notifies, `sys` waits kept): all three
handoffs still pass, so removing change 2 reproduces no failure in the model. -/
theorem without_fence_fix : ∀ cmp ∈ [Cmp.eq, .ge],
    ScopeCheckTutorial01.results ((ScopeCheckTutorial01.variant .sys .sys (ScopeCheckTutorial01.original cmp)).filter
      fun x => x.2 != .fence .plain) = some (ScopeCheckTutorial01.expected Bool.true Bool.true) := by
  decide

#axiomsClean original_scope_edge
#axiomsClean original_negative
#axiomsClean scope_fix_admits_edge
#axiomsClean without_scope_fix
#axiomsClean without_fence_fix
#print_trust_assumptions original_negative

end VeriTile.Bench.T01.Negative
