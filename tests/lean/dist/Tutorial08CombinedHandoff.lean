import bench.dist.tutorials.T08.Proofs.CombinedHandoff
import tests.lean.dist.FetchAddObservation

/-! Concrete public client for Tutorial 08's single combined four-actor S4 launch
(`CombinedHandoff.launch`), under owner decision Q6(a) (one call starting from cleared
`counter`, `ready`, and `mesh_stream_completion` flags).

Verifies:
- All-schedule `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix` reading
  concrete BF16 `37` at `C[0]` and `41` at `C[256]` (replacing initial sentinel `19`),
  with end-to-end `HB` from BOTH producer tile stores to `engine`'s read in ONE committed run.
- Negative check 1 (`early_consumer_blocked`): with `counter = 0` or `counter = 1` (< 2),
  `waiter`'s `EQ 1` and `engine`'s `GE 1` cannot fire and `engine` has not read `C`.
- Negative check 2 (`stale_ready_reads_sentinel`): with stale `ready = 1`, `waiter` and
  `engine` complete and observe the stale sentinel `19` at both `C[0]` and `C[256]` before
  either producer CTA executes. -/

namespace VeriTile.Tests.T08CombinedHandoff
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T08
open K19Repair PublicationFootprint MeshPublication Scheduled MeshHandoff CombinedHandoff
noncomputable section

private def tiles : Bool → Tile .bf16 [128, 256] :=
  fun second => ⟨fun _ => if second then some 41 else some 37⟩

private def w : CellWrites := FetchAddObservation.putCellWrites

private def clearedMem : DistState :=
  { DistState.single default with
    numRanks := 2
    cell := fun p => if p.region = "c" then .of .bf16 (some 19) else .of .nat 0 }

private theorem cleared_ok : ClearedFlags clearedMem := ⟨rfl, rfl, rfl⟩

private def staleMem : DistState :=
  { clearedMem with
    cell := fun p => if p = ready then .of .nat 1 else clearedMem.cell p }

/-- Full single-call combined launch theorem: all-schedule `ImplementsAll`, `Completes`,
`CanCompleteFromEveryPrefix`, concrete BF16 readbacks `37` and `41` (replacing sentinel `19`),
and end-to-end `HB` from both producer CTAs' stores to `engine`'s read in one run. -/
theorem combined_single_call
    (order : Assumption.same_rank_current_stream_order MeshHandoff.use_) :
    let init := atStoreCut clearedMem tiles
    init.cell (payload Bool.false) = .of .bf16 (some 19) ∧
    init.cell (payload Bool.true) = .of .bf16 (some 19) ∧
    ImplementsAll (CombinedHandoff.launch w) init (fun f =>
      f.mem.cell (payload Bool.false) = .of .bf16 (some 37) ∧
      f.mem.cell (payload Bool.true) = .of .bf16 (some 41) ∧
      f.mem.cell Overlap.counter = .of .nat 2 ∧
      f.mem.cell ready = .of .nat 1 ∧
      f.mem.cell privateWord = .of .nat 1) ∧
    Completes (CombinedHandoff.launch w) init ∧
    CanCompleteFromEveryPrefix (CombinedHandoff.launch w) init ∧
    ∃ cs f readPos,
      Run (CombinedHandoff.launch w) ((CombinedHandoff.launch w).initial init) cs f ∧
      Complete f ∧ ¬ DataRace (CombinedHandoff.launch w) f.history ∧
      f.history[readPos]? = some (.segment engine readSet ∅) ∧
      (∀ q : Bool, ∃ stPos ws,
        f.history[stPos]? = some (.segment (actor q) ∅ ws) ∧
        payload q ∈ ws ∧
        HB (CombinedHandoff.launch w) f.history (payload q) stPos readPos) ∧
      f.mem.cell (payload Bool.false) = .of .bf16 (some 37) ∧
      f.mem.cell (payload Bool.true) = .of .bf16 (some 41) := by
  have hVal0 : firstValue (tiles Bool.false) = .of .bf16 (some 37) := by
    simp [firstValue, tiles]; rfl
  have hVal1 : firstValue (tiles Bool.true) = .of .bf16 (some 41) := by
    simp [firstValue, tiles]; rfl
  have hImpl0 := combined_implements_all w clearedMem tiles cleared_ok order
  have hImpl : ImplementsAll (CombinedHandoff.launch w) (atStoreCut clearedMem tiles) (fun f =>
      f.mem.cell (payload Bool.false) = .of .bf16 (some 37) ∧
      f.mem.cell (payload Bool.true) = .of .bf16 (some 41) ∧
      f.mem.cell Overlap.counter = .of .nat 2 ∧
      f.mem.cell ready = .of .nat 1 ∧
      f.mem.cell privateWord = .of .nat 1) := by
    refine ⟨hImpl0.1, fun cs f run done_ => ?_⟩
    simpa only [hVal0, hVal1] using hImpl0.2 cs f run done_
  have hComp := combined_completes w clearedMem tiles cleared_ok order
  have hEvery := combined_can_complete_from_every_prefix w clearedMem tiles cleared_ok
  obtain ⟨cs, f, run, done_, noRace⟩ := hComp
  obtain ⟨readPos, hRead⟩ := combined_completed_has_read w clearedMem tiles cleared_ok run done_
  have hPost := hImpl.2 cs f run done_
  refine ⟨rfl, rfl, hImpl, ⟨cs, f, run, done_, noRace⟩, hEvery, cs, f, readPos, run, done_, noRace,
    hRead, fun q => combined_hb w clearedMem tiles cleared_ok order run hRead (payload q) q,
    hPost.1, hPost.2.1⟩

/-- Negative check 1 (#165 acceptance): at launch (`counter = 0 < 2`), `waiter`'s `EQ 1`
and `engine`'s `GE 1` cannot fire, and `engine` has not read `C`. -/
theorem early_consumer_blocked :
    let init := atStoreCut clearedMem tiles
    let s0 := (CombinedHandoff.launch w).initial init
    (¬ ∃ m ps v, Fire (CombinedHandoff.launch w) s0.toMachine waitEmit m ps v) ∧
    (¬ ∃ m ps v, Fire (CombinedHandoff.launch w) s0.toMachine acqEmit m ps v) ∧
    (∀ (j : Nat), s0.history[j]? ≠ some (.segment engine readSet ∅)) :=
  no_early_consumer w clearedMem tiles cleared_ok (.nil _) rfl (by decide)

/-- Negative check 2 (owner Q6(a)): with stale `ready = 1`, `waiter` and `engine` complete
and read the pre-GEMM sentinel `19` at both `C[0]` and `C[256]` before either producer runs. -/
theorem stale_ready_reads_sentinel :
    ∃ cs f,
      Run (CombinedHandoff.launch w) ((CombinedHandoff.launch w).initial (atStoreCut staleMem tiles)) cs f ∧
      f.pc (actor Bool.false) = some (.ready (.tile Bool.false)) ∧
      f.pc (actor Bool.true) = some (.ready (.tile Bool.true)) ∧
      f.pc engine = none ∧
      f.history[6]? = some (.segment engine readSet ∅) ∧
      f.mem.cell (payload Bool.false) = .of .bf16 (some 19) ∧
      f.mem.cell (payload Bool.true) = .of .bf16 (some 19) := by
  obtain ⟨cs, f, run, hp0, hp1, he, hread, hc0, hc1⟩ :=
    stale_flag_allows_early_read w staleMem tiles (by simp [staleMem])
      (by simp [staleMem, clearedMem, (by decide : privateWord ≠ ready), (by decide : privateWord.region ≠ "c")])
  refine ⟨cs, f, run, hp0, hp1, he, hread, ?_, ?_⟩
  · simpa [staleMem, clearedMem, (by decide : payload Bool.false ≠ ready), (by decide : (payload Bool.false).region = "c")] using hc0
  · simpa [staleMem, clearedMem, (by decide : payload Bool.true ≠ ready), (by decide : (payload Bool.true).region = "c")] using hc1

#axiomsClean combined_single_call
#axiomsClean early_consumer_blocked
#axiomsClean stale_ready_reads_sentinel
#print_trust_assumptions combined_single_call
#print_trust_assumptions early_consumer_blocked
#print_trust_assumptions stale_ready_reads_sentinel
end
end VeriTile.Tests.T08CombinedHandoff
