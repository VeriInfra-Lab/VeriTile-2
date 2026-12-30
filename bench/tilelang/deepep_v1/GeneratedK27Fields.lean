import bench.tilelang.deepep_v1.GeneratedK27Wrap
import bench.tilelang.deepep_v1.UnrollScopedReach
import bench.tilelang.deepep_v1.GeneratedK27Clear
import bench.tilelang.deepep_v1.GeneratedK27ScanQuiet

/-! # #2597 K27: the `SoundLaunch` fields of the generated launch at reachable states

UNSIGNED, CANDIDATE, NO CLAIM. No ledger row, signed statement or frozen definition changes.

`UnrollScopedReach` (#2804 P13) proves, for every launch whose started agents run the loop-walk
program `Unroll.program` of a worker acting as themselves (round 8: the launch runs it since #2946), that every reachable program state has scoped names and that every
group it issues is a singleton of its own agent. This module applies it to `genK27Launch`. It
covers every started thread: the clear arm of CTA `0` and the scan arm of CTAs `1..C`.

- `scoped_frame0`, `scoped_frameW`, `genK27_unrollStarts`: every thread of every CTA starts on
  scoped names (its exchange cells, then the launch frame), under the named premise `K27Check`.
- `genK27_footprints_reach`, `genK27_groups_reach`: the `footprints` and `groups` fields at
  every reachable program state.
- `genK27_nestedPath`, `genK27_uniqueThreadPath`: the two run fields.
- `k27Wrap_soundLaunch_of_rosters`: `SoundLaunch` of the wrapper under `K27GridRank` and the
  `rosters` field.
- `k27Wrap_soundLaunch` (round 6) is withdrawn from the build in round 8: it rests on
  `GeneratedK27Clear.genK27_rosters`, whose run invariant assumed the scan threads never step.
  Round 9 refutes that assumption at one launch (`GeneratedK27Clear.genK27_scan_segment_runs`).
- `k27Wrap_soundLaunch_quiet` (round 9): `SoundLaunch` of the wrapper on the run invariant
  `RInv`, which constrains only CTA-0 threads, with the new named candidate premise
  `K27ScanQuiet` (no thread outside CTA 0 writes or waits on a barrier counter).
- `k27Wrap_soundLaunch_scan` (round 10): `k27Wrap_soundLaunch_quiet` with `K27ScanQuiet`
  discharged by `GeneratedK27ScanQuiet.genK27_scanQuiet` (a code-shape invariant over the scan
  threads' loop-walk cursors). The premises left are `K27GridRank`, `K27Check`, the candidate
  roster premises `K27Roster` and `K27CounterInit`, and the launch shape.

Vacuity labels (owner list 83 item 4d). The four field theorems hold for every thread class.
Round 8: they now hold on the loop-walk program, which walks the scan arm's `DC:52` iteration by
iteration, so they are no longer known to be vacuous for the scan threads. The round-6 reading
below is kept for the record; it describes the pre-#2946 Nested cursor. For
the scan threads of CTAs `1..C` they were vacuous past the start state:
`GeneratedK27Start.genK27_scan_start_fails` shows that a scan thread's start walk selects the scan
arm and fails, so the thread takes no step (its start segment fails). The initial configuration is
then a `Fault` for every `N ≥ 1` and `C ≥ 1` (`GeneratedK27Clear.genK27_initial_fault`, a front-end model gap, not a kernel finding), and any later K27 `¬ Fault`, `Safe` or
`ImplementsAll` claim on this launch is false until the front end admits `DC:47` (`T.ceildiv`,
#2928) and `DC:45` (`T.thread_return`). For CTA `0` they are not vacuous at the start:
`GeneratedK27Start.genK27_cta0_steps` shows every CTA-0 thread issues the `DC:36` arrival, and
`GeneratedK27Clear.genK27_cta0_to_p40` carries it to the patched-40 cursor.

Not proved here: the candidate premises `K27Roster` and `K27CounterInit` themselves, any event of the scan arm past the `DC:52` refusal, and any
simulation onto a hand model. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Fields
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Wrap
open VeriTile.Bench.DeepEP.ReachWrap VeriTile.Bench.DeepEP.UnrollScopedReach

/-- UNSIGNED. The launch frame of a CTA binds only global tensors and the CTA index. -/
theorem scoped_frame0 (N C M r b tx : Nat) (σ : DistState) :
    Expr.Scoped (genAgent r b tx) (frame0 N C M r b σ).names := by
  intro n reg h
  simp only [frame0, tensors, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
    or_false, Prod.mk.injEq, reduceCtorEq, and_false, false_or, Expr.Scalar.region.injEq] at h
  rcases h with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
    exact ViewName.visible_global _ _ _ _

/-- UNSIGNED (round 8). The start frame of a thread: its exchange cells, then the launch frame. -/
theorem scoped_frameW (N C M r b tx : Nat) (σ : DistState) :
    Expr.Scoped (genAgent r b tx) (frameW N C M r b tx σ).names := by
  intro n reg h
  simp only [frameW, List.mem_append] at h
  rcases h with h | h
  · exact WarpShuffle.bindings_scoped ⟨r, [b]⟩ (tx / 32) tx 1 WarpShuffle.occurrenceBound n reg h
  · exact scoped_frame0 N C M r b tx σ n reg h

/-- UNSIGNED. Every started thread of `genK27Launch` runs its loop-walk program from scoped
names (round 8: `UnrollStarts`, on the generated start, under `K27Check`). -/
theorem genK27_unrollStarts (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) :
    UnrollStarts (genK27Launch plan env σ₀ N C M) := by
  intro a pc hs
  obtain ⟨r, b, tx, hr, hb, htx, rfl⟩ := genK27_start_some hs
  rw [genK27_start plan env hck hr hN hC hb htx hσ] at hs
  cases hs
  refine ⟨fun p hp => ?_, _, _, _, genK27_program plan env σ₀ hr hb htx,
    by rw [ScaleArgs.worker_agent, genArgs_agent], ?_, thread_allocsScoped _ _ _⟩
  · cases hp
    exact scoped_frameW N C M r b tx σ₀
  · unfold genLib
    exact contractsSoundAt_threadLibraryAt _ plan

/-- UNSIGNED, CANDIDATE. **`footprints` at every reachable program state** of `genK27Launch`. -/
theorem genK27_footprints_reach (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) :
    ∀ a pc, PCReach (genK27Launch plan env σ₀ N C M) a (.ready pc) →
      (((genK27Launch plan env σ₀ N C M).program a).segment pc).FootprintSound :=
  unroll_footprints (genK27_unrollStarts plan env hck hN hC hσ)

/-- UNSIGNED, CANDIDATE. **`groups` at every reachable program state** of `genK27Launch`: every
group is a singleton of the waiting thread. -/
theorem genK27_groups_reach (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) :
    ∀ a h t k, PCReach (genK27Launch plan env σ₀ N C M) a (.waiting h t k) →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a :=
  unroll_groups (genK27_unrollStarts plan env hck hN hC hσ)

/-- UNSIGNED, CANDIDATE. **`nestedPath`** for `genK27Launch`. -/
theorem genK27_nestedPath (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) :
    ∀ s sched f, Run (genK27Launch plan env σ₀ N C M)
        ((genK27Launch plan env σ₀ N C M).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner :=
  nestedPath_of_ownActor (unroll_ownActor (genK27_unrollStarts plan env hck hN hC hσ))

/-- UNSIGNED, CANDIDATE. **`uniqueThreadPath`** for `genK27Launch`. -/
theorem genK27_uniqueThreadPath (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) :
    ∀ s sched f, Run (genK27Launch plan env σ₀ N C M)
        ((genK27Launch plan env σ₀ N C M).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b :=
  uniqueThreadPath_of_ownActor (unroll_ownActor (genK27_unrollStarts plan env hck hN hC hσ))

/-- UNSIGNED, CANDIDATE, PENDING THE OWNER'S CHOICE (option (d), no claim). **`SoundLaunch` of
the K27 wrapper** under `K27GridRank`, the launch shape, and the `rosters` field of the
generated launch, the one obligation left. -/
theorem k27Wrap_soundLaunch_of_rosters (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {σ₀ : DistState} {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit)
    (hC : C + 1 < int32Limit) (hσ : σ₀.numRanks = N) (hg : K27GridRank env N)
    (hr : ∀ s sched f, Run (genK27Launch plan env σ₀ N C M)
        ((genK27Launch plan env σ₀ N C M).initial s) sched f →
      RosterDiscipline (genK27Launch plan env σ₀ N C M) f.trace) :
    SoundLaunch (k27WrapLaunch plan env σ₀ N C M) :=
  k27Wrap_soundLaunch_of plan env σ₀ hg (genK27_footprints_reach plan env hck hN hC hσ)
    (genK27_groups_reach plan env hck hN hC hσ) (genK27_nestedPath plan env hck hN hC hσ)
    (genK27_uniqueThreadPath plan env hck hN hC hσ) hr

/- WITHDRAWN FROM THE BUILD (round 8), NOT REFUTED: `GeneratedK27Clear.genK27_rosters` is withdrawn
(its run invariant assumed the scan threads never step; since #2946 they walk `DC:52`). The text
is kept verbatim for the re-proof.

/-- UNSIGNED, CANDIDATE, PENDING THE OWNER'S CHOICE (option (d), no claim). **`SoundLaunch` of
the K27 wrapper** for every fill plan, under `K27GridRank`, the launch shape and the candidate
roster premises `K27Roster` and `K27CounterInit` (round 6: `rosters` is
`GeneratedK27Clear.genK27_rosters`). -/
theorem k27Wrap_soundLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {σ₀ : DistState} {N C M : Nat} (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    (hg : K27GridRank env N)
    (hro : GeneratedK27Clear.K27Roster N (genK27Launch plan env σ₀ N C M))
    (hinit : GeneratedK27Clear.K27CounterInit (genK27Launch plan env σ₀ N C M)) :
    SoundLaunch (k27WrapLaunch plan env σ₀ N C M) :=
  k27Wrap_soundLaunch_of_rosters plan env hN hC hσ hg
    (GeneratedK27Clear.genK27_rosters plan env hN hC hσ hcount hM hro hinit)
-/

/-- UNSIGNED, CANDIDATE, PENDING THE OWNER'S CHOICE (option (d), no claim). Round 9: replaces the
withdrawn `k27Wrap_soundLaunch`. **`SoundLaunch` of the K27 wrapper** for every fill plan, under
`K27GridRank`, the convergence check `K27Check`, the launch shape, and the candidate premises
`K27Roster`, `K27CounterInit` and `K27ScanQuiet` (`rosters` is
`GeneratedK27Clear.genK27_rosters_quiet`). `K27ScanQuiet`, that no thread outside CTA 0 writes or
waits on a barrier counter, is the new premise: it stands for the scan-arm stage invariant, which
is not built. -/
theorem k27Wrap_soundLaunch_quiet (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {σ₀ : DistState} {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit)
    (hC : C + 1 < int32Limit) (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) (hg : K27GridRank env N)
    (hro : GeneratedK27Clear.K27Roster N (genK27Launch plan env σ₀ N C M))
    (hinit : GeneratedK27Clear.K27CounterInit (genK27Launch plan env σ₀ N C M))
    (hq : GeneratedK27Clear.K27ScanQuiet N (genK27Launch plan env σ₀ N C M)) :
    SoundLaunch (k27WrapLaunch plan env σ₀ N C M) :=
  k27Wrap_soundLaunch_of_rosters plan env hck hN hC hσ hg
    (GeneratedK27Clear.genK27_rosters_quiet plan env hck hN hC hσ hcount hM hro hinit hq)

#axiomsClean scoped_frame0
#axiomsClean scoped_frameW
#axiomsClean genK27_unrollStarts
#axiomsClean genK27_footprints_reach
#axiomsClean genK27_groups_reach
#axiomsClean genK27_nestedPath
#axiomsClean genK27_uniqueThreadPath
#axiomsClean k27Wrap_soundLaunch_of_rosters

#print axioms genK27_unrollStarts
#print axioms genK27_footprints_reach
#print axioms genK27_groups_reach
#print axioms genK27_nestedPath
#print axioms genK27_uniqueThreadPath
#print axioms k27Wrap_soundLaunch_of_rosters
#axiomsClean k27Wrap_soundLaunch_quiet
#print axioms k27Wrap_soundLaunch_quiet

/-- UNSIGNED, CANDIDATE, PENDING THE OWNER'S CHOICE (option (d), no claim). Round 10.
**`SoundLaunch` of the K27 wrapper** for every fill plan, under `K27GridRank`, the convergence
check `K27Check`, the launch shape, and the candidate premises `K27Roster` and `K27CounterInit`:
`k27Wrap_soundLaunch_quiet` with `K27ScanQuiet` discharged by
`GeneratedK27ScanQuiet.genK27_scanQuiet`. Compared with the withdrawn round-6
`k27Wrap_soundLaunch`, the one added premise is `K27Check`. -/
theorem k27Wrap_soundLaunch_scan (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {σ₀ : DistState} {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit)
    (hC : C + 1 < int32Limit) (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) (hg : K27GridRank env N)
    (hro : GeneratedK27Clear.K27Roster N (genK27Launch plan env σ₀ N C M))
    (hinit : GeneratedK27Clear.K27CounterInit (genK27Launch plan env σ₀ N C M)) :
    SoundLaunch (k27WrapLaunch plan env σ₀ N C M) :=
  k27Wrap_soundLaunch_quiet plan env hck hN hC hσ hcount hM hg hro hinit
    (GeneratedK27ScanQuiet.genK27_scanQuiet plan env hck hN hC hσ hcount hM)

#axiomsClean k27Wrap_soundLaunch_scan
#print axioms k27Wrap_soundLaunch_scan

end VeriTile.Bench.DeepEP.GeneratedK27Fields
