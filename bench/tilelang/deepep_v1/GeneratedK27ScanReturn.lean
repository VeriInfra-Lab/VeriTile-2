import bench.tilelang.deepep_v1.GeneratedK27Clear
import VeriTile.TileLang.Scale.ThreadReturn
import VeriTile.TileLang.Scale.WalkFootprint
import VeriTile.TileLang.Scale.BuilderHome

/-! # #2597 K27 round 11: the round-9 `Fault` sits at `DC:45` `T.thread_return`

UNSIGNED, CANDIDATE. No ledger row, signed statement or frozen definition changes.

Round 9 (`GeneratedK27Clear.genK27_initial_fault_110`) showed that the initial configuration of
the `N = 1`, `C = 1`, `M = 0` launch from `σ1` is a `Fault`: the start walk of thread `32` of CTA
`1` on rank `0` (`rank_id = 1 ≥ N`) fails. This module locates the failure, at that launch:
- `scan32_walk_fails_110`: the start walk on the generated body is an error (kernel).
- `elimTop_eq`: `elimTop`, which empties the `DC:44` arm and moves the rest of the scan arm into
  its else arm, is #2804 F11's `ThreadReturn.elim` on the scan arm.
- `scan32_walk_runs_elim_110`: the same walk on the body with the scan arm so eliminated runs
  (kernel).

So the walk fails at `DC:45` (patched 49): the generated launch (`Nested.threadLaunchAt` and
`WarpShuffle.generatedStart`) does not apply `ThreadReturn.elim`, so `T.thread_return()` reaches the
executor as a tile call. That is a front-end gap (candidate #2804 item), not a kernel finding.
The error text is not decided: the kernel does not reduce the interpolated message.

Round 13: the `Run` to a scan thread's first segment step, on #2971 and #2973.

Round 14 (#2975, #2974): `k27Check_110` proves `K27Check 1 1 0` in the kernel, so the round-9
and round-13 theorems at that launch get premise-free versions. #2974 (F11) makes the generated
start apply `ThreadReturn.elim`: `genBodyW` is now the eliminated body (`genBodyE`), the round-11
location theorem `genK27_fault_at_dc45` is false (`genK27_fault_at_dc45_false`), and thread `32`
takes its start segment and finishes (`genK27_scan32_first_step_110`). The walks of rounds 9–11 on
the body with `T.thread_return` still in it are kept on `genBodyR`.

Round 15 (#2975 at `f73eb2afb`): the `M = 1` kernel walk stops at `Name.toString`'s opaque
`String.Internal.contains` inside the region label of `current_head` (section "Round 15");
`genK27_noFault_110`: at `M = 0` no thread makes the initial configuration a `Fault`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK27ScanReturn
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Clear

/-- `elimTop` (now in `GeneratedK27Launch`, round 14) is F11's reading of a top-level
`if c: T.thread_return()` with no else arm.

The start body before #2974 (rounds 8–13): `DC:45` still in the scan arm. -/
def genBodyR (N C M tx : Nat) : List Statement :=
  occ0 :: fact `num_ranks N :: fact `num_channels C :: fact `num_recv_tokens M ::
    SyncCut.declareThreads (threadsOf N) ::
    (BlocksCut.declare `barrier_signal 0 (threadsOf N * N) ++ [tidL tx, .branch bx0 k27Clear k27ScanW])

/-- `genBodyR` with the scan arm read through `elimTop`; since round 14 it is `genBodyW`. -/
def genBodyE (N C M tx : Nat) : List Statement :=
  occ0 :: fact `num_ranks N :: fact `num_channels C :: fact `num_recv_tokens M ::
    SyncCut.declareThreads (threadsOf N) ::
    (BlocksCut.declare `barrier_signal 0 (threadsOf N * N) ++
      [tidL tx, .branch bx0 k27Clear (elimTop k27ScanW)])

def isErr : Except String (Expr.Frame × List Statement) → Bool
  | .error _ => Bool.true
  | .ok _ => Bool.false

/-- The start walk of thread `tx` of CTA `1` on rank `0` of the `N = 1`, `C = 1`, `M = 0` launch
from `σ1`, on the body `body`. -/
noncomputable def walk110 (tx : Nat) (body : List Statement) : Except String (Expr.Frame × List Statement) :=
  (Unroll.walk (genArgs 1 1 0 0 1 tx).worker (genArgs 1 1 0 0 1 tx).signalRegion
      (Cursor.start (frameW 1 1 0 0 1 tx σ1) body []) (genLib plan0 1 1 0 0 1 tx)).run
    ((Cursor.start (frameW 1 1 0 0 1 tx σ1) body []).frame σ1)

-- `elimTop` changes the scan arm, and only at `DC:44`.
#guard elimTop k27ScanW != k27ScanW

/-- `elimTop` is F11's `ThreadReturn.elim` on the scan arm. -/
theorem elimTop_eq : ThreadReturn.elim k27ScanW [] = .ok (elimTop k27ScanW) := by
  simp +decide [ThreadReturn.elim, k27ScanW, elimTop, bind, Except.bind, pure, Except.pure]

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. The round-9 witness: the start walk of thread `32` on the start body before #2974
fails. -/
theorem scan32_walk_fails_110 : isErr (walk110 32 (genBodyR 1 1 0 32)) = Bool.true := by
  unfold walk110; decide +kernel

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. **Control:** with `DC:45` eliminated as F11 reads it, the same walk runs. -/
theorem scan32_walk_runs_elim_110 : isErr (walk110 32 (genBodyE 1 1 0 32)) = Bool.false := by
  unfold walk110; decide +kernel

theorem genBodyW_eq_E (N C M tx : Nat) : genBodyW N C M tx = genBodyE N C M tx := rfl

/-- UNSIGNED. **Round 14 (#2974): the round-11 statement `genK27_fault_at_dc45` is now false.**
Its second conjunct fails: with `DC:45` eliminated, the start walk of thread `32` on the start body
runs. The same proposition was `genK27_fault_at_dc45_free`; both are withdrawn. -/
theorem genK27_fault_at_dc45_false (env : Dist.Launch Unit) :
    ¬ (Fault (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1) ∧
      isErr (walk110 32 (genBodyW 1 1 0 32)) = Bool.true ∧
      ThreadReturn.elim k27ScanW [] = .ok (elimTop k27ScanW) ∧
      isErr (walk110 32 (genBodyE 1 1 0 32)) = Bool.false) := by
  rintro ⟨-, h, -⟩
  rw [genBodyW_eq_E, scan32_walk_runs_elim_110] at h
  cases h

/-! ## Round 12: the `Fault` statement does not depend on `K27Check`

(Round 14: the two `Fault` theorems of this section are withdrawn, see above; `genK27_start_cases`
and `fault_of_stuck` stay.) `genK27_initial_fault_110` and `genK27_fault_at_dc45` took `K27Check 1 1 0` only for their proof
route: the start of thread `32` is `generatedStart`, which either passes its convergence check with
no premise (then it is the start cursor `genK27_start` names) or returns an error cursor, whose
segment never runs. Either way the configuration is a `Fault`. -/

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- UNSIGNED. Without `K27Check`: each thread starts either on the start cursor of `genK27_start`
or on an error cursor (its convergence check failed or returned a launch premise). -/
theorem genK27_start_cases (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r b tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hb : b ≤ C) (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N) :
    (genK27Launch plan env σ₀ N C M).start (genAgent r b tx) =
        some (.ok (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) [])) ∨
      ∃ e, (genK27Launch plan env σ₀ N C M).start (genAgent r b tx) = some (.error e) := by
  rw [genK27_start_gen plan env σ₀ hr hb htx]
  have hv := genArgs_valid (M := M) hr hN hC hb htx
  have h32 : tx < int32Limit := by unfold threadsOf int32Limit at *; omega
  obtain ⟨h1, -, h3⟩ := lower_arms (genArgs N C M r b tx)
  have h4 := lower_scanE (genArgs N C M r b tx)
  simp only [genArgs] at h1 h3 h4
  rw [generatedStart_elim (elim_genBody N C M) (hasReturn_genBodyEl N C M),
    generatedStart_noReturn (hasReturn_genBodyEl N C M)]
  simp only [rewrite_bodyE, ScaleArgs.initialCursor, ScaleArgs.toExecFrame, hv]
  simp only [Bool.not_true, Bool.false_eq_true, if_false, genArgs, hσ, bne_self_eq_false]
  simp [tid, fact, SyncCut.declareThreads, BlocksCut.declare,
    h1, h3, h4, factsOf, ScaleArgs.linearThreadIdx,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries,
    lowerScaleQueriesIndices, evalQueryNat, isScaleScalarQuery,
    checkedNat, h32, bind, Except.bind, pure, Except.pure, htx]
  have hl : List.lookup Expr.electLaneName ((`bx, Expr.Scalar.integer (b : Int)) :: tensors N C M r) = none :=
    rfl
  simp only [hl]
  rcases hc : WarpShuffle.check 0 [threadsOf N, 1, 1] tx (genBodyEl N C M) with e | ⟨n, _ | ⟨q, qs⟩⟩ <;>
    simp [Cursor.start, frameW, bindW, frame0, genBodyW, occ0, tidL, fact, SyncCut.declareThreads,
      BlocksCut.declare]

/-- UNSIGNED. A ready start cursor whose segment does not run makes the initial configuration a
`Fault`. -/
theorem fault_of_stuck {P : Type} {l : Dist.Launch P} {σ : DistState} {a : Agent} {pc : P}
    (hs : l.start a = some pc) (hseg : ((l.program a).segment pc).run σ = none) :
    Fault l (l.initial σ) := by
  left
  refine ⟨a, .ready pc, by simp [Launch.initial, hs], ?_, trivial⟩
  rintro ⟨next, st⟩
  cases st with
  | segment atPC code owner access success =>
    simp only [Launch.initial, hs, Option.map_some, Option.some.injEq,
      VeriTile.Dist.Cursor.ready.injEq] at atPC
    subst atPC
    subst code
    exact absurd (success.symm.trans hseg) (by simp)
  | fire atPC => simp [Launch.initial, hs] at atPC

#axiomsClean elimTop_eq
#axiomsClean scan32_walk_fails_110
#axiomsClean scan32_walk_runs_elim_110
#axiomsClean genBodyW_eq_E
#axiomsClean genK27_fault_at_dc45_false
#print axioms genK27_fault_at_dc45_false
#axiomsClean genK27_start_cases
#axiomsClean fault_of_stuck

open VeriTile.TileLang.Expr (Home)

/-! ## Round 13: the `Run` to a scan thread's first segment step

With #2971 (`Unroll.program_segment_home`, `ScaleArgs.toExecFrame_home`, `bindings_home`) and
#2973 (`threadLibraryAt_contractsHome`), the `AccessibleAt` half of `step.segment`'s `access`
premise holds at every thread's generated start cursor with no premise (`genK27_start_access`).
The `¬ InFlight` half holds at the initial configuration, whose trace has no pending transfer.
So a thread whose start segment runs has a one-step `Run` (`genK27_first_step`); at the
`N = 1`, `C = 1`, `M = 0` launch, scan thread `0` of CTA `1` takes it and finishes
(`genK27_scan_first_step_110`). -/

/-- UNSIGNED. The launch frame of a participating thread is `frame0` of its CTA. -/
theorem genArgs_toExecFrame {N C M r b tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit)
    (hC : C + 1 < int32Limit) (hb : b ≤ C) (htx : tx < threadsOf N) {σ : DistState}
    (hσ : σ.numRanks = N) :
    (genArgs N C M r b tx).toExecFrame σ = .ok (frame0 N C M r b σ) := by
  have hv := genArgs_valid (M := M) hr hN hC hb htx
  simp only [ScaleArgs.toExecFrame, hv]
  simp [genArgs, hσ, frame0]

/-- UNSIGNED. K27's four tensors are global regions on the thread's own rank, for every
symmetric-heap predicate (#2971 `tensorsHomeB`). -/
theorem genArgs_tensorsHome (symm : VeriTile.Triton.RegionName → Bool) (N C M r b tx : Nat) :
    (genArgs N C M r b tx).TensorsHome symm :=
  ScaleArgs.tensorsHome_of_B (by simp [ScaleArgs.tensorsHomeB, genArgs, tensors, denseView, barrierView])

/-- UNSIGNED. **The start frame is `Home`**: every region named in `frameW` is
`AccessibleAt symm` for the thread (its exchange cells by `bindings_home`, the launch frame by
`toExecFrame_home`). -/
theorem genK27_start_home (symm : VeriTile.Triton.RegionName → Bool) {N C M r b tx : Nat}
    (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit) (hb : b ≤ C)
    (htx : tx < threadsOf N) {σ : DistState} (hσ : σ.numRanks = N) :
    Home symm (genAgent r b tx) (frameW N C M r b tx σ).names :=
  Expr.home_append (bindings_home symm _ _ _ _ _)
    (ScaleArgs.toExecFrame_home (genArgs_toExecFrame hr hN hC hb htx hσ)
      (genArgs_tensorsHome symm N C M r b tx) rfl)

/-- UNSIGNED. **The `AccessibleAt` half of `step.segment`'s `access` premise** at every
thread's generated start cursor, for every fill plan, environment and state, with no premise
beyond the launch shape: `Unroll.program_segment_home` (#2971) with K27's library
(`threadLibraryAt_contractsHome`, #2973) and the start frame (`genK27_start_home`). -/
theorem genK27_start_access (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r b tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hb : b ≤ C) (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N) (σ : DistState) :
    ∀ p ∈ (((genK27Launch plan env σ₀ N C M).program (genAgent r b tx)).segment
          (.ok (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) []))).reads σ ∪
        (((genK27Launch plan env σ₀ N C M).program (genAgent r b tx)).segment
          (.ok (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) []))).writes σ,
      AccessibleAt (genK27Launch plan env σ₀ N C M).symm (genAgent r b tx) p := by
  rw [genK27_program plan env σ₀ hr hb htx]
  have hw : (genArgs N C M r b tx).worker.agent = genAgent r b tx := genArgs_agent N C M r b tx
  have h := Unroll.program_segment_home (symm := env.symm) (lib := genLib plan N C M r b tx)
    (threadLibraryAt_contractsHome env.symm (genArgs N C M r b tx).worker
      (genArgs N C M r b tx).worker.mode (genArgs N C M r b tx).worker.support
      (genArgs N C M r b tx).worker.rounding plan)
    (thread_allocsScoped _ _ _) (genArgs N C M r b tx).signalRegion
    (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) [])
    (by rw [hw]; exact genK27_start_home env.symm hr hN hC hb htx hσ) σ
  rw [hw] at h
  exact h

/-- UNSIGNED. Every segment of a participating thread is owned by that thread. -/
theorem genK27_segment_agent (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M r b tx : Nat} (hr : r < N) (hb : b ≤ C) (htx : tx < threadsOf N)
    (pc : Except String Cursor) :
    (((genK27Launch plan env σ₀ N C M).program (genAgent r b tx)).segment pc).agent =
      genAgent r b tx := by
  rw [genK27_program plan env σ₀ hr hb htx, ← genArgs_agent N C M r b tx]
  cases pc <;> rfl

/-- UNSIGNED. **The `Run` to a thread's first segment step**, symbolic: a thread that starts
on the generated start cursor and whose start segment runs from `σ` to `mem` has a one-step
`Run` from the initial configuration at `σ`. `¬ InFlight` holds because the initial trace has no
pending transfer. The step leaves the thread at the cursor of its next event. -/
theorem genK27_first_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r b tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hb : b ≤ C) (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N)
    (hs : (genK27Launch plan env σ₀ N C M).start (genAgent r b tx) =
      some (.ok (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) [])))
    {σ mem : DistState}
    (hrun : (((genK27Launch plan env σ₀ N C M).program (genAgent r b tx)).segment
      (.ok (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) []))).run σ = some mem) :
    ∃ f, Run (genK27Launch plan env σ₀ N C M) ((genK27Launch plan env σ₀ N C M).initial σ)
      [.agent (genAgent r b tx)] f ∧ f.mem = mem ∧
      f.pc (genAgent r b tx) = (((genK27Launch plan env σ₀ N C M).program (genAgent r b tx)).next
        (.ok (Cursor.start (frameW N C M r b tx σ₀) (genBodyW N C M tx) [])) σ).cursor :=
  ⟨_, .cons (step.segment (by simp [Launch.initial, hs]) rfl
      (genK27_segment_agent plan env σ₀ hr hb htx _)
      (fun p hp => ⟨genK27_start_access plan env hr hN hC hb htx hσ σ p hp,
        by simp [Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩) hrun) (.nil _), rfl, by simp [Launch.initial]⟩


set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. The next event after the start segment of thread `0` of CTA `1` on rank `0` of the
`N = 1`, `C = 1`, `M = 0` launch from `σ1` is `finish`: its walk reaches the end of the body
(decided by the kernel). -/
theorem scan_next_finish_110 :
    (((Unroll.program (genArgs 1 1 0 0 1 0).worker (genArgs 1 1 0 0 1 0).signalRegion
      (genLib plan0 1 1 0 0 1 0)).next
        (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) [])) σ1).cursor).isNone =
      Bool.true := by
  decide +kernel

/-- UNSIGNED, CANDIDATE. **The `Run` to scan thread `0` of CTA `1` on rank `0`'s first
segment step** at the `N = 1`, `C = 1`, `M = 0` launch from `σ1`, under `K27Check 1 1 0` (the
named premise of the start, `#guard`-checked; its kernel proof at thread `0` alone passes 16 GB):
the segment runs (`scan_segment_runs_110`) and, its next event being `finish`
(`scan_next_finish_110`), the thread has finished. -/
theorem genK27_scan_first_step_110 (env : Dist.Launch Unit) (hck : K27Check 1 1 0) :
    ∃ f, Run (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1)
      [.agent (genAgent 0 1 0)] f ∧
      (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 0)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []))).run σ1 = some f.mem ∧
      f.pc (genAgent 0 1 0) = none := by
  have hp := genK27_program plan0 env σ1 (N := 1) (C := 1) (M := 0) (r := 0) (b := 1) (tx := 0)
    (by decide) (by decide) (by decide)
  obtain ⟨mem, hm⟩ := Option.isSome_iff_exists.1 scan_segment_runs_110
  have hrun : (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 0)).segment
      (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []))).run σ1 = some mem := by
    rw [hp]; exact hm
  obtain ⟨f, hf, hmem, hpc⟩ := genK27_first_step plan0 env (N := 1) (C := 1) (M := 0) (r := 0)
    (b := 1) (tx := 0) (by decide) (by decide) (by decide)
    (by decide) (by decide) rfl
    (genK27_start plan0 env hck (by decide) (by decide) (by decide) (by decide) (by decide) rfl) hrun
  refine ⟨f, hf, hmem ▸ hrun, ?_⟩
  rw [hpc, hp]
  exact Option.isNone_iff_eq_none.1 scan_next_finish_110

#axiomsClean genArgs_toExecFrame
#axiomsClean genArgs_tensorsHome
#axiomsClean genK27_start_home
#axiomsClean genK27_start_access
#axiomsClean genK27_segment_agent
#axiomsClean genK27_first_step
#axiomsClean scan_next_finish_110
#axiomsClean genK27_scan_first_step_110
#print axioms genK27_first_step
#print axioms genK27_scan_first_step_110


/-! ## Round 14: `K27Check 1 1 0` in the kernel (#2975)

With #2975's kernel-reducible equality in `WarpShuffle`, the convergence check at thread `0` of the
`N = 1`, `C = 1`, `M = 0` launch is decided by the kernel, and `WarpShuffle.check_indep_of_ok`
moves it to every thread (proof from the #2975 review). The round-9 and round-13 theorems that
took `K27Check 1 1 0` as a premise get versions without it; the old ones stay. -/

def okOne : Except String (Nat × List Value) → Bool
  | .ok (1, []) => Bool.true
  | _ => Bool.false

theorem okOne_eq {x : Except String (Nat × List Value)} (h : okOne x = Bool.true) :
    x = .ok (1, []) := by
  match x, h with
  | .ok (1, []), _ => rfl

set_option maxHeartbeats 4000000 in
/-- UNSIGNED. **`K27Check 1 1 0`**, by the kernel at thread `0` and `check_indep_of_ok`. -/
theorem k27Check_110 : K27Check 1 1 0 := by
  intro tx _
  have h0 : WarpShuffle.check 0 [threadsOf 1, 1, 1] 0 (genBodyEl 1 1 0) = .ok (1, []) :=
    okOne_eq (by decide +kernel)
  exact WarpShuffle.check_indep_of_ok (by decide +kernel) h0

/-- UNSIGNED, CANDIDATE. `GeneratedK27Clear.genK27_scan_segment_runs` with no premise. -/
theorem genK27_scan_segment_runs_free (env : Dist.Launch Unit) :
    (genK27Launch plan0 env σ1 1 1 0).start (genAgent 0 1 0) =
        some (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) [])) ∧
      ((((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 0)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []))).run σ1).isSome =
        Bool.true :=
  genK27_scan_segment_runs env k27Check_110

/-- UNSIGNED, CANDIDATE. **`genK27_scan_first_step_110` with no premise**: at the `N = 1`,
`C = 1`, `M = 0` launch from `σ1`, the initial configuration has a one-step `Run` in which scan
thread `0` of CTA `1` on rank `0` takes its start segment and then has finished. -/
theorem genK27_scan_first_step_110_free (env : Dist.Launch Unit) :
    ∃ f, Run (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1)
      [.agent (genAgent 0 1 0)] f ∧
      (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 0)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []))).run σ1 = some f.mem ∧
      f.pc (genAgent 0 1 0) = none :=
  genK27_scan_first_step_110 env k27Check_110

#axiomsClean okOne_eq
#axiomsClean k27Check_110
#axiomsClean genK27_scan_segment_runs_free
#axiomsClean genK27_scan_first_step_110_free
#print axioms k27Check_110
#print axioms genK27_scan_first_step_110_free


set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. Thread `32`'s next event after its start segment is `finish` (kernel). -/
theorem scan32_next_finish_110 :
    (((Unroll.program (genArgs 1 1 0 0 1 32).worker (genArgs 1 1 0 0 1 32).signalRegion
      (genLib plan0 1 1 0 0 1 32)).next
        (.ok (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) [])) σ1).cursor).isNone =
      Bool.true := by
  decide +kernel

/-- UNSIGNED, CANDIDATE. **Round 14, the run on past `DC:45`** (#2974): at the `N = 1`, `C = 1`,
`M = 0` launch from `σ1`, with no premise, the initial configuration has a one-step `Run` in which
thread `32` of CTA `1` on rank `0` (`rank_id = 1 ≥ N`, the round-9 `Fault` witness) takes its
start segment and then has finished, as a returned thread does. -/
theorem genK27_scan32_first_step_110 (env : Dist.Launch Unit) :
    ∃ f, Run (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1)
      [.agent (genAgent 0 1 32)] f ∧
      (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 32)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []))).run σ1 = some f.mem ∧
      f.pc (genAgent 0 1 32) = none := by
  have hp := genK27_program plan0 env σ1 (N := 1) (C := 1) (M := 0) (r := 0) (b := 1) (tx := 32)
    (by decide) (by decide) (by decide)
  obtain ⟨mem, hm⟩ := Option.isSome_iff_exists.1 scan32_segment_runs_110
  have hrun : (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 32)).segment
      (.ok (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []))).run σ1 = some mem := by
    rw [hp]; exact hm
  obtain ⟨f, hf, hmem, hpc⟩ := genK27_first_step plan0 env (N := 1) (C := 1) (M := 0) (r := 0)
    (b := 1) (tx := 32) (by decide) (by decide) (by decide)
    (by decide) (by decide) rfl
    (genK27_start plan0 env k27Check_110 (by decide) (by decide) (by decide) (by decide) (by decide) rfl) hrun
  refine ⟨f, hf, hmem ▸ hrun, ?_⟩
  rw [hpc, hp]
  exact Option.isNone_iff_eq_none.1 scan32_next_finish_110

#axiomsClean scan32_next_finish_110
#axiomsClean genK27_scan32_first_step_110
#print axioms genK27_scan32_first_step_110


/-! ## Round 15: where the kernel walk stops at `M = 1`, and no `Fault` at `M = 0`

**`M = 1` (location, no proof about the generated launch).** At `N = 1`, `C = 1`, `M = 1` the
`DC:52` loop has one iteration (`token_idx_tail = 0`). Scan thread `0` takes the `DC:56` load (a
site), so `Unroll.scopeStop` checks that replaying the iteration's bindings rebuilds the scope:
it compares `g'.names = g.names`, which holds the region of `current_head`. Its label is
`Worker.storage` of the name, and `ScaleArgs.execContext` keeps `Exec.Context`'s default
`fun n => n.toString`. `Name.toString` (escape on) calls `Name.isInaccessibleUserName`, which calls
the `opaque` `String.Internal.contains` (no definition the kernel can unfold; the same name is
also behind `RegionName`'s note on `needsNoEscape`). So the kernel's `String` equality on two
copies of that label does not reduce, and neither "the walk runs" nor its negation is decided.
Chain, outermost first (kernel `whnf` at each stuck major premise): `Except.rec` on the walk,
`scopeStop`'s `Decidable` of the lexical-state conjunction, `instDecidableEqList` on the names,
`decEq` on `(current_head, .region …)`, `Unroll.instDecidableEqRegion`, `instDecidableEqAddr`,
`Triton.instDecidableEqRegion`, `instDecidableEqString` on `storage current_head`, then
`Name.toStringWithToken`, `Name.isInaccessibleUserName`, `String.Internal.contains` (opaque).

With the label `Name.toString (escape := false)` (`workerFix`; `false && _` never evaluates
`isInaccessibleUserName`), the same walk runs (`walkFix_runs_111`). That worker is not the
generated launch's: these two theorems are evidence for the front-end proposal only. On it, the start
segment of lane `5` fails with the plain-read refusal (`walkFix_lane5_111`): lanes `1`–`31` skip
the load and reach `DC:62`, which reads the lane's exchange cell, and `σ1` holds no integer there
(`σ1` does not meet `WarpShuffle.Faithful`'s cell premise; inference from the path, not decided).

**`M = 0`: no `Fault`** (`genK27_noFault_110`). At `N = 1`, `C = 1`, `M = 0` from `σ1`, every
thread of both CTAs (`2 × 128`) has a start segment that runs (`runs0_110`, `runs1_110`, by the
kernel), so the initial configuration is not a `Fault` through any thread. -/

/-- UNSIGNED. A non-participating agent has no start. -/
theorem lib_start_none {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : Agent} (h : threads a = none) :
    (Unroll.threadLaunchLib env σ threads body signals floats lib).start a = none := by
  simp only [Unroll.threadLaunchLib, h]
  split <;> rfl

/-- UNSIGNED. A thread with a start is a participating thread. -/
theorem genK27_start_some (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M : Nat} {a : Agent} {pc : Except String Cursor}
    (h : (genK27Launch plan env σ₀ N C M).start a = some pc) :
    ∃ r b tx, r < N ∧ b ≤ C ∧ tx < threadsOf N ∧ a = genAgent r b tx := by
  cases hg : genThreads N C M a with
  | none =>
    have h0 : (genK27Launch plan env σ₀ N C M).start a = none := by
      simp only [genK27Launch, Nested.threadLaunchAt, genK27_uniformE, hg, Option.map_none]
    rw [h0] at h
    cases h
  | some args =>
    obtain ⟨r, b, tx, hr, hb, htx, ha, -⟩ := genThreads_some hg
    exact ⟨r, b, tx, hr, hb, htx, ha⟩

/-- The start segment of thread `tx` of CTA `b` on rank `0` of the `N = 1`, `C = 1`, `M = 0`
launch from `σ1` runs. -/
noncomputable def runsAt (b tx : Nat) : Bool :=
  (((Unroll.program (genArgs 1 1 0 0 b tx).worker (genArgs 1 1 0 0 b tx).signalRegion
      (genLib plan0 1 1 0 0 b tx)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 b tx σ1) (genBodyW 1 1 0 tx) []))).run σ1).isSome

set_option maxRecDepth 200000 in
set_option maxHeartbeats 40000000 in
/-- UNSIGNED. Every clear thread's start segment runs (kernel). -/
theorem runs0_110 : ((List.range 128).all fun tx => runsAt 0 tx) = Bool.true := by
  decide +kernel

set_option maxRecDepth 200000 in
set_option maxHeartbeats 40000000 in
/-- UNSIGNED. Every scan-CTA thread's start segment runs (kernel). -/
theorem runs1_110 : ((List.range 128).all fun tx => runsAt 1 tx) = Bool.true := by
  decide +kernel

theorem runsAt_all {b tx : Nat} (hb : b ≤ 1) (htx : tx < threadsOf 1) : runsAt b tx = Bool.true := by
  have htx' : tx ∈ List.range 128 := List.mem_range.2 (by simpa [threadsOf] using htx)
  rcases (by omega : b = 0 ∨ b = 1) with rfl | rfl
  · exact List.all_eq_true.1 runs0_110 tx htx'
  · exact List.all_eq_true.1 runs1_110 tx htx'

/-- UNSIGNED, CANDIDATE. **No `Fault` at `M = 0`**: at the `N = 1`, `C = 1`, `M = 0` launch
from `σ1`, with no premise, the initial configuration is not a `Fault` through any thread: every
participating thread has a first segment step (`genK27_first_step`), and nothing is pending. -/
theorem genK27_noFault_110 (env : Dist.Launch Unit) :
    ¬ Fault (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1) := by
  rintro (⟨a, cur, hpc, hno, -⟩ | ⟨o, ho, -⟩)
  · obtain ⟨pc, hs, -⟩ := Option.map_eq_some_iff.1 hpc
    obtain ⟨r, b, tx, hr, hb, htx, rfl⟩ := genK27_start_some plan0 env σ1 hs
    obtain rfl : r = 0 := by omega
    have hs' := genK27_start plan0 env k27Check_110 (σ₀ := σ1) (N := 1) (C := 1) (M := 0) (r := 0) (b := b)
      (tx := tx) (by decide) (by decide) (by decide) hb htx rfl
    have hr1 := runsAt_all hb htx
    unfold runsAt at hr1
    obtain ⟨mem, hm⟩ := Option.isSome_iff_exists.1 hr1
    have hrun : (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 b tx)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 b tx σ1) (genBodyW 1 1 0 tx) []))).run σ1 = some mem := by
      rw [genK27_program plan0 env σ1 (by decide) hb htx]; exact hm
    obtain ⟨f, hf, -, -⟩ := genK27_first_step plan0 env (N := 1) (C := 1) (M := 0) (r := 0)
      (b := b) (tx := tx) (by decide) (by decide) (by decide) hb htx rfl hs' hrun
    cases hf with
    | cons hstep _ => exact hno ⟨_, hstep⟩
  · simp [Launch.initial] at ho

/-- The worker of `args` with the region label `Name.toString (escape := false)`: the
proposed front-end fix, not the generated launch's worker. -/
def workerFix (args : ScaleArgs) : Worker :=
  { args.worker with storage := fun n => n.toString (escape := Bool.false) }

/-- The start walk of thread `tx` of CTA `1` on rank `0` of the `N = 1`, `C = 1` launch with
`M` tokens from `σ1`, on `workerFix`. -/
noncomputable def walkFix (M tx : Nat) : Except String (Expr.Frame × List Statement) :=
  (Unroll.walk (workerFix (genArgs 1 1 M 0 1 tx)) (genArgs 1 1 M 0 1 tx).signalRegion
      (Cursor.start (frameW 1 1 M 0 1 tx σ1) (genBodyW 1 1 M tx) []) (genLib plan0 1 1 M 0 1 tx)).run
    ((Cursor.start (frameW 1 1 M 0 1 tx σ1) (genBodyW 1 1 M tx) []).frame σ1)

def errText : Except String (Expr.Frame × List Statement) → String
  | .error e => e
  | .ok _ => ""

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. Evidence for the front-end proposal: on `workerFix`, scan thread `0`'s start walk
at `M = 1` (one `DC:52` iteration, stopping at the `DC:56` load) runs (kernel). -/
theorem walkFix_runs_111 : isErr (walkFix 1 0) = Bool.false := by
  unfold walkFix; decide +kernel

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. On `workerFix` at `M = 1`, lane `5`'s start walk fails with the plain-read
refusal (kernel). -/
theorem walkFix_lane5_111 : errText (walkFix 1 5) = "buffer cell is not an integer" := by
  unfold walkFix; decide +kernel

#axiomsClean lib_start_none
#axiomsClean genK27_start_some
#axiomsClean runs0_110
#axiomsClean runs1_110
#axiomsClean runsAt_all
#axiomsClean genK27_noFault_110
#axiomsClean walkFix_runs_111
#axiomsClean walkFix_lane5_111
#print axioms genK27_noFault_110
#print axioms walkFix_runs_111

end VeriTile.Bench.DeepEP.GeneratedK27ScanReturn
