import bench.tilelang.deepep_v1.GeneratedK27Clear
import VeriTile.TileLang.Scale.ThreadReturn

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
-/

namespace VeriTile.Bench.DeepEP.GeneratedK27ScanReturn
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Clear

/-- F11's reading of a top-level `if c: T.thread_return()` with no else arm: the arm becomes
empty and every later statement moves into the else arm. -/
def elimTop : List Statement → List Statement
  | [] => []
  | .branch c [.invoke `T.thread_return _] [] :: rest => [.branch c [] (elimTop rest)]
  | s :: rest => s :: elimTop rest

/-- `genBodyW` with the scan arm read through `elimTop`. -/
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
/-- UNSIGNED. The round-9 witness: the start walk of thread `32` on the generated body fails. -/
theorem scan32_walk_fails_110 : isErr (walk110 32 (genBodyW 1 1 0 32)) = Bool.true := by
  unfold walk110; decide +kernel

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. **Control:** with `DC:45` eliminated as F11 reads it, the same walk runs. -/
theorem scan32_walk_runs_elim_110 : isErr (walk110 32 (genBodyE 1 1 0 32)) = Bool.false := by
  unfold walk110; decide +kernel

/-- UNSIGNED, CANDIDATE. **The round-9 `Fault` is located at `DC:45`** (under `K27Check 1 1 0`,
the `#guard`-checked premise of the start): the initial configuration is a `Fault`, the start
walk of thread `32` on the generated body fails, and on the body with `DC:45` read by F11's
`ThreadReturn.elim` it runs. -/
theorem genK27_fault_at_dc45 (env : Dist.Launch Unit) (hck : K27Check 1 1 0) :
    Fault (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1) ∧
      isErr (walk110 32 (genBodyW 1 1 0 32)) = Bool.true ∧
      ThreadReturn.elim k27ScanW [] = .ok (elimTop k27ScanW) ∧
      isErr (walk110 32 (genBodyE 1 1 0 32)) = Bool.false :=
  ⟨genK27_initial_fault_110 env hck, scan32_walk_fails_110, elimTop_eq, scan32_walk_runs_elim_110⟩

/-! ## Round 12: the `Fault` statement does not depend on `K27Check`

`genK27_initial_fault_110` and `genK27_fault_at_dc45` take `K27Check 1 1 0` only for their proof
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
  obtain ⟨h4, -⟩ := lower_scanW (genArgs N C M r b tx)
  simp only [genArgs] at h1 h3 h4
  simp only [WarpShuffle.generatedStart, rewrite_body, ScaleArgs.initialCursor, ScaleArgs.toExecFrame, hv]
  simp only [Bool.not_true, Bool.false_eq_true, if_false, genArgs, hσ, bne_self_eq_false]
  simp [tid, fact, SyncCut.declareThreads, BlocksCut.declare,
    h1, h3, h4, factsOf, ScaleArgs.linearThreadIdx,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries,
    lowerScaleQueriesIndices, evalQueryNat, isScaleScalarQuery,
    checkedNat, h32, bind, Except.bind, pure, Except.pure, htx]
  have hl : List.lookup Expr.electLaneName ((`bx, Expr.Scalar.integer (b : Int)) :: tensors N C M r) = none := by
    first | rfl | (simp [tensors, Expr.electLaneName]; done) | decide
  simp only [hl]
  rcases hc : WarpShuffle.check 0 [threadsOf N, 1, 1] tx (genBody N C M) with e | ⟨n, _ | ⟨q, qs⟩⟩ <;>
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

/-- UNSIGNED, CANDIDATE. **`genK27_initial_fault_110` without `K27Check 1 1 0`**: the initial
configuration of the `N = 1`, `C = 1`, `M = 0` launch from `σ1` is a `Fault`, with no premise.
Thread `32` of CTA `1` on rank `0` is stuck on either start (`genK27_start_cases`). -/
theorem genK27_initial_fault_110_free (env : Dist.Launch Unit) :
    Fault (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1) := by
  have hp := genK27_program plan0 env σ1 (N := 1) (C := 1) (M := 0) (r := 0) (b := 1) (tx := 32)
    (by decide) (by decide) (by decide)
  rcases genK27_start_cases plan0 env (σ₀ := σ1) (N := 1) (C := 1) (M := 0) (r := 0) (b := 1)
    (tx := 32) (by decide) (by decide) (by decide) (by decide) (by decide) rfl with hs | ⟨e, hs⟩
  · exact fault_of_stuck hs (by rw [hp]; exact scan32_segment_fails_110)
  · exact fault_of_stuck hs (by rw [hp]; rfl)

/-- UNSIGNED, CANDIDATE. `genK27_fault_at_dc45` with no premise. -/
theorem genK27_fault_at_dc45_free (env : Dist.Launch Unit) :
    Fault (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1) ∧
      isErr (walk110 32 (genBodyW 1 1 0 32)) = Bool.true ∧
      ThreadReturn.elim k27ScanW [] = .ok (elimTop k27ScanW) ∧
      isErr (walk110 32 (genBodyE 1 1 0 32)) = Bool.false :=
  ⟨genK27_initial_fault_110_free env, scan32_walk_fails_110, elimTop_eq, scan32_walk_runs_elim_110⟩

#axiomsClean elimTop_eq
#axiomsClean scan32_walk_fails_110
#axiomsClean scan32_walk_runs_elim_110
#axiomsClean genK27_fault_at_dc45
#print axioms genK27_fault_at_dc45
#axiomsClean genK27_start_cases
#axiomsClean fault_of_stuck
#axiomsClean genK27_initial_fault_110_free
#axiomsClean genK27_fault_at_dc45_free
#print axioms genK27_initial_fault_110_free
#print axioms genK27_fault_at_dc45_free

end VeriTile.Bench.DeepEP.GeneratedK27ScanReturn
