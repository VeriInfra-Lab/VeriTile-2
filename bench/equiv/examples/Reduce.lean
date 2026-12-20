import bench.tilelang.examples.reduce.RealCorrect
import bench.examples.RowWiseSum.RealCorrect
import bench.examples.RowWiseMax.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 (#234): Cross-Frontend Equivalence — Row Reductions (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for the two K-L.3 row-reduction pairs (including their optimization
variants) between the unmodified Triton kernels under `bench/examples/{RowWiseSum,RowWiseMax}/`
(projected via public `tritonProjection`) and the unmodified quoted TileLang `Program`s
under `bench/tilelang/examples/reduce/` (evaluated via the pin-guarded `Reduce.runCTA`
model, which accepts only the pinned `specialized` / `MatchesForm` bound form via
`Program.bind` and signed A5.5 `reduceContract`, rejecting any unpinned quotation with
`none`):

1. **RowWiseSum:**
   - `(RowWiseSum.rowWiseSumIO N B).kernel` ≡ `rowWiseSumKernel` (`rowWiseSum_crossFrontend_equiv`)
   - `(RowWiseSum.reversedIO N B).kernel` ≡ `rowWiseSumReversedKernel` (`rowWiseSumReversed_crossFrontend_equiv`)
   - `(RowWiseSum.rowWiseSumIO N B).kernel` ≡ `rowWiseSumReversedKernel` (`rowWiseSum_vs_reversed_crossFrontend_equiv`)
2. **RowWiseMax:**
   - `(RowWiseMax.rowWiseMaxIO N B).kernel` ≡ `rowWiseMaxKernel` (`rowWiseMax_crossFrontend_equiv`)
   - `(RowWiseMax.inlinedIO N B).kernel` ≡ `rowWiseMaxInlinedKernel` (`rowWiseMaxInlined_crossFrontend_equiv`)
   - `(RowWiseMax.rowWiseMaxIO N B).kernel` ≡ `rowWiseMaxInlinedKernel` (`rowWiseMax_vs_inlined_crossFrontend_equiv`)

**Pin-guarded model rule (`#2309` B1(a)):** `tilelangReduceFrontend` delegates to the
landed K-L.3 `VeriTile.Bench.TileLang.Examples.Reduce.runCTA` model, which accepts only
the pinned `specialized` (`MatchesForm`) bound form and then runs the K-L.3 model over
signed A5.5 `reduceContract`. Any quotation change that does not match the pin fails to
resolve (`none`); moving the quotation and the pin together changes the pinned program
being modeled.
-/

namespace VeriTile.Bench.Equiv.Examples.Reduce

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Triton.TiledReduction
open VeriTile.Bench.TileLang.Examples.Reduce

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 1: Pin-Guarded TileLang Row-Reduction Frontend & Memory Bridge -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang
row reductions. Global `"X"` holds `.fp32` values from `"x"`; `"Out"` holds the
non-float sentinel `.of .nat 0` so projection back to `BlockState` updates only
cells actually written by the quoted TileLang AST. -/
def liftReduceDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨"X"⟩ then floatCell .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Out` cells written by TileLang back onto `"y"` in `BlockState`. -/
def projectReduceDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ then
        match σ'.cell (output o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftReduceDist_numRanks (s : BlockState) :
    0 < (liftReduceDist s).numRanks := by
  simp [liftReduceDist, DistState.single]

private theorem liftReduceDist_reads (i N B : Nat) (s : BlockState) :
    Reads i N (fun j : Fin B => s.readMem ⟨"x"⟩ (i * N + j.val)) (liftReduceDist s) := by
  intro j
  simp [liftReduceDist, input]

private theorem liftReduceDist_out (s : BlockState) (o : Nat) :
    (liftReduceDist s).cell (output o) = .of .nat 0 := by
  simp [liftReduceDist, output, show (⟨"Out"⟩ : RegionName) ≠ ⟨"X"⟩ by decide]

/-- Pin-guarded single-CTA TileLang row-reduction frontend: delegates to the landed
`Reduce.runCTA p M N B` model at CTA `i = s.pids 0`, accepting only the pinned
`specialized` (`MatchesForm`) bound form and rejecting any unpinned quotation with `none`. -/
def tilelangReduceFrontend (M N B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩]
  outputs _ := [⟨"y"⟩]
  run p _ s := (runCTA p M N B (s.pids 0) (liftReduceDist s)).map (projectReduceDist s)

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

private def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

/-- Guarded `.real` `AlgKernel` for TileLang row sum (`pid < M` stores `∑ j, x[pid*N + j]`
at `y[pid]`; `pid ≥ M` fails unconditionally, matching `Reduce.runCTA`). -/
def tilelangRowSumAlg (M N B : Nat) : AlgKernel :=
  ⟨[⟨"x"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real []
        (.region ⟨"y"⟩ (.programId 0))
        (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false
          (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange B))) .none))
        .none]
      failBody]⟩

/-- Guarded `.real` `AlgKernel` for TileLang row max (`pid < M` stores `max j, x[pid*N + j]`
at `y[pid]`; `pid ≥ M` fails unconditionally, matching `Reduce.runCTA`). -/
def tilelangRowMaxAlg (M N B : Nat) : AlgKernel :=
  ⟨[⟨"x"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real []
        (.region ⟨"y"⟩ (.programId 0))
        (@Op.reduceMax [B] ⟨0, Nat.zero_lt_one⟩ Bool.false
          (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange B))) .none))
        .none]
      failBody]⟩

private theorem evalOpR_reduceSum_vec (R : RoundingModel) {B : Nat}
    (e : Op .real [B]) (s : BlockState) :
    @evalOpR .real [] R (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false e) s =
      (evalOpR R e s).bind (fun v => some (@Tile.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false v)) := by
  conv_lhs => unfold evalOpR
  rfl

private theorem evalOpR_reduceMax_vec (R : RoundingModel) {B : Nat}
    (e : Op .real [B]) (s : BlockState) :
    @evalOpR .real [] R (@Op.reduceMax [B] ⟨0, Nat.zero_lt_one⟩ Bool.false e) s =
      (evalOpR R e s).bind (fun v => @Tile.reduceMax [B] ⟨0, Nat.zero_lt_one⟩ Bool.false v) := by
  conv_lhs => unfold evalOpR
  rfl

theorem tilelangRowSumAlg_execR_inBounds (R : RoundingModel) (M N B : Nat)
    (s : BlockState) (hpid : s.pids 0 < M) :
    ∃ f, execR R (tilelangRowSumAlg M N B) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (tileSum (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  refine ⟨s.writeMem ⟨"y"⟩ (s.pids 0)
      (tileSum (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val))), ?_, ?_⟩
  · simp only [tilelangRowSumAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem,
      TileShape.allIndices, List.foldl,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      MemCell.real, tileSum]
    rfl
  · rfl

private theorem tilelangRowSumAlg_execR_oob (R : RoundingModel) (M N B : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangRowSumAlg M N B) s = none := by
  simp only [tilelangRowSumAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

theorem tilelangRowMaxAlg_execR_inBounds (R : RoundingModel) (M N B : Nat) (hB : 0 < B)
    (s : BlockState) (hpid : s.pids 0 < M) :
    ∃ f, execR R (tilelangRowMaxAlg M N B) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (tileMax hB (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  refine ⟨s.writeMem ⟨"y"⟩ (s.pids 0)
      (tileMax hB (fun j : Fin (k + 1) => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val))), ?_, ?_⟩
  · simp only [tilelangRowMaxAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem,
      TileShape.allIndices, List.foldl,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    rw [evalOpR_reduceMax_vec]
    simp only [evalOpR, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceMax, Tile.reduceMaxDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      MemCell.real, tileMax]
    rfl
  · rfl

private theorem tilelangRowMaxAlg_execR_oob (R : RoundingModel) (M N B : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangRowMaxAlg M N B) s = none := by
  simp only [tilelangRowMaxAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

private theorem projectReduceDist_of_writes {p : Program} {M N B : Nat} {s : BlockState} {z : ℝ}
    (hw : Writes p M N B (s.pids 0) (liftReduceDist s) z) :
    ∃ f, (tilelangReduceFrontend M N B).run p .triv s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then MemCell.real z else s.mem r o := by
  obtain ⟨σ', hrun, hval, hfr⟩ := hw
  refine ⟨projectReduceDist s σ', ?_, ?_⟩
  · change Option.map (projectReduceDist s) (runCTA p M N B (s.pids 0) (liftReduceDist s)) =
      some (projectReduceDist s σ')
    rw [hrun]
    rfl
  · funext r o
    unfold projectReduceDist
    dsimp only
    by_cases hr : r = ⟨"y"⟩
    · subst hr
      simp only [↓reduceIte, true_and]
      by_cases ho : o = s.pids 0
      · subst ho
        simp only [↓reduceIte, hval]
        rfl
      · simp only [ho, ↓reduceIte]
        have hne : output o ≠ output (s.pids 0) := fun heq => ho (congrArg Addr.offset heq)
        rw [hfr (output o) rfl hne, liftReduceDist_out]
        rfl
    · simp [hr]

private theorem runCTA_oob (p : Program) (M N B i : Nat) (s : DistState) (hi : ¬ i < M) :
    runCTA p M N B i s = none := by
  unfold runCTA
  simp [guard, hi]

private theorem sum_ne_max : rowWiseSumKernel ≠ rowWiseMaxKernel := by
  intro h
  have := congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) h
  simp [rowWiseSumKernel, rowWiseMaxKernel] at this

private theorem sum_ne_inlined : rowWiseSumKernel ≠ rowWiseMaxInlinedKernel := by
  intro h
  have := congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) h
  simp [rowWiseSumKernel, rowWiseMaxInlinedKernel] at this

private theorem rev_ne_max : rowWiseSumReversedKernel ≠ rowWiseMaxKernel := by
  intro h
  have := congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) h
  simp [rowWiseSumReversedKernel, rowWiseMaxKernel] at this

private theorem rev_ne_inlined : rowWiseSumReversedKernel ≠ rowWiseMaxInlinedKernel := by
  intro h
  have := congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) h
  simp [rowWiseSumReversedKernel, rowWiseMaxInlinedKernel] at this

/-- Non-vacuous pin-guarded `Projection` for all four K-L.3 TileLang row-reduction kernels
(`rowWiseSumKernel`, `rowWiseSumReversedKernel`, `rowWiseMaxKernel`, `rowWiseMaxInlinedKernel`).
Adequacy is proved against `row_wise_sum`, `row_wise_sum_reversed`, `row_wise_max`, and
`row_wise_max_inlined` (pin-guarded `Reduce.runCTA` + signed A5.5 `reduceContract`) for every
`RoundingModel R` and every `BlockState s`. -/
def tilelangReduceProjection (M N B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31) :
    Projection (tilelangReduceFrontend M N B) where
  lower p :=
    open Classical in
    if p = rowWiseSumKernel ∨ p = rowWiseSumReversedKernel then
      some (tilelangRowSumAlg M N B)
    else if p = rowWiseMaxKernel ∨ p = rowWiseMaxInlinedKernel then
      some (tilelangRowMaxAlg M N B)
    else none
  ports p k h := by
    by_cases hs : p = rowWiseSumKernel ∨ p = rowWiseSumReversedKernel
    · simp only [hs, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp only [hs, ↓reduceIte] at h
      by_cases hm : p = rowWiseMaxKernel ∨ p = rowWiseMaxInlinedKernel
      · simp only [hm, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
      · simp [hm] at h
  adequate p k h R s := by
    by_cases hs : p = rowWiseSumKernel ∨ p = rowWiseSumReversedKernel
    · simp only [hs, ↓reduceIte, Option.some.injEq] at h; subst h
      by_cases hpid : s.pids 0 < M
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangRowSumAlg_execR_inBounds R M N B s hpid
        have hv : Valid M N B (s.pids 0) (liftReduceDist s) :=
          ⟨hB, hpid, hM, hBN, hN, liftReduceDist_numRanks s⟩
        have hw : Writes p M N B (s.pids 0) (liftReduceDist s)
            (tileSum (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val))) := by
          rcases hs with rfl | rfl
          · exact row_wise_sum hv _ (liftReduceDist_reads (s.pids 0) N B s)
          · exact row_wise_sum_reversed hv _ (liftReduceDist_reads (s.pids 0) N B s)
        obtain ⟨fS, hfS, hfS_mem⟩ := projectReduceDist_of_writes hw
        rw [hfA]
        change Option.map BlockState.mem (some fA) =
          Option.map BlockState.mem ((tilelangReduceFrontend M N B).run p .triv s)
        rw [hfS]
        simp only [Option.map_some, hfA_mem, hfS_mem]
      · rw [tilelangRowSumAlg_execR_oob R M N B s hpid]
        simp [tilelangReduceFrontend, runCTA_oob p M N B (s.pids 0) (liftReduceDist s) hpid]
    · simp only [hs, ↓reduceIte] at h
      by_cases hm : p = rowWiseMaxKernel ∨ p = rowWiseMaxInlinedKernel
      · simp only [hm, ↓reduceIte, Option.some.injEq] at h; subst h
        by_cases hpid : s.pids 0 < M
        · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangRowMaxAlg_execR_inBounds R M N B hB s hpid
          have hv : Valid M N B (s.pids 0) (liftReduceDist s) :=
            ⟨hB, hpid, hM, hBN, hN, liftReduceDist_numRanks s⟩
          have hw : Writes p M N B (s.pids 0) (liftReduceDist s)
              (tileMax hB (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val))) := by
            rcases hm with rfl | rfl
            · exact row_wise_max hv _ (liftReduceDist_reads (s.pids 0) N B s)
            · exact row_wise_max_inlined hv _ (liftReduceDist_reads (s.pids 0) N B s)
          obtain ⟨fS, hfS, hfS_mem⟩ := projectReduceDist_of_writes hw
          rw [hfA]
          change Option.map BlockState.mem (some fA) =
            Option.map BlockState.mem ((tilelangReduceFrontend M N B).run p .triv s)
          rw [hfS]
          simp only [Option.map_some, hfA_mem, hfS_mem]
        · rw [tilelangRowMaxAlg_execR_oob R M N B s hpid]
          simp [tilelangReduceFrontend, runCTA_oob p M N B (s.pids 0) (liftReduceDist s) hpid]
      · simp [hm] at h

/-! ## Section 2: Triton Row-Reduction Execution & Port Lemmas -/

@[simp] private theorem red_except_ok_bind {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

private theorem triton_rowWiseSum_lower (N B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel =
      some (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
      VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType]
  rw [hp]; rfl

private theorem triton_rowWiseSumReversed_lower (N B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel =
      some (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.RowWiseSum.reversedIO,
      VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
      VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sum_reversedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType]
  rw [hp]; rfl

private theorem triton_rowWiseMax_lower (N B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel =
      some (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
      VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_maxKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType]
  rw [hp]; rfl

private theorem triton_rowWiseMaxInlined_lower (N B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel =
      some (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.RowWiseMax.inlinedIO,
      VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
      VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_max_inlinedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType]
  rw [hp]; rfl

theorem triton_rowWiseSum_execR (N B : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (tileSum (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  rw [execR_triv]
  simp [tileSum,
    VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
    VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  rfl

theorem triton_rowWiseSumReversed_execR (N B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (tileSum (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  rw [execR_triv]
  -- The ported core rejects `blockSize - 1` at `B = 0`, so the run needs `0 < B`.
  have hB1 : 1 ≤ B := hB
  have hle : ∀ a : Fin B, a.val ≤ B - 1 := fun a => by omega
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * N + j.val)
  obtain ⟨f, hf, hval, hfr⟩ := VeriTile.Bench.Examples.RowWiseSum.reversed_region_run N B hB s xs (fun _ => rfl)
  refine ⟨f, hf, ?_⟩
  funext r o
  by_cases h : r = ⟨"y"⟩ ∧ o = s.pids 0
  · rcases h with ⟨rfl, rfl⟩
    rw [if_pos ⟨rfl, rfl⟩]
    have hsum : ∑ k : Fin B, s.readMem ⟨"x"⟩ (s.pids 0 * N + (B - 1 - k.val)) =
        tileSum (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)) := by
      have hv := hval ⟨0, Nat.one_pos⟩
      simp only [BlockState.pid_eq, Nat.add_zero] at hv
      have hf' := hf
      simp [VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sum_reversedKernel,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, exec, stepStmts, stepStmt, evalOp.eq_def,
        Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.sub,
        Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
        TileShape.insertAxisIndex, hB1, hle] at hf'
      subst hf'
      simpa [BlockState.writeMem_readMem, tileSum, xs, BlockState.pid_eq] using hv
    have hf' := hf
    simp [VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sum_reversedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.sub,
      Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
      TileShape.insertAxisIndex, hB1, hle] at hf'
    subst hf'
    simp [BlockState.writeMem_mem]
    exact congrArg MemCell.real hsum
  · rw [if_neg h]
    apply hfr r o
    by_cases hr : r = ⟨"y"⟩
    · right; intro j heq; simp only [BlockState.pid_eq, Nat.lt_one_iff.mp j.isLt, Nat.add_zero] at heq
      exact h ⟨hr, heq⟩
    · exact Or.inl hr

theorem triton_rowWiseMax_execR (N B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (tileMax hB (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  rw [execR_triv]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [tileMax,
    VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
    VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_maxKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceMax, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  rfl

theorem triton_rowWiseMaxInlined_execR (N B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (tileMax hB (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  rw [execR_triv]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [tileMax,
    VeriTile.Bench.Examples.RowWiseMax.inlinedIO,
    VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
    VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_max_inlinedKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceMax, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  rfl

/-! ## Section 3: K-L.7 Pair 4 & Pair 5 Cross-Frontend Equivalence Theorems -/

private theorem reduce_crossFrontend_mk {M N B : Nat} (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31)
    {pT : ComputeKernel} {pL : Program} {kT kL : AlgKernel} {s : BlockState}
    (hT_low : tritonProjection.lower pT = some kT)
    (hL_low : (tilelangReduceProjection M N B hB hM hBN hN).lower pL = some kL)
    (hT_in : kT.inputs = [⟨"x"⟩]) (hT_out : kT.outputs = [⟨"y"⟩])
    {fT fL : BlockState}
    (hfT : execR .triv kT s = some fT) (hfL : execR .triv kL s = some fL)
    (hmemEq : fT.mem = fL.mem) :
    CrossFrontendEquiv tritonProjection (tilelangReduceProjection M N B hB hM hBN hN)
      pT pL .triv s := by
  have hTp := tritonProjection.ports _ _ hT_low
  refine ⟨kT, kL, hT_low, hL_low, hTp.1.symm.trans hT_in, hTp.2.symm.trans hT_out, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower pT).bind (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangReduceProjection M N B hB hM hBN hN).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangReduceFrontend M N B).run pL .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-- **K-L.7 Pair 4A (RowWiseSum, Triton ≡ TileLang `row_wise_sum`):**
For every valid `(M, N, B)` and every `BlockState s` with `s.pids 0 < M`, Triton
`(RowWiseSum.rowWiseSumIO N B).kernel` and quoted TileLang `rowWiseSumKernel` satisfy
frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem rowWiseSum_crossFrontend_equiv (M N B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangReduceProjection M N B hB hM hBN hN)
      (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel rowWiseSumKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_rowWiseSum_execR N B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangRowSumAlg_execR_inBounds .triv M N B s hpid
  exact reduce_crossFrontend_mk hB hM hBN hN (triton_rowWiseSum_lower N B)
    (by simp [tilelangReduceProjection])
    (by simp [VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
          VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
          VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    hfT hfL (hfT_mem.trans hfL_mem.symm)

/-- **K-L.7 Pair 4B (RowWiseSum, Triton reversed ≡ TileLang `row_wise_sum_reversed`):** -/
theorem rowWiseSumReversed_crossFrontend_equiv (M N B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangReduceProjection M N B hB hM hBN hN)
      (VeriTile.Bench.Examples.RowWiseSum.reversedIO N B).kernel rowWiseSumReversedKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_rowWiseSumReversed_execR N B hB s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangRowSumAlg_execR_inBounds .triv M N B s hpid
  exact reduce_crossFrontend_mk hB hM hBN hN (triton_rowWiseSumReversed_lower N B)
    (by simp [tilelangReduceProjection])
    (by simp [VeriTile.Bench.Examples.RowWiseSum.reversedIO,
          VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
          VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sum_reversedKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.RowWiseSum.reversedIO,
          VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
          VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sum_reversedKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    hfT hfL (hfT_mem.trans hfL_mem.symm)

/-- **K-L.7 Pair 4C (Cross-order RowWiseSum: Triton forward ≡ TileLang reversed):** -/
theorem rowWiseSum_vs_reversed_crossFrontend_equiv (M N B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangReduceProjection M N B hB hM hBN hN)
      (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO N B).kernel rowWiseSumReversedKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_rowWiseSum_execR N B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangRowSumAlg_execR_inBounds .triv M N B s hpid
  exact reduce_crossFrontend_mk hB hM hBN hN (triton_rowWiseSum_lower N B)
    (by simp [tilelangReduceProjection])
    (by simp [VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
          VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO,
          VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    hfT hfL (hfT_mem.trans hfL_mem.symm)

/-- **K-L.7 Pair 5A (RowWiseMax, Triton ≡ TileLang `row_wise_max`):**
For every valid `(M, N, B)` with `0 < B` and every `BlockState s` with `s.pids 0 < M`,
Triton `(RowWiseMax.rowWiseMaxIO N B).kernel` and quoted TileLang `rowWiseMaxKernel`
satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem rowWiseMax_crossFrontend_equiv (M N B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangReduceProjection M N B hB hM hBN hN)
      (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO N B).kernel rowWiseMaxKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_rowWiseMax_execR N B hB s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangRowMaxAlg_execR_inBounds .triv M N B hB s hpid
  exact reduce_crossFrontend_mk hB hM hBN hN (triton_rowWiseMax_lower N B)
    (by simp [tilelangReduceProjection, sum_ne_max.symm, rev_ne_max.symm])
    (by simp [VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
          VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_maxKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
          VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_maxKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    hfT hfL (hfT_mem.trans hfL_mem.symm)

/-- **K-L.7 Pair 5B (RowWiseMax, Triton inlined ≡ TileLang `row_wise_max_inlined`):** -/
theorem rowWiseMaxInlined_crossFrontend_equiv (M N B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hBN : B ≤ N) (hN : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangReduceProjection M N B hB hM hBN hN)
      (VeriTile.Bench.Examples.RowWiseMax.inlinedIO N B).kernel rowWiseMaxInlinedKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_rowWiseMaxInlined_execR N B hB s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangRowMaxAlg_execR_inBounds .triv M N B hB s hpid
  exact reduce_crossFrontend_mk hB hM hBN hN (triton_rowWiseMaxInlined_lower N B)
    (by simp [tilelangReduceProjection, sum_ne_inlined.symm, rev_ne_inlined.symm])
    (by simp [VeriTile.Bench.Examples.RowWiseMax.inlinedIO,
          VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
          VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_max_inlinedKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.RowWiseMax.inlinedIO,
          VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO,
          VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_max_inlinedKernel,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType])
    hfT hfL (hfT_mem.trans hfL_mem.symm)

/-! ## Section 4: Axiom and Trust-Assumption Audits -/

#axiomsClean tilelangReduceProjection
#axiomsClean rowWiseSum_crossFrontend_equiv
#axiomsClean rowWiseSumReversed_crossFrontend_equiv
#axiomsClean rowWiseSum_vs_reversed_crossFrontend_equiv
#axiomsClean rowWiseMax_crossFrontend_equiv
#axiomsClean rowWiseMaxInlined_crossFrontend_equiv

#print_trust_assumptions rowWiseSum_crossFrontend_equiv
#print_trust_assumptions rowWiseSumReversed_crossFrontend_equiv
#print_trust_assumptions rowWiseMax_crossFrontend_equiv
#print_trust_assumptions rowWiseMaxInlined_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.Reduce
