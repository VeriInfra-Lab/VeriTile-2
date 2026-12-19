import bench.tilelang.examples.reduce.RealCorrect
import Mathlib.Tactic.FinCases

/-! Positive and negative controls on the same second row, with stride five,
tile width three and a nonzero sentinel in the accumulator and padding. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton.TiledReduction

private def sample : Nat → ℝ
  | 5 => -3
  | 6 => -1
  | 7 => -5
  | _ => 47

private def xs (j : Fin 3) := sample (5 + j.val)

private def s : DistState :=
  { DistState.single default with
    cell := fun p => floatCell .fp32 (some (sample p.offset)) }

private theorem valid : Valid 2 5 3 1 s := by
  unfold Valid
  change 0 < 3 ∧ 1 < 2 ∧ 2 ≤ 2^31 ∧ 3 ≤ 5 ∧ 5 < 2^31 ∧ 0 < 1
  decide

private theorem reads : Reads 1 5 xs s := fun _ => rfl

private theorem sample_sum : tileSum xs = -9 := by
  norm_num [tileSum, Fin.sum_univ_succ, xs, sample]

private theorem sample_max : tileMax valid.1 xs = -1 := by
  unfold tileMax
  apply le_antisymm
  · refine Finset.sup'_le Finset.univ_nonempty xs ?_
    intro j _
    fin_cases j <;> norm_num [xs, sample]
  · exact Finset.le_sup' xs (Finset.mem_univ (1 : Fin 3))

/-- The sentinel cannot seed either reduction. Reversing leaves the sum intact,
and a maximum initialized to zero would fail on this strictly negative row. -/
theorem four_runs :
    Writes rowWiseSumKernel 2 5 3 1 s (-9) ∧
    Writes rowWiseSumReversedKernel 2 5 3 1 s (-9) ∧
    Writes rowWiseMaxKernel 2 5 3 1 s (-1) ∧
    Writes rowWiseMaxInlinedKernel 2 5 3 1 s (-1) := by
  rw [← sample_sum, ← sample_max]
  exact ⟨row_wise_sum valid xs reads, row_wise_sum_reversed valid xs reads,
    row_wise_max valid xs reads, row_wise_max_inlined valid xs reads⟩

/-- This same in-grid, nonempty input reaches A5.5 and fails the shape check. -/
theorem wrong_axis_fails : runCTA rowWiseSumWrongAxisKernel 2 5 3 1 s = none :=
  wrong_axis valid (by decide)

/-- Keep the CTA, stride and memory valid and remove only the positive-width
premise. A5.5 rejects the empty axis for both reductions and both comparisons. -/
theorem empty_rejected :
    runCTA rowWiseSumKernel 2 5 0 1 s = none ∧
    runCTA rowWiseSumReversedKernel 2 5 0 1 s = none ∧
    runCTA rowWiseMaxKernel 2 5 0 1 s = none ∧
    runCTA rowWiseMaxInlinedKernel 2 5 0 1 s = none := by
  have reject (p : Program) (r : Bool) (kind : ReduceKind) {name op aliasResult axis}
      (hs : Source p name op r aliasResult axis)
      (hc : Calls p kind 1) : runCTA p 2 5 0 1 s = none := by
    have pre : ¬ ReduceOk (.cta (block 1)) (rowFragment (block 1) "Row" 0)
        (accumulator (block 1) "Acc") 1 := by decide
    have bad : call p 1 0 s = none :=
      (hc 1 0 s).trans (Contract.run_eq_none_of_not_pre _ pre)
    have hg : 1 < 2 ∧ 2 ≤ 2^31 ∧ 0 ≤ (5 : Nat) ∧ 5 < 2^31 ∧ 0 < s.numRanks :=
      ⟨by decide, by decide, by decide, by decide, Nat.zero_lt_one⟩
    simp only [runCTA, guard, if_pos hg, hs.2.2.1, if_pos (hs.matchesForm 2 5 0), bind, Option.bind, stage, bad]
  exact ⟨reject _ _ _ sum_source sum_call,
    reject _ _ _ reversed_source reversed_call,
    reject _ _ _ max_source max_call,
    reject _ _ _ inlined_source inlined_call⟩

private def doubledStore : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_sum(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_sum(Row, Acc, dim=1, clear=True);
      Out[i] = Acc[0] * 2.0
    };
    return Out
  }
}

/-- Same loop and reduction as the positive sum, different global store. -/
theorem doubled_store_fails :
    doubledStore.accepted = true ∧ doubledStore.tileOps = rowWiseSumKernel.tileOps ∧
    runCTA doubledStore 2 5 3 1 s = none := by
  have ha : doubledStore.accepted = true := by decide +kernel
  refine ⟨ha, ?_, ?_⟩
  · unfold Program.tileOps
    rw [ha, sum_source.2.1]
    simp [doubledStore, rowWiseSumKernel, Statement.tileOps, tileSignature?]
  have hd : direction doubledStore = some false := by decide +kernel
  have bad : ¬ MatchesForm doubledStore false 2 5 3 := by
    rintro ⟨name, op, aliasResult, axis, h⟩
    let doubled : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[2]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match body.getLast? with
          | some (.assign _ (.binary .mul _ _)) => true
          | _ => false
        | _ => false
      | _ => false
    cases aliasResult <;> exact (by decide : Bool.true ≠ Bool.false) (congrArg doubled h)
  simp [runCTA, hd, guard, bad]

#axiomsClean doubled_store_fails
#axiomsClean empty_rejected
#axiomsClean sum_source
#axiomsClean reversed_source
#axiomsClean max_source
#axiomsClean inlined_source
#axiomsClean wrong_source
#axiomsClean inputs_eq_values
#axiomsClean fragment_run
#axiomsClean row_wise_sum
#axiomsClean row_wise_sum_reversed
#axiomsClean row_wise_max
#axiomsClean row_wise_max_inlined
#axiomsClean wrong_axis
#axiomsClean four_runs
#axiomsClean wrong_axis_fails
#print_trust_assumptions row_wise_sum
#print_trust_assumptions row_wise_sum_reversed
#print_trust_assumptions row_wise_max
#print_trust_assumptions row_wise_max_inlined
#print_trust_assumptions wrong_axis

end VeriTile.Bench.TileLang.Examples.Reduce
