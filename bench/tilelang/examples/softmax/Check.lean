import bench.tilelang.examples.softmax.RealCorrect
import Mathlib.Tactic.FinCases

/-! Nonconstant second-row control and mutations of the normalizer and width. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Dist VeriTile.TileLang.Ops VeriTile.Triton VeriTile.Triton.TiledSoftmax

noncomputable section

private def xs (j : Fin 2) : ℝ := j.val
private def fixture : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.region.name == "Consts" then floatCell .fp32 (if p.offset = 0 then some log2e else ⊥)
      else if p.region.name == "X" then floatCell .fp32 (some ((p.offset - 2 : Nat) : ℝ))
      else floatCell .fp32 (some 41) }

private theorem valid : Valid 2 2 1 fixture := by
  unfold Valid
  change 0 < 2 ∧ 1 < 2 ∧ 2 ≤ 2^31 ∧ 2 < 2^31 ∧ 0 < 1
  decide

private theorem input : Input 1 fixture xs := by
  refine ⟨?_, rfl⟩
  intro j
  simp [fixture, globalCell, xs]

private theorem seed : Seed fixture := rfl

/-- Both pairs execute on [0,1] at i=1, preserving every other global cell.
The previous output holds 41, outside the range of the exact row. -/
theorem all_four (f : Form) : Writes f .triv 2 2 1 fixture (naiveSoftmaxMath xs) := by
  cases f with
  | naive => exact naive_softmax _ valid input
  | stable => exact stable_softmax _ valid input
  | batch => exact batch_softmax _ valid input
  | online => exact online_softmax _ valid input seed

/-- Dropping the rescaling factor would leave 1 + 1 at the second iteration:
each new value is a new maximum. The committed scan ends strictly below that. -/
theorem rescaling_matters : (scan 1 2 fixture 2).2 < (↑(2 : ℝ) : WithBot ℝ) := by
  have hm : tileMax valid.1 xs = 1 := by
    apply le_antisymm
    · refine Finset.sup'_le _ xs ?_
      intro j _
      fin_cases j <;> norm_num [xs]
    · calc
        (1 : ℝ) = xs (1 : Fin 2) := by norm_num [xs]
        _ ≤ _ := Finset.le_sup' xs (Finset.mem_univ (1 : Fin 2))
  rw [scan_complete valid.1 input seed, hm]
  apply WithBot.coe_lt_coe.mpr
  have h : Real.exp (-1) < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
  norm_num [Fin.sum_univ_succ, xs]
  linarith

/-- A launch with no columns fails the shape guard before either family starts. -/
theorem empty_fails (f : Form) : runCTA f .triv 2 0 1 fixture = none := by
  simp [runCTA, guard]

open VeriTile.TileLang

private def missingRescale : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def onlineSoftmaxKernel(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Peak = T.alloc_local([1], T.float32);
      Total = T.alloc_local([1], T.float32);
      Peak[0] = Consts[1];
      Total[0] = 0.0;
      for j in T.serial(B): {
        x = X[i, j];
        next_peak = T.if_then_else(Peak[0] < x, x, Peak[0]);
        scale = T.exp2((Peak[0] - next_peak) * Consts[0]);
        term = T.exp2((x - next_peak) * Consts[0]);
        Total[0] = Total[0] + term;
        Peak[0] = next_peak
      };
      for j in T.serial(B): {
        Out[i, j] = T.exp2((X[i, j] - Peak[0]) * Consts[0]) / Total[0]
      }
    };
    return Out
  }
}

/-- Removing the rescale preserves admission and the empty tile-call list.
The bound first loop no longer matches, so even the nonempty fixture refuses. -/
theorem missing_rescale_fails :
    missingRescale.accepted = Bool.true ∧ missingRescale.tileOps = .ok [] ∧
    ¬ Writes .online .triv 2 2 1 fixture (naiveSoftmaxMath xs) missingRescale := by
  have ha : missingRescale.accepted = Bool.true := by decide +kernel
  refine ⟨ha, ?_, ?_⟩
  · unfold Program.tileOps
    rw [ha]
    simp [missingRescale, Statement.tileOps]
    rfl
  have bad : missingRescale.bind [(`M, .integer 2), (`B, .integer 2)] ≠
      .ok (Shape.bound .online 2 2) := by
    intro h
    let scaled : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[3]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match (body[4]? : Option Statement) with
          | some (.loop _ _ _ loopBody) =>
            match (loopBody[4]? : Option Statement) with
            | some (.assign _ (.binary .add (.binary .mul _ _) _)) => Bool.true
            | _ => Bool.false
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    exact Bool.false_ne_true (congrArg scaled h)
  rintro ⟨t, h, _⟩
  simp [runCTA, guard, bad] at h

#axiomsClean missing_rescale_fails
#axiomsClean specialization
#axiomsClean admitted
#axiomsClean fast_math_off
#axiomsClean calls
#axiomsClean naive_softmax
#axiomsClean stable_softmax
#axiomsClean batch_softmax
#axiomsClean online_softmax
#axiomsClean scan_prefix
#axiomsClean scan_complete
#axiomsClean denominators_positive
#axiomsClean all_four
#axiomsClean rescaling_matters
#axiomsClean empty_fails
#print_trust_assumptions naive_softmax
#print_trust_assumptions stable_softmax
#print_trust_assumptions batch_softmax
#print_trust_assumptions online_softmax

end
end VeriTile.Bench.TileLang.Examples.Softmax
