import bench.tilelang.examples.reduce.IO

/-! Check the full specialized form, including the loop, all global and fragment
shapes, reduction arguments, launch and scalar epilogue. The quoted programs
in Kernels.lean are the sources, this is their proof decomposition. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops

set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

/-- All five direct entries specialize with fast math off and exactly the indicated IO.
The A3.6/A5.5 statement checks below concern the actual call, including clear=True. -/
def Source (p : Program) (name op : Lean.Name) (rev aliasResult : Bool) (axis : Nat) : Prop :=
  p.fastMath = some false ∧ p.accepted = true ∧ direction p = some rev ∧
  ∀ M N B : Nat, p.bind [(`M, .integer M), (`N, .integer N), (`B, .integer B)] =
    .ok (specialized p name op rev aliasResult axis M N B)

theorem Source.matchesForm {p name op rev aliasResult axis}
    (h : Source p name op rev aliasResult axis) (M N B : Nat) :
    MatchesForm p rev M N B :=
  ⟨name, op, aliasResult, axis, h.2.2.2 M N B⟩

theorem sum_source : Source rowWiseSumKernel `row_wise_sum `T.reduce_sum false false 1 :=
  ⟨rfl, by decide +kernel, by decide +kernel, fun _ _ _ => rfl⟩
theorem reversed_source : Source rowWiseSumReversedKernel `row_wise_sum_reversed
    `T.reduce_sum true false 1 := ⟨rfl, by decide +kernel, by decide +kernel, fun _ _ _ => rfl⟩
theorem max_source : Source rowWiseMaxKernel `row_wise_max `T.reduce_max false true 1 :=
  ⟨rfl, by decide +kernel, by decide +kernel, fun _ _ _ => rfl⟩
theorem inlined_source : Source rowWiseMaxInlinedKernel `row_wise_max_inlined
    `T.reduce_max false false 1 := ⟨rfl, by decide +kernel, by decide +kernel, fun _ _ _ => rfl⟩
theorem wrong_source : Source rowWiseSumWrongAxisKernel `row_wise_sum_wrong_axis
    `T.reduce_sum false false 0 := ⟨rfl, by decide +kernel, by decide +kernel, fun _ _ _ => rfl⟩

def Calls (p : Program) (kind : ReduceKind) (axis : Nat) : Prop :=
  ∀ i B s, call p i B s =
    (reduceContract kind (.cta (block i)) (rowFragment (block i) "Row" B)
      (accumulator (block i) "Acc") axis true).run s

theorem sum_call : Calls rowWiseSumKernel .sum 1 := by
  intro i B s
  unfold call Program.tileOps
  rw [sum_source.2.1]
  simp [rowWiseSumKernel, Statement.tileOps, tileSignature?]
  rfl
theorem reversed_call : Calls rowWiseSumReversedKernel .sum 1 := by
  intro i B s
  unfold call Program.tileOps
  rw [reversed_source.2.1]
  simp [rowWiseSumReversedKernel, Statement.tileOps, tileSignature?]
  rfl
theorem max_call : Calls rowWiseMaxKernel .max 1 := by
  intro i B s
  unfold call Program.tileOps
  rw [max_source.2.1]
  simp [rowWiseMaxKernel, Statement.tileOps, tileSignature?]
  rfl
theorem inlined_call : Calls rowWiseMaxInlinedKernel .max 1 := by
  intro i B s
  unfold call Program.tileOps
  rw [inlined_source.2.1]
  simp [rowWiseMaxInlinedKernel, Statement.tileOps, tileSignature?]
  rfl
theorem wrong_call : Calls rowWiseSumWrongAxisKernel .sum 0 := by
  intro i B s
  unfold call Program.tileOps
  rw [wrong_source.2.1]
  simp [rowWiseSumWrongAxisKernel, Statement.tileOps, tileSignature?]
  rfl

end VeriTile.Bench.TileLang.Examples.Reduce
