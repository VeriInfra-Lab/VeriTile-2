import bench.tilelang.examples.reduce.Proofs.Execute

/-! K-L.3 (#230). The same two real specifications as the Triton RowWiseSum and
RowWiseMax examples. FP32 memory, exact-real folds in the signed A5.5 order. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton.TiledReduction

variable {M N B i : Nat} {s : DistState}

/-- Sum of the B inputs starting at i*N, in forward fragment order. -/
theorem row_wise_sum (hv : Valid M N B i s) (xs : Fin B → ℝ) (hx : Reads i N xs s) :
    Writes rowWiseSumKernel M N B i s (tileSum xs) :=
  execute sum_source sum_call hv xs hx _ (sum_values hv.1 xs)

/-- Reverse loading changes the order of the fold but preserves the real sum. -/
theorem row_wise_sum_reversed (hv : Valid M N B i s) (xs : Fin B → ℝ) (hx : Reads i N xs s) :
    Writes rowWiseSumReversedKernel M N B i s (tileSum xs) :=
  execute reversed_source reversed_call hv xs hx _ (reversed_sum_values hv.1 xs)

/-- A nonempty row, including a row whose maximum is negative. -/
theorem row_wise_max (hv : Valid M N B i s) (xs : Fin B → ℝ) (hx : Reads i N xs s) :
    Writes rowWiseMaxKernel M N B i s (tileMax hv.1 xs) :=
  execute max_source max_call hv xs hx _ (max_values hv.1 xs)

/-- Inlining the accumulator read into the output store preserves the maximum. -/
theorem row_wise_max_inlined (hv : Valid M N B i s) (xs : Fin B → ℝ) (hx : Reads i N xs s) :
    Writes rowWiseMaxInlinedKernel M N B i s (tileMax hv.1 xs) :=
  execute inlined_source inlined_call hv xs hx _ (max_values hv.1 xs)

/-- For B > 1, dropping axis zero yields [B], keeping it yields [1,B].
Neither shape is the allocated [1]. The program is admitted and the call resolves. -/
theorem wrong_axis (hv : Valid M N B i s) (h : 1 < B) :
    runCTA rowWiseSumWrongAxisKernel M N B i s = none := by
  have hguard : i < M ∧ M ≤ 2^31 ∧ B ≤ N ∧ N < 2^31 ∧ 0 < s.numRanks := hv.2
  have reject := reduceContract_shape_fails .sum (.cta (block i))
    (src := rowFragment (block i) "Row" B) (dst := accumulator (block i) "Acc")
    (dim := 0) true (by change [1] ≠ [B]; simp [h.ne]) (by change [1] ≠ [1, B]; simp)
    (stage false i N B s B)
  have hcall := (wrong_call i B _).trans reject
  simp [runCTA, hguard, guard, wrong_source.2.2.1, wrong_source.matchesForm M N B, hcall]

end VeriTile.Bench.TileLang.Examples.Reduce
