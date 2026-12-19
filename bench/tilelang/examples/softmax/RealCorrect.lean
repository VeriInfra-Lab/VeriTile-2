import bench.tilelang.examples.softmax.Proofs.Batch
import bench.tilelang.examples.softmax.Proofs.Online

/-! K-L.4 (#231). Both selected pairs implement one real softmax vector.
The destination may round under any RoundingModel, at its own declared dtype. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Dist VeriTile.Triton VeriTile.Triton.TiledSoftmax

variable {M B i : Nat} {s : DistState} {xs : Fin B → ℝ}

/-- Unshifted exponential, A5.5 sum, BF16 output. -/
theorem naive_softmax (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs) :
    Writes .naive R M B i s (naiveSoftmaxMath xs) :=
  naive_run R hv hx

/-- A5.5 maximum and sum, BF16 output. The real shift cancels before rounding. -/
theorem stable_softmax (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs) :
    Writes .stable R M B i s (naiveSoftmaxMath xs) := by
  rw [naive_eq_stable xs (tileMax hv.1 xs)]
  exact shifted_run .stable (calls .stable) R hv hx

/-- The batch member of OnlineSoftmax has an FP32 destination. -/
theorem batch_softmax (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs) :
    Writes .batch R M B i s (naiveSoftmaxMath xs) := by
  rw [naive_eq_stable xs (tileMax hv.1 xs)]
  exact shifted_run .batch (calls .batch) R hv hx

/-- The serial first pass computes the batch normalizer. The second pass
reads X again and commits every output lane at FP32. -/
theorem online_softmax (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs)
    (hs : Seed s) : Writes .online R M B i s (naiveSoftmaxMath xs) := by
  rw [naive_eq_stable xs (tileMax hv.1 xs)]
  exact two_pass R hv hx hs

/-- For the online pass the computed local denominator is strictly positive,
just as the two mathematical denominators used by the batch forms are. -/
theorem denominators_positive (hv : Valid M B i s) (hx : Input i s xs) (hs : Seed s) :
    0 < ∑ j, Real.exp (xs j) ∧
    0 < ∑ j, Real.exp (xs j - tileMax hv.1 xs) ∧
    (0 : WithBot ℝ) < (scan i B s B).2 := by
  have h := div_pos_denominator hv.1 (fun j => xs j - tileMax hv.1 xs)
  refine ⟨div_pos_denominator hv.1 xs, h, ?_⟩
  rw [scan_complete hv.1 hx hs]
  exact WithBot.coe_lt_coe.mpr h

end VeriTile.Bench.TileLang.Examples.Softmax
