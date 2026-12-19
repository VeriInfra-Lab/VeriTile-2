import bench.tilelang.examples.softmax.Proofs.Row
import bench.examples.OnlineSoftmax.Proofs.Real

/-! Relate every prefix of the two local scalars to the existing Triton recurrence,
then reuse the nonempty-row recurrence theorem to justify the second pass. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Dist VeriTile.TileLang.Ops VeriTile.Triton VeriTile.Triton.TiledSoftmax
open VeriTile.Bench.Examples.OnlineSoftmax

variable {M B i : Nat} {s : DistState} {xs : Fin B → ℝ}

theorem scan_prefix (hx : Input i s xs) (hs : Seed s) (n : Nat) (hn : n ≤ B) :
    scan i B s n = (onlineSoftmaxM xs n, onlineSoftmaxL xs n) := by
  induction n with
  | zero =>
    rw [scan, read_fp32 hs, onlineSoftmaxM, onlineSoftmaxL]
    rfl
  | succ n ih =>
    have h : n < B := hn
    have hstep : onlineSoftmaxM xs (n + 1) =
        max (onlineSoftmaxM xs n) (some (xs ⟨n,h⟩)) := by
      rw [onlineSoftmaxM, dif_pos h]
      rfl
    have hread : read s (globalCell "X" i B n) = some (xs ⟨n,h⟩) :=
      read_fp32 (hx.row ⟨n,h⟩)
    rw [scan, ih (by omega), onlineSoftmaxL, dif_pos h, hstep]
    have select (a b : WithBot ℝ) : (if a < b then b else a) = max a b := by
      split
      · exact (max_eq_right (le_of_lt ‹a < b›)).symm
      · exact (max_eq_left (le_of_not_gt ‹¬ a < b›)).symm
    simp only [hread, read_fp32 hx.scale, exp2e_log2e, select]
    rfl

/-- Final local state, before any output store. -/
theorem scan_complete (hB : 0 < B) (hx : Input i s xs) (hs : Seed s) :
    scan i B s B = (some (tileMax hB xs), some (∑ j, Real.exp (xs j - tileMax hB xs))) := by
  obtain ⟨hm, hl⟩ := online_softmax_recurrence_eq_batch hB xs
  rw [scan_prefix hx hs B le_rfl, hm, hl]
  rfl

theorem two_pass (R : RoundingModel) (hv : Valid M B i s) (hx : Input i s xs) (hs : Seed s) :
    Writes .online R M B i s (stableSoftmaxMath xs (tileMax hv.1 xs)) := by
  have hg : 0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31 ∧ 0 < s.numRanks := hv
  have hr : runCTA .online R M B i s = some (secondPass R i B s) := by
    rw [runCTA, specialization, calls]
    simp only [guard, if_pos hg]
    rfl
  rw [secondPass, scan_complete hv.1 hx hs] at hr
  refine write_outputs .online R _ _ hr ?_ (fun _ _ => rfl)
  intro j
  simp only [read_fp32 (hx.row j), read_fp32 hx.scale, exp2e_log2e]
  rfl

end VeriTile.Bench.TileLang.Examples.Softmax
