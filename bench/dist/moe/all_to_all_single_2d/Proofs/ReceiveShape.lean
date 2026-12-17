import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWhole

/-! D1 (#1472). A single bound on the padded allocation extent suffices
for the arithmetic of every receive CTA, including compact destinations. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

theorem total_bound {p : Params} (cap : p.FitsCapacity) (d : Fin p.W) :
    p.totalRecv d ≤ p.W * p.M := by
  let f := fun k => if h : k < p.W then p.count ⟨k, h⟩ d else 0
  have bound (n : Nat) : prefixSum f n ≤ n * p.M := by
    induction n with
    | zero => simp [prefixSum_zero]
    | succ n ih =>
      rw [prefixSum_succ, Nat.succ_mul]
      apply Nat.add_le_add ih
      unfold f
      split
      · exact cap _ d
      · exact Nat.zero_le _
  exact bound p.W

/-- Each slotted source and each compact destination ends within W*M
rows. Rounding a single chunk can add at most rows-1 more rows. -/
theorem shapes {p : Params} {rows cols : Nat}
    (pos : 0 < rows) (width : 0 < p.H) (wide : p.H ≤ cols) (small : p.W ≤ 2^31)
    (cap : p.FitsCapacity) (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (d s : Fin p.W) : Shape p d s rows cols := by
  have total := total_bound cap d
  have compact := (p.recvOffset_add_le_totalRecv d s).trans total
  have slotted := Nat.mul_le_mul_right p.M (Nat.succ_le_of_lt s.isLt)
  rw [Nat.succ_mul] at slotted
  have count := cap s d
  have padded := (rounded (n := p.count s d) pos).2
  have bound := lt_of_le_of_lt (Nat.le_mul_of_pos_right _ width) limit
  refine ⟨pos, width, wide, small, by omega, by omega, ?_, ?_⟩
  · exact le_trans (Nat.mul_le_mul_right p.H (by omega)) limit.le
  · exact le_trans (Nat.mul_le_mul_right p.H (by omega)) limit.le

#axiomsClean total_bound
/--
info: Trust assumptions used by total_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions total_bound

#axiomsClean shapes
/--
info: Trust assumptions used by shapes:
  none
-/
#guard_msgs in
#print_trust_assumptions shapes

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
