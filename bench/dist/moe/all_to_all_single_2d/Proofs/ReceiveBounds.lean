import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveData

/-! D1 (#1472). Transport the two padded endpoint bounds to each
receive tile. The final tile may be partial but has a live first row. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

/-- The natural upper bound of the compiled loop under its signed fit condition. -/
def trips (n rows : Nat) := (n + rows - 1) / rows

theorem rounded {n rows : Nat} (pos : 0 < rows) :
    n ≤ trips n rows * rows ∧ trips n rows * rows ≤ n + rows - 1 := by
  unfold trips
  have sum := Nat.div_add_mod (n + rows - 1) rows
  rw [Nat.mul_comm rows] at sum
  have rem := Nat.mod_lt (n + rows - 1) pos
  omega

theorem tile_bounds {p : Params} {d s : Fin p.W} {rows cols k : Nat}
    (pos : 0 < rows) (width : 0 < p.H) (wide : p.H ≤ cols)
    (src : (s.val * p.M + trips (p.count s d) rows * rows) * p.H ≤ 2^31)
    (dst : (p.recvOffset d s + trips (p.count s d) rows * rows) * p.H ≤ 2^31)
    (hk : k < trips (p.count s d) rows) : Bounds p d s rows cols k := by
  have le : (k + 1) * rows ≤ trips (p.count s d) rows * rows := Nat.mul_le_mul_right rows hk
  exact ⟨pos, width, wide,
    (Nat.mul_le_mul_right p.H (Nat.add_le_add_left le _)).trans src,
    (Nat.mul_le_mul_right p.H (Nat.add_le_add_left le _)).trans dst⟩

theorem trip_live {n rows k : Nat} (pos : 0 < rows) (hk : k < trips n rows) :
    k * rows < n := by
  have le := (Nat.mul_le_mul_right rows (Nat.succ_le_of_lt hk)).trans (rounded pos).2
  rw [Nat.succ_mul] at le
  omega

#axiomsClean rounded
/--
info: Trust assumptions used by rounded:
  none
-/
#guard_msgs in
#print_trust_assumptions rounded

#axiomsClean tile_bounds
/--
info: Trust assumptions used by tile_bounds:
  none
-/
#guard_msgs in
#print_trust_assumptions tile_bounds

#axiomsClean trip_live
/--
info: Trust assumptions used by trip_live:
  none
-/
#guard_msgs in
#print_trust_assumptions trip_live

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
