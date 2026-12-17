import bench.dist.moe.all_to_all_single_2d.Proofs.Sender

/-! D1 (#1472). The compiled sender scan extracts one split count by
masking the other lanes with INT32_MIN and taking a signed maximum. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Triton

/-- Right-hand side of the first assignment in the sender's scan loop. -/
def pickOp (W : Nat) : Op .int [] :=
  .reduceMaxInt (shape := [W]) ⟨0, by simp⟩ Bool.false
    (.where (.eq .nat .scalarR (.ref .nat [W] "vt_sum_offsets0") (.ref .nat [] "vt_sum_lane0"))
      (.ref .int [W] "vt_sum_input0")
      (.broadcast (.constInt (-2147483648)) [W]))

private theorem masked_max {W : Nat} (j : Fin W) (x : Fin W → Nat) :
    (Finset.univ : Finset (Fin W)).sup' ⟨j, Finset.mem_univ _⟩
      (fun i => if i.val = j.val then (x i : Int) else -2147483648) = (x j : Int) := by
  apply le_antisymm
  · apply Finset.sup'_le
    intro i _
    split
    · rename_i equal
      rw [Fin.ext equal]
    · omega
  · have lower := Finset.le_sup' (s := Finset.univ)
      (f := fun i : Fin W => if i.val = j.val then (x i : Int) else -2147483648)
      (Finset.mem_univ j)
    rw [if_pos rfl] at lower
    exact lower

/-- Every iteration selects its own input, including a zero split.
The index witnesses a nonempty reduction axis. This extraction precedes
the separate signed 32-bit addition in the cumulative register. -/
theorem pick_value {W : Nat} (j : Fin W) (x : Fin W → Nat) {s : BlockState}
    (input : s.regs .int [W] "vt_sum_input0" = some (Tile.vec (fun i : Fin W => (x i : Int))))
    (offsets : s.regs .nat [W] "vt_sum_offsets0" = some (Tile.vec (fun i : Fin W => i.val)))
    (lane : s.regs .nat [] "vt_sum_lane0" = some (Tile.scalar j.val)) :
    evalOp (pickOp W) s = some (Tile.scalar (x j : Int)) := by
  have pos : 0 < W := Nat.zero_lt_of_lt j.isLt
  unfold pickOp
  rw [evalOp.eq_def]
  simp [evalOp, input, offsets, lane, Tile.reduceMaxInt, TileShape.discreteMaximum]
  split
  · apply congrArg some
    apply Tile.ext
    intro idx
    exact masked_max j x
  · rename_i empty
    exact (empty pos).elim

#axiomsClean masked_max
/--
info: Trust assumptions used by masked_max:
  none
-/
#guard_msgs in
#print_trust_assumptions masked_max

#axiomsClean pick_value
/--
info: Trust assumptions used by pick_value:
  none
-/
#guard_msgs in
#print_trust_assumptions pick_value

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
