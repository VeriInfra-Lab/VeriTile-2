import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveScatter

/-! D1 (#1472). Compose receive tiles over adjacent half-open row
ranges. Each segment leaves the receive buffer and all output cells
outside its own range unchanged. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Copies
open VeriTile.Dist VeriTile.Triton

theorem join {H src dst lo mid hi : Nat} {a b c : BlockState}
    (left : Copies H src dst lo mid a b) (right : Copies H src dst mid hi b c)
    (le : lo ≤ mid) (ge : mid ≤ hi) : Copies H src dst lo hi a c := by
  constructor
  · intro i j start stop col
    by_cases early : i < mid
    · refine (right.frame _ _ ?_).trans (left.hit i j start early col)
      intro i' j' later _ _ same
      have next := Nat.mul_le_mul_right H
        (show dst + i + 1 ≤ dst + i' by omega)
      rw [Nat.succ_mul] at next
      have eq := same.2
      unfold cell at eq
      omega
    · rw [right.hit i j (by omega) stop col]
      rw [left.frame "recv_buf" _ (by
        intro _ _ _ _ _ eq
        exact (by decide : ("recv_buf" : RegionName) ≠ "output") eq.1)]
  · intro r o outside
    exact (right.frame r o (fun i j l h c => outside i j (le.trans l) h c)).trans
      (left.frame r o (fun i j l h c => outside i j l (h.trans_le ge) c))

theorem idle (H src dst atRow : Nat) (a : BlockState) :
    Copies H src dst atRow atRow a a := by
  constructor
  · intro i j start stop
    omega
  · intro _ _ _
    rfl

theorem start {H src dst lo hi : Nat} {a b c : BlockState}
    (h : Copies H src dst lo hi b c) (mem : a.mem = b.mem) :
    Copies H src dst lo hi a c := by
  constructor
  · intro i j l r col
    rw [mem]
    exact h.hit i j l r col
  · intro r o outside
    rw [mem]
    exact h.frame r o outside

#axiomsClean join
/--
info: Trust assumptions used by join:
  none
-/
#guard_msgs in
#print_trust_assumptions join

#axiomsClean idle
/--
info: Trust assumptions used by idle:
  none
-/
#guard_msgs in
#print_trust_assumptions idle

#axiomsClean start
/--
info: Trust assumptions used by start:
  none
-/
#guard_msgs in
#print_trust_assumptions start

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Copies
