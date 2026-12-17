import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOracle
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBounds

/-! #1530. The phase-two broadcast is the current source lane, including
padding contributed by earlier rounds. The same oracle handles all 32 steps. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open AlignedOracle AlignedRows AlignedExec

variable {A : Nat} (x : Fin 32 → WarpVec Int)

theorem broadcast (k l : Fin 32) :
    (oracle Bool.false x A).shuffle .index (site Bool.false) l.val (11 + k.val) =
      raw x k + padding A (raw x) k.val := by
  simp only [oracle, site, Nat.add_sub_cancel_left, k.isLt, ↓reduceDIte,
    Nat.le_add_right, and_self, ↓reduceIte]

/-- The value at every remaining lane contains precisely the cumulative
padding. This proof follows the shuffle keys, independently of any i32 bound. -/
theorem future (k : Nat) (l : Fin 32) (h : k ≤ l.val) :
    rows A (oracle Bool.false x A) (site Bool.false) 11 (raw x) k l =
      raw x l + padding A (raw x) k := by
  induction k with
  | zero => simp [rows, padding]
  | succ k ih =>
    have hk : k < 32 := by omega
    rw [rows, dif_pos hk]
    simp only [shift, majorAlignShflStep, if_true, show k ≤ l.val by omega,
      broadcast (A := A) x ⟨k,hk⟩ l, ih (by omega), padding, dif_pos hk]
    omega

theorem aligned_indices (width : Nat) (counts : Nat → Nat)
    (eq : raw x = AlignedRows.initial width counts) :
    AlignedBounds.IndexPremise A (oracle Bool.false x A) (site Bool.false) 11 width counts := by
  intro k _ l
  rw [← eq, broadcast, future _ _ _ le_rfl]

#axiomsClean broadcast
/--
info: Trust assumptions used by broadcast:
  none
-/
#guard_msgs in
#print_trust_assumptions broadcast

#axiomsClean future
/--
info: Trust assumptions used by future:
  none
-/
#guard_msgs in
#print_trust_assumptions future

#axiomsClean aligned_indices
/--
info: Trust assumptions used by aligned_indices:
  none
-/
#guard_msgs in
#print_trust_assumptions aligned_indices

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
