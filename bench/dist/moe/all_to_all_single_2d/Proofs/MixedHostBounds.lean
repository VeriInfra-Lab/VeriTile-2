import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAdmittedCall
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveHeight

/-! D1 #1472. The repaired host allocates M rows for the complete staged
input and W*M rows for the slotted receive buffer. The send bound below
is stronger than a bound on individual splits. The byte count is for BF16. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open Staging (book handoff)
open Shadow (midUse)

/-- One-call domain for the host shape and the D1:58–66 operands. The
model stages exactly totalSend rows. The caller supplies consistent
tensor extents, splits and types. Width rounding uses the fixed wrapper. -/
structure HostBounds (p : Params) : Prop where
  ranks : 0 < p.W
  small : p.W ≤ 2^31
  width : 0 < p.H
  wide : p.H ≤ hostCols p.H
  staged : ∀ s, p.totalSend s ≤ p.M
  limit : (p.W*p.M + hostRows p.H - 1)*p.H < 2^31
  single : p.W = 1 → ∀ s d, p.count s d * p.H * 2 < 2^31

variable {p : Params}

theorem HostBounds.cap (h : HostBounds p) : p.FitsCapacity := by
  intro s d
  exact le_trans (Nat.le_add_left _ _) ((p.sendOffset_add_le_totalSend s d).trans (h.staged s))

theorem HostBounds.extent (h : HostBounds p) : p.W*p.M*p.H < 2^31 := by
  have pos : 1 ≤ hostRows p.H := le_max_right _ _
  exact lt_of_le_of_lt (Nat.mul_le_mul_right p.H (by omega)) h.limit

theorem HostBounds.fit (h : HostBounds p) (s : Fin p.W) : p.totalSend s < 2^31 := by
  have m : p.M ≤ p.W * p.M := by simpa using Nat.mul_le_mul_right p.M (show 1 ≤ p.W from h.ranks)
  have e : p.W * p.M ≤ p.W * p.M * p.H := by
    simpa using Nat.mul_le_mul_left (p.W*p.M) (show 1 ≤ p.H from h.width)
  exact lt_of_le_of_lt ((h.staged s).trans (m.trans e)) h.extent

/-- The two exclusive endpoints stay within the host allocations. Both
base offsets in elements and the payload in bytes fit nonnegative i32. These are bounds on the mathematical operands. -/
def Operands (p : Params) (s d : Fin p.W) : Prop :=
  (p.sendOffset s d + p.count s d) * p.H ≤ p.M*p.H ∧
  (s.val*p.M + p.count s d) * p.H ≤ p.W*p.M*p.H ∧
  p.sendOffset s d * p.H < 2^31 ∧ s.val*p.M*p.H < 2^31 ∧
  p.count s d * p.H * 2 < 2^31

theorem HostBounds.operands (h : HostBounds p) (s d : Fin p.W) : Operands p s d := by
  have src := (p.sendOffset_add_le_totalSend s d).trans (h.staged s)
  have m : p.M ≤ p.W*p.M := by simpa using Nat.mul_le_mul_right p.M (show 1 ≤ p.W from h.ranks)
  have dst : s.val*p.M + p.count s d ≤ p.W*p.M := by
    have step := Nat.mul_le_mul_right p.M (show s.val + 1 ≤ p.W from s.isLt)
    rw [Nat.succ_mul] at step
    exact (Nat.add_le_add_left (h.cap s d) _).trans step
  have fits (a : Nat) (le : a ≤ p.W*p.M) : a*p.H < 2^31 :=
    lt_of_le_of_lt (Nat.mul_le_mul_right p.H le) h.extent
  refine ⟨Nat.mul_le_mul_right _ src,Nat.mul_le_mul_right _ dst,
    fits _ (by omega),fits _ (by omega),?_⟩
  by_cases one : p.W = 1
  · exact h.single one s d
  have two : 2 ≤ p.W := by have := h.ranks; omega
  rw [Nat.mul_comm _ 2, ← Nat.mul_assoc]
  exact fits _ (Nat.mul_le_mul two (h.cap s d))

theorem host_call (h : HostBounds p) (sms : Nat) (w : CellWrites)
    (active : 0 < sms) (m : DistState)
    (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (stage : ∀ r i : Fin p.W, i.val < sms →
      Assumption.same_rank_current_stream_order (handoff r i))
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    let l := Combined.launch p (hostRows p.H) (hostCols p.H)
      (Sender.launch p sms w (Sender.ready_all p sms h.small h.fit))
    (∀ s d, Operands p s d) ∧ AdmittedCall p sms l m m :=
  ⟨h.operands, combined_correct p sms _ _ w active h.small h.fit h.cap h.width
    (show 1 ≤ hostRows p.H from le_max_right _ _) h.wide h.limit m fresh mid stage order⟩

#axiomsClean HostBounds.cap
/--
info: Trust assumptions used by HostBounds.cap:
  none
-/
#guard_msgs in
#print_trust_assumptions HostBounds.cap

#axiomsClean HostBounds.extent
/--
info: Trust assumptions used by HostBounds.extent:
  none
-/
#guard_msgs in
#print_trust_assumptions HostBounds.extent

#axiomsClean HostBounds.fit
/--
info: Trust assumptions used by HostBounds.fit:
  none
-/
#guard_msgs in
#print_trust_assumptions HostBounds.fit

#axiomsClean HostBounds.operands
/--
info: Trust assumptions used by HostBounds.operands:
  none
-/
#guard_msgs in
#print_trust_assumptions HostBounds.operands

#axiomsClean host_call
/--
info: Trust assumptions used by host_call:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions host_call

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
