import bench.dist.moe.all_to_all_single_2d.Proofs.GridReceive
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyRelease

/-! #1472. Read any slotted payload after an actual mid marker.
The issuer is the residue of the logical destination modulo sms. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midBook)
theorem release_route (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Fin p.W) (released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history)
    (s d : Fin p.W) :
    ∃ pid : Fin p.W, pid.val = d.val % sms ∧
      transfer p s pid d ∈ deliveries (sendAgent s pid) f.history := by
  let pid : Fin p.W := ⟨d.val % sms, lt_of_le_of_lt (Nat.mod_le _ _) d.isLt⟩
  have target : d ∈ targets p.W sms pid := by simp [targets, pid]
  obtain ⟨j, hit⟩ := release_waits run r released s pid (Nat.mod_lt _ pos)
  have perm := (wait_covers_plan run s pid hit).1
  have mem := perm.mem_iff.mpr (List.mem_map_of_mem (f := transfer p s pid) target)
  refine ⟨pid,rfl,?_⟩
  have split : deliveries (sendAgent s pid) f.history =
      deliveries (sendAgent s pid) (f.history.take j) ++
      deliveries (sendAgent s pid) (f.history.drop j) := by
    unfold deliveries
    rw [← List.filterMap_append, List.take_append_drop]
  rw [split]
  exact List.mem_append_left _ mem

theorem recv_after_release (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Fin p.W) (released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history)
    (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
    f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
  obtain ⟨pid,_,hit⟩ := release_route pos run r released s d
  have hk : i * p.H + j.val < p.count s d * p.H :=
    lt_of_lt_of_le (show i * p.H + j.val < (i + 1) * p.H by rw [Nat.succ_mul]; omega)
      (Nat.mul_le_mul_right p.H hi)
  have eq := recv_value cap width run s d pid hit _ hk
  simp only [Params.recvCell, Params.sendCell] at eq
  rw [Nat.add_mul, Nat.add_assoc, Nat.add_mul (p.sendOffset s d), Nat.add_assoc]
  exact eq

#axiomsClean release_route
/--
info: Trust assumptions used by release_route:
  none
-/
#guard_msgs in
#print_trust_assumptions release_route

#axiomsClean recv_after_release
/--
info: Trust assumptions used by recv_after_release:
  none
-/
#guard_msgs in
#print_trust_assumptions recv_after_release

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
