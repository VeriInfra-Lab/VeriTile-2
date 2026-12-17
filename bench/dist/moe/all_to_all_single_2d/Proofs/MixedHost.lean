import bench.dist.moe.all_to_all_single_2d.Proofs.MixedJudgment

/-! #1472. Relate concrete and projected histories at a host proxy.
An erased action cannot issue as the proxy or change its plan. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open VeriTile.Dist.HostBarrier (Call agentEvents barrierArrivals)
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound)

inductive Preserves (a : Agent) : History → History → Prop where
  | nil : Preserves a [] []
  | keep {h k} (old : Preserves a h k) (x : Occurrence) :
      Preserves a (h ++ [x]) (k ++ [x])
  | deliver {h k} (old : Preserves a h k) (b : Agent) (t : Transfer) (i j : Nat) :
      Preserves a (h ++ [.delivered b t i]) (k ++ [.delivered b t j])
  | segment {h k} (old : Preserves a h k) (b : Agent) (r w : Set Addr)
      (ok : b = a → r = ∅ ∧ w = ∅) : Preserves a (h ++ [.segment b r w]) k
  | issue {h k} (old : Preserves a h k) (b : Agent) (x : Emission)
      (other : b ≠ a) (actor : x.actor ≠ a) :
      Preserves a (h ++ [.issued b x]) k

variable {a : Agent} {h k : History}

theorem Preserves.events (rel : Preserves a h k) : agentEvents a h = agentEvents a k := by
  induction rel with
  | nil => rfl
  | keep _ _ ih => unfold agentEvents at *; simp only [List.filterMap_append,ih]
  | deliver _ _ _ _ _ ih | segment _ _ _ _ _ ih =>
    unfold agentEvents at *
    simp [ih]
  | issue _ _ _ other _ ih =>
    unfold agentEvents at *
    simp [other,ih]

theorem Preserves.arrivals (rel : Preserves a h k) :
    barrierArrivals a h = barrierArrivals a k := by
  induction rel with
  | nil => rfl
  | keep _ _ ih =>
    unfold barrierArrivals at *
    simp only [List.filterMap_append,List.countP_append,ih]
  | deliver _ _ _ _ _ ih | segment _ _ _ _ _ ih =>
    unfold barrierArrivals at *
    simp only [List.filterMap_append,List.countP_append,ih]
    rfl
  | issue _ _ _ _ actor ih =>
    unfold barrierArrivals at *
    simp only [List.filterMap_append,List.countP_append,ih]
    simp [Occurrence.event?,actor]


#axiomsClean Preserves.events
/--
info: Trust assumptions used by Preserves.events:
  none
-/
#guard_msgs in
#print_trust_assumptions Preserves.events

#axiomsClean Preserves.arrivals
/--
info: Trust assumptions used by Preserves.arrivals:
  none
-/
#guard_msgs in
#print_trust_assumptions Preserves.arrivals

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
