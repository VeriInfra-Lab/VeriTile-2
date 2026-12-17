import bench.dist.moe.all_to_all_single_2d.Proofs.MixedHostPlan
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedHostProjection

/-! #1472. The actual histories of both distributed launches obey the
§5.9 mid and trailing plans at every prefix. This is per-call admission
only and supplies no order to a peer's next call. -/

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

def Both (W sms : Nat) (l : Launch PC) (h : History) (r : Fin W) : Prop :=
  (midCall r 0).RunAdmitted (midTeam W 0) (Grid.issued W sms) midRound l h ∧
  (trailCall r 0).RunAdmitted (trailTeam W 0) (Grid.issued W sms) trailRound l h

private theorem replay {W : Nat} {l l' : Launch PC} {h k : History}
    (scope : l.reach = l'.reach) (roster : l.roster = l'.roster)
    (rel : ∀ r : Fin W, Preserves (midProxyOf r) h k ∧ Preserves (trailProxyOf r) h k)
    {r : Fin W} (ok : Both W sms l' k r) : Both W sms l h r := by
  have across {d : Call} {team : List Call}
      {round : VeriTile.Dist.Frontend.TritonDist.Shmem.TeamRound}
      (keep : ∀ c ∈ team, Preserves c.proxy h k)
      (base : d.RunAdmitted team (Grid.issued W sms) round l' k) :
      d.RunAdmitted team (Grid.issued W sms) round l h := by
    obtain ⟨valid,plans,own,members,bound⟩ := base
    refine ⟨valid,fun c hc => (keep c hc).plan (plans c hc),scope.trans own,?_,?_⟩
    · rw [roster]
      exact members
    · intro c hc
      rw [(keep c hc).arrivals]
      exact bound c hc
  constructor
  · refine across ?_ ok.1
    intro c hc
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hc
    exact (rel ⟨i,List.mem_range.mp hi⟩).1
  · refine across ?_ ok.2
    intro c hc
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hc
    exact (rel ⟨i,List.mem_range.mp hi⟩).2

theorem receiver_admitted (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) (r : Fin p.W) :
    Both p.W sms (plug p rows cols (Grid.launch p sms w)) f.history r := by
  obtain ⟨_,g,reach,rel⟩ := Shadow.project safe run
  exact replay (l' := Grid.launch p sms w) rfl rfl (preserves_shadow rel.log)
    (Grid.barriers_admitted p sms w init reach r)

theorem combined_admitted (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f) (r : Fin p.W) :
    Both p.W sms (Combined.launch p rows cols (Grid.launch p sms w)) f.history r := by
  obtain ⟨_,g,reach,rel⟩ := project safe fresh run
  exact replay (l' := plug p rows cols (Grid.launch p sms w)) rfl rfl
    (preserves_mixed rel.log) (receiver_admitted safe reach r)


#axiomsClean replay
/--
info: Trust assumptions used by replay:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions replay

#axiomsClean receiver_admitted
/--
info: Trust assumptions used by receiver_admitted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions receiver_admitted

#axiomsClean combined_admitted
/--
info: Trust assumptions used by combined_admitted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions combined_admitted

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
