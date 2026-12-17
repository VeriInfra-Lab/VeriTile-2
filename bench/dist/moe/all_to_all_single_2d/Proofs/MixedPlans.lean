import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAdmission

/-! #1472. At completion both proxy plans actually ran, including
all the physical issuer waits and both rendezvous waits. -/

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

theorem plans (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f) (done : Complete f) (r : Fin p.W) :
    agentEvents (midProxyOf r) f.history = Grid.eventsOf false p.W sms r ∧
    agentEvents (trailProxyOf r) f.history = Grid.eventsOf true p.W sms r := by
  obtain ⟨_,g,reach,rel⟩ := project safe fresh run
  have completeG := complete rel done
  obtain ⟨a,b⟩ := preserves_mixed rel.log r
  rw [a.events,b.events]
  refine ⟨Shadow.completed safe reach completeG r,?_⟩
  obtain ⟨_,z,path,matchG⟩ := Shadow.project safe reach
  have ctrl : Shadow.control p.W (trailProxyOf r) = true := by
    simp [Shadow.control,roleOf_trail]
  rw [matchG.log.events ctrl]
  obtain ⟨start,prog,noPut⟩ := Grid.observer_plan p sms w true r
  exact (Grid.proxy_state path start prog noPut).finish
    ((matchG.pc _ ctrl).symm.trans (completeG.1 _))


#axiomsClean plans
/--
info: Trust assumptions used by plans:
  none
-/
#guard_msgs in
#print_trust_assumptions plans

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
