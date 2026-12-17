import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveRace

/-! #1472. A worker that actually copies nonempty data witnesses
the sender's delivery and the proxy's counted wait on the same path. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem receipt (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (fresh : FreshMidMarkers p.W init)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s))
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s d pid : Fin p.W} {j : Nat} {q : Addr}
    (target : d ∈ Grid.targets p.W sms pid) (read : q ∈ reads p d s)
    (copy : f.history[j]? = some (.segment (worker d s) (reads p d s) (writes p d s))) :
    ∃ i iw start, i < iw ∧ iw < j ∧
      f.history[i]? = some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) start) ∧
      f.history[iw]? = some (.issued (midProxyOf d) ⟨midProxyOf d,
        .wait (.delivered (sendAgentOf s pid)) .ge (Grid.targets p.W sms pid).length
          (.shmem .acquire), .noValue⟩) ∧
      CountingEdge (plug p rows cols (Grid.launch p sms w)) f.history q i iw ∧
      HB (plug p rows cols (Grid.launch p sms w)) f.history q i j := by
  have space : q.space = .global d.val := by obtain ⟨_,_,_,_,rfl⟩ := read; rfl
  have active : pid.val < sms := by
    rw [← beq_iff_eq.mp (List.mem_filter.mp target).2]
    exact Nat.mod_lt _ pos
  obtain ⟨r,a,ra,aj,release,acquire⟩ := worker_causal safe run fresh d s j ⟨q,read⟩ copy
  obtain ⟨_,g,reach,rel⟩ := project safe run
  obtain ⟨e⟩ := rel.log.index
  obtain ⟨l,x,seen,_,pair⟩ := e.back _ _ release (by
    intro h
    generalize eq : Occurrence.issued _ _ = y at h
    cases h <;> simp [CurrentStreamOrder.Bookkeeping.acquire,CurrentStreamOrder.Bookkeeping.release] at eq)
  cases pair
  obtain ⟨iw,_,_,_,wait,_⟩ := Grid.mid_causal reach s d pid active l seen
  obtain ⟨k,_,_,atK⟩ := Grid.route_before_wait reach s pid d target wait
  obtain ⟨y,hit,twin⟩ := e.forward _ _ atK
  have occurred : ∃ u, f.history[e.pos k]? =
      some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) u) := by
    cases twin <;> exact ⟨_,hit⟩
  obtain ⟨u,delivery⟩ := occurred
  obtain ⟨v,rv,lt,wr,rr,obs,rvAt⟩ := delivery_before safe run active delivery release
  exact ⟨_,v,u,lt,by omega,delivery,obs,delivery_worker_hb safe fresh order run space
    lt wr rr ra aj delivery obs rvAt release acquire copy⟩


#axiomsClean receipt
/--
info: Trust assumptions used by receipt:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions receipt

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
