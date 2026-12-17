import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveRegions
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveDeliveryOrder
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveStreamOrder
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorkerCausal

/-! #1472. Every prefix, including partial copies. The proxy wait and
rendezvous are recovered from the actual execution before using B3(b). -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem delivery_order (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (fresh : FreshMidMarkers p.W init)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s))
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s d pid t : Fin p.W} {i j start : Nat} {q : Addr} (space : q.space = .global d.val)
    (target : d ∈ Grid.targets p.W sms pid) (live : (reads p d t).Nonempty)
    (delivery : f.history[i]? = some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) start))
    (copy : f.history[j]? = some (.segment (worker d t) (reads p d t) (writes p d t))) :
    i < j ∧ HB (plug p rows cols (Grid.launch p sms w)) f.history q i j := by
  obtain ⟨r,a,ra,aj,release,acquire⟩ := worker_causal safe run fresh d t j live copy
  have active : pid.val < sms := by
    rw [← beq_iff_eq.mp (List.mem_filter.mp target).2]
    exact Nat.mod_lt _ pos
  obtain ⟨iw,irv,lt,wr,rr,wait,rv⟩ := delivery_before safe run active delivery release
  exact ⟨by omega,(delivery_worker_hb safe fresh order run space lt wr rr ra aj
    delivery wait rv release acquire copy).2⟩

theorem drf (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (cap : p.FitsCapacity) (width : 0 < p.H)
    (fresh : FreshMidMarkers p.W init)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    DRF (plug p rows cols (Grid.launch p sms w)) init := by
  intro cs f run race
  obtain ⟨i,j,x,y,q,k,k',m,m',lt,hi,hj,ax,ay,write,atomic,hb⟩ := race
  rcases by_region safe run hi ax with ⟨r,hx⟩ | ⟨r,hx⟩ | ⟨r,hx⟩ | ⟨r,hx⟩ <;>
    rcases by_region safe run hj ay with ⟨v,hy⟩ | ⟨v,hy⟩ | ⟨v,hy⟩ | ⟨v,hy⟩ <;>
    try solve | rw [r] at v; contradiction
  · subst k k'
    rcases write with a | a <;> cases a
  · obtain ⟨a,_,rfl⟩ := hx
    obtain ⟨b,_,rfl⟩ := hy
    have eq := Space.global.inj (a.symm.trans b)
    exact atomic ⟨eq,eq⟩
  · obtain ⟨d,s,rfl,u⟩ := hx
    obtain ⟨d',s',rfl,z⟩ := hy
    have eq := writes_unique (x := (d,s)) (y := (d',s')) u z
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    exact worker_once run d s i j lt ⟨q,u⟩ hi hj
  · rcases hx with ⟨d,t,rfl,rfl,sp,live⟩ | ⟨s,d,pid,_,rfl,target,b,hb',rfl⟩ <;>
      rcases hy with ⟨e,t',rfl,rfl,sp',live'⟩ | ⟨s',e,pid',_,rfl,target',b',hb'',cell⟩
    · rcases write with h | h <;> cases h
    · have eq : d = e := Fin.ext (Space.global.inj (sp.symm.trans (congrArg Addr.space cell)))
      subst e
      exact Nat.lt_asymm lt (delivery_order safe pos fresh order run sp target' live hj hi).1
    · have eq : d = e := Fin.ext (Space.global.inj sp')
      subst e
      exact hb (delivery_order safe pos fresh order run sp' target live' hi hj).2
    · obtain ⟨rfl,rfl,_⟩ := p.recvCell_disjoint cap width hb' hb'' cell
      exact no_second_write cap safe run lt hi hj target target' b hb'


#axiomsClean delivery_order
/--
info: Trust assumptions used by delivery_order:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_order

#axiomsClean drf
/--
info: Trust assumptions used by drf:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions drf

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
