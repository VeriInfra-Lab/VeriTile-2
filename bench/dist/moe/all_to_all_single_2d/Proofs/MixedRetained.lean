import bench.dist.moe.all_to_all_single_2d.Proofs.MixedDeliveryOrder

/-! #1472. Conflicts retained by the projection. Both occurrence
positions below are mapped into the actual combined history. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Shadow (midUse)

theorem retained (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (cap : p.FitsCapacity) (width : 0 < p.H)
    (mid : FreshMidMarkers p.W init)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s))
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {ys : Schedule} (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) ys g)
    (idx : Index p.W f.history g.history)
    {i j : Nat} {x y : Occurrence} {q : Addr} {k k' : AccessKind} {m m' : Mode}
    (real : idx.pos i < idx.pos j)
    (hi : g.history[i]? = some x) (hj : g.history[j]? = some y)
    (ax : x.access q k m) (ay : y.access q k' m')
    (write : k.writes = true ∨ k'.writes = true)
    (atomic : ¬ Mode.AtomicFor x.owner y.owner m m')
    (hb : ¬ HB (Combined.launch p rows cols (Grid.launch p sms w)) f.history q
      (idx.pos i) (idx.pos j)) : False := by
  have lt := idx.reflect (List.getElem?_eq_some_iff.mp hi).1 real
  rcases Shadow.by_region safe reach hi ax with ⟨r,hx⟩ | ⟨r,hx⟩ | ⟨r,hx⟩ | ⟨r,hx⟩ <;>
    rcases Shadow.by_region safe reach hj ay with ⟨v,hy⟩ | ⟨v,hy⟩ | ⟨v,hy⟩ | ⟨v,hy⟩ <;>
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
    exact Shadow.worker_once reach d s i j lt ⟨q,u⟩ hi hj
  · rcases hx with ⟨d,t,rfl,rfl,sp,live⟩ | ⟨s,d,pid,_,rfl,target,b,hb',rfl⟩ <;>
      rcases hy with ⟨e,t',rfl,rfl,sp',live'⟩ | ⟨s',e,pid',_,rfl,target',b',hb'',cell⟩
    · rcases write with h | h <;> cases h
    · have eq : d = e := Fin.ext (Space.global.inj (sp.symm.trans (congrArg Addr.space cell)))
      subst e
      exact Nat.lt_asymm real (delivery_order safe pos mid order run reach idx sp target' live hj hi).1
    · have eq : d = e := Fin.ext (Space.global.inj sp')
      subst e
      exact hb (delivery_order safe pos mid order run reach idx sp' target live' hi hj).2
    · obtain ⟨rfl,rfl,_⟩ := p.recvCell_disjoint cap width hb' hb'' cell
      exact Shadow.no_second_write cap safe reach lt hi hj target target' b hb'




#axiomsClean retained
/--
info: Trust assumptions used by retained:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions retained

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
