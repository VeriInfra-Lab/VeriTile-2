import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSendConflict
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedRetained

/-! #1472. Race freedom for the one-call combined execution. B3(b) is
used separately for input staging and the post-rendezvous receiver. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Shadow (midUse)
open Staging (handoff)

theorem drf (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (cap : p.FitsCapacity) (width : 0 < p.H)
    (fresh : ∀ r : Fin p.W, Flag init r 0) (mid : FreshMidMarkers p.W init)
    (stage : ∀ r i : Fin p.W, i.val < sms →
      Assumption.same_rank_current_stream_order (handoff r i))
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    DRF (Combined.launch p rows cols (Grid.launch p sms w)) init := by
  intro cs f run race
  obtain ⟨_,g,reach,rel⟩ := project safe fresh run
  obtain ⟨idx⟩ := rel.log.index
  obtain ⟨i,j,x,y,q,k,k',m,m',lt,hi,hj,ax,ay,write,atomic,hb⟩ := race
  by_cases hx : Extra p.W x <;> by_cases hy : Extra p.W y
  · rcases hx.access ax with ⟨r,load⟩ | ⟨r,d,_,_,rfl,sp,live⟩ | ⟨r,sp,_,rfl⟩ <;>
      rcases hy.access ay with ⟨v,load'⟩ | ⟨v,t,_,_,rfl,sp',live'⟩ | ⟨v,sp',_,rfl⟩ <;>
      try solve | rw [r] at v; contradiction
    · subst k k'
      rcases write with a | a <;> cases a
    · have eq : d = t := Fin.ext (Space.global.inj (sp.symm.trans sp'))
      subst t
      exact copy_once run d lt hi hj ⟨q,live'⟩
    · have eq := Space.global.inj (sp.symm.trans sp')
      exact atomic ⟨eq,eq⟩
  · exact hb (send_conflict safe pos fresh stage run reach idx hi hj ax ay hx hy).2
  · exact Nat.lt_asymm lt (send_conflict safe pos fresh stage run reach idx hj hi ay ax hy hx).1
  · obtain ⟨u,a,ha,rfl,aa,oa⟩ := kept idx hi ax hx
    obtain ⟨v,b,hb',rfl,ab,ob⟩ := kept idx hj ay hy
    apply retained safe pos cap width mid order run reach idx lt ha hb' aa ab write _ hb
    rwa [oa,ob]


#axiomsClean drf
/--
info: Trust assumptions used by drf:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions drf

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
