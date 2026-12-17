import bench.dist.moe.all_to_all_single_2d.Proofs.MixedExtra
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSendOrder

/-! #1472. When a staging action and a retained action access the
same word, it must be a staged send word read at deferred delivery. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Staging (handoff)

theorem send_conflict (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (fresh : ∀ r : Fin p.W, Flag init r 0)
    (order : ∀ r i : Fin p.W, i.val < sms →
      Assumption.same_rank_current_stream_order (handoff r i))
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {ys : Schedule} (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) ys g)
    (idx : Index p.W f.history g.history)
    {i j : Nat} {x y : Occurrence} {q : Addr} {k k' : AccessKind} {m m' : Mode}
    (hi : f.history[i]? = some x) (hj : f.history[j]? = some y)
    (ax : x.access q k m) (ay : y.access q k' m')
    (extra : Extra p.W x) (normal : ¬ Extra p.W y) :
    i < j ∧ HB (Combined.launch p rows cols (Grid.launch p sms w)) f.history q i j := by
  obtain ⟨u,z,hz,rfl,twin⟩ := idx.back _ _ hj normal
  have acc : z.access q k' m' := by cases twin <;> exact ay
  rcases extra.access ax with ⟨reg,_⟩ | ⟨reg,r,rd,wr,rfl,sp,hit⟩ | ⟨reg,_⟩ <;>
    rcases Shadow.by_region safe reach hz acc with ⟨v,_⟩ | ⟨v,_⟩ | ⟨v,_⟩ | ⟨v,_⟩ <;>
    try solve | rw [reg] at v; contradiction
  obtain ⟨s,d,pid,issue,eq,target,off,bound,cell⟩ :
      ∃ s d pid : Fin p.W, ∃ t, z = .delivered (sendAgentOf s pid) (Grid.transfer p s pid d) t ∧
        d ∈ Grid.targets p.W sms pid ∧ ∃ off < p.count s d * p.H, q = p.sendCell s d off := by
    rcases Shadow.classify_access safe reach hz acc with
      ⟨_,_,_,⟨_,_,⟨_,_,_,_,e⟩⟩ | ⟨_,_,⟨_,_,_,_,e⟩⟩⟩ | ⟨_,_,e,_⟩ | ⟨_,_,_,e,_⟩ |
      ⟨s,d,pid,t,e,target,⟨_,_,_,_,cell⟩ | ⟨_,_,off,b,cell⟩⟩
    all_goals try solve | subst q; simp [recvAddr,Params.recvCell,midMarker,outAddr] at reg
    exact ⟨s,d,pid,t,e,target,off,b,cell⟩
  subst z
  obtain ⟨ticket,actual⟩ : ∃ ticket, f.history[idx.pos u]? =
      some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) ticket) := by
    cases twin <;> exact ⟨_,hj⟩
  have same : r = s := Fin.ext (Space.global.inj (sp.symm.trans (congrArg Addr.space cell)))
  subst r
  have active : pid.val < sms := by
    rw [← beq_iff_eq.mp (List.mem_filter.mp target).2]
    exact Nat.mod_lt _ pos
  obtain ⟨stage,rel,acq,cuts,hb⟩ := stage_order safe fresh run actual (order s pid active)
  have present : (p.stageSendWrites s).Nonempty := by
    have n := Nat.mul_le_mul_right p.H (p.sendOffset_add_le_totalSend s d)
    rw [Nat.add_mul] at n
    exact ⟨sendAddr s off,off,by omega,rfl⟩
  have equal : i = stage := by
    rcases lt_trichotomy i stage with lt | eq | gt
    · exact (copy_once run s lt hi cuts.staged present).elim
    · exact eq
    · exact (copy_once run s gt cuts.staged hi ⟨q,hit⟩).elim
  obtain ⟨_,_,_,_⟩ := cuts.sequence
  exact ⟨by omega,equal.symm ▸ hb q⟩


#axiomsClean send_conflict
/--
info: Trust assumptions used by send_conflict:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions send_conflict

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
