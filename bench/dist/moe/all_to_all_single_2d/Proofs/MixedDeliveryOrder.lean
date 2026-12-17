import bench.dist.moe.all_to_all_single_2d.Proofs.MixedStream

/-! #1472. A delivered slot precedes its reader via the same issuer's
counted wait and the rank rendezvous, even if other issuers are staging. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Shadow (midUse)

theorem delivery_order (safe : ∀ d s, Shape p d s rows cols)
    (pos : 0 < sms) (mid : FreshMidMarkers p.W init)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s))
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {ys : Schedule} (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) ys g)
    (idx : Index p.W f.history g.history)
    {s d pid t : Fin p.W} {i j start : Nat} {q : Addr} (space : q.space = .global d.val)
    (target : d ∈ Grid.targets p.W sms pid) (live : (reads p d t).Nonempty)
    (delivery : g.history[i]? = some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) start))
    (copy : g.history[j]? = some (.segment (worker d t) (reads p d t) (writes p d t))) :
    idx.pos i < idx.pos j ∧
      HB (Combined.launch p rows cols (Grid.launch p sms w)) f.history q (idx.pos i) (idx.pos j) := by
  obtain ⟨r,a,ra,aj,release,acquire⟩ :=
    Shadow.worker_causal safe reach (middle_fresh p mid) d t j live copy
  have active : pid.val < sms := by
    rw [← beq_iff_eq.mp (List.mem_filter.mp target).2]
    exact Nat.mod_lt _ pos
  obtain ⟨iw,irv,lt,wr,rr,wait,rv⟩ := Shadow.delivery_before safe reach active delivery release
  have lt' := idx.strict _ _ lt (List.getElem?_eq_some_iff.mp wait).1
  have wr' := idx.strict _ _ wr (List.getElem?_eq_some_iff.mp rv).1
  have rr' := idx.strict _ _ rr (List.getElem?_eq_some_iff.mp release).1
  have ra' := idx.strict _ _ ra (List.getElem?_eq_some_iff.mp acquire).1
  have aj' := idx.strict _ _ aj (List.getElem?_eq_some_iff.mp copy).1
  have source : ∃ ticket, f.history[idx.pos i]? =
      some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) ticket) := by
    obtain ⟨x,hx,twin⟩ := idx.forward _ _ delivery
    cases twin <;> exact ⟨_,hx⟩
  obtain ⟨ticket,startAt⟩ := source
  obtain ⟨_,copied,twin⟩ := idx.forward _ _ copy
  cases twin
  exact ⟨idx.strict _ _ (by omega) (List.getElem?_eq_some_iff.mp copy).1,
    (delivery_worker_hb safe mid order run reach idx space lt' wr' rr' ra' aj'
      startAt (idx.issue wait) (idx.issue rv) (idx.issue release) (idx.issue acquire) copied).2⟩


#axiomsClean delivery_order
/--
info: Trust assumptions used by delivery_order:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_order

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
