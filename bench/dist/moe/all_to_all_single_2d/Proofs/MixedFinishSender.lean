import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSync

/-! #1472. After retiring the staging copies, run any remaining sender
acquires without disturbing a delivery or a receiver. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

variable {q : PC} {pid : Fin p.W}

private theorem finish_wait
    (rel : Rel p (Grid.launch p sms w) f g)
    (start : (Grid.launch p sms w).start (sendAgentOf s pid) = some q)
    (original : g.pc (sendAgentOf s pid) = some (.ready q))
    (wait : f.pc (sendAgentOf s pid) =
      some (.waiting ⟨sendAgentOf s pid,(book s).acquire,.noValue⟩ [] (fun _ => q)))
    (one : Flag f.mem s 1) (free : ¬ InFlight f.trace (book s).word) :
    ∃ u, step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent (sendAgentOf s pid)) u ∧
      Rel p (Grid.launch p sms w) u g ∧ u.pc (sendAgentOf s pid) = g.pc (sendAgentOf s pid) ∧
      (∀ a, a ≠ sendAgentOf s pid → u.pc a = f.pc a) := by
  let a := sendAgentOf s pid
  let e : Emission := ⟨a, (book s).acquire, .noValue⟩
  let u : Config PC := { f with
    history := f.history ++ [.issued a e]
    pc := Function.update f.pc a (some (.ready q)) }
  have st : step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent a) u := by
    refine step.fire wait (fun x hx => by obtain rfl := List.mem_singleton.mp hx; rfl)
      (.cons ?_ ?_ ?_
        (.wait a (.word (book s).word) .ge 1 (.atomic .gpu .acquire) 1 one le_rfl) (.nil _))
    · intro kind r mode h
      simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_, rfl, _⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    · intro kind r mode h
      simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_, rfl, _⟩ := h
      exact free
    · simp [PendingFence, CurrentStreamOrder.Bookkeeping.acquire]
  exact ⟨u,st,early_step rel start original (.inr wait) st,
    by simp only [u,a,Function.update_self,original],
    fun b ne => Function.update_of_ne ne _ _⟩

theorem finish_sender (rel : Rel p (Grid.launch p sms w) f g)
    (off : ∀ r : Fin p.W, f.pc (copyAgentOf r) = none)
    (s pid : Fin p.W) (free : ¬ InFlight f.trace (book s).word) :
    ∃ xs u, Run (Combined.launch p rows cols (Grid.launch p sms w)) f xs u ∧
      Rel p (Grid.launch p sms w) u g ∧ u.pc (sendAgentOf s pid) = g.pc (sendAgentOf s pid) ∧
      (∀ a, a ≠ sendAgentOf s pid → u.pc a = f.pc a) := by
  rcases rel.pc (sendAgentOf s pid) with ⟨_,eq,_⟩ | ⟨r,i,q,eq,start,original,early⟩ | ⟨r,eq,_⟩
  · exact ⟨[],f,.nil _,rel,eq,fun _ _ => rfl⟩
  · obtain ⟨rfl,rfl⟩ := sendAgentOf_inj eq
    have one : Flag f.mem s 1 := by
      have loc := (copy_position s rel).2
      rw [off] at loc
      rcases loc with ⟨e,_⟩ | ⟨e,_⟩ | ⟨_,ready⟩
      · contradiction
      · contradiction
      · exact ready.1
    rcases early with pc | wait
    · let a := sendAgentOf s pid
      let l := Combined.launch p rows cols (Grid.launch p sms w)
      have code : idleSeg a = (l.program a).segment .copyAcquire := by
        simp only [l,a,Combined.launch,decode_none (roleOf_send s pid),prepend,roleOf_send,
          Grid.launch,Grid.withRoutes,Grid.program]
        unfold Grid.sender
        split <;> rfl
      let mid : Config PC := { f with
        history := f.history ++ [.segment a ∅ ∅]
        pc := Function.update f.pc a (((l.program a).next .copyAcquire f.mem).cursor) }
      have st : step l f (.agent a) mid :=
        step.segment (mem := f.mem) pc code rfl (fun _ h => by simp [idleSeg] at h) rfl
      have wait : mid.pc a = some (.waiting ⟨a,(book s).acquire,.noValue⟩ [] (fun _ => q)) := by
        simp only [mid,Function.update_self,l,a,Combined.launch,decode_none (roleOf_send s pid),
          prepend,roleOf_send,start,Option.getD_some]
        rfl
      have tr : mid.trace = f.trace := by simp [mid,Machine.trace,Occurrence.event?]
      obtain ⟨u,mv,next,endPC,frame⟩ := finish_wait (rows := rows) (cols := cols)
        (early_step rel start original (.inl pc) st) start original wait one (tr ▸ free)
      refine ⟨_,u,.cons st (.cons mv (.nil _)),next,endPC,fun b ne => ?_⟩
      rw [frame b ne]
      exact Function.update_of_ne ne _ _
    · obtain ⟨u,mv,next,endPC,frame⟩ := finish_wait (rows := rows) (cols := cols)
        rel start original wait one free
      exact ⟨_,u,.cons mv (.nil _),next,endPC,frame⟩
  · exact (HostBarrier.sendAgent_ne_copyAgent _ _ _ eq).elim


#axiomsClean finish_wait
/--
info: Trust assumptions used by finish_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_wait

#axiomsClean finish_sender
/--
info: Trust assumptions used by finish_sender:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_sender

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
