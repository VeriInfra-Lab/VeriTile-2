import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAll

/-! #1472. An issuer waiting for its own copy is blocked on a valid
zero word, or enabled by the release. The pending queues may be live. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open private finish_wait from bench.dist.moe.all_to_all_single_2d.Proofs.MixedFinishSender

theorem early_ok {cur : Cursor PC} {pid : Fin p.W} {q : PC}
    (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g)
    (start : (Grid.launch p sms w).start (sendAgentOf s pid) = some q)
    (original : g.pc (sendAgentOf s pid) = some (.ready q))
    (early : Early (p := p) s pid q (f.pc (sendAgentOf s pid)))
    (pc : f.pc (sendAgentOf s pid) = some cur)
    (disabled : ¬ ∃ z, step (Combined.launch p rows cols (Grid.launch p sms w)) f
      (.agent (sendAgentOf s pid)) z) :
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within (sendAgentOf s pid)) ∧
        BlockedGroup (Combined.launch p rows cols (Grid.launch p sms w)) (sendAgentOf s pid)
          f.toMachine (h :: t) := by
  let a := sendAgentOf s pid
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  rcases early with before | wait
  · have code : idleSeg a = (l.program a).segment .copyAcquire := by
      simp only [l,a,Combined.launch,decode_none (roleOf_send s pid),prepend,roleOf_send,
        Grid.launch,Grid.withRoutes,Grid.program]
      unfold Grid.sender
      split <;> rfl
    exact (disabled ⟨_,step.segment (mem := f.mem) before code rfl
      (fun _ h => by simp [idleSeg] at h) rfl⟩).elim
  · have free := clear safe reach rel (book s).word (by simp [book])
    have zero : Flag f.mem s 0 := by
      rcases (copy_position s rel).2 with ⟨_,z⟩ | ⟨_,z,_⟩ | ⟨_,ok⟩
      · exact z
      · exact z
      · obtain ⟨u,mv,_⟩ := finish_wait (rows := rows) (cols := cols) rel start original wait ok.1 free
        exact (disabled ⟨u,mv⟩).elim
    rw [wait] at pc
    cases pc
    let x : Emission := ⟨a,(book s).acquire,.noValue⟩
    refine ⟨fun y h => by obtain rfl := List.mem_singleton.mp h; rfl,
      [],x,[],f.toMachine,[],rfl,.nil _,?_,?_,.inr ⟨.word (book s).word,.ge,1,
      .atomic .gpu .acquire,0,rfl,rfl,zero,Nat.not_succ_le_zero 0⟩⟩
    · intro kind r mode h
      simp [x,book,CurrentStreamOrder.Bookkeeping.acquire,Event.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      exact ⟨trivial,Or.inl rfl⟩
    · intro kind r mode h
      simp [x,book,CurrentStreamOrder.Bookkeeping.acquire,Event.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      exact free


#axiomsClean early_ok
/--
info: Trust assumptions used by early_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions early_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
