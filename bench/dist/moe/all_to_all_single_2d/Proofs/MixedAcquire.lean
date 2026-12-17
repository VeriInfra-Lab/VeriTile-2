import bench.dist.moe.all_to_all_single_2d.Proofs.MixedCopy

/-! #1472. The staging acquire may block, but if it fires then the
local input is already in send_buf. No data step has yet been taken by this issuer. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem acquired (rel : Rel p (Grid.launch p sms w) f g) (s : Fin p.W)
    {v : Nat} (read : Flag f.mem s v) (one : 1 ≤ v) : Ready p s f.mem g.mem := by
  rcases (copy_position s rel).2 with ⟨_,zero⟩ | ⟨_,zero,_⟩ | ⟨_,ready⟩
  · have eq : v = 0 := Option.some.inj (Eq.trans (Eq.symm read) zero)
    omega
  · have eq : v = 0 := Option.some.inj (Eq.trans (Eq.symm read) zero)
    omega
  · exact ready

theorem early_step {u : Config PC} (rel : Rel p (Grid.launch p sms w) f g)
    {s pid : Fin p.W} {q : PC}
    (start : (Grid.launch p sms w).start (sendAgentOf s pid) = some q)
    (original : g.pc (sendAgentOf s pid) = some (.ready q))
    (early : Early (p := p) s pid q (f.pc (sendAgentOf s pid)))
    (st : step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent (sendAgentOf s pid)) u) :
    Rel p (Grid.launch p sms w) u g := by
  cases st with
  | @segment _ pc seg mem hit code own access ok =>
    rcases early with before | wait
    · rw [before] at hit
      cases hit
      have id : seg = idleSeg (sendAgentOf s pid) := by
        rw [code]
        simp only [Combined.launch,decode_none (roleOf_send s pid),prepend,roleOf_send,
          Grid.launch,Grid.withRoutes,Grid.program]
        unfold Grid.sender
        split <;> rfl
      clear code
      subst seg
      have eq : f.mem = mem := Option.some.inj ok
      subst mem
      refine ⟨rel.same,rel.source,rel.pending,rel.live,rel.log.stage _ (.inl rfl) (.idle _),?_⟩
      intro a
      by_cases same : a = sendAgentOf s pid
      · subst a
        refine .inr (.inl ⟨s,pid,q,rfl,start,original,.inr ?_⟩)
        simp only [Function.update_self,Combined.launch,decode_none (roleOf_send s pid),
          prepend,roleOf_send,start,Option.getD_some]
        rfl
      · simpa only [Function.update_of_ne same] using rel.pc a
    · rw [wait] at hit
      cases hit
  | @fire _ h t k z vs hit _ events =>
    rcases early with before | wait
    · rw [before] at hit
      cases hit
    rw [wait] at hit
    cases hit
    cases events with
    | cons _ _ _ fire tail =>
      cases tail
      cases fire with
      | wait _ _ _ _ _ v read enabled =>
        have data := acquired rel s (v := v) read enabled
        refine ⟨rel.same,rel.source,rel.pending,rel.live,
          rel.log.stage _ (.inr ⟨_,s,.inr rfl⟩) (.acquire s pid),?_⟩
        intro a
        by_cases same : a = sendAgentOf s pid
        · subst a
          refine .inl ⟨fun _ => HostBarrier.sendAgent_ne_copyAgent _ _ _,?_,?_⟩
          · simp only [Function.update_self,original]
          · intro r j eq _
            obtain ⟨rfl,rfl⟩ := sendAgentOf_inj eq
            exact data
        · simpa only [Function.update_of_ne same] using rel.pc a


#axiomsClean acquired
/--
info: Trust assumptions used by acquired:
  none
-/
#guard_msgs in
#print_trust_assumptions acquired

#axiomsClean early_step
/--
info: Trust assumptions used by early_step:
  none
-/
#guard_msgs in
#print_trust_assumptions early_step

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
