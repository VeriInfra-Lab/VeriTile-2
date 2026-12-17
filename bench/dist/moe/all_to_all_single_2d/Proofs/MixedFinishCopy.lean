import bench.dist.moe.all_to_all_single_2d.Proofs.MixedClear

/-! D1 #1472. Complete one rank's staging work while unrelated
packets may still be in flight. The projected state stays fixed. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

open Staging (book)

/-- Follow just the staging agent of rank r from whichever of its
copy, release and retirement choices remain. -/
theorem finish_copy (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g) (r : Fin p.W) :
    ∃ ys u, Run (Combined.launch p rows cols (Grid.launch p sms w)) f ys u ∧
      Rel p (Grid.launch p sms w) u g ∧ u.pc (copyAgentOf r) = none ∧
      ∀ a, a ≠ copyAgentOf r → u.pc a = f.pc a := by
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  let a := copyAgentOf r
  let e : Emission := ⟨a,(book r).release,.noValue⟩
  let finish := fun v : Config PC => ∃ ys u, Run l v ys u ∧
    Rel p (Grid.launch p sms w) u g ∧ u.pc a = none ∧ ∀ b, b ≠ a → u.pc b = v.pc b
  have prepend_step {v z : Config PC} (st : step l v (.agent a) z) (tail : finish z) :
      finish v := by
    obtain ⟨_,u,path,projected,off,frame⟩ := tail
    refine ⟨_,u,.cons st path,projected,off,?_⟩
    intro b ne
    rw [frame b ne]
    cases st <;> exact Function.update_of_ne ne _ _
  have close {v : Config PC} (rv : Rel p (Grid.launch p sms w) v g)
      (pc : v.pc a = some (.ready .copyAcquire)) : finish v := by
    obtain ⟨u,last,_,_,_,off,frame⟩ := Combined.retire (p := p) (rows := rows) (cols := cols)
      (sms := sms) (w := w) (f := v) [r] (by simp) (by simpa [a] using pc)
    refine ⟨_,u,last,?_,off r List.mem_cons_self,fun b ne => frame b (by simpa [a] using ne)⟩
    change Run l v [.agent a] u at last
    cases last with
    | cons st endRun => cases endRun; exact copy r rv st
  have release {v : Config PC} (rv : Rel p (Grid.launch p sms w) v g)
      (pc : v.pc a = some (.waiting e [] (fun _ => .copyAcquire)))
      (zero : Flag v.mem r 0) : finish v := by
    let z : Config PC := { v with
      mem := w.put v.mem (book r).word (.of .nat 1)
      history := v.history ++ [.issued a e]
      pc := Function.update v.pc a (some (.ready .copyAcquire)) }
    have st : step l v (.agent a) z := by
      refine step.fire pc (fun x hx => by obtain rfl := List.mem_singleton.mp hx; rfl)
        (.cons ?_ ?_ ?_ (.bump a ⟨.word (book r).word,.add,1,.atomic .gpu .release⟩ 0
          (fun _ => zero)) (.nil _))
      · intro k q m hit
        simp [e,CurrentStreamOrder.Bookkeeping.release,Event.accesses,Bump.accesses] at hit
        obtain ⟨_,rfl,_⟩ := hit
        exact ⟨trivial, Or.inl rfl⟩
      · intro k q m hit
        simp [e,CurrentStreamOrder.Bookkeeping.release,Event.accesses,Bump.accesses] at hit
        obtain ⟨_,rfl,_⟩ := hit
        exact Mixed.clear safe reach rv _ (by simp [book])
      · simp [e,PendingFence,CurrentStreamOrder.Bookkeeping.release]
    exact prepend_step st (close (copy r rv st) (by simp [z]))
  rcases (copy_position r rel).2 with ⟨pc,zero⟩ | ⟨pc,zero,_⟩ | ⟨pc|pc,_⟩
  · let v : Config PC := { f with
      mem := p.stageSendState r "input_tensor" f.mem
      history := f.history ++ [.segment a (p.stageSendReads r "input_tensor") (p.stageSendWrites r)]
      pc := Function.update f.pc a (some (.waiting e [] (fun _ => .copyAcquire))) }
    have code : p.stageSendSeg r "input_tensor" = (l.program a).segment .done := by
      simp only [l,a,Combined.launch,decode_none (roleOf_copy r),prepend,roleOf_copy]
    have next : ((l.program a).next .done f.mem).cursor =
        some (.waiting e [] (fun _ => .copyAcquire)) := by
      simp only [l,a,Combined.launch,decode_none (roleOf_copy r),prepend,roleOf_copy]
      rfl
    have allowed : ∀ q ∈ p.stageSendReads r "input_tensor" ∪ p.stageSendWrites r,
        AccessibleAt l.symm a q ∧ ¬ InFlight f.trace q := by
      intro q h
      rcases h with ⟨_,_,rfl⟩ | ⟨_,_,rfl⟩ <;>
        exact ⟨⟨trivial, Or.inl rfl⟩,Mixed.clear safe reach rel _ (by simp [sendAddr,regAddr])⟩
    have st : step l f (.agent a) v := by
      have stepCopy := step.segment (s := f) (l := l) (a := a)
        (mem := p.stageSendState r "input_tensor" f.mem) pc code rfl allowed rfl
      rw [next] at stepCopy
      exact stepCopy
    refine prepend_step st (release (copy r rel st) (by simp [v]) ?_)
    change ((p.stageSendState r "input_tensor" f.mem).cell (book r).word).readAs .nat = _
    rw [p.stageSendState_cell_frame r _ _ (by simp [Params.stageSendWrites,sendAddr,book])]
    exact zero
  · exact release rel pc zero
  · exact close rel pc
  · exact ⟨[],f,.nil _,rel,pc,fun _ _ => rfl⟩

#axiomsClean finish_copy
/--
info: Trust assumptions used by finish_copy:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_copy

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
