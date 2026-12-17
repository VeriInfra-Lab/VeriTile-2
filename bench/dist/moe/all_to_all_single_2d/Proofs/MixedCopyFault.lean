import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAll

/-! D1 #1472. Every live staging agent has an immediate step, even
with unrelated in-flight traffic. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

open Staging (book)

theorem copy_enabled {cur : Cursor PC} (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g) (r : Fin p.W)
    (pc : f.pc (copyAgentOf r) = some cur) :
    ∃ z, step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent (copyAgentOf r)) z := by
  let a := copyAgentOf r
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  rcases (copy_position r rel).2 with ⟨start,_⟩ | ⟨wait,zero,_⟩ | ⟨last|off,_⟩
  · have code : p.stageSendSeg r "input_tensor" = (l.program a).segment .done := by
      simp only [l,a,Combined.launch,decode_none (roleOf_copy r),prepend,roleOf_copy]
    refine ⟨_,step.segment (mem := p.stageSendState r "input_tensor" f.mem)
      start code rfl ?_ rfl⟩
    intro q hit
    rcases hit with ⟨_,_,rfl⟩ | ⟨_,_,rfl⟩ <;>
      exact ⟨⟨trivial, Or.inl rfl⟩,Mixed.clear safe reach rel _ (by simp [sendAddr,regAddr])⟩
  · refine ⟨_,step.fire wait (fun x hx => by obtain rfl := List.mem_singleton.mp hx; rfl)
      (.cons ?_ ?_ ?_ (.bump a ⟨.word (book r).word,.add,1,.atomic .gpu .release⟩ 0
        (fun _ => zero)) (.nil _))⟩
    · intro k q m hit
      simp [CurrentStreamOrder.Bookkeeping.release,Event.accesses,Bump.accesses] at hit
      obtain ⟨_,rfl,_⟩ := hit
      exact ⟨trivial, Or.inl rfl⟩
    · intro k q m hit
      simp [CurrentStreamOrder.Bookkeeping.release,Event.accesses,Bump.accesses] at hit
      obtain ⟨_,rfl,_⟩ := hit
      exact Mixed.clear safe reach rel _ (by simp [book])
    · simp [PendingFence,CurrentStreamOrder.Bookkeeping.release]
  · obtain ⟨u,retire,_⟩ := Combined.retire (p := p) (rows := rows) (cols := cols)
      (sms := sms) (w := w) (f := f) [r] (by simp) (by simpa using last)
    change Run l f [.agent a] u at retire
    cases retire with
    | cons st _ => exact ⟨_,st⟩
  · rw [off] at pc
    contradiction

#axiomsClean copy_enabled
/--
info: Trust assumptions used by copy_enabled:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_enabled

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
