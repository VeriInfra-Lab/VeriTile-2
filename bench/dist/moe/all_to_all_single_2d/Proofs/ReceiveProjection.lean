import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowFire
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowDeliver
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowWork

/-! #1472. Any finite prefix projects to a reachable D1 grid state.
The old aggregate copy remains parked in the projected schedule. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

private theorem original {a : Agent} (ctrl : control p.W a = true) :
    (plug p rows cols (Grid.launch p sms w)).program a = (Grid.launch p sms w).program a ∧
    (plug p rows cols (Grid.launch p sms w)).start a = (Grid.launch p sms w).start a := by
  unfold control at ctrl
  cases e : roleOf p.W a with
  | none => simp [e] at ctrl
  | some r =>
    have no := decode_none e
    cases r <;> simp [e] at ctrl <;> simp [plug,e,no]

private theorem idle {a : Agent} (ctrl : control p.W a = true) (pc : PC) (m n : DistState) :
    let pr := (Grid.launch p sms w).program a
    pr.segment pc = idleSeg a ∧ pr.next pc m = pr.next pc n := by
  simp only [Grid.launch,Grid.withRoutes,Grid.program]
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send,Grid.sender]
    split <;> exact ⟨rfl,rfl⟩
  · simp only [roleOf_mid]
    exact ⟨rfl,rfl⟩
  · simp [control,roleOf_copy] at ctrl
  · simp only [roleOf_trail]
    exact ⟨rfl,rfl⟩
  · simp [control,hn] at ctrl

theorem active {a : Agent} {c : Cursor PC}
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (pc : f.pc a = some c) :
    control p.W a = true ∨ ∃ d s : Fin p.W, a = worker d s := by
  cases e : decode p.W a with
  | some pair => exact .inr ⟨pair.1,pair.2,of_decode e⟩
  | none =>
    left
    by_contra no
    have dead : ((plug p rows cols (Grid.launch p sms w)).initial init).pc a = none := by
      cases r : roleOf p.W a with
      | none => simp [Launch.initial,plug,e,r,Grid.launch,Grid.withRoutes,Grid.start,
          launch_start_none_of_role p w r]
      | some role =>
        cases role <;> simp [control,r] at no
        simp [Launch.initial,plug,e,r]
    rw [stays_finished run dead] at pc
    contradiction

theorem network {a : Agent} {u : Config PC}
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (ctrl : control p.W a = true)
    (st : step (plug p rows cols (Grid.launch p sms w)) f (.agent a) u) :
    ∃ z, step (Grid.launch p sms w) g (.agent a) z ∧ Rel p.W u z := by
  cases st with
  | @segment _ pc seg m atPC code own access success =>
    obtain ⟨id,next⟩ := idle (sms := sms) (w := w) ctrl pc f.mem g.mem
    have prog := (original (rows := rows) (cols := cols) (sms := sms) (w := w) ctrl).1
    rw [prog,id] at code
    subst seg
    have eq : f.mem = m := Option.some.inj success
    subst m
    refine ⟨_,step.segment (seg := idleSeg a) (mem := g.mem)
      ((rel.pc _ ctrl).symm.trans atPC) id.symm rfl (fun _ h => by simp [idleSeg] at h) rfl,
      rel.same,rel.pending,rel.log.keep _,?_⟩
    intro b ok
    by_cases eq : b = a
    · subst b
      simp only [Function.update_self,prog,next]
    · simp only [Function.update_of_ne eq,rel.pc _ ok]
  | fire atPC own evs => exact fire reach rel ctrl atPC own evs

theorem project (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) :
    ∃ ys g, Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) ys g ∧ Rel p.W f g := by
  let l := plug p rows cols (Grid.launch p sms w)
  let base := Grid.launch p sms w
  have go {x y : Config PC} {xs} (path : Run l x xs y) :
      ∀ {pre bs u}, Run l (l.initial init) pre x → Run base (base.initial init) bs u →
        Rel p.W x u → ∃ ys g, Run base (base.initial init) ys g ∧ Rel p.W y g := by
    induction path with
    | nil => exact fun _ reach rel => ⟨_,_,reach,rel⟩
    | @cons x z y c xs st _ ih =>
      intro pre bs u prefixRun reach rel
      have now := chain prefixRun (.cons st (.nil _))
      cases c with
      | delivery i =>
        obtain ⟨j,v,mv,next⟩ := deliver reach rel st
        exact ih now (chain reach (.cons mv (.nil _))) next
      | agent a =>
        have live : ∃ cur, x.pc a = some cur := by
          cases st with
          | segment pc => exact ⟨_,pc⟩
          | fire pc => exact ⟨_,pc⟩
        obtain ⟨cur,pc⟩ := live
        rcases active prefixRun pc with ctrl | ⟨d,s,rfl⟩
        · obtain ⟨v,mv,next⟩ := network reach rel ctrl st
          exact ih now (chain reach (.cons mv (.nil _))) next
        · exact ih now reach (work prefixRun rel safe st)
  apply go run (.nil _) (.nil _)
  refine ⟨fun _ _ => rfl,rfl,.nil,?_⟩
  intro a ctrl
  exact congrArg (Option.map Cursor.ready) (original ctrl).2


#axiomsClean original
/--
info: Trust assumptions used by original:
  none
-/
#guard_msgs in
#print_trust_assumptions original

#axiomsClean idle
/--
info: Trust assumptions used by idle:
  none
-/
#guard_msgs in
#print_trust_assumptions idle

#axiomsClean active
/--
info: Trust assumptions used by active:
  none
-/
#guard_msgs in
#print_trust_assumptions active

#axiomsClean network
/--
info: Trust assumptions used by network:
  none
-/
#guard_msgs in
#print_trust_assumptions network

#axiomsClean project
/--
info: Trust assumptions used by project:
  none
-/
#guard_msgs in
#print_trust_assumptions project

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
