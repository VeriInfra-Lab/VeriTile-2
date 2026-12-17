import bench.dist.moe.all_to_all_single_2d.Proofs.StageAcquire

/-! D1 (#1472). The staging prefix changes only the copy and active
senders of each rank. Its entry for every other agent is the grid's. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites}

/-- The agents that consume the two extra kinds of staging instruction. -/
def Participates {W : Nat} (sms : Nat) (r : Fin W) (a : Agent) : Prop :=
  a = copyAgentOf r ∨ ∃ pid : Fin W, pid.val < sms ∧ a = sendAgentOf r pid

theorem rank_unique {W : Nat} {r t : Fin W} {a : Agent}
    (h : Participates sms r a) (g : Participates sms t a) : r = t := by
  rcases h with rfl | ⟨i,_,rfl⟩ <;> rcases g with eq | ⟨j,_,eq⟩
  · have he := congrArg (roleOf W) eq
    simpa only [roleOf_copy, Option.some.injEq, Role.copy.injEq] using he
  · exact (HostBarrier.sendAgent_ne_copyAgent _ _ _ eq.symm).elim
  · exact (HostBarrier.sendAgent_ne_copyAgent _ _ _ eq).elim
  · exact (sendAgentOf_inj eq).1

structure Prepared (p : Params) (sms : Nat) (f : Config PC) (r : Fin p.W) : Prop where
  copy : f.pc (copyAgentOf r) = some (.ready .done)
  send : ∀ pid : Fin p.W, pid.val < sms → f.pc (sendAgentOf r pid) = some (.ready .copyAcquire)
  fresh : (f.mem.cell (book r).word).readAs .nat = some 0

theorem prepared_initial (m : DistState) (r : Fin p.W)
    (fresh : (m.cell (book r).word).readAs .nat = some 0) :
    Prepared p sms ((prepend p (Grid.launch p sms w)).initial m) r := by
  refine ⟨?_,?_,fresh⟩
  · simp only [Launch.initial, prepend, Grid.launch, Grid.withRoutes, Grid.start,
      roleOf_copy, launch_start_copy, Option.map_some]
  · intro pid active
    exact congrArg (Option.map Cursor.ready) (acquire_start (w := w) r pid active).1

theorem untouched (pos : 0 < sms) (p : Params) (w : CellWrites) (a : Agent)
    (outside : ∀ r : Fin p.W, ¬ Participates sms r a) :
    (prepend p (Grid.launch p sms w)).start a = (Grid.launch p sms w).start a := by
  have unchanged (h : (Grid.launch p sms w).start a = none) :
      (prepend p (Grid.launch p sms w)).start a = (Grid.launch p sms w).start a := by
    simp only [prepend,h,Option.map_none]
  rcases roleOf_cases (W := p.W) a with ⟨r,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · have off : ¬ i.val < sms := fun active => outside r (.inr ⟨i,active,rfl⟩)
    have empty : Grid.targets p.W sms i = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro d hd
      simp only [Grid.targets,List.mem_filter,beq_iff_eq] at hd
      exact off (hd.2 ▸ Nat.mod_lt d.val pos)
    apply unchanged
    simp only [Grid.launch, Grid.withRoutes, Grid.start, roleOf_send, Grid.routes,
      Grid.planned, empty, List.map_nil, Grid.first]
  · simp [prepend,roleOf_mid]
  · exact (outside r (.inl rfl)).elim
  · simp [prepend,roleOf_trail]
  · simp [prepend,hn]

theorem run_then {l : Launch PC} {s t u : Config PC} {xs ys : Schedule}
    (left : Run l s xs t) (right : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction left with
  | nil => exact right
  | cons first _ ih => exact .cons first (ih right)

#axiomsClean rank_unique
/--
info: Trust assumptions used by rank_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions rank_unique

#axiomsClean prepared_initial
/--
info: Trust assumptions used by prepared_initial:
  none
-/
#guard_msgs in
#print_trust_assumptions prepared_initial

#axiomsClean untouched
/--
info: Trust assumptions used by untouched:
  none
-/
#guard_msgs in
#print_trust_assumptions untouched

#axiomsClean run_then
/--
info: Trust assumptions used by run_then:
  none
-/
#guard_msgs in
#print_trust_assumptions run_then

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
