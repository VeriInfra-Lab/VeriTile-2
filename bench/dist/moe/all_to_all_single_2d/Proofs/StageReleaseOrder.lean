import bench.dist.moe.all_to_all_single_2d.Proofs.StageMarker
import bench.dist.moe.all_to_all_single_2d.Proofs.StageDeliveryOrigin

/-! D1 #1472. Track each rank's staging marker through arbitrary mixed
prefixes. A successful acquire has an earlier release by that rank's copy.
The proof needs a fresh word, but no global staging boundary. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)
open HostBarrier (midBook midMarker)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule}
  {f : Config PC}

open private deliverMemory from VeriTile.Dist.Exec
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers

private theorem staged_values
    (run : Run (prepend p (Grid.launch p sms w)) ((prepend p (Grid.launch p sms w)).initial init) cs f)
    (o : Outstanding) (ho : o ∈ f.pending) : o.values = none := by
  let ok := fun (os : List Outstanding) =>
    ∀ x ∈ os, x.transfer.nbi = Bool.true → x.values = none
  have fire_ok {a m xs z vs} (fire : FireGroup (prepend p (Grid.launch p sms w)) a m xs z vs) :
      ok m.pending → ok z.pending := by
    induction fire with
    | nil => exact id
    | cons _ _ _ event _ ih =>
      intro prev
      apply ih
      cases event with
      | initiate a t _ =>
        intro x hx
        rcases List.mem_cons.mp hx with rfl | other
        · simp
        · exact prev _ other
      | _ => exact prev
  have go {u v ys} (r : Run (prepend p (Grid.launch p sms w)) u ys v) : ok u.pending → ok v.pending := by
    induction r with
    | nil => exact id
    | cons st _ ih =>
      intro prev
      apply ih
      cases st with
      | segment => exact prev
      | fire _ _ events => exact fire_ok events prev
      | deliver pend _ _ _ _ _ _ =>
        intro x hx
        exact prev _ (by
          rw [pend]
          exact List.mem_append.mpr ((List.mem_append.mp hx).imp_right (List.mem_cons_of_mem _)))
  obtain ⟨s, i, d, _, tr⟩ := staged_pending_route run o ho
  exact go run (fun _ h => by cases h) o ho (by rw [tr]; rfl)

def acquireAt (r pid : Fin p.W) : Occurrence :=
  .issued (sendAgentOf r pid) ⟨sendAgentOf r pid, (book r).acquire, .noValue⟩

structure MarkerInv (p : Params) (r : Fin p.W) (s : Config PC) : Prop where
  adds : ∀ x ∈ s.history, x.onlyAddsTo (.word (book r).word)
  cell : (s.mem.cell (book r).word).readAs .nat = some 0 ∨ releaseAt (p := p) r ∈ s.history
  beforeWait : ∀ (pid : Fin p.W) (j : Nat), s.history[j]? = some (acquireAt (p := p) r pid) →
    ∃ i, i < j ∧ s.history[i]? = some (releaseAt (p := p) r)

private theorem advance {s u : Config PC} {r : Fin p.W} (old : MarkerInv p r s)
    (x : Occurrence) (hist : u.history = s.history ++ [x])
    (add : x.onlyAddsTo (.word (book r).word))
    (cell : u.mem.cell (book r).word = s.mem.cell (book r).word ∨ x = releaseAt (p := p) r)
    (wait : ∀ pid, x = acquireAt (p := p) r pid → (s.mem.cell (book r).word).readAs .nat ≠ some 0) :
    MarkerInv p r u := by
  constructor
  · intro y hy
    rw [hist] at hy
    rcases List.mem_append.mp hy with h|h
    · exact old.adds _ h
    · rwa [List.mem_singleton.mp h]
  · rw [hist]
    rcases cell with same|rel
    · rw [same]
      exact old.cell.imp_right (fun h => List.mem_append.mpr (.inl h))
    · exact .inr (by simp [rel])
  · intro pid j seen
    rw [hist] at seen ⊢
    by_cases early : j < s.history.length
    · rw [List.getElem?_append_left early] at seen
      obtain ⟨i,ij,h⟩ := old.beforeWait pid j seen
      exact ⟨i,ij,by rwa [List.getElem?_append_left (lt_trans ij early)]⟩
    · have lt := (List.getElem?_eq_some_iff.mp seen).choose
      simp only [List.length_append,List.length_cons,List.length_nil] at lt
      have eq : j = s.history.length := by omega
      subst j
      rw [List.getElem?_append_right (le_refl _), Nat.sub_self] at seen
      have rel := old.cell.resolve_left (wait pid (Option.some.inj seen))
      obtain ⟨i,atI⟩ := List.mem_iff_getElem?.mp rel
      have il := (List.getElem?_eq_some_iff.mp atI).choose
      exact ⟨i,il,by rwa [List.getElem?_append_left il]⟩

theorem staged_marker_inv (run : Run (prepend p (Grid.launch p sms w))
    ((prepend p (Grid.launch p sms w)).initial init) cs f) (r : Fin p.W)
    (fresh : (init.cell (book r).word).readAs .nat = some 0) : MarkerInv p r f := by
  let l := prepend p (Grid.launch p sms w)
  have one {u v c xs} (past : Run l (l.initial init) xs u) (mv : step l u c v)
      (old : MarkerInv p r u) : MarkerInv p r v := by
    cases mv with
    | @segment a pc seg m _ code _ _ success =>
      subst seg
      obtain ⟨same,avoid⟩ := staged_segment r success
      refine advance old _ rfl ?_ (.inl same) (fun _ h => by cases h)
      intro q eq
      cases eq
      exact avoid
    | @fire a h t k final vs cursor _ grp =>
      obtain ⟨rfl, _, kind⟩ := staged_waiting past cursor
      cases grp with
      | cons _ _ _ action tail =>
        cases tail
        obtain ⟨add,cell⟩ := staged_fire r action kind
        refine advance old (.issued a h) rfl add cell ?_
        intro pid he zero
        unfold acquireAt at he
        cases he
        exact no_acquire_zero r pid zero action
    | @deliver front back o b oldValue pend bound =>
      have ho : o ∈ u.pending := by simp [pend]
      obtain ⟨src, pid, d, _, tr⟩ := staged_pending_route past o ho
      have vals := staged_values past o ho
      refine advance old _ rfl ?_ (.inl ?_) (fun _ h => by cases h)
      · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, tr, Grid.transfer, sendTransfer,
          Params.recvCell, recvAddr, book]
      · rcases o with ⟨owner,t,ticket,values⟩
        dsimp only at tr vals bound
        subst t values
        cases bound
        exact deliverMemory_sendTransfer_frame p w u.toMachine src d ticket oldValue (by
          intro k _ he
          have := congrArg Addr.region he
          simp [book, Params.recvCell, recvAddr] at this)
  have go {u v xs ys} (rest : Run l u ys v) (past : Run l (l.initial init) xs u) :
      MarkerInv p r u → MarkerInv p r v := by
    induction rest generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun h => ih (append_step past mv) (one past mv h)
  exact go run (.nil _) ⟨by simp [Launch.initial],.inl fresh,by simp [Launch.initial]⟩

#axiomsClean staged_values
/--
info: Trust assumptions used by staged_values:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_values

#axiomsClean advance
/--
info: Trust assumptions used by advance:
  none
-/
#guard_msgs in
#print_trust_assumptions advance

#axiomsClean staged_marker_inv
/--
info: Trust assumptions used by staged_marker_inv:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_marker_inv

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
