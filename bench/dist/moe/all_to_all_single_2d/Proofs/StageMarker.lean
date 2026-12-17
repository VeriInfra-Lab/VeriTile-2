import bench.dist.moe.all_to_all_single_2d.Proofs.StageExecution

/-! D1 #1472. A queued group in a mixed staging/grid schedule has
one member. Besides the base grid operations, only a staging release
and a sender wait can fire. The stage word is private to the copy. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)
open HostBarrier (midBook midMarker)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule}
  {f : Config PC}

open private singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private ordinary permitted marker_kind from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private write_cell_plain from bench.dist.moe.all_to_all_single_2d.Proofs.Layout
open private bumpMem from VeriTile.Dist.Exec

def releaseAt (r : Fin p.W) : Occurrence :=
  .issued (copyAgentOf r) ⟨copyAgentOf r, (book r).release, .noValue⟩

private theorem copy_role {W : Nat} {a : Agent} {r : Fin W} (role : roleOf W a = some (.copy r)) :
    a = copyAgentOf r := by
  rcases roleOf_cases (W := W) a with ⟨s,i,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | hn <;>
    simp [roleOf_send, roleOf_mid, roleOf_copy, roleOf_trail, *] at role
  exact congrArg copyAgentOf role

theorem staged_waiting (run : Run (prepend p (Grid.launch p sms w))
    ((prepend p (Grid.launch p sms w)).initial init) cs f)
    {a : Agent} {h t k} (atPC : f.pc a = some (.waiting h t k)) :
    t = [] ∧ h.data = .noValue ∧
      (permitted a h.event ∨ ∃ r : Fin p.W, .issued a h = releaseAt (p := p) r) := by
  let l := prepend p (Grid.launch p sms w)
  have go {s u ys} (steps : Run l s ys u) : PendingInv l s → PendingInv l u := by
    induction steps with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (PendingInv.step inv st)
  have valid : PendingInv l f := go run ⟨by simp [Launch.initial], by
    intro b; simp [Launch.initial]⟩
  obtain ⟨pc,m,eq⟩ := valid.2 a h t k atPC
  simp only [l,prepend] at eq
  split at eq
  · rename_i r role
    cases eq
    exact ⟨rfl,rfl,.inr ⟨r, by rw [copy_role role]; rfl⟩⟩
  · cases eq
    exact ⟨rfl,rfl,.inl (.inl True.intro)⟩
  · obtain ⟨_,tail⟩ := singleton eq
    obtain ⟨data,kind⟩ := marker_kind eq
    exact ⟨tail,data,.inl kind⟩

theorem staged_segment {a : Agent} {pc : PC} {s m : DistState} (r : Fin p.W)
    (ok : (((prepend p (Grid.launch p sms w)).program a).segment pc).run s = some m) :
    m.cell (book r).word = s.cell (book r).word ∧
    (book r).word ∉ (((prepend p (Grid.launch p sms w)).program a).segment pc).writes s := by
  simp only [prepend] at ok ⊢
  split at ok
  · rename_i d role
    cases ok
    have ne : (book r).word ∉ p.stageSendWrites d := by
      rintro ⟨_,_,bad⟩
      have eq := congrArg Addr.region bad
      simp [book,sendAddr] at eq
    exact ⟨p.stageSendState_cell_frame _ _ _ ne,ne⟩
  · rename_i pc _ _ _
    simp only [Grid.launch,Grid.withRoutes,Grid.program] at ok ⊢
    rcases roleOf_cases (W := p.W) a with ⟨src,i,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | hn
    · simp only [roleOf_send] at ok ⊢
      unfold Grid.sender at ok ⊢
      split at ok <;> cases ok <;> exact ⟨rfl,fun h => h⟩
    · simp only [roleOf_mid] at ok ⊢
      cases ok
      exact ⟨rfl,fun h => h⟩
    · simp only [roleOf_copy,launch_program_copy] at ok ⊢
      cases pc <;> cases ok <;> try exact ⟨rfl,fun h => h⟩
      · constructor
        · unfold Params.copyAllState
          rw [write_cell_plain s d plainRegion_output]
          exact if_neg (by simp [book])
        · rintro ⟨_,_,_,_,_,bad⟩
          have h := congrArg Addr.region bad
          simp [regAddr, book] at h
    · simp only [roleOf_trail] at ok ⊢
      cases ok
      exact ⟨rfl,fun h => h⟩
    · simp only [hn,launch_program_dummy_of_role p w hn] at ok ⊢
      cases ok
      exact ⟨rfl,fun h => h⟩

theorem staged_fire {a : Agent} {h : Emission} {s : Machine} {m os v}
    (r : Fin p.W) (fire : Fire (prepend p (Grid.launch p sms w)) s h m os v)
    (kind : permitted a h.event ∨ ∃ d : Fin p.W, .issued a h = releaseAt (p := p) d) :
    h.event.onlyAddsTo (.word (book r).word) ∧
    (m.cell (book r).word = s.mem.cell (book r).word ∨
      .issued a h = releaseAt (p := p) r) := by
  rcases kind with (basic | ⟨j,_,eq⟩) | ⟨d,eq⟩
  · cases fire with
    | bump a b old _ =>
      obtain ⟨n, hn⟩ := basic
      simp [Event.onlyAddsTo,bumpMem, hn]
    | discardAdd => simp [ordinary] at basic
    | _ => first | exact ⟨trivial,.inl rfl⟩ | contradiction
  · cases h with
    | mk actor e data =>
      change e = _ at eq
      subst e
      cases fire with
      | bump =>
        refine ⟨by simp [Event.onlyAddsTo,midBook,CurrentStreamOrder.Bookkeeping.release],.inl ?_⟩
        exact w.read_other _ _ _ _ (by simp [book,midBook,midMarker])
      | discardAdd =>
        refine ⟨by simp [Event.onlyAddsTo,midBook,CurrentStreamOrder.Bookkeeping.release],.inl ?_⟩
        exact w.read_other _ _ _ _ (by simp [book,midBook,midMarker])
  · unfold releaseAt at eq
    cases eq
    cases fire with
    | bump =>
      refine ⟨by simp [Event.onlyAddsTo,book,CurrentStreamOrder.Bookkeeping.release],?_⟩
      by_cases same : r = d
      · subst d; exact .inr rfl
      · exact .inl (w.read_other _ _ _ _ (by simp [book, show r.val ≠ d.val from mt Fin.ext same]))

#axiomsClean copy_role
/--
info: Trust assumptions used by copy_role:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_role

#axiomsClean staged_waiting
/--
info: Trust assumptions used by staged_waiting:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_waiting

#axiomsClean staged_segment
/--
info: Trust assumptions used by staged_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_segment

#axiomsClean staged_fire
/--
info: Trust assumptions used by staged_fire:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_fire

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
