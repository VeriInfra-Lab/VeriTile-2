import VeriTile.Dist.Eval.Mutants.Queue
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned #265. The A07 release control is race-free on every finite
prefix. The explorer checks the program and event stream, retaining the
owner. Empty segment footprints and the HB chain are proved in S4. -/
namespace VeriTile.Dist.Eval.Queue
open Explore

namespace ReleaseControl

private abbrev Stamp := Option Agent × Agent × Event

private def stamp (o : Occurrence) : Option Stamp :=
  o.event?.map (fun e => (o.program?, e))

private def stream : List Stamp :=
  [(some p,p,.access .store slot .plain),
   (some p,p,.access .store flag (.atomic .sys .release)),
   (some c,c,.wait (.word flag) .ge 1 (.atomic .sys .acquire)),
   (some c,c,.access .load slot .plain),
   (some c,c,.access .store out .plain)]

private def ordered (h : History) := h.filterMap stamp <+: stream

/-- Check the current prefix as well as all successors. At the depth
limit the search succeeds only if there is no enabled choice. -/
private def certify (q : Pair) (s : Config PC) : Nat → Bool
  | 0 => decide (s.history.filterMap stamp <+: stream) && ((X q).moves s).isEmpty
  | fuel+1 => decide (s.history.filterMap stamp <+: stream) &&
      ((X q).moves s).all fun move => certify q move.2 fuel

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 8192 in
private theorem checked :
    certify (a07 false) ((launch (a07 false)).initial init) 12 = true := by
  decide +kernel

private theorem projects {q : Pair} {s f : Config PC} {cs} {fuel : Nat}
    (run : Run (launch q) s cs f) (within : (X q).Within s)
    (cert : certify q s fuel = true) : ordered f.history := by
  induction run generalizing fuel with
  | nil =>
    cases fuel <;> simp only [certify,Bool.and_eq_true,decide_eq_true_eq] at cert <;> exact cert.1
  | cons st _ ih =>
    have mv := (X q).moves_complete within st
    cases fuel with
    | zero =>
      simp only [certify,Bool.and_eq_true,List.isEmpty_iff] at cert
      rw [cert.2] at mv
      cases mv
    | succ n =>
      apply ih ((X q).within_step within st) (fuel:=n)
      simp only [certify,Bool.and_eq_true,List.all_eq_true] at cert
      exact cert.2 _ mv

private def idx (h : History) (i : Nat) := ((h.take i).filterMap stamp).length

private theorem located {h : History} {i x e} (ok : ordered h)
    (hit : h[i]? = some x) (value : stamp x = some e) : stream[idx h i]? = some e := by
  have sub := ((List.take_prefix (i+1) h).filterMap stamp).trans ok
  rw [List.take_add_one,hit] at sub
  obtain ⟨ys,eq⟩ := sub
  simp [value] at eq
  rw [← eq]
  simp [idx]

private theorem strict {h : History} {i j x e} (hit : h[i]? = some x)
    (value : stamp x = some e) (lt : i < j) : idx h i < idx h j := by
  have le := (List.IsPrefix.filterMap stamp (List.take_prefix_take_left (l:=h)
    (show i+1 ≤ j from lt))).length_le
  rw [List.take_add_one,hit] at le
  simpa [idx,value] using le

private theorem place {h : History} {k} (lt : k < (h.filterMap stamp).length) :
    ∃ i x e, h[i]? = some x ∧ stamp x = some e ∧ idx h i = k := by
  induction h generalizing k with
  | nil => simp at lt
  | cons x xs ih =>
    cases hx : stamp x with
    | none =>
      obtain ⟨i,y,e,hit,sy,eq⟩ := ih (k:=k) (by simpa [hx] using lt)
      exact ⟨i+1,y,e,hit,sy,by simpa [idx,hx] using eq⟩
    | some e =>
      cases k with
      | zero => exact ⟨0,x,e,rfl,hx,rfl⟩
      | succ k =>
        obtain ⟨i,y,u,hit,sy,eq⟩ := ih (k:=k) (by simpa [hx] using lt)
        exact ⟨i+1,y,u,hit,sy,by simp [idx,hx,show ((xs.take i).filterMap stamp).length = k from eq]⟩


private def Quiet (h : History) :=
  ∀ a r w, Occurrence.segment a r w ∈ h → r = ∅ ∧ w = ∅

private theorem quiet_group {q a s xs f vs} (grp : FireGroup (launch q) a s xs f vs)
    (start : Quiet s.history) : Quiet f.history := by
  induction grp with
  | nil => exact start
  | cons _ _ _ _ _ ih =>
    apply ih
    intro b r w hit
    exact start _ _ _ (by simpa using hit)

private theorem quiet_run {q s cs f} (run : Run (launch q) s cs f)
    (start : Quiet s.history) : Quiet f.history := by
  induction run with
  | nil => exact start
  | cons st _ ih =>
    apply ih
    cases st with
    | segment _ code _ _ _ =>
      subst code
      intro b r w hit
      rcases List.mem_append.mp hit with prior|last
      · exact start _ _ _ prior
      cases List.mem_singleton.mp last
      exact ⟨rfl,rfl⟩
    | fire _ _ grp => exact quiet_group grp start
    | deliver =>
      intro b r w hit
      exact start _ _ _ (by simpa using hit)

private theorem event_of_access {h : History} {i : Nat} {x a k m}
    (empty : Quiet h) (at_ : h[i]? = some x) (acc : x.access a k m) :
    ∃ e, stamp x = some (x.program?,x.owner,e) ∧ (k,a,m) ∈ e.accesses := by
  cases x with
  | segment b r w =>
    obtain ⟨rfl,rfl⟩ := empty _ _ _ (List.mem_of_getElem? at_)
    cases k <;> cases m <;> simp [Occurrence.access] at acc
  | issued _ em => exact ⟨em.event,rfl,acc⟩
  | delivered _ t _ => exact ⟨.complete t,rfl,acc⟩

private theorem access_info {h : History} {i : Nat} {x a k m}
    (ok : ordered h) (empty : Quiet h) (hx : h[i]? = some x) (acc : x.access a k m) :
    (idx h i = 0 ∧ x.program? = some p ∧ a = slot ∧ m = .plain) ∨
    (idx h i = 1 ∧ x.owner = p ∧ a = flag ∧ m = .atomic .sys .release) ∨
    (idx h i = 2 ∧ x.owner = c ∧ a = flag ∧ m = .atomic .sys .acquire) ∨
    (idx h i = 3 ∧ x.program? = some c ∧ a = slot ∧ m = .plain) ∨
    (idx h i = 4 ∧ x.program? = some c ∧ a = out ∧ m = .plain) := by
  obtain ⟨e,value,access⟩ := event_of_access empty hx acc
  have loc := located ok hx value
  have lt : idx h i < 5 := (List.getElem?_eq_some_iff.mp loc).1
  generalize idx h i = n at *
  interval_cases n <;> simp [stream] at loc <;> rw [← loc.2.2] at access <;>
    simp [Event.accesses] at access
  · exact .inl ⟨rfl,loc.1.symm,access.2.1,access.2.2⟩
  · exact .inr (.inl ⟨rfl,loc.2.1.symm,access.2.1,access.2.2⟩)
  · exact .inr (.inr (.inl ⟨rfl,loc.2.1.symm,access.2.1,access.2.2⟩))
  · exact .inr (.inr (.inr (.inl ⟨rfl,loc.1.symm,access.2.1,access.2.2⟩)))
  · exact .inr (.inr (.inr (.inr ⟨rfl,loc.1.symm,access.2.1,access.2.2⟩)))


private theorem position {h : History} {i j : Nat} (lt : idx h i < idx h j) : i < j := by
  by_contra! le
  exact (not_le_of_gt lt) ((List.take_prefix_take_left le).filterMap stamp).length_le

private theorem record {h : History} {i : Nat} {x a e}
    (ok : ordered h) (hit : h[i]? = some x) {v} (value : stamp x = some v)
    (expected : stream[idx h i]? = some (some a,a,e)) :
    x.program? = some a ∧ x.event? = some (a,e) := by
  rw [located ok hit value] at expected
  cases expected
  simpa [stamp,and_comm] using value

private theorem payload {h : History} {i j : Nat} {x y}
    (ok : ordered h) (empty : Quiet h) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (first : idx h i = 0) (last : idx h j = 3)
    (xp : x.program? = some p) (yc : y.program? = some c) :
    HB (launch (a07 false)) h slot i j := by
  have len : 3 ≤ (h.filterMap stamp).length := by
    rw [← last]
    exact ((List.take_prefix j h).filterMap stamp).length_le
  obtain ⟨r,rel,er,hr,sr,rr⟩ := place (h:=h) (k:=1) (by omega)
  obtain ⟨t,acq,et,ht,st,tt⟩ := place (h:=h) (k:=2) (by omega)
  obtain ⟨rp,re⟩ := record (a:=p) (e:=.access .store flag (.atomic .sys .release))
    ok hr sr (by rw [rr]; rfl)
  obtain ⟨tc,te⟩ := record (a:=c) (e:=.wait (.word flag) .ge 1 (.atomic .sys .acquire))
    ok ht st (by rw [tt]; rfl)
  have left : HB (launch (a07 false)) h slot i r :=
    .single ⟨x,rel,hi,hr,position (h:=h) (by omega),.inl ⟨p,xp,rp⟩⟩
  have right : HB (launch (a07 false)) h slot t j :=
    .single ⟨acq,y,ht,hj,position (h:=h) (by omega),.inl ⟨c,tc,yc⟩⟩
  have connect : HB (launch (a07 false)) h slot r t := by
    apply SyncEdge.hb_of_readsFrom
      (rel:=(p,.access .store flag (.atomic .sys .release)))
      (acq:=(c,.wait (.word flag) .ge 1 (.atomic .sys .acquire)))
      (c:=.word flag) (m:=.atomic .sys .release)
    · exact ⟨_,_,_,rfl,rfl,rfl,rfl,trivial,trivial⟩
    · simp [hr,re]
    · simp [ht,te]
    · rfl
    refine ⟨position (h:=h) (by omega),?_,by simp [Counter.IsBarrier]⟩
    intro k o after before at_ kind mode acc _
    obtain ⟨_,ev,_⟩ := event_of_access empty at_ acc
    have lower := strict hr sr after
    have upper := strict at_ ev before
    omega
  exact (left.trans connect).trans right


private theorem safe {h : History} (ok : ordered h) (empty : Quiet h) :
    ¬ DataRace (launch (a07 false)) h := by
  rintro ⟨i,j,x,y,a,k,k',m,m',lt,hi,hj,ax,ay,_,na,unordered⟩
  obtain ⟨_,ev,_⟩ := event_of_access empty hi ax
  have order := strict hi ev lt
  rcases access_info ok empty hi ax with
    ⟨ix,who,rfl,rfl⟩|⟨ix,who,rfl,rfl⟩|⟨ix,who,rfl,rfl⟩|⟨ix,who,rfl,rfl⟩|⟨ix,who,rfl,rfl⟩ <;>
    rcases access_info ok empty hj ay with
      ⟨iy,whom,eq,rfl⟩|⟨iy,whom,eq,rfl⟩|⟨iy,whom,eq,rfl⟩|⟨iy,whom,eq,rfl⟩|⟨iy,whom,eq,rfl⟩ <;>
    first | omega | exact absurd eq (by decide) |
      exact unordered (payload ok empty hi hj ix iy who whom) | exact na ⟨trivial,trivial⟩

end ReleaseControl

open ReleaseControl

/-- Every reachable A07 release prefix, including blocked and unfinished
prefixes, is data-race-free. This is for the two-actor Queue fixture. -/
theorem a07_release_drf : DRF (launch (a07 false)) init := by
  intro cs f run
  exact safe (projects run ((X _).within_initial _) checked)
    (quiet_run run (by simp [Quiet,Launch.initial]))


#axiomsClean a07_release_drf
#print_trust_assumptions a07_release_drf

end VeriTile.Dist.Eval.Queue
