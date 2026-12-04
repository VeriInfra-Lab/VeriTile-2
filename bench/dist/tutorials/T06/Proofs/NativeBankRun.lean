import bench.dist.tutorials.T06.Proofs.NativeBankWords

namespace VeriTile.Bench.T06.NativeBank
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined NativeSite
variable [place : Placement]
open private returning arrival from bench.dist.tutorials.T06.Proofs.NativeBank
open private activeLane owner_inj same_word noInitiate lookup from bench.dist.tutorials.T06.Proofs.NativeBankWords

private abbrev Slot := Fin 2 × Fin 2
private def address (q : Slot) := word q.1 q.2

/-- A single source group or lane finish in a K11 invocation. -/
inductive Turn
  | publish (r t : Fin 2)
  | reset (r t : Fin 2)
  | arrive (u : Participant)
  | leave (u : Participant)
  | finish (u : Participant)

def Turn.who : Turn → Participant
  | .publish r t | .reset r t => activeLane r t
  | .arrive u | .leave u | .finish u => u

private def base (u : Participant) := if u.2.val < 2 then 2 else 0
private def Turn.before : Turn → Nat
  | .publish .. => 0 | .reset .. => 1 | .arrive u => base u
  | .leave u => base u + 1 | .finish u => base u + 2
private def Turn.after (t : Turn) : Option Nat :=
  match t with | .finish _ => none | _ => some (t.before + 1)
def Turn.history : Turn → History
  | .publish r t => groupLog (lane r t) (send r t)
  | .reset r t => groupLog (lane r t) (recv r t)
  | .arrive u => groupLog (owner u) (arrival u.1 u.2,[])
  | .leave u => groupLog (owner u) (returning u.1 u.2,[])
  | .finish u => [segOf (owner u)]
private def Turn.change (t : Turn) (w : CellWrites) (s : DistState) :=
  match t with
  | .publish r k => w.put s (word k r) (.of .nat 1)
  | .reset r k => w.put s (word r k) (.of .nat 0)
  | _ => s

private def tally (h : History) (r : Fin 2) :=
  Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) (.phase (cta r) 0)

private def Turn.require (s : Config Nat) : Turn → Prop
  | .publish r t => (s.mem.cell (word t r)).readAs .nat = some 0
  | .reset r t => (s.mem.cell (word r t)).readAs .nat = some 1
  | .leave u => 128 ≤ tally s.history u.1
  | _ => True

private theorem script_one (u : Participant) :
    script 1 (owner u) = some (sourceGroups u.1 u.2) := by simpa using program 1 u

private theorem lookup_control (u : Participant) :
    (sourceGroups u.1 u.2)[base u]? = some (arrival u.1 u.2,[]) ∧
    (sourceGroups u.1 u.2)[base u+1]? = some (returning u.1 u.2,[]) ∧
    (sourceGroups u.1 u.2)[base u+2]? = none := by
  by_cases h : u.2.val < 2 <;> simp [sourceGroups,base,phase128,arrival,returning,actor,h,emit]

private theorem turnRun (w : CellWrites) (s : Config Nat) (t : Turn)
    (pc : s.pc (owner t.who) = some (.ready t.before)) (require : t.require s)
    (idle : s.pending = []) (quiet : Quiet s.history) :
    ∃ cs f, Run (bankLaunch 1 w) s cs f ∧
      After s f (owner t.who) (t.change w s.mem) t.history (t.after.map Cursor.ready) := by
  cases t with
  | publish r t =>
    have gs := script_one (activeLane r t)
    obtain ⟨f,rr,h⟩ := turn2E (script := script 1) (w := w) (s := s) (n := 0)
      (x := (send r t).1) (y := emit (lane r t) (.bump ⟨.word (word t r),.set,1,.atomic .sys .release⟩))
      pc gs (by simp [sourceGroups,activeLane,t.isLt]; rfl)
      (by simp [send,emit,lane,Agent.within,Turn.who,owner,actor,activeLane]) (by simp [emit,lane,Agent.within,Turn.who,owner,actor,activeLane])
      (by intro k p m h; simp [send,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      (by intro k p m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      idle quiet (by intro tr; simp [send,emit]) (fire_waitWord require rfl) fire_set
    exact ⟨_,f,rr,h⟩
  | reset r t =>
    have gs := script_one (activeLane r t)
    obtain ⟨f,rr,h⟩ := turn2E (script := script 1) (w := w) (s := s) (n := 1)
      (x := (recv r t).1) (y := emit (lane r t) (.bump ⟨.word (word r t),.set,0,.atomic .sys .relaxed⟩))
      pc gs (by simp [sourceGroups,activeLane,t.isLt]; rfl)
      (by simp [recv,emit,lane,Agent.within,Turn.who,owner,actor,activeLane]) (by simp [emit,lane,Agent.within,Turn.who,owner,actor,activeLane])
      (by intro k p m h; simp [recv,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      (by intro k p m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      idle quiet (by intro tr; simp [recv,emit]) (fire_waitWord require rfl) fire_set
    exact ⟨_,f,rr,h⟩
  | arrive u =>
    obtain ⟨f,rr,h⟩ := turn1E (script := script 1) (w := w) (s := s) (n := base u)
      pc (script_one u) (lookup_control u).1
      (by simp [arrival,owner,actor,Agent.within,Turn.who])
      (by intro k p md h; simp [arrival,Event.accesses,Bump.accesses] at h)
      idle quiet fire_phaseAdd
    exact ⟨_,f,rr,h⟩
  | leave u =>
    obtain ⟨f,rr,h⟩ := turn1E (script := script 1) (w := w) (s := s) (n := base u+1)
      pc (script_one u) (lookup_control u).2.1
      (by simp [returning,owner,actor,Agent.within,Turn.who])
      (by intro k p md h; simp [returning,Event.accesses] at h)
      idle quiet (fire_phaseWait (v := tally s.history u.1) (by
        simp [Machine.trace,segOf,Occurrence.event?,tally,Counter.value,Launch.initialCount,lineLaunch]) require)
    exact ⟨_,f,rr,h⟩
  | finish u =>
    obtain ⟨f,rr,h⟩ := finishE (script := script 1) (w := w) pc (script_one u) (lookup_control u).2.2
    exact ⟨_,f,rr,h⟩

/-- Finite replay state for the source lane programs. -/
structure Model where
  pc : Participant → Option Nat
  bit : Slot → Nat
  count : Fin 2 → Nat

private def initialModel : Model := ⟨fun _ => some 0, fun _ => 0, fun _ => 0⟩

private def Turn.inc (t : Turn) (pe : Fin 2) : Nat :=
  match t with | .arrive u => if pe = u.1 then 1 else 0 | _ => 0

def Turn.advance (t : Turn) (m : Model) : Model :=
  ⟨Function.update m.pc t.who t.after,
   match t with
   | .publish r k => Function.update m.bit (k,r) 1
   | .reset r k => Function.update m.bit (r,k) 0
   | _ => m.bit,
   fun r => m.count r + t.inc r⟩

def Turn.enabled (m : Model) (t : Turn) : Bool :=
  (m.pc t.who == some t.before) &&
    match t with
    | .publish r k => m.bit (k,r) == 0
    | .reset r k => m.bit (r,k) == 1
    | .leave u => decide (128 ≤ m.count u.1)
    | _ => Bool.true

/-- The finite replay tracks every real cursor, word and CTA count. -/
structure Matches (m : Model) (init : DistState) (s : Config Nat) : Prop where
  pc : ∀ u, s.pc (owner u) = (m.pc u).map Cursor.ready
  inactive : ∀ a, (∀ u, owner u ≠ a) → s.pc a = none
  bits : ∀ q, (s.mem.cell (address q)).readAs .nat = some (m.bit q)
  frame : ∀ p, (∀ q, address q ≠ p) → s.mem.cell p = init.cell p
  count : ∀ r, tally s.history r = m.count r
  idle : s.pending = []
  quiet : Quiet s.history

private theorem tally_advance (h : History) (t : Turn) (pe : Fin 2) :
    tally (h ++ t.history) pe = tally h pe + t.inc pe := by
  cases t with
  | arrive u =>
    by_cases e : pe = u.1
    · subst pe; simp [tally,Turn.history,Turn.inc,groupLog,arrival,segOf,Occurrence.event?,
        Counter.value,List.foldl_append,Event.bump?,SignalOp.apply]
    · have ne : cta u.1 ≠ cta pe := by
        intro eq; apply e; apply Fin.ext
        exact (Nat.add_left_cancel (congrArg Cta.rank eq)).symm
      simp [tally,Turn.history,Turn.inc,e,ne,groupLog,arrival,segOf,Occurrence.event?,
        Counter.value,List.foldl_append,Event.bump?,SignalOp.apply]
  | publish r k => simp [tally,Turn.history,Turn.inc,groupLog,send,emit,segOf,Occurrence.event?,
      Counter.value,List.foldl_append,Event.bump?]
  | reset r k => simp [tally,Turn.history,Turn.inc,groupLog,recv,emit,segOf,Occurrence.event?,
      Counter.value,List.foldl_append,Event.bump?]
  | leave u => simp [tally,Turn.history,Turn.inc,groupLog,returning,segOf,Occurrence.event?,
      Counter.value,List.foldl_append,Event.bump?]
  | finish u => simp [tally,Turn.history,Turn.inc,segOf,Occurrence.event?,Counter.value]

private theorem quiet_turn (t : Turn) : Quiet t.history := by
  cases t <;> simp [Turn.history,Quiet,groupLog,send,recv,arrival,returning,emit,segOf,Occurrence.event?]

private theorem change_bit (q : Slot) (t : Turn) (w : CellWrites) (s : Config Nat)
    (m : Model) (v : ∀ q, (s.mem.cell (address q)).readAs .nat = some (m.bit q)) :
    ((t.change w s.mem).cell (address q)).readAs .nat = some ((t.advance m).bit q) := by
  have inject : Function.Injective address := fun _ _ h => Prod.ext (same_word h).1 (same_word h).2
  cases t with
  | publish r k =>
    by_cases e : q = (k,r)
    · subst q; simp [Turn.change,Turn.advance,address,w.read_same]
    · change ((w.put s.mem (address (k,r)) _).cell (address q)).readAs .nat = _
      rw [w.read_other _ _ _ _ (fun h => e (inject h))]
      simpa [Turn.advance,Function.update_of_ne e] using v q
  | reset r k =>
    by_cases e : q = (r,k)
    · subst q; simp [Turn.change,Turn.advance,address,w.read_same]
    · change ((w.put s.mem (address (r,k)) _).cell (address q)).readAs .nat = _
      rw [w.read_other _ _ _ _ (fun h => e (inject h))]
      simpa [Turn.advance,Function.update_of_ne e] using v q
  | _ => exact v q

private theorem checkedStep (t : Turn) (w : CellWrites) (init : DistState) (s : Config Nat)
    (m : Model) (rep : Matches m init s) (enabled : t.enabled m) :
    ∃ cs f, Run (bankLaunch 1 w) s cs f ∧ Matches (t.advance m) init f ∧
      f.history = s.history ++ t.history := by
  obtain ⟨yes,go⟩ := Bool.and_eq_true_iff.mp enabled
  have ready : s.pc (owner t.who) = some (.ready t.before) := by rw [rep.pc,beq_iff_eq.mp yes]; rfl
  have req : t.require s := by
    cases t with
    | publish r k => exact (rep.bits (k,r)).trans (congrArg some (beq_iff_eq.mp go))
    | reset r k => exact (rep.bits (r,k)).trans (congrArg some (beq_iff_eq.mp go))
    | leave u => rw [Turn.require,rep.count]; exact of_decide_eq_true go
    | _ => trivial
  obtain ⟨cs,f,rr,g⟩ := turnRun w s t ready req rep.idle rep.quiet
  refine ⟨cs,f,rr,⟨?_,?_,?_,?_,?_,g.pending.trans rep.idle,?_⟩,g.history⟩
  · intro u; rw [g.pc]
    by_cases e : u = t.who
    · subst u; simp [Turn.advance]
    · rw [Function.update_of_ne (fun h => e (owner_inj h))]
      simpa [Turn.advance,Function.update_of_ne e] using rep.pc u
  · intro a off; rw [g.pc,Function.update_of_ne (Ne.symm (off t.who))]; exact rep.inactive a off
  · intro q; rw [g.mem]; exact change_bit q t w s m rep.bits
  · intro p outside; rw [g.mem]
    cases t with
    | publish r k => exact (w.read_other _ _ _ _ (Ne.symm (outside (k,r)))).trans (rep.frame p outside)
    | reset r k => exact (w.read_other _ _ _ _ (Ne.symm (outside (r,k)))).trans (rep.frame p outside)
    | _ => exact rep.frame p outside
  · intro r; rw [g.history,tally_advance,rep.count]; rfl
  · rw [g.history]; exact quiet_append rep.quiet (quiet_turn t)

private def planOK : Model → List Turn → Bool
  | _, [] => Bool.true
  | m, t::ts => t.enabled m && planOK (t.advance m) ts

private def finalModel (m : Model) (ts : List Turn) := ts.foldl (fun m t => t.advance m) m

private theorem replay (w : CellWrites) (init : DistState) (s : Config Nat) (m : Model)
    (rep : Matches m init s) (ts : List Turn) (valid : planOK m ts) :
    ∃ cs f, Run (bankLaunch 1 w) s cs f ∧ Matches (finalModel m ts) init f ∧
      f.history = s.history ++ ts.flatMap Turn.history := by
  induction ts generalizing m s with
  | nil => exact ⟨[],s,.nil s,rep,by simp⟩
  | cons t ts ih =>
    obtain ⟨on,next⟩ := Bool.and_eq_true_iff.mp valid
    obtain ⟨cs,mid,first,h,log⟩ := checkedStep t w init s m rep on
    obtain ⟨ds,f,rest,last,logs⟩ := ih mid (t.advance m) h next
    exact ⟨_, f, appendRuns' first rest, last, by simp [logs,log,List.append_assoc]⟩

private def slots : List Slot := (List.finRange 2).flatMap fun r => (List.finRange 2).map fun t => (r,t)
private def team : List Participant := (List.finRange 2).flatMap fun r => (List.finRange 128).map fun t => (r,t)
private def sweep : List Turn := slots.map (fun q => .publish q.1 q.2) ++ slots.map (fun q => .reset q.1 q.2) ++
  team.map Turn.arrive ++ team.map Turn.leave ++ team.map Turn.finish
def fullHistory : History := sweep.flatMap Turn.history

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
omit place in
private theorem readySweep : planOK initialModel sweep = Bool.true := by decide +kernel

private theorem initialized (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (word d s)).readAs .nat = some 0) :
    Matches initialModel init ((bankLaunch 1 w).initial init) := by
  refine ⟨?_,?_,fun q => zero q.1 q.2,fun _ _ => rfl,fun _ => rfl,rfl,by simp [Launch.initial,Quiet]⟩
  · intro u; simp [Launch.initial,bankLaunch,lineLaunch,program,initialModel]
  · intro a absent
    have h : lookup a = none := by simp [lookup,not_exists.mpr absent]
    simp [Launch.initial,bankLaunch,lineLaunch,script,h]

omit place in
private theorem every_member (u : Participant) : u ∈ team := by
  exact List.mem_flatMap.mpr ⟨u.1,List.mem_finRange _,List.mem_map.mpr ⟨u.2,List.mem_finRange _,Prod.eta _⟩⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
omit place in
private theorem allDone : team.all (fun u => ((finalModel initialModel sweep).pc u).isNone) = Bool.true := by
  decide +kernel

/-- A full actual S4 run of a single invocation by both 128-thread CTAs.
Every participant issues its control events; each active thread also handles
its two native CAS groups. The four physical flags are reusable at return
and every other physical cell retains its pre-call value. -/
theorem single_invocation (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (word d s)).readAs .nat = some 0) :
    ∃ cs f, Run (bankLaunch 1 w) ((bankLaunch 1 w).initial init) cs f ∧ Complete f ∧
      f.history = fullHistory ∧
      (∀ d s, (f.mem.cell (word d s)).readAs .nat = some 0) ∧
      (∀ p, (∀ d s, word d s ≠ p) → f.mem.cell p = init.cell p) := by
  obtain ⟨cs,f,rr,rep,log⟩ := replay w init _ initialModel (initialized w init zero) sweep readySweep
  have complete : Complete f := by
    refine ⟨?_,by rw [rep.idle]; simp⟩
    intro a
    classical
    by_cases h : ∃ u, owner u = a
    · obtain ⟨u,rfl⟩ := h
      have off := List.all_eq_true.mp allDone u (every_member u)
      rw [rep.pc,Option.isNone_iff_eq_none.mp off]; rfl
    · exact rep.inactive a (not_exists.mp h)
  refine ⟨cs,f,rr,complete,?_,fun dst src => (all_completed_flags zero rr complete dst src).2.2,?_⟩
  · simpa [Launch.initial,fullHistory] using log
  · intro p outside; exact rep.frame p (fun q => outside q.1 q.2)


/-- Every completing participant issued the entire source cursor group list;
this includes the REL/GE128 barrier pair of all 128 lanes in each of two CTAs. -/
theorem every_control_fired {w : CellWrites} {init : DistState} {cs f}
    (rr : Run (bankLaunch 1 w) ((bankLaunch 1 w).initial init) cs f) (done_ : Complete f)
    (r : Fin 2) (t : Fin 128) :
    (issuedGroups r t).map (fullLog (actor r t)) = some (filterA (actor r t) f.history) := by
  obtain ⟨_,log⟩ := lineComplete (noInitiate _) rr done_
  rw [checked_lanes,log,show script 1 (actor r t) = _ from script_one (r,t)]
  rfl

/-- One possible execution in host stream order. Each invocation has a fresh
launch-local phase counter. Its initial *physical memory* is exactly the
previous invocation's complete memory, including every flag and payload.
This ordered pair synchronizes all ranks between invocations and makes no
claim that other legal cross-rank overlaps are forced into this order. -/
theorem two_invocations (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (word d s)).readAs .nat = some 0) :
    ∃ cs f ds g, Run (bankLaunch 1 w) ((bankLaunch 1 w).initial init) cs f ∧ Complete f ∧
      Run (bankLaunch 1 w) ((bankLaunch 1 w).initial f.mem) ds g ∧ Complete g ∧
      f.history = fullHistory ∧ g.history = fullHistory ∧
      (∀ d s, (f.mem.cell (word d s)).readAs .nat = some 0 ∧
              (g.mem.cell (word d s)).readAs .nat = some 0) ∧
      (∀ p, (∀ d s, word d s ≠ p) → g.mem.cell p = init.cell p) := by
  obtain ⟨cs,f,rr,fd,hf,first,frame⟩ := single_invocation w init zero
  obtain ⟨ds,g,ss,gd,hg,second,frame'⟩ := single_invocation w f.mem first
  exact ⟨cs,f,ds,g,rr,fd,ss,gd,hf,hg,fun d s => ⟨first d s,second d s⟩,
    fun p pn => (frame' p pn).trans (frame p pn)⟩

private def casLog :=
  (slots.map (fun q => Turn.publish q.1 q.2) ++ slots.map (fun q => Turn.reset q.1 q.2)).flatMap Turn.history

private theorem early_lookup {k : Nat} (lt : k < 24) : fullHistory[k]? = casLog[k]? := by
  have rewrite : fullHistory = casLog ++
      (team.map Turn.arrive ++ team.map Turn.leave ++ team.map Turn.finish).flatMap Turn.history := by
    simp only [fullHistory,sweep,casLog,List.flatMap_append,List.append_assoc]
  rw [rewrite,List.getElem?_append_left (by change k < 24; exact lt)]

def publicationIndex (src dst : Fin 2) := 2+3*(2*src.val+dst.val)
def acquireIndex (src dst : Fin 2) := 13+3*(2*dst.val+src.val)

/-- An executable sufficient test for a CAS-interval entry: segment writes
and event accesses must leave this flag alone. -/
private def skipsWord (p : Addr) : Occurrence → Bool
  | .segment .. => Bool.true
  | .issued _ e => e.event.accesses.all (fun (k,q,_) => decide (q ≠ p ∨ k.writes = Bool.false))
  | .delivered _ tr _ => (Event.complete tr).accesses.all (fun (k,q,_) => decide (q ≠ p ∨ k.writes = Bool.false))

private theorem cas_segment {a rs ws} (h : Occurrence.segment a rs ws ∈ casLog) : ws = ∅ := by
  obtain ⟨turn,ht,hx⟩ := List.mem_flatMap.mp h
  rcases List.mem_append.mp ht with hg | hg
  all_goals obtain ⟨q,_,rfl⟩ := List.mem_map.mp hg
  all_goals simp_all [Turn.history,groupLog,segOf,send,recv]

private theorem skips_extends {p : Addr} {x : Occurrence} (hx : x ∈ casLog) (safe : skipsWord p x) : x.extendsRelease (.word p) := by
  intro k m acc wr
  cases x with
  | segment a rs ws =>
    have hw := cas_segment hx
    subst ws
    cases k <;> cases m <;> simp_all [Occurrence.access,AccessKind.writes]
  | issued a e =>
    obtain no|no := of_decide_eq_true ((List.all_eq_true.mp safe) (k,p,m) acc)
    · exact (no rfl).elim
    · simp [wr] at no
  | delivered a tr ix =>
    obtain no|no := of_decide_eq_true ((List.all_eq_true.mp safe) (k,p,m) acc)
    · exact (no rfl).elim
    · simp [wr] at no

private theorem interior (src dst : Fin 2) :
    (List.finRange 24).all (fun k =>
      if publicationIndex src dst < k.val ∧ k.val < acquireIndex src dst then
        (casLog[k.val]?).any (skipsWord (word dst src)) else Bool.true) := by
  rcases place with ⟨node⟩; fin_cases node <;> fin_cases src <;> fin_cases dst <;> decide +kernel

/-- The remote, reverse and diagonal CAS pairs have their own physical
release/acquire HB edges in the full two-CTA execution, even on a payload
address distinct from all flags. -/
theorem matching_hb (l : Launch P) (p : Addr) (src dst : Fin 2) :
    DirectHB l fullHistory p (publicationIndex src dst) (acquireIndex src dst) := by
  let i := publicationIndex src dst
  let j := acquireIndex src dst
  have hi : i < 24 := by dsimp [i,publicationIndex]; omega
  have hj : j < 24 := by dsimp [j,acquireIndex]; omega
  have ij : i < j := by dsimp [i,j,publicationIndex,acquireIndex]; omega
  have rel : fullHistory[i]? = some (.issued (lane src dst)
      (emit (lane src dst) (.bump ⟨.word (word dst src),.set,1,.atomic .sys .release⟩))) := by
    rw [early_lookup hi]; dsimp only [i]; fin_cases src <;> fin_cases dst <;> rfl'
  have acq : fullHistory[j]? = some (.issued (lane dst src)
      (emit (lane dst src) (.wait (.word (word dst src)) .eq 1 (.atomic .sys .acquire)))) := by
    rw [early_lookup hj]; dsimp only [j]; fin_cases src <;> fin_cases dst <;> rfl'
  have rf : ReadsFrom fullHistory i j (.word (word dst src)) := by
    refine ⟨ij,?_,by simp [Counter.IsBarrier]⟩
    intro k x lo up pos
    have kd : k < 24 := by omega
    have ok := (List.all_eq_true.mp (interior src dst)) (⟨k,kd⟩ : Fin 24) (List.mem_finRange _)
    change (if i < k ∧ k < j then (casLog[k]?).any (skipsWord (word dst src)) else Bool.true) = Bool.true at ok
    rw [early_lookup kd] at pos
    rw [if_pos ⟨lo,up⟩,pos] at ok
    exact skips_extends (List.mem_of_getElem? pos) ok
  exact ⟨_,_,rel,acq,ij,.inr (.inr (.inr (.inl ⟨_,_,.word (word dst src),.atomic .sys .release,rfl,rfl,rfl,rf,_,
    .atomic .sys .release,.atomic .sys .acquire,rfl,rfl,by simp [Mode.Pairs,MemOrder.releases,MemOrder.acquires,Scope.covers]⟩)))⟩

/-- The first invocation's reset intervenes on each of the four physical
words before a second invocation can observe its own release. This is a
negative reads-from fact on the concatenated event history. -/
theorem previous_publication_excluded (src dst : Fin 2) :
    ¬ ReadsFrom (fullHistory ++ fullHistory) (publicationIndex src dst)
        (fullHistory.length + acquireIndex src dst) (.word (word dst src)) := by
  have enough : 24 ≤ fullHistory.length := by
    have shape : fullHistory = casLog ++
        (team.map Turn.arrive ++ team.map Turn.leave ++ team.map Turn.finish).flatMap Turn.history := by
      simp only [fullHistory,sweep,casLog,List.flatMap_append,List.append_assoc]
    rw [shape,List.length_append,show casLog.length = 24 from rfl]; omega
  have small : acquireIndex src dst + 1 < 24 := by dsimp [acquireIndex]; omega
  have before : publicationIndex src dst < acquireIndex src dst + 1 := by dsimp [publicationIndex,acquireIndex]; omega
  have reset : (fullHistory ++ fullHistory)[acquireIndex src dst + 1]? = some (.issued (lane dst src)
      (emit (lane dst src) (.bump ⟨.word (word dst src),.set,0,.atomic .sys .relaxed⟩))) := by
    rw [List.getElem?_append_left (by omega),early_lookup small]
    fin_cases src <;> fin_cases dst <;> rfl'
  intro rf
  have stop := rf.2.1 _ _ before (by omega) reset
  have bad := stop .store (.atomic .sys .relaxed)
    (by simp [Occurrence.access,emit,Event.accesses,Bump.accesses,SignalOp.kind]) rfl
  cases bad.1

set_option maxRecDepth 128000 in
set_option maxHeartbeats 4000000 in
/-- One honest second-call arrival follows a whole previous S4 call. Keeping
the old history gives 129 at the exact same physical CTA's GE128; the fresh
launch has 1 and cannot return. Both prefixes are reachable separately. -/
theorem completed_phase_reuse (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (word d s)).readAs .nat = some 0) :
    let l := bankLaunch 1 w
    ∃ cs f ds g, Run l (l.initial init) cs f ∧ Complete f ∧
      Run l (l.initial f.mem) ds g ∧
      let carried : Machine := ⟨g.mem, f.history ++ g.history, g.pending⟩
      carried.count? l.initialCount (.phase (cta 1) 0) = some 129 ∧
      g.toMachine.count? l.initialCount (.phase (cta 1) 0) = some 1 ∧
      Fire l carried (returning 1 2) g.mem g.pending none ∧
      ¬ ∃ m p v, Fire l g.toMachine (returning 1 2) m p v := by
  intro l
  obtain ⟨cs,f,rr,done_,hf,_,_⟩ := single_invocation w init zero
  let t := Turn.arrive ((1,2) : Participant)
  have on : (l.initial f.mem).pc (owner t.who) = some (.ready t.before) := by
    simp [Launch.initial,l,bankLaunch,lineLaunch,program,t,Turn.who,Turn.before,base]
  obtain ⟨ds,g,ss,after_⟩ := turnRun w (l.initial f.mem) t on trivial rfl (by simp [Launch.initial,Quiet])
  have hg : g.history = t.history := by simpa [Launch.initial] using after_.history
  refine ⟨cs,f,ds,g,rr,done_,ss,?_⟩
  dsimp only
  have carried : (Machine.mk g.mem (f.history ++ g.history) g.pending).count? l.initialCount (.phase (cta 1) 0) = some 129 := by
    rw [hf,hg]
    change some (tally (fullHistory ++ t.history) 1) = some 129
    rw [tally_advance]
    have counts : tally fullHistory 1 = 128 := by rcases place with ⟨node⟩; fin_cases node <;> decide +kernel
    rw [counts]; rfl
  have fresh : g.toMachine.count? l.initialCount (.phase (cta 1) 0) = some 1 := by
    change some (tally g.history 1) = some 1
    rw [hg]; rcases place with ⟨node⟩; fin_cases node <;> rfl'
  refine ⟨carried,fresh,.wait _ _ _ _ _ _ carried (by decide : 128 ≤ 129),?_⟩
  rintro ⟨m,p,v,fire⟩
  cases fire with
  | wait _ _ _ _ _ v seen holds =>
    rw [fresh] at seen
    cases seen
    exact (by decide : ¬ 128 ≤ 1) holds

#axiomsClean completed_phase_reuse
#axiomsClean previous_publication_excluded
#axiomsClean single_invocation
#axiomsClean every_control_fired
#axiomsClean two_invocations
#axiomsClean matching_hb
#print_trust_assumptions two_invocations
end VeriTile.Bench.T06.NativeBank
