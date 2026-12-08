/- Non-degenerate client of the repaired C1 `step_comm_canonical_reachable`
(#51, #1067; decision list bv, condition b).

Two CTAs each store to a *different* global cell through the canonical
`DistState.putCell` writer: CTA `a` stores 7 to `data[0]`, CTA `b` stores 9 to
`data[1]`. The swapped configuration is reachable: both CTAs first run their
(idle) segment from `launch.initial zeroed`. The theorem is applied to the two
store events, and both cells are shown to change (0 to 7 and 0 to 9). Unlike
`FrozenStepComm.commutingSteps`, whose two segments are idle, the commuted steps
here change memory. If both CTAs stored to the same cell, `separate` could not be
proved: `Independent` requires disjoint write sets. -/
import VeriTile.Staging.Dist.StepComm
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.StepCommCanonicalClient
open VeriTile.Dist VeriTile.Triton

def a := Agent.cta ⟨0,[0]⟩
def b := Agent.cta ⟨0,[1]⟩
theorem ab : a ≠ b := by decide
theorem ba : b ≠ a := ab.symm

def pA : Addr := ⟨.global 0,"data",0⟩
def pB : Addr := ⟨.global 0,"data",1⟩

def canonical : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

def emA : Emission := ⟨a,.access .store pA .plain,.store (.of .nat 7)⟩
def emB : Emission := ⟨b,.access .store pB .plain,.store (.of .nat 9)⟩

def idle (u : Agent) : Segment := ⟨u,some,fun _ => ∅,fun _ => ∅⟩

def next (u : Agent) (done_ : Bool) : Next Bool :=
  if u = a ∧ done_ = Bool.false then .emitGroup emA [] (fun _ => Bool.true)
  else if u = b ∧ done_ = Bool.false then .emitGroup emB [] (fun _ => Bool.true)
  else .finish

def launch : Launch Bool where
  program u := ⟨fun _ => idle u,fun pc _ => next u pc⟩
  start u := if u = a ∨ u = b then some Bool.false else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := canonical

theorem idle_sound (u : Agent) : (idle u).FootprintSound := by
  constructor
  · intro s t run; cases run; intro _ _; rfl
  · intro s t run; cases run
    exact ⟨⟨s.view u,(s.setView_view u).symm⟩,fun _ _ _ => rfl⟩
  · intro s t _ same
    refine ⟨rfl,rfl,?_⟩; intro z run; cases run
    exact ⟨t,rfl,fun _ h => h.elim,same⟩

theorem next_single (u : Agent) (pc : Bool) {h es k}
    (hn : next u pc = .emitGroup h es k) : h.actor = u ∧ es = [] := by
  unfold next at hn
  split at hn
  · rename_i hu; cases hn; exact ⟨hu.1.symm,rfl⟩
  · split at hn
    · rename_i _ hu; cases hn; exact ⟨hu.1.symm,rfl⟩
    · cases hn

def Cursors (s : Config Bool) := ∀ u h es k,
  s.pc u = some (.waiting h es k) → h.actor = u ∧ es = []
def Hist (s : Machine) := ∀ x ∈ s.history, ∀ (u : Agent), x.program? = some u → x.owner = u

theorem preserve {s t : Config Bool} (move : step launch s ch t)
    (pcs : Cursors s) (hist : Hist s.toMachine) : Cursors t ∧ Hist t.toMachine := by
  cases move with
  | @segment u pc g mem ap code owner acc run =>
    constructor
    · intro v h es k cursor
      by_cases eq : v = u
      · subst v
        simp only [Function.update_self] at cursor
        change (next u pc).cursor = some (.waiting h es k) at cursor
        cases hn : next u pc with
        | finish => simp [hn, Next.cursor] at cursor
        | emitGroup head tail cont =>
          simp [hn, Next.cursor] at cursor
          obtain ⟨rfl,rfl,rfl⟩ := cursor
          exact next_single u pc hn
      · exact pcs v h es k (by simpa [Function.update,eq] using cursor)
    · intro x hx v hv; simp only [List.mem_append,List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx v hv
      · exact Option.some.inj hv
  | @fire u h es k final vs atPC owned events =>
    obtain ⟨actor,rfl⟩ := pcs _ _ _ _ atPC
    cases events with
    | cons access free ordered fire rest =>
      cases rest
      constructor
      · intro v head tail cont cursor
        by_cases eq : v = u
        · subst v; simp [Function.update] at cursor
        · exact pcs v head tail cont (by simpa [Function.update,eq] using cursor)
      · intro x hx v hv; simp only [List.mem_append,List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hist x hx v hv
        · exact actor.trans (Option.some.inj hv)
  | deliver =>
    refine ⟨pcs,?_⟩; intro x hx v hv; simp only [List.mem_append,List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hist x hx v hv
    · cases hv

theorem history {s cs f} (run : Run launch (launch.initial s) cs f) : Hist f.toMachine := by
  have go {u ts v} (hr : Run launch u ts v) : Cursors u → Hist u.toMachine → Hist v.toMachine := by
    induction hr with
    | nil => exact fun _ h => h
    | cons step _ ih => intro pcs hist; exact ih (preserve step pcs hist).1 (preserve step pcs hist).2
  apply go run
  · intro u h es k e; change (launch.start u).map Cursor.ready = some (.waiting h es k) at e
    cases hstart : launch.start u <;> simp [hstart] at e
  · intro _ hx; cases hx

theorem sound : SoundLaunch launch := by
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro u _; exact idle_sound u
  · intro u c active same
    change (if u = a ∨ u = b then some Bool.false else none).isSome at active
    split at active
    · rename_i h; rcases h with rfl|rfl <;> cases same <;> rfl
    · contradiction
  · intro u pc s h es k e
    obtain ⟨owner,rfl⟩ := next_single u pc e
    refine ⟨Or.inl rfl,?_⟩; intro x hx
    have eq := List.mem_singleton.mp hx
    subst x
    rw [owner]
    cases u <;> simp [Agent.within,Agent.cta?,Agent.rankOf]
  · intro s cs f run x hx y hy u xpr ypr
    rw [history run x hx u xpr,history run y hy u ypr]
    left; cases u <;> simp [Agent.within,Agent.cta?,Agent.rankOf]
  · intro s cs f run x hx y hy c g t hx' hy' u v xpr ypr
    exact (history run x hx u xpr).symm.trans (hx'.trans (hy'.symm.trans (history run y hy v ypr)))
  · -- #818 B: the two stores bump no counter, so no roster is needed.
    refine Launch.BarrierFree.rosters fun x ⟨u, pc, _, _, _, _, e, hx⟩ => ?_
    change next u pc = _ at e
    unfold next at e; split at e
    · cases e; simp only [List.mem_singleton] at hx; subst hx
      exact ⟨fun _ hb => by simp [emA, Event.bump?] at hb, fun _ _ _ _ _ _ => rfl,
        fun _ _ h => by simp [emA] at h⟩
    · split at e
      · cases e; simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun _ hb => by simp [emB, Event.bump?] at hb, fun _ _ _ _ _ _ => rfl,
          fun _ _ h => by simp [emB] at h⟩
      · cases e

/-- Both target cells start at zero. -/
def zeroed : DistState :=
  ((DistState.single default).putCell pA (.of .nat 0)).putCell pB (.of .nat 0)

def root := launch.initial zeroed

/-- Running an idle segment parks the agent at its store. -/
def opening (s : Config Bool) (u : Agent) : Config Bool :=
  {s with history := s.history ++ [.segment u ∅ ∅],
          pc := Function.update s.pc u ((next u Bool.false).cursor)}

theorem openStep (s : Config Bool) (u : Agent) (ready : s.pc u = some (.ready Bool.false)) :
    step launch s (.agent u) (opening s u) :=
  step.segment (l := launch) (s := s) (a := u) (pc := Bool.false) ready
    rfl rfl (by intro p hp; simp [launch,idle] at hp) rfl

def opened : Config Bool := opening (opening root a) b

theorem reach : Run launch (launch.initial zeroed) [.agent a,.agent b] opened :=
  .cons (openStep _ _ (by simp [Launch.initial,launch]))
    (.cons (openStep _ _ (by simp [opening,Launch.initial,launch,Function.update_of_ne ba]))
      (.nil _))

theorem aWaits : opened.pc a = some (.waiting emA [] (fun _ => Bool.true)) := by
  simp [opened,opening,Function.update_of_ne ab,next,Next.cursor]
theorem bWaits : opened.pc b = some (.waiting emB [] (fun _ => Bool.true)) := by
  simp [opened,opening,next,ba,Next.cursor]

/-- One store event: the canonical writer puts the value. -/
def stored (s : Config Bool) (e : Emission) (q : Addr) (v : Nat) : Config Bool :=
  {s with mem := s.mem.putCell q (.of .nat v), history := s.history ++ [.issued e.actor e],
          pc := Function.update s.pc e.actor (some (.ready Bool.true))}

theorem storeA (s : Config Bool) (ready : s.pc a = some (.waiting emA [] (fun _ => Bool.true)))
    (pending : s.pending = []) (noInit : ∀ x ∈ s.trace, ∀ t, x.2 ≠ .initiate t) :
    step launch s (.agent a) (stored s emA pA 7) := by
  apply step.fire (s := s) (l := launch) (values := [none]) ready
  · intro x hx; have eq := List.mem_singleton.mp hx; subst x; decide
  · refine .cons ?_ ?_ ?_ (.store ..) (.nil _)
    · intro k q m access
      simp [emA,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      decide
    · intro k q m _ ⟨t,lt,_⟩
      rw [Transfer.pending,List.countP_eq_zero.2 (by simpa using fun x hx => noInit x hx t)] at lt
      simp at lt
    · rintro (⟨old,member,_⟩ | ⟨_,old,member,_⟩) <;> simp [pending] at member

theorem storeB (s : Config Bool) (ready : s.pc b = some (.waiting emB [] (fun _ => Bool.true)))
    (pending : s.pending = []) (noInit : ∀ x ∈ s.trace, ∀ t, x.2 ≠ .initiate t) :
    step launch s (.agent b) (stored s emB pB 9) := by
  apply step.fire (s := s) (l := launch) (values := [none]) ready
  · intro x hx; have eq := List.mem_singleton.mp hx; subst x; decide
  · refine .cons ?_ ?_ ?_ (.store ..) (.nil _)
    · intro k q m access
      simp [emB,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      decide
    · intro k q m _ ⟨t,lt,_⟩
      rw [Transfer.pending,List.countP_eq_zero.2 (by simpa using fun x hx => noInit x hx t)] at lt
      simp at lt
    · rintro (⟨old,member,_⟩ | ⟨_,old,member,_⟩) <;> simp [pending] at member

def final : Config Bool := stored (stored opened emA pA 7) emB pB 9

theorem forward : Run launch opened [.agent a,.agent b] final :=
  .cons (storeA _ aWaits rfl (by simp [opened,opening,root,Launch.initial,Machine.trace,Occurrence.event?]))
    (.cons (storeB _ (by simp [stored,emA,Function.update_of_ne ba,bWaits]) rfl
      (by simp [stored,opened,opening,root,Launch.initial,Machine.trace,Occurrence.event?,emA])) (.nil _))

def res (u : Agent) (q : Addr) : Resources := ⟨{u},∅,{q},∅,∅⟩

theorem reserveA : Reserves launch opened (.agent a) (res a pA) := by
  simp only [Reserves,aWaits]
  refine ⟨rfl,?_⟩
  intro x hx; have eq := List.mem_singleton.mp hx; subst x
  simp [emA,res,Event.accesses,Event.bump?,AccessKind.reads,AccessKind.writes]
  intros; aesop

theorem reserveB : Reserves launch opened (.agent b) (res b pB) := by
  simp only [Reserves,bWaits]
  refine ⟨rfl,?_⟩
  intro x hx; have eq := List.mem_singleton.mp hx; subst x
  simp [emB,res,Event.accesses,Event.bump?,AccessKind.reads,AccessKind.writes]
  intros; aesop

theorem separate : Independent (res a pA) (res b pB) := by
  simp [Independent,res]
  decide

theorem nat_ne {m n : Nat} (h : m ≠ n) : MemCell.of .nat m ≠ MemCell.of .nat n := by
  intro e; have := congrArg (MemCell.readAs · .nat) e; simp at this; exact h this

/-- The repaired C1 applied to two real stores of different cells from a reachable
configuration: the swapped order exists and ends in the same memory and cursors,
and both cells changed (`data[0]` 0 to 7, `data[1]` 0 to 9). -/
theorem distinctStoresCommute :
    (∃ swapped, Run launch opened [.agent b,.agent a] swapped ∧
      swapped.mem = final.mem ∧ swapped.pc = final.pc) ∧
    opened.mem.cell pA = .of .nat 0 ∧ final.mem.cell pA = .of .nat 7 ∧
    opened.mem.cell pB = .of .nat 0 ∧ final.mem.cell pB = .of .nat 9 ∧
    opened.mem.cell pA ≠ final.mem.cell pA ∧ opened.mem.cell pB ≠ final.mem.cell pB := by
  have pAB : pA ≠ pB := by decide
  have h0A : opened.mem.cell pA = .of .nat 0 := by
    simp [opened,opening,root,Launch.initial,zeroed,DistState.cell_putCell_ne _ pAB]
  have h0B : opened.mem.cell pB = .of .nat 0 := by
    simp [opened,opening,root,Launch.initial,zeroed]
  have h1A : final.mem.cell pA = .of .nat 7 := by
    simp [final,stored,DistState.cell_putCell_ne _ pAB]
  have h1B : final.mem.cell pB = .of .nat 9 := by
    simp [final,stored]
  refine ⟨VeriTile.Dist.step_comm_canonical_reachable sound (fun _ _ _ => rfl) reach forward
      (res a pA) (res b pB) reserveA reserveB separate,
    h0A,h1A,h0B,h1B,?_,?_⟩
  · rw [h0A,h1A]; exact nat_ne (by decide)
  · rw [h0B,h1B]; exact nat_ne (by decide)

#axiomsClean sound
#axiomsClean reach
#axiomsClean forward
#axiomsClean separate
#axiomsClean distinctStoresCommute
#print axioms distinctStoresCommute
end VeriTile.Tests.StepCommCanonicalClient
