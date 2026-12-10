/- Client and regressions of the UNSIGNED C1 over every choice, `step_comm_choices`
(#51; owner's decision of 2026-12-08 on #55 G2 (a)).

CTA `a` puts `data[2]` (holding 5) to `data[3]`; the transfer is blocking and its
completion sets `data[4]` to 1. CTA `b` then stores 9 to a cell `q`. All steps run from
`launch q`'s initial state: `a`'s segment, `a`'s initiation, `b`'s segment.

- `deliveryCommutes`: with `q = data[1]`, the store and the delivery are reserved
  independently, so the theorem swaps them; the store, the copy and the signal all
  change their cells.
- `signalCollision`: with `q = data[4]`, the signal word, no reservations of the two
  choices are independent, and the two orders end with 1 and 9 in it.
- `noTicket`: a ticket of no pending transfer has no reservation (the existence clause).
- `ownerReserved`: the delivery reserves its owner, so it is never independent of `a`.
- `diamond`: the diamond form `step_diamond_choices` on the store and the delivery, both
  enabled at the same configuration. -/
import VeriTile.Staging.Dist.StepCommDelivery
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.StepCommDelivery
open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec

def a := Agent.cta ⟨0,[0]⟩
def b := Agent.cta ⟨0,[1]⟩
theorem ab : a ≠ b := by decide
theorem ba : b ≠ a := ab.symm

def pB : Addr := ⟨.global 0,"data",1⟩
def pS : Addr := ⟨.global 0,"data",2⟩
def pD : Addr := ⟨.global 0,"data",3⟩
def pF : Addr := ⟨.global 0,"data",4⟩

def canonical : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

def sig : Bump := ⟨.word pF,.set,1,.plain⟩
def tr : Transfer := ⟨[pS],[pD],false,some sig⟩
def emA : Emission := ⟨a,.initiate tr,.noValue⟩
def emB (q : Addr) : Emission := ⟨b,.access .store q .plain,.store (.of .nat 9)⟩

def idle (u : Agent) : Segment := ⟨u,some,fun _ => ∅,fun _ => ∅⟩

def next (q : Addr) (u : Agent) (done_ : Bool) : Next Bool :=
  if u = a ∧ done_ = Bool.false then .emitGroup emA [] (fun _ => Bool.true)
  else if u = b ∧ done_ = Bool.false then .emitGroup (emB q) [] (fun _ => Bool.true)
  else .finish

def launch (q : Addr) : Launch Bool where
  program u := ⟨fun _ => idle u,fun pc _ => next q u pc⟩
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

theorem next_single (q : Addr) (u : Agent) (pc : Bool) {h es k}
    (hn : next q u pc = .emitGroup h es k) : h.actor = u ∧ es = [] := by
  unfold next at hn
  split at hn
  · rename_i hu; cases hn; exact ⟨hu.1.symm,rfl⟩
  · split at hn
    · rename_i _ hu; cases hn; exact ⟨hu.1.symm,rfl⟩
    · cases hn

def Cursors (s : Config Bool) := ∀ u h es k,
  s.pc u = some (.waiting h es k) → h.actor = u ∧ es = []
def Hist (s : Machine) := ∀ x ∈ s.history, ∀ (u : Agent), x.program? = some u → x.owner = u

theorem preserve {q : Addr} {s t : Config Bool} (move : step (launch q) s ch t)
    (pcs : Cursors s) (hist : Hist s.toMachine) : Cursors t ∧ Hist t.toMachine := by
  cases move with
  | @segment u pc g mem ap code owner acc run =>
    constructor
    · intro v h es k cursor
      by_cases eq : v = u
      · subst v
        simp only [Function.update_self] at cursor
        change (next q u pc).cursor = some (.waiting h es k) at cursor
        cases hn : next q u pc with
        | finish => simp [hn, Next.cursor] at cursor
        | emitGroup head tail cont =>
          simp [hn, Next.cursor] at cursor
          obtain ⟨rfl,rfl,rfl⟩ := cursor
          exact next_single q u pc hn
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

theorem history {q : Addr} {s cs f} (run : Run (launch q) ((launch q).initial s) cs f) :
    Hist f.toMachine := by
  have go {u ts v} (hr : Run (launch q) u ts v) : Cursors u → Hist u.toMachine → Hist v.toMachine := by
    induction hr with
    | nil => exact fun _ h => h
    | cons step _ ih => intro pcs hist; exact ih (preserve step pcs hist).1 (preserve step pcs hist).2
  apply go run
  · intro u h es k e; change ((launch q).start u).map Cursor.ready = some (.waiting h es k) at e
    cases hstart : (launch q).start u <;> simp [hstart] at e
  · intro _ hx; cases hx

theorem sound (q : Addr) : SoundLaunch (launch q) := by
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro u _; exact idle_sound u
  · intro u c active same
    change (if u = a ∨ u = b then some Bool.false else none).isSome at active
    split at active
    · rename_i h; rcases h with rfl|rfl <;> cases same <;> rfl
    · contradiction
  · intro u pc s h es k e
    obtain ⟨owner,rfl⟩ := next_single q u pc e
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
  · -- No barrier counter: the completion sets a memory word.
    refine Launch.BarrierFree.rosters fun x ⟨u, pc, _, _, _, _, e, hx⟩ => ?_
    change next q u pc = _ at e
    unfold next at e; split at e
    · cases e; simp only [List.mem_singleton] at hx; subst hx
      exact ⟨fun _ hb => by simp [emA, Event.bump?] at hb, fun _ _ _ _ h => by simp [emA] at h,
        fun t c h hc => by
          simp only [emA, Event.initiate.injEq] at h; subst h
          simp only [tr, sig, Option.some.injEq] at hc; subst hc
          simp [Counter.IsBarrier]⟩
    · split at e
      · cases e; simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun _ hb => by simp [emB, Event.bump?] at hb, fun _ _ _ _ h => by simp [emB] at h,
          fun _ _ h => by simp [emB] at h⟩
      · cases e

/-- Every cell used starts at zero, except the source, which holds 5. -/
def start : DistState :=
  ((((DistState.single default).putCell pB (.of .nat 0)).putCell pS (.of .nat 5)).putCell pD
    (.of .nat 0)).putCell pF (.of .nat 0)

def root (q : Addr) := (launch q).initial start

/-- Running an idle segment parks the agent at its group. -/
def opening (q : Addr) (s : Config Bool) (u : Agent) : Config Bool :=
  {s with history := s.history ++ [.segment u ∅ ∅],
          pc := Function.update s.pc u ((next q u Bool.false).cursor)}

theorem openStep (q : Addr) (s : Config Bool) (u : Agent) (ready : s.pc u = some (.ready Bool.false)) :
    step (launch q) s (.agent u) (opening q s u) :=
  step.segment (l := launch q) (s := s) (a := u) (pc := Bool.false) ready
    rfl rfl (by intro p hp; simp [launch,idle] at hp) rfl

/-- `a`'s initiation, as the first transfer of the history. -/
def outA (s : Config Bool) : Outstanding := ⟨a,tr,s.history.length,some [s.mem.cell pS]⟩

def initiated (s : Config Bool) : Config Bool :=
  {s with history := s.history ++ [.issued a emA], pending := outA s :: s.pending,
          pc := Function.update s.pc a (some (.ready Bool.true))}

theorem notInFlight {t : Trace} {p : Addr} (h : ∀ x ∈ t, ∀ u, x.2 = .initiate u → p ∉ u.dst) :
    ¬ InFlight t p := by
  rintro ⟨u, pos, mem⟩
  have : t.countP (fun x => x.2 = .initiate u) = 0 :=
    List.countP_eq_zero.2 (fun x hx e => h x hx u (by simpa using e) mem)
  simp [Transfer.pending, this] at pos

theorem initStep (q : Addr) (s : Config Bool)
    (ready : s.pc a = some (.waiting emA [] (fun _ => Bool.true))) (pending : s.pending = [])
    (avail : ¬ InFlight s.trace pS) :
    step (launch q) s (.agent a) (initiated s) := by
  apply step.fire (s := s) (l := launch q) (values := [none]) ready
  · intro x hx; have eq := List.mem_singleton.mp hx; subst x; show a.within a; decide
  · refine .cons ?_ ?_ ?_ (.initiate a tr rfl) (.nil _)
    · intro k p m access
      simp [emA,tr,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      show AccessibleAt (fun _ => true) a pS; decide
    · intro k p m access
      simp [emA,tr,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      exact avail
    · rintro (⟨old,member,_⟩ | ⟨_,old,member,_⟩) <;> simp [pending] at member

def opened (q : Addr) : Config Bool := opening q (initiated (opening q (root q) a)) b

theorem reach (q : Addr) :
    Run (launch q) ((launch q).initial start) [.agent a,.agent a,.agent b] (opened q) :=
  .cons (openStep _ _ _ (by simp [Launch.initial,launch]))
    (.cons (initStep _ _ (by simp [opening,next,Next.cursor]) rfl
      (notInFlight (by simp [opening,Launch.initial,Machine.trace,Occurrence.event?])))
      (.cons (openStep _ _ _ (by simp [initiated,opening,Launch.initial,launch,
          Function.update_of_ne ba])) (.nil _)))

theorem bWaits (q : Addr) : (opened q).pc b = some (.waiting (emB q) [] (fun _ => Bool.true)) := by
  simp [opened,opening,next,ba,Next.cursor]

theorem pendingOpened (q : Addr) : (opened q).pending = [outA (opening q (root q) a)] := rfl

/-- The pending transfer has ticket 1: `a`'s segment is history entry 0. -/
theorem ticket (q : Addr) : (outA (opening q (root q) a)).start = 1 := rfl

/-- `b`'s store. -/
def stored (q : Addr) (s : Config Bool) : Config Bool :=
  {s with mem := s.mem.putCell q (.of .nat 9), history := s.history ++ [.issued b (emB q)],
          pc := Function.update s.pc b (some (.ready Bool.true))}

theorem storeStep (q : Addr) (s : Config Bool)
    (ready : s.pc b = some (.waiting (emB q) [] (fun _ => Bool.true)))
    (acc : AccessibleAt (fun _ => true) b q)
    (avail : ¬ InFlight s.trace q) (noFence : ¬ PendingFence s.toMachine (emB q)) :
    step (launch q) s (.agent b) (stored q s) := by
  apply step.fire (s := s) (l := launch q) (values := [none]) ready
  · intro x hx; have eq := List.mem_singleton.mp hx; subst x; show b.within b; decide
  · refine .cons ?_ ?_ noFence (.store ..) (.nil _)
    · intro k p m access
      simp [emB,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      exact acc
    · intro k p m access
      simp [emB,Event.accesses] at access
      obtain ⟨rfl,rfl,rfl⟩ := access
      exact avail

theorem storeNoFence (q : Addr) (m : Machine) : ¬ PendingFence m (emB q) := by
  rintro (⟨_, _, _, _, _, _, _, _, _, _, _, ev, _⟩ | ⟨⟨_, _, ev⟩, _⟩) <;> cases ev

/-- The one pending transfer. -/
def o (q : Addr) : Outstanding := outA (opening q (root q) a)

/-- Its delivery: copy 5 to `data[3]`, then set `data[4]` to 1. -/
noncomputable def delivered (q : Addr) (s : Config Bool) : Config Bool :=
  { s with mem := deliverMemory (launch q).cells s.toMachine (o q) sig 0
           pending := [] ++ []
           history := s.history ++ [.delivered (o q).owner (o q).transfer (o q).start] }

theorem deliverStep (q : Addr) (s : Config Bool) (out : s.pending = [o q]) :
    step (launch q) s (.delivery 1) (delivered q s) :=
  step.deliver (pre := []) (post := []) (o := o q) (b := sig) (old := 0) (by simp [out]) rfl
    (fun h => by cases h) (by simp)
    (by intro p h; simp only [sig, Counter.word.injEq] at h; subst h; show pF ∉ [pD]; decide)
    (by
      intro k p m h
      simp [o, outA, tr, sig, Event.accesses, Bump.accesses] at h
      rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · show AccessibleAt (fun _ => true) a pD; decide
      · show AccessibleAt (fun _ => true) a pF; decide)
    (by simp)

theorem avail (q : Addr) (hq : q ∉ tr.dst) (t : Trace)
    (only : ∀ x ∈ t, ∀ u, x.2 = .initiate u → u = tr) : ¬ InFlight t q :=
  notInFlight fun x hx u e => (only x hx u e) ▸ hq

theorem onlyTr (q : Addr) : ∀ x ∈ (opened q).trace, ∀ u, x.2 = .initiate u → u = tr := by
  intro x hx u e
  simp [opened, opening, initiated, root, Launch.initial, Machine.trace, Occurrence.event?, emA] at hx
  rw [hx] at e; simp at e; exact e.symm

/-- The store, then the delivery. -/
noncomputable def forward (q : Addr) : Config Bool := delivered q (stored q (opened q))

theorem forwardRun (q : Addr) (hq : q ∉ tr.dst) (acc : AccessibleAt (fun _ => true) b q) :
    Run (launch q) (opened q) [.agent b, .delivery 1] (forward q) :=
  .cons (storeStep q _ (bWaits q) acc (avail q hq _ (onlyTr q)) (storeNoFence q _))
    (.cons (deliverStep q _ rfl) (.nil _))

/-- The delivery, then the store. -/
noncomputable def backward (q : Addr) : Config Bool := stored q (delivered q (opened q))

theorem backwardRun (q : Addr) (hq : q ∉ tr.dst) (acc : AccessibleAt (fun _ => true) b q) :
    Run (launch q) (opened q) [.delivery 1, .agent b] (backward q) :=
  .cons (deliverStep q _ rfl)
    (.cons (storeStep q _ (bWaits q) acc (avail q hq _ (fun x hx u e => by
      simp only [delivered, Machine.trace, List.filterMap_append, List.mem_append] at hx
      rcases hx with hx | hx
      · exact onlyTr q x hx u e
      · simp [Occurrence.event?] at hx; rw [hx] at e; cases e)) (storeNoFence q _)) (.nil _))

def resB (q : Addr) : Resources := ⟨{b},∅,{q},∅,∅⟩
def resD : Resources := ⟨{a},∅,{pD,pF},{.word pF},{tr}⟩

theorem reserveB (q : Addr) : Reserves (launch q) (opened q) (.agent b) (resB q) := by
  simp only [Reserves,bWaits]
  refine ⟨rfl,?_⟩
  intro x hx; have eq := List.mem_singleton.mp hx; subst x
  simp [emB,resB,Event.accesses,Event.bump?,AccessKind.reads,AccessKind.writes]
  intros; aesop

theorem reserveD (q : Addr) : DeliveryReserves (opened q) 1 resD := by
  refine ⟨⟨o q, by simp [pendingOpened, o], rfl⟩, fun o' ho' _ => ?_⟩
  rw [pendingOpened, List.mem_singleton] at ho'
  subst ho'
  refine ⟨rfl, rfl, ?_, fun h => by simp [outA] at h, fun c hc => ?_⟩
  · intro k p m h
    simp [outA, tr, sig, Event.accesses, Bump.accesses] at h
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
      simp [resD, AccessKind.writes, AccessKind.reads, SignalOp.kind]
  · simp only [outA, tr, Option.some.injEq] at hc; subst hc; rfl

theorem separate : Independent (resB pB) resD := by
  simp [Independent,resB,resD]
  decide

theorem nat_ne {m n : Nat} (h : m ≠ n) : MemCell.of .nat m ≠ MemCell.of .nat n := by
  intro e; have := congrArg (MemCell.readAs · .nat) e; simp at this; exact h this

theorem opened_cell (q p : Addr) : (opened q).mem.cell p = start.cell p := rfl

theorem forward_cells :
    (forward pB).mem.cell pB = .of .nat 9 ∧ (forward pB).mem.cell pD = .of .nat 5 ∧
    (forward pB).mem.cell pF = .of .nat 1 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [forward, delivered, stored, deliverMemory, bumpMem, o, outA, tr, sig, launch,
      canonical, start, pB, pS, pD, pF, SignalOp.apply, opened, opening, initiated, root,
      Launch.initial, DistState.putCell]

/-- C1 over every choice, applied to a real store and a real delivery from a reachable
configuration: the delivery moves before the store, both orders end in the same memory and
cursors, and the store, the copy and the signal each change their cell from 0. -/
theorem deliveryCommutes :
    (∃ swapped, Run (launch pB) (opened pB) [.delivery 1, .agent b] swapped ∧
      swapped.mem = (forward pB).mem ∧ swapped.pc = (forward pB).pc) ∧
    (opened pB).mem.cell pB = .of .nat 0 ∧ (forward pB).mem.cell pB = .of .nat 9 ∧
    (opened pB).mem.cell pD = .of .nat 0 ∧ (forward pB).mem.cell pD = .of .nat 5 ∧
    (opened pB).mem.cell pF = .of .nat 0 ∧ (forward pB).mem.cell pF = .of .nat 1 := by
  obtain ⟨f9, f5, f1⟩ := forward_cells
  refine ⟨step_comm_choices (sound pB) (fun _ _ _ => rfl) (reach pB)
      (forwardRun pB (by decide) (by decide)) (resB pB) resD (reserveB pB) (reserveD pB) separate,
    by simp [opened_cell, start, pB, pS, pD, pF, DistState.putCell], f9,
    by simp [opened_cell, start, pB, pS, pD, pF, DistState.putCell], f5,
    by simp [opened_cell, start, pB, pS, pD, pF, DistState.putCell], f1⟩

/-- Negative: if `b` stores to the signal word, no reservations of the store and the
delivery are independent, and the two orders leave 1 and 9 in it. -/
theorem signalCollision :
    (∀ rb rd, Reserves (launch pF) (opened pF) (.agent b) rb → DeliveryReserves (opened pF) 1 rd →
      ¬ Independent rb rd) ∧
    Run (launch pF) (opened pF) [.agent b, .delivery 1] (forward pF) ∧
    Run (launch pF) (opened pF) [.delivery 1, .agent b] (backward pF) ∧
    (forward pF).mem.cell pF = .of .nat 1 ∧ (backward pF).mem.cell pF = .of .nat 9 := by
  refine ⟨fun rb rd hb hd apart => ?_, forwardRun pF (by decide) (by decide),
    backwardRun pF (by decide) (by decide), by simp [forward, delivered, deliverMemory,
      bumpMem, sig, launch, canonical, SignalOp.apply],
    by simp [backward, stored]⟩
  simp only [Reserves, bWaits] at hb
  have wb : pF ∈ rb.writes :=
    ((hb.2 _ List.mem_cons_self).2.1 .store pF .plain (by simp [emB, Event.accesses])).2 rfl
  obtain ⟨_, _, acc, _, _⟩ := hd.2 (o pF) (by simp [pendingOpened, o]) rfl
  have wd : pF ∈ rd.writes :=
    (acc .store pF .plain (by simp [o, outA, tr, sig, Event.accesses, Bump.accesses, SignalOp.kind])).2 rfl
  exact Set.disjoint_left.1 apart.2.1 wb (.inr wd)

/-- The existence clause: a ticket that no pending transfer carries has no reservation. -/
theorem noTicket (q : Addr) (r : Resources) : ¬ DeliveryReserves (opened q) 7 r := by
  rintro ⟨⟨o', ho', st⟩, _⟩
  rw [pendingOpened, List.mem_singleton] at ho'
  subst ho'; cases st

/-- The delivery reserves its owner: it is independent of no reservation of `a`. -/
theorem ownerReserved (q : Addr) (ra rd : Resources) (ha : a ∈ ra.agents)
    (hd : DeliveryReserves (opened q) 1 rd) : ¬ Independent ra rd := by
  intro apart
  have := (hd.2 (o q) (by simp [pendingOpened, o]) rfl).1
  exact (apart.1 a ha a this).1 (VeriTile.Dist.StepComm.within_refl a)

theorem deliver_pc {l : Launch Bool} {s u : Config Bool} {n : Nat} (m : step l s (.delivery n) u) :
    u.pc = s.pc := by
  cases m; rfl

/-- Every run of the reverse order leaves 9 in the signal word: no reverse run ends in
the forward memory, which holds 1 there. -/
theorem backwardOnly (t : Config Bool) (run : Run (launch pF) (opened pF) [.delivery 1, .agent b] t) :
    t.mem.cell pF = .of .nat 9 := by
  cases run with
  | cons m rest =>
    cases rest with
    | cons n stop =>
      cases stop
      have pcB := (congrFun (deliver_pc m) b).trans (bWaits pF)
      cases n with
      | segment atPC => rw [pcB] at atPC; cases atPC
      | fire atPC owned events =>
        rw [pcB] at atPC; cases atPC
        cases events with
        | cons _ _ _ fire rest =>
          cases rest
          cases fire
          exact DistState.cell_putCell _ _ _

/-- The diamond form: from the reachable configuration, the store and the delivery are both
enabled; each stays enabled after the other, and the two ways round agree on memory and
cursors. -/
theorem diamond :
    ∃ u v, step (launch pB) (stored pB (opened pB)) (.delivery 1) u ∧
      step (launch pB) (delivered pB (opened pB)) (.agent b) v ∧ u.mem = v.mem ∧ u.pc = v.pc :=
  step_diamond_choices (sound pB) (fun _ _ _ => rfl) (reach pB)
    (storeStep pB _ (bWaits pB) (by decide) (avail pB (by decide) _ (onlyTr pB)) (storeNoFence pB _))
    (deliverStep pB _ rfl) (resB pB) resD (reserveB pB) (reserveD pB) separate

#axiomsClean VeriTile.Dist.step_comm_choices
#axiomsClean VeriTile.Dist.step_diamond_choices
#axiomsClean diamond
#axiomsClean sound
#axiomsClean reach
#axiomsClean deliveryCommutes
#axiomsClean signalCollision
#axiomsClean backwardOnly
#axiomsClean noTicket
#axiomsClean ownerReserved
#print axioms VeriTile.Dist.step_comm_choices

end VeriTile.Tests.StepCommDelivery
