/- Regressions for the pending-transfer case of `Fault` (decision list cc,
option (b1), owner's decision of 2026-12-04; #50).

Before that case existed, a transfer whose completion its owner may not
perform escaped `Fault`: initiation checks only `Event.accesses (.initiate t)`,
which lists no destination and nothing for an NBI put, and only delivery
checks the completion. Each launch below puts to `dst`, a cell in rank 1's
device memory that is not on the symmetric heap, from an agent on rank 0.

1. `BadPut.badPut` (no completion signal, W5): the put stays pending forever.
   The launch still is `SoundLaunch`, race-free, `Completes` and
   `CanCompleteFromEveryPrefix`, and every started agent can always step. It
   used to satisfy `ImplementsAll` for "memory unchanged"; now it is a `Fault`
   one step after the put and so neither `Safe` nor `ImplementsAll`.
2. `BadPut.badPutBound` (bound completion signal): delivery is blocked forever
   and the run ends in a silent deadlock with every agent finished. It used to
   be `Safe`, so `ImplementsAll` held for every specification, even `False`;
   now the final configuration is a `Fault`.
3. `Racy.racyPut` (new): a second agent sets a flag word, and the first agent
   loads it atomically and puts only if it reads 1. One schedule completes
   race-free without any transfer; another issues the illegal put. The launch is
   `SoundLaunch` and `Completes`, yet not `Safe`. -/
import VeriTile.Dist.Judgment
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.FaultPendingAccess
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment emptySound own putCellWrites notInFlight)
open VeriTile.Triton (MemCell)

def src : Addr := ⟨.global 0, "x", 0⟩
def dst : Addr := ⟨.global 1, "private", 0⟩

/-- An NBI put from `src` to `dst` with completion signal `sig`. -/
def t (sig : Option Bump) : Transfer := ⟨[src], [dst], true, sig⟩

theorem dst_inaccessible (a : Agent) (h : a.rankOf = 0) : ¬ AccessibleAt (fun _ => false) a dst := by
  simp [AccessibleAt, dst, h]

theorem complete_inaccessible (sig : Option Bump) (a : Agent) (h : a.rankOf = 0) :
    ¬ (Event.complete (t sig)).AccessibleBy (fun _ => false) a :=
  fun ok => dst_inaccessible a h (ok .store dst .plain (by simp [Event.accesses, t]))

namespace BadPut

def actor : Agent := .cta ⟨0, [0]⟩
def putOf (sig : Option Bump) (a : Agent) : Emission := ⟨a, .initiate (t sig), .noValue⟩

/-- One CTA on rank 0 issues the put and finishes. -/
def launch (sig : Option Bump) : Launch Bool where
  program a := ⟨fun _ => emptySegment a, fun done _ =>
    if done then .finish else .emitGroup (putOf sig a) [] (fun _ => true)⟩
  start a := if a = actor then some false else none
  symm := fun _ => false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites

variable (sig : Option Bump) (σ : DistState)

def c1 : Config Bool :=
  { (launch sig).initial σ with
    history := [.segment actor ∅ ∅]
    pc := Function.update ((launch sig).initial σ).pc actor (some (.waiting (putOf sig actor) [] (fun _ => true))) }

def m2 : Machine :=
  ⟨σ, [.segment actor ∅ ∅, .issued actor (putOf sig actor)], [⟨actor, t sig, 1, none⟩]⟩

def c2 : Config Bool :=
  { m2 sig σ with pc := Function.update (c1 sig σ).pc actor (some (.ready true)) }

def c3 : Config Bool :=
  { c2 sig σ with
    history := (c2 sig σ).history ++ [.segment actor ∅ ∅]
    pc := Function.update (c2 sig σ).pc actor none }

theorem fg : FireGroup (launch sig) actor (c1 sig σ).toMachine [putOf sig actor] (m2 sig σ) [none] := by
  refine .cons ?_ ?_ ?_ ?_ (.nil _)
  · intro k p m h; simp [putOf, t, Event.accesses] at h
  · intro k p m h; simp [putOf, t, Event.accesses] at h
  · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c1, Launch.initial] at ho
  · have := Fire.initiate (l := launch sig) (s := (c1 sig σ).toMachine) actor (t sig) rfl
    simpa [m2, c1, Launch.initial, t] using this

theorem step01 : step (launch sig) ((launch sig).initial σ) (.agent actor) (c1 sig σ) := by
  have := step.segment (l := launch sig) (s := (launch sig).initial σ) (a := actor) (pc := false)
    (by simp [Launch.initial, launch]) rfl rfl (by simp [launch, emptySegment]) rfl
  convert this using 1

theorem step12 : step (launch sig) (c1 sig σ) (.agent actor) (c2 sig σ) := by
  have := step.fire (l := launch sig) (s := c1 sig σ) (a := actor) (k := fun _ => true)
    (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact own actor) (fg sig σ)
  simpa [c2] using this

theorem step23 : step (launch sig) (c2 sig σ) (.agent actor) (c3 sig σ) := by
  have := step.segment (l := launch sig) (s := c2 sig σ) (a := actor) (pc := true)
    (by simp [c2]) rfl rfl (by simp [launch, emptySegment]) rfl
  convert this using 1

/-- Delivery is impossible whatever the signal: its `access` premise fails. -/
theorem no_deliver {s : Config Bool} {c u}
    (pend : s.pending = [⟨actor, t sig, 1, none⟩]) (mv : step (launch sig) s c u) :
    ∃ a, c = .agent a := by
  cases mv with
  | segment => exact ⟨_, rfl⟩
  | fire => exact ⟨_, rfl⟩
  | @deliver pre post o b old outstanding _ _ _ _ access =>
    have mem : o ∈ s.pending := by rw [outstanding]; simp
    rw [pend, List.mem_singleton] at mem; subst mem
    exact absurd access (complete_inaccessible sig actor rfl)

theorem from0 {c u} (mv : step (launch sig) ((launch sig).initial σ) c u) : u = c1 sig σ := by
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    have ha : a = actor := by by_contra ne; simp [Launch.initial, launch, ne] at atPC
    subst ha
    simp [Launch.initial, launch] at atPC
    subst atPC code
    simp [launch, emptySegment] at success
    subst success
    simp [c1, launch, emptySegment, Launch.initial, Next.cursor]
  | @fire a _ _ _ _ _ atPC =>
    by_cases ha : a = actor <;> simp [Launch.initial, launch, ha] at atPC
  | deliver outstanding => simp [Launch.initial] at outstanding

theorem from1 {c u} (mv : step (launch sig) (c1 sig σ) c u) : u = c2 sig σ := by
  cases mv with
  | @segment a pc seg mem atPC =>
    by_cases ha : a = actor
    · subst ha; simp [c1] at atPC
    · simp [c1, Launch.initial, launch, ha, Function.update] at atPC
  | @fire a h tl k final values atPC owned events =>
    by_cases ha : a = actor
    · subst ha
      simp [c1] at atPC
      obtain ⟨rfl, rfl, rfl⟩ := atPC
      obtain ⟨rfl, rfl⟩ := events.deterministic (fg sig σ)
      rfl
    · simp [c1, Launch.initial, launch, ha, Function.update] at atPC
  | deliver outstanding => simp [c1, Launch.initial] at outstanding

theorem from2 {c u} (mv : step (launch sig) (c2 sig σ) c u) : u = c3 sig σ := by
  have hc := no_deliver sig (by simp [c2, m2]) mv
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    by_cases ha : a = actor
    · subst ha
      simp [c2] at atPC
      subst atPC code
      simp [launch, emptySegment] at success
      subst success
      simp [c3, c2, m2, launch, emptySegment, Next.cursor]
    · simp [c2, c1, Launch.initial, launch, ha, Function.update] at atPC
  | @fire a _ _ _ _ _ atPC =>
    by_cases ha : a = actor
    · subst ha; simp [c2] at atPC
    · simp [c2, c1, Launch.initial, launch, ha, Function.update] at atPC
  | deliver => obtain ⟨_, h⟩ := hc; cases h

theorem idle3 (a : Agent) : (c3 sig σ).pc a = none := by
  by_cases ha : a = actor
  · subst ha; simp [c3]
  · simp [c3, c2, c1, Launch.initial, launch, ha, Function.update]

theorem stuck3 {c u} : ¬ step (launch sig) (c3 sig σ) c u := by
  intro mv
  have hc := no_deliver sig (by simp [c3, c2, m2]) mv
  cases mv with
  | @segment a _ _ _ atPC => simp [idle3] at atPC
  | @fire a _ _ _ _ _ atPC => simp [idle3] at atPC
  | deliver => obtain ⟨_, h⟩ := hc; cases h

theorem reach {sched f} (run : Run (launch sig) ((launch sig).initial σ) sched f) :
    f = (launch sig).initial σ ∨ f = c1 sig σ ∨ f = c2 sig σ ∨ f = c3 sig σ := by
  cases run with
  | nil => exact .inl rfl
  | cons s1 r1 =>
    obtain rfl := from0 sig σ s1
    cases r1 with
    | nil => exact .inr (.inl rfl)
    | cons s2 r2 =>
      obtain rfl := from1 sig σ s2
      cases r2 with
      | nil => exact .inr (.inr (.inl rfl))
      | cons s3 r3 =>
        obtain rfl := from2 sig σ s3
        cases r3 with
        | nil => exact .inr (.inr (.inr rfl))
        | cons s4 _ => exact absurd s4 (stuck3 sig σ)

theorem hist {sched f} (run : Run (launch sig) ((launch sig).initial σ) sched f) :
    ∀ x ∈ f.history, x = .segment actor ∅ ∅ ∨ x = .issued actor (putOf sig actor) := by
  rcases reach sig σ run with rfl | rfl | rfl | rfl <;>
    simp [c3, c2, m2, c1, Launch.initial]

theorem sound : SoundLaunch (launch sig) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => emptySound a
  pidLength := by
    intro a c started isCta
    by_cases h : a = actor
    · subst h; cases isCta; rfl
    · simp [launch, h] at started
  groups := by
    intro a pc s h tl k emitted
    cases pc <;> simp [launch] at emitted
    obtain ⟨rfl, rfl, _⟩ := emitted
    exact ⟨.inl rfl, by simpa [putOf] using own a⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    rcases hist sig s run x hx with rfl | rfl <;> rcases hist sig s run y hy with rfl | rfl <;>
      exact .inl (by simpa [Occurrence.owner, putOf] using own actor)
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g th ox oy a b px py
    rcases hist sig s run x hx with rfl | rfl <;> simp [Occurrence.owner, putOf, actor] at ox
  rosters := by
    intro s sched f run pre x post tr c _
    have hx : x ∈ f.trace := by rw [tr]; simp
    obtain ⟨y, hy, ey⟩ := List.mem_filterMap.mp hx
    rcases hist sig s run y hy with rfl | rfl <;> simp [Occurrence.event?] at ey
    subst ey
    exact ⟨fun _ hb => by simp [putOf, Event.bump?] at hb, fun _ _ _ _ h => by simp [putOf] at h⟩

theorem drf : DRF (launch sig) σ := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', _, hx, _, ax, _⟩
  rcases hist sig σ run x (List.mem_of_getElem? hx) with rfl | rfl <;> cases k <;> cases m <;>
    simp [Occurrence.access, putOf, t, Event.accesses] at ax

/-- No agent is ever stuck: the old, agent-only `Fault` never holds. -/
theorem agents_live {sched f} (run : Run (launch sig) ((launch sig).initial σ) sched f) :
    ∀ a cursor, f.pc a = some cursor → ∃ next, step (launch sig) f (.agent a) next := by
  intro a cursor atPC
  rcases reach sig σ run with rfl | rfl | rfl | rfl
  · by_cases ha : a = actor
    · subst ha; exact ⟨_, step01 sig σ⟩
    · simp [Launch.initial, launch, ha] at atPC
  · by_cases ha : a = actor
    · subst ha; exact ⟨_, step12 sig σ⟩
    · simp [c1, Launch.initial, launch, ha, Function.update] at atPC
  · by_cases ha : a = actor
    · subst ha; exact ⟨_, step23 sig σ⟩
    · simp [c2, c1, Launch.initial, launch, ha, Function.update] at atPC
  · simp [idle3] at atPC

theorem run2 : Run (launch sig) ((launch sig).initial σ) [.agent actor, .agent actor] (c2 sig σ) :=
  .cons (step01 sig σ) (.cons (step12 sig σ) (.nil _))

theorem run3 : Run (launch sig) ((launch sig).initial σ) [.agent actor, .agent actor, .agent actor] (c3 sig σ) :=
  .cons (step01 sig σ) (.cons (step12 sig σ) (.cons (step23 sig σ) (.nil _)))

/-- The pending put makes every configuration after it a `Fault`. -/
theorem pending_fault (s : Config Bool) (pend : ⟨actor, t sig, 1, none⟩ ∈ s.pending) :
    Fault (launch sig) s :=
  .inr ⟨_, pend, .inl (complete_inaccessible sig actor rfl)⟩

theorem not_safe : ¬ Safe (launch sig) σ :=
  fun ⟨_, _, ok⟩ => ok _ _ (run2 sig σ) (pending_fault sig _ (by simp [c2, m2]))

/-- W5 probe (refutation probe `RfBv3.badPut`): what still holds, and what no
longer does. -/
theorem badPut :
    ¬ Safe (launch none) σ ∧ ¬ ImplementsAll (launch none) σ (fun f => f.mem = σ) ∧
      SoundLaunch (launch none) ∧ DRF (launch none) σ ∧
      Completes (launch none) σ ∧ CanCompleteFromEveryPrefix (launch none) σ ∧
      (∀ sched f, Run (launch none) ((launch none).initial σ) sched f →
        ∀ a cursor, f.pc a = some cursor → ∃ next, step (launch none) f (.agent a) next) ∧
      ¬ AccessibleAt (launch none).symm actor dst ∧
      (∃ sched f, Run (launch none) ((launch none).initial σ) sched f ∧ Complete f ∧
        (∃ o ∈ f.pending, o.owner = actor ∧ dst ∈ o.transfer.dst)) := by
  have complete3 : Complete (c3 none σ) := ⟨idle3 none σ, by simp [c3, c2, m2, t]⟩
  refine ⟨not_safe none σ, fun h => not_safe none σ h.1, sound none, drf none σ,
    ⟨_, _, run3 none σ, complete3, drf none σ _ _ (run3 none σ)⟩, ?_,
    fun _ _ run => agents_live none σ run, dst_inaccessible actor rfl,
    ⟨_, _, run3 none σ, complete3, ⟨actor, t none, 1, none⟩, by simp [c3, c2, m2], rfl, by simp [t]⟩⟩
  intro sched f run
  rcases reach none σ run with rfl | rfl | rfl | rfl
  · exact ⟨_, _, run3 none σ, complete3⟩
  · exact ⟨_, _, .cons (step12 none σ) (.cons (step23 none σ) (.nil _)), complete3⟩
  · exact ⟨_, _, .cons (step23 none σ) (.nil _), complete3⟩
  · exact ⟨_, _, .nil _, complete3⟩

def signal : Bump := ⟨.delivered actor, .add, 1, .plain⟩

/-- Bound-signal probe (refutation probe `RfBv3Bound.badPutBound`): the silent
deadlock, with every agent finished, is now a `Fault`. -/
theorem badPutBound :
    ¬ Safe (launch (some signal)) σ ∧ ¬ ImplementsAll (launch (some signal)) σ (fun _ => False) ∧
      SoundLaunch (launch (some signal)) ∧ DRF (launch (some signal)) σ ∧
      ¬ Completes (launch (some signal)) σ ∧
      Run (launch (some signal)) ((launch (some signal)).initial σ) [.agent actor, .agent actor, .agent actor]
        (c3 (some signal) σ) ∧
      (∀ c u, ¬ step (launch (some signal)) (c3 (some signal) σ) c u) ∧
      (∀ a, (c3 (some signal) σ).pc a = none) ∧ Fault (launch (some signal)) (c3 (some signal) σ) ∧
      ¬ AccessibleAt (launch (some signal)).symm actor dst := by
  refine ⟨not_safe _ σ, fun h => not_safe _ σ h.1, sound _, drf _ σ, ?_, run3 _ σ,
    fun _ _ => stuck3 _ σ, idle3 _ σ, pending_fault _ _ (by simp [c3, c2, m2]),
    dst_inaccessible actor rfl⟩
  rintro ⟨sched, f, run, done_, _⟩
  rcases reach _ σ run with rfl | rfl | rfl | rfl
  · have := done_.1 actor; simp [Launch.initial, launch] at this
  · have := done_.1 actor; simp [c1] at this
  · have := done_.1 actor; simp [c2] at this
  · have := done_.2 ⟨actor, t (some signal), 1, none⟩ (by simp [c3, c2, m2]); simp [t] at this

end BadPut

namespace Racy

/-- `putter` puts only if it reads 1 from `flag`, which `setter` may or may not
have set yet. -/
def putter : Agent := .cta ⟨0, [0]⟩
def setter : Agent := .cta ⟨0, [1]⟩
def flag : Addr := ⟨.global 0, "flag", 0⟩
def mode : Mode := .atomic .sys .relaxed
def one : MemCell := .of .nat 1

inductive PC where
  | start
  | seen (hit : Bool)
  | done

def loadF (a : Agent) : Emission := ⟨a, .access .load flag mode, .noValue⟩
def setF (a : Agent) : Emission := ⟨a, .access .store flag mode, .store one⟩
def putOf (a : Agent) : Emission := ⟨a, .initiate (t none), .noValue⟩

def afterLoad : List (Option MemCell) → PC
  | some c :: _ => .seen (decide (c.readAs .nat = some 1))
  | _ => .done

def nextOf (a : Agent) : PC → Next PC
  | .start => if a = putter then .emitGroup (loadF a) [] afterLoad else .emitGroup (setF a) [] (fun _ => .done)
  | .seen true => .emitGroup (putOf a) [] (fun _ => .done)
  | .seen false | .done => .finish

def launch : Launch PC where
  program a := ⟨fun _ => emptySegment a, fun pc _ => nextOf a pc⟩
  start a := if a = putter ∨ a = setter then some .start else none
  symm := fun _ => false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites

/-! ### Every reachable configuration -/

def Emits (a : Agent) (h : Emission) : Prop := h = loadF a ∨ h = setF a ∨ h = putOf a

def Shape (x : Occurrence) : Prop :=
  (∃ a, x = .segment a ∅ ∅) ∨ ∃ a h, Emits a h ∧ x = .issued a h

structure Inv (s : Config PC) : Prop where
  hist : ∀ x ∈ s.history, Shape x
  wait : ∀ a h tl k, s.pc a = some (.waiting h tl k) → tl = [] ∧ Emits a h
  pend : ∀ o ∈ s.pending, o.transfer = t none

theorem next_emits {a pc h tl k} (e : nextOf a pc = .emitGroup h tl k) : tl = [] ∧ Emits a h := by
  unfold nextOf at e
  split at e
  · split at e <;> cases e
    · exact ⟨rfl, .inl rfl⟩
    · exact ⟨rfl, .inr (.inl rfl)⟩
  · cases e; exact ⟨rfl, .inr (.inr rfl)⟩
  all_goals cases e

theorem inv_step {s u : Config PC} {c} (i : Inv s) (mv : step launch s c u) : Inv u := by
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    simp only [launch, emptySegment, Option.some.injEq] at success owner ⊢
    subst success
    refine ⟨fun x hx => ?_, fun b h tl k hp => ?_, i.pend⟩
    · rcases List.mem_append.mp hx with hx | hx
      · exact i.hist x hx
      · simp only [List.mem_singleton] at hx; exact .inl ⟨a, hx⟩
    · by_cases hb : b = a
      · subst hb
        simp only [Function.update_self] at hp
        cases e : nextOf b pc <;> simp [e, Next.cursor] at hp
        obtain ⟨rfl, rfl, rfl⟩ := hp
        exact next_emits e
      · simp only [Function.update_of_ne hb] at hp; exact i.wait b h tl k hp
  | @fire a h tl k final values atPC owned events =>
    obtain ⟨rfl, em⟩ := i.wait a h tl k atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      refine ⟨fun x hx => ?_, fun b h' tl' k' hp => ?_, fun o ho => ?_⟩
      · rcases List.mem_append.mp hx with hx | hx
        · exact i.hist x hx
        · simp only [List.mem_singleton] at hx; exact .inr ⟨a, h, em, hx⟩
      · by_cases hb : b = a
        · subst hb; simp at hp
        · simp only [Function.update_of_ne hb] at hp; exact i.wait b h' tl' k' hp
      · rcases em with rfl | rfl | rfl <;> cases fire
        · exact i.pend o ho
        · exact i.pend o ho
        · rcases List.mem_cons.mp ho with rfl | ho
          · rfl
          · exact i.pend o ho
  | @deliver pre post o b old outstanding bound =>
    have := i.pend o (by rw [outstanding]; simp)
    rw [this] at bound; cases bound

theorem inv_run {s f : Config PC} {cs} (i : Inv s) (r : Run launch s cs f) : Inv f := by
  induction r with
  | nil => exact i
  | cons mv _ ih => exact ih (inv_step i mv)

theorem inv_initial (σ : DistState) : Inv (launch.initial σ) :=
  ⟨by simp [Launch.initial], fun a h tl k hp => by
    by_cases ha : a = putter ∨ a = setter <;> simp [Launch.initial, launch, ha] at hp, by simp [Launch.initial]⟩

theorem shape_owner {x : Occurrence} (sh : Shape x) {b : Agent} (prog : x.program? = some b) :
    x.owner = b := by
  rcases sh with ⟨a, rfl⟩ | ⟨a, h, em, rfl⟩
  · simpa [Occurrence.program?, Occurrence.owner] using prog
  · simp only [Occurrence.program?, Option.some.injEq] at prog; subst prog
    rcases em with rfl | rfl | rfl <;> rfl

/-- Only the atomic flag accesses touch memory. -/
theorem shape_access {x : Occurrence} (sh : Shape x) {p k m} (ax : x.access p k m) : m = mode := by
  rcases sh with ⟨a, rfl⟩ | ⟨a, h, em, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at ax
  · rcases em with rfl | rfl | rfl <;>
      simp [Occurrence.access, loadF, setF, putOf, t, Event.accesses] at ax <;> exact ax.2.2

theorem own_emits {a h} (em : Emits a h) : h.actor = a := by
  rcases em with rfl | rfl | rfl <;> rfl

theorem sound : SoundLaunch launch where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => emptySound a
  pidLength := by
    intro a c started isCta
    by_cases h : a = putter ∨ a = setter
    · rcases h with rfl | rfl <;> (cases isCta; rfl)
    · simp [launch, h] at started
  groups := by
    intro a pc s h tl k emitted
    obtain ⟨rfl, em⟩ := next_emits emitted
    exact ⟨.inl rfl, by simpa [own_emits em] using own a⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    have i := inv_run (inv_initial s) run
    rw [shape_owner (i.hist x hx) px, shape_owner (i.hist y hy) py]
    exact .inl (own a)
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g th ox oy a b px py
    have i := inv_run (inv_initial s) run
    exact (shape_owner (i.hist x hx) px).symm.trans (ox.trans (oy.symm.trans (shape_owner (i.hist y hy) py)))
  rosters := Launch.BarrierFree.rosters fun x ⟨a, pc, _, _, _, _, e, hx⟩ => by
    obtain ⟨rfl, em⟩ := next_emits e
    simp only [List.mem_singleton] at hx; subst hx
    rcases em with rfl | rfl | rfl <;>
      exact ⟨fun _ hb => by simp [loadF, setF, putOf, Event.bump?] at hb,
        fun _ _ _ _ h => by simp [loadF, setF, putOf] at h,
        fun _ _ h hc => by simp [loadF, setF, putOf] at h <;> (subst h; simp [t] at hc)⟩

theorem drf (σ : DistState) : DRF launch σ := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, ax, ay, _, notAtomic, _⟩
  have inv := inv_run (inv_initial σ) run
  rw [shape_access (inv.hist x (List.mem_of_getElem? hx)) ax,
    shape_access (inv.hist y (List.mem_of_getElem? hy)) ay] at notAtomic
  exact notAtomic ⟨trivial, trivial⟩

/-! ### Two schedules -/

def opened (s : Config PC) (a : Agent) (pc : PC) : Config PC :=
  { s with history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a ((nextOf a pc).cursor) }

def fired (s : Config PC) (a : Agent) (x : Emission) (mem : DistState) (pend : List Outstanding)
    (next : PC) : Config PC :=
  { s with mem := mem, history := s.history ++ [.issued a x], pending := pend,
           pc := Function.update s.pc a (some (.ready next)) }

theorem open_step {s : Config PC} {a pc} (atPC : s.pc a = some (.ready pc)) :
    step launch s (.agent a) (opened s a pc) :=
  .segment atPC rfl rfl (by simp [launch, emptySegment]) rfl

theorem open_fired {s : Config PC} {a x mem pend next} :
    step launch (fired s a x mem pend next) (.agent a) (opened (fired s a x mem pend next) a next) :=
  open_step (by simp [fired])

theorem fire_step {s : Config PC} {a x k mem pend v} (atPC : s.pc a = some (.waiting x [] k))
    (em : Emits a x) (accessible : x.event.AccessibleBy launch.symm x.actor)
    (noInit : ∀ y ∈ s.trace, ∀ tr, y.2 ≠ .initiate tr) (clear : s.pending = [])
    (fire : Fire launch s.toMachine x mem pend v) :
    step launch s (.agent a) (fired s a x mem pend (k [v])) :=
  .fire atPC (by simpa [own_emits em] using own a)
    (.cons accessible (fun _ p _ _ => notInFlight _ p noInit) (by simp [PendingFence, clear]) fire (.nil _))

theorem flag_accessible (a : Agent) (h : a.rankOf = 0) (e : Event)
    (only : ∀ k p m, (k, p, m) ∈ e.accesses → p = flag) : e.AccessibleBy launch.symm a :=
  fun k p m hp => by rw [only k p m hp]; simp [AccessibleAt, Accessible, flag, h]

/-- `putter` first: it reads the initial flag, which is not 1, and finishes;
then `setter` sets the flag. No transfer is ever issued. -/
def good (σ : DistState) : Config PC :=
  let g1 := opened (launch.initial σ) putter .start
  let g2 := fired g1 putter (loadF putter) σ [] (afterLoad [some (σ.cell flag)])
  let g3 := opened g2 putter (afterLoad [some (σ.cell flag)])
  let g4 := opened g3 setter .start
  let g5 := fired g4 setter (setF setter) (putCellWrites.put σ flag one) [] .done
  opened g5 setter .done

/-- `setter` first: `putter` reads 1 and issues the illegal put. -/
def bad (σ : DistState) : Config PC :=
  let b1 := opened (launch.initial σ) setter .start
  let b2 := fired b1 setter (setF setter) (putCellWrites.put σ flag one) [] .done
  let b3 := opened b2 setter .done
  let b4 := opened b3 putter .start
  let b5 := fired b4 putter (loadF putter) (putCellWrites.put σ flag one) []
    (afterLoad [some ((putCellWrites.put σ flag one).cell flag)])
  let b6 := opened b5 putter (afterLoad [some ((putCellWrites.put σ flag one).cell flag)])
  fired b6 putter (putOf putter) (putCellWrites.put σ flag one)
    [⟨putter, t none, b6.history.length, none⟩] .done

theorem ne : putter ≠ setter := by decide

theorem good_run (σ : DistState) :
    Run launch (launch.initial σ) (List.replicate 3 (.agent putter) ++ List.replicate 3 (.agent setter))
      (good σ) := by
  refine .cons (open_step (pc := .start) (by simp [Launch.initial, launch])) ?_
  refine .cons (fire_step (k := afterLoad) (by simp [opened, nextOf, Next.cursor])
    (.inl rfl) (flag_accessible _ rfl _ (by simp [loadF, Event.accesses]; exact fun _ _ _ _ h _ => h))
    (by simp [opened, Launch.initial, Machine.trace, Occurrence.event?]) (by simp [opened, Launch.initial])
    (.load putter flag mode)) ?_
  refine .cons open_fired ?_
  refine .cons (open_step (pc := .start) (by simp [opened, fired, Launch.initial, launch, ne.symm])) ?_
  refine .cons (fire_step (k := fun _ => .done) (by simp [opened, nextOf, Next.cursor, ne.symm])
    (.inr (.inl rfl)) (flag_accessible _ rfl _ (by simp [setF, Event.accesses]; exact fun _ _ _ _ h _ => h))
    (by simp [opened, fired, Launch.initial, Machine.trace, Occurrence.event?, loadF])
    (by simp [opened, fired, Launch.initial])
    (.store setter flag mode one)) ?_
  refine .cons open_fired ?_
  simp only [good]
  exact .nil _

theorem bad_run (σ : DistState) :
    Run launch (launch.initial σ) (List.replicate 3 (.agent setter) ++ List.replicate 4 (.agent putter))
      (bad σ) := by
  have hit : ((putCellWrites.put σ flag one).cell flag).readAs .nat = some 1 := by
    simp [putCellWrites, one]
  refine .cons (open_step (pc := .start) (by simp [Launch.initial, launch])) ?_
  refine .cons (fire_step (k := fun _ => .done) (by simp [opened, nextOf, Next.cursor, ne.symm])
    (.inr (.inl rfl)) (flag_accessible _ rfl _ (by simp [setF, Event.accesses]; exact fun _ _ _ _ h _ => h))
    (by simp [opened, Launch.initial, Machine.trace, Occurrence.event?]) (by simp [opened, Launch.initial])
    (.store setter flag mode one)) ?_
  refine .cons open_fired ?_
  refine .cons (open_step (pc := .start) (by simp [opened, fired, Launch.initial, launch, ne])) ?_
  refine .cons (fire_step (k := afterLoad) (by simp [opened, fired, nextOf, Next.cursor])
    (.inl rfl) (flag_accessible _ rfl _ (by simp [loadF, Event.accesses]; exact fun _ _ _ _ h _ => h))
    (by simp [opened, fired, Launch.initial, Machine.trace, Occurrence.event?, setF])
    (by simp [opened, fired, Launch.initial])
    (.load putter flag mode)) ?_
  refine .cons open_fired ?_
  refine .cons (fire_step (k := fun _ => .done) (by simp [opened, fired, afterLoad, launch, Launch.initial, hit, nextOf, Next.cursor])
    (.inr (.inr rfl)) (fun k p m hp => by simp [putOf, t, Event.accesses] at hp)
    (by simp [opened, fired, Launch.initial, Machine.trace, Occurrence.event?, setF, loadF])
    (by simp [opened, fired, Launch.initial])
    (.initiate putter (t none) rfl)) ?_
  simp only [bad]
  exact .nil _

/-- Schedule-dependent probe: one schedule completes race-free without any
transfer, another reaches the illegal pending put. The launch is sound and
race-free on every schedule, completes, and is not `Safe`. -/
theorem racyPut (σ : DistState) (unset : (σ.cell flag).readAs .nat ≠ some 1) :
    ¬ Safe launch σ ∧ SoundLaunch launch ∧ DRF launch σ ∧ Completes launch σ ∧
      (∃ sched f, Run launch (launch.initial σ) sched f ∧ Complete f ∧ f.pending = [] ∧
        ∀ x ∈ f.history, ∀ tr, x.event? ≠ some (putter, .initiate tr)) ∧
      (∃ sched f, Run launch (launch.initial σ) sched f ∧ Fault launch f) := by
  have complete : Complete (good σ) := by
    refine ⟨fun a => ?_, by simp [good, opened, fired, Launch.initial]⟩
    have hit : decide ((σ.cell flag).readAs .nat = some 1) = false := by simpa using unset
    by_cases ha : a = putter
    · subst ha; simp [good, opened, fired, afterLoad, hit, nextOf, Next.cursor, ne]
    · by_cases hb : a = setter
      · subst hb; simp [good, opened, fired, nextOf, Next.cursor]
      · simp [good, opened, fired, Launch.initial, launch, ha, hb]
  have fault : Fault launch (bad σ) :=
    .inr ⟨_, List.mem_cons_self .., .inl (complete_inaccessible none putter rfl)⟩
  refine ⟨fun ⟨_, _, ok⟩ => ok _ _ (bad_run σ) fault, sound, drf σ,
    ⟨_, _, good_run σ, complete, drf σ _ _ (good_run σ)⟩,
    ⟨_, _, good_run σ, complete, by simp [good, opened, fired, Launch.initial], ?_⟩,
    ⟨_, _, bad_run σ, fault⟩⟩
  simp [good, opened, fired, Launch.initial, Occurrence.event?, loadF, setF]

end Racy

#axiomsClean BadPut.badPut
#axiomsClean BadPut.badPutBound
#axiomsClean Racy.racyPut

end VeriTile.Tests.FaultPendingAccess
