-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: launch the compiled a2a consumer CTAs and their K11 lanes on both ranks, and prove `SoundLaunch`
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer

/-! Step 2 of the source-level D4 consumer obligations (#187), part 1 (launch):
the compiled consumer CTA, its two K11 lanes and the two producer CTAs' elected
threads on each of the two ranks, in one launch (`launch`), and its unconditional
`SoundLaunch` (`launch_sound`).

- Every agent runs its guarded stage program over `agentProgramLocal`
  (`A2AConsumerLaunch`): the CTA of rank `r` on `runArgs r`, lane `t` on
  `laneArgs r t`; producer `j` of rank `r` on `prodArgs r j`
  (`A2AConsumerProducer`).
- Barrier rosters: the cooperative grid barrier of rank `r` (`rendezvous (2 * r)`)
  has the CTA as its only member, and the `__syncthreads` phase counter of the
  CTA has the two lanes.
- `UInv` is the run invariant behind `nestedPath`, `uniqueThreadPath` and
  `rosters`: every program occurrence is owned by its own agent, nothing is
  pending, and each agent's arrivals on each barrier counter are fixed by its
  stage (`arrOf`). It holds from any initial state.

Scope: `SoundLaunch` only. That every agent's guard holds on every reachable
state (needed by `Completes` and `CanCompleteFromEveryPrefix`), DRF and
`ImplementsAll` are part 2. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
noncomputable section

/-! ### Agents, stages and the launch -/

/-- The stages of every program of the launch. -/
inductive PC
  | cta (s : CPC)
  | lane (i : Nat)
  | prod (s : PPC)

def PC.cta? : PC → Option CPC
  | .cta s => some s
  | _ => none

def PC.lane? : PC → Option Nat
  | .lane i => some i
  | _ => none

/-- The launched agents: the consumer CTA of each rank, its two lanes, and the
elected threads of the two producer CTAs. -/
inductive Who
  | cta (r : Fin 2)
  | lane (r t : Fin 2)
  | prod (r j : Fin 2)
  deriving DecidableEq

def Who.agent : Who → Agent
  | .cta r => ctaAgent r
  | .lane r t => laneAgent r t
  | .prod r j => prodAgent r j

def who? : Agent → Option Who
  | .cta ⟨r, [0]⟩ => if h : r < 2 then some (.cta ⟨r, h⟩) else none
  | .thread ⟨r, [0]⟩ 0 t => if h : r < 2 ∧ t < 2 then some (.lane ⟨r, h.1⟩ ⟨t, h.2⟩) else none
  | .thread ⟨r, [j + 1]⟩ 0 0 => if h : r < 2 ∧ j < 2 then some (.prod ⟨r, h.1⟩ ⟨j, h.2⟩) else none
  | _ => none

theorem who?_agent (w : Who) : who? w.agent = some w := by
  rcases w with ⟨r, hr⟩ | ⟨⟨r, hr⟩, ⟨t, ht⟩⟩ | ⟨⟨r, hr⟩, ⟨j, hj⟩⟩
  · simp [who?, Who.agent, ctaAgent, hr]
  · simp [who?, Who.agent, laneAgent, hr, ht]
  · simp [who?, Who.agent, prodAgent, hr, hj]

theorem eq_of_who? {a : Agent} {w : Who} (h : who? a = some w) : a = w.agent := by
  unfold who? at h
  split at h <;> (try split at h) <;> cases h <;> rfl

theorem Who.agent_inj {w w' : Who} (h : w.agent = w'.agent) : w = w' := by
  have := who?_agent w
  rw [h, who?_agent] at this
  exact (Option.some.inj this).symm

/-- The producer's stage program, on the stages `PC.prod`. -/
def prodPC (keep : Bool) (r j : Fin 2) : Stages PC :=
  localStages (prodArgs r j) (fun p => match p with | .prod s => prodCursor keep r j s | _ => { work := [] })
    (fun p b => match p with | .prod s => prodGuard keep r j s b | _ => False)
    (fun p vs => match p with | .prod s => .prod (prodCont s vs) | _ => p)

/-- `keep` selects the repaired producer: ordinary (`false`) or persistent (`true`). -/
def stagesOf (keep : Bool) : Who → Stages PC
  | .cta r => (ctaStages r).embed PC.cta PC.cta?
  | .lane r t => (laneStages r t).embed PC.lane PC.lane?
  | .prod r j => prodPC keep r j

def grpOf (keep : Bool) : Who → PC → Option (Emission × List Emission)
  | .cta r => fun p => (PC.cta? p).bind (cpcGroup r)
  | .lane r t => fun p => (PC.lane? p).bind (laneGroup r t)
  | .prod r j => fun p => match p with | .prod s => prodGroup keep r j s | _ => none

def startOf : Who → PC
  | .cta _ => .cta .start
  | .lane _ _ => .lane 0
  | .prod _ _ => .prod .start

theorem stagesOf_good (keep : Bool) (w : Who) : (stagesOf keep w).Good (grpOf keep w) := by
  cases w with
  | cta r => exact ((ctaStages_exact r).embed PC.cta PC.cta?).good (c := ⟨r, [0]⟩) rfl
  | lane r t => exact ((laneStages_exact r t).embed PC.lane PC.lane?).good (c := ⟨r, [0]⟩) rfl
  | prod r j =>
    refine localStages_good (c := ⟨r, [j + 1]⟩) rfl (prodArgs_byteRange r j) (fun p => ?_)
      (fun p b g => ?_) (fun p b g => ?_) (fun p b g => ?_)
    · cases p with
      | prod s => exact prodGuard_memFree keep r j s
      | _ => exact fun _ _ g => g
    all_goals cases p with
      | prod s => first
        | exact (prod_facts keep r j s b g).1
        | exact (prod_facts keep r j s b g).2.1
        | exact (prod_facts keep r j s b g).2.2
      | _ => exact g.elim

def idle (a : Agent) : AgentProgram PC where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- The grid barrier of rank `r` has its CTA; the `__syncthreads` counter of that CTA has its two lanes. -/
def roster : Counter → Option (List Agent)
  | .rendezvous 0 => some [ctaAgent 0]
  | .rendezvous 2 => some [ctaAgent 1]
  | .phase ⟨0, [0]⟩ 0 => some [laneAgent 0 0, laneAgent 0 1]
  | .phase ⟨1, [0]⟩ 0 => some [laneAgent 1 0, laneAgent 1 1]
  | _ => none

/-- The consumer launch: both ranks' CTAs and lanes, each on its compiled program. -/
def launch (keep : Bool) (w : CellWrites) : Launch PC where
  program a := match who? a with
    | some x => (stagesOf keep x).program
    | none => idle a
  start a := (who? a).map startOf
  symm := (consumerArgs 0).symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := roster
  cells := w

theorem launch_program (keep : Bool) (w : CellWrites) (x : Who) : (launch keep w).program x.agent = (stagesOf keep x).program := by
  show (match who? x.agent with | some x => (stagesOf keep x).program | none => idle x.agent) = _
  rw [who?_agent]

theorem launch_initialCount (keep : Bool) (w : CellWrites) {c : Counter} (hc : c.IsBarrier) :
    (launch keep w).initialCount c = 0 := by
  cases c <;> rfl

/-! ### Barrier arrivals by stage -/

def ctaArr (r : Nat) (s : CPC) (c : Counter) : Nat :=
  if c = .rendezvous (2 * r) ∧ s ≠ .start ∧ s ≠ .afterReady then 1 else 0

def laneArr (r : Nat) (i : Nat) (c : Counter) : Nat :=
  if c = .phase ⟨r, [0]⟩ 0 ∧ 4 ≤ i then 1 else 0

/-- The arrivals of agent `w` on barrier counter `c` before its stage `p` runs. -/
def arrOf : Who → PC → Counter → Nat
  | .cta r, p => match PC.cta? p with | some s => ctaArr r s | none => fun _ => 0
  | .lane r _, p => match PC.lane? p with | some i => laneArr r i | none => fun _ => 0
  | .prod _ _, _ => fun _ => 0

/-- The barrier obligations of one event issued by `a` when `a` has made `arr c`
arrivals at each barrier counter `c`: as `RosterDiscipline` asks, with at most one
arrival per counter. -/
def EventOk (a : Agent) (arr : Counter → Nat) (e : Event) : Prop :=
  ∀ c, c.IsBarrier →
    (∀ b, e.bump? = some b → b.counter = c →
      ∃ members m, roster c = some members ∧ members.Nodup ∧ a ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧ arr c = 0) ∧
    (∀ cmp n m members, e = .wait c cmp n m → roster c = some members →
      a ∈ members ∧ cmp = .ge ∧ 0 < arr c ∧ n = arr c * members.length)

theorem eventOk_plain {a : Agent} {arr : Counter → Nat} {e : Event}
    (hb : ∀ b, e.bump? = some b → ¬ b.counter.IsBarrier)
    (hw : ∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier) : EventOk a arr e := by
  intro c hc
  refine ⟨fun b hb' hbc => (hb b hb' (hbc ▸ hc)).elim, fun cmp n m _ he _ => (hw c cmp n m he hc).elim⟩

theorem eventOk_arrive {a : Agent} {arr : Counter → Nat} {c : Counter} {m : Mode} {members : List Agent}
    (hr : roster c = some members) (hnd : members.Nodup) (hmem : a ∈ members) (h0 : arr c = 0) :
    EventOk a arr (.bump ⟨c, .add, 1, m⟩) := by
  intro c' _
  refine ⟨fun b hb hbc => ?_, fun _ _ _ _ he _ => by cases he⟩
  simp only [Event.bump?, Option.some.injEq] at hb
  subst hb; subst hbc
  exact ⟨members, m, hr, hnd, hmem, rfl, h0⟩

theorem eventOk_waitB {a : Agent} {arr : Counter → Nat} {c : Counter} {n : Nat} {m : Mode}
    {members : List Agent} (hr : roster c = some members) (hmem : a ∈ members) (hpos : 0 < arr c)
    (hn : n = arr c * members.length) : EventOk a arr (.wait c .ge n m) := by
  intro c' _
  refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp n' m' members' he hr' => ?_⟩
  cases he
  rw [hr] at hr'; cases hr'
  exact ⟨hmem, rfl, hpos, hn⟩

/-- One emitted group of agent `a`, with its arrivals `arr` before and `arr'` after. -/
structure GroupOk (a : Agent) (arr arr' : Counter → Nat) (h : Emission) (tl : List Emission) : Prop where
  actor : ∀ e ∈ h :: tl, e.actor = a
  noInit : ∀ e ∈ h :: tl, ∀ tr, e.event ≠ .initiate tr
  cas : CASGroup h tl
  ok : ∀ e ∈ h :: tl, EventOk a arr e.event
  shape : tl = [] ∨ ∀ e ∈ h :: tl, ∀ c, c.IsBarrier → e.event.bump?.map Bump.counter ≠ some c
  step : ∀ c, c.IsBarrier →
    arr' c = arr c + (h :: tl).countP (fun e => decide (e.event.bump?.map Bump.counter = some c))

theorem GroupOk.single {a : Agent} {arr arr' : Counter → Nat} {e : Event} {v : AccessValue}
    (ok : EventOk a arr e) (ni : ∀ tr, e ≠ .initiate tr)
    (step : ∀ c, c.IsBarrier → arr' c = arr c + if e.bump?.map Bump.counter = some c then 1 else 0) :
    GroupOk a arr arr' ⟨a, e, v⟩ [] where
  actor := by simp
  noInit := by simpa using ni
  cas := .inl rfl
  ok := by simpa using ok
  shape := .inl rfl
  step c hc := by rw [step c hc]; simp [List.countP_cons]

theorem plain_step {arr : Counter → Nat} {e : Event} (hb : ∀ b, e.bump? = some b → ¬ b.counter.IsBarrier) :
    ∀ c, c.IsBarrier → arr c = arr c + if e.bump?.map Bump.counter = some c then 1 else 0 := by
  intro c hc
  cases h : e.bump? with
  | none => simp
  | some b =>
    have : b.counter ≠ c := fun hbc => hb b h (hbc ▸ hc)
    simp [this]

theorem word_not_barrier (p : Addr) : ¬ (Counter.word p).IsBarrier := id

/-- A K11 CAS group: a wait on a word, then a set of the same word. -/
theorem GroupOk.casWord {a : Agent} {arr arr' : Counter → Nat} {p : Addr} {ex nx : Nat} {sc : Scope}
    {ro wo : MemOrder} (hro : ro.releases = Bool.false) (hwo : wo.acquires = Bool.false)
    (step : ∀ c, c.IsBarrier → arr' c = arr c) :
    GroupOk a arr arr' ⟨a, .wait (.word p) .eq ex (.atomic sc ro), .noValue⟩
      [⟨a, .bump ⟨.word p, .set, nx, .atomic sc wo⟩, .noValue⟩] where
  actor := by simp
  noInit := by simp
  cas := .inr ⟨a, p, ex, nx, sc, ro, wo, rfl, rfl, hro, hwo⟩
  ok := by
    intro e he
    simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl
    · exact eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he; exact id)
    · exact eventOk_plain (by intro b hb; simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact id)
        (by intro c cmp n m he; cases he)
  shape := by
    refine .inr fun e he c hc => ?_
    simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl
    · simp [Event.bump?]
    · intro h
      simp only [Event.bump?, Option.map, Option.some.injEq] at h
      subst h; exact hc
  step c hc := by
    have hne : Counter.word p ≠ c := by rintro rfl; exact hc
    rw [step c hc]
    simp [Event.bump?, hne]

theorem cta_groupOk (r : Fin 2) (s : CPC) {h : Emission} {tl : List Emission}
    (hg : cpcGroup r s = some (h, tl)) (vs : List (Option MemCell)) :
    GroupOk (ctaAgent r) (ctaArr r s) (ctaArr r (cpcCont s vs)) h tl := by
  cases s <;> simp only [cpcGroup, oneEvent, Option.some.injEq, Prod.mk.injEq, reduceCtorEq] at hg <;>
    obtain ⟨rfl, rfl⟩ := hg
  · -- chunk-ready wait on a word
    refine GroupOk.single (eventOk_plain (by simp [readyWait, Event.bump?]) ?_) (by simp [readyWait]) ?_
    · intro c cmp n m he; cases he; exact id
    · intro c hc
      simp [ctaArr, readyWait, Event.bump?, cpcCont]
  · -- grid-barrier arrival
    refine GroupOk.single (eventOk_arrive (members := [ctaAgent r]) ?_ (by simp) (by simp) ?_)
      (by simp) ?_
    · fin_cases r <;> rfl
    · simp [ctaArr]
    · intro c hc
      by_cases hc' : c = .rendezvous (2 * r)
      · subst hc'; simp [ctaArr, cpcCont, Event.bump?]
      · simp [ctaArr, cpcCont, Event.bump?, hc', Ne.symm hc']
  · -- grid-barrier wait
    refine GroupOk.single (eventOk_waitB (members := [ctaAgent r]) ?_ (by simp) ?_ ?_) (by simp) ?_
    · fin_cases r <;> rfl
    · simp [ctaArr]
    · simp [ctaArr]
    · intro c hc
      by_cases hc' : c = .rendezvous (2 * r)
      · subst hc'; simp [ctaArr, cpcCont, Event.bump?]
      · simp [ctaArr, cpcCont, Event.bump?, hc']
  · -- handoff entry (a word)
    refine GroupOk.single (eventOk_plain ?_ (by simp [ctaEntry])) (by simp [ctaEntry]) ?_
    · intro b hb; simp only [ctaEntry, Event.bump?, Option.some.injEq] at hb; subst hb; exact id
    · intro c hc
      have hne : Counter.word (perCta.entry ⟨r, [0]⟩) ≠ c := fun h => (h ▸ hc : (Counter.word _).IsBarrier)
      by_cases hc' : c = .rendezvous (2 * r)
      · subst hc'; simp [ctaArr, cpcCont, ctaEntry, Event.bump?]
      · simp [ctaArr, cpcCont, ctaEntry, Event.bump?, hc', hne]
  · -- handoff exit (a word)
    refine GroupOk.single (eventOk_plain (by simp [ctaExit, Event.bump?]) ?_) (by simp [ctaExit]) ?_
    · intro c cmp n m he; cases he; exact id
    · intro c hc
      by_cases hc' : c = .rendezvous (2 * r)
      · subst hc'; simp [ctaArr, cpcCont, ctaExit, Event.bump?]
      · simp [ctaArr, cpcCont, ctaExit, Event.bump?, hc']

theorem lane_groupOk (r t : Fin 2) (i : Nat) {h : Emission} {tl : List Emission}
    (hg : laneGroup r t i = some (h, tl)) :
    GroupOk (laneAgent r t) (laneArr r i) (laneArr r (i + 1)) h tl := by
  have hi : i < 6 := by
    by_contra hi
    have : (k11Groups r t)[i]? = none := List.getElem?_eq_none (by simp [k11Groups]; omega)
    simp [laneGroup, this] at hg
  interval_cases i <;> simp [laneGroup, k11Groups] at hg <;> obtain ⟨rfl, rfl⟩ := hg
  · -- handoff entry wait (a word)
    refine GroupOk.single (eventOk_plain (by simp [threadEntry, Event.bump?]) ?_) (by simp [threadEntry]) ?_
    · intro c cmp n m he; cases he; exact id
    · intro c hc; simp [laneArr, threadEntry, Event.bump?]
  · -- CAS on the peer's word: wait for 0, set 1
    exact GroupOk.casWord rfl rfl (fun c _ => by simp [laneArr])
  · -- CAS on its own word: wait for 1, reset to 0
    exact GroupOk.casWord rfl rfl (fun c _ => by simp [laneArr])
  · -- `__syncthreads` arrival
    refine GroupOk.single (eventOk_arrive (members := [laneAgent r 0, laneAgent r 1]) ?_ ?_ ?_ ?_)
      (by simp) ?_
    · fin_cases r <;> rfl
    · simp [laneAgent]
    · fin_cases t <;> simp
    · simp [laneArr]
    · intro c hc
      by_cases hc' : c = .phase ⟨r, [0]⟩ 0
      · subst hc'; simp [laneArr, Event.bump?]
      · simp [laneArr, Event.bump?, hc', Ne.symm hc']
  · -- `__syncthreads` wait for both lanes
    refine GroupOk.single (eventOk_waitB (members := [laneAgent r 0, laneAgent r 1]) ?_ ?_ ?_ ?_)
      (by simp) ?_
    · fin_cases r <;> rfl
    · fin_cases t <;> simp
    · simp [laneArr]
    · simp [laneArr]
    · intro c hc; simp [laneArr, Event.bump?]
  · -- handoff exit (a word)
    refine GroupOk.single (eventOk_plain ?_ (by simp [threadExit])) (by simp [threadExit]) ?_
    · intro b hb; simp only [threadExit, Event.bump?, Option.some.injEq] at hb; subst hb; exact id
    · intro c hc
      have hne : Counter.word (perCta.exit ⟨r, [0]⟩) ≠ c := fun h => (h ▸ hc : (Counter.word _).IsBarrier)
      by_cases hc' : c = .phase ⟨r, [0]⟩ 0
      · subst hc'; simp [laneArr, threadExit, Event.bump?]
      · simp [laneArr, threadExit, Event.bump?, hc', hne]

/-- A producer group: one access, no barrier. -/
theorem groupOk_access {a : Agent} {arr : Counter → Nat} {h : Emission} {tl : List Emission}
    {k : AccessKind} {p : Addr} {m : Mode}
    (hh : (some (h, tl)).map (fun x : Emission × List Emission => (x.1.actor, x.1.event, x.2)) =
      some (a, Event.access k p m, [])) : GroupOk a arr arr h tl := by
  simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at hh
  obtain ⟨ha, he, rfl⟩ := hh
  obtain ⟨a', e', v'⟩ := h
  simp only at ha he
  subst ha; subst he
  exact GroupOk.single (eventOk_plain (by simp [Event.bump?]) (by intro c cmp n m he; cases he))
    (by intro tr h; cases h) (fun c _ => by simp [Event.bump?])

theorem groupOf_ok (keep : Bool) (w : Who) (p : PC) {h : Emission} {tl : List Emission} (hg : grpOf keep w p = some (h, tl))
    (vs : List (Option MemCell)) :
    GroupOk w.agent (arrOf w p) (arrOf w ((stagesOf keep w).cont p vs)) h tl := by
  cases w with
  | cta r =>
    cases p with
    | cta s => exact cta_groupOk r s hg vs
    | _ => cases hg
  | lane r t =>
    cases p with
    | cta _ => cases hg
    | lane i => exact lane_groupOk r t i hg
    | prod _ => cases hg
  | prod r j =>
    cases p with
    | prod s =>
      have hg' : prodGroup keep r j s = some (h, tl) := hg
      have G := prod_groups keep r j
      cases s with
      | start => rw [hg'] at G; exact groupOk_access G.1
      | rmw last =>
        cases last
        · rw [hg'] at G; cases G.2.2.1
        · rw [hg'] at G; exact groupOk_access G.2.1
      | ready => rw [hg'] at G; cases G.2.2.2.1
      | stuck => rw [hg'] at G; cases G.2.2.2.2
    | _ => cases hg


/-! ### The run invariant -/

theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem fireGroup_eq {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {es : List Emission}
    {vs : List (Option MemCell)} (fg : FireGroup l a m es final vs) :
    (∀ e ∈ es, ∀ tr, e.event ≠ .initiate tr) →
      final.history = m.history ++ es.map (Occurrence.issued a) ∧ final.pending = m.pending := by
  induction fg with
  | nil => intro _; simp
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    intro ni
    obtain ⟨h1, h2⟩ := ih (fun e he => ni e (List.mem_cons_of_mem _ he))
    have hp : pending = s.pending := by
      cases fire with
      | initiate _ t _ => exact absurd rfl (ni _ (List.mem_cons_self ..) t)
      | _ => rfl
    exact ⟨by rw [h1]; simp, by rw [h2, hp]⟩

theorem trace_issued (h : List Occurrence) (a : Agent) (es : List Emission) :
    (h ++ es.map (Occurrence.issued a)).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ es.map (fun e => (e.actor, e.event)) := by
  induction es generalizing h with
  | nil => simp
  | cons e es ih =>
    rw [show h ++ (e :: es).map (Occurrence.issued a) = (h ++ [Occurrence.issued a e]) ++ es.map (Occurrence.issued a) by simp, ih]
    simp [Occurrence.event?]

theorem arrivals_group (tr : Trace) (a who : Agent) (c : Counter) (es : List Emission)
    (hact : ∀ e ∈ es, e.actor = a) :
    Trace.arrivals (tr ++ es.map (fun e => (e.actor, e.event))) who c =
      Trace.arrivals tr who c +
        if who = a then es.countP (fun e => decide (e.event.bump?.map Bump.counter = some c)) else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_map]
  congr 1
  split
  · subst_vars
    apply List.countP_congr
    intro e he
    simp [hact e he]
  · rw [List.countP_eq_zero]
    intro e he
    simp only [Function.comp, decide_eq_true_eq, not_and]
    intro h; exact absurd (h.symm.trans (hact e he)) (by assumption)

private theorem rosterDiscipline_append_one {P : Type} {l : Launch P} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post with
  | nil =>
    have hpre : tr = pre := List.append_inj_left' heq (by simp)
    have hsuf : [e] = [x] := List.append_inj_right' heq (by simp)
    have hxe : e = x := List.cons.inj hsuf |>.1
    subst hpre; subst hxe
    exact hnew c hc
  | cons y ys =>
    have hpre : pre ++ x :: (y :: ys).dropLast = tr := by
      have hdl := congrArg List.dropLast heq
      simp only [List.dropLast_append_of_ne_nil (by simp : [e] ≠ []), List.dropLast_singleton,
        List.append_nil, List.dropLast_append_of_ne_nil (by simp : x :: y :: ys ≠ []),
        List.dropLast_cons_of_ne_nil (by simp : y :: ys ≠ [])] at hdl
      exact hdl.symm
    exact hprev pre x (y :: ys).dropLast hpre.symm c hc

theorem roster_event {keep : Bool} {w : CellWrites} {tr : Trace} {a : Agent} {arr : Counter → Nat} {ev : Event}
    (hprev : RosterDiscipline (launch keep w) tr) (harr : ∀ c, c.IsBarrier → Trace.arrivals tr a c = arr c)
    (hok : EventOk a arr ev) : RosterDiscipline (launch keep w) (tr ++ [(a, ev)]) := by
  apply rosterDiscipline_append_one hprev
  intro c hc
  constructor
  · intro b hb hbc
    obtain ⟨members, m, hr, hnd, hmem, hbeq, h0⟩ := (hok c hc).1 b hb hbc
    exact ⟨members, m, hr, hnd, launch_initialCount keep w hc, hmem, hbeq, .inl (by rw [harr c hc, h0])⟩
  · intro cmp n m members he hr
    obtain ⟨hmem, hcmp, hpos, hn⟩ := (hok c hc).2 cmp n m members he hr
    exact ⟨hmem, hcmp, by rw [harr c hc]; exact hpos, by rw [harr c hc]; exact hn⟩

theorem roster_group {keep : Bool} {w : CellWrites} {a : Agent} {arr : Counter → Nat} :
    ∀ (es : List Emission) (tr : Trace), RosterDiscipline (launch keep w) tr →
      (∀ c, c.IsBarrier → Trace.arrivals tr a c = arr c) →
      (∀ e ∈ es, e.actor = a) → (∀ e ∈ es, EventOk a arr e.event) →
      (es.length ≤ 1 ∨ ∀ e ∈ es, ∀ c, c.IsBarrier → e.event.bump?.map Bump.counter ≠ some c) →
      RosterDiscipline (launch keep w) (tr ++ es.map (fun e => (e.actor, e.event)))
  | [], tr, hprev, _, _, _, _ => by simpa using hprev
  | e :: rest, tr, hprev, harr, hact, hok, hshape => by
    have h1 : RosterDiscipline (launch keep w) (tr ++ [(e.actor, e.event)]) := by
      rw [hact e (List.mem_cons_self ..)]
      exact roster_event hprev harr (hok e (List.mem_cons_self ..))
    rw [show tr ++ (e :: rest).map (fun e => (e.actor, e.event)) =
      (tr ++ [(e.actor, e.event)]) ++ rest.map (fun e => (e.actor, e.event)) by simp]
    cases rest with
    | nil => simpa using h1
    | cons e' rest' =>
      have hnb : ∀ x ∈ e :: e' :: rest', ∀ c, c.IsBarrier → x.event.bump?.map Bump.counter ≠ some c := by
        rcases hshape with h | h
        · simp at h
        · exact h
      refine roster_group (e' :: rest') _ h1 ?_ (fun x hx => hact x (List.mem_cons_of_mem _ hx))
        (fun x hx => hok x (List.mem_cons_of_mem _ hx)) (.inr fun x hx => hnb x (List.mem_cons_of_mem _ hx))
      intro c hc
      have := arrivals_group tr e.actor a c [e] (by simp)
      simp only [List.map_cons, List.map_nil] at this
      have hz := hnb e (List.mem_cons_self ..) c hc
      rw [this, harr c hc]
      simp only [List.countP_cons, List.countP_nil, hz, decide_false, Bool.false_eq_true, if_false,
        Nat.add_zero, ite_self]

theorem trace_segment (s : Config PC) (mem : DistState) (a : Agent) (r w : Set Addr)
    (pc : Agent → Option (Cursor PC)) :
    ({ s with mem := mem, history := s.history ++ [.segment a r w], pc := pc } : Config PC).trace = s.trace := by
  simp [Machine.trace, Occurrence.event?]

theorem trace_fire (final : Machine) (pc : Agent → Option (Cursor PC)) :
    ({ final with pc := pc } : Config PC).trace = final.trace := rfl

/-- The run invariant: program occurrences are owned by their agent, only launched
agents run, nothing is pending, the rosters hold, and each agent's barrier arrivals
are those of its stage. -/
def UInv (keep : Bool) (w : CellWrites) (s : Config PC) : Prop :=
  (∀ x ∈ s.history, ∃ a, x.program? = some a ∧ x.owner = a) ∧
  (∀ a, s.pc a ≠ none → ∃ x : Who, a = x.agent) ∧
  s.pending = [] ∧
  RosterDiscipline (launch keep w) s.trace ∧
  ∀ x : Who, match s.pc x.agent with
    | none => True
    | some (.ready p) => ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c
    | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c

theorem arrOf_start (x : Who) (c : Counter) : arrOf x (startOf x) c = 0 := by
  cases x <;> simp [arrOf, startOf, PC.cta?, PC.lane?, ctaArr, laneArr]

theorem uinv_init (keep : Bool) (w : CellWrites) (init : DistState) : UInv keep w ((launch keep w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, rfl, ?_, fun x => ?_⟩
  · simp only [Launch.initial, launch, ne_eq, Option.map_eq_none_iff] at ha
    cases h : who? a with
    | none => simp [h] at ha
    | some x => exact ⟨x, eq_of_who? h⟩
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h
  · simp only [Launch.initial, launch, who?_agent, Option.map_some]
    intro c _
    simp [Trace.arrivals, Machine.trace, arrOf_start]

theorem uinv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hi : UInv keep w s)
    (st : step (launch keep w) s ch u) : UInv keep w u := by
  obtain ⟨hhist, hdom, hpend, hrost, harr⟩ := hi
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hE := stagesOf_good keep x
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      by_contra g
      rw [launch_program, (Stages.Exact.not_guard g).1] at success
      cases success
    have hnx : ((launch keep w).program x.agent).next p s.mem = fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact hE.next p s.mem g
    have hcur : ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    refine ⟨?_, ?_, hpend, ?_, ?_⟩
    · intro y hy
      simp only [List.mem_append, List.mem_singleton] at hy
      rcases hy with hy | rfl
      · exact hhist y hy
      · exact ⟨x.agent, rfl, rfl⟩
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · dsimp only at hb; rw [Function.update_of_ne hba] at hb; exact hdom b hb
    · rw [trace_segment]; exact hrost
    · intro y
      rw [trace_segment]
      by_cases hyx : y = x
      · subst hyx
        dsimp only; rw [Function.update_self, hnx]
        cases hg : grpOf keep y p with
        | none => simp [fixedNext, Next.cursor]
        | some ht =>
          obtain ⟨h, t⟩ := ht
          simp only [fixedNext, Next.cursor]
          exact ⟨p, hg, rfl, hcur⟩
      · dsimp only; rw [Function.update_of_ne (fun h => hyx (Who.agent_inj h))]
        exact harr y
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, hcnt⟩ := hcur
    have gok := groupOf_ok keep x p hg vs
    obtain ⟨hh, hp⟩ := fireGroup_eq events gok.noInit
    have htr : final.trace = s.trace ++ (h :: t).map (fun e => (e.actor, e.event)) := by
      simp only [Machine.trace, hh]
      exact trace_issued _ _ _
    refine ⟨?_, ?_, hp.trans hpend, ?_, ?_⟩
    · intro y hy
      change y ∈ final.history at hy
      rw [hh] at hy
      simp only [List.mem_append, List.mem_map] at hy
      rcases hy with hy | ⟨e, he, rfl⟩
      · exact hhist y hy
      · exact ⟨x.agent, rfl, gok.actor e he⟩
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · change Function.update s.pc x.agent _ b ≠ none at hb
        rw [Function.update_of_ne hba] at hb; exact hdom b hb
    · rw [trace_fire, htr]
      refine roster_group (h :: t) s.trace hrost hcnt gok.actor gok.ok ?_
      rcases gok.shape with h0 | h0
      · subst h0; exact .inl (by simp)
      · exact .inr h0
    · intro y
      rw [trace_fire, htr]
      by_cases hyx : y = x
      · subst hyx
        dsimp only; rw [Function.update_self]
        intro c hc
        rw [arrivals_group _ _ _ _ _ gok.actor, if_pos rfl, hcnt c hc, gok.step c hc]
      · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
        dsimp only; rw [Function.update_of_ne hne]
        have hy := harr y
        revert hy
        rcases s.pc y.agent with _ | _ | ⟨h', t', k'⟩
        · simp
        · intro hy c hc; rw [arrivals_group _ _ _ _ _ gok.actor, if_neg hne, Nat.add_zero]; exact hy c hc
        · rintro ⟨p', hg', hk', hy⟩
          refine ⟨p', hg', hk', fun c hc => ?_⟩
          rw [arrivals_group _ _ _ _ _ gok.actor, if_neg hne, Nat.add_zero]; exact hy c hc
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

theorem uinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : UInv keep w f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → UInv keep w f := by
    intro s sched f run
    induction run with
    | nil => exact id
    | cons st _ ih => exact fun hs => ih (uinv_step hs st)
  exact key _ _ _ run (uinv_init keep w init)

/-! ### `SoundLaunch` -/

theorem launch_program_cases (keep : Bool) (w : CellWrites) (a : Agent) :
    (∃ x, who? a = some x ∧ (launch keep w).program a = (stagesOf keep x).program) ∨
      (launch keep w).program a = idle a := by
  cases h : who? a with
  | none => exact .inr (by show (match who? a with | some x => _ | none => idle a) = _; rw [h])
  | some x => exact .inl ⟨x, rfl, by rw [eq_of_who? h, launch_program]⟩

/-- The launch of both ranks' consumer CTAs, K11 lanes and producers is sound from any initial state. -/
theorem launch_sound (keep : Bool) (w : CellWrites) : SoundLaunch (launch keep w) where
  localNext a := by
    rcases launch_program_cases keep w a with ⟨x, _, hp⟩ | hp <;> rw [hp]
    · exact (stagesOf_good keep x).nextLocal
    · intro _ _ _ _ _; rfl
  footprints a pc := by
    rcases launch_program_cases keep w a with ⟨x, _, hp⟩ | hp <;> rw [hp]
    · exact (stagesOf_good keep x).footprints pc
    · exact emptySegment_footprintSound a
  pidLength a c hs hc := by
    have : (who? a).isSome := by simpa [launch] using hs
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp this
    rw [eq_of_who? hx] at hc
    cases x <;> (simp only [Who.agent, ctaAgent, laneAgent, prodAgent, Agent.cta?, Option.some.injEq] at hc; subst hc; rfl)
  groups a pc σ h t k hn := by
    rcases launch_program_cases keep w a with ⟨x, hx, hp⟩ | hp <;> rw [hp] at hn
    · obtain ⟨hg, _⟩ := (stagesOf_good keep x).next_emit hn
      have gok := groupOf_ok keep x pc hg []
      refine ⟨gok.cas, fun e he => ?_⟩
      rw [gok.actor e he, eq_of_who? hx]
      exact within_refl _
    · cases hn
  nestedPath s sched f run x hx y hy a hxa hya := by
    obtain ⟨b, hb, hob⟩ := (uinv_run run).1 x hx
    obtain ⟨b', hb', hob'⟩ := (uinv_run run).1 y hy
    rw [hxa] at hb; rw [hya] at hb'
    cases hb; cases hb'
    rw [hob, hob']
    exact .inl (within_refl _)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hxa hyb := by
    obtain ⟨a', ha', hoa⟩ := (uinv_run run).1 x hx
    obtain ⟨b', hb', hob⟩ := (uinv_run run).1 y hy
    rw [hxa] at ha'; rw [hyb] at hb'
    cases ha'; cases hb'
    rw [← hoa, ← hob, hox, hoy]
  rosters s sched f run := (uinv_run run).2.2.2.1

#axiomsClean stagesOf_good
#axiomsClean groupOf_ok
#axiomsClean launch_sound
#print_trust_assumptions launch_sound

/-- Non-vacuous instance: the launch starts the consumer agents and the producers. -/
example (keep : Bool) (w : CellWrites) : (launch keep w).start (ctaAgent 1) = some (.cta .start) ∧
    (launch keep w).start (laneAgent 0 1) = some (.lane 0) ∧
    (launch keep w).start (prodAgent 1 1) = some (.prod .start) := ⟨rfl, rfl, rfl⟩

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerSound
