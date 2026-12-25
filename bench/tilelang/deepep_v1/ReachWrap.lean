import VeriTile.TileLang.Scale.UniformCells
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! # #2597: the reachable-state wrapper of a launch, for any launch (owner list 81 item 14, (d))

UNSIGNED, CANDIDATE, NO CLAIM. Owner list 81 item 14 chose option (d) for the `footprints` and
`groups` fields of `SoundLaunch`: a wrapper launch plus a simulation, with no change to a signed
definition (`SoundLaunch` and `Launch` are untouched). This module states the construction of the
#2597 K24 rounds 14 and 16 (`k24WrapLaunch`) once, for every launch `L`, so that each DeepEP
kernel (K23, K27, ...) needs to prove only its own facts at reachable program states.

- `PCReach`, `OccReach`, `RunReach`, `run_reach`, `pcReach_started`: the program states an agent
  reaches from its start; every program state and every occurrence of a run comes from them.
- `OwnActor L` (every member of a reachable group of agent `a` has actor `a`), `program_owner`,
  `nestedPath_of_ownActor`, `uniqueThreadPath_of_ownActor`: the `nestedPath` and
  `uniqueThreadPath` facts of `L` from `OwnActor L`.
- `RPC L`, `wrapLaunch L`: `L` over reachable program states. A segment of a state that another
  agent holds never runs; a group's continuation carries the reachability proof when its values
  come from a firing of the group in `L`, and otherwise stays at the state before.
- Forward simulation (`wrap_step_sim`, `wrap_run_sim`, `wrap_initial_rel`): every wrapper run
  is a run of `L` with the same schedule and machine, and related program states.
- Reverse simulation (`wrap_step_rev`, `wrap_run_rev`, `wrap_run_rev_initial`, under the
  ownership invariant `Own`): every run of `L` is a wrapper run with the same schedule.
- Field transfers: `wrap_footprints` and `wrap_groups` need the field of `L` only at reachable
  states; `wrap_localNext`, `wrap_pidLength`, `wrap_nestedPath`, `wrap_uniqueThreadPath` and
  `wrap_rosters` take the field of `L`; `wrap_soundLaunch` assembles them, and
  `wrap_soundLaunch_ownActor` replaces `nestedPath`, `uniqueThreadPath` and the actor half of
  `groups` by `OwnActor L`.
- The judgments: `wrap_drf`, `wrap_not_fault`, `wrap_completes`, `wrap_implementsAll` (and its
  memory form `wrap_implementsAll_mem`) from those of `L`, through the two simulations.

Nothing here mentions a kernel, a ledger row or a signed statement.
-/

namespace VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Dist

section Reach
variable {P : Type}

/-- The program states agent `a` reaches from its start: under any memory for a segment, and
with the values of a group that fires. -/
inductive PCReach (l : Launch P) (a : Agent) : VeriTile.Dist.Cursor P → Prop
  | start {pc : P} : l.start a = some pc → PCReach l a (.ready pc)
  | next {pc : P} {σ : DistState} {c : VeriTile.Dist.Cursor P} : PCReach l a (.ready pc) →
      ((l.program a).next pc σ).cursor = some c → PCReach l a c
  | fire {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → P} {s : Machine}
      {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} : PCReach l a (.waiting h t k) →
      FireGroup l a s (h :: t) final vs → PCReach l a (.ready (k vs))

/-- A group appends one issued occurrence per member. -/
theorem fireGroup_history {l : Launch P} {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    final.history = s.history ++ es.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

/-- The occurrences a run's own programs leave: a segment of a reachable ready state, or a member
of a reachable group. -/
def OccReach (l : Launch P) : Occurrence → Prop
  | .segment a rd wr => ∃ pc m m', PCReach l a (.ready pc) ∧
      ((l.program a).segment pc).run m = some m' ∧
      rd = ((l.program a).segment pc).reads m ∧ wr = ((l.program a).segment pc).writes m
  | .issued a x => ∃ h t k, PCReach l a (.waiting h t k) ∧ x ∈ h :: t
  | .delivered .. => True

/-- The invariant of a run: program states are reachable and occurrences come from them. -/
def RunReach (l : Launch P) (s : Config P) : Prop :=
  (∀ a c, s.pc a = some c → PCReach l a c) ∧ ∀ o ∈ s.history, OccReach l o

theorem runReach_initial (l : Launch P) (σ : DistState) : RunReach l (l.initial σ) := by
  refine ⟨fun a c h => ?_, fun o ho => by simp [Launch.initial] at ho⟩
  simp only [Launch.initial, Option.map_eq_some_iff] at h
  obtain ⟨pc, hpc, rfl⟩ := h
  exact .start hpc

theorem runReach_step {l : Launch P} {s t : Config P} {c : Choice} (hs : RunReach l s)
    (st : step l s c t) : RunReach l t := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    refine ⟨fun b c' hb => ?_, fun o ho => ?_⟩
    · by_cases hab : b = a
      · subst hab
        simp only [Function.update_self] at hb
        exact .next (hs.1 _ _ atPC) hb
      · simp only [Function.update_of_ne hab] at hb
        exact hs.1 _ _ hb
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hs.2 _ ho
      · subst code
        exact ⟨pc, s.mem, mem, hs.1 _ _ atPC, success, rfl, rfl⟩
  | fire atPC owned events =>
    rename_i a h t' k final values
    have hh := fireGroup_history events
    refine ⟨fun b c' hb => ?_, fun o ho => ?_⟩
    · by_cases hab : b = a
      · subst hab
        simp only [Function.update_self, Option.some.injEq] at hb
        subst hb
        exact .fire (hs.1 _ _ atPC) events
      · simp only [Function.update_of_ne hab] at hb
        exact hs.1 _ _ hb
    · simp only [hh, List.mem_append, List.mem_map] at ho
      rcases ho with ho | ⟨x, hx, rfl⟩
      · exact hs.2 _ ho
      · exact ⟨h, t', k, hs.1 _ _ atPC, hx⟩
  | deliver outstanding bound counter ordered disjointSignal access free =>
    refine ⟨hs.1, fun o ho => ?_⟩
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact hs.2 _ ho
    · exact True.intro

/-- **Run reachability.** Every program state and every occurrence of a run from the start comes
from the agents' own reachable program states. -/
theorem run_reach {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : RunReach l f := by
  suffices ∀ s, RunReach l s → ∀ {sched f}, Run l s sched f → RunReach l f from
    this _ (runReach_initial l σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (runReach_step hs st)

theorem pcReach_started {P : Type} {l : Launch P} {a : Agent} {c : VeriTile.Dist.Cursor P}
    (h : PCReach l a c) : ∃ pc, l.start a = some pc := by
  induction h with
  | start h => exact ⟨_, h⟩
  | next _ _ ih => exact ih
  | fire _ _ ih => exact ih

/-- Every member of a reachable group of agent `a` has actor `a`. -/
def OwnActor (l : Launch P) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → ∀ x ∈ h :: t, x.actor = a

theorem within_self' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Under `OwnActor`, every occurrence of a run is owned by the agent whose program left it. -/
theorem program_owner {l : Launch P} (hact : OwnActor l) {σ : DistState} {sched : Schedule}
    {f : Config P} (run : Run l (l.initial σ) sched f) {o : Occurrence} (ho : o ∈ f.history)
    {a : Agent} (ha : o.program? = some a) : a = o.owner := by
  cases o with
  | segment b rd wr =>
    simp only [Occurrence.program?, Option.some.injEq] at ha
    exact ha.symm
  | issued b x =>
    simp only [Occurrence.program?, Option.some.injEq] at ha
    subst ha
    obtain ⟨h, t, k, hr, hx⟩ := (run_reach run).2 _ ho
    exact (hact _ _ _ _ hr x hx).symm
  | delivered => simp [Occurrence.program?] at ha

/-- The `nestedPath` fact of `l`, from `OwnActor l`. -/
theorem nestedPath_of_ownActor {l : Launch P} (hact : OwnActor l) :
    ∀ s sched f, Run l (l.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f run x hx y hy a h1 h2
  rw [← program_owner hact run hx h1, ← program_owner hact run hy h2]
  exact .inl (within_self' a)

/-- The `uniqueThreadPath` fact of `l`, from `OwnActor l`. -/
theorem uniqueThreadPath_of_ownActor {l : Launch P} (hact : OwnActor l) :
    ∀ s sched f, Run l (l.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f run x hx y hy c g t hxo hyo a b h1 h2
  rw [program_owner hact run hx h1, program_owner hact run hy h2, hxo, hyo]

end Reach

section Wrap
variable {PC : Type}

/-- A reachable program state of the generated launch. -/
structure RPC (L : Launch PC) where
  owner : Agent
  pc : PC
  reach : PCReach L owner (.ready pc)

/-- The segment that never runs. -/
def noRunSeg (a : Agent) : Segment := ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩

theorem noRunSeg_footprintSound (a : Agent) : (noRunSeg a).FootprintSound :=
  ⟨(fun _ _ h => by cases h), (fun _ _ h => by cases h),
    (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => by cases h⟩)⟩

open Classical in
/-- The wrapper program of agent `a`. -/
noncomputable def wrapProg (L : Launch PC) (a : Agent) : AgentProgram (RPC L) where
  segment s := if s.owner = a then
    (L.program a).segment s.pc else noRunSeg a
  next s σ := if ho : s.owner = a then
      match hn : (L.program a).next s.pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t fun vs =>
          if hf : ∃ m f, FireGroup L a m (h :: t) f vs then
            ⟨a, k vs, .fire (.next (ho ▸ s.reach) (by rw [hn]; rfl))
              hf.choose_spec.choose_spec⟩
          else s
    else .finish

/-- **The wrapper launch**: the generated launch over `RPC`. -/
noncomputable def wrapLaunch (L : Launch PC) : Launch (RPC L) where
  program := wrapProg L
  start a := match h : L.start a with
    | some pc => some ⟨a, pc, .start h⟩
    | none => none
  symm := L.symm
  reach := L.reach
  gridRank := L.gridRank
  abstractInitial := L.abstractInitial
  roster := L.roster
  cells := L.cells

theorem wrap_segment_own {L : Launch PC}
    {a : Agent} {q : RPC L} (ho : q.owner = a) :
    ((wrapLaunch L).program a).segment q =
      (L.program a).segment q.pc := by
  show (if q.owner = a then _ else _) = _
  rw [if_pos ho]

theorem wrap_segment_not {L : Launch PC}
    {a : Agent} {q : RPC L} (ho : ¬ q.owner = a) :
    ((wrapLaunch L).program a).segment q = noRunSeg a := by
  show (if q.owner = a then _ else _) = _
  rw [if_neg ho]

/-- The relation between a wrapper program state and a generated one held
by agent `a`: the same ready state, or the same group whose continuations agree on every value
list a firing of the generated group returns. -/
def CurRel (L : Launch PC) (a : Agent) :
    VeriTile.Dist.Cursor (RPC L) → VeriTile.Dist.Cursor (PC) → Prop
  | .ready s, .ready p => s.pc = p
  | .waiting h t k, .waiting h' t' k' => h = h' ∧ t = t' ∧ ∀ vs,
      (∃ m f, FireGroup L a m (h :: t) f vs) →
        (k vs).pc = k' vs
  | _, _ => False

/-- Related configurations: the same machine, and related program states. -/
def CfgRel (L : Launch PC)
    (s : Config (RPC L)) (s' : Config (PC)) : Prop :=
  s.toMachine = s'.toMachine ∧ ∀ a, Option.Rel (CurRel L a) (s.pc a) (s'.pc a)

theorem wrap_fire {L : Launch PC}
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire (wrapLaunch L) s x mem pend w) :
    Fire L s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem wrap_fireGroup {L : Launch PC}
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup (wrapLaunch L) a s es final vs) :
    FireGroup L a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (wrap_fire fire) ih

theorem wrap_next_rel {L : Launch PC}
    {a : Agent} {q : RPC L} (ho : q.owner = a) (σ : DistState) :
    Option.Rel (CurRel L a)
      (((wrapLaunch L).program a).next q σ).cursor
      ((L.program a).next q.pc σ).cursor := by
  show Option.Rel _ (Next.cursor (if ho : q.owner = a then _ else _)) _
  rw [dif_pos ho]
  split
  · rename_i hn; rw [hn]; exact .none
  · rename_i h t k hn
    simp only [hn, Next.cursor]
    refine .some ⟨rfl, rfl, fun vs hf => ?_⟩
    simp only [dif_pos hf]

theorem optionRel_some {α β : Type} {r : α → β → Prop} {x : α} {y : Option β}
    (h : Option.Rel r (some x) y) : ∃ y', y = some y' ∧ r x y' := by
  cases h with
  | some h => exact ⟨_, rfl, h⟩

theorem optionRel_none {α β : Type} {r : α → β → Prop} {y : Option β}
    (h : Option.Rel r none y) : y = none := by
  cases h; rfl

/-- **One step of the wrapper is simulated by one step of the generated
launch** from a related configuration, to a related configuration. -/
theorem wrap_step_sim {L : Launch PC}
    {s t : Config (RPC L)} {s' : Config (PC)} {c : Choice}
    (hR : CfgRel L s s') (st : step (wrapLaunch L) s c t) :
    ∃ t', step L s' c t' ∧ CfgRel L t t' := by
  obtain ⟨⟨m, hi, pe⟩, pc⟩ := s
  obtain ⟨⟨m', hi', pe'⟩, pc'⟩ := s'
  obtain ⟨hm, hpc⟩ := hR
  simp only [Machine.mk.injEq] at hm
  obtain ⟨rfl, rfl, rfl⟩ := hm
  cases st with
  | segment atPC code owner access success =>
    rename_i a q seg mem
    subst code
    obtain ⟨c', hc', hr⟩ := optionRel_some (atPC ▸ hpc a)
    cases c' with
    | waiting => exact hr.elim
    | ready p =>
      change q.pc = p at hr
      subst hr
      by_cases ho : q.owner = a
      · rw [wrap_segment_own ho] at owner access success ⊢
        refine ⟨_, .segment hc' rfl owner access success, ?_, fun b => ?_⟩
        · rfl
        · by_cases hb : b = a
          · subst hb
            simp only [Function.update_self]
            exact wrap_next_rel ho m
          · simp only [Function.update_of_ne hb]
            exact hpc b
      · simp only [wrapLaunch, wrapProg, if_neg ho, noRunSeg] at success
        cases success
  | fire atPC owned events =>
    rename_i a hh tt kW final values
    obtain ⟨c', hc', hr⟩ := optionRel_some (atPC ▸ hpc a)
    cases c' with
    | ready => exact hr.elim
    | waiting h' t' kL =>
      obtain ⟨rfl, rfl, hk⟩ := hr
      have ev := wrap_fireGroup events
      refine ⟨_, .fire hc' owned ev, rfl, fun b => ?_⟩
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        exact .some (hk values ⟨_, _, ev⟩)
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact ⟨_, .deliver outstanding bound counter ordered disjointSignal access free, rfl, hpc⟩

/-- The two initial configurations are related. -/
theorem wrap_initial_rel (L : Launch PC) (σ : DistState) :
    CfgRel L ((wrapLaunch L).initial σ)
      (L.initial σ) := by
  refine ⟨rfl, fun a => ?_⟩
  simp only [Launch.initial]
  unfold wrapLaunch
  dsimp only
  split
  · rename_i pc h; simp only [h, Option.map_some]; exact .some rfl
  · rename_i h; simp only [h, Option.map_none]; exact .none

/-- **Every run of the wrapper is simulated by a run of the generated
launch** with the same schedule, ending in a related configuration. -/
theorem wrap_run_sim {L : Launch PC}
    {s f : Config (RPC L)} {s' : Config (PC)} {xs : Schedule}
    (hR : CfgRel L s s') (run : Run (wrapLaunch L) s xs f) :
    ∃ f', Run L s' xs f' ∧ CfgRel L f f' := by
  induction run generalizing s' with
  | nil => exact ⟨_, .nil _, hR⟩
  | cons st _ ih =>
    obtain ⟨t', st', hR'⟩ := wrap_step_sim hR st
    obtain ⟨f', r', hf⟩ := ih hR'
    exact ⟨f', .cons st' r', hf⟩

/-- A related configuration of a complete one is complete. -/
theorem wrap_complete {L : Launch PC}
    {f : Config (RPC L)} {f' : Config (PC)}
    (hR : CfgRel L f f') (hc : Complete f) : Complete f' := by
  refine ⟨fun a => ?_, ?_⟩
  · have h := hR.2 a
    rw [hc.1 a] at h
    exact optionRel_none h
  · have : f'.pending = f.pending := by rw [hR.1]
    rw [this]; exact hc.2

/-- A cursor of agent `a` is held by `a`: a ready state whose owner is
`a`, or a group each of whose continuations has owner `a`. -/
def OwnCur (L : Launch PC) (a : Agent) :
    VeriTile.Dist.Cursor (RPC L) → Prop
  | .ready q => q.owner = a
  | .waiting _ _ k => ∀ vs, (k vs).owner = a

/-- Every cursor of a wrapper configuration is held by its agent. -/
def Own (L : Launch PC)
    (s : Config (RPC L)) : Prop :=
  ∀ a c, s.pc a = some c → OwnCur L a c

theorem wrap_next_own {L : Launch PC}
    {a : Agent} {q : RPC L} (ho : q.owner = a) (σ : DistState) :
    ∀ c, (((wrapLaunch L).program a).next q σ).cursor = some c →
      OwnCur L a c := by
  intro c hc
  change Next.cursor (if ho : q.owner = a then _ else _) = _ at hc
  rw [dif_pos ho] at hc
  split at hc
  · simp [Next.cursor] at hc
  · simp only [Next.cursor, Option.some.injEq] at hc
    subst hc
    intro vs
    dsimp only
    split
    · rfl
    · exact ho

theorem wrap_initial_own (L : Launch PC) (σ : DistState) : Own L ((wrapLaunch L).initial σ) := by
  intro a c hc
  simp only [Launch.initial] at hc
  unfold wrapLaunch at hc
  dsimp only at hc
  split at hc
  · simp only [Option.map_some, Option.some.injEq] at hc
    subst hc; rfl
  · simp at hc

theorem wrap_step_own {L : Launch PC}
    {s t : Config (RPC L)} {c : Choice} (hO : Own L s)
    (st : step (wrapLaunch L) s c t) : Own L t := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a q seg mem
    subst code
    intro b c hc
    by_cases hb : b = a
    · subst hb
      simp only [Function.update_self] at hc
      exact wrap_next_own (hO _ _ atPC) _ _ hc
    · simp only [Function.update_of_ne hb] at hc
      exact hO b c hc
  | fire atPC owned events =>
    rename_i a hh tt kW final values
    intro b c hc
    by_cases hb : b = a
    · subst hb
      simp only [Function.update_self, Option.some.injEq] at hc
      subst hc
      exact hO _ _ atPC values
    · simp only [Function.update_of_ne hb] at hc
      exact hO b c hc
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact fun b c hc => hO b c hc

theorem wrap_run_own {L : Launch PC}
    {s f : Config (RPC L)} {xs : Schedule} (hO : Own L s)
    (run : Run (wrapLaunch L) s xs f) : Own L f := by
  induction run with
  | nil => exact hO
  | cons st _ ih => exact ih (wrap_step_own hO st)

theorem wrap_start_isSome (L : Launch PC)
    (a : Agent) : ((wrapLaunch L).start a).isSome =
      (L.start a).isSome := by
  unfold wrapLaunch
  dsimp only
  split
  · rename_i pc h; simp [h]
  · rename_i h; simp [h]

theorem gen_fire {L : Launch PC}
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire L s x mem pend w) :
    Fire (wrapLaunch L) s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem gen_fireGroup {L : Launch PC}
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup L a s es final vs) :
    FireGroup (wrapLaunch L) a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (gen_fire fire) ih

theorem optionRel_some_r {α β : Type} {r : α → β → Prop} {x : Option α} {y : β}
    (h : Option.Rel r x (some y)) : ∃ x', x = some x' ∧ r x' y := by
  cases h with
  | some h => exact ⟨_, rfl, h⟩

theorem optionRel_none_iff {α β : Type} {r : α → β → Prop} {x : Option α} {y : Option β}
    (h : Option.Rel r x y) : x = none ↔ y = none := by
  cases h <;> simp

/-- **The reverse simulation, one step.** From related
configurations whose wrapper cursors are held by their agents, every step of the generated
launch is matched by a step of the wrapper with the same choice, to related configurations. -/
theorem wrap_step_rev {L : Launch PC}
    {s : Config (RPC L)} {s' t' : Config (PC)} {c : Choice}
    (hR : CfgRel L s s') (hO : Own L s)
    (st : step L s' c t') :
    ∃ t, step (wrapLaunch L) s c t ∧ CfgRel L t t' ∧
      Own L t := by
  obtain ⟨⟨m, hi, pe⟩, pc⟩ := s
  obtain ⟨⟨m', hi', pe'⟩, pc'⟩ := s'
  obtain ⟨hm, hpc⟩ := hR
  simp only [Machine.mk.injEq] at hm
  obtain ⟨rfl, rfl, rfl⟩ := hm
  cases st with
  | segment atPC code owner access success =>
    rename_i a p seg mem
    subst code
    have hr := hpc a
    rw [atPC] at hr
    obtain ⟨c, hc, hr'⟩ := optionRel_some_r hr
    cases c with
    | waiting => exact hr'.elim
    | ready q =>
      change q.pc = p at hr'
      subst hr'
      have ho : q.owner = a := hO a _ hc
      have st' : step (wrapLaunch L) ⟨⟨m, hi, pe⟩, pc⟩ (.agent a) _ :=
        .segment (seg := (L.program a).segment q.pc) hc
          (wrap_segment_own ho).symm owner access success
      refine ⟨_, st', ⟨rfl, fun b => ?_⟩, wrap_step_own hO st'⟩
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        exact wrap_next_rel ho m
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | fire atPC owned events =>
    rename_i a hh tt kL final values
    have hr := hpc a
    rw [atPC] at hr
    obtain ⟨c, hc, hr'⟩ := optionRel_some_r hr
    cases c with
    | ready => exact hr'.elim
    | waiting h' t' kW =>
      obtain ⟨rfl, rfl, hk⟩ := hr'
      have st' : step (wrapLaunch L) ⟨⟨m, hi, pe⟩, pc⟩ (.agent a) _ :=
        .fire hc owned (gen_fireGroup events)
      refine ⟨_, st', ⟨rfl, fun b => ?_⟩, wrap_step_own hO st'⟩
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        exact .some (hk values ⟨_, _, events⟩)
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact ⟨_, .deliver outstanding bound counter ordered disjointSignal access free, ⟨rfl, hpc⟩,
      fun b c hc => hO b c hc⟩

/-- **The reverse simulation.** Every run of the generated launch
from a configuration related to a wrapper configuration held by its agents is matched by a
wrapper run with the same schedule, ending in a related configuration. -/
theorem wrap_run_rev {L : Launch PC}
    {s : Config (RPC L)} {s' f' : Config (PC)} {xs : Schedule}
    (hR : CfgRel L s s') (hO : Own L s)
    (run : Run L s' xs f') :
    ∃ f, Run (wrapLaunch L) s xs f ∧ CfgRel L f f' ∧
      Own L f := by
  induction run generalizing s with
  | nil => exact ⟨_, .nil _, hR, hO⟩
  | cons st _ ih =>
    obtain ⟨t, st', hR', hO'⟩ := wrap_step_rev hR hO st
    obtain ⟨f, r, hf, hOf⟩ := ih hR' hO'
    exact ⟨f, .cons st' r, hf, hOf⟩

/-- **The reverse simulation from the start**: every generated run
from the initial configuration of a state is matched by a wrapper run from the wrapper's initial
configuration of that state. -/
theorem wrap_run_rev_initial (L : Launch PC)
    {σ : DistState} {xs : Schedule} {f' : Config (PC)}
    (run : Run (L)
      (L.initial σ) xs f') :
    ∃ f, Run (wrapLaunch L) ((wrapLaunch L).initial σ) xs f ∧
      CfgRel L f f' := by
  obtain ⟨f, r, hf, -⟩ :=
    wrap_run_rev (wrap_initial_rel L σ) (wrap_initial_own L σ) run
  exact ⟨f, r, hf⟩

theorem wrap_complete_rev {L : Launch PC}
    {f : Config (RPC L)} {f' : Config (PC)}
    (hR : CfgRel L f f') (hc : Complete f') : Complete f := by
  refine ⟨fun a => (optionRel_none_iff (hR.2 a)).2 (hc.1 a), ?_⟩
  rw [show f.pending = f'.pending from congrArg Machine.pending hR.1]
  exact hc.2

theorem wrap_running {L : Launch PC}
    {f : Config (RPC L)} {f' : Config (PC)}
    (hR : CfgRel L f f') : f.Running = f'.Running := by
  funext c t
  apply propext
  simp only [Config.Running, ne_eq,
    show ∀ a, f.pc a = none ↔ f'.pc a = none from fun a => optionRel_none_iff (hR.2 a)]

/-- **A wrapper fault is a generated fault.** A fault of a wrapper
configuration held by its agents is a fault of every related generated configuration: an agent
with no wrapper step has no generated step (`wrap_step_rev`), a group the generated launch
blocks the wrapper blocks too, and the pending transfers, liveness and counters agree. -/
theorem wrap_fault_transfer {L : Launch PC}
    {f : Config (RPC L)} {f' : Config (PC)}
    (hR : CfgRel L f f') (hO : Own L f)
    (hf : Fault (wrapLaunch L) f) : Fault L f' := by
  rcases hf with ⟨a, c, hpc, hns, hm⟩ | ⟨o, ho, hpf⟩
  · left
    have hr := hR.2 a
    rw [hpc] at hr
    obtain ⟨c', hc', hr'⟩ := optionRel_some hr
    refine ⟨a, c', hc', fun ⟨t', st'⟩ => hns ?_, ?_⟩
    · obtain ⟨t, st, -⟩ := wrap_step_rev hR hO st'
      exact ⟨t, st⟩
    · cases c with
      | ready q =>
        cases c' with
        | ready => trivial
        | waiting => exact hr'.elim
      | waiting h t k =>
        cases c' with
        | ready => exact hr'.elim
        | waiting h' t' k' =>
          obtain ⟨rfl, rfl, -⟩ := hr'
          rintro ⟨own, ⟨pre, x, post, mid, vs, e, fg, bm⟩⟩
          refine hm ⟨own, ?_⟩
          rw [hR.1]
          exact ⟨pre, x, post, mid, vs, e, gen_fireGroup fg, bm⟩
  · right
    refine ⟨o, (congrArg Machine.pending hR.1) ▸ ho, ?_⟩
    unfold PendingFault at hpf ⊢
    rw [hR.1, wrap_running hR] at hpf
    exact hpf

/-! ## Field transfers -/

/-- **`footprints` for the wrapper**, at every agent and every program state, from the
`footprints` field of `L` at reachable states only. -/
theorem wrap_footprints {L : Launch PC}
    (hfp : ∀ a pc, PCReach L a (.ready pc) → ((L.program a).segment pc).FootprintSound) :
    ∀ a pc, (((wrapLaunch L).program a).segment pc).FootprintSound := by
  intro a s
  by_cases ho : s.owner = a
  · rw [wrap_segment_own ho]
    have h := hfp _ _ s.reach
    rw [ho] at h
    exact h
  · rw [wrap_segment_not ho]; exact noRunSeg_footprintSound a

/-- **`groups` for the wrapper**, at every program state, from the `groups` field of `L` at
reachable groups only. -/
theorem wrap_groups {L : Launch PC}
    (hg : ∀ a h t k, PCReach L a (.waiting h t k) → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a) :
    ∀ a q σ h t k, ((wrapLaunch L).program a).next q σ = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a q σ h t k hn
  by_cases ho : q.owner = a
  · change (if ho : q.owner = a then _ else _) = _ at hn
    rw [dif_pos ho] at hn
    split at hn
    · cases hn
    · rename_i h' t' k' hn2
      injection hn with e1 e2
      subst e1 e2
      exact hg _ _ _ _ (.next (ho ▸ q.reach) (by rw [hn2]; rfl))
  · change (if ho : q.owner = a then _ else _) = _ at hn
    rw [dif_neg ho] at hn
    cases hn

/-- **`localNext` for the wrapper**, from `localNext` of `L`. -/
theorem wrap_localNext {L : Launch PC} (hl : ∀ a, (L.program a).NextLocal) :
    ∀ a, ((wrapLaunch L).program a).NextLocal := by
  intro a q σ τ hag hloc
  by_cases ho : q.owner = a
  · rw [wrap_segment_own ho] at hag hloc
    have he := hl a q.pc σ τ hag hloc
    show (if ho : q.owner = a then _ else _) = (if ho : q.owner = a then _ else _)
    rw [dif_pos ho, dif_pos ho]
    split
    · rename_i hn1
      split
      · rfl
      · rename_i h t k hn2
        rw [hn1, hn2] at he; cases he
    · rename_i h t k hn1
      split
      · rename_i hn2
        rw [hn1, hn2] at he; cases he
      · rename_i h' t' k' hn2
        rw [hn1, hn2] at he
        cases he
        rfl
  · show (if ho : q.owner = a then _ else _) = (if ho : q.owner = a then _ else _)
    rw [dif_neg ho, dif_neg ho]

/-- **`pidLength` for the wrapper**, from `pidLength` of `L`. -/
theorem wrap_pidLength {L : Launch PC}
    (hp : ∀ a c, (L.start a).isSome → a.cta? = some c → c.pid.length = L.gridRank c.rank) :
    ∀ a c, ((wrapLaunch L).start a).isSome → a.cta? = some c →
      c.pid.length = (wrapLaunch L).gridRank c.rank := by
  intro a c hs hc
  rw [wrap_start_isSome] at hs
  exact hp a c hs hc

/-- **`nestedPath` for the wrapper**, from `nestedPath` of `L` (`wrap_run_sim`). -/
theorem wrap_nestedPath {L : Launch PC}
    (hn : ∀ s sched f, Run L (L.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner) :
    ∀ s sched f, Run (wrapLaunch L) ((wrapLaunch L).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f run
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel L s) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact hn s sched f' run'

/-- **`uniqueThreadPath` for the wrapper**, from `uniqueThreadPath` of `L`. -/
theorem wrap_uniqueThreadPath {L : Launch PC}
    (hu : ∀ s sched f, Run L (L.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b) :
    ∀ s sched f, Run (wrapLaunch L) ((wrapLaunch L).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f run
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel L s) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact hu s sched f' run'

/-- **`rosters` for the wrapper**, from `rosters` of `L` (the wrapper has `L`'s `roster` and
`abstractInitial`). -/
theorem wrap_rosters {L : Launch PC}
    (hr : ∀ s sched f, Run L (L.initial s) sched f → RosterDiscipline L f.trace) :
    ∀ s sched f, Run (wrapLaunch L) ((wrapLaunch L).initial s) sched f →
      RosterDiscipline (wrapLaunch L) f.trace := by
  intro s sched f run
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel L s) run
  rw [show f.trace = f'.trace from congrArg Machine.trace hR.1]
  exact hr s sched f' run'

/-- **`SoundLaunch` for the wrapper**, from the fields of `L`, with `footprints` and `groups`
needed only at reachable states of `L`. -/
theorem wrap_soundLaunch {L : Launch PC} (hl : ∀ a, (L.program a).NextLocal)
    (hfp : ∀ a pc, PCReach L a (.ready pc) → ((L.program a).segment pc).FootprintSound)
    (hp : ∀ a c, (L.start a).isSome → a.cta? = some c → c.pid.length = L.gridRank c.rank)
    (hg : ∀ a h t k, PCReach L a (.waiting h t k) → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a)
    (hn : ∀ s sched f, Run L (L.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner)
    (hu : ∀ s sched f, Run L (L.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b)
    (hr : ∀ s sched f, Run L (L.initial s) sched f → RosterDiscipline L f.trace) :
    SoundLaunch (wrapLaunch L) :=
  ⟨wrap_localNext hl, wrap_footprints hfp, wrap_pidLength hp, wrap_groups hg,
    wrap_nestedPath hn, wrap_uniqueThreadPath hu, wrap_rosters hr⟩

/-- **`nestedPath` for the wrapper**, from `OwnActor L`. -/
theorem wrap_nestedPath_ownActor {L : Launch PC} (hact : OwnActor L) :
    ∀ s sched f, Run (wrapLaunch L) ((wrapLaunch L).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner :=
  wrap_nestedPath (nestedPath_of_ownActor hact)

/-- **`uniqueThreadPath` for the wrapper**, from `OwnActor L`. -/
theorem wrap_uniqueThreadPath_ownActor {L : Launch PC} (hact : OwnActor L) :
    ∀ s sched f, Run (wrapLaunch L) ((wrapLaunch L).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b :=
  wrap_uniqueThreadPath (uniqueThreadPath_of_ownActor hact)

/-- **`SoundLaunch` for the wrapper** from the fields of `L`, with `footprints` and `groups`
needed only at reachable states, and `nestedPath`, `uniqueThreadPath` and the actor half of
`groups` replaced by `OwnActor L`. -/
theorem wrap_soundLaunch_ownActor {L : Launch PC} (hloc : ∀ a, (L.program a).NextLocal)
    (hfp : ∀ a pc, PCReach L a (.ready pc) → ((L.program a).segment pc).FootprintSound)
    (hpid : ∀ a c, (L.start a).isSome → a.cta? = some c → c.pid.length = L.gridRank c.rank)
    (hcas : ∀ a h t k, PCReach L a (.waiting h t k) → CASGroup h t)
    (hact : OwnActor L)
    (hros : ∀ s sched f, Run L (L.initial s) sched f → RosterDiscipline L f.trace) :
    SoundLaunch (wrapLaunch L) :=
  wrap_soundLaunch hloc hfp hpid
    (fun a h t k hr => ⟨hcas a h t k hr, fun x hx => (hact a h t k hr x hx) ▸ within_self' x.actor⟩)
    (nestedPath_of_ownActor hact) (uniqueThreadPath_of_ownActor hact) hros

/-- **`DRF` for the wrapper**, from `DRF` of `L`. -/
theorem wrap_drf {L : Launch PC} {σ : DistState} (h : DRF L σ) : DRF (wrapLaunch L) σ := by
  intro sched f run hrace
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel L σ) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1] at hrace
  exact h sched f' run' hrace

/-- **No fault for the wrapper** over runs, from no fault of `L` over runs. -/
theorem wrap_not_fault {L : Launch PC} {σ : DistState}
    (h : ∀ sched f, Run L (L.initial σ) sched f → ¬ Fault L f) :
    ∀ sched f, Run (wrapLaunch L) ((wrapLaunch L).initial σ) sched f → ¬ Fault (wrapLaunch L) f := by
  intro sched f run hf
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel L σ) run
  exact h sched f' run' (wrap_fault_transfer hR (wrap_run_own (wrap_initial_own L σ) run) hf)

/-- **`Completes` for the wrapper**, from `Completes` of `L` (`wrap_run_rev_initial`). -/
theorem wrap_completes {L : Launch PC} {σ : DistState} (h : Completes L σ) :
    Completes (wrapLaunch L) σ := by
  obtain ⟨sched, f', run', hc, hdr⟩ := h
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial L run'
  refine ⟨sched, f, run, wrap_complete_rev hR hc, ?_⟩
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact hdr

/-- **`ImplementsAll` for the wrapper**, for a specification of the final machine: from the
`SoundLaunch` of the wrapper, `DRF` and no fault of `L`, and the specification on every complete
run of `L`. -/
theorem wrap_implementsAll {L : Launch PC} {σ : DistState} {spec : Machine → Prop}
    (hs : SoundLaunch (wrapLaunch L)) (hd : DRF L σ)
    (hf : ∀ sched f, Run L (L.initial σ) sched f → ¬ Fault L f)
    (hp : ∀ sched f, Run L (L.initial σ) sched f → Complete f → spec f.toMachine) :
    ImplementsAll (wrapLaunch L) σ (fun f => spec f.toMachine) := by
  refine ⟨⟨hs, wrap_drf hd, wrap_not_fault hf⟩, fun sched f run hc => ?_⟩
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel L σ) run
  rw [hR.1]
  exact hp sched f' run' (wrap_complete hR hc)

/-- **`ImplementsAll` for the wrapper** of a memory postcondition (`wrap_implementsAll` with
`spec := fun m => Q m.mem`). -/
theorem wrap_implementsAll_mem {L : Launch PC} {σ : DistState} {Q : DistState → Prop}
    (hs : SoundLaunch (wrapLaunch L)) (hd : DRF L σ)
    (hf : ∀ sched f, Run L (L.initial σ) sched f → ¬ Fault L f)
    (hq : ∀ sched f, Run L (L.initial σ) sched f → Complete f → Q f.mem) :
    ImplementsAll (wrapLaunch L) σ (fun f => Q f.mem) :=
  wrap_implementsAll (spec := fun m => Q m.mem) hs hd hf hq

#axiomsClean run_reach
#axiomsClean program_owner
#axiomsClean nestedPath_of_ownActor
#axiomsClean uniqueThreadPath_of_ownActor
#axiomsClean wrap_step_sim
#axiomsClean wrap_run_sim
#axiomsClean wrap_initial_rel
#axiomsClean wrap_complete
#axiomsClean wrap_step_own
#axiomsClean wrap_step_rev
#axiomsClean wrap_run_rev
#axiomsClean wrap_run_rev_initial
#axiomsClean wrap_complete_rev
#axiomsClean wrap_fault_transfer
#axiomsClean wrap_footprints
#axiomsClean wrap_groups
#axiomsClean wrap_localNext
#axiomsClean wrap_pidLength
#axiomsClean wrap_nestedPath
#axiomsClean wrap_uniqueThreadPath
#axiomsClean wrap_rosters
#axiomsClean wrap_soundLaunch
#axiomsClean wrap_nestedPath_ownActor
#axiomsClean wrap_uniqueThreadPath_ownActor
#axiomsClean wrap_soundLaunch_ownActor
#axiomsClean wrap_drf
#axiomsClean wrap_not_fault
#axiomsClean wrap_completes
#axiomsClean wrap_implementsAll
#axiomsClean wrap_implementsAll_mem

#print axioms fireGroup_history
#print axioms runReach_initial
#print axioms runReach_step
#print axioms run_reach
#print axioms pcReach_started
#print axioms within_self'
#print axioms program_owner
#print axioms nestedPath_of_ownActor
#print axioms uniqueThreadPath_of_ownActor
#print axioms noRunSeg_footprintSound
#print axioms wrap_segment_own
#print axioms wrap_segment_not
#print axioms wrap_fire
#print axioms wrap_fireGroup
#print axioms wrap_next_rel
#print axioms optionRel_some
#print axioms optionRel_none
#print axioms wrap_step_sim
#print axioms wrap_initial_rel
#print axioms wrap_run_sim
#print axioms wrap_complete
#print axioms wrap_next_own
#print axioms wrap_initial_own
#print axioms wrap_step_own
#print axioms wrap_run_own
#print axioms wrap_start_isSome
#print axioms gen_fire
#print axioms gen_fireGroup
#print axioms optionRel_some_r
#print axioms optionRel_none_iff
#print axioms wrap_step_rev
#print axioms wrap_run_rev
#print axioms wrap_run_rev_initial
#print axioms wrap_complete_rev
#print axioms wrap_running
#print axioms wrap_fault_transfer
#print axioms wrap_footprints
#print axioms wrap_groups
#print axioms wrap_localNext
#print axioms wrap_pidLength
#print axioms wrap_nestedPath
#print axioms wrap_uniqueThreadPath
#print axioms wrap_rosters
#print axioms wrap_soundLaunch
#print axioms wrap_nestedPath_ownActor
#print axioms wrap_uniqueThreadPath_ownActor
#print axioms wrap_soundLaunch_ownActor
#print axioms wrap_drf
#print axioms wrap_not_fault
#print axioms wrap_completes
#print axioms wrap_implementsAll
#print axioms wrap_implementsAll_mem

end Wrap

end VeriTile.Bench.DeepEP.ReachWrap
