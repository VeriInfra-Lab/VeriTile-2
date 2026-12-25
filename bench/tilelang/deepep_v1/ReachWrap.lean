import VeriTile.TileLang.Scale.UniformCells
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Judgment

/-! # #2597: the reachable-cursor wrapper of a launch, for any launch (owner list 81 item 14, (d))

UNSIGNED, CANDIDATE, NO CLAIM. Owner list 81 item 14 chose option (d) for the `footprints` and
`groups` fields of `SoundLaunch`: a wrapper launch plus a simulation, with no change to a signed
definition. This module states that construction once, for an arbitrary launch `l : Launch P`,
so that each DeepEP kernel (K23 first; K24's `k24WrapLaunch` is the same construction, written
for K24 only) needs to prove only its own facts at reachable program states.

- `PCReach`, `OccReach`, `RunReach`, `run_reach`: every program state and every occurrence of a
  run comes from the agents' own reachable program states (as in the K24 module).
- `RPC l`: a program state of `l` with the agent that holds it and a proof that the agent reaches
  it. `wrapLaunch l`: `l` over `RPC l`. A state held by another agent gets a segment that never
  runs; a group continuation carries the reachability proof when the values come from a firing
  of the group in `l`, and otherwise stays at the state before.
- The forward simulation `wrap_step_sim`, `wrap_run_sim` (every wrapper run is a run of `l` with
  the same schedule and machine) and the reverse simulation `wrap_step_rev`, `wrap_run_rev`,
  `wrap_run_rev_initial` (every run of `l` is a wrapper run with the same schedule and machine).
- The fields: `wrap_footprints` and `wrap_groups` need the field only at reachable program states
  of `l`; `wrap_localNext`, `wrap_pidLength`, `wrap_rosters` take the field of `l`;
  `wrap_nestedPath`, `wrap_uniqueThreadPath` follow from `OwnActor l` (every member of a
  reachable group of agent `a` has actor `a`); `wrap_soundLaunch` assembles them.
- The judgments: `wrap_drf`, `wrap_not_fault`, `wrap_completes`, `wrap_implementsAll` from those
  of `l`, through the two simulations.

Nothing here mentions a kernel, a ledger row or a signed statement. -/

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
  | fire {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → P}
      {s : Machine} {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} :
      PCReach l a (.waiting h t k) → FireGroup l a s (h :: t) final vs → PCReach l a (.ready (k vs))

theorem fireGroup_history {l : Launch P} {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    final.history = s.history ++ es.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

/-- The occurrences a run's own programs leave. -/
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

/-- **Run reachability.** -/
theorem run_reach {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : RunReach l f := by
  suffices ∀ s, RunReach l s → ∀ {sched f}, Run l s sched f → RunReach l f from
    this _ (runReach_initial l σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (runReach_step hs st)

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

end Reach

/-! ## The wrapper -/

section Wrap
variable {P : Type}

/-- CANDIDATE. A reachable program state of `l`. -/
structure RPC (l : Launch P) where
  owner : Agent
  pc : P
  reach : PCReach l owner (.ready pc)

/-- CANDIDATE. The segment that never runs. -/
def noRunSeg (a : Agent) : Segment := ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩

theorem noRunSeg_footprintSound (a : Agent) : (noRunSeg a).FootprintSound :=
  ⟨(fun _ _ h => by cases h), (fun _ _ h => by cases h),
    (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => by cases h⟩)⟩

open Classical in
/-- CANDIDATE. The wrapper program of agent `a`. -/
noncomputable def wrapProg (l : Launch P) (a : Agent) : AgentProgram (RPC l) where
  segment s := if s.owner = a then (l.program a).segment s.pc else noRunSeg a
  next s σ := if ho : s.owner = a then
      match hn : (l.program a).next s.pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t fun vs =>
          if hf : ∃ m f, FireGroup l a m (h :: t) f vs then
            ⟨a, k vs, .fire (.next (ho ▸ s.reach) (by rw [hn]; rfl))
              hf.choose_spec.choose_spec⟩
          else s
    else .finish

/-- CANDIDATE. **The wrapper launch**: `l` over `RPC l`. -/
noncomputable def wrapLaunch (l : Launch P) : Launch (RPC l) where
  program := wrapProg l
  start a := match h : l.start a with
    | some pc => some ⟨a, pc, .start h⟩
    | none => none
  symm := l.symm
  reach := l.reach
  gridRank := l.gridRank
  abstractInitial := l.abstractInitial
  roster := l.roster
  cells := l.cells

variable {l : Launch P}

theorem wrap_segment_own {a : Agent} {q : RPC l} (ho : q.owner = a) :
    ((wrapLaunch l).program a).segment q = (l.program a).segment q.pc := by
  show (if q.owner = a then _ else _) = _
  rw [if_pos ho]

theorem wrap_segment_not {a : Agent} {q : RPC l} (ho : ¬ q.owner = a) :
    ((wrapLaunch l).program a).segment q = noRunSeg a := by
  show (if q.owner = a then _ else _) = _
  rw [if_neg ho]

/-- CANDIDATE. **`footprints` for the wrapper**, from the field at reachable program states. -/
theorem wrap_footprints
    (h : ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound) :
    ∀ a pc, (((wrapLaunch l).program a).segment pc).FootprintSound := by
  intro a s
  by_cases ho : s.owner = a
  · rw [wrap_segment_own ho]
    have hr := s.reach
    rw [ho] at hr
    exact h a s.pc hr
  · rw [wrap_segment_not ho]; exact noRunSeg_footprintSound a

/-- The relation between a wrapper program state and one of `l` held by agent `a`. -/
def CurRel (l : Launch P) (a : Agent) :
    VeriTile.Dist.Cursor (RPC l) → VeriTile.Dist.Cursor P → Prop
  | .ready s, .ready p => s.pc = p
  | .waiting h t k, .waiting h' t' k' => h = h' ∧ t = t' ∧ ∀ vs,
      (∃ m f, FireGroup l a m (h :: t) f vs) → (k vs).pc = k' vs
  | _, _ => False

/-- Related configurations: the same machine, and related program states. -/
def CfgRel (l : Launch P) (s : Config (RPC l)) (s' : Config P) : Prop :=
  s.toMachine = s'.toMachine ∧ ∀ a, Option.Rel (CurRel l a) (s.pc a) (s'.pc a)

theorem wrap_fire {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire (wrapLaunch l) s x mem pend w) :
    Fire l s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem wrap_fireGroup {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup (wrapLaunch l) a s es final vs) :
    FireGroup l a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (wrap_fire fire) ih

theorem gen_fire {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire l s x mem pend w) :
    Fire (wrapLaunch l) s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem gen_fireGroup {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    FireGroup (wrapLaunch l) a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (gen_fire fire) ih

theorem wrap_next_rel {a : Agent} {q : RPC l} (ho : q.owner = a) (σ : DistState) :
    Option.Rel (CurRel l a) (((wrapLaunch l).program a).next q σ).cursor
      ((l.program a).next q.pc σ).cursor := by
  show Option.Rel _ (Next.cursor (if ho : q.owner = a then _ else _)) _
  rw [dif_pos ho]
  split
  · rename_i hn; rw [hn]; exact .none
  · rename_i h t k hn
    simp only [hn, Next.cursor]
    refine .some ⟨rfl, rfl, fun vs hf => ?_⟩
    simp only [dif_pos hf]

/-- CANDIDATE. **`groups` for the wrapper**, from the field at reachable waiting states. -/
theorem wrap_groups (hg : ∀ a h t k, PCReach l a (.waiting h t k) →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a) :
    ∀ a q σ h t k, ((wrapLaunch l).program a).next q σ = .emitGroup h t k →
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
      exact hg a h' t' k' (.next (ho ▸ q.reach) (by rw [hn2]; rfl))
  · change (if ho : q.owner = a then _ else _) = _ at hn
    rw [dif_neg ho] at hn
    cases hn

theorem optionRel_some {α β : Type} {r : α → β → Prop} {x : α} {y : Option β}
    (h : Option.Rel r (some x) y) : ∃ y', y = some y' ∧ r x y' := by
  cases h with
  | some h => exact ⟨_, rfl, h⟩

theorem optionRel_none {α β : Type} {r : α → β → Prop} {y : Option β}
    (h : Option.Rel r none y) : y = none := by
  cases h; rfl

theorem optionRel_some_r {α β : Type} {r : α → β → Prop} {x : Option α} {y : β}
    (h : Option.Rel r x (some y)) : ∃ x', x = some x' ∧ r x' y := by
  cases h with
  | some h => exact ⟨_, rfl, h⟩

theorem optionRel_none_iff {α β : Type} {r : α → β → Prop} {x : Option α} {y : Option β}
    (h : Option.Rel r x y) : x = none ↔ y = none := by
  cases h <;> simp

/-- CANDIDATE. **One wrapper step is one step of `l`.** -/
theorem wrap_step_sim {s t : Config (RPC l)} {s' : Config P} {c : Choice}
    (hR : CfgRel l s s') (st : step (wrapLaunch l) s c t) :
    ∃ t', step l s' c t' ∧ CfgRel l t t' := by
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

theorem wrap_initial_rel (σ : DistState) :
    CfgRel l ((wrapLaunch l).initial σ) (l.initial σ) := by
  refine ⟨rfl, fun a => ?_⟩
  simp only [Launch.initial]
  unfold wrapLaunch
  dsimp only
  split
  · rename_i pc h; simp only [h, Option.map_some]; exact .some rfl
  · rename_i h; simp only [h, Option.map_none]; exact .none

/-- CANDIDATE. **Every wrapper run is a run of `l`** with the same schedule. -/
theorem wrap_run_sim {s f : Config (RPC l)} {s' : Config P} {xs : Schedule}
    (hR : CfgRel l s s') (run : Run (wrapLaunch l) s xs f) :
    ∃ f', Run l s' xs f' ∧ CfgRel l f f' := by
  induction run generalizing s' with
  | nil => exact ⟨_, .nil _, hR⟩
  | cons st _ ih =>
    obtain ⟨t', st', hR'⟩ := wrap_step_sim hR st
    obtain ⟨f', r', hf⟩ := ih hR'
    exact ⟨f', .cons st' r', hf⟩

theorem wrap_complete {f : Config (RPC l)} {f' : Config P} (hR : CfgRel l f f')
    (hc : Complete f) : Complete f' := by
  refine ⟨fun a => ?_, ?_⟩
  · have h := hR.2 a
    rw [hc.1 a] at h
    exact optionRel_none h
  · have : f'.pending = f.pending := by rw [hR.1]
    rw [this]; exact hc.2

/-! ### Ownership and the reverse simulation -/

/-- A cursor of agent `a` is held by `a`. -/
def OwnCur (l : Launch P) (a : Agent) : VeriTile.Dist.Cursor (RPC l) → Prop
  | .ready q => q.owner = a
  | .waiting _ _ k => ∀ vs, (k vs).owner = a

/-- Every cursor of a wrapper configuration is held by its agent. -/
def Own (l : Launch P) (s : Config (RPC l)) : Prop :=
  ∀ a c, s.pc a = some c → OwnCur l a c

theorem wrap_next_own {a : Agent} {q : RPC l} (ho : q.owner = a) (σ : DistState) :
    ∀ c, (((wrapLaunch l).program a).next q σ).cursor = some c → OwnCur l a c := by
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

theorem wrap_initial_own (σ : DistState) : Own l ((wrapLaunch l).initial σ) := by
  intro a c hc
  simp only [Launch.initial] at hc
  unfold wrapLaunch at hc
  dsimp only at hc
  split at hc
  · simp only [Option.map_some, Option.some.injEq] at hc
    subst hc; rfl
  · simp at hc

theorem wrap_step_own {s t : Config (RPC l)} {c : Choice} (hO : Own l s)
    (st : step (wrapLaunch l) s c t) : Own l t := by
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

theorem wrap_run_own {s f : Config (RPC l)} {xs : Schedule} (hO : Own l s)
    (run : Run (wrapLaunch l) s xs f) : Own l f := by
  induction run with
  | nil => exact hO
  | cons st _ ih => exact ih (wrap_step_own hO st)

/-- CANDIDATE. **The reverse simulation, one step.** -/
theorem wrap_step_rev {s : Config (RPC l)} {s' t' : Config P} {c : Choice}
    (hR : CfgRel l s s') (hO : Own l s) (st : step l s' c t') :
    ∃ t, step (wrapLaunch l) s c t ∧ CfgRel l t t' ∧ Own l t := by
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
      have st' : step (wrapLaunch l) ⟨⟨m, hi, pe⟩, pc⟩ (.agent a) _ :=
        .segment (seg := (l.program a).segment q.pc) hc (wrap_segment_own ho).symm owner access
          success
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
      have st' : step (wrapLaunch l) ⟨⟨m, hi, pe⟩, pc⟩ (.agent a) _ :=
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

/-- CANDIDATE. **The reverse simulation.** -/
theorem wrap_run_rev {s : Config (RPC l)} {s' f' : Config P} {xs : Schedule}
    (hR : CfgRel l s s') (hO : Own l s) (run : Run l s' xs f') :
    ∃ f, Run (wrapLaunch l) s xs f ∧ CfgRel l f f' ∧ Own l f := by
  induction run generalizing s with
  | nil => exact ⟨_, .nil _, hR, hO⟩
  | cons st _ ih =>
    obtain ⟨t, st', hR', hO'⟩ := wrap_step_rev hR hO st
    obtain ⟨f, r, hf, hOf⟩ := ih hR' hO'
    exact ⟨f, .cons st' r, hf, hOf⟩

/-- CANDIDATE. **Every run of `l` from the start is a wrapper run from the start.** -/
theorem wrap_run_rev_initial {σ : DistState} {xs : Schedule} {f' : Config P}
    (run : Run l (l.initial σ) xs f') :
    ∃ f, Run (wrapLaunch l) ((wrapLaunch l).initial σ) xs f ∧ CfgRel l f f' := by
  obtain ⟨f, r, hf, -⟩ := wrap_run_rev (wrap_initial_rel σ) (wrap_initial_own σ) run
  exact ⟨f, r, hf⟩

theorem wrap_complete_rev {f : Config (RPC l)} {f' : Config P} (hR : CfgRel l f f')
    (hc : Complete f') : Complete f := by
  refine ⟨fun a => (optionRel_none_iff (hR.2 a)).2 (hc.1 a), ?_⟩
  rw [show f.pending = f'.pending from congrArg Machine.pending hR.1]
  exact hc.2

theorem wrap_running {f : Config (RPC l)} {f' : Config P} (hR : CfgRel l f f') :
    f.Running = f'.Running := by
  funext c t
  apply propext
  simp only [Config.Running, ne_eq,
    show ∀ a, f.pc a = none ↔ f'.pc a = none from fun a => optionRel_none_iff (hR.2 a)]

/-- CANDIDATE. **A wrapper fault is a fault of `l`.** -/
theorem wrap_fault_transfer {f : Config (RPC l)} {f' : Config P} (hR : CfgRel l f f')
    (hO : Own l f) (hf : Fault (wrapLaunch l) f) : Fault l f' := by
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

/-! ### The remaining fields and the judgments -/

/-- CANDIDATE. **`localNext` for the wrapper**, from that of `l`. -/
theorem wrap_localNext (h : ∀ a, (l.program a).NextLocal) :
    ∀ a, ((wrapLaunch l).program a).NextLocal := by
  intro a q σ τ hag hloc
  by_cases ho : q.owner = a
  · rw [wrap_segment_own ho] at hag hloc
    have he := h a q.pc σ τ hag hloc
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

theorem wrap_start_isSome (a : Agent) :
    ((wrapLaunch l).start a).isSome = (l.start a).isSome := by
  unfold wrapLaunch
  dsimp only
  split
  · rename_i pc h; simp [h]
  · rename_i h; simp [h]

/-- CANDIDATE. **`pidLength` for the wrapper**, from that of `l`. -/
theorem wrap_pidLength
    (h : ∀ a c, (l.start a).isSome → a.cta? = some c → c.pid.length = l.gridRank c.rank) :
    ∀ a c, ((wrapLaunch l).start a).isSome → a.cta? = some c →
      c.pid.length = (wrapLaunch l).gridRank c.rank := by
  intro a c hs hc
  rw [wrap_start_isSome] at hs
  exact h a c hs hc

/-- CANDIDATE. **`nestedPath` for the wrapper**, under `OwnActor l`. -/
theorem wrap_nestedPath (hact : OwnActor l) :
    ∀ s sched f, Run (wrapLaunch l) ((wrapLaunch l).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f run x hx y hy a h1 h2
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel s) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1] at hx hy
  rw [← program_owner hact run' hx h1, ← program_owner hact run' hy h2]
  exact .inl (within_self' a)

/-- CANDIDATE. **`uniqueThreadPath` for the wrapper**, under `OwnActor l`. -/
theorem wrap_uniqueThreadPath (hact : OwnActor l) :
    ∀ s sched f, Run (wrapLaunch l) ((wrapLaunch l).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f run x hx y hy c g t hxo hyo a b h1 h2
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel s) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1] at hx hy
  rw [program_owner hact run' hx h1, program_owner hact run' hy h2, hxo, hyo]

/-- CANDIDATE. **`rosters` for the wrapper**, from that of `l`. -/
theorem wrap_rosters
    (h : ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace) :
    ∀ s sched f, Run (wrapLaunch l) ((wrapLaunch l).initial s) sched f →
      RosterDiscipline (wrapLaunch l) f.trace := by
  intro s sched f run
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel s) run
  rw [show f.trace = f'.trace from congrArg Machine.trace hR.1]
  exact h s sched f' run'

/-- CANDIDATE, NO CLAIM. **The wrapper's `SoundLaunch`** from the fields of `l`, with
`footprints` and `groups` needed only at reachable program states, and `nestedPath` and
`uniqueThreadPath` replaced by `OwnActor l`. -/
theorem wrap_soundLaunch (hloc : ∀ a, (l.program a).NextLocal)
    (hfp : ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound)
    (hpid : ∀ a c, (l.start a).isSome → a.cta? = some c → c.pid.length = l.gridRank c.rank)
    (hcas : ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t)
    (hact : OwnActor l)
    (hros : ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace) :
    SoundLaunch (wrapLaunch l) where
  localNext := wrap_localNext hloc
  footprints := wrap_footprints hfp
  pidLength := wrap_pidLength hpid
  groups := wrap_groups fun a h t k hr =>
    ⟨hcas a h t k hr, fun x hx => (hact a h t k hr x hx) ▸ within_self' x.actor⟩
  nestedPath := wrap_nestedPath hact
  uniqueThreadPath := wrap_uniqueThreadPath hact
  rosters := wrap_rosters hros

/-- CANDIDATE. **`DRF` for the wrapper**, from that of `l`: the wrapper has the `reach`, `roster`
and `abstractInitial` of `l`, so its `DataRace` is that of `l`. -/
theorem wrap_drf {σ : DistState} (h : DRF l σ) : DRF (wrapLaunch l) σ := by
  intro sched f run hrace
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel σ) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1] at hrace
  exact h sched f' run' hrace

/-- CANDIDATE. **`¬ Fault` for the wrapper**, from that of `l`. -/
theorem wrap_not_fault {σ : DistState}
    (h : ∀ sched f, Run l (l.initial σ) sched f → ¬ Fault l f) :
    ∀ sched f, Run (wrapLaunch l) ((wrapLaunch l).initial σ) sched f →
      ¬ Fault (wrapLaunch l) f := by
  intro sched f run hf
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel σ) run
  exact h sched f' run' (wrap_fault_transfer hR (wrap_run_own (wrap_initial_own σ) run) hf)

/-- CANDIDATE. **`Completes` for the wrapper**, from that of `l`, through the reverse
simulation. -/
theorem wrap_completes {σ : DistState} (h : Completes l σ) : Completes (wrapLaunch l) σ := by
  obtain ⟨sched, f', run', hc, hdr⟩ := h
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial run'
  refine ⟨sched, f, run, wrap_complete_rev hR hc, ?_⟩
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact hdr

/-- CANDIDATE, NO CLAIM. **`ImplementsAll` for the wrapper**, for a specification of the final
machine, from the wrapper's `SoundLaunch` and the judgments of `l`. -/
theorem wrap_implementsAll {σ : DistState} {spec : Machine → Prop}
    (hs : SoundLaunch (wrapLaunch l)) (hd : DRF l σ)
    (hf : ∀ sched f, Run l (l.initial σ) sched f → ¬ Fault l f)
    (hp : ∀ sched f, Run l (l.initial σ) sched f → Complete f → spec f.toMachine) :
    ImplementsAll (wrapLaunch l) σ (fun f => spec f.toMachine) := by
  refine ⟨⟨hs, wrap_drf hd, wrap_not_fault hf⟩, fun sched f run hc => ?_⟩
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel σ) run
  rw [hR.1]
  exact hp sched f' run' (wrap_complete hR hc)

end Wrap

#axiomsClean run_reach
#axiomsClean program_owner
#axiomsClean wrap_footprints
#axiomsClean wrap_groups
#axiomsClean wrap_step_sim
#axiomsClean wrap_run_sim
#axiomsClean wrap_step_rev
#axiomsClean wrap_run_rev_initial
#axiomsClean wrap_fault_transfer
#axiomsClean wrap_soundLaunch
#axiomsClean wrap_drf
#axiomsClean wrap_not_fault
#axiomsClean wrap_completes
#axiomsClean wrap_implementsAll

#print axioms run_reach
#print axioms program_owner
#print axioms wrap_footprints
#print axioms wrap_groups
#print axioms wrap_step_sim
#print axioms wrap_run_sim
#print axioms wrap_complete
#print axioms wrap_step_own
#print axioms wrap_step_rev
#print axioms wrap_run_rev
#print axioms wrap_run_rev_initial
#print axioms wrap_complete_rev
#print axioms wrap_fault_transfer
#print axioms wrap_localNext
#print axioms wrap_pidLength
#print axioms wrap_nestedPath
#print axioms wrap_uniqueThreadPath
#print axioms wrap_rosters
#print axioms wrap_soundLaunch
#print axioms wrap_drf
#print axioms wrap_not_fault
#print axioms wrap_completes
#print axioms wrap_implementsAll

#print axioms fireGroup_history
#print axioms gen_fire
#print axioms gen_fireGroup
#print axioms noRunSeg_footprintSound
#print axioms optionRel_none
#print axioms optionRel_none_iff
#print axioms optionRel_some
#print axioms optionRel_some_r
#print axioms runReach_initial
#print axioms runReach_step
#print axioms within_self'
#print axioms wrap_fire
#print axioms wrap_fireGroup
#print axioms wrap_initial_own
#print axioms wrap_initial_rel
#print axioms wrap_next_own
#print axioms wrap_next_rel
#print axioms wrap_run_own
#print axioms wrap_running
#print axioms wrap_segment_not
#print axioms wrap_segment_own
#print axioms wrap_start_isSome

end VeriTile.Bench.DeepEP.ReachWrap
