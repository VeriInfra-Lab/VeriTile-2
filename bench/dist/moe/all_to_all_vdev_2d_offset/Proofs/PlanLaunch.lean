import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), step 2 support: straight-line plan launches and their `SoundLaunch`

A *plan launch* gives every active agent a straight-line program: a list of cuts
(`Step`: a segment, then one event group) and a last segment before it returns. This is the
shape of D3's `RepairedModel.d3Launch`, generalized in two ways that the D2 model needs:

* a cut may fire a multi-event group (`Step.tail`), so K11's CAS groups fit;
* the agents and their plans are an arbitrary function `plan : Agent → Option Plan`, so a
  component (the SIMT region of `LaunchModel`) can add agents of its own, threads included.

**`plan_sound`.** A plan launch is a `SoundLaunch` (all seven fields, including M2's
`RosterDiscipline` on every reachable trace) when every plan satisfies `PlanOk`: footprint-sound
segments of its own agent, emissions by its own agent, CAS-shaped groups, a CTA pid of length 1,
transfers whose completions write no barrier counter, and barrier discipline of its own event
list (`BarrierOk`). `BarrierOk` depends only on the barrier events of the list
(`barrierOk_of_filter`), so a plan whose middle part has a data-dependent length is checked on
its fixed barrier skeleton.

The segment kits `idleSeg`, `readOnlySeg` and `copySeg` (a CTA copies cells, the cw writeback)
are footprint-sound. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.PlanLaunch
open VeriTile.Dist VeriTile.Triton
attribute [local instance] Classical.propDecidable

/-! ## 1. Segments -/

/-- A segment that reads and writes nothing. -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

/-- A segment that reads the cells `R` (address arithmetic and loads) and writes nothing. -/
def readOnlySeg (a : Agent) (R : Set Addr) : Segment where
  agent := a
  run := some
  reads _ := R
  writes _ := ∅

theorem readOnlySeg_footprintSound (a : Agent) (R : Set Addr) :
    (readOnlySeg a R).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block σ c.rank c.pid).symm
    | group c g => exact (DistState.setSubView_subView σ (.group c g)).symm
    | thread c g t => exact (DistState.setSubView_subView σ (.thread c g t)).symm
  reads_determine σ₁ σ₂ _ hloc :=
    ⟨rfl, rfl, fun _ h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound :=
  readOnlySeg_footprintSound a ∅

/-- The memory of CTA `c` after copying, for every visible cell `p ∈ W`, the cell `src p`. -/
noncomputable def copyMem (c : Cta) (W : Set Addr) (src : Addr → Addr) (σ : DistState) :
    RegionName → Nat → MemCell :=
  fun n i => if ViewName.address (.cta c) n i ∈ W then σ.cell (src (ViewName.address (.cta c) n i))
    else (σ.view (.cta c)).mem n i

/-- CTA `c` sets every cell `p ∈ W` to the old content of `src p` (one loop of plain loads and
stores without events, as the cw writeback). Reads `src '' W`, writes `W`. -/
noncomputable def copySeg (c : Cta) (W : Set Addr) (src : Addr → Addr) : Segment where
  agent := .cta c
  run σ := some (σ.setView (.cta c) { σ.view (.cta c) with mem := copyMem c W src σ })
  reads _ := src '' W
  writes _ := W

private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

/-- The cells of the state after a CTA writes back memory `m`. -/
theorem cell_setView_cta (σ : DistState) (c : Cta) (b : BlockState) (p : Addr) :
    (σ.setView (.cta c) b).cell p =
      if h : ViewName.Visible (.cta c) p then b.mem (ViewName.name (.cta c) p h) p.offset
      else σ.cell p := by
  change (σ.setSubView (.cta c) b).cell p = _
  split
  · rename_i h; exact DistState.cell_setSubView_of_visible σ rfl b p h
  · rename_i h; exact DistState.cell_setSubView_of_not_visible σ _ b p h

theorem copySeg_cell (c : Cta) (W : Set Addr) (src : Addr → Addr) (σ : DistState) (p : Addr)
    (hW : ∀ q ∈ W, ViewName.Visible (.cta c) q) :
    (σ.setView (.cta c) { σ.view (.cta c) with mem := copyMem c W src σ }).cell p =
      if p ∈ W then σ.cell (src p) else σ.cell p := by
  rw [cell_setView_cta]
  split
  · rename_i hv
    simp only [copyMem, ViewName.address_name]
    split
    · rfl
    · exact DistState.subView_mem_visible σ rfl p hv
  · rename_i hv
    rw [if_neg (fun hp => hv (hW p hp))]

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := m }) := by
  let b : BlockState := { σ.view (.cta c) with mem := m }
  change { σ.subView (.cta c) with mem := ((σ.setSubView (.cta c) b).subView (.cta c)).mem } =
    (σ.setSubView (.cta c) b).subView (.cta c)
  rw [DistState.subView_setSubView σ (a := .cta c) (c := c) rfl b]
  have hpids : (σ.subView (.cta c)).pids = DistState.programIds c.pid :=
    DistState.subView_pids σ (a := .cta c) (c := c) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : BlockState)
    (a : Agent) (hne : a ≠ .cta c) :
    DistState.SameLocal a σ (σ.setView (.cta c) b) := by
  have hctx : (σ.setSubView (.cta c) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := .cta c) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c' =>
    change { σ.subView (.cta c') with mem := ((σ.setSubView (.cta c) b).subView (.cta c')).mem } =
      (σ.setSubView (.cta c) b).subView (.cta c')
    have hp1 := DistState.subView_pids σ (a := .cta c') (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .cta c') (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c' g =>
    change { σ.subView (.group c' g) with mem := ((σ.setSubView (.cta c) b).subView (.group c' g)).mem } =
      (σ.setSubView (.cta c) b).subView (.group c' g)
    have hp1 := DistState.subView_pids σ (a := .group c' g) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .group c' g) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c' g t =>
    change { σ.subView (.thread c' g t) with mem := ((σ.setSubView (.cta c) b).subView (.thread c' g t)).mem } =
      (σ.setSubView (.cta c) b).subView (.thread c' g t)
    have hp1 := DistState.subView_pids σ (a := .thread c' g t) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .thread c' g t) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

private theorem sameLocal_setView_pair (σ₁ σ₂ : DistState) (c : Cta)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (.cta c) σ₁ σ₂) :
    DistState.SameLocal (.cta c)
      (σ₁.setView (.cta c) { σ₁.view (.cta c) with mem := m₁ })
      (σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }) := by
  have h1 := sameLocal_setView_self σ₁ c m₁
  have h2 := sameLocal_setView_self σ₂ c m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with mem := ((σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }).view (.cta c)).mem }) h1
  have hml := congrArg (fun b => { b with mem := ((σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }).view (.cta c)).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

private theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem copySeg_footprintSound (c : Cta) (W : Set Addr) (src : Addr → Addr)
    (hW : ∀ q ∈ W, ViewName.Visible (.cta c) q) : (copySeg c W src).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    have hp' : p ∉ W := hp
    rw [copySeg_cell c W src σ p hW, if_neg hp']
  confined σ σ' h := by
    cases h
    exact ⟨⟨_, rfl⟩, fun a ha _ => sameLocal_setView_other σ c _ a
      (fun he => ha (he ▸ within_refl _))⟩
  reads_determine σ₁ σ₂ hagree hloc := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    refine ⟨_, rfl, fun p hp => ?_, sameLocal_setView_pair σ₁ σ₂ c _ _ hloc⟩
    have hp' : p ∈ W := hp
    rw [copySeg_cell c W src σ₁ p hW, copySeg_cell c W src σ₂ p hW, if_pos hp', if_pos hp']
    exact hagree _ ⟨p, hp, rfl⟩

/-! ## 2. Plans and the plan launch -/

/-- One cut of a straight-line program: a segment, then one event group. -/
structure Step where
  seg : Segment
  head : Emission
  tail : List Emission := []

/-- The emissions of a cut's group, in order. -/
def Step.emits (st : Step) : List Emission := st.head :: st.tail

/-- The program of an active agent: its cuts, then the last segment before it returns. -/
structure Plan where
  steps : List Step
  last : Segment

/-- The emissions of a list of cuts, in order. -/
def flat (steps : List Step) : List Emission := steps.flatMap Step.emits

/-- The launch in which agent `a` runs `plan a` (and is inactive when it is `none`). Every rank
has a one-dimensional grid, no abstract counter starts above `0`. -/
noncomputable def planLaunch (plan : Agent → Option Plan) (symm : RegionName → Bool)
    (reach : ShmemReach) (roster : Counter → Option (List Agent)) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc => match plan a with
        | none => idleSeg a
        | some pl => match pl.steps[pc]? with
          | some st => st.seg
          | none => pl.last
      next := fun pc _ => match plan a with
        | none => .finish
        | some pl => match pl.steps[pc]? with
          | some st => .emitGroup st.head st.tail (fun _ => pc + 1)
          | none => .finish }
  start a := (plan a).map fun _ => 0
  symm := symm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := roster
  cells := w

/-! ## 3. Barrier discipline of one agent's event list -/

/-- Number of writes of counter `c` in `evs` (the arrivals, for a barrier counter). -/
def arrivalsIn (evs : List Event) (c : Counter) : Nat :=
  evs.countP fun e => decide (e.bump?.map Bump.counter = some c)

/-- M2's roster and phase discipline (R-a, R-b, R-c of `RosterDiscipline`) for the events
`evs` of one agent `a`, each checked against the events before it. -/
def BarrierOk (roster : Counter → Option (List Agent)) (a : Agent) (evs : List Event) : Prop :=
  ∀ k e, evs[k]? = some e → ∀ c, c.IsBarrier →
    (∀ b, e.bump? = some b → b.counter = c →
      ∃ members m, roster c = some members ∧ members.Nodup ∧ a ∈ members ∧
        b = ⟨c, .add, 1, m⟩ ∧
        (arrivalsIn (evs.take k) c = 0 ∨
          ∃ m', Event.wait c .ge (arrivalsIn (evs.take k) c * members.length) m' ∈ evs.take k)) ∧
    (∀ cmp n m members, e = .wait c cmp n m → roster c = some members →
      a ∈ members ∧ cmp = .ge ∧ 0 < arrivalsIn (evs.take k) c ∧
        n = arrivalsIn (evs.take k) c * members.length)

/-- A barrier (phase or rendezvous) counter, as a `Bool`. -/
def isBarC : Counter → Bool
  | .phase .. | .rendezvous .. => true
  | _ => false

theorem isBarC_iff (c : Counter) : isBarC c = true ↔ c.IsBarrier := by
  cases c <;> simp [isBarC, Counter.IsBarrier]

/-- An event that writes or waits on a barrier counter. -/
def isBarEv (e : Event) : Bool :=
  (match e.bump? with | some b => isBarC b.counter | none => false) ||
    (match e with | .wait c _ _ _ => isBarC c | _ => false)

theorem not_bump_of_isBarEv {e : Event} (h : isBarEv e = false) {b : Bump}
    (hb : e.bump? = some b) : ¬ b.counter.IsBarrier := by
  rw [← isBarC_iff]; simp [isBarEv, hb] at h; simp [h]

theorem not_wait_of_isBarEv {e : Event} (h : isBarEv e = false) {c cmp n m}
    (hw : e = .wait c cmp n m) : ¬ c.IsBarrier := by
  subst hw; rw [← isBarC_iff]; simp [isBarEv, Event.bump?] at h; simp [h]

private theorem arrivalsIn_filter (evs : List Event) {c : Counter} (hc : c.IsBarrier) :
    arrivalsIn (evs.filter isBarEv) c = arrivalsIn evs c := by
  unfold arrivalsIn
  rw [List.countP_filter]
  congr 1; funext e
  by_cases h : e.bump?.map Bump.counter = some c
  · obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    have : isBarEv e = true := by
      simp [isBarEv, hb, (isBarC_iff _).mpr hc]
    simp [hb, this]
  · simp [h]

/-- Barrier discipline is a property of the barrier events alone. -/
theorem barrierOk_of_filter {roster : Counter → Option (List Agent)} {a : Agent} {evs : List Event}
    (h : BarrierOk roster a (evs.filter isBarEv)) : BarrierOk roster a evs := by
  intro k e hk c hc
  have hkl : k < evs.length := (List.getElem?_eq_some_iff.mp hk).1
  have hsplit : evs = evs.take k ++ e :: evs.drop (k + 1) := by
    have := List.getElem?_eq_some_iff.mp hk
    conv_lhs => rw [← List.take_append_drop k evs]
    rw [List.drop_eq_getElem_cons hkl, this.2]
  cases hbe : isBarEv e
  · exact ⟨fun b hb hbc => absurd (hbc ▸ hc) (not_bump_of_isBarEv hbe hb),
      fun _ _ _ _ hw _ => absurd hc (not_wait_of_isBarEv hbe hw)⟩
  · set j := ((evs.take k).filter isBarEv).length
    have hf : evs.filter isBarEv = (evs.take k).filter isBarEv ++ e :: (evs.drop (k + 1)).filter isBarEv := by
      conv_lhs => rw [hsplit]
      simp [List.filter_append, hbe]
    have hj : (evs.filter isBarEv)[j]? = some e := by
      rw [hf]; simp [j]
    have htake : (evs.filter isBarEv).take j = (evs.take k).filter isBarEv := by
      rw [hf]; simp [j]
    obtain ⟨hbump, hwait⟩ := h j e hj c hc
    rw [htake, arrivalsIn_filter _ hc] at hbump hwait
    refine ⟨fun b hb hbc => ?_, hwait⟩
    obtain ⟨members, m, hr, hnd, hmem, hbeq, hprev⟩ := hbump b hb hbc
    refine ⟨members, m, hr, hnd, hmem, hbeq, hprev.imp id fun ⟨m', hm'⟩ => ⟨m', ?_⟩⟩
    exact (List.mem_filter.mp hm').1

/-- An event that writes or waits on counter `c`. -/
def Touches (e : Event) (c : Counter) : Prop :=
  e.bump?.map Bump.counter = some c ∨ ∃ cmp n m, e = .wait c cmp n m

/-- Barrier discipline of a concatenation whose second part touches only barrier counters
the first part never arrives at (per-counter split). -/
theorem barrierOk_append {roster : Counter → Option (List Agent)} {a : Agent} {xs ys : List Event}
    (hx : BarrierOk roster a xs) (hy : BarrierOk roster a ys)
    (hsep : ∀ e ∈ ys, ∀ c, c.IsBarrier → Touches e c → arrivalsIn xs c = 0) :
    BarrierOk roster a (xs ++ ys) := by
  intro k e hk c hc
  by_cases hkx : k < xs.length
  · rw [List.getElem?_append_left hkx] at hk
    rw [List.take_append_of_le_length (Nat.le_of_lt hkx)]
    exact hx k e hk c hc
  · obtain ⟨j, rfl⟩ : ∃ j, k = xs.length + j := ⟨k - xs.length, by omega⟩
    rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left] at hk
    have he : e ∈ ys := List.mem_of_getElem? hk
    have htk : (xs ++ ys).take (xs.length + j) = xs ++ ys.take j := by simp [List.take_append]
    have harr : ∀ c, arrivalsIn xs c = 0 → arrivalsIn (xs ++ ys.take j) c = arrivalsIn (ys.take j) c := by
      intro c h0; simp only [arrivalsIn, List.countP_append] at h0 ⊢; omega
    obtain ⟨hb, hw⟩ := hy j e hk c hc
    refine ⟨fun b hbe hbc => ?_, fun cmp n m members hwe hr => ?_⟩
    · have h0 := hsep e he c hc (.inl (by rw [hbe, ← hbc]; rfl))
      obtain ⟨ms, mo, hr, hnd, hmem, hbeq, hprev⟩ := hb b hbe hbc
      refine ⟨ms, mo, hr, hnd, hmem, hbeq, ?_⟩
      rw [htk, harr c h0]
      exact hprev.imp id fun ⟨m', hm'⟩ => ⟨m', List.mem_append_right _ hm'⟩
    · have h0 := hsep e he c hc (.inr ⟨cmp, n, m, hwe⟩)
      rw [htk, harr c h0]
      exact hw cmp n m members hwe hr

/-- An event that touches a barrier counter is a barrier event. -/
theorem isBarEv_of_touches {e : Event} {c : Counter} (hc : c.IsBarrier) (h : Touches e c) :
    isBarEv e = true := by
  have hb := (isBarC_iff c).mpr hc
  rcases h with h | ⟨cmp, n, mo, rfl⟩
  · obtain ⟨b, hb', rfl⟩ := Option.map_eq_some_iff.mp h
    simp [isBarEv, hb', hb]
  · simp [isBarEv, Event.bump?, hb]

/-! ## 4. Well-formed plans and `plan_sound` -/

/-- The events of a list of cuts. -/
def evsOf (steps : List Step) : List Event := (flat steps).map Emission.event

/-- What `plan_sound` asks of one active agent's plan. -/
structure PlanOk (roster : Counter → Option (List Agent)) (a : Agent) (pl : Plan) : Prop where
  steps : ∀ st ∈ pl.steps, st.seg.FootprintSound ∧ st.seg.agent = a ∧
    (∀ x ∈ st.emits, x.actor = a) ∧ CASGroup st.head st.tail
  last : pl.last.FootprintSound
  pid : ∀ c, a.cta? = some c → c.pid.length = 1
  transfers : ∀ st ∈ pl.steps, ∀ x ∈ st.emits, ∀ t b, x.event = .initiate t →
    t.completion = some b → ¬ b.counter.IsBarrier
  barriers : BarrierOk roster a (evsOf pl.steps)

/-- Emissions issued by program `a` in `h`, in order. -/
def progEmits (h : History) (a : Agent) : List Emission :=
  h.filterMap fun
    | .issued b x => if b = a then some x else none
    | _ => none

theorem progEmits_append (h₁ h₂ : History) (a : Agent) :
    progEmits (h₁ ++ h₂) a = progEmits h₁ a ++ progEmits h₂ a := by
  simp [progEmits, List.filterMap_append]

theorem flat_take_succ {steps : List Step} {k : Nat} {st : Step} (h : steps[k]? = some st) :
    flat (steps.take (k + 1)) = flat (steps.take k) ++ st.emits := by
  have hk := List.getElem?_eq_some_iff.mp h
  rw [List.take_succ_eq_append_getElem hk.1]
  simp [flat, List.flatMap_append, hk.2]

/-- The cursor and history invariant of a plan launch. -/
structure Inv (plan : Agent → Option Plan) (l : Launch Nat) (s : Config Nat) : Prop where
  cursor : ∀ a, match s.pc a with
    | none => (plan a = none ∧ progEmits s.history a = []) ∨
      ∃ pl, plan a = some pl ∧ progEmits s.history a = flat pl.steps
    | some (.ready k) => ∃ pl, plan a = some pl ∧ k ≤ pl.steps.length ∧
      progEmits s.history a = flat (pl.steps.take k)
    | some (.waiting h t cont) => ∃ pl k st, plan a = some pl ∧ pl.steps[k]? = some st ∧
      h = st.head ∧ t = st.tail ∧ cont = (fun _ => k + 1) ∧
      progEmits s.history a = flat (pl.steps.take k)
  owner : ∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a
  pending : ∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier
  delivered : ∀ o ∈ s.history, ∀ a t st b, o = .delivered a t st → t.completion = some b →
    ¬ b.counter.IsBarrier
  rosters : RosterDiscipline l s.trace

private theorem fireGroup_effect {l : Launch Nat} {a : Agent} {m f : Machine} {xs vs}
    (g : FireGroup l a m xs f vs) :
    f.history = m.history ++ xs.map (Occurrence.issued a) ∧
      ∀ o ∈ f.pending, o ∈ m.pending ∨ ∃ x ∈ xs, x.event = .initiate o.transfer := by
  induction g with
  | nil => exact ⟨by simp, fun o ho => .inl ho⟩
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    obtain ⟨hh, hp⟩ := ih
    refine ⟨by rw [hh]; simp, fun o ho => ?_⟩
    rcases hp o ho with h | ⟨y, hy, e⟩
    · cases fire with
      | initiate b t _ =>
        rcases List.mem_cons.mp h with rfl | h
        · exact .inr ⟨_, List.mem_cons_self .., rfl⟩
        · exact .inl h
      | _ => exact .inl h
    · exact .inr ⟨y, List.mem_cons_of_mem _ hy, e⟩

private theorem trace_arrivals {plan : Agent → Option Plan} {l : Launch Nat} {s : Config Nat}
    (hinv : Inv plan l s) (a : Agent) {c : Counter} (hc : c.IsBarrier) :
    Trace.arrivals s.trace a c = arrivalsIn ((progEmits s.history a).map Emission.event) c := by
  unfold Trace.arrivals Machine.trace progEmits arrivalsIn
  have hown := hinv.owner
  have hdel := hinv.delivered
  clear hinv
  generalize s.history = hist at hown hdel ⊢
  induction hist with
  | nil => rfl
  | cons o os ih =>
    specialize ih (fun o' ho' => hown o' (List.mem_cons_of_mem _ ho'))
      (fun o' ho' => hdel o' (List.mem_cons_of_mem _ ho'))
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a' t st =>
      have hnb : ¬ (a' = a ∧ (Event.complete t).bump?.map Bump.counter = some c) := by
        rintro ⟨_, hb⟩
        simp only [Event.bump?, Option.map_eq_some_iff] at hb
        obtain ⟨b, htb, rfl⟩ := hb
        exact hdel (.delivered a' t st) List.mem_cons_self a' t st b rfl htb hc
      simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
      rw [if_neg (by simpa using hnb)]
      exact ih
    | issued prog e =>
      have heq : e.actor = prog := hown (.issued prog e) List.mem_cons_self prog rfl
      by_cases hp : prog = a
      · subst hp
        simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.map_cons,
          List.countP_cons, heq, true_and]
        exact congrArg (· + _) ih
      · simp only [List.filterMap_cons, Occurrence.event?, hp, ↓reduceIte, List.countP_cons, heq,
          false_and, decide_false]
        simpa using ih

private theorem mem_trace_of_progEmits {plan : Agent → Option Plan} {l : Launch Nat} {s : Config Nat}
    (hinv : Inv plan l s) {a : Agent} {x : Emission} (hx : x ∈ progEmits s.history a) :
    (a, x.event) ∈ s.trace := by
  obtain ⟨o, ho, hsome⟩ := List.mem_filterMap.mp hx
  cases o with
  | segment _ _ _ => simp at hsome
  | delivered _ _ _ => simp at hsome
  | issued prog y =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hsome
    obtain ⟨rfl, hyx⟩ := hsome
    subst hyx
    have hact : y.actor = prog := hinv.owner _ ho prog rfl
    exact List.mem_filterMap.mpr ⟨.issued prog y, ho, by simp [Occurrence.event?, hact]⟩

private theorem rosterDiscipline_append_one {l : Launch Nat} {tr : Trace} {x : Agent × Event}
    (hpre : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq
  cases post using List.reverseRecOn with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := by simpa using heq
    have htr : tr = pre := List.append_inj_left' heq' rfl
    have hxy : x = y := (List.cons.inj (List.append_inj_right' heq' rfl)).1
    subst htr; subst hxy
    exact hnew
  | append_singleton post' z =>
    have heq' : tr ++ [x] = (pre ++ y :: post') ++ [z] := by
      simpa [List.append_assoc] using heq
    exact hpre pre y post' (List.append_inj_left' heq' rfl)

/-- The tail of a CAS group writes a memory word: it neither writes nor waits on a barrier. -/
private theorem casGroup_tail_quiet {h : Emission} {t : List Emission} (g : CASGroup h t) :
    ∀ x ∈ t, (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, x.event = .wait c cmp n m → ¬ c.IsBarrier := by
  rcases g with rfl | ⟨a, p, e, nx, sc, ro, wo, -, rfl, -, -⟩
  · simp
  · intro x hx
    simp only [List.mem_singleton] at hx; subst hx
    refine ⟨fun b hb => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb
    simp [Counter.IsBarrier]

theorem plan_inv {plan : Agent → Option Plan} {symm reach roster w}
    (ok : ∀ a pl, plan a = some pl → PlanOk roster a pl)
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (planLaunch plan symm reach roster w) ((planLaunch plan symm reach roster w).initial init) sched f) :
    Inv plan (planLaunch plan symm reach roster w) f := by
  set l := planLaunch plan symm reach roster w
  suffices h : ∀ {s t : Config Nat} {cs}, Run l s cs t → Inv plan l s → Inv plan l t by
    refine h run ⟨fun a => ?_, ?_, ?_, ?_, ?_⟩
    · simp only [Launch.initial, l, planLaunch]
      cases hp : plan a with
      | none => simp [progEmits]
      | some pl => exact ⟨pl, rfl, Nat.zero_le _, by simp [progEmits, flat]⟩
    · intro o ho; simp [Launch.initial] at ho
    · intro o ho; simp [Launch.initial] at ho
    · intro o ho; simp [Launch.initial] at ho
    · intro pre x post heq; simp [Launch.initial, Machine.trace] at heq
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    intro hinv
    apply ih
    cases stp with
    | @segment a pc seg mem atPC hcode hown _ _ =>
      have hpa := hinv.cursor a
      rw [atPC] at hpa
      obtain ⟨pl, hpl, hle, hpref⟩ := hpa
      refine ⟨fun b => ?_, ?_, hinv.pending, ?_, ?_⟩
      · by_cases hba : b = a
        · subst hba
          simp only [Function.update_self, l, planLaunch, hpl]
          cases hget : pl.steps[pc]? with
          | none =>
            simp only [Next.cursor]
            right
            have heqLen : pc = pl.steps.length := by
              have := List.getElem?_eq_none_iff.mp hget; omega
            refine ⟨pl, rfl, ?_⟩
            rw [progEmits_append, hpref, heqLen, List.take_length]
            simp [progEmits]
          | some st =>
            simp only [Next.cursor]
            exact ⟨pl, pc, st, rfl, hget, rfl, rfl, rfl, by rw [progEmits_append, hpref]; simp [progEmits]⟩
        · simp only [Function.update_of_ne hba]
          have hpb := hinv.cursor b
          cases hpc : s.pc b with
          | none => rw [hpc] at hpb; simpa [progEmits_append, progEmits] using hpb
          | some cur => rw [hpc] at hpb; cases cur <;> simpa [progEmits_append, progEmits] using hpb
      · intro o ho b hprog
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hinv.owner o ho b hprog
        · simp only [Occurrence.program?, Option.some.injEq] at hprog
          subst hprog; rfl
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hinv.delivered o ho
        · intro _ _ _ _ h; cases h
      · simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hinv.rosters
    | @fire a h tl k final values atPC owned events =>
      have hpa := hinv.cursor a
      rw [atPC] at hpa
      obtain ⟨pl, idx, st, hpl, hget, rfl, rfl, rfl, hpref⟩ := hpa
      have hok := ok a pl hpl
      have hmem := List.mem_of_getElem? hget
      obtain ⟨-, -, hact, hcas⟩ := hok.steps st hmem
      obtain ⟨hhist, hpend⟩ := fireGroup_effect events
      have hidxLt : idx < pl.steps.length := (List.getElem?_eq_some_iff.mp hget).1
      have hprogA : progEmits final.history a = flat (pl.steps.take (idx + 1)) := by
        rw [hhist, progEmits_append, hpref, flat_take_succ hget]
        congr 1
        simp [progEmits, Step.emits, List.filterMap_map]
      have hprogB : ∀ b, b ≠ a → progEmits final.history b = progEmits s.history b := by
        intro b hba
        rw [hhist, progEmits_append]
        simp [progEmits, List.filterMap_map, Ne.symm hba]
      refine ⟨fun b => ?_, ?_, ?_, ?_, ?_⟩
      · by_cases hba : b = a
        · subst hba
          simp only [Function.update_self]
          exact ⟨pl, hpl, hidxLt, hprogA⟩
        · simp only [Function.update_of_ne hba]
          rw [hprogB b hba]
          exact hinv.cursor b
      · intro o ho b hprog
        rw [hhist] at ho
        simp only [List.mem_append, List.mem_map] at ho
        rcases ho with ho | ⟨x, hx, rfl⟩
        · exact hinv.owner o ho b hprog
        · simp only [Occurrence.program?, Option.some.injEq] at hprog
          subst hprog; exact hact x hx
      · intro o ho b hb
        rcases hpend o ho with h | ⟨x, hx, hxe⟩
        · exact hinv.pending o h b hb
        · exact hok.transfers st hmem x hx o.transfer b hxe hb
      · intro o ho
        rw [hhist] at ho
        simp only [List.mem_append, List.mem_map] at ho
        rcases ho with ho | ⟨x, _, rfl⟩
        · exact hinv.delivered o ho
        · intro _ _ _ _ h; cases h
      · -- the trace grows by the head, then by the CAS tail
        have htr : final.trace = s.trace ++ [(a, st.head.event)] ++
            st.tail.map (fun x => (x.actor, x.event)) := by
          simp only [Machine.trace, hhist, List.filterMap_append, List.filterMap_map]
          simp [Occurrence.event?, hact st.head List.mem_cons_self]
        rw [htr]
        apply RosterDiscipline.append_quiet
        · apply rosterDiscipline_append_one hinv.rosters
          intro c hc
          have hk : (evsOf pl.steps)[(flat (pl.steps.take idx)).length]? = some st.head.event := by
            have hpre : flat (pl.steps.take idx) ++ st.emits <+: flat pl.steps := by
              rw [← flat_take_succ hget]
              exact (List.take_prefix _ _).flatMap _
            obtain ⟨rest, hrest⟩ := hpre
            simp [evsOf, ← hrest, Step.emits]
          have htk : (evsOf pl.steps).take (flat (pl.steps.take idx)).length =
              (flat (pl.steps.take idx)).map Emission.event := by
            have hpre : flat (pl.steps.take idx) <+: flat pl.steps :=
              (List.take_prefix _ _).flatMap _
            obtain ⟨rest, hrest⟩ := hpre
            simp [evsOf, ← hrest]
          obtain ⟨hbump, hwait⟩ := hok.barriers _ _ hk c hc
          rw [htk] at hbump hwait
          have harr : Trace.arrivals s.trace a c =
              arrivalsIn ((flat (pl.steps.take idx)).map Emission.event) c := by
            rw [trace_arrivals hinv a hc, hpref]
          refine ⟨fun b hb hbc => ?_, fun cmp n m members hw hr => ?_⟩
          · obtain ⟨members, mo, hr, hnd, hmemb, hbeq, hprev⟩ := hbump b hb hbc
            refine ⟨members, mo, hr, hnd, ?_, hmemb, hbeq, ?_⟩
            · cases c <;> simp [Counter.IsBarrier] at hc <;> rfl
            · rw [harr]
              rcases hprev with h0 | ⟨m', hm'⟩
              · exact .inl h0
              · right; refine ⟨m', ?_⟩
                obtain ⟨x, hx, hxe⟩ := List.mem_map.mp hm'
                rw [← hxe]
                apply mem_trace_of_progEmits hinv
                rw [hpref]; exact hx
          · rw [harr]; exact hwait cmp n m members hw hr
        · intro x hx
          obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
          exact casGroup_tail_quiet hcas y hy
    | @deliver pre post o b old hout hbound _ _ _ _ _ =>
      have hnb : ¬ b.counter.IsBarrier := hinv.pending o (by rw [hout]; simp) b hbound
      refine ⟨fun a => ?_, ?_, ?_, ?_, ?_⟩
      · have hpa := hinv.cursor a
        cases hpc : s.pc a with
        | none => rw [hpc] at hpa; simpa [progEmits_append, progEmits] using hpa
        | some cur => rw [hpc] at hpa; cases cur <;> simpa [progEmits_append, progEmits] using hpa
      · intro o' ho' a hprog
        simp only [List.mem_append, List.mem_singleton] at ho'
        rcases ho' with ho' | rfl
        · exact hinv.owner o' ho' a hprog
        · simp [Occurrence.program?] at hprog
      · intro o' ho' b' hcomp
        exact hinv.pending o' (by rw [hout]; simp at ho' ⊢; tauto) b' hcomp
      · intro o' ho'
        simp only [List.mem_append, List.mem_singleton] at ho'
        rcases ho' with ho' | rfl
        · exact hinv.delivered o' ho'
        · intro _ _ _ _ heq htb
          cases heq; rw [hbound] at htb; cases htb; exact hnb
      · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?]
        apply RosterDiscipline.append_quiet hinv.rosters
        intro x hx
        simp only [List.mem_singleton] at hx; subst hx
        refine ⟨fun b' hb' => ?_, fun _ _ _ _ hw => by cases hw⟩
        simp only [Event.bump?] at hb'
        rw [hbound] at hb'; cases hb'; exact hnb

/-- **`plan_sound`.** A plan launch whose plans are all `PlanOk` is a `SoundLaunch`. -/
theorem plan_sound {plan : Agent → Option Plan} {symm : RegionName → Bool} {reach : ShmemReach}
    {roster : Counter → Option (List Agent)} {w : CellWrites}
    (ok : ∀ a pl, plan a = some pl → PlanOk roster a pl) :
    SoundLaunch (planLaunch plan symm reach roster w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    dsimp [planLaunch]
    cases hp : plan a with
    | none => exact idleSeg_footprintSound a
    | some pl =>
      cases h : pl.steps[pc]? with
      | none => simp only [h]; exact (ok a pl hp).last
      | some st => simp only [h]; exact ((ok a pl hp).steps st (List.mem_of_getElem? h)).1
  pidLength a c hstart hcta := by
    dsimp [planLaunch] at hstart ⊢
    cases hp : plan a with
    | none => rw [hp] at hstart; cases hstart
    | some pl => exact (ok a pl hp).pid c hcta
  groups a pc _ h t k hnext := by
    dsimp [planLaunch] at hnext
    cases hp : plan a with
    | none => rw [hp] at hnext; cases hnext
    | some pl =>
      rw [hp] at hnext
      cases hg : pl.steps[pc]? with
      | none => simp [hg] at hnext
      | some st =>
        simp only [hg, Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, rfl, _⟩ := hnext
        obtain ⟨-, -, hact, hcas⟩ := (ok a pl hp).steps st (List.mem_of_getElem? hg)
        exact ⟨hcas, fun x hx => (hact x hx) ▸ within_refl a⟩
  nestedPath _ _ _ run x hx y hy a hpx hpy := by
    have hinv := plan_inv ok run
    rw [hinv.owner x hx a hpx, hinv.owner y hy a hpy]
    exact .inl (within_refl a)
  uniqueThreadPath _ _ _ run x hx y hy c g t hxo hyo a b hpx hpy := by
    have hinv := plan_inv ok run
    rw [← hinv.owner x hx a hpx, ← hinv.owner y hy b hpy, hxo, hyo]
  rosters _ _ _ run := (plan_inv ok run).rosters

#axiomsClean copySeg_footprintSound
#axiomsClean barrierOk_of_filter
#axiomsClean barrierOk_append
#axiomsClean isBarEv_of_touches
#axiomsClean plan_inv
#axiomsClean plan_sound

end VeriTile.Bench.AllToAllVdev2DOffset.PlanLaunch
