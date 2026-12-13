/-
VeriTile.TileLang.ParallelGrouped

A5.7 follow-up (#1553): link a thread running its assigned `T.Parallel`
iterations sequentially as one S3 `Segment` (`Parallel.groupSegment`) to
`Parallel.runAll` over those iterations and to the sequential meaning.

Every definition and theorem in this file is unsigned (#1553). Nothing in
`VeriTile/TileLang/Parallel.lean` (#101) is modified.
-/
import VeriTile.TileLang.Parallel
import VeriTile.Meta.StatementAudit

namespace VeriTile.TileLang
open VeriTile.Dist
open VeriTile.Triton (BlockState)

namespace Parallel

/-- Unsigned (#1553). Combine the iterations `is` assigned to agent `a` into a
single segment whose run executes them sequentially via `runAll`, with read and
write footprints given by the unions of the individual iteration footprints. -/
def groupSegment {ι : Type} (a : Agent) (body : Agent → ι → Segment) (is : List ι) : Segment where
  agent := a
  run σ := runAll (is.map (body a)) σ
  reads σ := ⋃ i ∈ is, (body a i).reads σ
  writes σ := ⋃ i ∈ is, (body a i).writes σ

/-- Unsigned (#1553). Running a grouped thread segment executes its assigned
iterations sequentially via `runAll`. -/
theorem groupSegment_run {ι : Type} (a : Agent) (body : Agent → ι → Segment)
    (is : List ι) (σ : DistState) :
    (groupSegment a body is).run σ = runAll (is.map (body a)) σ := rfl

/-- Unsigned (#1553). `runAll` distributes over list concatenation via `Option.bind`. -/
theorem runAll_append (xs ys : List Segment) (σ : DistState) :
    runAll (xs ++ ys) σ = (runAll xs σ).bind (runAll ys) := by
  induction xs generalizing σ with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, runAll, Option.bind_assoc]
    cases x.run σ with
    | none => rfl
    | some σ' => exact ih σ'

/-- Unsigned (#1553). Running a list of grouped thread segments via `runAll`
equals running the flattened list of individual iteration segments. -/
theorem runAll_groupSegments {ι : Type} (body : Agent → ι → Segment)
    (groups : List (Agent × List ι)) (σ : DistState) :
    runAll (groups.map fun g => groupSegment g.1 body g.2) σ =
      runAll (groups.flatMap fun g => g.2.map (body g.1)) σ := by
  induction groups generalizing σ with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.map_cons, List.flatMap_cons, runAll, groupSegment_run, runAll_append]
    cases runAll (g.2.map (body g.1)) σ with
    | none => rfl
    | some σ' => exact ih σ'

/-- Unsigned (#1553). A grouped segment changes memory only when each of its
constituent iterations changes memory only. -/
theorem groupSegment_keepsLocal {ι : Type} {a : Agent} {body : Agent → ι → Segment}
    {is : List ι} (h : ∀ i ∈ is, KeepsLocal (body a i)) :
    KeepsLocal (groupSegment a body is) := by
  intro σ σ' hr
  induction is generalizing σ with
  | nil =>
    simp only [groupSegment, List.map_nil, runAll, Option.some.injEq] at hr
    subst hr
    rfl
  | cons i rest ih =>
    simp only [groupSegment, List.map_cons, runAll] at hr
    cases h₁ : (body a i).run σ with
    | none => simp [h₁] at hr
    | some σ₁ =>
      simp only [h₁, Option.bind_some] at hr
      have h1 : σ₁ = { σ with cell := σ₁.cell } := h i List.mem_cons_self σ σ₁ h₁
      have h2 : σ' = { σ₁ with cell := σ'.cell } :=
        ih (fun j hj => h j (List.mem_cons_of_mem i hj)) σ₁ hr
      rw [h2, h1]

/-! ## Helpers for `groupSegment_footprintSound` -/

private theorem state_ext {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ
  simp only at hn hc hx
  subst hn hc hx
  rfl

private theorem withMem_eq_iff {x y : BlockState} :
    { x with mem := y.mem } = y ↔
      x.regs = y.regs ∧ x.pids = y.pids ∧ x.undef = y.undef ∧ x.numPids = y.numPids := by
  cases x; cases y; simp

private theorem sameLocal_refl (a : Agent) (σ : DistState) : DistState.SameLocal a σ σ := by
  unfold DistState.SameLocal
  rw [withMem_eq_iff]
  exact ⟨rfl, rfl, rfl, rfl⟩

private theorem sameLocal_trans {a : Agent} {σ τ υ : DistState}
    (h : DistState.SameLocal a σ τ) (h' : DistState.SameLocal a τ υ) :
    DistState.SameLocal a σ υ := by
  unfold DistState.SameLocal at *
  rw [withMem_eq_iff] at *
  obtain ⟨h₁, h₂, h₃, h₄⟩ := h
  obtain ⟨h₁', h₂', h₃', h₄'⟩ := h'
  exact ⟨h₁.trans h₁', h₂.trans h₂', h₃.trans h₃', h₄.trans h₄'⟩

private theorem sameLocal_of_keeps {seg : Segment} (h : KeepsLocal seg) (b : Agent)
    {σ σ' : DistState} (hr : seg.run σ = some σ') : DistState.SameLocal b σ σ' := by
  rw [h σ σ' hr]
  cases b <;> rfl

private theorem sameLocal_after {x : Segment} (hx : x.FootprintSound) {b : Agent}
    (h : x.agent ≠ b ∨ KeepsLocal x) {σ σ' : DistState} (hr : x.run σ = some σ') :
    DistState.SameLocal b σ σ' := by
  rcases h with h | h
  · obtain ⟨⟨w, rfl⟩, -⟩ := hx.confined σ σ' hr
    exact DistState.sameLocal_setView_ne σ (Ne.symm h) w
  · exact sameLocal_of_keeps h b hr

private theorem subView_local (σ : DistState) {a : Agent} {c : Cta} (ha : a.cta? = some c) :
    (σ.subView a).regs = (σ.context a).regs ∧
      (σ.subView a).undef = (σ.context a).undef ∧
      (σ.subView a).numPids = (σ.context a).numPids := by
  cases a <;> simp_all [Agent.cta?]
  all_goals exact ⟨rfl, rfl, rfl⟩

private theorem context_setSubView_self (σ : DistState) {a : Agent} {c : Cta}
    (ha : a.cta? = some c) (b : BlockState) :
    (σ.setSubView a b).context a = { σ.context a with regs := b.regs } := by
  have hsub := DistState.subView_setSubView σ ha b
  obtain ⟨hr, hu, hn⟩ := subView_local (σ.setSubView a b) ha
  have hr' : ((σ.setSubView a b).context a).regs = b.regs := by rw [← hr, hsub]
  have hu' : ((σ.setSubView a b).context a).undef = (σ.context a).undef := by rw [← hu, hsub]
  have hn' : ((σ.setSubView a b).context a).numPids = (σ.context a).numPids := by rw [← hn, hsub]
  revert hr' hu' hn'
  cases (σ.setSubView a b).context a
  cases σ.context a
  intro hr' hu' hn'
  simp_all

/-- Writing back `b₂` after `b₁` for the same agent `a` overwrites `b₁` for every
agent kind (rank, CTA, group, or thread). -/
private theorem setView_setView (σ : DistState) (a : Agent) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
  cases ha : a.cta? with
  | none =>
    cases a with
    | rank r => rfl
    | cta _ | group _ _ | thread _ _ _ => simp [Agent.cta?] at ha
  | some c =>
    apply state_ext
    · cases a <;> rfl
    · funext p
      by_cases hp : ViewName.Visible a p
      · rw [DistState.cell_setSubView_of_visible _ ha _ _ hp,
          DistState.cell_setSubView_of_visible _ ha _ _ hp]
      · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
    · funext t
      by_cases ht : t = a
      · subst ht
        rw [context_setSubView_self _ ha, context_setSubView_self _ ha, context_setSubView_self _ ha]
      · rw [DistState.context_setSubView_ne _ ht, DistState.context_setSubView_ne _ ht,
          DistState.context_setSubView_ne _ ht]

private theorem obligation_tail {ι : Type} {it : ι → Segment} {i : ι} {rest : List ι}
    {σ : DistState} (h : Obligation it (i :: rest) σ) : Obligation it rest σ where
  nodup := (List.nodup_cons.mp h.nodup).2
  sound j hj := h.sound j (List.mem_cons_of_mem i hj)
  apart j hj k hk := h.apart j (List.mem_cons_of_mem i hj) k (List.mem_cons_of_mem i hk)
  agents j hj k hk := h.agents j (List.mem_cons_of_mem i hj) k (List.mem_cons_of_mem i hk)

private theorem step_footprints {ι : Type} {it : ι → Segment} {i : ι} {rest : List ι}
    {σ σ₁ : DistState} (h : Obligation it (i :: rest) σ) (hr : (it i).run σ = some σ₁)
    {j : ι} (hj : j ∈ rest) :
    (it j).reads σ₁ = (it j).reads σ ∧ (it j).writes σ₁ = (it j).writes σ := by
  have hi : i ∉ rest := (List.nodup_cons.mp h.nodup).1
  have hij : i ≠ j := fun e => hi (e ▸ hj)
  have hm : j ∈ i :: rest := List.mem_cons_of_mem i hj
  have hsi := h.sound i List.mem_cons_self
  have hsj := h.sound j hm
  have hd : Disjoint ((it i).writes σ) ((it j).reads σ) :=
    (h.apart i List.mem_cons_self j hm hij).mono_right Set.subset_union_left
  have hag : DistState.AgreesOn ((it j).reads σ) σ σ₁ := fun p hp =>
    (hsi.frame σ σ₁ hr p (fun hw => Set.disjoint_left.mp hd hw hp)).symm
  have hl : DistState.SameLocal (it j).agent σ σ₁ :=
    sameLocal_after hsi ((h.agents i List.mem_cons_self j hm hij).imp id (·.1)) hr
  obtain ⟨hR, hW, -⟩ := hsj.reads_determine σ σ₁ hag hl
  exact ⟨hR, hW⟩

/-- Unsigned (#1553). A grouped thread segment has sound footprints when every
constituent iteration runs as agent `a` and the assigned iterations satisfy
`Obligation` in every state. -/
theorem groupSegment_footprintSound {ι : Type} {a : Agent} {body : Agent → ι → Segment}
    {is : List ι} (hagent : ∀ i ∈ is, (body a i).agent = a)
    (hobl : ∀ σ, Obligation (body a) is σ) :
    (groupSegment a body is).FootprintSound := by
  induction is with
  | nil =>
    refine ⟨?_, ?_, ?_⟩
    · intro σ σ' hr p _
      simp only [groupSegment, List.map_nil, runAll, Option.some.injEq] at hr
      subst hr
      rfl
    · intro σ σ' hr
      simp only [groupSegment, List.map_nil, runAll, Option.some.injEq] at hr
      subst hr
      exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun c _ _ => sameLocal_refl c σ⟩
    · intro σ₁ σ₂ _ hl
      refine ⟨by simp [groupSegment], by simp [groupSegment], fun σ₁' hr => ?_⟩
      simp only [groupSegment, List.map_nil, runAll, Option.some.injEq] at hr
      subst hr
      refine ⟨σ₂, rfl, ?_, hl⟩
      intro p hp
      simp [groupSegment] at hp
  | cons i rest ih =>
    have hagent_i : (body a i).agent = a := hagent i List.mem_cons_self
    have hagent_rest : ∀ j ∈ rest, (body a j).agent = a :=
      fun j hj => hagent j (List.mem_cons_of_mem i hj)
    have hobl_rest : ∀ σ, Obligation (body a) rest σ := fun σ => obligation_tail (hobl σ)
    have hsound_rest : (groupSegment a body rest).FootprintSound := ih hagent_rest hobl_rest
    refine ⟨?_, ?_, ?_⟩
    · intro σ σ' hr p hp
      simp only [groupSegment, List.map_cons, runAll] at hr
      cases h₁ : (body a i).run σ with
      | none => simp [h₁] at hr
      | some σ₁ =>
        simp only [h₁, Option.bind_some] at hr
        have hp_i : p ∉ (body a i).writes σ := fun hpi =>
          hp (Set.mem_biUnion List.mem_cons_self hpi)
        have hp_rest : p ∉ (groupSegment a body rest).writes σ₁ := by
          intro hpr
          simp only [groupSegment, Set.mem_iUnion, exists_prop] at hpr
          obtain ⟨j, hj, hpw⟩ := hpr
          rw [(step_footprints (hobl σ) h₁ hj).2] at hpw
          exact hp (Set.mem_biUnion (List.mem_cons_of_mem i hj) hpw)
        have hstep1 := ((hobl σ).sound i List.mem_cons_self).frame σ σ₁ h₁ p hp_i
        have hstep2 := hsound_rest.frame σ₁ σ' hr p hp_rest
        exact hstep2.trans hstep1
    · intro σ σ' hr
      simp only [groupSegment, List.map_cons, runAll] at hr
      cases h₁ : (body a i).run σ with
      | none => simp [h₁] at hr
      | some σ₁ =>
        simp only [h₁, Option.bind_some] at hr
        have hsi := (hobl σ).sound i List.mem_cons_self
        obtain ⟨⟨b₁, hb₁⟩, hloc₁⟩ := hsi.confined σ σ₁ h₁
        obtain ⟨⟨b₂, hb₂⟩, hloc₂⟩ := hsound_rest.confined σ₁ σ' hr
        rw [hagent_i] at hb₁ hloc₁
        refine ⟨⟨b₂, ?_⟩, fun c hc₁ hc₂ =>
          sameLocal_trans (hloc₁ c hc₁ hc₂) (hloc₂ c hc₁ hc₂)⟩
        rw [hb₂, hb₁]
        exact setView_setView σ a b₁ b₂
    · intro σ₁ σ₂ hag hl
      have hfoot : ∀ j ∈ i :: rest,
          (body a j).reads σ₂ = (body a j).reads σ₁ ∧
            (body a j).writes σ₂ = (body a j).writes σ₁ := by
        intro j hj
        have hsj := (hobl σ₁).sound j hj
        have hagj : DistState.AgreesOn ((body a j).reads σ₁) σ₁ σ₂ :=
          fun p hp => hag p (Set.mem_biUnion hj hp)
        have hlj : DistState.SameLocal (body a j).agent σ₁ σ₂ := by
          rw [hagent j hj]; exact hl
        obtain ⟨hR, hW, -⟩ := hsj.reads_determine σ₁ σ₂ hagj hlj
        exact ⟨hR, hW⟩
      have hreads_eq : (groupSegment a body (i :: rest)).reads σ₂ =
          (groupSegment a body (i :: rest)).reads σ₁ := by
        ext p
        simp only [groupSegment, Set.mem_iUnion, exists_prop]
        constructor <;> rintro ⟨j, hj, hp⟩
        · exact ⟨j, hj, (hfoot j hj).1 ▸ hp⟩
        · exact ⟨j, hj, (hfoot j hj).1.symm ▸ hp⟩
      have hwrites_eq : (groupSegment a body (i :: rest)).writes σ₂ =
          (groupSegment a body (i :: rest)).writes σ₁ := by
        ext p
        simp only [groupSegment, Set.mem_iUnion, exists_prop]
        constructor <;> rintro ⟨j, hj, hp⟩
        · exact ⟨j, hj, (hfoot j hj).2 ▸ hp⟩
        · exact ⟨j, hj, (hfoot j hj).2.symm ▸ hp⟩
      refine ⟨hreads_eq, hwrites_eq, fun σ₁' hr => ?_⟩
      simp only [groupSegment, List.map_cons, runAll] at hr ⊢
      cases h₁ : (body a i).run σ₁ with
      | none => simp [h₁] at hr
      | some τ₁ =>
        simp only [h₁, Option.bind_some] at hr
        have hsi := (hobl σ₁).sound i List.mem_cons_self
        have hagi : DistState.AgreesOn ((body a i).reads σ₁) σ₁ σ₂ :=
          fun p hp => hag p (Set.mem_biUnion List.mem_cons_self hp)
        have hli : DistState.SameLocal (body a i).agent σ₁ σ₂ := by
          rw [hagent_i]; exact hl
        obtain ⟨-, hWi, hrun_i⟩ := hsi.reads_determine σ₁ σ₂ hagi hli
        obtain ⟨τ₂, h₁', hag_wi, hl_τ⟩ := hrun_i τ₁ h₁
        rw [hagent_i] at hl_τ
        have hag_rest : DistState.AgreesOn ((groupSegment a body rest).reads τ₁) τ₁ τ₂ := by
          intro p hp
          simp only [groupSegment, Set.mem_iUnion, exists_prop] at hp
          obtain ⟨j, hj, hpr⟩ := hp
          rw [(step_footprints (hobl σ₁) h₁ hj).1] at hpr
          have hij : i ≠ j := fun e => (List.nodup_cons.mp (hobl σ₁).nodup).1 (e ▸ hj)
          have hdisj := (hobl σ₁).apart i List.mem_cons_self j (List.mem_cons_of_mem i hj) hij
          have hp_not_wi₁ : p ∉ (body a i).writes σ₁ :=
            fun hpw => Set.disjoint_left.mp hdisj hpw (Or.inl hpr)
          have hp_not_wi₂ : p ∉ (body a i).writes σ₂ := by
            rw [hWi]; exact hp_not_wi₁
          rw [hsi.frame σ₁ τ₁ h₁ p hp_not_wi₁, hsi.frame σ₂ τ₂ h₁' p hp_not_wi₂]
          exact hag p (Set.mem_biUnion (List.mem_cons_of_mem i hj) hpr)
        obtain ⟨-, -, hrun_rest⟩ := hsound_rest.reads_determine τ₁ τ₂ hag_rest hl_τ
        obtain ⟨σ₂', h₂', hag_wrest, hl'⟩ := hrun_rest σ₁' hr
        refine ⟨σ₂', by simp [h₁']; exact h₂', ?_, hl'⟩
        intro p hp
        simp only [Set.mem_iUnion, exists_prop] at hp
        obtain ⟨j, hj, hpw⟩ := hp
        rcases List.mem_cons.mp hj with hj_eq | hj_rest
        · rw [hj_eq] at hpw
          have hp_not_wrest₁ : p ∉ (groupSegment a body rest).writes τ₁ := by
            intro hpr
            simp only [groupSegment, Set.mem_iUnion, exists_prop] at hpr
            obtain ⟨k, hk, hpk⟩ := hpr
            rw [(step_footprints (hobl σ₁) h₁ hk).2] at hpk
            have hik : i ≠ k := fun e => (List.nodup_cons.mp (hobl σ₁).nodup).1 (e ▸ hk)
            have hdisj := (hobl σ₁).apart i List.mem_cons_self k (List.mem_cons_of_mem i hk) hik
            exact Set.disjoint_left.mp hdisj hpw (Or.inr hpk)
          have hp_not_wrest₂ : p ∉ (groupSegment a body rest).writes τ₂ := by
            intro hpr
            simp only [groupSegment, Set.mem_iUnion, exists_prop] at hpr
            obtain ⟨k, hk, hpk⟩ := hpr
            rw [(step_footprints (hobl σ₂) h₁' hk).2,
              (hfoot k (List.mem_cons_of_mem i hk)).2] at hpk
            have hik : i ≠ k := fun e => (List.nodup_cons.mp (hobl σ₁).nodup).1 (e ▸ hk)
            have hdisj := (hobl σ₁).apart i List.mem_cons_self k (List.mem_cons_of_mem i hk) hik
            exact Set.disjoint_left.mp hdisj hpw (Or.inr hpk)
          rw [hsound_rest.frame τ₁ σ₁' hr p hp_not_wrest₁,
            hsound_rest.frame τ₂ σ₂' h₂' p hp_not_wrest₂]
          exact hag_wi p hpw
        · have hpw' : p ∈ (groupSegment a body rest).writes τ₁ := by
            refine Set.mem_biUnion hj_rest ?_
            rw [(step_footprints (hobl σ₁) h₁ hj_rest).2]
            exact hpw
          exact hag_wrest p hpw'

/-! ## Grouped thread schedules and obligations -/

private theorem perm_flatMap {α β : Type} (f : α → List β) {xs ys : List α}
    (hp : xs.Perm ys) : (xs.flatMap f).Perm (ys.flatMap f) := by
  induction hp with
  | nil => exact List.Perm.nil
  | cons x _ ih => exact List.Perm.append_left (f x) ih
  | swap x y l =>
    simp only [List.flatMap_cons, ← List.append_assoc]
    exact List.Perm.append_right (l.flatMap f) List.perm_append_comm
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

private theorem flatMap_map_eq {ι : Type} (body : Agent → ι → Segment) (assign : ι → Agent)
    {groups : List (Agent × List ι)} (hassign : ∀ g ∈ groups, ∀ i ∈ g.2, assign i = g.1) :
    (groups.flatMap fun g => g.2.map (body g.1)) =
      (groups.flatMap (·.2)).map (fun i => body (assign i) i) := by
  induction groups with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.flatMap_cons, List.map_append]
    have hg : g.2.map (body g.1) = g.2.map (fun i => body (assign i) i) := by
      apply List.map_congr_left
      intro i hi
      rw [hassign g List.mem_cons_self i hi]
    rw [hg, ih (fun g' hg' => hassign g' (List.mem_cons_of_mem g hg'))]

private theorem nodup_of_flatMap_nodup {ι : Type} {groups : List (Agent × List ι)}
    (hflat : (groups.flatMap (·.2)).Nodup) {g : Agent × List ι} (hg : g ∈ groups) :
    g.2.Nodup := by
  induction groups with
  | nil => cases hg
  | cons x gs ih =>
    simp only [List.flatMap_cons, List.nodup_append] at hflat
    rcases List.mem_cons.mp hg with rfl | hgs
    · exact hflat.1
    · exact ih hflat.2.1 hgs

private theorem disjoint_of_flatMap_nodup {ι : Type} {groups : List (Agent × List ι)}
    (hnd : groups.Nodup) (hflat : (groups.flatMap (·.2)).Nodup)
    {g₁ g₂ : Agent × List ι} (hg₁ : g₁ ∈ groups) (hg₂ : g₂ ∈ groups) (hne : g₁ ≠ g₂)
    {i j : ι} (hi : i ∈ g₁.2) (hj : j ∈ g₂.2) : i ≠ j := by
  induction groups with
  | nil => cases hg₁
  | cons x gs ih =>
    obtain ⟨hx, hgs⟩ := List.nodup_cons.mp hnd
    simp only [List.flatMap_cons, List.nodup_append] at hflat
    obtain ⟨-, hflat_gs, hdisj⟩ := hflat
    rcases List.mem_cons.mp hg₁ with rfl | hg₁' <;> rcases List.mem_cons.mp hg₂ with rfl | hg₂'
    · exact absurd rfl hne
    · exact hdisj i hi j (List.mem_flatMap.mpr ⟨g₂, hg₂', hj⟩)
    · exact (hdisj j hj i (List.mem_flatMap.mpr ⟨g₁, hg₁', hi⟩)).symm
    · exact ih hgs hflat_gs hg₁' hg₂'

private theorem obligation_sublist {ι : Type} {body : Agent → ι → Segment} {assign : ι → Agent}
    {a : Agent} {idx is : List ι} {τ : DistState}
    (h : Obligation (fun i => body (assign i) i) idx τ)
    (hnd : is.Nodup) (hsub : ∀ i ∈ is, i ∈ idx) (hassign : ∀ i ∈ is, assign i = a) :
    Obligation (body a) is τ where
  nodup := hnd
  sound i hi := by
    rw [← hassign i hi]
    exact h.sound i (hsub i hi)
  apart i hi j hj hij := by
    have hap := h.apart i (hsub i hi) j (hsub j hj) hij
    rw [hassign i hi, hassign j hj] at hap
    exact hap
  agents i hi j hj hij := by
    have hag := h.agents i (hsub i hi) j (hsub j hj) hij
    rw [hassign i hi, hassign j hj] at hag
    exact hag

/-- Unsigned (#1553). Grouped thread segments partitioning `idx` according to
`assign` themselves satisfy `Obligation`, provided distinct groups have distinct
agents or change memory only. -/
theorem grouped_obligation {ι : Type} (body : Agent → ι → Segment) (assign : ι → Agent)
    {idx : List ι} {groups : List (Agent × List ι)} (σ : DistState)
    (hnd : groups.Nodup)
    (hagent : ∀ g ∈ groups, ∀ i ∈ g.2, (body g.1 i).agent = g.1)
    (hassign : ∀ g ∈ groups, ∀ i ∈ g.2, assign i = g.1)
    (hpart : (groups.flatMap (·.2)).Perm idx)
    (hobl : ∀ τ, Obligation (fun i => body (assign i) i) idx τ)
    (hloc : ∀ g₁ ∈ groups, ∀ g₂ ∈ groups, g₁ ≠ g₂ →
      g₁.1 ≠ g₂.1 ∨
        ((∀ i ∈ g₁.2, KeepsLocal (body g₁.1 i)) ∧ (∀ j ∈ g₂.2, KeepsLocal (body g₂.1 j)))) :
    Obligation (fun g => groupSegment g.1 body g.2) groups σ := by
  have hflat_nd : (groups.flatMap (·.2)).Nodup := hpart.nodup_iff.mpr (hobl σ).nodup
  refine ⟨hnd, ?_, ?_, ?_⟩
  · intro g hg
    refine groupSegment_footprintSound (hagent g hg) (fun τ => ?_)
    exact obligation_sublist (hobl τ) (nodup_of_flatMap_nodup hflat_nd hg)
      (fun i hi => hpart.mem_iff.mp (List.mem_flatMap.mpr ⟨g, hg, hi⟩))
      (hassign g hg)
  · intro g₁ hg₁ g₂ hg₂ hne
    rw [Set.disjoint_left]
    intro p hp₁ hp₂
    simp only [groupSegment, Set.mem_iUnion, exists_prop] at hp₁
    obtain ⟨i, hi, hpi⟩ := hp₁
    have hi_idx : i ∈ idx := hpart.mem_iff.mp (List.mem_flatMap.mpr ⟨g₁, hg₁, hi⟩)
    have hpi' : p ∈ (body (assign i) i).writes σ := by
      rw [hassign g₁ hg₁ i hi]; exact hpi
    rcases hp₂ with hp₂ | hp₂
    · simp only [groupSegment, Set.mem_iUnion, exists_prop] at hp₂
      obtain ⟨j, hj, hpj⟩ := hp₂
      have hj_idx : j ∈ idx := hpart.mem_iff.mp (List.mem_flatMap.mpr ⟨g₂, hg₂, hj⟩)
      have hij : i ≠ j := disjoint_of_flatMap_nodup hnd hflat_nd hg₁ hg₂ hne hi hj
      have hpj' : p ∈ (body (assign j) j).reads σ := by
        rw [hassign g₂ hg₂ j hj]; exact hpj
      exact Set.disjoint_left.mp ((hobl σ).apart i hi_idx j hj_idx hij) hpi' (Or.inl hpj')
    · simp only [groupSegment, Set.mem_iUnion, exists_prop] at hp₂
      obtain ⟨j, hj, hpj⟩ := hp₂
      have hj_idx : j ∈ idx := hpart.mem_iff.mp (List.mem_flatMap.mpr ⟨g₂, hg₂, hj⟩)
      have hij : i ≠ j := disjoint_of_flatMap_nodup hnd hflat_nd hg₁ hg₂ hne hi hj
      have hpj' : p ∈ (body (assign j) j).writes σ := by
        rw [hassign g₂ hg₂ j hj]; exact hpj
      exact Set.disjoint_left.mp ((hobl σ).apart i hi_idx j hj_idx hij) hpi' (Or.inr hpj')
  · intro g₁ hg₁ g₂ hg₂ hne
    rcases hloc g₁ hg₁ g₂ hg₂ hne with hne_a | ⟨hk₁, hk₂⟩
    · exact Or.inl hne_a
    · exact Or.inr ⟨groupSegment_keepsLocal hk₁, groupSegment_keepsLocal hk₂⟩

/-- Unsigned (#1553). Linking grouped thread segments to `runAll_threads`: if
`groups` partitions `idx` consistently with `assign`, and each iteration runs
the same whichever thread runs it, then running the grouped thread segments in
any permutation `order` reaches the sequential meaning. -/
theorem runAll_grouped_threads {ι : Type} (body : Agent → ι → Segment) (assign : ι → Agent)
    (seqAgent : Agent) {idx : List ι} {groups order : List (Agent × List ι)} {σ : DistState}
    (h : Obligation (fun i => body (assign i) i) idx σ)
    (huni : ∀ i ∈ idx, (body (assign i) i).run = (body seqAgent i).run)
    (hassign : ∀ g ∈ groups, ∀ i ∈ g.2, assign i = g.1)
    (hpart : (groups.flatMap (·.2)).Perm idx)
    (hord : order.Perm groups) :
    runAll (order.map fun g => groupSegment g.1 body g.2) σ =
      runAll (idx.map (body seqAgent)) σ := by
  rw [runAll_groupSegments]
  have hassign_ord : ∀ g ∈ order, ∀ i ∈ g.2, assign i = g.1 :=
    fun g hg => hassign g (hord.mem_iff.mp hg)
  rw [flatMap_map_eq body assign hassign_ord]
  exact runAll_threads body assign seqAgent h huni ((perm_flatMap (·.2) hord).trans hpart)

#axiomsClean groupSegment_run
#axiomsClean runAll_append
#axiomsClean runAll_groupSegments
#axiomsClean groupSegment_keepsLocal
#axiomsClean groupSegment_footprintSound
#axiomsClean grouped_obligation
#axiomsClean runAll_grouped_threads

end Parallel

/-- Unsigned (#1553). Grouped-thread corollary of `ParallelObligation.parallel_eq_sequential`:
a `T.Parallel` loop whose obligation holds for the iterations as the threads
run them equals its sequential meaning when each thread runs its assigned
iterations as one `Parallel.groupSegment`, in any order of the grouped thread
segments. -/
theorem ParallelObligation.grouped_parallel_eq_sequential (o : ParallelObligation)
    (body : Agent → List Nat → Segment) (assign : List Nat → Agent) (seqAgent : Agent)
    {σ : DistState} (h : o.Holds (fun is => body (assign is) is) σ) :
    ∃ idx, o.iterations = some idx ∧
      ((∀ is ∈ idx, (body (assign is) is).run = (body seqAgent is).run) →
        ∀ groups : List (Agent × List (List Nat)),
          (∀ g ∈ groups, ∀ is ∈ g.2, assign is = g.1) →
          (groups.flatMap (·.2)).Perm idx →
          ∀ order : List (Agent × List (List Nat)), order.Perm groups →
            Parallel.runAll (order.map fun g => Parallel.groupSegment g.1 body g.2) σ =
              Parallel.runAll (idx.map (body seqAgent)) σ) := by
  obtain ⟨idx, hidx, hob⟩ := h
  exact ⟨idx, hidx, fun huni _ hassign hpart _ hord =>
    Parallel.runAll_grouped_threads body assign seqAgent hob huni hassign hpart hord⟩

#axiomsClean ParallelObligation.grouped_parallel_eq_sequential

end VeriTile.TileLang
