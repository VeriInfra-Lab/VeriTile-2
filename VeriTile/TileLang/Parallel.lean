/-
VeriTile.TileLang.Parallel

A5.7 (#101): the non-interference obligation of a `T.Parallel` loop and the
theorem that under it the loop has its sequential meaning.

An iteration's meaning is an S3 segment (`VeriTile.Dist.Segment`) with sound
footprints. `Parallel.Obligation` asks that two different iterations have
non-conflicting footprints (neither writes a cell that the other reads or
writes) and that they keep each other's local state: they run as different
agents, or both change memory only (`Parallel.KeepsLocal`). Under it,
`Parallel.runAll_perm` runs the iterations in any order to the same result,
failure included, and `Parallel.runAll_threads` lets any thread run any
iteration, for any thread count, provided the iteration does the same whichever
thread runs it. `ParallelObligation.parallel_eq_sequential` states this on the
A3.5 hook: the sequential meaning runs the iteration space in source order
(row-major, last binder fastest).

Not claimed: a meaning for TileLang statements. The iteration meanings are
parameters; `Parallel.cellMap` is the segment of one element-wise iteration
(`dst = f src`), on which `Parallel.cellwise_obligation` discharges the
obligation. Iterations are interleaved at segment granularity, as S3 slices
code between synchronization points. The conclusions are whole-state
equalities, so when two iterations run as the same agent (threads repeat),
their meanings must leave registers unchanged (`KeepsLocal`); a future A5
statement semantics has to give such iteration meanings. No lemma yet links a
thread running its assigned iterations as one segment to `runAll` over those
iterations (#1553). The six definitions and five theorems named above were
signed on 2026-12-12 (#101); `cellMap_keepsLocal` and `cellMap_footprintSound`
are unsigned.
-/
import VeriTile.Dist.Segment
import VeriTile.Dist.Slice
import VeriTile.TileLang.DSL.Loops

namespace VeriTile.TileLang
open VeriTile.Dist
open VeriTile.Triton (BlockState MemCell)

namespace Parallel

/-- Signed (#101). Run segments one after another; `none` at the first failed run. -/
def runAll : List Segment → DistState → Option DistState
  | [], σ => some σ
  | s :: rest, σ => (s.run σ).bind (runAll rest)

/-- Signed (#101). A run changes memory only: every agent keeps its registers, launch
metadata and undefined-value oracle. -/
def KeepsLocal (seg : Segment) : Prop :=
  ∀ σ σ', seg.run σ = some σ' → σ' = { σ with cell := σ'.cell }

/-- Signed (#101). The A5.7 obligation for the iterations `idx` of a `T.Parallel`
loop whose iteration `i` means the segment `it i`, started in `σ`: the
iterations are distinct, their footprints are sound, a write of one iteration
meets neither a read nor a write of another, and two iterations run as
different agents or both change memory only. -/
structure Obligation {ι : Type} (it : ι → Segment) (idx : List ι) (σ : DistState) : Prop where
  nodup : idx.Nodup
  sound : ∀ i ∈ idx, (it i).FootprintSound
  apart : ∀ i ∈ idx, ∀ j ∈ idx, i ≠ j →
    Disjoint ((it i).writes σ) ((it j).reads σ ∪ (it j).writes σ)
  agents : ∀ i ∈ idx, ∀ j ∈ idx, i ≠ j →
    (it i).agent ≠ (it j).agent ∨ (KeepsLocal (it i) ∧ KeepsLocal (it j))

/-! ## Local states -/

private theorem withMem_eq_iff {x y : BlockState} :
    { x with mem := y.mem } = y ↔
      x.regs = y.regs ∧ x.pids = y.pids ∧ x.undef = y.undef ∧ x.numPids = y.numPids := by
  cases x; cases y; simp

private theorem sameLocal_symm {a : Agent} {σ τ : DistState}
    (h : DistState.SameLocal a σ τ) : DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at *
  rw [withMem_eq_iff] at *
  obtain ⟨h₁, h₂, h₃, h₄⟩ := h
  exact ⟨h₁.symm, h₂.symm, h₃.symm, h₄.symm⟩

private theorem sameLocal_trans {a : Agent} {σ τ υ : DistState}
    (h : DistState.SameLocal a σ τ) (h' : DistState.SameLocal a τ υ) :
    DistState.SameLocal a σ υ := by
  unfold DistState.SameLocal at *
  rw [withMem_eq_iff] at *
  obtain ⟨h₁, h₂, h₃, h₄⟩ := h
  obtain ⟨h₁', h₂', h₃', h₄'⟩ := h'
  exact ⟨h₁.trans h₁', h₂.trans h₂', h₃.trans h₃', h₄.trans h₄'⟩

private theorem view_local (σ : DistState) {a : Agent} (ha : ∀ r, a ≠ .rank r) :
    (σ.view a).regs = (σ.context a).regs ∧ (σ.view a).undef = (σ.context a).undef ∧
      (σ.view a).numPids = (σ.context a).numPids := by
  cases a with
  | rank r => exact absurd rfl (ha r)
  | _ => exact ⟨rfl, rfl, rfl⟩

private theorem context_of_sameLocal {a : Agent} {σ τ : DistState} (ha : ∀ r, a ≠ .rank r)
    (h : DistState.SameLocal a σ τ) : σ.context a = τ.context a := by
  unfold DistState.SameLocal at h
  rw [withMem_eq_iff] at h
  obtain ⟨hr, -, hu, hn⟩ := h
  obtain ⟨r₁, u₁, n₁⟩ := view_local σ ha
  obtain ⟨r₂, u₂, n₂⟩ := view_local τ ha
  have hr' := r₁.symm.trans (hr.trans r₂)
  have hu' := u₁.symm.trans (hu.trans u₂)
  have hn' := n₁.symm.trans (hn.trans n₂)
  revert hr' hu' hn'
  cases σ.context a; cases τ.context a
  intro hr' hu' hn'
  simp_all

private theorem sameLocal_of_keeps {seg : Segment} (h : KeepsLocal seg) (b : Agent)
    {σ σ' : DistState} (hr : seg.run σ = some σ') : DistState.SameLocal b σ σ' := by
  rw [h σ σ' hr]
  cases b <;> rfl

/-- A run keeps the local state of agent `b` if `b` is another agent or the run
changes memory only. -/
private theorem sameLocal_after {x : Segment} (hx : x.FootprintSound) {b : Agent}
    (h : x.agent ≠ b ∨ KeepsLocal x) {σ σ' : DistState} (hr : x.run σ = some σ') :
    DistState.SameLocal b σ σ' := by
  rcases h with h | h
  · obtain ⟨⟨w, rfl⟩, -⟩ := hx.confined σ σ' hr
    exact DistState.sameLocal_setView_ne σ (Ne.symm h) w
  · exact sameLocal_of_keeps h b hr

/-! ## States after a run -/

private theorem state_ext {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ
  simp only at hn hc hx
  subst hn hc hx
  rfl

private theorem numRanks_setView (σ : DistState) (a : Agent) (b : BlockState) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

private theorem numRanks_run {x : Segment} (hx : x.FootprintSound) {σ σ' : DistState}
    (hr : x.run σ = some σ') : σ'.numRanks = σ.numRanks := by
  obtain ⟨⟨b, rfl⟩, -⟩ := hx.confined σ σ' hr
  exact numRanks_setView σ _ b

private theorem context_run_ne {x : Segment} (hx : x.FootprintSound) {σ σ' : DistState}
    (hr : x.run σ = some σ') {c : Agent} (hc : c ≠ x.agent) : σ'.context c = σ.context c := by
  obtain ⟨⟨b, rfl⟩, -⟩ := hx.confined σ σ' hr
  rw [DistState.setView_eq_setSubView]
  exact DistState.context_setSubView_ne σ hc b

/-- Two runs of `x` that start with the same context of `x`'s agent and end
with the same local state of that agent end with the same context. -/
private theorem context_run_self {x : Segment} (hx : x.FootprintSound) {τ τ' υ υ' : DistState}
    (h₁ : x.run τ = some τ') (h₂ : x.run υ = some υ') (hs : τ.context x.agent = υ.context x.agent)
    (hl : DistState.SameLocal x.agent τ' υ') : τ'.context x.agent = υ'.context x.agent := by
  by_cases ha : ∃ r, x.agent = .rank r
  · obtain ⟨r, hr⟩ := ha
    obtain ⟨⟨b₁, rfl⟩, -⟩ := hx.confined τ τ' h₁
    obtain ⟨⟨b₂, rfl⟩, -⟩ := hx.confined υ υ' h₂
    rw [hr] at hs ⊢
    exact hs
  · exact context_of_sameLocal (fun r h => ha ⟨r, h⟩) hl

/-! ## Two iterations commute -/

/-- After a run of `x` that writes nothing `y` reads and keeps `y`'s local
state, `y` has the same footprints, succeeds or fails as before, and writes
the same cells with the same local result. -/
private theorem transport {x y : Segment} (hx : x.FootprintSound) (hy : y.FootprintSound)
    {σ σ₁ : DistState} (hr : x.run σ = some σ₁) (hd : Disjoint (x.writes σ) (y.reads σ))
    (hl : DistState.SameLocal y.agent σ σ₁) :
    y.reads σ₁ = y.reads σ ∧ y.writes σ₁ = y.writes σ ∧
      (∀ τ, y.run σ = some τ → ∃ τ₁, y.run σ₁ = some τ₁ ∧
        DistState.AgreesOn (y.writes σ) τ τ₁ ∧ DistState.SameLocal y.agent τ τ₁) ∧
      (y.run σ = none → y.run σ₁ = none) := by
  have hag : DistState.AgreesOn (y.reads σ) σ σ₁ := fun p hp =>
    (hx.frame σ σ₁ hr p (fun hw => Set.disjoint_left.mp hd hw hp)).symm
  obtain ⟨hR, hW, hrun⟩ := hy.reads_determine σ σ₁ hag hl
  refine ⟨hR, hW, hrun, fun hn => ?_⟩
  cases h₁ : y.run σ₁ with
  | none => rfl
  | some τ₁ =>
    have hag' : DistState.AgreesOn (y.reads σ₁) σ₁ σ := by
      rw [hR]; exact fun p hp => (hag p hp).symm
    obtain ⟨-, -, hback⟩ := hy.reads_determine σ₁ σ hag' (sameLocal_symm hl)
    obtain ⟨τ, hτ, -⟩ := hback τ₁ h₁
    rw [hn] at hτ
    cases hτ

/-- Signed (#101). Proved by A5.7. Two non-interfering segments commute, failure
included. -/
theorem commute {x y : Segment} (hx : x.FootprintSound) (hy : y.FootprintSound) {σ : DistState}
    (hxy : Disjoint (x.writes σ) (y.reads σ ∪ y.writes σ))
    (hyx : Disjoint (y.writes σ) (x.reads σ ∪ x.writes σ))
    (hloc : x.agent ≠ y.agent ∨ (KeepsLocal x ∧ KeepsLocal y)) :
    (x.run σ).bind y.run = (y.run σ).bind x.run := by
  have hlx : ∀ {τ τ'}, x.run τ = some τ' → DistState.SameLocal y.agent τ τ' :=
    fun h => sameLocal_after hx (hloc.imp id (·.1)) h
  have hly : ∀ {τ τ'}, y.run τ = some τ' → DistState.SameLocal x.agent τ τ' :=
    fun h => sameLocal_after hy (hloc.imp Ne.symm (·.2)) h
  have dxy : Disjoint (x.writes σ) (y.reads σ) := hxy.mono_right Set.subset_union_left
  have dyx : Disjoint (y.writes σ) (x.reads σ) := hyx.mono_right Set.subset_union_left
  cases h₁ : x.run σ with
  | none =>
    cases h₂ : y.run σ with
    | none => rfl
    | some σ₂ =>
      obtain ⟨-, -, -, hn⟩ := transport hy hx h₂ dyx (hly h₂)
      simp [hn h₁]
  | some σ₁ =>
    obtain ⟨-, hyW, hyrun, hyn⟩ := transport hx hy h₁ dxy (hlx h₁)
    cases h₂ : y.run σ with
    | none => simp [hyn h₂]
    | some σ₂ =>
      obtain ⟨-, hxW, hxrun, -⟩ := transport hy hx h₂ dyx (hly h₂)
      obtain ⟨σ₁₂, h₁₂, ag₁₂, sl₁₂⟩ := hyrun σ₂ h₂
      obtain ⟨σ₂₁, h₂₁, ag₂₁, sl₂₁⟩ := hxrun σ₁ h₁
      simp only [Option.bind_some, h₁₂, h₂₁, Option.some.injEq]
      apply state_ext
      · rw [numRanks_run hy h₁₂, numRanks_run hx h₁, numRanks_run hx h₂₁, numRanks_run hy h₂]
      · funext p
        by_cases hpy : p ∈ y.writes σ
        · have hpx : p ∉ x.writes σ := fun h => Set.disjoint_left.mp hyx hpy (Or.inr h)
          rw [← ag₁₂ p hpy, hx.frame σ₂ σ₂₁ h₂₁ p (by rw [hxW]; exact hpx)]
        · by_cases hpx : p ∈ x.writes σ
          · rw [← ag₂₁ p hpx, hy.frame σ₁ σ₁₂ h₁₂ p (by rw [hyW]; exact hpy)]
          · rw [hy.frame σ₁ σ₁₂ h₁₂ p (by rw [hyW]; exact hpy), hx.frame σ σ₁ h₁ p hpx,
              hx.frame σ₂ σ₂₁ h₂₁ p (by rw [hxW]; exact hpx), hy.frame σ σ₂ h₂ p hpy]
      · rcases hloc with hne | ⟨kx, ky⟩
        · funext c
          by_cases hcx : c = x.agent
          · subst hcx
            rw [context_run_ne hy h₁₂ hne]
            exact context_run_self hx h₁ h₂₁ (context_run_ne hy h₂ hne).symm sl₂₁
          · by_cases hcy : c = y.agent
            · subst hcy
              rw [context_run_ne hx h₂₁ (Ne.symm hne)]
              exact (context_run_self hy h₂ h₁₂ (context_run_ne hx h₁ (Ne.symm hne)).symm
                sl₁₂).symm
            · rw [context_run_ne hy h₁₂ hcy, context_run_ne hx h₁ hcx,
                context_run_ne hx h₂₁ hcx, context_run_ne hy h₂ hcy]
        · have e₁₂ : σ₁₂.context = σ₁.context := by
            have := congrArg DistState.context (ky _ _ h₁₂); exact this
          have e₁ : σ₁.context = σ.context := by
            have := congrArg DistState.context (kx _ _ h₁); exact this
          have e₂₁ : σ₂₁.context = σ₂.context := by
            have := congrArg DistState.context (kx _ _ h₂₁); exact this
          have e₂ : σ₂.context = σ.context := by
            have := congrArg DistState.context (ky _ _ h₂); exact this
          rw [e₁₂, e₁, e₂₁, e₂]

/-! ## Any iteration order -/

theorem Obligation.perm {ι : Type} {it : ι → Segment} {idx idx' : List ι} {σ : DistState}
    (h : Obligation it idx σ) (hp : idx.Perm idx') : Obligation it idx' σ where
  nodup := hp.nodup_iff.mp h.nodup
  sound i hi := h.sound i (hp.mem_iff.mpr hi)
  apart i hi j hj := h.apart i (hp.mem_iff.mpr hi) j (hp.mem_iff.mpr hj)
  agents i hi j hj := h.agents i (hp.mem_iff.mpr hi) j (hp.mem_iff.mpr hj)

/-- After the first iteration runs, the obligation holds for the rest in the new
state: their footprints are those of the starting state. -/
theorem Obligation.step {ι : Type} {it : ι → Segment} {x : ι} {l : List ι} {σ σ₁ : DistState}
    (h : Obligation it (x :: l) σ) (hr : (it x).run σ = some σ₁) : Obligation it l σ₁ := by
  have hx : x ∉ l := (List.nodup_cons.mp h.nodup).1
  have same : ∀ j ∈ l, (it j).reads σ₁ = (it j).reads σ ∧ (it j).writes σ₁ = (it j).writes σ := by
    intro j hj
    have hxj : x ≠ j := fun e => hx (e ▸ hj)
    have hm : j ∈ x :: l := List.mem_cons_of_mem x hj
    obtain ⟨hR, hW, -⟩ := transport (h.sound x List.mem_cons_self) (h.sound j hm) hr
      ((h.apart x List.mem_cons_self j hm hxj).mono_right Set.subset_union_left)
      (sameLocal_after (h.sound x List.mem_cons_self)
        ((h.agents x List.mem_cons_self j hm hxj).imp id (·.1)) hr)
    exact ⟨hR, hW⟩
  refine ⟨(List.nodup_cons.mp h.nodup).2, fun i hi => h.sound i (List.mem_cons_of_mem x hi),
    fun i hi j hj hij => ?_, fun i hi j hj => h.agents i (List.mem_cons_of_mem x hi) j
      (List.mem_cons_of_mem x hj)⟩
  rw [(same i hi).2, (same j hj).1, (same j hj).2]
  exact h.apart i (List.mem_cons_of_mem x hi) j (List.mem_cons_of_mem x hj) hij

/-- Signed (#101). Proved by A5.7. Under the obligation, the iterations run in any
order reach the state that the source order reaches, and fail exactly when it
fails. -/
theorem runAll_perm {ι : Type} {it : ι → Segment} {idx order : List ι} {σ : DistState}
    (h : Obligation it idx σ) (hp : order.Perm idx) :
    runAll (order.map it) σ = runAll (idx.map it) σ := by
  induction hp generalizing σ with
  | nil => rfl
  | cons x _ ih =>
    simp only [List.map_cons, runAll]
    cases hr : (it x).run σ with
    | none => rfl
    | some σ₁ => exact ih (h.step hr)
  | swap x y l =>
    have hxy : x ≠ y := fun e => (List.nodup_cons.mp h.nodup).1 (e ▸ List.mem_cons_self)
    have mx : x ∈ x :: y :: l := List.mem_cons_self
    have my : y ∈ x :: y :: l := List.mem_cons_of_mem x List.mem_cons_self
    have hc := commute (h.sound x mx) (h.sound y my) (h.apart x mx y my hxy)
      (h.apart y my x mx (Ne.symm hxy)) (h.agents x mx y my hxy)
    have e : ∀ a b : ι, runAll ((a :: b :: l).map it) σ =
        (((it a).run σ).bind (it b).run).bind (runAll (l.map it)) := by
      intro a b; simp only [List.map_cons, runAll, Option.bind_assoc]
    rw [e, e, hc]
  | trans _ h₂₃ ih₁₂ ih₂₃ => exact (ih₁₂ (h.perm h₂₃.symm)).trans (ih₂₃ h)

private theorem runAll_congr {ι : Type} {f g : ι → Segment} {l : List ι}
    (h : ∀ i ∈ l, (f i).run = (g i).run) (σ : DistState) :
    runAll (l.map f) σ = runAll (l.map g) σ := by
  induction l generalizing σ with
  | nil => rfl
  | cons x l ih =>
    simp only [List.map_cons, runAll, h x List.mem_cons_self]
    cases (g x).run σ with
    | none => rfl
    | some σ' => exact ih (fun i hi => h i (List.mem_cons_of_mem x hi)) σ'

/-- Signed (#101). Proved by A5.7. Any thread count: `body a i` is iteration `i` run
by agent `a`, and `assign i` is the thread that runs iteration `i`, so any
number of threads and any distribution of iterations over them is one
`assign`. Under the obligation for the assigned iterations, if an iteration
runs the same whichever thread runs it, then the threads running the
iterations in any order reach the sequential meaning: agent `seqAgent`
running every iteration in source order. -/
theorem runAll_threads {ι : Type} (body : Agent → ι → Segment) (assign : ι → Agent)
    (seqAgent : Agent) {idx order : List ι} {σ : DistState}
    (h : Obligation (fun i => body (assign i) i) idx σ)
    (huni : ∀ i ∈ idx, (body (assign i) i).run = (body seqAgent i).run)
    (hp : order.Perm idx) :
    runAll (order.map fun i => body (assign i) i) σ = runAll (idx.map (body seqAgent)) σ :=
  (runAll_perm h hp).trans (runAll_congr huni σ)

/-! ## Element-wise iterations -/

/-- Signed (#101). The segment of one element-wise iteration run by agent `a`: the cell `dst`
receives `f` of the cell `src`. -/
def cellMap (a : Agent) (src dst : Addr) (f : MemCell → MemCell) : Segment where
  agent := a
  run σ := some (σ.putCell dst (f (σ.cell src)))
  reads _ := {src}
  writes _ := {dst}

private theorem context_setView_cell (σ : DistState) (a : Agent) (b : BlockState)
    (c : Addr → MemCell) :
    ({ σ with cell := c }.setView a b).context = (σ.setView a b).context := by
  cases a <;> rfl

/-- Writing one cell that agent `a` sees is a write back of `a`'s view. -/
private theorem setView_putCell {a : Agent} {c : Cta} (ha : a.cta? = some c) {dst : Addr}
    (hv : ViewName.Visible a dst) (σ : DistState) (v : MemCell) :
    σ.setView a ((σ.putCell dst v).view a) = σ.putCell dst v := by
  conv => rhs; rw [← DistState.setView_view (σ.putCell dst v) a]
  apply state_ext
  · rw [numRanks_setView, numRanks_setView]; rfl
  · funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible a p
    · rw [DistState.cell_setSubView_of_visible _ ha _ _ hp,
        DistState.cell_setSubView_of_visible _ ha _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
        DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      have hne : p ≠ dst := fun e => hp (e ▸ hv)
      exact (DistState.cell_putCell_ne σ hne v).symm
  · exact (context_setView_cell σ a _ _).symm

/-- Unsigned. Proved by A5.7. An element-wise iteration changes memory only. -/
theorem cellMap_keepsLocal (a : Agent) (src dst : Addr) (f : MemCell → MemCell) :
    KeepsLocal (cellMap a src dst f) := by
  intro σ σ' h
  cases h
  rfl

/-- Unsigned. Proved by A5.7. An element-wise iteration of a CTA, group or
thread that sees `dst` has sound footprints. -/
theorem cellMap_footprintSound {a : Agent} {c : Cta} (ha : a.cta? = some c) (src : Addr)
    {dst : Addr} (hv : ViewName.Visible a dst) (f : MemCell → MemCell) :
    (cellMap a src dst f).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    exact DistState.cell_putCell_ne σ hp _
  confined σ σ' h := by
    cases h
    exact ⟨⟨_, (setView_putCell ha hv σ _).symm⟩,
      fun b _ _ => DistState.sameLocal_putCell σ _ _ b⟩
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · have hp' : p = dst := hp
      subst hp'
      simp only [DistState.cell_putCell, hag src rfl]
    · exact sameLocal_trans (sameLocal_symm (DistState.sameLocal_putCell σ₁ _ _ a))
        (sameLocal_trans hl (DistState.sameLocal_putCell σ₂ _ _ a))

/-- Signed (#101). Proved by A5.7. The obligation of an element-wise loop: each
iteration `i` writes `f i` of `src i` into `dst i` as agent `a i` (a CTA, group
or thread that sees `dst i`), and no destination of one iteration is the
destination or the source of another. Agents may repeat. -/
theorem cellwise_obligation {ι : Type} (a : ι → Agent) (src dst : ι → Addr)
    (f : ι → MemCell → MemCell) {idx : List ι} (σ : DistState) (hnd : idx.Nodup)
    (ha : ∀ i ∈ idx, ∃ c, (a i).cta? = some c) (hv : ∀ i ∈ idx, ViewName.Visible (a i) (dst i))
    (hdst : ∀ i ∈ idx, ∀ j ∈ idx, i ≠ j → dst i ≠ src j ∧ dst i ≠ dst j) :
    Obligation (fun i => cellMap (a i) (src i) (dst i) (f i)) idx σ where
  nodup := hnd
  sound i hi := by
    obtain ⟨c, hc⟩ := ha i hi
    exact cellMap_footprintSound hc (src i) (hv i hi) (f i)
  apart i hi j hj hij := by
    obtain ⟨h₁, h₂⟩ := hdst i hi j hj hij
    show Disjoint {dst i} ({src j} ∪ {dst j})
    simp [h₁, h₂]
  agents _ _ _ _ _ := Or.inr ⟨cellMap_keepsLocal _ _ _ _, cellMap_keepsLocal _ _ _ _⟩

end Parallel

/-! ## The `T.Parallel` hook -/

/-- Signed (#101). The iteration space of a `T.Parallel` hook whose extents are integer
literals, in source order: row-major, the last binder fastest. `none` when an
extent is not a literal. -/
def ParallelObligation.iterations (o : ParallelObligation) : Option (List (List Nat)) :=
  o.ranges.foldr (fun r acc => match r.start, r.stop, r.step, acc with
    | .integer 0, .integer n, .integer 1, some rest =>
      some ((List.range n).flatMap fun i => rest.map (i :: ·))
    | _, _, _, _ => none) (some [[]])

/-- Signed (#101). The A5.7 obligation on a `T.Parallel` hook: its iteration space
is known and its iterations, with iteration `is` meaning `meaning is`, meet
`Parallel.Obligation` from `σ`. -/
def ParallelObligation.Holds (o : ParallelObligation) (meaning : List Nat → Segment)
    (σ : DistState) : Prop :=
  ∃ idx, o.iterations = some idx ∧ Parallel.Obligation meaning idx σ

/-- Signed (#101). Proved by A5.7. A `T.Parallel` loop whose obligation holds for
the iterations as the threads run them equals its sequential meaning, for any
iteration order and any assignment of iterations to threads, provided an
iteration runs the same whichever thread runs it. -/
theorem ParallelObligation.parallel_eq_sequential (o : ParallelObligation)
    (body : Agent → List Nat → Segment) (assign : List Nat → Agent) (seqAgent : Agent)
    {σ : DistState} (h : o.Holds (fun is => body (assign is) is) σ) :
    ∃ idx, o.iterations = some idx ∧
      ((∀ is ∈ idx, (body (assign is) is).run = (body seqAgent is).run) →
        ∀ order : List (List Nat), order.Perm idx →
          Parallel.runAll (order.map fun is => body (assign is) is) σ =
            Parallel.runAll (idx.map (body seqAgent)) σ) := by
  obtain ⟨idx, hidx, hob⟩ := h
  exact ⟨idx, hidx, fun huni _ hp => Parallel.runAll_threads body assign seqAgent hob huni hp⟩

end VeriTile.TileLang
