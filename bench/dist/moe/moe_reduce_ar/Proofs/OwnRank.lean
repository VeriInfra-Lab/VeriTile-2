import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D5 (`moe_reduce_ar`) `ownRank` Companion (`#1794`)

Companion launches (`unifiedLaunchOwnRank`, `scaledLaunchOwnRank`,
`scaledSourceLaunchOwnRank`, each setting `reach := .ownRank` with every other field
definitionally identical to its unchanged signed `.global` counterpart) and eleven
candidate theorems sitting beside the unchanged signed `.global` rows `228–238`:

1. Unified compiled producer + consumer (`UnifiedCompiled`, rows `228–230`):
   - `unified_ownRank_implements_all`
   - `unified_ownRank_completes`
   - `unified_ownRank_can_complete_from_every_prefix`
2. Scaled compiled consumer (`ScaledConsumer` / `ScaledConsumerProofs`, rows `231–233`):
   - `scaled_ownRank_implements_all`
   - `scaled_ownRank_completes`
   - `scaled_ownRank_can_complete_from_every_prefix`
3. Raw `agentProgram` scaled consumer transfer (`ScaledRawTransfer`, rows `234–238`):
   - `scaledSource_ownRank_drf`
   - `scaledSource_ownRank_no_fault`
   - `scaledSource_ownRank_can_complete_from_every_prefix`
   - `scaledSource_ownRank_completes`
   - `scaledSource_ownRank_post`

Because `Fire`, `FireGroup`, `step`, `Run`, `Fault`, `RosterDiscipline`, `SoundLaunch`,
and `CanCompleteFromEveryPrefix` do not inspect `Launch.reach`, execution transports
bidirectionally between each `ownRank` launch and its `.global` counterpart via
`SameExec`. Because no reachable history of `unifiedLaunch`, `scaledLaunch`, or
`scaledSourceLaunch` contains a `.shmem`-mode event or `.delivered` occurrence
(`NoShmem`), every `DirectHB` / `HB` edge is reach-invariant (`Mode.Pairs` on `.atomic`
modes ignores `ShmemReach`), transporting `DRF` directly to `reach := .ownRank` with
zero trust assumptions (`#print_trust_assumptions`: `none`). -/

namespace VeriTile.Bench.MoeReduceAR.OwnRank
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Companion launches at `reach := .ownRank` -/

/-- Unified compiled D5 launch at `reach := .ownRank`, sitting beside the unchanged
signed `.global` launch `UnifiedCompiled.unifiedLaunch`. -/
def unifiedLaunchOwnRank (persistent : Bool) (inp : RepairedSourceConsumer.Inputs) (w : CellWrites) :
    Launch UnifiedCompiled.UnifiedPC :=
  { UnifiedCompiled.unifiedLaunch persistent inp w with reach := .ownRank }

/-- Scaled compiled D5 consumer launch at `reach := .ownRank`, sitting beside the unchanged
signed `.global` launch `ScaledConsumer.scaledLaunch`. -/
def scaledLaunchOwnRank (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    Launch (ScaledConsumer.ScaledPC twoChunks) :=
  { ScaledConsumer.scaledLaunch P hP twoChunks w with reach := .ownRank }

/-- Raw `agentProgram`-backed D5 scaled consumer launch at `reach := .ownRank`, sitting
beside the unchanged signed `.global` launch `ScaledRawTransfer.scaledSourceLaunch`. -/
def scaledSourceLaunchOwnRank (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    Launch VeriTile.Dist.Frontend.TritonDist.Cursor :=
  { ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w with reach := .ownRank }

/-! ### Section 2: Reach-invariant execution transport (`SameExec`) -/

private structure SameExec {P : Type} (l₁ l₂ : Launch P) : Prop where
  program : l₁.program = l₂.program
  start : l₁.start = l₂.start
  symm : l₁.symm = l₂.symm
  gridRank : l₁.gridRank = l₂.gridRank
  abstractInitial : l₁.abstractInitial = l₂.abstractInitial
  roster : l₁.roster = l₂.roster
  cells : l₁.cells = l₂.cells

private theorem SameExec.symm' {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂) : SameExec l₂ l₁ :=
  ⟨h.program.symm, h.start.symm, h.symm.symm, h.gridRank.symm, h.abstractInitial.symm, h.roster.symm, h.cells.symm⟩

private theorem SameExec.initialCount {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂) :
    l₁.initialCount = l₂.initialCount := by
  funext c
  cases c <;> simp [Launch.initialCount, h.abstractInitial]

private theorem SameExec.initial {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂) (s : DistState) :
    l₁.initial s = l₂.initial s := by
  simp [Launch.initial, h.start]

private theorem SameExec.fire {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire l₁ s x mem pend v) : Fire l₂ s x mem pend v := by
  have hi := h.initialCount
  cases hf with
  | load a p m => exact .load a p m
  | store a p m v => rw [h.cells]; exact .store a p m v
  | update a p m f => rw [h.cells]; exact .update a p m f
  | fence a m => exact .fence a m
  | wait a c cmp n m old hr he => rw [hi] at hr; exact .wait a c cmp n m old hr he
  | bump a b old hr => rw [h.cells]; rw [hi] at hr; exact .bump a b old hr
  | discardAdd a p n m old hr => rw [h.cells]; rw [hi] at hr; exact .discardAdd a p n m old hr
  | initiate a t hs => exact .initiate a t hs

private theorem SameExec.fireGroup {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {a : Agent} {s final : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (hg : FireGroup l₁ a s xs final vs) : FireGroup l₂ a s xs final vs := by
  induction hg with
  | nil s => exact .nil s
  | cons acc avail ord f _ ih =>
    rw [h.symm] at acc
    exact .cons acc avail ord (h.fire f) ih

private theorem SameExec.step {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {s u : Config P} {ch : Choice} (hst : step l₁ s ch u) : step l₂ s ch u := by
  have hi := h.initialCount
  cases hst with
  | segment atPC code owner acc succ =>
    rw [h.program] at code ⊢
    rw [h.symm] at acc
    exact .segment atPC code owner acc succ
  | fire atPC owned evs =>
    exact .fire atPC owned (h.fireGroup evs)
  | deliver out bound cnt ord disj acc free =>
    rw [h.cells]
    rw [hi] at cnt
    rw [h.symm] at acc
    exact .deliver out bound cnt ord disj acc free

private theorem SameExec.run {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {s f : Config P} {sched : Schedule} (hr : Run l₁ s sched f) : Run l₂ s sched f := by
  induction hr with
  | nil s => exact .nil s
  | cons st _ ih => exact .cons (h.step st) ih

private theorem SameExec.blockedMember {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {s : Machine} {x : Emission} (hb : BlockedMember l₁ s x) : BlockedMember l₂ s x := by
  rcases hb with ⟨acc, avail, pf | ⟨c, cmp, n, m, actual, hd, he, hcnt, hnh⟩⟩
  · rw [h.symm] at acc
    exact ⟨acc, avail, .inl pf⟩
  · rw [h.symm] at acc
    rw [h.initialCount] at hcnt
    exact ⟨acc, avail, .inr ⟨c, cmp, n, m, actual, hd, he, hcnt, hnh⟩⟩

private theorem SameExec.blockedGroup {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {a : Agent} {s : Machine} {es : List Emission} (hb : BlockedGroup l₁ a s es) :
    BlockedGroup l₂ a s es := by
  obtain ⟨pre, x, post, mid, vs, hes, hfg, hbm⟩ := hb
  exact ⟨pre, x, post, mid, vs, hes, h.fireGroup hfg, h.blockedMember hbm⟩

private theorem SameExec.pendingFault {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {s : Config P} {o : Outstanding} (hf : PendingFault l₁ s o) : PendingFault l₂ s o := by
  rcases hf with h1 | h2 | h3 | h4
  · rw [h.symm] at h1; exact .inl h1
  · exact .inr (.inl h2)
  · rw [h.initialCount] at h3; exact .inr (.inr (.inl h3))
  · exact .inr (.inr (.inr h4))

private theorem SameExec.fault {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {s : Config P} (hf : Fault l₁ s) : Fault l₂ s := by
  rcases hf with ⟨a, cur, hpc, hns, hcur⟩ | ⟨o, ho, hpf⟩
  · refine .inl ⟨a, cur, hpc, fun ⟨u, st⟩ => hns ⟨u, h.symm'.step st⟩, ?_⟩
    cases cur with
    | ready p => exact hcur
    | waiting hd tl k => exact fun ⟨hown, hbg⟩ => hcur ⟨hown, h.symm'.blockedGroup hbg⟩
  · exact .inr ⟨o, ho, h.pendingFault hpf⟩

private theorem SameExec.rosterDiscipline {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {tr : Trace} (hr : RosterDiscipline l₁ tr) : RosterDiscipline l₂ tr := by
  intro pre x post htr c hc
  obtain ⟨h1, h2⟩ := hr pre x post htr c hc
  refine ⟨fun b hb hbc => ?_, fun cmp n m members hw hros => ?_⟩
  · obtain ⟨members, m, hros, hnd, hic, hmem, hbeq, harr⟩ := h1 b hb hbc
    rw [h.roster] at hros
    rw [h.initialCount] at hic
    exact ⟨members, m, hros, hnd, hic, hmem, hbeq, harr⟩
  · rw [← h.roster] at hros
    exact h2 cmp n m members hw hros

private theorem SameExec.soundLaunch {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    (hs : SoundLaunch l₁) : SoundLaunch l₂ where
  localNext a := by rw [← h.program]; exact hs.localNext a
  footprints a pc := by rw [← h.program]; exact hs.footprints a pc
  pidLength a c hst hcta := by
    rw [← h.start] at hst
    rw [← h.gridRank]
    exact hs.pidLength a c hst hcta
  groups a pc s hd tl k hnx := by
    rw [← h.program] at hnx
    exact hs.groups a pc s hd tl k hnx
  nestedPath s sched f run := by
    rw [← h.initial] at run
    exact hs.nestedPath s sched f (h.symm'.run run)
  uniqueThreadPath s sched f run := by
    rw [← h.initial] at run
    exact hs.uniqueThreadPath s sched f (h.symm'.run run)
  rosters s sched f run := by
    rw [← h.initial] at run
    exact h.rosterDiscipline (hs.rosters s sched f (h.symm'.run run))

private theorem SameExec.canCompleteFromEveryPrefix {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {init : DistState} (hc : CanCompleteFromEveryPrefix l₁ init) :
    CanCompleteFromEveryPrefix l₂ init := by
  intro sched f run
  rw [← h.initial] at run
  obtain ⟨rest, g, runRest, hcomp⟩ := hc sched f (h.symm'.run run)
  exact ⟨rest, g, h.run runRest, hcomp⟩

/-! ### Section 3: No-`.shmem` / no-transfer HB and DRF transport -/

private def modeNonShmem : Mode → Prop
  | .shmem _ => False
  | _ => True

private def eventNoShmem : Event → Prop
  | .access _ _ m => modeNonShmem m
  | .fence _ => True
  | .bump b => modeNonShmem b.mode
  | .wait _ _ _ m => modeNonShmem m
  | .initiate _ => False
  | .complete _ => False

private def occNoShmem : Occurrence → Prop
  | .segment _ _ _ => True
  | .issued _ e => eventNoShmem e.event
  | .delivered _ _ _ => False

private theorem mode_pairs_of_nonShmem {r₁ r₂ : ShmemReach} {p : Addr} {a b : Agent} {m m' : Mode}
    (hm : modeNonShmem m) (hm' : modeNonShmem m') (hp : Mode.Pairs r₁ p a b m m') :
    Mode.Pairs r₂ p a b m m' := by
  cases m <;> cases m' <;> simp [modeNonShmem, Mode.Pairs] at hm hm' hp ⊢
  exact hp

private theorem event_releaseOf?_nonShmem {ev : Event} {c : Counter} {m : Mode}
    (h : eventNoShmem ev) (hr : ev.releaseOf? = some (c, m)) : modeNonShmem m := by
  cases ev with
  | access k p md =>
    simp only [Event.releaseOf?] at hr
    split at hr
    · cases hr; exact h
    · cases hr
  | bump b =>
    simp only [Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at hr
    rcases hr with ⟨_, rfl⟩
    exact h
  | fence _ => simp [Event.releaseOf?] at hr
  | wait _ _ _ _ => simp [Event.releaseOf?] at hr
  | initiate _ => exact False.elim h
  | complete _ => exact False.elim h

private theorem event_acquireOf?_nonShmem {ev : Event} {c : Counter} {m : Mode}
    (h : eventNoShmem ev) (ha : ev.acquireOf? = some (c, m)) : modeNonShmem m := by
  cases ev with
  | access k p md =>
    simp only [Event.acquireOf?] at ha
    split at ha
    · cases ha; exact h
    · cases ha
  | bump b =>
    simp only [Event.acquireOf?] at ha
    split at ha
    · cases ha; exact h
    · cases ha
  | wait _ _ _ _ =>
    simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at ha
    rcases ha with ⟨_, rfl⟩
    exact h
  | fence _ => simp [Event.acquireOf?] at ha
  | initiate _ => exact False.elim h
  | complete _ => exact False.elim h

private theorem event_bump?_nonShmem {ev : Event} {b : Bump}
    (h : eventNoShmem ev) (hb : ev.bump? = some b) : modeNonShmem b.mode := by
  cases ev with
  | bump b' =>
    simp only [Event.bump?, Option.some.injEq] at hb
    subst hb; exact h
  | complete _ => exact False.elim h
  | access _ _ _ | fence _ | wait _ _ _ _ | initiate _ => simp [Event.bump?] at hb

private theorem occ_event_noShmem {x : Occurrence} {ae : Agent × Event}
    (hx : occNoShmem x) (he : x.event? = some ae) : eventNoShmem ae.2 := by
  cases x with
  | segment _ _ _ => simp [Occurrence.event?] at he
  | issued a e =>
    simp only [Occurrence.event?, Option.some.injEq] at he
    subst he; exact hx
  | delivered _ _ _ => exact False.elim hx

private theorem SameExec.directHB_of_noShmem {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {hist : History} (hns : ∀ x ∈ hist, occNoShmem x) {p : Addr} {i j : Nat}
    (hd : DirectHB l₁ hist p i j) : DirectHB l₂ hist p i j := by
  rcases hd with ⟨x, y, hxi, hyj, hlt,
    hpo | hround | hdeliv | hsync | hcount | hbar | hquiet⟩
  · exact ⟨x, y, hxi, hyj, hlt, .inl hpo⟩
  · refine ⟨x, y, hxi, hyj, hlt, .inr (.inl ?_)⟩
    rcases hround with ⟨c, a, b, m, m', members, k, hck, hros, hnd, ham, hbm, hinit, hk, hij,
      hbi, hbj, hmem, harr, hpairs⟩
    have hxev : x.event? = some (a, .bump ⟨c, .add, 1, m⟩) := by
      simpa [hxi] using hbi
    have hyev : y.event? = some (b, .wait c .ge (k * members.length) m') := by
      simpa [hyj] using hbj
    have hm : modeNonShmem m := occ_event_noShmem (hns x (List.mem_of_getElem? hxi)) hxev
    have hm' : modeNonShmem m' := occ_event_noShmem (hns y (List.mem_of_getElem? hyj)) hyev
    exact ⟨c, a, b, m, m', members, k, hck, h.roster ▸ hros, hnd, ham, hbm,
      h.initialCount ▸ hinit, hk, hij, hbi, hbj, hmem, harr, mode_pairs_of_nonShmem hm hm' hpairs⟩
  · exact ⟨x, y, hxi, hyj, hlt, .inr (.inr (.inl hdeliv))⟩
  · refine ⟨x, y, hxi, hyj, hlt, .inr (.inr (.inr (.inl ?_)))⟩
    rcases hsync with ⟨a, b, c, m, hxe, hye, hrel, hrf, ⟨c', m1, m2, hrel', hacq', hpairs⟩⟩
    have hm1 := event_releaseOf?_nonShmem (occ_event_noShmem (hns x (List.mem_of_getElem? hxi)) hxe) hrel'
    have hm2 := event_acquireOf?_nonShmem (occ_event_noShmem (hns y (List.mem_of_getElem? hyj)) hye) hacq'
    exact ⟨a, b, c, m, hxe, hye, hrel, hrf, ⟨c', m1, m2, hrel', hacq', mode_pairs_of_nonShmem hm1 hm2 hpairs⟩⟩
  · refine ⟨x, y, hxi, hyj, hlt, .inr (.inr (.inr (.inr (.inl ?_))))⟩
    rcases hcount with ⟨a, ev, b, c, amt, m, cmp, n, m', hij, hbi, hbump, hbj, hcmp, hnb, hadds, hpairs⟩
    have hxev : x.event? = some (a, ev) := by simpa [hxi] using hbi
    have hyev : y.event? = some (b, .wait c cmp n m') := by simpa [hyj] using hbj
    have hm := event_bump?_nonShmem (occ_event_noShmem (hns x (List.mem_of_getElem? hxi)) hxev) hbump
    have hm' : modeNonShmem m' := occ_event_noShmem (hns y (List.mem_of_getElem? hyj)) hyev
    exact ⟨a, ev, b, c, amt, m, cmp, n, m', hij, hbi, hbump, hbj, hcmp, hnb, hadds,
      mode_pairs_of_nonShmem hm hm' hpairs⟩
  · rcases hbar with ⟨a, t, s, _, _, _, hdel, _⟩
    rw [hxi] at hdel; cases hdel
    exact False.elim (hns _ (List.mem_of_getElem? hxi))
  · rcases hquiet with ⟨a, t, s, _, _, _, _, _, hdel, _⟩
    rw [hxi] at hdel; cases hdel
    exact False.elim (hns _ (List.mem_of_getElem? hxi))

private theorem SameExec.hb_of_noShmem {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {hist : History} (hns : ∀ x ∈ hist, occNoShmem x) {p : Addr} {i j : Nat}
    (hhb : HB l₁ hist p i j) : HB l₂ hist p i j :=
  Relation.TransGen.lift id (fun _ _ hd => h.directHB_of_noShmem hns hd) hhb

private theorem SameExec.not_dataRace_of_noShmem {P : Type} {l₁ l₂ : Launch P} (h : SameExec l₁ l₂)
    {hist : History} (hns : ∀ x ∈ hist, occNoShmem x) (hnr : ¬ DataRace l₁ hist) :
    ¬ DataRace l₂ hist := by
  intro ⟨i, j, x, y, p, k, k', m, m', hlt, hxi, hyj, hax, hay, hwr, hna, hnhb⟩
  exact hnr ⟨i, j, x, y, p, k, k', m, m', hlt, hxi, hyj, hax, hay, hwr, hna,
    fun hhb => hnhb (h.hb_of_noShmem hns hhb)⟩

/-! ### Section 4: Generic `NoShmemCfg` invariant for launches without `.shmem` or `.initiate` -/

private structure NoShmemCfg {P : Type} (l : Launch P) (s : Config P) : Prop where
  dom : ∀ a, (s.pc a).isSome → (l.start a).isSome
  pending : s.pending = []
  waiting : ∀ a h t k, s.pc a = some (.waiting h t k) → ∀ e ∈ h :: t, eventNoShmem e.event
  hist : ∀ x ∈ s.history, occNoShmem x

private theorem fireGroup_noShmem {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m xs final vs)
    (hpend : m.pending = [])
    (hhist : ∀ x ∈ m.history, occNoShmem x)
    (hxs : ∀ e ∈ xs, eventNoShmem e.event) :
    final.pending = [] ∧ ∀ x ∈ final.history, occNoShmem x := by
  induction fg with
  | nil s => exact ⟨hpend, hhist⟩
  | @cons s x mem pend v xs' final' vs' _ _ _ hf _ ih =>
    have hx : eventNoShmem x.event := hxs x (by simp)
    have hxs' : ∀ e ∈ xs', eventNoShmem e.event := fun e he => hxs e (by simp [he])
    have hp : pend = [] := by
      cases hf with
      | initiate _ t _ => exact False.elim hx
      | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _
      | wait _ _ _ _ _ _ _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ => exact hpend
    have hh : ∀ z ∈ s.history ++ [.issued a x], occNoShmem z := by
      intro z hz
      rcases List.mem_append.mp hz with hz1 | hz2
      · exact hhist z hz1
      · simp only [List.mem_singleton] at hz2; subst hz2; exact hx
    exact ih hp hh hxs'

private theorem noShmemCfg_init {P : Type} (l : Launch P) (init : DistState) :
    NoShmemCfg l (l.initial init) where
  dom a ha := by
    simp only [Launch.initial] at ha
    cases hs : l.start a <;> simp [hs] at ha ⊢
  pending := rfl
  waiting a h t k hpc := by
    simp only [Launch.initial] at hpc
    cases hs : l.start a <;> simp [hs] at hpc
  hist x hx := by cases hx

private theorem noShmemCfg_step {P : Type} {l : Launch P}
    (hprog : ∀ a pc σ σ' h t k,
      (l.start a).isSome →
      ((l.program a).segment pc).run σ = some σ' →
      (l.program a).next pc σ = .emitGroup h t k →
      ∀ e ∈ h :: t, eventNoShmem e.event)
    {s u : Config P} {ch : Choice}
    (hi : NoShmemCfg l s) (hst : step l s ch u) : NoShmemCfg l u := by
  cases hst with
  | @deliver pre post o b old outstanding =>
    rw [hi.pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode owner acc succ =>
    subst hcode
    have hdomA : (l.start a).isSome := hi.dom a (by simp [atPC])
    refine ⟨?_, hi.pending, ?_, ?_⟩
    · intro b hb
      by_cases hba : b = a
      · subst hba; exact hdomA
      · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
    · intro b h t k hpc
      by_cases hba : b = a
      · subst hba
        simp only [Function.update_self] at hpc
        cases hnx : (l.program b).next pc s.mem with
        | finish => simp [hnx, Next.cursor] at hpc
        | emitGroup h' t' k' =>
          simp only [hnx, Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpc
          rcases hpc with ⟨rfl, rfl, rfl⟩
          exact hprog b pc s.mem mem h' t' k' hdomA succ hnx
      · simp only [Function.update_of_ne hba] at hpc
        exact hi.waiting b h t k hpc
    · intro x hx
      rcases List.mem_append.mp hx with hx1 | hx2
      · exact hi.hist x hx1
      · simp only [List.mem_singleton] at hx2; subst hx2; trivial
  | @fire a h t k final vs atPC owned evs =>
    have hdomA : (l.start a).isSome := hi.dom a (by simp [atPC])
    have hwt : ∀ e ∈ h :: t, eventNoShmem e.event := hi.waiting a h t k atPC
    obtain ⟨hpend', hhist'⟩ := fireGroup_noShmem evs hi.pending hi.hist hwt
    refine ⟨?_, hpend', ?_, hhist'⟩
    · intro b hb
      by_cases hba : b = a
      · subst hba; exact hdomA
      · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
    · intro b h' t' k' hpc
      by_cases hba : b = a
      · subst hba; simp at hpc
      · simp only [Function.update_of_ne hba] at hpc
        exact hi.waiting b h' t' k' hpc

private theorem noShmem_of_run {P : Type} {l : Launch P}
    (hprog : ∀ a pc σ σ' h t k,
      (l.start a).isSome →
      ((l.program a).segment pc).run σ = some σ' →
      (l.program a).next pc σ = .emitGroup h t k →
      ∀ e ∈ h :: t, eventNoShmem e.event)
    {init : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial init) sched f) :
    ∀ x ∈ f.history, occNoShmem x := by
  have go : ∀ {s t : Config P} {cs : Schedule}, Run l s cs t → NoShmemCfg l s → NoShmemCfg l t := by
    intro s t cs r
    induction r with
    | nil _ => exact id
    | cons st _ ih => exact fun hi => ih (noShmemCfg_step hprog hi st)
  exact (go run (noShmemCfg_init l init)).hist

/-! ### Section 5: Unified compiled launch (`rows 228–230` companion) -/

private theorem sameExec_unified (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) :
    SameExec (UnifiedCompiled.unifiedLaunch persistent inp w)
      (unifiedLaunchOwnRank persistent inp w) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private def withProdGuard' (b : BlockState) : BlockState :=
  let s := b.setReg "group_id" .int [] (Tile.scalar (0 : Int))
  let s := s.setReg "num_block_m" .int [] (Tile.scalar (1 : Int))
  s.setReg "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))

private theorem setReg_idemp' {s : BlockState} {dt : TileDType} {sh : TileShape}
    {nm : RegName} {v : Tile dt sh}
    (h1 : s.regs dt sh nm = some v)
    (h2 : ∀ dt' sh', ¬ (dt' = dt ∧ sh' = sh) → s.regs dt' sh' nm = none) :
    s.setReg nm dt sh v = s := by
  cases s with
  | mk mem regs pids undef numPids =>
    simp only [BlockState.setReg]
    congr 1
    funext dt' sh' nm'
    by_cases he : nm' = nm
    · subst he
      by_cases hd : dt' = dt
      · subst hd
        by_cases hs : sh' = sh
        · subst hs; simpa using h1.symm
        · simp [hs]; exact (h2 dt' sh' (by simp [hs])).symm
      · simp [hd]; exact (h2 dt' sh' (by simp [hd])).symm
    · simp [he]

private theorem withProdGuard'_eq_of_counter {k : Fin 2} {b : BlockState}
    (hg : UnifiedCompiled.ProdPcGuard k .counter b) :
    withProdGuard' b = b := by
  rcases hg with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
  unfold withProdGuard'
  dsimp only
  rw [setReg_idemp' h1a h1b, setReg_idemp' h2a h2b, setReg_idemp' h3a h3b]

private theorem withProdGuard'_eq_of_afterLast {k : Fin 2} {b : BlockState}
    (hg : UnifiedCompiled.ProdPcGuard k .afterLast b) :
    withProdGuard' b = b :=
  withProdGuard'_eq_of_counter (k := k) hg

set_option maxRecDepth 20000 in
private theorem prod_prepare_counter_next (persistent : Bool) (r k : Fin 2) (b : BlockState)
    (hg : UnifiedCompiled.ProdPcGuard k .counter b) :
    (((UnifiedCompiled.prodCursorOf persistent r .counter).prepare (UnifiedCompiled.prodArgs r k) b).bind (·.next)).map Prod.fst =
      some (UnifiedCompiled.gProdCounter r) := by
  rw [← withProdGuard'_eq_of_counter hg]
  cases persistent <;> fin_cases r <;> fin_cases k <;> rfl'

set_option maxRecDepth 20000 in
private theorem prod_prepare_afterLast_next (persistent : Bool) (r k : Fin 2) (b : BlockState)
    (hg : UnifiedCompiled.ProdPcGuard k .afterLast b) :
    (((UnifiedCompiled.prodCursorOf persistent r .afterLast).prepare (UnifiedCompiled.prodArgs r k) b).bind (·.next)).map Prod.fst =
      some (UnifiedCompiled.gProdBarrier r) := by
  rw [← withProdGuard'_eq_of_afterLast hg]
  cases persistent <;> fin_cases r <;> fin_cases k <;> rfl'

private theorem prodProgram_next_noShmem (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (r k : Fin 2) (pc : UnifiedCompiled.ProdPC) (σ : DistState)
    {h : Emission} {t : List Emission} {cont : List (Option MemCell) → UnifiedCompiled.ProdPC}
    (hnx : (UnifiedCompiled.prodProgram persistent inp r k).next pc σ = .emitGroup h t cont) :
    ∀ e ∈ h :: t, eventNoShmem e.event := by
  by_cases hg : UnifiedCompiled.ProdPcGuard k pc (σ.view (UnifiedCompiled.prod r k))
  · cases pc with
    | afterFirst =>
      simp only [UnifiedCompiled.prodProgram, hg, ↓reduceIte] at hnx
      cases h0 : (agentProgramLocal (UnifiedCompiled.prodArgs r k)).next
          (UnifiedCompiled.prodCursorOf persistent r .afterFirst) σ with
      | finish => rw [h0] at hnx; cases hnx
      | emitGroup _ _ _ => rw [h0] at hnx; cases hnx
    | reset =>
      simp only [UnifiedCompiled.prodProgram, hg, ↓reduceIte] at hnx
      cases h0 : (agentProgramLocal (UnifiedCompiled.prodArgs r k)).next
          (UnifiedCompiled.prodCursorOf persistent r .reset) σ with
      | finish => rw [h0] at hnx; cases hnx
      | emitGroup _ _ _ => rw [h0] at hnx; cases hnx
    | counter =>
      have hprep := prod_prepare_counter_next persistent r k (σ.view (UnifiedCompiled.prod r k)) hg
      simp only [UnifiedCompiled.prodProgram, hg, ↓reduceIte] at hnx
      have hbase : (agentProgramLocal (UnifiedCompiled.prodArgs r k)).next
          (UnifiedCompiled.prodCursorOf persistent r .counter) σ =
          match ((UnifiedCompiled.prodCursorOf persistent r .counter).prepare
              (UnifiedCompiled.prodArgs r k) (σ.view (UnifiedCompiled.prod r k))).bind (·.next) with
          | none => .finish
          | some (group, rest) =>
            .emitGroup (group.head.emission (UnifiedCompiled.prod r k))
              (group.tail.map (SiteEvent.emission (UnifiedCompiled.prod r k))) (rest.resume group) := rfl
      rw [hbase] at hnx
      cases hbn : ((UnifiedCompiled.prodCursorOf persistent r .counter).prepare
          (UnifiedCompiled.prodArgs r k) (σ.view (UnifiedCompiled.prod r k))).bind (·.next) with
      | none => simp [hbn] at hprep
      | some gr =>
        rcases gr with ⟨group, rest⟩
        simp only [hbn, Option.map_some, Option.some.injEq] at hprep
        subst hprep
        rw [hbn] at hnx
        cases hnx
        intro e he
        simp only [UnifiedCompiled.gProdCounter, List.map_nil, List.mem_singleton] at he
        subst he
        simp [SiteEvent.emission, eventNoShmem, modeNonShmem]
    | afterLast =>
      have hprep := prod_prepare_afterLast_next persistent r k (σ.view (UnifiedCompiled.prod r k)) hg
      simp only [UnifiedCompiled.prodProgram, hg, ↓reduceIte] at hnx
      have hbase : (agentProgramLocal (UnifiedCompiled.prodArgs r k)).next
          (UnifiedCompiled.prodCursorOf persistent r .afterLast) σ =
          match ((UnifiedCompiled.prodCursorOf persistent r .afterLast).prepare
              (UnifiedCompiled.prodArgs r k) (σ.view (UnifiedCompiled.prod r k))).bind (·.next) with
          | none => .finish
          | some (group, rest) =>
            .emitGroup (group.head.emission (UnifiedCompiled.prod r k))
              (group.tail.map (SiteEvent.emission (UnifiedCompiled.prod r k))) (rest.resume group) := rfl
      rw [hbase] at hnx
      cases hbn : ((UnifiedCompiled.prodCursorOf persistent r .afterLast).prepare
          (UnifiedCompiled.prodArgs r k) (σ.view (UnifiedCompiled.prod r k))).bind (·.next) with
      | none => simp [hbn] at hprep
      | some gr =>
        rcases gr with ⟨group, rest⟩
        simp only [hbn, Option.map_some, Option.some.injEq] at hprep
        subst hprep
        rw [hbn] at hnx
        cases hnx
        intro e he
        simp only [UnifiedCompiled.gProdBarrier, List.map_nil, List.mem_singleton] at he
        subst he
        simp [SiteEvent.emission, eventNoShmem, modeNonShmem]
  · simp [UnifiedCompiled.prodProgram, hg] at hnx

private theorem repCta_next_noShmem (w : CellWrites) (r p : Fin 2)
    (pc : RepairedSourceConsumer.RepPC) (σ : DistState)
    {h : Emission} {t : List Emission} {cont : List (Option MemCell) → RepairedSourceConsumer.RepPC}
    (hnx : ((RepairedSourceConsumer.repairedLocalLaunch w).program
      (RepairedSourceConsumer.cta r p)).next pc σ = .emitGroup h t cont) :
    ∀ e ∈ h :: t, eventNoShmem e.event := by
  have hspec := RepairedSourceConsumer.repairedLocal_program_next_spec w r p pc σ hnx
  rcases hspec with ⟨rfl, _, hpc⟩
  intro e he
  simp only [List.mem_singleton] at he
  subst he
  cases pc with
  | start =>
    rw [hpc.1]; simp [RepairedSourceConsumer.gWaitGemm, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | localReduce =>
    rw [hpc.1]; simp [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | preWait =>
    rw [hpc.1]; simp [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | afterPre =>
    by_cases hp : p = 0
    · simp only [hp, ↓reduceIte] at hpc
      rw [hpc.1]; simp [RepairedSourceConsumer.gStoreTopk, SiteEvent.emission, eventNoShmem, modeNonShmem]
    · simp only [hp, ↓reduceIte] at hpc
      rw [hpc.1]; simp [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | poll0 =>
    rw [hpc.2.1]; simp [RepairedSourceConsumer.gPollTopk, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | poll1 =>
    rw [hpc.2.1]; simp [RepairedSourceConsumer.gPollTopk, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | postArrive =>
    rw [hpc.2.1]; simp [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | postWait =>
    rw [hpc.1]; simp [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | allreduce => exact False.elim hpc

private theorem unified_start_cases (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) (a : Agent)
    (hs : ((UnifiedCompiled.unifiedLaunch persistent inp w).start a).isSome) :
    (∃ r k : Fin 2, a = UnifiedCompiled.prod r k) ∨
    (∃ r p : Fin 2, a = RepairedSourceConsumer.cta r p) := by
  unfold UnifiedCompiled.unifiedLaunch at hs
  dsimp only at hs
  split at hs
  · exact .inl ⟨0, 0, rfl⟩
  · exact .inl ⟨0, 1, rfl⟩
  · exact .inl ⟨1, 0, rfl⟩
  · exact .inl ⟨1, 1, rfl⟩
  · exact .inr ⟨0, 0, rfl⟩
  · exact .inr ⟨0, 1, rfl⟩
  · exact .inr ⟨1, 0, rfl⟩
  · exact .inr ⟨1, 1, rfl⟩
  · simp at hs

private theorem unified_noShmem_of_run (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {init : DistState} {sched : Schedule} {f : Config UnifiedCompiled.UnifiedPC}
    (run : Run (UnifiedCompiled.unifiedLaunch persistent inp w)
      ((UnifiedCompiled.unifiedLaunch persistent inp w).initial init) sched f) :
    ∀ x ∈ f.history, occNoShmem x := by
  refine noShmem_of_run (fun a pc σ _ h t cont hst _ hnx => ?_) run
  rcases unified_start_cases persistent inp w a hst with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
  · have hprog : (UnifiedCompiled.unifiedLaunch persistent inp w).program (UnifiedCompiled.prod r k) =
        UnifiedCompiled.liftLeft (UnifiedCompiled.prodProgram persistent inp r k) (UnifiedCompiled.prod r k) := by
      fin_cases r <;> fin_cases k <;> rfl
    rw [hprog] at hnx
    cases pc with
    | inr _ => simp [UnifiedCompiled.liftLeft] at hnx
    | inl pc' =>
      simp only [UnifiedCompiled.liftLeft] at hnx
      cases hp : (UnifiedCompiled.prodProgram persistent inp r k).next pc' σ with
      | finish => simp [hp] at hnx
      | emitGroup h' t' k' =>
        simp only [hp, Next.emitGroup.injEq] at hnx
        rcases hnx with ⟨rfl, rfl, _⟩
        exact prodProgram_next_noShmem persistent inp r k pc' σ hp
  · have hprog : (UnifiedCompiled.unifiedLaunch persistent inp w).program (RepairedSourceConsumer.cta r p) =
        UnifiedCompiled.liftRight ((RepairedSourceConsumer.repairedLocalLaunch w).program
          (RepairedSourceConsumer.cta r p)) (RepairedSourceConsumer.cta r p) := by
      fin_cases r <;> fin_cases p <;> rfl
    rw [hprog] at hnx
    cases pc with
    | inl _ => simp [UnifiedCompiled.liftRight] at hnx
    | inr pc' =>
      simp only [UnifiedCompiled.liftRight] at hnx
      cases hp : ((RepairedSourceConsumer.repairedLocalLaunch w).program
          (RepairedSourceConsumer.cta r p)).next pc' σ with
      | finish => simp [hp] at hnx
      | emitGroup h' t' k' =>
        simp only [hp, Next.emitGroup.injEq] at hnx
        rcases hnx with ⟨rfl, rfl, _⟩
        exact repCta_next_noShmem w r p pc' σ hp

/-- `SoundLaunch` for `unifiedLaunchOwnRank`, transported from `UnifiedCompiled.unified_sound`. -/
theorem unified_ownRank_sound (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) :
    SoundLaunch (unifiedLaunchOwnRank persistent inp w) :=
  (sameExec_unified persistent inp w).soundLaunch (UnifiedCompiled.unified_sound persistent inp w)

/-- All-schedules `DRF` for `unifiedLaunchOwnRank` at `reach := .ownRank`. -/
theorem unified_ownRank_drf (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    DRF (unifiedLaunchOwnRank persistent inp w) init := by
  intro sched f run
  have runG := (sameExec_unified persistent inp w).symm'.run run
  exact (sameExec_unified persistent inp w).not_dataRace_of_noShmem
    (unified_noShmem_of_run persistent inp w runG)
    (UnifiedCompiled.unified_drf persistent inp w hv sched f runG)

/-- Candidate companion for signed row `230` (`UnifiedCompiled.unified_can_complete_from_every_prefix`),
sitting beside row `230` at `reach := .ownRank`. -/
theorem unified_ownRank_can_complete_from_every_prefix (persistent : Bool)
    (inp : RepairedSourceConsumer.Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    CanCompleteFromEveryPrefix (unifiedLaunchOwnRank persistent inp w) init :=
  (sameExec_unified persistent inp w).canCompleteFromEveryPrefix
    (UnifiedCompiled.unified_can_complete_from_every_prefix persistent inp w hv)

/-- Candidate companion for signed row `229` (`UnifiedCompiled.unified_completes`),
sitting beside row `229` at `reach := .ownRank`. -/
theorem unified_ownRank_completes (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    Completes (unifiedLaunchOwnRank persistent inp w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    unified_ownRank_can_complete_from_every_prefix persistent inp w hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, unified_ownRank_drf persistent inp w hv sched final run⟩

/-- Candidate companion for signed row `228` (`UnifiedCompiled.unified_implements_all`),
sitting beside row `228` at `reach := .ownRank`. -/
theorem unified_ownRank_implements_all (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    ImplementsAll (unifiedLaunchOwnRank persistent inp w) init
      (fun f => UnifiedCompiled.unifiedPost inp init f.mem) := by
  refine ⟨⟨unified_ownRank_sound persistent inp w,
           unified_ownRank_drf persistent inp w hv,
           fun sched f run hf =>
             UnifiedCompiled.unified_no_fault persistent inp w hv sched f
               ((sameExec_unified persistent inp w).symm'.run run)
               ((sameExec_unified persistent inp w).symm'.fault hf)⟩,
          fun sched f run hcomp =>
            (UnifiedCompiled.unified_implements_all persistent inp w hv).2 sched f
              ((sameExec_unified persistent inp w).symm'.run run) hcomp⟩

/-! ### Section 6: Scaled compiled consumer (`rows 231–233` companion) -/

private theorem sameExec_scaled (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    SameExec (ScaledConsumer.scaledLaunch P hP twoChunks w)
      (scaledLaunchOwnRank P hP twoChunks w) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem fixedGroup_noShmem {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledConsumer.ScaledPC twoChunks} {g : SiteGroup}
    (hfg : ScaledConsumer.fixedGroup P twoChunks r p pc = some g) :
    eventNoShmem (g.head.emission (ScaledConsumer.cta r p)).event := by
  cases pc with
  | start =>
    simp [ScaledConsumer.fixedGroup] at hfg; subst hfg
    simp [ScaledConsumer.gWaitGemmS, SiteEvent.emission, eventNoShmem, modeNonShmem]
  | inChunk ch st =>
    cases st with
    | localReduce | postArrive =>
      simp [ScaledConsumer.fixedGroup] at hfg; subst hfg
      simp [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
    | preWait | postWait =>
      simp [ScaledConsumer.fixedGroup] at hfg; subst hfg
      simp [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, eventNoShmem, modeNonShmem]
    | afterPre =>
      simp only [ScaledConsumer.fixedGroup] at hfg
      split at hfg <;> cases hfg <;>
        simp [ScaledConsumer.gStoreTopkS, RepairedSourceConsumer.gBumpGrid,
              SiteEvent.emission, eventNoShmem, modeNonShmem]
    | poll0 | poll1 =>
      simp [ScaledConsumer.fixedGroup] at hfg; subst hfg
      simp [ScaledConsumer.gPollTopkS, SiteEvent.emission, eventNoShmem, modeNonShmem]
    | allreduce =>
      simp only [ScaledConsumer.fixedGroup] at hfg
      split at hfg <;> cases hfg
      simp [ScaledConsumer.gWaitGemmS, SiteEvent.emission, eventNoShmem, modeNonShmem]

private theorem scaled_noShmem_of_run (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {init : DistState} {sched : Schedule} {f : Config (ScaledConsumer.ScaledPC twoChunks)}
    (run : Run (ScaledConsumer.scaledLaunch P hP twoChunks w)
      ((ScaledConsumer.scaledLaunch P hP twoChunks w).initial init) sched f) :
    ∀ x ∈ f.history, occNoShmem x := by
  refine noShmem_of_run (fun a pc σ _ h t cont hst hrun hnx => ?_) run
  obtain ⟨r, p, rfl⟩ := (ScaledConsumer.scaledLaunch_start_iff P hP twoChunks w a).mp hst
  obtain ⟨hact, hg, _, _, _⟩ := ScaledConsumer.scaled_segment_preserves_guard (hP := hP) (w := w) hrun
  have hnext := ScaledConsumer.scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
  rw [hnext] at hnx
  cases hfg : ScaledConsumer.fixedGroup P twoChunks r p pc with
  | none => simp [hfg] at hnx
  | some g =>
    simp only [hfg, Next.emitGroup.injEq] at hnx
    rcases hnx with ⟨rfl, rfl, _⟩
    intro e he
    simp only [List.mem_singleton] at he
    subst he
    exact fixedGroup_noShmem hfg

/-- `SoundLaunch` for `scaledLaunchOwnRank`, transported from `ScaledConsumer.scaled_sound`. -/
theorem scaled_ownRank_sound (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    SoundLaunch (scaledLaunchOwnRank P hP twoChunks w) :=
  (sameExec_scaled P hP twoChunks w).soundLaunch (ScaledConsumer.scaled_sound P hP twoChunks w)

/-- All-schedules `DRF` for `scaledLaunchOwnRank` at `reach := .ownRank`. -/
theorem scaled_ownRank_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    DRF (scaledLaunchOwnRank P hP twoChunks w) init := by
  intro sched f run
  have runG := (sameExec_scaled P hP twoChunks w).symm'.run run
  exact (sameExec_scaled P hP twoChunks w).not_dataRace_of_noShmem
    (scaled_noShmem_of_run P hP twoChunks w runG)
    (ScaledConsumer.scaled_drf P hP twoChunks w hv sched f runG)

/-- Candidate companion for signed row `233` (`ScaledConsumer.scaled_can_complete_from_every_prefix`),
sitting beside row `233` at `reach := .ownRank`. -/
theorem scaled_ownRank_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (scaledLaunchOwnRank P hP twoChunks w) init :=
  (sameExec_scaled P hP twoChunks w).canCompleteFromEveryPrefix
    (ScaledConsumer.scaled_can_complete_from_every_prefix P hP twoChunks w hv)

/-- Candidate companion for signed row `232` (`ScaledConsumer.scaled_completes`),
sitting beside row `232` at `reach := .ownRank`. -/
theorem scaled_ownRank_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    Completes (scaledLaunchOwnRank P hP twoChunks w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    scaled_ownRank_can_complete_from_every_prefix P hP twoChunks w hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, scaled_ownRank_drf P hP twoChunks w hv sched final run⟩

/-- Candidate companion for signed row `231` (`ScaledConsumer.scaled_implements_all`),
sitting beside row `231` at `reach := .ownRank`. -/
theorem scaled_ownRank_implements_all (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ImplementsAll (scaledLaunchOwnRank P hP twoChunks w) init
      (fun f => ScaledConsumer.scaledPost P twoChunks inp init f.mem) := by
  refine ⟨⟨scaled_ownRank_sound P hP twoChunks w,
           scaled_ownRank_drf P hP twoChunks w hv,
           fun sched f run hf =>
             ScaledConsumer.scaled_no_fault P hP twoChunks w hv sched f
               ((sameExec_scaled P hP twoChunks w).symm'.run run)
               ((sameExec_scaled P hP twoChunks w).symm'.fault hf)⟩,
          fun sched f run hcomp =>
            (ScaledConsumer.scaled_implements_all P hP twoChunks w hv).2 sched f
              ((sameExec_scaled P hP twoChunks w).symm'.run run) hcomp⟩

/-! ### Section 7: Raw `agentProgram` scaled consumer (`rows 234–238` companion) -/

private theorem sameExec_scaledSource (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    SameExec (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w)
      (scaledSourceLaunchOwnRank P hP twoChunks w) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Candidate companion for signed row `234` (`ScaledRawTransfer.scaledSource_drf`),
sitting beside row `234` at `reach := .ownRank`. -/
theorem scaledSource_ownRank_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    DRF (scaledSourceLaunchOwnRank P hP twoChunks w) init := by
  intro sched fS runS
  have runSG := (sameExec_scaledSource P hP twoChunks w).symm'.run runS
  obtain ⟨fL, runL, hsim⟩ := ScaledRawTransfer.scaledSource_sim_backward P hP twoChunks w hw hv runSG
  have hnsL := scaled_noShmem_of_run P hP twoChunks w runL
  have hnsS : ∀ x ∈ fS.history, occNoShmem x := by
    rw [congrArg Machine.history hsim.1]; exact hnsL
  exact (sameExec_scaledSource P hP twoChunks w).not_dataRace_of_noShmem hnsS
    (ScaledRawTransfer.scaledSource_drf P hP twoChunks w hw hv sched fS runSG)

/-- Candidate companion for signed row `235` (`ScaledRawTransfer.scaledSource_no_fault`),
sitting beside row `235` at `reach := .ownRank`. -/
theorem scaledSource_ownRank_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (scaledSourceLaunchOwnRank P hP twoChunks w)
        ((scaledSourceLaunchOwnRank P hP twoChunks w).initial init) sched final →
      ¬ Fault (scaledSourceLaunchOwnRank P hP twoChunks w) final :=
  fun sched final runS hf =>
    ScaledRawTransfer.scaledSource_no_fault P hP twoChunks w hw hv sched final
      ((sameExec_scaledSource P hP twoChunks w).symm'.run runS)
      ((sameExec_scaledSource P hP twoChunks w).symm'.fault hf)

/-- Candidate companion for signed row `236` (`ScaledRawTransfer.scaledSource_can_complete_from_every_prefix`),
sitting beside row `236` at `reach := .ownRank`. -/
theorem scaledSource_ownRank_can_complete_from_every_prefix (P : Nat) (hP : 0 < P)
    (twoChunks : Bool) (w : CellWrites) {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (scaledSourceLaunchOwnRank P hP twoChunks w) init :=
  (sameExec_scaledSource P hP twoChunks w).canCompleteFromEveryPrefix
    (ScaledRawTransfer.scaledSource_can_complete_from_every_prefix P hP twoChunks w hw hv)

/-- Candidate companion for signed row `237` (`ScaledRawTransfer.scaledSource_completes`),
sitting beside row `237` at `reach := .ownRank`. -/
theorem scaledSource_ownRank_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    Completes (scaledSourceLaunchOwnRank P hP twoChunks w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    scaledSource_ownRank_can_complete_from_every_prefix P hP twoChunks w hw hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, scaledSource_ownRank_drf P hP twoChunks w hw hv sched final run⟩

/-- Candidate companion for signed row `238` (`ScaledRawTransfer.scaledSource_post`),
sitting beside row `238` at `reach := .ownRank`. -/
theorem scaledSource_ownRank_post (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (scaledSourceLaunchOwnRank P hP twoChunks w)
        ((scaledSourceLaunchOwnRank P hP twoChunks w).initial init) sched final →
      Complete final → ScaledConsumer.scaledPost P twoChunks inp init final.mem :=
  fun sched final runS hcomp =>
    ScaledRawTransfer.scaledSource_post P hP twoChunks w hw hv sched final
      ((sameExec_scaledSource P hP twoChunks w).symm'.run runS) hcomp

/-! ### Section 8: Axiom audits -/

#axiomsClean unified_ownRank_sound
#axiomsClean unified_ownRank_drf
#axiomsClean unified_ownRank_implements_all
#axiomsClean unified_ownRank_completes
#axiomsClean unified_ownRank_can_complete_from_every_prefix
#axiomsClean scaled_ownRank_sound
#axiomsClean scaled_ownRank_drf
#axiomsClean scaled_ownRank_implements_all
#axiomsClean scaled_ownRank_completes
#axiomsClean scaled_ownRank_can_complete_from_every_prefix
#axiomsClean scaledSource_ownRank_drf
#axiomsClean scaledSource_ownRank_no_fault
#axiomsClean scaledSource_ownRank_can_complete_from_every_prefix
#axiomsClean scaledSource_ownRank_completes
#axiomsClean scaledSource_ownRank_post

end
end VeriTile.Bench.MoeReduceAR.OwnRank

/-! ### Section 9: Pinned trust prints on all eleven candidate theorems -/

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post

/-! ### Section 10: Statement surface subset checks on all eleven candidate theorems -/

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedPC,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedValidInit,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unifiedPost, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedPC,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedValidInit, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedPC,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedValidInit,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledPC,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledPost, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledPC,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledPC,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.DRF,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.Config,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks, VeriTile.Dist.Fault,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Launch.initial, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites,
   VeriTile.Dist.CellWrites.put, VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post ⊆
  [VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledPost, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.Complete,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.numRanks, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Triton.MemCell]
