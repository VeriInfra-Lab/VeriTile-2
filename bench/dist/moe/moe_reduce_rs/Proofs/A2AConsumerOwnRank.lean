-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619,758
-- Licence: MIT
-- Changes: Issue #1794 — ownRank companion for the D4 a2a consumer launch, sitting beside the unchanged signed .global rows (275-277)
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements

/-! # D4 (`moe_reduce_rs`) A2A Consumer `ownRank` Companion (#1794)

Companion launch `launchOwnRank` (`reach := .ownRank`) and its three candidate theorems
(`a2a_ownRank_implements_all`, `a2a_ownRank_completes`, `a2a_ownRank_can_complete`),
sitting beside the unchanged signed `.global` rows 275–277
(`A2AConsumerImplements.a2a_implements_all`, `A2AConsumerComplete.a2a_completes`,
`A2AConsumerComplete.a2a_can_complete`).

Every non-`reach` field of `launchOwnRank` is definitionally identical to
`A2AConsumerSound.launch`. Because `step`, `Run`, `Fault`, `SoundLaunch`, and
`CanCompleteFromEveryPrefix` do not inspect `Launch.reach`, execution and invariants
transport directly between `launchOwnRank` and `launch`. For `DRF`, every synchronization
edge used in `A2AConsumerRace` is either program order or a CUDA `.atomic` `ReadsFrom`
edge on `counter` (`.gpu .acqRel`) or `ready` (`.gpu`/`.sys .release` → `.gpu .acquire`),
none of which uses a `.shmem` mode; therefore `a2a_ownRank_drf` holds at `reach := .ownRank`
with zero new trust assumptions (`#print_trust_assumptions`: `none`).
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerDRF VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents VeriTile.Bench.MoeReduceRS.A2AConsumerHist
open VeriTile.Bench.MoeReduceRS.A2AConsumerRace VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
open VeriTile.Bench.MoeReduceRS.A2AConsumerWords VeriTile.Bench.MoeReduceRS.A2AConsumerProgress
open VeriTile.Bench.MoeReduceRS.A2AConsumerComplete VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
open VeriTile.Bench.MoeReduceRS.A2AConsumerImplements
noncomputable section

/-- The D4 a2a consumer launch at `reach := .ownRank`, sitting beside the unchanged
signed `.global` launch `A2AConsumerSound.launch`. -/
def launchOwnRank (keep : Bool) (w : CellWrites) : Launch PC :=
  { launch keep w with reach := .ownRank }

/-! ### Reach-invariant execution transport -/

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

private theorem sameExec_ownRank (keep : Bool) (w : CellWrites) :
    SameExec (launchOwnRank keep w) (launch keep w) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Transport a run of `launchOwnRank` to a run of the signed `.global` `launch`. -/
theorem run_to_global {keep : Bool} {w : CellWrites} {s f : Config PC} {sched : Schedule}
    (run : Run (launchOwnRank keep w) s sched f) : Run (launch keep w) s sched f :=
  (sameExec_ownRank keep w).run run

/-- Transport a run of the signed `.global` `launch` to a run of `launchOwnRank`. -/
theorem run_of_global {keep : Bool} {w : CellWrites} {s f : Config PC} {sched : Schedule}
    (run : Run (launch keep w) s sched f) : Run (launchOwnRank keep w) s sched f :=
  (sameExec_ownRank keep w).symm'.run run

/-! ### Happens-before and data-race freedom at `reach := .ownRank` -/

private theorem po_hb_ownRank {keep : Bool} {w : CellWrites} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    (hi : At h i (fun o => o.program? = some a)) (hj : At h j (fun o => o.program? = some a)) (lt : i < j) :
    HB (launchOwnRank keep w) h p i j := by
  obtain ⟨x, hx, ex⟩ := hi
  obtain ⟨y, hy, ey⟩ := hj
  exact .single ⟨x, y, hx, hy, lt, .inl ⟨a, ex, ey⟩⟩

private theorem rf_counter_ownRank {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {p : Addr} {r j j' : Fin 2} {q' q : Nat}
    (a : At s.history q' (IsRmw r j')) (b : At s.history q (IsRmw r j)) (lt : q' < q)
    (nores : ∀ k, q' < k → k < q → ∀ j'', ¬ At s.history k (IsReset r j'')) :
    HB (launchOwnRank keep w) s.history p q' q := by
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, v', rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (prodAgent r j', rmwEvent r)) (acq := (prodAgent r j, rmwEvent r))
    (c := .word (counterAddr r)) (m := .atomic .gpu .acqRel)
    ⟨.word (counterAddr r), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, rfl, rfl, rfl, rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, hR, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · obtain ⟨r', j'', rfl, rfl, hq⟩ : ∃ r' j'', X = .prod r' j'' ∧ pX = .prod .ready ∧ counterAddr r = counterAddr r' := by
        rcases foot_roleW (hW _ hs.2) with ⟨r', -, hq, -⟩ | ⟨r', j'', -, -, -, hq, -⟩ | ⟨r', j'', e1, e2, hq⟩
        · simp [counterAddr] at hq
        · simp [counterAddr] at hq
        · exact ⟨r', j'', e1, e2, hq⟩
      have e := counterAddr_inj hq
      subst e
      exact (nores k h1 h2 j'' ⟨_, hk, R, W, rfl, hs.2⟩).elim
  · change (kd, counterAddr r, md) ∈ e.event.accesses at hacc
    rcases issued_sync (.inr ⟨X, pX, hd, t, e, rfl, hg, he⟩) hacc (.inl rfl) with
      ⟨r', j'', -, -, rfl, rfl⟩ | ⟨r', j'', -, hq, -⟩ | ⟨r', -, hq, -⟩
    · exact ⟨rfl, _, _, rfl⟩
    · exact (counterAddr_ne_readyAddr _ _ hq).elim
    · exact (counterAddr_ne_readyAddr _ _ hq).elim

private theorem rf_ready_ownRank {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {p : Addr} {r j : Fin 2} {z wt : Nat}
    (a : At s.history z (IsRdy keep r j)) (b : At s.history wt (IsWait r)) (lt : z < wt) :
    HB (launchOwnRank keep w) s.history p z wt := by
  have az := a
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (prodAgent r j, readyEvent keep r)) (acq := (ctaAgent r, readyWait r))
    (c := .word (readyAddr r)) (m := .atomic (if keep then .sys else .gpu) .release)
    ⟨.word (readyAddr r), .atomic (if keep then .sys else .gpu) .release, .atomic .gpu .acquire, rfl, rfl,
      rfl, rfl, by cases keep <;> first | rfl | exact True.intro, rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, hR, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · have := hW _ hs.2; rw [footW_ready] at this; cases this
  · change (kd, readyAddr r, md) ∈ e.event.accesses at hacc
    rcases issued_sync (.inr ⟨X, pX, hd, t, e, rfl, hg, he⟩) hacc (.inr rfl) with
      ⟨r', j'', -, hq, -⟩ | ⟨r', j'', hd', hq, -⟩ | ⟨r', -, -, rfl⟩
    · exact (counterAddr_ne_readyAddr _ _ hq.symm).elim
    · have e := readyAddr_inj hq.symm
      subst e
      have := rdy_one hh az ⟨_, hk, hd'⟩
      omega
    · cases hwr

private theorem input_hb_ownRank {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {p : Addr} {r j : Fin 2} {iw ib : Nat} (hw : At s.history iw (IsInW r j)) (hb : At s.history ib (IsCtaB r)) :
    iw < ib ∧ HB (launchOwnRank keep w) s.history p iw ib := by
  obtain ⟨wt, hwb, aw⟩ := hh.ctab_wait r ib hb
  obtain ⟨j1, z, hz, az⟩ := hh.wait_rdy r wt aw
  obtain ⟨q1, hq1, a1, ho⟩ := hh.last r j1 z (.inl az)
  have tail : HB (launchOwnRank keep w) s.history p q1 ib :=
    ((po_hb_ownRank (At.prog a1 rmw_prog) (At.prog az rdy_prog) hq1).trans (rf_ready_ownRank hh az aw hz)).trans
      (po_hb_ownRank (At.prog aw wait_prog) (At.prog hb ctab_prog) hwb)
  by_cases e : j = j1
  · subst e
    have := hh.inw_rmw r j iw q1 hw a1
    exact ⟨by omega, (po_hb_ownRank (At.prog hw inw_prog) (At.prog a1 rmw_prog) this).trans tail⟩
  · obtain ⟨q', hq', a', nores⟩ := ho j e
    have := hh.inw_rmw r j iw q' hw a'
    exact ⟨by omega, ((po_hb_ownRank (At.prog hw inw_prog) (At.prog a' rmw_prog) this).trans
      (rf_counter_ownRank hh a' a1 hq' nores)).trans tail⟩

private theorem reset_hb_ownRank {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {p : Addr} {r j j' : Fin 2} (hne : j ≠ j') {a b : Nat}
    (ha : At s.history a (IsReset r j)) (hb : At s.history b (IsRmw r j')) :
    b < a ∧ HB (launchOwnRank keep w) s.history p b a := by
  obtain ⟨q, hqa, aq, ho⟩ := hh.last r j a (.inr ha)
  obtain ⟨q', hq', a', nores⟩ := ho j' (Ne.symm hne)
  have e := hh.rmw_uniq r j' q' b a' hb
  subst e
  exact ⟨by omega, (rf_counter_ownRank hh a' aq hq' nores).trans (po_hb_ownRank (At.prog aq rmw_prog) (At.prog ha reset_prog) hqa)⟩

private theorem seg_pair_ownRank {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {q : Addr} {a b : Nat} {X Y : Who} {pX pY : PC} {RX WX RY WY : Set Addr} (hXY : X ≠ Y)
    (ha : s.history[a]? = some (.segment X.agent RX WX)) (hb : s.history[b]? = some (.segment Y.agent RY WY))
    (hWX : ∀ c ∈ WX, footW X pX c = Bool.true) (hRY : ∀ c ∈ RY, footR Y pY c = Bool.true)
    (hWY : ∀ c ∈ WY, footW Y pY c = Bool.true) (hqa : q ∈ WX) (hqb : q ∈ RY ∨ q ∈ WY) :
    (a < b → HB (launchOwnRank keep w) s.history q a b) ∧
    (b < a → HB (launchOwnRank keep w) s.history q b a) := by
  rcases foot_roleW (hWX q hqa) with ⟨r, rfl, hq1, hq2⟩ | ⟨r, j, rfl, rfl, hsp, hq1, hq2⟩ | ⟨r, j, rfl, rfl, rfl⟩
  · rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', -, -, -, h⟩ | h <;> rw [hq1] at h <;> simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨r', rfl, -, h⟩ | ⟨r', j', -, -, -, h, -⟩ | ⟨r', j', -, -, h⟩
      · exact (hXY (by rw [hq2] at h; rw [Fin.ext h])).elim
      · rw [hq1] at h; simp at h
      · rw [h] at hq1; simp [counterAddr] at hq1
  · rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', rfl, -, hs', -⟩ | h
      · have e : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        subst e
        obtain ⟨lt, hb'⟩ := input_hb_ownRank (w := w) (p := q) hh (r := r) (j := j)
          ⟨_, ha, RX, WX, rfl, q, hqa, hq1⟩ ⟨_, hb, RY, WY, rfl, q, hqb, hq1⟩
        exact ⟨fun _ => hb', fun h => absurd lt (by omega)⟩
      · rw [hq1] at h; simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨r', -, h, -⟩ | ⟨r', j', rfl, -, hs', -, ho'⟩ | ⟨r', j', -, -, h⟩
      · rw [hq1] at h; simp at h
      · have e1 : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        have e2 : j = j' := Fin.ext (hq2.symm.trans ho')
        subst e1 e2
        exact (hXY rfl).elim
      · rw [h] at hq1; simp [counterAddr] at hq1
  · rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY _ hqb) with ⟨r', -, -, -, h⟩ | h <;> simp [counterAddr] at h
    · rcases foot_roleW (hWY _ hqb) with ⟨r', -, h, -⟩ | ⟨r', j', -, -, -, h, -⟩ | ⟨r', j', rfl, rfl, h⟩
      · simp [counterAddr] at h
      · simp [counterAddr] at h
      · have e := counterAddr_inj h
        subst e
        have := last_uniq hh (hh.last r j a (.inr ⟨_, ha, RX, WX, rfl, hqa⟩))
          (hh.last r j' b (.inr ⟨_, hb, RY, WY, rfl, hqb⟩))
        subst this
        exact (hXY rfl).elim

/-- **Data-race freedom at `reach := .ownRank`**, sitting beside `A2AConsumerRace.a2a_drf`. -/
theorem a2a_ownRank_drf {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init) (hr : ReadyClear init) :
    DRF (launchOwnRank keep w) init := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, wr, natom, nhb⟩
  have hh := hinv_run hstart hz hr (run_to_global run)
  have Ox := hh.occ x (mem_hist hx)
  have Oy := hh.occ y (mem_hist hy)
  have prog : ∀ {o}, OccOk keep o → ∃ X : Who, o.program? = some X.agent := by
    intro o ho
    rcases ho with ⟨X, -, -, -, rfl, -⟩ | ⟨X, -, -, -, -, rfl, -⟩ <;> exact ⟨X, rfl⟩
  obtain ⟨X, hX⟩ := prog Ox
  obtain ⟨Y, hY⟩ := prog Oy
  by_cases hXY : X = Y
  · subst hXY; exact nhb (.single ⟨x, y, hx, hy, lt, .inl ⟨_, hX, hY⟩⟩)
  rcases Ox with ⟨X', pX, RX, WX, rfl, hRX, hWX⟩ | ⟨X', pX, hdx, tx, ex, rfl, hgx, hex⟩ <;>
    rcases Oy with ⟨Y', pY, RY, WY, rfl, hRY, hWY⟩ | ⟨Y', pY, hdy, ty, ey, rfl, hgy, hey⟩ <;>
    obtain rfl : X = X' := (Who.agent_inj (Option.some.inj hX)).symm <;>
    obtain rfl : Y = Y' := (Who.agent_inj (Option.some.inj hY)).symm
  · obtain ⟨-, hka⟩ := seg_access ax
    obtain ⟨-, hkb⟩ := seg_access ay
    rcases hka with ⟨rfl, hqa⟩ | ⟨rfl, hqa⟩
    · rcases hkb with ⟨rfl, hqb⟩ | ⟨rfl, hqb⟩
      · simp [AccessKind.writes] at wr
      · exact nhb ((seg_pair_ownRank (w := w) hh (Ne.symm hXY) hy hx hWY hRX hWX hqb (.inl hqa)).2 lt)
    · exact nhb ((seg_pair_ownRank (w := w) hh hXY hx hy hWX hRY hWY hqa (hkb.imp (·.2) (·.2))).1 lt)
  · change (k', p, m') ∈ ey.event.accesses at ay
    obtain ⟨-, hka⟩ := seg_access ax
    have Oy : OccOk keep (.issued Y.agent ey) := .inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩
    rcases hka with ⟨-, hqa⟩ | ⟨-, hqa⟩
    · rcases foot_roleR (hRX p hqa) with ⟨r, -, -, -, h⟩ | h
      · exact issued_noData Oy ay (.inl h)
      · exact issued_noData Oy ay (.inr (.inr h))
    · rcases foot_roleW (hWX p hqa) with ⟨r, -, h, -⟩ | ⟨r, j0, -, -, -, h, -⟩ | ⟨r, j0, rfl, rfl, rfl⟩
      · exact issued_noData Oy ay (.inr (.inl h))
      · exact issued_noData Oy ay (.inl h)
      · rcases issued_sync Oy ay (.inl rfl) with ⟨r', j', hrm, hq, -⟩ | ⟨r', j', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · have e := counterAddr_inj hq
          subst e
          have hne : j0 ≠ j' := by
            rintro rfl
            obtain ⟨v, hv⟩ := hrm
            exact hXY (Who.agent_inj (Occurrence.issued.inj hv).1).symm
          obtain ⟨hlt, -⟩ := reset_hb_ownRank (w := w) (p := counterAddr r) hh hne ⟨_, hx, RX, WX, rfl, hqa⟩ ⟨_, hy, hrm⟩
          omega
        · exact counterAddr_ne_readyAddr _ _ hq
        · exact counterAddr_ne_readyAddr _ _ hq
  · change (k, p, m) ∈ ex.event.accesses at ax
    obtain ⟨-, hkb⟩ := seg_access ay
    have Ox : OccOk keep (.issued X.agent ex) := .inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩
    rcases hkb with ⟨-, hqb⟩ | ⟨-, hqb⟩
    · rcases foot_roleR (hRY p hqb) with ⟨r, -, -, -, h⟩ | h
      · exact issued_noData Ox ax (.inl h)
      · exact issued_noData Ox ax (.inr (.inr h))
    · rcases foot_roleW (hWY p hqb) with ⟨r, -, h, -⟩ | ⟨r, j0, -, -, -, h, -⟩ | ⟨r, j0, rfl, rfl, rfl⟩
      · exact issued_noData Ox ax (.inr (.inl h))
      · exact issued_noData Ox ax (.inl h)
      · rcases issued_sync Ox ax (.inl rfl) with ⟨r', j', hrm, hq, -⟩ | ⟨r', j', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · have e := counterAddr_inj hq
          subst e
          have hne : j0 ≠ j' := by
            rintro rfl
            obtain ⟨v, hv⟩ := hrm
            exact hXY (Who.agent_inj (Occurrence.issued.inj hv).1)
          exact nhb (reset_hb_ownRank (w := w) hh hne ⟨_, hy, RY, WY, rfl, hqb⟩ ⟨_, hx, hrm⟩).2
        · exact counterAddr_ne_readyAddr _ _ hq
        · exact counterAddr_ne_readyAddr _ _ hq
  · change (k, p, m) ∈ ex.event.accesses at ax
    change (k', p, m') ∈ ey.event.accesses at ay
    exact natom (evOk_atomicFor (issued_ok (.inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩) ax)
      (issued_ok (.inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩) ay))

/-! ### Three `ownRank` companion candidate theorems (sitting beside rows 275–277) -/

/-- **Candidate 1 (`ImplementsAll` at `reach := .ownRank`), sitting beside signed row 275
(`A2AConsumerImplements.a2a_implements_all`).** -/
theorem a2a_ownRank_implements_all {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyZero init) (hwz : WordsZero init) :
    ImplementsAll (launchOwnRank keep w) init (Post init) := by
  have hglob := a2a_implements_all (keep := keep) (w := w) hstart hz hr hwz
  refine ⟨⟨(sameExec_ownRank keep w).symm'.soundLaunch hglob.1.1,
    a2a_ownRank_drf hstart hz (readyClear_of_zero hr),
    fun sched f run hf => hglob.1.2.2 sched f (run_to_global run) ((sameExec_ownRank keep w).fault hf)⟩,
    fun sched f run hdone => hglob.2 sched f (run_to_global run) hdone⟩

/-- **Candidate 3 (`CanCompleteFromEveryPrefix` at `reach := .ownRank`), sitting beside
signed row 277 (`A2AConsumerComplete.a2a_can_complete`).** -/
theorem a2a_ownRank_can_complete {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hwz : WordsZero init) :
    CanCompleteFromEveryPrefix (launchOwnRank keep w) init := by
  intro sched f run
  obtain ⟨rest, g, hrun, hc⟩ := a2a_can_complete (keep := keep) (w := w) hstart hz hwz sched f (run_to_global run)
  exact ⟨rest, g, run_of_global hrun, hc⟩

/-- **Candidate 2 (`Completes` at `reach := .ownRank`), sitting beside signed row 276
(`A2AConsumerComplete.a2a_completes`).** -/
theorem a2a_ownRank_completes {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyClear init) (hwz : WordsZero init) :
    Completes (launchOwnRank keep w) init := by
  obtain ⟨rest, g, run, hc⟩ := a2a_ownRank_can_complete (w := w) hstart hz hwz [] _ (.nil _)
  exact ⟨rest, g, run, hc, a2a_ownRank_drf hstart hz hr rest g run⟩

/-- Untouched-cell frame on `gemm_out` cells for every run of `launchOwnRank`. -/
theorem a2a_ownRank_gemm_frame {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule}
    {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyClear init)
    (run : Run (launchOwnRank keep w) ((launchOwnRank keep w).initial init) sched f)
    (r : Fin 2) (i : Nat) : f.mem.cell (gemmAddr r i) = init.cell (gemmAddr r i) :=
  (vinv_run hstart hz hr (run_to_global run)).gemm r i

#axiomsClean a2a_ownRank_drf
#axiomsClean a2a_ownRank_implements_all
#axiomsClean a2a_ownRank_completes
#axiomsClean a2a_ownRank_can_complete
#axiomsClean a2a_ownRank_gemm_frame

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all ⊆
  [VeriTile.Bench.MoeReduceRS.A2AConsumerCounter.CounterZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.Post,
   VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.ReadyZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.PC, VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.startOf,
   VeriTile.Bench.MoeReduceRS.A2AConsumerWords.WordsZero, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.view, VeriTile.Dist.ImplementsAll]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes ⊆
  [VeriTile.Bench.MoeReduceRS.A2AConsumerCounter.CounterZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.A2AConsumerHist.ReadyClear,
   VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.PC, VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.startOf,
   VeriTile.Bench.MoeReduceRS.A2AConsumerWords.WordsZero, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.DistState.view]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete ⊆
  [VeriTile.Bench.MoeReduceRS.A2AConsumerCounter.CounterZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.PC, VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.startOf,
   VeriTile.Bench.MoeReduceRS.A2AConsumerWords.WordsZero, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.DistState.view]
