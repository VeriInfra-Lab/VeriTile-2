import bench.equiv.ag_gemm_overlap.SeqProof
import VeriTile.Equiv.Judgment
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Multi-rank equivalence between overlapped AG+GEMM (repaired T07, `g.t07Launch w`) and
non-overlapped `allgather` then `GEMM` (`seqLaunch g w`) across **all schedules** (#255, V3.7).

Contents:
1. `observeC` and `specObserveC`: full multi-rank output matrix observation across all `g.w`
   ranks and all `g.M × g.N` coordinates, matched to signed S7.1 `allGatherGemm`
   (`T07.Correct.expectedC_eq_allGatherGemm`).
2. `ag_gemm_overlap_equiv_seq`: headline multi-rank equivalence theorem on every signed T07
   `GlobalShape`. Both `g.t07Launch w` and `seqLaunch g w` satisfy `SoundLaunch`, `DRF`,
   `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, exact per-cell output agreement across
   every pair of complete schedules matching `allGatherGemm`, `DistEquiv`, and `CompleteOutput`.
3. `t07_skipWait_dataRace` and `t07_skipWait_not_equiv`: headline negative control showing that
   removing a tile's ready wait (`g.t07SkipWaitLaunch w dst0 pid0`) breaks BOTH race-freedom
   (explicit 4-step racing execution reaching `DataRace`, so `¬ DRF` and `¬ Safe`) AND
   equivalence (explicit completed stale-read execution producing a distinct output cell, so
   `¬ DistEquiv` against both `seqLaunch g w` and `g.t07Launch w`).
4. Concrete non-vacuous multi-rank witnesses:
   - `example4x2_equiv_seq`: 4-rank (`2 × 2` multi-node) nonzero FP16 instance verifying
     `ag_gemm_overlap_equiv_seq` and exact nonzero `C` values (`C[0][128, 0] = 66`,
     `C[3][0, 0] = 260`, overwriting sentinel `C = 73`).
   - `example1x2_straddle_equiv_seq`: 2-rank (`1 × 2` straddling-tile, zero relay hops)
     nonzero FP16 instance discharging `RelayStreamOrder` vacuously.
   - `example4x2_noWait_not_equiv`: 4-rank no-ready-wait negative witness proving `DataRace`,
     `¬ DRF`, `¬ Safe`, `C[0][128, 0] = 3575 ≠ 66`, and `¬ DistEquiv` (conditioned on `order`).
   - `example1x2_straddle_noWait_not_equiv`: unconditional 2-rank (`1 × 2` single-node, zero relay
     hops, discharging `RelayStreamOrder` via `straddle_no_relay`) no-ready-wait negative witness
     proving `DataRace`, `¬ DRF`, `¬ Safe`, `C[1][0, 0] = 7040 ≠ 128`, and `¬ DistEquiv` with no
     open premises. -/

namespace VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Equiv
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Bench.T07.PersistentTurns
open VeriTile.Bench.T07.RelayOrder

open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private validResultWord from VeriTile.Dist.Frontend.TritonDist.Segments

noncomputable section
open scoped Classical
set_option maxHeartbeats 800000

/-! ### Section 1: Multi-rank output observation and signed S7.1 specification -/

/-- Full multi-rank output matrix `C` observed across every rank `dst : Fin g.w` and every
in-bounds coordinate `(r, c) : Fin g.M × Fin g.N`. -/
def observeC (g : GlobalShape) (m : Addr → MemCell) : Fin g.w → Fin g.M → Fin g.N → MemCell :=
  fun dst r c => m (g.cCell dst.val r.val c.val)

/-- Signed S7.1 `allGatherGemm` output tensor (`T07.Correct.expectedC_eq_allGatherGemm`)
packaged as a `Fin g.w → Fin g.M → Fin g.N → MemCell` observation. -/
def specObserveC (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) :
    Fin g.w → Fin g.M → Fin g.N → MemCell :=
  fun dst r c =>
    MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
      (finProdFinEquiv
        (⟨r.val / g.rows,
          (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using r.isLt)⟩,
         ⟨r.val % g.rows, Nat.mod_lt r.val g.posRows⟩),
       c, PUnit.unit)))

theorem specObserveC_eq_expectedC (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (r : Fin g.M) (c : Fin g.N) :
    specObserveC g aIn bIn dst r c = g.expectedC aIn bIn dst.val r.val c.val :=
  (expectedC_eq_allGatherGemm g aIn bIn dst r.val c.val r.isLt c.isLt).symm

/-! ### Section 2: Headline multi-rank equivalence (`t07Launch ≡ seqLaunch`) -/

/-- **Headline Theorem (#255, V3.7): Multi-rank overlapped AG+GEMM ≡ non-overlapped
`allgather` then `GEMM` across all schedules.**

For every signed T07 `GlobalShape`, cell writer `w`, initial state `init` satisfying
`g.InitData aIn bIn init`, and B3(b) relay stream-order witness `order : g.RelayStreamOrder`:
1. Both `g.t07Launch w` (overlapped) and `seqLaunch g w` (`allgather` then `GEMM`) are
   `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, and `Completes`.
2. For EVERY complete run `f_ov` of `g.t07Launch w` and EVERY complete run `f_seq` of
   `seqLaunch g w`, every rank `dst : Fin g.w` and every in-bounds coordinate `(r, c)` has
   strictly equal output cells `f_ov.mem.cell (g.cCell dst r c) = f_seq.mem.cell (g.cCell dst r c)`
   matching signed S7.1 `allGatherGemm` (`specObserveC g aIn bIn`).
3. `DistEquiv (g.t07Launch w) (seqLaunch g w) init (observeC g)` holds, and both launches
   attain `CompleteOutput ... (specObserveC g aIn bIn)`. -/
theorem ag_gemm_overlap_equiv_seq (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    SoundLaunch (g.t07Launch w) ∧
    SoundLaunch (seqLaunch g w) ∧
    DRF (g.t07Launch w) init ∧
    DRF (seqLaunch g w) init ∧
    Safe (g.t07Launch w) init ∧
    Safe (seqLaunch g w) init ∧
    CanCompleteFromEveryPrefix (g.t07Launch w) init ∧
    CanCompleteFromEveryPrefix (seqLaunch g w) init ∧
    Completes (g.t07Launch w) init ∧
    Completes (seqLaunch g w) init ∧
    (∀ sched_ov f_ov,
      Run (g.t07Launch w) ((g.t07Launch w).initial init) sched_ov f_ov → Complete f_ov →
      ∀ sched_seq f_seq,
        Run (seqLaunch g w) ((seqLaunch g w).initial init) sched_seq f_seq → Complete f_seq →
        ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
          f_ov.mem.cell (g.cCell dst.val r c) = f_seq.mem.cell (g.cCell dst.val r c) ∧
          f_ov.mem.cell (g.cCell dst.val r c) = specObserveC g aIn bIn dst ⟨r, hr⟩ ⟨c, hc⟩) ∧
    DistEquiv (g.t07Launch w) (seqLaunch g w) init (observeC g) ∧
    CompleteOutput (g.t07Launch w) init (observeC g) (specObserveC g aIn bIn) ∧
    CompleteOutput (seqLaunch g w) init (observeC g) (specObserveC g aIn bIn) := by
  have hsoundOv : SoundLaunch (g.t07Launch w) := g.t07_soundLaunch w
  have hsoundSeq : SoundLaunch (seqLaunch g w) := seq_soundLaunch g w
  have hdrfOv : DRF (g.t07Launch w) init := g.t07_drf w hinit order
  have hdrfSeq : DRF (seqLaunch g w) init := seq_drf g w hinit order
  obtain ⟨hsafeOv, hpostOv⟩ := VeriTile.Bench.T07.t07_implementsAll g w hinit order
  obtain ⟨hsafeSeq, hpostSeq⟩ := seq_implementsAll_spec g w hinit order
  have hcanOv : CanCompleteFromEveryPrefix (g.t07Launch w) init := g.t07_canCompleteFromEveryPrefix w hinit
  have hcanSeq : CanCompleteFromEveryPrefix (seqLaunch g w) init := seq_canCompleteFromEveryPrefix g w hinit
  have hcompOv : Completes (g.t07Launch w) init := g.t07_completes w hinit order
  have hcompSeq : Completes (seqLaunch g w) init := seq_completes g w hinit order
  have hobsOv : ∀ sched f,
      Run (g.t07Launch w) ((g.t07Launch w).initial init) sched f → Complete f →
      observeC g f.mem.cell = specObserveC g aIn bIn := by
    intro sched f hrun hcomp
    funext dst r c
    exact hpostOv sched f hrun hcomp dst r.val c.val r.isLt c.isLt
  have hobsSeq : ∀ sched f,
      Run (seqLaunch g w) ((seqLaunch g w).initial init) sched f → Complete f →
      observeC g f.mem.cell = specObserveC g aIn bIn := by
    intro sched f hrun hcomp
    funext dst r c
    exact hpostSeq sched f hrun hcomp dst r.val c.val r.isLt c.isLt
  have hcellEq : ∀ sched_ov f_ov,
      Run (g.t07Launch w) ((g.t07Launch w).initial init) sched_ov f_ov → Complete f_ov →
      ∀ sched_seq f_seq,
        Run (seqLaunch g w) ((seqLaunch g w).initial init) sched_seq f_seq → Complete f_seq →
        ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
          f_ov.mem.cell (g.cCell dst.val r c) = f_seq.mem.cell (g.cCell dst.val r c) ∧
          f_ov.mem.cell (g.cCell dst.val r c) = specObserveC g aIn bIn dst ⟨r, hr⟩ ⟨c, hc⟩ := by
    intro sched_ov f_ov hrov hcov sched_seq f_seq hrseq hcseq dst r c hr hc
    have h1 := hpostOv sched_ov f_ov hrov hcov dst r c hr hc
    have h2 := hpostSeq sched_seq f_seq hrseq hcseq dst r c hr hc
    exact ⟨h1.trans h2.symm, h1⟩
  have ⟨sched_ov0, f_ov0, hrov0, hcov0, _⟩ := hcompOv
  have ⟨sched_seq0, f_seq0, hrseq0, hcseq0, _⟩ := hcompSeq
  have hcoOv : CompleteOutput (g.t07Launch w) init (observeC g) (specObserveC g aIn bIn) :=
    ⟨sched_ov0, f_ov0, hrov0, hcov0, hobsOv sched_ov0 f_ov0 hrov0 hcov0⟩
  have hcoSeq : CompleteOutput (seqLaunch g w) init (observeC g) (specObserveC g aIn bIn) :=
    ⟨sched_seq0, f_seq0, hrseq0, hcseq0, hobsSeq sched_seq0 f_seq0 hrseq0 hcseq0⟩
  have hdistEquiv : DistEquiv (g.t07Launch w) (seqLaunch g w) init (observeC g) := by
    intro out
    constructor
    · rintro ⟨s, f, hr, hc, hout⟩
      have heq : out = specObserveC g aIn bIn := hout.symm.trans (hobsOv s f hr hc)
      rw [heq]; exact hcoSeq
    · rintro ⟨s, f, hr, hc, hout⟩
      have heq : out = specObserveC g aIn bIn := hout.symm.trans (hobsSeq s f hr hc)
      rw [heq]; exact hcoOv
  exact ⟨hsoundOv, hsoundSeq, hdrfOv, hdrfSeq, hsafeOv, hsafeSeq, hcanOv, hcanSeq,
    hcompOv, hcompSeq, hcellEq, hdistEquiv, hcoOv, hcoSeq⟩

#axiomsClean ag_gemm_overlap_equiv_seq
#print_trust_assumptions ag_gemm_overlap_equiv_seq

/-! ### Section 3: Negative control — removing the ready wait breaks DRF, Safe, and DistEquiv -/

private theorem intoSegment {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {reads writes : Set Addr}
    (target : h[j]? = some (.segment a reads writes)) (edge : DirectHB l h p i j) :
    ∃ x, h[i]? = some x ∧ x.program? = some a := by
  obtain ⟨x, y, hx, hy, _, po | round | transfer | rel | count | m6 | quiet⟩ := edge
  all_goals rw [target] at hy; cases hy
  · obtain ⟨_, px, py⟩ := po; cases py; exact ⟨x, hx, px⟩
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, atEnd, _⟩ := round
    simp [target, Occurrence.event?] at atEnd
  · obtain ⟨_, _, _, bad⟩ := transfer; cases bad
  · obtain ⟨_, _, _, _, _, bad, _⟩ := rel; cases bad
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, bad, _⟩ := count
    simp [target, Occurrence.event?] at bad
  · obtain ⟨_, edge⟩ := m6.round
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, atEnd, _⟩ := edge
    simp [target, Occurrence.event?] at atEnd
  · obtain ⟨_, _, _, _, atEnd, -, -⟩ := quiet.target
    simp [target, Occurrence.event?] at atEnd

private theorem firstTileNoHB {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {reads writes : Set Addr}
    (target : h[j]? = some (.segment a reads writes))
    (fresh : ∀ k < j, ∀ x, h[k]? = some x → x.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hb
  have reject : ∀ {k}, DirectHB l h p k j → False := by
    intro k e
    obtain ⟨x, hx, owner⟩ := intoSegment target e
    obtain ⟨_, _, _, _, lt, _⟩ := e
    exact fresh k lt x hx owner
  cases hb with
  | single e => exact reject e
  | tail _ e => exact reject e

private theorem sameLocal_trans'' {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have hr := (by simpa using congrArg BlockState.regs h12 : (σ₁.view a).regs = (σ₂.view a).regs).trans
    (by simpa using congrArg BlockState.regs h23)
  have hp := (by simpa using congrArg BlockState.pids h12 : (σ₁.view a).pids = (σ₂.view a).pids).trans
    (by simpa using congrArg BlockState.pids h23)
  have hu := (by simpa using congrArg BlockState.undef h12 : (σ₁.view a).undef = (σ₂.view a).undef).trans
    (by simpa using congrArg BlockState.undef h23)
  have hn := (by simpa using congrArg BlockState.numPids h12 : (σ₁.view a).numPids = (σ₂.view a).numPids).trans
    (by simpa using congrArg BlockState.numPids h23)
  cases h1 : σ₁.view a; cases h3 : σ₃.view a
  rw [h1, h3] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem deliverMemory_sameLocal_any (w : CellWrites) (s : Machine) (o : Outstanding)
    (b : Bump) (old : Nat) (a : Agent) :
    DistState.SameLocal a s.mem (deliverMemory w s o b old) := by
  have fold_sl : ∀ (xs : List (Addr × MemCell)) (st : DistState),
      DistState.SameLocal a st (xs.foldl (fun acc (p, v) => w.put acc p v) st) := by
    intro xs; induction xs with
    | nil => intro st; rfl
    | cons x rest ih =>
      intro st; exact sameLocal_trans'' (w.local_frame st x.1 x.2 a) (ih (w.put st x.1 x.2))
  unfold deliverMemory bumpMem
  split
  · exact sameLocal_trans'' (fold_sl _ s.mem) (w.local_frame _ _ _ a)
  · exact fold_sl _ s.mem

private theorem foldl_put_other (w : CellWrites) (xs : List (Addr × MemCell)) (st : DistState)
    (p : Addr) (hnot : p ∉ xs.map Prod.fst) :
    (xs.foldl (fun acc (q, v) => w.put acc q v) st).cell p = st.cell p := by
  induction xs generalizing st with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at hnot
    simp only [List.foldl_cons]
    rw [ih _ hnot.2, w.read_other _ _ _ _ hnot.1]

private theorem foldl_put_mem_nodup (w : CellWrites) (xs : List (Addr × MemCell)) (st : DistState)
    (hnd : (xs.map Prod.fst).Nodup) {q : Addr} {v : MemCell} (hmem : (q, v) ∈ xs) :
    (xs.foldl (fun acc (r, u) => w.put acc r u) st).cell q = v := by
  induction xs generalizing st with
  | nil => cases hmem
  | cons x rest ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with rfl | hmem'
    · rw [foldl_put_other w rest _ _ hnd.1, w.read_same]
    · exact ih _ hnd.2 hmem'

private theorem sliceCells_nodup (g : GlobalShape) (r src : Nat) :
    (g.sliceCells r src).Nodup := by
  unfold GlobalShape.sliceCells
  rw [List.nodup_map_iff_inj_on List.nodup_range]
  intro i hi j hj heq
  have hoff : src * g.sliceSize + i = src * g.sliceSize + j := congrArg Addr.offset heq
  omega

private theorem cell_setView_of_same_mem' {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {s' : BlockState} (hmem : s'.mem = (σ.view a).mem) (p : Addr) :
    (σ.setView a s').cell p = σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha s' p hv, hmem, DistState.view_eq_subView,
      DistState.subView_mem_visible σ ha p hv]
  · exact DistState.cell_setSubView_of_not_visible σ a s' p hv

private theorem viewName_address_plain' (a : Agent) (reg : RegionName) (off : Nat)
    (hplain : reg.name.toList.head? ≠ some '@') :
    ViewName.address a reg off = ⟨.global a.rankOf, reg, off⟩ := by
  have h1 : ViewName.ofSpace a (.global a.rankOf) reg = reg := ViewName.plain_home a reg hplain
  have h2 := ViewName.address_name a ⟨.global a.rankOf, reg, off⟩
    (ViewName.visible_global a a.rankOf reg off)
  change ViewName.address a (ViewName.ofSpace a (.global a.rankOf) reg) off =
    ⟨.global a.rankOf, reg, off⟩ at h2
  rwa [h1] at h2

private theorem cell_setView_plain' {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {r : Rank} (hr : a.rankOf = r) (σ : DistState) (b : BlockState)
    (reg : RegionName) (off : Nat) (hreg : reg.name.toList.head? ≠ some '@') :
    (σ.setView a b).cell ⟨.global r, reg, off⟩ = b.mem reg off := by
  rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_global a r reg off)]
  have h1 : ViewName.ofSpace a (.global a.rankOf) reg = reg := ViewName.plain_home a reg hreg
  have hname : ViewName.name a ⟨.global r, reg, off⟩ (ViewName.visible_global a r reg off) = reg := by
    subst hr; exact h1
  rw [hname]

private abbrev TdCursor := VeriTile.Dist.Frontend.TritonDist.Cursor

private theorem cursor_enter_preserves' {pc : TdCursor} {s s' : BlockState} (h : pc.enter s = some s') :
    s'.mem = s.mem ∧ s'.pids = s.pids ∧ s'.undef = s.undef ∧ s'.numPids = s.numPids := by
  unfold VeriTile.Dist.Frontend.TritonDist.Cursor.enter at h
  cases hinv : pc.invalid <;> simp only [hinv] at h
  · cases hret : pc.returned with
    | none => simp only [hret] at h; cases h; exact ⟨rfl, rfl, rfl, rfl⟩
    | some pair =>
      simp only [hret, guard, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
      rcases h with ⟨_, _, _, _, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl⟩
  · cases h

private theorem view_setView_of_enter' {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {pc : TdCursor} {s' : BlockState} (h : pc.enter (σ.view a) = some s') :
    (σ.setView a s').view a = s' := by
  obtain ⟨_, hp, hu, hn⟩ := cursor_enter_preserves' h
  have hbase : (σ.view a).pids = DistState.programIds c.pid ∧
      (σ.view a).undef = (σ.context a).undef ∧ (σ.view a).numPids = (σ.context a).numPids := by
    rw [DistState.view_eq_subView]
    refine ⟨DistState.subView_pids σ ha, ?_, ?_⟩
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
  exact DistState.view_setView ha σ s' (hp.trans hbase.1) (hu.trans hbase.2.1) (hn.trans hbase.2.2)

private theorem resumedCursor_eq' (g : GlobalShape) (dst : Fin g.w) (pid turn q : Nat) :
    (g.shape dst).resumedCursor pid turn q =
      { (g.shape dst).waitCursor pid turn q with
        readLanes := [],
        returned := some (⟨"__triton_dist_site0_result", .nat, []⟩, [(0, MemCell.of .nat g.value)]) } := by
  have hlt : (g.shape dst).value < 18446744073709551616 := by
    change g.value < 18446744073709551616; have := g.valFits; omega
  simp [Shape.resumedCursor, Shape.waitCursor, Shape.waitSiteGroup, Shape.waitEvent,
    VeriTile.Dist.Frontend.TritonDist.Cursor.resume, validResultWord, Option.filter, hlt]
  exact ⟨rfl, rfl⟩

private theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at hl ⊢
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl
  have hu : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl
  have hn : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl
  cases h1 : σ₁.view a; cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem k17WaitGuard_of_sameLocal' {g : GlobalShape} {dst : Fin g.w} {pid turn q : Nat}
    {ret : Option MemCell} {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    g.k17WaitGuard dst pid turn q ret (σ₁.view a) ↔ g.k17WaitGuard dst pid turn q ret (σ₂.view a) := by
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by unfold DistState.SameLocal at hl; simpa using congrArg BlockState.regs hl
  have hwr : (g.shape dst).WaitReady pid turn (σ₁.view a) ↔ (g.shape dst).WaitReady pid turn (σ₂.view a) := by
    constructor <;> intro h
    · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rw [← hr]
      · exact h.stat.regM
      · exact h.stat.regN
      · exact h.stat.regK
      · exact h.stat.numM
      · exact h.stat.numN
      · exact h.stat.kTiles
      · exact h.stat.numTiles
      · exact h.stat.nodeId
      · exact h.stat.nnodes
      · exact h.stat.descA
      · exact h.stat.descB
      · exact h.stat.descC
      · exact h.stat.mPerRank
      · exact h.stat.perRankReg
      · exact h.stat.groupSpan
      · exact h.tileIdReg
      · exact h.kiReg
      · exact h.offMReg
      · exact h.offNReg
      · exact h.readyReg
      · exact h.accReg
    · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rw [hr]
      · exact h.stat.regM
      · exact h.stat.regN
      · exact h.stat.regK
      · exact h.stat.numM
      · exact h.stat.numN
      · exact h.stat.kTiles
      · exact h.stat.numTiles
      · exact h.stat.nodeId
      · exact h.stat.nnodes
      · exact h.stat.descA
      · exact h.stat.descB
      · exact h.stat.descC
      · exact h.stat.mPerRank
      · exact h.stat.perRankReg
      · exact h.stat.groupSpan
      · exact h.tileIdReg
      · exact h.kiReg
      · exact h.offMReg
      · exact h.offNReg
      · exact h.readyReg
      · exact h.accReg
  unfold GlobalShape.k17WaitGuard; rw [hwr]

private theorem offN_lt_N' (g : GlobalShape) (dst : Fin g.w) {t : Nat} (ht : t < g.total) :
    (g.shape dst).offN t < g.N := by
  have hcov := (g.shape dst).tile_coverage ht
  have h1 : (g.shape dst).colTile t < Geometry.cdiv g.N g.bn := hcov.2.1
  unfold Geometry.cdiv at h1
  have h2 := (Nat.lt_div_iff_mul_lt g.posBN).mp h1
  change (g.shape dst).colTile t * g.bn < g.N
  have := g.posN; have := g.posBN; omega

/-- **Negative Control (Race Witness):** Removing K17 CTA `(dst0, pid0)`'s turn-0 ready wait
(`g.t07SkipWaitLaunch w dst0 pid0`) admits a concrete 4-step racing execution:
1. Direct intra-node producer `intraAgent src0 dst0` runs `.intraStart`,
2. Fires `.initiate (copyTransfer src0 src0 dst0)`,
3. Delivers the transfer (writing `A[dst0][src0]` with `.store .plain` at index 2),
4. Consumer `k17Agent dst0 pid0` executes `.k17Start` immediately without waiting (reading a
   cell in `A[dst0][src0]` with `.load .plain` at index 3, proved via contrapositive of
   `FootprintSound.reads_determine` from the output mismatch `hdiff`).

Since indices `0, 1, 2` belong to `intraAgent src0 dst0 ≠ k17Agent dst0 pid0`, `firstTileNoHB`
rules out any `HB` edge into index 3, yielding `DataRace`, `¬ DRF`, and `¬ Safe`. -/
theorem t07_skipWait_dataRace (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init)
    (dst0 src0 : Fin g.w) (hne : src0 ≠ dst0) (hsameNode : src0.val / g.l = dst0.val / g.l)
    (pid0 : Fin g.activeCtas) (aBad : Nat → Nat → ℝ)
    (hbacked : (g.shape dst0).TileBacked pid0.val (init.view (g.k17Agent dst0 pid0)) aBad (bIn dst0.val))
    (hsliceCovers : ∀ r, (g.shape dst0).offM pid0.val ≤ r →
      r < (g.shape dst0).offM pid0.val + g.bm → r < g.M → r / g.rows = src0.val)
    (hdiff : gemmSum (aBad ((g.shape dst0).offM pid0.val))
        (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K ≠
      gemmSum (fun k => aIn src0.val ((g.shape dst0).offM pid0.val % g.rows) k)
        (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K) :
    let Lbad := g.t07SkipWaitLaunch w dst0 pid0
    (∃ sched final, Run Lbad (Lbad.initial init) sched final ∧ DataRace Lbad final.history) ∧
    ¬ DRF Lbad init ∧
    ¬ Safe Lbad init := by
  intro Lbad
  let aProd := g.intraAgent src0 dst0
  let badCta := g.k17Agent dst0 pid0
  let cfg := g.shape dst0
  let tr := g.copyTransfer src0.val src0.val dst0.val
  let q0 := cfg.rankEnd (cfg.tileId pid0.val 0)
  let r0 := cfg.offM pid0.val
  let c0 := cfg.offN pid0.val
  have hclsProd : g.classifyAgent aProd = .intra src0 dst0 hsameNode hne := by
    have h1 := g.classify_intra src0 dst0 hsameNode hne
    simpa [aProd] using h1
  have hneAgents : aProd ≠ badCta := by
    intro h
    have h1 := congrArg g.classifyAgent h
    rw [hclsProd, g.classify_k17] at h1
    cases h1
  have hprodProg : Lbad.program aProd = g.intraProgram src0 dst0 := by
    change (if aProd = badCta then _ else _) = _
    rw [if_neg hneAgents]
    simp [GlobalShape.t07Launch, hclsProd]
  have hbadProg : Lbad.program badCta = g.k17SkipFirstWaitProgram dst0 pid0 := by
    change (if badCta = badCta then _ else _) = _
    rw [if_pos rfl]
  have hstartProd : (Lbad.initial init).pc aProd = some (.ready .intraStart) := by
    simp [Launch.initial, Lbad, GlobalShape.t07SkipWaitLaunch, GlobalShape.t07Launch, hclsProd]
  have hstartBad : (Lbad.initial init).pc badCta = some (.ready .k17Start) := by
    simp [Launch.initial, Lbad, GlobalShape.t07SkipWaitLaunch, GlobalShape.t07Launch, badCta, g.classify_k17]
  -- Step 0: `aProd` runs `.intraStart` (`noopSegment aProd`)
  let em : Emission := ⟨aProd, .initiate tr, .noValue⟩
  let c0cfg := Lbad.initial init
  let c1 : Config T07PC :=
    { mem := init
      history := [.segment aProd ∅ ∅]
      pending := []
      pc := Function.update c0cfg.pc aProd (some (.waiting em [] (fun _ => .intraDone))) }
  have hst0 : step Lbad c0cfg (.agent aProd) c1 := by
    have hseg : (Lbad.program aProd).segment .intraStart = noopSegment aProd := by
      rw [hprodProg]; rfl
    have hnxt : ((Lbad.program aProd).next .intraStart init).cursor =
        some (.waiting em [] (fun _ => .intraDone)) := by
      rw [hprodProg]; rfl
    have hstep0 := step.segment (mem := init) hstartProd hseg.symm rfl
      (fun p hp => by simp [noopSegment] at hp) rfl
    simpa [c1, c0cfg, Launch.initial, hseg, hnxt, noopSegment] using hstep0
  -- Step 1: `aProd` fires `.initiate tr`
  let o : Outstanding := ⟨aProd, tr, 1, some (tr.src.map init.cell)⟩
  let c2 : Config T07PC :=
    { mem := init
      history := [.segment aProd ∅ ∅, .issued aProd em]
      pending := [o]
      pc := Function.update c1.pc aProd (some (.ready .intraDone)) }
  have hst1 : step Lbad c1 (.agent aProd) c2 := by
    have hacc : em.event.AccessibleBy Lbad.symm em.actor := by
      intro k p m hpm
      simp only [em, Event.accesses, tr, GlobalShape.copyTransfer, Bool.false_eq_true, ↓reduceIte,
        List.mem_map] at hpm
      obtain ⟨q, hq, heq⟩ := hpm
      simp only [Prod.mk.injEq] at heq
      obtain ⟨_, rfl, _⟩ := heq
      have hmem := (g.sliceCells_mem_iff src0.val src0.val q).mp hq
      have hsp : q.space = .global src0.val := hmem.1
      rw [AccessibleAt, hsp]
      exact ⟨trivial, Or.inl (by simp [em, aProd, GlobalShape.intraAgent, Agent.rankOf])⟩
    have hnotInf : ∀ k p m, (k, p, m) ∈ em.event.accesses → ¬ InFlight c1.trace p := by
      intro k p m _ hinf
      obtain ⟨tr', hpos, _⟩ := hinf
      simp [c1, Machine.trace, Occurrence.event?, Transfer.pending] at hpos
    have hord : ¬ PendingFence c1.toMachine em := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
        have : x ∈ c1.history := List.mem_of_getElem? hx
        simp only [c1, List.mem_singleton] at this; subst this; simp [Occurrence.event?] at hxe
      · simp [em] at h1
    have hlen : tr.src.length = tr.dst.length := by simp [tr, GlobalShape.copyTransfer, GlobalShape.sliceCells]
    have hfg : FireGroup Lbad aProd c1.toMachine [em] c2.toMachine [none] :=
      .cons hacc hnotInf hord (.initiate aProd tr hlen) (.nil _)
    have hpc1 : c1.pc aProd = some (.waiting em [] (fun _ => .intraDone)) := by
      simp [c1, Function.update_self]
    have hown1 : ∀ e ∈ em :: [], Agent.within e.actor aProd := by
      intro e he; simp only [List.mem_singleton] at he; subst he
      simp [em, aProd, GlobalShape.intraAgent, Agent.within, Agent.cta?]
    exact step.fire hpc1 hown1 hfg
  -- Step 2: `.delivery 1` delivers `o` (writing `g.sliceCells dst0.val src0.val` and `readyCell dst0 src0`)
  let b : Bump := ⟨.word (g.readyCell dst0.val src0.val), .set, g.value, .shmem .release⟩
  let m2 : DistState := deliverMemory w c2.toMachine o b 0
  let c3 : Config T07PC :=
    { mem := m2
      history := [.segment aProd ∅ ∅, .issued aProd em, .delivered aProd tr 1]
      pending := []
      pc := c2.pc }
  have hst2 : step Lbad c2 (.delivery 1) c3 := by
    have hpend : c2.pending = [] ++ o :: [] := rfl
    have hbound : o.transfer.completion = some b := rfl
    have hdisj : ∀ p : Addr, b.counter = .word p → p ∉ o.transfer.dst := by
      intro p hp hmem
      cases hp
      exact (by decide : ("ready" : RegionName) ≠ "A") ((g.sliceCells_mem_iff dst0.val src0.val _).mp hmem).2.1
    have haccD : (Event.complete o.transfer).AccessibleBy Lbad.symm o.owner := by
      intro k p m hpm
      simp only [o, tr, GlobalShape.copyTransfer, Event.accesses, Bool.false_eq_true, ↓reduceIte,
        Option.map_some, Option.getD_some, Bump.accesses, List.mem_append, List.mem_map,
        List.mem_singleton, List.not_mem_nil, or_false, Prod.mk.injEq] at hpm
      rcases hpm with ⟨q, hq, _, rfl, _⟩ | ⟨_, rfl, _⟩
      · have hmem := (g.sliceCells_mem_iff dst0.val src0.val q).mp hq
        have hsp : q.space = .global dst0.val := hmem.1
        rw [AccessibleAt, hsp]
        exact ⟨trivial, Or.inr (by simp [Lbad, GlobalShape.t07SkipWaitLaunch, GlobalShape.t07Launch, hmem.2.1])⟩
      · rw [AccessibleAt, GlobalShape.readyCell]
        exact ⟨trivial, Or.inr (by simp [Lbad, GlobalShape.t07SkipWaitLaunch, GlobalShape.t07Launch])⟩
    exact step.deliver hpend hbound (fun h => by cases h)
      (fun _ hp => by cases hp) hdisj haccD (fun _ _ _ _ _ h => by cases h)
  -- Properties of `m2`: agrees with `init` outside `sliceCells dst0 src0 ∪ {readyCell dst0 src0}`,
  -- writes `aIn src0 row k` onto `sliceCells dst0 src0`, and preserves `badCta`'s local view!
  have hzipFst : (tr.dst.zip (tr.src.map init.cell)).map Prod.fst = g.sliceCells dst0.val src0.val := by
    have hlen : tr.dst.length = (tr.src.map init.cell).length := by
      simp [tr, GlobalShape.copyTransfer, GlobalShape.sliceCells]
    simpa [tr, GlobalShape.copyTransfer] using List.map_fst_zip (le_of_eq hlen)
  have hm2_other : ∀ p : Addr, p ≠ g.readyCell dst0.val src0.val →
      p ∉ g.sliceCells dst0.val src0.val → m2.cell p = init.cell p := by
    intro p hneR hnotS
    unfold m2 deliverMemory bumpMem
    simp only [o, b, Option.getD_some]
    rw [w.read_other _ _ _ _ hneR]
    exact foldl_put_other w _ init p (by rw [hzipFst]; exact hnotS)
  have hm2_slice : ∀ (row : Nat) (hrow : row < g.rows) (k : Nat) (hk : k < g.K),
      m2.cell (g.aCell dst0.val (src0.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn src0.val row k)) := by
    intro row hrow k hk
    unfold m2 deliverMemory bumpMem
    simp only [o, b, Option.getD_some]
    have hneR : g.aCell dst0.val (src0.val * g.rows + row) k ≠ g.readyCell dst0.val src0.val := by
      intro h; exact (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region h)
    rw [w.read_other _ _ _ _ hneR]
    have hidx : row * g.K + k < g.sliceSize := by
      unfold GlobalShape.sliceSize
      have h1 : (row + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hrow
      rw [Nat.add_mul, one_mul] at h1; omega
    have hdiv : (row * g.K + k) / g.K = row := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : (row * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    have hmemZip : (g.aCell dst0.val (src0.val * g.rows + row) k,
        MemCell.of .fp16 (some (aIn src0.val row k))) ∈ tr.dst.zip (tr.src.map init.cell) := by
      have hlen1 : row * g.K + k < tr.dst.length := by
        simpa [tr, GlobalShape.copyTransfer, GlobalShape.sliceCells] using hidx
      have hlen2 : row * g.K + k < (tr.src.map init.cell).length := by
        simpa [tr, GlobalShape.copyTransfer, GlobalShape.sliceCells] using hidx
      have hlenZ : row * g.K + k < (tr.dst.zip (tr.src.map init.cell)).length := by
        rw [List.length_zip]; exact Nat.lt_min.mpr ⟨hlen1, hlen2⟩
      have hget : (tr.dst.zip (tr.src.map init.cell))[row * g.K + k]'hlenZ =
          (g.aCell dst0.val (src0.val * g.rows + row) k, MemCell.of .fp16 (some (aIn src0.val row k))) := by
        have hoffEq : src0.val * g.sliceSize + (row * g.K + k) = (src0.val * g.rows + row) * g.K + k := by
          unfold GlobalShape.sliceSize; ring
        rw [List.getElem_zip]
        refine Prod.ext ?_ ?_
        · simp [tr, GlobalShape.copyTransfer, GlobalShape.sliceCells, GlobalShape.aCell, hoffEq]
        · simp only [List.getElem_map, tr, GlobalShape.copyTransfer, GlobalShape.sliceCells,
            List.getElem_range]
          have haEq : (⟨.global src0.val, "A", src0.val * g.sliceSize + (row * g.K + k)⟩ : Addr) =
              g.aCell src0.val (src0.val * g.rows + row) k := by
            simp [GlobalShape.aCell, hoffEq]
          rw [haEq]
          exact hinit.localA src0 row hrow k hk
      rw [← hget]; exact List.getElem_mem hlenZ
    exact foldl_put_mem_nodup w _ init (by rw [hzipFst]; exact sliceCells_nodup g dst0.val src0.val) hmemZip
  have hm2_sl : DistState.SameLocal badCta init m2 :=
    deliverMemory_sameLocal_any w c2.toMachine o b 0 badCta
  -- Helper: run the skip-wait `.k17Start` segment (`seg0` then `seg1`) on any `σ` with `SameLocal badCta init σ`
  -- and `TileBacked pid0 (σ.view badCta) aFn (bIn dst0.val)`!
  have ht0 : 0 < cfg.ctaTurns pid0.val := cfg.ctaTurns_pos pid0.isLt
  have ht0Lt : pid0.val < g.total := lt_of_lt_of_le pid0.isLt (min_le_right ..)
  have hcov0 := cfg.tile_coverage ht0Lt
  have ht0Eq : cfg.tileId pid0.val 0 = pid0.val := by simp [Shape.tileId]
  have harg : (cfg.k17Args badCta).agent = badCta := rfl
  have hrunSkip : ∀ (σ : DistState) (aFn : Nat → Nat → ℝ),
      DistState.SameLocal badCta init σ →
      cfg.TileBacked pid0.val (σ.view badCta) aFn (bIn dst0.val) →
      ∃ (σ₂ : DistState),
        ((Lbad.program badCta).segment .k17Start).run σ = some σ₂ ∧
        σ₂.cell (g.cCell dst0.val r0 c0) =
          MemCell.of .fp16 (some (gemmSum (aFn r0) (bIn dst0.val c0) g.K)) ∧
        (∀ p ∈ ((Lbad.program badCta).segment .k17Start).reads σ,
          p.space = .global dst0.val ∧ (p.region = "A" ∨ p.region = "B")) ∧
        (∀ p ∈ ((Lbad.program badCta).segment .k17Start).writes σ,
          p.space = .global dst0.val ∧ p.region = "C") := by
    intro σ aFn hsl htb0
    have hgd : g.k17StartGuard dst0 pid0.val (σ.view badCta) := by
      have h0 := hinit.k17Init dst0 pid0
      have hr : (σ.view badCta).regs = (init.view badCta).regs := by
        unfold DistState.SameLocal at hsl; simpa using congrArg BlockState.regs hsl.symm
      have hp : (σ.view badCta).pids = (init.view badCta).pids := by
        unfold DistState.SameLocal at hsl; simpa using congrArg BlockState.pids hsl.symm
      exact ⟨by rw [hp]; exact h0.1, by rw [hr]; exact h0.2.1,
        by rw [hr]; exact h0.2.2.1, by rw [hr]; exact h0.2.2.2⟩
    obtain ⟨cut0, hprep0, hcut0_mem, _, hcut0_wr, _⟩ :=
      cfg.prepare_start (a := badCta) rfl rfl (σ.view badCta) pid0.val hgd.1 pid0.isLt hgd.2.1 hgd.2.2.1 hgd.2.2.2
    have hpl0 : prepareLocal (cfg.k17Args badCta) cfg.body.start σ = some cut0 := by
      simp only [prepareLocal, Shape.k17Args, badCta, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
        guard, ite_true, bind]
      exact hprep0
    have hed0 : enterDist (cfg.k17Args badCta) cfg.body.start σ = some σ := rfl
    have hcode0 := VeriTile.Dist.Frontend.TritonDist.Cursor.prepare_code_runs hprep0 (show cfg.body.start.enter _ = some _ by rfl)
    let σ₁ := σ.setView badCta cut0.evaluated.state
    have hseg0_run : ((agentProgramLocal (cfg.k17Args badCta)).segment cfg.body.start).run σ = some σ₁ := by
      simp only [agentProgramLocal, hpl0, hed0, harg, bind, Option.bind_some]
      rw [Segment.ofStmts_run_view, hcode0]; rfl
    have hσ1_vw : σ₁.view badCta = cut0.evaluated.state :=
      DistState.view_setView_after_stepStmts (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl σ _ hcode0
    obtain ⟨cut1, hprep1, hent1, hfoot1_rd, hfoot1_wr, _, hcut1_gemm, _⟩ :=
      cfg.prepare_turn_finish (a := badCta) rfl rfl (σ₁.view badCta) pid0.val 0 pid0.isLt ht0 (hσ1_vw ▸ hcut0_wr)
    have hpl1 : prepareLocal (cfg.k17Args badCta) (cfg.resumedCursor pid0.val 0 q0) σ₁ = some cut1 := by
      simp only [prepareLocal, Shape.k17Args, badCta, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
        guard, ite_true, bind]
      exact hprep1
    let sEnt1 := (σ₁.view badCta).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
    have hres1_eq := resumedCursor_eq' g dst0 pid0.val 0 q0
    have hed1 : enterDist (cfg.k17Args badCta) (cfg.resumedCursor pid0.val 0 q0) σ₁ =
        some (σ₁.setView badCta sEnt1) := by
      have hretSome : (cfg.resumedCursor pid0.val 0 q0).returned.isNone = Bool.false := by rw [hres1_eq]; rfl
      dsimp only [enterDist, Shape.k17Args]
      dsimp only [q0, cfg, badCta] at hretSome hent1 ⊢
      rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent1, Option.bind_some, pure, sEnt1, badCta]; rfl
    have hvs1 : (σ₁.setView badCta sEnt1).view badCta = sEnt1 :=
      view_setView_of_enter' (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl σ₁ hent1
    have hcode1 : stepStmts cut1.evaluated.code sEnt1 = some cut1.evaluated.state :=
      VeriTile.Dist.Frontend.TritonDist.Cursor.prepare_code_runs hprep1 hent1
    let σ₂ := (σ₁.setView badCta sEnt1).setView badCta cut1.evaluated.state
    have hrunStmts1 : (Segment.ofStmts badCta cut1.evaluated.code).run (σ₁.setView badCta sEnt1) = some σ₂ := by
      rw [Segment.ofStmts_run_view, hvs1, hcode1]; rfl
    have hseg1_run : ((agentProgramLocal (cfg.k17Args badCta)).segment (cfg.resumedCursor pid0.val 0 q0)).run σ₁ = some σ₂ := by
      simp only [agentProgramLocal, hpl1, hed1, harg, bind, Option.bind_some]; exact hrunStmts1
    have hrunTot : ((Lbad.program badCta).segment .k17Start).run σ = some σ₂ := by
      rw [hbadProg]; dsimp only [GlobalShape.k17SkipFirstWaitProgram]
      rw [if_pos hgd, hseg0_run]; exact hseg1_run
    have hrdTot : ((Lbad.program badCta).segment .k17Start).reads σ =
        (Segment.ofStmts badCta cut1.evaluated.code).reads (σ₁.setView badCta sEnt1) := by
      rw [hbadProg]; dsimp only [GlobalShape.k17SkipFirstWaitProgram]
      rw [if_pos hgd, hseg0_run]; dsimp only [agentProgramLocal]
      rw [hpl1, hed1]; rfl
    have hwrTot : ((Lbad.program badCta).segment .k17Start).writes σ =
        (Segment.ofStmts badCta cut1.evaluated.code).writes (σ₁.setView badCta sEnt1) := by
      rw [hbadProg]; dsimp only [GlobalShape.k17SkipFirstWaitProgram]
      rw [if_pos hgd, hseg0_run]; dsimp only [agentProgramLocal]
      rw [hpl1, hed1]; rfl
    have hcVal : σ₂.cell (g.cCell dst0.val r0 c0) =
        MemCell.of .fp16 (some (gemmSum (aFn r0) (bIn dst0.val c0) g.K)) := by
      rw [GlobalShape.cCell, cell_setView_plain' (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl (r := dst0.val) rfl _ _ "C" _ (by decide)]
      have htb1 : cfg.TileBacked (cfg.tileId pid0.val 0) (σ₁.view badCta) aFn (bIn dst0.val) := by
        rw [ht0Eq]
        have hmemEq : (σ₁.view badCta).mem = (σ.view badCta).mem := by rw [hσ1_vw, hcut0_mem]
        exact ⟨fun r hr1 hr2 hr3 k hk => by rw [hmemEq]; exact htb0.1 r hr1 hr2 hr3 k hk,
               fun c hc1 hc2 hc3 k hk => by rw [hmemEq]; exact htb0.2 c hc1 hc2 hc3 k hk⟩
      have hgemm := hcut1_gemm aFn (bIn dst0.val) htb1 ⟨0, g.posBM⟩ ⟨0, g.posBN⟩
        (by rw [ht0Eq]; simpa [r0] using hcov0.2.2.2.1) (by rw [ht0Eq]; simpa [c0] using offN_lt_N' g dst0 ht0Lt)
      simpa [r0, c0, ht0Eq] using hgemm
    have hrdClass : ∀ p ∈ ((Lbad.program badCta).segment .k17Start).reads σ,
        p.space = .global dst0.val ∧ (p.region = "A" ∨ p.region = "B") := by
      intro p hp
      rw [hrdTot] at hp
      simp only [Segment.ofStmts] at hp
      obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
      have hmem' : (reg, off) ∈ (stmtsFoot cut1.evaluated.code sEnt1).1 := by
        change (reg, off) ∈ (stmtsFoot cut1.evaluated.code ((σ₁.setView badCta sEnt1).view badCta)).1 at hmem
        rwa [hvs1] at hmem
      have htrd := hfoot1_rd hmem'
      have hplain : reg.name.toList.head? ≠ some '@' := by rcases htrd with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
      rw [viewName_address_plain' badCta reg off hplain]
      exact ⟨rfl, by rcases htrd with ⟨rfl, _⟩ | ⟨rfl, _⟩; exact Or.inl rfl; exact Or.inr rfl⟩
    have hwrClass : ∀ p ∈ ((Lbad.program badCta).segment .k17Start).writes σ,
        p.space = .global dst0.val ∧ p.region = "C" := by
      intro p hp
      rw [hwrTot] at hp
      simp only [Segment.ofStmts] at hp
      obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
      have hmem' : (reg, off) ∈ (stmtsFoot cut1.evaluated.code sEnt1).2 := by
        change (reg, off) ∈ (stmtsFoot cut1.evaluated.code ((σ₁.setView badCta sEnt1).view badCta)).2 at hmem
        rwa [hvs1] at hmem
      have htwr := hfoot1_wr hmem'
      have hregC : reg = "C" := htwr.1
      have hplain : reg.name.toList.head? ≠ some '@' := by rw [hregC]; decide
      rw [viewName_address_plain' badCta reg off hplain]
      exact ⟨rfl, hregC⟩
    exact ⟨σ₂, hrunTot, hcVal, hrdClass, hwrClass⟩
  -- Build `TileBacked` on `m2` using `hm2_slice` and `hsliceCovers`!
  have htb_m2 : cfg.TileBacked pid0.val (m2.view badCta) (fun r k => aIn src0.val (r % g.rows) k) (bIn dst0.val) := by
    constructor
    · intro r hr1 hr2 hr3 k hk
      have hrDiv : r / g.rows = src0.val := hsliceCovers r hr1 hr2 hr3
      have hrEq : src0.val * g.rows + r % g.rows = r := by
        rw [← hrDiv]; exact Nat.div_add_mod' r g.rows
      change (m2.cell (ViewName.address badCta "A" (r * g.K + k))).readAs .fp16 = _
      rw [viewName_address_plain' badCta "A" (r * g.K + k) (by decide)]
      change (m2.cell (g.aCell dst0.val r k)).readAs .fp16 = _
      rw [← hrEq, hm2_slice (r % g.rows) (Nat.mod_lt r g.posRows) k hk]
      simp [MemCell.of, MemCell.readAs]; rfl
    · intro c hc1 hc2 hc3 k hk
      change (m2.cell (ViewName.address badCta "B" (c * g.K + k))).readAs .fp16 = _
      rw [viewName_address_plain' badCta "B" (c * g.K + k) (by decide)]
      change (m2.cell ⟨.global dst0.val, "B", c * g.K + k⟩).readAs .fp16 = _
      have hneR : (⟨.global dst0.val, "B", c * g.K + k⟩ : Addr) ≠ g.readyCell dst0.val src0.val := by
        intro h; exact (by decide : ("B" : RegionName) ≠ "ready") (congrArg Addr.region h)
      have hnotS : (⟨.global dst0.val, "B", c * g.K + k⟩ : Addr) ∉ g.sliceCells dst0.val src0.val := by
        intro hm; exact (by decide : ("B" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hm).2.1
      rw [hm2_other _ hneR hnotS]
      have hb0 := hbacked.2 c hc1 hc2 hc3 k hk
      change (init.cell (ViewName.address badCta "B" (c * g.K + k))).readAs .fp16 = _ at hb0
      rw [viewName_address_plain' badCta "B" (c * g.K + k) (by decide)] at hb0
      exact hb0
  obtain ⟨m3, hrun_m2, hcVal_m2, hrdClass_m2, hwrClass_m2⟩ :=
    hrunSkip m2 (fun r k => aIn src0.val (r % g.rows) k) hm2_sl htb_m2
  obtain ⟨m3_in, hrun_in, hcVal_in, _, _⟩ :=
    hrunSkip init aBad rfl hbacked
  -- Step 3: `badCta` executes `.k17Start` on `m2`!
  let segBad := (Lbad.program badCta).segment .k17Start
  let c4 : Config T07PC :=
    { mem := m3
      history := [.segment aProd ∅ ∅, .issued aProd em, .delivered aProd tr 1,
        .segment badCta (segBad.reads m2) (segBad.writes m2)]
      pending := []
      pc := Function.update c3.pc badCta (((Lbad.program badCta).next .k17Start m2).cursor) }
  have hst3 : step Lbad c3 (.agent badCta) c4 := by
    have hpc3 : c3.pc badCta = some (.ready .k17Start) := by
      simp only [c3, c2, c1, Function.update_of_ne hneAgents.symm]
      exact hstartBad
    have hown3 : segBad.agent = badCta := by
      simp [segBad, hbadProg, GlobalShape.k17SkipFirstWaitProgram, badCta]
    have hacc3 : ∀ p ∈ segBad.reads m2 ∪ segBad.writes m2, AccessibleAt Lbad.symm badCta p ∧ ¬ InFlight c3.trace p := by
      intro p hp
      refine ⟨?_, ?_⟩
      · rcases hp with hpr | hpw
        · have hcl := hrdClass_m2 p hpr
          rw [AccessibleAt, hcl.1]
          exact ⟨trivial, Or.inl (by simp [badCta, GlobalShape.k17Agent, Agent.rankOf])⟩
        · have hcl := hwrClass_m2 p hpw
          rw [AccessibleAt, hcl.1]
          exact ⟨trivial, Or.inl (by simp [badCta, GlobalShape.k17Agent, Agent.rankOf])⟩
      · rintro ⟨tr', hpos, _⟩
        have htr3 : c3.trace = [(aProd, .initiate tr), (aProd, .complete tr)] := by
          simp [c3, Machine.trace, Occurrence.event?, em]
        rw [htr3] at hpos
        unfold Transfer.pending at hpos
        by_cases hteq : tr = tr'
        · subst hteq; simp at hpos
        · simp [hteq] at hpos
    exact step.segment hpc3 rfl hown3 hacc3 hrun_m2
  have hrun4 : Run Lbad (Lbad.initial init) [.agent aProd, .agent aProd, .delivery 1, .agent badCta] c4 :=
    .cons hst0 (.cons hst1 (.cons hst2 (.cons hst3 (.nil _))))
  -- Now prove `∃ p_race ∈ g.sliceCells dst0.val src0.val, p_race ∈ segBad.reads m2` via contrapositive of `reads_determine`!
  have hraceCell : ∃ p_race ∈ g.sliceCells dst0.val src0.val, p_race ∈ segBad.reads m2 := by
    by_contra hnone
    push Not at hnone
    have hfs0 := (g.t07_soundLaunch w).footprints badCta .k17Start
    have hfs1 := (g.t07_soundLaunch w).footprints badCta (.k17Wait 0 q0 (some (.of .nat g.value)))
    -- Step A: `seg0` on `m2` and `init` have empty read footprint, so `reads_determine` on `seg0` gives
    -- `SameLocal badCta σ1_m2 σ1_in`!
    have hgd_m2 : g.k17StartGuard dst0 pid0.val (m2.view badCta) := by
      have h0 := hinit.k17Init dst0 pid0
      have hr : (m2.view badCta).regs = (init.view badCta).regs := by
        unfold DistState.SameLocal at hm2_sl; simpa using congrArg BlockState.regs hm2_sl.symm
      have hp : (m2.view badCta).pids = (init.view badCta).pids := by
        unfold DistState.SameLocal at hm2_sl; simpa using congrArg BlockState.pids hm2_sl.symm
      exact ⟨by rw [hp]; exact h0.1, by rw [hr]; exact h0.2.1,
        by rw [hr]; exact h0.2.2.1, by rw [hr]; exact h0.2.2.2⟩
    have hgd_in : g.k17StartGuard dst0 pid0.val (init.view badCta) := hinit.k17Init dst0 pid0
    have hseg0_eq : ((g.t07Launch w).program badCta).segment .k17Start = k17StartSeg g dst0 pid0 := by
      simp [GlobalShape.t07Launch, badCta, g.classify_k17, k17StartSeg]
    have h0rd : (((g.t07Launch w).program badCta).segment .k17Start).reads m2 = ∅ := by
      rw [hseg0_eq]; exact (k17StartSeg_footprint g dst0 pid0 m2).1
    have h0wr : (((g.t07Launch w).program badCta).segment .k17Start).writes m2 = ∅ := by
      rw [hseg0_eq]; exact (k17StartSeg_footprint g dst0 pid0 m2).2
    -- Obtain `σ1_m2'` and `σ1_in'` as the `.run` outputs of `k17StartSeg` on `m2` and `init`
    have hrun_m2' := hrun_m2
    rw [hbadProg] at hrun_m2'; dsimp only [GlobalShape.k17SkipFirstWaitProgram] at hrun_m2'
    rw [if_pos hgd_m2] at hrun_m2'
    cases h0m : ((agentProgramLocal (cfg.k17Args badCta)).segment cfg.body.start).run m2 with
    | none => rw [h0m] at hrun_m2'; cases hrun_m2'
    | some σ1a =>
      rw [h0m] at hrun_m2'
      have hrun_in' := hrun_in
      rw [hbadProg] at hrun_in'; dsimp only [GlobalShape.k17SkipFirstWaitProgram] at hrun_in'
      rw [if_pos hgd_in] at hrun_in'
      cases h0i : ((agentProgramLocal (cfg.k17Args badCta)).segment cfg.body.start).run init with
      | none => rw [h0i] at hrun_in'; cases hrun_in'
      | some σ1b =>
        rw [h0i] at hrun_in'
        have hseg0_m2 : (((g.t07Launch w).program badCta).segment .k17Start).run m2 = some σ1a := by
          simp only [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program]
          rw [if_pos hgd_m2]; exact h0m
        have hseg0_in : (((g.t07Launch w).program badCta).segment .k17Start).run init = some σ1b := by
          simp only [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program]
          rw [if_pos hgd_in]; exact h0i
        have hagree0 : DistState.AgreesOn ((((g.t07Launch w).program badCta).segment .k17Start).reads m2) m2 init := by
          rw [h0rd]; intro _ hp; cases hp
        have hm2_sl0 : DistState.SameLocal (((g.t07Launch w).program badCta).segment .k17Start).agent m2 init := by
          simpa [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program] using sameLocal_symm' hm2_sl
        obtain ⟨_, _, hdet0⟩ := hfs0.reads_determine m2 init hagree0 hm2_sl0
        obtain ⟨σ1b', hseg0_in', _, hsl1_raw⟩ := hdet0 σ1a hseg0_m2
        rw [hseg0_in] at hseg0_in'; cases hseg0_in'
        have hsl1 : DistState.SameLocal badCta σ1a σ1b := by
          simpa [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program] using hsl1_raw
        -- Now `SameLocal badCta σ1a σ1b`! And `σ1a.cell = m2.cell`, `σ1b.cell = init.cell` (by `hfs0.frame` + `h0wr`)!
        have hcell_σ1a : ∀ p, σ1a.cell p = m2.cell p := fun p =>
          hfs0.frame m2 σ1a hseg0_m2 p (by rw [h0wr]; exact id)
        have h0wr_in : (((g.t07Launch w).program badCta).segment .k17Start).writes init = ∅ := by
          rw [hseg0_eq]; exact (k17StartSeg_footprint g dst0 pid0 init).2
        have hcell_σ1b : ∀ p, σ1b.cell p = init.cell p := fun p =>
          hfs0.frame init σ1b hseg0_in p (by rw [h0wr_in]; exact id)
        -- Step B: `k17WaitGuard` holds on BOTH `σ1a` and `σ1b` (from `prepare_start`'s `WaitReady`)!
        obtain ⟨cut_a, hprep_a, _, _, hwr_a, _⟩ :=
          cfg.prepare_start (a := badCta) rfl rfl (m2.view badCta) pid0.val hgd_m2.1 pid0.isLt hgd_m2.2.1 hgd_m2.2.2.1 hgd_m2.2.2.2
        have hgd1_a : g.k17WaitGuard dst0 pid0.val 0 q0 (some (.of .nat g.value)) (σ1a.view badCta) := by
          have hpl_a : prepareLocal (cfg.k17Args badCta) cfg.body.start m2 = some cut_a := by
            simp only [prepareLocal, Shape.k17Args, badCta, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
              guard, ite_true, bind]; exact hprep_a
          have hed_a : enterDist (cfg.k17Args badCta) cfg.body.start m2 = some m2 := rfl
          have hcode_a := VeriTile.Dist.Frontend.TritonDist.Cursor.prepare_code_runs hprep_a (show cfg.body.start.enter _ = some _ by rfl)
          simp only [agentProgramLocal, hpl_a, hed_a, harg, bind, Option.bind_some, Segment.ofStmts_run_view, hcode_a] at h0m
          cases h0m
          have hvw_a : (m2.setView badCta cut_a.evaluated.state).view badCta = cut_a.evaluated.state :=
            DistState.view_setView_after_stepStmts (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl m2 _ hcode_a
          exact ⟨ht0, le_rfl, rfl, by rw [hvw_a]; exact hwr_a⟩
        have hgd1_b : g.k17WaitGuard dst0 pid0.val 0 q0 (some (.of .nat g.value)) (σ1b.view badCta) :=
          (k17WaitGuard_of_sameLocal' hsl1).mp hgd1_a
        have hseg1_a : (((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).run σ1a = some m3 := by
          simp only [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program]
          rw [if_pos hgd1_a]; exact hrun_m2'
        have hseg1_b : (((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).run σ1b = some m3_in := by
          simp only [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program]
          rw [if_pos hgd1_b]; exact hrun_in'
        have hrd1_eq : (((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).reads σ1a =
            segBad.reads m2 := by
          simp only [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program,
            segBad, hbadProg, GlobalShape.k17SkipFirstWaitProgram]
          rw [if_pos hgd1_a, if_pos hgd_m2, h0m]
        have hagree1 : DistState.AgreesOn
            ((((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).reads σ1a) σ1a σ1b := by
          intro p hp
          rw [hrd1_eq] at hp
          have hcl := hrdClass_m2 p hp
          have hneR : p ≠ g.readyCell dst0.val src0.val := by
            intro heq; subst heq
            rcases hcl.2 with hA | hB
            · exact (by decide : ("ready" : RegionName) ≠ "A") hA
            · exact (by decide : ("ready" : RegionName) ≠ "B") hB
          have hnotS : p ∉ g.sliceCells dst0.val src0.val := fun hs => hnone p hs hp
          rw [hcell_σ1a p, hcell_σ1b p]; exact hm2_other p hneR hnotS
        have hsl1' : DistState.SameLocal (((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).agent σ1a σ1b := by
          simpa [GlobalShape.t07Launch, badCta, g.classify_k17, GlobalShape.k17Program] using hsl1
        obtain ⟨_, hwr1_eq, hdet1⟩ := hfs1.reads_determine σ1a σ1b hagree1 hsl1'
        obtain ⟨m3_b', hseg1_b', hwr1_agree, _⟩ := hdet1 m3 hseg1_a
        rw [hseg1_b] at hseg1_b'; cases hseg1_b'
        -- Therefore `m3` and `m3_in` MUST agree on `g.cCell dst0.val r0 c0`!
        have hcEq : m3.cell (g.cCell dst0.val r0 c0) = m3_in.cell (g.cCell dst0.val r0 c0) := by
          by_cases hmemW : g.cCell dst0.val r0 c0 ∈
              (((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).writes σ1a
          · exact hwr1_agree _ hmemW
          · have hnotW_b : g.cCell dst0.val r0 c0 ∉
                (((g.t07Launch w).program badCta).segment (.k17Wait 0 q0 (some (.of .nat g.value)))).writes σ1b := by
              rw [hwr1_eq]; exact hmemW
            rw [hfs1.frame σ1a m3 hseg1_a _ hmemW, hfs1.frame σ1b m3_in hseg1_b _ hnotW_b,
              hcell_σ1a, hcell_σ1b]
            exact hm2_other _ (fun h => (by decide : ("C" : RegionName) ≠ "ready") (congrArg Addr.region h))
              (fun hm => (by decide : ("C" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hm).2.1)
        rw [hcVal_m2, hcVal_in] at hcEq
        have hval := congrArg (fun m => m.readAs .fp16) hcEq
        simp [MemCell.of, MemCell.readAs] at hval
        exact hdiff (WithBot.coe_inj.mp hval).symm
  obtain ⟨p_race, hpSlice, hpRead⟩ := hraceCell
  have hrace : DataRace Lbad c4.history := by
    refine ⟨2, 3, .delivered aProd tr 1, .segment badCta (segBad.reads m2) (segBad.writes m2),
      p_race, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, ?_, Or.inl rfl, ?_, ?_⟩
    · change (.store, p_race, .plain) ∈ (Event.complete tr).accesses
      simp only [tr, GlobalShape.copyTransfer, Event.accesses, List.mem_append, List.mem_map]
      exact Or.inl (Or.inl ⟨p_race, hpSlice, rfl⟩)
    · exact hpRead
    · simp [Mode.AtomicFor]
    · apply firstTileNoHB (a := badCta) (reads := segBad.reads m2) (writes := segBad.writes m2) rfl
      intro k hk x hx
      interval_cases k <;> simp [c4] at hx <;> subst hx <;> simp [Occurrence.program?, hneAgents]
  refine ⟨⟨_, c4, hrun4, hrace⟩, fun hdrf => hdrf _ _ hrun4 hrace, fun ⟨_, hdrf, _⟩ => hdrf _ _ hrun4 hrace⟩

#axiomsClean t07_skipWait_dataRace
#print_trust_assumptions t07_skipWait_dataRace

/-- **Headline Negative Theorem (#255, V3.7): Removing the ready wait breaks equivalence.**

On `Lbad := g.t07SkipWaitLaunch w dst0 pid0`:
1. `Lbad` has a concrete racing execution (`DataRace`), so `¬ DRF Lbad init` and `¬ Safe Lbad init`.
2. `Lbad` has a concrete **completed** stale-read execution whose output cell `C[dst0][r0, c0]`
   disagrees with signed S7.1 `allGatherGemm` (`specObserveC`).
3. Consequently `¬ DistEquiv Lbad (seqLaunch g w) init (observeC g)` and
   `¬ DistEquiv Lbad (g.t07Launch w) init (observeC g)`. -/
theorem t07_skipWait_not_equiv (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (dst0 src0 : Fin g.w) (hne : src0 ≠ dst0) (hsameNode : src0.val / g.l = dst0.val / g.l)
    (pid0 : Fin g.activeCtas) (aBad : Nat → Nat → ℝ)
    (hbacked : (g.shape dst0).TileBacked pid0.val (init.view (g.k17Agent dst0 pid0)) aBad (bIn dst0.val))
    (hsliceCovers : ∀ r, (g.shape dst0).offM pid0.val ≤ r →
      r < (g.shape dst0).offM pid0.val + g.bm → r < g.M → r / g.rows = src0.val)
    (hdiff : gemmSum (aBad ((g.shape dst0).offM pid0.val))
        (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K ≠
      gemmSum (fun k => aIn src0.val ((g.shape dst0).offM pid0.val % g.rows) k)
        (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K) :
    let Lbad := g.t07SkipWaitLaunch w dst0 pid0
    let r0 := (g.shape dst0).offM pid0.val
    let c0 := (g.shape dst0).offN pid0.val
    (∃ sched_r f_r, Run Lbad (Lbad.initial init) sched_r f_r ∧ DataRace Lbad f_r.history) ∧
    ¬ DRF Lbad init ∧
    ¬ Safe Lbad init ∧
    (∃ sched_b f_b, Run Lbad (Lbad.initial init) sched_b f_b ∧ Complete f_b ∧
      f_b.mem.cell (g.cCell dst0.val r0 c0) ≠ g.expectedC aIn bIn dst0.val r0 c0) ∧
    ¬ DistEquiv Lbad (seqLaunch g w) init (observeC g) ∧
    ¬ DistEquiv Lbad (g.t07Launch w) init (observeC g) := by
  intro Lbad r0 c0
  obtain ⟨hrace, hnotDRF, hnotSafe⟩ :=
    t07_skipWait_dataRace g w hinit dst0 src0 hne hsameNode pid0 aBad hbacked hsliceCovers hdiff
  obtain ⟨sched_b, f_b, hrun_b, hcomp_b, hcell_b⟩ :=
    g.t07_skipWait_fails w hinit dst0 pid0 aBad hbacked
  have ht0Lt : pid0.val < g.total := lt_of_lt_of_le pid0.isLt (min_le_right ..)
  have hcov0 := (g.shape dst0).tile_coverage ht0Lt
  have hr0Lt : r0 < g.M := hcov0.2.2.2.1
  have hc0Lt : c0 < g.N := offN_lt_N' g dst0 ht0Lt
  have hr0Div : r0 / g.rows = src0.val := hsliceCovers r0 le_rfl (Nat.lt_add_of_pos_right g.posBM) hr0Lt
  have hneExp : f_b.mem.cell (g.cCell dst0.val r0 c0) ≠ g.expectedC aIn bIn dst0.val r0 c0 := by
    rw [hcell_b, GlobalShape.expectedC, hr0Div]
    intro heq
    have hval := congrArg (fun m => m.readAs .fp16) heq
    simp [MemCell.of, MemCell.readAs] at hval
    exact hdiff (WithBot.coe_inj.mp hval)
  obtain ⟨_, hpostSeq⟩ := seq_implementsAll g w hinit order
  obtain ⟨_, hpostOv⟩ := g.t07_implementsAll w hinit order
  have hnotEquivSeq : ¬ DistEquiv Lbad (seqLaunch g w) init (observeC g) := by
    intro heq
    have hcoBad : CompleteOutput Lbad init (observeC g) (observeC g f_b.mem.cell) :=
      ⟨sched_b, f_b, hrun_b, hcomp_b, rfl⟩
    obtain ⟨sched_s, f_s, hrun_s, hcomp_s, hobs_s⟩ := (heq (observeC g f_b.mem.cell)).mp hcoBad
    have hcellEq : f_s.mem.cell (g.cCell dst0.val r0 c0) = f_b.mem.cell (g.cCell dst0.val r0 c0) := by
      have := congrFun (congrFun (congrFun hobs_s dst0) ⟨r0, hr0Lt⟩) ⟨c0, hc0Lt⟩
      exact this
    exact hneExp (hcellEq.symm.trans (hpostSeq sched_s f_s hrun_s hcomp_s dst0 r0 c0 hr0Lt hc0Lt))
  have hnotEquivOv : ¬ DistEquiv Lbad (g.t07Launch w) init (observeC g) := by
    intro heq
    have hcoBad : CompleteOutput Lbad init (observeC g) (observeC g f_b.mem.cell) :=
      ⟨sched_b, f_b, hrun_b, hcomp_b, rfl⟩
    obtain ⟨sched_o, f_o, hrun_o, hcomp_o, hobs_o⟩ := (heq (observeC g f_b.mem.cell)).mp hcoBad
    have hcellEq : f_o.mem.cell (g.cCell dst0.val r0 c0) = f_b.mem.cell (g.cCell dst0.val r0 c0) := by
      have := congrFun (congrFun (congrFun hobs_o dst0) ⟨r0, hr0Lt⟩) ⟨c0, hc0Lt⟩
      exact this
    exact hneExp (hcellEq.symm.trans (hpostOv sched_o f_o hrun_o hcomp_o dst0 r0 c0 hr0Lt hc0Lt))
  exact ⟨hrace, hnotDRF, hnotSafe, ⟨sched_b, f_b, hrun_b, hcomp_b, hneExp⟩, hnotEquivSeq, hnotEquivOv⟩

#axiomsClean t07_skipWait_not_equiv
#print_trust_assumptions t07_skipWait_not_equiv

/-! ### Section 4: Non-vacuous concrete multi-rank instances (nonzero FP16 values) -/

namespace Examples

/-- Canonical `CellWrites` backed by `DistState.putCell`. -/
def canonicalWriter : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by unfold DistState.SameLocal DistState.view; cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- 4-rank (`2 × 2` multi-node) persistent multi-turn, multi-K-block T07 shape (`K = 65, BK = 64`). -/
def multiNodeShape : GlobalShape where
  n := 2
  l := 2
  rows := 128
  bm := 128
  N := 256
  K := 65
  bn := 256
  bk := 64
  sms := ⟨2, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

/-- 2-rank (`1 × 2` single-node) straddling-row-tile T07 shape (`rows = 129, BM = 128`, zero relay hops). -/
def straddleShape : GlobalShape where
  n := 1
  l := 2
  rows := 129
  bm := 128
  N := 128
  K := 64
  bn := 128
  bk := 64
  sms := ⟨2, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

/-- Concrete nonzero `A` shard entries: `A[r][row, 0] = r + 1`, `A[r][row, k > 0] = 1`. -/
def nonzeroA (r _row k : Nat) : ℝ :=
  if k = 0 then (r + 1 : ℝ) else 1

/-- Concrete nonzero `B` shard entries: `B[d][col, k] = d + 1`. -/
def nonzeroB (d _col _k : Nat) : ℝ :=
  (d + 1 : ℝ)

private def k17InitView (g : GlobalShape) (pid : Nat) : BlockState :=
  ({ (default : BlockState) with pids := fun _ => pid } : BlockState)
    |>.setReg "M" .int [] (Tile.scalar (g.M : Int))
    |>.setReg "N" .int [] (Tile.scalar (g.N : Int))
    |>.setReg "K" .int [] (Tile.scalar (g.K : Int))

/-- Concrete initial distributed state with nonzero sentinel `C = 73` and pre-delivery
non-local `A` sentinel `55`. -/
def makeInit (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) : DistState where
  numRanks := g.w
  context a :=
    match a with
    | .cta ⟨_, [pid, 2]⟩ => (DistState.single (k17InitView g pid)).context a
    | _ => (DistState.single default).context a
  cell p :=
    match p with
    | ⟨.global r, reg, off⟩ =>
      if reg = "ready" then MemCell.of .nat (if off = r then g.value else 0)
      else if reg = "A" then
        let row := off / g.K
        let k := off % g.K
        if row / g.rows = r then MemCell.of .fp16 (some (aIn r (row % g.rows) k))
        else MemCell.of .fp16 (some 55)
      else if reg = "B" then
        MemCell.of .fp16 (some (bIn r (off / g.K) (off % g.K)))
      else if reg = "C" then
        MemCell.of .fp16 (some 73)
      else MemCell.of .nat 0
    | _ => MemCell.of .nat 0

theorem makeInit_ok (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) :
    g.InitData aIn bIn (makeInit g aIn bIn) where
  numRanks := rfl
  localA := by
    intro r row hrow k hk
    have hdiv : ((r.val * g.rows + row) * g.K + k) / g.K = r.val * g.rows + row := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : ((r.val * g.rows + row) * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    have hdivR : (r.val * g.rows + row) / g.rows = r.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt hrow, Nat.zero_add]
    have hmodR : (r.val * g.rows + row) % g.rows = row := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrow]
    simp [makeInit, GlobalShape.aCell, hdiv, hmod, hdivR, hmodR]
  localB := by
    intro r col _ k hk
    have hdiv : (col * g.K + k) / g.K = col := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : (col * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    simp [makeInit, GlobalShape.bCell, hdiv, hmod]
  readyInit := by
    intro dst src
    by_cases heq : src = dst
    · subst heq; simp [makeInit, GlobalShape.readyCell]
    · have hne : src.val ≠ dst.val := fun h => heq (Fin.ext h)
      simp [makeInit, GlobalShape.readyCell, heq, hne]
  relayMarkInit := by
    intro dst src
    simp [makeInit, GlobalShape.relayMarkWord]
  k17Init := by
    intro dst pid
    refine ⟨rfl, ?_, ?_, ?_⟩
    · change (k17InitView g pid.val).regs .int [] "M" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "N" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "K" = _; simp [k17InitView, BlockState.setReg]

theorem straddle_no_relay : straddleShape.RelayStreamOrder := by
  intro src dst hnode _
  have hs : src.val < 2 := src.isLt
  have hd : dst.val < 2 := dst.isLt
  exfalso; apply hnode
  change src.val / 2 = dst.val / 2
  omega

/-- Concrete nonzero evaluation on the 4-rank `2 × 2` fixture:
`C[0][128, 0] = (2 + 64 * 1) * 1 = 66` and `C[3][0, 0] = (1 + 64 * 1) * 4 = 260`. -/
theorem multiNode_expected_values :
    specObserveC multiNodeShape nonzeroA nonzeroB ⟨0, by decide⟩ ⟨128, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (66 : ℝ)) ∧
    specObserveC multiNodeShape nonzeroA nonzeroB ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (260 : ℝ)) := by
  constructor
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    have hsum : gemmSum (fun k => nonzeroA (128 / 128) (128 % 128) k) (nonzeroB 0 0) 65 = (66 : ℝ) := by
      unfold gemmSum nonzeroA nonzeroB
      rw [Finset.sum_range_succ']
      norm_num [Finset.sum_const, Finset.card_range]
    simpa [multiNodeShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    have hsum : gemmSum (fun k => nonzeroA (0 / 128) (0 % 128) k) (nonzeroB 3 0) 65 = (260 : ℝ) := by
      unfold gemmSum nonzeroA nonzeroB
      rw [Finset.sum_range_succ']
      norm_num [Finset.sum_const, Finset.card_range]
    simpa [multiNodeShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum

/-- Non-vacuous 4-rank (`2 × 2` multi-node) nonzero instance of `ag_gemm_overlap_equiv_seq`,
verifying exact nonzero outputs `C[0][128, 0] = 66` and `C[3][0, 0] = 260` on every complete
schedule of both launches. -/
theorem example4x2_equiv_seq (order : multiNodeShape.RelayStreamOrder) :
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let Lov := multiNodeShape.t07Launch canonicalWriter
    let Lseq := seqLaunch multiNodeShape canonicalWriter
    Safe Lov init ∧ Completes Lov init ∧ CanCompleteFromEveryPrefix Lov init ∧
    Safe Lseq init ∧ Completes Lseq init ∧ CanCompleteFromEveryPrefix Lseq init ∧
    DistEquiv Lov Lseq init (observeC multiNodeShape) ∧
    (∀ sched_ov f_ov, Run Lov (Lov.initial init) sched_ov f_ov → Complete f_ov →
      ∀ sched_seq f_seq, Run Lseq (Lseq.initial init) sched_seq f_seq → Complete f_seq →
        f_ov.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
        f_seq.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
        f_ov.mem.cell (multiNodeShape.cCell 3 0 0) = MemCell.of .fp16 (some (260 : ℝ)) ∧
        f_seq.mem.cell (multiNodeShape.cCell 3 0 0) = MemCell.of .fp16 (some (260 : ℝ))) := by
  intro init Lov Lseq
  obtain ⟨_, _, _, _, hsOv, hsSeq, hcOv, hcSeq, hcpOv, hcpSeq, hall, heq, _, _⟩ :=
    ag_gemm_overlap_equiv_seq multiNodeShape canonicalWriter (makeInit_ok multiNodeShape nonzeroA nonzeroB) order
  obtain ⟨hv0, hv3⟩ := multiNode_expected_values
  refine ⟨hsOv, hcpOv, hcOv, hsSeq, hcpSeq, hcSeq, heq, fun sov fov hrov hcov sseq fseq hrseq hcseq => ?_⟩
  obtain ⟨heq0, hspec0⟩ := hall sov fov hrov hcov sseq fseq hrseq hcseq ⟨0, by decide⟩ 128 0 (by decide) (by decide)
  obtain ⟨heq3, hspec3⟩ := hall sov fov hrov hcov sseq fseq hrseq hcseq ⟨3, by decide⟩ 0 0 (by decide) (by decide)
  exact ⟨hspec0.trans hv0, heq0.symm.trans (hspec0.trans hv0),
    hspec3.trans hv3, heq3.symm.trans (hspec3.trans hv3)⟩

/-- Non-vacuous 2-rank (`1 × 2` straddling-tile, zero relay hops) nonzero instance of
`ag_gemm_overlap_equiv_seq` (no caller-supplied `order` hypothesis needed). -/
theorem example1x2_straddle_equiv_seq :
    let init := makeInit straddleShape nonzeroA nonzeroB
    let Lov := straddleShape.t07Launch canonicalWriter
    let Lseq := seqLaunch straddleShape canonicalWriter
    Safe Lov init ∧ Completes Lov init ∧ CanCompleteFromEveryPrefix Lov init ∧
    Safe Lseq init ∧ Completes Lseq init ∧ CanCompleteFromEveryPrefix Lseq init ∧
    DistEquiv Lov Lseq init (observeC straddleShape) := by
  intro init Lov Lseq
  obtain ⟨_, _, _, _, hsOv, hsSeq, hcOv, hcSeq, hcpOv, hcpSeq, _, heq, _, _⟩ :=
    ag_gemm_overlap_equiv_seq straddleShape canonicalWriter (makeInit_ok straddleShape nonzeroA nonzeroB) straddle_no_relay
  exact ⟨hsOv, hcpOv, hcOv, hsSeq, hcpSeq, hcSeq, heq⟩

/-- Non-vacuous 4-rank (`2 × 2` multi-node) negative witness: skipping CTA `(dst = 0, pid = 1)`'s
turn-0 ready wait yields a concrete `DataRace` (`¬ DRF`, `¬ Safe`), a completed stale-read run
producing `C[0][128, 0] ≠ 66`, and `¬ DistEquiv` against both `seqLaunch` and `t07Launch`. -/
theorem example4x2_noWait_not_equiv (order : multiNodeShape.RelayStreamOrder) :
    let dst0 : Fin 4 := ⟨0, by decide⟩
    let pid0 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let Lbad := multiNodeShape.t07SkipWaitLaunch canonicalWriter dst0 pid0
    let Lseq := seqLaunch multiNodeShape canonicalWriter
    let Lov := multiNodeShape.t07Launch canonicalWriter
    (∃ sched_r f_r, Run Lbad (Lbad.initial init) sched_r f_r ∧ DataRace Lbad f_r.history) ∧
    ¬ DRF Lbad init ∧
    ¬ Safe Lbad init ∧
    (∃ sched_b f_b, Run Lbad (Lbad.initial init) sched_b f_b ∧ Complete f_b ∧
      f_b.mem.cell (multiNodeShape.cCell 0 128 0) ≠ MemCell.of .fp16 (some (66 : ℝ))) ∧
    ¬ DistEquiv Lbad Lseq init (observeC multiNodeShape) ∧
    ¬ DistEquiv Lbad Lov init (observeC multiNodeShape) := by
  intro dst0 pid0 init Lbad Lseq Lov
  let src0 : Fin 4 := ⟨1, by decide⟩
  have hoffM : (multiNodeShape.shape dst0).offM pid0.val = 128 := by decide
  have hoffN : (multiNodeShape.shape dst0).offN pid0.val = 0 := by decide
  have hbacked : (multiNodeShape.shape dst0).TileBacked pid0.val
      (init.view (multiNodeShape.k17Agent dst0 pid0)) (fun _ _ => (55 : ℝ)) (nonzeroB 0) := by
    constructor
    · intro r hr1 hr2 hr3 k hk
      have hk' : k < 65 := hk
      have hr2' : r < 256 := by rw [hoffM] at hr2; exact hr2
      have hr1' : 128 ≤ r := by rw [hoffM] at hr1; exact hr1
      change (init.cell (ViewName.address (multiNodeShape.k17Agent dst0 pid0) "A" (r * 65 + k))).readAs .fp16 = _
      rw [viewName_address_plain' (multiNodeShape.k17Agent dst0 pid0) "A" (r * 65 + k) (by decide)]
      have hdivK : (r * 65 + k) / 65 = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 65), Nat.div_eq_of_lt hk', Nat.zero_add]
      have hdivR : r / 128 = 1 := by omega
      simp [init, makeInit, multiNodeShape, GlobalShape.k17Agent, Agent.rankOf, hdivK, hdivR]; rfl
    · intro c hc1 hc2 hc3 k hk
      have hk' : k < 65 := hk
      change (init.cell (ViewName.address (multiNodeShape.k17Agent dst0 pid0) "B" (c * 65 + k))).readAs .fp16 = _
      rw [viewName_address_plain' (multiNodeShape.k17Agent dst0 pid0) "B" (c * 65 + k) (by decide)]
      have hdivK : (c * 65 + k) / 65 = c := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 65), Nat.div_eq_of_lt hk', Nat.zero_add]
      have hmodK : (c * 65 + k) % 65 = k := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk']
      simp [init, makeInit, multiNodeShape, GlobalShape.k17Agent, Agent.rankOf, hdivK, hmodK]; rfl
  have hsliceCovers : ∀ r, (multiNodeShape.shape dst0).offM pid0.val ≤ r →
      r < (multiNodeShape.shape dst0).offM pid0.val + multiNodeShape.bm → r < multiNodeShape.M →
      r / multiNodeShape.rows = src0.val := by
    intro r hr1 hr2 _
    rw [hoffM] at hr1 hr2
    change 128 ≤ r at hr1
    change r < 128 + 128 at hr2
    change r / 128 = 1; omega
  have hsumBad : gemmSum (fun _ => (55 : ℝ)) (nonzeroB 0 0) 65 = (3575 : ℝ) := by
    unfold gemmSum nonzeroB
    norm_num [Finset.sum_const, Finset.card_range]
  have hsumGood : gemmSum (fun k => nonzeroA 1 (128 % 128) k) (nonzeroB 0 0) 65 = (66 : ℝ) := by
    unfold gemmSum nonzeroA nonzeroB
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hdiff : gemmSum (fun _ => (55 : ℝ)) (nonzeroB 0 ((multiNodeShape.shape dst0).offN pid0.val)) 65 ≠
      gemmSum (fun k => nonzeroA src0.val ((multiNodeShape.shape dst0).offM pid0.val % 128) k)
        (nonzeroB 0 ((multiNodeShape.shape dst0).offN pid0.val)) 65 := by
    rw [hoffM, hoffN, hsumBad, hsumGood]; norm_num
  obtain ⟨hrace, hnotDRF, hnotSafe, ⟨sb, fb, hrb, hcb, hneExp⟩, hnotEqSeq, hnotEqOv⟩ :=
    t07_skipWait_not_equiv multiNodeShape canonicalWriter
      (makeInit_ok multiNodeShape nonzeroA nonzeroB) order dst0 src0 (by decide) (by decide)
      pid0 (fun _ _ => (55 : ℝ)) hbacked hsliceCovers hdiff
  rw [hoffM, hoffN] at hneExp
  have hexp66 : multiNodeShape.expectedC nonzeroA nonzeroB 0 128 0 = MemCell.of .fp16 (some (66 : ℝ)) := by
    rw [← specObserveC_eq_expectedC multiNodeShape nonzeroA nonzeroB ⟨0, by decide⟩ ⟨128, by decide⟩ ⟨0, by decide⟩]
    exact multiNode_expected_values.1
  rw [hexp66] at hneExp
  exact ⟨hrace, hnotDRF, hnotSafe, ⟨sb, fb, hrb, hcb, hneExp⟩, hnotEqSeq, hnotEqOv⟩

/-- Unconditional 2-rank (`1 × 2` single-node, zero relay hops) negative witness: skipping CTA
`(dst = 1, pid = 1)`'s turn-0 ready wait on `straddleShape` (`src0 = 0`, `dst0 = 1`, same node,
`offM 1 = 0`, `offN 1 = 0`, all 128 tile rows strictly in remote shard 0; `order := straddle_no_relay`)
yields a concrete `DataRace` (`¬ DRF`, `¬ Safe`), a completed stale-read run producing
`C[1][0, 0] = 7040 ≠ 128`, and `¬ DistEquiv` against both `seqLaunch` and `t07Launch` with no
open premises. -/
theorem example1x2_straddle_noWait_not_equiv :
    let dst0 : Fin 2 := ⟨1, by decide⟩
    let pid0 : Fin straddleShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit straddleShape nonzeroA nonzeroB
    let Lbad := straddleShape.t07SkipWaitLaunch canonicalWriter dst0 pid0
    let Lseq := seqLaunch straddleShape canonicalWriter
    let Lov := straddleShape.t07Launch canonicalWriter
    (∃ sched_r f_r, Run Lbad (Lbad.initial init) sched_r f_r ∧ DataRace Lbad f_r.history) ∧
    ¬ DRF Lbad init ∧
    ¬ Safe Lbad init ∧
    (∃ sched_b f_b, Run Lbad (Lbad.initial init) sched_b f_b ∧ Complete f_b ∧
      f_b.mem.cell (straddleShape.cCell 1 0 0) ≠ MemCell.of .fp16 (some (128 : ℝ))) ∧
    ¬ DistEquiv Lbad Lseq init (observeC straddleShape) ∧
    ¬ DistEquiv Lbad Lov init (observeC straddleShape) := by
  intro dst0 pid0 init Lbad Lseq Lov
  let src0 : Fin 2 := ⟨0, by decide⟩
  have hoffM : (straddleShape.shape dst0).offM pid0.val = 0 := by decide
  have hoffN : (straddleShape.shape dst0).offN pid0.val = 0 := by decide
  have hbacked : (straddleShape.shape dst0).TileBacked pid0.val
      (init.view (straddleShape.k17Agent dst0 pid0)) (fun _ _ => (55 : ℝ)) (nonzeroB 1) := by
    constructor
    · intro r hr1 hr2 hr3 k hk
      have hk' : k < 64 := hk
      have hr2' : r < 128 := by rw [hoffM] at hr2; exact hr2
      change (init.cell (ViewName.address (straddleShape.k17Agent dst0 pid0) "A" (r * 64 + k))).readAs .fp16 = _
      rw [viewName_address_plain' (straddleShape.k17Agent dst0 pid0) "A" (r * 64 + k) (by decide)]
      have hdivK : (r * 64 + k) / 64 = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 64), Nat.div_eq_of_lt hk', Nat.zero_add]
      have hdivR : r / 129 = 0 := by omega
      simp [init, makeInit, straddleShape, GlobalShape.k17Agent, Agent.rankOf, hdivK, hdivR]; rfl
    · intro c hc1 hc2 hc3 k hk
      have hk' : k < 64 := hk
      change (init.cell (ViewName.address (straddleShape.k17Agent dst0 pid0) "B" (c * 64 + k))).readAs .fp16 = _
      rw [viewName_address_plain' (straddleShape.k17Agent dst0 pid0) "B" (c * 64 + k) (by decide)]
      have hdivK : (c * 64 + k) / 64 = c := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 64), Nat.div_eq_of_lt hk', Nat.zero_add]
      have hmodK : (c * 64 + k) % 64 = k := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk']
      simp [init, makeInit, straddleShape, GlobalShape.k17Agent, Agent.rankOf, hdivK, hmodK]; rfl
  have hsliceCovers : ∀ r, (straddleShape.shape dst0).offM pid0.val ≤ r →
      r < (straddleShape.shape dst0).offM pid0.val + straddleShape.bm → r < straddleShape.M →
      r / straddleShape.rows = src0.val := by
    intro r hr1 hr2 _
    rw [hoffM] at hr1 hr2
    change r < 0 + 128 at hr2
    change r / 129 = 0; omega
  have hsumBad : gemmSum (fun _ => (55 : ℝ)) (nonzeroB 1 0) 64 = (7040 : ℝ) := by
    unfold gemmSum nonzeroB
    norm_num [Finset.sum_const, Finset.card_range]
  have hsumGood : gemmSum (fun k => nonzeroA 0 (0 % 129) k) (nonzeroB 1 0) 64 = (128 : ℝ) := by
    unfold gemmSum nonzeroA nonzeroB
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hdiff : gemmSum (fun _ => (55 : ℝ)) (nonzeroB 1 ((straddleShape.shape dst0).offN pid0.val)) 64 ≠
      gemmSum (fun k => nonzeroA src0.val ((straddleShape.shape dst0).offM pid0.val % 129) k)
        (nonzeroB 1 ((straddleShape.shape dst0).offN pid0.val)) 64 := by
    rw [hoffM, hoffN, hsumBad, hsumGood]; norm_num
  obtain ⟨hrace, hnotDRF, hnotSafe, ⟨sb, fb, hrb, hcb, hneExp⟩, hnotEqSeq, hnotEqOv⟩ :=
    t07_skipWait_not_equiv straddleShape canonicalWriter
      (makeInit_ok straddleShape nonzeroA nonzeroB) straddle_no_relay dst0 src0 (by decide) (by decide)
      pid0 (fun _ _ => (55 : ℝ)) hbacked hsliceCovers hdiff
  rw [hoffM, hoffN] at hneExp
  have hexp128 : straddleShape.expectedC nonzeroA nonzeroB 1 0 0 = MemCell.of .fp16 (some (128 : ℝ)) := by
    unfold GlobalShape.expectedC
    simpa [straddleShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsumGood
  rw [hexp128] at hneExp
  exact ⟨hrace, hnotDRF, hnotSafe, ⟨sb, fb, hrb, hcb, hneExp⟩, hnotEqSeq, hnotEqOv⟩

#axiomsClean example4x2_equiv_seq
#axiomsClean example1x2_straddle_equiv_seq
#axiomsClean example4x2_noWait_not_equiv
#axiomsClean example1x2_straddle_noWait_not_equiv
#print_trust_assumptions example4x2_equiv_seq
#print_trust_assumptions example1x2_straddle_equiv_seq
#print_trust_assumptions example4x2_noWait_not_equiv
#print_trust_assumptions example1x2_straddle_noWait_not_equiv

end Examples

end
end VeriTile.Bench.Equiv.AgGemmOverlap
