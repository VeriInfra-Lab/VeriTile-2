import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1468), part 4f: concrete multi-warp/multi-iter witness and must-fail negative controls

1. **`instance_twoWarp_twoIter` (concrete multi-warp, multi-iteration witness, all 15 `SourceDType`s):**
   `numWarps = 2` (64 lanes), `M = 7`, `N = 10` (`nsplits = 70`, `totalTiles = 3`, `numIters = 2`),
   `x j = j % 3 + 1`, under `exactScanOracle` (`ScanOraclePremiseI32`). Exercises Phase-1 partial
   sums across both warps, Phase-2 warp-0 scan + cross-iteration carry (`i = 1 > 0`), and Phase-3
   carry-add (`wtid = 1, 2 > 0`). Proves `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
   `ImplementsAll`, and concrete `locAddr` values across all 3 tiles and both iterations.
2. **`wrong_oracle_breaks_compiled_scan` (must-fail negative control 1 — non-A16 oracle):**
   Executes the EXACT compiled `scanLanesLaunch` (`numWarps = 1`, 32 lanes, `nsplits = 2`,
   splits `[1, 1]`) with `zeroShflOracle` (`shuffle = 0`, violating A16 clause 2). Exhibits a
   completing `Run` whose final table has `locAddr 1 = 0 ≠ 1`, refuting `ImplementsAll` and
   `Route.ScanGap`.
3. **`missing_barrier_breaks_scan` (must-fail negative control 2 — missing `__syncthreads()`):**
   Drops Barrier 1 (`mkSyncSite (s + 11)`, D2:75) from the compiled loop body (`noBarrierScanLaunch`)
   on `numWarps = 3` (96 lanes), `nsplits = 65` (`totalTiles = 3`, `numIters = 1`, splits `1`),
   under a genuinely A16-faithful oracle (`noBarOracle`) on the actual runtime values. Exhibits a
   completing 96-lane `Run` where Warp 0 enters Phase 2 before Warp 1 stores `partial_sum_ptr[1]`,
   reading stale `0` and producing `locAddr 64 = 32 ≠ 64`, refuting `ImplementsAll`! -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanWitnesses
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
open VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExec
open VeriTile.Bench.AllToAllVdev2DOffset.ScanIter
open VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open scoped BigOperators

open private
  prepareLocal
  from VeriTile.Staging.Dist.TritonDistProgram

open private
  visitWork visitNodes visitNode visitSite visitIterations
  lowerSite lowerExtra lowerWarpPremise
  Prefix.run stepPrefixCode stepPrefixStmt iterationBindings intBindings
  natReg intReg writeCode noAtomicStmt Advance Advance.more Advance.cut startsWith_iff_append
  from VeriTile.Dist.Frontend.TritonDist.Segments

open private DistState.project from VeriTile.Dist.State

private theorem sw_lit {s p : String} (suf : String) (hp : p ≠ "") (h : s = p ++ suf) :
    s.startsWith p = Bool.true :=
  string_startsWith_of_eq_append hp h

private theorem siteReg_ne_helper (id k : Nat) (suf : String) :
    siteReg id suf ≠ helper k := by
  intro heq
  have h1 : (siteReg id suf).startsWith "__triton_dist_site" = Bool.true :=
    (startsWith_iff_append _ _ (by decide)).mpr ⟨toString id ++ suf, by simp [siteReg, String.append_assoc]⟩
  have h2 : (helper k).startsWith "vt_helper_" = Bool.true :=
    (startsWith_iff_append _ _ (by decide)).mpr ⟨toString k, rfl⟩
  rw [heq] at h1
  obtain ⟨s1, hs1⟩ := (startsWith_iff_append _ _ (by decide)).mp h1
  obtain ⟨s2, hs2⟩ := (startsWith_iff_append _ _ (by decide)).mp h2
  have := congrArg String.toList (hs1.symm.trans hs2)
  simp [String.toList_append] at this

private theorem ctrl_startsWith_ne_helper {c pre : String}
    (hpre : pre.startsWith "__triton_dist_control_" = Bool.true)
    (hc : c.startsWith pre = Bool.true) (k : Nat) : c ≠ helper k := by
  intro heq
  subst heq
  have hne : pre ≠ "" := fun h => by
    subst h
    obtain ⟨s, hs⟩ := (startsWith_iff_append _ _ (by decide)).mp hpre
    have := congrArg String.toList hs
    simp [String.toList_append] at this
  obtain ⟨p1, hp1⟩ := (startsWith_iff_append _ _ (by decide)).mp hpre
  obtain ⟨s1, hs1⟩ := (startsWith_iff_append _ _ hne).mp hc
  have h2 : (helper k).startsWith "vt_helper_" = Bool.true :=
    (startsWith_iff_append _ _ (by decide)).mpr ⟨toString k, rfl⟩
  obtain ⟨s2, hs2⟩ := (startsWith_iff_append _ _ (by decide)).mp h2
  rw [hp1, String.append_assoc] at hs1
  have := congrArg String.toList (hs1.symm.trans hs2)
  simp [String.toList_append] at this

private theorem proc_ne_helper {r : String}
    (hr : r.startsWith "vt_dist_proc_" = Bool.true ∨ r = "out_splits") (k : Nat) :
    r ≠ helper k := by
  intro heq
  subst heq
  have h2 : (helper k).startsWith "vt_helper_" = Bool.true :=
    (startsWith_iff_append _ _ (by decide)).mpr ⟨toString k, rfl⟩
  obtain ⟨s2, hs2⟩ := (startsWith_iff_append _ _ (by decide)).mp h2
  rcases hr with h | h
  · obtain ⟨s1, hs1⟩ := (startsWith_iff_append _ _ (by decide)).mp h
    have := congrArg String.toList (hs1.symm.trans hs2)
    simp [String.toList_append] at this
  · have := congrArg String.toList (h.symm.trans hs2)
    simp [String.toList_append] at this

private theorem proc_ne_siteReg {r : String}
    (hr : r.startsWith "vt_dist_proc_" = Bool.true ∨ r = "out_splits") (id : Nat) (suf : String) :
    r ≠ siteReg id suf := by
  intro heq
  subst heq
  have h2 : (siteReg id suf).startsWith "__triton_dist_site" = Bool.true :=
    (startsWith_iff_append _ _ (by decide)).mpr ⟨toString id ++ suf, by simp [siteReg, String.append_assoc]⟩
  obtain ⟨s2, hs2⟩ := (startsWith_iff_append _ _ (by decide)).mp h2
  rcases hr with h | h
  · obtain ⟨s1, hs1⟩ := (startsWith_iff_append _ _ (by decide)).mp h
    have := congrArg String.toList (hs1.symm.trans hs2)
    simp [String.toList_append] at this
  · have := congrArg String.toList (h.symm.trans hs2)
    simp [String.toList_append] at this

private theorem proc_not_startsWith_ctrl {r pre : String}
    (hr : r.startsWith "vt_dist_proc_" = Bool.true ∨ r = "out_splits")
    (hpre : pre.startsWith "__triton_dist_control_" = Bool.true) :
    ¬ r.startsWith pre = Bool.true := by
  intro hc
  have hne : pre ≠ "" := fun h => by
    subst h
    obtain ⟨s, hs⟩ := (startsWith_iff_append _ _ (by decide)).mp hpre
    have := congrArg String.toList hs
    simp [String.toList_append] at this
  obtain ⟨p1, hp1⟩ := (startsWith_iff_append _ _ (by decide)).mp hpre
  obtain ⟨s2, hs2⟩ := (startsWith_iff_append _ _ hne).mp hc
  rw [hp1, String.append_assoc] at hs2
  rcases hr with h | h
  · obtain ⟨s1, hs1⟩ := (startsWith_iff_append _ _ (by decide)).mp h
    have := congrArg String.toList (hs1.symm.trans hs2)
    simp [String.toList_append] at this
  · have := congrArg String.toList (h.symm.trans hs2)
    simp [String.toList_append] at this

private theorem siteReg_ne_suf {id : Nat} {a b : String} (h : a ≠ b) :
    siteReg id a ≠ siteReg id b := by
  intro heq
  unfold siteReg at heq
  exact h ((String.append_right_inj _).mp heq)

/-! ## Concrete initial state builder for any `ScanConfig` -/

/-- Build a concrete `DistState` satisfying `ScanInitState cfg x` with `0` in `psum`/`loc`
and `x j` in `outsAddr j`. -/
def mkScanInitState (cfg : ScanConfig) (x : Nat → Nat) : DistState where
  numRanks := cfg.numRanks
  cell p :=
    if p.space = .global cfg.cta.rank ∧ p.region = cfg.outs then
      .of .int (x p.offset : Int)
    else
      .of .int 0
  context _ :=
    let base : BlockState := default
    let s1 := base.setReg "M" .nat [] (Tile.scalar cfg.M)
    let s2 := s1.setReg "N" .nat [] (Tile.scalar cfg.N)
    let s3 := s2.setReg "out_splits" .ptr [] (Tile.scalar (cfg.outs, 0))
    ⟨s3.regs, s3.undef, s3.numPids⟩

theorem mkScanInitState_valid (cfg : ScanConfig) (x : Nat → Nat) :
    ScanInitState cfg x (mkScanInitState cfg x) where
  numRanks := rfl
  laneRegs := by
    intro t _
    refine ⟨?_, ?_, ?_⟩ <;>
      simp [mkScanInitState, DistState.view_eq_subView, DistState.subView, Agent.cta?, DistState.project, BlockState.setReg]
  outsInit := by
    intro j _; simp [mkScanInitState, ScanConfig.outsAddr]

private theorem isGlobal_outs : IsGlobalRegionName "out_splits" := fun _ _ _ => rfl
private theorem isGlobal_loc : IsGlobalRegionName "local_split_offset" := fun _ _ _ => rfl
private theorem isGlobal_psum : IsGlobalRegionName "partial_sum_ptr" := fun _ _ _ => rfl

private theorem cursor_prepare_of_strip_cut {cfg : ScanConfig} {oracle : WarpPremiseOracle} {t : Nat}
    {pc : Cursor} {s entered : BlockState} {wk : List Work} {ev : Prefix} {grp : SiteGroup} {rest₂ : Cursor}
    (ht : t < cfg.threadCount)
    (hstrip : stripEmptyCodes pc.work = wk)
    (hent : pc.enter s = some entered)
    (hvw : visitWork (cfg.laneArgs oracle t) wk ⟨entered, []⟩ { pc with work := [], returned := none } =
      some ⟨ev, some (grp, rest₂)⟩) :
    ∃ rest₁,
      pc.prepare (cfg.laneArgs oracle t) s = some ⟨ev, some (grp, rest₁)⟩ ∧
      stripEmptyCodes rest₁.work = stripEmptyCodes rest₂.work ∧
      { rest₁ with work := [] } = { rest₂ with work := [] } := by
  have h1 := (visitWork_of_strip (args := cfg.laneArgs oracle t) (ws₁ := pc.work) (ws₂ := wk)
    (ev := ⟨entered, []⟩) (pc := { pc with work := [], returned := none })
    (by rw [hstrip, ← hstrip, stripEmptyCodes_idem])).2 ev grp rest₂ hvw
  obtain ⟨rest₁, hvw₁, hwk, hfields⟩ := h1
  have hprep : pc.prepare (cfg.laneArgs oracle t) s = some ⟨ev, some (grp, rest₁)⟩ := by
    unfold Cursor.prepare
    simp only [ScanConfig.laneArgs, Agent.cta?, Agent.rankOf, ht, cfg.rankLt,
      decide_true, Bool.and_true, Bool.or_true, guard_true, hent, Option.bind_some]
    exact hvw₁
  exact ⟨rest₁, hprep, hwk, hfields⟩

private theorem cursor_resume_strip_congr {r₁ r₂ : Cursor}
    (hw : stripEmptyCodes r₁.work = stripEmptyCodes r₂.work)
    (hf : { r₁ with work := [] } = { r₂ with work := [] })
    (grp : SiteGroup) (vs : List (Option MemCell)) :
    stripEmptyCodes (r₁.resume grp vs).work = stripEmptyCodes (r₂.resume grp vs).work ∧
    { r₁.resume grp vs with work := [] } = { r₂.resume grp vs with work := [] } ∧
    (r₂.resume grp vs = r₂.resume grp [] → r₁.resume grp vs = r₁.resume grp []) := by
  cases r₁; cases r₂
  simp only [Frontend.TritonDist.Cursor.mk.injEq] at hf
  rcases hf with ⟨_, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  dsimp only [Cursor.resume] at hw ⊢
  cases hgl : grp.readLane with
  | none => simp [hgl, hw]
  | some r =>
    simp only [hgl]
    cases vs with
    | nil => simp [hw]
    | cons v tl =>
      cases tl with
      | cons _ _ => simp [hw]
      | nil =>
        cases v with
        | none => simp [hw]
        | some value =>
          dsimp only
          split
          · split <;> (refine ⟨hw, rfl, fun h => ?_⟩; simp only [Frontend.TritonDist.Cursor.mk.injEq] at h ⊢; exact h)
          · simp [hw]

private theorem cursor_prepare_of_strip_fin {cfg : ScanConfig} {oracle : WarpPremiseOracle} {t : Nat}
    {pc : Cursor} {s entered : BlockState} {wk : List Work} {ev : Prefix}
    (ht : t < cfg.threadCount)
    (hstrip : stripEmptyCodes pc.work = wk)
    (hent : pc.enter s = some entered)
    (hvw : visitWork (cfg.laneArgs oracle t) wk ⟨entered, []⟩ { pc with work := [], returned := none } =
      some ⟨ev, none⟩) :
    pc.prepare (cfg.laneArgs oracle t) s = some ⟨ev, none⟩ := by
  have h1 := (visitWork_of_strip (args := cfg.laneArgs oracle t) (ws₁ := pc.work) (ws₂ := wk)
    (ev := ⟨entered, []⟩) (pc := { pc with work := [], returned := none })
    (by rw [hstrip, ← hstrip, stripEmptyCodes_idem])).1 ev hvw
  unfold Cursor.prepare
  simp only [ScanConfig.laneArgs, Agent.cta?, Agent.rankOf, ht, cfg.rankLt,
    decide_true, Bool.and_true, Bool.or_true, guard_true, hent, Option.bind_some]
  exact h1

/-! ## 1. Concrete 2-warp (64-lane), 2-iteration witness (`numWarps = 2`, `nsplits = 70`) -/

/-- Concrete 2-warp, 2-iteration `ScanConfig` built directly via `ScanConfig.ofV1` for ANY of
the 15 `SourceDType`s: `numWarps = 2` (64 lanes), `M = 7`, `N = 10` (`nsplits = 70`,
`totalTiles = 3`, `numIters = 2`). -/
def cfgTwoWarp (payloadType : SourceDType) : ScanConfig :=
  ScanConfig.ofV1 ⟨0, [0]⟩ 1 (by decide) rfl payloadType
    "prof" "in_splits" "out_splits" "local_split_offset" "partial_sum_ptr" "sig" "recv" "send"
    isGlobal_outs
    isGlobal_loc
    isGlobal_psum
    (by decide) (by decide) (by decide)
    1 2 (by decide) (by decide) (by decide) 7 10 Bool.true

/-- Non-trivial split counts cycling `1, 2, 3, 1, 2, 3, ...` (`Route.exclScan x 70 = 139`). -/
def splitsTwoWarp (j : Nat) : Nat := j % 3 + 1

/-- Standard cell-write implementation on `DistState.putCell` for concrete D2 scan witnesses. -/
def scanCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

private theorem splitsTwoWarp_exclScan_70 : Route.exclScan splitsTwoWarp 70 = 139 := by decide

/-- **Concrete 2-warp (64-lane), 2-iteration witness (all 15 `SourceDType`s).**
Executes the compiled V1 flat scan (`v1CompiledScanNodes`) across 64 lanes (`numWarps = 2`),
3 tiles, and 2 loop iterations (`iter 0` covers tiles 0 & 1 across warps 0 & 1; `iter 1` covers
tile 2 with Phase-2 carry load `psum[1]` and Phase-3 carry-add) under `exactScanOracle`.
Proves `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, and concrete final
exclusive-scan table values across all 3 tiles and both iterations! -/
theorem instance_twoWarp_twoIter (payloadType : SourceDType) :
    let cfg := cfgTwoWarp payloadType
    let oracle := exactScanOracle Bool.true 70 2 splitsTwoWarp
    let s0 := mkScanInitState cfg splitsTwoWarp
    let launch := scanLanesLaunch cfg oracle .global scanCellWrites
    cfg.threadCount = 64 ∧
    cfg.totalTiles = 3 ∧
    cfg.numIters = 2 ∧
    Safe launch s0 ∧
    CanCompleteFromEveryPrefix launch s0 ∧
    Completes launch s0 ∧
    ImplementsAll launch s0 (fun final =>
      final.mem.cell (cfg.locAddr 0) = .of .int 0 ∧
      final.mem.cell (cfg.locAddr 1) = .of .int 1 ∧
      final.mem.cell (cfg.locAddr 31) = .of .int 61 ∧
      final.mem.cell (cfg.locAddr 32) = .of .int 63 ∧
      final.mem.cell (cfg.locAddr 63) = .of .int 126 ∧
      final.mem.cell (cfg.locAddr 64) = .of .int 127 ∧
      final.mem.cell (cfg.locAddr 69) = .of .int 138) := by
  intro cfg oracle s0 launch
  have hns : cfg.nsplits = 70 := by simp [cfg, cfgTwoWarp, ScanConfig.ofV1, ScanConfig.nsplits]
  have hfit : Route.exclScan splitsTwoWarp cfg.nsplits < 2 ^ 31 := by
    rw [hns, splitsTwoWarp_exclScan_70]; decide
  have hinit := mkScanInitState_valid cfg splitsTwoWarp
  have horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps splitsTwoWarp oracle := by
    rw [hns]; exact exactScanOracle_satisfies Bool.true 70 2 (by decide) splitsTwoWarp
  have himp := scan_implementsAll (reach := .global) (cells := scanCellWrites) hinit hfit horacle
  refine ⟨by simp [cfg, cfgTwoWarp, ScanConfig.ofV1, ScanConfig.threadCount],
    by simp [cfg, cfgTwoWarp, ScanConfig.ofV1, ScanConfig.totalTiles, ScanConfig.nsplits]; decide,
    by simp [cfg, cfgTwoWarp, ScanConfig.ofV1, ScanConfig.numIters, ScanConfig.totalTiles, ScanConfig.nsplits]; decide,
    scan_safe hinit hfit horacle,
    scan_canCompleteFromEveryPrefix hinit hfit horacle,
    scan_completes hinit hfit horacle,
    himp.1, fun sched final hrun hcomp => ?_⟩
  have hall := himp.2 sched final hrun hcomp
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [show Route.exclScan splitsTwoWarp 0 = 0 by decide] using (hall 0 (by omega)).1
  · simpa [show Route.exclScan splitsTwoWarp 1 = 1 by decide] using (hall 1 (by omega)).1
  · simpa [show Route.exclScan splitsTwoWarp 31 = 61 by decide] using (hall 31 (by omega)).1
  · simpa [show Route.exclScan splitsTwoWarp 32 = 63 by decide] using (hall 32 (by omega)).1
  · simpa [show Route.exclScan splitsTwoWarp 63 = 126 by decide] using (hall 63 (by omega)).1
  · simpa [show Route.exclScan splitsTwoWarp 64 = 127 by decide] using (hall 64 (by omega)).1
  · simpa [show Route.exclScan splitsTwoWarp 69 = 138 by decide] using (hall 69 (by omega)).1

/-! ## Shared helpers for concrete negative controls -/

private theorem run_append {P} {l : Launch P} {a b c : Config P} {s1 s2 : Schedule}
    (h1 : Run l a s1 b) (h2 : Run l b s2 c) : Run l a (s1 ++ s2) c := by
  induction h1 with
  | nil => exact h2
  | cons mv _ ih => exact .cons mv (ih h2)

/-- Non-A16 oracle: returns valid `laneId = t % 32` but `0` for every shuffle (violating A16 clause 2). -/
def zeroShflOracle : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun _ _ _ _ => 0

set_option maxHeartbeats 400000 in
/-- Generic `warpPrefixArmNodes` execution under `zeroShflOracle`: because every shuffle returns
`0`, the running sum register `v` stays completely unchanged at `v0` across all taken stages! -/
private theorem visitNodes_warpPrefixArm_zero
    {cfg : ScanConfig} {w : Nat} (hw : w < cfg.numWarps) {l : Fin 32}
    {sBase : Nat} {v lane len ctr res cond : RegName}
    (hdisj : v ≠ lane ∧ v ≠ len ∧ v ≠ ctr ∧ v ≠ res ∧
             lane ≠ len ∧ lane ≠ ctr ∧ lane ≠ res ∧
             len ≠ ctr ∧ len ≠ res ∧ ctr ≠ res)
    (hfresh : ∀ j < 5, ∀ suf,
      siteReg (sBase + j) suf ≠ v ∧ siteReg (sBase + j) suf ≠ lane ∧
      siteReg (sBase + j) suf ≠ len ∧ siteReg (sBase + j) suf ≠ ctr ∧
      siteReg (sBase + j) suf ≠ res)
    (hcondNe : cond ≠ "")
    (hcondFresh : ∀ c : String, c.startsWith cond →
      c ≠ v ∧ c ≠ lane ∧ c ≠ len ∧ c ≠ ctr ∧ c ≠ res)
    {lenVal : Nat} (hlenLe : lenVal ≤ 32) {v0 : Int}
    {ev : Prefix} {pc : Cursor}
    (hv : ev.state.regs .int [] v = some (Tile.scalar v0))
    (hlane : ev.state.regs .nat [] lane = some (Tile.scalar l.val))
    (hlen : ev.state.regs .int [] len = some (Tile.scalar (lenVal : Int)))
    (hctr : ev.state.regs .int [] ctr = some (Tile.scalar (1 : Int)))
    (hguard0 : (1 : Int) < min ((lenVal : Int) * 2) 32) :
    ∃ ev' : Prefix,
      visitNodes (cfg.laneArgs zeroShflOracle (w * 32 + l.val))
        (warpPrefixArmNodes cfg.storage v lane len ctr res cond
          [sBase, sBase + 1, sBase + 2, sBase + 3, sBase + 4]) ev pc =
        some (Advance.more ev' { pc with warpStep := pc.warpStep + warpPrefixStages lenVal }) ∧
      ev'.state.regs .int [] v = some (Tile.scalar v0) ∧
      (∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res →
        (∀ j < 5, ∀ suf, r ≠ siteReg (sBase + j) suf) →
        (¬ r.startsWith cond) →
        ev'.state.regs d sh r = ev.state.regs d sh r) := by
  have ht : w * 32 + l.val < cfg.threadCount := by
    show w * 32 + l.val < cfg.numWarps * 32; have := l.isLt; omega
  have hStage : ∀ (k : Nat) (hk : k < 5) (cName : String)
      (hcStart : (cName ++ "_0_7_condition").startsWith cond = Bool.true)
      (restSites : List Nat) (evK : Prefix) (pcK : Cursor),
      evK.state.regs .int [] v = some (Tile.scalar v0) →
      evK.state.regs .nat [] lane = some (Tile.scalar l.val) →
      evK.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) →
      evK.state.regs .int [] ctr = some (Tile.scalar ((2 ^ k : Nat) : Int)) →
      ∃ evNext : Prefix,
        (visitNodes (cfg.laneArgs zeroShflOracle (w * 32 + l.val))
          ([.code [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 4294967295),
                   .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
                   .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)],
            .site (mkShflUpSite (sBase + k) cfg.storage),
            .code ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                    .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                      [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                    .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
                    (if restSites.isEmpty then [] else [.assign .bool [] (cName ++ "_0_7_condition") (guardOp len ctr)]))])
          evK pcK = some (Advance.more evNext { pcK with warpStep := pcK.warpStep + 1 })) ∧
        evNext.state.regs .int [] v = some (Tile.scalar v0) ∧
        evNext.state.regs .nat [] lane = some (Tile.scalar l.val) ∧
        evNext.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) ∧
        evNext.state.regs .int [] ctr = some (Tile.scalar ((2 ^ (k + 1) : Nat) : Int)) ∧
        (restSites.isEmpty = Bool.false →
          evNext.state.regs .bool [] (cName ++ "_0_7_condition") =
            some (Tile.scalar (decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32)))) ∧
        (∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res →
          (∀ suf, r ≠ siteReg (sBase + k) suf) →
          r ≠ cName ++ "_0_7_condition" →
          evNext.state.regs d sh r = evK.state.regs d sh r) := by
    intro k hk cName hcStart restSites evK pcK hvK hlaneK hlenK hctrK
    have hf := hfresh k hk
    have hcf := hcondFresh _ hcStart
    let sA := (((evK.state.setReg (siteReg (sBase + k) "_arg0") .int [] (Tile.scalar 4294967295)).setReg
        (siteReg (sBase + k) "_arg1") .int [] (Tile.scalar v0)).setReg
        (siteReg (sBase + k) "_arg2") .int [] (Tile.scalar ((2 ^ k : Nat) : Int)))
    have hstepA : stepPrefixCode
        [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 4294967295),
         .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
         .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)] evK.state = some sA := by
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, Ne.symm (hf "_arg0").1, hvK]; rfl)]
      rw [stepPrefixCode_assign (by
        simp [evalOp, BlockState.setReg, Ne.symm (hf "_arg1").2.2.2.1, Ne.symm (hf "_arg0").2.2.2.1, hctrK]; rfl)]
      rfl
    have hrunA : Prefix.run evK _ = some ⟨sA, _⟩ := prefixRun_eq rfl hstepA
    have hls := lowerSite_shflUp (cfg := cfg) (oracle := zeroShflOracle) ht (pc := pcK) (state := sA)
      (id := sBase + k) (st := cfg.storage)
      (by simp [sA, BlockState.setReg, siteReg_ne_suf (by decide : "_arg0" ≠ "_arg2"),
        siteReg_ne_suf (by decide : "_arg0" ≠ "_arg1")]; rfl)
      (by simp [sA, BlockState.setReg, siteReg_ne_suf (by decide : "_arg1" ≠ "_arg2")]; rfl)
      (by simp [sA, BlockState.setReg]; rfl)
    let sB := sA.setReg (siteReg (sBase + k) "_result") .int [] (Tile.scalar (0 : Int))
    let sC := sB.setReg res .int [] (Tile.scalar (0 : Int))
    let condGe : Bool := decide ((l.val : Int) ≥ ((2 ^ k : Nat) : Int))
    let sD := if condGe then sC.setReg v .int [] (Tile.scalar v0) else sC
    let sE := sD.setReg ctr .int [] (Tile.scalar ((2 ^ (k + 1) : Nat) : Int))
    have hpow : ((2 ^ k : Nat) : Int) * 2 = ((2 ^ (k + 1) : Nat) : Int) := by
      rw [Nat.pow_succ]; push_cast; rfl
    have hstepRest : stepPrefixCode
        [.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
         .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
           [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
         .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] sB = some sE := by
      rw [stepPrefixCode_assign (by simp [evalOp, sB, BlockState.setReg]; rfl)]
      have hgeEv : evalOp (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr)) sC =
          some (Tile.scalar condGe) := by
        simp [evalOp, sC, sB, sA, BlockState.setReg,
          hdisj.2.2.2.2.2.2.1, hdisj.2.2.2.2.2.2.2.2.2,
          Ne.symm (hf "_result").2.1, Ne.symm (hf "_arg2").2.1, Ne.symm (hf "_arg1").2.1, Ne.symm (hf "_arg0").2.1,
          Ne.symm (hf "_result").2.2.2.1, Ne.symm (hf "_arg2").2.2.2.1, Ne.symm (hf "_arg1").2.2.2.1, Ne.symm (hf "_arg0").2.2.2.1,
          hlaneK, hctrK, Tile.bop, ComparableDType.ge, -Tile.scalar_eta, Tile.scalar, condGe]; rfl
      rw [stepPrefixCode_ifThen_assign hgeEv]
      have haddEv : evalOp (.add .int .nil (.ref .int [] v) (.ref .int [] res)) sC = some (Tile.scalar v0) := by
        simp [evalOp, sC, sB, sA, BlockState.setReg, hdisj.2.2.2.1,
          Ne.symm (hf "_result").1, Ne.symm (hf "_arg2").1, Ne.symm (hf "_arg1").1, Ne.symm (hf "_arg0").1,
          hvK, Tile.bop, NumericDType.add, -Tile.scalar_eta, Tile.scalar]
      have hctrC : sC.regs .int [] ctr = some (Tile.scalar ((2 ^ k : Nat) : Int)) := by
        simp [sC, sB, sA, BlockState.setReg, hdisj.2.2.2.2.2.2.2.2.2,
          Ne.symm (hf "_result").2.2.2.1, Ne.symm (hf "_arg2").2.2.2.1, Ne.symm (hf "_arg1").2.2.2.1,
          Ne.symm (hf "_arg0").2.2.2.1, hctrK]
      have hpow' : (2 : Int) ^ k * 2 = (2 : Int) ^ (k + 1) := by ring
      cases hcg : condGe
      · simp only [hcg, Bool.false_eq_true, ↓reduceIte]
        rw [stepPrefixCode_assign (by
          simp [evalOp, hctrC, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar, hpow]; rfl)]
        simp [stepPrefixCode, sE, sD, hcg, hpow, hpow']
      · simp only [hcg, ↓reduceIte, haddEv]
        rw [stepPrefixCode_assign (by
          simp [evalOp, BlockState.setReg, Ne.symm hdisj.2.2.1, hctrC, Tile.bop, NumericDType.mul,
            -Tile.scalar_eta, Tile.scalar, hpow]; rfl)]
        simp [stepPrefixCode, sE, sD, hcg, hpow, hpow']
    have hstepApp : ∀ (ss1 ss2 : List Stmt) (x y : BlockState),
        stepPrefixCode ss1 x = some y → stepPrefixCode (ss1 ++ ss2) x = stepPrefixCode ss2 y := by
      intro ss1; induction ss1 with
      | nil => intro ss2 x y h; simp [stepPrefixCode] at h; subst h; rfl
      | cons st rest ih =>
        intro ss2 x y h
        simp only [List.cons_append, stepPrefixCode] at h ⊢
        obtain ⟨z, hz, h⟩ := Option.bind_eq_some_iff.mp h
        simp only [hz, Bind.bind, Option.bind]
        exact ih ss2 z y h
    have hvE : sE.regs .int [] v = some (Tile.scalar v0) := by
      simp only [sE, sD]; split_ifs <;>
        simp [sC, sB, sA, BlockState.setReg, hdisj.2.2.1, hdisj.2.2.2.1,
          Ne.symm (hf "_result").1, Ne.symm (hf "_arg2").1, Ne.symm (hf "_arg1").1, Ne.symm (hf "_arg0").1, hvK]
    have hlaneE : sE.regs .nat [] lane = some (Tile.scalar l.val) := by
      simp only [sE, sD]; split_ifs <;>
        simp [sC, sB, sA, BlockState.setReg, hdisj.2.2.2.2.2.1, Ne.symm hdisj.1, hdisj.2.2.2.2.2.2.1,
          Ne.symm (hf "_result").2.1, Ne.symm (hf "_arg2").2.1, Ne.symm (hf "_arg1").2.1,
          Ne.symm (hf "_arg0").2.1, hlaneK]
    have hlenE : sE.regs .int [] len = some (Tile.scalar (lenVal : Int)) := by
      simp only [sE, sD]; split_ifs <;>
        simp [sC, sB, sA, BlockState.setReg, hdisj.2.2.2.2.2.2.2.1, Ne.symm hdisj.2.1, hdisj.2.2.2.2.2.2.2.2.1,
          Ne.symm (hf "_result").2.2.1, Ne.symm (hf "_arg2").2.2.1, Ne.symm (hf "_arg1").2.2.1,
          Ne.symm (hf "_arg0").2.2.1, hlenK]
    have hpresE : ∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res → (∀ suf, r ≠ siteReg (sBase + k) suf) →
        sE.regs d sh r = evK.state.regs d sh r := by
      intro d sh r hrv hrc hrr hrs
      simp only [sE, sD]; split_ifs <;>
        simp [sC, sB, sA, BlockState.setReg, hrc, hrv, hrr, hrs "_result", hrs "_arg2", hrs "_arg1", hrs "_arg0"]
    cases hrem : restSites.isEmpty
    · let gVal := decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32)
      let sF := sE.setReg (cName ++ "_0_7_condition") .bool [] (Tile.scalar gVal)
      have hstepF : stepPrefixCode
          ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
            .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
              [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
            .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
            [.assign .bool [] (cName ++ "_0_7_condition") (guardOp len ctr)]) sB = some sF := by
        rw [hstepApp _ _ _ sE hstepRest]
        rw [stepPrefixCode_assign (by
          have hctrE : sE.regs .int [] ctr = some (Tile.scalar ((2 ^ (k + 1) : Nat) : Int)) := by
            simp [sE, BlockState.setReg]
          exact evalOp_guardOp hlenE hctrE)]
        rfl
      let codeF : List Stmt :=
        evK.code ++
          [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 0xFFFFFFFF),
           .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
           .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)] ++
          [.assign .int [] (siteReg (sBase + k) "_result") (.constInt 0)] ++
          ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
            .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
              [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
            .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
            [.assign .bool [] (cName ++ "_0_7_condition") (guardOp len ctr)])
      refine ⟨⟨sF, codeF⟩, ?_,
        by simp [sF, BlockState.setReg, Ne.symm hcf.1, hvE],
        by simp [sF, BlockState.setReg, Ne.symm hcf.2.1, hlaneE],
        by simp [sF, BlockState.setReg, Ne.symm hcf.2.2.1, hlenE],
        by simp [sF, BlockState.setReg, Ne.symm hcf.2.2.2.1, sE],
        fun _ => by simp [sF, BlockState.setReg, gVal],
        fun d sh r h1 h2 h3 h4 h5 => by simp [sF, BlockState.setReg, h5, hpresE d sh r h1 h2 h3 h4]⟩
      have hstepZ : stepPrefixCode [.assign .int [] (siteReg (sBase + k) "_result") (.constInt 0)] sA = some sB := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hnaF : noAtomicStmts
          ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
            .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
              [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
            .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
            [.assign .bool [] (cName ++ "_0_7_condition") (guardOp len ctr)]) = Bool.true := rfl
      simp only [hrem, Bool.false_eq_true, ↓reduceIte, visitNodes, visitNode, hrunA, hls, visitSite,
        writeCode, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some]
      simp only [zeroShflOracle, Prefix.run, hnaF, noAtomicStmts, noAtomicStmt, Bool.and_true,
        hstepZ, hstepF,
        Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true]
      rfl
    · let codeE : List Stmt :=
        evK.code ++
          [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 0xFFFFFFFF),
           .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
           .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)] ++
          [.assign .int [] (siteReg (sBase + k) "_result") (.constInt 0)] ++
          [.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
           .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
             [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
           .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]
      refine ⟨⟨sE, codeE⟩, ?_, hvE, hlaneE, hlenE, by simp [sE, BlockState.setReg], (fun h => by cases h),
        fun d sh r h1 h2 h3 h4 _ => hpresE d sh r h1 h2 h3 h4⟩
      have hstepZ : stepPrefixCode [.assign .int [] (siteReg (sBase + k) "_result") (.constInt 0)] sA = some sB := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      simp only [hrem, ↓reduceIte, List.append_nil, visitNodes, visitNode, hrunA, hls, visitSite,
        writeCode, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some]
      simp only [zeroShflOracle, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
        hstepZ, hstepRest,
        Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true]
      rfl
  -- Chain stages 0..4 identically to `visitNodes_warpPrefixArm`:
  have hsw : ∀ suf : String, (cond ++ suf).startsWith cond = Bool.true := fun suf =>
    string_startsWith_of_eq_append hcondNe rfl
  obtain ⟨ev0, hv0v, hv0, hl0, hln0, hc0, hg0, hp0⟩ :=
    hStage 0 (by decide) cond (hsw _) [sBase + 1, sBase + 2, sBase + 3, sBase + 4] ev pc hv hlane hlen hctr
  have hcons3 : ∀ (a b c : Node) (rest : List Node) (evA : Prefix) (pcA : Cursor) (evB : Prefix) (pcB : Cursor),
      visitNodes (cfg.laneArgs zeroShflOracle (w * 32 + l.val)) [a, b, c] evA pcA = some (Advance.more evB pcB) →
      visitNodes (cfg.laneArgs zeroShflOracle (w * 32 + l.val)) (a :: b :: c :: rest) evA pcA =
        visitNodes (cfg.laneArgs zeroShflOracle (w * 32 + l.val)) rest evB pcB := by
    intro a b c rest evA pcA evB pcB h
    simp only [visitNodes] at h ⊢
    obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h; simp only [ha1, Bind.bind, Option.bind]
    cases a1 with | cut _ _ _ => cases h | more p1 k1 =>
    obtain ⟨a2, ha2, h⟩ := Option.bind_eq_some_iff.mp h; simp only [ha2, Bind.bind, Option.bind]
    cases a2 with | cut _ _ _ => cases h | more p2 k2 =>
    obtain ⟨a3, ha3, h⟩ := Option.bind_eq_some_iff.mp h; simp only [ha3, Bind.bind, Option.bind]
    cases a3 with | cut _ _ _ => cases h | more p3 k3 => cases h; rfl
  simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append, Nat.add_zero] at hv0v
  have hst0 : (if (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) = 1 := if_pos hguard0
  by_cases hg1 : (2 : Int) < min ((lenVal : Int) * 2) 32
  · obtain ⟨ev1, hv1v, hv1, hl1, hln1, hc1, hg1c, hp1⟩ :=
      hStage 1 (by decide) (cond ++ "_0_7") (by simp only [String.append_assoc]; exact hsw _)
        [sBase + 2, sBase + 3, sBase + 4] ev0 { pc with warpStep := pc.warpStep + 1 } hv0 hl0 hln0 hc0
    simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append] at hv1v
    by_cases hg2 : (4 : Int) < min ((lenVal : Int) * 2) 32
    · obtain ⟨ev2, hv2v, hv2, hl2, hln2, hc2, hg2c, hp2⟩ :=
        hStage 2 (by decide) ((cond ++ "_0_7") ++ "_0_7") (by simp only [String.append_assoc]; exact hsw _)
          [sBase + 3, sBase + 4] ev1 { pc with warpStep := pc.warpStep + 1 + 1 } hv1 hl1 hln1 hc1
      simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append] at hv2v
      by_cases hg3 : (8 : Int) < min ((lenVal : Int) * 2) 32
      · obtain ⟨ev3, hv3v, hv3, hl3, hln3, hc3, hg3c, hp3⟩ :=
          hStage 3 (by decide) (((cond ++ "_0_7") ++ "_0_7") ++ "_0_7") (by simp only [String.append_assoc]; exact hsw _)
            [sBase + 4] ev2 { pc with warpStep := pc.warpStep + 1 + 1 + 1 } hv2 hl2 hln2 hc2
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append] at hv3v
        by_cases hg4 : (16 : Int) < min ((lenVal : Int) * 2) 32
        · obtain ⟨ev4, hv4v, hv4, _, _, _, _, hp4⟩ :=
            hStage 4 (by decide) ((((cond ++ "_0_7") ++ "_0_7") ++ "_0_7") ++ "_0_7") (by simp only [String.append_assoc]; exact hsw _)
              [] ev3 { pc with warpStep := pc.warpStep + 1 + 1 + 1 + 1 } hv3 hl3 hln3 hc3
          have hst : warpPrefixStages lenVal = 5 := by
            unfold warpPrefixStages; simp [hguard0, hg1, hg2, hg3, hg4]
          refine ⟨ev4, ?_, hv4, fun d sh r h1 h2 h3 h4 h5 => ?_⟩
          · simp only [warpPrefixArmNodes, List.cons_append, List.nil_append]
            rw [hcons3 _ _ _ _ _ _ _ _ hv0v]
            rw [visitNodes, visitNode]; simp only [hg0 rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (0 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg1, ↓reduceIte, Bind.bind, Option.bind]
            rw [hcons3 _ _ _ _ _ _ _ _ hv1v]
            rw [visitNodes, visitNode]; simp only [hg1c rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (1 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg2, ↓reduceIte, Bind.bind, Option.bind]
            rw [hcons3 _ _ _ _ _ _ _ _ hv2v]
            rw [visitNodes, visitNode]; simp only [hg2c rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (2 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg3, ↓reduceIte, Bind.bind, Option.bind]
            rw [hcons3 _ _ _ _ _ _ _ _ hv3v]
            rw [visitNodes, visitNode]; simp only [hg3c rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (3 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg4, ↓reduceIte, Bind.bind, Option.bind]
            have := hv4v; simp only [List.isEmpty_nil, ↓reduceIte, List.append_nil] at this
            rw [this]
            simp only [visitNodes, hst, show pc.warpStep + 1 + 1 + 1 + 1 + 1 = pc.warpStep + 5 by omega]
          · rw [hp4 d sh r h1 h2 h3 (h4 4 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp3 d sh r h1 h2 h3 (h4 3 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp2 d sh r h1 h2 h3 (h4 2 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp1 d sh r h1 h2 h3 (h4 1 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp0 d sh r h1 h2 h3 (h4 0 (by decide)) (fun heq => h5 (by subst heq; exact hsw _))]
        · have hst : warpPrefixStages lenVal = 4 := by
            unfold warpPrefixStages; simp [hguard0, hg1, hg2, hg3, hg4]
          refine ⟨ev3, ?_, hv3, fun d sh r h1 h2 h3 h4 h5 => ?_⟩
          · simp only [warpPrefixArmNodes, List.cons_append, List.nil_append]
            rw [hcons3 _ _ _ _ _ _ _ _ hv0v]
            rw [visitNodes, visitNode]; simp only [hg0 rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (0 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg1, ↓reduceIte, Bind.bind, Option.bind]
            rw [hcons3 _ _ _ _ _ _ _ _ hv1v]
            rw [visitNodes, visitNode]; simp only [hg1c rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (1 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg2, ↓reduceIte, Bind.bind, Option.bind]
            rw [hcons3 _ _ _ _ _ _ _ _ hv2v]
            rw [visitNodes, visitNode]; simp only [hg2c rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (2 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg3, ↓reduceIte, Bind.bind, Option.bind]
            rw [hcons3 _ _ _ _ _ _ _ _ hv3v]
            rw [visitNodes, visitNode]
            simp only [hg3c rfl, -Tile.scalar_eta, Tile.scalar,
              show decide (((2 ^ (3 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.false by simpa using decide_eq_false hg4,
              Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind, visitNodes, hst]
          · rw [hp3 d sh r h1 h2 h3 (h4 3 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp2 d sh r h1 h2 h3 (h4 2 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp1 d sh r h1 h2 h3 (h4 1 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
                hp0 d sh r h1 h2 h3 (h4 0 (by decide)) (fun heq => h5 (by subst heq; exact hsw _))]
      · have hst : warpPrefixStages lenVal = 3 := by
          unfold warpPrefixStages
          have h16 : ¬ ((16 : Int) < min ((lenVal : Int) * 2) 32) := by omega
          simp [hguard0, hg1, hg2, hg3, h16]
        refine ⟨ev2, ?_, hv2, fun d sh r h1 h2 h3 h4 h5 => ?_⟩
        · simp only [warpPrefixArmNodes, List.cons_append, List.nil_append]
          rw [hcons3 _ _ _ _ _ _ _ _ hv0v]
          rw [visitNodes, visitNode]; simp only [hg0 rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (0 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg1, ↓reduceIte, Bind.bind, Option.bind]
          rw [hcons3 _ _ _ _ _ _ _ _ hv1v]
          rw [visitNodes, visitNode]; simp only [hg1c rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (1 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg2, ↓reduceIte, Bind.bind, Option.bind]
          rw [hcons3 _ _ _ _ _ _ _ _ hv2v]
          rw [visitNodes, visitNode]
          simp only [hg2c rfl, -Tile.scalar_eta, Tile.scalar,
            show decide (((2 ^ (2 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.false by simpa using decide_eq_false hg3,
            Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind, visitNodes, hst]
        · rw [hp2 d sh r h1 h2 h3 (h4 2 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
              hp1 d sh r h1 h2 h3 (h4 1 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
              hp0 d sh r h1 h2 h3 (h4 0 (by decide)) (fun heq => h5 (by subst heq; exact hsw _))]
    · have hst : warpPrefixStages lenVal = 2 := by
        unfold warpPrefixStages
        have h8 : ¬ ((8 : Int) < min ((lenVal : Int) * 2) 32) := by omega
        have h16 : ¬ ((16 : Int) < min ((lenVal : Int) * 2) 32) := by omega
        simp [hguard0, hg1, hg2, h8, h16]
      refine ⟨ev1, ?_, hv1, fun d sh r h1 h2 h3 h4 h5 => ?_⟩
      · simp only [warpPrefixArmNodes, List.cons_append, List.nil_append]
        rw [hcons3 _ _ _ _ _ _ _ _ hv0v]
        rw [visitNodes, visitNode]; simp only [hg0 rfl, -Tile.scalar_eta, Tile.scalar, show decide (((2 ^ (0 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.true by simpa using decide_eq_true hg1, ↓reduceIte, Bind.bind, Option.bind]
        rw [hcons3 _ _ _ _ _ _ _ _ hv1v]
        rw [visitNodes, visitNode]
        simp only [hg1c rfl, -Tile.scalar_eta, Tile.scalar,
          show decide (((2 ^ (1 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.false by simpa using decide_eq_false hg2,
          Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind, visitNodes, hst]
      · rw [hp1 d sh r h1 h2 h3 (h4 1 (by decide)) (fun heq => h5 (by subst heq; simp only [String.append_assoc]; exact hsw _)),
            hp0 d sh r h1 h2 h3 (h4 0 (by decide)) (fun heq => h5 (by subst heq; exact hsw _))]
  · have hst : warpPrefixStages lenVal = 1 := by
      unfold warpPrefixStages
      have h4 : ¬ ((4 : Int) < min ((lenVal : Int) * 2) 32) := by omega
      have h8 : ¬ ((8 : Int) < min ((lenVal : Int) * 2) 32) := by omega
      have h16 : ¬ ((16 : Int) < min ((lenVal : Int) * 2) 32) := by omega
      simp [hguard0, hg1, h4, h8, h16]
    refine ⟨ev0, ?_, hv0, fun d sh r h1 h2 h3 h4 h5 => ?_⟩
    · simp only [warpPrefixArmNodes, List.cons_append, List.nil_append]
      rw [hcons3 _ _ _ _ _ _ _ _ hv0v]
      rw [visitNodes, visitNode]
      simp only [hg0 rfl, -Tile.scalar_eta, Tile.scalar,
        show decide (((2 ^ (0 + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32) = Bool.false by simpa using decide_eq_false hg1,
        Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind, visitNodes, hst]
    · exact hp0 d sh r h1 h2 h3 (h4 0 (by decide)) (fun heq => h5 (by subst heq; exact hsw _))

/-! ## 2. Negative control 1: non-A16 oracle on the exact compiled `scanLanesLaunch` -/

/-- Minimal 1-warp (32-lane) `ScanConfig` with `M = 2, N = 1` (`nsplits = 2`, `totalTiles = 1`,
`numIters = 1`) for the non-A16 oracle negative control. -/
def cfgOneWarpTwoSplits : ScanConfig :=
  ScanConfig.ofV1 ⟨0, [0]⟩ 1 (by decide) rfl .bf16
    "prof" "in_splits" "out_splits" "local_split_offset" "partial_sum_ptr" "sig" "recv" "send"
    isGlobal_outs
    isGlobal_loc
    isGlobal_psum
    (by decide) (by decide) (by decide)
    1 1 (by decide) (by decide) (by decide) 2 1 Bool.true

/-- Notice: `zeroShflOracle` on `cfgOneWarpTwoSplits` with input splits `[1, 1]` produces the
EXACT SAME shuffle outputs as `exactScanOracle` on input splits `[0, 1]`? No, on `[1, 1]` lane 0
has `val = 1`, lane 1 has `val = 1`, and BOTH lanes keep `val = 1` (`prefix_target = 0`)!
We execute the exact compiled `scanLanesLaunch cfgOneWarpTwoSplits zeroShflOracle` directly to
completion, proving `final.mem.cell (locAddr 1) = .of .int 0 ≠ .of .int 1`! -/
private def zeroExpectedRet (ph : LanePhase) : Option (ResultRegister × List (Nat × MemCell)) :=
  match ph with
  | .afterP1Load 0 => some (⟨siteReg 35 "_result", .int, []⟩, [(0, .of .int 1)])
  | .afterP2Load 0 => some (⟨siteReg 43 "_result", .int, []⟩, [(0, .of .int 1)])
  | _ => none

private def zeroCutSpec (t : Nat) (ph : LanePhase) : LaneCut :=
  match ph with
  | .beforePrelude =>
    if t < 2 then .emit (loadSiteGroup 35 (cfgOneWarpTwoSplits.outsAddr t)) (.afterP1Load 0) (some (cfgOneWarpTwoSplits.outsAddr t, 1))
    else .emit (syncArrGroup cfgOneWarpTwoSplits) (.beforeB1Wait 0) none
  | .afterP1Load 0 =>
    if t = 1 then .emit (storeSiteGroup 41 (cfgOneWarpTwoSplits.psumAddr 0) 1) (.afterP1Store 0) none
    else .emit (syncArrGroup cfgOneWarpTwoSplits) (.beforeB1Wait 0) none
  | .afterP1Store 0 => .emit (syncArrGroup cfgOneWarpTwoSplits) (.beforeB1Wait 0) none
  | .beforeB1Wait 0 => .emit (syncWaitGroup cfgOneWarpTwoSplits 1) (.afterB1Wait 0) none
  | .afterB1Wait 0 =>
    if t = 0 then .emit (loadSiteGroup 43 (cfgOneWarpTwoSplits.psumAddr 0)) (.afterP2Load 0) (some (cfgOneWarpTwoSplits.psumAddr 0, 1))
    else .emit (syncArrGroup cfgOneWarpTwoSplits) (.beforeB2Wait 0) none
  | .afterP2Load 0 => .emit (storeSiteGroup 50 (cfgOneWarpTwoSplits.psumAddr 0) 1) (.afterP2Store 0) none
  | .afterP2Store 0 => .emit (syncArrGroup cfgOneWarpTwoSplits) (.beforeB2Wait 0) none
  | .beforeB2Wait 0 => .emit (syncWaitGroup cfgOneWarpTwoSplits 2) (.afterB2Wait 0) none
  | .afterB2Wait 0 =>
    if t < 2 then .emit (storeSiteGroup 53 (cfgOneWarpTwoSplits.locAddr t) 0) (.afterP3Store 0) none
    else .finish
  | .afterP3Store 0 => .finish
  | _ => .finish

set_option maxHeartbeats 1200000 in
private theorem zeroOracle_lane_prepare {t : Nat} (ht : t < 32) {ph : LanePhase} {pc : Cursor} {s : BlockState}
    (hwork : stripEmptyCodes pc.work = phaseWork cfgOneWarpTwoSplits ph)
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = ph.arrivals)
    (hret : pc.returned = zeroExpectedRet ph)
    (hregs :
      match ph with
      | .beforePrelude => LaneInitRegs cfgOneWarpTwoSplits s
      | .afterP1Load 0 => t < 2 ∧ IterRegs cfgOneWarpTwoSplits t 0 s
      | .afterP1Store 0 => t = 1 ∧ IterRegs cfgOneWarpTwoSplits t 0 s ∧
          s.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
      | .beforeB1Wait 0 | .afterB1Wait 0 => IterRegs cfgOneWarpTwoSplits t 0 s ∧
          (t < 2 → s.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
      | .afterP2Load 0 => t = 0 ∧ IterRegs cfgOneWarpTwoSplits t 0 s ∧
          s.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (1 : Int)) ∧
          s.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
      | .afterP2Store 0 | .beforeB2Wait 0 | .afterB2Wait 0 => IterRegs cfgOneWarpTwoSplits t 0 s ∧
          (t < 2 → s.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
      | .afterP3Store 0 => BaseRegs cfgOneWarpTwoSplits t s
      | _ => False) :
    ∃ cut : CutResult,
      pc.prepare (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) s = some cut ∧
      match zeroCutSpec t ph with
      | .finish => cut.next = none
      | .emit grp nextPh ls? =>
        ∃ rest : Cursor, cut.next = some (grp, rest) ∧
          let kCur := match ls? with | none => rest.resume grp [] | some (_, v) => rest.resume grp [some (.of .int v)]
          (∀ vs, ls? = none → rest.resume grp vs = kCur) ∧
          stripEmptyCodes kCur.work = phaseWork cfgOneWarpTwoSplits nextPh ∧
          kCur.wholeSimt = Bool.true ∧ kCur.invalid = Bool.false ∧
          kCur.readLanes = [] ∧ kCur.ctaPhase = nextPh.arrivals ∧
          kCur.returned = zeroExpectedRet nextPh ∧
          (match nextPh with
           | .beforePrelude => LaneInitRegs cfgOneWarpTwoSplits cut.evaluated.state
           | .afterP1Load 0 => t < 2 ∧ IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state
           | .afterP1Store 0 => t = 1 ∧ IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
               cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
           | .beforeB1Wait 0 | .afterB1Wait 0 => IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
               (t < 2 → cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
           | .afterP2Load 0 => t = 0 ∧ IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
               cut.evaluated.state.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (1 : Int)) ∧
               cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
           | .afterP2Store 0 | .beforeB2Wait 0 | .afterB2Wait 0 => IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
               (t < 2 → cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
           | .afterP3Store 0 => BaseRegs cfgOneWarpTwoSplits t cut.evaluated.state
           | _ => False) := by
  -- Prove first for a cursor with exact `pc'.work = phaseWork cfgOneWarpTwoSplits ph`, then transport via `visitWork_of_strip`!
  suffices hstripped : ∀ pc' : Cursor,
      pc'.work = phaseWork cfgOneWarpTwoSplits ph →
      pc'.wholeSimt = Bool.true → pc'.invalid = Bool.false →
      pc'.readLanes = [] → pc'.ctaPhase = ph.arrivals →
      pc'.returned = zeroExpectedRet ph →
      ∃ cut : CutResult,
        pc'.prepare (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) s = some cut ∧
        match zeroCutSpec t ph with
        | .finish => cut.next = none
        | .emit grp nextPh ls? =>
          ∃ rest : Cursor, cut.next = some (grp, rest) ∧
            let kCur := match ls? with | none => rest.resume grp [] | some (_, v) => rest.resume grp [some (.of .int v)]
            (∀ vs, ls? = none → rest.resume grp vs = kCur) ∧
            stripEmptyCodes kCur.work = phaseWork cfgOneWarpTwoSplits nextPh ∧
            kCur.wholeSimt = Bool.true ∧ kCur.invalid = Bool.false ∧
            kCur.readLanes = [] ∧ kCur.ctaPhase = nextPh.arrivals ∧
            kCur.returned = zeroExpectedRet nextPh ∧
            (match nextPh with
             | .beforePrelude => LaneInitRegs cfgOneWarpTwoSplits cut.evaluated.state
             | .afterP1Load 0 => t < 2 ∧ IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state
             | .afterP1Store 0 => t = 1 ∧ IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
                 cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
             | .beforeB1Wait 0 | .afterB1Wait 0 => IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
                 (t < 2 → cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
             | .afterP2Load 0 => t = 0 ∧ IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
                 cut.evaluated.state.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (1 : Int)) ∧
                 cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
             | .afterP2Store 0 | .beforeB2Wait 0 | .afterB2Wait 0 => IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
                 (t < 2 → cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
             | .afterP3Store 0 => BaseRegs cfgOneWarpTwoSplits t cut.evaluated.state
             | _ => False) by
    obtain ⟨cut₂, hprep₂, hpost₂⟩ := hstripped { pc with work := phaseWork cfgOneWarpTwoSplits ph } rfl hws hinv hrl hcta hret
    unfold Cursor.prepare at hprep₂
    obtain ⟨_, hguard, hprep₂'⟩ := Option.bind_eq_some_iff.mp hprep₂
    obtain ⟨entered, hent, hvw₂⟩ := Option.bind_eq_some_iff.mp hprep₂'
    have hent' : pc.enter s = some entered := by
      unfold Cursor.enter at hent ⊢; simpa using hent
    dsimp only at hvw₂
    have htTc : t < cfgOneWarpTwoSplits.threadCount := by show t < 1 * 32; omega
    cases hcn : cut₂.next with
    | none =>
      have hvw₂' : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits ph)
          ⟨entered, []⟩ { pc with work := [], returned := none } = some ⟨cut₂.evaluated, none⟩ := by
        cases cut₂; simp only at hcn; subst hcn; exact hvw₂
      have hprep₁ := cursor_prepare_of_strip_fin htTc hwork hent' hvw₂'
      refine ⟨⟨cut₂.evaluated, none⟩, hprep₁, ?_⟩
      cases cut₂; simp only at hcn; subst hcn; exact hpost₂
    | some pair =>
      obtain ⟨grp, rest₂⟩ := pair
      have hvw₂' : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits ph)
          ⟨entered, []⟩ { pc with work := [], returned := none } = some ⟨cut₂.evaluated, some (grp, rest₂)⟩ := by
        cases cut₂; simp only at hcn; subst hcn; exact hvw₂
      obtain ⟨rest₁, hprep₁, hwk₁, hfields₁⟩ := cursor_prepare_of_strip_cut htTc hwork hent' hvw₂'
      refine ⟨⟨cut₂.evaluated, some (grp, rest₁)⟩, hprep₁, ?_⟩
      cases hsp : zeroCutSpec t ph with
      | finish => rw [hsp] at hpost₂; rw [hcn] at hpost₂; cases hpost₂
      | emit grpS nextPh ls? =>
        rw [hsp] at hpost₂
        obtain ⟨rest₂', hcn', hresAll, hwk', hws', hinv', hrl', hcta', hret', hregs'⟩ := hpost₂
        rw [hcn] at hcn'; simp only [Option.some.injEq, Prod.mk.injEq] at hcn'
        obtain ⟨rfl, rfl⟩ := hcn'
        refine ⟨rest₁, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hregs'⟩
        · intro vs hlsNone; subst hlsNone
          exact (cursor_resume_strip_congr hwk₁ hfields₁ grp vs).2.2 (hresAll vs rfl)
        · cases ls? with
          | none => rw [(cursor_resume_strip_congr hwk₁ hfields₁ grp []).1]; exact hwk'
          | some lv => rw [(cursor_resume_strip_congr hwk₁ hfields₁ grp [some (.of .int lv.2)]).1]; exact hwk'
        · cases ls? with
          | none => rw [congrArg Frontend.TritonDist.Cursor.wholeSimt (cursor_resume_strip_congr hwk₁ hfields₁ grp []).2.1]; exact hws'
          | some lv => rw [congrArg Frontend.TritonDist.Cursor.wholeSimt (cursor_resume_strip_congr hwk₁ hfields₁ grp [some (.of .int lv.2)]).2.1]; exact hws'
        · cases ls? with
          | none => rw [congrArg Frontend.TritonDist.Cursor.invalid (cursor_resume_strip_congr hwk₁ hfields₁ grp []).2.1]; exact hinv'
          | some lv => rw [congrArg Frontend.TritonDist.Cursor.invalid (cursor_resume_strip_congr hwk₁ hfields₁ grp [some (.of .int lv.2)]).2.1]; exact hinv'
        · cases ls? with
          | none => rw [congrArg Frontend.TritonDist.Cursor.readLanes (cursor_resume_strip_congr hwk₁ hfields₁ grp []).2.1]; exact hrl'
          | some lv => rw [congrArg Frontend.TritonDist.Cursor.readLanes (cursor_resume_strip_congr hwk₁ hfields₁ grp [some (.of .int lv.2)]).2.1]; exact hrl'
        · cases ls? with
          | none => rw [congrArg Frontend.TritonDist.Cursor.ctaPhase (cursor_resume_strip_congr hwk₁ hfields₁ grp []).2.1]; exact hcta'
          | some lv => rw [congrArg Frontend.TritonDist.Cursor.ctaPhase (cursor_resume_strip_congr hwk₁ hfields₁ grp [some (.of .int lv.2)]).2.1]; exact hcta'
        · cases ls? with
          | none => rw [congrArg Frontend.TritonDist.Cursor.returned (cursor_resume_strip_congr hwk₁ hfields₁ grp []).2.1]; exact hret'
          | some lv => rw [congrArg Frontend.TritonDist.Cursor.returned (cursor_resume_strip_congr hwk₁ hfields₁ grp [some (.of .int lv.2)]).2.1]; exact hret'
  intro pc hwork hws hinv hrl hcta hret
  have hw0 : t / 32 = 0 := by omega
  have hlEq : t % 32 = t := by omega
  have hprep_of_vw : ∀ (entered : BlockState) (cut : CutResult),
      pc.enter s = some entered →
      visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits ph)
        ⟨entered, []⟩ { pc with work := [], returned := none } = some cut →
      pc.prepare (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) s = some cut := by
    intro entered cut hent hvw
    unfold Cursor.prepare
    simp only [ScanConfig.laneArgs, Agent.cta?, Agent.rankOf, cfgOneWarpTwoSplits, ScanConfig.ofV1,
      ScanConfig.threadCount, show t < 1 * 32 by omega, show (0 : Nat) < 1 by decide,
      decide_true, Bool.and_true, Bool.or_true, guard_true, hent, Option.bind_some]
    rw [hwork]; exact hvw
  -- Helper for Phase 1 `p1AfterLd` under `zeroShflOracle` (`val = v0`, `lenVal = 2`):
  have hp1After : ∀ (ev : Prefix) (pc0 : Cursor) (v0 : Int),
      pc0.wholeSimt = Bool.true → pc0.invalid = Bool.false → pc0.readLanes = [] →
      pc0.ctaPhase = 0 → pc0.returned = none →
      IterRegs cfgOneWarpTwoSplits t 0 ev.state →
      ev.state.regs .int [] "vt_dist_proc_0_val" = some (Tile.scalar v0) →
      ∃ cut rest,
        visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t)
          ((phaseWork cfgOneWarpTwoSplits (.afterP1Load 0)).drop 1) ev pc0 = some cut ∧
        if t = 1 then
          cut.next = some (storeSiteGroup 41 (cfgOneWarpTwoSplits.psumAddr 0) v0, rest) ∧
          (∀ vs, rest.resume (storeSiteGroup 41 (cfgOneWarpTwoSplits.psumAddr 0) v0) vs = rest) ∧
          stripEmptyCodes rest.work = phaseWork cfgOneWarpTwoSplits (.afterP1Store 0) ∧
          rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
          rest.ctaPhase = 0 ∧ rest.returned = none ∧
          IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
          cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
        else
          cut.next = some (syncArrGroup cfgOneWarpTwoSplits, rest) ∧
          (∀ vs, rest.resume (syncArrGroup cfgOneWarpTwoSplits) vs = rest) ∧
          stripEmptyCodes rest.work = phaseWork cfgOneWarpTwoSplits (.beforeB1Wait 0) ∧
          rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
          rest.ctaPhase = 1 ∧ rest.returned = none ∧
          IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
          cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)) := by
    intro ev pc0 v0 hws0 hinv0 hrl0 hcta0 hret0 hiter0 hval0
    let s1 := (((((ev.state.setReg (helper 0) .int [] (Tile.scalar v0)).setReg
        (helper 1) .nat [] (Tile.scalar t)).setReg
        (helper 2) .int [] (Tile.scalar (2 : Int))).setReg
        (helper 3) .int [] (Tile.scalar (1 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" .bool [] (Tile.scalar Bool.true))
    have hstep1 : stepPrefixCode
        [.assign .int [] (helper 0) (.ref .int [] "vt_dist_proc_0_val"),
         .assign .nat [] (helper 1) (.ref .nat [] "vt_dist_proc_0_lane_id"),
         .assign .int [] (helper 2) (.ref .int [] "vt_dist_proc_0_valid_len"),
         .assign .int [] (helper 3) (.constInt 1),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" (guardOp (helper 2) (helper 3))] ev.state = some s1 := by
      have hproc : cfgOneWarpTwoSplits.layout.proc = "vt_dist_proc_0_" := by decide
      rw [stepPrefixCode_assign (by simp [evalOp, hval0]; rfl)]
      rw [stepPrefixCode_assign (by
        have hln : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
          have := hiter0.1.2.2.1; rw [hproc, hlEq] at this; exact this
        simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_lane_id" ≠ helper 0 by decide, hln]; rfl)]
      rw [stepPrefixCode_assign (by
        have := hiter0.2.2.2.2; rw [hproc] at this; simp [cfgOneWarpTwoSplits, ScanConfig.ofV1, ScanConfig.nsplits, hw0] at this
        simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_valid_len" ≠ helper 1 by decide,
          show "vt_dist_proc_0_valid_len" ≠ helper 0 by decide, this]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rw [stepPrefixCode_assign (by
        rw [evalOp_guardOp
          (by simp [BlockState.setReg, show helper 2 ≠ helper 3 by decide]; rfl)
          (by simp [BlockState.setReg]; rfl)])]
      rfl
    let code1 : List Stmt :=
      ev.code ++
        [.assign .int [] (helper 0) (.ref .int [] "vt_dist_proc_0_val"),
         .assign .nat [] (helper 1) (.ref .nat [] "vt_dist_proc_0_lane_id"),
         .assign .int [] (helper 2) (.ref .int [] "vt_dist_proc_0_valid_len"),
         .assign .int [] (helper 3) (.constInt 1),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" (guardOp (helper 2) (helper 3))]
    let ev1 : Prefix := ⟨s1, code1⟩
    have hrun1 : Prefix.run ev
        [.assign .int [] (helper 0) (.ref .int [] "vt_dist_proc_0_val"),
         .assign .nat [] (helper 1) (.ref .nat [] "vt_dist_proc_0_lane_id"),
         .assign .int [] (helper 2) (.ref .int [] "vt_dist_proc_0_valid_len"),
         .assign .int [] (helper 3) (.constInt 1),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" (guardOp (helper 2) (helper 3))] =
        some ev1 := prefixRun_eq rfl hstep1
    have hdisj : helper 0 ≠ helper 1 ∧ helper 0 ≠ helper 2 ∧ helper 0 ≠ helper 3 ∧ helper 0 ≠ helper 4 ∧
        helper 1 ≠ helper 2 ∧ helper 1 ≠ helper 3 ∧ helper 1 ≠ helper 4 ∧
        helper 2 ≠ helper 3 ∧ helper 2 ≠ helper 4 ∧ helper 3 ≠ helper 4 := by decide
    have hfresh : ∀ j < 5, ∀ suf,
        siteReg (36 + j) suf ≠ helper 0 ∧ siteReg (36 + j) suf ≠ helper 1 ∧
        siteReg (36 + j) suf ≠ helper 2 ∧ siteReg (36 + j) suf ≠ helper 3 ∧
        siteReg (36 + j) suf ≠ helper 4 := fun j _ suf =>
      ⟨siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _,
       siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _⟩
    have hproc : cfgOneWarpTwoSplits.layout.proc = "vt_dist_proc_0_" := rfl
    have hprocNext : cfgOneWarpTwoSplits.layout.procNext = "vt_dist_proc_1_" := rfl
    have hcondF : ∀ c : String, c.startsWith "__triton_dist_control_9_0_58_0_2_0_3_0_5" →
        c ≠ helper 0 ∧ c ≠ helper 1 ∧ c ≠ helper 2 ∧ c ≠ helper 3 ∧ c ≠ helper 4 := fun c hc =>
      ⟨ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 0,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 1,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 2,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 3,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 4⟩
    have harm := visitNodes_warpPrefixArm_zero (cfg := cfgOneWarpTwoSplits) (w := 0) (by decide)
      (l := ⟨t, ht⟩) (sBase := 36) (v := helper 0) (lane := helper 1) (len := helper 2)
      (ctr := helper 3) (res := helper 4) (cond := "__triton_dist_control_9_0_58_0_2_0_3_0_5")
      hdisj hfresh (by decide) hcondF (lenVal := 2) (by decide) (v0 := v0) (ev := ev1) (pc := pc0)
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 0 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide])
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 1 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide])
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 2 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide])
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 3 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide]) (by decide)
    simp only [Nat.zero_mul, Nat.zero_add] at harm
    obtain ⟨ev2, hvisitArm, hv2, hpresArm⟩ := harm
    have hpresProc : ∀ d sh r, r.startsWith "vt_dist_proc_" ∨ r = "out_splits" →
        ev2.state.regs d sh r = ev.state.regs d sh r := by
      intro d sh r hr
      have hneH : ∀ k, r ≠ helper k := fun k => proc_ne_helper hr k
      have hneS : ∀ j < 5, ∀ suf, r ≠ siteReg (36 + j) suf := fun j _ suf => proc_ne_siteReg hr _ suf
      have hneC : ¬ r.startsWith "__triton_dist_control_9_0_58_0_2_0_3_0_5" :=
        proc_not_startsWith_ctrl hr (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl)
      have h1 := hpresArm d sh r (hneH 0) (hneH 3) (hneH 4) hneS hneC
      have hneC0 : r ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" :=
        fun heq => hneC (by subst heq; exact sw_lit "_condition" (by decide) rfl)
      simpa [ev1, s1, BlockState.setReg, hneH 0, hneH 1, hneH 2, hneH 3, hneC0] using h1
    let isLast : Bool := decide ((t : Int) = 1)
    let s3 := (((ev2.state.setReg "vt_dist_proc_0_prefix_inclusive" .int [] (Tile.scalar v0)).setReg
        "vt_dist_proc_0_prefix_target" .int [] (Tile.scalar (0 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition" .bool [] (Tile.scalar isLast))
    have hstep3 : stepPrefixCode
        [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 0)),
         .assign .int [] "vt_dist_proc_0_prefix_target"
           (.sub .int .nil (.ref .int [] "vt_dist_proc_0_prefix_inclusive") (.ref .int [] "vt_dist_proc_0_val")),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition"
           (.eq .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 1)))] ev2.state = some s3 := by
      rw [stepPrefixCode_assign (by simp [evalOp, hv2]; rfl)]
      rw [stepPrefixCode_assign (by
        have hv2' := hpresProc .int [] "vt_dist_proc_0_val" (.inl (sw_lit "0_val" (by decide) rfl))
        simp [evalOp, BlockState.setReg, hv2', hval0, Tile.bop,
          NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rw [stepPrefixCode_assign (by
        have hl2 := hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))
        have hvl2 := hpresProc .int [] "vt_dist_proc_0_valid_len" (.inl (sw_lit "0_valid_len" (by decide) rfl))
        have hl0' : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
          have := hiter0.1.2.2.1; rw [hproc, hlEq] at this; exact this
        have hvl0' : ev.state.regs .int [] "vt_dist_proc_0_valid_len" = some (Tile.scalar (2 : Int)) := by
          have := hiter0.2.2.2.2; rw [hproc] at this; simpa [cfgOneWarpTwoSplits, ScanConfig.ofV1, ScanConfig.nsplits, hw0] using this
        simp [evalOp, BlockState.setReg, hl2, hvl2, hl0', hvl0',
          Tile.bop, NumericDType.sub, ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, isLast]; rfl)]
      rfl
    let ev3 : Prefix := ⟨s3, ev2.code ++
        [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 0)),
         .assign .int [] "vt_dist_proc_0_prefix_target"
           (.sub .int .nil (.ref .int [] "vt_dist_proc_0_prefix_inclusive") (.ref .int [] "vt_dist_proc_0_val")),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition"
           (.eq .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 1)))]⟩
    have hrun3 : Prefix.run ev2
        [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 0)),
         .assign .int [] "vt_dist_proc_0_prefix_target"
           (.sub .int .nil (.ref .int [] "vt_dist_proc_0_prefix_inclusive") (.ref .int [] "vt_dist_proc_0_val")),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition"
           (.eq .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 1)))] = some ev3 := prefixRun_eq rfl hstep3
    have hiter3 : IterRegs cfgOneWarpTwoSplits t 0 s3 := by
      have h := hiter0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
      refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
      · simpa [s3, BlockState.setReg, hpresProc .ptr [] "out_splits" (.inr rfl)] using h.1.1
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_1_nsplits" (.inl (sw_lit "1_nsplits" (by decide) rfl))] using h.1.2.1
      · simpa [s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))] using h.1.2.2.1
      · simpa [s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_warp_id" (.inl (sw_lit "0_warp_id" (by decide) rfl))] using h.1.2.2.2.1
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_total_tiles" (.inl (sw_lit "0_total_tiles" (by decide) rfl))] using h.1.2.2.2.2.1
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_iters" (.inl (sw_lit "0_iters" (by decide) rfl))] using h.1.2.2.2.2.2
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_i" (.inl (sw_lit "0_i" (by decide) rfl))] using h.2.1
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_warp_task_id" (.inl (sw_lit "0_warp_task_id" (by decide) rfl))] using h.2.2.1
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_tile_start" (.inl (sw_lit "0_tile_start" (by decide) rfl))] using h.2.2.2.1
      · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_valid_len" (.inl (sw_lit "0_valid_len" (by decide) rfl))] using h.2.2.2.2
    by_cases ht1 : t = 1
    · have hisL : isLast = Bool.true := by simp [isLast, ht1]
      let s4 := (s3.setReg (siteReg 41 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", 0))).setReg
          (siteReg 41 "_arg1") .int [] (Tile.scalar v0)
      have hstep4 : stepPrefixCode
          [.assign .ptr [] (siteReg 41 "_arg0") (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName)) (.castIntToNat (.ref .int [] "vt_dist_proc_0_warp_task_id"))),
           .assign .int [] (siteReg 41 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] s3 = some s4 := by
        rw [stepPrefixCode_assign (by
          have := hiter3.2.2.1; rw [hproc] at this; simp [cfgOneWarpTwoSplits, ScanConfig.ofV1, hw0] at this
          simp [evalOp, this, Tile.bop, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, s3, BlockState.setReg, show "vt_dist_proc_0_prefix_inclusive" ≠ siteReg 41 "_arg0" by decide]; rfl)]
        rfl
      let ev4 : Prefix := ⟨s4, ev3.code ++
          [.assign .ptr [] (siteReg 41 "_arg0") (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName)) (.castIntToNat (.ref .int [] "vt_dist_proc_0_warp_task_id"))),
           .assign .int [] (siteReg 41 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")]⟩
      have hrun4 : Prefix.run ev3
          [.assign .ptr [] (siteReg 41 "_arg0") (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName)) (.castIntToNat (.ref .int [] "vt_dist_proc_0_warp_task_id"))),
           .assign .int [] (siteReg 41 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] = some ev4 := prefixRun_eq rfl hstep4
      have hlsSt := lowerSite_store (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle) (t := t)
        (pc := { pc0 with warpStep := pc0.warpStep + warpPrefixStages 2 }) (state := s4) (id := 41)
        (st := cfgOneWarpTwoSplits.storage) (r := cfgOneWarpTwoSplits.psum) (off := 0) (v := v0)
        (by simp [s4, BlockState.setReg, siteReg, cfgOneWarpTwoSplits, ScanConfig.ofV1]) (by simp [s4, BlockState.setReg])
      rw [cfgOneWarpTwoSplits.psumGlobal] at hlsSt
      let rest : Cursor :=
        { pc0 with
          warpStep := pc0.warpStep + warpPrefixStages 2,
          work := ([] ++ [.code []]) ++ [.code []] ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 2), .iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      have hctrl : cfgOneWarpTwoSplits.layout.ctrl = "__triton_dist_control_9_0_58" := rfl
      have hhb : cfgOneWarpTwoSplits.layout.helperBase = 0 := rfl
      have hsb : cfgOneWarpTwoSplits.layout.siteBase = 31 := rfl
      have hpsumC : cfgOneWarpTwoSplits.psum = "partial_sum_ptr" := rfl
      refine ⟨⟨ev4, some (storeSiteGroup 41 (cfgOneWarpTwoSplits.psumAddr 0) v0, rest)⟩, rest, ?_, ?_⟩
      · have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" = some (Tile.scalar Bool.true) := by
          simp [ev1, s1, BlockState.setReg]
        have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition" = some (Tile.scalar Bool.true) := by
          simp [ev3, s3, BlockState.setReg, hisL]
        simp only [phaseWork, List.drop, visitWork, visitNodes, visitNode, hproc, hprocNext, hctrl, hhb, hsb, hpsumC,
          String.reduceAppend, Nat.reduceAdd, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hrun1, hcond1, Tile.scalar, ↓reduceIte, hvisitArm, hrun3, hcond3,
          hrun4, hlsSt, visitSite, Option.bind_some]
        rfl
      · rw [if_pos ht1]
        have hne2 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 2)) = Bool.false := rfl
        have h41_0 : siteReg 41 "_arg0" = "__triton_dist_site41_arg0" := rfl
        have h41_1 : siteReg 41 "_arg1" = "__triton_dist_site41_arg1" := rfl
        refine ⟨rfl, fun _ => cursor_resume_readLane_none rfl,
          by simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hne2]; simp [isEmptyCode, phaseWork],
          hws0, hinv0, hrl0, hcta0, hret0, ?_,
          by simp [ev4, s4, s3, BlockState.setReg, h41_0, h41_1]⟩
        have h := hiter3; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [ev4, s4, BlockState.setReg, h41_0, h41_1] using h
    · have hisL : isLast = Bool.false := by simp [isLast]; omega
      have hlsSy := lowerSite_sync (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle)
        (t := t) (show t < cfgOneWarpTwoSplits.threadCount by show t < 1 * 32; omega) hws0
        (pc := { pc0 with warpStep := pc0.warpStep + warpPrefixStages 2 }) (state := ev3.state) (id := 42)
        (st := cfgOneWarpTwoSplits.storage)
      let rest : Cursor :=
        { pc0 with
          warpStep := pc0.warpStep + warpPrefixStages 2, ctaPhase := pc0.ctaPhase + 1,
          work := [.emit (syncWaitGroup cfgOneWarpTwoSplits (pc0.ctaPhase + 1))] ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 3)] ++
            [.iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      have hctrl : cfgOneWarpTwoSplits.layout.ctrl = "__triton_dist_control_9_0_58" := rfl
      have hhb : cfgOneWarpTwoSplits.layout.helperBase = 0 := rfl
      have hsb : cfgOneWarpTwoSplits.layout.siteBase = 31 := rfl
      have hpsumC : cfgOneWarpTwoSplits.psum = "partial_sum_ptr" := rfl
      refine ⟨⟨ev3, some (syncArrGroup cfgOneWarpTwoSplits, rest)⟩, rest, ?_, ?_⟩
      · have hbd2 : cfgOneWarpTwoSplits.bodyNodes.drop 2 =
            .site (mkSyncSite 42 cfgOneWarpTwoSplits.storage) :: cfgOneWarpTwoSplits.bodyNodes.drop 3 := rfl
        have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" = some (Tile.scalar Bool.true) := by
          simp [ev1, s1, BlockState.setReg]
        have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition" = some (Tile.scalar Bool.false) := by
          simp [ev3, s3, BlockState.setReg, hisL]
        simp only [phaseWork, List.drop, visitWork, visitNodes, visitNode, hproc, hprocNext, hctrl, hhb, hsb, hpsumC,
          String.reduceAppend, Nat.reduceAdd, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hrun1, hcond1, Tile.scalar, Bool.false_eq_true, ↓reduceIte, hvisitArm, hrun3, hcond3, Option.bind_some]
        rw [hbd2]
        simp only [visitNodes, visitNode, hlsSy, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, visitSite, List.append_assoc]
        rfl
      · rw [if_neg ht1]
        have hne3 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 3)) = Bool.false := rfl
        refine ⟨rfl, fun _ => cursor_resume_readLane_none rfl,
          by simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hne3]; simp [isEmptyCode, phaseWork, hcta0, syncWaitGroup],
          hws0, hinv0, hrl0, by simp [rest, hcta0], hret0, hiter3,
          by simp [ev3, s3, BlockState.setReg]⟩
  -- Helper for Phase 2 `p2AfterLd` under `zeroShflOracle` (`val = v0`, `lenVal = 1`, `i = 0`):
  have hp2After : ∀ (ev : Prefix) (pc0 : Cursor) (v0 : Int),
      pc0.wholeSimt = Bool.true → pc0.invalid = Bool.false → pc0.readLanes = [] →
      pc0.ctaPhase = 1 → pc0.returned = none →
      IterRegs cfgOneWarpTwoSplits t 0 ev.state →
      ev.state.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (1 : Int)) →
      ev.state.regs .int [] "vt_dist_proc_0_val" = some (Tile.scalar v0) →
      (t < 2 → ev.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))) →
      ∃ cut rest,
        visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t)
          ((phaseWork cfgOneWarpTwoSplits (.afterP2Load 0)).drop 1) ev pc0 = some cut ∧
        if t = 0 then
          cut.next = some (storeSiteGroup 50 (cfgOneWarpTwoSplits.psumAddr 0) v0, rest) ∧
          (∀ vs, rest.resume (storeSiteGroup 50 (cfgOneWarpTwoSplits.psumAddr 0) v0) vs = rest) ∧
          stripEmptyCodes rest.work = phaseWork cfgOneWarpTwoSplits (.afterP2Store 0) ∧
          rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
          rest.ctaPhase = 1 ∧ rest.returned = none ∧
          IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
          (t < 2 → cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
        else
          cut.next = some (syncArrGroup cfgOneWarpTwoSplits, rest) ∧
          (∀ vs, rest.resume (syncArrGroup cfgOneWarpTwoSplits) vs = rest) ∧
          stripEmptyCodes rest.work = phaseWork cfgOneWarpTwoSplits (.beforeB2Wait 0) ∧
          rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
          rest.ctaPhase = 2 ∧ rest.returned = none ∧
          IterRegs cfgOneWarpTwoSplits t 0 cut.evaluated.state ∧
          (t < 2 → cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))) := by
    intro ev pc0 v0 hws0 hinv0 hrl0 hcta0 hret0 hiter0 hnti0 hval0 hptgt0
    let s1 := (((((ev.state.setReg (helper 5) .int [] (Tile.scalar v0)).setReg
        (helper 6) .nat [] (Tile.scalar t)).setReg
        (helper 7) .int [] (Tile.scalar (1 : Int))).setReg
        (helper 8) .int [] (Tile.scalar (1 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" .bool [] (Tile.scalar Bool.true))
    have hstep1 : stepPrefixCode
        [.assign .int [] (helper 5) (.ref .int [] "vt_dist_proc_0_val"),
         .assign .nat [] (helper 6) (.ref .nat [] "vt_dist_proc_0_lane_id"),
         .assign .int [] (helper 7) (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"),
         .assign .int [] (helper 8) (.constInt 1),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" (guardOp (helper 7) (helper 8))] ev.state = some s1 := by
      have hproc : cfgOneWarpTwoSplits.layout.proc = "vt_dist_proc_0_" := by decide
      rw [stepPrefixCode_assign (by simp [evalOp, hval0]; rfl)]
      rw [stepPrefixCode_assign (by
        have hln : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
          have := hiter0.1.2.2.1; rw [hproc, hlEq] at this; exact this
        simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_lane_id" ≠ helper 5 by decide, hln]; rfl)]
      rw [stepPrefixCode_assign (by
        simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_num_tiles_this_iter" ≠ helper 6 by decide,
          show "vt_dist_proc_0_num_tiles_this_iter" ≠ helper 5 by decide, hnti0]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rw [stepPrefixCode_assign (by
        rw [evalOp_guardOp
          (by simp [BlockState.setReg, show helper 7 ≠ helper 8 by decide]; rfl)
          (by simp [BlockState.setReg]; rfl)])]
      rfl
    let code1 : List Stmt :=
      ev.code ++
        [.assign .int [] (helper 5) (.ref .int [] "vt_dist_proc_0_val"),
         .assign .nat [] (helper 6) (.ref .nat [] "vt_dist_proc_0_lane_id"),
         .assign .int [] (helper 7) (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"),
         .assign .int [] (helper 8) (.constInt 1),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" (guardOp (helper 7) (helper 8))]
    let ev1 : Prefix := ⟨s1, code1⟩
    have hrun1 : Prefix.run ev
        [.assign .int [] (helper 5) (.ref .int [] "vt_dist_proc_0_val"),
         .assign .nat [] (helper 6) (.ref .nat [] "vt_dist_proc_0_lane_id"),
         .assign .int [] (helper 7) (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"),
         .assign .int [] (helper 8) (.constInt 1),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" (guardOp (helper 7) (helper 8))] =
        some ev1 := prefixRun_eq rfl hstep1
    have hdisj : helper 5 ≠ helper 6 ∧ helper 5 ≠ helper 7 ∧ helper 5 ≠ helper 8 ∧ helper 5 ≠ helper 9 ∧
        helper 6 ≠ helper 7 ∧ helper 6 ≠ helper 8 ∧ helper 6 ≠ helper 9 ∧
        helper 7 ≠ helper 8 ∧ helper 7 ≠ helper 9 ∧ helper 8 ≠ helper 9 := by decide
    have hfresh : ∀ j < 5, ∀ suf,
        siteReg (44 + j) suf ≠ helper 5 ∧ siteReg (44 + j) suf ≠ helper 6 ∧
        siteReg (44 + j) suf ≠ helper 7 ∧ siteReg (44 + j) suf ≠ helper 8 ∧
        siteReg (44 + j) suf ≠ helper 9 := fun j _ suf =>
      ⟨siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _,
       siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _⟩
    have hproc : cfgOneWarpTwoSplits.layout.proc = "vt_dist_proc_0_" := rfl
    have hprocNext : cfgOneWarpTwoSplits.layout.procNext = "vt_dist_proc_1_" := rfl
    have hcondF : ∀ c : String, c.startsWith "__triton_dist_control_9_0_58_0_2_0_6_0_5" →
        c ≠ helper 5 ∧ c ≠ helper 6 ∧ c ≠ helper 7 ∧ c ≠ helper 8 ∧ c ≠ helper 9 := fun c hc =>
      ⟨ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 5,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 6,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 7,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 8,
       ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 9⟩
    have harm := visitNodes_warpPrefixArm_zero (cfg := cfgOneWarpTwoSplits) (w := 0) (by decide)
      (l := ⟨t, ht⟩) (sBase := 44) (v := helper 5) (lane := helper 6) (len := helper 7)
      (ctr := helper 8) (res := helper 9) (cond := "__triton_dist_control_9_0_58_0_2_0_6_0_5")
      hdisj hfresh (by decide) hcondF (lenVal := 1) (by decide) (v0 := v0) (ev := ev1) (pc := pc0)
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 5 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide])
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 6 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide])
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 7 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide])
      (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 8 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide]) (by decide)
    simp only [Nat.zero_mul, Nat.zero_add] at harm
    obtain ⟨ev2, hvisitArm, hv2, hpresArm⟩ := harm
    have hpresProc : ∀ d sh r, r.startsWith "vt_dist_proc_" ∨ r = "out_splits" →
        ev2.state.regs d sh r = ev.state.regs d sh r := by
      intro d sh r hr
      have hneH : ∀ k, r ≠ helper k := fun k => proc_ne_helper hr k
      have hneS : ∀ j < 5, ∀ suf, r ≠ siteReg (44 + j) suf := fun j _ suf => proc_ne_siteReg hr _ suf
      have hneC : ¬ r.startsWith "__triton_dist_control_9_0_58_0_2_0_6_0_5" :=
        proc_not_startsWith_ctrl hr (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl)
      have h1 := hpresArm d sh r (hneH 5) (hneH 8) (hneH 9) hneS hneC
      have hneC0 : r ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" :=
        fun heq => hneC (by subst heq; exact sw_lit "_condition" (by decide) rfl)
      simpa [ev1, s1, BlockState.setReg, hneH 5, hneH 6, hneH 7, hneH 8, hneC0] using h1
    let isZero : Bool := decide ((t : Int) < 1)
    let s3 := (ev2.state.setReg "vt_dist_proc_0_prefix_inclusive" .int [] (Tile.scalar v0)).setReg
        "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition" .bool [] (Tile.scalar Bool.false)
    have hstep3 : stepPrefixCode
        [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 5)),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition"
           (.gt .int .nil (.ref .int [] "vt_dist_proc_0_i") (.constInt 0))] ev2.state = some s3 := by
      rw [stepPrefixCode_assign (by simp [evalOp, hv2]; rfl)]
      rw [stepPrefixCode_assign (by
        have hi2 := hpresProc .int [] "vt_dist_proc_0_i" (.inl (sw_lit "0_i" (by decide) rfl))
        have hi0' : ev.state.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
          have := hiter0.2.1; rw [hproc] at this; exact this
        simp [evalOp, BlockState.setReg, hi2, hi0', Tile.bop,
          ComparableDType.gt, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rfl
    let ev3 : Prefix := ⟨s3, ev2.code ++
        [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 5)),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition"
           (.gt .int .nil (.ref .int [] "vt_dist_proc_0_i") (.constInt 0))]⟩
    have hrun3 : Prefix.run ev2
        [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 5)),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition"
           (.gt .int .nil (.ref .int [] "vt_dist_proc_0_i") (.constInt 0))] = some ev3 := prefixRun_eq rfl hstep3
    let s4 := s3.setReg "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition" .bool [] (Tile.scalar isZero)
    have hstep4 : stepPrefixCode
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] s3 = some s4 := by
      rw [stepPrefixCode_assign (by
        have hl2 := hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))
        have hnti2 := hpresProc .int [] "vt_dist_proc_0_num_tiles_this_iter" (.inl (sw_lit "0_num_tiles_this_iter" (by decide) rfl))
        have hl0' : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
          have := hiter0.1.2.2.1; rw [hproc, hlEq] at this; exact this
        simp [evalOp, s3, BlockState.setReg, hl2, hnti2, hl0', hnti0, Tile.bop,
          ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, isZero]; rfl)]
      rfl
    let ev4 : Prefix := ⟨s4, ev3.code ++
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]⟩
    have hrun4 : Prefix.run ev3
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] = some ev4 := prefixRun_eq rfl hstep4
    have hiter4 : IterRegs cfgOneWarpTwoSplits t 0 s4 := by
      have h := hiter0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
      refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
      · simpa [s4, s3, BlockState.setReg, hpresProc .ptr [] "out_splits" (.inr rfl)] using h.1.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_1_nsplits" (.inl (sw_lit "1_nsplits" (by decide) rfl))] using h.1.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))] using h.1.2.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_warp_id" (.inl (sw_lit "0_warp_id" (by decide) rfl))] using h.1.2.2.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_total_tiles" (.inl (sw_lit "0_total_tiles" (by decide) rfl))] using h.1.2.2.2.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_iters" (.inl (sw_lit "0_iters" (by decide) rfl))] using h.1.2.2.2.2.2
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_i" (.inl (sw_lit "0_i" (by decide) rfl))] using h.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_warp_task_id" (.inl (sw_lit "0_warp_task_id" (by decide) rfl))] using h.2.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_tile_start" (.inl (sw_lit "0_tile_start" (by decide) rfl))] using h.2.2.2.1
      · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_valid_len" (.inl (sw_lit "0_valid_len" (by decide) rfl))] using h.2.2.2.2
    have hptgt4 : t < 2 → s4.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)) := by
      intro ht2
      have := hpresProc .int [] "vt_dist_proc_0_prefix_target" (.inl (sw_lit "0_prefix_target" (by decide) rfl))
      simp [s4, s3, BlockState.setReg, this, hptgt0 ht2]
    by_cases ht0 : t = 0
    · have hisZ : isZero = Bool.true := by simp [isZero, ht0]
      let s5 := (s4.setReg (siteReg 50 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", 0))).setReg
          (siteReg 50 "_arg1") .int [] (Tile.scalar v0)
      have hstep5 : stepPrefixCode
          [.assign .ptr [] (siteReg 50 "_arg0")
             (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
               (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                 (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
           .assign .int [] (siteReg 50 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] s4 = some s5 := by
        rw [stepPrefixCode_assign (by
          have hi4 : s4.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
            have := hiter4.2.1; rw [hproc] at this; exact this
          have hl4 : s4.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar 0) := by
            have := hiter4.1.2.2.1; rw [hproc, hlEq, ht0] at this; exact this
          simp [evalOp, hi4, hl4, Tile.bop,
            NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, s4, s3, BlockState.setReg, show "vt_dist_proc_0_prefix_inclusive" ≠ siteReg 50 "_arg0" by decide]; rfl)]
        simp only [stepPrefixCode, s5, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
      let ev5 : Prefix := ⟨s5, ev4.code ++
          [.assign .ptr [] (siteReg 50 "_arg0")
             (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
               (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                 (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
           .assign .int [] (siteReg 50 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")]⟩
      have hrun5 : Prefix.run ev4
          [.assign .ptr [] (siteReg 50 "_arg0")
             (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
               (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                 (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
           .assign .int [] (siteReg 50 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] = some ev5 := prefixRun_eq rfl hstep5
      have hlsSt := lowerSite_store (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle) (t := t)
        (pc := { pc0 with warpStep := pc0.warpStep + warpPrefixStages 1 }) (state := ev5.state) (id := 50)
        (st := cfgOneWarpTwoSplits.storage) (r := cfgOneWarpTwoSplits.psum) (off := 0) (v := v0)
        (by simp [ev5, s5, BlockState.setReg, siteReg, cfgOneWarpTwoSplits, ScanConfig.ofV1]) (by simp [ev5, s5, BlockState.setReg])
      rw [cfgOneWarpTwoSplits.psumGlobal] at hlsSt
      let rest : Cursor :=
        { pc0 with
          warpStep := pc0.warpStep + warpPrefixStages 1,
          work := ([] ++ [.code []]) ++ [.code []] ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 5), .iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      have hctrl : cfgOneWarpTwoSplits.layout.ctrl = "__triton_dist_control_9_0_58" := rfl
      have hhb : cfgOneWarpTwoSplits.layout.helperBase = 0 := rfl
      have hsb : cfgOneWarpTwoSplits.layout.siteBase = 31 := rfl
      have hpsumC : cfgOneWarpTwoSplits.psum = "partial_sum_ptr" := rfl
      have hnwC : cfgOneWarpTwoSplits.numWarps = 1 := rfl
      refine ⟨⟨ev5, some (storeSiteGroup 50 (cfgOneWarpTwoSplits.psumAddr 0) v0, rest)⟩, rest, ?_, ?_⟩
      · have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" = some (Tile.scalar Bool.true) := by
          simp [ev1, s1, BlockState.setReg]
        have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition" = some (Tile.scalar Bool.false) := by
          simp [ev3, s3, BlockState.setReg]
        have hcond4 : ev4.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition" = some (Tile.scalar Bool.true) := by
          simp [ev4, s4, BlockState.setReg, hisZ]
        simp only [phaseWork, List.drop, List.cons_append, List.nil_append, visitWork, visitNodes, visitNode,
          hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hnwC, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hrun1, hcond1, Tile.scalar, Bool.false_eq_true, ↓reduceIte, hvisitArm, hrun3, hcond3, hrun4, hcond4,
          hrun5, hlsSt, visitSite, Option.bind_some]
        rfl
      · rw [if_pos ht0]
        have hne5 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 5)) = Bool.false := rfl
        have h50_0 : siteReg 50 "_arg0" = "__triton_dist_site50_arg0" := rfl
        have h50_1 : siteReg 50 "_arg1" = "__triton_dist_site50_arg1" := rfl
        refine ⟨rfl, fun _ => cursor_resume_readLane_none rfl,
          by simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hne5]; simp [isEmptyCode, phaseWork],
          hws0, hinv0, hrl0, hcta0, hret0, ?_,
          fun ht2 => by simp [ev5, s5, BlockState.setReg, h50_0, h50_1, hptgt4 ht2]⟩
        have h := hiter4; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [ev5, s5, BlockState.setReg, h50_0, h50_1] using h
    · have hisZ : isZero = Bool.false := by simp [isZero]; omega
      have hlsSy := lowerSite_sync (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle)
        (t := t) (show t < cfgOneWarpTwoSplits.threadCount by show t < 1 * 32; omega) hws0
        (pc := { pc0 with warpStep := pc0.warpStep + warpPrefixStages 1 }) (state := ev4.state) (id := 51)
        (st := cfgOneWarpTwoSplits.storage)
      let rest : Cursor :=
        { pc0 with
          warpStep := pc0.warpStep + warpPrefixStages 1, ctaPhase := pc0.ctaPhase + 1,
          work := [.emit (syncWaitGroup cfgOneWarpTwoSplits (pc0.ctaPhase + 1))] ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 6)] ++
            [.iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      have hctrl : cfgOneWarpTwoSplits.layout.ctrl = "__triton_dist_control_9_0_58" := rfl
      have hhb : cfgOneWarpTwoSplits.layout.helperBase = 0 := rfl
      have hsb : cfgOneWarpTwoSplits.layout.siteBase = 31 := rfl
      have hpsumC : cfgOneWarpTwoSplits.psum = "partial_sum_ptr" := rfl
      have hnwC : cfgOneWarpTwoSplits.numWarps = 1 := rfl
      refine ⟨⟨ev4, some (syncArrGroup cfgOneWarpTwoSplits, rest)⟩, rest, ?_, ?_⟩
      · have hbd5 : cfgOneWarpTwoSplits.bodyNodes.drop 5 =
            .site (mkSyncSite 51 cfgOneWarpTwoSplits.storage) :: cfgOneWarpTwoSplits.bodyNodes.drop 6 := rfl
        have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" = some (Tile.scalar Bool.true) := by
          simp [ev1, s1, BlockState.setReg]
        have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition" = some (Tile.scalar Bool.false) := by
          simp [ev3, s3, BlockState.setReg]
        have hcond4 : ev4.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition" = some (Tile.scalar Bool.false) := by
          simp [ev4, s4, BlockState.setReg, hisZ]
        simp only [phaseWork, List.drop, List.cons_append, List.nil_append, visitWork, visitNodes, visitNode,
          hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hnwC, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hrun1, hcond1, Tile.scalar, Bool.false_eq_true, ↓reduceIte, hvisitArm, hrun3, hcond3, hrun4, hcond4,
          Option.bind_some]
        rw [hbd5]
        simp only [visitNodes, visitNode, hlsSy, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, visitSite, List.append_assoc]
        rfl
      · rw [if_neg ht0]
        have hne6 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 6)) = Bool.false := rfl
        refine ⟨rfl, fun _ => cursor_resume_readLane_none rfl,
          by simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hne6]; simp [isEmptyCode, phaseWork, hcta0, syncWaitGroup],
          hws0, hinv0, hrl0, by simp [rest, hcta0], hret0, hiter4, hptgt4⟩
  have hproc : cfgOneWarpTwoSplits.layout.proc = "vt_dist_proc_0_" := rfl
  have hprocNext : cfgOneWarpTwoSplits.layout.procNext = "vt_dist_proc_1_" := rfl
  have hctrl0 : cfgOneWarpTwoSplits.layout.ctrl = "__triton_dist_control_9_0_58" := rfl
  have hhb0 : cfgOneWarpTwoSplits.layout.helperBase = 0 := rfl
  have hsb0 : cfgOneWarpTwoSplits.layout.siteBase = 31 := rfl
  have hpsum0 : cfgOneWarpTwoSplits.psum = "partial_sum_ptr" := rfl
  have hloc0 : cfgOneWarpTwoSplits.loc = "local_split_offset" := rfl
  have hnw0 : cfgOneWarpTwoSplits.numWarps = 1 := rfl
  have hlay0 : cfgOneWarpTwoSplits.layout = scanLayout Bool.true := rfl
  have hhio0 : cfgOneWarpTwoSplits.hasInputOff = Bool.true := rfl
  have halign0 : cfgOneWarpTwoSplits.align = 1 := rfl
  have hnsCfg0 : cfgOneWarpTwoSplits.nsplits = 2 := by simp [cfgOneWarpTwoSplits, ScanConfig.ofV1, ScanConfig.nsplits]
  have htotCfg0 : cfgOneWarpTwoSplits.totalTiles = 1 := by simp [cfgOneWarpTwoSplits, ScanConfig.ofV1, ScanConfig.totalTiles, ScanConfig.nsplits]; decide
  have hitCfg0 : cfgOneWarpTwoSplits.numIters = 1 := by simp [cfgOneWarpTwoSplits, ScanConfig.ofV1, ScanConfig.numIters, ScanConfig.totalTiles, ScanConfig.nsplits]; decide
  have h31 : siteReg 31 "_result" = "__triton_dist_site31_result" := rfl
  have h32 : siteReg 32 "_result" = "__triton_dist_site32_result" := rfl
  have h33 : siteReg 33 "_result" = "__triton_dist_site33_result" := rfl
  have h34 : siteReg 34 "_result" = "__triton_dist_site34_result" := rfl
  have h35_0 : siteReg 35 "_arg0" = "__triton_dist_site35_arg0" := rfl
  have h35_r : siteReg 35 "_result" = "__triton_dist_site35_result" := rfl
  have h43_0 : siteReg 43 "_arg0" = "__triton_dist_site43_arg0" := rfl
  have h43_r : siteReg 43 "_result" = "__triton_dist_site43_result" := rfl
  have h53_0 : siteReg 53 "_arg0" = "__triton_dist_site53_arg0" := rfl
  have h53_1 : siteReg 53 "_arg1" = "__triton_dist_site53_arg1" := rfl
  have hneBd2 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 2)) = Bool.false := rfl
  have hneBd3 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 3)) = Bool.false := rfl
  have hneBd5 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 5)) = Bool.false := rfl
  have hneBd6 : isEmptyCode (.code (cfgOneWarpTwoSplits.bodyNodes.drop 6)) = Bool.false := rfl
  have hneP1A : isEmptyCode (.code (match cfgOneWarpTwoSplits.bodyNodes with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => [])) = Bool.false := rfl
  have hneP2A : isEmptyCode (.code (match cfgOneWarpTwoSplits.bodyNodes.drop 3 with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => [])) = Bool.false := rfl
  have hitEmpty : iterBindingsFrom cfgOneWarpTwoSplits 1 = [] := by
    simp [iterBindingsFrom, hitCfg0]
  -- Dispatch on all 10 reachable phases of `cfgOneWarpTwoSplits`!
  cases ph with
  | beforePrelude =>
    have hent := cursor_enter_none (s := s) hinv hret
    let pc0 : Cursor := { pc with work := [], returned := none }
    have hinit : LaneInitRegs cfgOneWarpTwoSplits s := hregs
    let st1 := (s.setReg (siteReg 31 "_result") .nat [] (Tile.scalar t)).setReg
        "vt_dist_proc_0_lane" .nat [] (Tile.scalar t)
    let st2 := (((((st1.setReg (siteReg 32 "_result") .nat [] (Tile.scalar 32)).setReg
        "vt_dist_proc_0_width" .nat [] (Tile.scalar 32)).setReg
        "vt_dist_proc_0_M" .int [] (Tile.scalar (1 : Int))).setReg
        "vt_dist_proc_0_N" .int [] (Tile.scalar (2 : Int))).setReg
        "vt_dist_proc_1_nsplits" .int [] (Tile.scalar (2 : Int)))
    let st3 := (st2.setReg (siteReg 33 "_result") .nat [] (Tile.scalar t)).setReg
        "vt_dist_proc_1_thread_idx" .nat [] (Tile.scalar t)
    let st4 := (((((st3.setReg (siteReg 34 "_result") .nat [] (Tile.scalar t)).setReg
        "vt_dist_proc_0_lane_id" .nat [] (Tile.scalar t)).setReg
        "vt_dist_proc_0_warp_id" .nat [] (Tile.scalar 0)).setReg
        "vt_dist_proc_0_prefix_target" .int [] (Tile.scalar (0 : Int))).setReg
        "__triton_dist_control_9_0_58_condition" .bool [] (Tile.scalar Bool.true))
    let st5 := (((((st4.setReg "vt_dist_proc_0_total_tiles" .int [] (Tile.scalar (1 : Int))).setReg
        "vt_dist_proc_0_iters" .int [] (Tile.scalar (1 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_start" .int [] (Tile.scalar (0 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_stop" .int [] (Tile.scalar (1 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_step" .nat [] (Tile.scalar 1))
    let stI := st5.setReg "vt_dist_proc_0_i" .int [] (Tile.scalar (0 : Int))
    have hstepI : stepPrefixCode [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)] st5 = some stI := by
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
    let stHdr := ((((stI.setReg "vt_dist_proc_0_warp_task_id" .int [] (Tile.scalar (0 : Int))).setReg
        "vt_dist_proc_0_tile_start" .int [] (Tile.scalar (0 : Int))).setReg
        "vt_dist_proc_0_valid_len" .int [] (Tile.scalar (2 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_0_3_condition" .bool [] (Tile.scalar Bool.true))
    let lLtB : Bool := decide ((t : Int) < 2)
    let stC0 := stHdr.setReg "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition" .bool [] (Tile.scalar lLtB)
    have hiterC0 : IterRegs cfgOneWarpTwoSplits t 0 stC0 := by
      have ho0 : s.regs .ptr [] "out_splits" = some (Tile.scalar (cfgOneWarpTwoSplits.outs, 0)) := hinit.2.2
      simp only [IterRegs, BaseRegs, hproc, hprocNext, hnsCfg0, htotCfg0, hitCfg0]
      refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
      · simp [stC0, stHdr, stI, st5, st4, st3, st2, st1, BlockState.setReg, h31, h32, h33, h34, ho0]
      all_goals
        simp [stC0, stHdr, stI, st5, st4, st3, st2, st1, BlockState.setReg, h31, h32, h33, h34,
          cfgOneWarpTwoSplits, ScanConfig.ofV1, hw0, hlEq]
    let code4 : List Stmt :=
      ((((([.assign .nat [] (siteReg 31 "_result") (.constNat t)] ++
        [.assign .nat [] "vt_dist_proc_0_lane" (.ref .nat [] (siteReg 31 "_result"))]) ++
        [.assign .nat [] (siteReg 32 "_result") (.constNat 32)]) ++
        [.assign .nat [] "vt_dist_proc_0_width" (.ref .nat [] (siteReg 32 "_result")),
         .assign .int [] "vt_dist_proc_0_M" (.castNatToInt (.ref .nat [] "N")),
         .assign .int [] "vt_dist_proc_0_N" (.castNatToInt (.ref .nat [] "M")),
         .assign .int [] "vt_dist_proc_1_nsplits"
           (.mul .int .nil (.ref .int [] "vt_dist_proc_0_M") (.ref .int [] "vt_dist_proc_0_N"))]) ++
        [.assign .nat [] (siteReg 33 "_result") (.constNat t)]) ++
        [.assign .nat [] "vt_dist_proc_1_thread_idx" (.ref .nat [] (siteReg 33 "_result"))]) ++
        [.assign .nat [] (siteReg 34 "_result") (.constNat t)] ++
        [.assign .nat [] "vt_dist_proc_0_lane_id" (.ref .nat [] (siteReg 34 "_result")),
         .assign .nat [] "vt_dist_proc_0_warp_id" (.floorDiv .nat .nil (.ref .nat [] "vt_dist_proc_1_thread_idx")
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
         .assign .int [] "vt_dist_proc_0_prefix_target" cast0Int32Op,
         .assign .bool [] "__triton_dist_control_9_0_58_condition" (.le .nat .nil (.constNat 1) (.constNat 1))]
    have hpre4 :
        visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (scanSpecPrelude (scanLayout Bool.true) 1 cfgOneWarpTwoSplits.storage)
          ⟨s, []⟩ pc0 = some (Advance.more ⟨st4, code4⟩ { pc0 with warpStep := pc0.warpStep + 1 }) := by
      have hws0 : pc0.wholeSimt = Bool.true := hws
      have htc0 : cfgOneWarpTwoSplits.threadCount = 32 := rfl
      have h1 : stepPrefixCode [.assign .nat [] "vt_dist_proc_0_lane" (.ref .nat [] (siteReg 31 "_result"))]
          (s.setReg (siteReg 31 "_result") .nat [] (Tile.scalar t)) = some st1 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have h2 : stepPrefixCode
          [.assign .nat [] "vt_dist_proc_0_width" (.ref .nat [] (siteReg 32 "_result")),
           .assign .int [] "vt_dist_proc_0_M" (.castNatToInt (.ref .nat [] "N")),
           .assign .int [] "vt_dist_proc_0_N" (.castNatToInt (.ref .nat [] "M")),
           .assign .int [] "vt_dist_proc_1_nsplits"
             (.mul .int .nil (.ref .int [] "vt_dist_proc_0_M") (.ref .int [] "vt_dist_proc_0_N"))]
          (st1.setReg (siteReg 32 "_result") .nat [] (Tile.scalar 32)) = some st2 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, st1, BlockState.setReg, h31, h32, hinit.2.1, cfgOneWarpTwoSplits, ScanConfig.ofV1]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, st1, BlockState.setReg, h31, h32, hinit.1, cfgOneWarpTwoSplits, ScanConfig.ofV1]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      have h3 : stepPrefixCode [.assign .nat [] "vt_dist_proc_1_thread_idx" (.ref .nat [] (siteReg 33 "_result"))]
          (st2.setReg (siteReg 33 "_result") .nat [] (Tile.scalar t)) = some st3 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have h4 : stepPrefixCode
          [.assign .nat [] "vt_dist_proc_0_lane_id" (.ref .nat [] (siteReg 34 "_result")),
           .assign .nat [] "vt_dist_proc_0_warp_id" (.floorDiv .nat .nil (.ref .nat [] "vt_dist_proc_1_thread_idx")
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
           .assign .int [] "vt_dist_proc_0_prefix_target" cast0Int32Op,
           .assign .bool [] "__triton_dist_control_9_0_58_condition" (.le .nat .nil (.constNat 1) (.constNat 1))]
          (st3.setReg (siteReg 34 "_result") .nat [] (Tile.scalar t)) = some st4 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, st3, BlockState.setReg, h34, Tile.bop, IntegralDType.floorDiv, -Tile.scalar_eta, Tile.scalar, hw0]; rfl)]
        rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]
        rw [stepPrefixCode_assign (by simp [evalOp, Tile.bop, Tile.cop, ComparableDType.le, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      have hs31 : stepPrefixCode [.assign .nat [] (siteReg 31 "_result") (.constNat t)] s =
          some (s.setReg (siteReg 31 "_result") .nat [] (Tile.scalar t)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hs32 : stepPrefixCode [.assign .nat [] (siteReg 32 "_result") (.constNat 32)] st1 =
          some (st1.setReg (siteReg 32 "_result") .nat [] (Tile.scalar 32)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hs33 : stepPrefixCode [.assign .nat [] (siteReg 33 "_result") (.constNat t)] st2 =
          some (st2.setReg (siteReg 33 "_result") .nat [] (Tile.scalar t)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hs34 : stepPrefixCode [.assign .nat [] (siteReg 34 "_result") (.constNat t)] st3 =
          some (st3.setReg (siteReg 34 "_result") .nat [] (Tile.scalar t)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      simp only [scanSpecPrelude, scanLayout, Bool.false_eq_true, ↓reduceIte, String.reduceAppend, Nat.reduceAdd, visitNodes, visitNode,
        lowerSite_simtParam (show t < cfgOneWarpTwoSplits.threadCount by show t < 1 * 32; omega) hws0,
        lowerSite_tidX, lowerSite_laneid (show t < cfgOneWarpTwoSplits.threadCount by show t < 1 * 32; omega),
        visitSite, writeCode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
        Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
        zeroShflOracle, hlEq, htc0, hs31, h1, hs32, h2, hs33, h3, hs34, h4]
      simp only [code4, List.nil_append, List.append_assoc]
    have hstep5 : stepPrefixCode
        [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
         .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 1),
         .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
         .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
         .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)] st4 = some st5 := by
      rw [stepPrefixCode_assign (evalOp_cdivIntOp (by
        simp [evalOp, st4, st3, st2, BlockState.setReg, h33, h34]; rfl) (by decide))]
      rw [stepPrefixCode_assign (evalOp_cdivIntOp (by simp [evalOp, BlockState.setReg]; rfl) (by decide))]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      have hc1 : cdiv 2 32 = 1 := by decide
      have hc2 : cdiv 1 1 = 1 := by decide
      simp [stepPrefixCode, st5, hc1, hc2]
    have hitBind : iterationBindings st5 "vt_dist_proc_0_i"
        (.intRange "__triton_dist_control_9_0_58_0_2_start" "__triton_dist_control_9_0_58_0_2_stop" "__triton_dist_control_9_0_58_0_2_step") =
        some [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)] := by
      simp [iterationBindings, intReg, natReg, st5, BlockState.setReg, -Tile.scalar_eta, Tile.scalar, intBindings]
    have hstepHdr : stepPrefixCode
        [.assign .int [] "vt_dist_proc_0_warp_task_id"
           (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
             (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
         .assign .int [] "vt_dist_proc_0_tile_start"
           (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
         .assign .int [] "vt_dist_proc_0_valid_len"
           (minIntOp (.castNatToInt (.constNat 32))
             (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
           (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))] stI = some stHdr := by
      rw [stepPrefixCode_assign (by simp [evalOp, stI, st5, st4, BlockState.setReg, Tile.bop, NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rw [stepPrefixCode_assign (by
        rw [evalOp_minIntOp (by simp [evalOp, -Tile.scalar_eta, Tile.scalar]; rfl)
          (by simp [evalOp, stI, st5, st4, st3, st2, BlockState.setReg, h33, h34, Tile.bop, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)])]
      rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, Tile.bop, Tile.cop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rfl
    have hstepC0 : stepPrefixCode
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_valid_len"))] stHdr = some stC0 := by
      rw [stepPrefixCode_assign (by simp [evalOp, stHdr, stI, st5, st4, BlockState.setReg, Tile.bop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, lLtB]; rfl)]
      rfl
    have hnodesApp : ∀ (a b : List Node) (evA : Prefix) (pcA : Cursor) (evB : Prefix) (pcB : Cursor),
        visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) a evA pcA = some (Advance.more evB pcB) →
        visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (a ++ b) evA pcA =
          visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) b evB pcB := by
      intro a; induction a with
      | nil => intro _ _ _ _ _ h; simp [visitNodes] at h; rcases h with ⟨rfl, rfl⟩; rfl
      | cons x xs ih =>
        intro b evA pcA evB pcB h
        simp only [List.cons_append, visitNodes] at h ⊢
        obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h; simp only [ha1, Bind.bind, Option.bind]
        cases a1 with | cut _ _ _ => cases h | more p k => exact ih b p k evB pcB h
    have hcond4 : st4.regs .bool [] "__triton_dist_control_9_0_58_condition" = some (Tile.scalar Bool.true) := by
      simp [st4, BlockState.setReg]
    have hcondHdr : stHdr.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition" = some (Tile.scalar Bool.true) := by
      simp [stHdr, BlockState.setReg]
    by_cases ht2 : t < 2
    · have hlB : lLtB = Bool.true := by simp [lLtB]; omega
      let stLd := stC0.setReg (siteReg 35 "_arg0") .ptr [] (Tile.scalar ("out_splits", t))
      have hstepLd : stepPrefixCode
          [.assign .ptr [] (siteReg 35 "_arg0")
            (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat (.ref .int [] "vt_dist_proc_0_tile_start")))
              (.ref .nat [] "vt_dist_proc_0_lane_id"))] stC0 = some stLd := by
        rw [stepPrefixCode_assign (by
          have hl' : stC0.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
            have := hiterC0.1.2.2.1; rw [hproc, hlEq] at this; exact this
          have hts' : stC0.regs .int [] "vt_dist_proc_0_tile_start" = some (Tile.scalar (0 : Int)) := by
            have := hiterC0.2.2.2.1; rw [hproc] at this; simpa [cfgOneWarpTwoSplits, ScanConfig.ofV1, hw0] using this
          have ho' : stC0.regs .ptr [] "out_splits" = some (Tile.scalar (cfgOneWarpTwoSplits.outs, 0)) := hiterC0.1.1
          simp [evalOp, ho', hts', hl', Tile.bop, Tile.ptrAdd, -Tile.scalar_eta, Tile.scalar, cfgOneWarpTwoSplits, ScanConfig.ofV1]; rfl)]
        simp only [stepPrefixCode, stLd, Tile.ptrAdd, Tile.scalar, Nat.zero_add]
      have hlsLd := lowerSite_load (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle) (t := t)
        (pc := { pc0 with warpStep := pc0.warpStep + 1 }) (state := stLd) (id := 35)
        (st := cfgOneWarpTwoSplits.storage) (r := cfgOneWarpTwoSplits.outs) (off := t)
        (by simp [stLd, BlockState.setReg, cfgOneWarpTwoSplits, ScanConfig.ofV1])
      rw [cfgOneWarpTwoSplits.outsGlobal] at hlsLd
      let rest : Cursor :=
        { pc0 with
          warpStep := pc0.warpStep + 1,
          work := (((([] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]]]) ++
            [.code (match cfgOneWarpTwoSplits.bodyNodes with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => [])]) ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 2)]) ++
            [.iterations [] cfgOneWarpTwoSplits.bodyNodes]) ++ [.code []] ++ [.code []] }
      let codeLd : List Stmt :=
        ((((code4 ++
          [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
           .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 1),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
           .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)]) ++
          [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)]) ++
          [.assign .int [] "vt_dist_proc_0_warp_task_id"
             (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
               (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
           .assign .int [] "vt_dist_proc_0_tile_start"
             (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
           .assign .int [] "vt_dist_proc_0_valid_len"
             (minIntOp (.castNatToInt (.constNat 32))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))]) ++
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_valid_len"))]) ++
          [.assign .ptr [] (siteReg 35 "_arg0")
            (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat (.ref .int [] "vt_dist_proc_0_tile_start")))
              (.ref .nat [] "vt_dist_proc_0_lane_id"))]
      have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits .beforePrelude)
          ⟨s, []⟩ pc0 = some ⟨⟨stLd, codeLd⟩, some (loadSiteGroup 35 (cfgOneWarpTwoSplits.outsAddr t), rest)⟩ := by
        have hcondC0 : stC0.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition" = some (Tile.scalar Bool.true) := by
          simp [stC0, BlockState.setReg, hlB]
        simp only [phaseWork, visitWork, ScanConfig.compiledNodes, scanSpecNodes, hlay0, hhio0, halign0]
        rw [hnodesApp _ _ _ _ _ _ hpre4]
        simp only [visitNodes, visitNode, scanLayout, hcond4, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
          scanSpecThen, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, hstep5, hitBind, visitIterations,
          hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hstepI, Option.bind_some, guard_true,
          scanSpecLoopBody, hstepHdr, hcondHdr, hstepC0, hcondC0, hstepLd, hlsLd, visitSite]
        rfl
      let cut : CutResult := ⟨⟨stLd, codeLd⟩, some (loadSiteGroup 35 (cfgOneWarpTwoSplits.outsAddr t), rest)⟩
      refine ⟨cut, hprep_of_vw s cut hent hvw, ?_⟩
      simp only [zeroCutSpec, if_pos ht2]
      refine ⟨rest, rfl, ?_⟩
      rw [cursor_resume_loadSiteGroup (pc := rest) hrl]
      refine ⟨(fun _ h => by cases h), ?_, hws, hinv, rfl, hcta, rfl, ht2, ?_⟩
      · simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter,
          hneP1A, hneBd2]
        simp [isEmptyCode, phaseWork, hitEmpty]; exact ⟨⟨rfl, rfl⟩, rfl⟩
      · have h := hiterC0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [cut, stLd, BlockState.setReg, h35_0] using h
    · have hlB : lLtB = Bool.false := by simp [lLtB]; omega
      let stZ := stC0.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (0 : Int))
      have hstepZ : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op] stC0 = some stZ := by
        rw [stepPrefixCode_assign (evalOp_cast0Int32Op stC0)]; rfl
      have hiterZ : IterRegs cfgOneWarpTwoSplits t 0 stZ := by
        have h := hiterC0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [stZ, BlockState.setReg] using h
      let codeHdr : List Stmt :=
        (((code4 ++
          [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
           .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 1),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
           .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)]) ++
          [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)]) ++
          [.assign .int [] "vt_dist_proc_0_warp_task_id"
             (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
               (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
           .assign .int [] "vt_dist_proc_0_tile_start"
             (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
           .assign .int [] "vt_dist_proc_0_valid_len"
             (minIntOp (.castNatToInt (.constNat 32))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))])
      let codeZ : List Stmt :=
        (codeHdr ++
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_valid_len"))]) ++
          [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op]
      obtain ⟨cut, rest, hvwA, hpost⟩ := hp1After ⟨stZ, codeZ⟩ { pc0 with warpStep := pc0.warpStep + 1 } 0
        hws hinv hrl hcta rfl hiterZ (by simp [stZ, BlockState.setReg])
      rw [if_neg (by omega : t ≠ 1)] at hpost
      have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits .beforePrelude)
          ⟨s, []⟩ pc0 = some ⟨cut.evaluated, cut.next.map fun (g, r) => (g, { r with work := r.work ++ [.code []] ++ [.code []] })⟩ := by
        have hcondC0 : stC0.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition" = some (Tile.scalar Bool.false) := by
          simp [stC0, BlockState.setReg, hlB]
        let y1Pre : List Node := match cfgOneWarpTwoSplits.bodyNodes with | _ :: .branch _ y _ :: _ => y.take 2 | _ => []
        let y1Post : List Node := match cfgOneWarpTwoSplits.bodyNodes with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => []
        have hbdSplit : scanSpecLoopBody (scanLayout Bool.true) cfgOneWarpTwoSplits.loc cfgOneWarpTwoSplits.psum
            cfgOneWarpTwoSplits.numWarps cfgOneWarpTwoSplits.storage =
            [.code [.assign .int [] "vt_dist_proc_0_warp_task_id"
                      (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                        (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
                    .assign .int [] "vt_dist_proc_0_tile_start"
                      (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
                    .assign .int [] "vt_dist_proc_0_valid_len"
                      (minIntOp (.castNatToInt (.constNat 32))
                        (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
                    .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
                      (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))],
             .branch "__triton_dist_control_9_0_58_0_2_0_3_condition" (y1Pre ++ y1Post) []] ++
             cfgOneWarpTwoSplits.bodyNodes.drop 2 := rfl
        have hy1Pre : visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) y1Pre ⟨stHdr, codeHdr⟩ { pc0 with warpStep := pc0.warpStep + 1 } =
            some (Advance.more ⟨stZ, codeZ⟩ { pc0 with warpStep := pc0.warpStep + 1 }) := by
          simp only [y1Pre, ScanConfig.bodyNodes, scanSpecLoopBody, List.take, List.drop,
            hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
            visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, Bool.false_eq_true,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
            hstepC0, hcondC0, Tile.scalar, ↓reduceIte, hstepZ]
          rfl
        simp only [phaseWork, visitWork, ScanConfig.compiledNodes, scanSpecNodes, hlay0, hhio0, halign0]
        rw [hnodesApp _ _ _ _ _ _ hpre4]
        simp only [visitNodes, visitNode, scanLayout, hcond4, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
          scanSpecThen, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, hstep5, hitBind, visitIterations,
          hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def, hstepI, Option.bind_some, guard_true]
        simp only [scanLayout, ↓reduceIte, hpsum0, hloc0, hnw0] at hbdSplit
        rw [hbdSplit]
        simp only [List.cons_append, List.nil_append, visitNodes, visitNode,
          Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
          hstepHdr, hcondHdr, Tile.scalar, ↓reduceIte]
        rw [hnodesApp _ _ _ _ _ _ hy1Pre]
        have hy1p : y1Post = (match phaseWork cfgOneWarpTwoSplits (.afterP1Load 0) with | _ :: .code xs :: _ => xs | _ => []) := rfl
        rw [hy1p]
        simp only [phaseWork, List.drop, visitWork, Bind.bind, Option.bind, Pure.pure, Option.pure_def] at hvwA ⊢
        have hbdFold : ([.code [.assign .int [] "vt_dist_proc_0_warp_task_id"
                      (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                        (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
                    .assign .int [] "vt_dist_proc_0_tile_start"
                      (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
                    .assign .int [] "vt_dist_proc_0_valid_len"
                      (minIntOp (.castNatToInt (.constNat 32))
                        (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
                    .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
                      (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))],
             .branch "__triton_dist_control_9_0_58_0_2_0_3_condition" (y1Pre ++ y1Post) []] ++
             cfgOneWarpTwoSplits.bodyNodes.drop 2) = cfgOneWarpTwoSplits.bodyNodes := rfl
        rw [hy1p] at hbdFold
        simp only [phaseWork, List.drop, List.cons_append, List.nil_append] at hbdFold
        cases h1 : visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) _ ⟨stZ, codeZ⟩ { pc0 with warpStep := pc0.warpStep + 1 } with
        | none => rw [h1] at hvwA; cases hvwA
        | some a1 =>
          rw [h1] at hvwA
          cases a1 with
          | cut p evt k =>
            simp only [Option.some.injEq] at hvwA ⊢; subst hvwA
            simp only [hbdFold, Option.map_some, List.append_assoc, List.cons_append, List.nil_append, List.append_nil, hitEmpty]
          | more p1 k1 =>
            simp only at hvwA ⊢
            cases h2 : visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (cfgOneWarpTwoSplits.bodyNodes.drop 2) p1 k1 with
            | none => rw [h2] at hvwA; cases hvwA
            | some a2 =>
              rw [h2] at hvwA
              cases a2 with
              | cut p evt k =>
                simp only [Option.some.injEq] at hvwA ⊢; subst hvwA
                simp only [hbdFold, Option.map_some, List.append_assoc, List.cons_append, List.nil_append, List.append_nil, hitEmpty]
              | more p2 k2 =>
                simp [hitEmpty, visitIterations, visitWork] at hvwA
                subst hvwA; simp [hpost.1]
      refine ⟨_, hprep_of_vw s _ hent hvw, ?_⟩
      simp only [zeroCutSpec, ht2, ↓reduceIte, hpost.1, Option.map_some]
      refine ⟨_, rfl, fun _ _ => cursor_resume_readLane_none rfl, ?_, hpost.2.2.2.1, hpost.2.2.2.2.1,
        hpost.2.2.2.2.2.1, hpost.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.2.1,
        fun _ => hpost.2.2.2.2.2.2.2.2.2⟩
      rw [cursor_resume_readLane_none rfl, stripEmptyCodes_append, stripEmptyCodes_append, hpost.2.2.1]
      simp [stripEmptyCodes, isEmptyCode]
  | afterP1Load i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨ht2, hiter⟩ := hregs
      have hent := cursor_enter_int_scalar (s := s) hinv (by simpa [zeroExpectedRet] using hret)
      let s1 := s.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int))
      let s2 := s1.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (1 : Int))
      have hstepVal : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))] s1 = some s2 := by
        rw [stepPrefixCode_assign (by simp [evalOp, s1, BlockState.setReg]; rfl)]; rfl
      have hiter2 : IterRegs cfgOneWarpTwoSplits t 0 s2 := by
        have h := hiter; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [s2, s1, BlockState.setReg, h35_r] using h
      let codeVal : List Stmt := [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]
      obtain ⟨cut, rest, hvwA, hpost⟩ := hp1After ⟨s2, codeVal⟩ { pc with work := [], returned := none } 1
        hws hinv hrl hcta rfl hiter2 (by simp [s2, BlockState.setReg])
      have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterP1Load 0))
          ⟨s1, []⟩ { pc with work := [], returned := none } = some cut := by
        simp only [phaseWork, visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
          Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hproc, hsb0, String.reduceAppend, Nat.reduceAdd, hstepVal, Option.bind_some, guard_true]
        exact hvwA
      refine ⟨cut, hprep_of_vw s1 cut hent hvw, ?_⟩
      simp only [zeroCutSpec]
      by_cases ht1 : t = 1
      · rw [if_pos ht1] at hpost ⊢
        exact ⟨rest, hpost.1, fun vs _ => hpost.2.1 vs, hpost.2.2.1, hpost.2.2.2.1, hpost.2.2.2.2.1,
          hpost.2.2.2.2.2.1, hpost.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.1, ht1,
          hpost.2.2.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.2.2⟩
      · rw [if_neg ht1] at hpost ⊢
        exact ⟨rest, hpost.1, fun vs _ => hpost.2.1 vs, hpost.2.2.1, hpost.2.2.2.1, hpost.2.2.2.2.1,
          hpost.2.2.2.2.2.1, hpost.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.1,
          hpost.2.2.2.2.2.2.2.2.1, fun _ => hpost.2.2.2.2.2.2.2.2.2⟩
  | afterP1Store i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨_, hiter, hptgt⟩ := hregs
      have hent := cursor_enter_none (s := s) hinv hret
      have hlsSy := lowerSite_sync (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle)
        (t := t) (show t < cfgOneWarpTwoSplits.threadCount by show t < 1 * 32; omega) hws
        (pc := { pc with work := [], returned := none }) (state := s) (id := 42)
        (st := cfgOneWarpTwoSplits.storage)
      let rest : Cursor :=
        { pc with
          returned := none, ctaPhase := pc.ctaPhase + 1,
          work := [.emit (syncWaitGroup cfgOneWarpTwoSplits (pc.ctaPhase + 1))] ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 3)] ++
            [.iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      let cut : CutResult := ⟨⟨s, []⟩, some (syncArrGroup cfgOneWarpTwoSplits, rest)⟩
      have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterP1Store 0))
          ⟨s, []⟩ { pc with work := [], returned := none } = some cut := by
        have hbd2 : cfgOneWarpTwoSplits.bodyNodes.drop 2 =
            .site (mkSyncSite 42 cfgOneWarpTwoSplits.storage) :: cfgOneWarpTwoSplits.bodyNodes.drop 3 := rfl
        simp only [phaseWork, visitWork]; rw [hbd2]
        simp only [visitNodes, visitNode, hlsSy, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          Option.bind_some, visitSite, List.append_assoc]; rfl
      refine ⟨cut, hprep_of_vw s cut hent hvw, rest, rfl, fun _ _ => cursor_resume_readLane_none rfl,
        by rw [cursor_resume_readLane_none rfl]; simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneBd3, hcta]; simp [isEmptyCode, phaseWork, syncWaitGroup, LanePhase.arrivals],
        hws, hinv, hrl, by rw [cursor_resume_readLane_none rfl]; simp [rest, hcta, LanePhase.arrivals], rfl, hiter, fun _ => hptgt⟩
  | beforeB1Wait i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨hiter, hptgt⟩ := hregs
      have hent := cursor_enter_none (s := s) hinv hret
      let rest : Cursor :=
        { pc with
          returned := none,
          work := [.code (cfgOneWarpTwoSplits.bodyNodes.drop 3),
                   .iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      let cut : CutResult := ⟨⟨s, []⟩, some (syncWaitGroup cfgOneWarpTwoSplits 1, rest)⟩
      have hprep := hprep_of_vw s cut hent (by simp [phaseWork, visitWork, cut, rest])
      refine ⟨cut, hprep, rest, rfl, fun _ _ => cursor_resume_readLane_none rfl,
        by rw [cursor_resume_readLane_none rfl]; simp only [rest, stripEmptyCodes, List.filter, hneBd3]; simp [isEmptyCode, phaseWork],
        hws, hinv, hrl, hcta, rfl, hiter, hptgt⟩
  | afterB1Wait i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨hiter, hptgt⟩ := hregs
      have hent := cursor_enter_none (s := s) hinv hret
      let s1 := (s.setReg "vt_dist_proc_0_num_tiles_this_iter" .int [] (Tile.scalar (1 : Int))).setReg
          "__triton_dist_control_9_0_58_0_2_0_6_condition" .bool [] (Tile.scalar Bool.true)
      have hstep1 : stepPrefixCode
          [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
             (minIntOp (.castNatToInt (.constNat 1))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                 (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1))))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
             (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] s = some s1 := by
        rw [stepPrefixCode_assign (by
          have htot' : s.regs .int [] "vt_dist_proc_0_total_tiles" = some (Tile.scalar (1 : Int)) := by
            have := hiter.1.2.2.2.2.1; rw [hproc, htotCfg0] at this; exact this
          have hi' : s.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
            have := hiter.2.1; rw [hproc] at this; exact this
          rw [evalOp_minIntOp (by simp [evalOp, -Tile.scalar_eta, Tile.scalar]; rfl)
            (by simp [evalOp, htot', hi', Tile.bop, NumericDType.mul, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)])]
        rw [stepPrefixCode_assign (by
          have hw' : s.regs .nat [] "vt_dist_proc_0_warp_id" = some (Tile.scalar 0) := by
            have := hiter.1.2.2.2.1; rw [hproc, hw0] at this; exact this
          simp [evalOp, BlockState.setReg, hw', Tile.bop, Tile.cop, ComparableDType.eq, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      let lLt1 : Bool := decide ((t : Int) < 1)
      let s2 := s1.setReg "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" .bool [] (Tile.scalar lLt1)
      have hstep2 : stepPrefixCode
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] s1 = some s2 := by
        rw [stepPrefixCode_assign (by
          have hl' : s.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
            have := hiter.1.2.2.1; rw [hproc, hlEq] at this; exact this
          simp [evalOp, s1, BlockState.setReg, hl', Tile.bop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, lLt1]; rfl)]
        rfl
      have hiter2 : IterRegs cfgOneWarpTwoSplits t 0 s2 := by
        have h := hiter; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [s2, s1, BlockState.setReg] using h
      have hcond1 : s1.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.true) := by
        simp [s1, BlockState.setReg]
      by_cases ht0 : t = 0
      · have hlB : lLt1 = Bool.true := by simp [lLt1, ht0]
        let s3 := s2.setReg (siteReg 43 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", 0))
        have hstep3 : stepPrefixCode
            [.assign .ptr [] (siteReg 43 "_arg0")
              (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                  (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))] s2 = some s3 := by
          rw [stepPrefixCode_assign (by
            have hl' : s2.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar 0) := by
              have := hiter2.1.2.2.1; rw [hproc, hlEq, ht0] at this; exact this
            have hi' : s2.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
              have := hiter2.2.1; rw [hproc] at this; exact this
            simp [evalOp, hi', hl', Tile.bop, NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
          simp only [stepPrefixCode, s3, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
        have hlsLd := lowerSite_load (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle) (t := t)
          (pc := { pc with work := [], returned := none }) (state := s3) (id := 43)
          (st := cfgOneWarpTwoSplits.storage) (r := cfgOneWarpTwoSplits.psum) (off := 0)
          (by simp [s3, BlockState.setReg, cfgOneWarpTwoSplits, ScanConfig.ofV1])
        rw [cfgOneWarpTwoSplits.psumGlobal] at hlsLd
        let rest : Cursor :=
          { pc with
            returned := none,
            work := ((([] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]]]) ++
              [.code (match cfgOneWarpTwoSplits.bodyNodes.drop 3 with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => [])]) ++
              [.code (cfgOneWarpTwoSplits.bodyNodes.drop 5)]) ++
              [.iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
        let codeLd : List Stmt :=
          ([.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
              (minIntOp (.castNatToInt (.constNat 1))
                (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                  (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1))))),
            .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
              (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] ++
           [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]) ++
           [.assign .ptr [] (siteReg 43 "_arg0")
              (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1)))
                  (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))]
        have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterB1Wait 0))
            ⟨s, []⟩ { pc with work := [], returned := none } = some ⟨⟨s3, codeLd⟩, some (loadSiteGroup 43 (cfgOneWarpTwoSplits.psumAddr 0), rest)⟩ := by
          have hcond2 : s2.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" = some (Tile.scalar Bool.true) := by
            simp [s2, BlockState.setReg, hlB]
          simp only [phaseWork, ScanConfig.bodyNodes, scanSpecLoopBody, List.drop, visitWork, visitNodes, visitNode,
            hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true, Bool.false_eq_true,
            Prefix.run, noAtomicStmts, noAtomicStmt, hstep1, hcond1, Tile.scalar, ↓reduceIte,
            hstep2, hcond2, hstep3, hlsLd, visitSite, Option.bind_some, guard_true]
          rfl
        let cut : CutResult := ⟨⟨s3, codeLd⟩, some (loadSiteGroup 43 (cfgOneWarpTwoSplits.psumAddr 0), rest)⟩
        refine ⟨cut, hprep_of_vw s cut hent hvw, ?_⟩
        simp only [zeroCutSpec, if_pos ht0]
        refine ⟨rest, rfl, ?_⟩
        rw [cursor_resume_loadSiteGroup (pc := rest) hrl]
        refine ⟨(fun _ h => by cases h), ?_, hws, hinv, rfl, hcta, rfl, ht0, ?_,
          (by simp [cut, s3, s2, s1, BlockState.setReg, h43_0]),
          (by simp [cut, s3, s2, s1, BlockState.setReg, h43_0, hptgt (by omega)])⟩
        · simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter,
            hneP2A, hneBd5]
          simp [isEmptyCode, phaseWork]; exact ⟨⟨rfl, rfl⟩, rfl⟩
        · have h := hiter2; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [cut, s3, BlockState.setReg, h43_0] using h
      · have hlB : lLt1 = Bool.false := by simp [lLt1]; omega
        let sZ := s2.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (0 : Int))
        have hstepZ : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op] s2 = some sZ := by
          rw [stepPrefixCode_assign (evalOp_cast0Int32Op s2)]; rfl
        have hiterZ : IterRegs cfgOneWarpTwoSplits t 0 sZ := by
          have h := hiter2; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [sZ, BlockState.setReg] using h
        let code1 : List Stmt :=
          [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
             (minIntOp (.castNatToInt (.constNat 1))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                 (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 1))))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
             (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))]
        let codeZ : List Stmt :=
          (code1 ++
            [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]) ++
            [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op]
        obtain ⟨cut, rest, hvwA, hpost⟩ := hp2After ⟨sZ, codeZ⟩ { pc with work := [], returned := none } 0
          hws hinv hrl hcta rfl hiterZ (by simp [sZ, s2, s1, BlockState.setReg])
          (by simp [sZ, BlockState.setReg]) (fun ht2 => by simp [sZ, s2, s1, BlockState.setReg, hptgt ht2])
        rw [if_neg ht0] at hpost
        have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterB1Wait 0))
            ⟨s, []⟩ { pc with work := [], returned := none } = some cut := by
          have hcond2 : s2.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" = some (Tile.scalar Bool.false) := by
            simp [s2, BlockState.setReg, hlB]
          let y2Pre : List Node := match cfgOneWarpTwoSplits.bodyNodes.drop 3 with | _ :: .branch _ y _ :: _ => y.take 2 | _ => []
          let y2Post : List Node := match cfgOneWarpTwoSplits.bodyNodes.drop 3 with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => []
          have hbd3Split : cfgOneWarpTwoSplits.bodyNodes.drop 3 =
              [.code code1,
               .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" (y2Pre ++ y2Post) []] ++
               cfgOneWarpTwoSplits.bodyNodes.drop 5 := rfl
          have hy2Pre : visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) y2Pre ⟨s1, code1⟩ { pc with work := [], returned := none } =
              some (Advance.more ⟨sZ, codeZ⟩ { pc with work := [], returned := none }) := by
            simp only [y2Pre, ScanConfig.bodyNodes, scanSpecLoopBody, List.take, List.drop,
              hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
              visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, Bool.false_eq_true,
              Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
              hstep2, hcond2, Tile.scalar, ↓reduceIte, hstepZ]
            rfl
          have hnodesApp' : ∀ (a b : List Node) (evA : Prefix) (pcA : Cursor) (evB : Prefix) (pcB : Cursor),
              visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) a evA pcA = some (Advance.more evB pcB) →
              visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (a ++ b) evA pcA =
                visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) b evB pcB := by
            intro a; induction a with
            | nil => intro _ _ _ _ _ h; simp [visitNodes] at h; rcases h with ⟨rfl, rfl⟩; rfl
            | cons x xs ih =>
              intro b evA pcA evB pcB h
              simp only [List.cons_append, visitNodes] at h ⊢
              obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h; simp only [ha1, Bind.bind, Option.bind]
              cases a1 with | cut _ _ _ => cases h | more p k => exact ih b p k evB pcB h
          simp only [phaseWork, visitWork]; rw [hbd3Split]
          simp only [List.cons_append, List.nil_append, visitNodes, visitNode, code1,
            Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
            hstep1, hcond1, Tile.scalar, ↓reduceIte]
          rw [hnodesApp' _ _ _ _ _ _ hy2Pre]
          have hy2p : y2Post = (match phaseWork cfgOneWarpTwoSplits (.afterP2Load 0) with | _ :: .code xs :: _ => xs | _ => []) := rfl
          rw [hy2p]
          simp only [phaseWork, List.drop, visitWork, Bind.bind, Option.bind, Pure.pure, Option.pure_def] at hvwA ⊢
          cases h1 : visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) _ ⟨sZ, codeZ⟩ { pc with work := [], returned := none } with
          | none => rw [h1] at hvwA; cases hvwA
          | some a1 =>
            rw [h1] at hvwA
            cases a1 with
            | cut p evt k => simp only [Option.some.injEq] at hvwA ⊢; subst hvwA; simp [List.append_assoc]
            | more p1 k1 =>
              simp only at hvwA ⊢
              cases h2 : visitNodes (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (cfgOneWarpTwoSplits.bodyNodes.drop 5) p1 k1 with
              | none => rw [h2] at hvwA; cases hvwA
              | some a2 =>
                rw [h2] at hvwA
                cases a2 with
                | cut p evt k => simp only [Option.some.injEq] at hvwA ⊢; subst hvwA; simp [List.append_assoc]
                | more p2 k2 => exact hvwA
        refine ⟨cut, hprep_of_vw s cut hent hvw, ?_⟩
        simp only [zeroCutSpec, ht0, ↓reduceIte]
        exact ⟨rest, hpost.1, fun vs _ => hpost.2.1 vs, hpost.2.2.1, hpost.2.2.2.1, hpost.2.2.2.2.1,
          hpost.2.2.2.2.2.1, hpost.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.2.1,
          hpost.2.2.2.2.2.2.2.2.2⟩
  | afterP2Load i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨ht0, hiter, hnti, hptgt⟩ := hregs
      have hent := cursor_enter_int_scalar (s := s) hinv (by simpa [zeroExpectedRet] using hret)
      let s1 := s.setReg (siteReg 43 "_result") .int [] (Tile.scalar (1 : Int))
      let s2 := s1.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (1 : Int))
      have hstepVal : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))] s1 = some s2 := by
        rw [stepPrefixCode_assign (by simp [evalOp, s1, BlockState.setReg]; rfl)]; rfl
      have hiter2 : IterRegs cfgOneWarpTwoSplits t 0 s2 := by
        have h := hiter; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [s2, s1, BlockState.setReg, h43_r] using h
      let codeVal : List Stmt := [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]
      obtain ⟨cut, rest, hvwA, hpost⟩ := hp2After ⟨s2, codeVal⟩ { pc with work := [], returned := none } 1
        hws hinv hrl hcta rfl hiter2 (by simp [s2, s1, BlockState.setReg, h43_r, hnti])
        (by simp [s2, BlockState.setReg]) (fun _ => by simp [s2, s1, BlockState.setReg, h43_r, hptgt])
      rw [if_pos ht0] at hpost
      have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterP2Load 0))
          ⟨s1, []⟩ { pc with work := [], returned := none } = some cut := by
        simp only [phaseWork, visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
          Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hproc, hsb0, String.reduceAppend, Nat.reduceAdd, hstepVal, Option.bind_some, guard_true]
        exact hvwA
      refine ⟨cut, hprep_of_vw s1 cut hent hvw, rest, hpost.1, fun vs _ => hpost.2.1 vs,
        hpost.2.2.1, hpost.2.2.2.1, hpost.2.2.2.2.1, hpost.2.2.2.2.2.1, hpost.2.2.2.2.2.2.1,
        hpost.2.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.2.1, hpost.2.2.2.2.2.2.2.2.2⟩
  | afterP2Store i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨hiter, hptgt⟩ := hregs
      have hent := cursor_enter_none (s := s) hinv hret
      have hlsSy := lowerSite_sync (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle)
        (t := t) (show t < cfgOneWarpTwoSplits.threadCount by show t < 1 * 32; omega) hws
        (pc := { pc with work := [], returned := none }) (state := s) (id := 51)
        (st := cfgOneWarpTwoSplits.storage)
      let rest : Cursor :=
        { pc with
          returned := none, ctaPhase := pc.ctaPhase + 1,
          work := [.emit (syncWaitGroup cfgOneWarpTwoSplits (pc.ctaPhase + 1))] ++
            [.code (cfgOneWarpTwoSplits.bodyNodes.drop 6)] ++
            [.iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      let cut : CutResult := ⟨⟨s, []⟩, some (syncArrGroup cfgOneWarpTwoSplits, rest)⟩
      have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterP2Store 0))
          ⟨s, []⟩ { pc with work := [], returned := none } = some cut := by
        have hbd5 : cfgOneWarpTwoSplits.bodyNodes.drop 5 =
            .site (mkSyncSite 51 cfgOneWarpTwoSplits.storage) :: cfgOneWarpTwoSplits.bodyNodes.drop 6 := rfl
        simp only [phaseWork, visitWork]; rw [hbd5]
        simp only [visitNodes, visitNode, hlsSy, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          Option.bind_some, visitSite, List.append_assoc]; rfl
      refine ⟨cut, hprep_of_vw s cut hent hvw, rest, rfl, fun _ _ => cursor_resume_readLane_none rfl,
        by rw [cursor_resume_readLane_none rfl]; simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneBd6, hcta]; simp [isEmptyCode, phaseWork, syncWaitGroup, LanePhase.arrivals],
        hws, hinv, hrl, by rw [cursor_resume_readLane_none rfl]; simp [rest, hcta, LanePhase.arrivals], rfl, hiter, hptgt⟩
  | beforeB2Wait i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨hiter, hptgt⟩ := hregs
      have hent := cursor_enter_none (s := s) hinv hret
      let rest : Cursor :=
        { pc with
          returned := none,
          work := [.code (cfgOneWarpTwoSplits.bodyNodes.drop 6),
                   .iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
      let cut : CutResult := ⟨⟨s, []⟩, some (syncWaitGroup cfgOneWarpTwoSplits 2, rest)⟩
      have hprep := hprep_of_vw s cut hent (by simp [phaseWork, visitWork, cut, rest])
      refine ⟨cut, hprep, rest, rfl, fun _ _ => cursor_resume_readLane_none rfl,
        by rw [cursor_resume_readLane_none rfl]; simp only [rest, stripEmptyCodes, List.filter, hneBd6]; simp [isEmptyCode, phaseWork],
        hws, hinv, hrl, hcta, rfl, hiter, hptgt⟩
  | afterB2Wait i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      obtain ⟨hiter, hptgt⟩ := hregs
      have hent := cursor_enter_none (s := s) hinv hret
      let lLt2 : Bool := decide ((t : Int) < 2)
      let s1 := s.setReg "__triton_dist_control_9_0_58_0_2_0_8_condition" .bool [] (Tile.scalar lLt2)
      have hstep1 : stepPrefixCode
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_valid_len"))] s = some s1 := by
        rw [stepPrefixCode_assign (by
          have hl' : s.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
            have := hiter.1.2.2.1; rw [hproc, hlEq] at this; exact this
          have hvl' : s.regs .int [] "vt_dist_proc_0_valid_len" = some (Tile.scalar (2 : Int)) := by
            have := hiter.2.2.2.2; rw [hproc] at this; simpa [cfgOneWarpTwoSplits, ScanConfig.ofV1, ScanConfig.nsplits, hw0] using this
          simp [evalOp, hl', hvl', Tile.bop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, lLt2]; rfl)]
        rfl
      by_cases ht2 : t < 2
      · have hlB : lLt2 = Bool.true := by simp [lLt2]; omega
        let s2 := s1.setReg "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition" .bool [] (Tile.scalar Bool.false)
        have hstep2 : stepPrefixCode
            [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition"
              (.gt .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 0))] s1 = some s2 := by
          rw [stepPrefixCode_assign (by
            have hwt : s.regs .int [] "vt_dist_proc_0_warp_task_id" = some (Tile.scalar (0 : Int)) := by
              have := hiter.2.2.1; rw [hproc] at this; simpa [cfgOneWarpTwoSplits, ScanConfig.ofV1, hw0] using this
            simp [evalOp, s1, BlockState.setReg, hwt, Tile.bop, Tile.cop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rfl
        let s3 := (s2.setReg (siteReg 53 "_arg0") .ptr [] (Tile.scalar ("local_split_offset", t))).setReg
            (siteReg 53 "_arg1") .int [] (Tile.scalar (0 : Int))
        have hstep3 : stepPrefixCode
            [.assign .ptr [] (siteReg 53 "_arg0")
               (.ptrAdd .nil (.ptrBase ("local_split_offset" : RegionName))
                 (.castIntToNat (.add .int .nil (.ref .int [] "vt_dist_proc_0_tile_start")
                   (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
             .assign .int [] (siteReg 53 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_target")] s2 = some s3 := by
          rw [stepPrefixCode_assign (by
            have hl' : s.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
              have := hiter.1.2.2.1; rw [hproc, hlEq] at this; exact this
            have hts' : s.regs .int [] "vt_dist_proc_0_tile_start" = some (Tile.scalar (0 : Int)) := by
              have := hiter.2.2.2.1; rw [hproc] at this; simpa [cfgOneWarpTwoSplits, ScanConfig.ofV1, hw0] using this
            simp [evalOp, s2, s1, BlockState.setReg, hl', hts', Tile.bop, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rw [stepPrefixCode_assign (by simp [evalOp, s2, s1, BlockState.setReg, h53_0, hptgt ht2]; rfl)]
          simp only [stepPrefixCode, s3, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
        have hlsSt := lowerSite_store (cfg := cfgOneWarpTwoSplits) (oracle := zeroShflOracle) (t := t)
          (pc := { pc with work := [], returned := none }) (state := s3) (id := 53)
          (st := cfgOneWarpTwoSplits.storage) (r := cfgOneWarpTwoSplits.loc) (off := t) (v := 0)
          (by simp [s3, BlockState.setReg, h53_0, h53_1, cfgOneWarpTwoSplits, ScanConfig.ofV1]) (by simp [s3, BlockState.setReg])
        rw [cfgOneWarpTwoSplits.locGlobal] at hlsSt
        let rest : Cursor :=
          { pc with
            returned := none,
            work := (([] ++ [.code []]) ++ [.code []]) ++
              [.iterations (iterBindingsFrom cfgOneWarpTwoSplits 1) cfgOneWarpTwoSplits.bodyNodes] }
        let codeSt : List Stmt :=
          ([.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_valid_len"))] ++
           [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition"
              (.gt .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 0))]) ++
           [.assign .ptr [] (siteReg 53 "_arg0")
              (.ptrAdd .nil (.ptrBase ("local_split_offset" : RegionName))
                (.castIntToNat (.add .int .nil (.ref .int [] "vt_dist_proc_0_tile_start")
                  (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
            .assign .int [] (siteReg 53 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_target")]
        have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterB2Wait 0))
            ⟨s, []⟩ { pc with work := [], returned := none } = some ⟨⟨s3, codeSt⟩, some (storeSiteGroup 53 (cfgOneWarpTwoSplits.locAddr t) 0, rest)⟩ := by
          have hcond1 : s1.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition" = some (Tile.scalar Bool.true) := by
            simp [s1, BlockState.setReg, hlB]
          have hcond2 : s2.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition" = some (Tile.scalar Bool.false) := by
            simp [s2, BlockState.setReg]
          simp only [phaseWork, ScanConfig.bodyNodes, scanSpecLoopBody, List.drop, visitWork, visitNodes, visitNode,
            hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true, Bool.false_eq_true,
            Prefix.run, noAtomicStmts, noAtomicStmt, hstep1, hcond1, Tile.scalar, ↓reduceIte,
            hstep2, hcond2, hstep3, hlsSt, visitSite, Option.bind_some, guard_true]
          rfl
        let cut : CutResult := ⟨⟨s3, codeSt⟩, some (storeSiteGroup 53 (cfgOneWarpTwoSplits.locAddr t) 0, rest)⟩
        refine ⟨cut, hprep_of_vw s cut hent hvw, ?_⟩
        simp only [zeroCutSpec, if_pos ht2]
        refine ⟨rest, rfl, ?_⟩
        rw [cursor_resume_readLane_none rfl]
        refine ⟨fun _ _ => cursor_resume_readLane_none rfl,
          by simp [rest, stripEmptyCodes, isEmptyCode, phaseWork],
          hws, hinv, hrl, by simpa [LanePhase.arrivals] using hcta, rfl, ?_⟩
        have h := hiter.1; simp only [BaseRegs, hproc, hprocNext] at h ⊢
        simpa [cut, s3, s2, s1, BlockState.setReg, h53_0, h53_1] using h
      · have hlB : lLt2 = Bool.false := by simp [lLt2]; omega
        let codeFin : List Stmt :=
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_valid_len"))]
        have hvw : visitWork (cfgOneWarpTwoSplits.laneArgs zeroShflOracle t) (phaseWork cfgOneWarpTwoSplits (.afterB2Wait 0))
            ⟨s, []⟩ { pc with work := [], returned := none } = some ⟨⟨s1, codeFin⟩, none⟩ := by
          have hcond1 : s1.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition" = some (Tile.scalar Bool.false) := by
            simp [s1, BlockState.setReg, hlB]
          simp only [phaseWork, ScanConfig.bodyNodes, scanSpecLoopBody, List.drop, visitWork, visitNodes, visitNode,
            hproc, hprocNext, hctrl0, hhb0, hsb0, hpsum0, hloc0, hnw0, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true, Bool.false_eq_true,
            Prefix.run, noAtomicStmts, noAtomicStmt, hstep1, hcond1, Tile.scalar, ↓reduceIte,
            hitEmpty, visitIterations, Option.bind_some, guard_true]
          rfl
        let cut : CutResult := ⟨⟨s1, codeFin⟩, none⟩
        refine ⟨cut, hprep_of_vw s cut hent hvw, ?_⟩
        simp [zeroCutSpec, ht2, cut]
  | afterP3Store i =>
    cases i with
    | succ _ => exact False.elim hregs
    | zero =>
      have hent := cursor_enter_none (s := s) hinv hret
      let cut : CutResult := ⟨⟨s, []⟩, none⟩
      have hprep := hprep_of_vw s cut hent (by
        simp [phaseWork, visitWork, hitEmpty, visitIterations, cut])
      exact ⟨cut, hprep, rfl⟩
  | afterP2Carry _ | afterP3Carry _ => exact False.elim hregs

/-! ## Reusable single-cut execution helpers for concrete `Launch ScanCursor` runs -/

private theorem sameLocal_trans {a : Agent} {m1 m2 m3 : DistState}
    (h12 : DistState.SameLocal a m1 m2) (h23 : DistState.SameLocal a m2 m3) :
    DistState.SameLocal a m1 m3 := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have r1 := congrArg BlockState.regs h12; have p1 := congrArg BlockState.pids h12
  have u1 := congrArg BlockState.undef h12; have n1 := congrArg BlockState.numPids h12
  have r2 := congrArg BlockState.regs h23; have p2 := congrArg BlockState.pids h23
  have u2 := congrArg BlockState.undef h23; have n2 := congrArg BlockState.numPids h23
  cases hx : m1.view a; cases hy : m2.view a; cases hz : m3.view a
  rw [hx, hy] at r1 p1 u1 n1; rw [hy, hz] at r2 p2 u2 n2
  dsimp only at r1 p1 u1 n1 r2 p2 u2 n2
  cases r1; cases p1; cases u1; cases n1; cases r2; cases p2; cases u2; cases n2; rfl

private theorem sameLocal_refl {a : Agent} (m : DistState) : DistState.SameLocal a m m := by
  unfold DistState.SameLocal; cases m.view a; rfl

private theorem sameLocal_regs {a : Agent} {m1 m2 : DistState} (h : DistState.SameLocal a m1 m2) :
    (m2.view a).regs = (m1.view a).regs := (congrArg BlockState.regs h).symm

/-- Execute one `segment` + `fire` (or `segment` to finish) for lane `t` in ANY launch whose
program at `.thread cfg.cta 0 t` is `scanLaneProgram cfg oracle (.thread cfg.cta 0 t)` and
whose `symm = fun _ => Bool.true`, `cells = scanCellWrites`, `abstractInitial = fun _ => 0`. -/
private theorem exec_one_cut
    {cfg : ScanConfig} {oracle : WarpPremiseOracle} {launch : Launch ScanCursor}
    {t : Nat} (ht : t < cfg.threadCount)
    (hprog : launch.program (.thread cfg.cta 0 t) = scanLaneProgram cfg oracle (.thread cfg.cta 0 t))
    (hsymm : launch.symm = fun _ => Bool.true)
    (hcells : launch.cells = scanCellWrites)
    {s : Config ScanCursor} {sc : ScanCursor} {cut : CutResult}
    (hpend : s.pending = [])
    (hnoInit : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr)
    (hpc : s.pc (.thread cfg.cta 0 t) = some (.ready sc))
    (hown : sc.owner = .thread cfg.cta 0 t)
    (hprep : sc.cursor.prepare (cfg.laneArgs oracle t) (s.mem.view (.thread cfg.cta 0 t)) = some cut) :
    match cut.next with
    | none =>
      ∃ u, Run launch s [.agent (.thread cfg.cta 0 t)] u ∧
        u.pending = [] ∧ (∀ x ∈ u.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
        u.trace = s.trace ∧
        u.pc (.thread cfg.cta 0 t) = none ∧
        (∀ a ≠ .thread cfg.cta 0 t, u.pc a = s.pc a ∧ DistState.SameLocal a s.mem u.mem) ∧
        (∀ p, u.mem.cell p = s.mem.cell p)
    | some (grp, rest) =>
      ∀ (evKind :
          PSum (Σ' (id : Nat) (r : RegionName) (off : Nat) (v : Int),
              grp = loadSiteGroup id ⟨.global cfg.cta.rank, r, off⟩ ∧
              s.mem.cell ⟨.global cfg.cta.rank, r, off⟩ = .of .int v)
          (PSum (Σ' (id : Nat) (r : RegionName) (off : Nat) (v : Int),
              grp = storeSiteGroup id ⟨.global cfg.cta.rank, r, off⟩ v)
          (PSum (grp = syncArrGroup cfg)
            (Σ' (r : Nat), grp = syncWaitGroup cfg r ∧ r * cfg.threadCount ≤ Counter.value launch.initialCount s.trace cfg.barCounter)))),
        ∃ sc' u, Run launch s [.agent (.thread cfg.cta 0 t), .agent (.thread cfg.cta 0 t)] u ∧
          u.pending = [] ∧ (∀ x ∈ u.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
          u.pc (.thread cfg.cta 0 t) = some (.ready sc') ∧
          sc'.owner = .thread cfg.cta 0 t ∧
          (u.mem.view (.thread cfg.cta 0 t)).regs = cut.evaluated.state.regs ∧
          (∀ a ≠ .thread cfg.cta 0 t, u.pc a = s.pc a ∧ DistState.SameLocal a s.mem u.mem) ∧
          match evKind with
          | .inl ⟨id, r, off, v, _, _⟩ =>
            sc'.cursor = rest.resume grp [some (.of .int v)] ∧
            (∀ p, u.mem.cell p = s.mem.cell p) ∧
            Counter.value launch.initialCount u.trace cfg.barCounter = Counter.value launch.initialCount s.trace cfg.barCounter
          | .inr (.inl ⟨id, r, off, v, _⟩) =>
            sc'.cursor = rest.resume grp [none] ∧
            u.mem.cell ⟨.global cfg.cta.rank, r, off⟩ = .of .int v ∧
            (∀ p ≠ ⟨.global cfg.cta.rank, r, off⟩, u.mem.cell p = s.mem.cell p) ∧
            Counter.value launch.initialCount u.trace cfg.barCounter = Counter.value launch.initialCount s.trace cfg.barCounter
          | .inr (.inr (.inl _)) =>
            sc'.cursor = rest.resume grp [none] ∧
            (∀ p, u.mem.cell p = s.mem.cell p) ∧
            Counter.value launch.initialCount u.trace cfg.barCounter = Counter.value launch.initialCount s.trace cfg.barCounter + 1
          | .inr (.inr (.inr ⟨r, _, _⟩)) =>
            sc'.cursor = rest.resume grp [none] ∧
            (∀ p, u.mem.cell p = s.mem.cell p) ∧
            Counter.value launch.initialCount u.trace cfg.barCounter = Counter.value launch.initialCount s.trace cfg.barCounter := by
  have hprepLoc : prepareLocal (cfg.laneArgs oracle t) sc.cursor s.mem = some cut := by
    have hcta : (cfg.laneArgs oracle t).agent.cta?.isSome = Bool.true := rfl
    unfold prepareLocal
    simp only [hcta, guard, pure, Option.pure_def, ↓reduceIte, Option.bind_some]
    exact hprep
  obtain ⟨mem1, hrun1, hview1, hcell1, hloc1, _⟩ :=
    (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem).2.2.1 cut hprepLoc
  have hre1 := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem).1
  have hwe1 := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem).2.1
  have hsegStep : VeriTile.Dist.step launch s (.agent (.thread cfg.cta 0 t))
      { s with
        mem := mem1, history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅],
        pc := Function.update s.pc (.thread cfg.cta 0 t)
          ((launch.program (.thread cfg.cta 0 t)).next sc s.mem).cursor } := by
    have hre' : ((launch.program (.thread cfg.cta 0 t)).segment sc).reads s.mem = ∅ := by
      rw [hprog]; simpa [scanLaneProgram, ht, hown] using hre1
    have hwe' : ((launch.program (.thread cfg.cta 0 t)).segment sc).writes s.mem = ∅ := by
      rw [hprog]; simpa [scanLaneProgram, ht, hown] using hwe1
    have hstep0 : VeriTile.Dist.step launch s (.agent (.thread cfg.cta 0 t))
        { s with
          mem := mem1,
          history := s.history ++ [.segment (.thread cfg.cta 0 t)
            (((launch.program (.thread cfg.cta 0 t)).segment sc).reads s.mem)
            (((launch.program (.thread cfg.cta 0 t)).segment sc).writes s.mem)],
          pc := Function.update s.pc (.thread cfg.cta 0 t) ((launch.program (.thread cfg.cta 0 t)).next sc s.mem).cursor } := by
      refine .segment (mem := mem1) hpc rfl ?_ ?_ ?_
      · rw [hprog]; simp [scanLaneProgram, ht, hown, agentProgramLocal, ScanConfig.laneArgs]
      · intro p hp; rw [hre', hwe', Set.union_empty] at hp; exact False.elim hp
      · rw [hprog]; simpa [scanLaneProgram, ht, hown] using hrun1
    simpa only [hre', hwe'] using hstep0
  have hview1' : mem1.view (.thread cfg.cta 0 t) = cut.evaluated.state := hview1
  have htr1 : ({ mem := mem1, history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅], pending := s.pending } : Machine).trace = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  cases hcn : cut.next with
  | none =>
    have hnx : (launch.program (.thread cfg.cta 0 t)).next sc s.mem = .finish := by
      rw [hprog]; simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, hown]
      have h1 : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor s.mem = .finish := by
        simp [agentProgramLocal, hprepLoc, hcn]
      split
      · rfl
      · rename_i h; rw [h1] at h; cases h
    refine ⟨_, .cons hsegStep (.nil _), hpend, by rw [htr1]; exact hnoInit, htr1,
      by simp [Function.update_self, hnx, Next.cursor],
      fun a hne => ⟨Function.update_of_ne hne _ _, hloc1 a hne⟩, hcell1⟩
  | some pair =>
    obtain ⟨grp, rest⟩ := pair
    intro evKind
    have hnoInf : ∀ p, ¬ InFlight s.trace p := by
      intro p ⟨tr, hpos, _⟩
      have hz : s.trace.countP (fun x => decide (x.2 = Event.initiate tr)) = 0 := by
        rw [List.countP_eq_zero]; intro x hx; simp [hnoInit x hx tr]
      unfold Transfer.pending at hpos; simp [hz] at hpos
    have hnotPend : ∀ e : Emission, ¬ PendingFence { mem := mem1, history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅], pending := s.pending } e := by
      intro e hp; rcases hp with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hpend] at ho; cases ho)
    have haccG : ∀ r off kind, (Event.access kind ⟨.global cfg.cta.rank, r, off⟩ (.atomic .gpu .relaxed)).AccessibleBy launch.symm (.thread cfg.cta 0 t) := by
      intro r off kind k p m hm
      simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; obtain ⟨_, rfl, _⟩ := hm
      exact ⟨trivial, .inl rfl⟩
    have hdoFire : ∀ (mem2 : DistState) (v2 : Option MemCell),
        grp.tail = [] → (grp.head.emission (.thread cfg.cta 0 t)).actor = .thread cfg.cta 0 t →
        (grp.head.emission (.thread cfg.cta 0 t)).event.AccessibleBy launch.symm (.thread cfg.cta 0 t) →
        Fire launch { mem := mem1, history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅], pending := s.pending }
          (grp.head.emission (.thread cfg.cta 0 t)) mem2 s.pending v2 →
        ∃ sc', Run launch s [.agent (.thread cfg.cta 0 t), .agent (.thread cfg.cta 0 t)]
            { mem := mem2,
              history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅] ++
                [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
              pending := s.pending,
              pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready sc')) } ∧
          sc'.owner = .thread cfg.cta 0 t ∧ sc'.cursor = rest.resume grp [v2] := by
      intro mem2 v2 hgt hact hacc hfire
      let cont : List (Option MemCell) → ScanCursor := fun vs =>
        { owner := .thread cfg.cta 0 t, cursor := rest.resume grp vs,
          noMem := by rw [resume_worksNoMem]; exact (prepare_noMem sc.noMem hprep).2 grp rest hcn,
          valid := by
            have hvg := Cursor.prepare_validWork (by simpa [ScanConfig.laneArgs, hown] using sc.valid) hprep hcn
            exact (Cursor.resume_validWork (.thread cfg.cta 0 t) rest grp vs).mpr hvg.2 }
      have hnx : (launch.program (.thread cfg.cta 0 t)).next sc s.mem =
          .emitGroup (grp.head.emission (.thread cfg.cta 0 t)) [] cont := by
        rw [hprog]; simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, hown]
        have h1 : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor s.mem =
            .emitGroup (grp.head.emission (.thread cfg.cta 0 t)) [] (rest.resume grp) := by
          unfold agentProgramLocal; dsimp only; rw [hprepLoc]; simp [hcn, hgt, ScanConfig.laneArgs]
        split
        · rename_i h; rw [h1] at h; cases h
        · rename_i em rest' k h
          rw [h1] at h; cases h
          rfl
      let mid : Config ScanCursor :=
        { s with
          mem := mem1, history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅],
          pc := Function.update s.pc (.thread cfg.cta 0 t) ((launch.program (.thread cfg.cta 0 t)).next sc s.mem).cursor }
      have hpcMid : mid.pc (.thread cfg.cta 0 t) = some (.waiting (grp.head.emission (.thread cfg.cta 0 t)) [] cont) := by
        simp [mid, Function.update_self, hnx, Next.cursor]
      have hwithin : ∀ y ∈ [grp.head.emission (.thread cfg.cta 0 t)], y.actor.within (.thread cfg.cta 0 t) := by
        intro y hy; simp only [List.mem_singleton] at hy; subst hy; rw [hact]; simp [Agent.within]
      have hmv2 : VeriTile.Dist.step launch mid (.agent (.thread cfg.cta 0 t))
          { mem := mem2, history := mid.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
            pending := s.pending, pc := Function.update mid.pc (.thread cfg.cta 0 t) (some (.ready (cont [v2]))) } :=
        .fire hpcMid hwithin (.cons (by rw [hact]; exact hacc) (fun _ p _ _ => by rw [htr1]; exact hnoInf p) (hnotPend _) hfire (.nil _))
      rw [Function.update_idem] at hmv2
      exact ⟨_, .cons hsegStep (.cons hmv2 (.nil _)), rfl, rfl⟩
    rcases evKind with ⟨id, r, off, v, rfl, hcell⟩ | ⟨id, r, off, v, rfl⟩ | rfl | ⟨r, rfl, hcntGe⟩
    · have hcellM : mem1.cell ⟨.global cfg.cta.rank, r, off⟩ = .of .int v := by rw [hcell1]; exact hcell
      obtain ⟨sc', hr, ho, hc⟩ := hdoFire mem1 (some (.of .int v)) rfl rfl (haccG r off .load)
        (by rw [← hcellM]; exact .load _ _ _)
      have htr2 : ({
          mem := mem1,
          history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅] ++
            [.issued (.thread cfg.cta 0 t) ((loadSiteGroup id ⟨.global cfg.cta.rank, r, off⟩).head.emission (.thread cfg.cta 0 t))],
          pending := s.pending } : Machine).trace =
          s.trace ++ [(.thread cfg.cta 0 t, .access .load ⟨.global cfg.cta.rank, r, off⟩ (.atomic .gpu .relaxed))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, loadSiteGroup, SiteEvent.emission]
      refine ⟨sc', _, hr, hpend, ?_, Function.update_self _ _ _, ho, by rw [hview1'],
        fun a hne => ⟨Function.update_of_ne hne _ _, hloc1 a hne⟩, hc, hcell1, ?_⟩
      · intro x hx tr; rw [htr2] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hnoInit x hx tr
        · simp only [List.mem_singleton] at hx; subst hx; intro h; cases h
      · rw [htr2]; simp [Counter.value, List.foldl_append, Event.bump?]
    · obtain ⟨sc', hr, ho, hc⟩ := hdoFire (scanCellWrites.put mem1 ⟨.global cfg.cta.rank, r, off⟩ (.of .int v))
        none rfl rfl (haccG r off .store) (by rw [← hcells]; exact .store _ _ _ _)
      have htr2 : ({
          mem := scanCellWrites.put mem1 ⟨.global cfg.cta.rank, r, off⟩ (.of .int v),
          history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅] ++
            [.issued (.thread cfg.cta 0 t) ((storeSiteGroup id ⟨.global cfg.cta.rank, r, off⟩ v).head.emission (.thread cfg.cta 0 t))],
          pending := s.pending } : Machine).trace =
          s.trace ++ [(.thread cfg.cta 0 t, .access .store ⟨.global cfg.cta.rank, r, off⟩ (.atomic .gpu .relaxed))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, storeSiteGroup, SiteEvent.emission]
      have hlocPut := scanCellWrites.local_frame mem1 ⟨.global cfg.cta.rank, r, off⟩ (.of .int v)
      refine ⟨sc', _, hr, hpend, ?_, Function.update_self _ _ _, ho,
        by rw [sameLocal_regs (hlocPut _), hview1'],
        fun a hne => ⟨Function.update_of_ne hne _ _, sameLocal_trans (hloc1 a hne) (hlocPut a)⟩,
        hc, scanCellWrites.read_same _ _ _,
        fun p hp => by rw [scanCellWrites.read_other _ _ _ _ hp]; exact hcell1 p, ?_⟩
      · intro x hx tr; rw [htr2] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hnoInit x hx tr
        · simp only [List.mem_singleton] at hx; subst hx; intro h; cases h
      · rw [htr2]; simp [Counter.value, List.foldl_append, Event.bump?]
    · obtain ⟨sc', hr, ho, hc⟩ := hdoFire mem1 none rfl rfl
        (fun _ _ _ hm => by simp [syncArrGroup, SiteEvent.emission, Event.accesses, Bump.accesses, ScanConfig.barCounter] at hm)
        (.bump _ _ (Counter.value launch.initialCount s.trace cfg.barCounter)
          (fun _ => by simp [Machine.count?, ScanConfig.barCounter, htr1]))
      have htr2 : ({
          mem := mem1,
          history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅] ++
            [.issued (.thread cfg.cta 0 t) ((syncArrGroup cfg).head.emission (.thread cfg.cta 0 t))],
          pending := s.pending } : Machine).trace =
          s.trace ++ [(.thread cfg.cta 0 t, .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, syncArrGroup, SiteEvent.emission, ScanConfig.barCounter]
      refine ⟨sc', _, hr, hpend, ?_, Function.update_self _ _ _, ho, by rw [hview1'],
        fun a hne => ⟨Function.update_of_ne hne _ _, hloc1 a hne⟩, hc, hcell1, ?_⟩
      · intro x hx tr; rw [htr2] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hnoInit x hx tr
        · simp only [List.mem_singleton] at hx; subst hx; intro h; cases h
      · rw [htr2]; simp [Counter.value, List.foldl_append, Event.bump?, SignalOp.apply]
    · obtain ⟨sc', hr, ho, hc⟩ := hdoFire mem1 none rfl rfl
        (fun _ _ _ hm => by simp [syncWaitGroup, SiteEvent.emission, Event.accesses, ScanConfig.barCounter] at hm)
        (.wait _ _ _ _ _ (Counter.value launch.initialCount s.trace cfg.barCounter)
          (by simp [Machine.count?, ScanConfig.barCounter, htr1]) hcntGe)
      have htr2 : ({
          mem := mem1,
          history := s.history ++ [.segment (.thread cfg.cta 0 t) ∅ ∅] ++
            [.issued (.thread cfg.cta 0 t) ((syncWaitGroup cfg r).head.emission (.thread cfg.cta 0 t))],
          pending := s.pending } : Machine).trace =
          s.trace ++ [(.thread cfg.cta 0 t, .wait cfg.barCounter .ge (r * cfg.threadCount) (.atomic .cta .acquire))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, syncWaitGroup, SiteEvent.emission, ScanConfig.barCounter]
      refine ⟨sc', _, hr, hpend, ?_, Function.update_self _ _ _, ho, by rw [hview1'],
        fun a hne => ⟨Function.update_of_ne hne _ _, hloc1 a hne⟩, hc, hcell1, ?_⟩
      · intro x hx tr; rw [htr2] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hnoInit x hx tr
        · simp only [List.mem_singleton] at hx; subst hx; intro h; cases h
      · rw [htr2]; simp [Counter.value, List.foldl_append, Event.bump?]

/-- **Must-fail negative control 1 (`wrong_oracle_breaks_compiled_scan`).**
Running the EXACT compiled `scanLanesLaunch` (`cfgOneWarpTwoSplits`, 32 lanes, splits `[1, 1]`)
with `zeroShflOracle` (violating A16 clause 2) admits a completing 32-lane execution whose
final `locAddr 1` cell holds `0 ≠ 1 = Route.exclScan (fun _ => 1) 1`, refuting BOTH
`ImplementsAll` and `Route.ScanGap`! -/
theorem wrong_oracle_breaks_compiled_scan :
    let cfg := cfgOneWarpTwoSplits
    let s0 := mkScanInitState cfg (fun _ => 1)
    let launch := scanLanesLaunch cfg zeroShflOracle .global scanCellWrites
    (∃ sched final, Run launch (launch.initial s0) sched final ∧ Complete final ∧
      final.mem.cell (cfg.locAddr 1) = .of .int 0 ∧
      ¬ Route.ScanGap (memTable cfg final) (fun _ => 1) 2) ∧
    ¬ ImplementsAll launch s0 (fun final =>
      ∀ j < cfg.nsplits, final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan (fun _ => 1) j : Int)) := by
  intro cfg s0 launch
  -- Per-lane predicate at checkpoint `ph` for `cfgOneWarpTwoSplits` under `zeroShflOracle`:
  let laneAt (s : Config ScanCursor) (t : Nat) (ph : Option LanePhase) : Prop :=
    match ph with
    | none => s.pc (.thread cfg.cta 0 t) = none
    | some p => ∃ sc, s.pc (.thread cfg.cta 0 t) = some (.ready sc) ∧ sc.owner = .thread cfg.cta 0 t ∧
        stripEmptyCodes sc.cursor.work = phaseWork cfg p ∧
        sc.cursor.wholeSimt = Bool.true ∧ sc.cursor.invalid = Bool.false ∧
        sc.cursor.readLanes = [] ∧ sc.cursor.ctaPhase = p.arrivals ∧
        sc.cursor.returned = (match p with
          | .afterP1Load 0 => some (⟨siteReg 35 "_result", .int, []⟩, [(0, .of .int 1)])
          | .afterP2Load 0 => some (⟨siteReg 43 "_result", .int, []⟩, [(0, .of .int 1)])
          | _ => none) ∧
        (match p with
          | .beforePrelude => LaneInitRegs cfg (s.mem.view (.thread cfg.cta 0 t))
          | .afterP1Load 0 => t < 2 ∧ IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t))
          | .afterP1Store 0 => t = 1 ∧ IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t)) ∧
              (s.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
          | .beforeB1Wait 0 | .afterB1Wait 0 => IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t)) ∧
              (t < 2 → (s.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
          | .afterP2Load 0 => t = 0 ∧ IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t)) ∧
              (s.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (1 : Int)) ∧
              (s.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int))
          | .afterP2Store 0 | .beforeB2Wait 0 | .afterB2Wait 0 => IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t)) ∧
              (t < 2 → (s.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (0 : Int)))
          | .afterP3Store 0 => BaseRegs cfg t (s.mem.view (.thread cfg.cta 0 t))
          | _ => False)
  have hlaneOther : ∀ {s u : Config ScanCursor} {t : Nat} {ph : Option LanePhase},
      u.pc (.thread cfg.cta 0 t) = s.pc (.thread cfg.cta 0 t) →
      DistState.SameLocal (.thread cfg.cta 0 t) s.mem u.mem →
      laneAt s t ph → laneAt u t ph := by
    intro s u t ph hpc hloc h
    have hregs := sameLocal_regs hloc
    cases ph with
    | none => dsimp only [laneAt] at h ⊢; rw [hpc]; exact h
    | some p =>
      obtain ⟨sc, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := h
      refine ⟨sc, by rw [hpc]; exact h1, h2, h3, h4, h5, h6, h7, h8, ?_⟩
      cases p with
      | beforePrelude => simpa [LaneInitRegs, hregs] using h9
      | afterP1Load i | afterP1Store i | beforeB1Wait i | afterB1Wait i | afterP2Load i
      | afterP2Store i | beforeB2Wait i | afterB2Wait i | afterP3Store i =>
        cases i <;> simpa [IterRegs, BaseRegs, hregs] using h9
      | afterP2Carry _ | afterP3Carry _ => exact False.elim h9
  have hregPres : ∀ {s : Config ScanCursor} {t : Nat} {b : BlockState},
      (s.mem.view (.thread cfg.cta 0 t)).regs = b.regs →
      (LaneInitRegs cfg b → LaneInitRegs cfg (s.mem.view (.thread cfg.cta 0 t))) ∧
      (BaseRegs cfg t b → BaseRegs cfg t (s.mem.view (.thread cfg.cta 0 t))) ∧
      (IterRegs cfg t 0 b → IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t))) := by
    intro s t b hr; exact ⟨by simp [LaneInitRegs, hr], by simp [BaseRegs, hr], by simp [IterRegs, BaseRegs, hr]⟩
  -- Wave 1: advance lanes `0..n-1` from `.beforePrelude` to `.beforeB1Wait 0`!
  have hwave1 : ∀ n ≤ 32, ∃ sch s, Run launch (launch.initial s0) sch s ∧
      s.pending = [] ∧ (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
      (∀ a, s.pc a ≠ none → ∃ t < 32, a = .thread cfg.cta 0 t) ∧
      (∀ t < 32, laneAt s t (if t < n then some (.beforeB1Wait 0) else some .beforePrelude)) ∧
      (∀ j < 2, s.mem.cell (cfg.outsAddr j) = .of .int 1) ∧
      (2 ≤ n → s.mem.cell (cfg.psumAddr 0) = .of .int 1) ∧
      Counter.value launch.initialCount s.trace cfg.barCounter = n := by
    intro n; induction n with
    | zero =>
      intro _
      refine ⟨[], launch.initial s0, .nil _, rfl, (fun _ h => by cases h), ?_, ?_,
        (fun j _ => by simp [Launch.initial, s0, mkScanInitState, ScanConfig.outsAddr]),
        (fun h => by omega), rfl⟩
      · intro a ha
        cases a with
        | thread c g t =>
          cases g with
          | zero =>
            simp only [Launch.initial, launch, scanLanesLaunch, cfg, cfgOneWarpTwoSplits, ScanConfig.threadCount, ScanConfig.ofV1] at ha
            split_ifs at ha with h
            · exact ⟨t, h.2, by rw [h.1]; rfl⟩
            · simp at ha
          | succ _ => simp [Launch.initial, launch, scanLanesLaunch] at ha
        | _ => simp [Launch.initial, launch, scanLanesLaunch] at ha
      · intro t ht
        refine ⟨ScanCursor.start cfg t, by simp [Launch.initial, launch, scanLanesLaunch, cfg, cfgOneWarpTwoSplits, ScanConfig.threadCount, ScanConfig.ofV1, ht],
          rfl, by simp [ScanCursor.start, ScanConfig.startCursor, phaseWork, stripEmptyCodes, isEmptyCode, ScanConfig.compiledNodes, scanSpecNodes, scanSpecPrelude],
          rfl, rfl, rfl, rfl, rfl, (mkScanInitState_valid cfg (fun _ => 1)).laneRegs t (by show t < 1 * 32; omega)⟩
    | succ k ih =>
      intro hk
      obtain ⟨sch, s, hr, hpend, hnoI, honly, hlanes, houts, hpsum, hcnt⟩ := ih (by omega)
      have hkt : k < 32 := by omega
      have hlk := hlanes k hkt; simp only [Nat.lt_irrefl, ↓reduceIte] at hlk
      obtain ⟨sc0, hpc0, hown0, hw0, hws0, hinv0, hrl0, hcta0, hret0, hregs0⟩ := hlk
      obtain ⟨cut0, hprep0, hpost0⟩ := zeroOracle_lane_prepare hkt hw0 hws0 hinv0 hrl0 hcta0 hret0 hregs0
      have hex0 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
        (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend hnoI hpc0 hown0 hprep0
      by_cases hk2 : k < 2
      · simp only [zeroCutSpec, hk2, ↓reduceIte] at hpost0
        obtain ⟨rest0, hcn0, _, hwk1, hws1, hinv1, hrl1, hcta1, hret1, _, hiter1⟩ := hpost0
        rw [hcn0] at hex0
        obtain ⟨sc1, s1, hr1, hpend1, hnoI1, hpc1, hown1, hregs1, hoth1, hcur1, hcell1, hcnt1⟩ :=
          hex0 (.inl ⟨35, "out_splits", k, 1, rfl, houts k hk2⟩)
        rw [← hcur1] at hwk1 hws1 hinv1 hrl1 hcta1 hret1
        obtain ⟨cut1, hprep1, hpost1⟩ := zeroOracle_lane_prepare (ph := .afterP1Load 0) hkt hwk1 hws1 hinv1 hrl1 hcta1 hret1
          ⟨hk2, (hregPres hregs1).2.2 hiter1⟩
        have hex1 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
          (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend1 hnoI1 hpc1 hown1 hprep1
        by_cases hk1 : k = 1
        · simp only [zeroCutSpec, hk1, ↓reduceIte] at hpost1
          obtain ⟨rest1, hcn1, hres1, hwk2, hws2, hinv2, hrl2, hcta2, hret2, _, hiter2, hptgt2⟩ := hpost1
          rw [hcn1] at hex1
          obtain ⟨sc2, s2, hr2, hpend2, hnoI2, hpc2, hown2, hregs2, hoth2, hcur2, hps2, hcell2, hcnt2⟩ :=
            hex1 (.inr (.inl ⟨41, "partial_sum_ptr", 0, 1, rfl⟩))
          rw [hres1 [none] (by simp)] at hcur2; rw [← hcur2] at hwk2 hws2 hinv2 hrl2 hcta2 hret2
          obtain ⟨cut2, hprep2, hpost2⟩ := zeroOracle_lane_prepare (ph := .afterP1Store 0) hkt hwk2 hws2 hinv2 hrl2 hcta2 hret2
            ⟨hk1, by rw [← hk1] at hiter2; exact (hregPres hregs2).2.2 hiter2, by rw [hregs2]; exact hptgt2⟩
          obtain ⟨rest2, hcn2, hres2, hwk3, hws3, hinv3, hrl3, hcta3, hret3, hiter3, hptgt3⟩ := hpost2
          have hex2 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
            (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend2 hnoI2 hpc2 hown2 hprep2
          rw [hcn2] at hex2
          obtain ⟨sc3, s3, hr3, hpend3, hnoI3, hpc3, hown3, hregs3, hoth3, hcur3, hcell3, hcnt3⟩ :=
            hex2 (.inr (.inr (.inl rfl)))
          rw [hres2 [none] (by simp)] at hcur3; rw [← hcur3] at hwk3 hws3 hinv3 hrl3 hcta3 hret3
          refine ⟨_, s3, run_append (run_append (run_append hr hr1) hr2) hr3, hpend3, hnoI3, ?_, ?_, ?_, ?_, by omega⟩
          · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
            · exact ⟨k, hkt, hka⟩
            · rw [(hoth3 a hka).1, (hoth2 a hka).1, (hoth1 a hka).1] at ha; exact honly a ha
          · intro t ht; by_cases htk : t = k
            · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]
              exact ⟨sc3, hpc3, hown3, hwk3, hws3, hinv3, hrl3, hcta3, hret3,
                (hregPres hregs3).2.2 hiter3, fun h => by rw [hregs3]; exact hptgt3 h⟩
            · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
              have hiff : (t < k + 1) ↔ (t < k) := by omega
              simp only [hiff]
              exact hlaneOther (by rw [(hoth3 _ hne).1, (hoth2 _ hne).1, (hoth1 _ hne).1])
                (sameLocal_trans (hoth1 _ hne).2 (sameLocal_trans (hoth2 _ hne).2 (hoth3 _ hne).2)) (hlanes t ht)
          · intro j hj
            rw [hcell3, hcell2 _ (by intro h; have := congrArg Addr.region h; simp [cfg, cfgOneWarpTwoSplits, ScanConfig.outsAddr, ScanConfig.ofV1] at this), hcell1]
            exact houts j hj
          · intro _; rw [hcell3]; exact hps2
        · -- `k = 0`: `afterP1Load 0` -> `syncArr` -> `beforeB1Wait 0`!
          simp only [zeroCutSpec, hk1, ↓reduceIte] at hpost1
          obtain ⟨rest1, hcn1, hres1, hwk2, hws2, hinv2, hrl2, hcta2, hret2, hiter2, hptgt2⟩ := hpost1
          rw [hcn1] at hex1
          obtain ⟨sc2, s2, hr2, hpend2, hnoI2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
            hex1 (.inr (.inr (.inl rfl)))
          rw [hres1 [none] (by simp)] at hcur2; rw [← hcur2] at hwk2 hws2 hinv2 hrl2 hcta2 hret2
          refine ⟨_, s2, run_append (run_append hr hr1) hr2, hpend2, hnoI2, ?_, ?_, ?_, fun h => by omega, by omega⟩
          · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
            · exact ⟨k, hkt, hka⟩
            · rw [(hoth2 a hka).1, (hoth1 a hka).1] at ha; exact honly a ha
          · intro t ht; by_cases htk : t = k
            · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]
              exact ⟨sc2, hpc2, hown2, hwk2, hws2, hinv2, hrl2, hcta2, hret2,
                (hregPres hregs2).2.2 hiter2, fun h => by rw [hregs2]; exact hptgt2 h⟩
            · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
              have hiff : (t < k + 1) ↔ (t < k) := by omega
              simp only [hiff]
              exact hlaneOther (by rw [(hoth2 _ hne).1, (hoth1 _ hne).1])
                (sameLocal_trans (hoth1 _ hne).2 (hoth2 _ hne).2) (hlanes t ht)
          · intro j hj; rw [hcell2, hcell1]; exact houts j hj
      · -- `2 ≤ k`: `beforePrelude` -> `syncArr` -> `beforeB1Wait 0` in 1 cut!
        simp only [zeroCutSpec, hk2, ↓reduceIte] at hpost0
        obtain ⟨rest0, hcn0, hres0, hwk1, hws1, hinv1, hrl1, hcta1, hret1, hiter1, hptgt1⟩ := hpost0
        rw [hcn0] at hex0
        obtain ⟨sc1, s1, hr1, hpend1, hnoI1, hpc1, hown1, hregs1, hoth1, hcur1, hcell1, hcnt1⟩ :=
          hex0 (.inr (.inr (.inl rfl)))
        rw [hres0 [none] (by simp)] at hcur1; rw [← hcur1] at hwk1 hws1 hinv1 hrl1 hcta1 hret1
        refine ⟨_, s1, run_append hr hr1, hpend1, hnoI1, ?_, ?_, fun j hj => by rw [hcell1]; exact houts j hj,
          fun _ => by rw [hcell1]; exact hpsum (by omega), by omega⟩
        · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
          · exact ⟨k, hkt, hka⟩
          · rw [(hoth1 a hka).1] at ha; exact honly a ha
        · intro t ht; by_cases htk : t = k
          · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]
            exact ⟨sc1, hpc1, hown1, hwk1, hws1, hinv1, hrl1, hcta1, hret1,
              (hregPres hregs1).2.2 hiter1, fun h => absurd h hk2⟩
          · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
            have hiff : (t < k + 1) ↔ (t < k) := by omega
            simp only [hiff]
            exact hlaneOther (hoth1 _ hne).1 (hoth1 _ hne).2 (hlanes t ht)
  obtain ⟨sch1, s1, hr1, hpend1, hnoI1, honly1, hlanes1, _, hpsum1, hcnt1⟩ := hwave1 32 (le_refl _)
  -- Wave 2: advance all 32 lanes from `.beforeB1Wait 0` to `.beforeB2Wait 0`!
  have hwave2 : ∀ n ≤ 32, ∃ sch s, Run launch (launch.initial s0) sch s ∧
      s.pending = [] ∧ (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
      (∀ a, s.pc a ≠ none → ∃ t < 32, a = .thread cfg.cta 0 t) ∧
      (∀ t < 32, laneAt s t (if t < n then some (.beforeB2Wait 0) else some (.beforeB1Wait 0))) ∧
      s.mem.cell (cfg.psumAddr 0) = .of .int 1 ∧
      Counter.value launch.initialCount s.trace cfg.barCounter = 32 + n := by
    intro n; induction n with
    | zero =>
      intro _
      refine ⟨sch1, s1, hr1, hpend1, hnoI1, honly1,
        fun t ht => by simpa [ht] using hlanes1 t ht, hpsum1 (by decide), by simpa using hcnt1⟩
    | succ k ih =>
      intro hk
      obtain ⟨sch, s, hr, hpend, hnoI, honly, hlanes, hpsum, hcnt⟩ := ih (by omega)
      have hkt : k < 32 := by omega
      have hlk := hlanes k hkt; simp only [Nat.lt_irrefl, ↓reduceIte] at hlk
      obtain ⟨sc0, hpc0, hown0, hw0, hws0, hinv0, hrl0, hcta0, hret0, hregs0⟩ := hlk
      obtain ⟨cut0, hprep0, hpost0⟩ := zeroOracle_lane_prepare (ph := .beforeB1Wait 0) hkt hw0 hws0 hinv0 hrl0 hcta0 hret0 hregs0
      obtain ⟨rest0, hcn0, hres0, hwk1, hws1, hinv1, hrl1, hcta1, hret1, hiter1, hptgt1⟩ := hpost0
      have hex0 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
        (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend hnoI hpc0 hown0 hprep0
      rw [hcn0] at hex0
      obtain ⟨sc1, s1', hr1', hpend1', hnoI1', hpc1', hown1', hregs1', hoth1', hcur1', hcell1', hcnt1'⟩ :=
        hex0 (.inr (.inr (.inr ⟨1, rfl, by show 1 * (1 * 32) ≤ _; omega⟩)))
      rw [hres0 [none] (by simp)] at hcur1'; rw [← hcur1'] at hwk1 hws1 hinv1 hrl1 hcta1 hret1
      obtain ⟨cut1, hprep1, hpost1⟩ := zeroOracle_lane_prepare (ph := .afterB1Wait 0) hkt hwk1 hws1 hinv1 hrl1 hcta1 hret1
        ⟨(hregPres hregs1').2.2 hiter1, fun h => by rw [hregs1']; exact hptgt1 h⟩
      have hex1 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
        (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend1' hnoI1' hpc1' hown1' hprep1
      by_cases hk0 : k = 0
      · simp only [zeroCutSpec, hk0, ↓reduceIte] at hpost1
        obtain ⟨rest1, hcn1, _, hwk2, hws2, hinv2, hrl2, hcta2, hret2, _, hiter2, hnti2, hptgt2⟩ := hpost1
        rw [hcn1] at hex1
        obtain ⟨sc2, s2, hr2, hpend2, hnoI2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
          hex1 (.inl ⟨43, "partial_sum_ptr", 0, 1, rfl, by rw [hcell1']; exact hpsum⟩)
        rw [← hcur2] at hwk2 hws2 hinv2 hrl2 hcta2 hret2
        obtain ⟨cut2, hprep2, hpost2⟩ := zeroOracle_lane_prepare (ph := .afterP2Load 0) hkt hwk2 hws2 hinv2 hrl2 hcta2 hret2
          ⟨hk0, by have h0 : IterRegs cfg k 0 cut1.evaluated.state := hk0 ▸ hiter2; exact (hregPres hregs2).2.2 h0, by rw [hregs2]; exact hnti2, by rw [hregs2]; exact hptgt2⟩
        obtain ⟨rest2, hcn2, hres2, hwk3, hws3, hinv3, hrl3, hcta3, hret3, hiter3, hptgt3⟩ := hpost2
        have hex2 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
          (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend2 hnoI2 hpc2 hown2 hprep2
        rw [hcn2] at hex2
        obtain ⟨sc3, s3, hr3, hpend3, hnoI3, hpc3, hown3, hregs3, hoth3, hcur3, hps3, _, hcnt3⟩ :=
          hex2 (.inr (.inl ⟨50, "partial_sum_ptr", 0, 1, rfl⟩))
        rw [hres2 [none] (by simp)] at hcur3; rw [← hcur3] at hwk3 hws3 hinv3 hrl3 hcta3 hret3
        obtain ⟨cut3, hprep3, hpost3⟩ := zeroOracle_lane_prepare (ph := .afterP2Store 0) hkt hwk3 hws3 hinv3 hrl3 hcta3 hret3
          ⟨(hregPres hregs3).2.2 hiter3, fun h => by rw [hregs3]; exact hptgt3 h⟩
        obtain ⟨rest3, hcn3, hres3, hwk4, hws4, hinv4, hrl4, hcta4, hret4, hiter4, hptgt4⟩ := hpost3
        have hex3 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
          (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend3 hnoI3 hpc3 hown3 hprep3
        rw [hcn3] at hex3
        obtain ⟨sc4, s4, hr4, hpend4, hnoI4, hpc4, hown4, hregs4, hoth4, hcur4, hcell4, hcnt4⟩ :=
          hex3 (.inr (.inr (.inl rfl)))
        rw [hres3 [none] (by simp)] at hcur4; rw [← hcur4] at hwk4 hws4 hinv4 hrl4 hcta4 hret4
        refine ⟨_, s4, run_append (run_append (run_append (run_append hr hr1') hr2) hr3) hr4, hpend4, hnoI4,
          ?_, ?_, by rw [hcell4]; exact hps3, by omega⟩
        · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
          · exact ⟨k, hkt, hka⟩
          · rw [(hoth4 a hka).1, (hoth3 a hka).1, (hoth2 a hka).1, (hoth1' a hka).1] at ha; exact honly a ha
        · intro t ht; by_cases htk : t = k
          · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]
            exact ⟨sc4, hpc4, hown4, hwk4, hws4, hinv4, hrl4, hcta4, hret4,
              (hregPres hregs4).2.2 hiter4, fun h => by rw [hregs4]; exact hptgt4 h⟩
          · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
            have hiff : (t < k + 1) ↔ (t < k) := by omega
            simp only [hiff]
            exact hlaneOther (by rw [(hoth4 _ hne).1, (hoth3 _ hne).1, (hoth2 _ hne).1, (hoth1' _ hne).1])
              (sameLocal_trans (hoth1' _ hne).2 (sameLocal_trans (hoth2 _ hne).2 (sameLocal_trans (hoth3 _ hne).2 (hoth4 _ hne).2)))
              (hlanes t ht)
      · simp only [zeroCutSpec, hk0, ↓reduceIte] at hpost1
        obtain ⟨rest1, hcn1, hres1, hwk2, hws2, hinv2, hrl2, hcta2, hret2, hiter2, hptgt2⟩ := hpost1
        rw [hcn1] at hex1
        obtain ⟨sc2, s2, hr2, hpend2, hnoI2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
          hex1 (.inr (.inr (.inl rfl)))
        rw [hres1 [none] (by simp)] at hcur2; rw [← hcur2] at hwk2 hws2 hinv2 hrl2 hcta2 hret2
        refine ⟨_, s2, run_append (run_append hr hr1') hr2, hpend2, hnoI2, ?_, ?_,
          by rw [hcell2, hcell1']; exact hpsum, by omega⟩
        · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
          · exact ⟨k, hkt, hka⟩
          · rw [(hoth2 a hka).1, (hoth1' a hka).1] at ha; exact honly a ha
        · intro t ht; by_cases htk : t = k
          · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]
            exact ⟨sc2, hpc2, hown2, hwk2, hws2, hinv2, hrl2, hcta2, hret2,
              (hregPres hregs2).2.2 hiter2, fun h => by rw [hregs2]; exact hptgt2 h⟩
          · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
            have hiff : (t < k + 1) ↔ (t < k) := by omega
            simp only [hiff]
            exact hlaneOther (by rw [(hoth2 _ hne).1, (hoth1' _ hne).1])
              (sameLocal_trans (hoth1' _ hne).2 (hoth2 _ hne).2) (hlanes t ht)
  obtain ⟨sch2, s2, hr2, hpend2, hnoI2, honly2, hlanes2, _, hcnt2⟩ := hwave2 32 (le_refl _)
  -- Wave 3: advance all 32 lanes from `.beforeB2Wait 0` to `none` (`Complete final`)!
  have hwave3 : ∀ n ≤ 32, ∃ sch s, Run launch (launch.initial s0) sch s ∧
      s.pending = [] ∧ (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
      (∀ a, s.pc a ≠ none → ∃ t < 32, a = .thread cfg.cta 0 t) ∧
      (∀ t < 32, laneAt s t (if t < n then none else some (.beforeB2Wait 0))) ∧
      (2 ≤ n → s.mem.cell (cfg.locAddr 1) = .of .int 0) ∧
      (1 ≤ n → s.mem.cell (cfg.locAddr 0) = .of .int 0) ∧
      Counter.value launch.initialCount s.trace cfg.barCounter = 64 := by
    intro n; induction n with
    | zero =>
      intro _
      refine ⟨sch2, s2, hr2, hpend2, hnoI2, honly2,
        fun t ht => by simpa [ht] using hlanes2 t ht, fun h => by omega, fun h => by omega, hcnt2⟩
    | succ k ih =>
      intro hk
      obtain ⟨sch, s, hr, hpend, hnoI, honly, hlanes, hloc1, hloc0, hcnt⟩ := ih (by omega)
      have hkt : k < 32 := by omega
      have hlk := hlanes k hkt; simp only [Nat.lt_irrefl, ↓reduceIte] at hlk
      obtain ⟨sc0, hpc0, hown0, hw0, hws0, hinv0, hrl0, hcta0, hret0, hregs0⟩ := hlk
      obtain ⟨cut0, hprep0, hpost0⟩ := zeroOracle_lane_prepare (ph := .beforeB2Wait 0) hkt hw0 hws0 hinv0 hrl0 hcta0 hret0 hregs0
      obtain ⟨rest0, hcn0, hres0, hwk1, hws1, hinv1, hrl1, hcta1, hret1, hiter1, hptgt1⟩ := hpost0
      have hex0 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
        (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend hnoI hpc0 hown0 hprep0
      rw [hcn0] at hex0
      obtain ⟨sc1, s1', hr1', hpend1', hnoI1', hpc1', hown1', hregs1', hoth1', hcur1', hcell1', hcnt1'⟩ :=
        hex0 (.inr (.inr (.inr ⟨2, rfl, by show 2 * (1 * 32) ≤ _; omega⟩)))
      rw [hres0 [none] (by simp)] at hcur1'; rw [← hcur1'] at hwk1 hws1 hinv1 hrl1 hcta1 hret1
      obtain ⟨cut1, hprep1, hpost1⟩ := zeroOracle_lane_prepare (ph := .afterB2Wait 0) hkt hwk1 hws1 hinv1 hrl1 hcta1 hret1
        ⟨(hregPres hregs1').2.2 hiter1, fun h => by rw [hregs1']; exact hptgt1 h⟩
      have hex1 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
        (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend1' hnoI1' hpc1' hown1' hprep1
      by_cases hk2 : k < 2
      · simp only [zeroCutSpec, hk2, ↓reduceIte] at hpost1
        obtain ⟨rest1, hcn1, hres1, hwk2, hws2, hinv2, hrl2, hcta2, hret2, hbase2⟩ := hpost1
        rw [hcn1] at hex1
        obtain ⟨sc2, s2', hr2', hpend2', hnoI2', hpc2', hown2', hregs2', hoth2', hcur2', hst2, hcell2', hcnt2'⟩ :=
          hex1 (.inr (.inl ⟨53, "local_split_offset", k, 0, rfl⟩))
        rw [hres1 [none] (by simp)] at hcur2'; rw [← hcur2'] at hwk2 hws2 hinv2 hrl2 hcta2 hret2
        obtain ⟨cut2, hprep2, hcn2⟩ := zeroOracle_lane_prepare (ph := .afterP3Store 0) hkt hwk2 hws2 hinv2 hrl2 hcta2 hret2
          ((hregPres hregs2').2.1 hbase2)
        have hex2 := exec_one_cut (cfg := cfg) (oracle := zeroShflOracle) (launch := launch)
          (show k < cfg.threadCount by show k < 1 * 32; omega) rfl rfl rfl hpend2' hnoI2' hpc2' hown2' hprep2
        rw [hcn2] at hex2
        obtain ⟨s3, hr3, hpend3, hnoI3, htr3, hpc3, hoth3, hcell3⟩ := hex2
        refine ⟨_, s3, run_append (run_append (run_append hr hr1') hr2') hr3, hpend3, hnoI3, ?_, ?_, ?_, ?_, by rw [htr3]; omega⟩
        · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
          · exact ⟨k, hkt, hka⟩
          · rw [(hoth3 a hka).1, (hoth2' a hka).1, (hoth1' a hka).1] at ha; exact honly a ha
        · intro t ht; by_cases htk : t = k
          · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]; exact hpc3
          · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
            have hiff : (t < k + 1) ↔ (t < k) := by omega
            simp only [hiff]
            exact hlaneOther (by rw [(hoth3 _ hne).1, (hoth2' _ hne).1, (hoth1' _ hne).1])
              (sameLocal_trans (hoth1' _ hne).2 (sameLocal_trans (hoth2' _ hne).2 (hoth3 _ hne).2)) (hlanes t ht)
        · intro hkge; have hk1 : k = 1 := by omega
          subst hk1; rw [hcell3]; exact hst2
        · intro _
          by_cases hk0 : k = 0
          · subst hk0; rw [hcell3]; exact hst2
          · rw [hcell3, hcell2' _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgOneWarpTwoSplits, ScanConfig.locAddr] at this; omega), hcell1']
            exact hloc0 (by omega)
      · simp only [zeroCutSpec, hk2, ↓reduceIte] at hpost1
        rw [hpost1] at hex1
        obtain ⟨s2', hr2', hpend2', hnoI2', htr2', hpc2', hoth2', hcell2'⟩ := hex1
        refine ⟨_, s2', run_append (run_append hr hr1') hr2', hpend2', hnoI2', ?_, ?_,
          fun _ => by rw [hcell2', hcell1']; exact hloc1 (by omega),
          fun _ => by rw [hcell2', hcell1']; exact hloc0 (by omega), by rw [htr2']; omega⟩
        · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
          · exact ⟨k, hkt, hka⟩
          · rw [(hoth2' a hka).1, (hoth1' a hka).1] at ha; exact honly a ha
        · intro t ht; by_cases htk : t = k
          · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]; exact hpc2'
          · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
            have hiff : (t < k + 1) ↔ (t < k) := by omega
            simp only [hiff]
            exact hlaneOther (by rw [(hoth2' _ hne).1, (hoth1' _ hne).1])
              (sameLocal_trans (hoth1' _ hne).2 (hoth2' _ hne).2) (hlanes t ht)
  obtain ⟨sched, final, hrun, hpend, _, honly, hlanes, hloc1, hloc0, _⟩ := hwave3 32 (le_refl _)
  have hcomp : Complete final := by
    refine ⟨fun a => ?_, fun o ho => by rw [hpend] at ho; cases ho⟩
    by_contra hne
    obtain ⟨t, ht, rfl⟩ := honly a hne
    have hlt := hlanes t ht; simp only [ht, ↓reduceIte] at hlt
    exact hne hlt
  have hcell1 := hloc1 (by decide)
  have hcell0 := hloc0 (by decide)
  have hnotGap : ¬ Route.ScanGap (memTable cfg final) (fun _ => 1) 2 := by
    intro hg
    have h01 := hg 0 (by decide) (by decide)
    dsimp only [memTable] at h01
    rw [hcell0, hcell1] at h01
    simp [MemCell.readAs, MemCell.of] at h01
  refine ⟨⟨sched, final, hrun, hcomp, hcell1, hnotGap⟩, fun himp => ?_⟩
  have h1 := himp.2 sched final hrun hcomp 1 (by decide)
  rw [hcell1] at h1
  have hval : Route.exclScan (fun _ => 1) 1 = 1 := by decide
  rw [hval] at h1
  cases h1

/-! ## 3. Negative control 2: missing `__syncthreads()` barrier (D2:75) breaks `ImplementsAll` -/

/-- Exact compiled flat-scan loop body with Barrier 1 (`mkSyncSite (s + 11)`, D2:75) deleted! -/
def noBarrierLoopBody (L : ScanLayout) (loc psum : RegionName) (warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let body := scanSpecLoopBody L loc psum warps storage
  body.take 2 ++ body.drop 3

/-- Exact compiled flat-scan nodes with Barrier 1 (`__syncthreads()`, D2:75) deleted. -/
def noBarrierScanNodes (cfg : ScanConfig) : List Node :=
  let L := cfg.layout
  scanSpecPrelude L cfg.align cfg.storage ++
    [.branch (L.ctrl ++ "_condition")
      [.code [.assign .int [] (L.proc ++ "total_tiles") (cdivIntOp (.ref .int [] (L.procNext ++ "nsplits")) 32),
              .assign .int [] (L.proc ++ "iters") (cdivIntOp (.ref .int [] (L.proc ++ "total_tiles")) cfg.numWarps),
              .assign .int [] (L.ctrl ++ "_0_2_start") (.constInt 0),
              .assign .int [] (L.ctrl ++ "_0_2_stop") (.ref .int [] (L.proc ++ "iters")),
              .assign .nat [] (L.ctrl ++ "_0_2_step") (.constNat 1)],
       .loop (L.proc ++ "i")
         (.intRange (L.ctrl ++ "_0_2_start") (L.ctrl ++ "_0_2_stop") (L.ctrl ++ "_0_2_step"))
         (noBarrierLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage)] []]

/-- 3-warp (96-lane), 1-iteration `ScanConfig` (`M = 13, N = 5`, `nsplits = 65`, `totalTiles = 3`,
`numIters = 1`) for the missing-barrier negative control. -/
def cfgNoBarrier : ScanConfig :=
  ScanConfig.ofV1 ⟨0, [0]⟩ 1 (by decide) rfl .bf16
    "prof" "in_splits" "out_splits" "local_split_offset" "partial_sum_ptr" "sig" "recv" "send"
    isGlobal_outs
    isGlobal_loc
    isGlobal_psum
    (by decide) (by decide) (by decide)
    1 3 (by decide) (by decide) (by decide) 13 5 Bool.true

/-- Genuinely A16-faithful `WarpPremiseOracle` on the ACTUAL runtime operands observed when
Warp 0 runs Phase 2 before Warp 1/2 store `partial_sum_ptr[1..2]` (`staleP2Vec = [32, 0, 0, ...]`). -/
def noBarStaleP2Vec : WarpVec Int := fun l => if l.val = 0 then 32 else 0

def noBarOracle : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind site t _ =>
    let w := t / 32
    let l : Fin 32 := ⟨t % 32, Nat.mod_lt t (by decide)⟩
    match kind with
    | .up =>
      if 36 ≤ site && site < 41 then
        let k := site - 36
        exactShflUp (2 ^ k) (windowSumInt k (phase1InitVec 65 (fun _ => 1) (w * 32))) l
      else if 44 ≤ site && site < 49 && w == 0 then
        let k := site - 44
        exactShflUp (2 ^ k) (windowSumInt k noBarStaleP2Vec) l
      else 0
    | .index => 0

/-- Starting `ScanCursor` for `noBarrierScanNodes cfg`. -/
def ScanCursor.startNoBarrier (cfg : ScanConfig) (t : Nat) : ScanCursor where
  owner := .thread cfg.cta 0 t
  cursor := { work := [.code (noBarrierScanNodes cfg)], wholeSimt := Bool.true }
  noMem := by
    dsimp only [worksNoMem, workNoMem, noBarrierScanNodes, noBarrierLoopBody, ScanConfig.layout]
    cases cfg.hasInputOff <;> rfl
  valid := by
    intro w hw
    simp only [List.mem_singleton] at hw
    subst hw
    dsimp only [noBarrierScanNodes, noBarrierLoopBody, ScanConfig.layout]
    cases cfg.hasInputOff <;> rfl

/-- Genuine `Dist.Launch` identical to `scanLanesLaunch` except Barrier 1 (`__syncthreads()`,
D2:75) is deleted from the compiled loop body! -/
noncomputable def noBarrierScanLaunch (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) : Launch ScanCursor where
  program := scanLaneProgram cfg oracle
  start a := match a with
    | .thread c 0 t =>
      if c = cfg.cta ∧ t < cfg.threadCount then some (ScanCursor.startNoBarrier cfg t) else none
    | _ => none
  symm _ := Bool.true
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    if c = cfg.barCounter then some ((List.range cfg.threadCount).map (.thread cfg.cta 0))
    else none
  cells := cells

set_option maxHeartbeats 2800000 in
/-- **Must-fail negative control 2 (`missing_barrier_breaks_scan`).**
Deleting Barrier 1 (`__syncthreads()`, D2:75) from the compiled V1 scan loop body
(`noBarrierScanLaunch` on `cfgNoBarrier`: 3 warps / 96 lanes, `nsplits = 65`, splits `1`,
under genuinely A16-faithful `noBarOracle`) admits a completing 96-lane execution where
Warp 0 enters Phase 2 BEFORE Warp 1 stores `partial_sum_ptr[1]`, reading stale `0` and
producing `final.mem.cell (locAddr 64) = .of .int 32 ≠ .of .int 64 = Route.exclScan (fun _ => 1) 64`,
refuting `ImplementsAll`! -/
theorem missing_barrier_breaks_scan :
    let cfg := cfgNoBarrier
    let s0 := mkScanInitState cfg (fun _ => 1)
    let launch := noBarrierScanLaunch cfg noBarOracle .global scanCellWrites
    (∀ k < 5, CudaShflUpWarpStepI32 0 (44 + k) (6 + k) (2 ^ k) (windowSumInt k noBarStaleP2Vec) noBarOracle) ∧
    (∃ sched final, Run launch (launch.initial s0) sched final ∧ Complete final ∧
      final.mem.cell (cfg.locAddr 64) = .of .int 32 ∧
      Route.exclScan (fun _ => 1) 64 = 64) ∧
    ¬ ImplementsAll launch s0 (fun final =>
      ∀ j < cfg.nsplits, final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan (fun _ => 1) j : Int)) := by
  intro cfg s0 launch
  have hP2Or : ∀ k < 5, CudaShflUpWarpStepI32 0 (44 + k) (6 + k) (2 ^ k) (windowSumInt k noBarStaleP2Vec) noBarOracle := by
    intro k hk _ l
    have hnotP1 : (36 ≤ 44 + k && 44 + k < 41) = Bool.false := by simp; omega
    have hP2 : (44 ≤ 44 + k && 44 + k < 49 && (0 == 0)) = Bool.true := by simp; omega
    have hw0 : (0 * 32 + l.val) / 32 = 0 := by have := l.isLt; omega
    have hlEq : (0 * 32 + l.val) % 32 = l.val := by have := l.isLt; omega
    have hkSub : 44 + k - 44 = k := by omega
    simp only [noBarOracle, hw0, hnotP1, hP2, Bool.false_eq_true, ↓reduceIte, hkSub, exactShflUp]
    simp only [hlEq]
  have hP1Or : ∀ w < 3, ∀ k < 5,
      CudaShflUpWarpStepI32 w (36 + k) (1 + k) (2 ^ k)
        (windowSumInt k (phase1InitVec 65 (fun _ => 1) (w * 32))) noBarOracle := by
    intro w _ k hk _ l
    have hP1 : (36 ≤ 36 + k && 36 + k < 41) = Bool.true := by simp; omega
    have hwEq : (w * 32 + l.val) / 32 = w := by have := l.isLt; omega
    have hlEq : (w * 32 + l.val) % 32 = l.val := by have := l.isLt; omega
    have hkSub : 36 + k - 36 = k := by omega
    simp only [noBarOracle, hwEq, hP1, ↓reduceIte, hkSub, exactShflUp]
    simp only [hlEq]
  -- Define the 8 checkpoints of `noBarrierLoopBody` (`numIters = 1`, NO Barrier 1!):
  let nbBody := noBarrierLoopBody cfg.layout cfg.loc cfg.psum cfg.numWarps cfg.storage
  let nbTailAfterP1 := nbBody.drop 2 -- starts directly at Phase 2 (NO Barrier 1!)
  let nbTailAfterP2 := nbBody.drop 4 -- Barrier 2 (`mkSyncSite 51`) + Phase 3
  let nbTailAfterB2 := nbBody.drop 5 -- Phase 3
  let p1AfterLd := match nbBody with | _ :: .branch _ y _ :: _ => y.drop 1 | _ => []
  let p2AfterLd := match nbTailAfterP1 with | _ :: .branch _ y _ :: _ => y.drop 1 | _ => []
  let y1Pre : List Node := match nbBody with | _ :: .branch _ y _ :: _ => y.take 2 | _ => []
  let y2Full : List Node := match nbTailAfterP1 with | _ :: .branch _ y _ :: _ => y | _ => []
  let p3StoreNodes := match nbTailAfterB2 with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => []
  -- `noBarrier_lane_to_b2`: executes ANY lane `t < 96` in `noBarrierScanLaunch` straight from
  -- `startNoBarrier` to `.beforeB2Wait` (all in 1 shot, assuming `t = 31` runs before `t = 0` so
  -- `t = 0` reads `psum[0] = 32` while `t = 1, 2` read stale `psum[1] = psum[2] = 0`!)
  -- Helper: `laneBeforeB2 s t` says lane `t` is ready at `[.emit (syncWaitGroup cfg 1), .code nbTailAfterB2, .iterations [] nbBody]`
  -- with `ctaPhase = 1`, `IterRegs cfg t 0`, and `prefix_target = t % 32` (for `t < 65`).
  let laneAtStart (s : Config ScanCursor) (t : Nat) : Prop :=
    s.pc (.thread cfg.cta 0 t) = some (.ready (ScanCursor.startNoBarrier cfg t)) ∧
    LaneInitRegs cfg (s.mem.view (.thread cfg.cta 0 t))
  let laneAtB2 (s : Config ScanCursor) (t : Nat) : Prop :=
    ∃ sc, s.pc (.thread cfg.cta 0 t) = some (.ready sc) ∧ sc.owner = .thread cfg.cta 0 t ∧
      stripEmptyCodes sc.cursor.work =
        [.emit (syncWaitGroup cfg 1), .code nbTailAfterB2, .iterations [] nbBody] ∧
      sc.cursor.wholeSimt = Bool.true ∧ sc.cursor.invalid = Bool.false ∧
      sc.cursor.readLanes = [] ∧ sc.cursor.ctaPhase = 1 ∧ sc.cursor.returned = none ∧
      IterRegs cfg t 0 (s.mem.view (.thread cfg.cta 0 t)) ∧
      (t < 65 → (s.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_prefix_target" =
        some (Tile.scalar ((t % 32 : Nat) : Int)))
  have hregPres : ∀ {s1 s2 : BlockState}, s1.regs = s2.regs →
      (LaneInitRegs cfg s2 → LaneInitRegs cfg s1) ∧
      (∀ t : Nat, IterRegs cfg t 0 s2 → IterRegs cfg t 0 s1) := by
    intro s1 s2 h
    refine ⟨fun hr => ⟨?_, ?_, ?_⟩, fun t hr => ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩⟩
    · rw [h]; exact hr.1
    · rw [h]; exact hr.2.1
    · rw [h]; exact hr.2.2
    · rw [h]; exact hr.1.1
    · rw [h]; exact hr.1.2.1
    · rw [h]; exact hr.1.2.2.1
    · rw [h]; exact hr.1.2.2.2.1
    · rw [h]; exact hr.1.2.2.2.2.1
    · rw [h]; exact hr.1.2.2.2.2.2
    · rw [h]; exact hr.2.1
    · rw [h]; exact hr.2.2.1
    · rw [h]; exact hr.2.2.2.1
    · rw [h]; exact hr.2.2.2.2
  have hstartOther : ∀ {t : Nat} {s u : Config ScanCursor},
      u.pc (.thread cfg.cta 0 t) = s.pc (.thread cfg.cta 0 t) →
      DistState.SameLocal (.thread cfg.cta 0 t) s.mem u.mem →
      laneAtStart s t → laneAtStart u t := by
    intro t s u hpc hloc hs
    exact ⟨hpc.trans hs.1, (hregPres (sameLocal_regs hloc)).1 hs.2⟩
  have hb2Other : ∀ {t : Nat} {s u : Config ScanCursor},
      u.pc (.thread cfg.cta 0 t) = s.pc (.thread cfg.cta 0 t) →
      DistState.SameLocal (.thread cfg.cta 0 t) s.mem u.mem →
      laneAtB2 s t → laneAtB2 u t := by
    intro t s u hpc hloc hs
    obtain ⟨sc, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hs
    exact ⟨sc, hpc.trans h1, h2, h3, h4, h5, h6, h7, h8,
      (hregPres (sameLocal_regs hloc)).2 t h9, fun ht => by rw [sameLocal_regs hloc]; exact h10 ht⟩
  have hlay : cfg.layout = scanLayout Bool.true := rfl
  have halign : cfg.align = 1 := rfl
  have hproc : cfg.layout.proc = "vt_dist_proc_0_" := rfl
  have hprocNext : cfg.layout.procNext = "vt_dist_proc_1_" := rfl
  have hctrl : cfg.layout.ctrl = "__triton_dist_control_9_0_58" := rfl
  have hhb : cfg.layout.helperBase = 0 := rfl
  have hsb : cfg.layout.siteBase = 31 := rfl
  have hpsumC : cfg.psum = "partial_sum_ptr" := rfl
  have hlocC : cfg.loc = "local_split_offset" := rfl
  have hnwC : cfg.numWarps = 3 := rfl
  have hneB2 : isEmptyCode (.code nbTailAfterB2) = Bool.false := rfl
  have hneP2 : isEmptyCode (.code nbTailAfterP2) = Bool.false := rfl
  have hneP1 : isEmptyCode (.code nbTailAfterP1) = Bool.false := rfl
  have hneNbs : isEmptyCode (.code (noBarrierScanNodes cfg)) = Bool.false := rfl
  have hnodesApp : ∀ {t : Nat} (a b : List Node) (evA : Prefix) (pcA : Cursor) (evB : Prefix) (pcB : Cursor),
      visitNodes (cfg.laneArgs noBarOracle t) a evA pcA = some (Advance.more evB pcB) →
      visitNodes (cfg.laneArgs noBarOracle t) (a ++ b) evA pcA =
        visitNodes (cfg.laneArgs noBarOracle t) b evB pcB := by
    intro t a; induction a with
    | nil => intro _ _ _ _ _ h; simp [visitNodes] at h; rcases h with ⟨rfl, rfl⟩; rfl
    | cons x xs ih =>
      intro b evA pcA evB pcB h
      simp only [List.cons_append, visitNodes] at h ⊢
      obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h; simp only [ha1, Bind.bind, Option.bind]
      cases a1 with | cut _ _ _ => cases h | more p k => exact ih b p k evB pcB h
  have hP1Fit : ∀ w < 3, ∀ k < 5, ∀ l : Fin 32,
      FitsI32 (windowSumInt k (phase1InitVec 65 (fun _ => 1) (w * 32)) l) := by
    intro w hw k _ l
    have hnn : ∀ j : Fin 32, 0 ≤ phase1InitVec 65 (fun _ => 1) (w * 32) j := by
      intro j; simp only [phase1InitVec]; split_ifs <;> omega
    have htot : warpTotalInt (phase1InitVec 65 (fun _ => 1) (w * 32)) < (2 ^ 31 : Int) := by
      interval_cases w <;> (unfold warpTotalInt phase1InitVec; decide)
    exact (windowSumInt_fits_i32 _ hnn htot k l).2.2
  have hP2Fit : ∀ k < 5, ∀ l : Fin 32, FitsI32 (windowSumInt k noBarStaleP2Vec l) := by
    intro k _ l
    have hnn : ∀ j : Fin 32, 0 ≤ noBarStaleP2Vec j := by
      intro j; simp only [noBarStaleP2Vec]; split_ifs <;> omega
    have htot : warpTotalInt noBarStaleP2Vec < (2 ^ 31 : Int) := by
      unfold warpTotalInt noBarStaleP2Vec; decide
    exact (windowSumInt_fits_i32 _ hnn htot k l).2.2
  have hP1Val : ∀ (t : Nat) (ht : t < 65),
      let w := t / 32
      let l : Fin 32 := ⟨t % 32, Nat.mod_lt t (by decide)⟩
      let vlen := min 32 (65 - 32 * w)
      windowSumInt (warpPrefixStages vlen) (phase1InitVec 65 (fun _ => 1) (w * 32)) l =
        (l.val : Int) + 1 := by
    intro t ht
    have hdec : ∀ m < 65,
        windowSumInt (warpPrefixStages (min 32 (65 - 32 * (m / 32))))
          (phase1InitVec 65 (fun _ => 1) ((m / 32) * 32)) ⟨m % 32, Nat.mod_lt m (by decide)⟩ =
        ((m % 32 : Nat) : Int) + 1 := by decide
    exact hdec t ht
  have hP2Val : ∀ (l : Fin 32), l.val < 3 → windowSumInt (warpPrefixStages 3) noBarStaleP2Vec l = 32 := by decide
  have hnbBody_valid : ∀ (t : Nat) (ht : t < 96) (s : Config ScanCursor),
      s.pending = [] → (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) →
      laneAtStart s t →
      (t < 65 → s.mem.cell (cfg.outsAddr t) = .of .int 1) →
      (t = 0 → s.mem.cell (cfg.psumAddr 0) = .of .int 32) →
      (t = 1 → s.mem.cell (cfg.psumAddr 1) = .of .int 0) →
      (t = 2 → s.mem.cell (cfg.psumAddr 2) = .of .int 0) →
      ∃ sch u, Run launch s sch u ∧
        u.pending = [] ∧ (∀ x ∈ u.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
        laneAtB2 u t ∧
        (∀ a ≠ .thread cfg.cta 0 t, u.pc a = s.pc a ∧ DistState.SameLocal a s.mem u.mem) ∧
        (∀ p, p ≠ cfg.psumAddr 0 → p ≠ cfg.psumAddr 1 → p ≠ cfg.psumAddr 2 → u.mem.cell p = s.mem.cell p) ∧
        (t = 31 → u.mem.cell (cfg.psumAddr 0) = .of .int 32 ∧
          u.mem.cell (cfg.psumAddr 1) = s.mem.cell (cfg.psumAddr 1) ∧
          u.mem.cell (cfg.psumAddr 2) = s.mem.cell (cfg.psumAddr 2)) ∧
        (t = 0 → u.mem.cell (cfg.psumAddr 0) = .of .int 32 ∧
          u.mem.cell (cfg.psumAddr 1) = s.mem.cell (cfg.psumAddr 1) ∧
          u.mem.cell (cfg.psumAddr 2) = s.mem.cell (cfg.psumAddr 2)) ∧
        (t = 1 → u.mem.cell (cfg.psumAddr 0) = s.mem.cell (cfg.psumAddr 0) ∧
          u.mem.cell (cfg.psumAddr 1) = .of .int 32 ∧
          u.mem.cell (cfg.psumAddr 2) = s.mem.cell (cfg.psumAddr 2)) ∧
        (t = 2 → u.mem.cell (cfg.psumAddr 0) = s.mem.cell (cfg.psumAddr 0) ∧
          u.mem.cell (cfg.psumAddr 1) = s.mem.cell (cfg.psumAddr 1) ∧
          u.mem.cell (cfg.psumAddr 2) = .of .int 32) ∧
        (t = 63 → u.mem.cell (cfg.psumAddr 0) = s.mem.cell (cfg.psumAddr 0) ∧
          u.mem.cell (cfg.psumAddr 1) = .of .int 32 ∧
          u.mem.cell (cfg.psumAddr 2) = s.mem.cell (cfg.psumAddr 2)) ∧
        (t = 64 → u.mem.cell (cfg.psumAddr 0) = s.mem.cell (cfg.psumAddr 0) ∧
          u.mem.cell (cfg.psumAddr 1) = s.mem.cell (cfg.psumAddr 1) ∧
          u.mem.cell (cfg.psumAddr 2) = .of .int 1) ∧
        (t ≠ 0 → t ≠ 1 → t ≠ 2 → t ≠ 31 → t ≠ 63 → t ≠ 64 → ∀ p, u.mem.cell p = s.mem.cell p) ∧
        Counter.value launch.initialCount u.trace cfg.barCounter =
          Counter.value launch.initialCount s.trace cfg.barCounter + 1 := by
    intro t ht s hpend hnoI hstart houts hp0 hp1 hp2
    let w := t / 32
    let l : Fin 32 := ⟨t % 32, Nat.mod_lt t (by decide)⟩
    have hwLt : w < 3 := by omega
    have hwl : w * 32 + l.val = t := by simp [w, l]; omega
    let vlen : Nat := min 32 (65 - 32 * w)
    have hvlenPos : 0 < vlen := by simp [vlen]; omega
    have hvlenLe : vlen ≤ 32 := Nat.min_le_left _ _
    have hlLtIff : l.val < vlen ↔ t < 65 := by simp [vlen, w, l]; omega
    have hisLastIff : l.val = vlen - 1 ↔ (t = 31 ∨ t = 63 ∨ t = 64) := by simp [vlen, w, l]; omega
    have htTc : t < cfg.threadCount := by show t < 3 * 32; omega
    -- Sub-helper A: Phase 2 after `val` is assigned (for `w = 0`, `pc0.warpStep = 6`).
    have hp2After : ∀ (ev : Prefix) (pc0 : Cursor), w = 0 →
        pc0.wholeSimt = Bool.true → pc0.invalid = Bool.false → pc0.readLanes = [] →
        pc0.ctaPhase = 0 → pc0.returned = none → pc0.warpStep = 6 →
        IterRegs cfg t 0 ev.state →
        ev.state.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (3 : Int)) →
        ev.state.regs .int [] "vt_dist_proc_0_val" = some (Tile.scalar (noBarStaleP2Vec l)) →
        ev.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar ((l.val : Int))) →
        ∃ cut rest,
          visitWork (cfg.laneArgs noBarOracle t)
            ([.code (p2AfterLd.drop 1), .code nbTailAfterP2, .iterations [] nbBody]) ev pc0 = some cut ∧
          if t < 3 then
            cut.next = some (storeSiteGroup 50 (cfg.psumAddr t) 32, rest) ∧
            (∀ vs, rest.resume (storeSiteGroup 50 (cfg.psumAddr t) 32) vs = rest) ∧
            stripEmptyCodes rest.work = [.code nbTailAfterP2, .iterations [] nbBody] ∧
            rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
            rest.ctaPhase = 0 ∧ rest.returned = none ∧
            IterRegs cfg t 0 cut.evaluated.state ∧
            cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int))
          else
            cut.next = some (syncArrGroup cfg, rest) ∧
            (∀ vs, rest.resume (syncArrGroup cfg) vs = rest) ∧
            stripEmptyCodes rest.work = [.emit (syncWaitGroup cfg 1), .code nbTailAfterB2, .iterations [] nbBody] ∧
            rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
            rest.ctaPhase = 1 ∧ rest.returned = none ∧
            IterRegs cfg t 0 cut.evaluated.state ∧
            cut.evaluated.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
      intro ev pc0 hw0 hws0 hinv0 hrl0 hcta0 hret0 hwsStep hiter0 hnti0 hval0 hptgt0
      have hlEq : l.val = t := by simp [l]; omega
      let s1 := (((((ev.state.setReg (helper 5) .int [] (Tile.scalar (noBarStaleP2Vec l))).setReg
          (helper 6) .nat [] (Tile.scalar l.val)).setReg
          (helper 7) .int [] (Tile.scalar (3 : Int))).setReg
          (helper 8) .int [] (Tile.scalar (1 : Int))).setReg
          "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" .bool [] (Tile.scalar Bool.true))
      have hstep1 : stepPrefixCode
          [.assign .int [] (helper 5) (.ref .int [] "vt_dist_proc_0_val"),
           .assign .nat [] (helper 6) (.ref .nat [] "vt_dist_proc_0_lane_id"),
           .assign .int [] (helper 7) (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"),
           .assign .int [] (helper 8) (.constInt 1),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" (guardOp (helper 7) (helper 8))] ev.state = some s1 := by
        rw [stepPrefixCode_assign (by simp [evalOp, hval0]; rfl)]
        rw [stepPrefixCode_assign (by
          have hln : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
            have := hiter0.1.2.2.1; rw [hproc] at this; exact this
          simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_lane_id" ≠ helper 5 by decide, hln]; rfl)]
        rw [stepPrefixCode_assign (by
          simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_num_tiles_this_iter" ≠ helper 6 by decide,
            show "vt_dist_proc_0_num_tiles_this_iter" ≠ helper 5 by decide, hnti0]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
        rw [stepPrefixCode_assign (by
          rw [evalOp_guardOp
            (by simp [BlockState.setReg, show helper 7 ≠ helper 8 by decide]; rfl)
            (by simp [BlockState.setReg]; rfl)])]
        rfl
      let ev1 : Prefix := ⟨s1, ev.code ++
          [.assign .int [] (helper 5) (.ref .int [] "vt_dist_proc_0_val"),
           .assign .nat [] (helper 6) (.ref .nat [] "vt_dist_proc_0_lane_id"),
           .assign .int [] (helper 7) (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"),
           .assign .int [] (helper 8) (.constInt 1),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" (guardOp (helper 7) (helper 8))]⟩
      have hrun1 : Prefix.run ev
          [.assign .int [] (helper 5) (.ref .int [] "vt_dist_proc_0_val"),
           .assign .nat [] (helper 6) (.ref .nat [] "vt_dist_proc_0_lane_id"),
           .assign .int [] (helper 7) (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"),
           .assign .int [] (helper 8) (.constInt 1),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" (guardOp (helper 7) (helper 8))] =
          some ev1 := prefixRun_eq rfl hstep1
      have hdisj : helper 5 ≠ helper 6 ∧ helper 5 ≠ helper 7 ∧ helper 5 ≠ helper 8 ∧ helper 5 ≠ helper 9 ∧
          helper 6 ≠ helper 7 ∧ helper 6 ≠ helper 8 ∧ helper 6 ≠ helper 9 ∧
          helper 7 ≠ helper 8 ∧ helper 7 ≠ helper 9 ∧ helper 8 ≠ helper 9 := by decide
      have hfresh : ∀ j < 5, ∀ suf,
          siteReg (44 + j) suf ≠ helper 5 ∧ siteReg (44 + j) suf ≠ helper 6 ∧
          siteReg (44 + j) suf ≠ helper 7 ∧ siteReg (44 + j) suf ≠ helper 8 ∧
          siteReg (44 + j) suf ≠ helper 9 := fun j _ suf =>
        ⟨siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _,
         siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _⟩
      have hcondF : ∀ c : String, c.startsWith "__triton_dist_control_9_0_58_0_2_0_6_0_5" →
          c ≠ helper 5 ∧ c ≠ helper 6 ∧ c ≠ helper 7 ∧ c ≠ helper 8 ∧ c ≠ helper 9 := fun c hc =>
        ⟨ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 5,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 6,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 7,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 8,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl) hc 9⟩
      have harm := visitNodes_warpPrefixArm (cfg := cfg) (oracle := noBarOracle) (w := 0) (by decide)
        (l := l) (sBase := 44) (v := helper 5) (lane := helper 6) (len := helper 7)
        (ctr := helper 8) (res := helper 9) (cond := "__triton_dist_control_9_0_58_0_2_0_6_0_5")
        hdisj hfresh (by decide) hcondF (lenVal := 3) (by decide) (init := noBarStaleP2Vec)
        (fun j => by unfold noBarStaleP2Vec; split_ifs <;> omega)
        (by unfold warpTotalInt noBarStaleP2Vec; decide)
        (ws0 := 6) (fun k hk _ => hP2Or k hk)
        (ev := ev1) (pc := pc0)
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 5 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide, windowSumInt_zero])
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 6 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide])
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 7 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide])
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 8 ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" by decide]) hwsStep (by decide)
      simp only [Nat.zero_mul, Nat.zero_add, hlEq] at harm
      obtain ⟨ev2, hvisitArm, hv2, hpresArm⟩ := harm
      let p2Out : Int := windowSumInt (warpPrefixStages 3) noBarStaleP2Vec l
      have hpresProc : ∀ d sh r, r.startsWith "vt_dist_proc_" ∨ r = "out_splits" →
          ev2.state.regs d sh r = ev.state.regs d sh r := by
        intro d sh r hr
        have hneH : ∀ k, r ≠ helper k := fun k => proc_ne_helper hr k
        have hneS : ∀ j < 5, ∀ suf, r ≠ siteReg (44 + j) suf := fun j _ suf => proc_ne_siteReg hr _ suf
        have hneC : ¬ r.startsWith "__triton_dist_control_9_0_58_0_2_0_6_0_5" :=
          proc_not_startsWith_ctrl hr (sw_lit "9_0_58_0_2_0_6_0_5" (by decide) rfl)
        have h1 := hpresArm d sh r (hneH 5) (hneH 8) (hneH 9) hneS hneC
        have hneC0 : r ≠ "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" :=
          fun heq => hneC (by subst heq; exact sw_lit "_condition" (by decide) rfl)
        simpa [ev1, s1, BlockState.setReg, hneH 5, hneH 6, hneH 7, hneH 8, hneC0] using h1
      let isLt3 : Bool := decide ((l.val : Int) < 3)
      let s3 := (ev2.state.setReg "vt_dist_proc_0_prefix_inclusive" .int [] (Tile.scalar p2Out)).setReg
          "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition" .bool [] (Tile.scalar Bool.false)
      have hstep3 : stepPrefixCode
          [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 5)),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_i") (.constInt 0))] ev2.state = some s3 := by
        rw [stepPrefixCode_assign (by simp [evalOp, hv2]; rfl)]
        rw [stepPrefixCode_assign (by
          have hi2 := hpresProc .int [] "vt_dist_proc_0_i" (.inl (sw_lit "0_i" (by decide) rfl))
          have hi0' : ev.state.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
            have := hiter0.2.1; rw [hproc] at this; exact this
          simp [evalOp, BlockState.setReg, hi2, hi0', Tile.bop,
            ComparableDType.gt, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      let ev3 : Prefix := ⟨s3, ev2.code ++
          [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 5)),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_i") (.constInt 0))]⟩
      have hrun3 : Prefix.run ev2
          [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 5)),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_i") (.constInt 0))] = some ev3 := prefixRun_eq rfl hstep3
      let s4 := s3.setReg "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition" .bool [] (Tile.scalar isLt3)
      have hstep4 : stepPrefixCode
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] s3 = some s4 := by
        rw [stepPrefixCode_assign (by
          have hl2 := hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))
          have hnti2 := hpresProc .int [] "vt_dist_proc_0_num_tiles_this_iter" (.inl (sw_lit "0_num_tiles_this_iter" (by decide) rfl))
          have hl0' : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
            have := hiter0.1.2.2.1; rw [hproc] at this; exact this
          simp [evalOp, s3, BlockState.setReg, hl2, hnti2, hl0', hnti0, Tile.bop,
            ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, isLt3]; rfl)]
        rfl
      let ev4 : Prefix := ⟨s4, ev3.code ++
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]⟩
      have hrun4 : Prefix.run ev3
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] = some ev4 := prefixRun_eq rfl hstep4
      have hiter4 : IterRegs cfg t 0 s4 := by
        have h := hiter0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
        · simpa [s4, s3, BlockState.setReg, hpresProc .ptr [] "out_splits" (.inr rfl)] using h.1.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_1_nsplits" (.inl (sw_lit "1_nsplits" (by decide) rfl))] using h.1.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))] using h.1.2.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_warp_id" (.inl (sw_lit "0_warp_id" (by decide) rfl))] using h.1.2.2.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_total_tiles" (.inl (sw_lit "0_total_tiles" (by decide) rfl))] using h.1.2.2.2.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_iters" (.inl (sw_lit "0_iters" (by decide) rfl))] using h.1.2.2.2.2.2
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_i" (.inl (sw_lit "0_i" (by decide) rfl))] using h.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_warp_task_id" (.inl (sw_lit "0_warp_task_id" (by decide) rfl))] using h.2.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_tile_start" (.inl (sw_lit "0_tile_start" (by decide) rfl))] using h.2.2.2.1
        · simpa [s4, s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_valid_len" (.inl (sw_lit "0_valid_len" (by decide) rfl))] using h.2.2.2.2
      have hptgt4 : s4.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
        have := hpresProc .int [] "vt_dist_proc_0_prefix_target" (.inl (sw_lit "0_prefix_target" (by decide) rfl))
        simp [s4, s3, BlockState.setReg, this, hptgt0]
      by_cases ht3 : t < 3
      · have hisT : isLt3 = Bool.true := by simp [isLt3, hlEq]; omega
        have hp2_32 : p2Out = 32 := hP2Val l (by omega)
        let s5 := (s4.setReg (siteReg 50 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", t))).setReg
            (siteReg 50 "_arg1") .int [] (Tile.scalar (32 : Int))
        have hstep5 : stepPrefixCode
            [.assign .ptr [] (siteReg 50 "_arg0")
               (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                 (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                   (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
             .assign .int [] (siteReg 50 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] s4 = some s5 := by
          rw [stepPrefixCode_assign (by
            have hi4 : s4.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
              have := hiter4.2.1; rw [hproc] at this; exact this
            have hl4 : s4.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
              have := hiter4.1.2.2.1; rw [hproc] at this; simpa [show t % 32 = t by omega] using this
            simp [evalOp, hi4, hl4, Tile.bop,
              NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rw [stepPrefixCode_assign (by simp [evalOp, s4, s3, BlockState.setReg, show "vt_dist_proc_0_prefix_inclusive" ≠ siteReg 50 "_arg0" by decide, hp2_32]; rfl)]
          simp only [stepPrefixCode, s5, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
        let ev5 : Prefix := ⟨s5, ev4.code ++
            [.assign .ptr [] (siteReg 50 "_arg0")
               (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                 (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                   (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
             .assign .int [] (siteReg 50 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")]⟩
        have hrun5 : Prefix.run ev4
            [.assign .ptr [] (siteReg 50 "_arg0")
               (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                 (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                   (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
             .assign .int [] (siteReg 50 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] = some ev5 := prefixRun_eq rfl hstep5
        have hlsSt := lowerSite_store (cfg := cfg) (oracle := noBarOracle) (t := t)
          (pc := { pc0 with warpStep := 6 + warpPrefixStages 3 }) (state := ev5.state) (id := 50)
          (st := cfg.storage) (r := cfg.psum) (off := t) (v := 32)
          (by simp [ev5, s5, BlockState.setReg, siteReg, cfg, cfgNoBarrier, ScanConfig.ofV1]) (by simp [ev5, s5, BlockState.setReg])
        rw [cfg.psumGlobal] at hlsSt
        let rest : Cursor :=
          { pc0 with
            warpStep := 6 + warpPrefixStages 3,
            work := ([] ++ [.code []]) ++ [.code []] ++ [.code nbTailAfterP2, .iterations [] nbBody] }
        refine ⟨⟨ev5, some (storeSiteGroup 50 (cfg.psumAddr t) 32, rest)⟩, rest, ?_, ?_⟩
        · have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" = some (Tile.scalar Bool.true) := by
            simp [ev1, s1, BlockState.setReg]
          have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition" = some (Tile.scalar Bool.false) := by
            simp [ev3, s3, BlockState.setReg]
          have hcond4 : ev4.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition" = some (Tile.scalar Bool.true) := by
            simp [ev4, s4, BlockState.setReg, hisT]
          simp only [p2AfterLd, nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody,
            List.take, List.drop, List.cons_append, List.nil_append, visitWork, visitNodes, visitNode,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def,
            hrun1, hcond1, Tile.scalar, Bool.false_eq_true, ↓reduceIte, hvisitArm, hrun3, hcond3, hrun4, hcond4,
            hrun5, hlsSt, visitSite, Option.bind_some]
          rfl
        · rw [if_pos ht3]
          have h50_0 : siteReg 50 "_arg0" = "__triton_dist_site50_arg0" := rfl
          have h50_1 : siteReg 50 "_arg1" = "__triton_dist_site50_arg1" := rfl
          refine ⟨rfl, fun _ => cursor_resume_readLane_none rfl,
            by simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneP2]; simp [isEmptyCode],
            hws0, hinv0, hrl0, hcta0, hret0, ?_,
            by simp [ev5, s5, BlockState.setReg, h50_0, h50_1, hptgt4]⟩
          have h := hiter4; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [ev5, s5, BlockState.setReg, h50_0, h50_1] using h
      · have hisT : isLt3 = Bool.false := by simp [isLt3, hlEq]; omega
        have hlsSy := lowerSite_sync (cfg := cfg) (oracle := noBarOracle) (t := t) htTc hws0
          (pc := { pc0 with warpStep := 6 + warpPrefixStages 3 }) (state := ev4.state) (id := 51)
          (st := cfg.storage)
        let rest : Cursor :=
          { pc0 with
            warpStep := 6 + warpPrefixStages 3, ctaPhase := pc0.ctaPhase + 1,
            work := [.emit (syncWaitGroup cfg (pc0.ctaPhase + 1))] ++ [.code nbTailAfterB2] ++ [.iterations [] nbBody] }
        refine ⟨⟨ev4, some (syncArrGroup cfg, rest)⟩, rest, ?_, ?_⟩
        · have hbd4 : nbTailAfterP2 = .site (mkSyncSite 51 cfg.storage) :: nbTailAfterB2 := rfl
          have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_5_condition" = some (Tile.scalar Bool.true) := by
            simp [ev1, s1, BlockState.setReg]
          have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_7_condition" = some (Tile.scalar Bool.false) := by
            simp [ev3, s3, BlockState.setReg]
          have hcond4 : ev4.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_8_condition" = some (Tile.scalar Bool.false) := by
            simp [ev4, s4, BlockState.setReg, hisT]
          simp only [p2AfterLd, nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody,
            List.take, List.drop, List.cons_append, List.nil_append, visitWork, visitNodes, visitNode,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def,
            hrun1, hcond1, Tile.scalar, Bool.false_eq_true, ↓reduceIte, hvisitArm, hrun3, hcond3, hrun4, hcond4,
            Option.bind_some]
          rw [hbd4]
          simp only [visitNodes, visitNode, hlsSy, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, visitSite, List.append_assoc]
          rfl
        · rw [if_neg ht3]
          refine ⟨rfl, fun _ => cursor_resume_readLane_none rfl,
            by simp only [rest, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode, hcta0, syncWaitGroup],
            hws0, hinv0, hrl0, by simp [rest, hcta0], hret0, hiter4, hptgt4⟩
    -- Sub-helper B: Execute from `nbTailAfterP1` (Phase 2 entry -> Barrier 2 arrival `laneAtB2`),
    -- handling both `w = 0` (`t < 3` does load + scan + store + syncArr; `3 ≤ t < 32` does scan + syncArr)
    -- and `w > 0` (`syncArr` directly)!
    have hfromP2 : ∀ (sP2 : Config ScanCursor) (scP2 : ScanCursor),
        sP2.pending = [] → (∀ x ∈ sP2.trace, ∀ tr, x.2 ≠ Event.initiate tr) →
        sP2.pc (.thread cfg.cta 0 t) = some (.ready scP2) → scP2.owner = .thread cfg.cta 0 t →
        stripEmptyCodes scP2.cursor.work = [.code nbTailAfterP1, .iterations [] nbBody] →
        scP2.cursor.wholeSimt = Bool.true → scP2.cursor.invalid = Bool.false →
        scP2.cursor.readLanes = [] → scP2.cursor.ctaPhase = 0 → scP2.cursor.returned = none →
        (w = 0 → scP2.cursor.warpStep = 6) →
        IterRegs cfg t 0 (sP2.mem.view (.thread cfg.cta 0 t)) →
        (t < 65 → (sP2.mem.view (.thread cfg.cta 0 t)).regs .int [] "vt_dist_proc_0_prefix_target" =
          some (Tile.scalar (l.val : Int))) →
        (t = 0 → sP2.mem.cell (cfg.psumAddr 0) = .of .int 32) →
        (t = 1 → sP2.mem.cell (cfg.psumAddr 1) = .of .int 0) →
        (t = 2 → sP2.mem.cell (cfg.psumAddr 2) = .of .int 0) →
        ∃ sch u, Run launch sP2 sch u ∧
          u.pending = [] ∧ (∀ x ∈ u.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
          laneAtB2 u t ∧
          (∀ a ≠ .thread cfg.cta 0 t, u.pc a = sP2.pc a ∧ DistState.SameLocal a sP2.mem u.mem) ∧
          (∀ p, p ≠ cfg.psumAddr 0 → p ≠ cfg.psumAddr 1 → p ≠ cfg.psumAddr 2 → u.mem.cell p = sP2.mem.cell p) ∧
          (t = 0 → u.mem.cell (cfg.psumAddr 0) = .of .int 32 ∧
            u.mem.cell (cfg.psumAddr 1) = sP2.mem.cell (cfg.psumAddr 1) ∧
            u.mem.cell (cfg.psumAddr 2) = sP2.mem.cell (cfg.psumAddr 2)) ∧
          (t = 1 → u.mem.cell (cfg.psumAddr 0) = sP2.mem.cell (cfg.psumAddr 0) ∧
            u.mem.cell (cfg.psumAddr 1) = .of .int 32 ∧
            u.mem.cell (cfg.psumAddr 2) = sP2.mem.cell (cfg.psumAddr 2)) ∧
          (t = 2 → u.mem.cell (cfg.psumAddr 0) = sP2.mem.cell (cfg.psumAddr 0) ∧
            u.mem.cell (cfg.psumAddr 1) = sP2.mem.cell (cfg.psumAddr 1) ∧
            u.mem.cell (cfg.psumAddr 2) = .of .int 32) ∧
          (3 ≤ t → ∀ p, u.mem.cell p = sP2.mem.cell p) ∧
          Counter.value launch.initialCount u.trace cfg.barCounter =
            Counter.value launch.initialCount sP2.trace cfg.barCounter + 1 := by
      intro sP2 scP2 hpP2 hniP2 hpcP2 hownP2 hwkP2 hwsP2 hinvP2 hrlP2 hctaP2 hretP2 hstepP2 hiterP2 hptgtP2 h0 h1 h2
      let stP2 := sP2.mem.view (.thread cfg.cta 0 t)
      let pc0 : Cursor := { scP2.cursor with work := [], returned := none }
      have hent := cursor_enter_none (pc := scP2.cursor) (s := stP2) hinvP2 hretP2
      let isW0 : Bool := decide (w = 0)
      let st1 := (stP2.setReg "vt_dist_proc_0_num_tiles_this_iter" .int [] (Tile.scalar (3 : Int))).setReg
          "__triton_dist_control_9_0_58_0_2_0_6_condition" .bool [] (Tile.scalar isW0)
      have hstep1 : stepPrefixCode
          [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
             (minIntOp (.castNatToInt (.constNat 3))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                 (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
             (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] stP2 = some st1 := by
        rw [stepPrefixCode_assign (by
          have htot' : stP2.regs .int [] "vt_dist_proc_0_total_tiles" = some (Tile.scalar (3 : Int)) := by
            have := hiterP2.1.2.2.2.2.1; rw [hproc] at this
            simpa [cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.totalTiles, ScanConfig.nsplits] using this
          have hi' : stP2.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
            have := hiterP2.2.1; rw [hproc] at this; exact this
          rw [evalOp_minIntOp (by simp [evalOp, -Tile.scalar_eta, Tile.scalar]; rfl)
            (by simp [evalOp, htot', hi', Tile.bop, NumericDType.mul, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)])]
        rw [stepPrefixCode_assign (by
          have hw' : stP2.regs .nat [] "vt_dist_proc_0_warp_id" = some (Tile.scalar w) := by
            have := hiterP2.1.2.2.2.1; rw [hproc] at this; exact this
          simp [evalOp, BlockState.setReg, hw', Tile.bop,
            ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, isW0]; rfl)]
        rfl
      have hiter1 : IterRegs cfg t 0 st1 := by
        have h := hiterP2; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [st1, BlockState.setReg] using h
      have hptgt1 : t < 65 → st1.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
        intro h65; simp [st1, BlockState.setReg]; exact hptgtP2 h65
      by_cases hw0 : w = 0
      · have hlEq : l.val = t := by simp [l]; omega
        have ht65 : t < 65 := by omega
        have hisW0 : isW0 = Bool.true := by simp [isW0, hw0]
        let isLt3 : Bool := decide ((l.val : Int) < 3)
        let st2 := st1.setReg "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" .bool [] (Tile.scalar isLt3)
        have hstep2 : stepPrefixCode
            [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] st1 = some st2 := by
          rw [stepPrefixCode_assign (by
            have hln : st1.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
              have := hiter1.1.2.2.1; rw [hproc] at this; exact this
            have hnti1 : st1.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (3 : Int)) := by
              simp [st1, BlockState.setReg]
            simp [evalOp, hln, hnti1, Tile.bop,
              ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, isLt3]; rfl)]
          rfl
        have hiter2 : IterRegs cfg t 0 st2 := by
          have h := hiter1; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [st2, BlockState.setReg] using h
        by_cases ht3 : t < 3
        · -- `t = 0, 1, 2`: load `psumAddr t`, run `hp2After`, store `psumAddr t := 32`, syncArr!
          have hisLt3 : isLt3 = Bool.true := by simp [isLt3, hlEq]; omega
          let stLd := st2.setReg (siteReg 43 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", t))
          have hstepLd : stepPrefixCode
              [.assign .ptr [] (siteReg 43 "_arg0")
                (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                  (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                    (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))] st2 = some stLd := by
            rw [stepPrefixCode_assign (by
              have hl' : st2.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
                have := hiter2.1.2.2.1; rw [hproc] at this; simpa [show t % 32 = t by omega] using this
              have hi' : st2.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
                have := hiter2.2.1; rw [hproc] at this; exact this
              simp [evalOp, hi', hl', Tile.bop,
                NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
            simp only [stepPrefixCode, stLd, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
          have hlsLd := lowerSite_load (cfg := cfg) (oracle := noBarOracle) (t := t) (pc := pc0)
            (state := stLd) (id := 43) (st := cfg.storage) (r := cfg.psum) (off := t)
            (by simp [stLd, BlockState.setReg, cfg, cfgNoBarrier, ScanConfig.ofV1])
          rw [cfg.psumGlobal] at hlsLd
          let restLd : Cursor :=
            { pc0 with
              work := ((([] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]]]) ++
                [.code (p2AfterLd.drop 1)]) ++ [.code nbTailAfterP2]) ++ [.iterations [] nbBody] }
          let codeLd : List Stmt :=
            ([.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                (minIntOp (.castNatToInt (.constNat 3))
                  (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                    (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
              .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] ++
             [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
                (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                  (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]) ++
             [.assign .ptr [] (siteReg 43 "_arg0")
                (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                  (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                    (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))]
          have hvwLd : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterP1, .iterations [] nbBody] ⟨stP2, []⟩ pc0 =
              some ⟨⟨stLd, codeLd⟩, some (loadSiteGroup 43 (cfg.psumAddr t), restLd)⟩ := by
            have hcond1 : st1.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.true) := by
              simp [st1, BlockState.setReg, hisW0]
            have hcond2 : st2.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" = some (Tile.scalar Bool.true) := by
              simp [st2, BlockState.setReg, hisLt3]
            simp only [nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody, List.take, List.drop,
              List.cons_append, List.nil_append,
              hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
              Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true,
              visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
              hstep1, hcond1, Tile.scalar, ↓reduceIte,
              hstep2, hcond2, hstepLd, hlsLd, visitSite, Option.bind_some, guard_true]
            rfl
          obtain ⟨restLd₁, hprepLd, hwkLd₁, hfieldsLd₁⟩ := cursor_prepare_of_strip_cut htTc hwkP2 hent hvwLd
          have hcellVal : sP2.mem.cell (cfg.psumAddr t) = .of .int (noBarStaleP2Vec l) := by
            have : t = 0 ∨ t = 1 ∨ t = 2 := by omega
            rcases this with rfl | rfl | rfl
            · simpa [noBarStaleP2Vec, l] using h0 rfl
            · simpa [noBarStaleP2Vec, l] using h1 rfl
            · simpa [noBarStaleP2Vec, l] using h2 rfl
          have hexLd := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
            htTc rfl rfl rfl hpP2 hniP2 hpcP2 hownP2 hprepLd
          obtain ⟨scA, sA, hrA, hpA, hniA, hpcA, hownA, hregsA, hothA, hcurA, hcellA, hcntA⟩ :=
            hexLd (.inl ⟨43, "partial_sum_ptr", t, noBarStaleP2Vec l, rfl, hcellVal⟩)
          have hcongrA := cursor_resume_strip_congr hwkLd₁ hfieldsLd₁ (loadSiteGroup 43 (cfg.psumAddr t)) [some (.of .int (noBarStaleP2Vec l))]
          rw [← hcurA, cursor_resume_loadSiteGroup (pc := restLd) hrlP2] at hcongrA
          have hneP2A : isEmptyCode (.code (p2AfterLd.drop 1)) = Bool.false := rfl
          have hwkA : stripEmptyCodes scA.cursor.work =
              [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]],
               .code (p2AfterLd.drop 1), .code nbTailAfterP2, .iterations [] nbBody] := by
            rw [hcongrA.1]
            simp only [restLd, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter,
              hneP2A, hneP2]
            simp [isEmptyCode]
          have hwsA : scA.cursor.wholeSimt = Bool.true := by rw [congrArg Cursor.wholeSimt hcongrA.2.1]; exact hwsP2
          have hinvA : scA.cursor.invalid = Bool.false := by rw [congrArg Cursor.invalid hcongrA.2.1]; exact hinvP2
          have hrlA : scA.cursor.readLanes = [] := congrArg Cursor.readLanes hcongrA.2.1
          have hctaA : scA.cursor.ctaPhase = 0 := by rw [congrArg Cursor.ctaPhase hcongrA.2.1]; exact hctaP2
          have hretA : scA.cursor.returned = some (⟨siteReg 43 "_result", .int, []⟩, [(0, .of .int (noBarStaleP2Vec l))]) :=
            congrArg Cursor.returned hcongrA.2.1
          have hstepA : scA.cursor.warpStep = 6 := by rw [congrArg Cursor.warpStep hcongrA.2.1]; exact hstepP2 hw0
          -- Step 2: from `sA`, run `hp2After` to hit `storeSiteGroup 50 (cfg.psumAddr t) 32`!
          let stA := sA.mem.view (.thread cfg.cta 0 t)
          have hentA := cursor_enter_int_scalar (s := stA) hinvA hretA
          let stA1 := (stA.setReg (siteReg 43 "_result") .int [] (Tile.scalar (noBarStaleP2Vec l))).setReg
              "vt_dist_proc_0_val" .int [] (Tile.scalar (noBarStaleP2Vec l))
          have hstepA2 : stepPrefixCode
              [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]
              (stA.setReg (siteReg 43 "_result") .int [] (Tile.scalar (noBarStaleP2Vec l))) = some stA1 := by
            rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
          have h43_0 : siteReg 43 "_arg0" = "__triton_dist_site43_arg0" := rfl
          have h43_r : siteReg 43 "_result" = "__triton_dist_site43_result" := rfl
          have hiterA1 : IterRegs cfg t 0 stA1 := by
            have hiterLd : IterRegs cfg t 0 stLd := by
              have h := hiter2; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
              simpa [stLd, BlockState.setReg, h43_0] using h
            have hiterA := (hregPres hregsA).2 t hiterLd
            simp only [IterRegs, BaseRegs, hproc, hprocNext] at hiterA ⊢
            simpa [stA1, BlockState.setReg, h43_r] using hiterA
          have hntiA1 : stA1.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (3 : Int)) := by
            simp [stA1, stA, BlockState.setReg, h43_r, h43_0, hregsA, stLd, st2, st1]
          have hptgtA1 : stA1.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
            simp [stA1, stA, BlockState.setReg, h43_r, h43_0, hregsA, stLd, st2, hptgt1 ht65]
          let codeA1 : List Stmt := [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]
          obtain ⟨cutSt, restSt, hvwSt, hpostSt⟩ :=
            hp2After ⟨stA1, codeA1⟩ { scA.cursor with work := [], returned := none } hw0
              hwsA hinvA hrlA hctaA rfl hstepA
              hiterA1 hntiA1 (by simp [stA1, BlockState.setReg]) hptgtA1
          rw [if_pos ht3] at hpostSt
          obtain ⟨hcnSt, hresSt, hwkSt, hwsSt, hinvSt, hrlSt, hctaSt, hretSt, hiterSt, hptgtSt⟩ := hpostSt
          have hvwSt' : visitWork (cfg.laneArgs noBarOracle t)
              [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]],
               .code (p2AfterLd.drop 1), .code nbTailAfterP2, .iterations [] nbBody]
              ⟨stA.setReg (siteReg 43 "_result") .int [] (Tile.scalar (noBarStaleP2Vec l)), []⟩
              { scA.cursor with work := [], returned := none } =
              some ⟨cutSt.evaluated, some (storeSiteGroup 50 (cfg.psumAddr t) 32, restSt)⟩ := by
            simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
              Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
              hstepA2, Option.bind_some, guard_true]
            cases cutSt; simp only at hcnSt; subst hcnSt; exact hvwSt
          obtain ⟨restSt₁, hprepSt, hwkSt₁, hfieldsSt₁⟩ := cursor_prepare_of_strip_cut htTc hwkA hentA hvwSt'
          have hexSt := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
            htTc rfl rfl rfl hpA hniA hpcA hownA hprepSt
          obtain ⟨scB, sB, hrB, hpB, hniB, hpcB, hownB, hregsB, hothB, hcurB, hpsB, hcellB, hcntB⟩ :=
            hexSt (.inr (.inl ⟨50, "partial_sum_ptr", t, 32, rfl⟩))
          have hcongrB := cursor_resume_strip_congr hwkSt₁ hfieldsSt₁ (storeSiteGroup 50 (cfg.psumAddr t) 32) [none]
          rw [← hcurB, hresSt [none]] at hcongrB
          have hwkB : stripEmptyCodes scB.cursor.work = [.code nbTailAfterP2, .iterations [] nbBody] := by
            rw [hcongrB.1]; exact hwkSt
          have hwsB : scB.cursor.wholeSimt = Bool.true := by rw [congrArg Cursor.wholeSimt hcongrB.2.1]; exact hwsSt
          have hinvB : scB.cursor.invalid = Bool.false := by rw [congrArg Cursor.invalid hcongrB.2.1]; exact hinvSt
          have hrlB : scB.cursor.readLanes = [] := by rw [congrArg Cursor.readLanes hcongrB.2.1]; exact hrlSt
          have hctaB : scB.cursor.ctaPhase = 0 := by rw [congrArg Cursor.ctaPhase hcongrB.2.1]; exact hctaSt
          have hretB : scB.cursor.returned = none := by rw [congrArg Cursor.returned hcongrB.2.1]; exact hretSt
          -- Step 3: from `sB`, hit `syncArrGroup cfg` (`mkSyncSite 51`) -> `laneAtB2`!
          let stB := sB.mem.view (.thread cfg.cta 0 t)
          have hentB := cursor_enter_none (pc := scB.cursor) (s := stB) hinvB hretB
          have hlsSy := lowerSite_sync (cfg := cfg) (oracle := noBarOracle) (t := t) htTc hwsB
            (pc := { scB.cursor with work := [], returned := none }) (state := stB) (id := 51) (st := cfg.storage)
          let restSy : Cursor :=
            { scB.cursor with
              work := [.emit (syncWaitGroup cfg 1)] ++ [.code nbTailAfterB2] ++ [.iterations [] nbBody],
              returned := none, ctaPhase := 1 }
          have hvwSy : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterP2, .iterations [] nbBody]
              ⟨stB, []⟩ { scB.cursor with work := [], returned := none } =
              some ⟨⟨stB, []⟩, some (syncArrGroup cfg, restSy)⟩ := by
            have hbd4 : nbTailAfterP2 = .site (mkSyncSite 51 cfg.storage) :: nbTailAfterB2 := rfl
            rw [hbd4]
            simp only [visitWork, visitNodes, visitNode, hlsSy, visitSite,
              Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, List.append_assoc]
            simp only [restSy, hctaB]
            rfl
          obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc hwkB hentB hvwSy
          have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
            htTc rfl rfl rfl hpB hniB hpcB hownB hprepSy
          obtain ⟨scC, sC, hrC, hpC, hniC, hpcC, hownC, hregsC, hothC, hcurC, hcellC, hcntC⟩ :=
            hexSy (.inr (.inr (.inl rfl)))
          have hcongrC := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
          rw [← hcurC, cursor_resume_readLane_none rfl] at hcongrC
          refine ⟨_, sC, run_append (run_append hrA hrB) hrC, hpC, hniC, ?_, ?_, ?_, ?_, ?_, ?_, fun h => by omega, by omega⟩
          · refine ⟨scC, hpcC, hownC,
              by rw [hcongrC.1]; simp only [restSy, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode],
              by rw [congrArg Cursor.wholeSimt hcongrC.2.1]; exact hwsB,
              by rw [congrArg Cursor.invalid hcongrC.2.1]; exact hinvB,
              by rw [congrArg Cursor.readLanes hcongrC.2.1]; exact hrlB,
              congrArg Cursor.ctaPhase hcongrC.2.1,
              congrArg Cursor.returned hcongrC.2.1,
              (hregPres hregsC).2 t ((hregPres hregsB).2 t hiterSt),
              fun _ => by rw [hregsC, hregsB]; exact hptgtSt⟩
          · intro a hne
            exact ⟨by rw [(hothC a hne).1, (hothB a hne).1, (hothA a hne).1],
              sameLocal_trans (hothA a hne).2 (sameLocal_trans (hothB a hne).2 (hothC a hne).2)⟩
          · intro p hp0' hp1' hp2'
            have hpNe : p ≠ cfg.psumAddr t := by
              have : t = 0 ∨ t = 1 ∨ t = 2 := by omega
              rcases this with rfl | rfl | rfl <;> assumption
            rw [hcellC, hcellB p hpNe, hcellA]
          · intro ht0; subst ht0
            refine ⟨by rw [hcellC]; exact hpsB,
              by rw [hcellC, hcellB _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcellA],
              by rw [hcellC, hcellB _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcellA]⟩
          · intro ht1; subst ht1
            refine ⟨by rw [hcellC, hcellB _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcellA],
              by rw [hcellC]; exact hpsB,
              by rw [hcellC, hcellB _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcellA]⟩
          · intro ht2; subst ht2
            refine ⟨by rw [hcellC, hcellB _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcellA],
              by rw [hcellC, hcellB _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcellA],
              by rw [hcellC]; exact hpsB⟩
        · -- `3 ≤ t < 32`: `val = 0 = noBarStaleP2Vec l`, run `hp2After` -> `syncArrGroup cfg` -> `laneAtB2`!
          have hisLt3 : isLt3 = Bool.false := by simp [isLt3, hlEq]; omega
          let stV := st2.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (0 : Int))
          have hstepV : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op] st2 = some stV := by
            rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]; rfl
          have hv0 : noBarStaleP2Vec l = 0 := by simp [noBarStaleP2Vec, hlEq]; omega
          have hiterV : IterRegs cfg t 0 stV := by
            have h := hiter2; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
            simpa [stV, BlockState.setReg] using h
          let codeV : List Stmt :=
            ([.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                (minIntOp (.castNatToInt (.constNat 3))
                  (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                    (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
              .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] ++
              [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
                (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                  (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]) ++
              [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op]
          obtain ⟨cutSy, restSy, hvwSy, hpostSy⟩ :=
            hp2After ⟨stV, codeV⟩ pc0 hw0 hwsP2 hinvP2 hrlP2 hctaP2 rfl (hstepP2 hw0)
              hiterV (by simp [stV, st2, st1, BlockState.setReg])
              (by rw [hv0]; simp [stV, BlockState.setReg])
              (by simp [stV, st2, BlockState.setReg, hptgt1 ht65])
          rw [if_neg ht3] at hpostSy
          obtain ⟨hcnSy, hresSy, hwkSy, hwsSy, hinvSy, hrlSy, hctaSy, hretSy, hiterSy, hptgtSy⟩ := hpostSy
          have hvwSy' : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterP1, .iterations [] nbBody] ⟨stP2, []⟩ pc0 =
              some ⟨cutSy.evaluated, some (syncArrGroup cfg, restSy)⟩ := by
            have hcond1 : st1.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.true) := by
              simp [st1, BlockState.setReg, hisW0]
            have hcond2 : st2.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" = some (Tile.scalar Bool.false) := by
              simp [st2, BlockState.setReg, hisLt3]
            let y2Pre : List Node := match nbTailAfterP1 with | _ :: .branch _ y _ :: _ => y.take 2 | _ => []
            have hnbSplit : nbTailAfterP1 =
                [.code [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                          (minIntOp (.castNatToInt (.constNat 3))
                            (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                              (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
                        .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                          (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))],
                 .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" (y2Pre ++ p2AfterLd.drop 1) []] ++ nbTailAfterP2 := rfl
            let code1 : List Stmt :=
              [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                 (minIntOp (.castNatToInt (.constNat 3))
                   (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                     (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
               .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                 (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))]
            have hy2Pre : visitNodes (cfg.laneArgs noBarOracle t) y2Pre ⟨st1, code1⟩ pc0 =
                some (Advance.more ⟨stV, codeV⟩ pc0) := by
              simp only [y2Pre, nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody,
                List.take, List.drop, List.cons_append, List.nil_append,
                hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
                visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, Bool.false_eq_true,
                Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
                hstep2, hcond2, Tile.scalar, ↓reduceIte, hstepV]
              rfl
            rw [hnbSplit]
            simp only [visitWork, List.cons_append, List.nil_append, visitNodes, visitNode,
              Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
              Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
              hstep1, hcond1, Tile.scalar, ↓reduceIte]
            rw [hnodesApp _ _ _ _ _ _ hy2Pre]
            simp only [visitWork, Bind.bind, Option.bind, Pure.pure, Option.pure_def] at hvwSy
            cases hres : visitNodes (cfg.laneArgs noBarOracle t) (p2AfterLd.drop 1) ⟨stV, codeV⟩ pc0 with
            | none => rw [hres] at hvwSy; cases hvwSy
            | some adv =>
              rw [hres] at hvwSy
              cases adv with
              | more p k =>
                simp only at hvwSy ⊢
                cases cutSy; simp only at hcnSy; subst hcnSy; exact hvwSy
              | cut p evt k =>
                simp only at hvwSy ⊢
                cases hvwSy; simp only at hcnSy; cases hcnSy
                simp [List.append_assoc]
          obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc hwkP2 hent hvwSy'
          have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
            htTc rfl rfl rfl hpP2 hniP2 hpcP2 hownP2 hprepSy
          obtain ⟨scC, sC, hrC, hpC, hniC, hpcC, hownC, hregsC, hothC, hcurC, hcellC, hcntC⟩ :=
            hexSy (.inr (.inr (.inl rfl)))
          have hcongrC := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
          rw [← hcurC, hresSy [none]] at hcongrC
          refine ⟨_, sC, hrC, hpC, hniC, ?_, hothC, fun p _ _ _ => hcellC p,
            fun h => by omega, fun h => by omega, fun h => by omega, fun _ => hcellC, by omega⟩
          exact ⟨scC, hpcC, hownC, by rw [hcongrC.1]; exact hwkSy,
            by rw [congrArg Cursor.wholeSimt hcongrC.2.1]; exact hwsSy,
            by rw [congrArg Cursor.invalid hcongrC.2.1]; exact hinvSy,
            by rw [congrArg Cursor.readLanes hcongrC.2.1]; exact hrlSy,
            by rw [congrArg Cursor.ctaPhase hcongrC.2.1]; exact hctaSy,
            by rw [congrArg Cursor.returned hcongrC.2.1]; exact hretSy,
            (hregPres hregsC).2 t hiterSy, fun _ => by rw [hregsC]; exact hptgtSy⟩
      · -- `w > 0` (`32 ≤ t < 96`): skips Phase 2 and hits `syncArrGroup cfg` (`mkSyncSite 51`) -> `laneAtB2`!
        have hisW0 : isW0 = Bool.false := by simp [isW0, hw0]
        have hlsSy := lowerSite_sync (cfg := cfg) (oracle := noBarOracle) (t := t) htTc hwsP2
          (pc := pc0) (state := st1) (id := 51) (st := cfg.storage)
        let restSy : Cursor :=
          { pc0 with
            work := [.emit (syncWaitGroup cfg 1)] ++ [.code nbTailAfterB2] ++ [.iterations [] nbBody],
            ctaPhase := 1 }
        let code1 : List Stmt :=
          [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
             (minIntOp (.castNatToInt (.constNat 3))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                 (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
             (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))]
        have hvwSy : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterP1, .iterations [] nbBody] ⟨stP2, []⟩ pc0 =
            some ⟨⟨st1, code1⟩, some (syncArrGroup cfg, restSy)⟩ := by
          have hcond1 : st1.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.false) := by
            simp [st1, BlockState.setReg, hisW0]
          have hnbP1 : nbTailAfterP1 =
              [.code code1,
               .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" y2Full [],
               .site (mkSyncSite 51 cfg.storage)] ++ nbTailAfterB2 := rfl
          rw [hnbP1]
          simp only [List.cons_append, List.nil_append, visitWork, visitNodes, visitNode, code1,
            Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, Bool.false_eq_true,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
            hstep1, hcond1, Tile.scalar, ↓reduceIte, hlsSy, visitSite]
          simp only [restSy, pc0, hctaP2, List.append_assoc, List.cons_append, List.nil_append]
        obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc hwkP2 hent hvwSy
        have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hpP2 hniP2 hpcP2 hownP2 hprepSy
        obtain ⟨scC, sC, hrC, hpC, hniC, hpcC, hownC, hregsC, hothC, hcurC, hcellC, hcntC⟩ :=
          hexSy (.inr (.inr (.inl rfl)))
        have hcongrC := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
        rw [← hcurC, cursor_resume_readLane_none rfl] at hcongrC
        refine ⟨_, sC, hrC, hpC, hniC, ?_, hothC, fun p _ _ _ => hcellC p,
          fun h => by omega, fun h => by omega, fun h => by omega, fun _ => hcellC, by omega⟩
        exact ⟨scC, hpcC, hownC,
          by rw [hcongrC.1]; simp only [restSy, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode],
          by rw [congrArg Cursor.wholeSimt hcongrC.2.1]; exact hwsP2,
          by rw [congrArg Cursor.invalid hcongrC.2.1]; exact hinvP2,
          by rw [congrArg Cursor.readLanes hcongrC.2.1]; exact hrlP2,
          congrArg Cursor.ctaPhase hcongrC.2.1,
          congrArg Cursor.returned hcongrC.2.1,
          (hregPres hregsC).2 t hiter1, fun h65 => by rw [hregsC]; exact hptgt1 h65⟩
    -- Sub-helper C: Phase 1 after `val` is assigned (`p1AfterLd.drop 1`, `pc0.warpStep = 1`),
    -- runs `visitNodes_warpPrefixArm` -> either `storeSiteGroup 41 (cfg.psumAddr w) _` (for `t ∈ {31, 63, 64}`)
    -- or falls directly into `nbTailAfterP1` (which we feed to `hfromP2`!).
    -- Even better: compute `visitNodes` of `p1AfterLd.drop 1` ONLY (returns `.more` if `t ∉ {31, 63, 64}` or `.cut` at `st 41`)!
    have hp1After : ∀ (ev : Prefix) (pc0 : Cursor),
        pc0.wholeSimt = Bool.true → pc0.invalid = Bool.false → pc0.readLanes = [] →
        pc0.ctaPhase = 0 → pc0.returned = none → pc0.warpStep = 1 →
        IterRegs cfg t 0 ev.state →
        ev.state.regs .int [] "vt_dist_proc_0_val" =
          some (Tile.scalar (phase1InitVec 65 (fun _ => 1) (w * 32) l)) →
        ∃ (res : Advance),
          visitNodes (cfg.laneArgs noBarOracle t) (p1AfterLd.drop 1) ev pc0 = some res ∧
          if hL : l.val = vlen - 1 then
            ∃ ev' rest, res = Advance.cut ev' (storeSiteGroup 41 (cfg.psumAddr w) (if w < 2 then 32 else 1)) rest ∧
              (∀ vs, rest.resume (storeSiteGroup 41 (cfg.psumAddr w) (if w < 2 then 32 else 1)) vs = rest) ∧
              stripEmptyCodes rest.work = [] ∧
              rest.wholeSimt = Bool.true ∧ rest.invalid = Bool.false ∧ rest.readLanes = [] ∧
              rest.ctaPhase = 0 ∧ rest.returned = none ∧
              rest.warpStep = 1 + warpPrefixStages vlen ∧
              IterRegs cfg t 0 ev'.state ∧
              (t < 65 → ev'.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)))
          else
            ∃ ev', res = Advance.more ev' { pc0 with warpStep := 1 + warpPrefixStages vlen } ∧
              IterRegs cfg t 0 ev'.state ∧
              (t < 65 → ev'.state.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int))) := by
      intro ev pc0 hws0 hinv0 hrl0 hcta0 hret0 hwsStep hiter0 hval0
      let s1 := (((((ev.state.setReg (helper 0) .int [] (Tile.scalar (phase1InitVec 65 (fun _ => 1) (w * 32) l))).setReg
          (helper 1) .nat [] (Tile.scalar l.val)).setReg
          (helper 2) .int [] (Tile.scalar (vlen : Int))).setReg
          (helper 3) .int [] (Tile.scalar (1 : Int))).setReg
          "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" .bool [] (Tile.scalar Bool.true))
      have hstep1 : stepPrefixCode
          [.assign .int [] (helper 0) (.ref .int [] "vt_dist_proc_0_val"),
           .assign .nat [] (helper 1) (.ref .nat [] "vt_dist_proc_0_lane_id"),
           .assign .int [] (helper 2) (.ref .int [] "vt_dist_proc_0_valid_len"),
           .assign .int [] (helper 3) (.constInt 1),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" (guardOp (helper 2) (helper 3))] ev.state = some s1 := by
        rw [stepPrefixCode_assign (by simp [evalOp, hval0]; rfl)]
        rw [stepPrefixCode_assign (by
          have hln : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
            have := hiter0.1.2.2.1; rw [hproc] at this; exact this
          simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_lane_id" ≠ helper 0 by decide, hln]; rfl)]
        rw [stepPrefixCode_assign (by
          have hv : ev.state.regs .int [] "vt_dist_proc_0_valid_len" = some (Tile.scalar (vlen : Int)) := by
            have := hiter0.2.2.2.2; rw [hproc] at this
            have hvEq : min (32 : Int) ((cfg.nsplits : Int) - ((0 * cfg.numWarps + t / 32) * 32 : Nat)) = (vlen : Int) := by
              simp [vlen, w, cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.nsplits]; omega
            rw [hvEq] at this; exact this
          simp [evalOp, BlockState.setReg, show "vt_dist_proc_0_valid_len" ≠ helper 1 by decide,
            show "vt_dist_proc_0_valid_len" ≠ helper 0 by decide, hv]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
        rw [stepPrefixCode_assign (evalOp_guardOp
          (by simp [BlockState.setReg, show helper 2 ≠ helper 3 by decide]; rfl)
          (by simp [BlockState.setReg]; rfl))]
        have hg : decide ((1 : Int) < min ((vlen : Int) * 2) 32) = Bool.true := by simp; omega
        rw [hg]; rfl
      let code1 : List Stmt :=
        ev.code ++
          [.assign .int [] (helper 0) (.ref .int [] "vt_dist_proc_0_val"),
           .assign .nat [] (helper 1) (.ref .nat [] "vt_dist_proc_0_lane_id"),
           .assign .int [] (helper 2) (.ref .int [] "vt_dist_proc_0_valid_len"),
           .assign .int [] (helper 3) (.constInt 1),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" (guardOp (helper 2) (helper 3))]
      let ev1 : Prefix := ⟨s1, code1⟩
      have hrun1 : Prefix.run ev
          [.assign .int [] (helper 0) (.ref .int [] "vt_dist_proc_0_val"),
           .assign .nat [] (helper 1) (.ref .nat [] "vt_dist_proc_0_lane_id"),
           .assign .int [] (helper 2) (.ref .int [] "vt_dist_proc_0_valid_len"),
           .assign .int [] (helper 3) (.constInt 1),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" (guardOp (helper 2) (helper 3))] =
          some ev1 := prefixRun_eq rfl hstep1
      have hdisj : helper 0 ≠ helper 1 ∧ helper 0 ≠ helper 2 ∧ helper 0 ≠ helper 3 ∧ helper 0 ≠ helper 4 ∧
          helper 1 ≠ helper 2 ∧ helper 1 ≠ helper 3 ∧ helper 1 ≠ helper 4 ∧
          helper 2 ≠ helper 3 ∧ helper 2 ≠ helper 4 ∧ helper 3 ≠ helper 4 := by decide
      have hfresh : ∀ j < 5, ∀ suf,
          siteReg (36 + j) suf ≠ helper 0 ∧ siteReg (36 + j) suf ≠ helper 1 ∧
          siteReg (36 + j) suf ≠ helper 2 ∧ siteReg (36 + j) suf ≠ helper 3 ∧
          siteReg (36 + j) suf ≠ helper 4 := fun j _ suf =>
        ⟨siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _,
         siteReg_ne_helper _ _ _, siteReg_ne_helper _ _ _⟩
      have hcondF : ∀ c : String, c.startsWith "__triton_dist_control_9_0_58_0_2_0_3_0_5" →
          c ≠ helper 0 ∧ c ≠ helper 1 ∧ c ≠ helper 2 ∧ c ≠ helper 3 ∧ c ≠ helper 4 := fun c hc =>
        ⟨ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 0,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 1,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 2,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 3,
         ctrl_startsWith_ne_helper (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl) hc 4⟩
      have harm := visitNodes_warpPrefixArm (cfg := cfg) (oracle := noBarOracle) (w := w) hwLt
        (l := l) (sBase := 36) (v := helper 0) (lane := helper 1) (len := helper 2)
        (ctr := helper 3) (res := helper 4) (cond := "__triton_dist_control_9_0_58_0_2_0_3_0_5")
        hdisj hfresh (by decide) hcondF (lenVal := vlen) hvlenLe (init := phase1InitVec 65 (fun _ => 1) (w * 32))
        (fun j => by unfold phase1InitVec; split_ifs <;> omega)
        (by
          have hle := phase1InitVec_total_le 65 (fun _ => 1) (w * 32)
          have h65 : Route.exclScan (fun _ => 1) 65 < 2 ^ 31 := by decide
          omega)
        (ws0 := 1) (fun k hk _ => hP1Or w hwLt k hk)
        (ev := ev1) (pc := pc0)
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 0 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide, windowSumInt_zero])
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 1 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide])
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 2 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide])
        (by simp [ev1, s1, BlockState.setReg, hdisj, show helper 3 ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" by decide]) hwsStep (by omega)
      rw [hwl] at harm
      obtain ⟨ev2, hvisitArm, hv2, hpresArm⟩ := harm
      have hpresProc : ∀ d sh r, r.startsWith "vt_dist_proc_" ∨ r = "out_splits" →
          ev2.state.regs d sh r = ev.state.regs d sh r := by
        intro d sh r hr
        have hneH : ∀ k, r ≠ helper k := fun k => proc_ne_helper hr k
        have hneS : ∀ j < 5, ∀ suf, r ≠ siteReg (36 + j) suf := fun j _ suf => proc_ne_siteReg hr _ suf
        have hneC : ¬ r.startsWith "__triton_dist_control_9_0_58_0_2_0_3_0_5" :=
          proc_not_startsWith_ctrl hr (sw_lit "9_0_58_0_2_0_3_0_5" (by decide) rfl)
        have h1 := hpresArm d sh r (hneH 0) (hneH 3) (hneH 4) hneS hneC
        have hneC0 : r ≠ "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" :=
          fun heq => hneC (by subst heq; exact sw_lit "_condition" (by decide) rfl)
        simpa [ev1, s1, BlockState.setReg, hneH 0, hneH 1, hneH 2, hneH 3, hneC0] using h1
      let incV : Int := windowSumInt (warpPrefixStages vlen) (phase1InitVec 65 (fun _ => 1) (w * 32)) l
      have hv2' : ev2.state.regs .int [] (helper 0) = some (Tile.scalar incV) := hv2
      let tgtV : Int := incV - phase1InitVec 65 (fun _ => 1) (w * 32) l
      have htgtEq : t < 65 → tgtV = (l.val : Int) := by
        intro h65
        have hinc65 : incV = (l.val : Int) + 1 := hP1Val t h65
        have hltm : l.val < min 32 (65 - w * 32) := by simp [w, l]; omega
        simp [tgtV, hinc65, phase1InitVec, hltm]
      let isLast : Bool := decide ((l.val : Int) = (vlen : Int) - 1)
      let s3 := (((ev2.state.setReg "vt_dist_proc_0_prefix_inclusive" .int [] (Tile.scalar incV)).setReg
          "vt_dist_proc_0_prefix_target" .int [] (Tile.scalar tgtV)).setReg
          "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition" .bool [] (Tile.scalar isLast))
      have hstep3 : stepPrefixCode
          [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 0)),
           .assign .int [] "vt_dist_proc_0_prefix_target"
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_prefix_inclusive") (.ref .int [] "vt_dist_proc_0_val")),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition"
             (.eq .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 1)))] ev2.state = some s3 := by
        rw [stepPrefixCode_assign (by simp [evalOp, hv2']; rfl)]
        rw [stepPrefixCode_assign (by
          have hv2p := hpresProc .int [] "vt_dist_proc_0_val" (.inl (sw_lit "0_val" (by decide) rfl))
          simp [evalOp, BlockState.setReg, hv2p, hval0, Tile.bop,
            NumericDType.sub, -Tile.scalar_eta, Tile.scalar, tgtV]; rfl)]
        rw [stepPrefixCode_assign (by
          have hl2 := hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))
          have hvl2 := hpresProc .int [] "vt_dist_proc_0_valid_len" (.inl (sw_lit "0_valid_len" (by decide) rfl))
          have hl0' : ev.state.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
            have := hiter0.1.2.2.1; rw [hproc] at this; exact this
          have hvl0' : ev.state.regs .int [] "vt_dist_proc_0_valid_len" = some (Tile.scalar (vlen : Int)) := by
            have := hiter0.2.2.2.2; rw [hproc] at this
            have hvEq : min (32 : Int) ((cfg.nsplits : Int) - ((0 * cfg.numWarps + t / 32) * 32 : Nat)) = (vlen : Int) := by
              simp [vlen, w, cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.nsplits]; omega
            rw [hvEq] at this; exact this
          simp [evalOp, BlockState.setReg, hl2, hvl2, hl0', hvl0',
            Tile.bop, NumericDType.sub, ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, isLast]; rfl)]
        rfl
      let ev3 : Prefix := ⟨s3, ev2.code ++
          [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 0)),
           .assign .int [] "vt_dist_proc_0_prefix_target"
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_prefix_inclusive") (.ref .int [] "vt_dist_proc_0_val")),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition"
             (.eq .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 1)))]⟩
      have hrun3 : Prefix.run ev2
          [.assign .int [] "vt_dist_proc_0_prefix_inclusive" (.ref .int [] (helper 0)),
           .assign .int [] "vt_dist_proc_0_prefix_target"
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_prefix_inclusive") (.ref .int [] "vt_dist_proc_0_val")),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition"
             (.eq .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 1)))] = some ev3 := prefixRun_eq rfl hstep3
      have hiter3 : IterRegs cfg t 0 s3 := by
        have h := hiter0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
        · simpa [s3, BlockState.setReg, hpresProc .ptr [] "out_splits" (.inr rfl)] using h.1.1
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_1_nsplits" (.inl (sw_lit "1_nsplits" (by decide) rfl))] using h.1.2.1
        · simpa [s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_lane_id" (.inl (sw_lit "0_lane_id" (by decide) rfl))] using h.1.2.2.1
        · simpa [s3, BlockState.setReg, hpresProc .nat [] "vt_dist_proc_0_warp_id" (.inl (sw_lit "0_warp_id" (by decide) rfl))] using h.1.2.2.2.1
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_total_tiles" (.inl (sw_lit "0_total_tiles" (by decide) rfl))] using h.1.2.2.2.2.1
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_iters" (.inl (sw_lit "0_iters" (by decide) rfl))] using h.1.2.2.2.2.2
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_i" (.inl (sw_lit "0_i" (by decide) rfl))] using h.2.1
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_warp_task_id" (.inl (sw_lit "0_warp_task_id" (by decide) rfl))] using h.2.2.1
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_tile_start" (.inl (sw_lit "0_tile_start" (by decide) rfl))] using h.2.2.2.1
        · simpa [s3, BlockState.setReg, hpresProc .int [] "vt_dist_proc_0_valid_len" (.inl (sw_lit "0_valid_len" (by decide) rfl))] using h.2.2.2.2
      by_cases hL : l.val = vlen - 1
      · have hisL : isLast = Bool.true := by simp [isLast]; omega
        have hincEq : incV = if w < 2 then 32 else 1 := by
          have htL := hisLastIff.mp hL
          rcases htL with ht' | ht' | ht' <;> (have := hP1Val t (by omega); subst ht'; simpa [incV, vlen, w, l] using this)
        let s4 := (s3.setReg (siteReg 41 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", w))).setReg
            (siteReg 41 "_arg1") .int [] (Tile.scalar (if w < 2 then 32 else 1))
        have hstep4 : stepPrefixCode
            [.assign .ptr [] (siteReg 41 "_arg0") (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName)) (.castIntToNat (.ref .int [] "vt_dist_proc_0_warp_task_id"))),
             .assign .int [] (siteReg 41 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] s3 = some s4 := by
          rw [stepPrefixCode_assign (by
            have hwt : s3.regs .int [] "vt_dist_proc_0_warp_task_id" = some (Tile.scalar (w : Int)) := by
              have := hiter3.2.2.1; rw [hproc] at this; simpa [cfg, cfgNoBarrier, ScanConfig.ofV1, w] using this
            simp [evalOp, hwt, Tile.bop, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rw [stepPrefixCode_assign (by simp [evalOp, s3, BlockState.setReg, show "vt_dist_proc_0_prefix_inclusive" ≠ siteReg 41 "_arg0" by decide, hincEq]; rfl)]
          simp only [stepPrefixCode, s4, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add,
            show (w ≤ 1) ↔ (w < 2) by omega]
        let ev4 : Prefix := ⟨s4, ev3.code ++
            [.assign .ptr [] (siteReg 41 "_arg0") (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName)) (.castIntToNat (.ref .int [] "vt_dist_proc_0_warp_task_id"))),
             .assign .int [] (siteReg 41 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")]⟩
        have hrun4 : Prefix.run ev3
            [.assign .ptr [] (siteReg 41 "_arg0") (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName)) (.castIntToNat (.ref .int [] "vt_dist_proc_0_warp_task_id"))),
             .assign .int [] (siteReg 41 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_inclusive")] = some ev4 := prefixRun_eq rfl hstep4
        have hlsSt := lowerSite_store (cfg := cfg) (oracle := noBarOracle) (t := t)
          (pc := { pc0 with warpStep := 1 + warpPrefixStages vlen }) (state := s4) (id := 41)
          (st := cfg.storage) (r := cfg.psum) (off := w) (v := if w < 2 then 32 else 1)
          (by simp [s4, BlockState.setReg, siteReg, cfg, cfgNoBarrier, ScanConfig.ofV1]) (by simp [s4, BlockState.setReg])
        rw [cfg.psumGlobal] at hlsSt
        let rest : Cursor := { pc0 with warpStep := 1 + warpPrefixStages vlen, work := ([] ++ [.code []]) ++ [.code []] }
        refine ⟨Advance.cut ev4 (storeSiteGroup 41 (cfg.psumAddr w) (if w < 2 then 32 else 1)) rest, ?_, ?_⟩
        · have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" = some (Tile.scalar Bool.true) := by
            simp [ev1, s1, BlockState.setReg]
          have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition" = some (Tile.scalar Bool.true) := by
            simp [ev3, s3, BlockState.setReg, hisL]
          simp only [p1AfterLd, nbBody, noBarrierLoopBody, scanSpecLoopBody,
            List.take, List.drop, List.cons_append, List.nil_append,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def,
            visitNodes, visitNode, hrun1, hcond1, Tile.scalar, ↓reduceIte,
            hvisitArm, hrun3, hcond3, hrun4, hlsSt, visitSite, Option.bind_some]
          rfl
        · rw [dif_pos hL]
          have h41_0 : siteReg 41 "_arg0" = "__triton_dist_site41_arg0" := rfl
          have h41_1 : siteReg 41 "_arg1" = "__triton_dist_site41_arg1" := rfl
          refine ⟨ev4, rest, rfl, fun _ => cursor_resume_readLane_none rfl,
            by simp [rest, stripEmptyCodes, isEmptyCode], hws0, hinv0, hrl0, hcta0, hret0, rfl, ?_,
            fun h65 => by simp [ev4, s4, s3, BlockState.setReg, h41_0, h41_1, htgtEq h65]⟩
          have h := hiter3; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [ev4, s4, BlockState.setReg, h41_0, h41_1] using h
      · have hisL : isLast = Bool.false := by simp [isLast]; omega
        refine ⟨Advance.more ev3 { pc0 with warpStep := 1 + warpPrefixStages vlen }, ?_, ?_⟩
        · have hcond1 : ev1.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_5_condition" = some (Tile.scalar Bool.true) := by
            simp [ev1, s1, BlockState.setReg]
          have hcond3 : ev3.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_8_condition" = some (Tile.scalar Bool.false) := by
            simp [ev3, s3, BlockState.setReg, hisL]
          simp only [p1AfterLd, nbBody, noBarrierLoopBody, scanSpecLoopBody,
            List.take, List.drop, List.cons_append, List.nil_append,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def,
            visitNodes, visitNode, hrun1, hcond1, Tile.scalar, ↓reduceIte,
            hvisitArm, hrun3, hcond3, Option.bind_some]
          rfl
        · rw [dif_neg hL]
          exact ⟨ev3, rfl, hiter3, fun h65 => by simp [ev3, s3, BlockState.setReg, htgtEq h65]⟩
    -- Now execute from `laneAtStart s t` (prelude + Phase 1 -> `hfromP2`)!
    let sc0 := ScanCursor.startNoBarrier cfg t
    let st0 := s.mem.view (.thread cfg.cta 0 t)
    have hinit : LaneInitRegs cfg st0 := hstart.2
    have hpc0 : s.pc (.thread cfg.cta 0 t) = some (.ready sc0) := hstart.1
    let pc0 : Cursor := { sc0.cursor with work := [], returned := none }
    have hent0 := cursor_enter_none (pc := sc0.cursor) (s := st0) rfl rfl
    let st1 := (st0.setReg (siteReg 31 "_result") .nat [] (Tile.scalar t)).setReg
        "vt_dist_proc_0_lane" .nat [] (Tile.scalar t)
    let st2 := (((((st1.setReg (siteReg 32 "_result") .nat [] (Tile.scalar 96)).setReg
        "vt_dist_proc_0_width" .nat [] (Tile.scalar 96)).setReg
        "vt_dist_proc_0_M" .int [] (Tile.scalar (5 : Int))).setReg
        "vt_dist_proc_0_N" .int [] (Tile.scalar (13 : Int))).setReg
        "vt_dist_proc_1_nsplits" .int [] (Tile.scalar (65 : Int)))
    let st3 := (st2.setReg (siteReg 33 "_result") .nat [] (Tile.scalar t)).setReg
        "vt_dist_proc_1_thread_idx" .nat [] (Tile.scalar t)
    let st4 := (((((st3.setReg (siteReg 34 "_result") .nat [] (Tile.scalar l.val)).setReg
        "vt_dist_proc_0_lane_id" .nat [] (Tile.scalar l.val)).setReg
        "vt_dist_proc_0_warp_id" .nat [] (Tile.scalar w)).setReg
        "vt_dist_proc_0_prefix_target" .int [] (Tile.scalar (0 : Int))).setReg
        "__triton_dist_control_9_0_58_condition" .bool [] (Tile.scalar Bool.true))
    let st5 := (((((st4.setReg "vt_dist_proc_0_total_tiles" .int [] (Tile.scalar (3 : Int))).setReg
        "vt_dist_proc_0_iters" .int [] (Tile.scalar (1 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_start" .int [] (Tile.scalar (0 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_stop" .int [] (Tile.scalar (1 : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_step" .nat [] (Tile.scalar 1))
    let stI := st5.setReg "vt_dist_proc_0_i" .int [] (Tile.scalar (0 : Int))
    have hstepI : stepPrefixCode [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)] st5 = some stI := by
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
    let stHdr := ((((stI.setReg "vt_dist_proc_0_warp_task_id" .int [] (Tile.scalar (w : Int))).setReg
        "vt_dist_proc_0_tile_start" .int [] (Tile.scalar ((w : Int) * 32))).setReg
        "vt_dist_proc_0_valid_len" .int [] (Tile.scalar (vlen : Int))).setReg
        "__triton_dist_control_9_0_58_0_2_0_3_condition" .bool [] (Tile.scalar Bool.true))
    let lLtB : Bool := decide ((l.val : Int) < (vlen : Int))
    let stC0 := stHdr.setReg "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition" .bool [] (Tile.scalar lLtB)
    have hiterC0 : IterRegs cfg t 0 stC0 := by
      have hvEq : (vlen : Int) = min 32 (65 - (t : Int) / 32 * 32) := by
        simp [vlen, w]; omega
      have hnsCfg : cfg.nsplits = 65 := by simp [cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.nsplits]
      have htotCfg : cfg.totalTiles = 3 := by simp [cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.totalTiles, ScanConfig.nsplits]; decide
      have hitCfg : cfg.numIters = 1 := by simp [cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.numIters, ScanConfig.totalTiles, ScanConfig.nsplits]; decide
      have ho0 : st0.regs .ptr [] "out_splits" = some (Tile.scalar (cfg.outs, 0)) := hinit.2.2
      have h31 : siteReg 31 "_result" = "__triton_dist_site31_result" := rfl
      have h32 : siteReg 32 "_result" = "__triton_dist_site32_result" := rfl
      have h33 : siteReg 33 "_result" = "__triton_dist_site33_result" := rfl
      have h34 : siteReg 34 "_result" = "__triton_dist_site34_result" := rfl
      simp only [IterRegs, BaseRegs, hproc, hprocNext, hnsCfg, htotCfg, hitCfg]
      refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
      · simp [stC0, stHdr, stI, st5, st4, st3, st2, st1, BlockState.setReg, h31, h32, h33, h34, ho0]
      all_goals
        simp [stC0, stHdr, stI, st5, st4, st3, st2, st1, BlockState.setReg, h31, h32, h33, h34,
          hvEq, cfg, cfgNoBarrier, ScanConfig.ofV1, w, l]
    let code4 : List Stmt :=
      ((((([.assign .nat [] (siteReg 31 "_result") (.constNat t)] ++
        [.assign .nat [] "vt_dist_proc_0_lane" (.ref .nat [] (siteReg 31 "_result"))]) ++
        [.assign .nat [] (siteReg 32 "_result") (.constNat 96)]) ++
        [.assign .nat [] "vt_dist_proc_0_width" (.ref .nat [] (siteReg 32 "_result")),
         .assign .int [] "vt_dist_proc_0_M" (.castNatToInt (.ref .nat [] "N")),
         .assign .int [] "vt_dist_proc_0_N" (.castNatToInt (.ref .nat [] "M")),
         .assign .int [] "vt_dist_proc_1_nsplits"
           (.mul .int .nil (.ref .int [] "vt_dist_proc_0_M") (.ref .int [] "vt_dist_proc_0_N"))]) ++
        [.assign .nat [] (siteReg 33 "_result") (.constNat t)]) ++
        [.assign .nat [] "vt_dist_proc_1_thread_idx" (.ref .nat [] (siteReg 33 "_result"))]) ++
        [.assign .nat [] (siteReg 34 "_result") (.constNat l.val)] ++
        [.assign .nat [] "vt_dist_proc_0_lane_id" (.ref .nat [] (siteReg 34 "_result")),
         .assign .nat [] "vt_dist_proc_0_warp_id" (.floorDiv .nat .nil (.ref .nat [] "vt_dist_proc_1_thread_idx")
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
         .assign .int [] "vt_dist_proc_0_prefix_target" cast0Int32Op,
         .assign .bool [] "__triton_dist_control_9_0_58_condition" (.le .nat .nil (.constNat 1) (.constNat 1))]
    have hpre4 :
        visitNodes (cfg.laneArgs noBarOracle t) (scanSpecPrelude (scanLayout Bool.true) 1 cfg.storage)
          ⟨st0, []⟩ pc0 = some (Advance.more ⟨st4, code4⟩ { pc0 with warpStep := 1 }) := by
      have htc96 : cfg.threadCount = 96 := rfl
      have h31 : siteReg 31 "_result" = "__triton_dist_site31_result" := rfl
      have h32 : siteReg 32 "_result" = "__triton_dist_site32_result" := rfl
      have h34 : siteReg 34 "_result" = "__triton_dist_site34_result" := rfl
      have h1 : stepPrefixCode [.assign .nat [] "vt_dist_proc_0_lane" (.ref .nat [] (siteReg 31 "_result"))]
          (st0.setReg (siteReg 31 "_result") .nat [] (Tile.scalar t)) = some st1 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have h2 : stepPrefixCode
          [.assign .nat [] "vt_dist_proc_0_width" (.ref .nat [] (siteReg 32 "_result")),
           .assign .int [] "vt_dist_proc_0_M" (.castNatToInt (.ref .nat [] "N")),
           .assign .int [] "vt_dist_proc_0_N" (.castNatToInt (.ref .nat [] "M")),
           .assign .int [] "vt_dist_proc_1_nsplits"
             (.mul .int .nil (.ref .int [] "vt_dist_proc_0_M") (.ref .int [] "vt_dist_proc_0_N"))]
          (st1.setReg (siteReg 32 "_result") .nat [] (Tile.scalar 96)) = some st2 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, st1, BlockState.setReg, h31, h32, hinit.2.1, cfg, cfgNoBarrier, ScanConfig.ofV1]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, st1, BlockState.setReg, h31, h32, hinit.1, cfg, cfgNoBarrier, ScanConfig.ofV1]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      have h3 : stepPrefixCode [.assign .nat [] "vt_dist_proc_1_thread_idx" (.ref .nat [] (siteReg 33 "_result"))]
          (st2.setReg (siteReg 33 "_result") .nat [] (Tile.scalar t)) = some st3 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have h4 : stepPrefixCode
          [.assign .nat [] "vt_dist_proc_0_lane_id" (.ref .nat [] (siteReg 34 "_result")),
           .assign .nat [] "vt_dist_proc_0_warp_id" (.floorDiv .nat .nil (.ref .nat [] "vt_dist_proc_1_thread_idx")
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
           .assign .int [] "vt_dist_proc_0_prefix_target" cast0Int32Op,
           .assign .bool [] "__triton_dist_control_9_0_58_condition" (.le .nat .nil (.constNat 1) (.constNat 1))]
          (st3.setReg (siteReg 34 "_result") .nat [] (Tile.scalar l.val)) = some st4 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, st3, BlockState.setReg, h34, Tile.bop, IntegralDType.floorDiv, -Tile.scalar_eta, Tile.scalar, w]; rfl)]
        rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]
        rw [stepPrefixCode_assign (by simp [evalOp, Tile.bop, Tile.cop, ComparableDType.le, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      have hs31 : stepPrefixCode [.assign .nat [] (siteReg 31 "_result") (.constNat t)] st0 =
          some (st0.setReg (siteReg 31 "_result") .nat [] (Tile.scalar t)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hs32 : stepPrefixCode [.assign .nat [] (siteReg 32 "_result") (.constNat 96)] st1 =
          some (st1.setReg (siteReg 32 "_result") .nat [] (Tile.scalar 96)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hs33 : stepPrefixCode [.assign .nat [] (siteReg 33 "_result") (.constNat t)] st2 =
          some (st2.setReg (siteReg 33 "_result") .nat [] (Tile.scalar t)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hs34 : stepPrefixCode [.assign .nat [] (siteReg 34 "_result") (.constNat l.val)] st3 =
          some (st3.setReg (siteReg 34 "_result") .nat [] (Tile.scalar l.val)) := by
        rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl
      have hws0 : pc0.wholeSimt = Bool.true := rfl
      have hlmod : t % 32 = l.val := rfl
      simp only [scanSpecPrelude, scanLayout, Bool.false_eq_true, ↓reduceIte, String.reduceAppend, Nat.reduceAdd, visitNodes, visitNode,
        lowerSite_simtParam htTc hws0, lowerSite_tidX, lowerSite_laneid htTc,
        visitSite, writeCode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
        Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
        noBarOracle, hlmod, htc96, hs31, h1, hs32, h2, hs33, h3, hs34, h4]
      simp only [code4, pc0, sc0, ScanCursor.startNoBarrier, List.nil_append, List.append_assoc]
    have hstep5 : stepPrefixCode
        [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
         .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 3),
         .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
         .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
         .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)] st4 = some st5 := by
      rw [stepPrefixCode_assign (evalOp_cdivIntOp (by
        simp [evalOp, st4, st3, st2, BlockState.setReg,
          show "vt_dist_proc_1_nsplits" ≠ siteReg 34 "_result" by decide,
          show "vt_dist_proc_1_nsplits" ≠ siteReg 33 "_result" by decide]; rfl) (by decide))]
      rw [stepPrefixCode_assign (evalOp_cdivIntOp (by simp [evalOp, BlockState.setReg]; rfl) (by decide))]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      have hc1 : cdiv 65 32 = 3 := by decide
      have hc2 : cdiv 3 3 = 1 := by decide
      simp [stepPrefixCode, st5, hc1, hc2]
    have hitBind : iterationBindings st5 "vt_dist_proc_0_i"
        (.intRange "__triton_dist_control_9_0_58_0_2_start" "__triton_dist_control_9_0_58_0_2_stop" "__triton_dist_control_9_0_58_0_2_step") =
        some [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)] := by
      simp [iterationBindings, intReg, natReg, st5, BlockState.setReg, -Tile.scalar_eta, Tile.scalar, intBindings]
    have hstepHdr : stepPrefixCode
        [.assign .int [] "vt_dist_proc_0_warp_task_id"
           (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
             (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
         .assign .int [] "vt_dist_proc_0_tile_start"
           (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
         .assign .int [] "vt_dist_proc_0_valid_len"
           (minIntOp (.castNatToInt (.constNat 32))
             (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
           (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))] stI = some stHdr := by
      rw [stepPrefixCode_assign (by simp [evalOp, stI, st5, st4, BlockState.setReg, Tile.bop, NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar]; rfl)]
      rw [stepPrefixCode_assign (evalOp_minIntOp (by simp [evalOp, -Tile.scalar_eta, Tile.scalar]; rfl)
        (by simp [evalOp, stI, st5, st4, st3, st2, BlockState.setReg,
          show "vt_dist_proc_1_nsplits" ≠ siteReg 34 "_result" by decide,
          show "vt_dist_proc_1_nsplits" ≠ siteReg 33 "_result" by decide,
          Tile.bop, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl))]
      have hminV : min (32 : Int) (65 - (w : Int) * 32) = (vlen : Int) := by simp [vlen]; omega
      rw [hminV]
      rw [stepPrefixCode_assign (by
        have hpos : decide (0 < vlen) = Bool.true := by simp; omega
        simp [evalOp, BlockState.setReg, Tile.bop, Tile.cop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar, hpos]; rfl)]
      rfl
    have hstepC0 : stepPrefixCode
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_valid_len"))] stHdr = some stC0 := by
      rw [stepPrefixCode_assign (by simp [evalOp, stHdr, stI, st5, st4, BlockState.setReg, Tile.bop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, lLtB]; rfl)]
      rfl
    by_cases ht65 : t < 65
    · -- `t < 65`: cuts at `ld outs[t]`, then runs `hp1After` (+ optional `st psum[w]`) -> `hfromP2`!
      have hlB : lLtB = Bool.true := by simp [lLtB]; have := hlLtIff.mpr ht65; omega
      let stLd := stC0.setReg (siteReg 35 "_arg0") .ptr [] (Tile.scalar ("out_splits", t))
      have hstepLd : stepPrefixCode
          [.assign .ptr [] (siteReg 35 "_arg0")
            (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat (.ref .int [] "vt_dist_proc_0_tile_start")))
              (.ref .nat [] "vt_dist_proc_0_lane_id"))] stC0 = some stLd := by
        rw [stepPrefixCode_assign (by
          have hts : stC0.regs .int [] "vt_dist_proc_0_tile_start" = some (Tile.scalar (((0 * cfg.numWarps + w : Nat) : Int) * 32)) := by
            have := hiterC0.2.2.2.1; rw [hproc] at this; exact this
          have hln : stC0.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
            have := hiterC0.1.2.2.1; rw [hproc] at this; exact this
          have ho : stC0.regs .ptr [] "out_splits" = some (Tile.scalar (cfg.outs, 0)) := hiterC0.1.1
          have hadd : (((0 * cfg.numWarps + w : Nat) : Int) * 32).toNat + l.val = t := by simp [w, l]; omega
          simp [evalOp, ho, hts, hln, Tile.bop, Tile.ptrAdd, -Tile.scalar_eta, Tile.scalar, hadd, cfg, cfgNoBarrier, ScanConfig.ofV1]; rfl)]
        have hadd' : Int.toNat ((w : Int) * 32) + l.val = t := by simp [w, l]; omega
        simp [stLd, stepPrefixCode, hadd', -Tile.scalar_eta, Tile.scalar]
      have hlsLd := lowerSite_load (cfg := cfg) (oracle := noBarOracle) (t := t)
        (pc := { pc0 with warpStep := 1 }) (state := stLd) (id := 35)
        (st := cfg.storage) (r := cfg.outs) (off := t) (by simp [stLd, BlockState.setReg, cfg, cfgNoBarrier, ScanConfig.ofV1])
      rw [cfg.outsGlobal] at hlsLd
      let restLd : Cursor :=
        { pc0 with
          warpStep := 1,
          work := (((([] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]]]) ++
            [.code (p1AfterLd.drop 1)]) ++ [.code nbTailAfterP1]) ++ [.iterations [] nbBody]) ++ [.code []] ++ [.code []] }
      let codeLd : List Stmt :=
        ((((code4 ++
          [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
           .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 3),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
           .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)]) ++
          [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)]) ++
          [.assign .int [] "vt_dist_proc_0_warp_task_id"
             (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
               (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
           .assign .int [] "vt_dist_proc_0_tile_start"
             (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
           .assign .int [] "vt_dist_proc_0_valid_len"
             (minIntOp (.castNatToInt (.constNat 32))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))]) ++
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_valid_len"))]) ++
          [.assign .ptr [] (siteReg 35 "_arg0")
            (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat (.ref .int [] "vt_dist_proc_0_tile_start")))
              (.ref .nat [] "vt_dist_proc_0_lane_id"))]
      have hvwLd : visitWork (cfg.laneArgs noBarOracle t)
          [.code (noBarrierScanNodes cfg)] ⟨st0, []⟩ pc0 =
          some ⟨⟨stLd, codeLd⟩, some (loadSiteGroup 35 (cfg.outsAddr t), restLd)⟩ := by
        simp only [visitWork, noBarrierScanNodes, hlay, halign]
        rw [hnodesApp _ _ _ _ _ _ hpre4]
        have hcond4 : st4.regs .bool [] "__triton_dist_control_9_0_58_condition" = some (Tile.scalar Bool.true) := by
          simp [st4, BlockState.setReg]
        have hcondHdr : stHdr.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition" = some (Tile.scalar Bool.true) := by
          simp [stHdr, BlockState.setReg]
        have hcondC0 : stC0.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition" = some (Tile.scalar Bool.true) := by
          simp [stC0, BlockState.setReg, hlB]
        simp only [visitNodes, visitNode, scanLayout, hcond4, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
          Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, hstep5, hitBind, visitIterations,
          hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hstepI, Option.bind_some, guard_true,
          noBarrierLoopBody, scanSpecLoopBody, List.take, List.drop, List.cons_append, List.nil_append,
          hstepHdr, hcondHdr, hstepC0, hcondC0, hstepLd, hlsLd, visitSite]
        rfl
      obtain ⟨restLd₁, hprepLd, hwkLd₁, hfieldsLd₁⟩ := cursor_prepare_of_strip_cut htTc
        (by simp only [sc0, ScanCursor.startNoBarrier, stripEmptyCodes, List.filter, hneNbs]; simp [isEmptyCode]) hent0 hvwLd
      have hexLd := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
        htTc rfl rfl rfl hpend hnoI hpc0 rfl hprepLd
      obtain ⟨sc1, s1, hr1, hp1', hni1, hpc1, hown1, hregs1, hoth1, hcur1, hcell1, hcnt1⟩ :=
        hexLd (.inl ⟨35, "out_splits", t, 1, rfl, houts ht65⟩)
      have hcongr1 := cursor_resume_strip_congr hwkLd₁ hfieldsLd₁ (loadSiteGroup 35 (cfg.outsAddr t)) [some (.of .int 1)]
      rw [← hcur1, cursor_resume_loadSiteGroup (pc := restLd) rfl] at hcongr1
      have hneP1A : isEmptyCode (.code (p1AfterLd.drop 1)) = Bool.false := rfl
      have hwk1 : stripEmptyCodes sc1.cursor.work =
          [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]],
           .code (p1AfterLd.drop 1), .code nbTailAfterP1, .iterations [] nbBody] := by
        rw [hcongr1.1]
        simp only [restLd, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter,
          hneP1A, hneP1]
        simp [isEmptyCode]
      have hws1 : sc1.cursor.wholeSimt = Bool.true := congrArg Cursor.wholeSimt hcongr1.2.1
      have hinv1 : sc1.cursor.invalid = Bool.false := congrArg Cursor.invalid hcongr1.2.1
      have hrl1 : sc1.cursor.readLanes = [] := congrArg Cursor.readLanes hcongr1.2.1
      have hcta1 : sc1.cursor.ctaPhase = 0 := congrArg Cursor.ctaPhase hcongr1.2.1
      have hret1 : sc1.cursor.returned = some (⟨siteReg 35 "_result", .int, []⟩, [(0, .of .int 1)]) :=
        congrArg Cursor.returned hcongr1.2.1
      have hstep1c : sc1.cursor.warpStep = 1 := congrArg Cursor.warpStep hcongr1.2.1
      -- Now run `hp1After` from `s1`!
      let st1a := s1.mem.view (.thread cfg.cta 0 t)
      have hent1 := cursor_enter_int_scalar (s := st1a) hinv1 hret1
      let st1b := (st1a.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int))).setReg
          "vt_dist_proc_0_val" .int [] (Tile.scalar (1 : Int))
      have hstep1b : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]
          (st1a.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int))) = some st1b := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have h35_0 : siteReg 35 "_arg0" = "__triton_dist_site35_arg0" := rfl
      have h35_r : siteReg 35 "_result" = "__triton_dist_site35_result" := rfl
      have hiter1b : IterRegs cfg t 0 st1b := by
        have hiterLd : IterRegs cfg t 0 stLd := by
          have h := hiterC0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [stLd, BlockState.setReg, h35_0] using h
        have hiter1a := (hregPres hregs1).2 t hiterLd
        simp only [IterRegs, BaseRegs, hproc, hprocNext] at hiter1a ⊢
        simpa [st1b, BlockState.setReg, h35_r] using hiter1a
      have hval1b : st1b.regs .int [] "vt_dist_proc_0_val" =
          some (Tile.scalar (phase1InitVec 65 (fun _ => 1) (w * 32) l)) := by
        have hltm : l.val < min 32 (65 - w * 32) := by simp [w, l]; omega
        simp [st1b, BlockState.setReg, phase1InitVec, hltm]
      obtain ⟨resP1, hvisP1, hpostP1⟩ :=
        hp1After ⟨st1b, [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]⟩
          { sc1.cursor with work := [], returned := none }
          hws1 hinv1 hrl1 hcta1 rfl hstep1c hiter1b hval1b
      by_cases hL : l.val = vlen - 1
      · -- `t ∈ {31, 63, 64}`: cuts at `storeSiteGroup 41 (cfg.psumAddr w) _`, then `hfromP2`!
        rw [dif_pos hL] at hpostP1
        obtain ⟨evP1, restP1, rfl, hresP1, hwkP1, hwsP1, hinvP1, hrlP1, hctaP1, hretP1, hstepP1, hiterP1, hptgtP1⟩ := hpostP1
        let restFull : Cursor := { restP1 with work := restP1.work ++ [.code nbTailAfterP1, .iterations [] nbBody] }
        have hvwSt1 : visitWork (cfg.laneArgs noBarOracle t)
            [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]],
             .code (p1AfterLd.drop 1), .code nbTailAfterP1, .iterations [] nbBody]
            ⟨st1a.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int)), []⟩
            { sc1.cursor with work := [], returned := none } =
            some ⟨evP1, some (storeSiteGroup 41 (cfg.psumAddr w) (if w < 2 then 32 else 1), restFull)⟩ := by
          simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
            List.nil_append, Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
            hstep1b, Option.bind_some, guard_true, hvisP1]
          rfl
        obtain ⟨restSt₁, hprepSt1, hwkSt₁, hfieldsSt₁⟩ := cursor_prepare_of_strip_cut htTc hwk1 hent1 hvwSt1
        have hexSt1 := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hp1' hni1 hpc1 hown1 hprepSt1
        obtain ⟨sc2, s2, hr2, hp2', hni2, hpc2, hown2, hregs2, hoth2, hcur2, hps2, hcell2, hcnt2⟩ :=
          hexSt1 (.inr (.inl ⟨41, "partial_sum_ptr", w, if w < 2 then 32 else 1, rfl⟩))
        have hcongr2 := cursor_resume_strip_congr hwkSt₁ hfieldsSt₁ (storeSiteGroup 41 (cfg.psumAddr w) (if w < 2 then 32 else 1)) [none]
        rw [← hcur2, cursor_resume_readLane_none rfl] at hcongr2
        have htNe012 : 3 ≤ t := by have := hisLastIff.mp hL; omega
        have hwk2 : stripEmptyCodes sc2.cursor.work = [.code nbTailAfterP1, .iterations [] nbBody] := by
          rw [hcongr2.1, show restFull.work = restP1.work ++ [.code nbTailAfterP1, .iterations [] nbBody] from rfl,
            stripEmptyCodes_append, hwkP1]
          simp only [List.nil_append, stripEmptyCodes, List.filter, hneP1]
          simp [isEmptyCode]
        have hstep2 : w = 0 → sc2.cursor.warpStep = 6 := by
          intro hw0; rw [congrArg Cursor.warpStep hcongr2.2.1]; simp [restFull, hstepP1, vlen, hw0, warpPrefixStages]
        obtain ⟨sch3, u, hr3, hp3, hni3, hb2, hoth3, hcell3, _, _, _, hall3, hcnt3⟩ :=
          hfromP2 s2 sc2 hp2' hni2 hpc2 hown2 hwk2
            (by rw [congrArg Cursor.wholeSimt hcongr2.2.1]; exact hwsP1)
            (by rw [congrArg Cursor.invalid hcongr2.2.1]; exact hinvP1)
            (by rw [congrArg Cursor.readLanes hcongr2.2.1]; exact hrlP1)
            (by rw [congrArg Cursor.ctaPhase hcongr2.2.1]; exact hctaP1)
            (by rw [congrArg Cursor.returned hcongr2.2.1]; exact hretP1)
            hstep2 ((hregPres hregs2).2 t hiterP1) (fun h65 => by rw [hregs2]; exact hptgtP1 h65)
            (fun h => by omega) (fun h => by omega) (fun h => by omega)
        refine ⟨_, u, run_append (run_append hr1 hr2) hr3, hp3, hni3, hb2, ?_, ?_, ?_,
          fun h => by omega, fun h => by omega, fun h => by omega, ?_, ?_, fun _ _ _ h31 h63 h64 => by
            have := hisLastIff.mp hL; omega, by omega⟩
        · intro a hne
          exact ⟨by rw [(hoth3 a hne).1, (hoth2 a hne).1, (hoth1 a hne).1],
            sameLocal_trans (hoth1 a hne).2 (sameLocal_trans (hoth2 a hne).2 (hoth3 a hne).2)⟩
        · intro p hp0' hp1' hp2'
          have hpNe : p ≠ cfg.psumAddr w := by
            have : w = 0 ∨ w = 1 ∨ w = 2 := by omega
            rcases this with hw | hw | hw <;> rw [hw] <;> assumption
          rw [hall3 htNe012 p, hcell2 p hpNe, hcell1]
        · intro ht31; subst ht31
          refine ⟨by rw [hall3 (by decide)]; exact hps2,
            by rw [hall3 (by decide), hcell2 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, w] at this), hcell1],
            by rw [hall3 (by decide), hcell2 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, w] at this), hcell1]⟩
        · intro ht63; subst ht63
          refine ⟨by rw [hall3 (by decide), hcell2 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, w] at this), hcell1],
            by rw [hall3 (by decide)]; exact hps2,
            by rw [hall3 (by decide), hcell2 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, w] at this), hcell1]⟩
        · intro ht64; subst ht64
          refine ⟨by rw [hall3 (by decide), hcell2 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, w] at this), hcell1],
            by rw [hall3 (by decide), hcell2 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, w] at this), hcell1],
            by rw [hall3 (by decide)]; exact hps2⟩
      · -- `t < 65 ∧ t ∉ {31, 63, 64}`: `hp1After` returns `.more`, falling straight into `nbTailAfterP1`!
        -- Trick: construct a synthetic `scMid`? No! `visitWork` chains `.more` DIRECTLY into `nbTailAfterP1` in the SAME `prepare`!
        -- Let's dispatch `w = 0` (`t < 3` -> `ld psum[t]` then `st psum[t]` then `syncArr`; `3 ≤ t < 31` -> `syncArr`) vs `w > 0` (`syncArr`) directly!
        rw [dif_neg hL] at hpostP1
        obtain ⟨evP1, rfl, hiterP1, hptgtP1⟩ := hpostP1
        have htNotLast : t ≠ 31 ∧ t ≠ 63 ∧ t ≠ 64 := by
          have := hisLastIff; omega
        let pcP1 : Cursor := { sc1.cursor with work := [], returned := none, warpStep := 1 + warpPrefixStages vlen }
        let isW0 : Bool := decide (w = 0)
        let stP2a := (evP1.state.setReg "vt_dist_proc_0_num_tiles_this_iter" .int [] (Tile.scalar (3 : Int))).setReg
            "__triton_dist_control_9_0_58_0_2_0_6_condition" .bool [] (Tile.scalar isW0)
        have hstepP2a : stepPrefixCode
            [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
               (minIntOp (.castNatToInt (.constNat 3))
                 (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                   (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
             .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
               (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] evP1.state = some stP2a := by
          rw [stepPrefixCode_assign (by
            have htot' : evP1.state.regs .int [] "vt_dist_proc_0_total_tiles" = some (Tile.scalar (3 : Int)) := by
              have := hiterP1.1.2.2.2.2.1; rw [hproc] at this
              simpa [cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.totalTiles, ScanConfig.nsplits] using this
            have hi' : evP1.state.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
              have := hiterP1.2.1; rw [hproc] at this; exact this
            rw [evalOp_minIntOp (by simp [evalOp, -Tile.scalar_eta, Tile.scalar]; rfl)
              (by simp [evalOp, htot', hi', Tile.bop, NumericDType.mul, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)])]
          rw [stepPrefixCode_assign (by
            have hw' : evP1.state.regs .nat [] "vt_dist_proc_0_warp_id" = some (Tile.scalar w) := by
              have := hiterP1.1.2.2.2.1; rw [hproc] at this; exact this
            simp [evalOp, BlockState.setReg, hw', Tile.bop,
              ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, isW0]; rfl)]
          rfl
        let codeP2a : List Stmt :=
          evP1.code ++
            [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
               (minIntOp (.castNatToInt (.constNat 3))
                 (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                   (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
             .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
               (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))]
        let evP2a : Prefix := ⟨stP2a, codeP2a⟩
        have hrunP2a : Prefix.run evP1
            [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
               (minIntOp (.castNatToInt (.constNat 3))
                 (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                   (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
             .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
               (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] =
            some evP2a := prefixRun_eq rfl hstepP2a
        have hiterP2a : IterRegs cfg t 0 stP2a := by
          have h := hiterP1; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
          simpa [stP2a, BlockState.setReg] using h
        have hptgtP2a : stP2a.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
          simp [stP2a, BlockState.setReg, hptgtP1 ht65]
        by_cases hw0 : w = 0
        · have hlEq : l.val = t := by simp [l]; omega
          have hisW0 : isW0 = Bool.true := by simp [isW0, hw0]
          have hstepEq6 : pcP1.warpStep = 6 := by simp [pcP1, vlen, hw0, warpPrefixStages]
          let isLt3 : Bool := decide ((l.val : Int) < 3)
          let stP2b := stP2a.setReg "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" .bool [] (Tile.scalar isLt3)
          have hstepP2b : stepPrefixCode
              [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
                (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                  (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] stP2a = some stP2b := by
            rw [stepPrefixCode_assign (by
              have hln : stP2a.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
                have := hiterP2a.1.2.2.1; rw [hproc] at this; exact this
              have hnti : stP2a.regs .int [] "vt_dist_proc_0_num_tiles_this_iter" = some (Tile.scalar (3 : Int)) := by
                simp [stP2a, BlockState.setReg]
              simp [evalOp, hln, hnti, Tile.bop,
                ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, isLt3]; rfl)]
            rfl
          let evP2b : Prefix := ⟨stP2b, evP2a.code ++
            [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))]⟩
          have hrunP2b : Prefix.run evP2a
              [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition"
                (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                  (.ref .int [] "vt_dist_proc_0_num_tiles_this_iter"))] =
              some evP2b := prefixRun_eq rfl hstepP2b
          have hiterP2b : IterRegs cfg t 0 stP2b := by
            have h := hiterP2a; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
            simpa [stP2b, BlockState.setReg] using h
          by_cases ht3 : t < 3
          · have hisLt3 : isLt3 = Bool.true := by simp [isLt3, hlEq]; omega
            let stP2Ld := stP2b.setReg (siteReg 43 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", t))
            have hstepP2Ld : stepPrefixCode
                [.assign .ptr [] (siteReg 43 "_arg0")
                  (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                    (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                      (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))] stP2b = some stP2Ld := by
              rw [stepPrefixCode_assign (by
                have hl' : stP2b.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar t) := by
                  have := hiterP2b.1.2.2.1; rw [hproc] at this; simpa [show t % 32 = t by omega] using this
                have hi' : stP2b.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
                  have := hiterP2b.2.1; rw [hproc] at this; exact this
                simp [evalOp, hi', hl', Tile.bop,
                  NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
              simp only [stepPrefixCode, stP2Ld, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
            let evP2Ld : Prefix := ⟨stP2Ld, evP2b.code ++
              [.assign .ptr [] (siteReg 43 "_arg0")
                (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                  (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                    (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))]⟩
            have hrunP2Ld : Prefix.run evP2b
                [.assign .ptr [] (siteReg 43 "_arg0")
                  (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                    (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                      (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id")))))] =
                some evP2Ld := prefixRun_eq rfl hstepP2Ld
            have hlsLd2 := lowerSite_load (cfg := cfg) (oracle := noBarOracle) (t := t) (pc := pcP1)
              (state := evP2Ld.state) (id := 43) (st := cfg.storage) (r := cfg.psum) (off := t)
              (by simp [evP2Ld, stP2Ld, BlockState.setReg, cfg, cfgNoBarrier, ScanConfig.ofV1])
            rw [cfg.psumGlobal] at hlsLd2
            let restLd2 : Cursor :=
              { pcP1 with
                work := ((([] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]]]) ++
                  [.code (p2AfterLd.drop 1)]) ++ [.code nbTailAfterP2]) ++ [.iterations [] nbBody] }
            have hvwLd2 : visitWork (cfg.laneArgs noBarOracle t)
                [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]],
                 .code (p1AfterLd.drop 1), .code nbTailAfterP1, .iterations [] nbBody]
                ⟨st1a.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int)), []⟩
                { sc1.cursor with work := [], returned := none } =
                some ⟨evP2Ld, some (loadSiteGroup 43 (cfg.psumAddr t), restLd2)⟩ := by
              have hcondP2a : evP2a.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.true) := by
                simp [evP2a, stP2a, BlockState.setReg, hisW0]
              have hcondP2b : evP2b.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" = some (Tile.scalar Bool.true) := by
                simp [evP2b, stP2b, BlockState.setReg, hisLt3]
              let n2_0 : Node := (match nbTailAfterP1 with | _ :: .branch _ y _ :: _ => y | _ => []).headD (.code [])
              let n2_1 : Node := (match nbTailAfterP1 with | _ :: .branch _ (_ :: b :: _) _ :: _ => b | _ => .code [])
              have hnbSplit : nbTailAfterP1 =
                  [.code [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                            (minIntOp (.castNatToInt (.constNat 3))
                              (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                                (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
                          .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                            (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))],
                   .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" (n2_0 :: n2_1 :: p2AfterLd.drop 1) []] ++ nbTailAfterP2 := rfl
              have hn2_0 : visitNode (cfg.laneArgs noBarOracle t) n2_0 evP2a pcP1 = some (Advance.more evP2b pcP1) := by
                simp only [n2_0, nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody,
                  List.headD, List.take, List.drop, List.cons_append, List.nil_append,
                  hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
                  visitNode, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, hrunP2b]
              have hn2_1 : visitNode (cfg.laneArgs noBarOracle t) n2_1 evP2b pcP1 =
                  some (Advance.cut evP2Ld (loadSiteGroup 43 (cfg.psumAddr t))
                    { pcP1 with work := [] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]]] }) := by
                simp only [n2_1, nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody,
                  List.take, List.drop, List.cons_append, List.nil_append,
                  hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
                  visitNodes, visitNode, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some,
                  hcondP2b, Tile.scalar, ↓reduceIte, hrunP2Ld, hlsLd2, visitSite]
                rfl
              dsimp only [pcP1] at hn2_0 hn2_1
              simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
                List.nil_append, Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
                hstep1b, Option.bind_some, guard_true, hvisP1]
              rw [hnbSplit]
              simp only [List.cons_append, List.nil_append, visitNodes, visitNode,
                Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some,
                hrunP2a, hcondP2a, Tile.scalar, ↓reduceIte, hn2_0, hn2_1]
              rfl
            obtain ⟨restLd2₁, hprepLd2, hwkLd2₁, hfieldsLd2₁⟩ := cursor_prepare_of_strip_cut htTc hwk1 hent1 hvwLd2
            have hcellVal : s1.mem.cell (cfg.psumAddr t) = .of .int (noBarStaleP2Vec l) := by
              rw [hcell1]
              have : t = 0 ∨ t = 1 ∨ t = 2 := by omega
              rcases this with rfl | rfl | rfl
              · simpa [noBarStaleP2Vec, l] using hp0 rfl
              · simpa [noBarStaleP2Vec, l] using hp1 rfl
              · simpa [noBarStaleP2Vec, l] using hp2 rfl
            have hexLd2 := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
              htTc rfl rfl rfl hp1' hni1 hpc1 hown1 hprepLd2
            obtain ⟨sc2, s2, hr2, hp2', hni2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
              hexLd2 (.inl ⟨43, "partial_sum_ptr", t, noBarStaleP2Vec l, rfl, hcellVal⟩)
            have hcongr2 := cursor_resume_strip_congr hwkLd2₁ hfieldsLd2₁ (loadSiteGroup 43 (cfg.psumAddr t)) [some (.of .int (noBarStaleP2Vec l))]
            rw [← hcur2, cursor_resume_loadSiteGroup (pc := restLd2) hrl1] at hcongr2
            have hneP2A : isEmptyCode (.code (p2AfterLd.drop 1)) = Bool.false := rfl
            have hwk2 : stripEmptyCodes sc2.cursor.work =
                [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]],
                 .code (p2AfterLd.drop 1), .code nbTailAfterP2, .iterations [] nbBody] := by
              rw [hcongr2.1]
              simp only [restLd2, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter,
                hneP2A, hneP2]
              simp [isEmptyCode]
            have hws2 : sc2.cursor.wholeSimt = Bool.true := by rw [congrArg Cursor.wholeSimt hcongr2.2.1]; exact hws1
            have hinv2 : sc2.cursor.invalid = Bool.false := by rw [congrArg Cursor.invalid hcongr2.2.1]; exact hinv1
            have hrl2 : sc2.cursor.readLanes = [] := congrArg Cursor.readLanes hcongr2.2.1
            have hcta2 : sc2.cursor.ctaPhase = 0 := by rw [congrArg Cursor.ctaPhase hcongr2.2.1]; exact hcta1
            have hret2 : sc2.cursor.returned = some (⟨siteReg 43 "_result", .int, []⟩, [(0, .of .int (noBarStaleP2Vec l))]) :=
              congrArg Cursor.returned hcongr2.2.1
            have hstep2c : sc2.cursor.warpStep = 6 := by rw [congrArg Cursor.warpStep hcongr2.2.1]; exact hstepEq6
            let st2a := s2.mem.view (.thread cfg.cta 0 t)
            have hent2 := cursor_enter_int_scalar (s := st2a) hinv2 hret2
            let st2b := (st2a.setReg (siteReg 43 "_result") .int [] (Tile.scalar (noBarStaleP2Vec l))).setReg
                "vt_dist_proc_0_val" .int [] (Tile.scalar (noBarStaleP2Vec l))
            have hstep2b : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]
                (st2a.setReg (siteReg 43 "_result") .int [] (Tile.scalar (noBarStaleP2Vec l))) = some st2b := by
              rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
            have h43_0 : siteReg 43 "_arg0" = "__triton_dist_site43_arg0" := rfl
            have h43_r : siteReg 43 "_result" = "__triton_dist_site43_result" := rfl
            have hiter2b : IterRegs cfg t 0 st2b := by
              have hiterLd2 : IterRegs cfg t 0 stP2Ld := by
                have h := hiterP2b; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
                simpa [stP2Ld, BlockState.setReg, h43_0] using h
              have hiter2a := (hregPres hregs2).2 t hiterLd2
              simp only [IterRegs, BaseRegs, hproc, hprocNext] at hiter2a ⊢
              simpa [st2b, BlockState.setReg, h43_r] using hiter2a
            let code2b : List Stmt :=
              [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]
            obtain ⟨cutSt2, restSt2, hvwSt2, hpostSt2⟩ :=
              hp2After ⟨st2b, code2b⟩ { sc2.cursor with work := [], returned := none } hw0
                hws2 hinv2 hrl2 hcta2 rfl hstep2c
                hiter2b (by simp [st2b, st2a, BlockState.setReg, h43_r, h43_0, hregs2, evP2Ld, stP2Ld, stP2b, stP2a])
                (by simp [st2b, BlockState.setReg])
                (by simp [st2b, st2a, BlockState.setReg, h43_r, h43_0, hregs2, evP2Ld, stP2Ld, stP2b, hptgtP2a])
            rw [if_pos ht3] at hpostSt2
            obtain ⟨hcnSt2, hresSt2, hwkSt2, hwsSt2, hinvSt2, hrlSt2, hctaSt2, hretSt2, hiterSt2, hptgtSt2⟩ := hpostSt2
            have hvwSt2' : visitWork (cfg.laneArgs noBarOracle t)
                [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 43 "_result"))]],
                 .code (p2AfterLd.drop 1), .code nbTailAfterP2, .iterations [] nbBody]
                ⟨st2a.setReg (siteReg 43 "_result") .int [] (Tile.scalar (noBarStaleP2Vec l)), []⟩
                { sc2.cursor with work := [], returned := none } =
                some ⟨cutSt2.evaluated, some (storeSiteGroup 50 (cfg.psumAddr t) 32, restSt2)⟩ := by
              simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
                Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
                hstep2b, Option.bind_some, guard_true]
              cases cutSt2; simp only at hcnSt2; subst hcnSt2; exact hvwSt2
            obtain ⟨restSt2₁, hprepSt2, hwkSt2₁, hfieldsSt2₁⟩ := cursor_prepare_of_strip_cut htTc hwk2 hent2 hvwSt2'
            have hexSt2 := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
              htTc rfl rfl rfl hp2' hni2 hpc2 hown2 hprepSt2
            obtain ⟨sc3, s3, hr3, hp3, hni3, hpc3, hown3, hregs3, hoth3, hcur3, hps3, hcell3, hcnt3⟩ :=
              hexSt2 (.inr (.inl ⟨50, "partial_sum_ptr", t, 32, rfl⟩))
            have hcongr3 := cursor_resume_strip_congr hwkSt2₁ hfieldsSt2₁ (storeSiteGroup 50 (cfg.psumAddr t) 32) [none]
            rw [← hcur3, hresSt2 [none]] at hcongr3
            have hwk3 : stripEmptyCodes sc3.cursor.work = [.code nbTailAfterP2, .iterations [] nbBody] := by
              rw [hcongr3.1]; exact hwkSt2
            have hws3 : sc3.cursor.wholeSimt = Bool.true := by rw [congrArg Cursor.wholeSimt hcongr3.2.1]; exact hwsSt2
            have hinv3 : sc3.cursor.invalid = Bool.false := by rw [congrArg Cursor.invalid hcongr3.2.1]; exact hinvSt2
            have hrl3 : sc3.cursor.readLanes = [] := by rw [congrArg Cursor.readLanes hcongr3.2.1]; exact hrlSt2
            have hcta3 : sc3.cursor.ctaPhase = 0 := by rw [congrArg Cursor.ctaPhase hcongr3.2.1]; exact hctaSt2
            have hret3 : sc3.cursor.returned = none := by rw [congrArg Cursor.returned hcongr3.2.1]; exact hretSt2
            let st3a := s3.mem.view (.thread cfg.cta 0 t)
            have hent3 := cursor_enter_none (pc := sc3.cursor) (s := st3a) hinv3 hret3
            have hlsSy := lowerSite_sync (cfg := cfg) (oracle := noBarOracle) (t := t) htTc hws3
              (pc := { sc3.cursor with work := [], returned := none }) (state := st3a) (id := 51) (st := cfg.storage)
            let restSy : Cursor :=
              { sc3.cursor with
                work := [.emit (syncWaitGroup cfg 1)] ++ [.code nbTailAfterB2] ++ [.iterations [] nbBody],
                returned := none, ctaPhase := 1 }
            have hvwSy : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterP2, .iterations [] nbBody]
                ⟨st3a, []⟩ { sc3.cursor with work := [], returned := none } =
                some ⟨⟨st3a, []⟩, some (syncArrGroup cfg, restSy)⟩ := by
              have hbd4 : nbTailAfterP2 = .site (mkSyncSite 51 cfg.storage) :: nbTailAfterB2 := rfl
              rw [hbd4]
              simp only [visitWork, visitNodes, visitNode, hlsSy, visitSite,
                Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, List.append_assoc]
              simp only [restSy, hcta3, List.append_assoc]
            obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc hwk3 hent3 hvwSy
            have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
              htTc rfl rfl rfl hp3 hni3 hpc3 hown3 hprepSy
            obtain ⟨sc4, s4, hr4, hp4, hni4, hpc4, hown4, hregs4, hoth4, hcur4, hcell4, hcnt4⟩ :=
              hexSy (.inr (.inr (.inl rfl)))
            have hcongr4 := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
            rw [← hcur4, cursor_resume_readLane_none rfl] at hcongr4
            refine ⟨_, s4, run_append (run_append (run_append hr1 hr2) hr3) hr4, hp4, hni4, ?_, ?_, ?_,
              fun h => by omega, ?_, ?_, ?_, fun h => by omega, fun h => by omega,
              fun h0 h1 h2 => by omega, by omega⟩
            · refine ⟨sc4, hpc4, hown4,
                by rw [hcongr4.1]; simp only [restSy, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode],
                by rw [congrArg Cursor.wholeSimt hcongr4.2.1]; exact hws3,
                by rw [congrArg Cursor.invalid hcongr4.2.1]; exact hinv3,
                by rw [congrArg Cursor.readLanes hcongr4.2.1]; exact hrl3,
                congrArg Cursor.ctaPhase hcongr4.2.1,
                congrArg Cursor.returned hcongr4.2.1,
                (hregPres hregs4).2 t ((hregPres hregs3).2 t hiterSt2),
                fun _ => by rw [hregs4, hregs3]; exact hptgtSt2⟩
            · intro a hne
              exact ⟨by rw [(hoth4 a hne).1, (hoth3 a hne).1, (hoth2 a hne).1, (hoth1 a hne).1],
                sameLocal_trans (hoth1 a hne).2 (sameLocal_trans (hoth2 a hne).2
                  (sameLocal_trans (hoth3 a hne).2 (hoth4 a hne).2))⟩
            · intro p hp0' hp1' hp2'
              have hpNe : p ≠ cfg.psumAddr t := by
                have : t = 0 ∨ t = 1 ∨ t = 2 := by omega
                rcases this with rfl | rfl | rfl <;> assumption
              rw [hcell4, hcell3 p hpNe, hcell2, hcell1]
            · intro ht0; subst ht0
              refine ⟨by rw [hcell4]; exact hps3,
                by rw [hcell4, hcell3 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcell2, hcell1],
                by rw [hcell4, hcell3 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcell2, hcell1]⟩
            · intro ht1; subst ht1
              refine ⟨by rw [hcell4, hcell3 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcell2, hcell1],
                by rw [hcell4]; exact hps3,
                by rw [hcell4, hcell3 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcell2, hcell1]⟩
            · intro ht2; subst ht2
              refine ⟨by rw [hcell4, hcell3 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcell2, hcell1],
                by rw [hcell4, hcell3 _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr] at this), hcell2, hcell1],
                by rw [hcell4]; exact hps3⟩
          · -- `3 ≤ t < 31`: runs `hp2After` -> `syncArrGroup cfg` -> `laneAtB2` in 1 cut!
            have hisLt3 : isLt3 = Bool.false := by simp [isLt3, hlEq]; omega
            let stV := stP2b.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (0 : Int))
            have hstepV : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op] stP2b = some stV := by
              rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]; rfl
            let evV : Prefix := ⟨stV, evP2b.code ++ [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op]⟩
            have hrunV : Prefix.run evP2b [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op] = some evV := prefixRun_eq rfl hstepV
            have hv0 : noBarStaleP2Vec l = 0 := by simp [noBarStaleP2Vec, hlEq]; omega
            have hiterV : IterRegs cfg t 0 stV := by
              have h := hiterP2b; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
              simpa [stV, BlockState.setReg] using h
            obtain ⟨cutSy, restSy, hvwSy, hpostSy⟩ :=
              hp2After evV pcP1 hw0 hws1 hinv1 hrl1 hcta1 rfl hstepEq6 hiterV
                (by simp [evV, stV, stP2b, stP2a, BlockState.setReg])
                (by rw [hv0]; simp [evV, stV, BlockState.setReg])
                (by simp [evV, stV, stP2b, BlockState.setReg, hptgtP2a])
            rw [if_neg ht3] at hpostSy
            obtain ⟨hcnSy, hresSy, hwkSy, hwsSy, hinvSy, hrlSy, hctaSy, hretSy, hiterSy, hptgtSy⟩ := hpostSy
            have hvwSy' : visitWork (cfg.laneArgs noBarOracle t)
                [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]],
                 .code (p1AfterLd.drop 1), .code nbTailAfterP1, .iterations [] nbBody]
                ⟨st1a.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int)), []⟩
                { sc1.cursor with work := [], returned := none } =
                some ⟨cutSy.evaluated, some (syncArrGroup cfg, restSy)⟩ := by
              have hcondP2a : evP2a.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.true) := by
                simp [evP2a, stP2a, BlockState.setReg, hisW0]
              have hcondP2b : evP2b.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_0_0_condition" = some (Tile.scalar Bool.false) := by
                simp [evP2b, stP2b, BlockState.setReg, hisLt3]
              let y2Pre : List Node := match nbTailAfterP1 with | _ :: .branch _ y _ :: _ => y.take 2 | _ => []
              have hnbSplit : nbTailAfterP1 =
                  [.code [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                            (minIntOp (.castNatToInt (.constNat 3))
                              (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                                (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
                          .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                            (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))],
                   .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" (y2Pre ++ p2AfterLd.drop 1) []] ++ nbTailAfterP2 := rfl
              have hy2Pre : visitNodes (cfg.laneArgs noBarOracle t) y2Pre evP2a pcP1 =
                  some (Advance.more evV pcP1) := by
                simp only [y2Pre, nbTailAfterP1, nbBody, noBarrierLoopBody, scanSpecLoopBody,
                  List.take, List.drop, List.cons_append, List.nil_append,
                  hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
                  visitNodes, visitNode, Bool.false_eq_true,
                  Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some,
                  hrunP2b, hcondP2b, Tile.scalar, ↓reduceIte, hrunV]
              simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
                List.nil_append, Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
                hstep1b, Option.bind_some, guard_true, hvisP1]
              rw [hnbSplit]
              simp only [List.cons_append, List.nil_append, visitNodes, visitNode,
                Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some,
                hrunP2a, hcondP2a, Tile.scalar, ↓reduceIte]
              rw [hnodesApp _ _ _ _ _ _ hy2Pre]
              simp only [visitWork, Bind.bind, Option.bind, Pure.pure, Option.pure_def] at hvwSy
              cases hres : visitNodes (cfg.laneArgs noBarOracle t) (p2AfterLd.drop 1) evV pcP1 with
              | none => rw [hres] at hvwSy; cases hvwSy
              | some adv =>
                rw [hres] at hvwSy
                cases adv with
                | more p k =>
                  simp only at hvwSy ⊢
                  cases cutSy; simp only at hcnSy; subst hcnSy; exact hvwSy
                | cut p evt k =>
                  simp only at hvwSy ⊢
                  cases hvwSy; simp only at hcnSy; cases hcnSy
                  simp [List.append_assoc]
            obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc hwk1 hent1 hvwSy'
            have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
              htTc rfl rfl rfl hp1' hni1 hpc1 hown1 hprepSy
            obtain ⟨sc2, s2, hr2, hp2', hni2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
              hexSy (.inr (.inr (.inl rfl)))
            have hcongr2 := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
            rw [← hcur2, hresSy [none]] at hcongr2
            refine ⟨_, s2, run_append hr1 hr2, hp2', hni2, ?_, ?_, fun p _ _ _ => by rw [hcell2, hcell1],
              fun h => by omega, fun h => by omega, fun h => by omega, fun h => by omega,
              fun h => by omega, fun h => by omega, fun _ _ _ _ _ _ p => by rw [hcell2, hcell1], by omega⟩
            · exact ⟨sc2, hpc2, hown2, by rw [hcongr2.1]; exact hwkSy,
                by rw [congrArg Cursor.wholeSimt hcongr2.2.1]; exact hwsSy,
                by rw [congrArg Cursor.invalid hcongr2.2.1]; exact hinvSy,
                by rw [congrArg Cursor.readLanes hcongr2.2.1]; exact hrlSy,
                by rw [congrArg Cursor.ctaPhase hcongr2.2.1]; exact hctaSy,
                by rw [congrArg Cursor.returned hcongr2.2.1]; exact hretSy,
                (hregPres hregs2).2 t hiterSy, fun _ => by rw [hregs2]; exact hptgtSy⟩
            · intro a hne
              exact ⟨by rw [(hoth2 a hne).1, (hoth1 a hne).1], sameLocal_trans (hoth1 a hne).2 (hoth2 a hne).2⟩
        · -- `32 ≤ t < 63` (`w = 1, l < 31`): skips Phase 2 and hits `syncArrGroup cfg` in 1 cut!
          have hisW0 : isW0 = Bool.false := by simp [isW0, hw0]
          have hlsSy := lowerSite_sync (cfg := cfg) (oracle := noBarOracle) (t := t) htTc hws1
            (pc := pcP1) (state := evP2a.state) (id := 51) (st := cfg.storage)
          let restSy : Cursor :=
            { pcP1 with
              work := [.emit (syncWaitGroup cfg 1)] ++ [.code nbTailAfterB2] ++ [.iterations [] nbBody],
              ctaPhase := 1 }
          have hvwSy : visitWork (cfg.laneArgs noBarOracle t)
              [.code [.code [.assign .int [] "vt_dist_proc_0_val" (.ref .int [] (siteReg 35 "_result"))]],
               .code (p1AfterLd.drop 1), .code nbTailAfterP1, .iterations [] nbBody]
              ⟨st1a.setReg (siteReg 35 "_result") .int [] (Tile.scalar (1 : Int)), []⟩
              { sc1.cursor with work := [], returned := none } =
              some ⟨evP2a, some (syncArrGroup cfg, restSy)⟩ := by
            have hcondP2a : evP2a.state.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.false) := by
              simp [evP2a, stP2a, BlockState.setReg, hisW0]
            have hnbP1 : nbTailAfterP1 =
                [.code [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                          (minIntOp (.castNatToInt (.constNat 3))
                            (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                              (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
                        .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                          (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))],
                 .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" y2Full [],
                 .site (mkSyncSite 51 cfg.storage)] ++ nbTailAfterB2 := rfl
            dsimp only [pcP1] at hlsSy
            simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
              List.nil_append, Bool.and_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def,
              hstep1b, Option.bind_some, guard_true, hvisP1]
            rw [hnbP1]
            simp only [List.cons_append, List.nil_append, visitNodes, visitNode,
              Bool.false_eq_true, Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some,
              hrunP2a, hcondP2a, Tile.scalar, ↓reduceIte, hlsSy, visitSite]
            simp only [restSy, pcP1, hcta1, List.append_assoc, List.cons_append, List.nil_append]
            try rfl
          obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc hwk1 hent1 hvwSy
          have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
            htTc rfl rfl rfl hp1' hni1 hpc1 hown1 hprepSy
          obtain ⟨sc2, s2, hr2, hp2', hni2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
            hexSy (.inr (.inr (.inl rfl)))
          have hcongr2 := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
          rw [← hcur2, cursor_resume_readLane_none rfl] at hcongr2
          refine ⟨_, s2, run_append hr1 hr2, hp2', hni2, ?_, ?_, fun p _ _ _ => by rw [hcell2, hcell1],
            fun h => by omega, fun h => by omega, fun h => by omega, fun h => by omega,
            fun h => by omega, fun h => by omega, fun _ _ _ _ _ _ p => by rw [hcell2, hcell1], by omega⟩
          · exact ⟨sc2, hpc2, hown2,
              by rw [hcongr2.1]; simp only [restSy, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode],
              by rw [congrArg Cursor.wholeSimt hcongr2.2.1]; exact hws1,
              by rw [congrArg Cursor.invalid hcongr2.2.1]; exact hinv1,
              by rw [congrArg Cursor.readLanes hcongr2.2.1]; exact hrl1,
              congrArg Cursor.ctaPhase hcongr2.2.1,
              congrArg Cursor.returned hcongr2.2.1,
              (hregPres hregs2).2 t hiterP2a, fun _ => by rw [hregs2]; exact hptgtP2a⟩
          · intro a hne
            exact ⟨by rw [(hoth2 a hne).1, (hoth1 a hne).1], sameLocal_trans (hoth1 a hne).2 (hoth2 a hne).2⟩
    · -- `65 ≤ t < 96` (`w = 2, l ≥ 1`): no Phase 1 load, no Phase 1 store, skips Phase 2 -> `syncArrGroup cfg` in 1 cut!
      have hlB : lLtB = Bool.false := by simp [lLtB]; have := hlLtIff; omega
      have hnotL : l.val ≠ vlen - 1 := by have := hisLastIff; omega
      have hw2 : w = 2 := by omega
      let stV := stC0.setReg "vt_dist_proc_0_val" .int [] (Tile.scalar (0 : Int))
      have hstepV : stepPrefixCode [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op] stC0 = some stV := by
        rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]; rfl
      have hiterV : IterRegs cfg t 0 stV := by
        have h := hiterC0; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [stV, BlockState.setReg] using h
      have hvalV : stV.regs .int [] "vt_dist_proc_0_val" =
          some (Tile.scalar (phase1InitVec 65 (fun _ => 1) (w * 32) l)) := by
        have hnotm : ¬ (l.val < min 32 (65 - w * 32)) := by simp [w, l]; omega
        simp [stV, BlockState.setReg, phase1InitVec, hnotm]
      let codeV0 : List Stmt :=
        ((((code4 ++
          [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
           .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 3),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
           .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
           .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)]) ++
          [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)]) ++
          [.assign .int [] "vt_dist_proc_0_warp_task_id"
             (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
               (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
           .assign .int [] "vt_dist_proc_0_tile_start"
             (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
           .assign .int [] "vt_dist_proc_0_valid_len"
             (minIntOp (.castNatToInt (.constNat 32))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
             (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))]) ++
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition"
            (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
              (.ref .int [] "vt_dist_proc_0_valid_len"))]) ++
          [.assign .int [] "vt_dist_proc_0_val" cast0Int32Op]
      obtain ⟨resP1, hvisP1, hpostP1⟩ :=
        hp1After ⟨stV, codeV0⟩ { pc0 with warpStep := 1 } rfl rfl rfl rfl rfl rfl hiterV hvalV
      rw [dif_neg hnotL] at hpostP1
      obtain ⟨evP1, rfl, hiterP1, _⟩ := hpostP1
      let pcP1 : Cursor := { pc0 with warpStep := 1 + warpPrefixStages vlen }
      let stP2a := (evP1.state.setReg "vt_dist_proc_0_num_tiles_this_iter" .int [] (Tile.scalar (3 : Int))).setReg
          "__triton_dist_control_9_0_58_0_2_0_6_condition" .bool [] (Tile.scalar Bool.false)
      have hstepP2a : stepPrefixCode
          [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
             (minIntOp (.castNatToInt (.constNat 3))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                 (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
             (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] evP1.state = some stP2a := by
        rw [stepPrefixCode_assign (by
          have htot' : evP1.state.regs .int [] "vt_dist_proc_0_total_tiles" = some (Tile.scalar (3 : Int)) := by
            have := hiterP1.1.2.2.2.2.1; rw [hproc] at this
            simpa [cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.totalTiles, ScanConfig.nsplits] using this
          have hi' : evP1.state.regs .int [] "vt_dist_proc_0_i" = some (Tile.scalar (0 : Int)) := by
            have := hiterP1.2.1; rw [hproc] at this; exact this
          rw [evalOp_minIntOp (by simp [evalOp, -Tile.scalar_eta, Tile.scalar]; rfl)
            (by simp [evalOp, htot', hi', Tile.bop, NumericDType.mul, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)])]
        rw [stepPrefixCode_assign (by
          have hw' : evP1.state.regs .nat [] "vt_dist_proc_0_warp_id" = some (Tile.scalar 2) := by
            have := hiterP1.1.2.2.2.1; rw [hproc] at this; simpa [w, hw2] using this
          simp [evalOp, BlockState.setReg, hw', Tile.bop,
            Tile.cop, ComparableDType.eq, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rfl
      let evP2a : Prefix := ⟨stP2a, evP1.code ++
        [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
           (minIntOp (.castNatToInt (.constNat 3))
             (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
               (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
         .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
           (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))]⟩
      have hrunP2a : Prefix.run evP1
          [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
             (minIntOp (.castNatToInt (.constNat 3))
               (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                 (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
           .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
             (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))] =
          some evP2a := prefixRun_eq rfl hstepP2a
      have hiterP2a : IterRegs cfg t 0 stP2a := by
        have h := hiterP1; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [stP2a, BlockState.setReg] using h
      have hlsSy := lowerSite_sync (cfg := cfg) (oracle := noBarOracle) (t := t) htTc rfl
        (pc := ({ work := [], wholeSimt := Bool.true, warpStep := 1 + warpPrefixStages vlen } : Cursor))
        (state := stP2a) (id := 51) (st := cfg.storage)
      let restSy : Cursor :=
        { pcP1 with
          work := [.emit (syncWaitGroup cfg 1)] ++ [.code nbTailAfterB2] ++ [.iterations [] nbBody] ++ [.code [], .code []],
          ctaPhase := 1 }
      have hvwSy : visitWork (cfg.laneArgs noBarOracle t)
          [.code (noBarrierScanNodes cfg)] ⟨st0, []⟩ pc0 =
          some ⟨evP2a, some (syncArrGroup cfg, restSy)⟩ := by
        simp only [visitWork, noBarrierScanNodes, hlay, halign]
        rw [hnodesApp _ _ _ _ _ _ hpre4]
        have hcond4 : st4.regs .bool [] "__triton_dist_control_9_0_58_condition" = some (Tile.scalar Bool.true) := by
          simp [st4, BlockState.setReg]
        have hcondHdr : stHdr.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition" = some (Tile.scalar Bool.true) := by
          simp [stHdr, BlockState.setReg]
        have hcondC0 : stC0.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_3_0_0_condition" = some (Tile.scalar Bool.false) := by
          simp [stC0, BlockState.setReg, hlB]
        have hcondP2a : stP2a.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition" = some (Tile.scalar Bool.false) := by
          simp [stP2a, BlockState.setReg]
        have hnbBodyEq : noBarrierLoopBody (scanLayout Bool.true) cfg.loc cfg.psum cfg.numWarps cfg.storage =
            [.code [.assign .int [] "vt_dist_proc_0_warp_task_id"
                      (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                        (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
                    .assign .int [] "vt_dist_proc_0_tile_start"
                      (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
                    .assign .int [] "vt_dist_proc_0_valid_len"
                      (minIntOp (.castNatToInt (.constNat 32))
                        (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
                    .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
                      (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))],
             .branch "__triton_dist_control_9_0_58_0_2_0_3_condition" (y1Pre ++ p1AfterLd.drop 1) [],
             .code [.assign .int [] "vt_dist_proc_0_num_tiles_this_iter"
                      (minIntOp (.castNatToInt (.constNat 3))
                        (.sub .int .nil (.ref .int [] "vt_dist_proc_0_total_tiles")
                          (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3))))),
                    .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_6_condition"
                      (.eq .nat .nil (.ref .nat [] "vt_dist_proc_0_warp_id") (.constNat 0))],
             .branch "__triton_dist_control_9_0_58_0_2_0_6_condition" y2Full [],
             .site (mkSyncSite 51 cfg.storage)] ++ nbTailAfterB2 := rfl
        let codeHdr : List Stmt :=
          (((code4 ++
            [.assign .int [] "vt_dist_proc_0_total_tiles" (cdivIntOp (.ref .int [] "vt_dist_proc_1_nsplits") 32),
             .assign .int [] "vt_dist_proc_0_iters" (cdivIntOp (.ref .int [] "vt_dist_proc_0_total_tiles") 3),
             .assign .int [] "__triton_dist_control_9_0_58_0_2_start" (.constInt 0),
             .assign .int [] "__triton_dist_control_9_0_58_0_2_stop" (.ref .int [] "vt_dist_proc_0_iters"),
             .assign .nat [] "__triton_dist_control_9_0_58_0_2_step" (.constNat 1)]) ++
            [.assign .int [] "vt_dist_proc_0_i" (.constInt 0)]) ++
            [.assign .int [] "vt_dist_proc_0_warp_task_id"
               (.add .int .nil (.mul .int .nil (.ref .int [] "vt_dist_proc_0_i") (.castNatToInt (.constNat 3)))
                 (.castNatToInt (.ref .nat [] "vt_dist_proc_0_warp_id"))),
             .assign .int [] "vt_dist_proc_0_tile_start"
               (.mul .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.castNatToInt (.constNat 32))),
             .assign .int [] "vt_dist_proc_0_valid_len"
               (minIntOp (.castNatToInt (.constNat 32))
                 (.sub .int .nil (.ref .int [] "vt_dist_proc_1_nsplits") (.ref .int [] "vt_dist_proc_0_tile_start"))),
             .assign .bool [] "__triton_dist_control_9_0_58_0_2_0_3_condition"
               (.gt .int .nil (.ref .int [] "vt_dist_proc_0_valid_len") (.constInt 0))])
        have hy1Pre : visitNodes (cfg.laneArgs noBarOracle t) y1Pre ⟨stHdr, codeHdr⟩ { pc0 with warpStep := 1 } =
            some (Advance.more ⟨stV, codeV0⟩ { pc0 with warpStep := 1 }) := by
          simp only [y1Pre, nbBody, noBarrierLoopBody, scanSpecLoopBody,
            List.take, List.drop, List.cons_append, List.nil_append,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, Bool.false_eq_true,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
            hstepC0, hcondC0, Tile.scalar, ↓reduceIte, hstepV]
          rfl
        simp only [visitNodes, visitNode, scanLayout, hcond4, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
          Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, hstep5, hitBind, visitIterations,
          hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def,
          hstepI, Option.bind_some, guard_true]
        simp only [scanLayout, ↓reduceIte, hpsumC, hlocC, hnwC] at hnbBodyEq
        rw [hnbBodyEq]
        simp only [List.cons_append, List.nil_append, visitNodes, visitNode,
          Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
          hstepHdr, hcondHdr, Tile.scalar, ↓reduceIte]
        rw [hnodesApp _ _ _ _ _ _ hy1Pre, hvisP1]
        simp only [visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt, Bool.and_true, Bool.false_eq_true,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some, guard_true,
          hstepP2a, hcondP2a, Tile.scalar, ↓reduceIte]
        simp only [evP2a, restSy, pcP1, pc0, sc0, ScanCursor.startNoBarrier, hlsSy, visitSite,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def, Option.bind_some,
          List.append_assoc, List.cons_append, List.nil_append]
        rfl
      obtain ⟨restSy₁, hprepSy, hwkSy₁, hfieldsSy₁⟩ := cursor_prepare_of_strip_cut htTc
        (by simp only [sc0, ScanCursor.startNoBarrier, stripEmptyCodes, List.filter, hneNbs]; simp [isEmptyCode]) hent0 hvwSy
      have hexSy := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
        htTc rfl rfl rfl hpend hnoI hpc0 rfl hprepSy
      obtain ⟨sc1, s1, hr1, hp1', hni1, hpc1, hown1, hregs1, hoth1, hcur1, hcell1, hcnt1⟩ :=
        hexSy (.inr (.inr (.inl rfl)))
      have hcongr1 := cursor_resume_strip_congr hwkSy₁ hfieldsSy₁ (syncArrGroup cfg) [none]
      rw [← hcur1, cursor_resume_readLane_none rfl] at hcongr1
      refine ⟨_, s1, hr1, hp1', hni1, ?_, hoth1, fun p _ _ _ => hcell1 p,
        fun h => by omega, fun h => by omega, fun h => by omega, fun h => by omega,
        fun h => by omega, fun h => by omega, fun _ _ _ _ _ _ => hcell1, by omega⟩
      exact ⟨sc1, hpc1, hown1,
        by rw [hcongr1.1]; simp only [restSy, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode],
        congrArg Cursor.wholeSimt hcongr1.2.1,
        congrArg Cursor.invalid hcongr1.2.1,
        congrArg Cursor.readLanes hcongr1.2.1,
        congrArg Cursor.ctaPhase hcongr1.2.1,
        congrArg Cursor.returned hcongr1.2.1,
        (hregPres hregs1).2 t hiterP2a, fun h65 => by omega⟩
  -- Sub-helper D: Wave 2 driver (`laneAtB2` -> `pc = none`, storing `locAddr 64 := 32` when `t = 64`).
  have hb2_to_done : ∀ (t : Nat) (ht : t < 96) (s : Config ScanCursor),
      s.pending = [] → (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) →
      laneAtB2 s t →
      Counter.value launch.initialCount s.trace cfg.barCounter = 96 →
      s.mem.cell (cfg.psumAddr 0) = .of .int 32 →
      s.mem.cell (cfg.psumAddr 1) = .of .int 32 →
      ∃ sch u, Run launch s sch u ∧
        u.pending = [] ∧ (∀ x ∈ u.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
        u.pc (.thread cfg.cta 0 t) = none ∧
        (∀ a ≠ .thread cfg.cta 0 t, u.pc a = s.pc a ∧ DistState.SameLocal a s.mem u.mem) ∧
        (∀ p, p ≠ cfg.locAddr t → u.mem.cell p = s.mem.cell p) ∧
        (t = 64 → u.mem.cell (cfg.locAddr 64) = .of .int 32) ∧
        Counter.value launch.initialCount u.trace cfg.barCounter = 96 := by
    intro t ht s hpend hnoI hb2 hcnt hps0 hps1
    let w := t / 32
    let l : Fin 32 := ⟨t % 32, Nat.mod_lt t (by decide)⟩
    let vlen : Nat := min 32 (65 - 32 * w)
    have htTc : t < cfg.threadCount := by show t < 3 * 32; omega
    have hwl : w * 32 + l.val = t := by simp [w, l]; omega
    obtain ⟨sc0, hpc0, hown0, hwk0, hws0, hinv0, hrl0, hcta0, hret0, hiter0, hptgt0⟩ := hb2
    -- Step 1: Barrier 2 wait (`syncWaitGroup cfg 1`).
    let st0 := s.mem.view (.thread cfg.cta 0 t)
    have hent0 := cursor_enter_none (pc := sc0.cursor) (s := st0) hinv0 hret0
    let restW : Cursor := { sc0.cursor with work := [.code nbTailAfterB2, .iterations [] nbBody], returned := none }
    have hvwW : visitWork (cfg.laneArgs noBarOracle t)
        [.emit (syncWaitGroup cfg 1), .code nbTailAfterB2, .iterations [] nbBody]
        ⟨st0, []⟩ { sc0.cursor with work := [], returned := none } =
        some ⟨⟨st0, []⟩, some (syncWaitGroup cfg 1, restW)⟩ := by
      simp [visitWork, restW]
    obtain ⟨restW₁, hprepW, hwkW₁, hfieldsW₁⟩ := cursor_prepare_of_strip_cut htTc hwk0 hent0 hvwW
    have hexW := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
      htTc rfl rfl rfl hpend hnoI hpc0 hown0 hprepW
    obtain ⟨sc1, s1, hr1, hp1, hni1, hpc1, hown1, hregs1, hoth1, hcur1, hcell1, hcnt1⟩ :=
      hexW (.inr (.inr (.inr ⟨1, rfl, by show 1 * (3 * 32) ≤ _; omega⟩)))
    have hcongr1 := cursor_resume_strip_congr hwkW₁ hfieldsW₁ (syncWaitGroup cfg 1) [none]
    rw [← hcur1, cursor_resume_readLane_none rfl] at hcongr1
    have hwk1 : stripEmptyCodes sc1.cursor.work = [.code nbTailAfterB2, .iterations [] nbBody] := by
      rw [hcongr1.1]; simp only [restW, stripEmptyCodes, List.filter, hneB2]; simp [isEmptyCode]
    have hinv1 : sc1.cursor.invalid = Bool.false := by rw [congrArg Cursor.invalid hcongr1.2.1]; exact hinv0
    have hrl1 : sc1.cursor.readLanes = [] := by rw [congrArg Cursor.readLanes hcongr1.2.1]; exact hrl0
    have hret1 : sc1.cursor.returned = none := congrArg Cursor.returned hcongr1.2.1
    -- Step 2: Phase 3 (`nbTailAfterB2`).
    let st1 := s1.mem.view (.thread cfg.cta 0 t)
    have hiter1 : IterRegs cfg t 0 st1 := (hregPres hregs1).2 t hiter0
    have hptgt1 : t < 65 → st1.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
      intro h65; rw [hregs1]; exact hptgt0 h65
    have hent1 := cursor_enter_none (pc := sc1.cursor) (s := st1) hinv1 hret1
    let isLtV : Bool := decide ((l.val : Int) < (vlen : Int))
    let st1a := st1.setReg "__triton_dist_control_9_0_58_0_2_0_8_condition" .bool [] (Tile.scalar isLtV)
    have hstep1a : stepPrefixCode
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_valid_len"))] st1 = some st1a := by
      rw [stepPrefixCode_assign (by
        have hln : st1.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
          have := hiter1.1.2.2.1; rw [hproc] at this; exact this
        have hvl : st1.regs .int [] "vt_dist_proc_0_valid_len" = some (Tile.scalar (vlen : Int)) := by
          have := hiter1.2.2.2.2; rw [hproc] at this
          have hvEq : min (32 : Int) ((cfg.nsplits : Int) - ((0 * cfg.numWarps + t / 32) * 32 : Nat)) = (vlen : Int) := by
            simp [vlen, w, cfg, cfgNoBarrier, ScanConfig.ofV1, ScanConfig.nsplits]; omega
          rw [hvEq] at this; exact this
        simp [evalOp, hln, hvl, Tile.bop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, isLtV]; rfl)]
      rfl
    have hiter1a : IterRegs cfg t 0 st1a := by
      have h := hiter1; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
      simpa [st1a, BlockState.setReg] using h
    by_cases ht65 : t < 65
    · have hisLtV : isLtV = Bool.true := by simp [isLtV, vlen, w, l]; omega
      let isWPos : Bool := decide ((0 : Int) < (w : Int))
      let st1b := st1a.setReg "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition" .bool [] (Tile.scalar isWPos)
      have hstep1b : stepPrefixCode
          [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition"
            (.gt .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 0))] st1a = some st1b := by
        rw [stepPrefixCode_assign (by
          have hwt : st1a.regs .int [] "vt_dist_proc_0_warp_task_id" = some (Tile.scalar (w : Int)) := by
            have := hiter1a.2.2.1; rw [hproc] at this; simpa [cfg, cfgNoBarrier, ScanConfig.ofV1, w] using this
          simp [evalOp, hwt, Tile.bop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar, isWPos]; rfl)]
        rfl
      have hiter1b : IterRegs cfg t 0 st1b := by
        have h := hiter1a; simp only [IterRegs, BaseRegs, hproc, hprocNext] at h ⊢
        simpa [st1b, BlockState.setReg] using h
      by_cases hwPos : 0 < w
      · -- `32 ≤ t < 65`: load `psumAddr (w - 1)` (= 32), add to `prefix_target`, store `locAddr t := l + 32`, finish!
        have hisWPos : isWPos = Bool.true := by simp [isWPos]; omega
        let stLd := st1b.setReg (siteReg 52 "_arg0") .ptr [] (Tile.scalar ("partial_sum_ptr", w - 1))
        have hstepLd : stepPrefixCode
            [.assign .ptr [] (siteReg 52 "_arg0")
              (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                (.castIntToNat (.sub .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 1))))] st1b = some stLd := by
          rw [stepPrefixCode_assign (by
            have hwt : st1b.regs .int [] "vt_dist_proc_0_warp_task_id" = some (Tile.scalar (w : Int)) := by
              have := hiter1b.2.2.1; rw [hproc] at this; simpa [cfg, cfgNoBarrier, ScanConfig.ofV1, w] using this
            have hsub : ((w : Int) - 1).toNat = w - 1 := by omega
            simp [evalOp, hwt, Tile.bop, NumericDType.sub, -Tile.scalar_eta, Tile.scalar, hsub]; rfl)]
          simp only [stepPrefixCode, stLd, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add]
        have hlsLd := lowerSite_load (cfg := cfg) (oracle := noBarOracle) (t := t)
          (pc := { sc1.cursor with work := [], returned := none }) (state := stLd) (id := 52)
          (st := cfg.storage) (r := cfg.psum) (off := w - 1) (by simp [stLd, BlockState.setReg, cfg, cfgNoBarrier, ScanConfig.ofV1])
        rw [cfg.psumGlobal] at hlsLd
        let restLd : Cursor :=
          { sc1.cursor with
            returned := none,
            work := ((([] ++ [.code [.code [.assign .int [] "vt_dist_proc_0_prefix_target"
                (.add .int .nil (.ref .int [] "vt_dist_proc_0_prefix_target") (.ref .int [] (siteReg 52 "_result")))]]]) ++
              [.code (p3StoreNodes)]) ++ [.code []]) ++ [.iterations [] nbBody] }
        let codeLd : List Stmt :=
          ([.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_valid_len"))] ++
           [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition"
              (.gt .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 0))]) ++
           [.assign .ptr [] (siteReg 52 "_arg0")
              (.ptrAdd .nil (.ptrBase ("partial_sum_ptr" : RegionName))
                (.castIntToNat (.sub .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 1))))]
        have hvwLd : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterB2, .iterations [] nbBody]
            ⟨st1, []⟩ { sc1.cursor with work := [], returned := none } =
            some ⟨⟨stLd, codeLd⟩, some (loadSiteGroup 52 (cfg.psumAddr (w - 1)), restLd)⟩ := by
          have hcond1a : st1a.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition" = some (Tile.scalar Bool.true) := by
            simp [st1a, BlockState.setReg, hisLtV]
          have hcond1b : st1b.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition" = some (Tile.scalar Bool.true) := by
            simp [st1b, BlockState.setReg, hisWPos]
          simp only [nbTailAfterB2, nbBody, noBarrierLoopBody, scanSpecLoopBody, List.take, List.drop,
            List.cons_append, List.nil_append,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true, Bool.false_eq_true,
            visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
            hstep1a, hcond1a, Tile.scalar, ↓reduceIte,
            hstep1b, hcond1b, hstepLd, hlsLd, visitSite, Option.bind_some, guard_true]
          rfl
        obtain ⟨restLd₁, hprepLd, hwkLd₁, hfieldsLd₁⟩ := cursor_prepare_of_strip_cut htTc hwk1 hent1 hvwLd
        have hpsVal : s1.mem.cell (cfg.psumAddr (w - 1)) = .of .int 32 := by
          rw [hcell1]
          have : w - 1 = 0 ∨ w - 1 = 1 := by omega
          rcases this with h | h <;> rw [h]
          · exact hps0
          · exact hps1
        have hexLd := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hp1 hni1 hpc1 hown1 hprepLd
        obtain ⟨sc2, s2, hr2, hp2, hni2, hpc2, hown2, hregs2, hoth2, hcur2, hcell2, hcnt2⟩ :=
          hexLd (.inl ⟨52, "partial_sum_ptr", w - 1, 32, rfl, hpsVal⟩)
        have hcongr2 := cursor_resume_strip_congr hwkLd₁ hfieldsLd₁ (loadSiteGroup 52 (cfg.psumAddr (w - 1))) [some (.of .int 32)]
        rw [← hcur2, cursor_resume_loadSiteGroup (pc := restLd) hrl1] at hcongr2
        have hneP3S : isEmptyCode (.code p3StoreNodes) = Bool.false := rfl
        have hwk2 : stripEmptyCodes sc2.cursor.work =
            [.code [.code [.assign .int [] "vt_dist_proc_0_prefix_target"
                (.add .int .nil (.ref .int [] "vt_dist_proc_0_prefix_target") (.ref .int [] (siteReg 52 "_result")))]],
             .code p3StoreNodes, .iterations [] nbBody] := by
          rw [hcongr2.1]
          simp only [restLd, List.append_assoc, List.cons_append, List.nil_append, stripEmptyCodes, List.filter, hneP3S]
          simp [isEmptyCode]
        have hinv2 : sc2.cursor.invalid = Bool.false := by rw [congrArg Cursor.invalid hcongr2.2.1]; exact hinv1
        have hrl2 : sc2.cursor.readLanes = [] := congrArg Cursor.readLanes hcongr2.2.1
        have hret2 : sc2.cursor.returned = some (⟨siteReg 52 "_result", .int, []⟩, [(0, .of .int 32)]) :=
          congrArg Cursor.returned hcongr2.2.1
        -- Store `locAddr t := l + 32`!
        let st2 := s2.mem.view (.thread cfg.cta 0 t)
        have hent2 := cursor_enter_int_scalar (s := st2) hinv2 hret2
        let st2a := st2.setReg (siteReg 52 "_result") .int [] (Tile.scalar (32 : Int))
        let st2b := st2a.setReg "vt_dist_proc_0_prefix_target" .int [] (Tile.scalar ((l.val : Int) + 32))
        let st2c := (st2b.setReg (siteReg 53 "_arg0") .ptr [] (Tile.scalar ("local_split_offset", t))).setReg
            (siteReg 53 "_arg1") .int [] (Tile.scalar ((l.val : Int) + 32))
        have h52_0 : siteReg 52 "_arg0" = "__triton_dist_site52_arg0" := rfl
        have h52_r : siteReg 52 "_result" = "__triton_dist_site52_result" := rfl
        have h53_0 : siteReg 53 "_arg0" = "__triton_dist_site53_arg0" := rfl
        have h53_1 : siteReg 53 "_arg1" = "__triton_dist_site53_arg1" := rfl
        have hstep2b : stepPrefixCode
            [.assign .int [] "vt_dist_proc_0_prefix_target"
              (.add .int .nil (.ref .int [] "vt_dist_proc_0_prefix_target") (.ref .int [] (siteReg 52 "_result")))] st2a = some st2b := by
          rw [stepPrefixCode_assign (by
            have hp' : st2.regs .int [] "vt_dist_proc_0_prefix_target" = some (Tile.scalar (l.val : Int)) := by
              rw [show st2 = s2.mem.view (.thread cfg.cta 0 t) from rfl, hregs2]
              simp [stLd, st1b, st1a, BlockState.setReg, h52_0, hptgt1 ht65]
            simp [evalOp, st2a, BlockState.setReg, h52_r, hp', Tile.bop,
              NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rfl
        have hstep2c : stepPrefixCode
            [.assign .ptr [] (siteReg 53 "_arg0")
               (.ptrAdd .nil (.ptrBase ("local_split_offset" : RegionName))
                 (.castIntToNat (.add .int .nil (.ref .int [] "vt_dist_proc_0_tile_start")
                   (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
             .assign .int [] (siteReg 53 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_target")] st2b = some st2c := by
          have hadd' : Int.toNat ((w : Int) * 32 + (l.val : Int)) = t := by simp [w, l]; omega
          rw [stepPrefixCode_assign (by
            have hts : st2.regs .int [] "vt_dist_proc_0_tile_start" = some (Tile.scalar (((0 * cfg.numWarps + w : Nat) : Int) * 32)) := by
              have h := hiter1.2.2.2.1; rw [hproc] at h
              rw [show st2 = s2.mem.view (.thread cfg.cta 0 t) from rfl, hregs2]
              simpa [stLd, st1b, st1a, BlockState.setReg, h52_0, w] using h
            have hl' : st2.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
              have h := hiter1.1.2.2.1; rw [hproc] at h
              rw [show st2 = s2.mem.view (.thread cfg.cta 0 t) from rfl, hregs2]
              simpa [stLd, st1b, st1a, BlockState.setReg, h52_0, l] using h
            simp [evalOp, st2b, st2a, BlockState.setReg, h52_r, hts, hl', Tile.bop, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rw [stepPrefixCode_assign (by simp [evalOp, st2b, BlockState.setReg, h53_0]; rfl)]
          simp only [stepPrefixCode, st2c, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add, hadd']
        have hlsSt := lowerSite_store (cfg := cfg) (oracle := noBarOracle) (t := t)
          (pc := { sc2.cursor with work := [], returned := none }) (state := st2c) (id := 53)
          (st := cfg.storage) (r := cfg.loc) (off := t) (v := (l.val : Int) + 32)
          (by simp [st2c, BlockState.setReg, h53_0, h53_1, cfg, cfgNoBarrier, ScanConfig.ofV1]) (by simp [st2c, BlockState.setReg])
        rw [cfg.locGlobal] at hlsSt
        let restSt : Cursor := { sc2.cursor with work := [.code [], .iterations [] nbBody], returned := none }
        let codeSt : List Stmt :=
          [.assign .int [] "vt_dist_proc_0_prefix_target"
             (.add .int .nil (.ref .int [] "vt_dist_proc_0_prefix_target") (.ref .int [] (siteReg 52 "_result")))] ++
          [.assign .ptr [] (siteReg 53 "_arg0")
             (.ptrAdd .nil (.ptrBase ("local_split_offset" : RegionName))
               (.castIntToNat (.add .int .nil (.ref .int [] "vt_dist_proc_0_tile_start")
                 (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
           .assign .int [] (siteReg 53 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_target")]
        have hvwSt : visitWork (cfg.laneArgs noBarOracle t)
            [.code [.code [.assign .int [] "vt_dist_proc_0_prefix_target"
                (.add .int .nil (.ref .int [] "vt_dist_proc_0_prefix_target") (.ref .int [] (siteReg 52 "_result")))]],
             .code p3StoreNodes, .iterations [] nbBody]
            ⟨st2a, []⟩ { sc2.cursor with work := [], returned := none } =
            some ⟨⟨st2c, codeSt⟩, some (storeSiteGroup 53 (cfg.locAddr t) ((l.val : Int) + 32), restSt)⟩ := by
          simp only [restSt, p3StoreNodes, nbTailAfterB2, nbBody, noBarrierLoopBody, scanSpecLoopBody, List.take, List.drop,
            List.cons_append, List.nil_append,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true,
            visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
            hstep2b, hstep2c, hlsSt, visitSite, Option.bind_some, guard_true]
          rfl
        obtain ⟨restSt₁, hprepSt, hwkSt₁, hfieldsSt₁⟩ := cursor_prepare_of_strip_cut htTc hwk2 hent2 hvwSt
        have hexSt := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hp2 hni2 hpc2 hown2 hprepSt
        obtain ⟨sc3, s3, hr3, hp3, hni3, hpc3, hown3, _, hoth3, hcur3, hloc3, hcell3, hcnt3⟩ :=
          hexSt (.inr (.inl ⟨53, "local_split_offset", t, (l.val : Int) + 32, rfl⟩))
        have hcongr3 := cursor_resume_strip_congr hwkSt₁ hfieldsSt₁ (storeSiteGroup 53 (cfg.locAddr t) ((l.val : Int) + 32)) [none]
        rw [← hcur3, cursor_resume_readLane_none rfl] at hcongr3
        -- Finish (`iterations [] nbBody` -> `none`)!
        let st3 := s3.mem.view (.thread cfg.cta 0 t)
        have hent3 := cursor_enter_none (pc := sc3.cursor) (s := st3)
          (by rw [congrArg Cursor.invalid hcongr3.2.1]; exact hinv2)
          (congrArg Cursor.returned hcongr3.2.1)
        have hprepFin := cursor_prepare_of_strip_fin (cfg := cfg) (oracle := noBarOracle) (t := t)
          (wk := [.iterations [] nbBody]) (ev := ⟨st3, []⟩) htTc
          (by rw [hcongr3.1]; simp [restSt, stripEmptyCodes, isEmptyCode]) hent3
          (by simp [visitWork, visitIterations])
        have hexFin := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hp3 hni3 hpc3 hown3 hprepFin
        obtain ⟨s4, hr4, hp4, hni4, htr4, hpc4, hoth4, hcell4⟩ := hexFin
        refine ⟨_, s4, run_append (run_append (run_append hr1 hr2) hr3) hr4, hp4, hni4, hpc4, ?_, ?_, ?_, by rw [htr4]; omega⟩
        · intro a hne
          exact ⟨by rw [(hoth4 a hne).1, (hoth3 a hne).1, (hoth2 a hne).1, (hoth1 a hne).1],
            sameLocal_trans (hoth1 a hne).2 (sameLocal_trans (hoth2 a hne).2
              (sameLocal_trans (hoth3 a hne).2 (hoth4 a hne).2))⟩
        · intro p hpNe; rw [hcell4, hcell3 p hpNe, hcell2, hcell1]
        · intro ht64; subst ht64; rw [hcell4]; simpa [l] using hloc3
      · -- `t < 32` (`w = 0`): no `psum` load, stores `locAddr t := l`, finishes!
        have hisWPos : isWPos = Bool.false := by simp [isWPos]; omega
        let stSt := (st1b.setReg (siteReg 53 "_arg0") .ptr [] (Tile.scalar ("local_split_offset", t))).setReg
            (siteReg 53 "_arg1") .int [] (Tile.scalar (l.val : Int))
        have h53_0 : siteReg 53 "_arg0" = "__triton_dist_site53_arg0" := rfl
        have h53_1 : siteReg 53 "_arg1" = "__triton_dist_site53_arg1" := rfl
        have hstepSt : stepPrefixCode
            [.assign .ptr [] (siteReg 53 "_arg0")
               (.ptrAdd .nil (.ptrBase ("local_split_offset" : RegionName))
                 (.castIntToNat (.add .int .nil (.ref .int [] "vt_dist_proc_0_tile_start")
                   (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
             .assign .int [] (siteReg 53 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_target")] st1b = some stSt := by
          have hadd' : Int.toNat ((w : Int) * 32 + (l.val : Int)) = t := by simp [w, l]; omega
          rw [stepPrefixCode_assign (by
            have hts : st1b.regs .int [] "vt_dist_proc_0_tile_start" = some (Tile.scalar (((0 * cfg.numWarps + w : Nat) : Int) * 32)) := by
              have := hiter1b.2.2.2.1; rw [hproc] at this; exact this
            have hln : st1b.regs .nat [] "vt_dist_proc_0_lane_id" = some (Tile.scalar l.val) := by
              have := hiter1b.1.2.2.1; rw [hproc] at this; exact this
            simp [evalOp, hts, hln, Tile.bop, NumericDType.add, -Tile.scalar_eta, Tile.scalar]; rfl)]
          rw [stepPrefixCode_assign (by simp [evalOp, st1b, st1a, BlockState.setReg, h53_0, hptgt1 ht65]; rfl)]
          simp only [stepPrefixCode, stSt, Tile.ptrAdd, Region.cast, Tile.scalar, Nat.zero_add, hadd']
        have hlsSt := lowerSite_store (cfg := cfg) (oracle := noBarOracle) (t := t)
          (pc := { sc1.cursor with work := [], returned := none }) (state := stSt) (id := 53)
          (st := cfg.storage) (r := cfg.loc) (off := t) (v := (l.val : Int))
          (by simp [stSt, BlockState.setReg, h53_0, h53_1, cfg, cfgNoBarrier, ScanConfig.ofV1]) (by simp [stSt, BlockState.setReg])
        rw [cfg.locGlobal] at hlsSt
        let restSt : Cursor := { sc1.cursor with work := ([] ++ [.code []]) ++ [.code []] ++ [.iterations [] nbBody], returned := none }
        let codeSt : List Stmt :=
          ([.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
              (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
                (.ref .int [] "vt_dist_proc_0_valid_len"))] ++
           [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition"
              (.gt .int .nil (.ref .int [] "vt_dist_proc_0_warp_task_id") (.constInt 0))]) ++
           [.assign .ptr [] (siteReg 53 "_arg0")
              (.ptrAdd .nil (.ptrBase ("local_split_offset" : RegionName))
                (.castIntToNat (.add .int .nil (.ref .int [] "vt_dist_proc_0_tile_start")
                  (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))))),
            .assign .int [] (siteReg 53 "_arg1") (.ref .int [] "vt_dist_proc_0_prefix_target")]
        have hvwSt : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterB2, .iterations [] nbBody]
            ⟨st1, []⟩ { sc1.cursor with work := [], returned := none } =
            some ⟨⟨stSt, codeSt⟩, some (storeSiteGroup 53 (cfg.locAddr t) (l.val : Int), restSt)⟩ := by
          have hcond1a : st1a.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition" = some (Tile.scalar Bool.true) := by
            simp [st1a, BlockState.setReg, hisLtV]
          have hcond1b : st1b.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_0_0_condition" = some (Tile.scalar Bool.false) := by
            simp [st1b, BlockState.setReg, hisWPos]
          simp only [nbTailAfterB2, nbBody, noBarrierLoopBody, scanSpecLoopBody, List.take, List.drop,
            List.cons_append, List.nil_append,
            hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
            Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true, Bool.false_eq_true,
            visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
            hstep1a, hcond1a, Tile.scalar, ↓reduceIte,
            hstep1b, hcond1b, hstepSt, hlsSt, visitSite, Option.bind_some, guard_true]
          rfl
        obtain ⟨restSt₁, hprepSt, hwkSt₁, hfieldsSt₁⟩ := cursor_prepare_of_strip_cut htTc hwk1 hent1 hvwSt
        have hexSt := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hp1 hni1 hpc1 hown1 hprepSt
        obtain ⟨sc2, s2, hr2, hp2, hni2, hpc2, hown2, _, hoth2, hcur2, _, hcell2, hcnt2⟩ :=
          hexSt (.inr (.inl ⟨53, "local_split_offset", t, (l.val : Int), rfl⟩))
        have hcongr2 := cursor_resume_strip_congr hwkSt₁ hfieldsSt₁ (storeSiteGroup 53 (cfg.locAddr t) (l.val : Int)) [none]
        rw [← hcur2, cursor_resume_readLane_none rfl] at hcongr2
        let st2 := s2.mem.view (.thread cfg.cta 0 t)
        have hent2 := cursor_enter_none (pc := sc2.cursor) (s := st2)
          (by rw [congrArg Cursor.invalid hcongr2.2.1]; exact hinv1)
          (congrArg Cursor.returned hcongr2.2.1)
        have hprepFin := cursor_prepare_of_strip_fin (cfg := cfg) (oracle := noBarOracle) (t := t)
          (wk := [.iterations [] nbBody]) (ev := ⟨st2, []⟩) htTc
          (by rw [hcongr2.1]; simp [restSt, stripEmptyCodes, isEmptyCode]) hent2
          (by simp [visitWork, visitIterations])
        have hexFin := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
          htTc rfl rfl rfl hp2 hni2 hpc2 hown2 hprepFin
        obtain ⟨s3, hr3, hp3, hni3, htr3, hpc3, hoth3, hcell3⟩ := hexFin
        refine ⟨_, s3, run_append (run_append hr1 hr2) hr3, hp3, hni3, hpc3, ?_,
          fun p hpNe => by rw [hcell3, hcell2 p hpNe, hcell1], fun h => by omega, by rw [htr3]; omega⟩
        intro a hne
        exact ⟨by rw [(hoth3 a hne).1, (hoth2 a hne).1, (hoth1 a hne).1],
          sameLocal_trans (hoth1 a hne).2 (sameLocal_trans (hoth2 a hne).2 (hoth3 a hne).2)⟩
    · -- `65 ≤ t < 96`: skips Phase 3 store and finishes immediately!
      have hisLtV : isLtV = Bool.false := by simp [isLtV, vlen, w, l]; omega
      let codeFin : List Stmt :=
        [.assign .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition"
          (.lt .int .nil (.castNatToInt (.ref .nat [] "vt_dist_proc_0_lane_id"))
            (.ref .int [] "vt_dist_proc_0_valid_len"))]
      have hvwFin : visitWork (cfg.laneArgs noBarOracle t) [.code nbTailAfterB2, .iterations [] nbBody]
          ⟨st1, []⟩ { sc1.cursor with work := [], returned := none } = some ⟨⟨st1a, codeFin⟩, none⟩ := by
        have hcond1a : st1a.regs .bool [] "__triton_dist_control_9_0_58_0_2_0_8_condition" = some (Tile.scalar Bool.false) := by
          simp [st1a, BlockState.setReg, hisLtV]
        simp only [nbTailAfterB2, nbBody, noBarrierLoopBody, scanSpecLoopBody, List.take, List.drop,
          List.cons_append, List.nil_append,
          hproc, hprocNext, hctrl, hhb, hsb, hpsumC, hlocC, hnwC, String.reduceAppend, Nat.reduceAdd,
          Bind.bind, Option.bind, Pure.pure, Option.pure_def, Bool.and_true, Bool.false_eq_true,
          visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts, noAtomicStmt,
          hstep1a, hcond1a, Tile.scalar, ↓reduceIte,
          visitIterations, Option.bind_some, guard_true]
        rfl
      have hprepFin := cursor_prepare_of_strip_fin htTc hwk1 hent1 hvwFin
      have hexFin := exec_one_cut (cfg := cfg) (oracle := noBarOracle) (launch := launch)
        htTc rfl rfl rfl hp1 hni1 hpc1 hown1 hprepFin
      obtain ⟨s2, hr2, hp2, hni2, htr2, hpc2, hoth2, hcell2⟩ := hexFin
      refine ⟨_, s2, run_append hr1 hr2, hp2, hni2, hpc2, ?_,
        fun p _ => by rw [hcell2, hcell1], fun h => by omega, by rw [htr2]; omega⟩
      intro a hne
      exact ⟨by rw [(hoth2 a hne).1, (hoth1 a hne).1], sameLocal_trans (hoth1 a hne).2 (hoth2 a hne).2⟩
  -- Stitch the complete 96-lane bad run!
  -- Initial state facts:
  have hinit0 := mkScanInitState_valid cfg (fun _ => 1)
  have hstart0 : ∀ t < 96, laneAtStart (launch.initial s0) t := by
    intro t ht
    refine ⟨by simp [launch, noBarrierScanLaunch, Launch.initial, cfg, cfgNoBarrier, ScanConfig.threadCount, ScanConfig.ofV1, ht],
      hinit0.laneRegs t (by show t < 3 * 32; omega)⟩
  have honly0 : ∀ a, (launch.initial s0).pc a ≠ none → ∃ t < 96, a = .thread cfg.cta 0 t := by
    intro a ha; cases a with
    | thread c g t =>
      cases g with
      | zero =>
        simp only [launch, noBarrierScanLaunch, Launch.initial, cfg, cfgNoBarrier, ScanConfig.threadCount, ScanConfig.ofV1] at ha
        split_ifs at ha with h
        · exact ⟨t, h.2, by rw [h.1]; rfl⟩
        · simp at ha
      | succ _ => simp [launch, noBarrierScanLaunch, Launch.initial] at ha
    | _ => simp [launch, noBarrierScanLaunch, Launch.initial] at ha
  have hcnt0 : Counter.value launch.initialCount (launch.initial s0).trace cfg.barCounter = 0 := by
    simp [Launch.initial, Launch.initialCount, noBarrierScanLaunch, Machine.trace, Counter.value, launch, ScanConfig.barCounter]
  -- Step A: run `t = 31` first so `psum[0] = 32` while `psum[1] = psum[2] = 0`!
  obtain ⟨sch31, s31, hr31, hp31, hni31, hb2_31, hoth31, hcell31, hps31, _, _, _, _, _, _, hcnt31⟩ :=
    hnbBody_valid 31 (by decide) (launch.initial s0) rfl (fun _ h => by cases h)
      (hstart0 31 (by decide)) (fun _ => hinit0.outsInit 31 (by decide))
      (fun h => by omega) (fun h => by omega) (fun h => by omega)
  have hps31_0 : s31.mem.cell (cfg.psumAddr 0) = .of .int 32 := (hps31 rfl).1
  have hps31_1 : s31.mem.cell (cfg.psumAddr 1) = .of .int 0 := by
    rw [(hps31 rfl).2.1]; simp [Launch.initial, s0, mkScanInitState, cfg, cfgNoBarrier, ScanConfig.psumAddr, ScanConfig.ofV1]
  have hps31_2 : s31.mem.cell (cfg.psumAddr 2) = .of .int 0 := by
    rw [(hps31 rfl).2.2]; simp [Launch.initial, s0, mkScanInitState, cfg, cfgNoBarrier, ScanConfig.psumAddr, ScanConfig.ofV1]
  have houts31 : ∀ j < 65, s31.mem.cell (cfg.outsAddr j) = .of .int 1 := by
    intro j hj
    rw [hcell31 _ (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.outsAddr, ScanConfig.psumAddr, ScanConfig.ofV1] at this)
      (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.outsAddr, ScanConfig.psumAddr, ScanConfig.ofV1] at this)
      (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.outsAddr, ScanConfig.psumAddr, ScanConfig.ofV1] at this)]
    exact hinit0.outsInit j hj
  -- Step B: run `t = 0..30`, then `t = 32..95` in one clean induction over `n ≤ 96` skipping `31`!
  have hwave1 : ∀ n ≤ 96, ∃ sch s, Run launch (launch.initial s0) sch s ∧
      s.pending = [] ∧ (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
      (∀ a, s.pc a ≠ none → ∃ t < 96, a = .thread cfg.cta 0 t) ∧
      (∀ t < 96, if t = 31 ∨ t < n then laneAtB2 s t else laneAtStart s t) ∧
      (∀ j < 65, s.mem.cell (cfg.outsAddr j) = .of .int 1) ∧
      s.mem.cell (cfg.psumAddr 0) = .of .int 32 ∧
      s.mem.cell (cfg.psumAddr 1) = .of .int (if 2 ≤ n then 32 else 0) ∧
      (n ≤ 2 → s.mem.cell (cfg.psumAddr 2) = .of .int 0) ∧
      Counter.value launch.initialCount s.trace cfg.barCounter = if n ≤ 31 then 1 + n else n := by
    intro n; induction n with
    | zero =>
      intro _
      refine ⟨sch31, s31, hr31, hp31, hni31, ?_, ?_, houts31, hps31_0, hps31_1, fun _ => hps31_2,
        by rw [hcnt31, hcnt0]; decide⟩
      · intro a ha; by_cases h31 : a = .thread cfg.cta 0 31
        · exact ⟨31, by decide, h31⟩
        · rw [(hoth31 a h31).1] at ha; exact honly0 a ha
      · intro t ht; by_cases ht31 : t = 31
        · subst ht31; simp only [true_or, ↓reduceIte]; exact hb2_31
        · simp only [ht31, Nat.not_lt_zero, or_self, ↓reduceIte]
          have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 31 := fun h => ht31 (by cases h; rfl)
          exact hstartOther (hoth31 _ hne).1 (hoth31 _ hne).2 (hstart0 t ht)
    | succ k ih =>
      intro hk
      obtain ⟨sch, s, hr, hp, hni, honly, hlanes, houts, hp0, hp1, hp2, hcnt⟩ := ih (by omega)
      by_cases hk31 : k = 31
      · subst hk31
        refine ⟨sch, s, hr, hp, hni, honly, ?_, houts, hp0, hp1, fun h => by omega, by simp [hcnt]⟩
        intro t ht
        have hiff : (t = 31 ∨ t < 32) ↔ (t = 31 ∨ t < 31) := by omega
        simpa only [hiff] using hlanes t ht
      · have hkt : k < 96 := by omega
        have hlk := hlanes k hkt
        have hnot : ¬ (k = 31 ∨ k < k) := by omega
        simp only [hnot, ↓reduceIte] at hlk
        obtain ⟨schK, u, hrK, hpK, hniK, hb2K, hothK, hcellK, _, h0K, h1K, h2K, h63K, h64K, hallK, hcntK⟩ :=
          hnbBody_valid k hkt s hp hni hlk (fun h65 => houts k h65) (fun _ => hp0)
            (fun hk1 => by subst hk1; simpa using hp1) (fun hk2 => by subst hk2; exact hp2 (by decide))
        refine ⟨_, u, run_append hr hrK, hpK, hniK, ?_, ?_, ?_, ?_, ?_, ?_, by split <;> split at hcnt <;> omega⟩
        · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
          · exact ⟨k, hkt, hka⟩
          · rw [(hothK a hka).1] at ha; exact honly a ha
        · intro t ht; by_cases htk : t = k
          · subst htk; have : t = 31 ∨ t < t + 1 := .inr (Nat.lt_succ_self _); simp only [this, ↓reduceIte]; exact hb2K
          · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
            have hiff : (t = 31 ∨ t < k + 1) ↔ (t = 31 ∨ t < k) := by omega
            simp only [hiff]
            have hlt := hlanes t ht
            by_cases hcond : t = 31 ∨ t < k
            · simp only [hcond, ↓reduceIte] at hlt ⊢
              exact hb2Other (hothK _ hne).1 (hothK _ hne).2 hlt
            · simp only [hcond, ↓reduceIte] at hlt ⊢
              exact hstartOther (hothK _ hne).1 (hothK _ hne).2 hlt
        · intro j hj
          rw [hcellK _ (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.outsAddr, ScanConfig.psumAddr, ScanConfig.ofV1] at this)
            (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.outsAddr, ScanConfig.psumAddr, ScanConfig.ofV1] at this)
            (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.outsAddr, ScanConfig.psumAddr, ScanConfig.ofV1] at this)]
          exact houts j hj
        · by_cases hk0 : k = 0
          · exact (h0K hk0).1
          · by_cases hk1 : k = 1
            · rw [(h1K hk1).1]; exact hp0
            · by_cases hk2 : k = 2
              · rw [(h2K hk2).1]; exact hp0
              · by_cases hk63 : k = 63
                · rw [(h63K hk63).1]; exact hp0
                · by_cases hk64 : k = 64
                  · rw [(h64K hk64).1]; exact hp0
                  · rw [hallK hk0 hk1 hk2 hk31 hk63 hk64]; exact hp0
        · by_cases hk0 : k = 0
          · subst hk0; simp only [show ¬ (2 ≤ 1) by decide, ↓reduceIte]
            rw [(h0K rfl).2.1]; simpa using hp1
          · by_cases hk1 : k = 1
            · subst hk1; simp only [le_refl, ↓reduceIte]; exact (h1K rfl).2.1
            · have hge2 : 2 ≤ k := by omega
              have hge2' : 2 ≤ k + 1 := by omega
              simp only [hge2', ↓reduceIte]; simp only [hge2, ↓reduceIte] at hp1
              by_cases hk2 : k = 2
              · rw [(h2K hk2).2.1]; exact hp1
              · by_cases hk63 : k = 63
                · exact (h63K hk63).2.1
                · by_cases hk64 : k = 64
                  · rw [(h64K hk64).2.1]; exact hp1
                  · rw [hallK hk0 hk1 hk2 hk31 hk63 hk64]; exact hp1
        · intro hkLe2
          have hk01 : k = 0 ∨ k = 1 := by omega
          rcases hk01 with rfl | rfl
          · rw [(h0K rfl).2.2]; exact hp2 (by decide)
          · rw [(h1K rfl).2.2]; exact hp2 (by decide)
  obtain ⟨sch1, s1, hr1, hp1, hni1, honly1, hlanes1, _, hps1_0, hps1_1, _, hcnt1⟩ := hwave1 96 (le_refl _)
  simp only [show (2 : Nat) ≤ 96 by decide, show ¬ ((96 : Nat) ≤ 31) by decide, ↓reduceIte] at hps1_1 hcnt1
  -- Wave 2: advance all 96 lanes from `laneAtB2` to `none` (`Complete final`) with `locAddr 64 = 32`!
  have hwave2 : ∀ n ≤ 96, ∃ sch s, Run launch (launch.initial s0) sch s ∧
      s.pending = [] ∧ (∀ x ∈ s.trace, ∀ tr, x.2 ≠ Event.initiate tr) ∧
      (∀ a, s.pc a ≠ none → ∃ t < 96, a = .thread cfg.cta 0 t) ∧
      (∀ t < 96, if t < n then s.pc (.thread cfg.cta 0 t) = none else laneAtB2 s t) ∧
      s.mem.cell (cfg.psumAddr 0) = .of .int 32 ∧
      s.mem.cell (cfg.psumAddr 1) = .of .int 32 ∧
      (65 ≤ n → s.mem.cell (cfg.locAddr 64) = .of .int 32) ∧
      Counter.value launch.initialCount s.trace cfg.barCounter = 96 := by
    intro n; induction n with
    | zero =>
      intro _
      refine ⟨sch1, s1, hr1, hp1, hni1, honly1, ?_, hps1_0, hps1_1, fun h => by omega, hcnt1⟩
      intro t ht; simp only [Nat.not_lt_zero, ↓reduceIte]
      have h := hlanes1 t ht; simp only [ht, or_true, ↓reduceIte] at h; exact h
    | succ k ih =>
      intro hk
      obtain ⟨sch, s, hr, hp, hni, honly, hlanes, hps0, hps1, hloc64, hcnt⟩ := ih (by omega)
      have hkt : k < 96 := by omega
      have hlk := hlanes k hkt; simp only [Nat.lt_irrefl, ↓reduceIte] at hlk
      obtain ⟨schK, u, hrK, hpK, hniK, hpcK, hothK, hcellK, h64K, hcntK⟩ :=
        hb2_to_done k hkt s hp hni hlk hcnt hps0 hps1
      refine ⟨_, u, run_append hr hrK, hpK, hniK, ?_, ?_, ?_, ?_, ?_, hcntK⟩
      · intro a ha; by_cases hka : a = .thread cfg.cta 0 k
        · exact ⟨k, hkt, hka⟩
        · rw [(hothK a hka).1] at ha; exact honly a ha
      · intro t ht; by_cases htk : t = k
        · subst htk; simp only [Nat.lt_succ_self, ↓reduceIte]; exact hpcK
        · have hne : Agent.thread cfg.cta 0 t ≠ .thread cfg.cta 0 k := fun h => htk (by cases h; rfl)
          have hiff : (t < k + 1) ↔ (t < k) := by omega
          simp only [hiff]
          have hlt := hlanes t ht
          by_cases htk' : t < k
          · simp only [htk', ↓reduceIte] at hlt ⊢
            exact (hothK _ hne).1.trans hlt
          · simp only [htk', ↓reduceIte] at hlt ⊢
            exact hb2Other (hothK _ hne).1 (hothK _ hne).2 hlt
      · rw [hcellK _ (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, ScanConfig.locAddr, ScanConfig.ofV1] at this)]
        exact hps0
      · rw [hcellK _ (by intro h; have := congrArg Addr.region h; simp [cfg, cfgNoBarrier, ScanConfig.psumAddr, ScanConfig.locAddr, ScanConfig.ofV1] at this)]
        exact hps1
      · intro hk65; by_cases hk64 : k = 64
        · exact h64K hk64
        · rw [hcellK _ (by intro h; have := congrArg Addr.offset h; simp [cfg, cfgNoBarrier, ScanConfig.locAddr] at this; omega)]
          exact hloc64 (by omega)
  obtain ⟨sched, final, hrun, hpend, _, honly, hlanes, _, _, hloc64, _⟩ := hwave2 96 (le_refl _)
  have hcomp : Complete final := by
    refine ⟨fun a => ?_, fun o ho => by rw [hpend] at ho; cases ho⟩
    by_contra hne
    obtain ⟨t, ht, rfl⟩ := honly a hne
    have hlt := hlanes t ht; simp only [ht, ↓reduceIte] at hlt
    exact hne hlt
  have hcell64 : final.mem.cell (cfg.locAddr 64) = .of .int 32 := hloc64 (by decide)
  have hexcl64 : Route.exclScan (fun _ => 1) 64 = 64 := by decide
  refine ⟨hP2Or, ⟨sched, final, hrun, hcomp, hcell64, hexcl64⟩, fun himp => ?_⟩
  have h64 := himp.2 sched final hrun hcomp 64 (by decide)
  rw [hcell64, hexcl64] at h64
  cases h64

#axiomsClean mkScanInitState_valid
#axiomsClean instance_twoWarp_twoIter
#axiomsClean wrong_oracle_breaks_compiled_scan
#axiomsClean missing_barrier_breaks_scan
#print_trust_assumptions instance_twoWarp_twoIter
#print_trust_assumptions wrong_oracle_breaks_compiled_scan
#print_trust_assumptions missing_barrier_breaks_scan

end VeriTile.Bench.AllToAllVdev2DOffset.ScanWitnesses

