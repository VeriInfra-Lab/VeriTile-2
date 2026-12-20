import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExtract
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanI32
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1468), part 4c: direct `Cursor.prepare`/`Cursor.resume` execution of the compiled scan

Executes the **exact compiled scan `List Node`** extracted from `Kernels.all_to_all_v_2d_kernel`
(`ScanExtract.v1CompiledScanNodes` = `scanSpecNodes`, for all 15 `SourceDType`s, both routes,
both `hasInputOff`, all symbolic region names and constexprs with `MAJOR_ALIGN <= 1`) directly
through `Cursor.prepare` and `Cursor.resume` on every lane `t = w * 32 + l` (`w < numWarps`,
`l < 32`, `0 < numWarps ≤ 32`).

Establishes A16 links (a), (b), (c), (d), (e), (f) directly on the compiled IR:
- **(e)** `WarpGeometry (cfg.numWarps * 32)` with `args.threadCount = cfg.numWarps * 32` and
  `args.warpPremise = some oracle`.
- **(a)** At every taken shuffle site `s` in phase 1 (D2:71) and phase 2 (D2:82), each lane's
  compiled register `__triton_dist_site<s>_arg1` holds that lane's actual running sum `val`
  (initialized from its real `ld` event on `out_splits` / `partial_sum_ptr`, or `0`).
- **(b), (c)** At every taken shuffle site `s`, `__triton_dist_site<s>_arg0` holds `0xFFFFFFFF`
  (`4294967295`) and `__triton_dist_site<s>_arg2` holds the exact uniform stride `2^k`.
- **(d)** Link (d) (lockstep arrival at every shuffle) is established by the per-lane invariant in
  `ScanIter.lean` (`phaseWarpStep` depends on `t / 32` only, and `horacle` is applied at that exact
  `(site, w * 32 + l, warpStep)` key) together with `visitNodes_warpPrefixArm` here, which shows
  every lane of warp `w` evaluates `valid_len > 0`, `warp_id == 0`, and all 5 nested
  `warp_prefix_sum_kernel` guards identically and queries the oracle at `(s + k, w * 32 + l, ws0 + k)`.
  `warpPrefix_lockstep_loopRun` is the separate model-level assembly lemma connecting `windowSumInt`
  to `WarpPrefix.LoopRun` (`warpStep exactShflUp allActive`).
- **(f)** Every shuffle operand, `partial_sum_ptr` value, and `res_ptr` entry stays in
  `FitsI32` whenever `Route.exclScan x cfg.nsplits < 2^31`, so A16 (`CudaShflUpWarpStepI32` /
  `CudaShflUpOracleStepI32`) is applied strictly within its `i32` scope.
- **Non-vacuity (`exactScanOracle`, `exactScanOracle_satisfies`)**: constructs an explicit
  computable `WarpPremiseOracle` realizing `ScanOraclePremiseI32` for every configuration. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanExec
section
open private evalAddr evalOp from VeriTile.Dist.Frontend.TritonDist.LanguageExtra
private theorem le_evalAddr_eq (ctx : VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Context α) (ptr : Lean.Syntax) (lane : Nat) :
    evalAddr ctx ptr lane = (ctx.evalAddr ptr lane).bind (fun addr =>
      (guard (VeriTile.Dist.AccessibleAt ctx.symmetric ctx.agent addr) : Option PUnit).bind fun _ => some addr) := rfl
private theorem le_evalOp_load (ctx : VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Context α) (lane : Nat) :
    evalOp ctx lane .load = some .load := rfl
private theorem le_evalOp_store (ctx : VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Context α) (lane : Nat) (v : Lean.Syntax) :
    evalOp ctx lane (.store v) = (ctx.evalValue v lane).map .store := rfl
end
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
open VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open scoped BigOperators

open private
  visitWork visitNodes visitNode visitSite visitIterations
  lowerSite lowerExtra lowerWarpPremise
  Prefix.run stepPrefixCode stepPrefixStmt iterationBindings intBindings
  singleton writeCode scalarResult intOrNatResult projectAccess seedInactive
  operandName CallSite.operandType readOperand operandValue operandAddress
  pointerAddr threadCoord CallSite.checkedReading reordered
  natReg intReg Advance Advance.more Advance.cut startsWith_iff_append
  from VeriTile.Dist.Frontend.TritonDist.Segments

theorem string_startsWith_self {s : String} (hs : s ≠ "") : s.startsWith s = Bool.true :=
  (startsWith_iff_append s s hs).mpr ⟨"", by simp⟩

theorem string_startsWith_append_left {a b c : String} (hc : c ≠ "")
    (h : a.startsWith c = Bool.true) : (a ++ b).startsWith c = Bool.true := by
  obtain ⟨t, rfl⟩ := (startsWith_iff_append a c hc).mp h
  exact (startsWith_iff_append _ c hc).mpr ⟨t ++ b, by simp [String.append_assoc]⟩

theorem string_startsWith_of_eq_append {s p t : String} (hp : p ≠ "") (h : s = p ++ t) :
    s.startsWith p = Bool.true :=
  (startsWith_iff_append s p hp).mpr ⟨t, h⟩

theorem string_not_startsWith_of_startsWith {s p q : String}
    (hp : p ≠ "") (hq : q ≠ "")
    (hdisj : ∀ a b, p ++ a ≠ q ++ b)
    (hsp : s.startsWith p = Bool.true) : ¬ s.startsWith q = Bool.true := by
  intro hsq
  obtain ⟨a, ha⟩ := (startsWith_iff_append s p hp).mp hsp
  obtain ⟨b, hb⟩ := (startsWith_iff_append s q hq).mp hsq
  exact hdisj a b (ha.symm.trans hb)

/-! ## Scan launch configuration and `LaunchArgs` -/

/-- A region name that resolves to global device memory (not CTA-local/shared/fragment/barrier/tmem). -/
def IsGlobalRegionName (r : RegionName) : Prop :=
  ∀ c t off, ViewName.address (.thread c 0 t) r off = ⟨.global c.rank, r, off⟩

/-- Configuration for executing the compiled V1 flat (`MAJOR_ALIGN <= 1`) output scan
across `numWarps * 32` lanes of one CTA (`0 < numWarps ≤ 32`). -/
structure ScanConfig where
  cta : Cta
  numRanks : Nat
  rankLt : cta.rank < numRanks
  pidLen : cta.pid.length = 1
  outs : RegionName
  loc : RegionName
  psum : RegionName
  outsGlobal : IsGlobalRegionName outs
  locGlobal : IsGlobalRegionName loc
  psumGlobal : IsGlobalRegionName psum
  disjoint_outs_psum : outs ≠ psum
  disjoint_outs_loc : outs ≠ loc
  disjoint_psum_loc : psum ≠ loc
  hasInputOff : Bool
  align : Nat
  alignLe : align ≤ 1
  numWarps : Nat
  warpsPos : 0 < numWarps
  warpsLe : numWarps ≤ 32
  M : Nat
  N : Nat
  storage : List (RegionName × SignalStorage)

namespace ScanConfig

def nsplits (cfg : ScanConfig) : Nat := cfg.N * cfg.M
def totalTiles (cfg : ScanConfig) : Nat := cdiv cfg.nsplits 32
def numIters (cfg : ScanConfig) : Nat := iters cfg.nsplits cfg.numWarps
def threadCount (cfg : ScanConfig) : Nat := cfg.numWarps * 32
def layout (cfg : ScanConfig) : ScanLayout := scanLayout cfg.hasInputOff

def outsAddr (cfg : ScanConfig) (j : Nat) : Addr := ⟨.global cfg.cta.rank, cfg.outs, j⟩
def psumAddr (cfg : ScanConfig) (k : Nat) : Addr := ⟨.global cfg.cta.rank, cfg.psum, k⟩
def locAddr (cfg : ScanConfig) (j : Nat) : Addr := ⟨.global cfg.cta.rank, cfg.loc, j⟩
def barCounter (cfg : ScanConfig) : Counter := .phase cfg.cta 0

theorem geometry (cfg : ScanConfig) : WarpGeometry cfg.threadCount :=
  ⟨Nat.mul_pos cfg.warpsPos (by decide), by simp [threadCount]⟩

def bodyNodes (cfg : ScanConfig) : List Node :=
  scanSpecLoopBody cfg.layout cfg.loc cfg.psum cfg.numWarps cfg.storage

def compiledNodes (cfg : ScanConfig) : List Node :=
  scanSpecNodes cfg.hasInputOff cfg.loc cfg.psum cfg.align cfg.numWarps cfg.storage

/-- Exact starting `Cursor` executing the compiled scan nodes under whole-SIMT CTA barrier
semantics (`wholeSimt = true`). -/
def startCursor (cfg : ScanConfig) : Cursor :=
  { work := [.code cfg.compiledNodes], wholeSimt := Bool.true }

/-- Per-lane `LaunchArgs` for thread `t < cfg.threadCount` under opt-in A16 `oracle`. -/
def laneArgs (cfg : ScanConfig) (oracle : WarpPremiseOracle) (t : Nat) : LaunchArgs where
  agent := .thread cfg.cta 0 t
  numRanks := cfg.numRanks
  symmetric := fun _ => Bool.true
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false
  threadCount := cfg.threadCount
  warpPremise := some oracle

/-- Build a `ScanConfig` directly from any V1 kernel parameters (all 15 `SourceDType`s). -/
def ofV1 (cta : Cta) (numRanks : Nat) (rankLt : cta.rank < numRanks) (pidLen : cta.pid.length = 1)
    (payloadType : SourceDType) (prof ins outs loc psum sig recv send : RegionName)
    (gOuts : IsGlobalRegionName outs) (gLoc : IsGlobalRegionName loc) (gPsum : IsGlobalRegionName psum)
    (d1 : outs ≠ psum) (d2 : outs ≠ loc) (d3 : psum ≠ loc)
    (align numWarps : Nat) (hAlign : align ≤ 1) (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32)
    (M N : Nat) (hasInputOff : Bool) : ScanConfig where
  cta := cta
  numRanks := numRanks
  rankLt := rankLt
  pidLen := pidLen
  outs := outs
  loc := loc
  psum := psum
  outsGlobal := gOuts
  locGlobal := gLoc
  psumGlobal := gPsum
  disjoint_outs_psum := d1
  disjoint_outs_loc := d2
  disjoint_psum_loc := d3
  hasInputOff := hasInputOff
  align := align
  alignLe := hAlign
  numWarps := numWarps
  warpsPos := hWpos
  warpsLe := hWle
  M := M
  N := N
  storage := v1SourceStorage payloadType prof ins outs loc psum sig recv send

/-- `ofV1.compiledNodes` is literally `v1CompiledScanNodes` extracted from
`Kernels.all_to_all_v_2d_kernel` for every `payloadType`, `rankInRow`, `stride`, `E`. -/
theorem ofV1_compiledNodes_eq (cta : Cta) (numRanks : Nat)
    (rankLt : cta.rank < numRanks) (pidLen : cta.pid.length = 1)
    (payloadType : SourceDType) (prof ins outs loc psum sig recv send : RegionName)
    (gOuts : IsGlobalRegionName outs) (gLoc : IsGlobalRegionName loc) (gPsum : IsGlobalRegionName psum)
    (d1 : outs ≠ psum) (d2 : outs ≠ loc) (d3 : psum ≠ loc)
    (stride E align numWarps : Nat) (hAlign : align ≤ 1) (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32)
    (M N : Nat) (rankInRow hasInputOff : Bool) :
    (ofV1 cta numRanks rankLt pidLen payloadType prof ins outs loc psum sig recv send
        gOuts gLoc gPsum d1 d2 d3 align numWarps hAlign hWpos hWle M N hasInputOff).compiledNodes =
      v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align numWarps rankInRow hasInputOff := by
  exact (v1CompiledScanNodes_eq payloadType prof ins outs loc psum sig recv send
    stride E align numWarps rankInRow hasInputOff).symm

end ScanConfig

/-! ## Dynamic `warpStep` schedule and strictly `i32`-scoped frontend oracle premise -/

/-- Number of taken shuffle stages `k ∈ {0..4}` in `warp_prefix_sum_kernel` for length `len`. -/
def warpPrefixStages (len : Nat) : Nat :=
  let b : Int := min ((len : Int) * 2) 32
  (if (1 : Int) < b then 1 else 0) +
  (if (2 : Int) < b then 1 else 0) +
  (if (4 : Int) < b then 1 else 0) +
  (if (8 : Int) < b then 1 else 0) +
  (if (16 : Int) < b then 1 else 0)

theorem warpPrefixStages_le_five (len : Nat) : warpPrefixStages len ≤ 5 := by
  unfold warpPrefixStages; dsimp only; split_ifs <;> omega

theorem warpPrefixStages_pos {len : Nat} (h : 0 < len) : 0 < warpPrefixStages len := by
  unfold warpPrefixStages
  have h1 : (1 : Int) < min ((len : Int) * 2) 32 := by omega
  simp only [h1, ↓reduceIte]
  omega

/-- Number of phase-1 shuffle stages executed by warp `w` in iteration `iter`. -/
def phase1Stages (nsplits numWarps w iter : Nat) : Nat :=
  let tileStart := (iter * numWarps + w) * 32
  if tileStart < nsplits then warpPrefixStages (min 32 (nsplits - tileStart)) else 0

/-- Number of phase-2 shuffle stages executed by warp `w` in iteration `iter`. -/
def phase2Stages (nsplits numWarps w iter : Nat) : Nat :=
  if w = 0 then warpPrefixStages (min numWarps (cdiv nsplits 32 - iter * numWarps)) else 0

/-- Exact `Cursor.warpStep` of every lane `l < 32` of warp `w` at entry to iteration `iter`
(starts at `1` after the prelude's `laneid()` at `warpStep = 0`). -/
def warpStepBeforeIter (nsplits numWarps w : Nat) : Nat → Nat
  | 0 => 1
  | iter + 1 =>
    warpStepBeforeIter nsplits numWarps w iter +
    phase1Stages nsplits numWarps w iter +
    phase2Stages nsplits numWarps w iter

/-- Exact `Cursor.warpStep` at phase-1 shuffle stage `k < 5` for warp `w` in iteration `iter`. -/
def phase1WarpStep (nsplits numWarps w iter k : Nat) : Nat :=
  warpStepBeforeIter nsplits numWarps w iter + k

/-- Exact `Cursor.warpStep` at phase-2 shuffle stage `k < 5` for warp `0` in iteration `iter`. -/
def phase2WarpStep (nsplits numWarps iter k : Nat) : Nat :=
  warpStepBeforeIter nsplits numWarps 0 iter + phase1Stages nsplits numWarps 0 iter + k

theorem warpStepBeforeIter_mono (nsplits numWarps w : Nat) :
    ∀ a b, a ≤ b → warpStepBeforeIter nsplits numWarps w a ≤ warpStepBeforeIter nsplits numWarps w b := by
  intro a b hab
  induction b, hab using Nat.le_induction with
  | base => exact le_refl _
  | succ b _ ih =>
    simp only [warpStepBeforeIter]
    omega

/-- Per-warp strictly `i32`-scoped frontend oracle premise at `(site, step)` with uniform
non-negative stride `delta : Nat` (A16 clauses 2 & 5). Equivalent to `CudaShflUpOracleStepI32`
specialized to warp `w`. -/
def CudaShflUpWarpStepI32 (w site step delta : Nat) (inp : Fin 32 → Int)
    (oracle : WarpPremiseOracle) : Prop :=
  (∀ l' : Fin 32, FitsI32 (inp l')) →
  ∀ l : Fin 32,
    oracle.shuffle .up site (w * 32 + l.val) step =
      if h : delta ≤ l.val then inp ⟨l.val - delta, by omega⟩ else inp l

theorem cudaShflUpWarpStepI32_of_oracleStep {numWarps site step delta : Nat}
    {inp : Nat → Int} {oracle : WarpPremiseOracle}
    (h : CudaShflUpOracleStepI32 numWarps site step delta inp oracle)
    {w : Nat} (hw : w < numWarps) :
    CudaShflUpWarpStepI32 w site step delta (fun l => inp (w * 32 + l.val)) oracle := by
  intro hfit l
  have hfit' : ∀ l', l' < 32 → FitsI32 (inp (w * 32 + l')) := fun l' hl' => hfit ⟨l', hl'⟩
  have heq := h w hw hfit' l.val l.isLt
  simpa using heq

/-- Complete frontend A16 oracle premise for executing the compiled V1 flat scan
(`hasInputOff`, `nsplits`, `numWarps`, input counts `x`):
- Clause 1 (`laneId`): `laneid()` at prelude site `sBase + 3`, `warpStep = 0` returns `t % 32`.
- Clause 2 & 5 (`phase1`, `phase2`): at every taken shuffle site and dynamic `warpStep` in
  both phases, `CudaShflUpWarpStepI32` holds strictly within `FitsI32` for the warp's actual
  stage-`k` operand vector. -/
structure ScanOraclePremiseI32 (hasInputOff : Bool) (nsplits numWarps : Nat)
    (x : Nat → Nat) (oracle : WarpPremiseOracle) : Prop where
  laneId : CudaLaneIdPremise (numWarps * 32) ((scanLayout hasInputOff).siteBase + 3) 0 oracle
  phase1 : ∀ iter < iters nsplits numWarps, ∀ w < numWarps,
    let tileStart := (iter * numWarps + w) * 32
    let validLen := min 32 (nsplits - tileStart)
    0 < validLen →
    ∀ k < 5, ((2 ^ k : Nat) : Int) < min ((validLen : Int) * 2) 32 →
      CudaShflUpWarpStepI32 w ((scanLayout hasInputOff).siteBase + 5 + k)
        (phase1WarpStep nsplits numWarps w iter k) (2 ^ k)
        (windowSumInt k (phase1InitVec nsplits x tileStart)) oracle
  phase2 : ∀ iter < iters nsplits numWarps,
    let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
    ∀ k < 5, ((2 ^ k : Nat) : Int) < min ((numTiles : Int) * 2) 32 →
      CudaShflUpWarpStepI32 0 ((scanLayout hasInputOff).siteBase + 13 + k)
        (phase2WarpStep nsplits numWarps iter k) (2 ^ k)
        (windowSumInt k (phase2InitVec nsplits numWarps iter x)) oracle

/-! ## Concrete computable witness oracle realizing `ScanOraclePremiseI32` -/

private theorem phase1WarpStep_inj {nsplits numWarps w i1 i2 k : Nat}
    (h1 : (i1 * numWarps + w) * 32 < nsplits) (h2 : (i2 * numWarps + w) * 32 < nsplits)
    (heq : phase1WarpStep nsplits numWarps w i1 k = phase1WarpStep nsplits numWarps w i2 k) :
    i1 = i2 := by
  have hlt : ∀ a b, a < b → (a * numWarps + w) * 32 < nsplits →
      warpStepBeforeIter nsplits numWarps w a < warpStepBeforeIter nsplits numWarps w b := by
    intro a b hab ha
    have hst : 0 < phase1Stages nsplits numWarps w a := by
      unfold phase1Stages
      rw [if_pos ha]
      exact warpPrefixStages_pos (by omega)
    have hle := warpStepBeforeIter_mono nsplits numWarps w (a + 1) b hab
    simp only [warpStepBeforeIter] at hle
    omega
  unfold phase1WarpStep at heq
  have hwb : warpStepBeforeIter nsplits numWarps w i1 = warpStepBeforeIter nsplits numWarps w i2 := by
    omega
  rcases Nat.lt_trichotomy i1 i2 with h | h | h
  · exact absurd hwb (Nat.ne_of_lt (hlt i1 i2 h h1))
  · exact h
  · exact absurd hwb.symm (Nat.ne_of_lt (hlt i2 i1 h h2))

private theorem phase2WarpStep_inj {nsplits numWarps i1 i2 k : Nat}
    (hWpos : 0 < numWarps)
    (h1 : i1 < iters nsplits numWarps) (h2 : i2 < iters nsplits numWarps)
    (heq : phase2WarpStep nsplits numWarps i1 k = phase2WarpStep nsplits numWarps i2 k) :
    i1 = i2 := by
  have hpos : ∀ a, a < iters nsplits numWarps → 0 < phase2Stages nsplits numWarps 0 a := by
    intro a ha
    unfold phase2Stages
    rw [if_pos rfl]
    apply warpPrefixStages_pos
    have hlt : a * numWarps < cdiv nsplits 32 := by
      unfold iters at ha
      have h1' : a + 1 ≤ (cdiv nsplits 32 + numWarps - 1) / numWarps := ha
      have hmul := (Nat.le_div_iff_mul_le hWpos).mp h1'
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    omega
  have hlt : ∀ a b, a < b → a < iters nsplits numWarps →
      warpStepBeforeIter nsplits numWarps 0 a + phase1Stages nsplits numWarps 0 a <
        warpStepBeforeIter nsplits numWarps 0 b + phase1Stages nsplits numWarps 0 b := by
    intro a b hab ha
    have hp := hpos a ha
    have hle := warpStepBeforeIter_mono nsplits numWarps 0 (a + 1) b hab
    simp only [warpStepBeforeIter] at hle
    omega
  unfold phase2WarpStep at heq
  rcases Nat.lt_trichotomy i1 i2 with h | h | h
  · exact absurd (by omega : warpStepBeforeIter nsplits numWarps 0 i1 + phase1Stages nsplits numWarps 0 i1 =
      warpStepBeforeIter nsplits numWarps 0 i2 + phase1Stages nsplits numWarps 0 i2)
      (Nat.ne_of_lt (hlt i1 i2 h h1))
  · exact h
  · exact absurd (by omega : warpStepBeforeIter nsplits numWarps 0 i2 + phase1Stages nsplits numWarps 0 i2 =
      warpStepBeforeIter nsplits numWarps 0 i1 + phase1Stages nsplits numWarps 0 i1)
      (Nat.ne_of_lt (hlt i2 i1 h h2))

/-- Concrete computable `WarpPremiseOracle` realizing `ScanOraclePremiseI32` for any
`(hasInputOff, nsplits, numWarps, x)`. Proves non-vacuity of the frontend A16 premises. -/
def exactScanOracle (hasInputOff : Bool) (nsplits numWarps : Nat) (x : Nat → Nat) :
    WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind site t step =>
    let sBase := (scanLayout hasInputOff).siteBase
    let w := t / 32
    let l : Fin 32 := ⟨t % 32, Nat.mod_lt t (by decide)⟩
    match kind with
    | .up =>
      if sBase + 5 ≤ site && site < sBase + 10 then
        let k := site - (sBase + 5)
        match (List.range (iters nsplits numWarps)).find? (fun iter =>
            decide ((iter * numWarps + w) * 32 < nsplits) &&
            decide (phase1WarpStep nsplits numWarps w iter k = step)) with
        | some iter =>
          exactShflUp (2 ^ k) (windowSumInt k (phase1InitVec nsplits x ((iter * numWarps + w) * 32))) l
        | none => 0
      else if sBase + 13 ≤ site && site < sBase + 18 && w == 0 then
        let k := site - (sBase + 13)
        match (List.range (iters nsplits numWarps)).find? (fun iter =>
            decide (phase2WarpStep nsplits numWarps iter k = step)) with
        | some iter =>
          exactShflUp (2 ^ k) (windowSumInt k (phase2InitVec nsplits numWarps iter x)) l
        | none => 0
      else 0
    | .index => 0

private theorem find?_unique {α : Type} {xs : List α} {p : α → Bool} {a : α}
    (hmem : a ∈ xs) (hp : p a = Bool.true)
    (huniq : ∀ b ∈ xs, p b = Bool.true → b = a) :
    xs.find? p = some a := by
  induction xs with
  | nil => simp at hmem
  | cons y ys ih =>
    simp only [List.find?]
    by_cases hy : p y = Bool.true
    · rw [hy]
      have hya : y = a := huniq y List.mem_cons_self hy
      subst hya; rfl
    · have hyf : p y = Bool.false := Bool.eq_false_iff.mpr hy
      rw [hyf]
      have hne : a ≠ y := fun h => by subst h; exact hy hp
      have ha' : a ∈ ys := (List.mem_cons.mp hmem).resolve_left hne
      exact ih ha' (fun b hb hpb => huniq b (List.mem_cons_of_mem _ hb) hpb)

/-- Non-vacuity witness: `exactScanOracle` satisfies `ScanOraclePremiseI32` for every
`hasInputOff`, `nsplits`, `0 < numWarps`, and split counts `x`. -/
theorem exactScanOracle_satisfies (hasInputOff : Bool) (nsplits numWarps : Nat)
    (hWpos : 0 < numWarps) (x : Nat → Nat) :
    ScanOraclePremiseI32 hasInputOff nsplits numWarps x
      (exactScanOracle hasInputOff nsplits numWarps x) where
  laneId := fun _ _ => rfl
  phase1 := by
    intro iter hiter w hw tileStart validLen hvlPos k hk5 hkb _ l
    have htsLt : tileStart < nsplits := by omega
    have hwEq : (w * 32 + l.val) / 32 = w := by have := l.isLt; omega
    have hlEq : (w * 32 + l.val) % 32 = l.val := by
      have := l.isLt; omega
    have hsiteRange : ((scanLayout hasInputOff).siteBase + 5 ≤ (scanLayout hasInputOff).siteBase + 5 + k &&
        (scanLayout hasInputOff).siteBase + 5 + k < (scanLayout hasInputOff).siteBase + 10) = Bool.true := by
      simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
    have hkSub : (scanLayout hasInputOff).siteBase + 5 + k - ((scanLayout hasInputOff).siteBase + 5) = k := by omega
    have hfind : (List.range (iters nsplits numWarps)).find? (fun it =>
        decide ((it * numWarps + w) * 32 < nsplits) &&
        decide (phase1WarpStep nsplits numWarps w it k = phase1WarpStep nsplits numWarps w iter k)) = some iter := by
      apply find?_unique (List.mem_range.mpr hiter)
      · simp [htsLt, tileStart]
      · intro b _ hb
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hb
        exact phase1WarpStep_inj hb.1 htsLt hb.2
    simp only [exactScanOracle, hwEq, hsiteRange, ↓reduceIte, hkSub, hfind, exactShflUp, tileStart]
    simp only [hlEq]
  phase2 := by
    intro iter hiter numTiles k hk5 hkb _ l
    have hwEq : (0 * 32 + l.val) / 32 = 0 := by have := l.isLt; omega
    have hlEq : (0 * 32 + l.val) % 32 = l.val := by have := l.isLt; omega
    have hnotP1 : ((scanLayout hasInputOff).siteBase + 5 ≤ (scanLayout hasInputOff).siteBase + 13 + k &&
        (scanLayout hasInputOff).siteBase + 13 + k < (scanLayout hasInputOff).siteBase + 10) = Bool.false := by
      simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]; right; omega
    have hP2 : (((scanLayout hasInputOff).siteBase + 13 ≤ (scanLayout hasInputOff).siteBase + 13 + k &&
        (scanLayout hasInputOff).siteBase + 13 + k < (scanLayout hasInputOff).siteBase + 18) &&
        (0 == 0)) = Bool.true := by
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_self_eq_true, and_true]; omega
    have hkSub : (scanLayout hasInputOff).siteBase + 13 + k - ((scanLayout hasInputOff).siteBase + 13) = k := by omega
    have hfind : (List.range (iters nsplits numWarps)).find? (fun it =>
        decide (phase2WarpStep nsplits numWarps it k = phase2WarpStep nsplits numWarps iter k)) = some iter := by
      apply find?_unique (List.mem_range.mpr hiter)
      · simp
      · intro b hb hpb
        simp only [decide_eq_true_eq] at hpb
        exact phase2WarpStep_inj hWpos (List.mem_range.mp hb) hiter hpb
    simp only [exactScanOracle, hwEq, hnotP1, hP2, Bool.false_eq_true, ↓reduceIte, hkSub, hfind, exactShflUp]
    simp only [hlEq]

/-! ## Pure expression and `Prefix.run` evaluation lemmas -/

theorem evalOp_cast0Int32Op (s : BlockState) :
    evalOp cast0Int32Op s = some (Tile.scalar (0 : Int)) := by
  simp [cast0Int32Op, evalOp, Tile.bop, Tile.cop, Tile.select,
    NumericDType.add, NumericDType.sub, NumericDType.mul, -Tile.scalar_eta, Tile.scalar]

theorem evalOp_cdivIntOp {a : Op .int []} {s : BlockState} {n d : Nat}
    (ha : evalOp a s = some (Tile.scalar (n : Int))) (hd : 0 < d) :
    evalOp (cdivIntOp a d) s = some (Tile.scalar (cdiv n d : Int)) := by
  simp [cdivIntOp, evalOp, ha, Tile.bop, Tile.cop, Tile.select, ComparableDType.ne,
    TileShape.allIndices, Broadcast.leftIndex, Broadcast.rightIndex, hd.ne',
    NumericDType.add, NumericDType.sub, IntegralDType.floorDiv,
    -Tile.scalar_eta, Tile.scalar]
  have hnonneg : ¬ ((n : Int) + ((d : Int) - 1) < 0) := by omega
  have h1 : (n : Int) + ((d : Int) - 1) = ((n + d - 1 : Nat) : Int) := by omega
  funext _
  simp [hnonneg, h1, cdiv]

theorem evalOp_minIntOp {a b : Op .int []} {s : BlockState} {va vb : Int}
    (ha : evalOp a s = some (Tile.scalar va)) (hb : evalOp b s = some (Tile.scalar vb)) :
    evalOp (minIntOp a b) s = some (Tile.scalar (min va vb)) := by
  simp [minIntOp, evalOp, ha, hb, Tile.bop, Tile.cop, Tile.select, -Tile.scalar_eta, Tile.scalar]
  funext _
  by_cases h : va < vb
  · simp [h, min_eq_left (le_of_lt h)]
  · simp [h, min_eq_right (le_of_not_gt h)]

theorem evalOp_guardOp {len ctr : RegName} {s : BlockState} {vl vc : Int}
    (hlen : s.regs .int [] len = some (Tile.scalar vl))
    (hctr : s.regs .int [] ctr = some (Tile.scalar vc)) :
    evalOp (guardOp len ctr) s = some (Tile.scalar (decide (vc < min (vl * 2) 32))) := by
  simp [guardOp, evalOp, hlen, hctr, Tile.bop, Tile.cop, Tile.select,
    NumericDType.mul, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar]
  funext _
  by_cases h : vl * 2 < 32
  · by_cases h1 : vc < vl * 2 <;> by_cases h2 : vc < 32 <;> simp [h, h1, h2] <;> omega
  · by_cases h1 : vc < vl * 2 <;> by_cases h2 : vc < 32 <;> simp [h, h1, h2] <;> omega

theorem stepPrefixCode_assign {d sh} {r : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {v : Tile d sh} (he : evalOp e s = some v) :
    stepPrefixCode (.assign d sh r e :: rest) s = stepPrefixCode rest (s.setReg r d sh v) := by
  simp [stepPrefixCode, stepPrefixStmt, he]

theorem stepPrefixCode_ifThen_assign {c : Op .bool []} {d sh} {r : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {b : Bool} (hc : evalOp c s = some (Tile.scalar b)) :
    stepPrefixCode (.ifThen c [.assign d sh r e] :: rest) s =
      if b then
        match evalOp e s with
        | some v => stepPrefixCode rest (s.setReg r d sh v)
        | none => none
      else stepPrefixCode rest s := by
  simp only [stepPrefixCode, stepPrefixStmt, stepStmt, hc, Bind.bind, Option.bind_some]
  by_cases hb : b = Bool.true
  · subst hb
    simp [Tile.scalar, -Tile.scalar_eta, stepStmts, stepStmt]
    cases evalOp e s <;> rfl
  · have hbf : b = Bool.false := Bool.eq_false_iff.mpr hb
    subst hbf; simp [Tile.scalar, -Tile.scalar_eta]

theorem prefixRun_eq {ev : Prefix} {ss : List Stmt} {s' : BlockState}
    (hno : noAtomicStmts ss = Bool.true) (hstep : stepPrefixCode ss ev.state = some s') :
    Prefix.run ev ss = some ⟨s', ev.code ++ ss⟩ := by
  simp [Prefix.run, hno, hstep]

/-! ## Lowering lemmas for the 7 compiled site kinds in the scan -/

theorem lowerSite_simtParam {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} (ht : t < cfg.threadCount) {pc : Cursor} (hws : pc.wholeSimt = Bool.true)
    {state : BlockState} {id : Nat} {width : Bool} {st : List (RegionName × SignalStorage)} :
    lowerSite (cfg.laneArgs oracle t) pc state
      { id := id, call := .simtParam width, operands := [],
        dest := some ⟨siteReg id "_result", .nat, []⟩, waitSource := none,
        operandTypes := [], sourceStorage := st } =
      some (pc, [writeCode (.assign .nat [] (siteReg id "_result")
        (.constNat (if width then cfg.threadCount else t)))]) := by
  simp [lowerSite, ScanConfig.laneArgs, hws, scalarResult]

theorem lowerSite_tidX {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {pc : Cursor} {state : BlockState} {id : Nat} {st : List (RegionName × SignalStorage)} :
    lowerSite (cfg.laneArgs oracle t) pc state
      { id := id, call := .extra (.tid .x), operands := [],
        dest := some ⟨siteReg id "_result", .nat, []⟩, waitSource := none,
        operandTypes := [], sourceStorage := st } =
      some (pc, [writeCode (.assign .nat [] (siteReg id "_result") (.constNat t))]) := by
  simp [lowerSite, lowerExtra, ScanConfig.laneArgs, LanguageExtra.Call.lower, threadCoord, scalarResult]

theorem lowerSite_laneid {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} (ht : t < cfg.threadCount) {pc : Cursor} {state : BlockState} {id : Nat}
    {st : List (RegionName × SignalStorage)} :
    lowerSite (cfg.laneArgs oracle t) pc state
      { id := id, call := .extra .laneid, operands := [],
        dest := some ⟨siteReg id "_result", .nat, []⟩, waitSource := none,
        operandTypes := [], sourceStorage := st } =
      some ({ pc with warpStep := pc.warpStep + 1 },
        [writeCode (.assign .nat [] (siteReg id "_result")
          (.constNat (oracle.laneId id t pc.warpStep)))]) := by
  have hgeom := cfg.geometry
  have hg : (0 < cfg.threadCount ∧ cfg.threadCount % 32 = 0) ∧ t < cfg.threadCount :=
    ⟨⟨hgeom.1, hgeom.2⟩, ht⟩
  have hnn : ¬ ((oracle.laneId id t pc.warpStep : Int) < 0) := Int.not_lt.mpr (Int.natCast_nonneg _)
  simp [lowerSite, lowerExtra, lowerWarpPremise, ScanConfig.laneArgs,
    LanguageExtra.Call.lower, hg, hnn, intOrNatResult]

theorem operandName_mkArgSyntax (name : String) :
    operandName (mkArgSyntax name) = some name := rfl

theorem lowerSite_shflUp {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} (ht : t < cfg.threadCount) {pc : Cursor} {state : BlockState}
    {id : Nat} {st : List (RegionName × SignalStorage)}
    {m : Tile .int []} {v str : Tile .int []}
    (hm : state.regs .int [] (siteReg id "_arg0") = some m)
    (hv : state.regs .int [] (siteReg id "_arg1") = some v)
    (hstr : state.regs .int [] (siteReg id "_arg2") = some str) :
    lowerSite (cfg.laneArgs oracle t) pc state (mkShflUpSite id st) =
      some ({ pc with warpStep := pc.warpStep + 1 },
        [writeCode (.assign .int [] (siteReg id "_result")
          (.constInt (oracle.shuffle .up id t pc.warpStep)))]) := by
  have hgeom := cfg.geometry
  have hg : (0 < cfg.threadCount ∧ cfg.threadCount % 32 = 0) ∧ t < cfg.threadCount :=
    ⟨⟨hgeom.1, hgeom.2⟩, ht⟩
  have hne01 : siteReg id "_arg0" ≠ siteReg id "_arg1" := by simp [siteReg]
  have hne02 : siteReg id "_arg0" ≠ siteReg id "_arg2" := by simp [siteReg]
  have hne12 : siteReg id "_arg1" ≠ siteReg id "_arg2" := by simp [siteReg]
  simp [lowerSite, lowerExtra, mkShflUpSite, ScanConfig.laneArgs, LanguageExtra.Call.lower,
    operandValue, CallSite.operandType, operandName_mkArgSyntax,
    hne01, hne02, hne12, Ne.symm hne01, Ne.symm hne02, Ne.symm hne12, readOperand, hm, hv, hstr,
    TileShape.allIndices, discard, Functor.mapConst, Option.map, lowerWarpPremise, hg, intOrNatResult]

theorem accessibleAt_global_symmAll {a : Agent} {r : RegionName} {off : Nat} :
    AccessibleAt (fun _ => Bool.true) a (ViewName.address a r off) := by
  unfold AccessibleAt
  constructor
  · exact (ViewName.visible_iff_accessible a (ViewName.address a r off)).mp
      (ViewName.visible_address a r off)
  · cases hsp : (ViewName.address a r off).space <;> simp

/-- Exact `SiteGroup` emitted by `mkLoadSite id` for `addr = ⟨.global cfg.cta.rank, reg, off⟩`. -/
def loadSiteGroup (id : Nat) (addr : Addr) : SiteGroup :=
  { head := .mk (.access .load addr (.atomic .gpu .relaxed)) none
    tail := []
    readLane := some ⟨⟨siteReg id "_result", .int, []⟩, 0, Bool.true, none⟩ }

/-- Exact `SiteGroup` emitted by `mkStoreSite id` for `addr` and integer value `v`. -/
def storeSiteGroup (id : Nat) (addr : Addr) (v : Int) : SiteGroup :=
  { head := .mk (.access .store addr (.atomic .gpu .relaxed)) (some (.of .int v))
    tail := []
    readLane := none }

/-- Exact barrier arrival `SiteGroup` emitted by `mkSyncSite`. -/
def syncArrGroup (cfg : ScanConfig) : SiteGroup :=
  { head := .mk (.bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩) none
    tail := []
    readLane := none }

/-- Exact barrier wait `SiteGroup` emitted by `mkSyncSite` at phase `p`. -/
def syncWaitGroup (cfg : ScanConfig) (p : Nat) : SiteGroup :=
  { head := .mk (.wait cfg.barCounter .ge (p * cfg.threadCount) (.atomic .cta .acquire)) none
    tail := []
    readLane := none }

theorem lowerSite_load {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {pc : Cursor} {state : BlockState} {id : Nat}
    {st : List (RegionName × SignalStorage)} {r : RegionName} {off : Nat}
    (hptr : state.regs .ptr [] (siteReg id "_arg0") = some (Tile.scalar (r, off))) :
    lowerSite (cfg.laneArgs oracle t) pc state (mkLoadSite id st) =
      some (pc, [.emit (loadSiteGroup id (ViewName.address (.thread cfg.cta 0 t) r off))]) := by
  have hacc : AccessibleAt (fun _ => Bool.true) (.thread cfg.cta 0 t)
      (ViewName.address (.thread cfg.cta 0 t) r off) := accessibleAt_global_symmAll
  simp [lowerSite, lowerExtra, mkLoadSite, ScanConfig.laneArgs, LanguageExtra.Call.lower,
    CallSite.operandType, operandName_mkArgSyntax, TileShape.allIndices,
    le_evalAddr_eq, le_evalOp_load, operandAddress, operandValue, readOperand, hptr, pointerAddr,
    MemCell.readAs, MemCell.of, -Tile.scalar_eta, Tile.scalar, hacc, bindingHasActiveLane,
    reordered, List.finRange, projectAccess, CallSite.checkedReading, loadSiteGroup, seedInactive]

theorem lowerSite_store {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {pc : Cursor} {state : BlockState} {id : Nat}
    {st : List (RegionName × SignalStorage)} {r : RegionName} {off : Nat} {v : Int}
    (hptr : state.regs .ptr [] (siteReg id "_arg0") = some (Tile.scalar (r, off)))
    (hval : state.regs .int [] (siteReg id "_arg1") = some (Tile.scalar v)) :
    lowerSite (cfg.laneArgs oracle t) pc state (mkStoreSite id st) =
      some (pc, [.emit (storeSiteGroup id (ViewName.address (.thread cfg.cta 0 t) r off) v)]) := by
  have hacc : AccessibleAt (fun _ => Bool.true) (.thread cfg.cta 0 t)
      (ViewName.address (.thread cfg.cta 0 t) r off) := accessibleAt_global_symmAll
  have hne01 : siteReg id "_arg0" ≠ siteReg id "_arg1" := by simp [siteReg]
  simp [lowerSite, lowerExtra, mkStoreSite, ScanConfig.laneArgs, LanguageExtra.Call.lower,
    CallSite.operandType, operandName_mkArgSyntax, hne01, Ne.symm hne01, TileShape.allIndices,
    le_evalAddr_eq, le_evalOp_store, operandAddress, operandValue, readOperand, hptr, hval, pointerAddr,
    MemCell.readAs, MemCell.of, -Tile.scalar_eta, Tile.scalar, hacc, bindingHasActiveLane,
    reordered, List.finRange, projectAccess, CallSite.checkedReading, storeSiteGroup, seedInactive]

theorem lowerSite_sync {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} (ht : t < cfg.threadCount) {pc : Cursor} (hws : pc.wholeSimt = Bool.true)
    {state : BlockState} {id : Nat} {st : List (RegionName × SignalStorage)} :
    lowerSite (cfg.laneArgs oracle t) pc state (mkSyncSite id st) =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [.emit (syncArrGroup cfg), .emit (syncWaitGroup cfg (pc.ctaPhase + 1))]) := by
  have hpos : (pc.ctaPhase + 1 > 0 ∧ t < cfg.threadCount) := ⟨Nat.succ_pos _, ht⟩
  simp [lowerSite, lowerExtra, mkSyncSite, ScanConfig.laneArgs, hws,
    LanguageExtra.Call.lower, LanguageExtra.Barrier.events, hpos,
    syncArrGroup, syncWaitGroup, ScanConfig.barCounter]
  exact ⟨rfl, rfl⟩

/-! ## Compiled 5-guard `warp_prefix_sum_kernel` execution (A16 links (a), (b), (c), (d), (f)) -/

/-- Exact stage-by-stage execution of `warpPrefixArmNodes` directly through `visitNodes`:
at every taken stage `k < 5`, the compiled statements load `arg0 = 0xFFFFFFFF` (link (c)),
`arg1 = windowSumInt k init l` (link (a)), and `arg2 = 2^k` (link (b)); `lowerWarpPremise`
queries `oracle.shuffle .up (s + k) (w * 32 + l) (ws0 + k)` (link (d)); `FitsI32` holds
for all 32 lanes (link (f)); and on exit `v` holds `windowSumInt (warpPrefixStages lenVal) init l`
with `pc.warpStep = ws0 + warpPrefixStages lenVal`, preserving all registers outside the
helper/site/condition names. -/
theorem visitNodes_warpPrefixArm
    {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {w : Nat} (hw : w < cfg.numWarps) {l : Fin 32}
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
    {lenVal : Nat} (hlenLe : lenVal ≤ 32)
    {init : WarpVec Int} (hnn : ∀ j : Fin 32, 0 ≤ init j)
    (htot : warpTotalInt init < (2 ^ 31 : Int))
    {ws0 : Nat}
    (horacle : ∀ j < 5, ((2 ^ j : Nat) : Int) < min ((lenVal : Int) * 2) 32 →
      CudaShflUpWarpStepI32 w (sBase + j) (ws0 + j) (2 ^ j) (windowSumInt j init) oracle)
    {ev : Prefix} {pc : Cursor}
    (hv : ev.state.regs .int [] v = some (Tile.scalar (windowSumInt 0 init l)))
    (hlane : ev.state.regs .nat [] lane = some (Tile.scalar l.val))
    (hlen : ev.state.regs .int [] len = some (Tile.scalar (lenVal : Int)))
    (hctr : ev.state.regs .int [] ctr = some (Tile.scalar (1 : Int)))
    (hws : pc.warpStep = ws0)
    (hguard0 : (1 : Int) < min ((lenVal : Int) * 2) 32) :
    ∃ ev' : Prefix,
      visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
        (warpPrefixArmNodes cfg.storage v lane len ctr res cond
          [sBase, sBase + 1, sBase + 2, sBase + 3, sBase + 4]) ev pc =
        some (Advance.more ev' { pc with warpStep := ws0 + warpPrefixStages lenVal }) ∧
      ev'.state.regs .int [] v = some (Tile.scalar (windowSumInt (warpPrefixStages lenVal) init l)) ∧
      (∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res →
        (∀ j < 5, ∀ suf, r ≠ siteReg (sBase + j) suf) →
        (¬ r.startsWith cond) →
        ev'.state.regs d sh r = ev.state.regs d sh r) := by
  have ht : w * 32 + l.val < cfg.threadCount := by
    unfold ScanConfig.threadCount; have := l.isLt; omega
  -- Helper: execute ONE stage `k < 5` (assign arg0/1/2, shflUp site, update v and ctr)
  have oneStage : ∀ (k : Nat) (hk : k < 5) (hkb : ((2 ^ k : Nat) : Int) < min ((lenVal : Int) * 2) 32)
      (evk : Prefix) (pck : Cursor),
      evk.state.regs .int [] v = some (Tile.scalar (windowSumInt k init l)) →
      evk.state.regs .nat [] lane = some (Tile.scalar l.val) →
      evk.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) →
      evk.state.regs .int [] ctr = some (Tile.scalar ((2 ^ k : Nat) : Int)) →
      pck.warpStep = ws0 + k →
      ∃ ev1 : Prefix,
        let s := sBase + k
        let preStmts : List Stmt :=
          [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
           .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
           .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]
        let stepStmts : List Stmt :=
          [.assign .int [] res (.ref .int [] (siteReg s "_result")),
           .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
             [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
           .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]
        -- Check that arg0, arg1, arg2 hold exact A16 links (c), (a), (b) right before shflUp!
        (∃ evPre : Prefix,
          Prefix.run evk preStmts = some evPre ∧
          evPre.state.regs .int [] (siteReg s "_arg0") = some (Tile.scalar (4294967295 : Int)) ∧
          evPre.state.regs .int [] (siteReg s "_arg1") = some (Tile.scalar (windowSumInt k init l)) ∧
          evPre.state.regs .int [] (siteReg s "_arg2") = some (Tile.scalar ((2 ^ k : Nat) : Int)) ∧
          visitNode (cfg.laneArgs oracle (w * 32 + l.val)) (.site (mkShflUpSite s cfg.storage)) evPre pck =
            some (Advance.more ⟨evPre.state.setReg (siteReg s "_result") .int []
              (Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k))),
              evPre.code ++ [.assign .int [] (siteReg s "_result")
                (.constInt (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))]⟩
              { pck with warpStep := ws0 + (k + 1) })) ∧
        visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
          [.code preStmts, .site (mkShflUpSite s cfg.storage), .code stepStmts] evk pck =
            some (Advance.more ev1 { pck with warpStep := ws0 + (k + 1) }) ∧
        ev1.state.regs .int [] v = some (Tile.scalar (windowSumInt (k + 1) init l)) ∧
        ev1.state.regs .nat [] lane = some (Tile.scalar l.val) ∧
        ev1.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) ∧
        ev1.state.regs .int [] ctr = some (Tile.scalar ((2 ^ (k + 1) : Nat) : Int)) ∧
        (∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res →
          (∀ suf, r ≠ siteReg s suf) →
          ev1.state.regs d sh r = evk.state.regs d sh r) := by
    intro k hk hkb evk pck hvk hlanek hlenk hctrk hwsk
    set s := sBase + k
    have hfr := hfresh k hk
    have hne_a0_v : siteReg s "_arg0" ≠ v := (hfr "_arg0").1
    have hne_a0_ctr : siteReg s "_arg0" ≠ ctr := (hfr "_arg0").2.2.2.1
    have hne_a1_ctr : siteReg s "_arg1" ≠ ctr := (hfr "_arg1").2.2.2.1
    have hne_a0_a1 : siteReg s "_arg0" ≠ siteReg s "_arg1" := by simp [siteReg]
    have hne_a0_a2 : siteReg s "_arg0" ≠ siteReg s "_arg2" := by simp [siteReg]
    have hne_a1_a2 : siteReg s "_arg1" ≠ siteReg s "_arg2" := by simp [siteReg]
    have hne_res_v : siteReg s "_result" ≠ v := (hfr "_result").1
    have hne_res_lane : siteReg s "_result" ≠ lane := (hfr "_result").2.1
    have hne_res_len : siteReg s "_result" ≠ len := (hfr "_result").2.2.1
    have hne_res_ctr : siteReg s "_result" ≠ ctr := (hfr "_result").2.2.2.1
    -- Pre-statements state
    let s1 := evk.state.setReg (siteReg s "_arg0") .int [] (Tile.scalar (4294967295 : Int))
    let s2 := s1.setReg (siteReg s "_arg1") .int [] (Tile.scalar (windowSumInt k init l))
    let s3 := s2.setReg (siteReg s "_arg2") .int [] (Tile.scalar ((2 ^ k : Nat) : Int))
    have hrunPre : Prefix.run evk
        [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
         .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
         .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)] =
        some ⟨s3, evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
          .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
          .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]⟩ := by
      apply prefixRun_eq (by rfl)
      rw [stepPrefixCode_assign (v := Tile.scalar (4294967295 : Int)) (by simp [evalOp])]
      rw [stepPrefixCode_assign (v := Tile.scalar (windowSumInt k init l)) (by simp [BlockState.setReg, hne_a0_v.symm, hvk])]
      rw [stepPrefixCode_assign (v := Tile.scalar ((2 ^ k : Nat) : Int)) (by simp [BlockState.setReg, hne_a1_ctr.symm, hne_a0_ctr.symm, hctrk])]
      rfl
    have ha0 : s3.regs .int [] (siteReg s "_arg0") = some (Tile.scalar (4294967295 : Int)) := by
      simp [s3, s2, s1, BlockState.setReg, hne_a0_a2, hne_a0_a1]
    have ha1 : s3.regs .int [] (siteReg s "_arg1") = some (Tile.scalar (windowSumInt k init l)) := by
      simp [s3, s2, BlockState.setReg, hne_a1_a2]
    have ha2 : s3.regs .int [] (siteReg s "_arg2") = some (Tile.scalar ((2 ^ k : Nat) : Int)) := by
      simp [s3, BlockState.setReg]
    -- Shuffle site lowering
    have hshflVal : oracle.shuffle .up s (w * 32 + l.val) (ws0 + k) =
        if h : 2 ^ k ≤ l.val then windowSumInt k init ⟨l.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le _ _) l.isLt⟩ else windowSumInt k init l :=
      horacle k hk hkb (fun l' => (windowSumInt_fits_i32 init hnn htot k l').2.2) l
    have hsiteNode :
        visitNode (cfg.laneArgs oracle (w * 32 + l.val)) (.site (mkShflUpSite s cfg.storage))
          ⟨s3, evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
            .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
            .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]⟩ pck =
          some (Advance.more ⟨s3.setReg (siteReg s "_result") .int []
            (Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k))),
            (evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
              .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
              .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]) ++
            [.assign .int [] (siteReg s "_result")
              (.constInt (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))]⟩
            { pck with warpStep := ws0 + (k + 1) }) := by
      have hrunRes : Prefix.run ⟨s3, evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
          .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
          .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]⟩
          [.assign .int [] (siteReg s "_result")
            (.constInt (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))] =
        some ⟨s3.setReg (siteReg s "_result") .int []
          (Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k))),
          (evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
            .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
            .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]) ++
          [.assign .int [] (siteReg s "_result")
            (.constInt (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))]⟩ := by
        apply prefixRun_eq (by rfl)
        rw [stepPrefixCode_assign (v := Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k))) (by simp [evalOp])]
        rfl
      simp [visitNode, lowerSite_shflUp ht ha0 ha1 ha2, hwsk, Nat.add_assoc,
        visitSite, writeCode, visitNodes, hrunRes]
    -- Step statements after shuffle
    let s4 := s3.setReg (siteReg s "_result") .int []
      (Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))
    let s5 := s4.setReg res .int []
      (Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))
    have hs5_lane : s5.regs .nat [] lane = some (Tile.scalar l.val) := by
      simp [s, s5, s4, s3, s2, s1, BlockState.setReg, hdisj.2.2.2.2.2.2.1,
        (hfr "_result").2.1.symm, (hfr "_arg2").2.1.symm, (hfr "_arg1").2.1.symm, (hfr "_arg0").2.1.symm, hlanek]
    have hs5_ctr : s5.regs .int [] ctr = some (Tile.scalar ((2 ^ k : Nat) : Int)) := by
      simp [s, s5, s4, s3, s2, s1, BlockState.setReg, hdisj.2.2.2.2.2.2.2.2.2,
        (hfr "_result").2.2.2.1.symm, (hfr "_arg2").2.2.2.1.symm, (hfr "_arg1").2.2.2.1.symm, (hfr "_arg0").2.2.2.1.symm, hctrk]
    have hs5_v : s5.regs .int [] v = some (Tile.scalar (windowSumInt k init l)) := by
      simp [s, s5, s4, s3, s2, s1, BlockState.setReg, hdisj.2.2.2.1,
        (hfr "_result").1.symm, (hfr "_arg2").1.symm, (hfr "_arg1").1.symm, (hfr "_arg0").1.symm, hvk]
    have hs5_res : s5.regs .int [] res = some (Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k))) := by
      simp [s5, BlockState.setReg]
    let s6 := if 2 ^ k ≤ l.val then
        s5.setReg v .int [] (Tile.scalar (windowSumInt k init l + oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))
      else s5
    let s7 := s6.setReg ctr .int [] (Tile.scalar (((2 ^ k : Nat) : Int) * 2))
    have hpowInt : (((2 ^ k : Nat) : Int) * 2) = ((2 ^ (k + 1) : Nat) : Int) := by
      rw [pow_succ]; push_cast; rfl
    have hrunStep : stepPrefixCode
        [.assign .int [] res (.ref .int [] (siteReg s "_result")),
         .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
           [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
         .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] s4 = some s7 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))
        (by simp [s4, evalOp, BlockState.setReg])]
      have hge : evalOp (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr)) s5 =
          some (Tile.scalar (decide (2 ^ k ≤ l.val))) := by
        simp [evalOp, hs5_lane, hs5_ctr, Tile.cop, ComparableDType.ge, -Tile.scalar_eta, Tile.scalar]
        funext _; simp only [decide_eq_decide]; exact Int.ofNat_le
      rw [stepPrefixCode_ifThen_assign hge]
      by_cases hle : 2 ^ k ≤ l.val
      · simp only [hle, decide_true, ↓reduceIte]
        have hadd : evalOp (.add .int .nil (.ref .int [] v) (.ref .int [] res)) s5 =
            some (Tile.scalar (windowSumInt k init l + oracle.shuffle .up s (w * 32 + l.val) (ws0 + k))) := by
          simp [evalOp, hs5_v, hs5_res, Tile.bop, NumericDType.add, -Tile.scalar_eta, Tile.scalar]
        rw [hadd]; dsimp only
        rw [stepPrefixCode_assign (v := Tile.scalar (((2 ^ k : Nat) : Int) * 2)) (by
          simp [evalOp, BlockState.setReg, hdisj.2.2.1.symm, hs5_ctr, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar])]
        simp [s7, s6, hle, stepPrefixCode]
      · simp only [hle, decide_false, ↓reduceIte]
        rw [stepPrefixCode_assign (v := Tile.scalar (((2 ^ k : Nat) : Int) * 2)) (by
          simp [evalOp, hs5_ctr, Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar])]
        simp [s7, s6, hle, stepPrefixCode]
    let ev7 : Prefix := ⟨s7,
      (evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
        .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
        .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)] ++
        [.assign .int [] (siteReg s "_result") (.constInt (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))]) ++
      [.assign .int [] res (.ref .int [] (siteReg s "_result")),
       .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
         [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
       .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]⟩
    let ev3 : Prefix := ⟨s3, evk.code ++ [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
        .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
        .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)]⟩
    let ev4 : Prefix := ⟨s4, ev3.code ++
        [.assign .int [] (siteReg s "_result") (.constInt (oracle.shuffle .up s (w * 32 + l.val) (ws0 + k)))]⟩
    refine ⟨ev7, ⟨_, hrunPre, ha0, ha1, ha2, hsiteNode⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · have h1 : visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
          [.code [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
                  .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
                  .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)],
           .site (mkShflUpSite s cfg.storage),
           .code [.assign .int [] res (.ref .int [] (siteReg s "_result")),
                  .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                    [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                  .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]] evk pck =
          visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
            [.site (mkShflUpSite s cfg.storage),
             .code [.assign .int [] res (.ref .int [] (siteReg s "_result")),
                    .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                      [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                    .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]] ev3 pck := by
        simp [visitNodes, visitNode, hrunPre, ev3]
      rw [h1]
      have h2 : visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
          [.site (mkShflUpSite s cfg.storage),
           .code [.assign .int [] res (.ref .int [] (siteReg s "_result")),
                  .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                    [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                  .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]] ev3 pck =
          visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
            [.code [.assign .int [] res (.ref .int [] (siteReg s "_result")),
                    .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                      [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                    .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]] ev4
            { pck with warpStep := ws0 + (k + 1) } := by
        simp only [visitNodes, ev3, ev4, s4]
        rw [hsiteNode]; rfl
      rw [h2]
      have hrun7 : Prefix.run ev4
          [.assign .int [] res (.ref .int [] (siteReg s "_result")),
           .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
             [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
           .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] = some ev7 := by
        simpa [ev4, ev3, ev7, List.append_assoc] using prefixRun_eq (ev := ev4) (by rfl) hrunStep
      simp [visitNodes, visitNode, hrun7]
    · simp only [ev7, s7, BlockState.setReg, hdisj.2.2.1]
      rw [windowSumInt_succ k init l]
      by_cases hle : 2 ^ k ≤ l.val
      · simp [s6, hle, hshflVal, BlockState.setReg]
      · simp [s6, hle, hs5_v]
    · simp only [ev7, s7, BlockState.setReg, hdisj.2.2.2.2.2.1]
      by_cases hle : 2 ^ k ≤ l.val <;> simp [s6, hle, BlockState.setReg, hdisj.1.symm, hs5_lane]
    · simp only [ev7, s7, BlockState.setReg, hdisj.2.2.2.2.2.2.2.1]
      have hs5_len : s5.regs .int [] len = some (Tile.scalar (lenVal : Int)) := by
        simp [s, s5, s4, s3, s2, s1, BlockState.setReg, hdisj.2.2.2.2.2.2.2.2.1,
          (hfr "_result").2.2.1.symm, (hfr "_arg2").2.2.1.symm, (hfr "_arg1").2.2.1.symm,
          (hfr "_arg0").2.2.1.symm, hlenk]
      by_cases hle : 2 ^ k ≤ l.val <;> simp [s6, hle, BlockState.setReg, hdisj.2.1.symm, hs5_len]
    · simp only [ev7, s7, BlockState.setReg, ↓reduceDIte, castTile, hpowInt]
    · intro d sh r hrv hrctr hrres hrSite
      simp only [ev7, s7, BlockState.setReg, hrctr, dite_false]
      have h6 : s6.regs d sh r = s5.regs d sh r := by
        by_cases hle : 2 ^ k ≤ l.val <;> simp [s6, hle, BlockState.setReg, hrv]
      rw [h6]
      simp [s5, s4, s3, s2, s1, BlockState.setReg, hrres,
        hrSite "_result", hrSite "_arg2", hrSite "_arg1", hrSite "_arg0"]
  -- Now chain the 5 unrolled stages (k = 0, 1, 2, 3, 4)!
  -- Notice each stage `k < 4` is followed by `cond_k := guardOp len ctr` and `.branch cond_k rest []`.
  have chainHelper : ∀ (k : Nat) (hk : k < 5) (condK : String) (hpref : condK.startsWith cond)
      (hkb : ((2 ^ k : Nat) : Int) < min ((lenVal : Int) * 2) 32)
      (evk : Prefix) (pck : Cursor),
      evk.state.regs .int [] v = some (Tile.scalar (windowSumInt k init l)) →
      evk.state.regs .nat [] lane = some (Tile.scalar l.val) →
      evk.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) →
      evk.state.regs .int [] ctr = some (Tile.scalar ((2 ^ k : Nat) : Int)) →
      pck.warpStep = ws0 + k →
      ∃ ev' : Prefix,
        let remSites := (List.range (5 - k)).map (fun j => sBase + k + j)
        let remStages :=
          (if k ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
          (if k ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
          (if k ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
          (if k ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
          (if k ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0)
        visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
          (warpPrefixArmNodes cfg.storage v lane len ctr res condK remSites) evk pck =
            some (Advance.more ev' { pck with warpStep := ws0 + k + remStages }) ∧
        ev'.state.regs .int [] v = some (Tile.scalar (windowSumInt (k + remStages) init l)) ∧
        (∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res →
          (∀ j < 5, ∀ suf, r ≠ siteReg (sBase + j) suf) →
          (¬ r.startsWith cond) →
          ev'.state.regs d sh r = evk.state.regs d sh r) := by
    intro k hk
    -- Reverse induction from k = 4 down to 0 via `5 - k`
    have go : ∀ (rem : Nat) (k : Nat), rem = 5 - k → k < 5 →
        ∀ (condK : String), condK.startsWith cond →
        ((2 ^ k : Nat) : Int) < min ((lenVal : Int) * 2) 32 →
        ∀ (evk : Prefix) (pck : Cursor),
        evk.state.regs .int [] v = some (Tile.scalar (windowSumInt k init l)) →
        evk.state.regs .nat [] lane = some (Tile.scalar l.val) →
        evk.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) →
        evk.state.regs .int [] ctr = some (Tile.scalar ((2 ^ k : Nat) : Int)) →
        pck.warpStep = ws0 + k →
        ∃ ev' : Prefix,
          let remSites := (List.range rem).map (fun j => sBase + k + j)
          let remStages :=
            (if k ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
            (if k ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
            (if k ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
            (if k ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
            (if k ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0)
          visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
            (warpPrefixArmNodes cfg.storage v lane len ctr res condK remSites) evk pck =
              some (Advance.more ev' { pck with warpStep := ws0 + k + remStages }) ∧
          ev'.state.regs .int [] v = some (Tile.scalar (windowSumInt (k + remStages) init l)) ∧
          (∀ d sh r, r ≠ v → r ≠ ctr → r ≠ res →
            (∀ j < 5, ∀ suf, r ≠ siteReg (sBase + j) suf) →
            (¬ r.startsWith cond) →
            ev'.state.regs d sh r = evk.state.regs d sh r) := by
      intro rem
      induction rem with
      | zero => intro k hrem hk; omega
      | succ rem' ih =>
        intro k hrem hk condK hpref hkb evk pck hvk hlanek hlenk hctrk hwsk
        obtain ⟨ev1, _, hvis1, hv1, hlane1, hlen1, hctr1, hpres1⟩ :=
          oneStage k hk hkb evk pck hvk hlanek hlenk hctrk hwsk
        cases rem' with
        | zero =>
          -- k = 4 (last stage!)
          have hk4 : k = 4 := by omega
          subst hk4
          have hremSt :
              (if 4 ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
              (if 4 ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
              (if 4 ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
              (if 4 ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
              (if 4 ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) = 1 := by
            have h16 : (16 : Int) < min ((lenVal : Int) * 2) 32 := by simpa using hkb
            simp [h16]
          refine ⟨ev1, ?_, ?_, ?_⟩
          · rw [hremSt]; simpa [warpPrefixArmNodes] using hvis1
          · rw [hremSt]; exact hv1
          · intro d sh r hrv hrctr hrres hrSite _
            exact hpres1 d sh r hrv hrctr hrres (hrSite 4 (by decide))
        | succ rem'' =>
          -- k < 4: after stepStmts, assign next guard cond and branch!
          have hk4 : k < 4 := by omega
          have hrange : (List.range (rem'' + 2)).map (fun j => sBase + k + j) =
              (sBase + k) :: (List.range (rem'' + 1)).map (fun j => sBase + (k + 1) + j) := by
            rw [List.range_succ_eq_map, List.map_cons, List.map_map]
            congr 1
            apply List.map_congr_left; intro j _; dsimp; omega
          have hnextNonempty : ((List.range (rem'' + 1)).map (fun j => sBase + (k + 1) + j)) ≠ [] := by
            simp [List.range_succ_eq_map]
          obtain ⟨hd, tl, hdtl⟩ := List.exists_cons_of_ne_nil hnextNonempty
          -- Split visitNodes of `[code pre, site shfl, code (step ++ [assign cond]), branch cond ...]`
          have hstepAppend : ∀ (evMid : Prefix) (code1 code2 : List Stmt) (sA sB : BlockState),
              noAtomicStmts code1 = Bool.true → noAtomicStmts code2 = Bool.true →
              stepPrefixCode code1 evMid.state = some sA →
              stepPrefixCode code2 sA = some sB →
              Prefix.run evMid (code1 ++ code2) = some ⟨sB, evMid.code ++ (code1 ++ code2)⟩ := by
            intro evMid c1 c2 sA sB hn1 hn2 hs1 hs2
            have hnoA : noAtomicStmts (c1 ++ c2) = Bool.true := by
              clear hs1 hs2
              induction c1 with
              | nil => exact hn2
              | cons x xs ihc =>
                simp only [List.cons_append, noAtomicStmts, Bool.and_eq_true] at hn1 ⊢
                exact ⟨hn1.1, ihc hn1.2⟩
            have hstepA : stepPrefixCode (c1 ++ c2) evMid.state = some sB := by
              clear hn1 hn2 hnoA
              induction c1 generalizing evMid with
              | nil => simp [stepPrefixCode] at hs1; subst hs1; exact hs2
              | cons x xs ihc =>
                simp only [List.cons_append, stepPrefixCode] at hs1 ⊢
                cases hstx : stepPrefixStmt x evMid.state with
                | none => simp [hstx] at hs1
                | some stx =>
                  simp only [hstx, Option.bind_some] at hs1 ⊢
                  exact ihc ⟨stx, []⟩ hs1
            exact prefixRun_eq hnoA hstepA
          -- Extract intermediate state right before `code stepStmts` from `hvis1`
          set condNext := condK ++ "_0_7_condition"
          have hcondNextPref : condNext.startsWith cond = Bool.true :=
            string_startsWith_append_left hcondNe hpref
          have hcondNextFresh := hcondFresh condNext hcondNextPref
          have hcondPref2 : (condK ++ "_0_7").startsWith cond = Bool.true :=
            string_startsWith_append_left hcondNe hpref
          -- Evaluate guardOp on ev1.state
          have hguardNext : evalOp (guardOp len ctr) ev1.state =
              some (Tile.scalar (decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32))) :=
            evalOp_guardOp hlen1 hctr1
          let ev1c : Prefix := ⟨ev1.state.setReg condNext .bool []
            (Tile.scalar (decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32))),
            ev1.code ++ [.assign .bool [] condNext (guardOp len ctr)]⟩
          -- Relate the 3-node prefix of `warpPrefixArmNodes` to `ev1c`
          have hvis3 :
              visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
                [.code [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 4294967295),
                        .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
                        .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)],
                 .site (mkShflUpSite (sBase + k) cfg.storage),
                 .code ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                         .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                           [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                         .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
                        [.assign .bool [] condNext (guardOp len ctr)])] evk pck =
                some (Advance.more ev1c { pck with warpStep := ws0 + (k + 1) }) := by
            -- Unfold both `hvis1` and goal through nodes 0, 1, 2
            have hcode : ∀ c rest e p, visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) (.code c :: rest) e p =
                (Prefix.run e c).bind (fun e' => visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) rest e' p) := by
              intro c rest e p; simp only [visitNodes, visitNode]; cases Prefix.run e c <;> rfl
            have hsite : ∀ st rest e p, visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) (.site st :: rest) e p =
                (visitNode (cfg.laneArgs oracle (w * 32 + l.val)) (.site st) e p).bind (fun a =>
                  match a with
                  | Advance.more p' k' => visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) rest p' k'
                  | Advance.cut p' evt k' => some (Advance.cut p' evt { k' with work := k'.work ++ [Work.code rest] })) := by
              intro st rest e p; simp only [visitNodes]; cases visitNode (cfg.laneArgs oracle (w * 32 + l.val)) (.site st) e p <;> rfl
            rw [hcode] at hvis1 ⊢
            cases h0 : Prefix.run evk [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 4294967295),
                .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
                .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)] with
            | none => simp [h0] at hvis1
            | some p0 =>
              rw [h0] at hvis1
              simp only [Option.bind] at hvis1 ⊢
              rw [hsite] at hvis1 ⊢
              cases h1 : visitNode (cfg.laneArgs oracle (w * 32 + l.val))
                  (.site (mkShflUpSite (sBase + k) cfg.storage)) p0 pck with
              | none => simp [h1] at hvis1
              | some a1 =>
                rw [h1] at hvis1
                cases a1 with
                | cut _ _ _ => simp [Option.bind] at hvis1
                | more p1 k1 =>
                  simp only [Option.bind] at hvis1 ⊢
                  rw [hcode] at hvis1 ⊢
                  cases h2 : Prefix.run p1 [.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                      .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                        [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                      .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] with
                  | none => simp [h2, Option.bind] at hvis1
                  | some p2 =>
                    rw [h2] at hvis1
                    simp only [Option.bind, visitNodes, Option.some.injEq, Advance.more.injEq] at hvis1
                    obtain ⟨hp2eq, hk1eq⟩ := hvis1
                    subst hk1eq
                    unfold Prefix.run at h2
                    cases hsA : stepPrefixCode [.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                        .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                          [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                        .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] p1.state with
                    | none => simp [hsA] at h2
                    | some sA =>
                      have hnoA : noAtomicStmts [.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                          .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                            [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                          .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] = Bool.true := rfl
                      simp [hsA, hnoA, guard] at h2
                      have hp2s : ev1.state = sA := by rw [← hp2eq, ← h2]
                      have hp2c : ev1.code = p1.code ++
                          [.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                           .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                             [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                           .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] := by
                        rw [← hp2eq, ← h2]
                      have hrun2 : Prefix.run p1 ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                          .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                            [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                          .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
                          [.assign .bool [] condNext (guardOp len ctr)]) = some ev1c := by
                        have hstepNext : stepPrefixCode [.assign .bool [] condNext (guardOp len ctr)] sA =
                            some (sA.setReg condNext .bool []
                              (Tile.scalar (decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32)))) := by
                          rw [stepPrefixCode_assign (hp2s ▸ hguardNext)]; rfl
                        have hbig := hstepAppend p1 _ _ sA _ (by rfl) (by rfl) hsA hstepNext
                        rw [hbig]; simp [ev1c, hp2s, hp2c, List.append_assoc]
                      rw [hrun2]; rfl
          -- Now case-split on the next guard `2^(k+1) < min(lenVal*2, 32)`!
          have hvisNodes_split : ∀ (a b : List Node) (e0 e1 : Prefix) (c0 c1 : Cursor),
              visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) a e0 c0 = some (Advance.more e1 c1) →
              visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) (a ++ b) e0 c0 =
                visitNodes (cfg.laneArgs oracle (w * 32 + l.val)) b e1 c1 := by
            intro a
            induction a with
            | nil => intro b e0 e1 c0 c1 h; simp [visitNodes] at h; obtain ⟨rfl, rfl⟩ := h; rfl
            | cons x xs iha =>
              intro b e0 e1 c0 c1 h
              simp only [List.cons_append, visitNodes] at h ⊢
              cases hx : visitNode (cfg.laneArgs oracle (w * 32 + l.val)) x e0 c0 with
              | none => simp [hx] at h
              | some ax =>
                cases ax with
                | cut _ _ _ => simp [hx] at h
                | more ex cx =>
                  simp only [hx, Option.bind_some] at h ⊢
                  exact iha b ex e1 cx c1 h
          have hwarpEq : warpPrefixArmNodes cfg.storage v lane len ctr res condK
                ((List.range (rem'' + 2)).map (fun j => sBase + k + j)) =
              [.code [.assign .int [] (siteReg (sBase + k) "_arg0") (.constInt 4294967295),
                      .assign .int [] (siteReg (sBase + k) "_arg1") (.ref .int [] v),
                      .assign .int [] (siteReg (sBase + k) "_arg2") (.ref .int [] ctr)],
               .site (mkShflUpSite (sBase + k) cfg.storage),
               .code ([.assign .int [] res (.ref .int [] (siteReg (sBase + k) "_result")),
                       .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
                         [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
                       .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))] ++
                      [.assign .bool [] condNext (guardOp len ctr)])] ++
              [.branch condNext
                (warpPrefixArmNodes cfg.storage v lane len ctr res (condK ++ "_0_7")
                  ((List.range (rem'' + 1)).map (fun j => sBase + (k + 1) + j))) []] := by
            rw [hrange, hdtl]; rfl
          by_cases hnext : ((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32
          · -- Next guard is TRUE: recurse via `ih`!
            have hv1c : ev1c.state.regs .int [] v = some (Tile.scalar (windowSumInt (k + 1) init l)) := by
              simp [ev1c, BlockState.setReg, hcondNextFresh.1.symm, hv1]
            have hlane1c : ev1c.state.regs .nat [] lane = some (Tile.scalar l.val) := by
              simp [ev1c, BlockState.setReg, hcondNextFresh.2.1.symm, hlane1]
            have hlen1c : ev1c.state.regs .int [] len = some (Tile.scalar (lenVal : Int)) := by
              simp [ev1c, BlockState.setReg, hcondNextFresh.2.2.1.symm, hlen1]
            have hctr1c : ev1c.state.regs .int [] ctr = some (Tile.scalar ((2 ^ (k + 1) : Nat) : Int)) := by
              simp [ev1c, BlockState.setReg, hcondNextFresh.2.2.2.1.symm, hctr1]
            obtain ⟨ev2, hvis2, hv2, hpres2⟩ :=
              ih (k + 1) (by omega) (by omega) (condK ++ "_0_7") hcondPref2 hnext ev1c
                { pck with warpStep := ws0 + (k + 1) } hv1c hlane1c hlen1c hctr1c rfl
            have hstageEq :
                (if k ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) =
                1 + ((if k + 1 ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                     (if k + 1 ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                     (if k + 1 ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                     (if k + 1 ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                     (if k + 1 ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0)) := by
              have hkb' : ((2 ^ k : Nat) : Int) < min ((lenVal : Int) * 2) 32 := hkb
              clear * - hk4 hkb'
              interval_cases k <;> simp at hkb' ⊢ <;> (try split_ifs) <;> omega
            have hcondNextVal : ev1c.state.regs .bool [] condNext = some (Tile.scalar Bool.true) := by
              rw [show ev1c.state.regs .bool [] condNext =
                some (Tile.scalar (decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32))) by
                simp only [ev1c, BlockState.setReg, ↓reduceDIte, castTile]]
              rw [decide_eq_true hnext]
            refine ⟨ev2, ?_, ?_, ?_⟩
            · rw [hwarpEq, hvisNodes_split _ _ _ _ _ _ hvis3]
              have hbr : visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
                  [.branch condNext
                    (warpPrefixArmNodes cfg.storage v lane len ctr res (condK ++ "_0_7")
                      ((List.range (rem'' + 1)).map (fun j => sBase + (k + 1) + j))) []]
                  ev1c { pck with warpStep := ws0 + (k + 1) } =
                  some (Advance.more ev2
                    { pck with warpStep := ws0 + (k + 1) +
                      ((if k + 1 ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                       (if k + 1 ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                       (if k + 1 ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                       (if k + 1 ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                       (if k + 1 ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0)) }) := by
                simp only [visitNodes, visitNode, hcondNextVal]
                change (do
                  let a ← visitNodes (cfg.laneArgs oracle (w * 32 + l.val))
                    (warpPrefixArmNodes cfg.storage v lane len ctr res (condK ++ "_0_7")
                      ((List.range (rem'' + 1)).map (fun j => sBase + (k + 1) + j)))
                    ev1c { pck with warpStep := ws0 + (k + 1) }
                  match a with
                  | Advance.more p k => some (Advance.more p k)
                  | Advance.cut p evt k => some (Advance.cut p evt { k with work := k.work ++ [Work.code []] })) = _
                rw [hvis2]; rfl
              rw [hbr]
              congr 3
              rw [hstageEq, ← Nat.add_assoc (ws0 + k) 1, Nat.add_assoc ws0 k 1]
            · rw [hstageEq]; simpa [Nat.add_assoc] using hv2
            · intro d sh r hrv hrctr hrres hrSite hrCond
              rw [hpres2 d sh r hrv hrctr hrres hrSite hrCond]
              have hneCond : r ≠ condNext := fun h => hrCond (h ▸ hcondNextPref)
              simp only [ev1c, BlockState.setReg, hneCond, dite_false]
              exact hpres1 d sh r hrv hrctr hrres (hrSite k hk)
          · -- Next guard is FALSE: branch takes empty `else`, all remaining stages are 0!
            have hstageEq :
                (if k ≤ 0 ∧ (1 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 1 ∧ (2 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 2 ∧ (4 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 3 ∧ (8 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) +
                (if k ≤ 4 ∧ (16 : Int) < min ((lenVal : Int) * 2) 32 then 1 else 0) = 1 := by
              clear * - hk4 hkb hnext
              interval_cases k <;> simp at hkb hnext ⊢ <;> (try split_ifs) <;> omega
            have hcondNextVal : ev1c.state.regs .bool [] condNext = some (Tile.scalar Bool.false) := by
              rw [show ev1c.state.regs .bool [] condNext =
                some (Tile.scalar (decide (((2 ^ (k + 1) : Nat) : Int) < min ((lenVal : Int) * 2) 32))) by
                simp only [ev1c, BlockState.setReg, ↓reduceDIte, castTile]]
              rw [decide_eq_false hnext]
            refine ⟨ev1c, ?_, ?_, ?_⟩
            · rw [hwarpEq, hvisNodes_split _ _ _ _ _ _ hvis3]
              simp only [visitNodes, visitNode, hcondNextVal, Tile.scalar, hstageEq]
              rfl
            · rw [hstageEq]
              simp [ev1c, BlockState.setReg, hcondNextFresh.1.symm, hv1]
            · intro d sh r hrv hrctr hrres hrSite hrCond
              have hneCond : r ≠ condNext := fun h => hrCond (h ▸ hcondNextPref)
              simp only [ev1c, BlockState.setReg, hneCond, dite_false]
              exact hpres1 d sh r hrv hrctr hrres (hrSite k hk)
    exact go (5 - k) k rfl hk
  have hres := chainHelper 0 (by decide) cond (string_startsWith_self hcondNe) (by simpa using hguard0)
    ev pc hv hlane hlen hctr hws
  simpa [warpPrefixStages, Nat.zero_le, true_and] using hres

/-- **A16 link (d) lockstep assembly.**
When all 32 lanes `l : Fin 32` of warp `w` execute `warpPrefixArmNodes` from `init l`,
their compiled outputs `fun l => windowSumInt (warpPrefixStages lenVal) init l` form a
genuine `WarpPrefix.UnrollRun` and `WarpPrefix.LoopRun` (`warpStep`), and for every active
lane `l < lenVal`, `windowSumInt (warpPrefixStages lenVal) init l = warpInclusivePrefix init l`! -/
theorem warpPrefixStages_eq_inclusivePrefix (lenVal : Nat) (hlenLe : lenVal ≤ 32)
    (init : WarpVec Int) (l : Fin 32) (hl : l.val < lenVal) :
    windowSumInt (warpPrefixStages lenVal) init l = warpInclusivePrefix init l := by
  have hpow : l.val < 2 ^ warpPrefixStages lenVal := by
    unfold warpPrefixStages; dsimp only
    have hlt : (l.val : Int) < min ((lenVal : Int) * 2) 32 := by have := l.isLt; omega
    split_ifs <;> omega
  unfold windowSumInt warpInclusivePrefix
  congr 1; ext j
  simp only [Finset.mem_filter, Finset.mem_range]
  omega

/-- Model-level functional assembly lemma connecting `windowSumInt` to `WarpPrefix.LoopRun`
over `warpStep exactShflUp allActive` (does not by itself establish link (d), which is proved by
the per-lane `phaseWarpStep` invariant in `ScanIter.lean` and `visitNodes_warpPrefixArm` above). -/
theorem warpPrefix_lockstep_loopRun (lenVal : Nat) (hlenLe : lenVal ≤ 32)
    (init : WarpVec Int) :
    LoopRun (min ((lenVal : Int) * 2) 32) (warpStep (exactShflUp (α := Int)) allActive) 1
      init (fun l => windowSumInt (warpPrefixStages lenVal) init l) := by
  rw [sourceLoop]
  have go : ∀ (rem k : Nat), rem = 5 - k → k ≤ 5 →
      ((∀ j < k, ((2 ^ j : Nat) : Int) < min ((lenVal : Int) * 2) 32)) →
      UnrollRun (min ((lenVal : Int) * 2) 32) (warpStep (exactShflUp (α := Int)) allActive)
        rem (2 ^ k) (windowSumInt k init) (fun l => windowSumInt (warpPrefixStages lenVal) init l) := by
    intro rem
    induction rem with
    | zero =>
      intro k hrem hk hprev
      have hk5 : k = 5 := by omega
      subst hk5
      have hst5 : warpPrefixStages lenVal = 5 := by
        unfold warpPrefixStages; dsimp only
        have h0 := hprev 0 (by decide); have h1 := hprev 1 (by decide)
        have h2 := hprev 2 (by decide); have h3 := hprev 3 (by decide); have h4 := hprev 4 (by decide)
        simp at h0 h1 h2 h3 h4
        simp [h0, h1, h2, h3, h4]
      rw [hst5]; exact .exhausted
    | succ rem' ih =>
      intro k hrem hk hprev
      by_cases hkb : ((2 ^ k : Nat) : Int) < min ((lenVal : Int) * 2) 32
      · refine .next (w := windowSumInt (k + 1) init) hkb (fun l => ?_) ?_
        · simp only [allActive, ↓reduceIte, exactShflUp]
          rw [windowSumInt_succ k init l]
          split_ifs <;> rfl
        · have hpow : 2 ^ k * 2 = 2 ^ (k + 1) := by rw [pow_succ]
          rw [hpow]
          exact ih (k + 1) (by omega) (by omega) (fun j hj => by
            by_cases hjk : j < k
            · exact hprev j hjk
            · have : j = k := by omega
              rw [this]; exact hkb)
      · have hstK : warpPrefixStages lenVal = k := by
          unfold warpPrefixStages; dsimp only
          have hk5 : k < 5 := by omega
          interval_cases k
          · simp at hkb ⊢; omega
          · have h0 := hprev 0 (by decide); simp at h0 hkb ⊢; split_ifs <;> omega
          · have h0 := hprev 0 (by decide); have h1 := hprev 1 (by decide)
            simp at h0 h1 hkb ⊢; split_ifs <;> omega
          · have h0 := hprev 0 (by decide); have h1 := hprev 1 (by decide); have h2 := hprev 2 (by decide)
            simp at h0 h1 h2 hkb ⊢; split_ifs <;> omega
          · have h0 := hprev 0 (by decide); have h1 := hprev 1 (by decide)
            have h2 := hprev 2 (by decide); have h3 := hprev 3 (by decide)
            simp at h0 h1 h2 h3 hkb ⊢; split_ifs <;> omega
        rw [hstK]; exact .stop hkb
  have h0 : init = windowSumInt 0 init := by funext l; exact (windowSumInt_zero init l).symm
  have hg := go 5 0 rfl (by decide) (fun j hj => by omega)
  rwa [← h0] at hg

end VeriTile.Bench.AllToAllVdev2DOffset.ScanExec
