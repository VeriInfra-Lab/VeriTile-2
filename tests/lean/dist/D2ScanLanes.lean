import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanWitnesses
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D2 (#1468), part 4: executed compiled scan lanes

Uses **only public exports (zero `open private`)** of:
- [ScanExtract.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ScanExtract.lean)
- [ScanI32.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ScanI32.lean)
- [ScanExec.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ScanExec.lean)
- [ScanIter.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ScanIter.lean)
- [ScanLanes.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ScanLanes.lean)
- [ScanWitnesses.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ScanWitnesses.lean)

Instantiates every acceptance-item headline for #1468 items 1, 2, 3, and 5:
1. **Item 2 (all 15 `SourceDType`s):** exact compiled scan extraction (`v1CompiledScanNodes_eq`),
   storage-stripped payload independence (`v1CompiledScanNodes_stripStorage_all_dtypes`),
   all-15-dtype site sequence (`v1_scan_flat_sites_all_dtypes`), and pure-arithmetic check.
2. **Item 3 (`Int` vs `i32`, A16 link (f)):** inductive `FitsI32` invariant on every intermediate
   operand, `partial_sum_ptr` entry, and `res_ptr` entry (`scan_all_operands_fit_i32`), `i32`-scoped
   scan correctness (`scan_exclScan_i32`), `v1_scan_allToAllV_i32`, and overflow sharpness negative
   (`overflow_breaks_i32_oracle`).
3. **Item 1 (compiled V1 scan lanes execution, A16 links (a)–(f)):** non-vacuity witness
   (`exactScanOracle_satisfies`), model-level `LoopRun` assembly (`warpPrefix_lockstep_loopRun`;
   link (d) itself is established by the per-lane `phaseWarpStep` + `visitNodes_warpPrefixArm`
   invariant in `ScanIter.lean`),
   exact root-to-launch tie (`scanLanesLaunch_ofV1_compiledNodes_eq`), `SoundLaunch`, `DRF`,
   `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, `__syncthreads()`
   `RoundEdge`/`HB` (`scan_barrier_roundEdge`), and direct S7 `AllToAllV` composition
   (`v1_executed_scan_allToAllV`) across all 15 `SourceDType`s.
4. **Concrete witness & must-fail negative controls:** 2-warp (64-lane), 2-iteration concrete
   witness (`instance_twoWarp_twoIter`) across all 15 `SourceDType`s; non-A16 oracle negative
   (`wrong_oracle_breaks_compiled_scan`); missing `__syncthreads()` barrier negative
   (`missing_barrier_breaks_scan`).
5. **Closed witnesses (#1528):** `v1_executed_scan_witness` and `v1_scan_allToAllV_i32_witness`
   instantiate `v1_executed_scan_allToAllV` and `v1_scan_allToAllV_i32` on route `p1` with every
   premise discharged except the registered A16 marker. -/

namespace VeriTile.Tests.D2ScanLanes

open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
open VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExec
open VeriTile.Bench.AllToAllVdev2DOffset.ScanIter
open VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes
open VeriTile.Bench.AllToAllVdev2DOffset.ScanWitnesses

/-! ## Item 2: All 15 `SourceDType` payload types -/

theorem compiled_scan_nodes_all_dtypes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff =
      scanSpecNodes hasInputOff loc psum align warps
        (v1SourceStorage payloadType prof ins outs loc psum sig recv send) :=
  v1CompiledScanNodes_eq payloadType prof ins outs loc psum sig recv send
    stride E align warps rankInRow hasInputOff

theorem compiled_scan_payload_independent (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    stripStorageNodes (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      scanSpecNodes hasInputOff loc psum align warps [] :=
  v1CompiledScanNodes_stripStorage_all_dtypes payloadType prof ins outs loc psum sig recv send
    stride E align warps rankInRow hasInputOff

theorem compiled_scan_flat_sites_all_dtypes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    (scanArm (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).map (fun (_, _, yes) => kindsL yes) =
      some flatKinds :=
  v1_scan_flat_sites_all_dtypes payloadType prof ins outs loc psum sig recv send
    stride E align warps rankInRow hasInputOff

theorem compiled_scan_noMem_all_dtypes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    nodesNoMem (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) = Bool.true :=
  v1CompiledScanNodes_noMem payloadType prof ins outs loc psum sig recv send
    stride E align warps rankInRow hasInputOff

/-! ## Item 3: Strictly `i32`-scoped A16 premises & operand-range invariant -/

theorem operands_fit_i32 (nsplits numWarps : Nat) (hWle : numWarps ≤ 32)
    (x : Nat → Nat) (hfit : Route.exclScan x nsplits < 2 ^ 31) :
    (∀ iter w k (l : Fin 32),
      let v := windowSumInt k (phase1InitVec nsplits x ((iter * numWarps + w) * 32)) l
      0 ≤ v ∧ v < (2 ^ 31 : Int) ∧ FitsI32 v) ∧
    (∀ iter k (l : Fin 32),
      let v := windowSumInt k (phase2InitVec nsplits numWarps iter x) l
      0 ≤ v ∧ v < (2 ^ 31 : Int) ∧ FitsI32 v) :=
  scan_all_operands_fit_i32 nsplits numWarps hWle x hfit

theorem scan_exclScan_i32_client (nsplits numWarps : Nat) (x : Nat → Nat)
    (hfit : Route.exclScan x nsplits < 2 ^ 31)
    {p1O p1A p2O p2A} {pF res : Nat → Int}
    (hprem : D2ScanPremisesI32 nsplits numWarps (iters nsplits numWarps) p1O p1A p2O p2A)
    (hrun : D2ScanRun nsplits numWarps Bool.true (fun m => (x m : Int)) p1O p1A p2O p2A
      (iters nsplits numWarps) pF res) :
    (∀ j < nsplits, res j = Route.exclScan x j ∧ FitsI32 (res j)) ∧
    (∀ idx < cdiv nsplits 32, FitsI32 (pF idx)) :=
  scan_exclScan_i32 nsplits numWarps x hfit p1O p1A p2O p2A hprem pF res hrun

theorem v1_scan_allToAllV_i32_client {ι : Type}
    (a16 : VeriTile.Dist.Assumption.cuda_warp_shuffle_premise)
    (p : Route) (A numWarps numPid : Nat) (hA : A ≤ 1) (hnp : 0 < numPid)
    (inSplits inOff : Nat → Nat → Nat) (res : Nat → Nat → Int)
    (hfit : ∀ d < p.W, Route.exclScan (p.outSplits inSplits d) p.nsplits < 2 ^ 31)
    (hscan : ReceiverScansI32 p inSplits numWarps res)
    (send init : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    (∀ d < p.W, ∀ k < p.nsplits,
      table (res d) k = p.localOffSpec A inSplits d k ∧ FitsI32 (res d k)) ∧
    VeriTile.Dist.AllToAllV (p.layout inSplits inOff (fun d => table (res d)) e) send
      (p.pull inSplits inOff (fun d => table (res d)) (fun d => p.v1Order d numPid) send init) :=
  v1_scan_allToAllV_i32 a16 p A numWarps numPid hA hnp inSplits inOff res hfit hscan send init he

theorem overflow_breaks_i32_client :
    D2ScanPremisesI32 3 1 (iters 3 1)
      (fun _ _ => overflowZeroShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) ∧
    ¬ (Route.exclScan overflowSplits 3 < 2 ^ 31) ∧
    ∀ pF res : Nat → Int,
      D2ScanRun 3 1 Bool.true (fun m => (overflowSplits m : Int))
        (fun _ _ => overflowZeroShflUp) (fun _ _ => allActive)
        (fun _ => exactShflUp) (fun _ => allActive)
        (iters 3 1) pF res →
      res 2 = (2 ^ 30 : Int) ∧ ¬ Route.ScanGap (table res) overflowSplits 3 :=
  overflow_breaks_i32_oracle

/-! ## Item 1: Executed compiled V1 scan lanes (`Dist.Launch`) & S7 `AllToAllV` -/

theorem oracle_nonvacuous (hasInputOff : Bool) (nsplits numWarps : Nat)
    (hWpos : 0 < numWarps) (x : Nat → Nat) :
    ScanOraclePremiseI32 hasInputOff nsplits numWarps x
      (exactScanOracle hasInputOff nsplits numWarps x) :=
  exactScanOracle_satisfies hasInputOff nsplits numWarps hWpos x

theorem warp_prefix_lockstep_client (lenVal : Nat) (hlenLe : lenVal ≤ 32)
    (init : WarpVec Int) :
    LoopRun (min ((lenVal : Int) * 2) 32) (warpStep (exactShflUp (α := Int)) allActive) 1
      init (fun l => windowSumInt (warpPrefixStages lenVal) init l) :=
  warpPrefix_lockstep_loopRun lenVal hlenLe init

theorem launch_root_tie (cta : Cta) (numRanks : Nat) (hRank : cta.rank < numRanks)
    (hPid : cta.pid.length = 1) (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName)
    (gOuts : IsGlobalRegionName outs) (gLoc : IsGlobalRegionName loc) (gPsum : IsGlobalRegionName psum)
    (d1 : outs ≠ psum) (d2 : outs ≠ loc) (d3 : psum ≠ loc)
    (stride E align numWarps : Nat) (hAlign : align ≤ 1) (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32)
    (M N : Nat) (rankInRow hasInputOff : Bool)
    (oracle : WarpPremiseOracle) (reach : ShmemReach) (cells : CellWrites)
    (t : Nat) (ht : t < numWarps * 32) :
    let cfg := ScanConfig.ofV1 cta numRanks hRank hPid payloadType
      prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
      align numWarps hAlign hWpos hWle M N hasInputOff
    (scanLanesLaunch cfg oracle reach cells).start (.thread cta 0 t) =
      some (ScanCursor.start cfg t) ∧
    (ScanCursor.start cfg t).cursor.work =
      [.code (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align numWarps rankInRow hasInputOff)] :=
  ⟨by simp [scanLanesLaunch, ScanConfig.ofV1, ScanConfig.threadCount, ht],
   scanLanesLaunch_ofV1_compiledNodes_eq cta numRanks hRank hPid payloadType
     prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
     stride E align numWarps hAlign hWpos hWle M N rankInRow hasInputOff t⟩

theorem compiled_scan_sound_and_drf (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) :
    SoundLaunch (scanLanesLaunch cfg oracle reach cells) ∧
    ∀ s0, DRF (scanLanesLaunch cfg oracle reach cells) s0 :=
  ⟨scan_soundLaunch cfg oracle reach cells, scan_drf cfg oracle reach cells⟩

theorem compiled_scan_full_judgment {cfg : ScanConfig} {x : Nat → Nat}
    {oracle : WarpPremiseOracle} {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle) :
    Safe (scanLanesLaunch cfg oracle reach cells) s0 ∧
    CanCompleteFromEveryPrefix (scanLanesLaunch cfg oracle reach cells) s0 ∧
    Completes (scanLanesLaunch cfg oracle reach cells) s0 ∧
    ImplementsAll (scanLanesLaunch cfg oracle reach cells) s0 fun final =>
      ∀ j < cfg.nsplits,
        final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan x j : Int) ∧
        FitsI32 (Route.exclScan x j : Int) :=
  ⟨scan_safe hinit hfit horacle,
   scan_canCompleteFromEveryPrefix hinit hfit horacle,
   scan_completes hinit hfit horacle,
   scan_implementsAll hinit hfit horacle⟩

theorem compiled_scan_barrier_hb {cfg : ScanConfig} {x : Nat → Nat}
    {oracle : WarpPremiseOracle} {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    {sched : Schedule} {f : Config ScanCursor}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (r : Run (scanLanesLaunch cfg oracle reach cells)
      ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f)
    {t₁ t₂ k i j : Nat} (ht₁ : t₁ < cfg.threadCount) (ht₂ : t₂ < cfg.threadCount)
    (hk : 0 < k) (hij : i < j)
    (hi : (f.history[i]? >>= Occurrence.event?) =
      some (.thread cfg.cta 0 t₁, .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩))
    (hj : (f.history[j]? >>= Occurrence.event?) =
      some (.thread cfg.cta 0 t₂, .wait cfg.barCounter .ge (k * cfg.threadCount) (.atomic .cta .acquire)))
    (harrI : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = .thread cfg.cta 0 t₁ ∧
        ae.2.bump? = some ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩)) = k)
    (harrAll : ∀ t < cfg.threadCount,
      k ≤ ((f.history.take j).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = .thread cfg.cta 0 t ∧
          ae.2.bump? = some ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩)))
    (p : Addr) :
    RoundEdge (scanLanesLaunch cfg oracle reach cells) f.history p i j ∧
    HB (scanLanesLaunch cfg oracle reach cells) f.history p i j :=
  scan_barrier_roundEdge hinit hfit horacle r ht₁ ht₂ hk hij hi hj harrI harrAll p

theorem v1_executed_scan_allToAllV_client {ι : Type}
    (a16 : VeriTile.Dist.Assumption.cuda_warp_shuffle_premise)
    (payloadType : SourceDType)
    (p : Route) (inSplits inOff : Nat → Nat → Nat)
    (hfit : ∀ d < p.W, Route.exclScan (p.outSplits inSplits d) p.nsplits < 2 ^ 31)
    (prof ins outs loc psum sig recv send : RegionName)
    (gOuts : IsGlobalRegionName outs) (gLoc : IsGlobalRegionName loc) (gPsum : IsGlobalRegionName psum)
    (d1 : outs ≠ psum) (d2 : outs ≠ loc) (d3 : psum ≠ loc)
    (align numWarps numPid : Nat) (hAlign : align ≤ 1) (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32)
    (hnp : 0 < numPid) (hasInputOff : Bool)
    (reach : ShmemReach) (cells : CellWrites)
    (ctaOf : Nat → Cta) (hrankLt : ∀ d < p.W, (ctaOf d).rank < p.W) (hpidLen : ∀ d < p.W, (ctaOf d).pid.length = 1)
    (oracleOf : Nat → WarpPremiseOracle)
    (s0Of : Nat → DistState)
    (schedOf : Nat → Schedule) (finalOf : Nat → Config ScanCursor)
    (hinitOf : ∀ d (hd : d < p.W),
      ScanInitState
        (ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
          prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
          align numWarps hAlign hWpos hWle
          (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff)
        (p.outSplits inSplits d) (s0Of d))
    (horacleOf : ∀ d (_hd : d < p.W),
      ScanOraclePremiseI32 hasInputOff p.nsplits numWarps (p.outSplits inSplits d) (oracleOf d))
    (hrunOf : ∀ d (hd : d < p.W),
      let cfg := ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
        prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
        align numWarps hAlign hWpos hWle
        (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff
      Run (scanLanesLaunch cfg (oracleOf d) reach cells)
        ((scanLanesLaunch cfg (oracleOf d) reach cells).initial (s0Of d))
        (schedOf d) (finalOf d))
    (hcompOf : ∀ d (_hd : d < p.W), Complete (finalOf d))
    (sendBuf initBuf : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    let outOff : Nat → Nat → Nat := fun d =>
      if hd : d < p.W then
        memTable (ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
          prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
          align numWarps hAlign hWpos hWle
          (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff)
          (finalOf d)
      else fun _ => 0
    (∀ d (_hd : d < p.W), ∀ k < p.nsplits,
      outOff d k = p.localOffSpec align inSplits d k ∧ FitsI32 (outOff d k : Int)) ∧
    VeriTile.Dist.AllToAllV (p.layout inSplits inOff outOff e) sendBuf
      (p.pull inSplits inOff outOff (fun d => p.v1Order d numPid) sendBuf initBuf) :=
  v1_executed_scan_allToAllV a16 payloadType p inSplits inOff hfit
    prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
    align numWarps numPid hAlign hWpos hWle hnp hasInputOff reach cells
    ctaOf hrankLt hpidLen oracleOf s0Of schedOf finalOf
    hinitOf horacleOf hrunOf hcompOf sendBuf initBuf he

/-! ## Concrete multi-warp/multi-iter witness and must-fail negative controls -/

theorem twoWarp_twoIter_all_dtypes (payloadType : SourceDType) :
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
      final.mem.cell (cfg.locAddr 69) = .of .int 138) :=
  instance_twoWarp_twoIter payloadType

theorem negative_wrong_oracle :
    let cfg := cfgOneWarpTwoSplits
    let s0 := mkScanInitState cfg (fun _ => 1)
    let launch := scanLanesLaunch cfg zeroShflOracle .global scanCellWrites
    (∃ sched final, Run launch (launch.initial s0) sched final ∧ Complete final ∧
      final.mem.cell (cfg.locAddr 1) = .of .int 0 ∧
      ¬ Route.ScanGap (memTable cfg final) (fun _ => 1) 2) ∧
    ¬ ImplementsAll launch s0 (fun final =>
      ∀ j < cfg.nsplits, final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan (fun _ => 1) j : Int)) :=
  wrong_oracle_breaks_compiled_scan

theorem negative_missing_barrier :
    let cfg := cfgNoBarrier
    let s0 := mkScanInitState cfg (fun _ => 1)
    let launch := noBarrierScanLaunch cfg noBarOracle .global scanCellWrites
    (∀ k < 5, CudaShflUpWarpStepI32 0 (44 + k) (6 + k) (2 ^ k) (windowSumInt k noBarStaleP2Vec) noBarOracle) ∧
    (∃ sched final, Run launch (launch.initial s0) sched final ∧ Complete final ∧
      final.mem.cell (cfg.locAddr 64) = .of .int 32 ∧
      Route.exclScan (fun _ => 1) 64 = 64) ∧
    ¬ ImplementsAll launch s0 (fun final =>
      ∀ j < cfg.nsplits, final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan (fun _ => 1) j : Int)) :=
  missing_barrier_breaks_scan

/-! ## Closed witnesses for the A16-citing rows (#1528)

Concrete instances of `v1_executed_scan_allToAllV` and `v1_scan_allToAllV_i32`, as the frozen-witness
check needs for signed rows: route `p1` (2 ranks, 2 experts, rank-major, counts `s + k + 1`), one
warp; the only remaining premise is the registered A16 marker that both statements carry. -/

theorem gO : IsGlobalRegionName "out_splits" := fun _ _ _ => rfl
theorem gL : IsGlobalRegionName "local_split_offset" := fun _ _ _ => rfl
theorem gP : IsGlobalRegionName "partial_sum_ptr" := fun _ _ _ => rfl

/-- Receiver `d`'s compiled-scan configuration for route `p1` (2 ranks, 2 experts, rank-major),
one warp, BF16 payload, `has_input_off = true`, CTA `⟨d, [0]⟩`. -/
def cfgD (d : Nat) (hd : d < 2) : ScanConfig :=
  ScanConfig.ofV1 ⟨d, [0]⟩ p1.W hd rfl .bf16
    "prof" "in_splits" "out_splits" "local_split_offset" "partial_sum_ptr" "sig" "recv" "send"
    gO gL gP (by decide) (by decide) (by decide)
    1 1 (by decide) (by decide) (by decide)
    (if p1.rankInRow then p1.E else p1.W) (if p1.rankInRow then p1.W else p1.E) Bool.true

noncomputable def oracleD (d : Nat) : WarpPremiseOracle :=
  exactScanOracle Bool.true p1.nsplits 1 (p1.outSplits inSplits1 d)

def s0D (d : Nat) : DistState :=
  if hd : d < 2 then mkScanInitState (cfgD d hd) (p1.outSplits inSplits1 d)
  else mkScanInitState (cfgD 0 (by decide)) (p1.outSplits inSplits1 0)

theorem nsplitsD (d : Nat) (hd : d < 2) : (cfgD d hd).nsplits = p1.nsplits := by
  simp [cfgD, ScanConfig.ofV1, ScanConfig.nsplits, Route.nsplits]

theorem fitD (d : Nat) (hd : d < 2) :
    Route.exclScan (p1.outSplits inSplits1 d) p1.nsplits < 2 ^ 31 := by
  interval_cases d <;> decide

theorem completesD (d : Nat) (hd : d < 2) :
    Completes (scanLanesLaunch (cfgD d hd) (oracleD d) .global scanCellWrites) (s0D d) := by
  have hinit : ScanInitState (cfgD d hd) (p1.outSplits inSplits1 d) (s0D d) := by
    simp only [s0D, dif_pos hd]; exact mkScanInitState_valid _ _
  have hns := nsplitsD d hd
  refine scan_completes hinit (by rw [hns]; exact fitD d hd) ?_
  rw [hns]
  exact exactScanOracle_satisfies Bool.true p1.nsplits 1 (by decide) _

noncomputable def schedD (d : Nat) : Schedule :=
  if hd : d < 2 then Classical.choose (completesD d hd) else []

noncomputable def finalD (d : Nat) : Config ScanCursor :=
  if hd : d < 2 then Classical.choose (Classical.choose_spec (completesD d hd))
  else Classical.choose (Classical.choose_spec (completesD 0 (by decide)))

/-- Rank `s`'s send rows: row `i` holds `100·s + i + 7`. -/
noncomputable def sendX : RankTensor p1.W (Nat × Unit) := fun s ij => (100 * s.val + ij.1 + 7 : ℝ)
noncomputable def initX : RankTensor p1.W (Nat × Unit) := fun _ _ => 0

/-- **Witness for `ScanLanes.v1_executed_scan_allToAllV`** (route `p1`: 2 ranks × 2 experts,
rank-major, counts `s + k + 1`; one warp; BF16; `has_input_off = true`; both receivers' compiled
scan launches run to completion under the exact A16 oracle from the `ScanInitState` of
`mkScanInitState`): the executed tables are receiver 0 `[0, 1, 3, 5]` and receiver 1
`[0, 3, 7, 11]`, and `AllToAllV` holds for expert 1 with those tables on distinct nonzero rows. -/
theorem v1_executed_scan_witness (a16 : VeriTile.Dist.Assumption.cuda_warp_shuffle_premise) :
    ∃ outOff : Nat → Nat → Nat,
      (List.range 4).map (outOff 0) = [0, 1, 3, 5] ∧
      (List.range 4).map (outOff 1) = [0, 3, 7, 11] ∧
      VeriTile.Dist.AllToAllV (p1.layout inSplits1 inOff1 outOff 1) sendX
        (p1.pull inSplits1 inOff1 outOff (fun d => p1.v1Order d 2) sendX initX) := by
  have hrun : ∀ d (hd : d < 2), Run (scanLanesLaunch (cfgD d hd) (oracleD d) .global scanCellWrites)
      ((scanLanesLaunch (cfgD d hd) (oracleD d) .global scanCellWrites).initial (s0D d))
      (schedD d) (finalD d) ∧ Complete (finalD d) := by
    intro d hd
    have h := Classical.choose_spec (Classical.choose_spec (completesD d hd))
    simp only [schedD, finalD, dif_pos hd]
    exact ⟨h.1, h.2.1⟩
  have hinit : ∀ d (hd : d < 2), ScanInitState (cfgD d hd) (p1.outSplits inSplits1 d) (s0D d) := by
    intro d hd; simp only [s0D, dif_pos hd]; exact mkScanInitState_valid _ _
  have hor : ∀ d (_hd : d < 2),
      ScanOraclePremiseI32 Bool.true p1.nsplits 1 (p1.outSplits inSplits1 d) (oracleD d) :=
    fun d _ => exactScanOracle_satisfies Bool.true p1.nsplits 1 (by decide) _
  have H := v1_executed_scan_allToAllV (ι := Unit) a16 .bf16 p1 inSplits1 inOff1
    (fun d hd => fitD d hd)
    "prof" "in_splits" "out_splits" "local_split_offset" "partial_sum_ptr" "sig" "recv" "send"
    gO gL gP (by decide) (by decide) (by decide)
    1 1 2 (by decide) (by decide) (by decide) (by decide) Bool.true .global scanCellWrites
    (fun d => ⟨d, [0]⟩) (fun _ hd => hd) (fun _ _ => rfl) oracleD s0D schedD finalD
    hinit hor (fun d hd => (hrun d hd).1) (fun d hd => (hrun d hd).2) sendX initX (e := 1) (by decide)
  dsimp only at H
  obtain ⟨htab, hall⟩ := H
  refine ⟨_, ?_, ?_, hall⟩
  · simp only [show List.range 4 = [0, 1, 2, 3] from rfl, List.map_cons, List.map_nil,
      List.cons.injEq, and_true]
    exact ⟨(htab 0 (by decide) 0 (by decide)).1.trans (by decide),
      (htab 0 (by decide) 1 (by decide)).1.trans (by decide),
      (htab 0 (by decide) 2 (by decide)).1.trans (by decide),
      (htab 0 (by decide) 3 (by decide)).1.trans (by decide)⟩
  · simp only [show List.range 4 = [0, 1, 2, 3] from rfl, List.map_cons, List.map_nil,
      List.cons.injEq, and_true]
    exact ⟨(htab 1 (by decide) 0 (by decide)).1.trans (by decide),
      (htab 1 (by decide) 1 (by decide)).1.trans (by decide),
      (htab 1 (by decide) 2 (by decide)).1.trans (by decide),
      (htab 1 (by decide) 3 (by decide)).1.trans (by decide)⟩

/-- **Witness for `ScanI32.v1_scan_allToAllV_i32`** (route `p1`, one warp): `ReceiverScansI32`
holds for the exact A16 oracles (both receivers have a model-level scan run, `d2_scan_run_exists`
with `exact_premises_i32`), the tables are receiver 0 `[0, 1, 3, 5]` and receiver 1
`[0, 3, 7, 11]`, every entry fits `i32`, and `AllToAllV` holds for expert 1. -/
theorem v1_scan_allToAllV_i32_witness (a16 : VeriTile.Dist.Assumption.cuda_warp_shuffle_premise) :
    ∃ res : Nat → Nat → Int, ReceiverScansI32 p1 inSplits1 1 res ∧
      (List.range 4).map (table (res 0)) = [0, 1, 3, 5] ∧
      (List.range 4).map (table (res 1)) = [0, 3, 7, 11] ∧
      VeriTile.Dist.AllToAllV (p1.layout inSplits1 inOff1 (fun d => table (res d)) 1) sendX
        (p1.pull inSplits1 inOff1 (fun d => table (res d)) (fun d => p1.v1Order d 2) sendX initX) := by
  have h := fun d => d2_scan_run_exists p1.nsplits 1 Bool.true
    (fun m => (p1.outSplits inSplits1 d m : Int))
    (fun _ _ => exactShflUp) (fun _ _ => allActive) (fun _ => exactShflUp) (fun _ => allActive)
    (iters p1.nsplits 1)
  let res : Nat → Nat → Int := fun d => Classical.choose (Classical.choose_spec (h d))
  have hs : ReceiverScansI32 p1 inSplits1 1 res :=
    ⟨fun d _ => ⟨_, _, _, _, Classical.choose (h d), exact_premises_i32 _ 1 (by decide) (by decide),
      Classical.choose_spec (Classical.choose_spec (h d))⟩⟩
  obtain ⟨htab, hall⟩ := v1_scan_allToAllV_i32 (ι := Unit) a16 p1 1 1 2 (by decide) (by decide)
    inSplits1 inOff1 res (fun d hd => fitD d hd) hs sendX initX (e := 1) (by decide)
  refine ⟨res, hs, ?_, ?_, hall⟩
  · have h := fun k (hk : k < 4) => (htab 0 (by decide) k hk).1
    simp only [List.range, List.range.loop, List.map, h 0 (by decide), h 1 (by decide),
      h 2 (by decide), h 3 (by decide)]
    decide
  · have h := fun k (hk : k < 4) => (htab 1 (by decide) k hk).1
    simp only [List.range, List.range.loop, List.map, h 0 (by decide), h 1 (by decide),
      h 2 (by decide), h 3 (by decide)]
    decide

#axiomsClean compiled_scan_nodes_all_dtypes
#axiomsClean compiled_scan_payload_independent
#axiomsClean compiled_scan_flat_sites_all_dtypes
#axiomsClean compiled_scan_noMem_all_dtypes
#axiomsClean operands_fit_i32
#axiomsClean scan_exclScan_i32_client
#axiomsClean v1_scan_allToAllV_i32_client
#axiomsClean overflow_breaks_i32_client
#axiomsClean oracle_nonvacuous
#axiomsClean warp_prefix_lockstep_client
#axiomsClean launch_root_tie
#axiomsClean compiled_scan_sound_and_drf
#axiomsClean compiled_scan_full_judgment
#axiomsClean compiled_scan_barrier_hb
#axiomsClean v1_executed_scan_allToAllV_client
#axiomsClean twoWarp_twoIter_all_dtypes
#axiomsClean negative_wrong_oracle
#axiomsClean negative_missing_barrier
#axiomsClean v1_executed_scan_witness
#axiomsClean v1_scan_allToAllV_i32_witness

#print_trust_assumptions compiled_scan_flat_sites_all_dtypes
#print_trust_assumptions v1_scan_allToAllV_i32_client
#print_trust_assumptions compiled_scan_full_judgment
#print_trust_assumptions v1_executed_scan_allToAllV_client
#print_trust_assumptions twoWarp_twoIter_all_dtypes
#print_trust_assumptions negative_wrong_oracle
#print_trust_assumptions negative_missing_barrier
#print_trust_assumptions v1_executed_scan_witness
#print_trust_assumptions v1_scan_allToAllV_i32_witness

end VeriTile.Tests.D2ScanLanes
