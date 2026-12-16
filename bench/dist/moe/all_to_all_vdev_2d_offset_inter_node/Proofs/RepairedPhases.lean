-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: Local phase lemmas for D3 repaired kernel (three scans via D2 WarpPremise/OffsetLayout with D2ScanRun witnesses, transpose BLOCK_M=16/BLOCK_N=32 via CdivNumerator + standalone index map, L218 push loop via GridStep, metadata exchange CTA loop and unified signal_pad offsets) (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceLaunch
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactLaunch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.OffsetLayout
import VeriTile.Dist.Frontend.TritonExt.WarpPremise
import VeriTile.Dist.Frontend.TritonDist.CdivNumerator
import VeriTile.Dist.Frontend.TritonDist.GridStep
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Repaired Kernel Local Phase Lemmas (`#1534` Item 4)

Proves the four local and communication phase lemmas for
`all_to_all_vdev_2d_offset_inter_node_fixed.py`, each grounded in the repository's verified
front-end and D2 scan primitives (with **zero `CountingEdge`s**):

1. **Three prefix scans (`fixed.py:165, 176, 268`)** via `VeriTile.Dist.Frontend.TritonExt.WarpPremise`
   (`d2_scan_majorAlign1_correct`, `d2_scan_run_exists`) and
   `bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.OffsetLayout` (`Route.exclScan`, `Route.ScanGap`):
   - **Scan 1 (`fixed.py:165`):** per-node exclusive scan of `rank_major_in_splits + nid * splits_per_node`
     into `per_node_offsets + nid * splits_per_node`, proved equal to `Params.perNodeOffset` at `2×2`
     (`d3_scan1_matches_params_2x2`, witness `D3Scan1Witness` carrying `D2ScanPremises ∧ D2ScanRun`).
   - **Scan 2 (`fixed.py:176`):** global exclusive scan of `in_splits` into `in_offsets` when
     `has_input_off = False`, proved equal to `Params.sendOffset` at `2×2`
     (`d3_scan2_matches_params_2x2`, witness `D3Scan2Witness` carrying `D2ScanPremises ∧ D2ScanRun`).
   - **Scan 3 (`fixed.py:268`):** global exclusive scan of transposed `recv_splits` into
     `out_source_offset` (`MAJOR_ALIGN = 1`), proved equal to `Params.recvOffset` at `2×2`
     (`d3_scan3_matches_params_2x2`, witness `D3Scan3Witness` carrying `D2ScanPremises ∧ D2ScanRun`).
   - Every scan discharges `0 < numWarps ∧ numWarps ≤ 32` from `D3HostLaunch.numWarps_pos_le32`
     (`num_warps = 32`, `fixed.py:596`), proves `Route.ScanGap`, signed `int32` non-overflow under
     total-count `< 2 ^ 31`, and non-vacuous run existence (`d3_three_scans_2x2_exist`).
2. **Transpose (`transpose_kernel`, `fixed.py:50-70, 155-162, 254-261`)** via
   `VeriTile.Dist.Frontend.TritonDist.CdivNumerator` (`eval_numerator`, `eval_numerator_int`):
   - Proves exact non-truncating `tl.cdiv` numerators for **both** `BLOCK_M = 16` and `BLOCK_N = 32`
     as called at `fixed.py:155-162` and `fixed.py:254-261` (`d3_transpose_cdiv_16_exact`,
     `d3_transpose_cdiv_32_exact`, `d3_transpose_cdiv_16_32_exact`).
   - Defines a standalone Lean index-map specification `transposeArray` (`d3_transposeArray_spec`,
     `d3_transposeArray_involutive`, `d3_transpose_2x2_recv_splits`). **Limit:** `transposeArray`
     is a standalone Lean specification and is **not yet linked** to `transpose_kernel`'s compiled
     lowering.
3. **L218 guarded push loop (`for idx in range(pid - 1, splits_per_node, num_pid - 1)`)** via
   `VeriTile.Dist.Frontend.TritonDist.GridStep` (`guard_of_branch`, `guarded_eq`, `step_eq`):
   - Proves under `D3HostLaunch` (`1 < num_pid < 2 ^ 31`) that on any push CTA (`pid ≠ 0`,
     `pid < num_pid`), the generated `if num_pid > 1:` guard evaluates to `true`, the guarded `if`
     equals the unguarded loop body, and the `int32` step evaluates to `num_pid - 1`
     (`d3_pushLoop_gridStep`, `D3PushLoop2x2Spec`). Also includes a literal arithmetic check that
     stride `2 - 1 = 1` from `1 - 1 = 0` enumerates `[0, 1]` (`d3_pushLoop_2x2_visits`).
4. **Metadata exchange (`fixed.py:195-210`) & unified `signal_pad` offsets (`fixed.py:136-139`):**
   - Proves general `signal_pad` layout (`0`, `1 + sn`, `1 + nnodes + i`, `1 + nnodes + lws + lr`)
     is pairwise disjoint, fits inside `D3HostLaunch.signalBufBound` (`2 * nnodes + 2 * lws`), and
     at `nnodes = 2, lws = 2` literally equals `metaSigPad` (`0`), `relaySigPad` (`1 + sn`), and
     `fwdSigPad` (`5 + lr`) (`d3_signalPad_layout_bounds`, `d3_signalPad_2x2_eq`).
   - Proves that `sourceExactRepLaunch`'s 8 CTA-level metadata puts (steps `12..19` of `metaCta r`,
     ascending `v = 0, 1, 2, 3`, `splits` then `offsets`) match the specialized `metaExchangeSlice`
     (`verbatim_metaExchange_lowers r`) in `(dst, nbi, completion)` projection
     (`d3_exchange_cta_loop_matches_verbatim`).

## Honest Scope Boundary
- These are per-phase lemmas proved against `VeriTile`'s verified front-end helpers (`WarpPremise`,
  `CdivNumerator`, `GridStep`) and `RepairedSourceCuts`/`SourceExactLaunch`. They are not yet
  wired into a lowered whole-entry launch: whole-entry elaboration of `SourceCasesFixed.lean.in`,
  linking `transposeArray` to `transpose_kernel`'s lowering, and warp-to-CTA lifting of
  `putmem_signal_nbi_warp` await `#1621` + `#1608`. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedPhases
open VeriTile.Dist VeriTile.Triton
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonDist.CdivNumerator
open VeriTile.Dist.Frontend.TritonDist.GridStep
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open scoped BigOperators

/-! ## 1. Three Prefix Scans (`fixed.py:165, 176, 268`) -/

/-- Scan iteration count `cdiv(cdiv(n, 32), numWarps)` matching `single_block_prefix_sum_kernel_scan_scan`
(`D2:62-63`). -/
abbrev d3ScanIters (n numWarps : Nat) : Nat :=
  VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv
    (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv n 32) numWarps

/-- Exclusive-scan equality to `Finset.range` sum over `Int`. -/
theorem d3_exclScan_eq_sum (x : Nat → Nat) (j : Nat) :
    (Route.exclScan x j : Int) = ∑ m ∈ Finset.range j, (x m : Int) := by
  induction j with
  | zero => simp [Route.exclScan]
  | succ j ih => rw [Route.exclScan, Finset.sum_range_succ, ← ih]; push_cast; rfl

/-- `ForwardingModel.prefixSum` agrees identically with D2 `Route.exclScan`. -/
theorem prefixSum_eq_exclScan (x : Nat → Nat) (j : Nat) :
    prefixSum x j = Route.exclScan x j := by
  induction j with
  | zero => rfl
  | succ j ih => simp [prefixSum, Route.exclScan, ih]

/-- Natural-number table extracted from a signed `int32` scan output array. -/
def scanTable (res : Nat → Int) (k : Nat) : Nat := (res k).toNat

/-- Monotonicity of `Route.exclScan`. -/
private theorem exclScan_mono (x : Nat → Nat) {a b : Nat} (hab : a ≤ b) :
    Route.exclScan x a ≤ Route.exclScan x b := by
  induction b, hab using Nat.le_induction with
  | base => exact Nat.le_refl _
  | succ b _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)

/-- Generic D3 exclusive-scan phase theorem (`MAJOR_ALIGN = 1`, `exclusive = True`):
under `D2ScanPremises` and `D2ScanRun`, every entry `j < n` equals `Route.exclScan x j`,
the extracted table satisfies `Route.ScanGap`, and when the total sum is `< 2 ^ 31` every
entry stays in non-negative signed `int32` range `[0, 2 ^ 31)`. -/
theorem d3_scan_phase_correct (n numWarps : Nat) (x : Nat → Nat)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises n numWarps (d3ScanIters n numWarps) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun n numWarps Bool.true (fun m => (x m : Int)) o1 a1 o2 a2
      (d3ScanIters n numWarps) pFinal res) :
    (∀ j < n, res j = Route.exclScan x j) ∧
    Route.ScanGap (scanTable res) x n ∧
    (Route.exclScan x n < 2 ^ 31 → ∀ j < n, 0 ≤ res j ∧ res j < 2 ^ 31) := by
  have hexact : ∀ j < n, res j = Route.exclScan x j := by
    intro j hj
    dsimp only [d3ScanIters] at hPrem hrun
    rw [d2_scan_majorAlign1_correct n numWarps Bool.true (fun m => (x m : Int))
      o1 a1 o2 a2 hPrem pFinal res hrun j hj,
      d3_exclScan_eq_sum]
    rfl
  refine ⟨hexact, ?_, ?_⟩
  · intro k hk hk1
    simp only [scanTable, hexact k hk, hexact (k + 1) hk1, Int.toNat_natCast, Route.exclScan,
      Nat.le_refl]
  · intro hfit j hj
    rw [hexact j hj]
    have hle := exclScan_mono x (Nat.le_of_lt hj)
    omega

/-- Non-vacuous existence of `D2ScanPremises` and `D2ScanRun` for any D3 scan size `n` under
`D3HostLaunch` (which supplies `numWarps = 32`, hence `0 < numWarps ∧ numWarps ≤ 32`). -/
theorem d3_scan_phase_exists {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (hhost : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof)
    (n : Nat) (x : Nat → Nat) :
    ∃ (pFinal res : Nat → Int),
      D2ScanPremises (α := Int) n nw (d3ScanIters n nw)
        (fun _ _ => exactShflUp) (fun _ _ => allActive)
        (fun _ => exactShflUp) (fun _ => allActive) ∧
      D2ScanRun n nw Bool.true (fun m => (x m : Int))
        (fun _ _ => exactShflUp) (fun _ _ => allActive)
        (fun _ => exactShflUp) (fun _ => allActive)
        (d3ScanIters n nw) pFinal res := by
  obtain ⟨hpos, hle⟩ := hhost.numWarps_pos_le32
  have hprem : D2ScanPremises (α := Int) n nw (d3ScanIters n nw)
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) :=
    { geometry := ⟨by omega, by omega⟩
      warpsBound := hle
      phase1Uniform := fun _ _ _ _ _ _ _ => rfl
      phase1ShflUp := fun _ _ _ _ _ _ _ _ => rfl
      phase2Uniform := fun _ _ _ _ _ => rfl
      phase2ShflUp := fun _ _ _ _ _ _ => rfl }
  obtain ⟨pFinal, res, hrun⟩ :=
    d2_scan_run_exists n nw Bool.true (fun m => (x m : Int))
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive)
      (d3ScanIters n nw)
  exact ⟨pFinal, res, hprem, hrun⟩

/-- **Scan 1 (`fixed.py:165`, per-node input splits scan) at `2×2`:**
on sender `s : Fin 4` and target node `tn : Fin 2`, the `splits_per_node = 2` exclusive scan of
`fun k => p.count s (rankOf tn k)` equals `p.perNodeOffset s (rankOf tn lr)` for every `lr : Fin 2`,
satisfies `Route.ScanGap`, and fits in `p.maxNumToken` under `D3HostLaunch2x2` (`p.FitsRelay`). -/
theorem d3_scan1_matches_params_2x2 (p : Params) (s : Fin 4) (tn : Fin 2)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises 2 32 (d3ScanIters 2 32) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun 2 32 Bool.true
      (fun m => ((if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0 : Nat) : Int))
      o1 a1 o2 a2 (d3ScanIters 2 32) pFinal res) :
    (∀ lr : Fin 2, scanTable res lr.val = p.perNodeOffset s (rankOf tn lr)) ∧
    Route.ScanGap (scanTable res)
      (fun m => if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0) 2 ∧
    Route.exclScan (fun m => if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0) 2 ≤
      p.maxNumToken := by
  let x : Nat → Nat := fun m => if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0
  obtain ⟨hsc, hgap, _⟩ := d3_scan_phase_correct 2 32 x o1 a1 o2 a2 hPrem pFinal res hrun
  refine ⟨fun lr => ?_, hgap, ?_⟩
  · have hval := hsc lr.val lr.isLt
    simp only [scanTable, hval, Int.toNat_natCast]
    rcases fin2_cases lr with rfl | rfl <;>
      simp [x, Route.exclScan, Params.perNodeOffset]
  · have hfit := hhost.fitsRelay s tn
    simpa [x, Route.exclScan] using hfit

/-- **Scan 2 (`fixed.py:176`, global input splits scan) at `2×2`:**
on sender `s : Fin 4` (`has_input_off = False`), the `nsplits = 4` exclusive scan of
`fun d => p.count s d` equals `p.sendOffset s d` for every `d : Fin 4` and satisfies `Route.ScanGap`. -/
theorem d3_scan2_matches_params_2x2 (p : Params) (s : Fin 4)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises 4 32 (d3ScanIters 4 32) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun 4 32 Bool.true
      (fun m => ((if h : m < 4 then p.count s ⟨m, h⟩ else 0 : Nat) : Int))
      o1 a1 o2 a2 (d3ScanIters 4 32) pFinal res) :
    (∀ d : Fin 4, scanTable res d.val = p.sendOffset s d) ∧
    Route.ScanGap (scanTable res) (fun m => if h : m < 4 then p.count s ⟨m, h⟩ else 0) 4 := by
  let x : Nat → Nat := fun m => if h : m < 4 then p.count s ⟨m, h⟩ else 0
  obtain ⟨hsc, hgap, _⟩ := d3_scan_phase_correct 4 32 x o1 a1 o2 a2 hPrem pFinal res hrun
  refine ⟨fun d => ?_, hgap⟩
  simp only [scanTable, hsc d.val d.isLt, Int.toNat_natCast, Params.sendOffset, prefixSum_eq_exclScan]
  rfl

/-- **Scan 3 (`fixed.py:268`, received splits scan) at `2×2`:**
on receiver `d : Fin 4` (`MAJOR_ALIGN = 1`), the `nsplits = 4` exclusive scan of received splits
`fun s => p.count s d` equals `p.recvOffset d s` for every `s : Fin 4` (matching signed S7
`p.compactLayout.recvOffset`) and satisfies `Route.ScanGap`. -/
theorem d3_scan3_matches_params_2x2 (p : Params) (d : Fin 4)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises 4 32 (d3ScanIters 4 32) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun 4 32 Bool.true
      (fun m => ((if h : m < 4 then p.count ⟨m, h⟩ d else 0 : Nat) : Int))
      o1 a1 o2 a2 (d3ScanIters 4 32) pFinal res) :
    (∀ s : Fin 4, scanTable res s.val = p.recvOffset d s) ∧
    Route.ScanGap (scanTable res) (fun m => if h : m < 4 then p.count ⟨m, h⟩ d else 0) 4 := by
  let x : Nat → Nat := fun m => if h : m < 4 then p.count ⟨m, h⟩ d else 0
  obtain ⟨hsc, hgap, _⟩ := d3_scan_phase_correct 4 32 x o1 a1 o2 a2 hPrem pFinal res hrun
  refine ⟨fun s => ?_, hgap⟩
  simp only [scanTable, hsc s.val s.isLt, Int.toNat_natCast, Params.recvOffset, prefixSum_eq_exclScan]
  rfl

/-- Genuine Scan-1 (`fixed.py:165`) witness at `2×2`: carries a real `D2ScanPremises` and
`D2ScanRun` at `num_warps = 32` whose output table equals `p.perNodeOffset s (rankOf tn lr)`,
satisfies `Route.ScanGap`, and fits in `p.maxNumToken`. -/
def D3Scan1Witness (p : Params) (s : Fin 4) (tn : Fin 2) : Prop :=
  ∃ (pFinal res : Nat → Int),
    D2ScanPremises (α := Int) 2 32 (d3ScanIters 2 32)
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) ∧
    D2ScanRun 2 32 Bool.true
      (fun m => ((if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0 : Nat) : Int))
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive)
      (d3ScanIters 2 32) pFinal res ∧
    (∀ lr : Fin 2, scanTable res lr.val = p.perNodeOffset s (rankOf tn lr)) ∧
    Route.ScanGap (scanTable res)
      (fun m => if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0) 2 ∧
    Route.exclScan (fun m => if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0) 2 ≤
      p.maxNumToken

/-- Genuine Scan-2 (`fixed.py:176`) witness at `2×2`: carries a real `D2ScanPremises` and
`D2ScanRun` at `num_warps = 32` whose output table equals `p.sendOffset s d` and satisfies
`Route.ScanGap`. -/
def D3Scan2Witness (p : Params) (s : Fin 4) : Prop :=
  ∃ (pFinal res : Nat → Int),
    D2ScanPremises (α := Int) 4 32 (d3ScanIters 4 32)
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) ∧
    D2ScanRun 4 32 Bool.true
      (fun m => ((if h : m < 4 then p.count s ⟨m, h⟩ else 0 : Nat) : Int))
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive)
      (d3ScanIters 4 32) pFinal res ∧
    (∀ d : Fin 4, scanTable res d.val = p.sendOffset s d) ∧
    Route.ScanGap (scanTable res) (fun m => if h : m < 4 then p.count s ⟨m, h⟩ else 0) 4

/-- Genuine Scan-3 (`fixed.py:268`) witness at `2×2`: carries a real `D2ScanPremises` and
`D2ScanRun` at `num_warps = 32` whose output table equals `p.recvOffset d s` and satisfies
`Route.ScanGap`. -/
def D3Scan3Witness (p : Params) (d : Fin 4) : Prop :=
  ∃ (pFinal res : Nat → Int),
    D2ScanPremises (α := Int) 4 32 (d3ScanIters 4 32)
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) ∧
    D2ScanRun 4 32 Bool.true
      (fun m => ((if h : m < 4 then p.count ⟨m, h⟩ d else 0 : Nat) : Int))
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive)
      (d3ScanIters 4 32) pFinal res ∧
    (∀ s : Fin 4, scanTable res s.val = p.recvOffset d s) ∧
    Route.ScanGap (scanTable res) (fun m => if h : m < 4 then p.count ⟨m, h⟩ d else 0) 4

/-- Bundle witnessing genuine `D2ScanPremises ∧ D2ScanRun` executions of all three D3 scans
(`fixed.py:165, 176, 268`) at `2×2` under `D3HostLaunch2x2`, matching `p.perNodeOffset`,
`p.sendOffset`, and `p.recvOffset` with `Route.ScanGap`. -/
theorem d3_three_scans_2x2_exist (p : Params) {sm sb dm : Nat}
    (hhost : D3HostLaunch2x2 p sm sb dm) :
    (∀ (s : Fin 4) (tn : Fin 2), D3Scan1Witness p s tn) ∧
    (∀ s : Fin 4, D3Scan2Witness p s) ∧
    (∀ d : Fin 4, D3Scan3Witness p d) := by
  refine ⟨fun s tn => ?_, fun s => ?_, fun d => ?_⟩
  · obtain ⟨pFinal, res, hPrem, hrun⟩ :=
      d3_scan_phase_exists hhost.host 2 (fun m => if h : m < 2 then p.count s (rankOf tn ⟨m, h⟩) else 0)
    obtain ⟨heq, hgap, hfit⟩ := d3_scan1_matches_params_2x2 p s tn hhost _ _ _ _ hPrem pFinal res hrun
    exact ⟨pFinal, res, hPrem, hrun, heq, hgap, hfit⟩
  · obtain ⟨pFinal, res, hPrem, hrun⟩ :=
      d3_scan_phase_exists hhost.host 4 (fun m => if h : m < 4 then p.count s ⟨m, h⟩ else 0)
    obtain ⟨heq, hgap⟩ := d3_scan2_matches_params_2x2 p s _ _ _ _ hPrem pFinal res hrun
    exact ⟨pFinal, res, hPrem, hrun, heq, hgap⟩
  · obtain ⟨pFinal, res, hPrem, hrun⟩ :=
      d3_scan_phase_exists hhost.host 4 (fun m => if h : m < 4 then p.count ⟨m, h⟩ d else 0)
    obtain ⟨heq, hgap⟩ := d3_scan3_matches_params_2x2 p d _ _ _ _ hPrem pFinal res hrun
    exact ⟨pFinal, res, hPrem, hrun, heq, hgap⟩

/-! ## 2. Transpose Phase (`transpose_kernel`, `fixed.py:50-70, 155-162, 254-261`) -/

/-- Generic exact `tl.cdiv` numerator check (`CdivNumerator.eval_numerator` and `eval_numerator_int`)
for any literal block size `k ≥ 1`. -/
theorem d3_transpose_cdiv_k_exact {s : BlockState} {a : Op .nat []} {x k : Nat}
    (ha : evalOp a s = some (Tile.scalar x)) (hk : 1 ≤ k) (hsmall : x + (k - 1) < 2 ^ 31) :
    evalOp (numerator a k) s = some (Tile.scalar (x + (k - 1))) ∧
    (∃ y : Nat, evalOp (numerator a k) s = some (Tile.scalar y) ∧
      (y : Int) = (x : Int) + k - 1 ∧ y < 2 ^ 31) := by
  have h1 := eval_numerator ha hk
  obtain ⟨y, hy, hyInt⟩ := eval_numerator_int ha hk
  refine ⟨h1, y, hy, hyInt, ?_⟩
  have heq : y = x + (k - 1) := by
    rw [h1] at hy
    injection hy with ht
    exact congrArg (fun t => t.data PUnit.unit) ht |>.symm
  omega

/-- Exact `tl.cdiv` numerator check for `transpose_kernel`'s `BLOCK_M = 16` call parameter
(`fixed.py:160, 259`). -/
theorem d3_transpose_cdiv_16_exact {s : BlockState} {a : Op .nat []} {x : Nat}
    (ha : evalOp a s = some (Tile.scalar x)) (hsmall : x + 15 < 2 ^ 31) :
    evalOp (numerator a 16) s = some (Tile.scalar (x + 15)) ∧
    (∃ y : Nat, evalOp (numerator a 16) s = some (Tile.scalar y) ∧
      (y : Int) = (x : Int) + 16 - 1 ∧ y < 2 ^ 31) :=
  d3_transpose_cdiv_k_exact ha (by decide) hsmall

/-- Exact `tl.cdiv` numerator check for `transpose_kernel`'s `BLOCK_N = 32` call parameter
(`fixed.py:161, 260`). -/
theorem d3_transpose_cdiv_32_exact {s : BlockState} {a : Op .nat []} {x : Nat}
    (ha : evalOp a s = some (Tile.scalar x)) (hsmall : x + 31 < 2 ^ 31) :
    evalOp (numerator a 32) s = some (Tile.scalar (x + 31)) ∧
    (∃ y : Nat, evalOp (numerator a 32) s = some (Tile.scalar y) ∧
      (y : Int) = (x : Int) + 32 - 1 ∧ y < 2 ^ 31) :=
  d3_transpose_cdiv_k_exact ha (by decide) hsmall

/-- Combined `BLOCK_M = 16` and `BLOCK_N = 32` `tl.cdiv` numerator specification matching both
calls to `transpose_kernel(..., BLOCK_M=16, BLOCK_N=32)` in `fixed.py:155-162` and
`fixed.py:254-261`. -/
def D3TransposeCdivSpec : Prop :=
  (∀ (s : BlockState) (a : Op .nat []) (x : Nat),
    evalOp a s = some (Tile.scalar x) → x + 15 < 2 ^ 31 →
    evalOp (numerator a 16) s = some (Tile.scalar (x + 15)) ∧
    ∃ y : Nat, evalOp (numerator a 16) s = some (Tile.scalar y) ∧
      (y : Int) = (x : Int) + 16 - 1 ∧ y < 2 ^ 31) ∧
  (∀ (s : BlockState) (a : Op .nat []) (x : Nat),
    evalOp a s = some (Tile.scalar x) → x + 31 < 2 ^ 31 →
    evalOp (numerator a 32) s = some (Tile.scalar (x + 31)) ∧
    ∃ y : Nat, evalOp (numerator a 32) s = some (Tile.scalar y) ∧
      (y : Int) = (x : Int) + 32 - 1 ∧ y < 2 ^ 31)

theorem d3_transpose_cdiv_16_32_exact : D3TransposeCdivSpec :=
  ⟨fun _ _ _ ha hsmall => d3_transpose_cdiv_16_exact ha hsmall,
   fun _ _ _ ha hsmall => d3_transpose_cdiv_32_exact ha hsmall⟩

/-- Standalone row-major `M × N → N × M` transpose index map (not yet linked to `transpose_kernel`'s
compiled lowering): element `(i, j)` at flat index `i * N + j` moves to `j * M + i`. -/
def transposeFlatIdx (M N : Nat) (i : Fin M) (j : Fin N) : Fin (N * M) :=
  ⟨j.val * M + i.val, by
    have hi := i.isLt
    have hj := j.isLt
    have h1 : j.val * M + i.val < (j.val + 1) * M := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have h2 : (j.val + 1) * M ≤ N * M := Nat.mul_le_mul_right M hj
    omega⟩

/-- Source flat index `i * N + j` in an `M × N` matrix. -/
def rowMajorIdx (M N : Nat) (i : Fin M) (j : Fin N) : Fin (M * N) :=
  ⟨i.val * N + j.val, by
    have hi := i.isLt
    have hj := j.isLt
    have h1 : i.val * N + j.val < (i.val + 1) * N := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have h2 : (i.val + 1) * N ≤ M * N := Nat.mul_le_mul_right N hi
    omega⟩

/-- Standalone mathematical transpose map on matrix entries:
`(transposeArray M N arr) (j * M + i) = arr (i * N + j)`.
**Limit:** not yet linked to `transpose_kernel`'s lowered AST. -/
def transposeArray (M N : Nat) (arr : Nat → Nat) (k : Nat) : Nat :=
  if M = 0 then 0 else arr ((k % M) * N + k / M)

/-- `transposeArray` places entry `(i, j)` of the `M × N` input at `(j, i)` of the `N × M` output. -/
theorem d3_transposeArray_spec (M N : Nat) (arr : Nat → Nat) (i : Fin M) (j : Fin N) :
    transposeArray M N arr (transposeFlatIdx M N i j).val = arr (rowMajorIdx M N i j).val := by
  have hM : M ≠ 0 := Nat.ne_of_gt (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt)
  simp only [transposeArray, hM, ↓reduceIte, transposeFlatIdx, rowMajorIdx]
  have hmod : (j.val * M + i.val) % M = i.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]
  have hdiv : (j.val * M + i.val) / M = j.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.pos_of_ne_zero hM),
      Nat.div_eq_of_lt i.isLt, Nat.zero_add]
  rw [hmod, hdiv]

/-- Double transpose is the identity on every flat entry `< M * N`. -/
theorem d3_transposeArray_involutive (M N : Nat) (arr : Nat → Nat) (i : Fin M) (j : Fin N) :
    transposeArray N M (transposeArray M N arr) (rowMajorIdx M N i j).val =
      arr (rowMajorIdx M N i j).val := by
  have hval : (transposeFlatIdx N M j i).val = (rowMajorIdx M N i j).val := rfl
  have h2 := d3_transposeArray_spec N M (transposeArray M N arr) j i
  have h3 := d3_transposeArray_spec M N arr i j
  have hrm : (rowMajorIdx N M j i).val = (transposeFlatIdx M N i j).val := rfl
  rw [hval] at h2
  rw [h2, hrm, h3]

/-- Standalone `4 × 1 → 1 × 4` identity check on `transposeArray` (matching `2×2` dimensions
`world_size = 4`, `num_expert_per_rank = 1`, not yet linked to `transpose_kernel`'s lowering). -/
theorem d3_transpose_2x2_recv_splits (arr : Nat → Nat) (s : Fin 4) :
    transposeArray 4 1 arr s.val = arr s.val := by
  have h := d3_transposeArray_spec 4 1 arr s ⟨0, by decide⟩
  simpa [transposeFlatIdx, rowMajorIdx] using h

/-! ## 3. L218 Guarded Push Loop (`GridStep`, `fixed.py:218`) -/

/-- Under `D3HostLaunch` (`1 < num_pid < 2 ^ 31`), on any push CTA (`pid ≠ 0`, `pid < num_pid`):
1. The generated `GridStep.guard` (`num_pid > 1`) evaluates to `true`.
2. Executing `.ifThen (GridStep.guard n) body` equals executing `body` directly.
3. The generated `GridStep.step` (`int32(num_pid - 1)` cast to `uint32`) evaluates to `num_pid - 1`. -/
theorem d3_pushLoop_gridStep {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (hhost : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof)
    {s : BlockState} {pReg nReg : RegName} {k : Nat} (body : List Stmt)
    (hnp : s.numPids k = np)
    (hp : s.regs .nat [] pReg = some (Tile.scalar (s.pids k)))
    (hn : s.regs .nat [] nReg = some (Tile.scalar (s.numPids k)))
    (hbranch : evalOp (.eq .nat .nil (.ref .nat [] pReg) (.constNat 0)) s = some (Tile.scalar Bool.false))
    (hgrid : s.pids k < s.numPids k) :
    evalOp (GridStep.guard nReg) s = some (Tile.scalar Bool.true) ∧
    stepStmt (.ifThen (GridStep.guard nReg) body) s = stepStmts body s ∧
    evalOp (GridStep.step nReg) s = some (Tile.scalar (np - 1)) := by
  obtain ⟨hgt1, hltI32⟩ := hhost.numPid_gridStep_bounds
  refine ⟨GridStep.guard_of_branch hp hn hbranch hgrid,
    GridStep.guarded_eq body hp hn hbranch hgrid, ?_⟩
  rw [← hnp]
  exact GridStep.step_eq hn (hnp ▸ hgt1) (hnp ▸ hltI32)

/-- Universal `GridStep` semantics for the L218 push loop at `num_pid = 2` (`D3HostLaunch2x2`):
for every `BlockState`, register names `pReg`, `nReg`, axis `k`, and loop body `body`,
when `s.numPids k = 2`, `pid ≠ 0`, and `pid < num_pid`, the `GridStep.guard` is `true`,
the guarded `if` equals `body`, and `GridStep.step` evaluates to `1`. -/
def D3PushLoop2x2Spec : Prop :=
  ∀ (s : BlockState) (pReg nReg : RegName) (k : Nat) (body : List Stmt),
    s.numPids k = 2 →
    s.regs .nat [] pReg = some (Tile.scalar (s.pids k)) →
    s.regs .nat [] nReg = some (Tile.scalar (s.numPids k)) →
    evalOp (.eq .nat .nil (.ref .nat [] pReg) (.constNat 0)) s = some (Tile.scalar Bool.false) →
    s.pids k < s.numPids k →
    evalOp (GridStep.guard nReg) s = some (Tile.scalar Bool.true) ∧
    stepStmt (.ifThen (GridStep.guard nReg) body) s = stepStmts body s ∧
    evalOp (GridStep.step nReg) s = some (Tile.scalar 1)

theorem d3_pushLoop_2x2_gridStep (p : Params) {sm sb dm : Nat}
    (hhost : D3HostLaunch2x2 p sm sb dm) : D3PushLoop2x2Spec :=
  fun _ _ _ _ body hnp hp hn hbranch hgrid =>
    d3_pushLoop_gridStep hhost.host body hnp hp hn hbranch hgrid

/-- Literal arithmetic check at `2×2` (`num_pid = 2`, `pid = 1`, `splits_per_node = 2`):
starting at `pid - 1 = 0` with step `num_pid - 1 = 1` enumerates `[0, 1]`. -/
theorem d3_pushLoop_2x2_visits (p : Params) {sm sb dm : Nat}
    (hhost : D3HostLaunch2x2 p sm sb dm) :
    (1 - 1 = 0) ∧ (2 - 1 = 1) ∧
    (List.range 2).map (fun i => (1 - 1) + i * (2 - 1)) = [0, 1] ∧
    (1 < 2 ∧ 2 < 2 ^ 31) :=
  ⟨rfl, rfl, rfl, hhost.host.numPid_gridStep_bounds⟩

/-! ## 4. General `signal_pad` Layout & Metadata Exchange Phase (`fixed.py:136-139, 195-210`) -/

/-- General `signal_pad` word offsets from `all_to_all_vdev_2d_offset_inter_node_fixed.py:136-139`:
- `exchange_meta_signal = signal_pad + 0`
- `per_node_data_signal[sn] = signal_pad + 1 + sn` (`sn < nnodes`)
- `intra_barrier_signal[i] = signal_pad + 1 + nnodes + i` (`i < lws`, unused after C15)
- `fwd_signal[lr] = signal_pad + 1 + nnodes + lws + lr` (`lr < lws`) -/
def sigPadMetaOff : Nat := 0
def sigPadRelayOff (sn : Nat) : Nat := 1 + sn
def sigPadIntraOff (nnodes i : Nat) : Nat := 1 + nnodes + i
def sigPadFwdOff (nnodes lws lr : Nat) : Nat := 1 + nnodes + lws + lr

/-- General `signal_pad` offsets are pairwise disjoint and all fit strictly inside the host-checked
bound `signal_buf.numel() ≥ 2 * nnodes + 2 * local_world_size` (`D3HostLaunch.signalBufBound`)
whenever `nnodes ≥ 1` (derived by `D3HostLaunch.nnodes_ge_one`). -/
theorem d3_signalPad_layout_bounds {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (hhost : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof) :
    (∀ sn < nnodes, sigPadMetaOff ≠ sigPadRelayOff sn) ∧
    (∀ lr < lws, sigPadMetaOff ≠ sigPadFwdOff nnodes lws lr) ∧
    (∀ sn < nnodes, ∀ lr < lws, sigPadRelayOff sn ≠ sigPadFwdOff nnodes lws lr) ∧
    (∀ i < lws, ∀ lr < lws, sigPadIntraOff nnodes i ≠ sigPadFwdOff nnodes lws lr) ∧
    (sigPadMetaOff < sb) ∧
    (∀ sn < nnodes, sigPadRelayOff sn < sb) ∧
    (∀ i < lws, sigPadIntraOff nnodes i < sb) ∧
    (∀ lr < lws, sigPadFwdOff nnodes lws lr < sb) := by
  have hnn := hhost.nnodes_ge_one
  have hlws := hhost.posLocalWorld
  have hsb := hhost.signalBufBound
  refine ⟨fun sn _ => by simp [sigPadMetaOff, sigPadRelayOff]; omega,
    fun lr _ => by simp [sigPadMetaOff, sigPadFwdOff]; omega,
    fun sn hsn lr _ => by simp [sigPadRelayOff, sigPadFwdOff]; omega,
    fun i hi lr _ => by simp [sigPadIntraOff, sigPadFwdOff]; omega,
    by simp [sigPadMetaOff]; omega,
    fun sn hsn => by simp [sigPadRelayOff]; omega,
    fun i hi => by simp [sigPadIntraOff]; omega,
    fun lr hlr => by simp [sigPadFwdOff]; omega⟩

/-- At `2×2` (`nnodes = 2`, `local_world_size = 2`), the general `signal_pad` offset formulas
literally equal `metaSigPad` (`0`), `relaySigPad` (`1 + sn`), and `fwdSigPad` (`5 + lr`) in
`SourceExactLaunch`, with untouched `intra_barrier_signal` at slots `3, 4`. -/
theorem d3_signalPad_2x2_eq (r : Fin 4) :
    (⟨.global r.val, "signal_pad", sigPadMetaOff⟩ : Addr) = metaSigPad r ∧
    (∀ sn : Fin 2, (⟨.global r.val, "signal_pad", sigPadRelayOff sn.val⟩ : Addr) = relaySigPad r sn) ∧
    (∀ lr : Fin 2, (⟨.global r.val, "signal_pad", sigPadFwdOff 2 2 lr.val⟩ : Addr) = fwdSigPad r lr) ∧
    sigPadIntraOff 2 0 = 3 ∧ sigPadIntraOff 2 1 = 4 :=
  ⟨rfl, fun _ => rfl, fun _ => rfl, rfl, rfl⟩

/-- Destination and release-signal projection `(dst, nbi, completion)` of an `.initiate` event,
used to compare the specialized `metaExchangeSlice`'s warp-lowered events
(`verbatim_metaExchange_lowers`) against `sourceExactRepLaunch`'s CTA-loop metadata exchange
(`exactMetaEventsSlice p r 12 8`). -/
def initiateDstAndSig? : Event → Option (List Addr × Bool × Option Bump)
  | .initiate t => some (t.dst, t.nbi, t.completion)
  | _ => none

/-- **Metadata exchange phase projection (`fixed.py:195-210`):**
on every rank `r : Fin 4`, `sourceExactRepLaunch`'s 8 CTA-loop metadata puts (steps `12..19`,
ascending peer `v = 0, 1, 2, 3`, `splits` then `offsets`) match the 8 events lowered from the
specialized `metaExchangeSlice` (`verbatim_metaExchange_lowers r`) in `(dst, nbi, completion)`
projection: length `8`, ascending peer order `v = 0..3`, exact destination addresses
(`recv_splits_offsets[r]` and `recv_splits_offsets[4 + r]`), NBI flag (`true`), and exact release
signal (`signal_pad[0]`, `ADD 1`, `.shmem .release`). (Does not lift warp agents to CTA agents;
that awaits `#1608` reading 4.) -/
theorem d3_exchange_cta_loop_matches_verbatim (p : Params) (r : Fin 4) :
    ((flatEvents (verbatimWarpArgs r) 20
        (metaExchangeSlice "in_splits_offsets" "trans_in_splits_offsets" "recv_splits_offsets"
          "signal_pad" 1 1)
        verbatimWarpBlock).map (List.map initiateDstAndSig?)) =
      some ((exactMetaEventsSlice p r 12 8 (by decide)).map initiateDstAndSig?) := by
  rw [verbatim_metaExchange_lowers r]
  rcases r with ⟨rv, hrv⟩
  interval_cases rv <;> rfl

/-! ## 5. Combined `2×2` Phase Witness (`D3PhaseBundle2x2`) -/

/-- Summary witness collecting all four verified local/communication phase properties at `2×2`
under `D3HostLaunch2x2`:
1. Genuine `D2ScanPremises ∧ D2ScanRun` executions of all three exclusive scans
   (`fixed.py:165, 176, 268`) matching `p.perNodeOffset`, `p.sendOffset`, and `p.recvOffset`
   with `Route.ScanGap` (at `num_warps = 32` from `D3HostLaunch`).
2. `CdivNumerator` exactness for both `BLOCK_M = 16` and `BLOCK_N = 32` (`D3TransposeCdivSpec`,
   matching `fixed.py:155-162, 254-261`), plus the standalone `transposeArray` `4 × 1` identity
   (not yet linked to `transpose_kernel`'s lowering).
3. Universal `GridStep` guard/body/step semantics (`D3PushLoop2x2Spec`) for the L218 push loop
   at `num_pid = 2`.
4. Unified `signal_pad` offsets (`0, 1+sn, 5+lr`) matching `metaSigPad`/`relaySigPad`/`fwdSigPad`,
   and `(dst, nbi, completion)` projection match between the specialized `metaExchangeSlice` and
   `sourceExactRepLaunch`'s 8 CTA-loop metadata puts. -/
def D3PhaseBundle2x2 (p : Params) : Prop :=
  (∀ (s : Fin 4) (tn : Fin 2), D3Scan1Witness p s tn) ∧
  (∀ s : Fin 4, D3Scan2Witness p s) ∧
  (∀ d : Fin 4, D3Scan3Witness p d) ∧
  D3TransposeCdivSpec ∧
  (∀ (arr : Nat → Nat) (s : Fin 4), transposeArray 4 1 arr s.val = arr s.val) ∧
  D3PushLoop2x2Spec ∧
  (∀ r : Fin 4,
    (⟨.global r.val, "signal_pad", sigPadMetaOff⟩ : Addr) = metaSigPad r ∧
    (∀ sn : Fin 2, (⟨.global r.val, "signal_pad", sigPadRelayOff sn.val⟩ : Addr) = relaySigPad r sn) ∧
    (∀ lr : Fin 2, (⟨.global r.val, "signal_pad", sigPadFwdOff 2 2 lr.val⟩ : Addr) = fwdSigPad r lr)) ∧
  (∀ r : Fin 4,
    ((flatEvents (verbatimWarpArgs r) 20
        (metaExchangeSlice "in_splits_offsets" "trans_in_splits_offsets" "recv_splits_offsets"
          "signal_pad" 1 1)
        verbatimWarpBlock).map (List.map initiateDstAndSig?)) =
      some ((exactMetaEventsSlice p r 12 8 (by decide)).map initiateDstAndSig?))

theorem d3PhaseBundle2x2_holds (p : Params) {sm sb dm : Nat}
    (hhost : D3HostLaunch2x2 p sm sb dm) :
    D3PhaseBundle2x2 p := by
  obtain ⟨h1, h2, h3⟩ := d3_three_scans_2x2_exist p hhost
  exact ⟨h1, h2, h3,
    d3_transpose_cdiv_16_32_exact,
    fun arr s => d3_transpose_2x2_recv_splits arr s,
    d3_pushLoop_2x2_gridStep p hhost,
    fun r => ⟨(d3_signalPad_2x2_eq r).1, (d3_signalPad_2x2_eq r).2.1, (d3_signalPad_2x2_eq r).2.2.1⟩,
    fun r => d3_exchange_cta_loop_matches_verbatim p r⟩

/-! ## 6. Axiom & Trust Audits -/

#axiomsClean d3_scan_phase_correct
#axiomsClean d3_scan_phase_exists
#axiomsClean d3_scan1_matches_params_2x2
#axiomsClean d3_scan2_matches_params_2x2
#axiomsClean d3_scan3_matches_params_2x2
#axiomsClean d3_three_scans_2x2_exist
#axiomsClean d3_transpose_cdiv_k_exact
#axiomsClean d3_transpose_cdiv_16_exact
#axiomsClean d3_transpose_cdiv_32_exact
#axiomsClean d3_transpose_cdiv_16_32_exact
#axiomsClean d3_transposeArray_spec
#axiomsClean d3_transposeArray_involutive
#axiomsClean d3_transpose_2x2_recv_splits
#axiomsClean d3_pushLoop_gridStep
#axiomsClean d3_pushLoop_2x2_gridStep
#axiomsClean d3_pushLoop_2x2_visits
#axiomsClean d3_signalPad_layout_bounds
#axiomsClean d3_signalPad_2x2_eq
#axiomsClean d3_exchange_cta_loop_matches_verbatim
#axiomsClean d3PhaseBundle2x2_holds

#print_trust_assumptions d3_scan_phase_correct
#print_trust_assumptions d3_three_scans_2x2_exist
#print_trust_assumptions d3_transpose_cdiv_16_32_exact
#print_trust_assumptions d3_pushLoop_gridStep
#print_trust_assumptions d3_signalPad_layout_bounds
#print_trust_assumptions d3_exchange_cta_loop_matches_verbatim
#print_trust_assumptions d3PhaseBundle2x2_holds

end VeriTile.Bench.MoeAllToAllInterNode.RepairedPhases
