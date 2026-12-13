import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceNegative
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedPhases
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D3 (`all_to_all_vdev_2d_offset_inter_node`) Compiled Slices, Source-Exact Launch, & Negative Controls (`#1534`)

Exercises ONLY public exports (**zero `open private`**) of:
- `Proofs/RepairedSourceCuts.lean` (14 compiled repaired source slices: 11 verbatim + 3 specialized,
  with `flatEvents` lowering lemmas on 11 of the 14 — including `verbatim_metaExchange_lowers` —
  plus single-call primitive bodies and a 17-entry C1–C15/H1–H2 source-to-step map)
- `Proofs/RepairedSourceLaunch.lean` (`D3HostLaunch` deriving `nnodes ≥ 1`, `1 ≤ nsplits < 2^31`,
  `num_warps = 32`, `1 < num_pid < 2^31`, `D3HostLaunch2x2`, and `repairedSliceLaunch` /
  `repairedSliceDropRelayLaunch`)
- `Proofs/RepairedSourceCorresp.lean` & `Proofs/RepairedSourceNegative.lean` (model-level transfer
  via `SliceSim` and C4 drop-relay / C2 syntactic drop-quiet controls)
- `Proofs/SourceExactLaunch.lean`, `Proofs/SourceExactInv.lean`, `Proofs/SourceExactHB.lean`,
  `Proofs/SourceExactProofs.lean`, `Proofs/SourceExactCuts.lean` (source-faithful launch closing
  divergences 1–3: unified `"signal_pad"` + `"recv_splits_offsets"`, single `exchange_meta_signal`
  `ADD 1 × 8` / `EQ 8`, `fwd_signal` `SET 1` / `EQ 1`, direct kernel-checked event-for-event match
  to all 10 non-data-put verbatim compiled slices, and full `K = 1` / `K = 2` / sequential reuse
  bundle parameterized by `D3HostLaunch2x2` at arbitrary `reach : ShmemReach`)
- `Proofs/SourceExactNegative.lean` (4 launch-level single-repair negative controls on
  `sourceExactLaunch`: dropping C4 relay wait, C2 Hop-1 `quiet`, C11 Hop-2 `quiet`, or C12
  `fwd_signal` `EQ 1` wait each breaks `DRF`, `Safe`, and `ImplementsAll`, contrasted with
  `sourceExact_neg_positive` on the identical fixture)
- `Proofs/RepairedPhases.lean` & `Proofs/RepairedSourceCompose.lean` (local phase lemmas for the
  three D2 scans with `D2ScanPremises ∧ D2ScanRun` witnesses, `transpose_kernel` `BLOCK_M = 16` /
  `BLOCK_N = 32` `CdivNumerator` exactness + standalone `transposeArray` index map, L218 push loop
  universal `GridStep` semantics, general `signal_pad` layout & CTA-loop exchange `(dst, nbi,
  completion)` projection, plus the option-(b) launch-equality packaging skeleton
  `LaunchEqualsSourceExactModel` — **not** `rfl`-dischargeable for the real lowered source)

## Trust-Assumption Audit Note (Why `#print_trust_assumptions` Pins `none` Today)
`#guard_msgs` pins `#print_trust_assumptions: none` on the headline theorems below. That `none`
is a **consequence of this model's current abstractions**, not a claim that the lowered source
eliminates these premises:
- **`simt_region_handoff`:** in `fixed.py`, the SIMT region sits only on the `rank_in_row = False`
  arm (unused under `rank_in_row = True`), and the 4 local compute segments (`buildMetaSeg`,
  `exactComputeOutMetaSeg`, `readMetaForPushSeg`, `localCopySeg`) are abstract.
- **`warp_quiet_completes_warp_calls`:** metadata puts in `sourceExactLaunch` are CTA-level
  (divergence 4), and `warp_quiet_completes_warp_calls` is not on `main` (awaits `#1608` reading 4).
- **A9 (`grid_barrier_cooperative_sync`):** the cooperative grid barrier is modeled as an explicit
  `gridBar` counter (`gridBar r`), and A9 is not used by any bench on `main`.
These premises are expected to appear once the real lowered `SourceCasesFixed.lean.in` source is
discharged on top of `#1621`/`#1608`.

## Honest Scope Boundary
Divergences (1)–(3) are closed on `sourceExactLaunch`, and local phase lemmas plus the option-(b)
launch-equality packaging skeleton (`LaunchEqualsSourceExactModel`) are proved. What still awaits
`#1621`/`#1608` (frontend reading 3/4) is: whole-entry elaboration of `SourceCasesFixed.lean.in`
and a real phase-sequence launch that consumes the phase lemmas (option (a) of review `7679707019`),
linking `transposeArray` to `transpose_kernel`'s lowering, divergence (4) warp-level
`putmem_signal_nbi_warp` lifting inside the whole launch, and lowering the 3 dynamic-load
data-put slices (`hop1PutSlice`, `c11FwdPutSlice`, `c13PullSlice`). -/

namespace VeriTile.Tests.Dist.D3WholeLaunch

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCorresp
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceNegative
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedPhases
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Concrete asymmetric 2-node × 2-local-rank fixture (`H = 2`, `maxNumToken = 4`, dirty signals) -/

def sampleCount : Fin 4 → Fin 4 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨0, _⟩, ⟨2, _⟩ => 1
  | ⟨0, _⟩, ⟨3, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨2, _⟩ => 3
  | ⟨1, _⟩, ⟨3, _⟩ => 1
  | ⟨2, _⟩, ⟨0, _⟩ => 2
  | ⟨2, _⟩, ⟨1, _⟩ => 1
  | ⟨2, _⟩, ⟨2, _⟩ => 1
  | ⟨2, _⟩, ⟨3, _⟩ => 0
  | ⟨3, _⟩, ⟨0, _⟩ => 1
  | ⟨3, _⟩, ⟨1, _⟩ => 0
  | ⟨3, _⟩, ⟨2, _⟩ => 2
  | ⟨3, _⟩, ⟨3, _⟩ => 0

def sampleParams : Params where
  H := 2
  maxNumToken := 4
  count := sampleCount

theorem sampleParams_fits : sampleParams.FitsRelay := by
  intro s tn
  fin_cases s <;> fin_cases tn <;> decide

theorem sampleHostLaunch :
    D3HostLaunch2x2 sampleParams 40 8 (7 * (sampleParams.maxNumToken * sampleParams.H)) :=
  D3HostLaunch2x2.canonical sampleParams (by decide) sampleParams_fits

def sentinelAddr : Addr := ⟨.global 1, "sentinel", 0⟩

theorem sentinelAddr_not_written (K : Nat) : ¬ WrittenCell K sampleParams sentinelAddr := by
  intro h
  rcases h with ⟨r, d, h1 | h1 | h1 | h1⟩ | ⟨l, _, d, s, h1 | h1⟩ | ⟨r, idx, h1⟩ |
      ⟨l, _, s, d, k, _, h1 | h1⟩ | ⟨s, d, k, _, h1⟩
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, perNodeOffCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, inOffCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, outSplitsCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, outOffCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, recvSplitsCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, recvOffsetsCell] at hr
  · have hr := congrArg Addr.region h1; unfold sigCellOf at hr; split_ifs at hr <;>
      simp [sentinelAddr, metaSigCell, relaySigCell, fwdSigCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, Params.relayDataCell, relayCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, Params.recvDataCell, recvCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, Params.outputDataCell, outputCell] at hr

noncomputable def dirtySampleInit : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      match q.space, q.region, q.offset with
      | .global 0, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 0 ⟨off, h⟩) else .of .nat 0
      | .global 1, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 1 ⟨off, h⟩) else .of .nat 0
      | .global 2, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 2 ⟨off, h⟩) else .of .nat 0
      | .global 3, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 3 ⟨off, h⟩) else .of .nat 0
      | .global _, { name := "meta_signal" }, _ => .of .nat 99
      | .global _, { name := "relay_signal" }, _ => .of .nat 42
      | .global _, { name := "fwd_signal" }, _ => .of .nat 7
      | .global _, { name := "signal_pad" }, 3 => .of .nat 555
      | .global _, { name := "signal_pad" }, 4 => .of .nat 666
      | .global _, { name := "signal_pad" }, _ => .of .nat 77
      | .global 0, { name := "input" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "input" }, 1 => .of .bf16 (some 13)
      | .global 0, { name := "input" }, 4 => .of .bf16 (some 17)
      | .global 0, { name := "input" }, 5 => .of .bf16 (some 19)
      | .global 0, { name := "input" }, 6 => .of .bf16 (some 23)
      | .global 0, { name := "input" }, 7 => .of .bf16 (some 29)
      | .global 0, { name := "input" }, 10 => .of .bf16 (some 31)
      | .global 0, { name := "input" }, 11 => .of .bf16 (some 37)
      | .global 1, { name := "input" }, 6 => .of .bf16 (some 41)
      | .global 1, { name := "input" }, 7 => .of .bf16 (some 43)
      | .global 3, { name := "input" }, 0 => .of .bf16 (some 53)
      | .global 3, { name := "input" }, 1 => .of .bf16 (some 59)
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      | _, _, _ => .of .bf16 (some 7) }

theorem dirtySampleInit_valid : ValidInit sampleParams dirtySampleInit := by
  intro s d
  fin_cases s <;> fin_cases d <;> rfl

/-! ## 2. Verbatim Compiled Repaired Source Slices + C1–C15 Map Check -/

theorem d3_repaired_slices_lower (r : Fin 4) (tn : Fin 2) :
    repairStepMap.length = 17 ∧
    (flatEvents (verbatimSliceArgs r 1) 6 (hop1PushTailSlice "signal_pad" 2)
      (verbatimBlock 1 (relayOf r tn).val)).map hasDeliveredWait = some Bool.true ∧
    (flatEvents (verbatimSliceArgs r 1) 6 (hop1PushTailNoQuietSlice "signal_pad" 2)
      (verbatimBlock 1 (relayOf r tn).val)).map hasDeliveredWait = some Bool.false ∧
    (flatEvents (verbatimSliceArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2) (verbatimBlock 0)).isSome = Bool.true ∧
    (flatEvents (verbatimSliceArgs r 0) 6 (c12C14WaitsSlice "signal_pad" 2) (verbatimBlock 0)).isSome = Bool.true ∧
    (flatEvents (verbatimSliceArgs r 0) 6 (gr2Slice "grid_barrier_signal") (verbatimBlock 0)).isSome = Bool.true ∧
    (flatEvents (verbatimSliceArgs r 0) 8 (closeBarSlice "grid_barrier_signal") (verbatimBlock 0)).isSome = Bool.true := by
  refine ⟨rfl, hop1PushTail_has_quiet r tn, (hop1PushTailNoQuiet_lacks_quiet r tn).2, ?_, ?_, ?_, ?_⟩
  · rw [verbatim_c4RelayWait_lowers r]; rfl
  · simpa using congrArg Option.isSome (verbatim_c12C14Waits_lowers r 0)
  · simpa using congrArg Option.isSome (verbatim_gr2_lowers r 0)
  · rw [(verbatim_closeBar_lowers r).1]; rfl

/-! ## 3. Full Primitive-Body Launch Judgment Bundles (`K = 1` & `K = 2`, `.ownRank` & `.global`) -/

theorem d3_whole_launch_ownRank_k1 :
    SoundLaunch (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites) ∧
    DRF (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    (∀ sched final, Run (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites)
      ((repairedSliceSingleLaunch .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final →
      ¬ Fault (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Completes (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (repairedSliceSingleLaunch .ownRank sampleParams putCellWrites) dirtySampleInit
      (Postcondition 1 sampleParams dirtySampleInit) :=
  repairedSlice_single_bundle .ownRank sampleParams putCellWrites sampleHostLaunch dirtySampleInit_valid

theorem d3_whole_launch_ownRank_k2 :
    SoundLaunch (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites) ∧
    DRF (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Completes (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit
      (Postcondition 2 sampleParams dirtySampleInit) :=
  repairedSlice_two_launch_reuse .ownRank sampleParams putCellWrites sampleHostLaunch dirtySampleInit_valid

theorem d3_whole_launch_global_k1 :
    SoundLaunch (repairedSliceSingleLaunch .global sampleParams putCellWrites) ∧
    DRF (repairedSliceSingleLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    (∀ sched final, Run (repairedSliceSingleLaunch .global sampleParams putCellWrites)
      ((repairedSliceSingleLaunch .global sampleParams putCellWrites).initial dirtySampleInit) sched final →
      ¬ Fault (repairedSliceSingleLaunch .global sampleParams putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (repairedSliceSingleLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    Completes (repairedSliceSingleLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (repairedSliceSingleLaunch .global sampleParams putCellWrites) dirtySampleInit
      (Postcondition 1 sampleParams dirtySampleInit) :=
  repairedSlice_single_bundle .global sampleParams putCellWrites sampleHostLaunch dirtySampleInit_valid

theorem d3_whole_launch_global_k2 :
    SoundLaunch (repairedSliceLaunch 2 .global sampleParams putCellWrites) ∧
    DRF (repairedSliceLaunch 2 .global sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (repairedSliceLaunch 2 .global sampleParams putCellWrites) dirtySampleInit ∧
    Completes (repairedSliceLaunch 2 .global sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (repairedSliceLaunch 2 .global sampleParams putCellWrites) dirtySampleInit
      (Postcondition 2 sampleParams dirtySampleInit) :=
  repairedSlice_two_launch_reuse .global sampleParams putCellWrites sampleHostLaunch dirtySampleInit_valid

/-! ## 4. Concrete BF16 `AllToAllV` Readback, P8, C8, and Sentinel Framing (`.ownRank`) -/

theorem d3_whole_launch_concrete_readback_k2
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites)
      ((repairedSliceLaunch 2 .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    (hcomp : Complete final) :
    AllToAllV sampleParams.compactLayout (inputTensor sampleParams dirtySampleInit)
      (outputTensor sampleParams final.mem) ∧
    CountsAgree 1 sampleParams final.mem ∧
    OffsetsAgree 1 sampleParams final.mem ∧
    outputTensor sampleParams final.mem 0 (0, ⟨0, by decide⟩) = 11 ∧
    outputTensor sampleParams final.mem 0 (0, ⟨1, by decide⟩) = 13 ∧
    outputTensor sampleParams final.mem 1 (1, ⟨0, by decide⟩) = 17 ∧
    outputTensor sampleParams final.mem 1 (1, ⟨1, by decide⟩) = 19 ∧
    outputTensor sampleParams final.mem 2 (0, ⟨0, by decide⟩) = 23 ∧
    outputTensor sampleParams final.mem 2 (0, ⟨1, by decide⟩) = 29 ∧
    outputTensor sampleParams final.mem 3 (1, ⟨0, by decide⟩) = 31 ∧
    outputTensor sampleParams final.mem 3 (1, ⟨1, by decide⟩) = 37 ∧
    outputTensor sampleParams final.mem 2 (3, ⟨0, by decide⟩) = 41 ∧
    outputTensor sampleParams final.mem 2 (3, ⟨1, by decide⟩) = 43 ∧
    outputTensor sampleParams final.mem 0 (3, ⟨0, by decide⟩) = 53 ∧
    outputTensor sampleParams final.mem 0 (3, ⟨1, by decide⟩) = 59 ∧
    final.mem.cell (metaSigCell 3 0 0) = .of .nat 1 ∧
    final.mem.cell (relaySigCell 2 0) = .of .nat 1 ∧
    final.mem.cell (fwdSigCell 3 0) = .of .nat 1 ∧
    final.mem.cell sentinelAddr = .of .bf16 (some 97) := by
  obtain ⟨hp8, _, _, ha2a, hsigs, hframe⟩ :=
    repairedSlice_post 2 (by decide) .ownRank sampleParams putCellWrites sampleHostLaunch dirtySampleInit_valid hrun hcomp
  obtain ⟨hca, hoa⟩ := hp8 1 (by decide)
  refine ⟨ha2a, hca, hoa, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 0 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 0 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 1 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 1 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 2 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 2 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 3 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 3 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 1 2 2 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 1 2 2 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 3 0 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 3 0 0 (by decide) ⟨1, by decide⟩
  · simpa [sigCellOf] using hsigs 3 ⟨0, by decide⟩
  · simpa [sigCellOf] using hsigs 2 ⟨8, by decide⟩
  · simpa [sigCellOf] using hsigs 3 ⟨10, by decide⟩
  · exact hframe sentinelAddr (sentinelAddr_not_written 2)

theorem d3_whole_launch_c8_shmem_only :
    ∀ sched final, Run (repairedSliceLaunch 2 .ownRank sampleParams putCellWrites)
        ((repairedSliceLaunch 2 .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final →
      ∀ x ∈ final.history, ∀ (r : Fin 4) (idx : Fin 12),
        ¬ x.access (sigCellOf r idx) .store .plain :=
  repairedSlice_c8_zeroing_shmem_only 2 .ownRank sampleParams putCellWrites sampleHostLaunch dirtySampleInit_valid

/-! ## 5. Must-Fail Controls on the Primitive-Body Launch (`.ownRank` and `.global`) -/

theorem d3_whole_launch_drop_relay_control_ownRank :
    SoundLaunch (repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites) ∧
    (∃ sched final,
      Run (repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites)
        ((repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites).initial noIntraNegInit) sched final ∧
      DataRace (repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites) final.history) ∧
    ¬ DRF (repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites) noIntraNegInit ∧
    ¬ Safe (repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites) noIntraNegInit ∧
    ¬ ImplementsAll (repairedSliceDropRelayLaunch 1 .ownRank noIntraNegParams putCellWrites) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) ∧
    ImplementsAll (repairedSliceSingleLaunch .ownRank noIntraNegParams putCellWrites) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) :=
  ⟨repairedSliceDropRelayLaunch_sound 1 .ownRank noIntraNegParams putCellWrites,
   repairedSliceDropRelay_race .ownRank putCellWrites,
   repairedSliceDropRelay_not_drf .ownRank putCellWrites,
   repairedSliceDropRelay_not_safe .ownRank putCellWrites,
   repairedSliceDropRelay_not_implements_all .ownRank putCellWrites,
   (repairedSlice_noIntraNeg_positive .ownRank putCellWrites).2.2.2.2⟩

theorem d3_whole_launch_drop_relay_control_global :
    SoundLaunch (repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites) ∧
    (∃ sched final,
      Run (repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites)
        ((repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites).initial noIntraNegInit) sched final ∧
      DataRace (repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites) final.history) ∧
    ¬ DRF (repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites) noIntraNegInit ∧
    ¬ Safe (repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites) noIntraNegInit ∧
    ¬ ImplementsAll (repairedSliceDropRelayLaunch 1 .global noIntraNegParams putCellWrites) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) ∧
    ImplementsAll (repairedSliceSingleLaunch .global noIntraNegParams putCellWrites) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) :=
  ⟨repairedSliceDropRelayLaunch_sound 1 .global noIntraNegParams putCellWrites,
   repairedSliceDropRelay_race .global putCellWrites,
   repairedSliceDropRelay_not_drf .global putCellWrites,
   repairedSliceDropRelay_not_safe .global putCellWrites,
   repairedSliceDropRelay_not_implements_all .global putCellWrites,
   (repairedSlice_noIntraNeg_positive .global putCellWrites).2.2.2.2⟩

/-! ## 6. Host Contract Derivations, `metaExchangeSlice`, & Local Phase Lemmas (`RepairedPhases`) -/

theorem d3_host_launch_derivations
    {nnodes lws ws nep ns npid nw H maxTok sMeta sSig sData mGrid rc cg pr dc}
    (h : D3HostLaunch nnodes lws ws nep ns npid nw H maxTok sMeta sSig sData mGrid rc cg pr dc) :
    1 ≤ nnodes ∧ ws = nnodes * lws ∧ 1 ≤ ns ∧ ns < 2 ^ 31 ∧
      (0 < nw ∧ nw ≤ 32) ∧ (1 < npid ∧ npid < 2 ^ 31) :=
  ⟨h.nnodes_ge_one, h.world_eq, h.nsplits_bounds.1, h.nsplits_bounds.2,
   h.numWarps_pos_le32, h.numPid_gridStep_bounds⟩

theorem d3_metaExchange_slice_lowers (r : Fin 4) :
    (flatEvents (verbatimWarpArgs r) 20
      (metaExchangeSlice "in_splits_offsets" "trans_in_splits_offsets" "recv_splits_offsets"
        "signal_pad" 1 1)
      verbatimWarpBlock).map List.length = some 8 := by
  rw [verbatim_metaExchange_lowers r]; rfl

theorem d3_sourceExact_sound (reach : ShmemReach) :
    SoundLaunch (sourceExactSingleLaunch reach sampleParams putCellWrites) :=
  sourceExactRepLaunch_sound 1 reach sampleParams putCellWrites

theorem d3_repaired_phases_2x2 : D3PhaseBundle2x2 sampleParams :=
  d3PhaseBundle2x2_holds sampleParams sampleHostLaunch

/-! ## 7. Public Axiom & Pinned Trust Audits (`#guard_msgs`) -/

#axiomsClean sampleHostLaunch
#axiomsClean d3_host_launch_derivations
#axiomsClean d3_repaired_slices_lower
#axiomsClean d3_metaExchange_slice_lowers
#axiomsClean d3_whole_launch_ownRank_k1
#axiomsClean d3_whole_launch_ownRank_k2
#axiomsClean d3_whole_launch_global_k1
#axiomsClean d3_whole_launch_global_k2
#axiomsClean d3_whole_launch_concrete_readback_k2
#axiomsClean d3_whole_launch_c8_shmem_only
#axiomsClean d3_whole_launch_drop_relay_control_ownRank
#axiomsClean d3_whole_launch_drop_relay_control_global
#axiomsClean d3_sourceExact_sound
#axiomsClean d3_repaired_phases_2x2

/-- info: Trust assumptions used by d3_repaired_phases_2x2:
  none -/
#guard_msgs in
#print_trust_assumptions d3_repaired_phases_2x2

/-- info: Trust assumptions used by d3_sourceExact_sound:
  none -/
#guard_msgs in
#print_trust_assumptions d3_sourceExact_sound

#print_trust_assumptions d3_repaired_slices_lower
#print_trust_assumptions d3_metaExchange_slice_lowers
#print_trust_assumptions d3_whole_launch_ownRank_k1
#print_trust_assumptions d3_whole_launch_ownRank_k2
#print_trust_assumptions d3_whole_launch_global_k1
#print_trust_assumptions d3_whole_launch_global_k2

end VeriTile.Tests.Dist.D3WholeLaunch
