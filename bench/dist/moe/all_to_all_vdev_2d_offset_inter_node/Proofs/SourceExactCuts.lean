-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: Verbatim compiled-slice event-for-event equality for all 10 lowered slices and D3HostLaunch2x2-parameterized headline bundles for sourceExactRepLaunch (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceLaunch
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactProofs
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Source-Exact D3 Verbatim Compiled-Slice Equality & `D3HostLaunch2x2` Bundles (`#1534`)

Bridges `sourceExactRepLaunch` (which eliminates Divergences 1, 2, and 3: unified `"signal_pad"` &
`"recv_splits_offsets"`, exact `SET 1` / `EQ 1` forward signal, and single `exchange_meta_signal`
counter `ADD 1 × 8` / `EQ 8`) directly to:
1. All **10** compiled verbatim slices of `all_to_all_vdev_2d_offset_inter_node_fixed.py` in
   `RepairedSourceCuts.lean` via kernel-checked `projectFlat` event-list equality
   (`sourceExact_matches_all_10_verbatim_slices`), and
2. `D3HostLaunch2x2` (carrying derived `nnodes ≥ 1` and `1 ≤ nsplits < 2 ^ 31`, `#1534` comment
   `7665501236`), exporting the headline bundles `sourceExact_single_bundle` (`K = 1`),
   `sourceExact_two_launch_reuse` (`K = 2`), and `sourceExact_sequential_bundle` (sequential
   2-launch reuse from dirty `"signal_pad"` `8 / 1 / 1`) at arbitrary `reach : ShmemReach`
   (including `.ownRank` and `.global`).

## Honest Scope Boundary (Awaiting `#1621` / `#1608`)
- Divergence (4) (`putmem_signal_nbi_warp` vs. CTA block meta puts), whole-entry elaboration of
  `SourceCasesFixed.lean.in`, and abstract local compute segments (`buildMetaSeg`,
  `exactComputeOutMetaSeg`, `readMetaForPushSeg`, `localCopySeg`) remain open pending `#1621` +
  `#1608`. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceExactCuts
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs

set_option maxRecDepth 24000
set_option maxHeartbeats 60000000

/-! ## 1. Event-for-Event Equality to All 10 Lowered Verbatim Slices (`RepairedSourceCuts`) -/

/-- Event list extracted from `projectFlat` starting at an explicit `Cursor` state (allowing
non-zero `teamPhase`, `gridPhase`, and `deliveredCount` for mid-launch slices). -/
noncomputable def flatEventsFrom (args : VeriTile.Dist.Frontend.TritonDist.LaunchArgs) (cuts : Nat)
    (c : VeriTile.Dist.Frontend.TritonDist.Cursor) (st : BlockState) :
    Option (List Event) :=
  (VeriTile.Dist.Frontend.TritonDist.projectFlat args cuts c st).map fun items =>
    items.filterMap fun
      | .inr e => some e.event
      | .inl _ => none

private theorem exact_hop1PushTail_ground (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (hop1PushTailSlice "signal_pad" 2).start with deliveredCount := 2 }
      (verbatimBlock 1 (relayOf r 0).val) =
      some [
        .fence .plain,
        .wait (.delivered (pushCta r)) .ge 2 (.shmem .acquire),
        .fence (.shmem .release),
        .bump ⟨.word (relaySigPad (relayOf r 0) (nodeOf r)), .add, 1, .shmem .release⟩
      ] ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (hop1PushTailSlice "signal_pad" 2).start with deliveredCount := 4 }
      (verbatimBlock 1 (relayOf r 1).val) =
      some [
        .fence .plain,
        .wait (.delivered (pushCta r)) .ge 4 (.shmem .acquire),
        .fence (.shmem .release),
        .bump ⟨.word (relaySigPad (relayOf r 1) (nodeOf r)), .add, 1, .shmem .release⟩
      ] := by
  constructor <;> (rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)

private theorem exact_c11QuietSignal_ground (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 0) 6
      { (c11QuietSignalSlice "signal_pad" 2).start with deliveredCount := 4 }
      (verbatimBlock 0) =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨.word (fwdSigPad (rankOf (nodeOf r) 0) (localRankOf r)), .set, 1, .shmem .release⟩,
        .bump ⟨.word (fwdSigPad (rankOf (nodeOf r) 1) (localRankOf r)), .set, 1, .shmem .release⟩
      ] := by
  rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl

private theorem exact_gr2_ground (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 0) 6
      { (gr2Slice "grid_barrier_signal").start with gridPhase := 1, deliveredCount := 4 }
      (verbatimBlock 0) =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
        .fence .plain
      ] ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (gr2Slice "grid_barrier_signal").start with gridPhase := 1, deliveredCount := 4 }
      (verbatimBlock 1) =
      some [
        .wait (.delivered (pushCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
        .fence .plain
      ] := by
  constructor <;> (rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)

private theorem exact_closeBar_ground (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 0) 8
      { (closeBarSlice "grid_barrier_signal").start with teamPhase := 1, gridPhase := 2, deliveredCount := 4 }
      (verbatimBlock 0) =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 6 (.atomic .gpu .acquire),
        .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 8 (.shmem .acquire)
      ] ∧
    flatEventsFrom (verbatimSliceArgs r 1) 8
      { (closeBarSlice "grid_barrier_signal").start with gridPhase := 2, deliveredCount := 4 }
      (verbatimBlock 1) =
      some [
        .wait (.delivered (pushCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 6 (.atomic .gpu .acquire)
      ] := by
  constructor <;> (rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)

theorem exact_c8Zero_matches_verbatim (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 10 (c8ZeroSlice "signal_pad" 2) (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 0 5 (by decide)) :=
  (verbatim_c8Zero_lowers r).trans rfl

theorem exact_openPeBar_matches_verbatim (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 openPeBarSlice (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 5 3 (by decide)) :=
  (verbatim_openPeBar_lowers r).trans rfl

theorem exact_gr1_matches_verbatim (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 (gr1Slice "grid_barrier_signal") (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 8 4 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 1) 6 (gr1Slice "grid_barrier_signal") (verbatimBlock 1) =
      some (exactPushEventsSlice p r 0 4 (by decide)) :=
  ⟨(verbatim_gr1_lowers r 0).trans rfl, (verbatim_gr1_lowers r 1).trans rfl⟩

theorem exact_hop1PushTail_matches_verbatim (p : Params) (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (hop1PushTailSlice "signal_pad" 2).start with deliveredCount := 2 }
      (verbatimBlock 1 (relayOf r 0).val) =
      some (exactPushEventsSlice p r 6 4 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (hop1PushTailSlice "signal_pad" 2).start with deliveredCount := 4 }
      (verbatimBlock 1 (relayOf r 1).val) =
      some (exactPushEventsSlice p r 12 4 (by decide)) :=
  ⟨(exact_hop1PushTail_ground r).1.trans rfl, (exact_hop1PushTail_ground r).2.trans rfl⟩

theorem exact_c3MetaWait_matches_verbatim (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 4 (c3MetaWaitSlice "signal_pad") (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 20 1 (by decide)) :=
  (verbatim_c3MetaWait_lowers r).trans rfl

theorem exact_c4RelayWait_matches_verbatim (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2) (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 21 2 (by decide)) :=
  (verbatim_c4RelayWait_lowers r).trans rfl

theorem exact_c11QuietSignal_matches_verbatim (p : Params) (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 0) 6
      { (c11QuietSignalSlice "signal_pad" 2).start with deliveredCount := 4 }
      (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 27 3 (by decide)) :=
  (exact_c11QuietSignal_ground r).trans rfl

theorem exact_gr2_matches_verbatim (p : Params) (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 0) 6
      { (gr2Slice "grid_barrier_signal").start with gridPhase := 1, deliveredCount := 4 }
      (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 30 4 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (gr2Slice "grid_barrier_signal").start with gridPhase := 1, deliveredCount := 4 }
      (verbatimBlock 1) =
      some (exactPushEventsSlice p r 16 4 (by decide)) :=
  ⟨(exact_gr2_ground r).1.trans rfl, (exact_gr2_ground r).2.trans rfl⟩

theorem exact_c12C14Waits_matches_verbatim (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 (c12C14WaitsSlice "signal_pad" 2) (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 34 3 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 1) 6 (c12C14WaitsSlice "signal_pad" 2) (verbatimBlock 1) =
      some (exactPushEventsSlice p r 20 3 (by decide)) :=
  ⟨(verbatim_c12C14Waits_lowers r 0).trans rfl, (verbatim_c12C14Waits_lowers r 1).trans rfl⟩

theorem exact_closeBar_matches_verbatim (p : Params) (r : Fin 4) :
    flatEventsFrom (verbatimSliceArgs r 0) 8
      { (closeBarSlice "grid_barrier_signal").start with teamPhase := 1, gridPhase := 2, deliveredCount := 4 }
      (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 37 5 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 8
      { (closeBarSlice "grid_barrier_signal").start with gridPhase := 2, deliveredCount := 4 }
      (verbatimBlock 1) =
      some (exactPushEventsSlice p r 23 3 (by decide)) :=
  ⟨(exact_closeBar_ground r).1.trans rfl, (exact_closeBar_ground r).2.trans rfl⟩

/-- **Combined verbatim compiled-slice correspondence:** all 10 lowered verbatim slices of
`all_to_all_vdev_2d_offset_inter_node_fixed.py` (`RepairedSourceCuts.lean`) literally equal
their corresponding contiguous emitted-event blocks of `sourceExactRepLaunch` on every rank `r`. -/
theorem sourceExact_matches_all_10_verbatim_slices (p : Params) (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 10 (c8ZeroSlice "signal_pad" 2) (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 0 5 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 0) 6 openPeBarSlice (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 5 3 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 0) 6 (gr1Slice "grid_barrier_signal") (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 8 4 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 1) 6 (gr1Slice "grid_barrier_signal") (verbatimBlock 1) =
      some (exactPushEventsSlice p r 0 4 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (hop1PushTailSlice "signal_pad" 2).start with deliveredCount := 2 }
      (verbatimBlock 1 (relayOf r 0).val) =
      some (exactPushEventsSlice p r 6 4 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (hop1PushTailSlice "signal_pad" 2).start with deliveredCount := 4 }
      (verbatimBlock 1 (relayOf r 1).val) =
      some (exactPushEventsSlice p r 12 4 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 0) 4 (c3MetaWaitSlice "signal_pad") (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 20 1 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2) (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 21 2 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 0) 6
      { (c11QuietSignalSlice "signal_pad" 2).start with deliveredCount := 4 }
      (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 27 3 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 0) 6
      { (gr2Slice "grid_barrier_signal").start with gridPhase := 1, deliveredCount := 4 }
      (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 30 4 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 6
      { (gr2Slice "grid_barrier_signal").start with gridPhase := 1, deliveredCount := 4 }
      (verbatimBlock 1) =
      some (exactPushEventsSlice p r 16 4 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 0) 6 (c12C14WaitsSlice "signal_pad" 2) (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 34 3 (by decide)) ∧
    flatEvents (verbatimSliceArgs r 1) 6 (c12C14WaitsSlice "signal_pad" 2) (verbatimBlock 1) =
      some (exactPushEventsSlice p r 20 3 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 0) 8
      { (closeBarSlice "grid_barrier_signal").start with teamPhase := 1, gridPhase := 2, deliveredCount := 4 }
      (verbatimBlock 0) =
      some (exactMetaEventsSlice p r 37 5 (by decide)) ∧
    flatEventsFrom (verbatimSliceArgs r 1) 8
      { (closeBarSlice "grid_barrier_signal").start with gridPhase := 2, deliveredCount := 4 }
      (verbatimBlock 1) =
      some (exactPushEventsSlice p r 23 3 (by decide)) :=
  ⟨exact_c8Zero_matches_verbatim p r,
   exact_openPeBar_matches_verbatim p r,
   (exact_gr1_matches_verbatim p r).1,
   (exact_gr1_matches_verbatim p r).2,
   (exact_hop1PushTail_matches_verbatim p r).1,
   (exact_hop1PushTail_matches_verbatim p r).2,
   exact_c3MetaWait_matches_verbatim p r,
   exact_c4RelayWait_matches_verbatim p r,
   exact_c11QuietSignal_matches_verbatim p r,
   (exact_gr2_matches_verbatim p r).1,
   (exact_gr2_matches_verbatim p r).2,
   (exact_c12C14Waits_matches_verbatim p r).1,
   (exact_c12C14Waits_matches_verbatim p r).2,
   (exact_closeBar_matches_verbatim p r).1,
   (exact_closeBar_matches_verbatim p r).2⟩

/-! ## 2. `D3HostLaunch2x2`-Parameterized Headline Bundles (`K = 1`, `K = 2`, Sequential Reuse) -/

/-- **Headline `K = 1` source-exact bundle** parameterized by `D3HostLaunch2x2` (which derives
`nnodes ≥ 1`, `1 ≤ nsplits < 2 ^ 31`, `0 < p.H`, and `p.FitsRelay`) at arbitrary `reach`. -/
theorem sourceExact_single_bundle (reach : ShmemReach) (p : Params) (w : CellWrites)
    {splitMetaNumel signalBufNumel dataMetaNumel : Nat}
    (hhost : D3HostLaunch2x2 p splitMetaNumel signalBufNumel dataMetaNumel)
    {init : DistState} (hinit : ValidInit p init) :
    SoundLaunch (sourceExactSingleLaunch reach p w) ∧
    DRF (sourceExactSingleLaunch reach p w) init ∧
    (∀ sched final, Run (sourceExactSingleLaunch reach p w)
      ((sourceExactSingleLaunch reach p w).initial init) sched final →
      ¬ Fault (sourceExactSingleLaunch reach p w) final) ∧
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach p w) init ∧
    Completes (sourceExactSingleLaunch reach p w) init ∧
    ImplementsAll (sourceExactSingleLaunch reach p w) init (ExactPostcondition 1 p init) :=
  ⟨sourceExactRepLaunch_sound 1 reach p w,
   sourceExact_single_drf reach p w hhost.fitsRelay hhost.host.posTokenLen hinit,
   fun _ _ run => sourceExact_no_fault 1 reach p w hhost.fitsRelay hhost.host.posTokenLen hinit run,
   sourceExact_can_complete 1 reach p w hhost.fitsRelay hhost.host.posTokenLen hinit,
   sourceExact_completes 1 reach p w hhost.fitsRelay hhost.host.posTokenLen hinit,
   sourceExact_single_implements_all reach p w hhost.fitsRelay hhost.host.posTokenLen hinit⟩

/-- **Headline `K = 2` source-exact multi-launch reuse bundle** parameterized by `D3HostLaunch2x2`
at arbitrary `reach : ShmemReach` (including `.ownRank` and `.global`).

**`K = 2` metadata-slice caveat (`fixed.py:403, 574`):** `exactRecvSplitsCell stage` /
`exactRecvOffsetsCell stage` place launch `l`'s metadata at `recv_splits_offsets[8 * l .. 8 * l + 7]`.
The host passes the same `2 * nsplits` slice (`split_meta_buf[4*nsplits : 6*nsplits]`) on every
launch, so launch `1` of this `K = 2` model writes past that slice. **`sourceExact_sequential_bundle`**
below is the in-place `stage = 0` two-launch reuse statement. -/
theorem sourceExact_two_launch_reuse (reach : ShmemReach) (p : Params) (w : CellWrites)
    {splitMetaNumel signalBufNumel dataMetaNumel : Nat}
    (hhost : D3HostLaunch2x2 p splitMetaNumel signalBufNumel dataMetaNumel)
    {init : DistState} (hinit : ValidInit p init) :
    SoundLaunch (sourceExactRepLaunch 2 reach p w) ∧
    DRF (sourceExactRepLaunch 2 reach p w) init ∧
    CanCompleteFromEveryPrefix (sourceExactRepLaunch 2 reach p w) init ∧
    Completes (sourceExactRepLaunch 2 reach p w) init ∧
    ImplementsAll (sourceExactRepLaunch 2 reach p w) init (ExactPostcondition 2 p init) :=
  ⟨sourceExactRepLaunch_sound 2 reach p w,
   sourceExact_drf 2 reach p w hhost.fitsRelay hhost.host.posTokenLen hinit,
   sourceExact_can_complete 2 reach p w hhost.fitsRelay hhost.host.posTokenLen hinit,
   sourceExact_completes 2 reach p w hhost.fitsRelay hhost.host.posTokenLen hinit,
   sourceExact_implements_all 2 (by decide) reach p w hhost.fitsRelay hhost.host.posTokenLen hinit⟩

/-- **Headline sequential two-launch in-place reuse bundle** parameterized by `D3HostLaunch2x2`:
executes two consecutive `K = 1` launches (`sourceExactSingleLaunch`) on the exact same
`stage = 0` `2 * nsplits` metadata slice (`recv_splits_offsets[0..7]`) and the same reused
`"signal_pad"`. -/
theorem sourceExact_sequential_bundle (reach : ShmemReach) (p : Params) (w : CellWrites)
    {splitMetaNumel signalBufNumel dataMetaNumel : Nat}
    (hhost : D3HostLaunch2x2 p splitMetaNumel signalBufNumel dataMetaNumel)
    {init₁ : DistState} (hinit₁ : ValidInit p init₁)
    {sched₁ : Schedule} {final₁ : Config Nat}
    (run₁ : Run (sourceExactSingleLaunch reach p w) ((sourceExactSingleLaunch reach p w).initial init₁) sched₁ final₁)
    (hcomp₁ : Complete final₁) :
    (∀ r : Fin 4,
      final₁.mem.cell (metaSigPad r) = .of .nat 8 ∧
      (∀ sn : Fin 2, final₁.mem.cell (relaySigPad r sn) = .of .nat 1) ∧
      (∀ lr : Fin 2, final₁.mem.cell (fwdSigPad r lr) = .of .nat 1)) ∧
    Safe (sourceExactSingleLaunch reach p w) final₁.mem ∧
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach p w) final₁.mem ∧
    Completes (sourceExactSingleLaunch reach p w) final₁.mem ∧
    ImplementsAll (sourceExactSingleLaunch reach p w) final₁.mem (ExactPostcondition 1 p final₁.mem) ∧
    (∀ sched₂ final₂,
      Run (sourceExactSingleLaunch reach p w) ((sourceExactSingleLaunch reach p w).initial final₁.mem) sched₂ final₂ →
      Complete final₂ →
      AllToAllV p.compactLayout (inputTensor p init₁) (outputTensor p final₂.mem)) :=
  sourceExact_sequential_two_launch_reuse reach p w hhost.fitsRelay hhost.host.posTokenLen hinit₁ run₁ hcomp₁

#axiomsClean sourceExact_matches_all_10_verbatim_slices
#axiomsClean sourceExact_single_bundle
#axiomsClean sourceExact_two_launch_reuse
#axiomsClean sourceExact_sequential_bundle

#print_trust_assumptions sourceExact_matches_all_10_verbatim_slices
#print_trust_assumptions sourceExact_single_bundle
#print_trust_assumptions sourceExact_two_launch_reuse
#print_trust_assumptions sourceExact_sequential_bundle

end VeriTile.Bench.MoeAllToAllInterNode.SourceExactCuts
