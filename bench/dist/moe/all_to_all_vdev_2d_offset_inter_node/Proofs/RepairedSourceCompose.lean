-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: Launch-equality composition skeleton (option (b) of #1562 review 7679707019 / tier-A decision 7679717153) packaging SourceExactCuts + RepairedPhases behind an explicit equality hypothesis to sourceExactRepLaunch (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedPhases
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactCuts
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Repaired Kernel Launch-Equality Composition Skeleton (`#1534` Item 5, Option (b))

Packages the source-exact model launch bundle (`SourceExactCuts`, `SourceExactProofs`),
the 4 local/communication phase lemmas (`RepairedPhases.D3PhaseBundle2x2`), exhaustive per-CTA
step-index partitions (`d3MetaPhasePartition`, `d3PushPhasePartition`), and the host contract
(`D3HostLaunch2x2` with `nnodes ≥ 1`, `1 ≤ nsplits < 2 ^ 31`, `num_warps = 32`, cooperative grid)
behind an explicit **launch-equality hypothesis to the hand-built model `sourceExactRepLaunch`**:

```lean
LaunchEqualsSourceExactModel L K reach p w   -- i.e., L = sourceExactRepLaunch K reach p w
```

## Honest Scope Boundary (Coordinator Decision 7679717153, Option (b))
- **This is a launch-equality hypothesis to the hand-built model, NOT a phase-sequence lowering
  bridge for the real source.** Because `sourceExactRepLaunch` contains the 4 abstract compute
  segments (`buildMetaSeg`, `exactComputeOutMetaSeg`, `readMetaForPushSeg`, `localCopySeg`) and
  CTA-level metadata puts, a launch lowered from `SourceCasesFixed.lean.in` (which contains
  lowered scan/transpose/copy statements and warp-level puts) **cannot discharge
  `LaunchEqualsSourceExactModel` by `rfl`**.
- Building a real phase-sequence launch whose proof actually invokes the phase lemmas (option (a)
  of review `7679707019`) is the next `#1534` step, stacked on `#1621` and `#1608` once the front
  end elaborates `SourceCasesFixed.lean.in`.
- **`K = 2` metadata-slice caveat (`fixed.py:403, 574`):** `exactRecvSplitsCell stage` and
  `exactRecvOffsetsCell stage` place launch `l`'s metadata at `recv_splits_offsets[8 * l .. 8 * l + 7]`.
  The host passes the same `2 * nsplits` slice (`split_meta_buf[4*nsplits : 6*nsplits]`) on every
  launch, so launch `1` of the `K = 2` model (`repairedSourceCompose_two_launch`) writes past that
  slice. **`repairedSourceCompose_sequential`** (two sequential `K = 1` launches on `stage = 0`,
  backed by `sourceExact_sequential_bundle`) is the in-place reuse statement. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCompose
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedPhases

/-! ## 1. Exhaustive Per-CTA Phase Partitions (`metaCta`: `0..41`, `pushCta`: `0..25`) -/

/-- Named phase span `(phaseName, startStep, stepCount)` inside one launch iteration. -/
structure PhaseSpan where
  name : String
  start : Nat
  len : Nat
  deriving DecidableEq, Repr

/-- Step indices covered by a `PhaseSpan`. -/
def PhaseSpan.indices (ps : PhaseSpan) : List Nat :=
  (List.range ps.len).map (· + ps.start)

/-- Complete 11-phase decomposition of CTA 0 (`metaCta r`, 42 steps/launch) matching the source
order of `all_to_all_vdev_2d_offset_inter_node_fixed.py`. -/
def d3MetaPhasePartition : List PhaseSpan :=
  [ ⟨"C8_zero_signal_pad",            0,  5⟩,  -- signal_op SET 0 (0,1,2,5,6)
    ⟨"C8_quiet_open_pe_barrier",      5,  3⟩,  -- quiet + barrier_all_block
    ⟨"build_meta_scans_and_GR1",      8,  4⟩,  -- abstract buildMetaSeg + C1 quiet + GR1 + membar
    ⟨"meta_exchange_ascending_v",    12,  8⟩,  -- 8 CTA puts (v=0..3, splits+offsets) -> signal_pad[0] ADD 1
    ⟨"C3_meta_wait_eq8",             20,  1⟩,  -- signal_wait_until(exchange_meta_signal, EQ, 8)
    ⟨"compute_out_and_C4_relay",     21,  2⟩,  -- abstract computeOutMetaSeg + C4 relay waits (sn=0,1)
    ⟨"Hop2_fwd_puts",                23,  4⟩,  -- relay-to-reader puts (4 pairs)
    ⟨"C11_quiet_and_fwd_signals",    27,  3⟩,  -- C11 quiet + fwd_signal SET 1 (lr=0,1)
    ⟨"GR2_barrier_and_membar",       30,  4⟩,  -- quiet + GR2 + membar("sys")
    ⟨"C12_fwd_and_C14_meta_waits",   34,  3⟩,  -- C12 fwd_signal EQ 1 (lr=0,1) + C14 EQ 8
    ⟨"C13_pull_GR3_close_pe_bar",    37,  5⟩ ] -- abstract localCopySeg + C7 quiet + GR3 + barrier_all_block

/-- Complete 6-phase decomposition of CTA 1 (`pushCta r`, 26 steps/launch) matching the source
order of `all_to_all_vdev_2d_offset_inter_node_fixed.py`. -/
def d3PushPhasePartition : List PhaseSpan :=
  [ ⟨"GR1_barrier_and_membar",        0,  4⟩,  -- C1 quiet + GR1 + membar("gl")
    ⟨"L218_push_node0_and_C2_tail",   4,  6⟩,  -- 2 hop1 puts + membar + C2 quiet + fence + relaySig[0] ADD 1
    ⟨"L218_push_node1_and_C2_tail",  10,  6⟩,  -- 2 hop1 puts + membar + C2 quiet + fence + relaySig[1] ADD 1
    ⟨"GR2_barrier_and_membar",       16,  4⟩,  -- quiet + GR2 + membar("sys")
    ⟨"C12_fwd_and_C14_meta_waits",   20,  3⟩,  -- C12 fwd_signal EQ 1 (lr=0,1) + C14 EQ 8
    ⟨"C13_pull_GR3_close",           23,  3⟩ ] -- abstract localCopySeg + C7 quiet + GR3

/-- The 11 CTA-0 phases partition `[0, 42)` exactly with zero gaps and zero overlaps. -/
theorem d3MetaPhasePartition_covers :
    d3MetaPhasePartition.flatMap PhaseSpan.indices = List.range 42 := by
  decide

/-- The 6 CTA-1 phases partition `[0, 26)` exactly with zero gaps and zero overlaps. -/
theorem d3PushPhasePartition_covers :
    d3PushPhasePartition.flatMap PhaseSpan.indices = List.range 26 := by
  decide

/-! ## 2. Explicit Launch-Equality Hypothesis to the Hand-Built Model -/

/-- Explicit launch-equality hypothesis stating that a launch `L` equals the hand-built
source-exact model `sourceExactRepLaunch K reach p w`.

**Limit (review `7679707019`, coordinator decision `7679717153` option (b)):** this is an
equality hypothesis to the hand-built model (which uses abstract local segments and CTA-level
metadata puts), **not** a lowering hypothesis that can be discharged by `rfl` for a launch lowered
from `SourceCasesFixed.lean.in`. -/
structure LaunchEqualsSourceExactModel (L : Launch Nat) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Prop where
  launch_eq : L = sourceExactRepLaunch K reach p w

/-- Reflexive constructor for `sourceExactRepLaunch`. -/
theorem LaunchEqualsSourceExactModel.refl (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    LaunchEqualsSourceExactModel (sourceExactRepLaunch K reach p w) K reach p w :=
  ⟨rfl⟩

/-- Field-by-field constructor for any `Launch Nat` whose fields equal `sourceExactRepLaunch`. -/
theorem LaunchEqualsSourceExactModel.of_fields {L : Launch Nat} {K : Nat} {reach : ShmemReach}
    {p : Params} {w : CellWrites}
    (hprog : L.program = (sourceExactRepLaunch K reach p w).program)
    (hstart : L.start = (sourceExactRepLaunch K reach p w).start)
    (hsym : L.symm = (sourceExactRepLaunch K reach p w).symm)
    (hreach : L.reach = (sourceExactRepLaunch K reach p w).reach)
    (hgrid : L.gridRank = (sourceExactRepLaunch K reach p w).gridRank)
    (habs : L.abstractInitial = (sourceExactRepLaunch K reach p w).abstractInitial)
    (hroster : L.roster = (sourceExactRepLaunch K reach p w).roster)
    (hcells : L.cells = (sourceExactRepLaunch K reach p w).cells) :
    LaunchEqualsSourceExactModel L K reach p w := by
  cases L
  cases h : sourceExactRepLaunch K reach p w
  simp only [h] at hprog hstart hsym hreach hgrid habs hroster hcells
  exact ⟨by subst hprog hstart hsym hreach hgrid habs hroster hcells; exact h.symm⟩

/-! ## 3. Launch-Equality Packaging Bundles -/

/-- **Headline `K = 1` launch-equality packaging theorem:**
for any `L` satisfying `LaunchEqualsSourceExactModel L 1 reach p w`, under `D3HostLaunch2x2`
and `ValidInit p init`, bundles the `sourceExact_single_bundle` results on `L` alongside the
independent per-phase witness `D3PhaseBundle2x2 p` and CTA step partitions.

(Note: `LaunchEqualsSourceExactModel` is an equality hypothesis to the hand-built model, not
`rfl`-dischargeable for a lowered `SourceCasesFixed.lean.in` launch; `D3PhaseBundle2x2` is
conjunctively packaged here and not yet consumed inside `sourceExactRepLaunch`'s proof.) -/
theorem repairedSourceCompose_single (L : Launch Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    (hmodel : LaunchEqualsSourceExactModel L 1 reach p w) :
    SoundLaunch L ∧
    DRF L init ∧
    (∀ sched final, Run L (L.initial init) sched final → ¬ Fault L final) ∧
    CanCompleteFromEveryPrefix L init ∧
    Completes L init ∧
    ImplementsAll L init (ExactPostcondition 1 p init) ∧
    D3PhaseBundle2x2 p ∧
    d3MetaPhasePartition.flatMap PhaseSpan.indices = List.range 42 ∧
    d3PushPhasePartition.flatMap PhaseSpan.indices = List.range 26 := by
  rw [hmodel.launch_eq]
  obtain ⟨hs, hdrf, hnf, hcc, hcomp, himp⟩ := sourceExact_single_bundle reach p w hhost hinit
  exact ⟨hs, hdrf, hnf, hcc, hcomp, himp,
    d3PhaseBundle2x2_holds p hhost, d3MetaPhasePartition_covers, d3PushPhasePartition_covers⟩

/-- **Headline `K = 2` launch-equality packaging theorem.**

**`K = 2` metadata-slice caveat (`fixed.py:403, 574`):** `exactRecvSplitsCell stage` /
`exactRecvOffsetsCell stage` place launch `l`'s metadata at `recv_splits_offsets[8 * l .. 8 * l + 7]`.
Because the host passes the same `2 * nsplits` slice (`split_meta_buf[4*nsplits : 6*nsplits]`)
every launch, launch `1` of this `K = 2` model writes past that host slice. Use
`repairedSourceCompose_sequential` (`sourceExact_sequential_bundle`) for in-place `stage = 0`
reuse. -/
theorem repairedSourceCompose_two_launch (L : Launch Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init)
    (hmodel : LaunchEqualsSourceExactModel L 2 reach p w) :
    SoundLaunch L ∧
    DRF L init ∧
    CanCompleteFromEveryPrefix L init ∧
    Completes L init ∧
    ImplementsAll L init (ExactPostcondition 2 p init) ∧
    D3PhaseBundle2x2 p := by
  rw [hmodel.launch_eq]
  obtain ⟨hs, hdrf, hcc, hcomp, himp⟩ := sourceExact_two_launch_reuse reach p w hhost hinit
  exact ⟨hs, hdrf, hcc, hcomp, himp, d3PhaseBundle2x2_holds p hhost⟩

/-- **Headline sequential two-launch in-place reuse packaging theorem** (both launches reuse the
same `stage = 0` `2 * nsplits` slice `recv_splits_offsets[0..7]` and the same `"signal_pad"`). -/
theorem repairedSourceCompose_sequential (L : Launch Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init₁ : DistState} (hinit₁ : ValidInit p init₁)
    (hmodel : LaunchEqualsSourceExactModel L 1 reach p w)
    {sched₁ : Schedule} {final₁ : Config Nat}
    (run₁ : Run L (L.initial init₁) sched₁ final₁)
    (hcomp₁ : Complete final₁) :
    (∀ r : Fin 4,
      final₁.mem.cell (metaSigPad r) = .of .nat 8 ∧
      (∀ sn : Fin 2, final₁.mem.cell (relaySigPad r sn) = .of .nat 1) ∧
      (∀ lr : Fin 2, final₁.mem.cell (fwdSigPad r lr) = .of .nat 1)) ∧
    Safe L final₁.mem ∧
    CanCompleteFromEveryPrefix L final₁.mem ∧
    Completes L final₁.mem ∧
    ImplementsAll L final₁.mem (ExactPostcondition 1 p final₁.mem) ∧
    (∀ sched₂ final₂,
      Run L (L.initial final₁.mem) sched₂ final₂ →
      Complete final₂ →
      AllToAllV p.compactLayout (inputTensor p init₁) (outputTensor p final₂.mem)) := by
  rcases hmodel with ⟨rfl⟩
  exact sourceExact_sequential_bundle reach p w hhost hinit₁ run₁ hcomp₁

/-- Concrete non-vacuous instantiation of `repairedSourceCompose_single` on
`sourceExactSingleLaunch`. -/
theorem repairedSourceCompose_sourceExact_single (reach : ShmemReach)
    (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    SoundLaunch (sourceExactSingleLaunch reach p w) ∧
    DRF (sourceExactSingleLaunch reach p w) init ∧
    (∀ sched final,
      Run (sourceExactSingleLaunch reach p w)
        ((sourceExactSingleLaunch reach p w).initial init) sched final →
      ¬ Fault (sourceExactSingleLaunch reach p w) final) ∧
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach p w) init ∧
    Completes (sourceExactSingleLaunch reach p w) init ∧
    ImplementsAll (sourceExactSingleLaunch reach p w) init (ExactPostcondition 1 p init) ∧
    D3PhaseBundle2x2 p ∧
    d3MetaPhasePartition.flatMap PhaseSpan.indices = List.range 42 ∧
    d3PushPhasePartition.flatMap PhaseSpan.indices = List.range 26 :=
  repairedSourceCompose_single (sourceExactSingleLaunch reach p w) reach p w hhost hinit
    (LaunchEqualsSourceExactModel.refl 1 reach p w)

/-- Concrete non-vacuous instantiation of `repairedSourceCompose_two_launch` on
`sourceExactRepLaunch 2`.

**`K = 2` metadata-slice caveat (`fixed.py:403, 574`):** launch `1` writes to
`recv_splits_offsets[8..15]`, past the host's reused `2 * nsplits` slice; use
`repairedSourceCompose_sequential` (`sourceExact_sequential_bundle`) for in-place `stage = 0`
reuse. -/
theorem repairedSourceCompose_sourceExact_two_launch (reach : ShmemReach)
    (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hinit : ValidInit p init) :
    SoundLaunch (sourceExactRepLaunch 2 reach p w) ∧
    DRF (sourceExactRepLaunch 2 reach p w) init ∧
    CanCompleteFromEveryPrefix (sourceExactRepLaunch 2 reach p w) init ∧
    Completes (sourceExactRepLaunch 2 reach p w) init ∧
    ImplementsAll (sourceExactRepLaunch 2 reach p w) init (ExactPostcondition 2 p init) ∧
    D3PhaseBundle2x2 p :=
  repairedSourceCompose_two_launch (sourceExactRepLaunch 2 reach p w) reach p w hhost hinit
    (LaunchEqualsSourceExactModel.refl 2 reach p w)

/-! ## 4. Axiom & Trust Audits -/

#axiomsClean d3MetaPhasePartition_covers
#axiomsClean d3PushPhasePartition_covers
#axiomsClean LaunchEqualsSourceExactModel.of_fields
#axiomsClean repairedSourceCompose_single
#axiomsClean repairedSourceCompose_two_launch
#axiomsClean repairedSourceCompose_sequential
#axiomsClean repairedSourceCompose_sourceExact_single
#axiomsClean repairedSourceCompose_sourceExact_two_launch

#print_trust_assumptions repairedSourceCompose_single
#print_trust_assumptions repairedSourceCompose_two_launch
#print_trust_assumptions repairedSourceCompose_sequential
#print_trust_assumptions repairedSourceCompose_sourceExact_single
#print_trust_assumptions repairedSourceCompose_sourceExact_two_launch

end VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCompose
