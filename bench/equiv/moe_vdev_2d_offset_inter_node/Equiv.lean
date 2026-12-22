import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedLoweredSim
import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Correctness
import VeriTile.Equiv.CrossFrontendSegments

/-!
# K-M.21 (#286): Multi-Rank Inter-Node Equivalence — Triton-Distributed D3 ≡ TileScale `all_to_all_vdev_2d_offset_inter_node`

Establishes symbolic inter-node two-hop equivalence (for **both** `hasInputOff = false` and
`hasInputOff = true`, arbitrary `p : Params` satisfying `p.FitsRelay` and `0 < p.H`, arbitrary
D3 `reach : ShmemReach` including `.ownRank` and `.global`, arbitrary `w : CellWrites`, and every
initial state satisfying `JointPre hasInputOff p init`) between:
- **Triton-distributed D3** (`sourceExactSingleLaunch reach p w` from `#1534`, read-only import:
  two-node × two-local-rank NVSHMEM inter-node forwarding with unified `"signal_pad"` and
  `"recv_splits_offsets"`), and
- **TileScale `all_to_all_vdev_2d_offset_inter_node`** (`tsLaunch hasInputOff p w` from `#286`:
  project-authored TileScale inter-node kernel at API pin `71e71457` using `T.st`, `T.wait_eq`,
  `T.put_block`, `T.get_block`, and per-CTA GPU-scope grid flags across both `has_input_off` routes).

## Theorems proved
1. `tritonDist_tileScale_agree_on_shared`: Every complete Triton-distributed D3 run and every
   complete TileScale inter-node run produce the exact same `MemCell` on every `SharedCell`
   (every delivered `output` cell, `out_splits`, `out_offsets`, `recv_splits_offsets`, Hop-1
   `transfer_buffer`, Hop-2 `fwd_buffer`, and every untouched frame cell).
2. `tritonDist_tileScale_both_safe_and_complete`: Both launches are `Safe`, `Completes`, and
   `CanCompleteFromEveryPrefix` from every `JointPre hasInputOff p init`.
3. `tritonDist_tileScale_distEquiv_general`: V0.1 `DistEquiv` for any observer depending only on
   `SharedCell hasInputOff p`.
4. `tritonDist_tileScale_distEquiv`: V0.1 `DistEquiv` on `sharedOutputAddrs p`.
5. `tritonDist_tileScale_distEquiv_allToAllV`: V0.1 `DistEquiv` on the signed S7 `AllToAllV`
   decoded output tensor `outputTensor p` (`p.compactLayout`).
6. `tritonDist_tileScale_distCrossFrontendEquiv`: V2.2 `DistCrossFrontendEquiv`
   (`VeriTile.Equiv.CrossFrontendSegments`) connecting `tritonDistD3Projection` and
   `tileScaleD3Projection` on `sharedOutputAddrs p`.

## Adequacy & Source-Reading Boundaries (`DL-31`, `A14`)
- `tritonDistD3Frontend` / `tritonDistD3Projection` and `tileScaleD3Frontend` /
  `tileScaleD3Projection` define source-level `complete` directly via their respective lowered S4
  launches (adequacy by construction, matching `VeriTile.Equiv.CrossFrontend`).
- On the TileScale side, representing `all_to_all_vdev_2d_offset_inter_node.py` rests on **DL-31**
  (hand-written CTA-level transcription: `#1606` TileScale front-end admission landed via #2375,
  but there is no lowering from an admitted program to a `Dist.Launch`) and **A14** (collapsing thread-level `if tx == 0:` flag stores/waits,
  `T.sync_threads()`, and block-level transfers into one CTA agent per `(r, pid)`).
- On the Triton-distributed D3 side, `sourceExactSingleLaunch` inherits D3's documented abstract
  local compute segments and CTA-level metadata puts (`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md`).
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

/-! ## 1. Joint precondition and shared observable address surfaces -/

/-- Joint initial-state precondition for comparing Triton-distributed D3 (`sourceExactSingleLaunch`)
and TileScale `all_to_all_vdev_2d_offset_inter_node` (`tsLaunch hasInputOff`):
coincides with `TSPre hasInputOff p init` (`ValidInit p init`, caller-supplied `in_offsets` when
`hasInputOff = true`, and zeroed TileScale-private sync flags `TSFlagsZero init`). -/
abbrev JointPre (hasInputOff : Bool) (p : Params) (init : DistState) : Prop :=
  TSPre hasInputOff p init

theorem JointPre.toValidInit {hasInputOff : Bool} {p : Params} {init : DistState}
    (h : JointPre hasInputOff p init) : ValidInit p init := h.1

theorem JointPre.toTSPre {hasInputOff : Bool} {p : Params} {init : DistState}
    (h : JointPre hasInputOff p init) : TSPre hasInputOff p init := h

/-- Delivered compact `output` addresses across all `(s, d : Fin 4)` and `k < p.count s d * p.H`. -/
def sharedOutputDataAddrs (p : Params) : List Addr :=
  (List.finRange 4).flatMap fun s =>
    (List.finRange 4).flatMap fun d =>
      (List.range (p.count s d * p.H)).map fun k =>
        p.outputDataCell s d k

/-- Shared Hop-1 `transfer_buffer` and Hop-2 `fwd_buffer` staging addresses across all routes. -/
def sharedStagingAddrs (p : Params) : List Addr :=
  (List.finRange 4).flatMap fun s =>
    (List.finRange 4).flatMap fun d =>
      (List.range (p.count s d * p.H)).flatMap fun k =>
        [p.relayDataCell 0 s d k, p.recvDataCell 0 s d k]

/-- Shared metadata output table addresses (`out_splits`, `out_offsets`, and unified
`recv_splits_offsets` counts + per-node offsets) across all `(d, s : Fin 4)`. -/
def sharedMetaAddrs : List Addr :=
  (List.finRange 4).flatMap fun d =>
    (List.finRange 4).flatMap fun s =>
      [outSplitsCell d s, outOffCell d s, exactRecvSplitsCell 0 d s, exactRecvOffsetsCell 0 d s]

/-- Complete list of declared shared observable output addresses across all 4 ranks (2 nodes × 2
local ranks). Excludes both launches' private synchronization and scratch regions (`signal_pad`
for D3; `ts_relay_splits`, `ts_relay_offsets`, `ts_meta_flags`, `ts_relay_flags`, `ts_fwd_flags`,
`ts_grid_flags`, `ts_comp_flags` for TileScale). -/
def sharedOutputAddrs (p : Params) : List Addr :=
  sharedOutputDataAddrs p ++ sharedMetaAddrs ++ sharedStagingAddrs p

theorem mem_sharedOutputDataAddrs (p : Params) (q : Addr) :
    q ∈ sharedOutputDataAddrs p ↔
      ∃ s d : Fin 4, ∃ k < p.count s d * p.H, q = p.outputDataCell s d k := by
  simp only [sharedOutputDataAddrs, List.mem_flatMap, List.mem_finRange, List.mem_range,
    List.mem_map, true_and, eq_comm]

theorem mem_sharedMetaAddrs (q : Addr) :
    q ∈ sharedMetaAddrs ↔
      ∃ d s : Fin 4,
        q = outSplitsCell d s ∨ q = outOffCell d s ∨
        q = exactRecvSplitsCell 0 d s ∨ q = exactRecvOffsetsCell 0 d s := by
  simp only [sharedMetaAddrs, List.mem_flatMap, List.mem_finRange, List.mem_cons,
    List.not_mem_nil, or_false, true_and]

theorem mem_sharedStagingAddrs (p : Params) (q : Addr) :
    q ∈ sharedStagingAddrs p ↔
      ∃ s d : Fin 4, ∃ k < p.count s d * p.H,
        q = p.relayDataCell 0 s d k ∨ q = p.recvDataCell 0 s d k := by
  simp only [sharedStagingAddrs, List.mem_flatMap, List.mem_finRange, List.mem_range,
    List.mem_cons, List.not_mem_nil, or_false, true_and]

theorem mem_sharedOutputAddrs (p : Params) (q : Addr) :
    q ∈ sharedOutputAddrs p ↔
      (∃ s d : Fin 4, ∃ k < p.count s d * p.H, q = p.outputDataCell s d k) ∨
      (∃ d s : Fin 4,
        q = outSplitsCell d s ∨ q = outOffCell d s ∨
        q = exactRecvSplitsCell 0 d s ∨ q = exactRecvOffsetsCell 0 d s) ∨
      (∃ s d : Fin 4, ∃ k < p.count s d * p.H,
        q = p.relayDataCell 0 s d k ∨ q = p.recvDataCell 0 s d k) := by
  simp only [sharedOutputAddrs, List.mem_append, mem_sharedOutputDataAddrs, mem_sharedMetaAddrs,
    mem_sharedStagingAddrs, or_assoc]

/-- Any address in the shared observable surface: either a declared shared output cell or a shared
frame cell untouched by both Triton-distributed D3 and TileScale. -/
def SharedCell (hasInputOff : Bool) (p : Params) (q : Addr) : Prop :=
  q ∈ sharedOutputAddrs p ∨ (¬ ExactWrittenCell 1 p q ∧ ¬ TSTouched hasInputOff p q)

/-- V0.1 / V2.2 observer reading every declared shared output cell in `sharedOutputAddrs p`. -/
def observeSharedOutputs (p : Params) (mem : Addr → MemCell) :
    Fin (sharedOutputAddrs p).length → MemCell :=
  fun i => mem ((sharedOutputAddrs p).get i)

/-- Signed S7 `AllToAllV` compact output-tensor observer across all 4 ranks, tokens, and `H` lanes. -/
noncomputable def observeAllToAllV (p : Params) (mem : Addr → MemCell) :
    (s d : Fin 4) → (i : Nat) → i < p.compactLayout.count s d → Fin p.H → ℝ :=
  fun s d i _ j => cellReal (mem (outputCell d ((p.compactLayout.recvOffset d s + i) * p.H + j.val)))

/-! ## 2. Exact postcondition agreement on all shared cells and S7 tensors -/

/-- Any Triton-distributed D3 final configuration satisfying `ExactPostcondition 1 p init` and any
TileScale final configuration satisfying `TSPost hasInputOff p init` agree cell-for-cell on every
`SharedCell hasInputOff p`. -/
theorem postconditions_agree_on_shared {hasInputOff : Bool} {p : Params} {init : DistState}
    {f₁ : Config Nat} {f₂ : Config TSPC}
    (hp₁ : ExactPostcondition 1 p init f₁) (hp₂ : TSPost hasInputOff p init f₂) :
    ∀ q, SharedCell hasInputOff p q → f₁.mem.cell q = f₂.mem.cell q := by
  intro q hq
  rcases hq with hout | ⟨hnt₁, hnt₂⟩
  · rcases (mem_sharedOutputAddrs p q).mp hout with
      ⟨s, d, k, hk, rfl⟩ | ⟨d, s, rfl | rfl | rfl | rfl⟩ | ⟨s, d, k, hk, rfl | rfl⟩
    · rw [hp₁.2.2.1 s d k hk, hp₂.2.2.2.1 s d k hk]
    · rw [(hp₁.1 0 (by decide)).1 d s |>.2, (hp₂.1.1 d s).2]
    · rw [(hp₁.1 0 (by decide)).2 d s |>.2, (hp₂.1.2 d s).2]
    · rw [(hp₁.1 0 (by decide)).1 d s |>.1, (hp₂.1.1 d s).1]
    · rw [(hp₁.1 0 (by decide)).2 d s |>.1, (hp₂.1.2 d s).1]
    · rw [(hp₁.2.1 0 (by decide) s d k hk).1, (hp₂.2.2.1 s d k hk).1]
    · rw [(hp₁.2.1 0 (by decide) s d k hk).2, (hp₂.2.2.1 s d k hk).2]
  · rw [hp₁.2.2.2.2.2 q hnt₁, hp₂.2.2.2.2.2.2 q hnt₂]

/-- Cell-for-cell agreement between any complete Triton-distributed D3 run and any complete
TileScale inter-node run from `JointPre hasInputOff p init`, resting on owner-signed D3 row 316
(`d3Lowered_R2_implementsAll_onModel`, carrying `D3HostLaunch2x2` and `A23`). -/
theorem tritonDist_tileScale_agree_on_shared (hasInputOff : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hpre : JointPre hasInputOff p init)
    (hA23 : Assumption.d3_signal_wait_acquire)
    {sched₁ sched₂ : Schedule} {f₁ : Config Nat} {f₂ : Config TSPC}
    (run₁ : Run (sourceExactSingleLaunch reach p w)
      ((sourceExactSingleLaunch reach p w).initial init) sched₁ f₁)
    (hc₁ : Complete f₁)
    (run₂ : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched₂ f₂)
    (hc₂ : Complete f₂) :
    ∀ q, SharedCell hasInputOff p q → f₁.mem.cell q = f₂.mem.cell q := by
  have hR2 := d3Lowered_R2_implementsAll_onModel reach p w hhost hpre.toValidInit hA23
  exact postconditions_agree_on_shared
    (hR2.2 sched₁ f₁ run₁ hc₁)
    (ts_post hasInputOff p w hhost.fitsRelay hhost.host.posTokenLen hpre.toTSPre _ _ run₂ hc₂)

/-- Both launches are `Safe`, `Completes`, and `CanCompleteFromEveryPrefix` from every
`JointPre hasInputOff p init`, resting on owner-signed D3 rows 315, 317, and 318
(`d3Lowered_R1_safe_onModel`, `d3Lowered_R3_completes_onModel`,
`d3Lowered_R4_canComplete_onModel`, carrying `D3HostLaunch2x2` and `A23`). -/
theorem tritonDist_tileScale_both_safe_and_complete (hasInputOff : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hpre : JointPre hasInputOff p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    let d3 := sourceExactSingleLaunch reach p w
    let ts := tsLaunch hasInputOff p w
    Safe d3 init ∧ Completes d3 init ∧ CanCompleteFromEveryPrefix d3 init ∧
    Safe ts init ∧ Completes ts init ∧ CanCompleteFromEveryPrefix ts init := by
  have hR1 := d3Lowered_R1_safe_onModel reach p w hhost hpre.toValidInit hA23
  have hR3 := d3Lowered_R3_completes_onModel reach p w hhost hpre.toValidInit hA23
  have hR4 := d3Lowered_R4_canComplete_onModel reach p w hhost hpre.toValidInit hA23
  exact ⟨⟨hR1.1, hR1.2.1, hR1.2.2⟩, hR3, hR4,
    ts_safe hasInputOff p w hhost.fitsRelay hhost.host.posTokenLen hpre.toTSPre,
    ts_completes hasInputOff p w hhost.fitsRelay hhost.host.posTokenLen hpre.toTSPre,
    ts_canComplete hasInputOff p w hhost.fitsRelay hhost.host.posTokenLen hpre.toTSPre⟩

/-! ## 3. V0.1 `DistEquiv` theorems (signed D3 rows 315–318) -/

/-- General inter-node V0.1 `DistEquiv` resting on owner-signed D3 rows 316 and 317
(`d3Lowered_R2_implementsAll_onModel`, `d3Lowered_R3_completes_onModel`, carrying
`D3HostLaunch2x2` and `A23`). -/
theorem tritonDist_tileScale_distEquiv_general {O : Type}
    (hasInputOff : Bool) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hpre : JointPre hasInputOff p init)
    (hA23 : Assumption.d3_signal_wait_acquire)
    (obs : (Addr → MemCell) → O)
    (hdep : ∀ m₁ m₂, (∀ q, SharedCell hasInputOff p q → m₁ q = m₂ q) → obs m₁ = obs m₂) :
    DistEquiv (sourceExactSingleLaunch reach p w) (tsLaunch hasInputOff p w) init obs := by
  obtain ⟨s₁, f₁, r₁, c₁, _⟩ := d3Lowered_R3_completes_onModel reach p w hhost hpre.toValidInit hA23
  obtain ⟨s₂, f₂, r₂, c₂, _⟩ :=
    ts_completes hasInputOff p w hhost.fitsRelay hhost.host.posTokenLen hpre.toTSPre
  intro out
  constructor
  · rintro ⟨sched, final, run, hc, rfl⟩
    refine ⟨s₂, f₂, r₂, c₂, ?_⟩
    exact (hdep final.mem.cell f₂.mem.cell
      (tritonDist_tileScale_agree_on_shared hasInputOff reach p w hhost hpre hA23 run hc r₂ c₂)).symm
  · rintro ⟨sched, final, run, hc, rfl⟩
    refine ⟨s₁, f₁, r₁, c₁, ?_⟩
    exact hdep f₁.mem.cell final.mem.cell
      (tritonDist_tileScale_agree_on_shared hasInputOff reach p w hhost hpre hA23 r₁ c₁ run hc)

/-- Inter-node V0.1 `DistEquiv` on all declared shared observable output cells, resting on
owner-signed D3 rows 316 and 317 (`d3Lowered_R2_implementsAll_onModel`,
`d3Lowered_R3_completes_onModel`). -/
theorem tritonDist_tileScale_distEquiv (hasInputOff : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hpre : JointPre hasInputOff p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    DistEquiv (sourceExactSingleLaunch reach p w) (tsLaunch hasInputOff p w) init
      (observeSharedOutputs p) := by
  apply tritonDist_tileScale_distEquiv_general hasInputOff reach p w hhost hpre hA23
  intro m₁ m₂ hEq
  funext i
  exact hEq _ (Or.inl (List.get_mem _ i))

/-- Inter-node V0.1 `DistEquiv` on the signed S7 `AllToAllV p.compactLayout` output tensor across
all 4 ranks, tokens, and `H` feature lanes, resting on owner-signed D3 rows 316 and 317. -/
theorem tritonDist_tileScale_distEquiv_allToAllV (hasInputOff : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hpre : JointPre hasInputOff p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    DistEquiv (sourceExactSingleLaunch reach p w) (tsLaunch hasInputOff p w) init
      (observeAllToAllV p) := by
  apply tritonDist_tileScale_distEquiv_general hasInputOff reach p w hhost hpre hA23
  intro m₁ m₂ hEq
  funext s d i hi j
  dsimp [observeAllToAllV]
  have hk : i * p.H + j.val < p.count s d * p.H := by
    have hcount : p.compactLayout.count s d = p.count s d := rfl
    rw [hcount] at hi
    have hmul : i * p.H + p.H ≤ p.count s d * p.H := by
      have h1 : i + 1 ≤ p.count s d := hi
      calc i * p.H + p.H = (i + 1) * p.H := by ring
        _ ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H h1
    omega
  have hcell : outputCell d ((p.compactLayout.recvOffset d s + i) * p.H + j.val) =
      p.outputDataCell s d (i * p.H + j.val) := by
    simp only [Params.outputDataCell, Params.compactLayout]
    congr 1
    ring
  rw [hcell, hEq _ (Or.inl ((mem_sharedOutputAddrs p _).mpr (Or.inl ⟨s, d, i * p.H + j.val, hk, rfl⟩)))]

/-! ## 4. V2.2 `DistCrossFrontendEquiv` (`VeriTile.Equiv.CrossFrontendSegments`) -/

/-- Source-side descriptor for a Triton-distributed D3 single-call launch instance. -/
structure TritonDistD3Spec where
  reach : ShmemReach
  p : Params
  w : CellWrites

/-- Source-side descriptor for a TileScale inter-node launch instance (parameterized by
`hasInputOff`, `cfg : TSSyncConfig`, and explicit `declaredOutputs` so negative controls with
broken waits or misrouted tables share the same projection and declared output surface). -/
structure TileScaleD3Spec where
  hasInputOff : Bool
  p : Params
  cfg : TSSyncConfig
  w : CellWrites
  declaredOutputs : List Addr := sharedOutputAddrs p

/-- Adequacy-by-construction `DistFrontendSemantics` for Triton-distributed D3. -/
def tritonDistD3Frontend : DistFrontendSemantics TritonDistD3Spec where
  outputs spec := sharedOutputAddrs spec.p
  complete spec s mem :=
    let l := sourceExactSingleLaunch spec.reach spec.p spec.w
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Adequacy-by-construction `DistSegmentProjection` for Triton-distributed D3. -/
noncomputable def tritonDistD3Projection : DistSegmentProjection (P := Nat) tritonDistD3Frontend where
  lower spec := some (sourceExactSingleLaunch spec.reach spec.p spec.w)
  adequate spec l hl s mem := by
    cases hl
    exact Iff.rfl

/-- Adequacy-by-construction `DistFrontendSemantics` for TileScale inter-node. -/
def tileScaleD3Frontend : DistFrontendSemantics TileScaleD3Spec where
  outputs spec := spec.declaredOutputs
  complete spec s mem :=
    let l := tsLaunchCfg spec.hasInputOff spec.cfg spec.p spec.w
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Adequacy-by-construction `DistSegmentProjection` for TileScale inter-node. -/
def tileScaleD3Projection : DistSegmentProjection (P := TSPC) tileScaleD3Frontend where
  lower spec := some (tsLaunchCfg spec.hasInputOff spec.cfg spec.p spec.w)
  adequate spec l hl s mem := by
    cases hl
    exact Iff.rfl

/-- Inter-node V2.2 `DistCrossFrontendEquiv` resting on owner-signed D3 rows 316 and 317
(`d3Lowered_R2_implementsAll_onModel`, `d3Lowered_R3_completes_onModel`, carrying
`D3HostLaunch2x2` and `A23`). -/
theorem tritonDist_tileScale_distCrossFrontendEquiv (hasInputOff : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {sm sb dm : Nat} (hhost : D3HostLaunch2x2 p sm sb dm)
    {init : DistState} (hpre : JointPre hasInputOff p init)
    (hA23 : Assumption.d3_signal_wait_acquire) :
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨reach, p, w⟩
      ⟨hasInputOff, p, normalCfg, w, sharedOutputAddrs p⟩
      init := by
  obtain ⟨s₁, f₁, r₁, c₁, _⟩ := d3Lowered_R3_completes_onModel reach p w hhost hpre.toValidInit hA23
  obtain ⟨s₂, f₂, r₂, c₂, _⟩ :=
    ts_completes hasInputOff p w hhost.fitsRelay hhost.host.posTokenLen hpre.toTSPre
  refine ⟨sourceExactSingleLaunch reach p w, tsLaunch hasInputOff p w, rfl, rfl, rfl,
    ⟨f₁.mem.cell, s₁, f₁, r₁, c₁, rfl⟩,
    ⟨f₂.mem.cell, s₂, f₂, r₂, c₂, rfl⟩,
    tritonDist_tileScale_distEquiv hasInputOff reach p w hhost hpre hA23⟩

/-! ## 5. Axiom and trust-assumption pins -/

#axiomsClean tritonDist_tileScale_agree_on_shared
/--
info: Trust assumptions used by tritonDist_tileScale_agree_on_shared:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions tritonDist_tileScale_agree_on_shared

#axiomsClean tritonDist_tileScale_both_safe_and_complete
/--
info: Trust assumptions used by tritonDist_tileScale_both_safe_and_complete:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions tritonDist_tileScale_both_safe_and_complete

#axiomsClean tritonDist_tileScale_distEquiv_general
/--
info: Trust assumptions used by tritonDist_tileScale_distEquiv_general:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions tritonDist_tileScale_distEquiv_general

#axiomsClean tritonDist_tileScale_distEquiv
/--
info: Trust assumptions used by tritonDist_tileScale_distEquiv:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions tritonDist_tileScale_distEquiv

#axiomsClean tritonDist_tileScale_distEquiv_allToAllV
/--
info: Trust assumptions used by tritonDist_tileScale_distEquiv_allToAllV:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions tritonDist_tileScale_distEquiv_allToAllV

#axiomsClean tritonDist_tileScale_distCrossFrontendEquiv
/--
info: Trust assumptions used by tritonDist_tileScale_distCrossFrontendEquiv:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions tritonDist_tileScale_distCrossFrontendEquiv

end VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode
