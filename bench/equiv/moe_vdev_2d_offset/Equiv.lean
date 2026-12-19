import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadHeadline
import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Correctness
import VeriTile.Equiv.CrossFrontendSegments

/-!
# K-M.20 (#285): Multi-Rank Equivalence — Triton-Distributed D2 ≡ TileScale `all_to_all_vdev_2d_offset`

Establishes symbolic multi-rank equivalence (for arbitrary rank count `W`, arbitrary thread count
`T ≥ W`, arbitrary valid `Params W`, arbitrary `reach : ShmemReach`, arbitrary `w : CellWrites`,
and every initial state satisfying `JointPre P init`) between:
- **Triton-distributed D2** (`d2Launch P (perThreadComp T hT P) reach w` from `#184` / `#1812`,
  using NVSHMEM puts/gets, K11 signal-pad exchange, cooperative grid rendezvous, and per-thread
  SIMT handoff), and
- **TileScale `all_to_all_vdev_2d_offset`** (`tsLaunch P w` from `#284` / `#285`, using symmetric
  global writes, `T.signal_op` + `T.wait_eq` on `meta_flags` / `comp_flags`, and `grid_barrier`
  software counters).

## Theorems proved
1. `tritonDist_tileScale_agree_on_shared`: Every complete Triton-distributed D2 run and every
   complete TileScale run produce the exact same `MemCell` on every shared observable output cell
   (every delivered `recv_data` row, `out_splits`, post-`cw` `source_offset`, `local_split_offset`
   across all `W` ranks) and every shared frame cell outside both launches' private sync regions.
2. `tritonDist_tileScale_distEquiv_general`: V0.1 `DistEquiv` for any observer depending only on
   `SharedCell P`.
3. `tritonDist_tileScale_distEquiv`: V0.1 `DistEquiv` on the concrete shared observable output
   address list `sharedOutputAddrs P`.
4. `tritonDist_tileScale_distEquiv_allToAllV`: V0.1 `DistEquiv` on the signed S7 `AllToAllV`
   decoded output tensors across all ranks, experts, and decodings `dec`.
5. `tritonDist_tileScale_distCrossFrontendEquiv`: V2.2 `DistCrossFrontendEquiv`
   (`VeriTile.Equiv.CrossFrontendSegments`) connecting `tritonDistD2Projection` and
   `tileScaleD2Projection` on `sharedOutputAddrs P`.

## Adequacy boundary
`tritonDistD2Frontend` / `tritonDistD2Projection` and `tileScaleD2Frontend` / `tileScaleD2Projection`
define source-level `complete` directly via their respective lowered S4 launches (adequacy by
construction, matching `VeriTile.Equiv.CrossFrontend`). These theorems compare the two lowered S4
distributed launches and do not claim an independent Python/TIR operational semantics.
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffset

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

/-! ## 1. Joint precondition and shared observable address surfaces -/

/-- Joint initial-state precondition for comparing Triton-distributed D2 and TileScale D2:
`D2Pre P init` supplies `in_splits`, `in_offset`, zeroed `signal_pad`, and zeroed
`simt_region_handoff`; `TSFlagsZero W init` supplies zeroed TileScale sync arrays
(`meta_flags`, `comp_flags`, `grid_barrier`). -/
def JointPre {W : Nat} (P : Params W) (init : DistState) : Prop :=
  D2Pre P init ∧ TSFlagsZero W init

theorem JointPre.toD2Pre {W : Nat} {P : Params W} {init : DistState}
    (h : JointPre P init) : D2Pre P init := h.1

theorem JointPre.toTSPre {W : Nat} {P : Params W} {init : DistState}
    (h : JointPre P init) : TSPre P init :=
  ⟨fun s j _ => h.1.1 s j, h.2⟩

/-- Delivered `recv_data` addresses across all `W` ranks and all `P.nsplits` tasks. -/
def sharedRecvAddrs {W : Nat} (P : Params W) : List Addr :=
  (List.finRange W).flatMap fun d =>
    (List.range P.nsplits).flatMap fun k =>
      (List.range (P.route.outSplits P.inSplits d.val k)).map fun i =>
        recvCell d.val (P.localOff d.val k + i)

/-- Shared metadata output table addresses (`out_splits`, post-`cw` `source_offset`, and
`local_split_offset`) across all `W` ranks and `k < P.nsplits`. -/
def sharedTableAddrs {W : Nat} (P : Params W) : List Addr :=
  (List.finRange W).flatMap fun d =>
    (List.range P.nsplits).flatMap fun k =>
      [outSplitsCell d.val k, srcOffCell d.val k, localOffCell d.val k]

/-- Complete list of declared shared observable output addresses across all `W` ranks.
Excludes both launches' private synchronization and scratch regions (`signal_pad`, `partial_sum`,
non-global CTA 0 spaces for Triton-distributed D2; `meta_flags`, `comp_flags`, `grid_barrier`
for TileScale D2). -/
def sharedOutputAddrs {W : Nat} (P : Params W) : List Addr :=
  sharedRecvAddrs P ++ sharedTableAddrs P

theorem mem_sharedRecvAddrs {W : Nat} (P : Params W) (q : Addr) :
    q ∈ sharedRecvAddrs P ↔
      ∃ d : Fin W, ∃ k < P.nsplits, ∃ i < P.route.outSplits P.inSplits d.val k,
        q = recvCell d.val (P.localOff d.val k + i) := by
  simp only [sharedRecvAddrs, List.mem_flatMap, List.mem_finRange, List.mem_range, List.mem_map,
    true_and, eq_comm]

theorem mem_sharedTableAddrs {W : Nat} (P : Params W) (q : Addr) :
    q ∈ sharedTableAddrs P ↔
      ∃ d : Fin W, ∃ k < P.nsplits,
        q = outSplitsCell d.val k ∨ q = srcOffCell d.val k ∨ q = localOffCell d.val k := by
  simp only [sharedTableAddrs, List.mem_flatMap, List.mem_finRange, List.mem_range, List.mem_cons,
    List.not_mem_nil, or_false, true_and]

theorem mem_sharedOutputAddrs {W : Nat} (P : Params W) (q : Addr) :
    q ∈ sharedOutputAddrs P ↔
      (∃ d : Fin W, ∃ k < P.nsplits, ∃ i < P.route.outSplits P.inSplits d.val k,
        q = recvCell d.val (P.localOff d.val k + i)) ∨
      (∃ d : Fin W, ∃ k < P.nsplits,
        q = outSplitsCell d.val k ∨ q = srcOffCell d.val k ∨ q = localOffCell d.val k) := by
  simp only [sharedOutputAddrs, List.mem_append, mem_sharedRecvAddrs, mem_sharedTableAddrs]

/-- Any address in the shared observable surface: either a declared shared output cell or a
shared frame cell untouched by both Triton-distributed D2 and TileScale D2. -/
def SharedCell {W : Nat} (P : Params W) (q : Addr) : Prop :=
  q ∈ sharedOutputAddrs P ∨ (¬ WrittenCell P q ∧ ¬ TSTouched P q)

/-- V0.1 / V2.2 observer reading every declared shared output cell in `sharedOutputAddrs P`. -/
def observeSharedOutputs {W : Nat} (P : Params W) (mem : Addr → MemCell) :
    Fin (sharedOutputAddrs P).length → MemCell :=
  fun i => mem ((sharedOutputAddrs P).get i)

/-- S7 `AllToAllV` decoded receive-tensor observer for expert `e` across all `W` ranks. -/
def observeAllToAllV {W : Nat} (P : Params W) (dec : MemCell → ℝ) (e : Nat)
    (mem : Addr → MemCell) :
    (s : Fin W) → (d : Fin W) → (i : Nat) →
      i < (P.route.layout P.inSplits P.inOff P.localOff e).count s d → ℝ :=
  fun s d i _ =>
    dec (mem (recvCell d.val ((P.route.layout P.inSplits P.inOff P.localOff e).recvOffset d s + i)))

/-! ## 2. Exact postcondition agreement on all shared cells and S7 tensors -/

/-- Any Triton-distributed D2 final configuration satisfying `Postcondition P init` and any
TileScale final configuration satisfying `TSPost P init` agree cell-for-cell on every
`SharedCell P`. -/
theorem postconditions_agree_on_shared {W : Nat} {P : Params W} {init : DistState}
    {f₁ : Config Nat} {f₂ : Config TSPC}
    (hp₁ : Postcondition P init f₁) (hp₂ : TSPost P init f₂) :
    ∀ q, SharedCell P q → f₁.mem.cell q = f₂.mem.cell q := by
  intro q hq
  rcases hq with hout | ⟨hnt₁, hnt₂⟩
  · rcases (mem_sharedOutputAddrs P q).mp hout with
      ⟨d, k, hk, i, hi, rfl⟩ | ⟨d, k, hk, rfl | rfl | rfl⟩
    · rw [hp₁.1 d k hk i hi, hp₂.1 d k hk i hi]
    · have h1 := (readsNat_iff.mp (hp₁.2.2.1 d k hk).1)
      have h2 := (readsNat_iff.mp (hp₂.2.2.1 d k hk).1)
      rw [h1, h2]
    · have h1 := (readsNat_iff.mp (hp₁.2.2.1 d k hk).2.1)
      have h2 := (readsNat_iff.mp (hp₂.2.2.1 d k hk).2.1)
      rw [h1, h2]
    · have h1 := (readsNat_iff.mp (hp₁.2.2.1 d k hk).2.2)
      have h2 := (readsNat_iff.mp (hp₂.2.2.1 d k hk).2.2)
      rw [h1, h2]
  · rw [hp₁.2.2.2 q hnt₁, hp₂.2.2.2.2.2 q hnt₂]

/-- Cell-for-cell agreement between any complete Triton-distributed D2 run and any complete
TileScale D2 run from `JointPre P init`. -/
theorem tritonDist_tileScale_agree_on_shared {W : Nat} (T : Nat) (hT : W ≤ T) (P : Params W)
    (reach : ShmemReach) (w : CellWrites) {init : DistState} (hpre : JointPre P init)
    {sched₁ sched₂ : Schedule} {f₁ : Config Nat} {f₂ : Config TSPC}
    (run₁ : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched₁ f₁)
    (hc₁ : Complete f₁)
    (run₂ : Run (tsLaunch P w) ((tsLaunch P w).initial init) sched₂ f₂)
    (hc₂ : Complete f₂) :
    ∀ q, SharedCell P q → f₁.mem.cell q = f₂.mem.cell q :=
  postconditions_agree_on_shared
    (perThread_final_post hpre.toD2Pre run₁ hc₁)
    (ts_post P w hpre.toTSPre _ _ run₂ hc₂)

/-- Both launches are safe, data-race-free, progress-complete (`CanCompleteFromEveryPrefix`),
and admit complete runs (`Completes`) from every `JointPre P init`. -/
theorem tritonDist_tileScale_both_safe_and_complete {W : Nat} (T : Nat) (hT : W ≤ T) (P : Params W)
    (reach : ShmemReach) (w : CellWrites) {init : DistState} (hpre : JointPre P init) :
    let d2 := d2Launch P (perThreadComp T hT P) reach w
    let ts := tsLaunch P w
    Safe d2 init ∧ Completes d2 init ∧ CanCompleteFromEveryPrefix d2 init ∧
    Safe ts init ∧ Completes ts init ∧ CanCompleteFromEveryPrefix ts init := by
  obtain ⟨⟨hs₁, _⟩, hc₁, hcc₁, _⟩ := perThread_headline T hT P reach w init hpre.toD2Pre
  exact ⟨hs₁, hc₁, hcc₁, ts_safe P w hpre.toTSPre, ts_completes P w hpre.toTSPre,
    ts_canComplete P w hpre.toTSPre⟩

/-! ## 3. V0.1 `DistEquiv` theorems (shared outputs, general shared observers, S7 `AllToAllV`) -/

/-- General multi-rank V0.1 `DistEquiv`: Triton-distributed D2 and TileScale D2 have identical
complete-output sets for every observer `obs` that depends only on `SharedCell P`. -/
theorem tritonDist_tileScale_distEquiv_general {W : Nat} {O : Type}
    (T : Nat) (hT : W ≤ T) (P : Params W) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hpre : JointPre P init)
    (obs : (Addr → MemCell) → O)
    (hdep : ∀ m₁ m₂, (∀ q, SharedCell P q → m₁ q = m₂ q) → obs m₁ = obs m₂) :
    DistEquiv (d2Launch P (perThreadComp T hT P) reach w) (tsLaunch P w) init obs := by
  obtain ⟨⟨_, _⟩, ⟨s₁, f₁, r₁, c₁, _⟩, _, _⟩ := perThread_headline T hT P reach w init hpre.toD2Pre
  obtain ⟨s₂, f₂, r₂, c₂, _⟩ := ts_completes P w hpre.toTSPre
  intro out
  constructor
  · rintro ⟨sched, final, run, hc, rfl⟩
    refine ⟨s₂, f₂, r₂, c₂, ?_⟩
    exact (hdep final.mem.cell f₂.mem.cell
      (tritonDist_tileScale_agree_on_shared T hT P reach w hpre run hc r₂ c₂)).symm
  · rintro ⟨sched, final, run, hc, rfl⟩
    refine ⟨s₁, f₁, r₁, c₁, ?_⟩
    exact hdep f₁.mem.cell final.mem.cell
      (tritonDist_tileScale_agree_on_shared T hT P reach w hpre r₁ c₁ run hc)

/-- Multi-rank V0.1 `DistEquiv` on all declared shared observable output cells
(`recv_data` delivered rows, `out_splits`, post-`cw` `source_offset`, `local_split_offset` across
all `W` ranks). -/
theorem tritonDist_tileScale_distEquiv {W : Nat} (T : Nat) (hT : W ≤ T) (P : Params W)
    (reach : ShmemReach) (w : CellWrites) {init : DistState} (hpre : JointPre P init) :
    DistEquiv (d2Launch P (perThreadComp T hT P) reach w) (tsLaunch P w) init
      (observeSharedOutputs P) := by
  apply tritonDist_tileScale_distEquiv_general T hT P reach w hpre
  intro m₁ m₂ hEq
  funext i
  exact hEq _ (Or.inl (List.get_mem _ i))

/-- Multi-rank V0.1 `DistEquiv` on the signed S7 `AllToAllV` decoded receive tensors for every
decoding `dec : MemCell → ℝ` and every expert `e < P.E` across all `W` ranks. -/
theorem tritonDist_tileScale_distEquiv_allToAllV {W : Nat}
    (T : Nat) (hT : W ≤ T) (P : Params W) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hpre : JointPre P init)
    (dec : MemCell → ℝ) {e : Nat} (he : e < P.E) :
    DistEquiv (d2Launch P (perThreadComp T hT P) reach w) (tsLaunch P w) init
      (observeAllToAllV P dec e) := by
  obtain ⟨⟨_, _⟩, ⟨s₁, f₁, r₁, c₁, _⟩, _, _⟩ := perThread_headline T hT P reach w init hpre.toD2Pre
  obtain ⟨s₂, f₂, r₂, c₂, _⟩ := ts_completes P w hpre.toTSPre
  have hobsEq : ∀ (fA : Config Nat) (fB : Config TSPC),
      Postcondition P init fA → TSPost P init fB →
      observeAllToAllV P dec e fA.mem.cell = observeAllToAllV P dec e fB.mem.cell := by
    intro fA fB hpA hpB
    funext s d i hi
    have hA := hpA.2.1 dec e he s d i hi ()
    have hB := hpB.2.1 dec e he s d i hi ()
    simpa [observeAllToAllV, view, recvCell] using hA.trans hB.symm
  intro out
  constructor
  · rintro ⟨sched, final, run, hc, rfl⟩
    refine ⟨s₂, f₂, r₂, c₂, ?_⟩
    exact (hobsEq final f₂ (perThread_final_post hpre.toD2Pre run hc)
      (ts_post P w hpre.toTSPre _ _ r₂ c₂)).symm
  · rintro ⟨sched, final, run, hc, rfl⟩
    refine ⟨s₁, f₁, r₁, c₁, ?_⟩
    exact hobsEq f₁ final (perThread_final_post hpre.toD2Pre r₁ c₁)
      (ts_post P w hpre.toTSPre _ _ run hc)

/-! ## 4. V2.2 `DistCrossFrontendEquiv` (`VeriTile.Equiv.CrossFrontendSegments`) -/

/-- Source-side descriptor for a Triton-distributed D2 launch instance. -/
structure TritonDistD2Spec where
  W : Nat
  T : Nat
  hT : W ≤ T
  P : Params W
  reach : ShmemReach
  w : CellWrites

/-- Source-side descriptor for a TileScale `all_to_all_vdev_2d_offset` launch instance
(parameterized by `cfg : TSSyncConfig` and explicit `declaredOutputs` so negative controls with
broken waits or misrouted tables share the same projection and declared output surface). -/
structure TileScaleD2Spec where
  W : Nat
  P : Params W
  cfg : TSSyncConfig
  w : CellWrites
  declaredOutputs : List Addr := sharedOutputAddrs P

/-- Adequacy-by-construction `DistFrontendSemantics` for Triton-distributed D2. -/
def tritonDistD2Frontend : DistFrontendSemantics TritonDistD2Spec where
  outputs spec := sharedOutputAddrs spec.P
  complete spec s mem :=
    let l := d2Launch spec.P (perThreadComp spec.T spec.hT spec.P) spec.reach spec.w
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Adequacy-by-construction `DistSegmentProjection` for Triton-distributed D2. -/
noncomputable def tritonDistD2Projection : DistSegmentProjection (P := Nat) tritonDistD2Frontend where
  lower spec := some (d2Launch spec.P (perThreadComp spec.T spec.hT spec.P) spec.reach spec.w)
  adequate spec l hl s mem := by
    cases hl
    exact Iff.rfl

/-- Adequacy-by-construction `DistFrontendSemantics` for TileScale D2. -/
def tileScaleD2Frontend : DistFrontendSemantics TileScaleD2Spec where
  outputs spec := spec.declaredOutputs
  complete spec s mem :=
    let l := tsLaunchCfg spec.P spec.cfg spec.w
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Adequacy-by-construction `DistSegmentProjection` for TileScale D2. -/
def tileScaleD2Projection : DistSegmentProjection (P := TSPC) tileScaleD2Frontend where
  lower spec := some (tsLaunchCfg spec.P spec.cfg spec.w)
  adequate spec l hl s mem := by
    cases hl
    exact Iff.rfl

/-- Multi-rank V2.2 `DistCrossFrontendEquiv`: Triton-distributed D2 and TileScale
`all_to_all_vdev_2d_offset` are cross-frontend equivalent on all shared observable outputs
(`sharedOutputAddrs P`) across arbitrary rank count `W`, thread count `T ≥ W`, valid `Params W`,
`reach : ShmemReach`, `w : CellWrites`, and every `JointPre P init`. -/
theorem tritonDist_tileScale_distCrossFrontendEquiv {W : Nat} (T : Nat) (hT : W ≤ T) (P : Params W)
    (reach : ShmemReach) (w : CellWrites) {init : DistState} (hpre : JointPre P init) :
    DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection
      ⟨W, T, hT, P, reach, w⟩
      ⟨W, P, normalCfg, w, sharedOutputAddrs P⟩
      init := by
  obtain ⟨_, ⟨s₁, f₁, r₁, c₁, _⟩, _, _⟩ := perThread_headline T hT P reach w init hpre.toD2Pre
  obtain ⟨s₂, f₂, r₂, c₂, _⟩ := ts_completes P w hpre.toTSPre
  refine ⟨d2Launch P (perThreadComp T hT P) reach w, tsLaunch P w, rfl, rfl, rfl,
    ⟨f₁.mem.cell, s₁, f₁, r₁, c₁, rfl⟩,
    ⟨f₂.mem.cell, s₂, f₂, r₂, c₂, rfl⟩,
    tritonDist_tileScale_distEquiv T hT P reach w hpre⟩

/-! ## 5. Axiom and trust-assumption pins -/

#axiomsClean tritonDist_tileScale_agree_on_shared
/--
info: Trust assumptions used by tritonDist_tileScale_agree_on_shared:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_agree_on_shared

#axiomsClean tritonDist_tileScale_both_safe_and_complete
/--
info: Trust assumptions used by tritonDist_tileScale_both_safe_and_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_both_safe_and_complete

#axiomsClean tritonDist_tileScale_distEquiv_general
/--
info: Trust assumptions used by tritonDist_tileScale_distEquiv_general:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_distEquiv_general

#axiomsClean tritonDist_tileScale_distEquiv
/--
info: Trust assumptions used by tritonDist_tileScale_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_distEquiv

#axiomsClean tritonDist_tileScale_distEquiv_allToAllV
/--
info: Trust assumptions used by tritonDist_tileScale_distEquiv_allToAllV:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_distEquiv_allToAllV

#axiomsClean tritonDist_tileScale_distCrossFrontendEquiv
/--
info: Trust assumptions used by tritonDist_tileScale_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_distCrossFrontendEquiv

end VeriTile.Bench.Equiv.MoeVdev2DOffset
