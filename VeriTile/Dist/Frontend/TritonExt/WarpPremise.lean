import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.WarpPrefix
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! Opt-in CUDA warp premise definitions and model-level two-level scan theorems
for #1137 (owner decision list cm, option c1′).

Default M7 lowering in `LanguageExtra.lean` / `Segments.lean` is unchanged:
when `LaunchArgs.warpPremise = none`, `laneid`, `__shfl_up_sync_i32`, and
`__shfl_sync_i32` still lower to `.unspecified` (`none`, stopping at
`Cursor.prepare` with no projection and no event), and `Body.checkedThreadArgs`
/ `Body.regionPrograms` still refuse 32 or more group-zero lanes with
warp-scoped shuffles or warp-scoped shmem events (`__shfl_up_sync_i32`,
`__shfl_sync_i32`, `signalWarp`; `laneid` alone was never refused at
projection and only stops at `Cursor.prepare`).

This module defines explicit named premises for the opt-in reading:

Warp-geometry premise (used by `D2ScanPremises.geometry` below):
1. `WarpGeometry threadCount`: `0 < threadCount ∧ threadCount % 32 = 0`
   (`warpOf t = t / 32`, `laneOf t = t % 32`).

Frontend-level oracle premises (defined here for future root-level theorems;
not yet hypotheses of any theorem in this module):
2. `CudaLaneIdPremise`: `laneid()` returns `t % 32` for every lane `t < threadCount`.
3. `CudaShflUpOracleStep` / `CudaShflSyncOracleStep`: per-step value contracts
   for `WarpPremiseOracle.shuffle` on `.up` and `.index` (`srcLane : Fin 32`).

Model-level algebraic premises used by the theorems below (universally
quantified over every shuffle value oracle and participation mask):
4. `WarpUniformControl`: every lane `l < 32` of a warp participates uniformly
   in each active shuffle step under full mask `0xFFFFFFFF`.
5. `CudaShflUpPremise`: `__shfl_up_sync_i32(0xFFFFFFFF, val, δ)` returns
   lane `l - δ`'s operand within the same warp when `δ ≤ l`, and lane `l`'s
   own operand otherwise.
6. `CudaShflSyncPremise`: `__shfl_sync_i32(0xFFFFFFFF, val, k)` returns
   lane `k`'s operand within the same warp.

Using these model-level premises, we prove:
- Single-warp 32-lane inclusive prefix correctness over `WarpPrefix.LoopRun`
  and `WarpPrefix.UnrollRun` (`WarpPrefix.sourceLoop`).
- Model-level D2 two-level block scan (`D2ScanRun`/`D2ScanIter`, hand-transcribed
  from `single_block_prefix_sum_kernel_scan_scan`, `all_to_all_vdev_2d_offset.py:61-93`,
  not the lowered D2 `Body`, its events, or its stores) for arbitrary `nsplits`
  and `1 ≤ numWarps ≤ 32`, specialized to 1024 lanes (`num_warps = 32`) for both
  exclusive and inclusive modes over any `[AddCommGroup α]` (including `Int` and
  overflowing `BitVec 32`).
- Model-level single-step `MAJOR_ALIGN > 1` row-end alignment for one tile index
  `k` (`D2:128-133`, not the enclosing loop over `k` at `D2:125-133` and not the
  lowered D2 `Body`).

Requirement 4's root-level D2 theorem over the lowered D2 `Body` remains open
(#1137 stays open). `__shfl_down_sync_i32` is out of scope. -/

namespace VeriTile.Dist.Frontend.TritonExt.WarpPremise
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open scoped BigOperators

/-- Warp index of flat CTA thread index `t` under CUDA 32-lane warps. -/
def warpOf (t : Nat) : Nat := t / 32

/-- Intra-warp lane index of flat CTA thread index `t` under CUDA 32-lane warps. -/
def laneOf (t : Nat) : Nat := t % 32

/-- Explicit warp-geometry premise: a nonempty launch whose lane count is a
multiple of the 32-lane CUDA warp width (e.g., 32 or 1024). -/
def WarpGeometry (threadCount : Nat) : Prop :=
  0 < threadCount ∧ threadCount % 32 = 0

/-- Explicit `laneid` premise for the opt-in `WarpPremiseOracle`: at `(site, step)`,
`laneid()` returns `t % 32` for every launched lane `t < threadCount`. -/
def CudaLaneIdPremise (threadCount site step : Nat) (oracle : WarpPremiseOracle) : Prop :=
  ∀ t, t < threadCount → oracle.laneId site t step = laneOf t

/-- Explicit `__shfl_up_sync_i32` premise for the opt-in `WarpPremiseOracle`
at a single dynamic shuffle occurrence `(site, step)` with uniform stride `delta`,
full mask `0xFFFFFFFF`, and per-lane operand values `inp : Nat → Int`. -/
def CudaShflUpOracleStep (numWarps site step delta : Nat) (inp : Nat → Int)
    (oracle : WarpPremiseOracle) : Prop :=
  ∀ w, w < numWarps → ∀ l, l < 32 →
    oracle.shuffle .up site (w * 32 + l) step =
      if delta ≤ l then inp (w * 32 + (l - delta)) else inp (w * 32 + l)

/-- Explicit `__shfl_sync_i32` premise for the opt-in `WarpPremiseOracle`
at a single dynamic shuffle occurrence `(site, step)` with uniform source lane
`srcLane : Fin 32` (`srcLane < 32`), full mask `0xFFFFFFFF`, and per-lane
operand values `inp : Nat → Int`. Not yet a hypothesis of any theorem in this module. -/
def CudaShflSyncOracleStep (numWarps site step : Nat) (srcLane : Fin 32) (inp : Nat → Int)
    (oracle : WarpPremiseOracle) : Prop :=
  ∀ w, w < numWarps → ∀ l, l < 32 →
    oracle.shuffle .index site (w * 32 + l) step = inp (w * 32 + srcLane.val)

/-! ## Algebraic 32-lane Hillis-Steele warp scan under explicit premises -/

/-- Per-lane value vector for one 32-lane CUDA warp. -/
abbrev WarpVec (α : Type) := Fin 32 → α

/-- Single iteration of `warp_prefix_sum_kernel` at stride `i`, parameterized by
an arbitrary shuffle value oracle `oracle` and per-lane participation flag `active`. -/
def warpStep {α : Type} [Add α]
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool)
    (i : Nat) (cur next : WarpVec α) : Prop :=
  ∀ l : Fin 32,
    next l =
      if active i l then
        if i ≤ l.val then cur l + oracle i cur l else cur l
      else cur l

/-- Explicit warp-uniform control-flow hypothesis: all 32 lanes of the warp
participate in every shuffle iteration whose stride satisfies `i < bound`. -/
def WarpUniformControl (bound : Int) (active : Nat → Fin 32 → Bool) : Prop :=
  ∀ (i : Nat), (i : Int) < bound → ∀ l : Fin 32, active i l = Bool.true

/-- Explicit CUDA `shfl_up` value premise (full mask `0xFFFFFFFF`, 32-lane warp):
at every active stride `i < bound`, lane `l` receives `cur (l - i)` when `i ≤ l`,
and `cur l` otherwise. -/
def CudaShflUpPremise {α : Type} (bound : Int)
    (oracle : Nat → WarpVec α → Fin 32 → α) : Prop :=
  ∀ (i : Nat), (i : Int) < bound → ∀ (cur : WarpVec α) (l : Fin 32),
    oracle i cur l =
      if h : i ≤ l.val then cur ⟨l.val - i, by omega⟩ else cur l

/-- Explicit CUDA `shfl_sync` broadcast premise (full mask `0xFFFFFFFF`, 32-lane warp):
for a broadcast from `srcLane < 32`, every active lane `l` receives `cur srcLane`. -/
def CudaShflSyncPremise {α : Type} (oracle : Fin 32 → WarpVec α → Fin 32 → α) : Prop :=
  ∀ (srcLane : Fin 32) (cur : WarpVec α) (l : Fin 32),
    oracle srcLane cur l = cur srcLane

/-- Reference functional `shfl_up` oracle realizing `CudaShflUpPremise`. -/
def exactShflUp {α : Type} : Nat → WarpVec α → Fin 32 → α :=
  fun i cur l => if h : i ≤ l.val then cur ⟨l.val - i, by omega⟩ else cur l

/-- Reference functional `shfl_sync` oracle realizing `CudaShflSyncPremise`. -/
def exactShflSync {α : Type} : Fin 32 → WarpVec α → Fin 32 → α :=
  fun srcLane cur _ => cur srcLane

/-- Uniform all-active warp participation mask realizing `WarpUniformControl`. -/
def allActive : Nat → Fin 32 → Bool := fun _ _ => Bool.true

/-- Inclusive prefix sum over lanes `0..l` of a 32-lane warp. -/
def warpInclusivePrefix {α : Type} [AddCommMonoid α] (init : WarpVec α) (l : Fin 32) : α :=
  ∑ j ∈ Finset.range (l.val + 1), if h : j < 32 then init ⟨j, h⟩ else 0

private def windowSum {α : Type} [AddCommMonoid α] (k : Nat) (init : WarpVec α) (l : Fin 32) : α :=
  ∑ j ∈ (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k),
    if h : j < 32 then init ⟨j, h⟩ else 0

private theorem windowSum_zero {α : Type} [AddCommMonoid α] (init : WarpVec α) (l : Fin 32) :
    windowSum 0 init l = init l := by
  unfold windowSum
  have hset : (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ 0) = {l.val} := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_singleton, pow_zero]
    omega
  rw [hset, Finset.sum_singleton]
  simp [l.isLt]

private theorem windowSum_succ {α : Type} [AddCommMonoid α]
    (k : Nat) (init : WarpVec α) (l : Fin 32) :
    windowSum (k + 1) init l =
      if 2 ^ k ≤ l.val then
        windowSum k init l + windowSum k init ⟨l.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le _ _) l.isLt⟩
      else
        windowSum k init l := by
  unfold windowSum
  split_ifs with h
  · have hunion :
        (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ (k + 1)) =
        (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k) ∪
        (Finset.range (l.val - 2 ^ k + 1)).filter (fun j => (l.val - 2 ^ k) - j < 2 ^ k) := by
      ext j
      simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_range, pow_succ]
      omega
    have hdisj :
        Disjoint
          ((Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k))
          ((Finset.range (l.val - 2 ^ k + 1)).filter (fun j => (l.val - 2 ^ k) - j < 2 ^ k)) := by
      rw [Finset.disjoint_left]
      intro j hj1 hj2
      simp only [Finset.mem_filter, Finset.mem_range] at hj1 hj2
      omega
    rw [hunion, Finset.sum_union hdisj]
  · congr 1
    ext j
    simp only [Finset.mem_filter, Finset.mem_range, pow_succ]
    omega

private theorem windowSum_ge_five {α : Type} [AddCommMonoid α]
    (k : Nat) (hk : 5 ≤ k) (init : WarpVec α) (l : Fin 32) :
    windowSum k init l = warpInclusivePrefix init l := by
  unfold windowSum warpInclusivePrefix
  have hpow : 32 ≤ 2 ^ k := by
    calc 32 = 2 ^ 5 := by decide
      _ ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) hk
  congr 1
  ext j
  simp only [Finset.mem_filter, Finset.mem_range]
  have hl := l.isLt
  omega

private theorem unrollRun_windowSum {α : Type} [AddCommMonoid α]
    (bound : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool)
    (hUniform : WarpUniformControl bound active)
    (hPremise : CudaShflUpPremise bound oracle)
    (init : WarpVec α) :
    ∀ (fuel k : Nat) (out : WarpVec α),
      UnrollRun bound (warpStep oracle active) fuel (2 ^ k) (windowSum k init) out →
      ∀ l : Fin 32, (l.val : Int) < bound →
        (∀ m : Nat, m < 32 → bound ≤ (2 ^ (k + fuel) : Nat) →
          out l = warpInclusivePrefix init l) := by
  intro fuel
  induction fuel with
  | zero =>
    intro k out hrun l hl _ _ hbound
    cases hrun
    simp only [Nat.add_zero] at hbound
    have hlt : l.val < 2 ^ k := by omega
    unfold windowSum warpInclusivePrefix
    congr 1
    ext j
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  | succ fuel ih =>
    intro k out hrun l hl _ _ hbound
    cases hrun with
    | stop hnot =>
      have hlt : l.val < 2 ^ k := by omega
      unfold windowSum warpInclusivePrefix
      congr 1
      ext j
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    | next hguard hstep hrest =>
      rename_i mid
      have hmid : mid = windowSum (k + 1) init := by
        funext lane
        rw [hstep lane, hUniform (2 ^ k) hguard lane, hPremise (2 ^ k) hguard (windowSum k init) lane]
        simp only [ite_true]
        rw [windowSum_succ k init lane]
        split_ifs <;> rfl
      subst hmid
      have hpow : 2 ^ k * 2 = 2 ^ (k + 1) := by rw [pow_succ]
      rw [hpow] at hrest
      have hbound' : bound ≤ (2 ^ ((k + 1) + fuel) : Nat) := by
        simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hbound
      exact ih (k + 1) out hrest l hl 0 (by decide) hbound'

/-- Single-warp inclusive prefix theorem over `WarpPrefix.LoopRun` (for any
`validLen ≤ 32`, universally quantified over `oracle`, `active`, `init`, `out`):
for every active lane `l < validLen`, `out l = warpInclusivePrefix init l`. -/
theorem warp_loopRun_inclusivePrefix {α : Type} [AddCommMonoid α]
    (validLen : Nat) (hLen : validLen ≤ 32)
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool)
    (hUniform : WarpUniformControl (min ((validLen : Int) * 2) 32) active)
    (hPremise : CudaShflUpPremise (min ((validLen : Int) * 2) 32) oracle)
    (init out : WarpVec α)
    (hrun : LoopRun (min ((validLen : Int) * 2) 32) (warpStep oracle active) 1 init out) :
    ∀ l : Fin 32, l.val < validLen → out l = warpInclusivePrefix init l := by
  intro l hl
  have hunroll : UnrollRun (min ((validLen : Int) * 2) 32) (warpStep oracle active)
      unrollFuel 1 init out :=
    (sourceLoop ((validLen : Int) * 2) (warpStep oracle active) init out).mp hrun
  have hinit : init = windowSum 0 init := by
    funext j; exact (windowSum_zero init j).symm
  rw [hinit] at hunroll
  have hlBound : (l.val : Int) < min ((validLen : Int) * 2) 32 := by
    have := l.isLt
    omega
  exact unrollRun_windowSum (min ((validLen : Int) * 2) 32) oracle active hUniform hPremise
    init unrollFuel 0 out hunroll l hlBound 0 (by decide) (by norm_num [unrollFuel])

/-- Existence of a `LoopRun` for any `[Add α]`, `bound`, `oracle`, `active`, `init`. -/
theorem warp_loopRun_exists {α : Type} [Add α]
    (twiceLen : Int)
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool)
    (init : WarpVec α) :
    ∃ out : WarpVec α,
      LoopRun (min twiceLen 32) (warpStep oracle active) 1 init out := by
  suffices ∀ (fuel i : Nat) (cur : WarpVec α),
      ∃ out : WarpVec α, UnrollRun (min twiceLen 32) (warpStep oracle active) fuel i cur out by
    obtain ⟨out, hout⟩ := this unrollFuel 1 init
    exact ⟨out, (sourceLoop twiceLen (warpStep oracle active) init out).mpr hout⟩
  intro fuel
  induction fuel with
  | zero => intro i cur; exact ⟨cur, .exhausted⟩
  | succ fuel ih =>
    intro i cur
    by_cases h : (i : Int) < min twiceLen 32
    · let next : WarpVec α := fun l =>
        if active i l then if i ≤ l.val then cur l + oracle i cur l else cur l else cur l
      obtain ⟨out, hout⟩ := ih (i * 2) next
      exact ⟨out, .next h (fun _ => rfl) hout⟩
    · exact ⟨cur, .stop h⟩

/-! ## D2 two-level block scan (`single_block_prefix_sum_kernel_scan_scan`, `MAJOR_ALIGN = 1`) -/

/-- Functional ceiling division matching `tl.cdiv(a, b)` for `0 < b`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Model-level iteration `iter` of D2's `MAJOR_ALIGN <= 1` two-level block scan
(hand-transcribed from `all_to_all_vdev_2d_offset.py:61-93`, not the lowered D2 `Body`)
for a CTA with `numWarps` warps (`numWarps * 32` lanes, e.g. `numWarps = 32` → 1024 lanes).

All shuffle values and warp participation masks are universally quantified
parameters (`phase1Oracle`, `phase1Active` for each warp `w < numWarps`, and
`phase2Oracle`, `phase2Active` for warp 0's partial-sum scan). -/
structure D2ScanIter {α : Type} [AddCommGroup α]
    (nsplits numWarps : Nat) (exclusive : Bool)
    (split : Nat → α) (iter : Nat)
    (partialBefore partialAfter : Nat → α)
    (resBefore resAfter : Nat → α)
    (phase1Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Fin 32 → Bool) : Type where
  /-- Phase 1 (D2:64-74): each warp `w < numWarps` runs `warp_prefix_sum_kernel`
  on its 32-element tile `tileStart = (iter * numWarps + w) * 32`. -/
  phase1Out : Nat → WarpVec α
  phase1Run : ∀ w, w < numWarps →
    let warpTaskId := iter * numWarps + w
    let tileStart := warpTaskId * 32
    let validLen := min 32 (nsplits - tileStart)
    0 < validLen →
      LoopRun (min ((validLen : Int) * 2) 32)
        (warpStep (phase1Oracle w) (phase1Active w)) 1
        (fun l : Fin 32 => if l.val < validLen then split (tileStart + l.val) else 0)
        (phase1Out w)
  /-- Phase 1 partial-sum publication before the first `__syncthreads()` (D2:73-75). -/
  phase1Partial : Nat → α
  phase1Partial_spec : ∀ w, w < numWarps →
    let warpTaskId := iter * numWarps + w
    let tileStart := warpTaskId * 32
    let validLen := min 32 (nsplits - tileStart)
    (hpos : 0 < validLen) →
      phase1Partial warpTaskId = phase1Out w ⟨validLen - 1, by omega⟩
  phase1Partial_prev : ∀ idx, idx < iter * numWarps → phase1Partial idx = partialBefore idx
  /-- Phase 2 (D2:78-87): warp 0 runs `warp_prefix_sum_kernel` over this iteration's
  `numTilesThisIter = min numWarps (totalTiles - iter * numWarps)` tile totals,
  adds `partialBefore (iter * numWarps - 1)` when `iter > 0`, and writes `partialAfter`
  before the second `__syncthreads()`. -/
  phase2Out : WarpVec α
  phase2Run :
    let totalTiles := cdiv nsplits 32
    let numTilesThisIter := min numWarps (totalTiles - iter * numWarps)
    LoopRun (min ((numTilesThisIter : Int) * 2) 32)
      (warpStep phase2Oracle phase2Active) 1
      (fun l : Fin 32 =>
        if l.val < numTilesThisIter then phase1Partial (iter * numWarps + l.val) else 0)
      phase2Out
  partialAfter_cur : ∀ l : Fin 32,
    let totalTiles := cdiv nsplits 32
    let numTilesThisIter := min numWarps (totalTiles - iter * numWarps)
    l.val < numTilesThisIter →
      partialAfter (iter * numWarps + l.val) =
        if 0 < iter then phase2Out l + partialBefore (iter * numWarps - 1)
        else phase2Out l
  partialAfter_prev : ∀ idx, idx < iter * numWarps → partialAfter idx = partialBefore idx
  /-- Phase 3 (D2:90-93): each active lane adds `partialAfter (warpTaskId - 1)` when
  `warpTaskId > 0` and stores `resAfter (tileStart + l)`. -/
  resAfter_cur : ∀ w, w < numWarps → ∀ l : Fin 32,
    let warpTaskId := iter * numWarps + w
    let tileStart := warpTaskId * 32
    let validLen := min 32 (nsplits - tileStart)
    l.val < validLen →
      let val := split (tileStart + l.val)
      let prefixTarget := if exclusive then phase1Out w l - val else phase1Out w l
      resAfter (tileStart + l.val) =
        if 0 < warpTaskId then prefixTarget + partialAfter (warpTaskId - 1)
        else prefixTarget
  resAfter_prev : ∀ j, j < iter * numWarps * 32 → resAfter j = resBefore j

/-- Complete `iters`-iteration execution of D2's `MAJOR_ALIGN <= 1` block scan. -/
inductive D2ScanRun {α : Type} [AddCommGroup α]
    (nsplits numWarps : Nat) (exclusive : Bool) (split : Nat → α)
    (phase1Oracle : Nat → Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Nat → Fin 32 → Bool) :
    Nat → (Nat → α) → (Nat → α) → Prop where
  | zero :
    D2ScanRun nsplits numWarps exclusive split
      phase1Oracle phase1Active phase2Oracle phase2Active
      0 (fun _ => 0) (fun _ => 0)
  | succ {iter : Nat} {pPrev rPrev pNext rNext : Nat → α} :
    D2ScanRun nsplits numWarps exclusive split
      phase1Oracle phase1Active phase2Oracle phase2Active
      iter pPrev rPrev →
    Nonempty (D2ScanIter nsplits numWarps exclusive split iter pPrev pNext rPrev rNext
      (phase1Oracle iter) (phase1Active iter) (phase2Oracle iter) (phase2Active iter)) →
    D2ScanRun nsplits numWarps exclusive split
      phase1Oracle phase1Active phase2Oracle phase2Active
      (iter + 1) pNext rNext

/-- Combined model-level premises for D2's two-level scan across all `iters`
iterations (warp geometry, uniform control flow, and `shfl_up` contract).
Lane identity in `D2ScanIter`/`D2ScanRun` comes from `Fin 32` indexing; a
future root-level theorem over the lowered D2 `Body` will connect `CudaLaneIdPremise`. -/
structure D2ScanPremises {α : Type} (nsplits numWarps iters : Nat)
    (phase1Oracle : Nat → Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Nat → Fin 32 → Bool) : Prop where
  geometry : WarpGeometry (numWarps * 32)
  warpsBound : numWarps ≤ 32
  phase1Uniform : ∀ iter < iters, ∀ w < numWarps,
    let validLen := min 32 (nsplits - (iter * numWarps + w) * 32)
    WarpUniformControl (min ((validLen : Int) * 2) 32) (phase1Active iter w)
  phase1ShflUp : ∀ iter < iters, ∀ w < numWarps,
    let validLen := min 32 (nsplits - (iter * numWarps + w) * 32)
    CudaShflUpPremise (min ((validLen : Int) * 2) 32) (phase1Oracle iter w)
  phase2Uniform : ∀ iter < iters,
    let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
    WarpUniformControl (min ((numTiles : Int) * 2) 32) (phase2Active iter)
  phase2ShflUp : ∀ iter < iters,
    let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
    CudaShflUpPremise (min ((numTiles : Int) * 2) 32) (phase2Oracle iter)

private theorem sum_range_split {α : Type} [AddCommMonoid α] (f : Nat → α) (a b : Nat) :
    ∑ m ∈ Finset.range (a + b), f m =
      (∑ m ∈ Finset.range a, f m) + ∑ j ∈ Finset.range b, f (a + j) := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [← Nat.add_assoc, Finset.sum_range_succ, Finset.sum_range_succ, ih, add_assoc]

private theorem sum_tile_blocks {α : Type} [AddCommMonoid α] (f : Nat → α) (start count : Nat) :
    ∑ t ∈ Finset.range count, (∑ j ∈ Finset.range 32, f ((start + t) * 32 + j)) =
      ∑ j ∈ Finset.range (count * 32), f (start * 32 + j) := by
  induction count with
  | zero => simp
  | succ count ih =>
    rw [Finset.sum_range_succ, ih, Nat.succ_mul, sum_range_split]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    congr 1
    omega

private theorem warpInclusivePrefix_tile {α : Type} [AddCommMonoid α]
    (split : Nat → α) (tileStart validLen : Nat) (_hLen : validLen ≤ 32)
    (l : Fin 32) (hl : l.val < validLen) :
    warpInclusivePrefix
      (fun j : Fin 32 => if j.val < validLen then split (tileStart + j.val) else 0) l =
      ∑ j ∈ Finset.range (l.val + 1), split (tileStart + j) := by
  unfold warpInclusivePrefix
  apply Finset.sum_congr rfl
  intro j hj
  rw [Finset.mem_range] at hj
  have hj32 : j < 32 := by omega
  have hjv : j < validLen := by omega
  simp [hj32, hjv]

private theorem d2_scan_invariant {α : Type} [AddCommGroup α]
    (nsplits numWarps iters : Nat) (exclusive : Bool) (split : Nat → α)
    (phase1Oracle : Nat → Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises nsplits numWarps iters
      phase1Oracle phase1Active phase2Oracle phase2Active) :
    ∀ {k : Nat} {p r : Nat → α}, k ≤ iters →
      D2ScanRun nsplits numWarps exclusive split
        phase1Oracle phase1Active phase2Oracle phase2Active k p r →
      (∀ idx, idx < min (k * numWarps) (cdiv nsplits 32) →
        p idx = ∑ m ∈ Finset.range (min nsplits ((idx + 1) * 32)), split m) ∧
      (∀ j, j < min nsplits (k * numWarps * 32) →
        r j = if exclusive then ∑ m ∈ Finset.range j, split m
              else ∑ m ∈ Finset.range (j + 1), split m) := by
  intro k p r hk hrun
  induction hrun with
  | zero =>
    constructor <;> intro x hx <;> omega
  | @succ iter pPrev rPrev pNext rNext hprev hstepNe ih =>
    obtain ⟨hstep⟩ := hstepNe
    have hiter : iter < iters := by omega
    obtain ⟨ihP, ihR⟩ := ih (by omega)
    have hWpos : 0 < numWarps := by
      have := hPrem.geometry.1
      omega
    have hWle : numWarps ≤ 32 := hPrem.warpsBound
    -- Phase 1 value for every valid tile in this iteration
    have hPhase1 : ∀ w, w < numWarps → ∀ l : Fin 32,
        let warpTaskId := iter * numWarps + w
        let tileStart := warpTaskId * 32
        let validLen := min 32 (nsplits - tileStart)
        l.val < validLen →
          hstep.phase1Out w l = ∑ j ∈ Finset.range (l.val + 1), split (tileStart + j) := by
      intro w hw l warpTaskId tileStart validLen hl
      have hpos : 0 < validLen := by omega
      have hvl : validLen ≤ 32 := Nat.min_le_left _ _
      have hOut := warp_loopRun_inclusivePrefix validLen hvl
        (phase1Oracle iter w) (phase1Active iter w)
        (hPrem.phase1Uniform iter hiter w hw)
        (hPrem.phase1ShflUp iter hiter w hw)
        _ (hstep.phase1Out w) (hstep.phase1Run w hw hpos) l hl
      rw [hOut]
      exact warpInclusivePrefix_tile split tileStart validLen hvl l hl
    -- Tile sum for each tile in this iteration
    have hTilePartial : ∀ w, w < numWarps →
        iter * numWarps + w < cdiv nsplits 32 →
        hstep.phase1Partial (iter * numWarps + w) =
          ∑ j ∈ Finset.range (min 32 (nsplits - (iter * numWarps + w) * 32)),
            split ((iter * numWarps + w) * 32 + j) := by
      intro w hw htile
      have hstartLt : (iter * numWarps + w) * 32 < nsplits := by
        unfold cdiv at htile
        have : iter * numWarps + w + 1 ≤ (nsplits + 32 - 1) / 32 := htile
        have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
        omega
      have hpos : 0 < min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
      rw [hstep.phase1Partial_spec w hw hpos]
      have hl : (⟨min 32 (nsplits - (iter * numWarps + w) * 32) - 1, by omega⟩ : Fin 32).val <
          min 32 (nsplits - (iter * numWarps + w) * 32) := by dsimp; omega
      have h1 := hPhase1 w hw ⟨min 32 (nsplits - (iter * numWarps + w) * 32) - 1, by omega⟩ hl
      dsimp at h1
      have hadd : min 32 (nsplits - (iter * numWarps + w) * 32) - 1 + 1 =
          min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
      simpa [hadd] using h1
    -- Phase 2 prefix sums of tile totals
    have hPhase2 : ∀ idx, idx < min ((iter + 1) * numWarps) (cdiv nsplits 32) →
        pNext idx = ∑ m ∈ Finset.range (min nsplits ((idx + 1) * 32)), split m := by
      intro idx hidx
      by_cases hprevIdx : idx < iter * numWarps
      · rw [hstep.partialAfter_prev idx hprevIdx]
        exact ihP idx (by omega)
      · have hw : idx - iter * numWarps < numWarps := by
          have : (iter + 1) * numWarps = iter * numWarps + numWarps := by ring
          omega
        have hltTiles : idx < cdiv nsplits 32 := by omega
        set w := idx - iter * numWarps with hwDef
        have hidxEq : idx = iter * numWarps + w := by omega
        have hnt : min numWarps (cdiv nsplits 32 - iter * numWarps) ≤ 32 := by omega
        have hwLtNt : w < min numWarps (cdiv nsplits 32 - iter * numWarps) := by omega
        have hfin : (⟨w, by omega⟩ : Fin 32).val <
            min numWarps (cdiv nsplits 32 - iter * numWarps) := hwLtNt
        rw [hidxEq, hstep.partialAfter_cur ⟨w, by omega⟩ hfin]
        have hOut2 := warp_loopRun_inclusivePrefix
          (min numWarps (cdiv nsplits 32 - iter * numWarps)) hnt
          (phase2Oracle iter) (phase2Active iter)
          (hPrem.phase2Uniform iter hiter) (hPrem.phase2ShflUp iter hiter)
          _ hstep.phase2Out hstep.phase2Run ⟨w, by omega⟩ hfin
        rw [hOut2]
        -- Simplify warpInclusivePrefix to sum over t ∈ range (w + 1)
        have hsum2 :
            warpInclusivePrefix
              (fun l : Fin 32 =>
                if l.val < min numWarps (cdiv nsplits 32 - iter * numWarps) then
                  hstep.phase1Partial (iter * numWarps + l.val)
                else 0) ⟨w, by omega⟩ =
            ∑ t ∈ Finset.range (w + 1), hstep.phase1Partial (iter * numWarps + t) := by
          unfold warpInclusivePrefix
          apply Finset.sum_congr rfl
          intro t ht
          rw [Finset.mem_range] at ht
          have ht32 : t < 32 := by omega
          have htNt : t < min numWarps (cdiv nsplits 32 - iter * numWarps) := by omega
          simp [ht32, htNt]
        rw [hsum2]
        -- Sum of tile totals for t = 0..w equals sum from iter*numWarps*32 to min nsplits ((idx+1)*32)
        have htailSum :
            ∑ t ∈ Finset.range (w + 1), hstep.phase1Partial (iter * numWarps + t) =
            ∑ j ∈ Finset.range (min nsplits ((iter * numWarps + w + 1) * 32) - iter * numWarps * 32),
              split (iter * numWarps * 32 + j) := by
          rw [Finset.sum_range_succ]
          -- First w tiles are all full 32-element tiles because (iter*numWarps + w)*32 < nsplits
          have hlastStartLt : (iter * numWarps + w) * 32 < nsplits := by
            unfold cdiv at hltTiles
            have : iter * numWarps + w + 1 ≤ (nsplits + 32 - 1) / 32 := by omega
            have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
            omega
          have hfirstW :
              ∑ t ∈ Finset.range w, hstep.phase1Partial (iter * numWarps + t) =
              ∑ j ∈ Finset.range (w * 32), split (iter * numWarps * 32 + j) := by
            rw [← sum_tile_blocks split (iter * numWarps) w]
            apply Finset.sum_congr rfl
            intro t ht
            rw [Finset.mem_range] at ht
            rw [hTilePartial t (by omega) (by omega)]
            have hfull : min 32 (nsplits - (iter * numWarps + t) * 32) = 32 := by omega
            rw [hfull]
          rw [hfirstW, hTilePartial w hw (by omega)]
          have hlenEq :
              min nsplits ((iter * numWarps + w + 1) * 32) - iter * numWarps * 32 =
              w * 32 + min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
          rw [hlenEq, sum_range_split]
          congr 1
          apply Finset.sum_congr rfl
          intro j _
          congr 1
          omega
        rw [htailSum]
        split_ifs with hiterPos
        · have hprevTile : iter * numWarps - 1 < min (iter * numWarps) (cdiv nsplits 32) := by
            have : 1 ≤ iter * numWarps := Nat.mul_pos hiterPos hWpos
            omega
          rw [ihP (iter * numWarps - 1) hprevTile]
          have hprevEnd : min nsplits ((iter * numWarps - 1 + 1) * 32) = iter * numWarps * 32 := by
            have : 1 ≤ iter * numWarps := Nat.mul_pos hiterPos hWpos
            have hlastStartLt : (iter * numWarps + w) * 32 < nsplits := by
              unfold cdiv at hltTiles
              have : iter * numWarps + w + 1 ≤ (nsplits + 32 - 1) / 32 := by omega
              have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
              omega
            have hsub : iter * numWarps - 1 + 1 = iter * numWarps := by omega
            rw [hsub]
            omega
          rw [hprevEnd, add_comm, ← sum_range_split]
          congr 1
          have hlastStartLt : (iter * numWarps + w) * 32 < nsplits := by
            unfold cdiv at hltTiles
            have : iter * numWarps + w + 1 ≤ (nsplits + 32 - 1) / 32 := by omega
            have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
            omega
          have hleEnd : iter * numWarps * 32 ≤ min nsplits ((iter * numWarps + w + 1) * 32) := by
            have : iter * numWarps * 32 ≤ (iter * numWarps + w) * 32 :=
              Nat.mul_le_mul_right 32 (Nat.le_add_right _ _)
            have : iter * numWarps * 32 ≤ (iter * numWarps + w + 1) * 32 :=
              Nat.mul_le_mul_right 32 (by omega)
            omega
          exact congrArg Finset.range (Nat.add_sub_cancel' hleEnd)
        · have hiter0 : iter = 0 := by omega
          subst hiter0
          simp
    -- Now prove both parts of the invariant
    refine ⟨hPhase2, ?_⟩
    intro j hj
    by_cases hprevJ : j < iter * numWarps * 32
    · rw [hstep.resAfter_prev j hprevJ]
      exact ihR j (by omega)
    · have hjN : j < nsplits := by omega
      have hjBound : j < (iter + 1) * numWarps * 32 := by omega
      set warpTaskId := j / 32 with hwtDef
      set lNat := j % 32 with hlDef
      have hw : warpTaskId - iter * numWarps < numWarps := by
        have : (iter + 1) * numWarps * 32 = iter * numWarps * 32 + numWarps * 32 := by ring
        omega
      set w := warpTaskId - iter * numWarps with hwDef
      have hwtEq : warpTaskId = iter * numWarps + w := by omega
      have hjDecomp : j = (iter * numWarps + w) * 32 + lNat := by omega
      have hl32 : lNat < 32 := Nat.mod_lt j (by decide)
      have hlValid : lNat < min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
      rw [hjDecomp, hstep.resAfter_cur w hw ⟨lNat, hl32⟩ hlValid]
      have hp1 := hPhase1 w hw ⟨lNat, hl32⟩ hlValid
      dsimp at hp1
      rw [hp1]
      have hprefixTarget :
          (if exclusive then
              (∑ m ∈ Finset.range (lNat + 1), split ((iter * numWarps + w) * 32 + m)) -
                split ((iter * numWarps + w) * 32 + lNat)
            else ∑ m ∈ Finset.range (lNat + 1), split ((iter * numWarps + w) * 32 + m)) =
          if exclusive then ∑ m ∈ Finset.range lNat, split ((iter * numWarps + w) * 32 + m)
          else ∑ m ∈ Finset.range (lNat + 1), split ((iter * numWarps + w) * 32 + m) := by
        cases exclusive <;> simp [Finset.sum_range_succ]
      rw [hprefixTarget]
      by_cases hwtPos : 0 < iter * numWarps + w
      · simp only [hwtPos, ↓reduceIte]
        have hprevTileLt : iter * numWarps + w - 1 < min ((iter + 1) * numWarps) (cdiv nsplits 32) := by
          have : (iter * numWarps + w) * 32 < nsplits := by omega
          unfold cdiv
          have hdiv : iter * numWarps + w < (nsplits + 32 - 1) / 32 := by
            have : (iter * numWarps + w + 1) * 32 ≤ nsplits + 32 - 1 := by omega
            exact (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mpr this
          have : (iter + 1) * numWarps = iter * numWarps + numWarps := by ring
          omega
        rw [hPhase2 (iter * numWarps + w - 1) hprevTileLt]
        have hprevEnd : min nsplits ((iter * numWarps + w - 1 + 1) * 32) =
            (iter * numWarps + w) * 32 := by
          have hsub : iter * numWarps + w - 1 + 1 = iter * numWarps + w := by omega
          rw [hsub]
          omega
        rw [hprevEnd]
        cases exclusive
        · simp only [Bool.false_eq_true, ↓reduceIte]
          rw [add_comm, ← sum_range_split]
          congr 1
        · simp only [↓reduceIte]
          rw [add_comm, ← sum_range_split]
      · simp only [hwtPos, ↓reduceIte]
        have hwt0 : iter * numWarps + w = 0 := by omega
        rw [hwt0]
        cases exclusive <;> simp

/-- Model-level D2 scan theorem over `D2ScanRun`/`D2ScanIter` (hand-transcribed
from `single_block_prefix_sum_kernel_scan_scan`, `MAJOR_ALIGN = 1`,
`all_to_all_vdev_2d_offset.py:61-93`; not the lowered D2 `Body`): universally
quantified over all shuffle oracles, participation masks, input `split`,
`nsplits`, and `1 ≤ numWarps ≤ 32`. Under `D2ScanPremises`, after
`iters = cdiv (cdiv nsplits 32) numWarps` iterations, every output element
`j < nsplits` holds the exact exclusive (or inclusive) prefix sum. -/
theorem d2_scan_majorAlign1_correct {α : Type} [AddCommGroup α]
    (nsplits numWarps : Nat) (exclusive : Bool) (split : Nat → α)
    (phase1Oracle : Nat → Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises nsplits numWarps (cdiv (cdiv nsplits 32) numWarps)
      phase1Oracle phase1Active phase2Oracle phase2Active)
    (pFinal resFinal : Nat → α)
    (hrun : D2ScanRun nsplits numWarps exclusive split
      phase1Oracle phase1Active phase2Oracle phase2Active
      (cdiv (cdiv nsplits 32) numWarps) pFinal resFinal) :
    ∀ j, j < nsplits →
      resFinal j =
        if exclusive then ∑ m ∈ Finset.range j, split m
        else ∑ m ∈ Finset.range (j + 1), split m := by
  have hInv := (d2_scan_invariant nsplits numWarps (cdiv (cdiv nsplits 32) numWarps)
    exclusive split phase1Oracle phase1Active phase2Oracle phase2Active
    hPrem (le_refl _) hrun).2
  have hWpos : 0 < numWarps := by
    have := hPrem.geometry.1; omega
  have hcover : nsplits ≤ cdiv (cdiv nsplits 32) numWarps * numWarps * 32 := by
    have h1 : cdiv nsplits 32 ≤ cdiv (cdiv nsplits 32) numWarps * numWarps := by
      set t := cdiv nsplits 32
      change t ≤ (t + numWarps - 1) / numWarps * numWarps
      have hdm := Nat.div_add_mod (t + numWarps - 1) numWarps
      rw [Nat.mul_comm] at hdm
      have hmod := Nat.mod_lt (t + numWarps - 1) hWpos
      omega
    have h2 : nsplits ≤ cdiv nsplits 32 * 32 := by
      unfold cdiv
      have := Nat.div_add_mod (nsplits + 32 - 1) 32
      have hmod := Nat.mod_lt (nsplits + 32 - 1) (by decide : 0 < 32)
      omega
    exact Nat.le_trans h2 (Nat.mul_le_mul_right 32 h1)
  intro j hj
  exact hInv j (by omega)

/-- Model-level 1024-lane (`num_warps = 32`) exclusive-offset specialization of
`d2_scan_majorAlign1_correct` (`D2ScanRun`/`D2ScanIter`, not the lowered D2 `Body`). -/
theorem d2_scan_1024_exclusive_correct {α : Type} [AddCommGroup α]
    (nsplits : Nat) (split : Nat → α)
    (phase1Oracle : Nat → Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises nsplits 32 (cdiv (cdiv nsplits 32) 32)
      phase1Oracle phase1Active phase2Oracle phase2Active)
    (pFinal resFinal : Nat → α)
    (hrun : D2ScanRun nsplits 32 Bool.true split
      phase1Oracle phase1Active phase2Oracle phase2Active
      (cdiv (cdiv nsplits 32) 32) pFinal resFinal) :
    ∀ j, j < nsplits → resFinal j = ∑ m ∈ Finset.range j, split m := by
  intro j hj
  simpa using d2_scan_majorAlign1_correct nsplits 32 Bool.true split
    phase1Oracle phase1Active phase2Oracle phase2Active hPrem pFinal resFinal hrun j hj

/-- Existence of a `D2ScanRun` for any `nsplits`, `numWarps`, `exclusive`, `split`,
and arbitrary oracles/masks, proving non-vacuity of `d2_scan_majorAlign1_correct`. -/
theorem d2_scan_run_exists {α : Type} [AddCommGroup α]
    (nsplits numWarps : Nat) (exclusive : Bool) (split : Nat → α)
    (phase1Oracle : Nat → Nat → Nat → WarpVec α → Fin 32 → α)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec α → Fin 32 → α)
    (phase2Active : Nat → Nat → Fin 32 → Bool)
    (iters : Nat) :
    ∃ pFinal resFinal : Nat → α,
      D2ScanRun nsplits numWarps exclusive split
        phase1Oracle phase1Active phase2Oracle phase2Active
        iters pFinal resFinal := by
  induction iters with
  | zero => exact ⟨fun _ => 0, fun _ => 0, .zero⟩
  | succ iter ih =>
    obtain ⟨pPrev, rPrev, hprev⟩ := ih
    have hp1Ex : ∀ w, ∃ out : WarpVec α,
        let tileStart := (iter * numWarps + w) * 32
        let validLen := min 32 (nsplits - tileStart)
        LoopRun (min ((validLen : Int) * 2) 32)
          (warpStep (phase1Oracle iter w) (phase1Active iter w)) 1
          (fun l : Fin 32 => if l.val < validLen then split (tileStart + l.val) else 0) out :=
      fun w => warp_loopRun_exists _ _ _ _
    let p1Out : Nat → WarpVec α := fun w => Classical.choose (hp1Ex w)
    let p1Part : Nat → α := fun idx =>
      if idx < iter * numWarps then pPrev idx
      else
        let tileStart := idx * 32
        let validLen := min 32 (nsplits - tileStart)
        if hpos : 0 < validLen then p1Out (idx - iter * numWarps) ⟨validLen - 1, by omega⟩
        else 0
    have hp2Ex : ∃ out : WarpVec α,
        let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
        LoopRun (min ((numTiles : Int) * 2) 32)
          (warpStep (phase2Oracle iter) (phase2Active iter)) 1
          (fun l : Fin 32 => if l.val < numTiles then p1Part (iter * numWarps + l.val) else 0) out :=
      warp_loopRun_exists _ _ _ _
    let p2Out : WarpVec α := Classical.choose hp2Ex
    let pNext : Nat → α := fun idx =>
      if idx < iter * numWarps then pPrev idx
      else if hlt : idx - iter * numWarps < 32 then
        if 0 < iter then p2Out ⟨idx - iter * numWarps, hlt⟩ + pPrev (iter * numWarps - 1)
        else p2Out ⟨idx - iter * numWarps, hlt⟩
      else pPrev idx
    let rNext : Nat → α := fun j =>
      if j < iter * numWarps * 32 then rPrev j
      else
        let wt := j / 32
        let lNat := j % 32
        let w := wt - iter * numWarps
        let val := split j
        let pref := if exclusive then p1Out w ⟨lNat, Nat.mod_lt j (by decide)⟩ - val
                    else p1Out w ⟨lNat, Nat.mod_lt j (by decide)⟩
        if 0 < wt then pref + pNext (wt - 1) else pref
    refine ⟨pNext, rNext, .succ hprev ⟨?_⟩⟩
    refine {
      phase1Out := p1Out
      phase1Run := fun w _ _ => Classical.choose_spec (hp1Ex w)
      phase1Partial := p1Part
      phase1Partial_spec := by
        intro w _
        dsimp only
        intro hpos
        dsimp only [p1Part]
        have hnot : ¬ iter * numWarps + w < iter * numWarps := by omega
        have hsub : iter * numWarps + w - iter * numWarps = w := by omega
        simp [hnot, hpos, hsub]
      phase1Partial_prev := by
        intro idx hlt
        simp [p1Part, hlt]
      phase2Out := p2Out
      phase2Run := Classical.choose_spec hp2Ex
      partialAfter_cur := by
        intro l _
        dsimp [pNext]
        have hnot : ¬ iter * numWarps + l.val < iter * numWarps := by omega
        have hsub : iter * numWarps + l.val - iter * numWarps = l.val := by omega
        simp [hnot, hsub, l.isLt]
      partialAfter_prev := by
        intro idx hlt
        simp [pNext, hlt]
      resAfter_cur := by
        intro w _ l
        dsimp only
        intro _
        dsimp only [rNext]
        have hnot : ¬ (iter * numWarps + w) * 32 + l.val < iter * numWarps * 32 := by omega
        have hdiv : ((iter * numWarps + w) * 32 + l.val) / 32 = iter * numWarps + w := by
          have := l.isLt; omega
        have hmod : ((iter * numWarps + w) * 32 + l.val) % 32 = l.val := by
          have := l.isLt; omega
        have hsub : iter * numWarps + w - iter * numWarps = w := by omega
        simp only [hnot, ↓reduceIte, hdiv, hmod, hsub]
      resAfter_prev := by
        intro j hlt
        simp [rNext, hlt]
    }

/-! ## D2 `MAJOR_ALIGN > 1` row-end alignment via `__shfl_sync_i32` (D2:125-134) -/

/-- Row-end alignment function from `all_to_all_vdev_2d_offset.py:129-130`:
rounds `x` up to a positive multiple of `align` (`align > 0`). -/
def alignRowEnd (align x : Int) : Int :=
  max (((x + align - 1) / align) * align) align

/-- Single row-end broadcast step (D2:128-133) in warp 0 for tile index `k : Fin 32`,
parameterized by an arbitrary `__shfl_sync_i32` oracle and per-lane participation mask. -/
def majorAlignShflStep (align : Int)
    (syncOracle : Fin 32 → WarpVec Int → Fin 32 → Int)
    (syncActive : Fin 32 → Fin 32 → Bool)
    (k : Fin 32) (cur : WarpVec Int) : WarpVec Int :=
  fun l =>
    if syncActive k l then
      let rowEndSum := syncOracle k cur l
      let delta := alignRowEnd align rowEndSum - rowEndSum
      if k.val ≤ l.val then cur l + delta else cur l
    else cur l

/-- Model-level single-step theorem for one tile index `k` (hand-transcribed from
`D2:128-133`; does not cover the enclosing loop over `k` at `D2:125-133` or the
lowered D2 `Body`): under uniform all-32-lane participation at `k` and
`CudaShflSyncPremise`, the `__shfl_sync_i32(0xFFFFFFFF, prefix_inclusive, k)`
alignment step aligns lane `k` to `alignRowEnd align (cur k)`, shifts every lane
`l ≥ k` by the exact same `delta` (preserving intra-row relative differences),
and leaves every lane `l < k` unchanged. -/
theorem d2_majorAlign_shflSync_correct (align : Int) (hAlign : 0 < align)
    (syncOracle : Fin 32 → WarpVec Int → Fin 32 → Int)
    (syncActive : Fin 32 → Fin 32 → Bool)
    (k : Fin 32)
    (hUniform : ∀ l : Fin 32, syncActive k l = Bool.true)
    (hPremise : CudaShflSyncPremise syncOracle)
    (cur : WarpVec Int) :
    let next := majorAlignShflStep align syncOracle syncActive k cur
    next k = alignRowEnd align (cur k) ∧
    (∀ l : Fin 32, k.val ≤ l.val →
      next l - cur l = alignRowEnd align (cur k) - cur k) ∧
    (∀ l : Fin 32, l.val < k.val → next l = cur l) ∧
    (0 < next k ∧ next k % align = 0) := by
  dsimp only [majorAlignShflStep]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hUniform k, hPremise k cur k]
    simp
  · intro l hl
    rw [hUniform l, hPremise k cur l]
    simp [hl]
  · intro l hl
    rw [hUniform l, hPremise k cur l]
    have hnot : ¬ k.val ≤ l.val := by omega
    simp [hnot]
  · rw [hUniform k, hPremise k cur k]
    simp only [ite_true, le_refl, add_sub_cancel]
    unfold alignRowEnd
    constructor
    · exact lt_of_lt_of_le hAlign (le_max_right _ _)
    · by_cases hle : ((cur k + align - 1) / align) * align ≤ align
      · rw [max_eq_right hle]
        exact Int.emod_self
      · rw [max_eq_left (le_of_not_ge hle)]
        exact Int.mul_emod_left _ _

end VeriTile.Dist.Frontend.TritonExt.WarpPremise
