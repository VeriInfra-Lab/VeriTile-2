import bench.tilelang.p2p.GeneratedLaunchLink
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2596: Tail-CTA `T.get_block` cut refusal for non-divisible `M` (`M mod block_M ≠ 0`) on
pinned TileScale `_kernel_get_block` (`bench/tilelang/p2p/References/P2PGetBlock.lean`, from
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`testing/python/distributed/primitives/comm/test_put_get.py:35-49`), resolving the `#3141`
`M mod block_M = 0` boundary strictly additively in a single new file under `bench/tilelang/p2p/`.

The launch arguments themselves are accepted (`p2pNonDivScaleArgs_valid`,
`p2pNonDivLaunch_start_prefix`), launching the tail CTA (`grid = [ceildiv M block_M]`); the refusal
happens at the tail CTA's first `T.get_block` cut (`"slice outside region"`), which gives
`Dist.Fault` at the initial configuration `L.initial`.

### Pin inspection and model coverage gap (`tile-ai/tilescale@71e71457`)
In the vendored source `bench/tilelang/p2p/test_put_get.py:35-49`, `_kernel_get_block(M, num_rank,
block_M, threads)` declares 1D tensors `dst: T.Tensor((M), "float32")` and
`src: T.Tensor((M), "float32")`, launches `with T.Kernel(T.ceildiv(M, block_M), threads=threads)
as (bx):`, and invokes:
`T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]),
size=block_M, src_pe=rank[0] ^ 1)`
followed by `T.fence_sys()`.
- The pin neither refuses non-divisible `M` nor asserts divisibility (`comm.py:62-66` lowers
  `get_block` to `tl.tileop.get` with compile-time constant `size=block_M`, `copy.h` `cp_block<N>`
  / `threadgroup_cp<N>` copy `N` elements unconditionally, and
  `src/transform/legalize_safe_memory_access.cc:496-499, 613-620` checks only the start index
  `bx * block_M < M` on `call_extern` / atomic calls). The host test (`test_put_get.py:25-27`)
  only runs `_M = 65536, _BLOCK_M = 4096, _THREADS = 128` (`M % block_M = 0`).
- **Source-inferred candidate overrun (not observed on a GPU):** whenever `M % block_M ≠ 0`,
  `ceildiv M block_M = M / block_M + 1`, so the pin launches tail CTA
  `bx = M / block_M = ceildiv M block_M - 1`, and by source inspection its fixed `block_M`-element
  transfer starting at `bx * block_M` is inferred (not observed on hardware) to copy past the end
  of both `M`-element tensors (`bx * block_M + block_M = ceildiv M block_M * block_M > M`).
- **Model coverage gap:** the model does not describe an out-of-bounds tail copy; instead it fails
  closed at the tail CTA's first `T.get_block` cut (`"slice outside region"`). Refusing
  non-divisible `M` is therefore a coverage gap of the model, not a refusal of the pin.

### Inherited hand-written parts and scope (see `GeneratedLaunchLink.lean`)
This module inherits the bench-local harness and hand-written parts of `GeneratedLaunchLink.lean`:
- hand-supplied `p2pNonDivScaleArgs` (`numRanks = 2`, `signalRegion = none`, `symmetric`,
  `dstAddr`/`srcAddr` bases, `support = Ops.supportConservative`, and `consts`);
- the hand-written `#threads` prefix of `launchBody`;
- the bench-local `promoteLocalRank` rewrite (observable-event bisimulation proved relative to the
  bench-local `uint64` cell model in `PromoteLocalRankEquiv.lean`);
- the bench-local `boundLaunchWithP2P` (not the front end's `UnifiedLaunch` / `rewrittenLaunchAt`);
- W6 `T.fence_sys()` modeled as `.fence .plain`, which is weaker than the pin's `acq_rel` fence.

### What this module commits (strictly additive, zero edits outside this file)
1. **Exact divisibility boundary** (`ceildiv_mul_le_iff_mod_eq_zero`,
   `all_cta_slices_inBounds_iff_mod_eq_zero`, `ceildiv_blockM_plus_one`):
   for `0 < block_M`, every CTA slice `[bx * block_M, bx * block_M + block_M)` for
   `bx < ceildiv M block_M` stays inside `[0, M)` if and only if `M % block_M = 0`.
2. **General launch arguments for arbitrary `(M, block_M, threads)`** (`p2pNonDivScaleArgs`,
   `p2pNonDivThreads`, `p2pNonDivLaunch`): sets `grid = [ceildiv M block_M]` and tensor extents
   `[M]` without assuming `M % block_M = 0`, proving `ScaleArgs.valid = true`, `FootprintSound`,
   and clean start + local prefix execution on every CTA including the tail CTA
   (`p2pNonDivScaleArgs_valid`, `p2pNonDivLaunch_footprints`, `p2pNonDivLaunch_start_prefix`).
3. **Exact fail-closed refusal at the tail CTA's first `T.get_block` cut for arbitrary
   non-divisible `M`** (`nonDiv_tail_getBlock_refused`,
   `nonDiv_launch_initial_fault_and_no_complete`):
   for any `block_M > 0` and any `M` with `M % block_M ≠ 0` (and `(M / block_M) * block_M < 2^31`),
   on the tail CTA `bx = M / block_M = ceildiv M block_M - 1`, `PutCut.range` on both `src` and
   `dst`, `Cursor.getBlockPlan`, `resolveCutWithP2P`, and `cutAfterWithP2P` all fail closed with
   the exact diagnostic `"slice outside region"` from `Expr.Region.select`. Consequently, every
   tail-CTA thread's initial segment returns `none` on every state `τ`, `Dist.Fault` holds
   immediately at `L.initial init` (so `¬ Dist.Safe`), every reachable configuration keeps the
   tail-CTA threads stuck at their start PC, and `¬ Dist.Completes`.
4. **Interior CTAs still succeed cleanly** (`nonDiv_interior_cta_getBlockPlan_ok`):
   every interior CTA `bx < M / block_M` stays within `[0, M)` and resolves `Cursor.getBlockPlan`
   to the exact remote-to-local transfer plan and load event.
5. **Required probe at `M = block_M + 1`** (symbolic `probe_blockM_plus_one_symbolic`, concrete
   `probe_concrete_block4_M5` at `block_M = 4, M = 5`, and `probe_concrete_block128_M129` at
   `block_M = 128, M = 129`): proves CTA `0` (`[0, block_M)`) succeeds while tail CTA `1`
   (`[block_M, 2 * block_M)` on extent `block_M + 1`) fails closed with `"slice outside region"`,
   yielding `segment.run = none`, `Dist.Fault`, `¬ Dist.Safe`, and `¬ Dist.Completes`.
6. **Positive & floor-div contrasts + `M = 0` edge case** (`divisible_launch_eq_genLaunch`,
   `positive_contrast_block4_M4_and_M8`, `floordiv_launch_inBounds_but_misses_tail`,
   `zero_extent_edge_case`): on divisible `M = numBlocks * block_M`, `p2pNonDivLaunch` equals
   `GeneratedLaunchLink.p2pGenLaunch` identically. In `positive_contrast_block4_M4_and_M8`, the
   `M = 2 * block_M` (`M = 8, block_M = 4`) control checks `Cursor.getBlockPlan` at the plan level
   only (while multi-CTA S4 traces for `M = 2 * block_M = 16, block_M = 8, threads = 2` transfer
   via `divisible_launch_eq_genLaunch 2 8 2` from landed
   `GeneratedLaunchLink.witness_multithread_multicta_traces`). Truncating the grid to `M / block_M`
   keeps launched CTAs in bounds yet leaves tail element `M - 1` uncovered. -/

namespace VeriTile.Bench.TileScaleP2P.NonDivisibleM
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)
open VeriTile.Bench.TileScaleP2P
open VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink
open VeriTile.Bench.TileScaleP2P.References.P2PGetBlock

/-! ## 1. Exact divisibility boundary (`M mod block_M = 0`) -/

/-- When `0 < block_M` and `M % block_M ≠ 0`, `ceildiv M block_M = M / block_M + 1` and
`M < ceildiv M block_M * block_M`. -/
theorem ceildiv_eq_div_add_one_of_mod_ne_zero {M block_M : Nat}
    (hb : 0 < block_M) (hmod : M % block_M ≠ 0) :
    ceildiv M block_M = M / block_M + 1 ∧
    M < ceildiv M block_M * block_M := by
  have hrem : 0 < M % block_M := Nat.pos_of_ne_zero hmod
  have hremLt : M % block_M < block_M := Nat.mod_lt M hb
  have hdm := Nat.div_add_mod M block_M
  have hcd : ceildiv M block_M = M / block_M + 1 := by
    unfold ceildiv
    have h1 : M + block_M - 1 = block_M * (M / block_M) + (M % block_M + block_M - 1) := by omega
    rw [h1, Nat.mul_add_div hb]
    have h2 : (M % block_M + block_M - 1) / block_M = 1 := by
      have ha : M % block_M + block_M - 1 = block_M * 1 + (M % block_M - 1) := by omega
      rw [ha, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega : M % block_M - 1 < block_M)]
    omega
  refine ⟨hcd, ?_⟩
  rw [hcd, Nat.add_mul, Nat.one_mul, Nat.mul_comm (M / block_M) block_M]
  omega

/-- When `0 < block_M` and `M % block_M = 0`, `ceildiv M block_M = M / block_M` and
`ceildiv M block_M * block_M = M`. -/
theorem ceildiv_eq_div_of_mod_eq_zero {M block_M : Nat}
    (hb : 0 < block_M) (hmod : M % block_M = 0) :
    ceildiv M block_M = M / block_M ∧
    ceildiv M block_M * block_M = M := by
  have hdm : M = (M / block_M) * block_M := by
    have h := Nat.div_add_mod M block_M
    rw [hmod, Nat.add_zero, Nat.mul_comm] at h
    exact h.symm
  have hcd : ceildiv M block_M = M / block_M := by
    conv_lhs => rw [hdm]
    exact ceildiv_mul_exact hb
  exact ⟨hcd, by rw [hcd, ← hdm]⟩

/-- Exact necessary and sufficient divisibility condition: for `0 < block_M`, the ceiling-grid
extent `ceildiv M block_M * block_M` stays within `M` iff `M % block_M = 0`. -/
theorem ceildiv_mul_le_iff_mod_eq_zero {M block_M : Nat} (hb : 0 < block_M) :
    ceildiv M block_M * block_M ≤ M ↔ M % block_M = 0 := by
  constructor
  · intro hle
    by_contra hmod
    have hgt := (ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod).2
    omega
  · intro hmod
    exact Nat.le_of_eq (ceildiv_eq_div_of_mod_eq_zero hb hmod).2

/-- Exact CTA-slice boundary characterization: for `0 < block_M`, every CTA
`bx < ceildiv M block_M` has its fixed-width slice `[bx * block_M, bx * block_M + block_M)`
inside `[0, M)` iff `M % block_M = 0`. -/
theorem all_cta_slices_inBounds_iff_mod_eq_zero {M block_M : Nat} (hb : 0 < block_M) :
    (∀ bx < ceildiv M block_M, bx * block_M + block_M ≤ M) ↔ M % block_M = 0 := by
  constructor
  · intro hall
    by_contra hmod
    have ⟨hcd, hgt⟩ := ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod
    have htail := hall (M / block_M) (by omega)
    have heq : (M / block_M) * block_M + block_M = ceildiv M block_M * block_M := by
      rw [hcd, Nat.add_mul, Nat.one_mul]
    omega
  · intro hmod bx hbx
    have ⟨_, hmul⟩ := ceildiv_eq_div_of_mod_eq_zero hb hmod
    have h1 : (bx + 1) * block_M ≤ ceildiv M block_M * block_M :=
      Nat.mul_le_mul_right block_M hbx
    rw [Nat.add_mul, Nat.one_mul, hmul] at h1
    exact h1

/-- Arithmetic characterization of the `M = block_M + 1` probe (for any `1 < block_M`):
two CTAs are launched (`ceildiv = 2`), remainder is `1 ≠ 0`, and the second CTA's end offset
`2 * block_M` strictly exceeds `block_M + 1`. -/
theorem ceildiv_blockM_plus_one {block_M : Nat} (hb : 1 < block_M) :
    ceildiv (block_M + 1) block_M = 2 ∧
    (block_M + 1) / block_M = 1 ∧
    (block_M + 1) % block_M = 1 ∧
    block_M + 1 < 2 * block_M := by
  have hb0 : 0 < block_M := by omega
  have hdiv : (block_M + 1) / block_M = 1 := by
    have h1 : block_M + 1 = block_M * 1 + 1 := by omega
    rw [h1, Nat.mul_add_div hb0, Nat.div_eq_of_lt hb]
  have hmod : (block_M + 1) % block_M = 1 := by
    have h1 : block_M + 1 = block_M * 1 + 1 := by omega
    rw [h1, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
  have hcd : ceildiv (block_M + 1) block_M = 2 := by
    have h := (ceildiv_eq_div_add_one_of_mod_ne_zero hb0 (by omega : (block_M + 1) % block_M ≠ 0)).1
    omega
  exact ⟨hcd, hdiv, hmod, by omega⟩

/-- Edge case `M = 0`: for `0 < block_M`, `ceildiv 0 block_M = 0`. -/
theorem ceildiv_zero {block_M : Nat} (hb : 0 < block_M) :
    ceildiv 0 block_M = 0 := by
  unfold ceildiv
  exact Nat.div_eq_of_lt (by omega)

/-! ## 2. General launch arguments for arbitrary `(M, block_M, threads)` -/

/-- Hand-supplied per-thread `ScaleArgs` for `_kernel_get_block` at arbitrary extent `M` and chunk
size `block_M` (no `M % block_M = 0` restriction): `grid = [ceildiv M block_M]` and 1D tensor
extents `[M]` follow `_kernel_get_block`, with hand-supplied `numRanks = 2`, `signalRegion = none`,
`symmetric`, `dstAddr`/`srcAddr` bases, `support = Ops.supportConservative`, and `consts`. -/
def p2pNonDivScaleArgs (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) (t : Fin threads) : ScaleArgs where
  rank := pe.val
  numRanks := 2
  cta := ⟨pe.val, [bx.val]⟩
  grid := [ceildiv M block_M]
  binders := [`bx]
  threads := [threads, 1, 1]
  threadCoord := [t.val, 0, 0]
  symmetric := TileScaleP2P.isSymm
  signalRegion _ := none
  tensors :=
    [(`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩)]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative
  consts := [(`block_M, .integer block_M), (`threads, .integer threads)]

theorem p2pNonDivScaleArgs_threadAgent (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) (t : Fin threads) :
    (p2pNonDivScaleArgs M block_M threads pe bx t).threadAgent =
      p2pThreadAgent pe bx.val t.val := by
  simp [p2pNonDivScaleArgs, p2pThreadAgent, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
    ScaleArgs.linearThreadIdx, Scale.warpSize]

/-- Participating thread map for `p2pNonDivLaunch`. -/
def p2pNonDivThreads (M block_M threads : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [bx]⟩ g t =>
    if hr : r < 2 then
      if hbx : bx < ceildiv M block_M then
        if ht : t < threads then
          if g = t / 32 then
            some (p2pNonDivScaleArgs M block_M threads ⟨r, hr⟩ ⟨bx, hbx⟩ ⟨t, ht⟩)
          else none
        else none
      else none
    else none
  | _ => none

theorem p2pNonDivThreads_at (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) (t : Fin threads) :
    p2pNonDivThreads M block_M threads (p2pThreadAgent pe bx.val t.val) =
      some (p2pNonDivScaleArgs M block_M threads pe bx t) := by
  simp [p2pNonDivThreads, p2pThreadAgent, pe.isLt, bx.isLt, t.isLt]

/-- General per-thread S4 `Dist.Launch` for `_kernel_get_block` at arbitrary `(M, block_M, threads)`
using `boundLaunchWithP2P` on `launchBody` (identical resolver and body to `p2pGenLaunch`,
generalizing only the launch arguments to arbitrary extent `M` and grid `[ceildiv M block_M]`). -/
noncomputable def p2pNonDivLaunch (M block_M threads : Nat) (w : CellWrites) (σ : DistState) :
    Dist.Launch (Except String Cursor) :=
  boundLaunchWithP2P (p2pEnv w) σ (p2pNonDivThreads M block_M threads) launchBody []

/-- Every `p2pNonDivScaleArgs` is `ScaleArgs.Valid` whenever `ceildiv M block_M` and `threads`
lie within `Scale.int32Limit` (even when `M % block_M ≠ 0`). -/
theorem p2pNonDivScaleArgs_valid (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) (t : Fin threads)
    (hnb : ceildiv M block_M < Scale.int32Limit) (hth : threads < Scale.int32Limit) :
    (p2pNonDivScaleArgs M block_M threads pe bx t).valid = Bool.true := by
  rw [ScaleArgs.valid_iff]
  have hnb0 : 0 < ceildiv M block_M := Nat.lt_of_le_of_lt (Nat.zero_le _) bx.isLt
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  refine
    { rank_lt := pe.isLt
      numRanks_lt := by simp [p2pNonDivScaleArgs, Scale.int32Limit]
      cta_rank := rfl
      grid_len_lo := by simp [p2pNonDivScaleArgs]
      grid_len_hi := by simp [p2pNonDivScaleArgs]
      pid_len := rfl
      binders_len := rfl
      grid_bounds := fun n hn => by
        simp [p2pNonDivScaleArgs] at hn; subst hn; exact ⟨hnb0, hnb⟩
      pid_inBounds := by simp [p2pNonDivScaleArgs, TileLang.Expr.inBounds, bx.isLt]
      threads_len := rfl
      threadCoord_len := rfl
      threads_bounds := fun n hn => by
        simp [p2pNonDivScaleArgs] at hn
        rcases hn with rfl | rfl
        · exact ⟨hth0, hth⟩
        · exact ⟨by decide, by decide⟩
      threads_prod_lt := by simpa [p2pNonDivScaleArgs] using hth
      threadCoord_inBounds := by simp [p2pNonDivScaleArgs, TileLang.Expr.inBounds, t.isLt]
      names_nodup := by simp [p2pNonDivScaleArgs]
      tensors_regions := fun e he => by
        simp [p2pNonDivScaleArgs] at he
        rcases he with rfl | rfl <;> rfl
      binders_unreserved := fun b hb => by
        simp [p2pNonDivScaleArgs] at hb; subst hb; decide
      allocs_storageIdent := fun al hal => by simp [p2pNonDivScaleArgs] at hal }

/-- `FootprintSound` for every actor and PC of `p2pNonDivLaunch`. -/
theorem p2pNonDivLaunch_footprints (M block_M threads : Nat) (w : CellWrites) (σ : DistState)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, p2pNonDivThreads M block_M threads actor = some a → pc = .ok p →
      TileLang.Expr.Scoped a.threadAgent p.names) :
    (((p2pNonDivLaunch M block_M threads w σ).program actor).segment pc).FootprintSound := by
  apply boundLaunchWithP2P_footprints actor pc
  · intro a ha
    cases actor with
    | thread c g t =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => simp [p2pNonDivThreads] at ha
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [p2pNonDivThreads] at ha
        | nil =>
          simp only [p2pNonDivThreads] at ha
          split at ha; swap; · cases ha
          split at ha; swap; · cases ha
          split at ha; swap; · cases ha
          split at ha; swap; · cases ha
          cases ha
          intro al hal
          simp [p2pNonDivScaleArgs, ScaleArgs.worker, ScaleArgs.execContext] at hal
    | _ => simp [p2pNonDivThreads] at ha
  · exact hs

/-- Exact start cursor of `p2pNonDivLaunch` for `(pe, bx)` before the local prefix runs. -/
def nonDivStartCursor (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) : Cursor where
  names :=
    [(`bx, .integer bx.val),
     (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
     (`block_M, .integer block_M),
     (`threads, .integer threads),
     (MemCut.ranksName, .integer 2)]
  fixed := [`dst, `src, `bx, `block_M, `threads, MemCut.ranksName]
  floats := none
  todo :=
    [.assign (.variable SyncCut.threadsName) (.ident `threads),
     .assign (.variable `rank) (.integer pe.val),
     promotedGetBlockStmt,
     promotedFenceSysStmt]
  signals := []
  pending := none
  terminal := none

/-- Post-prefix cursor at the `T.get_block` cut for arbitrary tensor extent `M`. -/
def nonDivPostPrefixCursor (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) : Cursor where
  names :=
    [(`rank, .integer pe.val),
     (SyncCut.threadsName, .integer threads),
     (`bx, .integer bx.val),
     (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
     (`block_M, .integer block_M),
     (`threads, .integer threads),
     (MemCut.ranksName, .integer 2)]
  fixed := [`dst, `src, `bx, `block_M, `threads, MemCut.ranksName]
  floats := none
  todo := [promotedGetBlockStmt, promotedFenceSysStmt]
  signals := []
  pending := none
  terminal := none

/-- On every CTA (including the tail CTA when `M % block_M ≠ 0`), `p2pNonDivLaunch` initializes
cleanly to `nonDivStartCursor` and executes the local prefix `#threads = threads; rank = pe`
with zero memory reads/writes, arriving at `nonDivPostPrefixCursor` right before `T.get_block`. -/
theorem p2pNonDivLaunch_start_prefix (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) (t : Fin threads) (w : CellWrites) (σ : DistState)
    (hnb : ceildiv M block_M < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2) :
    let a := p2pNonDivScaleArgs M block_M threads pe bx t
    let L := p2pNonDivLaunch M block_M threads w σ
    let p0 := nonDivStartCursor M block_M threads pe bx
    L.start a.threadAgent = some (.ok p0) ∧
    (∀ τ, (effectWithP2P a.worker p0).run (p0.frame τ) =
      .ok ((nonDivPostPrefixCursor M block_M threads pe bx).frame τ)) ∧
    (∀ τ, (effectWithP2P a.worker p0).reads (p0.frame τ) = ∅ ∧
      (effectWithP2P a.worker p0).writes (p0.frame τ) = ∅) ∧
    restWithP2P p0 = (nonDivPostPrefixCursor M block_M threads pe bx).todo := by
  intro a L p0
  have hvalid := p2pNonDivScaleArgs_valid M block_M threads pe bx t hnb hth
  have hpe_lt : pe.val < 2^31 := by have := pe.isLt; omega
  have hstart : L.start a.threadAgent = some (.ok p0) := by
    have htf : a.toExecFrame σ none = .ok
        { memory := σ
          names :=
            [(`bx, .integer bx.val),
             (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
             (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩)]
          fixed := [`dst, `src, `bx]
          floats := none } := by
      unfold ScaleArgs.toExecFrame
      rw [hvalid]
      simp [a, p2pNonDivScaleArgs, hranks]
    have hinit : a.initialCursor σ launchBody [] none = .ok
        { names :=
            [(`bx, .integer bx.val),
             (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩),
             (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩)]
          fixed := [`dst, `src, `bx]
          floats := none
          todo :=
            [.assign (.variable SyncCut.threadsName) (.ident `threads),
             .assign (.variable `rank) (.integer pe.val),
             promotedGetBlockStmt,
             promotedFenceSysStmt]
          signals := []
          pending := none
          terminal := none } := by
      unfold ScaleArgs.initialCursor
      rw [htf, launchBody, promotedBody_from_verbatim.1]
      rcases pe with ⟨r, hr⟩
      have hr01 : r = 0 ∨ r = 1 := by omega
      rcases hr01 with rfl | rfl <;> rfl'
    have hat : p2pNonDivThreads M block_M threads a.threadAgent = some a := by
      rw [p2pNonDivScaleArgs_threadAgent]; exact p2pNonDivThreads_at M block_M threads pe bx t
    simp only [L, p2pNonDivLaunch, boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P,
      threadLaunch, hat, Option.map_some, ↓reduceIte, hinit]
    rfl
  have hpref0 : localPrefixWithP2P p0 =
      .ok [.assign (.variable SyncCut.threadsName) (.ident `threads),
           .assign (.variable `rank) (.integer pe.val)] := rfl
  have hstep1 : ∀ τ,
      (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).run (p0.frame τ) =
        .ok { (p0.frame τ) with names := (SyncCut.threadsName, .integer threads) :: p0.names } ∧
      (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).reads (p0.frame τ) = ∅ ∧
      (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).writes (p0.frame τ) = ∅ := by
    intro τ
    have hev : TileLang.Expr.eval (p0.frame τ) (.ident `threads) = .ok (.integer threads) := by
      rw [TileLang.Expr.eval]; rfl
    refine ⟨?_, ?_, ?_⟩
    · simp only [stmtFx, stepFx, TileLang.Expr.step, hev]; rfl
    · simp [stmtFx, stepFx, TileLang.Expr.stepReads, TileLang.Expr.evalReads]
    · simp [stmtFx, stepFx, TileLang.Expr.stepWrites]
  have hstep2 : ∀ τ,
      let f1 := { (p0.frame τ) with names := (SyncCut.threadsName, .integer threads) :: p0.names }
      (stmtFx a.worker (.assign (.variable `rank) (.integer pe.val))).run f1 =
        .ok ((nonDivPostPrefixCursor M block_M threads pe bx).frame τ) ∧
      (stmtFx a.worker (.assign (.variable `rank) (.integer pe.val))).reads f1 = ∅ ∧
      (stmtFx a.worker (.assign (.variable `rank) (.integer pe.val))).writes f1 = ∅ := by
    intro τ f1
    have hev : TileLang.Expr.eval f1 (.integer pe.val) = .ok (.integer pe.val) := by
      rw [TileLang.Expr.eval]; simp only [hpe_lt, ↓reduceIte]; rfl
    refine ⟨?_, ?_, ?_⟩
    · simp only [stmtFx, stepFx, TileLang.Expr.step, hev]; rfl
    · simp [stmtFx, stepFx, TileLang.Expr.stepReads, TileLang.Expr.evalReads]
    · simp [stmtFx, stepFx, TileLang.Expr.stepWrites]
  have hpend0 : p0.pending = none := rfl
  have heff : ∀ τ, (effectWithP2P a.worker p0).run (p0.frame τ) =
      .ok ((nonDivPostPrefixCursor M block_M threads pe bx).frame τ) := by
    intro τ
    have h1 := (hstep1 τ).1
    have h2 := (hstep2 τ).1
    unfold effectWithP2P
    rw [hpref0]
    simp only [hpend0, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
    rw [h1]
    simp only [h2]
  have hrw : ∀ τ, (effectWithP2P a.worker p0).reads (p0.frame τ) = ∅ ∧
      (effectWithP2P a.worker p0).writes (p0.frame τ) = ∅ := by
    intro τ
    have h1 := hstep1 τ
    have h2 := hstep2 τ
    unfold effectWithP2P
    rw [hpref0]
    refine ⟨?_, ?_⟩
    · simp only [hpend0, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, h1.1, h1.2.1, h2.1, h2.2.1,
        Set.empty_union]
    · simp only [hpend0, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, h1.1, h1.2.2, h2.1, h2.2.2,
        Set.empty_union]
  exact ⟨hstart, heff, hrw, rfl⟩

/-! ## 3. Exact symbolic refusal at the tail CTA for non-divisible `M` -/

private theorem eval_ident_ok' (f : TileLang.Expr.Frame) (n : Name) (v : TileLang.Expr.Scalar)
    (h : f.names.lookup n = some v) :
    TileLang.Expr.eval f (.ident n) = .ok v := by
  rw [TileLang.Expr.eval]
  simp [h]; rfl

private theorem eval_nat_lit_ok' (f : TileLang.Expr.Frame) (n : Nat) (h : n < 2 ^ 31) :
    TileLang.Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [TileLang.Expr.eval]
  simp only [h, ↓reduceIte]
  rfl

private theorem eval_mul_int_ok' (f : TileLang.Expr.Frame) (e1 e2 : Value) (i j : Int)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer i))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer j))
    (hlo : -(2 ^ 31 : Int) ≤ i * j) (hhi : i * j < 2 ^ 31) :
    TileLang.Expr.eval f (.binary .mul e1 e2) = .ok (.integer (i * j)) := by
  have hcond : (decide (-(2 ^ 31 : Int) ≤ i * j) && decide (i * j < 2 ^ 31)) = Bool.true := by
    simp only [hlo, hhi, decide_true, Bool.and_self]
  rw [TileLang.Expr.eval]
  · rw [h1, h2]
    have hstep : ∀ err : String,
        (if (decide (-(2 ^ 31 : Int) ≤ i * j) && decide (i * j < 2 ^ 31)) = Bool.true
          then (Except.ok (TileLang.Expr.Scalar.integer (i * j)) : Except String TileLang.Expr.Scalar)
          else Except.error err) = Except.ok (TileLang.Expr.Scalar.integer (i * j)) := by
      intro err; rw [hcond]; rfl
    exact hstep _
  all_goals intro h; cases h

private theorem eval_mul_nat_ok' (f : TileLang.Expr.Frame) (e1 e2 : Value) (a b : Nat)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer (Int.ofNat a)))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer (Int.ofNat b)))
    (hab : a * b < 2^31) :
    TileLang.Expr.eval f (.binary .mul e1 e2) = .ok (.integer (Int.ofNat (a * b))) := by
  have hnat : Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := by
    simp only [Int.ofNat_eq_natCast, Int.natCast_mul]
  rw [hnat]
  apply eval_mul_int_ok' f e1 e2 (Int.ofNat a) (Int.ofNat b) h1 h2
  · rw [← hnat]; simp only [Int.ofNat_eq_natCast]; omega
  · rw [← hnat]; simp only [Int.ofNat_eq_natCast]; omega

private theorem eval_xor_int_ok' (f : TileLang.Expr.Frame) (e1 e2 : Value) (i j : Int)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer i))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer j)) :
    TileLang.Expr.eval f (.binary .xor e1 e2) =
      .ok (.integer ((Int32.ofInt i ^^^ Int32.ofInt j).toInt)) := by
  rw [TileLang.Expr.eval]
  · rw [h1, h2]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem subscripts_singleton_ok' (f : TileLang.Expr.Frame) (e : Value) (i : Int)
    (h : TileLang.Expr.eval f e = .ok (.integer i)) :
    TileLang.Expr.subscripts f [.atIndex e] = .ok [.point i] := by
  have hnil : TileLang.Expr.subscripts f [] = .ok [] := by
    rw [TileLang.Expr.subscripts]; rfl
  rw [TileLang.Expr.subscripts]
  simp only [h, hnil, bind, Except.bind, pure, Except.pure]
  rfl

private theorem indicesNames_bx_mul_blockM' :
    (Params.indicesNames [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))]).isEmpty = Bool.true := by
  rw [Params.indicesNames, Params.indicesNames, Params.valueNames, Params.valueNames, Params.valueNames]
  rfl

private theorem region_select_1d_oob (sp : Space) (reg : VeriTile.Triton.RegionName)
    (M idx len : Nat) (hoob : M < idx + len) :
    (⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩ : TileLang.Expr.Region).select
        [.range (some (Int.ofNat idx)) (some (Int.ofNat idx + ↑len))] =
      .error "slice outside region" := by
  have hnotle : ¬ ((idx : Int) + (len : Int) ≤ (M : Int)) := by omega
  unfold TileLang.Expr.Region.select
  simp [TileLang.Expr.denseAxes, hnotle]; rfl

private theorem range_addrOf_1d_oob (f : TileLang.Expr.Frame) (buf : Name) (idxExpr : Value)
    (sp : Space) (reg : VeriTile.Triton.RegionName) (M idx len : Nat)
    (hnames : (Params.indicesNames [.atIndex idxExpr]).isEmpty = Bool.true)
    (hlk : f.names.lookup buf =
      some (.region ⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩))
    (hsub : TileLang.Expr.subscripts f [.atIndex idxExpr] = .ok [.point (Int.ofNat idx)])
    (hoob : M < idx + len) :
    PutCut.range f (.call `T.address_of [.pos (.index buf [.atIndex idxExpr])]) len =
      .error "slice outside region" := by
  unfold PutCut.range
  simp only [hnames, bind, Except.bind, hlk]
  rw [hsub]
  simp only [List.isEmpty, Bool.not_false, Bool.and_true, ↓reduceIte, pure, Except.pure,
    List.getLast?, List.getLast_singleton, List.dropLast, List.nil_append]
  rw [region_select_1d_oob sp reg M idx len hoob]

private theorem range_addrOf_1d_ok' (f : TileLang.Expr.Frame) (buf : Name) (idxExpr : Value)
    (sp : Space) (reg : VeriTile.Triton.RegionName) (M idx len : Nat)
    (hnames : (Params.indicesNames [.atIndex idxExpr]).isEmpty = Bool.true)
    (hlk : f.names.lookup buf =
      some (.region ⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩))
    (hsub : TileLang.Expr.subscripts f [.atIndex idxExpr] = .ok [.point (Int.ofNat idx)])
    (hle : idx + len ≤ M) :
    PutCut.range f (.call `T.address_of [.pos (.index buf [.atIndex idxExpr])]) len =
      .ok ⟨⟨sp, reg, idx⟩, [{ extent := len, stride := 1 }], .fp32, Bool.false⟩ := by
  unfold PutCut.range
  simp only [hnames, bind, Except.bind, hlk]
  rw [hsub]
  simp only [List.isEmpty, Bool.not_false, Bool.and_true, ↓reduceIte, pure, Except.pure,
    List.getLast?, List.getLast_singleton, List.dropLast, List.nil_append]
  have hsel : (⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [M], .fp32, Bool.false⟩ : TileLang.Expr.Region).select
      [.range (some (Int.ofNat idx)) (some (Int.ofNat idx + ↑len))] =
      .ok ⟨⟨sp, reg, idx⟩, [{ extent := len, stride := 1 }], .fp32, Bool.false⟩ := by
    have hle' : (idx : Int) + (len : Int) ≤ (M : Int) := by omega
    unfold TileLang.Expr.Region.select
    simp [TileLang.Expr.denseAxes, hle']; rfl
  rw [hsel]
  simp

private theorem getBlockPlan_promoted_eq' (q : Cursor) (a : Agent) :
    q.getBlockPlan a promotedGetBlockArgs =
      (do
        let n ← q.getBlockSize (some (.ident `block_M))
        unless 0 < n do throw "get_block size must be positive"
        let s ← PutCut.range (q.frame (.single default))
          (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n
        let d ← PutCut.range (q.frame (.single default))
          (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n
        unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
          throw "get_block source and destination dtypes differ"
        let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported get_block dtype"
        let pe' ← q.peArg (some (.binary .xor (.ident `rank) (.integer 1)))
        if pe' == some (-1) && !Bool.false then throw "non-literal peer -1"
        let s0 ← MemCut.peer a q.names s.base pe'
        let d0 ← MemCut.peer a q.names d.base none
        unless s0.offset % c = 0 && d0.offset % c = 0 do throw "get_block range is not 16-byte aligned"
        unless PutCut.disjoint s0 d0 n do throw "get_block ranges are not disjoint"
        return (({ src := s0, dst := d0, size := n } : PutCut.Plan), c)) := by
  unfold Cursor.getBlockPlan
  with_unfolding_all rfl

private theorem getBlockPlan_promoted_of' (q : Cursor) (a : Agent)
    (n : Nat) (s d : TileLang.Expr.Region) (pe' : Option Int) (s0 d0 : Addr)
    (hsz : q.getBlockSize (some (.ident `block_M)) = .ok n)
    (hn : 0 < n)
    (hs : PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .ok s)
    (hd : PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .ok d)
    (hdt : s.dtype = .fp32) (hdt' : d.dtype = .fp32)
    (hi64 : s.int64 = Bool.false) (hi64' : d.int64 = Bool.false)
    (hpe : q.peArg (some (.binary .xor (.ident `rank) (.integer 1))) = .ok pe')
    (hneNeg1 : (pe' == some (-1 : Int)) = Bool.false)
    (hs0 : MemCut.peer a q.names s.base pe' = .ok s0)
    (hd0 : MemCut.peer a q.names d.base none = .ok d0)
    (hmodS : s0.offset % 4 = 0) (hmodD : d0.offset % 4 = 0)
    (hdisj : PutCut.disjoint s0 d0 n = Bool.true) :
    q.getBlockPlan a promotedGetBlockArgs = .ok (⟨s0, d0, n⟩, 4) := by
  rw [getBlockPlan_promoted_eq']
  simp only [hsz, hn, ↓reduceIte, bind, Except.bind, pure, Except.pure, hs, hd,
    hdt, hdt', hi64, hi64', PutVec.chunk, hpe, hneNeg1, Bool.false_and, Bool.false_eq_true,
    hs0, hd0, hmodS, hmodD, hdisj, beq_self_eq_true, decide_true, Bool.and_self]

private theorem getBlockPlan_promoted_err' (q : Cursor) (a : Agent) (n : Nat) (err : String)
    (hsz : q.getBlockSize (some (.ident `block_M)) = .ok n)
    (hn : 0 < n)
    (hs : PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .error err) :
    q.getBlockPlan a promotedGetBlockArgs = .error err := by
  rw [getBlockPlan_promoted_eq']
  simp only [hsz, hn, ↓reduceIte, bind, Except.bind, pure, Except.pure, hs]

private theorem int32_ofInt_toInt_nat' (n : Nat) (hn : n < 2 ^ 31) :
    (Int32.ofInt (n : Int)).toInt = (n : Int) := by
  rw [Int32.toInt_ofInt, Int.bmod_def]
  have hsz : (Int32.size : Int) = 2 ^ 32 := rfl
  rw [hsz]
  have hmod : (n : Int) % (2 ^ 32 : Int) = (n : Int) :=
    Int.emod_eq_of_lt (by omega) (by omega)
  rw [hmod]
  split_ifs <;> omega

private theorem int32_xor_zero_one' : (Int32.ofInt 0 ^^^ Int32.ofInt 1).toInt = 1 := by
  have h0 : Int32.ofInt 0 = (0 : Int32) := by
    apply Int32.toInt_inj.mp; rw [Int32.toInt_zero]; exact int32_ofInt_toInt_nat' 0 (by omega)
  have h1 : Int32.ofInt 1 = (1 : Int32) := by
    apply Int32.toInt_inj.mp; rw [Int32.toInt_one]; exact int32_ofInt_toInt_nat' 1 (by omega)
  rw [h0, h1, Int32.zero_xor, Int32.toInt_one]

private theorem int32_xor_one_one' : (Int32.ofInt 1 ^^^ Int32.ofInt 1).toInt = 0 := by
  have h1 : Int32.ofInt 1 = (1 : Int32) := by
    apply Int32.toInt_inj.mp; rw [Int32.toInt_one]; exact int32_ofInt_toInt_nat' 1 (by omega)
  rw [h1, Int32.xor_self, Int32.toInt_zero]

private theorem nonDiv_postPrefix_peArg_ok (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) :
    (nonDivPostPrefixCursor M block_M threads pe bx).putDone.peArg
        (some (.binary .xor (.ident `rank) (.integer 1))) =
      .ok (some (Int.ofNat (peer pe).val)) := by
  let q := nonDivPostPrefixCursor M block_M threads pe bx
  unfold Cursor.peArg
  have hvn : (Params.valueNames (.binary .xor (.ident `rank) (.integer 1))).isEmpty = Bool.true := by
    decide
  have hrank_ev : TileLang.Expr.eval (q.putDone.frame (.single default)) (.ident `rank) =
      .ok (.integer (Int.ofNat pe.val)) :=
    eval_ident_ok' _ `rank _ rfl
  have hone_ev : TileLang.Expr.eval (q.putDone.frame (.single default)) (.integer 1) =
      .ok (.integer 1) :=
    eval_nat_lit_ok' _ 1 (by omega)
  have hxor_ev := eval_xor_int_ok' (q.putDone.frame (.single default)) (.ident `rank) (.integer 1)
    (Int.ofNat pe.val) 1 hrank_ev hone_ev
  simp only [q, hvn, ↓reduceIte, bind, Except.bind, pure, Except.pure, hxor_ev]
  rcases pe with ⟨r, hr⟩
  have hr01 : r = 0 ∨ r = 1 := by omega
  rcases hr01 with rfl | rfl
  · change Except.ok (some (Int32.ofInt 0 ^^^ Int32.ofInt 1).toInt) = Except.ok (some 1)
    rw [int32_xor_zero_one']
  · change Except.ok (some (Int32.ofInt 1 ^^^ Int32.ofInt 1).toInt) = Except.ok (some 0)
    rw [int32_xor_one_one']

/-- **Exact symbolic refusal at the tail CTA for non-divisible `M`**:
for arbitrary `M, block_M, threads : Nat`, `pe : Fin 2`, `t : Fin threads` with `0 < block_M`,
`M % block_M ≠ 0`, `(M / block_M) * block_M < 2^31`, `ceildiv M block_M < Scale.int32Limit`,
`threads < Scale.int32Limit`, and `σ.numRanks = 2`:
on the tail CTA `tailBx = M / block_M = ceildiv M block_M - 1`:
1. `tailBx.val * block_M + block_M > M`;
2. `PutCut.range` refuses BOTH `src` and `dst` with exact error `"slice outside region"`;
3. `Cursor.getBlockPlan`, `resolveCutWithP2P`, and `cutAfterWithP2P` all fail closed with
   `.error "slice outside region"`;
4. `((p2pNonDivLaunch M block_M threads w σ).program a.threadAgent).segment (.ok p0)` returns
   `run τ = none` on EVERY state `τ`. -/
theorem nonDiv_tail_getBlock_refused (M block_M threads : Nat) (pe : Fin 2) (t : Fin threads)
    (w : CellWrites) (σ : DistState)
    (hb : 0 < block_M) (hmod : M % block_M ≠ 0)
    (hlim : (M / block_M) * block_M < 2^31)
    (hnb : ceildiv M block_M < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2) :
    let hcd := ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod
    let tailBx : Fin (ceildiv M block_M) := ⟨M / block_M, by omega⟩
    let a := p2pNonDivScaleArgs M block_M threads pe tailBx t
    let L := p2pNonDivLaunch M block_M threads w σ
    let p0 := nonDivStartCursor M block_M threads pe tailBx
    let q := nonDivPostPrefixCursor M block_M threads pe tailBx
    tailBx.val = ceildiv M block_M - 1 ∧
    M < tailBx.val * block_M + block_M ∧
    L.start a.threadAgent = some (.ok p0) ∧
    PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M = .error "slice outside region" ∧
    PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M = .error "slice outside region" ∧
    q.putDone.getBlockPlan a.threadAgent promotedGetBlockArgs = .error "slice outside region" ∧
    resolveCutWithP2P (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a.threadAgent a.signalRegion = .error "slice outside region" ∧
    (∀ τ, cutAfterWithP2P a.worker p0 a.signalRegion (q.frame τ) = .error "slice outside region") ∧
    (∀ τ, ((L.program a.threadAgent).segment (.ok p0)).run τ = none) := by
  intro hcd tailBx a L p0 q
  have hcd1 : ceildiv M block_M = M / block_M + 1 := (ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod).1
  have hcd2 : M < ceildiv M block_M * block_M := (ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod).2
  have htailEq : tailBx.val = ceildiv M block_M - 1 := by
    show M / block_M = ceildiv M block_M - 1
    rw [hcd1]
    exact (Nat.add_sub_cancel _ 1).symm
  have hoob : M < tailBx.val * block_M + block_M := by
    have h3 : tailBx.val * block_M + block_M = ceildiv M block_M * block_M := by
      dsimp only [tailBx]; rw [hcd1, Nat.add_mul, Nat.one_mul]
    omega
  have hpref := p2pNonDivLaunch_start_prefix M block_M threads pe tailBx t w σ hnb hth hranks
  have hsub : TileLang.Expr.subscripts (q.putDone.frame (.single default))
      [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))] =
      .ok [.point (Int.ofNat (tailBx.val * block_M))] :=
    subscripts_singleton_ok' _ _ _
      (eval_mul_nat_ok' _ _ _ tailBx.val block_M
        (eval_ident_ok' _ `bx _ rfl)
        (eval_ident_ok' _ `block_M _ rfl)
        hlim)
  have hrangeSrc : PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M = .error "slice outside region" :=
    range_addrOf_1d_oob _ `src _ (.global pe.val) ⟨"src"⟩ M (tailBx.val * block_M) block_M
      indicesNames_bx_mul_blockM' rfl hsub hoob
  have hrangeDst : PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M = .error "slice outside region" :=
    range_addrOf_1d_oob _ `dst _ (.global pe.val) ⟨"dst"⟩ M (tailBx.val * block_M) block_M
      indicesNames_bx_mul_blockM' rfl hsub hoob
  have hsz : q.putDone.getBlockSize (some (.ident `block_M)) = .ok block_M := by
    unfold Cursor.getBlockSize
    have hmem : `block_M ∈ q.putDone.fixed := by
      simp [q, Cursor.putDone, nonDivPostPrefixCursor]
    have hlk : q.putDone.names.lookup `block_M = some (.integer (Int.ofNat block_M)) := rfl
    simp [hmem, hlk]
  have hplanErr : q.putDone.getBlockPlan a.threadAgent promotedGetBlockArgs =
      .error "slice outside region" :=
    getBlockPlan_promoted_err' q.putDone a.threadAgent block_M "slice outside region" hsz hb hrangeSrc
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hB : SyncCut.threadsOf q.names = .ok threads := by
    have hlk : q.names.lookup SyncCut.threadsName = some (.integer threads) := rfl
    simp [SyncCut.threadsOf, hlk, hth0]
  have hresErr : resolveCutWithP2P (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a.threadAgent a.signalRegion = .error "slice outside region" := by
    rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock]
    unfold Cursor.resolveGetBlock
    rw [p2pNonDivScaleArgs_threadAgent]
    have hplan' : (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone.getBlockPlan
        (p2pThreadAgent pe tailBx.val t.val) promotedGetBlockArgs = .error "slice outside region" := by
      have hcongr := Cursor.getBlockPlan_congr
        (q := (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone)
        (q' := q.putDone) (p2pThreadAgent pe tailBx.val t.val) promotedGetBlockArgs
        rfl rfl rfl
      rw [hcongr, ← p2pNonDivScaleArgs_threadAgent M block_M threads pe tailBx t]
      exact hplanErr
    simp only [p2pThreadAgent, bind, Except.bind, Cursor.start, Cursor.frame, hB, t.isLt, ↓reduceIte]
    change (do
      let (P, c) ← (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone.getBlockPlan
        (p2pThreadAgent pe tailBx.val t.val) promotedGetBlockArgs
      GetBlockCut.step (p2pThreadAgent pe tailBx.val t.val) P
        (GetBlockCut.elems threads c P.size t.val) (← PutCut.stepOf q.names)
        (q.names.lookup PutCut.valueName)
        ((Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt)
        (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone) = _
    rw [hplan']
    rfl
  have hcutErr : ∀ τ, cutAfterWithP2P a.worker p0 a.signalRegion (q.frame τ) =
      .error "slice outside region" := by
    intro τ
    have hmem := cutAfterWithP2P_memory a.worker p0 a.signalRegion (q.frame (.single default)) τ
    have hfr : { (q.frame (.single default)) with memory := τ } = q.frame τ := rfl
    rw [← hfr, hmem]
    change resolveCutWithP2P (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a.worker.agent a.signalRegion = .error "slice outside region"
    rw [ScaleArgs.worker_agent]
    exact hresErr
  have hsegNone : ∀ τ, ((L.program a.threadAgent).segment (.ok p0)).run τ = none := by
    intro τ
    have hat : p2pNonDivThreads M block_M threads a.threadAgent = some a := by
      rw [p2pNonDivScaleArgs_threadAgent]; exact p2pNonDivThreads_at M block_M threads pe tailBx t
    have hprog : L.program a.threadAgent = programWithP2P a.worker a.signalRegion := by
      simp only [L, p2pNonDivLaunch, boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P, hat,
        ↓reduceIte]
    rw [hprog]
    unfold programWithP2P checkedEffectWithP2P
    dsimp only [Fx.segment, Fx.seq, Fx.cond]
    have heffτ : (effectWithP2P a.worker p0).run (p0.frame τ) = .ok (q.frame τ) := hpref.2.1 τ
    have hcutτ : cutAfterWithP2P a.worker p0 a.signalRegion (q.frame τ) = .error "slice outside region" := hcutErr τ
    have hrun : (Fx.seq (effectWithP2P a.worker p0)
        (Fx.cond (cutAfterWithP2P a.worker p0 a.signalRegion) (fun _ => ∅) (fun _ => Fx.ok))).run
        (p0.frame τ) = .error "slice outside region" := by
      simp only [Fx.seq, Fx.cond, bind, Except.bind, heffτ, hcutτ]
    change ((Fx.seq (effectWithP2P a.worker p0)
      (Fx.cond (cutAfterWithP2P a.worker p0 a.signalRegion) (fun _ => ∅) (fun _ => Fx.ok))).run
      (p0.frame τ)).toOption.map (·.memory) = none
    rw [hrun]
    rfl
  exact ⟨htailEq, hoob, hpref.1, hrangeSrc, hrangeDst, hplanErr, hresErr, hcutErr, hsegNone⟩

/-- **S4 operational consequence of non-divisible `M`**:
whenever `0 < block_M`, `M % block_M ≠ 0`, `0 < threads`, and the launch arguments are within
int32 bounds on an initial state `init` with `init.numRanks = 2`:
1. Every tail-CTA thread `(pe, M / block_M, t)` has NO enabled S4 step at `L.initial init`
   (its initial segment returns `none` due to `"slice outside region"`).
2. `Dist.Fault L (L.initial init)` holds immediately at the initial configuration, so
   `¬ Dist.Safe L init`.
3. Every reachable configuration `s` (`Dist.Run L (L.initial init) sched s`) leaves the tail-CTA
   thread stuck at `s.pc a = some (.ready (.ok p0))`, so `¬ Dist.Complete s`.
4. Therefore `¬ Dist.Completes L init`. -/
theorem nonDiv_launch_initial_fault_and_no_complete (M block_M threads : Nat)
    (w : CellWrites) (init : DistState)
    (hb : 0 < block_M) (hmod : M % block_M ≠ 0) (hth0 : 0 < threads)
    (hlim : (M / block_M) * block_M < 2^31)
    (hnb : ceildiv M block_M < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2) :
    let hcd := ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod
    let tailBx : Fin (ceildiv M block_M) := ⟨M / block_M, by omega⟩
    let pe0 : Fin 2 := ⟨0, by decide⟩
    let t0 : Fin threads := ⟨0, hth0⟩
    let a := (p2pNonDivScaleArgs M block_M threads pe0 tailBx t0).threadAgent
    let p0 := nonDivStartCursor M block_M threads pe0 tailBx
    let L := p2pNonDivLaunch M block_M threads w init
    Dist.Fault L (L.initial init) ∧
    ¬ Dist.Safe L init ∧
    (∀ sched s, Dist.Run L (L.initial init) sched s →
      s.pc a = some (.ready (.ok p0)) ∧ ¬ Dist.Complete s) ∧
    ¬ Dist.Completes L init := by
  intro hcd tailBx pe0 t0 a p0 L
  have href := nonDiv_tail_getBlock_refused M block_M threads pe0 t0 w init hb hmod hlim hnb hth hranks
  have hstart : L.start a = some (.ok p0) := href.2.2.1
  have hsegNone : ∀ τ, ((L.program a).segment (.ok p0)).run τ = none := href.2.2.2.2.2.2.2.2
  have hnoStep : ∀ s : Config (Except String Cursor),
      s.pc a = some (.ready (.ok p0)) → ¬ ∃ next, step L s (.agent a) next := by
    intro s hpc ⟨next, hst⟩
    cases hst with
    | segment atPC code _ _ success =>
      rw [hpc] at atPC
      cases atPC
      rw [code, hsegNone s.mem] at success
      cases success
    | fire atPC _ _ =>
      rw [hpc] at atPC
      cases atPC
  have hpc0 : (L.initial init).pc a = some (.ready (.ok p0)) := by
    simp [Launch.initial, hstart]
  have hfault : Dist.Fault L (L.initial init) :=
    Or.inl ⟨a, .ready (.ok p0), hpc0, hnoStep (L.initial init) hpc0, trivial⟩
  have hnotSafe : ¬ Dist.Safe L init := fun hS =>
    hS.2.2 [] (L.initial init) (.nil _) hfault
  have hstuck : ∀ sched s, Dist.Run L (L.initial init) sched s →
      s.pc a = some (.ready (.ok p0)) ∧ ¬ Dist.Complete s := by
    have hinv : ∀ s₁ sched s₂, Dist.Run L s₁ sched s₂ →
        s₁.pc a = some (.ready (.ok p0)) → s₂.pc a = some (.ready (.ok p0)) := by
      intro s₁ sched s₂ hrun
      induction hrun with
      | nil _ => exact id
      | cons hst _ ih =>
        intro hpc1
        apply ih
        cases hst with
        | @segment a' pc' seg' mem' atPC code owner access success =>
          by_cases heq : a' = a
          · subst heq
            exact absurd ⟨_, step.segment atPC code owner access success⟩ (hnoStep _ hpc1)
          · simp [Function.update, Ne.symm heq, hpc1]
        | @fire a' _ _ _ _ _ atPC _ _ =>
          by_cases heq : a' = a
          · subst heq
            rw [hpc1] at atPC; cases atPC
          · simp [Function.update, Ne.symm heq, hpc1]
        | deliver _ _ _ _ _ _ _ =>
          exact hpc1
    intro sched s hrun
    have hpcS := hinv _ sched s hrun hpc0
    refine ⟨hpcS, fun hcomp => ?_⟩
    have hnone := hcomp.1 a
    rw [hpcS] at hnone
    cases hnone
  have hnotComp : ¬ Dist.Completes L init := by
    rintro ⟨sched, final, hrun, hcomp, _⟩
    exact (hstuck sched final hrun).2 hcomp
  exact ⟨hfault, hnotSafe, hstuck, hnotComp⟩

/-! ## 4. Interior CTAs (`bx < M / block_M`) succeed cleanly -/

/-- **Symbolic interior-CTA success**: for arbitrary `(M, block_M, threads)`, any CTA `bx`
whose slice stays within `[0, M)` (`bx.val * block_M + block_M ≤ M`, equivalently `bx.val < M / block_M`)
and whose start offset is 16-byte aligned (`(bx.val * block_M) % 4 = 0`, automatic for `bx = 0` or
whenever `block_M % 4 = 0`) resolves `Cursor.getBlockPlan` cleanly to the exact remote-to-local
`PutCut.Plan` (`src = srcAddr (peer pe) (bx * block_M)`, `dst = dstAddr pe (bx * block_M)`,
`size = block_M`, chunk `c = 4`). -/
theorem nonDiv_interior_cta_getBlockPlan_ok (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (ceildiv M block_M)) (t : Fin threads)
    (hb : 0 < block_M) (halign : (bx.val * block_M) % 4 = 0)
    (hin : bx.val * block_M + block_M ≤ M) (hlim : bx.val * block_M < 2^31) :
    let q := nonDivPostPrefixCursor M block_M threads pe bx
    let a := (p2pNonDivScaleArgs M block_M threads pe bx t).threadAgent
    let P : PutCut.Plan :=
      { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
        dst := dstAddr pe (blockIndex block_M bx.val 0)
        size := block_M }
    q.putDone.getBlockPlan a promotedGetBlockArgs = .ok (P, 4) := by
  intro q a P
  have hpeer_ne : (peer pe).val ≠ pe.val := by
    fin_cases pe <;> decide
  have hsub : TileLang.Expr.subscripts (q.putDone.frame (.single default))
      [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))] =
      .ok [.point (Int.ofNat (bx.val * block_M))] :=
    subscripts_singleton_ok' _ _ _
      (eval_mul_nat_ok' _ _ _ bx.val block_M
        (eval_ident_ok' _ `bx _ rfl)
        (eval_ident_ok' _ `block_M _ rfl)
        hlim)
  have hrangeSrc : PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M =
      .ok ⟨srcAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩ :=
    range_addrOf_1d_ok' _ `src _ (.global pe.val) ⟨"src"⟩ M (bx.val * block_M) block_M
      indicesNames_bx_mul_blockM' rfl hsub hin
  have hrangeDst : PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M =
      .ok ⟨dstAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩ :=
    range_addrOf_1d_ok' _ `dst _ (.global pe.val) ⟨"dst"⟩ M (bx.val * block_M) block_M
      indicesNames_bx_mul_blockM' rfl hsub hin
  have hpeArg : q.putDone.peArg (some (.binary .xor (.ident `rank) (.integer 1))) =
      .ok (some (Int.ofNat (peer pe).val)) :=
    nonDiv_postPrefix_peArg_ok M block_M threads pe bx
  have hsz : q.putDone.getBlockSize (some (.ident `block_M)) = .ok block_M := by
    unfold Cursor.getBlockSize
    have hmem : `block_M ∈ q.putDone.fixed := by
      simp [q, Cursor.putDone, nonDivPostPrefixCursor]
    have hlk : q.putDone.names.lookup `block_M = some (.integer (Int.ofNat block_M)) := rfl
    simp [hmem, hlk]
  have hag : a = p2pThreadAgent pe bx.val t.val :=
    p2pNonDivScaleArgs_threadAgent M block_M threads pe bx t
  have hpeerSrc : MemCut.peer a q.putDone.names (srcAddr pe (bx.val * block_M))
      (some (Int.ofNat (peer pe).val)) = .ok (srcAddr (peer pe) (bx.val * block_M)) := by
    rw [hag]
    have hlkR : q.putDone.names.lookup MemCut.ranksName = some (.integer 2) := rfl
    rcases pe with ⟨r, hr⟩
    have hr01 : r = 0 ∨ r = 1 := by omega
    rcases hr01 with rfl | rfl <;>
      simp [MemCut.peer, MemCut.ranksOf, hlkR, srcAddr, peer, p2pThreadAgent, Agent.rankOf,
        bind, Except.bind, pure, Except.pure]
  have hpeerDst : MemCut.peer a q.putDone.names (dstAddr pe (bx.val * block_M)) none =
      .ok (dstAddr pe (bx.val * block_M)) := by
    rw [hag]
    simp [MemCut.peer, dstAddr, p2pThreadAgent, Agent.rankOf]
  have hdisj : PutCut.disjoint (srcAddr (peer pe) (bx.val * block_M))
      (dstAddr pe (bx.val * block_M)) block_M = Bool.true := by
    simp [PutCut.disjoint, srcAddr, dstAddr, hpeer_ne]
  have hneNeg1 : (some (Int.ofNat (peer pe).val) == some (-1 : Int)) = Bool.false := by
    fin_cases pe <;> decide
  have hres := getBlockPlan_promoted_of' q.putDone a block_M
    ⟨srcAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩
    ⟨dstAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩
    (some (Int.ofNat (peer pe).val))
    (srcAddr (peer pe) (bx.val * block_M))
    (dstAddr pe (bx.val * block_M))
    hsz hb hrangeSrc hrangeDst rfl rfl rfl rfl hpeArg hneNeg1 hpeerSrc hpeerDst
    halign halign hdisj
  simpa [P, blockIndex, Nat.add_zero] using hres

/-! ## 5. Required probe at `M = block_M + 1` (symbolic + concrete) -/

/-- **Symbolic `M = block_M + 1` probe**:
for any `block_M > 1` (`block_M < 2^31`) and `0 < threads < Scale.int32Limit` on any state `σ`
with `σ.numRanks = 2`:
- `ceildiv (block_M + 1) block_M = 2`;
- CTA `0` (`[0, block_M) ⊆ [0, block_M + 1)`) resolves `Cursor.getBlockPlan` cleanly on BOTH ranks;
- Tail CTA `1` (`[block_M, 2 * block_M)` on extent `block_M + 1`) fails closed on BOTH ranks with
  exact diagnostic `"slice outside region"` in `PutCut.range` (`src` and `dst`), `getBlockPlan`,
  `resolveCutWithP2P`, and `cutAfterWithP2P`;
- Every tail-CTA thread's initial segment returns `none` on every state `τ`, producing immediate
  `Dist.Fault`, `¬ Dist.Safe`, and `¬ Dist.Completes`. -/
theorem probe_blockM_plus_one_symbolic (block_M threads : Nat) (pe : Fin 2) (t : Fin threads)
    (w : CellWrites) (σ : DistState)
    (hb : 1 < block_M) (hlim : block_M < 2^31) (hth : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2) :
    let M := block_M + 1
    let bx0 : Fin (ceildiv M block_M) :=
      ⟨0, by have h : ceildiv M block_M = 2 := (ceildiv_blockM_plus_one hb).1; rw [h]; decide⟩
    let bx1 : Fin (ceildiv M block_M) :=
      ⟨1, by have h : ceildiv M block_M = 2 := (ceildiv_blockM_plus_one hb).1; rw [h]; decide⟩
    let a0 := p2pNonDivScaleArgs M block_M threads pe bx0 t
    let a1 := p2pNonDivScaleArgs M block_M threads pe bx1 t
    let L := p2pNonDivLaunch M block_M threads w σ
    let p0_1 := nonDivStartCursor M block_M threads pe bx1
    let q0 := nonDivPostPrefixCursor M block_M threads pe bx0
    let q1 := nonDivPostPrefixCursor M block_M threads pe bx1
    ceildiv M block_M = 2 ∧
    q0.putDone.getBlockPlan a0.threadAgent promotedGetBlockArgs =
      .ok ({ src := srcAddr (peer pe) 0, dst := dstAddr pe 0, size := block_M }, 4) ∧
    q1.putDone.getBlockPlan a1.threadAgent promotedGetBlockArgs =
      .error "slice outside region" ∧
    resolveCutWithP2P (Cursor.start (q1.frame (.single default)) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a1.threadAgent a1.signalRegion =
      .error "slice outside region" ∧
    (∀ τ, ((L.program a1.threadAgent).segment (.ok p0_1)).run τ = none) ∧
    Dist.Fault L (L.initial σ) ∧
    ¬ Dist.Safe L σ ∧
    ¬ Dist.Completes L σ := by
  intro M bx0 bx1 a0 a1 L p0_1 q0 q1
  have hb0 : 0 < block_M := by omega
  have hcd1 : ceildiv M block_M = 2 := (ceildiv_blockM_plus_one hb).1
  have hdiv : M / block_M = 1 := (ceildiv_blockM_plus_one hb).2.1
  have hrem : M % block_M = 1 := (ceildiv_blockM_plus_one hb).2.2.1
  have hmod : M % block_M ≠ 0 := by omega
  have hlim' : (M / block_M) * block_M < 2^31 := by rw [hdiv, Nat.one_mul]; exact hlim
  have hnb : ceildiv M block_M < Scale.int32Limit := by
    rw [hcd1]; decide
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hok0 := nonDiv_interior_cta_getBlockPlan_ok M block_M threads pe bx0 t hb0
    (by simp [bx0]) (by simp [bx0, M]) (by simp [bx0])
  have href := nonDiv_tail_getBlock_refused M block_M threads pe t w σ hb0 hmod hlim' hnb hth hranks
  have hfault := nonDiv_launch_initial_fault_and_no_complete M block_M threads w σ hb0 hmod hth0
    hlim' hnb hth hranks
  have hbx1_eq : (⟨M / block_M, by have := (ceildiv_eq_div_add_one_of_mod_ne_zero hb0 hmod).1; omega⟩ :
      Fin (ceildiv M block_M)) = bx1 := Fin.ext hdiv
  refine ⟨hcd1, ?_, ?_, ?_, ?_, hfault.1, hfault.2.1, hfault.2.2.2⟩
  · simpa [bx0, blockIndex] using hok0
  · dsimp only [q1, a1]; rw [← hbx1_eq]; exact href.2.2.2.2.2.1
  · dsimp only [q1, a1]; rw [← hbx1_eq]; exact href.2.2.2.2.2.2.1
  · dsimp only [L, a1, p0_1]; rw [← hbx1_eq]; exact href.2.2.2.2.2.2.2.2

private def iCell' (k : Int) : Option MemCell := some (.of .int k)

/-- **Concrete probe 1 (`block_M = 4, M = 5, threads = 1`)**:
- `ceildiv 5 4 = 2`, `5 % 4 = 1 ≠ 0`.
- On CTA `0` (`[0, 4) ⊆ [0, 5)`), rank 0 thread 0 pulls `src[0..3]` (`200..203`) from rank 1
  into `dst[0..3]`, emits `.fence .plain`, and terminates cleanly (`.finish`).
- On tail CTA `1` (`[4, 8)` on extent `5`), BOTH rank 0 and rank 1 fail closed with
  `.error "slice outside region"`, `segment.run = none`, `Dist.Fault`, `¬ Dist.Safe`, and
  `¬ Dist.Completes`. -/
theorem probe_concrete_block4_M5 :
    let L := p2pNonDivLaunch 5 4 1 Examples.writes genWitnessInit
    let pe0 : Fin 2 := ⟨0, by decide⟩
    let pe1 : Fin 2 := ⟨1, by decide⟩
    let t0 : Fin 1 := ⟨0, by decide⟩
    let bx0 : Fin (ceildiv 5 4) := ⟨0, by decide⟩
    let bx1 : Fin (ceildiv 5 4) := ⟨1, by decide⟩
    let a00 := p2pNonDivScaleArgs 5 4 1 pe0 bx0 t0
    let a01 := p2pNonDivScaleArgs 5 4 1 pe0 bx1 t0
    let a11 := p2pNonDivScaleArgs 5 4 1 pe1 bx1 t0
    let p0_01 := nonDivStartCursor 5 4 1 pe0 bx1
    let p0_11 := nonDivStartCursor 5 4 1 pe1 bx1
    let q01 := nonDivPostPrefixCursor 5 4 1 pe0 bx1
    let q11 := nonDivPostPrefixCursor 5 4 1 pe1 bx1
    ceildiv 5 4 = 2 ∧
    (∃ p00, L.start a00.threadAgent = some (.ok p00) ∧
      traceP2P a00.worker a00.signalRegion genWitnessInit
        [[iCell' 200], [], [iCell' 201], [], [iCell' 202], [], [iCell' 203], [], []] p00 =
        ([(.access .load (srcAddr pe1 0) .plain, .noValue),
          (.access .store (dstAddr pe0 0) .plain, .store (.of .int 200)),
          (.access .load (srcAddr pe1 1) .plain, .noValue),
          (.access .store (dstAddr pe0 1) .plain, .store (.of .int 201)),
          (.access .load (srcAddr pe1 2) .plain, .noValue),
          (.access .store (dstAddr pe0 2) .plain, .store (.of .int 202)),
          (.access .load (srcAddr pe1 3) .plain, .noValue),
          (.access .store (dstAddr pe0 3) .plain, .store (.of .int 203)),
          (.fence .plain, .noValue)], Bool.true)) ∧
    q01.putDone.getBlockPlan a01.threadAgent promotedGetBlockArgs =
      .error "slice outside region" ∧
    q11.putDone.getBlockPlan a11.threadAgent promotedGetBlockArgs =
      .error "slice outside region" ∧
    ((L.program a01.threadAgent).segment (.ok p0_01)).run genWitnessInit = none ∧
    ((L.program a11.threadAgent).segment (.ok p0_11)).run genWitnessInit = none ∧
    Dist.Fault L (L.initial genWitnessInit) ∧
    ¬ Dist.Safe L genWitnessInit ∧
    ¬ Dist.Completes L genWitnessInit := by
  intro L pe0 pe1 t0 bx0 bx1 a00 a01 a11 p0_01 p0_11 q01 q11
  have hpr0 := probe_blockM_plus_one_symbolic 4 1 pe0 t0 Examples.writes genWitnessInit
    (by decide) (by decide) (by decide) rfl
  have hpr1 := probe_blockM_plus_one_symbolic 4 1 pe1 t0 Examples.writes genWitnessInit
    (by decide) (by decide) (by decide) rfl
  refine ⟨by decide, ?_, hpr0.2.2.1, hpr1.2.2.1, hpr0.2.2.2.2.1 genWitnessInit,
    hpr1.2.2.2.2.1 genWitnessInit, hpr0.2.2.2.2.2.1, hpr0.2.2.2.2.2.2.1, hpr0.2.2.2.2.2.2.2⟩
  refine ⟨nonDivStartCursor 5 4 1 pe0 bx0, ?_, ?_⟩
  · exact (p2pNonDivLaunch_start_prefix 5 4 1 pe0 bx0 t0 Examples.writes genWitnessInit
      (by decide) (by decide) rfl).1
  · dsimp only [a00, pe0, pe1, t0, bx0, srcAddr, dstAddr]
    rfl'

/-- **Concrete probe 2 (realistic warp-sized launch: `block_M = 128, M = 129, threads = 32`)**:
- `ceildiv 129 128 = 2`;
- CTA `0` (`[0, 128) ⊆ [0, 129)`) resolves `Cursor.getBlockPlan` cleanly;
- Tail CTA `1` (`[128, 256)` on extent `129`) fails closed with `"slice outside region"`,
  `segment.run = none`, `Dist.Fault`, `¬ Dist.Safe`, and `¬ Dist.Completes`. -/
theorem probe_concrete_block128_M129 :
    let L := p2pNonDivLaunch 129 128 32 Examples.writes genWitnessInit
    let pe0 : Fin 2 := ⟨0, by decide⟩
    let pe1 : Fin 2 := ⟨1, by decide⟩
    let t0 : Fin 32 := ⟨0, by decide⟩
    let bx0 : Fin (ceildiv 129 128) := ⟨0, by decide⟩
    let bx1 : Fin (ceildiv 129 128) := ⟨1, by decide⟩
    let a00 := p2pNonDivScaleArgs 129 128 32 pe0 bx0 t0
    let a01 := p2pNonDivScaleArgs 129 128 32 pe0 bx1 t0
    let p0_01 := nonDivStartCursor 129 128 32 pe0 bx1
    let q00 := nonDivPostPrefixCursor 129 128 32 pe0 bx0
    let q01 := nonDivPostPrefixCursor 129 128 32 pe0 bx1
    ceildiv 129 128 = 2 ∧
    q00.putDone.getBlockPlan a00.threadAgent promotedGetBlockArgs =
      .ok ({ src := srcAddr pe1 0, dst := dstAddr pe0 0, size := 128 }, 4) ∧
    q01.putDone.getBlockPlan a01.threadAgent promotedGetBlockArgs =
      .error "slice outside region" ∧
    ((L.program a01.threadAgent).segment (.ok p0_01)).run genWitnessInit = none ∧
    Dist.Fault L (L.initial genWitnessInit) ∧
    ¬ Dist.Safe L genWitnessInit ∧
    ¬ Dist.Completes L genWitnessInit := by
  intro L pe0 pe1 t0 bx0 bx1 a00 a01 p0_01 q00 q01
  have hpr := probe_blockM_plus_one_symbolic 128 32 pe0 t0 Examples.writes genWitnessInit
    (by decide) (by decide) (by decide) rfl
  exact ⟨hpr.1, hpr.2.1, hpr.2.2.1, hpr.2.2.2.2.1 genWitnessInit,
    hpr.2.2.2.2.2.1, hpr.2.2.2.2.2.2.1, hpr.2.2.2.2.2.2.2⟩

/-! ## 6. Positive contrast (divisible `M`), floor-div contrast, and `M = 0` edge case -/

/-- **Exact positive agreement on divisible `M`**: whenever `0 < block_M` and `M = numBlocks * block_M`
(`M % block_M = 0`), `p2pNonDivThreads` and `p2pNonDivLaunch` agree identically with
`GeneratedLaunchLink.p2pThreads` and `GeneratedLaunchLink.p2pGenLaunch`. -/
theorem divisible_launch_eq_genLaunch (numBlocks block_M threads : Nat) (w : CellWrites)
    (σ : DistState) (hb : 0 < block_M) :
    p2pNonDivThreads (numBlocks * block_M) block_M threads =
      p2pThreads numBlocks block_M threads ∧
    p2pNonDivLaunch (numBlocks * block_M) block_M threads w σ =
      p2pGenLaunch numBlocks block_M threads w σ := by
  have hcd : ceildiv (numBlocks * block_M) block_M = numBlocks := ceildiv_mul_exact hb
  have hth : p2pNonDivThreads (numBlocks * block_M) block_M threads =
      p2pThreads numBlocks block_M threads := by
    funext ag
    cases ag with
    | thread c g t =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => rfl
      | cons bx xs =>
        cases xs with
        | cons _ _ => rfl
        | nil =>
          simp only [p2pNonDivThreads, p2pThreads, hcd]
          split_ifs with hr hbx ht hg <;> simp [p2pNonDivScaleArgs, p2pScaleArgs, hcd]
    | _ => rfl
  refine ⟨hth, ?_⟩
  simp only [p2pNonDivLaunch, p2pGenLaunch, hth]

/-- **Positive contrast at `M = block_M = 4` and `M = 2 * block_M = 8`**:
for divisible extents `M = 4` (`1` CTA) and `M = 8` (`2` CTAs) with `block_M = 4`, EVERY CTA
resolves `Cursor.getBlockPlan` cleanly (unlike `M = 5`), and at `M = 8, block_M = 8, threads = 2`
`p2pNonDivLaunch 8 8 2` equals `p2pGenLaunch 1 8 2`, reaching `Complete final` with every
`dst[i]` (`i < 8`) equaling peer `src[i]` and every untouched cell preserved. -/
theorem positive_contrast_block4_M4_and_M8 :
    (∀ (pe : Fin 2) (bx : Fin (ceildiv 4 4)) (t : Fin 1),
      (nonDivPostPrefixCursor 4 4 1 pe bx).putDone.getBlockPlan
        (p2pNonDivScaleArgs 4 4 1 pe bx t).threadAgent promotedGetBlockArgs =
        .ok ({ src := srcAddr (peer pe) (blockIndex 4 bx.val 0),
               dst := dstAddr pe (blockIndex 4 bx.val 0), size := 4 }, 4)) ∧
    (∀ (pe : Fin 2) (bx : Fin (ceildiv 8 4)) (t : Fin 1),
      (nonDivPostPrefixCursor 8 4 1 pe bx).putDone.getBlockPlan
        (p2pNonDivScaleArgs 8 4 1 pe bx t).threadAgent promotedGetBlockArgs =
        .ok ({ src := srcAddr (peer pe) (blockIndex 4 bx.val 0),
               dst := dstAddr pe (blockIndex 4 bx.val 0), size := 4 }, 4)) ∧
    (∃ sched final,
      Dist.Run (p2pNonDivLaunch 8 8 2 Examples.writes genWitnessInit)
        ((p2pNonDivLaunch 8 8 2 Examples.writes genWitnessInit).initial genWitnessInit) sched final ∧
      Dist.Complete final ∧
      (∀ pe : Fin 2, ∀ i < 8,
        final.mem.cell (dstAddr pe i) = genWitnessInit.cell (srcAddr (peer pe) i)) ∧
      (∀ addr, (∀ pe : Fin 2, ∀ i < 8, addr ≠ dstAddr pe i) →
        final.mem.cell addr = genWitnessInit.cell addr)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro pe bx t
    have hlt : bx.val < 1 := lt_of_lt_of_eq bx.isLt (by decide)
    have hbx : bx.val = 0 := by omega
    exact nonDiv_interior_cta_getBlockPlan_ok 4 4 1 pe bx t (by decide)
      (by omega) (by omega) (by omega)
  · intro pe bx t
    have hlt : bx.val < 2 := lt_of_lt_of_eq bx.isLt (by decide)
    have hbx : bx.val = 0 ∨ bx.val = 1 := by omega
    rcases hbx with h0 | h1
    · exact nonDiv_interior_cta_getBlockPlan_ok 8 4 1 pe bx t (by decide)
        (by omega) (by omega) (by omega)
    · exact nonDiv_interior_cta_getBlockPlan_ok 8 4 1 pe bx t (by decide)
        (by omega) (by omega) (by omega)
  · have heq := (divisible_launch_eq_genLaunch 1 8 2 Examples.writes genWitnessInit (by decide)).2
    simp only [Nat.one_mul] at heq
    rw [heq]
    obtain ⟨sched, final, hrun, hcomp, hdst, hframe, _⟩ := witness_full_s4_run_satisfies_correct_post
    exact ⟨sched, final, hrun, hcomp, hdst, hframe⟩

/-- **Floor-division contrast (`grid = [M / block_M]`)**:
if one drops the tail CTA on non-divisible `M` (`0 < block_M`, `M % block_M ≠ 0`, `block_M % 4 = 0`),
every remaining interior CTA `bx < M / block_M` stays in-bounds (`bx * block_M + block_M ≤ M`) and
resolves `Cursor.getBlockPlan` cleanly, yet NO remaining CTA's transfer range covers the tail
element `M - 1` (at `M = block_M + 1`, index `block_M`), matching
`Correct.misaligned_floordiv_misses_tail`. -/
theorem floordiv_launch_inBounds_but_misses_tail (M block_M threads : Nat)
    (hb : 0 < block_M) (hmod : M % block_M ≠ 0) (halign : block_M % 4 = 0)
    (hlim : (M / block_M) * block_M < 2^31) :
    0 < M ∧
    (∀ (pe : Fin 2) (bx : Nat) (hbx : bx < M / block_M) (t : Fin threads),
      let bxFin : Fin (ceildiv M block_M) :=
        ⟨bx, by have := (ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod).1; omega⟩
      (nonDivPostPrefixCursor M block_M threads pe bxFin).putDone.getBlockPlan
        (p2pNonDivScaleArgs M block_M threads pe bxFin t).threadAgent promotedGetBlockArgs =
        .ok ({ src := srcAddr (peer pe) (blockIndex block_M bx 0),
               dst := dstAddr pe (blockIndex block_M bx 0), size := block_M }, 4)) ∧
    (∀ (bx off : Nat), bx < M / block_M → off < block_M →
      blockIndex block_M bx off ≠ M - 1) := by
  have hMpos : 0 < M := by
    by_contra h0
    have hMeq : M = 0 := by omega
    rw [hMeq, Nat.zero_mod] at hmod
    exact hmod rfl
  have hdm := Nat.div_add_mod M block_M
  have hrem : 0 < M % block_M := Nat.pos_of_ne_zero hmod
  refine ⟨hMpos, ?_, ?_⟩
  · intro pe bx hbx t
    let bxFin : Fin (ceildiv M block_M) :=
      ⟨bx, by have := (ceildiv_eq_div_add_one_of_mod_ne_zero hb hmod).1; omega⟩
    have hmul_le : (bx + 1) * block_M ≤ (M / block_M) * block_M :=
      Nat.mul_le_mul_right block_M hbx
    have hin : bx * block_M + block_M ≤ M := by
      rw [Nat.add_mul, Nat.one_mul] at hmul_le
      rw [Nat.mul_comm (M / block_M) block_M] at hmul_le
      omega
    have hbxlim : bx * block_M < 2^31 := by
      have : bx * block_M ≤ (M / block_M) * block_M := Nat.mul_le_mul_right block_M (Nat.le_of_lt hbx)
      omega
    have hal : (bx * block_M) % 4 = 0 := by
      rw [Nat.mul_mod, halign, Nat.mul_zero, Nat.zero_mod]
    exact nonDiv_interior_cta_getBlockPlan_ok M block_M threads pe bxFin t hb hal hin hbxlim
  · intro bx off hbx hoff
    have h1 : (bx + 1) * block_M ≤ (M / block_M) * block_M :=
      Nat.mul_le_mul_right block_M hbx
    have h2 : (M / block_M) * block_M < M := by
      rw [Nat.mul_comm]; omega
    unfold blockIndex
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega

/-- **Edge case `M = 0`**: when `0 < block_M`, `ceildiv 0 block_M = 0`, `0 % block_M = 0`, and
`p2pNonDivThreads 0 block_M threads` has zero participating agents. -/
theorem zero_extent_edge_case (block_M threads : Nat) (hb : 0 < block_M) :
    ceildiv 0 block_M = 0 ∧
    0 % block_M = 0 ∧
    ∀ a, p2pNonDivThreads 0 block_M threads a = none := by
  have hcd := ceildiv_zero hb
  refine ⟨hcd, Nat.zero_mod block_M, fun a => ?_⟩
  cases a with
  | thread c g t =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => rfl
    | cons bx xs =>
      cases xs with
      | cons _ _ => rfl
      | nil => simp [p2pNonDivThreads, hcd]
  | _ => rfl

/-! ## 7. Axiom and trust-assumption audits -/

#axiomsClean ceildiv_eq_div_add_one_of_mod_ne_zero
#axiomsClean ceildiv_eq_div_of_mod_eq_zero
#axiomsClean ceildiv_mul_le_iff_mod_eq_zero
#axiomsClean all_cta_slices_inBounds_iff_mod_eq_zero
#axiomsClean ceildiv_blockM_plus_one
#axiomsClean ceildiv_zero
#axiomsClean p2pNonDivScaleArgs_threadAgent
#axiomsClean p2pNonDivThreads_at
#axiomsClean p2pNonDivScaleArgs_valid
#axiomsClean p2pNonDivLaunch_footprints
#axiomsClean p2pNonDivLaunch_start_prefix
#axiomsClean nonDiv_tail_getBlock_refused
#axiomsClean nonDiv_launch_initial_fault_and_no_complete
#axiomsClean nonDiv_interior_cta_getBlockPlan_ok
#axiomsClean probe_blockM_plus_one_symbolic
#axiomsClean probe_concrete_block4_M5
#axiomsClean probe_concrete_block128_M129
#axiomsClean divisible_launch_eq_genLaunch
#axiomsClean positive_contrast_block4_M4_and_M8
#axiomsClean floordiv_launch_inBounds_but_misses_tail
#axiomsClean zero_extent_edge_case

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.all_cta_slices_inBounds_iff_mod_eq_zero:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.all_cta_slices_inBounds_iff_mod_eq_zero

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.nonDiv_tail_getBlock_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.nonDiv_tail_getBlock_refused

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.nonDiv_launch_initial_fault_and_no_complete:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.nonDiv_launch_initial_fault_and_no_complete

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.probe_blockM_plus_one_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.probe_blockM_plus_one_symbolic

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.probe_concrete_block4_M5:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.probe_concrete_block4_M5

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.divisible_launch_eq_genLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.divisible_launch_eq_genLaunch

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.NonDivisibleM.floordiv_launch_inBounds_but_misses_tail:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.NonDivisibleM.floordiv_launch_inBounds_but_misses_tail

end VeriTile.Bench.TileScaleP2P.NonDivisibleM
