import bench.tilelang.p2p.GeneratedLaunchLink
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2596: Model-side candidate analysis of the TileScale `71e71457` P2P tail CTA
(`_kernel_get_block`) when `M % block_M ≠ 0`.

### Status & scope (source-derived model-side candidate)
- This module is a **source-derived model-side candidate** analysis of the pinned TileScale
  source (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`).
- Nothing here was observed on hardware; no hardware run is requested here (the owner decides
  whether to run hardware validation).
- Strictly additive: zero edits to `VeriTile/`, `bench/tilelang/p2p/GeneratedLaunchLink.lean`,
  `bench/tilelang/p2p/References.lean`, `bench/tilelang/p2p/Correct.lean`, `Frozen*.tsv`,
  lakefiles, or gate scripts.

### Pinned TileScale `71e71457` source chain modeled here
1. `testing/python/distributed/primitives/comm/test_put_get.py:35-49` (`_kernel_get_block`):
   declares 1D tensors `dst: T.Tensor((M), "float32")` and `src: T.Tensor((M), "float32")`,
   launches a 1D grid `with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx):`, and
   invokes `T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]),
   size=block_M, src_pe=rank[0] ^ 1)` followed by `T.fence_sys()`.
2. `tilelang/language/distributed/comm.py:62-66` (`get_block`): lowers `T.get_block` to
   `tirx.call_intrin("handle", Op.get("tl.tileop.get"), src, dst, size, src_pe, 0, "block", True)`.
3. `src/op/remote_copy.cc:180-206` (`GetOpNode::Lower`): requires compile-time constant
   `const_copy_size = block_M` (`RequireConstantCopySize`) and emits
   `Evaluate(call_extern("tl::cp_block<block_M>", dst_addr_expr, RemapRemoteAddress(src_addr_expr, src_pe)))`
   without clamping `const_copy_size` to `min(block_M, M - bx * block_M)`.
4. `src/tl_templates/cuda/distributed/copy.h:75-159` (`cp_block<N>` / `threadgroup_cp<N>`):
   copies `len = N * sizeof(dtype_t)` bytes (`N = block_M` `float32` elements) starting at
   `dst_addr` / `src_addr`, striping whole 16-byte (`int4`, 4 `float32` elements) chunks across
   `thread_id` modulo `block_size` (`for (size_t i = myIdx; i < nelems; i += groupSize)`) and
   copying any sub-chunk remainder on thread `0`, without receiving `M` as a parameter.
5. `src/transform/legalize_safe_memory_access.cc:165-228, 496-499, 613-621`
   (`LegalizeSafeMemoryAccess`): `NeedsEvaluateBoundaryCheck` matches `builtin::call_extern()`,
   and `SafeMemChecker` collects bounds predicates (`0 ≤ idx ∧ idx < M`) from `BufferLoad` nodes
   inside call arguments (`src[bx * block_M]`, `dst[bx * block_M]`). Even when wrapped by this
   start-index guard `bx * block_M < M`, that guard evaluates to `true` on EVERY launched CTA
   `bx < ceildiv M block_M` (including the tail CTA `bx = M / block_M`), leaving the inner
   `block_M`-element copy unguarded at `M`.

### Trusted bench-local definitions and harness boundaries
All definitions in this file are bench-local models of the pin source above:
- **`numRanks = 2`**: hardcoded two-rank partner `rank ^ 1` (reusing `GeneratedLaunchLink.p2pGenLaunch`).
- **`cp_block<N>` / `threadgroup_cp<N>` chunk model**: 16-byte (`c = 4` `float32`) chunk
  ownership `(off / 4) % threads` via `GetBlockCut.owner` / `GetBlockCut.elems`, modeling each
  16-byte copy as per-element plain loads and stores.
- **`startIndexGuard`**: models `LegalizeSafeMemoryAccess`'s start-index check `bx * block_M < M`
  on the `BufferLoad` arguments passed to `call_extern("tl::cp_block<block_M>", ...)`.
- **Oversized backing flat address space (`backingExtent := ceildiv M block_M * block_M`)**:
  models flat symmetric-heap storage (`test_put_get.py:129-148`) large enough to hold the
  unguarded tail accesses (`backingExtent ≥ M`) while tracking the declared logical tensor extent
  `M` explicitly; on a strictly `M`-bounded `PutCut.range` region, the tail slice exceeds `M`.
- **Bench-local rank promotion & `#threads` prefix**: inherits `GeneratedLaunchLink.launchBody`
  and `GeneratedLaunchLink.boundLaunchWithP2P` (no equivalence between `promotedBody` and
  `verbatimBody` is claimed).
- **Fence model (W6)**: `T.fence_sys()` is modeled as `.fence .plain`, weaker than the pin's
  `acq_rel` system-scope fence.

### Public theorems (`#axiomsClean`, `#print_trust_assumptions: none`)
1. **Launch validity & footprints** (`p2pPinTailLaunch_args_valid`, `p2pPinTailLaunch_footprints`):
   `ScaleArgs.Valid` and `FootprintSound` for `p2pPinTailLaunch`.
2. **Symbolic index-level candidate** (`pin_tail_cta_touches_oob_indices`): for arbitrary
   `0 < block_M` and `M % block_M ≠ 0`, `tailBx = M / block_M = ceildiv M block_M - 1` passes
   `startIndexGuard = true` and touches every index `M ≤ i < ceildiv M block_M * block_M`
   (first out-of-bounds index `M`, last `ceildiv M block_M * block_M - 1`, exact count
   `block_M - M % block_M`).
3. **Exact thread ownership** (`pin_tail_cta_thread_touches_oob`): for arbitrary `0 < block_M`
   (`block_M % 4 = 0`), `0 < threads`, and `M % block_M ≠ 0`, identifies the unique thread
   `((i - tailBx * block_M) / 4) % threads` in `tailBx` that copies each out-of-bounds index `i`
   (including `i = M`).
4. **Operational S4 trace & execution candidates** (`pin_tail_launch_emits_oob_events`,
   `pin_tail_launch_s4_run_overwrites_dst_M`): in `p2pPinTailLaunch`, the tail CTA emits concrete
   S4 remote loads from `src[i]` (`peer pe`) and local stores to `dst[i]` (`pe`) for every
   `M ≤ i < ceildiv M block_M * block_M` (matching `References.P2PGetBlock.lowerParsedCall`),
   and a genuine S4 `Dist.Run` records both events in `history` and overwrites `dst[M]` in
   post-state memory.
5. **Exact divisibility biconditional** (`pin_launch_no_oob_iff_mod_eq_zero`): no launched CTA
   touches any index `≥ M` iff `M % block_M = 0`.
6. **Concrete probes** (`probe_candidate_block4_M5`, `probe_candidate_block128_M129`,
   `probe_candidate_divisible_block4_M8`). -/

namespace VeriTile.Bench.TileScaleP2P.TailCtaCandidate
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)
open VeriTile.Bench.TileScaleP2P
open VeriTile.Bench.TileScaleP2P.References.P2PGetBlock
open VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink

/-! ## 1. Bench-local operational model of the pin's unguarded `cp_block<N>` tail CTA -/

/-- Launched 1D CTA grid `T.ceildiv(M, block_M)` from `test_put_get.py:38`. -/
def pinGrid (M block_M : Nat) : Nat :=
  ceildiv M block_M

/-- Total flat backing elements covered by all launched CTAs (`ceildiv M block_M * block_M`). -/
def backingExtent (M block_M : Nat) : Nat :=
  pinGrid M block_M * block_M

/-- Starting element offset `bx * block_M` passed to `T.address_of(src[bx * block_M])` and
`T.address_of(dst[bx * block_M])` in `_kernel_get_block` (`test_put_get.py:42-43`). -/
def ctaBase (block_M bx : Nat) : Nat :=
  bx * block_M

/-- Compile-time constant element count copied by `tl::cp_block<block_M>` (`remote_copy.cc:181-189`,
`copy.h:75-159`): unclamped `block_M` elements regardless of `M` or `bx`. -/
def cpBlockCopyLen (_M block_M _bx : Nat) : Nat :=
  block_M

/-- Start-index boundary guard `bx * block_M < M` collected by `LegalizeSafeMemoryAccess`
(`legalize_safe_memory_access.cc:165-228, 496-499, 613-621`) from the `BufferLoad` arguments
`src[bx * block_M]` and `dst[bx * block_M]` of `call_extern("tl::cp_block<block_M>", ...)`. -/
def startIndexGuard (M block_M bx : Nat) : Bool :=
  decide (ctaBase block_M bx < M)

/-- Operational CTA-level access predicate for the pin model: CTA `bx` is launched
(`bx < pinGrid M block_M`), passes `startIndexGuard`, and copies element `i = bx * block_M + off`
for some `off < cpBlockCopyLen M block_M bx` (both remote `src[i]` load and local `dst[i]` store). -/
def pinCtaTouched (M block_M bx i : Nat) : Prop :=
  bx < pinGrid M block_M ∧
  startIndexGuard M block_M bx = Bool.true ∧
  ∃ off < cpBlockCopyLen M block_M bx, blockIndex block_M bx off = i

/-- Operational thread-level access predicate for the pin model: thread `t < threads` in launched
CTA `bx` passes `startIndexGuard` and owns element `off` in `GetBlockCut.elems` (16-byte /
4-`float32` chunk striping matching `copy.h:83-94`) with `bx * block_M + off = i`. -/
def pinThreadTouched (M block_M threads bx t i : Nat) : Prop :=
  bx < pinGrid M block_M ∧
  t < threads ∧
  startIndexGuard M block_M bx = Bool.true ∧
  ∃ off ∈ GetBlockCut.elems threads 4 (cpBlockCopyLen M block_M bx) t,
    blockIndex block_M bx off = i

/-- Any launched CTA in the pin model touches index `i` (on both remote `src` and local `dst`). -/
def pinTouched (M block_M i : Nat) : Prop :=
  ∃ bx, pinCtaTouched M block_M bx i

/-- Ordered list of all flat indices touched across all launched CTAs `bx < pinGrid M block_M`
that pass `startIndexGuard`. -/
def pinAllTouchedList (M block_M : Nat) : List Nat :=
  (List.range (pinGrid M block_M)).flatMap fun bx =>
    if startIndexGuard M block_M bx then
      (List.range (cpBlockCopyLen M block_M bx)).map (blockIndex block_M bx)
    else []

/-- Exact list of out-of-logical-bounds indices (`i ≥ M`) touched by the pin model across all
launched CTAs (each touched on both remote `src` and local `dst`). -/
def pinOobIndices (M block_M : Nat) : List Nat :=
  (pinAllTouchedList M block_M).filter (fun i => decide (M ≤ i))

/-- Bench-local S4 `Dist.Launch` modeling the pin's `T.ceildiv(M, block_M)` grid with unguarded
`size = block_M` `T.get_block` calls on an oversized backing flat address space
`backingExtent M block_M = ceildiv M block_M * block_M ≥ M`, while the declared logical tensor
bound `M` is tracked separately in the theorems below. -/
noncomputable def p2pPinTailLaunch (M block_M threads : Nat) (w : CellWrites) (σ : DistState) :
    Dist.Launch (Except String Cursor) :=
  p2pGenLaunch (pinGrid M block_M) block_M threads w σ

/-! ### Arithmetic helpers for `pinGrid`, `backingExtent`, and `startIndexGuard` -/

/-- When `M % block_M ≠ 0` and `0 < block_M`, `T.ceildiv(M, block_M) = M / block_M + 1`. -/
theorem pinGrid_eq_div_add_one {M block_M : Nat} (hb : 0 < block_M) (hmod : M % block_M ≠ 0) :
    pinGrid M block_M = M / block_M + 1 := by
  unfold pinGrid ceildiv
  have hrem : 0 < M % block_M := Nat.pos_of_ne_zero hmod
  have hremLt : M % block_M < block_M := Nat.mod_lt M hb
  have hdm := Nat.div_add_mod M block_M
  have h1 : M + block_M - 1 = block_M * (M / block_M) + (M % block_M + block_M - 1) := by omega
  rw [h1, Nat.mul_add_div hb]
  have h2 : (M % block_M + block_M - 1) / block_M = 1 := by
    have ha : M % block_M + block_M - 1 = block_M * 1 + (M % block_M - 1) := by omega
    rw [ha, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega : M % block_M - 1 < block_M)]
  omega

/-- When `M % block_M = 0` and `0 < block_M`, `T.ceildiv(M, block_M) = M / block_M`. -/
theorem pinGrid_eq_div_of_mod_zero {M block_M : Nat} (hb : 0 < block_M) (hmod : M % block_M = 0) :
    pinGrid M block_M = M / block_M := by
  have hM : M = (M / block_M) * block_M := by
    have hdm := Nat.div_add_mod M block_M
    rw [Nat.mul_comm (M / block_M) block_M]
    omega
  unfold pinGrid
  conv_lhs => rw [hM]
  exact ceildiv_mul_exact hb

/-- The backing flat extent always covers the declared logical tensor extent `M`. -/
theorem le_backingExtent {M block_M : Nat} (hb : 0 < block_M) :
    M ≤ backingExtent M block_M := by
  unfold backingExtent
  by_cases hmod : M % block_M = 0
  · rw [pinGrid_eq_div_of_mod_zero hb hmod, Nat.mul_comm]
    have hdm := Nat.div_add_mod M block_M
    omega
  · rw [pinGrid_eq_div_add_one hb hmod, Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    have hdm := Nat.div_add_mod M block_M
    have hlt : M % block_M < block_M := Nat.mod_lt M hb
    omega

/-- **Start-index guard vacuity on launched CTAs**: for EVERY launched CTA
`bx < ceildiv M block_M` (including the tail CTA `bx = M / block_M` whenever `M % block_M ≠ 0`),
`bx * block_M < M` holds and therefore `startIndexGuard M block_M bx = Bool.true`. Thus
wrapping `call_extern("tl::cp_block<block_M>", ...)` in `LegalizeSafeMemoryAccess`'s start-index
check never suppresses the tail CTA's full `block_M`-element copy. -/
theorem startIndexGuard_true_of_lt_pinGrid {M block_M bx : Nat} (hb : 0 < block_M)
    (hbx : bx < pinGrid M block_M) :
    ctaBase block_M bx < M ∧ startIndexGuard M block_M bx = Bool.true := by
  have hlt : ctaBase block_M bx < M := by
    unfold ctaBase
    by_cases hmod : M % block_M = 0
    · rw [pinGrid_eq_div_of_mod_zero hb hmod] at hbx
      have hdm := Nat.div_add_mod M block_M
      have hmul : (bx + 1) * block_M ≤ (M / block_M) * block_M :=
        Nat.mul_le_mul_right block_M hbx
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (M / block_M) block_M] at hmul
      omega
    · rw [pinGrid_eq_div_add_one hb hmod] at hbx
      have hdm := Nat.div_add_mod M block_M
      have hrem : 0 < M % block_M := Nat.pos_of_ne_zero hmod
      have hmul : bx * block_M ≤ (M / block_M) * block_M :=
        Nat.mul_le_mul_right block_M (by omega)
      rw [Nat.mul_comm (M / block_M) block_M] at hmul
      omega
  exact ⟨hlt, by simp [startIndexGuard, hlt]⟩

/-- Every per-thread `ScaleArgs` in `p2pPinTailLaunch` satisfies `ScaleArgs.Valid`. -/
theorem p2pPinTailLaunch_args_valid (M block_M threads : Nat) (pe : Fin 2)
    (bx : Fin (pinGrid M block_M)) (t : Fin threads)
    (hnb : pinGrid M block_M < Scale.int32Limit) (hth : threads < Scale.int32Limit) :
    (p2pScaleArgs (pinGrid M block_M) block_M threads pe bx t).valid = Bool.true :=
  p2pScaleArgs_valid (pinGrid M block_M) block_M threads pe bx t hnb hth

/-- **`FootprintSound`** for every actor and every scoped PC of `p2pPinTailLaunch`. -/
theorem p2pPinTailLaunch_footprints (M block_M threads : Nat) (w : CellWrites) (σ : DistState)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, p2pThreads (pinGrid M block_M) block_M threads actor = some a → pc = .ok p →
      TileLang.Expr.Scoped a.threadAgent p.names) :
    (((p2pPinTailLaunch M block_M threads w σ).program actor).segment pc).FootprintSound :=
  p2pGenLaunch_footprints (pinGrid M block_M) block_M threads w σ actor pc hs

/-! ## 2. Symbolic index-level candidate theorem (`pin_tail_cta_touches_oob_indices`) -/

private theorem range_map_add_filter_ge (base len M : Nat) (hbase : base < M) :
    (((List.range len).map (fun off => base + off)).filter (fun i => decide (M ≤ i))).length =
      base + len - M := by
  have hgen : ∀ k : Nat,
      (((List.range k).map (fun off => base + off)).filter (fun i => decide (M ≤ i))).length =
        base + k - M := by
    intro k
    induction k with
    | zero =>
      simp only [List.range_zero, List.map_nil, List.filter_nil, List.length_nil]
      omega
    | succ k ih =>
      rw [List.range_succ, List.map_append, List.map_singleton, List.filter_append,
        List.length_append, ih]
      by_cases h : M ≤ base + k
      · simp only [List.filter_cons, h, decide_true, List.filter_nil, ↓reduceIte,
          List.length_singleton]
        omega
      · simp only [List.filter_cons, h, decide_false, List.filter_nil, Bool.false_eq_true,
          ↓reduceIte, List.length_nil]
        omega
  exact hgen len

private theorem flatMap_filter_empty_of_lt {n : Nat} {f : Nat → List Nat} {M : Nat}
    (hlt : ∀ bx < n, ∀ i ∈ f bx, i < M) :
    ((List.range n).flatMap f).filter (fun i => decide (M ≤ i)) = [] := by
  apply List.filter_eq_nil_iff.mpr
  intro i hi
  rw [List.mem_flatMap] at hi
  rcases hi with ⟨bx, hbx, hmem⟩
  rw [List.mem_range] at hbx
  have hlti := hlt bx hbx i hmem
  simp only [decide_eq_true_eq]
  omega

/-- **Headline candidate theorem 1 (symbolic index-level tail over-copy candidate)**:
For arbitrary `0 < block_M` and `M` with `M % block_M ≠ 0`, let `tailBx := M / block_M`:
1. `tailBx = pinGrid M block_M - 1` and `tailBx < pinGrid M block_M` (launched tail CTA).
2. `ctaBase block_M tailBx < M` and `startIndexGuard M block_M tailBx = Bool.true` (the
   `LegalizeSafeMemoryAccess` start-index check evaluates to `true` on the tail CTA).
3. Every index `i` with `M ≤ i < backingExtent M block_M` is touched by `tailBx` (both remote
   `src[i]` load and local `dst[i]` store), and no index `≥ backingExtent M block_M` is touched.
4. `i = M` is the first out-of-bounds index touched (`M = tailBx * block_M + M % block_M`), and
   `backingExtent M block_M - 1` is the last out-of-bounds index touched.
5. `pinOobIndices M block_M` contains exactly `{ i | pinCtaTouched M block_M tailBx i ∧ M ≤ i }`,
   with exact count `block_M - M % block_M` (`0 < block_M - M % block_M < block_M`). -/
theorem pin_tail_cta_touches_oob_indices (M block_M : Nat)
    (hb : 0 < block_M) (hmod : M % block_M ≠ 0) :
    let tailBx := M / block_M
    tailBx = pinGrid M block_M - 1 ∧
    tailBx < pinGrid M block_M ∧
    ctaBase block_M tailBx < M ∧
    startIndexGuard M block_M tailBx = Bool.true ∧
    (∀ i, M ≤ i → i < backingExtent M block_M → pinCtaTouched M block_M tailBx i) ∧
    (∀ i, pinCtaTouched M block_M tailBx i → i < backingExtent M block_M) ∧
    pinCtaTouched M block_M tailBx M ∧
    pinCtaTouched M block_M tailBx (backingExtent M block_M - 1) ∧
    (∀ i, i ∈ pinOobIndices M block_M ↔ (pinCtaTouched M block_M tailBx i ∧ M ≤ i)) ∧
    (pinOobIndices M block_M).length = block_M - M % block_M ∧
    0 < block_M - M % block_M ∧
    block_M - M % block_M < block_M := by
  intro tailBx
  have hgrid : pinGrid M block_M = tailBx + 1 := pinGrid_eq_div_add_one hb hmod
  have htailLt : tailBx < pinGrid M block_M := by omega
  have hguard := startIndexGuard_true_of_lt_pinGrid hb htailLt
  have hremPos : 0 < M % block_M := Nat.pos_of_ne_zero hmod
  have hremLt : M % block_M < block_M := Nat.mod_lt M hb
  have hdm : block_M * tailBx + M % block_M = M := Nat.div_add_mod M block_M
  have hbackEq : backingExtent M block_M = tailBx * block_M + block_M := by
    unfold backingExtent
    rw [hgrid, Nat.add_mul, Nat.one_mul]
  have hMltBack : M < backingExtent M block_M := by
    rw [hbackEq, Nat.mul_comm tailBx block_M]; omega
  have htouchAll : ∀ i, M ≤ i → i < backingExtent M block_M → pinCtaTouched M block_M tailBx i := by
    intro i hlo hhi
    refine ⟨htailLt, hguard.2, i - tailBx * block_M, ?_, ?_⟩
    · simp only [cpBlockCopyLen]
      rw [hbackEq] at hhi
      have hbaseLt : tailBx * block_M < M := hguard.1
      omega
    · unfold blockIndex
      have hbaseLt : tailBx * block_M < M := hguard.1
      omega
  have htouchBound : ∀ i, pinCtaTouched M block_M tailBx i → i < backingExtent M block_M := by
    rintro i ⟨_, _, off, hoff, rfl⟩
    simp only [cpBlockCopyLen] at hoff
    unfold blockIndex
    rw [hbackEq]
    omega
  have hlistEq : pinOobIndices M block_M =
      ((List.range block_M).map (blockIndex block_M tailBx)).filter (fun i => decide (M ≤ i)) := by
    unfold pinOobIndices pinAllTouchedList
    rw [hgrid, List.range_succ, List.flatMap_append, List.flatMap_singleton, List.filter_append]
    have hpre : ((List.range tailBx).flatMap fun bx =>
        if startIndexGuard M block_M bx then
          (List.range (cpBlockCopyLen M block_M bx)).map (blockIndex block_M bx)
        else []).filter (fun i => decide (M ≤ i)) = [] := by
      apply flatMap_filter_empty_of_lt
      intro bx hbx i hi
      split at hi
      · rw [List.mem_map] at hi
        rcases hi with ⟨off, hoff, rfl⟩
        rw [List.mem_range] at hoff
        simp only [cpBlockCopyLen] at hoff
        unfold blockIndex
        have h1 : (bx + 1) * block_M ≤ tailBx * block_M := Nat.mul_le_mul_right block_M hbx
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm tailBx block_M] at h1
        omega
      · cases hi
    rw [hpre, List.nil_append, hguard.2]
    rfl
  have hmemIff : ∀ i, i ∈ pinOobIndices M block_M ↔ (pinCtaTouched M block_M tailBx i ∧ M ≤ i) := by
    intro i
    rw [hlistEq]
    simp only [List.mem_filter, List.mem_map, List.mem_range, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨off, hoff, rfl⟩, hge⟩
      exact ⟨⟨htailLt, hguard.2, off, hoff, rfl⟩, hge⟩
    · rintro ⟨⟨_, _, off, hoff, rfl⟩, hge⟩
      exact ⟨⟨off, hoff, rfl⟩, hge⟩
  have hlen : (pinOobIndices M block_M).length = block_M - M % block_M := by
    rw [hlistEq]
    have hbaseLt : tailBx * block_M < M := hguard.1
    have h1 := range_map_add_filter_ge (tailBx * block_M) block_M M hbaseLt
    have h2 : tailBx * block_M + block_M - M = block_M - M % block_M := by
      rw [Nat.mul_comm tailBx block_M]; omega
    simpa [blockIndex, h2] using h1
  refine ⟨by rw [hgrid]; rfl, htailLt, hguard.1, hguard.2, htouchAll, htouchBound,
    htouchAll M (Nat.le_refl M) hMltBack,
    htouchAll (backingExtent M block_M - 1) (by omega) (by omega),
    hmemIff, hlen, by omega, by omega⟩

/-! ## 3. Exact thread ownership of out-of-bounds elements (`pin_tail_cta_thread_touches_oob`) -/

/-- **Headline candidate theorem 2 (exact per-thread ownership of out-of-bounds tail elements)**:
For arbitrary `0 < block_M` (`block_M % 4 = 0`), `0 < threads`, and `M` with `M % block_M ≠ 0`,
let `tailBx := M / block_M`. For EVERY out-of-bounds index `i` with
`M ≤ i < backingExtent M block_M`, let `off := i - tailBx * block_M` and
`ownerThread := (off / 4) % threads`:
1. `ownerThread < threads` and `GetBlockCut.owner threads 4 block_M off = ownerThread`,
2. `off ∈ GetBlockCut.elems threads 4 block_M ownerThread`,
3. `pinThreadTouched M block_M threads tailBx ownerThread i`,
4. `ownerThread` is the UNIQUE thread `t < threads` in `tailBx` touching `i`, and
5. in particular, thread `((M % block_M) / 4) % threads` touches the first out-of-bounds index `M`. -/
theorem pin_tail_cta_thread_touches_oob (M block_M threads : Nat)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hth : 0 < threads) (hmod : M % block_M ≠ 0) :
    let tailBx := M / block_M
    (∀ i, M ≤ i → i < backingExtent M block_M →
      let off := i - tailBx * block_M
      let ownerThread := (off / 4) % threads
      ownerThread < threads ∧
      off < block_M ∧
      GetBlockCut.owner threads 4 block_M off = ownerThread ∧
      off ∈ GetBlockCut.elems threads 4 block_M ownerThread ∧
      pinThreadTouched M block_M threads tailBx ownerThread i ∧
      (∀ t < threads, pinThreadTouched M block_M threads tailBx t i → t = ownerThread)) ∧
    pinThreadTouched M block_M threads tailBx (((M % block_M) / 4) % threads) M := by
  intro tailBx
  have hgrid : pinGrid M block_M = tailBx + 1 := pinGrid_eq_div_add_one hb hmod
  have htailLt : tailBx < pinGrid M block_M := by omega
  have hguard := startIndexGuard_true_of_lt_pinGrid hb htailLt
  have hbackEq : backingExtent M block_M = tailBx * block_M + block_M := by
    unfold backingExtent
    rw [hgrid, Nat.add_mul, Nat.one_mul]
  have hchunkEq : block_M / 4 * 4 = block_M := by
    have := Nat.div_add_mod block_M 4
    omega
  have hall : ∀ i, M ≤ i → i < backingExtent M block_M →
      let off := i - tailBx * block_M
      let ownerThread := (off / 4) % threads
      ownerThread < threads ∧
      off < block_M ∧
      GetBlockCut.owner threads 4 block_M off = ownerThread ∧
      off ∈ GetBlockCut.elems threads 4 block_M ownerThread ∧
      pinThreadTouched M block_M threads tailBx ownerThread i ∧
      (∀ t < threads, pinThreadTouched M block_M threads tailBx t i → t = ownerThread) := by
    intro i hlo hhi
    dsimp only
    have hbaseLt : tailBx * block_M < M := hguard.1
    have hoffLt : i - tailBx * block_M < block_M := by rw [hbackEq] at hhi; omega
    have hownLt : (i - tailBx * block_M) / 4 % threads < threads := Nat.mod_lt _ hth
    have hownEq : GetBlockCut.owner threads 4 block_M (i - tailBx * block_M) =
        (i - tailBx * block_M) / 4 % threads := by
      unfold GetBlockCut.owner PutBlockCut.owner
      rw [hchunkEq, if_pos hoffLt]
    have hmem : i - tailBx * block_M ∈
        GetBlockCut.elems threads 4 block_M ((i - tailBx * block_M) / 4 % threads) :=
      GetBlockCut.mem_elems.mpr ⟨hoffLt, hownEq⟩
    have hidx : blockIndex block_M tailBx (i - tailBx * block_M) = i := by
      unfold blockIndex; omega
    have hpt : pinThreadTouched M block_M threads tailBx ((i - tailBx * block_M) / 4 % threads) i :=
      ⟨htailLt, hownLt, hguard.2, i - tailBx * block_M, hmem, hidx⟩
    refine ⟨hownLt, hoffLt, hownEq, hmem, hpt, ?_⟩
    intro t _ ht
    rcases ht with ⟨_, _, _, off', hoff'Mem, hoff'Idx⟩
    have hoff'Eq : off' = i - tailBx * block_M := by
      unfold blockIndex at hoff'Idx; omega
    subst hoff'Eq
    exact ((GetBlockCut.mem_elems.mp hoff'Mem).2.symm.trans hownEq)
  have hdm : block_M * tailBx + M % block_M = M := Nat.div_add_mod M block_M
  have hMlt : M < backingExtent M block_M := by
    have hremLt : M % block_M < block_M := Nat.mod_lt M hb
    rw [hbackEq, Nat.mul_comm tailBx block_M]; omega
  have hMoff : M - tailBx * block_M = M % block_M := by
    rw [Nat.mul_comm tailBx block_M]; omega
  have hM := (hall M (Nat.le_refl M) hMlt).2.2.2.2.1
  rw [hMoff] at hM
  exact ⟨hall, hM⟩

/-! ## 4. Operational S4 trace & execution candidate theorems -/

private theorem mem_iff_getElem? {α : Type} {l : List α} {x : α} :
    x ∈ l ↔ ∃ j : Nat, l[j]? = some x := by
  constructor
  · intro h
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp h
    exact ⟨j, List.getElem?_eq_getElem hj⟩
  · rintro ⟨j, hj⟩
    exact List.mem_of_getElem? hj

/-- **Headline candidate theorem 3 (symbolic S4 trace emission of out-of-bounds events)**:
In `p2pPinTailLaunch M block_M threads w σ`, for arbitrary `0 < block_M` (`block_M % 4 = 0`),
`0 < threads`, `M % block_M ≠ 0`, int32 grid/extent bounds, rank `pe : Fin 2`, and ANY
out-of-bounds index `i` with `M ≤ i < backingExtent M block_M`:
1. The owning thread `(pe, tailBx, ownerThread)` starts cleanly at `startCursor`, passes
   `startIndexGuard = true`, and runs its prefix to `postPrefixCursor`.
2. At its owned step `2 * j`, `cutAfterWithP2P` emits the exact S4 plain remote load event
   `.access .load (srcAddr (peer pe) i) .plain` (offset `i ≥ M` on `peer pe`) followed (for any
   `PutCut.toScalar`-supported `cell`) by the exact S4 plain local store event
   `.access .store (dstAddr pe i) .plain` with `.store cell` (offset `i ≥ M` on `pe`).
3. Both emitted S4 events match `References.P2PGetBlock.lowerParsedCall` on the verbatim AST
   `References.P2PGetBlock.program` (and `TileScaleP2P.stepNext`). -/
theorem pin_tail_launch_emits_oob_events (M block_M threads : Nat) (pe : Fin 2) (i : Nat)
    (w : CellWrites) (σ : DistState)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hth : 0 < threads) (hmod : M % block_M ≠ 0)
    (hlim : backingExtent M block_M < 2^31)
    (hnb : pinGrid M block_M < Scale.int32Limit) (hthl : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2)
    (hlo : M ≤ i) (hhi : i < backingExtent M block_M)
    (cell : MemCell) (v : TileLang.Expr.Scalar) (hv : PutCut.toScalar cell = some v) :
    let numBlocks := pinGrid M block_M
    let tailBx : Fin numBlocks := ⟨M / block_M, by dsimp only [numBlocks]; rw [pinGrid_eq_div_add_one hb hmod]; omega⟩
    let off := i - tailBx.val * block_M
    let t : Fin threads := ⟨(off / 4) % threads, Nat.mod_lt _ hth⟩
    let a := p2pScaleArgs numBlocks block_M threads pe tailBx t
    let L := p2pPinTailLaunch M block_M threads w σ
    let p0 := startCursor numBlocks block_M threads pe tailBx
    let q0 := postPrefixCursor numBlocks block_M threads pe tailBx
    startIndexGuard M block_M tailBx.val = Bool.true ∧
    L.start a.threadAgent = some (.ok p0) ∧
    (∃ j k1 p1 k2 lanes fenceEv,
      (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off ∧
      blockIndex block_M tailBx.val off = i ∧
      let q := { q0 with names := PutCut.bind (2 * j) none (PutCut.clear q0.names) }
      cutAfterWithP2P a.worker q a.signalRegion (q.frame (.single default)) =
        .ok (.emitGroup ⟨a.threadAgent, .access .load (srcAddr (peer pe) i) .plain, .noValue⟩ [] k1) ∧
      k1 [some cell] = .ok p1 ∧
      cutAfterWithP2P a.worker p1 a.signalRegion (p1.frame σ) =
        .ok (.emitGroup ⟨a.threadAgent, .access .store (dstAddr pe i) .plain, .store cell⟩ [] k2) ∧
      (programInvokes References.P2PGetBlock.program).map
        (fun c => lowerParsedCall c pe.val tailBx.val block_M (ctaAgent pe tailBx.val)) =
        [some (.lanes lanes), some (.events [fenceEv])] ∧
      lanes[off]? = some
        [.access .load (srcAddr (peer pe) i) .plain,
         .access .store (dstAddr pe i) .plain]) := by
  intro numBlocks tailBx off t a L p0 q0
  have hguard := (startIndexGuard_true_of_lt_pinGrid hb tailBx.isLt).2
  have hpref := p2pGenLaunch_start_prefix numBlocks block_M threads pe tailBx t w σ hnb hthl hranks
  have hown := (pin_tail_cta_thread_touches_oob M block_M threads hb halign hth hmod).1 i hlo hhi
  have hmem : off ∈ GetBlockCut.elems threads 4 block_M t.val := hown.2.2.2.1
  obtain ⟨j, hj⟩ := mem_iff_getElem?.mp hmem
  have hidx : blockIndex block_M tailBx.val off = i := by
    have hbaseLt : tailBx.val * block_M < M := (startIndexGuard_true_of_lt_pinGrid hb tailBx.isLt).1
    unfold blockIndex off; omega
  obtain ⟨lanes, loadEv, storeEv, fenceEv, k1, p1, k2, _, _, _, _,
      hlow, hlane, hcut1, hk1, hcut2, _, hSL, hSS, _⟩ :=
    genLaunch_event_matches_correct_and_program numBlocks block_M threads pe tailBx t j off
      hb halign hlim hj cell v hv σ
  have hoffLt : off < block_M := hown.2.1
  have hloadEq : loadEv = .access .load (srcAddr (peer pe) i) .plain := by
    simp only [TileScaleP2P.stepNext, hoffLt, ↓reduceIte] at hSL
    cases hSL; rw [hidx]
  have hstoreEq : storeEv = .access .store (dstAddr pe i) .plain := by
    simp only [TileScaleP2P.stepNext] at hSS
    cases hSS; rw [hidx]
  rw [hloadEq] at hcut1 hlane
  rw [hstoreEq] at hcut2 hlane
  exact ⟨hguard, hpref.1, j, k1, p1, k2, lanes, fenceEv, hj, hidx, hcut1, hk1, hcut2, hlow, hlane⟩

/-! ### Reusable symbolic S4 `Dist.Run` stepping helpers for `p2pGenLaunch` / `p2pPinTailLaunch` -/

private theorem no_inFlight_of_no_init_tc {h : History}
    (hno : ∀ occ ∈ h, ∀ a tr, occ.event? ≠ some (a, .initiate tr)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨tr, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    rcases x with ⟨a, ev⟩
    simp only at heq
    subst heq
    exact hno occ hocc a tr hev
  simp only [Transfer.pending, hzero, Nat.zero_sub] at hpos
  omega

private theorem run_trans_tc {P : Type} {l : Dist.Launch P} {s t u : Config P}
    {cs1 cs2 : Schedule} (r1 : Run l s cs1 t) (r2 : Run l t cs2 u) :
    Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => exact r2
  | cons mv _ ih => exact .cons mv (ih r2)

private theorem seg_step_p2p_tc {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {mem : DistState} {f : TileLang.Expr.Frame} {nx : Next (Except String Cursor)}
    (heff : (effectWithP2P ctx p).run (p.frame mem) = .ok f)
    (hfmem : f.memory = mem)
    (hreads : (effectWithP2P ctx p).reads (p.frame mem) = ∅)
    (hwrites : (effectWithP2P ctx p).writes (p.frame mem) = ∅)
    (hcut : cutAfterWithP2P ctx p layout f = .ok nx) :
    ((programWithP2P ctx layout).segment (.ok p)).agent = ctx.agent ∧
    ((programWithP2P ctx layout).segment (.ok p)).run mem = some mem ∧
    ((programWithP2P ctx layout).segment (.ok p)).reads mem = ∅ ∧
    ((programWithP2P ctx layout).segment (.ok p)).writes mem = ∅ ∧
    (programWithP2P ctx layout).next (.ok p) mem = nx := by
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · change ((checkedEffectWithP2P ctx p layout).run (p.frame mem)).toOption.map (·.memory) = some mem
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heff, hcut, hfmem,
      Option.map, Except.toOption]
  · change (checkedEffectWithP2P ctx p layout).reads (p.frame mem) = ∅
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, hreads, heff, hcut, Set.union_empty,
      Set.empty_union]
  · change (checkedEffectWithP2P ctx p layout).writes (p.frame mem) = ∅
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, hwrites, heff, hcut, Set.union_empty,
      Set.empty_union]
  · show (((effectWithP2P ctx p).run (p.frame mem) >>= cutAfterWithP2P ctx p layout).toOption.getD .finish) = nx
    rw [heff]
    show ((cutAfterWithP2P ctx p layout f).toOption.getD .finish) = nx
    rw [hcut]; rfl

private theorem empty_effect_p2p_tc {ctx : Worker} {p : Cursor}
    (hcode : codeWithP2P p = []) (hpend : p.pending = none) (σ : DistState) :
    (effectWithP2P ctx p).run (p.frame σ) = .ok (p.frame σ) ∧
    (effectWithP2P ctx p).reads (p.frame σ) = ∅ ∧
    (effectWithP2P ctx p).writes (p.frame σ) = ∅ := by
  have hpref : localPrefixWithP2P p = .ok [] := by
    simp [localPrefixWithP2P, hcode, Macro.anyNestedList]
  refine ⟨?_, ?_, ?_⟩
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]

/-- Symbolic S4 helper: execute one element pair (plain remote load + plain local store) at step
`2 * j` for thread `(pe, bx, t)` in `p2pGenLaunch`, preserving prior history and appending both
`.issued` occurrences. -/
private theorem run_one_pair_tc {numBlocks block_M threads : Nat} {w : CellWrites} {σ0 : DistState}
    {pe : Fin 2} {bx : Fin numBlocks} {t : Fin threads} {j off : Nat}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2^31)
    (hoff : (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off)
    {c : Config (Except String Cursor)}
    (hpend : c.pending = [])
    (hnoinit : ∀ occ ∈ c.history, ∀ ag tr, occ.event? ≠ some (ag, .initiate tr))
    (hsrc_cell : ∃ v, PutCut.toScalar (c.mem.cell (srcAddr (peer pe) (blockIndex block_M bx.val off))) = some v)
    (hpc : c.pc (p2pThreadAgent pe bx.val t.val) =
      some (.ready (.ok
        { postPrefixCursor numBlocks block_M threads pe bx with
          names := PutCut.bind (2 * j) none
            (PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names) }))) :
    let L := p2pGenLaunch numBlocks block_M threads w σ0
    let ag := p2pThreadAgent pe bx.val t.val
    let q0 := postPrefixCursor numBlocks block_M threads pe bx
    let srcA := srcAddr (peer pe) (blockIndex block_M bx.val off)
    let dstA := dstAddr pe (blockIndex block_M bx.val off)
    let nextCur : Cursor :=
      if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
        { q0 with names := PutCut.bind (2 * j + 2) none (PutCut.clear q0.names) }
      else
        { q0 with names := PutCut.clear q0.names, todo := [promotedFenceSysStmt] }
    ∃ cs u, Run L c cs u ∧
      u.pending = [] ∧
      (∀ occ ∈ u.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr)) ∧
      (∀ occ ∈ c.history, occ ∈ u.history) ∧
      .issued ag ⟨ag, .access .load srcA .plain, .noValue⟩ ∈ u.history ∧
      .issued ag ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩ ∈ u.history ∧
      u.mem = w.put c.mem dstA (c.mem.cell srcA) ∧
      u.pc = Function.update c.pc ag (some (.ready (.ok nextCur))) := by
  intro L ag q0 srcA dstA nextCur
  let a := p2pScaleArgs numBlocks block_M threads pe bx t
  let q := { q0 with names := PutCut.bind (2 * j) none (PutCut.clear q0.names) }
  have hag : a.threadAgent = ag := p2pScaleArgs_threadAgent numBlocks block_M threads pe bx t
  have hprog : L.program ag = programWithP2P a.worker a.signalRegion := by
    have hat : p2pThreads numBlocks block_M threads ag = some a :=
      p2pThreads_at numBlocks block_M threads pe bx t
    change (threadLaunchWithP2P (p2pEnv w) σ0 (p2pThreads numBlocks block_M threads) launchBody []).program ag = _
    simp only [threadLaunchWithP2P, hat, hag, ↓reduceIte]
  obtain ⟨k1, hcut1, hcont1⟩ :=
    p2pGenLaunch_getBlock_pair_step numBlocks block_M threads pe bx t j off hb halign hlim hoff
  obtain ⟨v, hv⟩ := hsrc_cell
  obtain ⟨p1, hk1, hcode1, hpend1, _, hcont2⟩ := hcont1 (c.mem.cell srcA) v hv
  obtain ⟨k2, hcut2, hcont3⟩ := hcont2 c.mem
  obtain ⟨p2, hk2, hp2_eq⟩ := hcont3 [none]
  have heff0 := empty_effect_p2p_tc (ctx := a.worker) (p := q) rfl rfl c.mem
  have hcut1_mem : cutAfterWithP2P a.worker q a.signalRegion (q.frame c.mem) =
      .ok (.emitGroup ⟨ag, .access .load srcA .plain, .noValue⟩ [] k1) := by
    rw [← hag]
    exact (cutAfterWithP2P_memory a.worker q a.signalRegion (q.frame (.single default)) c.mem).trans hcut1
  obtain ⟨hseg0_ag, hseg0_run, hseg0_r, hseg0_w, hnext0⟩ :=
    seg_step_p2p_tc heff0.1 rfl heff0.2.1 heff0.2.2 hcut1_mem
  rw [ScaleArgs.worker_agent, hag] at hseg0_ag
  let c1 : Config (Except String Cursor) :=
    { c with
      history := c.history ++ [.segment ag ∅ ∅]
      pc := Function.update c.pc ag (some (.waiting ⟨ag, .access .load srcA .plain, .noValue⟩ [] k1)) }
  have mv1 : step L c (.agent ag) c1 := by
    have hseg := step.segment (l := L) (s := c) (a := ag) (pc := .ok q)
      (seg := (L.program ag).segment (.ok q)) (mem := c.mem)
      hpc rfl (by rw [hprog]; exact hseg0_ag)
      (fun p hp => by rw [hprog, hseg0_r, hseg0_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg0_run)
    simpa [c1, hprog, hseg0_r, hseg0_w, hnext0, Next.cursor] using hseg
  let c2 : Config (Except String Cursor) :=
    { c1 with
      history := c1.history ++ [.issued ag ⟨ag, .access .load srcA .plain, .noValue⟩]
      pc := Function.update c1.pc ag (some (.ready (.ok p1))) }
  have hnoinit1 : ∀ occ ∈ c1.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c1, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit occ h ag' tr
    · simp [Occurrence.event?]
  have mv2 : step L c1 (.agent ag) c2 := by
    have hfg : FireGroup L ag c1.toMachine [⟨ag, .access .load srcA .plain, .noValue⟩] c2.toMachine
        [some (c.mem.cell srcA)] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.load (s := c1.toMachine) (a := ag) (p := srcA) (m := .plain))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [srcA, srcAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, L, p2pGenLaunch,
          boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P, threadLaunch, p2pEnv,
          TileScaleP2P.isSymm]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init_tc hnoinit1 srcA
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c1, hpend] at ho
    have hfire := step.fire (l := L) (s := c1) (a := ag)
      (h := ⟨ag, .access .load srcA .plain, .noValue⟩) (t := []) (k := k1)
      (final := c2.toMachine) (values := [some (c.mem.cell srcA)])
      (by simp [c1])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c2, hk1] using hfire
  have heff1 := empty_effect_p2p_tc (ctx := a.worker) (p := p1) hcode1 hpend1 c2.mem
  rw [hag] at hcut2
  obtain ⟨hseg1_ag, hseg1_run, hseg1_r, hseg1_w, hnext1⟩ :=
    seg_step_p2p_tc heff1.1 rfl heff1.2.1 heff1.2.2 hcut2
  rw [ScaleArgs.worker_agent, hag] at hseg1_ag
  let c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment ag ∅ ∅]
      pc := Function.update c2.pc ag
        (some (.waiting ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩ [] k2)) }
  have mv3 : step L c2 (.agent ag) c3 := by
    have hseg := step.segment (l := L) (s := c2) (a := ag) (pc := .ok p1)
      (seg := (L.program ag).segment (.ok p1)) (mem := c2.mem)
      (by simp [c2]) rfl (by rw [hprog]; exact hseg1_ag)
      (fun p hp => by rw [hprog, hseg1_r, hseg1_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg1_run)
    rw [hprog, hseg1_r, hseg1_w, hnext1] at hseg
    exact hseg
  have hp2_next : p2 = nextCur := by
    split at hp2_eq
    · rename_i hlt; simp only [nextCur, hlt, ↓reduceIte]; exact hp2_eq
    · rename_i hlt; simp only [nextCur, hlt, ↓reduceIte]; exact hp2_eq
  let c4 : Config (Except String Cursor) :=
    { c3 with
      mem := w.put c.mem dstA (c.mem.cell srcA)
      history := c3.history ++ [.issued ag ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩]
      pc := Function.update c3.pc ag (some (.ready (.ok nextCur))) }
  have hnoinit3 : ∀ occ ∈ c3.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c3, c2, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with (h | rfl) | rfl
    · exact hnoinit1 occ h ag' tr
    · simp [Occurrence.event?]
    · simp [Occurrence.event?]
  have mv4 : step L c3 (.agent ag) c4 := by
    have hfg : FireGroup L ag c3.toMachine
        [⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩] c4.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_
        (Fire.store (s := c3.toMachine) (a := ag) (p := dstA) (m := .plain) (v := c.mem.cell srcA))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [dstA, dstAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, Agent.rankOf]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init_tc hnoinit3 dstA
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c3, c2, c1, hpend] at ho
    have hfire := step.fire (l := L) (s := c3) (a := ag)
      (h := ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩) (t := []) (k := k2)
      (final := c4.toMachine) (values := [none])
      (by simp [c3])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c4, hk2, hp2_next] using hfire
  have hpc_eq : c4.pc = Function.update c.pc ag (some (.ready (.ok nextCur))) := by
    funext x
    by_cases hx : x = ag
    · subst hx; simp [c4]
    · simp [c4, c3, c2, c1, hx]
  have hnoinit4 : ∀ occ ∈ c4.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c4, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit3 occ h ag' tr
    · simp [Occurrence.event?]
  refine ⟨[.agent ag, .agent ag, .agent ag, .agent ag], c4,
    .cons mv1 (.cons mv2 (.cons mv3 (.cons mv4 (.nil _)))),
    hpend, hnoinit4, ?_, ?_, ?_, rfl, hpc_eq⟩
  · intro occ hocc; simp [c4, c3, c2, c1, hocc]
  · simp [c4, c3, c2, c1]
  · simp [c4]

/-- Symbolic S4 helper: execute thread `(pe, bx, t)`'s initial prefix segment (`#threads`, `rank`)
plus its first element pair (`j = 0`) from `L.initial init`. -/
private theorem run_prefix_and_pair0_tc {numBlocks block_M threads : Nat}
    {w : CellWrites} {init : DistState}
    {pe : Fin 2} {bx : Fin numBlocks} {t : Fin threads} {off0 : Nat}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2^31)
    (hnb : numBlocks < Scale.int32Limit) (hthl : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    (hoff0 : (GetBlockCut.elems threads 4 block_M t.val)[0]? = some off0)
    (hsrc0 : ∃ v, PutCut.toScalar (init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off0))) = some v) :
    let L := p2pGenLaunch numBlocks block_M threads w init
    let ag := p2pThreadAgent pe bx.val t.val
    let q0 := postPrefixCursor numBlocks block_M threads pe bx
    let src0 := srcAddr (peer pe) (blockIndex block_M bx.val off0)
    let dst0 := dstAddr pe (blockIndex block_M bx.val off0)
    let nextCur : Cursor :=
      if 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
        { q0 with names := PutCut.bind 2 none (PutCut.clear q0.names) }
      else
        { q0 with names := PutCut.clear q0.names, todo := [promotedFenceSysStmt] }
    ∃ cs u, Run L (L.initial init) cs u ∧
      u.pending = [] ∧
      (∀ occ ∈ u.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr)) ∧
      .issued ag ⟨ag, .access .load src0 .plain, .noValue⟩ ∈ u.history ∧
      .issued ag ⟨ag, .access .store dst0 .plain, .store (init.cell src0)⟩ ∈ u.history ∧
      u.mem = w.put init dst0 (init.cell src0) ∧
      u.pc = Function.update (L.initial init).pc ag (some (.ready (.ok nextCur))) := by
  intro L ag q0 src0 dst0 nextCur
  let c := L.initial init
  let a := p2pScaleArgs numBlocks block_M threads pe bx t
  let p0 := startCursor numBlocks block_M threads pe bx
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hag : a.threadAgent = ag := p2pScaleArgs_threadAgent numBlocks block_M threads pe bx t
  have hprog : L.program ag = programWithP2P a.worker a.signalRegion := by
    have hat : p2pThreads numBlocks block_M threads ag = some a :=
      p2pThreads_at numBlocks block_M threads pe bx t
    change (threadLaunchWithP2P (p2pEnv w) init (p2pThreads numBlocks block_M threads) launchBody []).program ag = _
    simp only [threadLaunchWithP2P, hat, hag, ↓reduceIte]
  obtain ⟨hp0_start, hp0_eff, hp0_rw, _⟩ :=
    p2pGenLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hthl hranks
  have hpc0 : c.pc ag = some (.ready (.ok p0)) := by
    dsimp only [c, Launch.initial]
    rw [← hag, hp0_start]
    rfl
  obtain ⟨k1, hcut1_q, hcont1⟩ :=
    p2pGenLaunch_getBlock_pair_step numBlocks block_M threads pe bx t 0 off0 hb halign hlim hoff0
  obtain ⟨v0, hv0⟩ := hsrc0
  obtain ⟨p1, hk1, hcode1, hpend1, _, hcont2⟩ := hcont1 (init.cell src0) v0 hv0
  obtain ⟨k2, hcut2, hcont3⟩ := hcont2 init
  obtain ⟨p2, hk2, hp2_eq⟩ := hcont3 [none]
  have hcut0_eq : cutAfterWithP2P a.worker p0 a.signalRegion (q0.frame init) =
      .ok (.emitGroup ⟨ag, .access .load src0 .plain, .noValue⟩ [] k1) := by
    rw [← hag]
    have h0 : cutAfterWithP2P a.worker p0 a.signalRegion (q0.frame init) =
        cutAfterWithP2P a.worker q0 a.signalRegion (q0.frame (.single default)) := rfl
    have hq0_eq_q : cutAfterWithP2P a.worker q0 a.signalRegion (q0.frame (.single default)) =
        cutAfterWithP2P a.worker { q0 with names := PutCut.bind 0 none (PutCut.clear q0.names) }
          a.signalRegion ({ q0 with names := PutCut.bind 0 none (PutCut.clear q0.names) }.frame (.single default)) := by
      change resolveCutWithP2P (Cursor.start (q0.frame (.single default)) [promotedFenceSysStmt] [])
          promotedGetBlockStmt a.worker.agent a.signalRegion =
        resolveCutWithP2P (Cursor.start ({ q0 with names := PutCut.bind 0 none (PutCut.clear q0.names) }.frame (.single default))
          [promotedFenceSysStmt] []) promotedGetBlockStmt a.worker.agent a.signalRegion
      rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock, resolveCutWithP2P_getBlock]
      unfold Cursor.resolveGetBlock
      have hB_l : SyncCut.threadsOf q0.names = .ok threads := by
        have hlk : q0.names.lookup SyncCut.threadsName = some (.integer threads) := rfl
        simp [SyncCut.threadsOf, hlk, hth0]
      have hB_r : SyncCut.threadsOf (PutCut.bind 0 none (PutCut.clear q0.names)) = .ok threads := by
        have hlk : (PutCut.bind 0 none (PutCut.clear q0.names)).lookup SyncCut.threadsName =
            some (.integer threads) := rfl
        simp [SyncCut.threadsOf, hlk, hth0]
      have hst_l : PutCut.stepOf q0.names = .ok 0 := rfl
      have hst_r : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear q0.names)) = .ok 0 := rfl
      have hval_l : q0.names.lookup PutCut.valueName = none := rfl
      have hval_r : (PutCut.bind 0 none (PutCut.clear q0.names)).lookup PutCut.valueName = none := rfl
      have hputDone_eq :
          ({ names := q0.names, fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putDone =
          ({ names := PutCut.bind 0 none (PutCut.clear q0.names), fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putDone := rfl
      have hputNext_eq :
          ({ names := q0.names, fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putNext (.invoke `T.get_block promotedGetBlockArgs) =
          ({ names := PutCut.bind 0 none (PutCut.clear q0.names), fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putNext (.invoke `T.get_block promotedGetBlockArgs) := rfl
      rw [ScaleArgs.worker_agent, hag]
      simp only [ag, p2pThreadAgent, Cursor.start, Cursor.frame, hB_l, hB_r, hst_l, hst_r,
        hval_l, hval_r]
      rw [hputDone_eq, hputNext_eq]
    exact h0.trans (hq0_eq_q.trans hcut1_q)
  obtain ⟨hseg0_ag, hseg0_run, hseg0_r, hseg0_w, hnext0⟩ :=
    seg_step_p2p_tc (hp0_eff init) rfl (hp0_rw init).1 (hp0_rw init).2 hcut0_eq
  rw [ScaleArgs.worker_agent, hag] at hseg0_ag
  let c1 : Config (Except String Cursor) :=
    { c with
      history := c.history ++ [.segment ag ∅ ∅]
      pc := Function.update c.pc ag (some (.waiting ⟨ag, .access .load src0 .plain, .noValue⟩ [] k1)) }
  have mv1 : step L c (.agent ag) c1 := by
    have hseg := step.segment (l := L) (s := c) (a := ag) (pc := .ok p0)
      (seg := (L.program ag).segment (.ok p0)) (mem := init)
      hpc0 rfl (by rw [hprog]; exact hseg0_ag)
      (fun p hp => by
        change p ∈ ((L.program ag).segment (.ok p0)).reads init ∪
          ((L.program ag).segment (.ok p0)).writes init at hp
        rw [hprog, hseg0_r, hseg0_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg0_run)
    rw [hprog] at hseg
    change step L c (.agent ag)
      { c with
        history := c.history ++ [.segment ag
          (((programWithP2P a.worker a.signalRegion).segment (.ok p0)).reads init)
          (((programWithP2P a.worker a.signalRegion).segment (.ok p0)).writes init)]
        pc := Function.update c.pc ag
          (((programWithP2P a.worker a.signalRegion).next (.ok p0) init).cursor) } at hseg
    rw [hseg0_r, hseg0_w, hnext0] at hseg
    exact hseg
  let c2 : Config (Except String Cursor) :=
    { c1 with
      history := c1.history ++ [.issued ag ⟨ag, .access .load src0 .plain, .noValue⟩]
      pc := Function.update c1.pc ag (some (.ready (.ok p1))) }
  have hnoinit1 : ∀ occ ∈ c1.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c1, c, Launch.initial, List.nil_append, List.mem_singleton] at hocc
    subst hocc; simp [Occurrence.event?]
  have mv2 : step L c1 (.agent ag) c2 := by
    have hfg : FireGroup L ag c1.toMachine [⟨ag, .access .load src0 .plain, .noValue⟩] c2.toMachine
        [some (init.cell src0)] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.load (s := c1.toMachine) (a := ag) (p := src0) (m := .plain))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [src0, srcAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, L, p2pGenLaunch,
          boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P, threadLaunch, p2pEnv,
          TileScaleP2P.isSymm]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init_tc hnoinit1 src0
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c1, c, Launch.initial] at ho
    have hfire := step.fire (l := L) (s := c1) (a := ag)
      (h := ⟨ag, .access .load src0 .plain, .noValue⟩) (t := []) (k := k1)
      (final := c2.toMachine) (values := [some (init.cell src0)])
      (by simp [c1])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c2, hk1] using hfire
  have heff1 := empty_effect_p2p_tc (ctx := a.worker) (p := p1) hcode1 hpend1 c2.mem
  rw [hag] at hcut2
  obtain ⟨hseg1_ag, hseg1_run, hseg1_r, hseg1_w, hnext1⟩ :=
    seg_step_p2p_tc heff1.1 rfl heff1.2.1 heff1.2.2 hcut2
  rw [ScaleArgs.worker_agent, hag] at hseg1_ag
  let c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment ag ∅ ∅]
      pc := Function.update c2.pc ag
        (some (.waiting ⟨ag, .access .store dst0 .plain, .store (init.cell src0)⟩ [] k2)) }
  have mv3 : step L c2 (.agent ag) c3 := by
    have hseg := step.segment (l := L) (s := c2) (a := ag) (pc := .ok p1)
      (seg := (L.program ag).segment (.ok p1)) (mem := c2.mem)
      (by simp [c2]) rfl (by rw [hprog]; exact hseg1_ag)
      (fun p hp => by rw [hprog, hseg1_r, hseg1_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg1_run)
    rw [hprog, hseg1_r, hseg1_w, hnext1] at hseg
    exact hseg
  have hp2_next : p2 = nextCur := by
    split at hp2_eq
    · rename_i hlt; simp only [nextCur, hlt, ↓reduceIte]; exact hp2_eq
    · rename_i hlt; simp only [nextCur, hlt, ↓reduceIte]; exact hp2_eq
  let c4 : Config (Except String Cursor) :=
    { c3 with
      mem := w.put init dst0 (init.cell src0)
      history := c3.history ++ [.issued ag ⟨ag, .access .store dst0 .plain, .store (init.cell src0)⟩]
      pc := Function.update c3.pc ag (some (.ready (.ok nextCur))) }
  have hnoinit3 : ∀ occ ∈ c3.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c3, c2, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with (h | rfl) | rfl
    · exact hnoinit1 occ h ag' tr
    · simp [Occurrence.event?]
    · simp [Occurrence.event?]
  have mv4 : step L c3 (.agent ag) c4 := by
    have hfg : FireGroup L ag c3.toMachine
        [⟨ag, .access .store dst0 .plain, .store (init.cell src0)⟩] c4.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_
        (Fire.store (s := c3.toMachine) (a := ag) (p := dst0) (m := .plain) (v := init.cell src0))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [dst0, dstAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, Agent.rankOf]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init_tc hnoinit3 dst0
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c3, c2, c1, c, Launch.initial] at ho
    have hfire := step.fire (l := L) (s := c3) (a := ag)
      (h := ⟨ag, .access .store dst0 .plain, .store (init.cell src0)⟩) (t := []) (k := k2)
      (final := c4.toMachine) (values := [none])
      (by simp [c3])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c4, hk2, hp2_next] using hfire
  have hpc_eq : c4.pc = Function.update c.pc ag (some (.ready (.ok nextCur))) := by
    funext x
    by_cases hx : x = ag
    · subst hx; simp [c4]
    · simp [c4, c3, c2, c1, hx]
  have hnoinit4 : ∀ occ ∈ c4.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c4, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit3 occ h ag' tr
    · simp [Occurrence.event?]
  refine ⟨[.agent ag, .agent ag, .agent ag, .agent ag], c4,
    .cons mv1 (.cons mv2 (.cons mv3 (.cons mv4 (.nil _)))),
    rfl, hnoinit4, ?_, ?_, rfl, hpc_eq⟩
  · simp [c4, c3, c2]
  · simp [c4]

/-- Symbolic S4 induction: run thread `(pe, bx, t)` from `L.initial init` through its first
`k + 1` owned elements (`0 .. k`, for any `k < (GetBlockCut.elems threads 4 block_M t.val).length`),
proving that every copied element `m ≤ k` has BOTH its remote `src` load and local `dst` store
recorded in `u.history` AND `u.mem.cell (dstAddr pe (bx * block_M + es[m])) = init.cell (srcAddr (peer pe) (bx * block_M + es[m]))`. -/
private theorem run_thread_pairs_up_to {numBlocks block_M threads : Nat}
    {w : CellWrites} {init : DistState}
    {pe : Fin 2} {bx : Fin numBlocks} {t : Fin threads}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2^31)
    (hnb : numBlocks < Scale.int32Limit) (hthl : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    (hcells : ∀ off < block_M,
      ∃ v, PutCut.toScalar (init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off))) = some v) :
    ∀ k, k < (GetBlockCut.elems threads 4 block_M t.val).length →
      let L := p2pGenLaunch numBlocks block_M threads w init
      let ag := p2pThreadAgent pe bx.val t.val
      let q0 := postPrefixCursor numBlocks block_M threads pe bx
      let es := GetBlockCut.elems threads 4 block_M t.val
      let nextCur : Cursor :=
        if k + 1 < es.length then
          { q0 with names := PutCut.bind (2 * k + 2) none (PutCut.clear q0.names) }
        else
          { q0 with names := PutCut.clear q0.names, todo := [promotedFenceSysStmt] }
      ∃ cs u, Run L (L.initial init) cs u ∧
        u.pending = [] ∧
        (∀ occ ∈ u.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr)) ∧
        (∀ r idx, u.mem.cell (srcAddr r idx) = init.cell (srcAddr r idx)) ∧
        (∀ m, m ≤ k → ∀ (off : Nat), es[m]? = some off →
          .issued ag ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
              .noValue⟩ ∈ u.history ∧
          .issued ag ⟨ag, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
              .store (init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off)))⟩ ∈ u.history ∧
          u.mem.cell (dstAddr pe (blockIndex block_M bx.val off)) =
            init.cell (srcAddr (peer pe) (blockIndex block_M bx.val off))) ∧
        u.pc = Function.update (L.initial init).pc ag (some (.ready (.ok nextCur))) := by
  intro k
  induction k with
  | zero =>
    intro hk
    let es := GetBlockCut.elems threads 4 block_M t.val
    have hoff0 : es[0]? = some es[0] := List.getElem?_eq_getElem hk
    have hlt0 : es[0] < block_M := GetBlockCut.elems_lt (List.mem_of_getElem? hoff0)
    obtain ⟨cs, u, hrun, hpend, hni, hld, hst, hmem, hpc⟩ :=
      run_prefix_and_pair0_tc hb halign hlim hnb hthl hranks hoff0 (hcells es[0] hlt0)
    refine ⟨cs, u, hrun, hpend, hni, ?_, ?_, hpc⟩
    · intro r idx
      rw [hmem, w.read_other _ _ _ _ (srcAddr_ne_dstAddr _ _ _ _)]
    · intro m hm off hoff
      have hm0 : m = 0 := by omega
      subst hm0
      have hoffEq : off = es[0] := Option.some.inj (hoff.symm.trans hoff0)
      subst hoffEq
      refine ⟨hld, hst, ?_⟩
      rw [hmem, w.read_same]
  | succ k ih =>
    intro hk
    have hk' : k < (GetBlockCut.elems threads 4 block_M t.val).length := by omega
    obtain ⟨cs1, u1, hrun1, hpend1, hni1, hsrc1, hprev1, hpc1⟩ := ih hk'
    simp only [hk, ↓reduceIte] at hpc1
    let es := GetBlockCut.elems threads 4 block_M t.val
    have hoff : es[k + 1]? = some es[k + 1] := List.getElem?_eq_getElem hk
    have hlt_off : es[k + 1] < block_M := GetBlockCut.elems_lt (List.mem_of_getElem? hoff)
    have hsrc_u1 : ∃ v, PutCut.toScalar
        (u1.mem.cell (srcAddr (peer pe) (blockIndex block_M bx.val es[k + 1]))) = some v := by
      rw [hsrc1]
      exact hcells es[k + 1] hlt_off
    have hpc1_ag : u1.pc (p2pThreadAgent pe bx.val t.val) =
        some (.ready (.ok
          { postPrefixCursor numBlocks block_M threads pe bx with
            names := PutCut.bind (2 * (k + 1)) none
              (PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names) })) := by
      have h2k : 2 * k + 2 = 2 * (k + 1) := by omega
      rw [hpc1, Function.update_self, h2k]
    obtain ⟨cs2, u2, hrun2, hpend2, hni2, hhist_sub, hld2, hst2, hmem2, hpc2⟩ :=
      run_one_pair_tc (w := w) (σ0 := init) (pe := pe) (bx := bx) (t := t) (j := k + 1)
        (off := es[k + 1]) hb halign hlim hoff hpend1 hni1 hsrc_u1 hpc1_ag
    have hsrc_cell_eq : u1.mem.cell (srcAddr (peer pe) (blockIndex block_M bx.val es[k + 1])) =
        init.cell (srcAddr (peer pe) (blockIndex block_M bx.val es[k + 1])) :=
      hsrc1 (peer pe) _
    rw [hsrc_cell_eq] at hst2 hmem2
    refine ⟨cs1 ++ cs2, u2, run_trans_tc hrun1 hrun2, hpend2, hni2, ?_, ?_, ?_⟩
    · intro r idx
      rw [hmem2, w.read_other _ _ _ _ (srcAddr_ne_dstAddr _ _ _ _), hsrc1]
    · intro m hm off hoff_m
      by_cases hmeq : m = k + 1
      · subst hmeq
        have hoffEq : off = es[k + 1] := Option.some.inj (hoff_m.symm.trans hoff)
        subst hoffEq
        exact ⟨hld2, hst2, by rw [hmem2, w.read_same]⟩
      · have hmle : m ≤ k := by omega
        obtain ⟨hld_m, hst_m, hmem_m⟩ := hprev1 m hmle off hoff_m
        have hne_off : off ≠ es[k + 1] := by
          intro heq
          have hnodup := GetBlockCut.elems_nodup threads 4 block_M t.val
          have hm_lt : m < es.length := by dsimp only [es]; omega
          have hoff_get : es[m] = off := Option.some.inj ((List.getElem?_eq_getElem hm_lt).symm.trans hoff_m)
          have hidx_eq := (List.Nodup.getElem_inj_iff hnodup).mp (hoff_get.trans heq)
          omega
        have hne_addr : dstAddr pe (blockIndex block_M bx.val off) ≠
            dstAddr pe (blockIndex block_M bx.val es[k + 1]) := by
          intro haddr
          have hbi := (dstAddr_inj haddr).2
          have hlt_m : off < block_M := GetBlockCut.elems_lt (List.mem_of_getElem? hoff_m)
          exact hne_off (blockIndex_inj hlt_m hlt_off hbi).2
        refine ⟨hhist_sub _ hld_m, hhist_sub _ hst_m, ?_⟩
        rw [hmem2, w.read_other _ _ _ _ hne_addr, hmem_m]
    · rw [hpc2, hpc1]
      funext x
      by_cases hx : x = p2pThreadAgent pe bx.val t.val
      · subst hx; simp
      · simp [hx]

/-- **Headline candidate theorem 4 (symbolic S4 `Dist.Run` overwrites out-of-bounds `dst[M]`
and every `dst[i]` for `M ≤ i < backingExtent M block_M`)**:
In `p2pPinTailLaunch M block_M threads w init`, for arbitrary `0 < block_M` (`block_M % 4 = 0`),
`0 < threads`, `M % block_M ≠ 0`, int32 bounds, `init.numRanks = 2`, `PutCut.toScalar`-supported
source cells, rank `pe : Fin 2`, and ANY out-of-bounds index `i` with
`M ≤ i < backingExtent M block_M` (in particular `i = M`):
there exists a genuine S4 execution `Run L (L.initial init) sched u` whose history contains BOTH
the remote plain load from `src[i]` on `peer pe` and the local plain store to `dst[i]` on `pe`,
and whose post-state memory satisfies `u.mem.cell (dstAddr pe i) = init.cell (srcAddr (peer pe) i)`
(actually modifying `dst[i]` outside `[0, M)` whenever `init.dst[i] ≠ init.src[i]`). -/
theorem pin_tail_launch_s4_run_overwrites_dst_M (M block_M threads : Nat) (pe : Fin 2)
    (w : CellWrites) (init : DistState)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hth : 0 < threads) (hmod : M % block_M ≠ 0)
    (hlim : backingExtent M block_M < 2^31)
    (hnb : pinGrid M block_M < Scale.int32Limit) (hthl : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    (hcells : ∀ off < block_M,
      ∃ v, PutCut.toScalar (init.cell (srcAddr (peer pe) (blockIndex block_M (M / block_M) off))) = some v) :
    let L := p2pPinTailLaunch M block_M threads w init
    let tailBx := M / block_M
    (∀ i, M ≤ i → i < backingExtent M block_M →
      let ag := p2pThreadAgent pe tailBx (((i - tailBx * block_M) / 4) % threads)
      ∃ sched u, Run L (L.initial init) sched u ∧
        .issued ag ⟨ag, .access .load (srcAddr (peer pe) i) .plain, .noValue⟩ ∈ u.history ∧
        .issued ag ⟨ag, .access .store (dstAddr pe i) .plain,
            .store (init.cell (srcAddr (peer pe) i))⟩ ∈ u.history ∧
        u.mem.cell (dstAddr pe i) = init.cell (srcAddr (peer pe) i)) ∧
    (let agM := p2pThreadAgent pe tailBx (((M % block_M) / 4) % threads)
      ∃ sched u, Run L (L.initial init) sched u ∧
        .issued agM ⟨agM, .access .load (srcAddr (peer pe) M) .plain, .noValue⟩ ∈ u.history ∧
        .issued agM ⟨agM, .access .store (dstAddr pe M) .plain,
            .store (init.cell (srcAddr (peer pe) M))⟩ ∈ u.history ∧
        u.mem.cell (dstAddr pe M) = init.cell (srcAddr (peer pe) M) ∧
        (init.cell (dstAddr pe M) ≠ init.cell (srcAddr (peer pe) M) →
          u.mem.cell (dstAddr pe M) ≠ init.cell (dstAddr pe M))) := by
  intro L tailBx
  have hgrid : pinGrid M block_M = tailBx + 1 := pinGrid_eq_div_add_one hb hmod
  let bxFin : Fin (pinGrid M block_M) := ⟨tailBx, by omega⟩
  have hguard := startIndexGuard_true_of_lt_pinGrid hb bxFin.isLt
  have hall : ∀ i, M ≤ i → i < backingExtent M block_M →
      let ag := p2pThreadAgent pe tailBx (((i - tailBx * block_M) / 4) % threads)
      ∃ sched u, Run L (L.initial init) sched u ∧
        .issued ag ⟨ag, .access .load (srcAddr (peer pe) i) .plain, .noValue⟩ ∈ u.history ∧
        .issued ag ⟨ag, .access .store (dstAddr pe i) .plain,
            .store (init.cell (srcAddr (peer pe) i))⟩ ∈ u.history ∧
        u.mem.cell (dstAddr pe i) = init.cell (srcAddr (peer pe) i) := by
    intro i hlo hhi
    dsimp only
    have hown := (pin_tail_cta_thread_touches_oob M block_M threads hb halign hth hmod).1 i hlo hhi
    let off := i - tailBx * block_M
    let tFin : Fin threads := ⟨(off / 4) % threads, Nat.mod_lt _ hth⟩
    have hmem : off ∈ GetBlockCut.elems threads 4 block_M tFin.val := hown.2.2.2.1
    obtain ⟨j, hjLt, hjEq⟩ := List.mem_iff_getElem.mp hmem
    have hj : (GetBlockCut.elems threads 4 block_M tFin.val)[j]? = some off := by
      rw [List.getElem?_eq_getElem hjLt, hjEq]
    have hidx : blockIndex block_M bxFin.val off = i := by
      have hbaseLt : tailBx * block_M < M := hguard.1
      dsimp only [blockIndex, bxFin, off]; omega
    obtain ⟨cs, u, hrun, _, _, _, hprev, _⟩ :=
      run_thread_pairs_up_to (numBlocks := pinGrid M block_M) (block_M := block_M)
        (threads := threads) (w := w) (init := init) (pe := pe) (bx := bxFin) (t := tFin)
        hb halign hlim hnb hthl hranks hcells j hjLt
    obtain ⟨hld, hst, hmemEq⟩ := hprev j (Nat.le_refl j) off hj
    rw [hidx] at hld hst hmemEq
    exact ⟨cs, u, hrun, hld, hst, hmemEq⟩
  have hdm : block_M * tailBx + M % block_M = M := Nat.div_add_mod M block_M
  have hMlt : M < backingExtent M block_M := by
    have hremLt : M % block_M < block_M := Nat.mod_lt M hb
    unfold backingExtent
    rw [hgrid, Nat.add_mul, Nat.one_mul, Nat.mul_comm tailBx block_M]; omega
  have hMoff : M - tailBx * block_M = M % block_M := by
    rw [Nat.mul_comm tailBx block_M]; omega
  obtain ⟨csM, uM, hrunM, hldM, hstM, hmemM⟩ := hall M (Nat.le_refl M) hMlt
  rw [hMoff] at hldM hstM
  refine ⟨hall, csM, uM, hrunM, hldM, hstM, hmemM, fun hne => ?_⟩
  rw [hmemM]
  exact hne.symm

/-! ## 5. Exact divisibility contrast (`pin_launch_no_oob_iff_mod_eq_zero`) -/

/-- **Headline contrast theorem (exact divisibility biconditional)**:
For arbitrary `0 < block_M` and `M : Nat`, NO launched CTA touches any index `≥ M` IF AND ONLY IF
`M % block_M = 0` (equivalently, `pinOobIndices M block_M = [] ↔ M % block_M = 0`). -/
theorem pin_launch_no_oob_iff_mod_eq_zero (M block_M : Nat) (hb : 0 < block_M) :
    ((∀ i, pinTouched M block_M i → i < M) ↔ M % block_M = 0) ∧
    (pinOobIndices M block_M = [] ↔ M % block_M = 0) := by
  have h1 : (∀ i, pinTouched M block_M i → i < M) ↔ M % block_M = 0 := by
    constructor
    · intro hno
      by_contra hmod
      have hMtouch := (pin_tail_cta_touches_oob_indices M block_M hb hmod).2.2.2.2.2.2.1
      have hlt := hno M ⟨M / block_M, hMtouch⟩
      omega
    · intro hmod i hi
      rcases hi with ⟨bx, hbx, _, off, hoff, rfl⟩
      simp only [cpBlockCopyLen] at hoff
      rw [pinGrid_eq_div_of_mod_zero hb hmod] at hbx
      have hdm := Nat.div_add_mod M block_M
      have h1 : (bx + 1) * block_M ≤ (M / block_M) * block_M := Nat.mul_le_mul_right block_M hbx
      unfold blockIndex
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (M / block_M) block_M] at h1
      omega
  have h2 : pinOobIndices M block_M = [] ↔ M % block_M = 0 := by
    constructor
    · intro hnil
      by_contra hmod
      have hlen := (pin_tail_cta_touches_oob_indices M block_M hb hmod).2.2.2.2.2.2.2.2.2.1
      have hpos := (pin_tail_cta_touches_oob_indices M block_M hb hmod).2.2.2.2.2.2.2.2.2.2.1
      rw [hnil] at hlen
      simp only [List.length_nil] at hlen
      omega
    · intro hmod
      unfold pinOobIndices pinAllTouchedList
      apply flatMap_filter_empty_of_lt
      intro bx hbx i hi
      split at hi
      · rw [List.mem_map] at hi
        rcases hi with ⟨off, hoff, rfl⟩
        rw [List.mem_range] at hoff
        simp only [cpBlockCopyLen] at hoff
        have hlt := h1.mpr hmod (blockIndex block_M bx off)
          ⟨bx, hbx, (startIndexGuard_true_of_lt_pinGrid hb hbx).2, off, hoff, rfl⟩
        exact hlt
      · cases hi
  exact ⟨h1, h2⟩

/-! ## 6. Concrete probes -/

/-- **Concrete probe 1 (`block_M = 4, M = 5, threads = 1`)**:
- `pinGrid 5 4 = 2`, `tailBx = 1`, `backingExtent 5 4 = 8`, `startIndexGuard 5 4 1 = Bool.true`.
- `pinOobIndices 5 4 = [5, 6, 7]` (exact 3 out-of-bounds elements `5 = M, 6, 7` on each tensor).
- Genuine S4 `Dist.Run` of `p2pPinTailLaunch 5 4 1 Examples.writes genWitnessInit` where tail CTA
  `bx = 1` on rank `0` runs all 4 elements `[4, 5, 6, 7]`, records concrete S4 remote loads and
  local stores for `5, 6, 7` in `u.history`, and overwrites post-state memory `dst[5] = 205`,
  `dst[6] = 206`, `dst[7] = 207` (all outside `[0, 5)` and all differing from initial `0`). -/
theorem probe_candidate_block4_M5 :
    let L := p2pPinTailLaunch 5 4 1 Examples.writes genWitnessInit
    let r0 : Fin 2 := ⟨0, by decide⟩
    let ag := p2pThreadAgent r0 1 0
    pinGrid 5 4 = 2 ∧
    backingExtent 5 4 = 8 ∧
    startIndexGuard 5 4 1 = Bool.true ∧
    pinOobIndices 5 4 = [5, 6, 7] ∧
    pinCtaTouched 5 4 1 4 ∧
    pinCtaTouched 5 4 1 5 ∧
    pinCtaTouched 5 4 1 6 ∧
    pinCtaTouched 5 4 1 7 ∧
    ∃ sched u, Run L (L.initial genWitnessInit) sched u ∧
      .issued ag ⟨ag, .access .load (srcAddr (peer r0) 5) .plain, .noValue⟩ ∈ u.history ∧
      .issued ag ⟨ag, .access .store (dstAddr r0 5) .plain, .store (.of .int 205)⟩ ∈ u.history ∧
      .issued ag ⟨ag, .access .store (dstAddr r0 6) .plain, .store (.of .int 206)⟩ ∈ u.history ∧
      .issued ag ⟨ag, .access .store (dstAddr r0 7) .plain, .store (.of .int 207)⟩ ∈ u.history ∧
      u.mem.cell (dstAddr r0 5) = .of .int 205 ∧
      u.mem.cell (dstAddr r0 6) = .of .int 206 ∧
      u.mem.cell (dstAddr r0 7) = .of .int 207 ∧
      genWitnessInit.cell (dstAddr r0 5) = .of .int 0 := by
  intro L r0 ag
  have hgrid : pinGrid 5 4 = 2 := by decide
  have hback : backingExtent 5 4 = 8 := by decide
  have hguard : startIndexGuard 5 4 1 = Bool.true := by decide
  have hoob : pinOobIndices 5 4 = [5, 6, 7] := by decide
  have ht4 : pinCtaTouched 5 4 1 4 := ⟨by decide, hguard, 0, by decide, by decide⟩
  have ht5 : pinCtaTouched 5 4 1 5 := ⟨by decide, hguard, 1, by decide, by decide⟩
  have ht6 : pinCtaTouched 5 4 1 6 := ⟨by decide, hguard, 2, by decide, by decide⟩
  have ht7 : pinCtaTouched 5 4 1 7 := ⟨by decide, hguard, 3, by decide, by decide⟩
  let bx1 : Fin (pinGrid 5 4) := ⟨1, by decide⟩
  let t0 : Fin 1 := ⟨0, by decide⟩
  have hlen : (GetBlockCut.elems 1 4 4 t0.val).length = 4 := by decide
  obtain ⟨cs, u, hrun, _, _, _, hprev, _⟩ :=
    run_thread_pairs_up_to (numBlocks := pinGrid 5 4) (block_M := 4) (threads := 1)
      (w := Examples.writes) (init := genWitnessInit) (pe := r0) (bx := bx1) (t := t0)
      (by decide) (by decide) (by decide) (by decide) (by decide) rfl
      (fun off _ => ⟨_, rfl⟩) 3 (by omega)
  have he1 : (GetBlockCut.elems 1 4 4 t0.val)[1]? = some 1 := by decide
  have he2 : (GetBlockCut.elems 1 4 4 t0.val)[2]? = some 2 := by decide
  have he3 : (GetBlockCut.elems 1 4 4 t0.val)[3]? = some 3 := by decide
  obtain ⟨hld5, hst5, hm5⟩ := hprev 1 (by decide) 1 he1
  obtain ⟨_, hst6, hm6⟩ := hprev 2 (by decide) 2 he2
  obtain ⟨_, hst7, hm7⟩ := hprev 3 (by decide) 3 he3
  refine ⟨hgrid, hback, hguard, hoob, ht4, ht5, ht6, ht7, cs, u, hrun, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rfl⟩
  · simpa [ag, bx1, t0, blockIndex] using hld5
  · simpa [ag, bx1, t0, blockIndex, genWitnessInit, srcAddr, peer] using hst5
  · simpa [ag, bx1, t0, blockIndex, genWitnessInit, srcAddr, peer] using hst6
  · simpa [ag, bx1, t0, blockIndex, genWitnessInit, srcAddr, peer] using hst7
  · simpa [bx1, blockIndex, genWitnessInit, srcAddr, peer] using hm5
  · simpa [bx1, blockIndex, genWitnessInit, srcAddr, peer] using hm6
  · simpa [bx1, blockIndex, genWitnessInit, srcAddr, peer] using hm7

/-- **Concrete probe 2 (`block_M = 128, M = 129`, `threads = 32` and `threads = 128`)**:
- `pinGrid 129 128 = 2`, `tailBx = 1`, `backingExtent 129 128 = 256`,
  `startIndexGuard 129 128 1 = Bool.true` (`128 < 129`).
- Exact count of out-of-bounds elements touched on each tensor is `127` (`[129..255]`), with first
  out-of-bounds index `129 = M` (owned by thread `0` under both `threads = 32` and `threads = 128`)
  and last out-of-bounds index `255` (owned by thread `31` under both `threads = 32` and
  `threads = 128`).
- Genuine S4 `Dist.Run` of `p2pPinTailLaunch 129 128 32 Examples.writes genWitnessInit` (and
  `threads = 128`) records remote load `src[129]` and local store `dst[129]`, overwriting
  `dst[129]` to `329 ≠ 0`. -/
theorem probe_candidate_block128_M129 :
    let r0 : Fin 2 := ⟨0, by decide⟩
    pinGrid 129 128 = 2 ∧
    backingExtent 129 128 = 256 ∧
    startIndexGuard 129 128 1 = Bool.true ∧
    (pinOobIndices 129 128).length = 127 ∧
    pinCtaTouched 129 128 1 129 ∧
    pinCtaTouched 129 128 1 255 ∧
    pinThreadTouched 129 128 32 1 0 129 ∧
    pinThreadTouched 129 128 32 1 31 255 ∧
    pinThreadTouched 129 128 128 1 0 129 ∧
    pinThreadTouched 129 128 128 1 31 255 ∧
    (∃ sched u,
      Run (p2pPinTailLaunch 129 128 32 Examples.writes genWitnessInit)
        ((p2pPinTailLaunch 129 128 32 Examples.writes genWitnessInit).initial genWitnessInit)
        sched u ∧
      u.mem.cell (dstAddr r0 129) = .of .int 329 ∧
      u.mem.cell (dstAddr r0 129) ≠ genWitnessInit.cell (dstAddr r0 129)) ∧
    (∃ sched u,
      Run (p2pPinTailLaunch 129 128 128 Examples.writes genWitnessInit)
        ((p2pPinTailLaunch 129 128 128 Examples.writes genWitnessInit).initial genWitnessInit)
        sched u ∧
      u.mem.cell (dstAddr r0 129) = .of .int 329 ∧
      u.mem.cell (dstAddr r0 129) ≠ genWitnessInit.cell (dstAddr r0 129)) := by
  intro r0
  have hidx := pin_tail_cta_touches_oob_indices 129 128 (by decide) (by decide)
  have hth32 := pin_tail_cta_thread_touches_oob 129 128 32 (by decide) (by decide) (by decide) (by decide)
  have hth128 := pin_tail_cta_thread_touches_oob 129 128 128 (by decide) (by decide) (by decide) (by decide)
  have hrun32 := (pin_tail_launch_s4_run_overwrites_dst_M 129 128 32 r0 Examples.writes
    genWitnessInit (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) rfl (fun _ _ => ⟨_, rfl⟩)).2
  have hrun128 := (pin_tail_launch_s4_run_overwrites_dst_M 129 128 128 r0 Examples.writes
    genWitnessInit (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) rfl (fun _ _ => ⟨_, rfl⟩)).2
  have hne : genWitnessInit.cell (dstAddr r0 129) ≠ genWitnessInit.cell (srcAddr (peer r0) 129) := by
    intro h
    have := congrArg (·.readAs .int) h
    simp [r0, genWitnessInit, dstAddr, srcAddr, peer, MemCell.readAs, MemCell.of] at this
  obtain ⟨cs32, u32, r32, _, _, hm32, hne32⟩ := hrun32
  obtain ⟨cs128, u128, r128, _, _, hm128, hne128⟩ := hrun128
  refine ⟨by decide, by decide, by decide, hidx.2.2.2.2.2.2.2.2.2.1,
    hidx.2.2.2.2.2.2.1, hidx.2.2.2.2.2.2.2.1,
    hth32.2, (hth32.1 255 (by decide) (by decide)).2.2.2.2.1,
    hth128.2, (hth128.1 255 (by decide) (by decide)).2.2.2.2.1,
    ⟨cs32, u32, r32, by simpa [genWitnessInit, srcAddr, peer] using hm32, hne32 hne⟩,
    ⟨cs128, u128, r128, by simpa [genWitnessInit, srcAddr, peer] using hm128, hne128 hne⟩⟩

/-- **Concrete probe 3 (positive divisible contrast `block_M = 4, M = 8`)**:
When `M % block_M = 0`, `pinGrid 8 4 = 2`, `backingExtent 8 4 = 8`, `pinOobIndices 8 4 = []`, and
zero indices `≥ 8` are touched by any launched CTA. -/
theorem probe_candidate_divisible_block4_M8 :
    pinGrid 8 4 = 2 ∧
    backingExtent 8 4 = 8 ∧
    pinOobIndices 8 4 = [] ∧
    (∀ i, pinTouched 8 4 i → i < 8) := by
  have hdiv := pin_launch_no_oob_iff_mod_eq_zero 8 4 (by decide)
  exact ⟨by decide, by decide, hdiv.2.mpr rfl, hdiv.1.mpr rfl⟩

/-! ## 7. Axiom and trust-assumption audits -/

#axiomsClean pinGrid_eq_div_add_one
#axiomsClean pinGrid_eq_div_of_mod_zero
#axiomsClean le_backingExtent
#axiomsClean startIndexGuard_true_of_lt_pinGrid
#axiomsClean p2pPinTailLaunch_args_valid
#axiomsClean p2pPinTailLaunch_footprints
#axiomsClean pin_tail_cta_touches_oob_indices
#axiomsClean pin_tail_cta_thread_touches_oob
#axiomsClean pin_tail_launch_emits_oob_events
#axiomsClean pin_tail_launch_s4_run_overwrites_dst_M
#axiomsClean pin_launch_no_oob_iff_mod_eq_zero
#axiomsClean probe_candidate_block4_M5
#axiomsClean probe_candidate_block128_M129
#axiomsClean probe_candidate_divisible_block4_M8

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.p2pPinTailLaunch_footprints:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.p2pPinTailLaunch_footprints

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_cta_touches_oob_indices:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_cta_touches_oob_indices

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_cta_thread_touches_oob:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_cta_thread_touches_oob

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_launch_emits_oob_events:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_launch_emits_oob_events

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_launch_s4_run_overwrites_dst_M:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_tail_launch_s4_run_overwrites_dst_M

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_launch_no_oob_iff_mod_eq_zero:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.pin_launch_no_oob_iff_mod_eq_zero

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.probe_candidate_block4_M5:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.probe_candidate_block4_M5

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.probe_candidate_block128_M129:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.probe_candidate_block128_M129

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.TailCtaCandidate.probe_candidate_divisible_block4_M8:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.TailCtaCandidate.probe_candidate_divisible_block4_M8

end VeriTile.Bench.TileScaleP2P.TailCtaCandidate
