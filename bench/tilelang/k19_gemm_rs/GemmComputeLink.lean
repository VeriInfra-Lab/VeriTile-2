import bench.tilelang.k19_gemm_rs.GeneratedSyncLink
import VeriTile.TileLang.Scale.TileOriginCopy
import VeriTile.TileLang.Scale.LocalNormalCopy
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2596 (K19 statements `[12..15]`): contiguous verbatim GEMM compute execution, additive CTA
tile-origin `T.copy` link, and exact fail-closed blockers on
`bench/tilelang/k19_gemm_rs/References.lean` (`gemm_kernel.main`, `gemm_rs_producer.py:45-51`).

## Explicit inventory of hand-written parts

This module is independent of `swizzle_2d` (`[8]`). The frames and launch arguments below include
the following explicit hand-written parts:
- **Factory bindings (`k19Bindings`, `k19SmallBindings`):** hand-supplied concrete factory
  arguments (`M = 512, N = 256, K = 128, num_local_rank = 2, block_M = 128, block_N = 128,
  block_K = 32, threads = 128` for K19 test shapes; `M = 4, N = 4, K = 8, num_local_rank = 2,
  block_M = 2, block_N = 2, block_K = 2, threads = 128` for the concrete zero-binder witness),
  both preserving default `persistent = False`, `dtype = T.float16`, `accum_dtype = T.float32`.
- **Hand-supplied tile coordinates (`pid_m`, `pid_n`):** passed directly into the CTA and
  per-thread frames (standing in for `[8]` `swizzle_2d` and `[9..10]` cyclic rank offset).
- **Hand-built buffer frames (`k19GemmFrame`, `k19ThreadGemmFrame`):** bind global `A`, `B`, `C`
  (`.fp16`), CTA-shared `A_shared`, `B_shared`, `C_shared` (`.fp16`), CTA fragment `C_local`
  (`.fp32`), and `.nat` (`T.uint32`) `counter_signal_buf`, `scatter_signal_buf` (plus thread-local
  `val` in the per-thread and seam frames).
- **Thread fill plan (`k19Plan := fun _ => (0, 128, 1)`):** hand-supplied fill plan for per-thread
  refusal checks (`Ops.threadLibraryAt`, `LocalNormalCopy.threadLibraryWithLocalNormalCopy`). It
  does not affect the result, because the `.fragment` fill (`T.clear(C_local)`) is refused by
  buffer scope (`Ops.fillPartitionFragmentRefusal`) without consulting `k19Plan`.

## Scope, exact first blockers, and additive coverage on contiguous `[12..15]`

1. **Exact verbatim AST extraction (`k19_gemm_compute_extracted`):**
   Extracts contiguous `[12..15]` directly from `References.program.bind k19Bindings`
   (`k19GemmCompute`) and `References.program.bind k19SmallBindings` (`k19SmallGemmCompute`):
   - `[12]`: `T.clear(C_local)`
   - `[13]`: `for k in T.Pipelined(T.ceildiv(K // num_local_rank, block_K), num_stages=3):`
     - `[13][0]`: `T.copy(A[pid_m * block_M, k * block_K], A_shared)`
     - `[13][1]`: `T.copy(B[k * block_K, pid_n * block_N], B_shared)`
     - `[13][2]`: `T.gemm(A_shared, B_shared, C_local)`
   - `[14]`: `T.copy(C_local, C_shared)`
   - `[15]`: `T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])`
   and proves zero communication sites (`Cursor.site`) inside `[12..15]`.
2. **Per-thread granularity (`Ops.threadLibraryAt` and `LocalNormalCopy.threadLibraryWithLocalNormalCopy`)
   — exact first real blocker (`k19_thread_contiguous_first_blocker_and_refusals`):**
   - Contiguous `[12..15]` fails at **`[12]` `T.clear(C_local)`** with
     `.error Ops.fillPartitionFragmentRefusal` (F10, DL-131): at the pin
     (`src/backend/common/op/fill.h:25-46`, `src/op/fill.cc:159-176`), `Fill::Lower` on
     `local.fragment` partitions by `par_op->GetLoopLayout()` from `LayoutInference` (MMA
     accumulator layout), which the per-thread model does not state.
   - Skipping `[12]`, contiguous `[13..15]` fails at `[13][0]` `T.copy(A[...], A_shared)` with
     `.error Ops.threadCopyRefusal` (DL-131: TMA / `cp.async` / SIMT selection at
     `src/cuda/op/copy_analysis.cc:618-760`), and contiguous `[14..15]` and `[15]` likewise fail
     with `.error Ops.threadCopyRefusal`.
   - Running `TileOriginCopy.ctaLibraryWithTileOriginCopy` on a `.thread` worker fails closed on
     `[13][0]` with `.error TileOriginCopy.ctaOnlyTileOriginRefusal`, keeping DL-131 / DL-133
     intact.
3. **Existing CTA `Ops.libraryAt .tileScale` — exact first real blocker
   (`k19_cta_existing_library_first_blocker`):**
   - At CTA granularity (`.cta (prodCta r ctaIdx)`), `[12]` `T.clear(C_local)` succeeds via
     `Ops.clearContract`, and contiguous `[12..15]` fails at **`[13][0]`
     `T.copy(A[pid_m * block_M, k * block_K], A_shared)`** with
     `.error "tile contract precondition failed"`, because existing `Ops.copySide .tileScale`
     does not expand point-origin tile copies (only `mode == .tileLang` does).
4. **Additive CTA `TileOriginCopy.ctaLibraryWithTileOriginCopy` — parametric & test-shapes
   contiguous execution of `[12..15]` (`k19_cta_gemm_compute_symbolic`,
   `k19_full_scale_cta_gemm_compute`):**
   - Proves symbolically for arbitrary tile dimensions `(M, N, K, numLocalRank, blockM, blockN,
     blockK)` (with `K_local = K / numLocalRank = kTiles * blockK`), arbitrary `r, ctaIdx, pidM,
     pidN`, arbitrary `RoundingModel R`, and arbitrary `DistState σ`, that contiguous verbatim
     `[12..15]` succeeds through `Exec.stmtsFx` and `Cursor.after`, writes the exact two-stage
     rounded GEMM tile into `C[pidM * blockM + m, pidN * blockN + n]`, preserves every cell
     outside `{A_shared, B_shared, C_local, C_shared}` and the target `C` tile (including all
     other `C` tiles, `A`, `B`, `counter_signal_buf`, and `scatter_signal_buf`), and satisfies
     `Segment.FootprintSound` with zero open `Expr.Scoped` premises.
   - Instantiates directly to test-shapes verbatim K19 `k19GemmCompute` (`512 x 256 x 128`,
     `block_M = 128, block_N = 128, block_K = 32`, `kTiles = 2`) extracted from
     `References.program.bind k19Bindings`.
5. **Concrete zero-binder witness & exact CTA-to-sync-tail seam blocker
   (`k19_small_concrete_gemm_witness`, `k19_cta_sync_tail_seam_blocker`):**
   - Runs verbatim `k19SmallGemmCompute` (`4 x 4 x 8`, `num_local_rank = 2`, `block_M = 2`,
     `block_N = 2`, `block_K = 2`, `kTiles = 2`) on concrete matrices across both K-tiles and
     verifies exact numeric entries in `C` plus untouched sentinel cells.
   - Proves that extending CTA execution into K19's post-GEMM sync tail `[16..19]` fails closed
     at `[19][5]` `val[0] = T.atom_add(...)` (`LocalWord.writeback` / `Cursor.resolveCutWithUint32GuardAndStore`
     requires a thread-private `.local` cell and `.thread` agent), naming the exact seam between
     CTA-cooperative `[12..15]` and per-thread `[16..19]`. -/

namespace VeriTile.Bench.TileScaleK19GemmRS.GemmComputeLink

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.TileOriginCopy
open VeriTile.Bench.TileScaleK19GemmRS VeriTile.Bench.TileScaleK19GemmRS.Proofs
open VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel BlockState)

/-! ## Section 1: Exact Verbatim AST Extraction of `[12..15]` from `References.program` -/

/-- Test-shapes K19 factory bindings (`M = 512, N = 256, K = 128, num_local_rank = 2,
block_M = 128, block_N = 128, block_K = 32, threads = 128`), retaining default
`persistent = False`, `dtype = T.float16`, and `accum_dtype = T.float32`. -/
def k19Bindings : Bindings :=
  [(`M, .integer 512),
   (`N, .integer 256),
   (`K, .integer 128),
   (`num_local_rank, .integer 2),
   (`block_M, .integer 128),
   (`block_N, .integer 128),
   (`block_K, .integer 32),
   (`threads, .integer 128)]

/-- Small-tile K19 factory bindings (`M = 4, N = 4, K = 8, num_local_rank = 2,
block_M = 2, block_N = 2, block_K = 2, threads = 128`, giving `kTiles = (8 // 2) / 2 = 2`)
for the concrete zero-binder witness. -/
def k19SmallBindings : Bindings :=
  [(`M, .integer 4),
   (`N, .integer 4),
   (`K, .integer 8),
   (`num_local_rank, .integer 2),
   (`block_M, .integer 2),
   (`block_N, .integer 2),
   (`block_K, .integer 2),
   (`threads, .integer 128)]

/-- Bound test-shapes K19 `Program`. -/
def k19BoundProg : Program :=
  match program.bind k19Bindings with
  | .ok p => p
  | .error _ => program

/-- Bound small-tile K19 `Program`. -/
def k19SmallBoundProg : Program :=
  match program.bind k19SmallBindings with
  | .ok p => p
  | .error _ => program

/-- Bound 20-statement kernel body of `k19BoundProg`. -/
def k19BoundBody : List Statement :=
  (extractMainKernelBody k19BoundProg).getD []

/-- Bound 20-statement kernel body of `k19SmallBoundProg`. -/
def k19SmallBoundBody : List Statement :=
  (extractMainKernelBody k19SmallBoundProg).getD []

/-- Contiguous verbatim statements `[12..15]` extracted directly from `k19BoundProg`. -/
def k19GemmCompute : List Statement := (k19BoundBody.drop 12).take 4

/-- Contiguous verbatim statements `[12..15]` extracted directly from `k19SmallBoundProg`. -/
def k19SmallGemmCompute : List Statement := (k19SmallBoundBody.drop 12).take 4

/-- Parametric expected syntactic shape of verbatim K19 statements `[12..15]` after binding
`(K, numLocalRank, blockM, blockN, blockK)`. -/
def k19GemmComputeShape (K numLocalRank blockM blockN blockK : Nat) : List Statement :=
  [.invoke `T.clear [.pos (.ident `C_local)],
   .loop [`k] `T.Pipelined
     [.pos (.call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                              .pos (.integer blockK)]),
      .keyword `num_stages (.integer 3)]
     [.invoke `T.copy
        [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                          .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
         .pos (.ident `A_shared)],
      .invoke `T.copy
        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
         .pos (.ident `B_shared)],
      .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]],
   .invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)],
   .invoke `T.copy
     [.pos (.ident `C_shared),
      .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                       .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])]]

/-- Exact verbatim AST extraction theorem: both test-shapes `k19GemmCompute` and small-tile
`k19SmallGemmCompute` match `k19GemmComputeShape` by `rfl` and contain zero communication sites. -/
theorem k19_gemm_compute_extracted :
    program.bind k19Bindings = .ok k19BoundProg ∧
    program.bind k19SmallBindings = .ok k19SmallBoundProg ∧
    k19GemmCompute = k19GemmComputeShape 128 2 128 128 32 ∧
    k19SmallGemmCompute = k19GemmComputeShape 8 2 2 2 2 ∧
    Macro.anyNestedList (Cursor.site k19Signals) k19GemmCompute = Bool.false ∧
    Macro.anyNestedList (Cursor.site k19Signals) k19SmallGemmCompute = Bool.false :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## Section 2: Parametric Buffers, Frames, and Workers for K19 `[12..15]` -/

/-- CTA-level worker on rank `r`, CTA `prodCta r ctaIdx`, in `.tileScale` mode with
`Ops.supportConservative` and rounding model `R`. -/
def k19CtaWorker (r : Rank) (ctaIdx : Nat) (R : RoundingModel) : Worker :=
  ⟨{ mode := .tileScale
     rounding := R
     support := Ops.supportConservative
     allocs := []
     cta := prodCta r ctaIdx },
   none⟩

/-- Per-thread worker on rank `r`, CTA `prodCta r ctaIdx`, warp `g`, thread `t`, in `.tileScale`
mode with `Ops.supportConservative` and rounding model `R`. -/
def k19ThreadWorker (r : Rank) (ctaIdx g t : Nat) (R : RoundingModel) : Worker :=
  { k19CtaWorker r ctaIdx R with thread := some (g, t) }

/-- Global `A` region `[M, kLocal]` (`.fp16`) on rank `r`. -/
def regA (r : Rank) (M kLocal : Nat) : Expr.Region :=
  ⟨⟨.global r, ⟨"A"⟩, 0⟩, Expr.denseAxes [M, kLocal], .fp16, Bool.false⟩

/-- Global `B` region `[kLocal, N]` (`.fp16`) on rank `r`. -/
def regB (r : Rank) (kLocal N : Nat) : Expr.Region :=
  ⟨⟨.global r, ⟨"B"⟩, 0⟩, Expr.denseAxes [kLocal, N], .fp16, Bool.false⟩

/-- Global `C` region `[M, N]` (`.fp16`) on rank `r`. -/
def regC (r : Rank) (M N : Nat) : Expr.Region :=
  ⟨⟨.global r, ⟨"C"⟩, 0⟩, Expr.denseAxes [M, N], .fp16, Bool.false⟩

/-- Shared `A_shared` region `[blockM, blockK]` (`.fp16`) on `prodCta r ctaIdx`. -/
def regAShared (r : Rank) (ctaIdx blockM blockK : Nat) : Expr.Region :=
  ⟨⟨.shared (prodCta r ctaIdx), ⟨"A_shared"⟩, 0⟩, Expr.denseAxes [blockM, blockK], .fp16, Bool.false⟩

/-- Shared `B_shared` region `[blockK, blockN]` (`.fp16`) on `prodCta r ctaIdx`. -/
def regBShared (r : Rank) (ctaIdx blockK blockN : Nat) : Expr.Region :=
  ⟨⟨.shared (prodCta r ctaIdx), ⟨"B_shared"⟩, 0⟩, Expr.denseAxes [blockK, blockN], .fp16, Bool.false⟩

/-- Shared `C_shared` region `[blockM, blockN]` (`.fp16`) on `prodCta r ctaIdx`. -/
def regCShared (r : Rank) (ctaIdx blockM blockN : Nat) : Expr.Region :=
  ⟨⟨.shared (prodCta r ctaIdx), ⟨"C_shared"⟩, 0⟩, Expr.denseAxes [blockM, blockN], .fp16, Bool.false⟩

/-- Fragment `C_local` region `[blockM, blockN]` (`.fp32`) on `prodCta r ctaIdx`. -/
def regCLocal (r : Rank) (ctaIdx blockM blockN : Nat) : Expr.Region :=
  ⟨⟨.fragment (prodCta r ctaIdx), ⟨"C_local"⟩, 0⟩, Expr.denseAxes [blockM, blockN], .fp32, Bool.false⟩

/-- Hand-built lexical bindings entering K19 `[12..15]` for arbitrary rank `r`, CTA `ctaIdx`,
dimensions `(M, N, kLocal, numLocalRank, blockM, blockN, blockK)`, and hand-supplied tile
coordinates `(pidM, pidN)`. Includes `.nat` global `counter_signal_buf` and `scatter_signal_buf`
so frame preservation over signal buffers is stated directly. -/
def k19GemmNames (r : Rank) (ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN : Nat) :
    List (Name × Expr.Scalar) :=
  [(`A, .region (regA r M kLocal)),
   (`B, .region (regB r kLocal N)),
   (`C, .region (regC r M N)),
   (`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [numLocalRank], .nat, Bool.false⟩),
   (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [numLocalRank], .nat, Bool.false⟩),
   (`A_shared, .region (regAShared r ctaIdx blockM blockK)),
   (`B_shared, .region (regBShared r ctaIdx blockK blockN)),
   (`C_shared, .region (regCShared r ctaIdx blockM blockN)),
   (`C_local, .region (regCLocal r ctaIdx blockM blockN)),
   (`pid_m, .integer pidM),
   (`pid_n, .integer pidN)]

/-- Fixed names in the K19 `[12..15]` frame (`k` is NOT fixed, matching `T.Pipelined` binding). -/
def k19GemmFixed : List Name :=
  [`A, `B, `C, `counter_signal_buf, `scatter_signal_buf, `A_shared, `B_shared, `C_shared, `C_local]

/-- Initial frame entering K19 `[12..15]`. -/
noncomputable def k19GemmFrame (R : RoundingModel) (σ : DistState)
    (r : Rank) (ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN : Nat) :
    Expr.Frame :=
  ⟨σ, k19GemmNames r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN,
   k19GemmFixed, some (.real R)⟩

/-- Every buffer in `k19GemmNames` is visible to the CTA agent `.cta (prodCta r ctaIdx)`. -/
theorem k19GemmNames_scoped_cta (r : Rank) (ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN : Nat) :
    Expr.Scoped (.cta (prodCta r ctaIdx))
      (k19GemmNames r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN) := by
  intro n reg hm
  simp only [k19GemmNames, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq, reduceCtorEq, and_false, or_false] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
    ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  all_goals
    rw [ViewName.visible_iff_accessible]
    simp [regA, regB, regC, regAShared, regBShared, regCShared, regCLocal,
      counterAddr, scatterAddr, Accessible, Agent.within, Agent.cta?]

/-! ## Section 3: Exact Contiguous Per-Thread First Blocker & Existing CTA First Blocker -/

/-- Default fill plan for per-thread refusal checks (128 threads, vector width 1). -/
def k19Plan : Ops.FillPlan := fun _ => (0, 128, 1)

private theorem evalIndexInt_mul_const {names : List (Name × Expr.Scalar)} {v : Name} {val c : Nat}
    (hv : names.lookup v = some (.integer val)) :
    Ops.evalIndexInt names (.binary .mul (.ident v) (.integer c)) = .ok ((val : Int) * (c : Int)) := by
  simp [Ops.evalIndexInt, hv, bind, Except.bind]

/-- Contiguous per-thread refusal theorem on verbatim `k19GemmCompute` (for arbitrary rank `r`,
CTA `ctaIdx`, warp `g`, thread `t`, `pidM < 4`, `pidN < 2`, rounding `R`, and state `σ`):
1. Contiguous `[12..15]` under `Ops.threadLibraryAt` AND under
   `LocalNormalCopy.threadLibraryWithLocalNormalCopy` hits **exact first real blocker `[12]`
   `T.clear(C_local)`** -> `.error Ops.fillPartitionFragmentRefusal` (F10, DL-131).
2. Skipping `[12]`, contiguous `[13..15]` under `Ops.threadLibraryAt` hits `[13][0]`
   `T.copy(A[pid_m * 128, k * 32], A_shared)` -> `.error Ops.threadCopyRefusal` (DL-131).
3. Contiguous `[14..15]` (`T.copy(C_local, C_shared)`) and `[15]` (`T.copy(C_shared, C[...])`)
   under `Ops.threadLibraryAt` both return `.error Ops.threadCopyRefusal`.
4. Running `TileOriginCopy.ctaLibraryWithTileOriginCopy` on a `.thread` worker refuses `[13][0]`
   fail-closed with `.error ctaOnlyTileOriginRefusal`, preserving DL-131 / DL-133. -/
theorem k19_thread_contiguous_first_blocker_and_refusals
    (r : Rank) (ctaIdx g t pidM pidN : Nat) (hpm : pidM < 4) (hpn : pidN < 2)
    (R : RoundingModel) (σ : DistState) :
    let w := k19ThreadWorker r ctaIdx g t R
    let f := k19GemmFrame R σ r ctaIdx 512 256 64 2 128 128 32 pidM pidN
    let tLib := Ops.threadLibraryAt w.mode w.support w.rounding k19Plan
    let lnLib := LocalNormalCopy.threadLibraryWithLocalNormalCopy w.mode w.support w.rounding k19Plan
    let cLib := ctaLibraryWithTileOriginCopy w.mode w.support w.rounding
    (stmtsFx w k19GemmCompute tLib).run f = .error Ops.fillPartitionFragmentRefusal ∧
    (stmtsFx w k19GemmCompute lnLib).run f = .error Ops.fillPartitionFragmentRefusal ∧
    (stmtsFx w (k19GemmCompute.drop 1) tLib).run f = .error Ops.threadCopyRefusal ∧
    (stmtsFx w (k19GemmCompute.drop 2) tLib).run f = .error Ops.threadCopyRefusal ∧
    (stmtsFx w (k19GemmCompute.drop 3) tLib).run f = .error Ops.threadCopyRefusal ∧
    (stmtsFx w (k19GemmCompute.drop 1) cLib).run f = .error ctaOnlyTileOriginRefusal := by
  intro w f tLib lnLib cLib
  let clearCall : TileOpCall := ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩
  have htopClr : (Statement.invoke `T.clear [.pos (.ident `C_local)]).tileOpAt .tileScale =
      .ok clearCall := rfl
  let copyACall : TileOpCall :=
    ⟨`T.copy, [(`src, some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                                       .atIndex (.binary .mul (.ident `k) (.integer 32))])),
               (`dst, some (.ident `A_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htopA : (Statement.invoke `T.copy
      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `k) (.integer 32))]),
       .pos (.ident `A_shared)]).tileOpAt .tileScale = .ok copyACall := rfl
  let copy14Call : TileOpCall :=
    ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htop14 : (Statement.invoke `T.copy
      [.pos (.ident `C_local), .pos (.ident `C_shared)]).tileOpAt .tileScale = .ok copy14Call := rfl
  let copy15Call : TileOpCall :=
    ⟨`T.copy, [(`src, some (.ident `C_shared)),
               (`dst, some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                                       .atIndex (.binary .mul (.ident `pid_n) (.integer 128))])),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htop15 : (Statement.invoke `T.copy
      [.pos (.ident `C_shared),
       .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer 128))])]).tileOpAt .tileScale =
      .ok copy15Call := rfl
  have h12t : (stmtFx w (.invoke `T.clear [.pos (.ident `C_local)]) tLib).run f =
      .error Ops.fillPartitionFragmentRefusal := by
    simp only [stmtFx, invokeFx, contractFor, w, k19ThreadWorker, k19CtaWorker, htopClr, tLib,
      Ops.threadLibraryAt, Worker.agent, f, k19GemmFrame, k19GemmNames,
      bind, Except.bind]
    rfl
  have h12ln : (stmtFx w (.invoke `T.clear [.pos (.ident `C_local)]) lnLib).run f =
      .error Ops.fillPartitionFragmentRefusal := by
    simpa [lnLib, LocalNormalCopy.threadLibraryWithLocalNormalCopy] using h12t
  let pipeLoopBody : List Statement :=
    [.invoke `T.copy
        [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                          .atIndex (.binary .mul (.ident `k) (.integer 32))]),
         .pos (.ident `A_shared)],
      .invoke `T.copy
        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer 32)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer 128))]),
         .pos (.ident `B_shared)],
      .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]]
  let pipeStmt : Statement :=
    .loop [`k] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                               .pos (.integer 32)]),
       .keyword `num_stages (.integer 3)]
      pipeLoopBody
  have hlp : Exec.loopPlan f
      ⟨.pipelined (.integer 3),
       [⟨`k, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                           .pos (.integer 32)],
         .integer 1⟩],
       pipeLoopBody⟩ =
      .ok ([[(`k, .integer 0)], [(`k, .integer 1)]]) := by
    have h := loopPlan_pipelined_ceildiv_div f `k pipeLoopBody
      (K := 128) (numLocalRank := 2) (blockK := 32) (stages := 3)
      rfl (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    simpa using h
  have hf0A : Ops.copySide .tileScale
      ((`k, Expr.Scalar.integer 0) :: f.names)
      (some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `k) (.integer 32))]))
      (some (.ident `A_shared)) =
      .ok ⟨⟨.global r, ⟨"A"⟩, pidM * 128 * 64⟩, [], .fp16, Bool.false⟩ := by
    have hsel := select_point2_dense ⟨.global r, ⟨"A"⟩, 0⟩ 512 64 (pidM * 128) 0 .fp16 Bool.false
      (by omega) (by omega)
    have hr : Ops.evalIndexInt ((`k, Expr.Scalar.integer 0) :: f.names)
        (.binary .mul (.ident `pid_m) (.integer 128)) = .ok ((pidM * 128 : Nat) : Int) := by
      have := evalIndexInt_mul_const (names := (`k, Expr.Scalar.integer 0) :: f.names)
        (v := `pid_m) (val := pidM) (c := 128) rfl
      simpa [Nat.cast_mul] using this
    have hc : Ops.evalIndexInt ((`k, Expr.Scalar.integer 0) :: f.names)
        (.binary .mul (.ident `k) (.integer 32)) = .ok ((0 : Nat) : Int) := by
      have := evalIndexInt_mul_const (names := (`k, Expr.Scalar.integer 0) :: f.names)
        (v := `k) (val := 0) (c := 32) rfl
      simpa using this
    have hpt := copySide_tileScale_point2_ok (bufName := `A) (buf := regA r 512 64)
      (rExpr := .binary .mul (.ident `pid_m) (.integer 128))
      (cExpr := .binary .mul (.ident `k) (.integer 32))
      (i0 := ((pidM * 128 : Nat) : Int)) (i1 := ((0 : Nat) : Int))
      rfl hr hc hsel (some (.ident `A_shared))
    simpa [Nat.zero_add, Nat.add_zero] using hpt
  have hf0AS : Ops.copySide .tileScale
      ((`k, Expr.Scalar.integer 0) :: f.names)
      (some (.ident `A_shared))
      (some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `k) (.integer 32))])) =
      .ok (regAShared r ctaIdx 128 32) :=
    copySide_ident_ok .tileScale rfl _
  have h13t : (stmtFx w pipeStmt tLib).run f = .error Ops.threadCopyRefusal := by
    have hlf : pipeStmt.loopForm = .ok ⟨.pipelined (.integer 3),
       [⟨`k, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                           .pos (.integer 32)],
         .integer 1⟩], pipeLoopBody⟩ := rfl
    have hpe1 : copyACall.operand? `src =
        some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                         .atIndex (.binary .mul (.ident `k) (.integer 32))]) := rfl
    have hpe2 : copyACall.operand? `dst = some (.ident `A_shared) := rfl
    have htb : Ops.threadCopyBuilder k19Plan .tileScale R (.thread (prodCta r ctaIdx) g t)
        ((`k, Expr.Scalar.integer 0) :: f.names) copyACall = .error Ops.threadCopyRefusal := by
      unfold Ops.threadCopyBuilder
      dsimp only
      rw [hpe1, hpe2, hf0A, hf0AS]
      rfl
    have hcA : copyACall.contract = `T.copy := rfl
    simp only [stmtFx, pipeStmt, hlf, Fx.cond, hlp, bind, Except.bind, Fx.iter, Fx.seq, Fx.scope,
      Exec.iteration, List.singleton_append, pipeLoopBody, stmtsFx, invokeFx, contractFor, w,
      k19ThreadWorker, k19CtaWorker, htopA, tLib, Ops.threadLibraryAt, Worker.agent, hcA, htb]
  have h13c : (stmtFx w pipeStmt cLib).run f = .error ctaOnlyTileOriginRefusal := by
    have hlf : pipeStmt.loopForm = .ok ⟨.pipelined (.integer 3),
       [⟨`k, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                           .pos (.integer 32)],
         .integer 1⟩], pipeLoopBody⟩ := rfl
    have hcA : copyACall.contract = `T.copy := rfl
    simp only [stmtFx, pipeStmt, hlf, Fx.cond, hlp, bind, Except.bind, Fx.iter, Fx.seq, Fx.scope,
      Exec.iteration, pipeLoopBody, stmtsFx, invokeFx, contractFor, w,
      k19ThreadWorker, k19CtaWorker, htopA, cLib, ctaLibraryWithTileOriginCopy,
      ctaTileOriginCopyBuilder, Worker.agent, hcA]
  have h14t : (stmtFx w (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) tLib).run f =
      .error Ops.threadCopyRefusal := by
    have hs1 : Ops.copySide .tileScale f.names (some (.ident `C_local)) (some (.ident `C_shared)) =
        .ok (regCLocal r ctaIdx 128 128) := copySide_ident_ok .tileScale rfl _
    have hs2 : Ops.copySide .tileScale f.names (some (.ident `C_shared)) (some (.ident `C_local)) =
        .ok (regCShared r ctaIdx 128 128) := copySide_ident_ok .tileScale rfl _
    have h14 : Ops.threadCopyBuilder k19Plan .tileScale R (.thread (prodCta r ctaIdx) g t)
        f.names copy14Call = .error Ops.threadCopyRefusal := by
      have ho1 : copy14Call.operand? `src = some (.ident `C_local) := rfl
      have ho2 : copy14Call.operand? `dst = some (.ident `C_shared) := rfl
      unfold Ops.threadCopyBuilder
      dsimp only
      rw [ho1, ho2, hs1, hs2]
      rfl
    have hc14 : copy14Call.contract = `T.copy := rfl
    simp only [stmtFx, invokeFx, contractFor, w, k19ThreadWorker, k19CtaWorker, htop14, tLib,
      Ops.threadLibraryAt, Worker.agent, bind, Except.bind, hc14, h14]
  have h15t : (stmtFx w
      (.invoke `T.copy
        [.pos (.ident `C_shared),
         .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer 128))])])
      tLib).run f = .error Ops.threadCopyRefusal := by
    have hs1 : Ops.copySide .tileScale f.names (some (.ident `C_shared))
        (some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer 128))])) =
        .ok (regCShared r ctaIdx 128 128) := copySide_ident_ok .tileScale rfl _
    have hselC := select_point2_dense ⟨.global r, ⟨"C"⟩, 0⟩ 512 256 (pidM * 128) (pidN * 128)
      .fp16 Bool.false (by omega) (by omega)
    have hrC : Ops.evalIndexInt f.names (.binary .mul (.ident `pid_m) (.integer 128)) =
        .ok ((pidM * 128 : Nat) : Int) := by
      have := evalIndexInt_mul_const (names := f.names) (v := `pid_m) (val := pidM) (c := 128) rfl
      simpa [Nat.cast_mul] using this
    have hcC : Ops.evalIndexInt f.names (.binary .mul (.ident `pid_n) (.integer 128)) =
        .ok ((pidN * 128 : Nat) : Int) := by
      have := evalIndexInt_mul_const (names := f.names) (v := `pid_n) (val := pidN) (c := 128) rfl
      simpa [Nat.cast_mul] using this
    have hs2 := copySide_tileScale_point2_ok (bufName := `C) (buf := regC r 512 256)
      (rExpr := .binary .mul (.ident `pid_m) (.integer 128))
      (cExpr := .binary .mul (.ident `pid_n) (.integer 128))
      (i0 := ((pidM * 128 : Nat) : Int)) (i1 := ((pidN * 128 : Nat) : Int))
      rfl hrC hcC hselC (some (.ident `C_shared))
    have h15 : Ops.threadCopyBuilder k19Plan .tileScale R (.thread (prodCta r ctaIdx) g t)
        f.names copy15Call = .error Ops.threadCopyRefusal := by
      have ho1 : copy15Call.operand? `src = some (.ident `C_shared) := rfl
      have ho2 : copy15Call.operand? `dst =
          some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                           .atIndex (.binary .mul (.ident `pid_n) (.integer 128))]) := rfl
      unfold Ops.threadCopyBuilder
      dsimp only
      rw [ho1, ho2, hs1, hs2]
      rfl
    have hc15 : copy15Call.contract = `T.copy := rfl
    simp only [stmtFx, invokeFx, contractFor, w, k19ThreadWorker, k19CtaWorker, htop15, tLib,
      Ops.threadLibraryAt, Worker.agent, bind, Except.bind, hc15, h15]
  have hk19 : k19GemmCompute = k19GemmComputeShape 128 2 128 128 32 :=
    k19_gemm_compute_extracted.2.2.1
  rw [hk19]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [k19GemmComputeShape, stmtsFx, Fx.seq, h12t, bind, Except.bind]
  · simp [k19GemmComputeShape, stmtsFx, Fx.seq, h12ln, bind, Except.bind]
  · simp only [k19GemmComputeShape, List.drop_succ_cons, List.drop_zero, stmtsFx, Fx.seq,
      bind, Except.bind]
    rw [show stmtFx w _ tLib = stmtFx w pipeStmt tLib from rfl, h13t]
  · simp [k19GemmComputeShape, stmtsFx, Fx.seq, h14t, bind, Except.bind]
  · simp [k19GemmComputeShape, stmtsFx, Fx.seq, h15t, bind, Except.bind]
  · simp only [k19GemmComputeShape, List.drop_succ_cons, List.drop_zero, stmtsFx, Fx.seq,
      bind, Except.bind]
    rw [show stmtFx w _ cLib = stmtFx w pipeStmt cLib from rfl, h13c]

/-- Existing CTA `Ops.libraryAt .tileScale` first real blocker on contiguous verbatim
`k19GemmCompute`: `[12]` `T.clear(C_local)` succeeds at CTA level, and `[13][0]`
`T.copy(A[pid_m * 128, k * 32], A_shared)` fails with `"tile contract precondition failed"`
because `Ops.copySide .tileScale` does not expand point-origin tile copies. -/
theorem k19_cta_existing_library_first_blocker
    (r : Rank) (ctaIdx pidM pidN : Nat) (hpm : pidM < 4)
    (R : RoundingModel) (σ : DistState) :
    let w := k19CtaWorker r ctaIdx R
    let f := k19GemmFrame R σ r ctaIdx 512 256 64 2 128 128 32 pidM pidN
    let origLib := Ops.libraryAt w.mode w.support w.rounding
    (∃ f1, (stmtFx w (.invoke `T.clear [.pos (.ident `C_local)]) origLib).run f = .ok f1) ∧
    (stmtsFx w k19GemmCompute origLib).run f = .error "tile contract precondition failed" := by
  intro w f origLib
  let clearCall : TileOpCall := ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩
  have htopClr : (Statement.invoke `T.clear [.pos (.ident `C_local)]).tileOpAt .tileScale =
      .ok clearCall := rfl
  let copyACall : TileOpCall :=
    ⟨`T.copy, [(`src, some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                                       .atIndex (.binary .mul (.ident `k) (.integer 32))])),
               (`dst, some (.ident `A_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htopA : (Statement.invoke `T.copy
      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `k) (.integer 32))]),
       .pos (.ident `A_shared)]).tileOpAt .tileScale = .ok copyACall := rfl
  have hclear_pre : Ops.FillOk (.cta (prodCta r ctaIdx)) (regCLocal r ctaIdx 128 128)
      (MemCell.of .fp32 (BlockState.defaultCarrier .fp32)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [regCLocal, Accessible, Agent.within, Agent.cta?]
  have hclear_cf : contractFor w.toContext f (.invoke `T.clear [.pos (.ident `C_local)])
      w.agent origLib = .ok (Ops.clearContract (.cta (prodCta r ctaIdx)) (regCLocal r ctaIdx 128 128)) := by
    simp only [contractFor, w, k19CtaWorker, htopClr, origLib, Ops.libraryAt, Ops.gemmLibrary,
      Ops.reduceLibrary, Worker.agent, f, k19GemmFrame, k19GemmNames, bind, Except.bind]
    rfl
  have hclear_run : (Ops.clearContract (.cta (prodCta r ctaIdx)) (regCLocal r ctaIdx 128 128)).run σ =
      some ((Ops.clearContract (.cta (prodCta r ctaIdx)) (regCLocal r ctaIdx 128 128)).effect σ) :=
    Ops.Contract.run_eq_some_of_pre _ hclear_pre
  have h12 : (stmtFx w (.invoke `T.clear [.pos (.ident `C_local)]) origLib).run f =
      .ok { f with memory := (Ops.clearContract (.cta (prodCta r ctaIdx))
        (regCLocal r ctaIdx 128 128)).effect σ } := by
    change (invokeFx w (.invoke `T.clear [.pos (.ident `C_local)]) origLib).run f = _
    dsimp only [invokeFx]
    rw [hclear_cf]
    simp only [applyContract, hclear_run, f, k19GemmFrame, bind, Except.bind, pure, Except.pure]
  refine ⟨⟨_, h12⟩, ?_⟩
  let f1 : Expr.Frame := { f with memory := (Ops.clearContract (.cta (prodCta r ctaIdx))
    (regCLocal r ctaIdx 128 128)).effect σ }
  let pipeLoopBody : List Statement :=
    [.invoke `T.copy
        [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                          .atIndex (.binary .mul (.ident `k) (.integer 32))]),
         .pos (.ident `A_shared)],
      .invoke `T.copy
        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer 32)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer 128))]),
         .pos (.ident `B_shared)],
      .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]]
  let pipeStmt : Statement :=
    .loop [`k] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                               .pos (.integer 32)]),
       .keyword `num_stages (.integer 3)]
      pipeLoopBody
  have hlp : Exec.loopPlan f1
      ⟨.pipelined (.integer 3),
       [⟨`k, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                           .pos (.integer 32)],
         .integer 1⟩],
       pipeLoopBody⟩ =
      .ok ([[(`k, .integer 0)], [(`k, .integer 1)]]) := by
    have h := loopPlan_pipelined_ceildiv_div f1 `k pipeLoopBody
      (K := 128) (numLocalRank := 2) (blockK := 32) (stages := 3)
      rfl (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    simpa using h
  have hf0A : Ops.copySide .tileScale
      ((`k, Expr.Scalar.integer 0) :: f1.names)
      (some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `k) (.integer 32))]))
      (some (.ident `A_shared)) =
      .ok ⟨⟨.global r, ⟨"A"⟩, pidM * 128 * 64⟩, [], .fp16, Bool.false⟩ := by
    have hsel := select_point2_dense ⟨.global r, ⟨"A"⟩, 0⟩ 512 64 (pidM * 128) 0 .fp16 Bool.false
      (by omega) (by omega)
    have hr : Ops.evalIndexInt ((`k, Expr.Scalar.integer 0) :: f1.names)
        (.binary .mul (.ident `pid_m) (.integer 128)) = .ok ((pidM * 128 : Nat) : Int) := by
      have := evalIndexInt_mul_const (names := (`k, Expr.Scalar.integer 0) :: f1.names)
        (v := `pid_m) (val := pidM) (c := 128) rfl
      simpa [Nat.cast_mul] using this
    have hc : Ops.evalIndexInt ((`k, Expr.Scalar.integer 0) :: f1.names)
        (.binary .mul (.ident `k) (.integer 32)) = .ok ((0 : Nat) : Int) := by
      have := evalIndexInt_mul_const (names := (`k, Expr.Scalar.integer 0) :: f1.names)
        (v := `k) (val := 0) (c := 32) rfl
      simpa using this
    have hpt := copySide_tileScale_point2_ok (bufName := `A) (buf := regA r 512 64)
      (rExpr := .binary .mul (.ident `pid_m) (.integer 128))
      (cExpr := .binary .mul (.ident `k) (.integer 32))
      (i0 := ((pidM * 128 : Nat) : Int)) (i1 := ((0 : Nat) : Int))
      rfl hr hc hsel (some (.ident `A_shared))
    simpa [Nat.zero_add, Nat.add_zero] using hpt
  have hf0AS : Ops.copySide .tileScale
      ((`k, Expr.Scalar.integer 0) :: f1.names)
      (some (.ident `A_shared))
      (some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                        .atIndex (.binary .mul (.ident `k) (.integer 32))])) =
      .ok (regAShared r ctaIdx 128 32) :=
    copySide_ident_ok .tileScale rfl _
  have hnotAdmits : Ops.copyAdmits (.cta (prodCta r ctaIdx))
      ⟨⟨.global r, ⟨"A"⟩, pidM * 128 * 64⟩, [], .fp16, Bool.false⟩
      (regAShared r ctaIdx 128 32) = Bool.false := by
    simp [Ops.copyAdmits, Expr.Region.extents, Expr.squeeze, regAShared, Expr.denseAxes]
  have hrunNone : (Ops.copyContract R (.cta (prodCta r ctaIdx))
      ⟨⟨.global r, ⟨"A"⟩, pidM * 128 * 64⟩, [], .fp16, Bool.false⟩
      (regAShared r ctaIdx 128 32)).run f1.memory = none :=
    Ops.Contract.run_eq_none_of_not_pre _ (by
      intro hpre
      change Ops.copyAdmits (.cta (prodCta r ctaIdx))
        ⟨⟨.global r, ⟨"A"⟩, pidM * 128 * 64⟩, [], .fp16, Bool.false⟩
        (regAShared r ctaIdx 128 32) = Bool.true at hpre
      rw [hnotAdmits] at hpre
      cases hpre)
  have hbuildOrig : Ops.copyBuilder .tileScale R (.cta (prodCta r ctaIdx))
      ((`k, Expr.Scalar.integer 0) :: f1.names) copyACall =
      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
        ⟨⟨.global r, ⟨"A"⟩, pidM * 128 * 64⟩, [], .fp16, Bool.false⟩
        (regAShared r ctaIdx 128 32)) := by
    have hpe1 : copyACall.operand? `src_pe = none := rfl
    have hpe2 : copyACall.operand? `dst_pe = none := rfl
    have ho1 : copyACall.operand? `src =
        some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
                         .atIndex (.binary .mul (.ident `k) (.integer 32))]) := rfl
    have ho2 : copyACall.operand? `dst = some (.ident `A_shared) := rfl
    simp only [Ops.copyBuilder, hpe1, hpe2, ho1, ho2, Option.isSome_none, Bool.or_self,
      Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure, hf0A, hf0AS]
    rfl
  have h13fail : (stmtFx w pipeStmt origLib).run f1 =
      .error "tile contract precondition failed" := by
    have hlf : pipeStmt.loopForm = .ok ⟨.pipelined (.integer 3),
       [⟨`k, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer 128) (.integer 2)),
                           .pos (.integer 32)],
         .integer 1⟩], pipeLoopBody⟩ := rfl
    have hcA : copyACall.contract = `T.copy := rfl
    simp only [stmtFx, pipeStmt, hlf, Fx.cond, hlp, bind, Except.bind, Fx.iter, Fx.seq, Fx.scope,
      Exec.iteration, List.singleton_append, pipeLoopBody, stmtsFx, invokeFx, contractFor, w,
      k19CtaWorker, htopA, origLib, Ops.libraryAt, Worker.agent, hcA, hbuildOrig, applyContract,
      hrunNone]
  rw [k19_gemm_compute_extracted.2.2.1]
  simp only [k19GemmComputeShape, stmtsFx, Fx.seq, h12, bind, Except.bind]
  rw [show stmtFx w _ origLib = stmtFx w pipeStmt origLib from rfl, h13fail]

/-! ## Section 4: Parametric & Test-Shapes Contiguous CTA Execution of Verbatim `[12..15]` -/

/-- Exact rounded `.fp16` value loaded from global `A[row, col]` into `A_shared` under `R`. -/
noncomputable def k19LoadA (R : RoundingModel) (σ : DistState) (r : Rank) (kLocal row col : Nat) : ℝ :=
  R.round .fp16 ((Ops.readFloat .fp16 (σ.cell ⟨.global r, ⟨"A"⟩, row * kLocal + col⟩)).unbotD 0)

/-- Exact rounded `.fp16` value loaded from global `B[row, col]` into `B_shared` under `R`. -/
noncomputable def k19LoadB (R : RoundingModel) (σ : DistState) (r : Rank) (N row col : Nat) : ℝ :=
  R.round .fp16 ((Ops.readFloat .fp16 (σ.cell ⟨.global r, ⟨"B"⟩, row * N + col⟩)).unbotD 0)

/-- Exact accumulated real dot product in `C_local[m, n]` after `t` iterations of K19's
`T.Pipelined` K-loop. -/
noncomputable def k19AccumReal (R : RoundingModel) (σ : DistState)
    (r : Rank) (N kLocal blockM blockN blockK pidM pidN t m n : Nat) : ℝ :=
  ((List.range t).map fun k =>
    ((List.range blockK).map fun kk =>
      k19LoadA R σ r kLocal (pidM * blockM + m) (k * blockK + kk) *
      k19LoadB R σ r N (k * blockK + kk) (pidN * blockN + n)).sum).sum

/-- Exact two-stage rounded `.fp16` cell written by `[14]` (`C_local -> C_shared`) and `[15]`
(`C_shared -> C[pid_m * block_M, pid_n * block_N]`) into global `C`. -/
noncomputable def k19FinalCell (R : RoundingModel) (σ : DistState)
    (r : Rank) (N kLocal blockM blockN blockK pidM pidN kTiles m n : Nat) : MemCell :=
  Ops.floatCell .fp16
    (some (R.round .fp16 (R.round .fp16
      (k19AccumReal R σ r N kLocal blockM blockN blockK pidM pidN kTiles m n))))

/-- Global tile slice `A[pidM * blockM : ..., k * blockK : ...]`. -/
def k19SliceA (r : Rank) (kLocal blockM blockK pidM k : Nat) : Expr.Region :=
  ⟨⟨.global r, ⟨"A"⟩, pidM * blockM * kLocal + k * blockK⟩,
   [⟨blockM, kLocal⟩, ⟨blockK, 1⟩], .fp16, Bool.false⟩

/-- Global tile slice `B[k * blockK : ..., pidN * blockN : ...]`. -/
def k19SliceB (r : Rank) (N blockK blockN k pidN : Nat) : Expr.Region :=
  ⟨⟨.global r, ⟨"B"⟩, k * blockK * N + pidN * blockN⟩,
   [⟨blockK, N⟩, ⟨blockN, 1⟩], .fp16, Bool.false⟩

/-- Global output tile slice `C[pidM * blockM : ..., pidN * blockN : ...]`. -/
def k19SliceC (r : Rank) (N blockM blockN pidM pidN : Nat) : Expr.Region :=
  ⟨⟨.global r, ⟨"C"⟩, pidM * blockM * N + pidN * blockN⟩,
   [⟨blockM, N⟩, ⟨blockN, 1⟩], .fp16, Bool.false⟩

private theorem addrs_disjoint_of_space_ne {r1 r2 : Expr.Region}
    (hne : r1.base.space ≠ r2.base.space) :
    r1.addrs.all (fun p => !r2.addrs.contains p) = Bool.true := by
  rw [List.all_eq_true]
  intro p hp
  rw [Bool.not_eq_true', Bool.eq_false_iff]
  intro hc
  have hq := List.contains_iff_mem.mp hc
  have h1 := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hp)
  have h2 := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hq)
  exact hne (h1.symm.trans h2)

private theorem copyAdmits_sub2_to_dense2 {cta : Cta} {src dst : Expr.Region}
    {bM bN stride : Nat}
    (hsrcS : Ops.copySpace cta src.base.space = Bool.true)
    (hdstS : Ops.copySpace cta dst.base.space = Bool.true)
    (hne : src.base.space ≠ dst.base.space)
    (hdt : Ops.copyDTypes src dst = Bool.true)
    (hsrcA : src.axes = [⟨bM, stride⟩, ⟨bN, 1⟩])
    (hdstA : dst.axes = Expr.denseAxes [bM, bN])
    (hfrag : (!(Ops.isFragment src.base.space && Ops.isFragment dst.base.space)) = Bool.true) :
    Ops.copyAdmits (.cta cta) src dst = Bool.true := by
  have hext : src.extents = dst.extents := by
    simp [Expr.Region.extents, hsrcA, hdstA, Expr.denseAxes]
  have hnd : ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup :=
    Ops.copyIndices_map_nodup (Ops.addrs_nodup_dense2 hdstA)
  have hdis := addrs_disjoint_of_space_ne hne
  simp only [Ops.copyAdmits, Agent.cta?, hsrcS, hdstS, hdt, hext, beq_self_eq_true, Bool.true_or,
    hfrag, hdis, decide_eq_true hnd, Bool.and_self]

private theorem copyAdmits_dense2_to_sub2 {cta : Cta} {src dst : Expr.Region}
    {bM bN stride : Nat}
    (hsrcS : Ops.copySpace cta src.base.space = Bool.true)
    (hdstS : Ops.copySpace cta dst.base.space = Bool.true)
    (hne : src.base.space ≠ dst.base.space)
    (hdt : Ops.copyDTypes src dst = Bool.true)
    (hsrcA : src.axes = Expr.denseAxes [bM, bN])
    (hdstA : dst.axes = [⟨bM, stride⟩, ⟨bN, 1⟩])
    (hstr : bN ≤ stride)
    (hfrag : (!(Ops.isFragment src.base.space && Ops.isFragment dst.base.space)) = Bool.true) :
    Ops.copyAdmits (.cta cta) src dst = Bool.true := by
  have hext : src.extents = dst.extents := by
    simp [Expr.Region.extents, hsrcA, hdstA, Expr.denseAxes]
  have hnd : ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup :=
    Ops.copyIndices_map_nodup (addrs_nodup_sub2 hdstA hstr)
  have hdis := addrs_disjoint_of_space_ne hne
  simp only [Ops.copyAdmits, Agent.cta?, hsrcS, hdstS, hdt, hext, beq_self_eq_true, Bool.true_or,
    hfrag, hdis, decide_eq_true hnd, Bool.and_self]

private theorem gemmAdmits_k19 (r : Rank) (ctaIdx blockM blockN blockK : Nat) :
    Ops.gemmAdmits Ops.supportConservative (.cta (prodCta r ctaIdx))
      (regAShared r ctaIdx blockM blockK)
      (regBShared r ctaIdx blockK blockN)
      (regCLocal r ctaIdx blockM blockN)
      [blockM, blockK] [blockK, blockN] [blockM, blockN] Bool.false Bool.false = Bool.true := by
  have hnd : (regCLocal r ctaIdx blockM blockN).addrs.Nodup :=
    Ops.addrs_nodup_dense2 (m := blockM) (k := blockN) rfl
  have hdis : (regCLocal r ctaIdx blockM blockN).addrs.all
      (fun p => !(regAShared r ctaIdx blockM blockK).addrs.contains p &&
                !(regBShared r ctaIdx blockK blockN).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    have hsp := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hp)
    simp only [regCLocal] at hsp
    have h1 : (regAShared r ctaIdx blockM blockK).addrs.contains p = Bool.false := by
      rw [Bool.eq_false_iff]
      intro hc
      have hspa := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 (List.contains_iff_mem.mp hc))
      simp [regAShared, hsp] at hspa
    have h2 : (regBShared r ctaIdx blockK blockN).addrs.contains p = Bool.false := by
      rw [Bool.eq_false_iff]
      intro hc
      have hspb := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 (List.contains_iff_mem.mp hc))
      simp [regBShared, hsp] at hspb
    simp only [h1, h2, Bool.not_false, Bool.and_self]
  have hfull : (regCLocal r ctaIdx blockM blockN).isFull [blockM, blockN] = Bool.true := by
    simp [Expr.Region.isFull, Expr.Region.layout, regCLocal, Expr.denseAxes]
  have hsup : Ops.supportConservative (regAShared r ctaIdx blockM blockK)
      (regBShared r ctaIdx blockK blockN) (regCLocal r ctaIdx blockM blockN)
      Bool.false Bool.false = Bool.true := by
    simp [Ops.supportConservative, Ops.sharedSpace, regAShared, regBShared]
  have hdim : (Ops.gemmDims? (regAShared r ctaIdx blockM blockK)
      (regBShared r ctaIdx blockK blockN) (regCLocal r ctaIdx blockM blockN)
      Bool.false Bool.false).isSome = Bool.true := by
    simp [Ops.gemmDims?, regAShared, regBShared, regCLocal, Expr.Region.extents, Expr.denseAxes]
  simp only [Ops.gemmAdmits]
  rw [hsup, hdim, hfull, hdis, decide_eq_true hnd]
  simp [Agent.cta?, Ops.tileSpace, Ops.fragmentSpace, Ops.ownTile, Ops.gemmDTypes,
    regAShared, regBShared, regCLocal]

private theorem withBot_sum_some (xs : List ℝ) :
    (xs.map fun (x : ℝ) => (x : WithBot ℝ)).sum = (xs.sum : WithBot ℝ) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rfl

private theorem select_sub2_point {base : Addr} {bM bN stride m n : Nat}
    {dt : TileDType} {i64 : Bool} (hm : m < bM) (hn : n < bN) :
    Expr.Region.select ⟨base, [⟨bM, stride⟩, ⟨bN, 1⟩], dt, i64⟩
      [.point (Int.ofNat m), .point (Int.ofNat n)] =
      .ok ⟨{ base with offset := base.offset + m * stride + n }, [], dt, i64⟩ := by
  have hm0 : (0 : Int) ≤ (m : Int) := Int.natCast_nonneg m
  have hm1 : (m : Int) < (bM : Int) := Int.ofNat_lt.mpr hm
  have hn0 : (0 : Int) ≤ (n : Int) := Int.natCast_nonneg n
  have hn1 : (n : Int) < (bN : Int) := Int.ofNat_lt.mpr hn
  simp [Expr.Region.select, hm0, hm1, hn0, hn1, bind, Except.bind, pure, Except.pure]

private theorem select_dense2_point {base : Addr} {bM bN m n : Nat}
    {dt : TileDType} {i64 : Bool} (hm : m < bM) (hn : n < bN) :
    Expr.Region.select ⟨base, Expr.denseAxes [bM, bN], dt, i64⟩
      [.point (Int.ofNat m), .point (Int.ofNat n)] =
      .ok ⟨{ base with offset := base.offset + m * bN + n }, [], dt, i64⟩ := by
  simpa [Expr.denseAxes] using
    (select_sub2_point (base := base) (bM := bM) (bN := bN) (stride := bN)
      (dt := dt) (i64 := i64) hm hn)

/-- Address membership predicate for cells modified by K19 `[12..15]` (the four CTA scratch
buffers plus the target output tile `k19SliceC`). -/
def k19GemmFootprint (r : Rank) (ctaIdx N blockM blockN blockK pidM pidN : Nat) : Set Addr :=
  (regAShared r ctaIdx blockM blockK).cells ∪
  (regBShared r ctaIdx blockK blockN).cells ∪
  (regCLocal r ctaIdx blockM blockN).cells ∪
  (regCShared r ctaIdx blockM blockN).cells ∪
  (k19SliceC r N blockM blockN pidM pidN).cells

/-- One K-loop iteration of K19 `[13]` (`T.copy(A[...], A_shared)`, `T.copy(B[...], B_shared)`,
`T.gemm(A_shared, B_shared, C_local)`) at CTA granularity under `ctaLibraryWithTileOriginCopy`. -/
private theorem k19_cta_loop_step
    (R : RoundingModel) (r : Rank) (ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN k : Nat)
    (hpm : (pidM + 1) * blockM ≤ M) (hpn : (pidN + 1) * blockN ≤ N)
    (hk : (k + 1) * blockK ≤ kLocal)
    (σ0 σ : DistState)
    (hAeq : ∀ p ∈ (regA r M kLocal).cells, σ.cell p = σ0.cell p)
    (hBeq : ∀ p ∈ (regB r kLocal N).cells, σ.cell p = σ0.cell p)
    (hCacc : ∀ m < blockM, ∀ n < blockN,
      σ.cell ((regCLocal r ctaIdx blockM blockN).addrAt [m, n]) =
        Ops.accumCell .fp32
          (some (k19AccumReal R σ0 r N kLocal blockM blockN blockK pidM pidN k m n))) :
    let w := k19CtaWorker r ctaIdx R
    let cLib := ctaLibraryWithTileOriginCopy w.mode w.support w.rounding
    let f := k19GemmFrame R σ r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN
    let loopBody :=
      [.invoke `T.copy
         [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                           .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
          .pos (.ident `A_shared)],
       .invoke `T.copy
         [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                           .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
          .pos (.ident `B_shared)],
       .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]]
    ∃ σ',
      (Fx.scope [(`k, .integer k)] (stmtsFx w loopBody cLib)).run f =
        .ok { f with memory := σ' } ∧
      (∀ p, p ∉ (regAShared r ctaIdx blockM blockK).cells →
            p ∉ (regBShared r ctaIdx blockK blockN).cells →
            p ∉ (regCLocal r ctaIdx blockM blockN).cells →
            σ'.cell p = σ.cell p) ∧
      (∀ m < blockM, ∀ n < blockN,
        σ'.cell ((regCLocal r ctaIdx blockM blockN).addrAt [m, n]) =
          Ops.accumCell .fp32
            (some (k19AccumReal R σ0 r N kLocal blockM blockN blockK pidM pidN (k + 1) m n))) := by
  intro w cLib f loopBody
  let fi : Expr.Frame := { f with names := (`k, .integer k) :: f.names, fixed := `k :: f.fixed }
  have hbnN : blockN ≤ N := by
    have : 1 * blockN ≤ (pidN + 1) * blockN := Nat.mul_le_mul_right blockN (Nat.succ_pos pidN)
    omega
  have hbkK : blockK ≤ kLocal := by
    have : 1 * blockK ≤ (k + 1) * blockK := Nat.mul_le_mul_right blockK (Nat.succ_pos k)
    omega
  -- Step 1: T.copy(A[pid_m * blockM, k * blockK], A_shared)
  have hSelA : (regA r M kLocal).select
      [.range (some ((pidM * blockM : Nat) : Int)) (some (((pidM * blockM : Nat) : Int) + blockM)),
       .range (some ((k * blockK : Nat) : Int)) (some (((k * blockK : Nat) : Int) + blockK))] =
      .ok (k19SliceA r kLocal blockM blockK pidM k) := by
    have h := select_range2_dense ⟨.global r, ⟨"A"⟩, 0⟩ M kLocal
      (pidM * blockM) blockM (k * blockK) blockK .fp16 Bool.false
      (by nlinarith) (by nlinarith)
    simpa [regA, k19SliceA, Nat.zero_add] using h
  have hSrcA : Ops.copySide .tileLang fi.names
      (some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `k) (.integer blockK))]))
      (some (.ident `A_shared)) = .ok (k19SliceA r kLocal blockM blockK pidM k) := by
    refine copySide_origin2_ok (bufName := `A) (tileName := `A_shared)
      (buf := regA r M kLocal) (tile := regAShared r ctaIdx blockM blockK)
      (i0 := ((pidM * blockM : Nat) : Int)) (i1 := ((k * blockK : Nat) : Int))
      (t0 := blockM) (t1 := blockK) rfl rfl (by simp [regAShared, Expr.Region.extents, Expr.denseAxes])
      ?_ ?_ hSelA
    · simpa [Nat.cast_mul] using
        (evalIndexInt_mul_const (names := fi.names) (v := `pid_m) (val := pidM) (c := blockM) rfl)
    · simpa [Nat.cast_mul] using
        (evalIndexInt_mul_const (names := fi.names) (v := `k) (val := k) (c := blockK) rfl)
  have hDstA : Ops.copySide .tileLang fi.names (some (.ident `A_shared))
      (some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `k) (.integer blockK))])) =
      .ok (regAShared r ctaIdx blockM blockK) := copySide_ident_ok .tileLang rfl _
  have htopA : (Statement.invoke `T.copy
      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
       .pos (.ident `A_shared)]).tileOpAt .tileScale =
      .ok ⟨`T.copy,
        [(`src, some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                 .atIndex (.binary .mul (.ident `k) (.integer blockK))])),
         (`dst, some (.ident `A_shared)),
         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
  have hBuildA : contractFor w.toContext fi
      (.invoke `T.copy
        [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                          .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
         .pos (.ident `A_shared)])
      w.agent cLib =
      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
        (k19SliceA r kLocal blockM blockK pidM k) (regAShared r ctaIdx blockM blockK)) := by
    have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) fi.names
      (c := ⟨`T.copy,
        [(`src, some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                 .atIndex (.binary .mul (.ident `k) (.integer blockK))])),
         (`dst, some (.ident `A_shared)),
         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩)
      rfl rfl hSrcA hDstA (by simp [k19SliceA])
    simp only [contractFor, w, k19CtaWorker, htopA, cLib, ctaLibraryWithTileOriginCopy,
      Worker.agent, bind, Except.bind]
    exact hb
  have hAdmA : Ops.copyAdmits (.cta (prodCta r ctaIdx))
      (k19SliceA r kLocal blockM blockK pidM k) (regAShared r ctaIdx blockM blockK) = Bool.true :=
    copyAdmits_sub2_to_dense2 (bM := blockM) (bN := blockK) (stride := kLocal)
      (by simp [Ops.copySpace, k19SliceA, prodCta])
      (by simp [Ops.copySpace, regAShared])
      (by simp [k19SliceA, regAShared])
      (by simp [Ops.copyDTypes, k19SliceA, regAShared])
      rfl rfl (by simp [Ops.isFragment, k19SliceA, regAShared])
  let kA := Ops.copyContract R (.cta (prodCta r ctaIdx))
    (k19SliceA r kLocal blockM blockK pidM k) (regAShared r ctaIdx blockM blockK)
  have hRunA : kA.run σ = some (kA.effect σ) := Ops.Contract.run_eq_some_of_pre kA hAdmA
  let σ1 := kA.effect σ
  have hFrameA : ∀ p, p ∉ (regAShared r ctaIdx blockM blockK).cells → σ1.cell p = σ.cell p :=
    fun p hp => (Ops.copyContract_sound R (.cta (prodCta r ctaIdx)) _ _).frame hRunA
      (fun hw => hp (Ops.copyContract_writes_subset R (.cta (prodCta r ctaIdx)) _ _ σ hw))
  -- Step 2: T.copy(B[k * blockK, pid_n * blockN], B_shared)
  have hSelB : (regB r kLocal N).select
      [.range (some ((k * blockK : Nat) : Int)) (some (((k * blockK : Nat) : Int) + blockK)),
       .range (some ((pidN * blockN : Nat) : Int)) (some (((pidN * blockN : Nat) : Int) + blockN))] =
      .ok (k19SliceB r N blockK blockN k pidN) := by
    have h := select_range2_dense ⟨.global r, ⟨"B"⟩, 0⟩ kLocal N
      (k * blockK) blockK (pidN * blockN) blockN .fp16 Bool.false
      (by nlinarith) (by nlinarith)
    simpa [regB, k19SliceB, Nat.zero_add] using h
  have hSrcB : Ops.copySide .tileLang fi.names
      (some (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]))
      (some (.ident `B_shared)) = .ok (k19SliceB r N blockK blockN k pidN) := by
    refine copySide_origin2_ok (bufName := `B) (tileName := `B_shared)
      (buf := regB r kLocal N) (tile := regBShared r ctaIdx blockK blockN)
      (i0 := ((k * blockK : Nat) : Int)) (i1 := ((pidN * blockN : Nat) : Int))
      (t0 := blockK) (t1 := blockN) rfl rfl (by simp [regBShared, Expr.Region.extents, Expr.denseAxes])
      ?_ ?_ hSelB
    · simpa [Nat.cast_mul] using
        (evalIndexInt_mul_const (names := fi.names) (v := `k) (val := k) (c := blockK) rfl)
    · simpa [Nat.cast_mul] using
        (evalIndexInt_mul_const (names := fi.names) (v := `pid_n) (val := pidN) (c := blockN) rfl)
  have hDstB : Ops.copySide .tileLang fi.names (some (.ident `B_shared))
      (some (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])) =
      .ok (regBShared r ctaIdx blockK blockN) := copySide_ident_ok .tileLang rfl _
  have htopB : (Statement.invoke `T.copy
      [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
       .pos (.ident `B_shared)]).tileOpAt .tileScale =
      .ok ⟨`T.copy,
        [(`src, some (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                 .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])),
         (`dst, some (.ident `B_shared)),
         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
  have hBuildB : contractFor w.toContext { fi with memory := σ1 }
      (.invoke `T.copy
        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
         .pos (.ident `B_shared)])
      w.agent cLib =
      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
        (k19SliceB r N blockK blockN k pidN) (regBShared r ctaIdx blockK blockN)) := by
    have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) fi.names
      (c := ⟨`T.copy,
        [(`src, some (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                 .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])),
         (`dst, some (.ident `B_shared)),
         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩)
      rfl rfl hSrcB hDstB (by simp [k19SliceB])
    simp only [contractFor, w, k19CtaWorker, htopB, cLib, ctaLibraryWithTileOriginCopy,
      Worker.agent, bind, Except.bind]
    exact hb
  have hAdmB : Ops.copyAdmits (.cta (prodCta r ctaIdx))
      (k19SliceB r N blockK blockN k pidN) (regBShared r ctaIdx blockK blockN) = Bool.true :=
    copyAdmits_sub2_to_dense2 (bM := blockK) (bN := blockN) (stride := N)
      (by simp [Ops.copySpace, k19SliceB, prodCta])
      (by simp [Ops.copySpace, regBShared])
      (by simp [k19SliceB, regBShared])
      (by simp [Ops.copyDTypes, k19SliceB, regBShared])
      rfl rfl (by simp [Ops.isFragment, k19SliceB, regBShared])
  let kB := Ops.copyContract R (.cta (prodCta r ctaIdx))
    (k19SliceB r N blockK blockN k pidN) (regBShared r ctaIdx blockK blockN)
  have hRunB : kB.run σ1 = some (kB.effect σ1) := Ops.Contract.run_eq_some_of_pre kB hAdmB
  let σ2 := kB.effect σ1
  have hFrameB : ∀ p, p ∉ (regBShared r ctaIdx blockK blockN).cells → σ2.cell p = σ1.cell p :=
    fun p hp => (Ops.copyContract_sound R (.cta (prodCta r ctaIdx)) _ _).frame hRunB
      (fun hw => hp (Ops.copyContract_writes_subset R (.cta (prodCta r ctaIdx)) _ _ σ1 hw))
  -- Step 3: T.gemm(A_shared, B_shared, C_local)
  let kG := Ops.gemmContract Ops.supportConservative (.cta (prodCta r ctaIdx))
    (regAShared r ctaIdx blockM blockK)
    (regBShared r ctaIdx blockK blockN)
    (regCLocal r ctaIdx blockM blockN)
    [blockM, blockK] [blockK, blockN] [blockM, blockN] Bool.false Bool.false Bool.false
  have htopG : (Statement.invoke `T.gemm
      [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]).tileOpAt .tileScale =
      .ok ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
                     (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
                     (`policy, none), (`clear_accum, none)]⟩ := rfl
  have hBuildG : contractFor w.toContext { fi with memory := σ2 }
      (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)])
      w.agent cLib = .ok kG := by
    have hAop : Ops.gemmOperand fi.names (some (.ident `A_shared)) =
        .ok (regAShared r ctaIdx blockM blockK, [blockM, blockK]) := by
      simpa [regAShared, Expr.Region.extents, Expr.denseAxes] using
        (Ops.gemmOperand_ident (names := fi.names) (n := `A_shared)
          (buf := regAShared r ctaIdx blockM blockK) rfl)
    have hBop : Ops.gemmOperand fi.names (some (.ident `B_shared)) =
        .ok (regBShared r ctaIdx blockK blockN, [blockK, blockN]) := by
      simpa [regBShared, Expr.Region.extents, Expr.denseAxes] using
        (Ops.gemmOperand_ident (names := fi.names) (n := `B_shared)
          (buf := regBShared r ctaIdx blockK blockN) rfl)
    have hCop : Ops.gemmOperand fi.names (some (.ident `C_local)) =
        .ok (regCLocal r ctaIdx blockM blockN, [blockM, blockN]) := by
      simpa [regCLocal, Expr.Region.extents, Expr.denseAxes] using
        (Ops.gemmOperand_ident (names := fi.names) (n := `C_local)
          (buf := regCLocal r ctaIdx blockM blockN) rfl)
    simp only [contractFor, w, k19CtaWorker, htopG, cLib, ctaLibraryWithTileOriginCopy,
      Ops.libraryAt, Ops.gemmLibrary, Worker.agent, bind, Except.bind]
    change (do
      Ops.checkScaleGemm fi.names _
      Ops.gemmBuilder Ops.supportConservative (.cta (prodCta r ctaIdx)) fi.names _) = .ok kG
    have hchk : Ops.checkScaleGemm fi.names
        ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
                   (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
                   (`policy, none), (`clear_accum, none)]⟩ = .ok () := by
      simp [Ops.checkScaleGemm, Ops.gemmBoolOperand, TileOpCall.operand?, hAop,
        bind, Except.bind, pure, Except.pure]
      rfl
    have hgb : Ops.gemmBuilder Ops.supportConservative (.cta (prodCta r ctaIdx)) fi.names
        ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
                   (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
                   (`policy, none), (`clear_accum, none)]⟩ = .ok kG :=
      Ops.gemmBuilder_ok hAop hBop hCop rfl rfl rfl rfl
    rw [hchk]
    exact hgb
  have hAdmG := gemmAdmits_k19 r ctaIdx blockM blockN blockK
  have hRunG : kG.run σ2 = some (kG.effect σ2) := Ops.Contract.run_eq_some_of_pre kG hAdmG
  let σ3 := kG.effect σ2
  have hFrameG : ∀ p, p ∉ (regCLocal r ctaIdx blockM blockN).cells → σ3.cell p = σ2.cell p :=
    fun p hp => (Ops.gemmContract_sound Ops.supportConservative (.cta (prodCta r ctaIdx))
      _ _ _ _ _ _ _ _ _).frame hRunG
      (fun hw => hp (Ops.gemmContract_writes_subset Ops.supportConservative (.cta (prodCta r ctaIdx))
        _ _ _ _ _ _ _ _ _ σ2 hw))
  have hStA : (stmtFx w (.invoke `T.copy
      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
       .pos (.ident `A_shared)]) cLib).run fi = .ok { fi with memory := σ1 } := by
    change (invokeFx w _ cLib).run fi = _
    dsimp only [invokeFx]
    rw [hBuildA]
    have hRunA' : (Ops.copyContract R (.cta (prodCta r ctaIdx))
        (k19SliceA r kLocal blockM blockK pidM k)
        (regAShared r ctaIdx blockM blockK)).run fi.memory = some σ1 := hRunA
    simp only [applyContract, hRunA', bind, Except.bind, pure, Except.pure]
  have hStB : (stmtFx w (.invoke `T.copy
      [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
       .pos (.ident `B_shared)]) cLib).run { fi with memory := σ1 } =
      .ok { fi with memory := σ2 } := by
    change (invokeFx w _ cLib).run { fi with memory := σ1 } = _
    dsimp only [invokeFx]
    rw [hBuildB]
    have hRunB' : (Ops.copyContract R (.cta (prodCta r ctaIdx))
        (k19SliceB r N blockK blockN k pidN)
        (regBShared r ctaIdx blockK blockN)).run σ1 = some σ2 := hRunB
    simp only [applyContract, hRunB', bind, Except.bind, pure, Except.pure]
  have hStG : (stmtFx w (.invoke `T.gemm
      [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]) cLib).run
      { fi with memory := σ2 } = .ok { fi with memory := σ3 } := by
    change (invokeFx w _ cLib).run { fi with memory := σ2 } = _
    dsimp only [invokeFx]
    rw [hBuildG]
    simp only [applyContract, hRunG, σ3, bind, Except.bind, pure, Except.pure]
  refine ⟨σ3, ?_, ?_, ?_⟩
  · have hfi : Expr.Frame.mk f.memory ((`k, Expr.Scalar.integer (k : Int)) :: f.names)
        (`k :: f.fixed) f.floats = fi := rfl
    simp only [Fx.scope, Exec.iteration, List.map_cons, List.map_nil, List.singleton_append,
      loopBody, stmtsFx, Fx.seq, Fx.ok, bind, Except.bind, hfi]
    rw [hStA]
    dsimp only
    rw [hStB]
    dsimp only
    rw [hStG]
    rfl
  · intro p hpA hpB hpC
    rw [hFrameG p hpC, hFrameB p hpB, hFrameA p hpA]
  · intro m hm n hn
    have hdims : Ops.gemmDims? (regAShared r ctaIdx blockM blockK)
        (regBShared r ctaIdx blockK blockN) (regCLocal r ctaIdx blockM blockN)
        Bool.false Bool.false = some (blockM, blockN, blockK) := by
      simp [Ops.gemmDims?, regAShared, regBShared, regCLocal, Expr.Region.extents, Expr.denseAxes]
    have hreadG := Ops.gemmContract_read hRunG hdims hm hn
    -- Old C_local[m, n] in σ2 equals old C_local[m, n] in σ (disjoint from A_shared, B_shared)
    have hCnotA : (regCLocal r ctaIdx blockM blockN).addrAt [m, n] ∉
        (regAShared r ctaIdx blockM blockK).cells := by
      intro hmem
      have hsp := Expr.Region.space_of_mem_cells hmem
      simp [regCLocal, regAShared, Expr.Region.addrAt] at hsp
    have hCnotB : (regCLocal r ctaIdx blockM blockN).addrAt [m, n] ∉
        (regBShared r ctaIdx blockK blockN).cells := by
      intro hmem
      have hsp := Expr.Region.space_of_mem_cells hmem
      simp [regCLocal, regBShared, Expr.Region.addrAt] at hsp
    have hCold : σ2.cell ((regCLocal r ctaIdx blockM blockN).addrAt [m, n]) =
        Ops.accumCell .fp32
          (some (k19AccumReal R σ0 r N kLocal blockM blockN blockK pidM pidN k m n)) := by
      rw [hFrameB _ hCnotB, hFrameA _ hCnotA, hCacc m hm n hn]
    -- Each A_shared[m, kk] in σ2 equals k19LoadA R σ0
    have hAcell : ∀ kk < blockK,
        Ops.realValue (σ2.cell (Ops.gemmA (regAShared r ctaIdx blockM blockK) Bool.false m kk)) =
          some (k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk)) := by
      intro kk hkk
      have hAnotB : (regAShared r ctaIdx blockM blockK).addrAt [m, kk] ∉
          (regBShared r ctaIdx blockK blockN).cells := by
        intro hmem
        obtain ⟨_, _, hsel, heq⟩ := hmem
        have hreg := (Expr.select_base hsel).2
        have hreg2 := congrArg Addr.region heq
        simp [regAShared, regBShared, Expr.Region.addrAt] at hreg hreg2
        rw [hreg] at hreg2
        exact absurd hreg2 (by decide)
      have hselSrc := select_sub2_point (base := ⟨.global r, ⟨"A"⟩, pidM * blockM * kLocal + k * blockK⟩)
        (bM := blockM) (bN := blockK) (stride := kLocal) (dt := .fp16) (i64 := Bool.false) hm hkk
      have hselDst := select_dense2_point (base := ⟨.shared (prodCta r ctaIdx), ⟨"A_shared"⟩, 0⟩)
        (bM := blockM) (bN := blockK) (dt := .fp16) (i64 := Bool.false) hm hkk
      have hcopyA := Ops.copyContract_read_store R (.cta (prodCta r ctaIdx))
        (sf := .fp16) (df := .fp16) rfl rfl (by simp [Ops.isFragment, regAShared])
        hRunA (idx := [m, kk]) hselSrc hselDst
      have hAmem : ⟨.global r, ⟨"A"⟩, (pidM * blockM + m) * kLocal + (k * blockK + kk)⟩ ∈
          (regA r M kLocal).cells := by
        rw [Expr.mem_cells, Expr.Region.addrs]
        refine List.mem_map.2 ⟨[pidM * blockM + m, k * blockK + kk],
          Expr.mem_indices.2 (by simp [regA, Expr.Region.extents, Expr.denseAxes, Expr.inBounds]; constructor <;> nlinarith), ?_⟩
        simp [regA, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes]
      have hoffA : pidM * blockM * kLocal + k * blockK + m * kLocal + kk =
          (pidM * blockM + m) * kLocal + (k * blockK + kk) := by ring
      have hcellA : σ2.cell ((regAShared r ctaIdx blockM blockK).addrAt [m, kk]) =
          Ops.floatCell .fp16 (some (k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk))) := by
        rw [hFrameB _ hAnotB]
        have hbase : (regAShared r ctaIdx blockM blockK).addrAt [m, kk] =
            ⟨.shared (prodCta r ctaIdx), ⟨"A_shared"⟩, 0 + m * blockK + kk⟩ := by
          simp [regAShared, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes]
        rw [hbase, hcopyA]
        simp only [k19LoadA, hoffA]
        rw [hAeq _ hAmem]
      simp [Ops.gemmA, hcellA, Ops.realValue, Ops.floatCell, VeriTile.Triton.MemCell.of]
    -- Each B_shared[kk, n] in σ2 equals k19LoadB R σ0
    have hBcell : ∀ kk < blockK,
        Ops.realValue (σ2.cell (Ops.gemmB (regBShared r ctaIdx blockK blockN) Bool.false kk n)) =
          some (k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n)) := by
      intro kk hkk
      have hselSrc := select_sub2_point (base := ⟨.global r, ⟨"B"⟩, k * blockK * N + pidN * blockN⟩)
        (bM := blockK) (bN := blockN) (stride := N) (dt := .fp16) (i64 := Bool.false) hkk hn
      have hselDst := select_dense2_point (base := ⟨.shared (prodCta r ctaIdx), ⟨"B_shared"⟩, 0⟩)
        (bM := blockK) (bN := blockN) (dt := .fp16) (i64 := Bool.false) hkk hn
      have hcopyB := Ops.copyContract_read_store R (.cta (prodCta r ctaIdx))
        (sf := .fp16) (df := .fp16) rfl rfl (by simp [Ops.isFragment, regBShared])
        hRunB (idx := [kk, n]) hselSrc hselDst
      have hBmem : ⟨.global r, ⟨"B"⟩, (k * blockK + kk) * N + (pidN * blockN + n)⟩ ∈
          (regB r kLocal N).cells := by
        rw [Expr.mem_cells, Expr.Region.addrs]
        refine List.mem_map.2 ⟨[k * blockK + kk, pidN * blockN + n],
          Expr.mem_indices.2 (by simp [regB, Expr.Region.extents, Expr.denseAxes, Expr.inBounds]; constructor <;> nlinarith), ?_⟩
        simp [regB, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes]
      have hBnotA : ⟨.global r, ⟨"B"⟩, (k * blockK + kk) * N + (pidN * blockN + n)⟩ ∉
          (regAShared r ctaIdx blockM blockK).cells := by
        intro hmem
        have hsp := Expr.Region.space_of_mem_cells hmem
        simp [regAShared] at hsp
      have hoffB : k * blockK * N + pidN * blockN + kk * N + n =
          (k * blockK + kk) * N + (pidN * blockN + n) := by ring
      have hcellB : σ2.cell ((regBShared r ctaIdx blockK blockN).addrAt [kk, n]) =
          Ops.floatCell .fp16 (some (k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n))) := by
        have hbase : (regBShared r ctaIdx blockK blockN).addrAt [kk, n] =
            ⟨.shared (prodCta r ctaIdx), ⟨"B_shared"⟩, 0 + kk * blockN + n⟩ := by
          simp [regBShared, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes]
        rw [hbase, hcopyB]
        simp only [k19LoadB, hoffB]
        rw [hFrameA _ hBnotA, hBeq _ hBmem]
      simp [Ops.gemmB, hcellB, Ops.realValue, Ops.floatCell, VeriTile.Triton.MemCell.of]
    have hdot : Ops.gemmDot (regAShared r ctaIdx blockM blockK)
        (regBShared r ctaIdx blockK blockN) Bool.false Bool.false blockK m n σ2 =
        some (((List.range blockK).map fun kk =>
          k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk) *
          k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n)).sum) := by
      unfold Ops.gemmDot
      have hmap : ((List.range blockK).map fun kk =>
          Ops.wmul
            (Ops.realValue (σ2.cell (Ops.gemmA (regAShared r ctaIdx blockM blockK) Bool.false m kk)))
            (Ops.realValue (σ2.cell (Ops.gemmB (regBShared r ctaIdx blockK blockN) Bool.false kk n)))) =
          ((List.range blockK).map fun kk =>
            ((k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk) *
              k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n) : ℝ) : WithBot ℝ)) := by
        refine List.map_congr_left fun kk hkk => ?_
        have hlt := List.mem_range.1 hkk
        rw [hAcell kk hlt, hBcell kk hlt]
        rfl
      have hcomp : ((List.range blockK).map fun kk =>
            ((k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk) *
              k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n) : ℝ) : WithBot ℝ)) =
          (((List.range blockK).map fun kk =>
              k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk) *
              k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n)).map
            fun (x : ℝ) => (x : WithBot ℝ)) := by
        rw [List.map_map]; rfl
      rw [hmap, hcomp, withBot_sum_some]
      rfl
    rw [hreadG, hCold, hdot]
    simp only [Bool.false_eq_true, ↓reduceIte, regCLocal, Ops.accumCell, Ops.realValue]
    change (⟨.fp32, some (k19AccumReal R σ0 r N kLocal blockM blockN blockK pidM pidN k m n +
        ((List.range blockK).map fun kk =>
          k19LoadA R σ0 r kLocal (pidM * blockM + m) (k * blockK + kk) *
          k19LoadB R σ0 r N (k * blockK + kk) (pidN * blockN + n)).sum)⟩ : MemCell) = _
    simp [k19AccumReal, List.range_succ, List.map_append, List.sum_append]

/-- Parametric / symbolic contiguous CTA-level execution of verbatim K19 `[12..15]`
(`k19GemmComputeShape K numLocalRank blockM blockN blockK`) through `Exec.stmtsFx` AND
`Cursor.after` under `TileOriginCopy.ctaLibraryWithTileOriginCopy`, with exact GEMM output values,
exact frame preservation outside `k19GemmFootprint`, and `Segment.FootprintSound`. -/
theorem k19_cta_gemm_compute_symbolic
    (R : RoundingModel) (r : Rank) (ctaIdx M N K numLocalRank blockM blockN blockK kTiles pidM pidN : Nat)
    (hK : K < 2^31) (hR0 : 0 < numLocalRank) (hR : numLocalRank < 2^31)
    (hbk : 0 < blockK) (hbk31 : blockK < 2^31)
    (hDiv : K / numLocalRank = kTiles * blockK)
    (hSum : K / numLocalRank + blockK - 1 < 2^31)
    (hpm : (pidM + 1) * blockM ≤ M) (hpn : (pidN + 1) * blockN ≤ N)
    (σ : DistState) :
    let kLocal := K / numLocalRank
    let w := k19CtaWorker r ctaIdx R
    let cLib := ctaLibraryWithTileOriginCopy w.mode w.support w.rounding
    let stmts := k19GemmComputeShape K numLocalRank blockM blockN blockK
    let f := k19GemmFrame R σ r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN
    let cur := Cursor.start f stmts k19Signals
    ∃ σ',
      (stmtsFx w stmts cLib).run f = .ok { f with memory := σ' } ∧
      cur.after w σ cLib = .ok { f with memory := σ' } ∧
      (∀ m < blockM, ∀ n < blockN,
        σ'.cell ⟨.global r, ⟨"C"⟩, (pidM * blockM + m) * N + (pidN * blockN + n)⟩ =
          k19FinalCell R σ r N kLocal blockM blockN blockK pidM pidN kTiles m n) ∧
      (∀ p, p ∉ k19GemmFootprint r ctaIdx N blockM blockN blockK pidM pidN →
        σ'.cell p = σ.cell p) ∧
      ((Cursor.program w k19Layout cLib).segment (.ok cur)).FootprintSound := by
  intro kLocal w cLib stmts f cur
  have hbnN : blockN ≤ N := by
    have : 1 * blockN ≤ (pidN + 1) * blockN := Nat.mul_le_mul_right blockN (Nat.succ_pos pidN)
    omega
  -- [12] T.clear(C_local)
  have hclear_pre : Ops.FillOk (.cta (prodCta r ctaIdx)) (regCLocal r ctaIdx blockM blockN)
      (MemCell.of .fp32 (BlockState.defaultCarrier .fp32)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [regCLocal, Accessible, Agent.within, Agent.cta?]
  have htopClr : (Statement.invoke `T.clear [.pos (.ident `C_local)]).tileOpAt .tileScale =
      .ok ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩ := rfl
  have hclear_cf : contractFor w.toContext f (.invoke `T.clear [.pos (.ident `C_local)])
      w.agent cLib = .ok (Ops.clearContract (.cta (prodCta r ctaIdx))
        (regCLocal r ctaIdx blockM blockN)) := by
    simp only [contractFor, w, k19CtaWorker, htopClr, cLib, ctaLibraryWithTileOriginCopy,
      Ops.libraryAt, Ops.gemmLibrary, Ops.reduceLibrary, Worker.agent,
      f, k19GemmFrame, k19GemmNames, bind, Except.bind]
    rfl
  let kClr := Ops.clearContract (.cta (prodCta r ctaIdx)) (regCLocal r ctaIdx blockM blockN)
  have hclear_run : kClr.run σ = some (kClr.effect σ) :=
    Ops.Contract.run_eq_some_of_pre kClr hclear_pre
  let σ1 := kClr.effect σ
  have h12 : (stmtFx w (.invoke `T.clear [.pos (.ident `C_local)]) cLib).run f =
      .ok { f with memory := σ1 } := by
    change (invokeFx w (.invoke `T.clear [.pos (.ident `C_local)]) cLib).run f = _
    dsimp only [invokeFx]
    rw [hclear_cf]
    simp only [applyContract, hclear_run, f, k19GemmFrame, kClr, σ1,
      bind, Except.bind, pure, Except.pure]
  have hFrameClr : ∀ p, p ∉ (regCLocal r ctaIdx blockM blockN).cells → σ1.cell p = σ.cell p :=
    fun p hp => (Ops.clearContract_sound (.cta (prodCta r ctaIdx)) _).frame hclear_run hp
  -- [13] T.Pipelined loop over k = 0 .. kTiles - 1
  let loopBody : List Statement :=
    [.invoke `T.copy
       [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                         .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
        .pos (.ident `A_shared)],
     .invoke `T.copy
       [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                         .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
        .pos (.ident `B_shared)],
     .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]]
  have hKtEq : (K / numLocalRank + blockK - 1) / blockK = kTiles := by
    rw [hDiv]
    have h1 : kTiles * blockK + blockK - 1 = blockK * kTiles + (blockK - 1) := by
      rw [Nat.mul_comm]; omega
    rw [h1, Nat.mul_add_div hbk, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have hlp : Exec.loopPlan { f with memory := σ1 }
      ⟨.pipelined (.integer 3),
       [⟨`k, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                           .pos (.integer blockK)],
         .integer 1⟩],
       loopBody⟩ =
      .ok ((List.range kTiles).map fun k => [(`k, Expr.Scalar.integer (k : Int))]) := by
    have h := loopPlan_pipelined_ceildiv_div { f with memory := σ1 } `k loopBody
      (K := K) (numLocalRank := numLocalRank) (blockK := blockK) (stages := 3)
      rfl hK hR0 hR hbk hbk31 hSum (by decide)
    rw [hKtEq] at h
    exact h
  -- Induct over t ≤ kTiles iterations of the loop
  have hLoopInd : ∀ t ≤ kTiles,
      ∃ σt,
        (Fx.iter (fun b => Fx.scope b (stmtsFx w loopBody cLib))
          ((List.range t).map fun (k : Nat) => [(`k, Expr.Scalar.integer (Int.ofNat k))])).run
            { f with memory := σ1 } = .ok { f with memory := σt } ∧
        (∀ p, p ∉ (regAShared r ctaIdx blockM blockK).cells →
              p ∉ (regBShared r ctaIdx blockK blockN).cells →
              p ∉ (regCLocal r ctaIdx blockM blockN).cells →
              σt.cell p = σ.cell p) ∧
        (∀ m < blockM, ∀ n < blockN,
          σt.cell ((regCLocal r ctaIdx blockM blockN).addrAt [m, n]) =
            Ops.accumCell .fp32
              (some (k19AccumReal R σ r N kLocal blockM blockN blockK pidM pidN t m n))) := by
    intro t ht
    induction t with
    | zero =>
      refine ⟨σ1, rfl, fun p _ _ hpC => hFrameClr p hpC, fun m hm n hn => ?_⟩
      have hmem : (regCLocal r ctaIdx blockM blockN).addrAt [m, n] ∈
          (regCLocal r ctaIdx blockM blockN).cells := by
        rw [Expr.mem_cells, Expr.Region.addrs]
        exact List.mem_map.2 ⟨[m, n],
          Expr.mem_indices.2 (by simp [regCLocal, Expr.Region.extents, Expr.denseAxes, Expr.inBounds, hm, hn]),
          rfl⟩
      rw [Ops.clearContract_read (.cta (prodCta r ctaIdx)) hclear_run hmem]
      rfl
    | succ t ih =>
      obtain ⟨σt, hrunT, hframeT, haccT⟩ := ih (Nat.le_of_succ_le ht)
      have hAeq : ∀ p ∈ (regA r M kLocal).cells, σt.cell p = σ.cell p := by
        intro p hp
        have hsp := Expr.Region.space_of_mem_cells hp
        simp only [regA] at hsp
        refine hframeT p (fun h => ?_) (fun h => ?_) (fun h => ?_)
        · have := Expr.Region.space_of_mem_cells h; simp [regAShared, hsp] at this
        · have := Expr.Region.space_of_mem_cells h; simp [regBShared, hsp] at this
        · have := Expr.Region.space_of_mem_cells h; simp [regCLocal, hsp] at this
      have hBeq : ∀ p ∈ (regB r kLocal N).cells, σt.cell p = σ.cell p := by
        intro p hp
        have hsp := Expr.Region.space_of_mem_cells hp
        simp only [regB] at hsp
        refine hframeT p (fun h => ?_) (fun h => ?_) (fun h => ?_)
        · have := Expr.Region.space_of_mem_cells h; simp [regAShared, hsp] at this
        · have := Expr.Region.space_of_mem_cells h; simp [regBShared, hsp] at this
        · have := Expr.Region.space_of_mem_cells h; simp [regCLocal, hsp] at this
      have htk : (t + 1) * blockK ≤ kLocal := by
        change (t + 1) * blockK ≤ K / numLocalRank
        rw [hDiv]
        exact Nat.mul_le_mul_right blockK ht
      obtain ⟨σnext, hstep, hframeStep, haccNext⟩ :=
        k19_cta_loop_step R r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN t
          hpm hpn htk σ σt hAeq hBeq haccT
      refine ⟨σnext, ?_, ?_, haccNext⟩
      · rw [Fx.iter_run, List.range_succ, List.map_append, List.foldlM_append, ← Fx.iter_run, hrunT]
        simp only [List.map_cons, List.map_nil, bind, Except.bind, List.foldlM_cons, List.foldlM_nil]
        have hstep' : (Fx.scope [(`k, Expr.Scalar.integer (Int.ofNat t))]
            (stmtsFx w loopBody cLib)).run
            (k19GemmFrame R σt r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN) =
            .ok { f with memory := σnext } := hstep
        rw [show { f with memory := σt } =
            k19GemmFrame R σt r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN from rfl,
          hstep']
        rfl
      · intro p hpA hpB hpC
        rw [hframeStep p hpA hpB hpC, hframeT p hpA hpB hpC]
  obtain ⟨σ2, hloopIter, hFrameLoop, hAccFinal⟩ := hLoopInd kTiles (Nat.le_refl kTiles)
  have h13 : (stmtFx w
      (.loop [`k] `T.Pipelined
        [.pos (.call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                                 .pos (.integer blockK)]),
         .keyword `num_stages (.integer 3)]
        loopBody) cLib).run { f with memory := σ1 } = .ok { f with memory := σ2 } := by
    have hlf : (Statement.loop [`k] `T.Pipelined
        [.pos (.call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                                 .pos (.integer blockK)]),
         .keyword `num_stages (.integer 3)]
        loopBody).loopForm =
      .ok ⟨.pipelined (.integer 3),
        [⟨`k, .integer 0,
          .call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                            .pos (.integer blockK)],
          .integer 1⟩], loopBody⟩ := rfl
    simp only [stmtFx, hlf, Fx.cond, hlp, bind, Except.bind]
    have hmapEq : ∀ xs : List Nat,
        List.map (fun (k : Int) => [(`k, Expr.Scalar.integer k)])
          (List.flatMap (fun (a : Nat) => (pure (a : Int) : List Int)) xs) =
        List.map (fun (k : Nat) => [(`k, Expr.Scalar.integer (Int.ofNat k))]) xs := by
      intro xs
      induction xs with
      | nil => rfl
      | cons a xs ih =>
        simp only [List.flatMap_cons, List.map_append, ih]
        rfl
    rw [hmapEq (List.range kTiles)]
    exact hloopIter
  -- [14] T.copy(C_local, C_shared)
  have hSrc14 : Ops.copySide .tileLang f.names (some (.ident `C_local)) (some (.ident `C_shared)) =
      .ok (regCLocal r ctaIdx blockM blockN) := copySide_ident_ok .tileLang rfl _
  have hDst14 : Ops.copySide .tileLang f.names (some (.ident `C_shared)) (some (.ident `C_local)) =
      .ok (regCShared r ctaIdx blockM blockN) := copySide_ident_ok .tileLang rfl _
  have htop14 : (Statement.invoke `T.copy
      [.pos (.ident `C_local), .pos (.ident `C_shared)]).tileOpAt .tileScale =
      .ok ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared)),
        (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
        (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
  have hBuild14 : contractFor w.toContext { f with memory := σ2 }
      (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) w.agent cLib =
      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
        (regCLocal r ctaIdx blockM blockN) (regCShared r ctaIdx blockM blockN)) := by
    have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) f.names
      (c := ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared)),
        (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
        (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩)
      rfl rfl hSrc14 hDst14 (by simp [regCLocal, Expr.denseAxes])
    simp only [contractFor, w, k19CtaWorker, htop14, cLib, ctaLibraryWithTileOriginCopy,
      Worker.agent, bind, Except.bind]
    exact hb
  have hAdm14 : Ops.copyAdmits (.cta (prodCta r ctaIdx))
      (regCLocal r ctaIdx blockM blockN) (regCShared r ctaIdx blockM blockN) = Bool.true :=
    copyAdmits_sub2_to_dense2 (bM := blockM) (bN := blockN) (stride := blockN)
      (by simp [Ops.copySpace, regCLocal])
      (by simp [Ops.copySpace, regCShared])
      (by simp [regCLocal, regCShared])
      (by simp [Ops.copyDTypes, Ops.castDType, regCLocal, regCShared])
      (by simp [regCLocal, Expr.denseAxes]) rfl
      (by simp [Ops.isFragment, regCLocal, regCShared])
  let k14 := Ops.copyContract R (.cta (prodCta r ctaIdx))
    (regCLocal r ctaIdx blockM blockN) (regCShared r ctaIdx blockM blockN)
  have hRun14 : k14.run σ2 = some (k14.effect σ2) := Ops.Contract.run_eq_some_of_pre k14 hAdm14
  let σ3 := k14.effect σ2
  have h14 : (stmtFx w (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) cLib).run
      { f with memory := σ2 } = .ok { f with memory := σ3 } := by
    simp [stmtFx, invokeFx, hBuild14, applyContract, hRun14, k14, σ3,
      bind, Except.bind, pure, Except.pure]
  have hFrame14 : ∀ p, p ∉ (regCShared r ctaIdx blockM blockN).cells → σ3.cell p = σ2.cell p :=
    fun p hp => (Ops.copyContract_sound R (.cta (prodCta r ctaIdx)) _ _).frame hRun14
      (fun hw => hp (Ops.copyContract_writes_subset R (.cta (prodCta r ctaIdx)) _ _ σ2 hw))
  -- [15] T.copy(C_shared, C[pid_m * blockM, pid_n * blockN])
  have hSelC : (regC r M N).select
      [.range (some ((pidM * blockM : Nat) : Int)) (some (((pidM * blockM : Nat) : Int) + blockM)),
       .range (some ((pidN * blockN : Nat) : Int)) (some (((pidN * blockN : Nat) : Int) + blockN))] =
      .ok (k19SliceC r N blockM blockN pidM pidN) := by
    have h := select_range2_dense ⟨.global r, ⟨"C"⟩, 0⟩ M N
      (pidM * blockM) blockM (pidN * blockN) blockN .fp16 Bool.false
      (by nlinarith) (by nlinarith)
    simpa [regC, k19SliceC, Nat.zero_add] using h
  have hSrc15 : Ops.copySide .tileLang f.names (some (.ident `C_shared))
      (some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])) =
      .ok (regCShared r ctaIdx blockM blockN) := copySide_ident_ok .tileLang rfl _
  have hDst15 : Ops.copySide .tileLang f.names
      (some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]))
      (some (.ident `C_shared)) = .ok (k19SliceC r N blockM blockN pidM pidN) := by
    refine copySide_origin2_ok (bufName := `C) (tileName := `C_shared)
      (buf := regC r M N) (tile := regCShared r ctaIdx blockM blockN)
      (i0 := ((pidM * blockM : Nat) : Int)) (i1 := ((pidN * blockN : Nat) : Int))
      (t0 := blockM) (t1 := blockN) rfl rfl (by simp [regCShared, Expr.Region.extents, Expr.denseAxes])
      ?_ ?_ hSelC
    · simpa [Nat.cast_mul] using
        (evalIndexInt_mul_const (names := f.names) (v := `pid_m) (val := pidM) (c := blockM) rfl)
    · simpa [Nat.cast_mul] using
        (evalIndexInt_mul_const (names := f.names) (v := `pid_n) (val := pidN) (c := blockN) rfl)
  have htop15 : (Statement.invoke `T.copy
      [.pos (.ident `C_shared),
       .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])]).tileOpAt .tileScale =
      .ok ⟨`T.copy,
        [(`src, some (.ident `C_shared)),
         (`dst, some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                 .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])),
         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
  have hBuild15 : contractFor w.toContext { f with memory := σ3 }
      (.invoke `T.copy
        [.pos (.ident `C_shared),
         .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])])
      w.agent cLib =
      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
        (regCShared r ctaIdx blockM blockN) (k19SliceC r N blockM blockN pidM pidN)) := by
    have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) f.names
      (c := ⟨`T.copy,
        [(`src, some (.ident `C_shared)),
         (`dst, some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                 .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])),
         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩)
      rfl rfl hSrc15 hDst15 (by simp [regCShared, Expr.denseAxes])
    simp only [contractFor, w, k19CtaWorker, htop15, cLib, ctaLibraryWithTileOriginCopy,
      Worker.agent, bind, Except.bind]
    exact hb
  have hAdm15 : Ops.copyAdmits (.cta (prodCta r ctaIdx))
      (regCShared r ctaIdx blockM blockN) (k19SliceC r N blockM blockN pidM pidN) = Bool.true :=
    copyAdmits_dense2_to_sub2 (bM := blockM) (bN := blockN) (stride := N)
      (by simp [Ops.copySpace, regCShared])
      (by simp [Ops.copySpace, k19SliceC, prodCta])
      (by simp [regCShared, k19SliceC])
      (by simp [Ops.copyDTypes, regCShared, k19SliceC])
      rfl rfl hbnN (by simp [Ops.isFragment, regCShared, k19SliceC])
  let k15 := Ops.copyContract R (.cta (prodCta r ctaIdx))
    (regCShared r ctaIdx blockM blockN) (k19SliceC r N blockM blockN pidM pidN)
  have hRun15 : k15.run σ3 = some (k15.effect σ3) := Ops.Contract.run_eq_some_of_pre k15 hAdm15
  let σ4 := k15.effect σ3
  have h15 : (stmtFx w
      (.invoke `T.copy
        [.pos (.ident `C_shared),
         .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                          .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])])
      cLib).run { f with memory := σ3 } = .ok { f with memory := σ4 } := by
    simp [stmtFx, invokeFx, hBuild15, applyContract, hRun15, k15, σ4,
      bind, Except.bind, pure, Except.pure]
  have hFrame15 : ∀ p, p ∉ (k19SliceC r N blockM blockN pidM pidN).cells → σ4.cell p = σ3.cell p :=
    fun p hp => (Ops.copyContract_sound R (.cta (prodCta r ctaIdx)) _ _).frame hRun15
      (fun hw => hp (Ops.copyContract_writes_subset R (.cta (prodCta r ctaIdx)) _ _ σ3 hw))
  have hStmts : (stmtsFx w stmts cLib).run f = .ok { f with memory := σ4 } := by
    simp only [stmts, k19GemmComputeShape, stmtsFx, Fx.seq, Fx.ok, bind, Except.bind]
    rw [h12]
    dsimp only
    rw [h13]
    dsimp only
    rw [h14]
    dsimp only
    rw [h15]
  have hPrefix : cur.localPrefix = .ok stmts := by
    have hno : Macro.anyNestedList (Cursor.site cur.signals) stmts = Bool.false := rfl
    have hcode : cur.code = stmts := rfl
    simp only [Cursor.localPrefix, hcode, hno, Bool.false_eq_true, ↓reduceIte]
  refine ⟨σ4, hStmts, ?_, ?_, ?_, ?_⟩
  · dsimp only [Cursor.after, Cursor.effect]
    rw [hPrefix]
    simp only [cur, Cursor.start, LocalWord.writeback, Fx.seq, Fx.ok, Cursor.frame,
      w, k19CtaWorker, bind, Except.bind]
    exact hStmts
  · intro m hm n hn
    have hselCL := select_dense2_point (base := ⟨.fragment (prodCta r ctaIdx), ⟨"C_local"⟩, 0⟩)
      (bM := blockM) (bN := blockN) (dt := .fp32) (i64 := Bool.false) hm hn
    have hselCS := select_dense2_point (base := ⟨.shared (prodCta r ctaIdx), ⟨"C_shared"⟩, 0⟩)
      (bM := blockM) (bN := blockN) (dt := .fp16) (i64 := Bool.false) hm hn
    have hselCG := select_sub2_point (base := ⟨.global r, ⟨"C"⟩, pidM * blockM * N + pidN * blockN⟩)
      (bM := blockM) (bN := blockN) (stride := N) (dt := .fp16) (i64 := Bool.false) hm hn
    have hread14 := Ops.copyContract_read_store R (.cta (prodCta r ctaIdx))
      (sf := .fp32) (df := .fp16) rfl rfl (by simp [Ops.isFragment, regCShared])
      hRun14 (idx := [m, n]) hselCL hselCS
    have hread15 := Ops.copyContract_read_store R (.cta (prodCta r ctaIdx))
      (sf := .fp16) (df := .fp16) rfl rfl (by simp [Ops.isFragment, k19SliceC])
      hRun15 (idx := [m, n]) hselCS hselCG
    have hoffC : pidM * blockM * N + pidN * blockN + m * N + n =
        (pidM * blockM + m) * N + (pidN * blockN + n) := by ring
    have hCLaddr : (regCLocal r ctaIdx blockM blockN).addrAt [m, n] =
        ⟨.fragment (prodCta r ctaIdx), ⟨"C_local"⟩, 0 + m * blockN + n⟩ := by
      simp [regCLocal, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes]
    rw [← hoffC]
    change σ4.cell ⟨.global r, ⟨"C"⟩, pidM * blockM * N + pidN * blockN + m * N + n⟩ = _
    rw [hread15, hread14, ← hCLaddr, hAccFinal m hm n hn]
    simp [k19FinalCell, Ops.accumCell, Ops.readFloat, Ops.floatCell,
      VeriTile.Triton.MemCell.readAs, VeriTile.Triton.MemCell.of,
      VeriTile.Triton.FloatDType.toTileDType, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.FloatDType.ofWithBot]
  · intro p hp
    simp only [k19GemmFootprint, Set.mem_union, not_or] at hp
    obtain ⟨⟨⟨⟨hpA, hpB⟩, hpCL⟩, hpCS⟩, hpCG⟩ := hp
    rw [hFrame15 p hpCG, hFrame14 p hpCS, hFrameLoop p hpA hpB hpCL]
  · refine ctaLibraryWithTileOriginCopy_cursor_sound (ctx := w) (by intro a ha; cases ha)
      k19Layout (.ok cur) ?_
    intro p hp
    cases hp
    exact k19GemmNames_scoped_cta r ctaIdx M N kLocal numLocalRank blockM blockN blockK pidM pidN

/-- Direct instantiation to test-shapes verbatim K19 `k19GemmCompute` (`512 x 256 x 128`,
`num_local_rank = 2`, `block_M = 128`, `block_N = 128`, `block_K = 32`, `kTiles = 2`), extracted
directly from `References.program.bind k19Bindings`, for arbitrary rank `r`, CTA `ctaIdx`,
`pidM < 4`, `pidN < 2`, rounding `R`, and initial state `σ`. -/
theorem k19_full_scale_cta_gemm_compute
    (R : RoundingModel) (r : Rank) (ctaIdx pidM pidN : Nat)
    (hpm : pidM < 4) (hpn : pidN < 2) (σ : DistState) :
    let w := k19CtaWorker r ctaIdx R
    let cLib := ctaLibraryWithTileOriginCopy w.mode w.support w.rounding
    let f := k19GemmFrame R σ r ctaIdx 512 256 64 2 128 128 32 pidM pidN
    let cur := Cursor.start f k19GemmCompute k19Signals
    ∃ σ',
      (stmtsFx w k19GemmCompute cLib).run f = .ok { f with memory := σ' } ∧
      cur.after w σ cLib = .ok { f with memory := σ' } ∧
      (∀ m < 128, ∀ n < 128,
        σ'.cell ⟨.global r, ⟨"C"⟩, (pidM * 128 + m) * 256 + (pidN * 128 + n)⟩ =
          k19FinalCell R σ r 256 64 128 128 32 pidM pidN 2 m n) ∧
      (∀ p, p ∉ k19GemmFootprint r ctaIdx 256 128 128 32 pidM pidN →
        σ'.cell p = σ.cell p) ∧
      ((Cursor.program w k19Layout cLib).segment (.ok cur)).FootprintSound := by
  have h := k19_cta_gemm_compute_symbolic R r ctaIdx 512 256 128 2 128 128 32 2 pidM pidN
    (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by omega) (by omega) σ
  simpa [k19_gemm_compute_extracted.2.2.1] using h

/-! ## Section 5: Concrete Zero-Binder Witness (`k19SmallGemmCompute`) & CTA-to-Sync-Tail Seam -/

private theorem cell_putCell_ite (σ : DistState) (p q : Addr) (v : MemCell) :
    (σ.putCell p v).cell q = if q = p then v else σ.cell q := by
  by_cases h : q = p
  · subst h; simp
  · simp [h, DistState.cell_putCell_ne]

/-- Concrete initial memory for the `4 x 4 x 8` (`kLocal = 4`, `kTiles = 2`) zero-binder witness:
- Tile `pid_m = 0` of `A` (`2 x 4` across `k = 0` and `k = 1`):
  `A[0, :] = [1, 2, 1, 0]`, `A[1, :] = [3, 4, 0, 1]`
- Tile `pid_n = 0` of `B` (`4 x 2` across `k = 0` and `k = 1`):
  `B[0..1, 0..1] = [[5, 6], [7, 8]]`, `B[2..3, 0..1] = [[10, 20], [30, 40]]`
  giving `A_tile * B_tile = [[1*5 + 2*7 + 1*10 + 0*30, 1*6 + 2*8 + 1*20 + 0*40],
                             [3*5 + 4*7 + 0*10 + 1*30, 3*6 + 4*8 + 0*20 + 1*40]]
                           = [[29, 42], [73, 90]]`.
- Sentinel values in untouched tile `C[2, 2]` (`99`) and `counter_signal_buf[0]` (`7`). -/
noncomputable def k19SmallInitMem : DistState :=
  let s0 : DistState := { DistState.single default with numRanks := 2 }
  let putA (s : DistState) (row col : Nat) (v : ℝ) :=
    s.putCell ⟨.global 0, ⟨"A"⟩, row * 4 + col⟩ (Ops.floatCell .fp16 (some v))
  let putB (s : DistState) (row col : Nat) (v : ℝ) :=
    s.putCell ⟨.global 0, ⟨"B"⟩, row * 4 + col⟩ (Ops.floatCell .fp16 (some v))
  let s1 := putA (putA (putA (putA s0 0 0 1) 0 1 2) 0 2 1) 0 3 0
  let s2 := putA (putA (putA (putA s1 1 0 3) 1 1 4) 1 2 0) 1 3 1
  let s3 := putB (putB (putB (putB s2 0 0 5) 0 1 6) 1 0 7) 1 1 8
  let s4 := putB (putB (putB (putB s3 2 0 10) 2 1 20) 3 0 30) 3 1 40
  let s5 := s4.putCell ⟨.global 0, ⟨"C"⟩, 2 * 4 + 2⟩ (Ops.floatCell .fp16 (some 99))
  s5.putCell (counterAddr 0 0) (.of .nat 7)

/-- Concrete zero-binder non-vacuity witness executing verbatim `k19SmallGemmCompute` (extracted
from `References.program.bind k19SmallBindings`) across both `T.Pipelined` K-tiles (`k = 0, 1`)
under `TileOriginCopy.ctaLibraryWithTileOriginCopy`, checking all four numeric entries of the
`2 x 2` output tile `C[0:2, 0:2]` (`[[29, 42], [73, 90]]`) and untouched sentinel cells in
`C[2, 2]` (`99`) and `counter_signal_buf[0]` (`7`). -/
theorem k19_small_concrete_gemm_witness :
    let w := k19CtaWorker 0 0 .triv
    let cLib := ctaLibraryWithTileOriginCopy w.mode w.support w.rounding
    let f := k19GemmFrame .triv k19SmallInitMem 0 0 4 4 4 2 2 2 2 0 0
    ∃ σ',
      (stmtsFx w k19SmallGemmCompute cLib).run f = .ok { f with memory := σ' } ∧
      σ'.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = Ops.floatCell .fp16 (some 29) ∧
      σ'.cell ⟨.global 0, ⟨"C"⟩, 1⟩ = Ops.floatCell .fp16 (some 42) ∧
      σ'.cell ⟨.global 0, ⟨"C"⟩, 4⟩ = Ops.floatCell .fp16 (some 73) ∧
      σ'.cell ⟨.global 0, ⟨"C"⟩, 5⟩ = Ops.floatCell .fp16 (some 90) ∧
      σ'.cell ⟨.global 0, ⟨"C"⟩, 10⟩ = Ops.floatCell .fp16 (some 99) ∧
      σ'.cell (counterAddr 0 0) = .of .nat 7 := by
  intro w cLib f
  have h := k19_cta_gemm_compute_symbolic .triv 0 0 4 4 8 2 2 2 2 2 0 0
    (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) k19SmallInitMem
  rw [← k19_gemm_compute_extracted.2.2.2.1] at h
  obtain ⟨σ', hrun, -, hcells, hframe, -⟩ := h
  have hc00 : σ'.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = k19FinalCell .triv k19SmallInitMem 0 4 4 2 2 2 0 0 2 0 0 :=
    hcells 0 (by decide) 0 (by decide)
  have hc01 : σ'.cell ⟨.global 0, ⟨"C"⟩, 1⟩ = k19FinalCell .triv k19SmallInitMem 0 4 4 2 2 2 0 0 2 0 1 :=
    hcells 0 (by decide) 1 (by decide)
  have hc10 : σ'.cell ⟨.global 0, ⟨"C"⟩, 4⟩ = k19FinalCell .triv k19SmallInitMem 0 4 4 2 2 2 0 0 2 1 0 :=
    hcells 1 (by decide) 0 (by decide)
  have hc11 : σ'.cell ⟨.global 0, ⟨"C"⟩, 5⟩ = k19FinalCell .triv k19SmallInitMem 0 4 4 2 2 2 0 0 2 1 1 :=
    hcells 1 (by decide) 1 (by decide)
  have hnotC10 : (⟨.global 0, ⟨"C"⟩, 10⟩ : Addr) ∉ k19GemmFootprint 0 0 4 2 2 2 0 0 := by
    simp only [k19GemmFootprint, Set.mem_union, not_or]
    refine ⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regAShared] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regBShared] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCLocal] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCShared] at this
    · intro hm
      rw [Expr.mem_cells] at hm
      revert hm; decide
  have hnotSig : counterAddr 0 0 ∉ k19GemmFootprint 0 0 4 2 2 2 0 0 := by
    simp only [k19GemmFootprint, Set.mem_union, not_or]
    refine ⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regAShared, counterAddr] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regBShared, counterAddr] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCLocal, counterAddr] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCShared, counterAddr] at this
    · intro hm
      rw [Expr.mem_cells] at hm
      revert hm; decide
  refine ⟨σ', hrun, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hc00]
    simp only [k19FinalCell, k19AccumReal, k19LoadA, k19LoadB,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    simp only [k19SmallInitMem, counterAddr, cell_putCell_ite]
    simp [Ops.readFloat, Ops.floatCell, RoundingModel.triv,
      VeriTile.Triton.MemCell.readAs, VeriTile.Triton.MemCell.of,
      VeriTile.Triton.FloatDType.toTileDType, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.FloatDType.ofWithBot]
    norm_num
  · rw [hc01]
    simp only [k19FinalCell, k19AccumReal, k19LoadA, k19LoadB,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    simp only [k19SmallInitMem, counterAddr, cell_putCell_ite]
    simp [Ops.readFloat, Ops.floatCell, RoundingModel.triv,
      VeriTile.Triton.MemCell.readAs, VeriTile.Triton.MemCell.of,
      VeriTile.Triton.FloatDType.toTileDType, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.FloatDType.ofWithBot]
    norm_num
  · rw [hc10]
    simp only [k19FinalCell, k19AccumReal, k19LoadA, k19LoadB,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    simp only [k19SmallInitMem, counterAddr, cell_putCell_ite]
    simp [Ops.readFloat, Ops.floatCell, RoundingModel.triv,
      VeriTile.Triton.MemCell.readAs, VeriTile.Triton.MemCell.of,
      VeriTile.Triton.FloatDType.toTileDType, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.FloatDType.ofWithBot]
    norm_num
  · rw [hc11]
    simp only [k19FinalCell, k19AccumReal, k19LoadA, k19LoadB,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    simp only [k19SmallInitMem, counterAddr, cell_putCell_ite]
    simp [Ops.readFloat, Ops.floatCell, RoundingModel.triv,
      VeriTile.Triton.MemCell.readAs, VeriTile.Triton.MemCell.of,
      VeriTile.Triton.FloatDType.toTileDType, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.FloatDType.ofWithBot]
    norm_num
  · rw [hframe _ hnotC10]
    simp [k19SmallInitMem, counterAddr, cell_putCell_ite]
  · rw [hframe _ hnotSig]
    simp [k19SmallInitMem, counterAddr]

/-- Exact CTA-to-sync-tail architectural seam blocker: when K19's post-GEMM sync statement
`val[0] = T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")` (`k19AtomStmt`)
is resolved under a `.cta` worker (`k19CtaWorker`), it fails closed because `val[0]` requires a
`.thread` agent (`"atomic result needs a thread"`, `Cursor.lean:292`), and `LocalWord.writeback`
on a `.cta` worker likewise fails closed with `"atomic result needs a thread"`. -/
theorem k19_cta_sync_tail_seam_blocker (r : Rank) (ctaIdx : Nat) (R : RoundingModel)
    (σ : DistState) :
    let w := k19CtaWorker r ctaIdx R
    let q := Cursor.start
      ⟨.single default, k19Names r ctaIdx 0 2 0 2 2, k19Fixed, none⟩
      [k19GuardBranch] k19Signals
    q.resolveCutWithUint32GuardAndStore k19AtomStmt w.agent k19Layout =
      .error "atomic result needs a thread" ∧
    (LocalWord.writeback w (some ⟨k19ValAddr r ctaIdx 0, BitVec.ofNat 32 0⟩)).run (q.frame σ) =
      .error "atomic result needs a thread" := by
  intro w q
  exact ⟨by with_unfolding_all rfl, rfl⟩

/-! ## Axiom and trust-assumption checks -/

#axiomsClean k19_gemm_compute_extracted
#axiomsClean k19_thread_contiguous_first_blocker_and_refusals
#axiomsClean k19_cta_existing_library_first_blocker
#axiomsClean k19_cta_gemm_compute_symbolic
#axiomsClean k19_full_scale_cta_gemm_compute
#axiomsClean k19_small_concrete_gemm_witness
#axiomsClean k19_cta_sync_tail_seam_blocker

/--
info: Trust assumptions used by k19_thread_contiguous_first_blocker_and_refusals:
  none
-/
#guard_msgs in #print_trust_assumptions k19_thread_contiguous_first_blocker_and_refusals
/--
info: Trust assumptions used by k19_cta_existing_library_first_blocker:
  none
-/
#guard_msgs in #print_trust_assumptions k19_cta_existing_library_first_blocker
/--
info: Trust assumptions used by k19_cta_gemm_compute_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions k19_cta_gemm_compute_symbolic
/--
info: Trust assumptions used by k19_full_scale_cta_gemm_compute:
  none
-/
#guard_msgs in #print_trust_assumptions k19_full_scale_cta_gemm_compute
/--
info: Trust assumptions used by k19_small_concrete_gemm_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k19_small_concrete_gemm_witness
/--
info: Trust assumptions used by k19_cta_sync_tail_seam_blocker:
  none
-/
#guard_msgs in #print_trust_assumptions k19_cta_sync_tail_seam_blocker

end VeriTile.Bench.TileScaleK19GemmRS.GemmComputeLink
