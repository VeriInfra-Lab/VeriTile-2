import bench.tilelang.k19_gemm_rs.GeneratedSyncLink
import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Exec.Cta
import VeriTile.TileLang.DSL.Macro

/-! #2596 follow-up to `GeneratedSyncLink.lean`: verbatim K19 sync-tail prefix execution and exact
refusals on `bench/tilelang/k19_gemm_rs/References.lean` (`gemm_kernel.main`,
`gemm_rs_producer.py:29-65`).

Replaces the 3-statement synthetic prefix used in `GeneratedSyncLink.k19LaunchBody`
(`segment = 0; num_pid_n = 2; tiled_m_size = 2`) with verbatim statements extracted directly from
`References.program` (both raw and `program.bind k19Bindings`), while recording every exact
fail-closed refusal that prevents executing the full 20-statement verbatim K19 kernel body under
the current `Nested.threadLaunchAtWithUint32GuardAndStore` / `Ops.threadLibraryAt` evaluators.

## Explicit inventory of hand-written parts (F1–F5)

Because front-end `ScaleArgs` extraction fails closed on `References.program`
(`ScaleArgs.ofSpecializedKernel` on the macro-stripped program returns `"unsupported dtype uint32"`,
proved in `k19_program_pipeline_refusals`), the launches and frames in this module include the
following hand-written parts:
- **Hand-written launch arguments (`mkK19Args`, `k19State2`):** `grid`, `threads`, `binders`, `cta`,
  `k19State2`, and the five global tensors are hand-built; `scatter_signal_buf` and
  `counter_signal_buf` (declared `T.uint32`) are hand-typed as `.nat` regions (matching
  `GeneratedSyncLink`'s hand-built `.nat` buffers; `.int` fails).
- **Section 3 symbolic frame (`k19SuffixNames`):** hand-builds `M`, `M_per_rank`, `block_M`,
  `num_pid_n`, `pid_m`, `tid`, the two signal buffers at `.nat`, and `val` (parametric values
  standing in for `[0..11]`), and fixes `M_per_rank = tiledMSize * blockM` and
  `M = numLocalRank * M_per_rank` (divisible shapes only).
- **Section 4A contiguous suffix (`k19SuffixArgs`):** although the statement list `[16..19]` has
  zero synthetic prefix statements, `k19SuffixArgs` hand-supplies `pid_m = 0`, `tid = tx`, and
  `num_pid_n = 2` as launch consts, plus a hand-built `val` tensor (`includeValTensor := true`),
  moving `#3139`'s 3-statement synthetic prefix into launch consts.
- **Section 4B non-contiguous maximal slice (`k19NonGemmArgs`):** `[0..7] ++ [9..11] ++ [16..19]`
  is non-contiguous; `pid_m_` (standing in for refused `[8]`) is hand-supplied via `k19NonGemmArgs`
  (`pid_m_ = 0` matches what `swizzle_2d(0, 4, 2)` would return, but is not derived — without it
  the slice fails with `unbound name pid_m_`). Dropping `[12..15]` omits `T.copy(C_shared, C[...])`
  (the C-tile write that the release `atom_add` publishes), so 4B makes no claim about C-data
  visibility and nothing proves dropping `[12..15]` leaves the sync tail unchanged.
- **Isolated out-of-order `[12..15]` probes (`k19_gemm_prefix_per_construct_refusals`):** each probe
  runs `k19PreSwizzle ++ [stmt]` with `[8..11]` skipped and hand-supplied `pid_m`/`pid_n`/`k`
  consts. The full body's real first blocker is `[8]` (`swizzle_2d`).

## Scope & boundaries (what runs verbatim vs. exact refusals)

1. **Exact verbatim AST inventory (`k19_program_bind_and_inventory`)**:
   `program.bind k19Bindings` succeeds (`M = 512, N = 256, K = 128, num_local_rank = 2,
   block_M = 128, block_N = 128, block_K = 32, threads = 128`, preserving default `dtype = T.float16`
   and `accum_dtype = T.float32`). Both `k19RawBody` and `k19BoundBody` have exactly 20 top-level
   statements inside `with T.Kernel(...) as (bid):`:
   - `[0..7]` (`k19PreSwizzle`): `local_rank = T.get_rank()`, all 5 `T.alloc_*` statements
     (`A_shared`, `B_shared`, `C_shared`, `C_local`, `val = T.alloc_local((1,), T.uint32)`),
     `num_pid_m = T.ceildiv(...)`, `num_pid_n = T.ceildiv(...)` — **all 8 run verbatim**.
   - `[8]` (`k19SwizzleStmt`): `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)` — **refused**
     (the real first blocker of the full 20-statement body).
   - `[9..11]` (`k19PostSwizzleCoords`): `pid_m_offset`, `pid_m`, `tid = T.get_thread_binding(0)` —
     **all 3 run verbatim**.
   - `[12..15]` (`k19GemmCompute`): `T.clear(C_local)`, `for k in T.Pipelined(...)` (with
     `T.copy(A[...], A_shared)`, `T.copy(B[...], B_shared)`, `T.gemm(A_shared, B_shared, C_local)`),
     `T.copy(C_local, C_shared)`, `T.copy(C_shared, C[...])` — **refused** in isolated out-of-order
     probes under per-thread `Ops.threadLibraryAt`.
   - `[16..19]` (`k19PostGemmSuffix` / `k19RawPostGemmSuffix`): **4 top-level statements**
     (`segment_start`, `segment_end`, `segment`, and `if segment <= segment_end: ...`), where
     statement `[19]`'s branch body holds **7 statements** (`m_start`, `m_end`, `tiled_m_start`,
     `tiled_m_end`, `tiled_m_size`, `val[0] = T.atom_add(...)`, and the guarded `if`) plus the
     nested `T.st(...)`, ending identically in `GeneratedSyncLink.k19SyncSeq`.

2. **Exact refusals on verbatim K19 (`k19_program_pipeline_refusals`,
   `k19_full_verbatim_body_first_refusal`, `k19_inlined_swizzle_still_refused`,
   `k19_gemm_prefix_per_construct_refusals`)**:
   - Program-level admission / macro expansion / `ScaleArgs` extraction refusals:
     `program.accepted = false`, `k19BoundProg.accepted = false`,
     `k19BoundProg.expand = .error "program outside the admitted TileLang syntax"`,
     `Exec.prepare k19BoundProg 0 = .error "program outside the admitted syntax"`,
     `ScaleArgs.ofProgram k19BoundProg ... = .error "program outside the admitted TileScale syntax"`,
     `ScaleArgs.ofSpecializedKernel k19BoundProg ... = .error "expand macros first"`, and with
     macros stripped, `ScaleArgs.ofSpecializedKernel` still fails with
     `.error "unsupported dtype uint32"` (on `scatter_signal_buf`).
   - Full 20-statement verbatim `k19BoundBody`: `[0..7]` succeed cleanly and statement `[8]`
     (`swizzle_2d`) is the exact first blocker, returning `.error "unsupported scalar expression"`
     and blocking the `Nested.threadLaunchAtWithUint32GuardAndStore` segment (`none`).
   - Direct `Macro.inlineBody` on `swizzle_2d` collides with `main` on locals ``[`pid_m, `pid_n]``
     and still fails execution at `coords = (pid_m, pid_n)` with
     `.error "unsupported scalar expression"`.
   - Isolated out-of-order probes under `Ops.threadLibraryAt` (`k19PreSwizzle ++ [stmt]` with
     `[8..11]` skipped and hand-supplied `pid_m`/`pid_n`/`k` consts): `[12]` `T.clear(C_local)`
     returns `.error Ops.fillPartitionFragmentRefusal`, while `[13]` `T.Pipelined` (at
     `T.copy(A[...], A_shared)`), `T.copy(B[...], B_shared)`, `[14]` `T.copy(C_local, C_shared)`,
     and `[15]` `T.copy(C_shared, C[...])` each return `.error Ops.threadCopyRefusal`. Meanwhile
     `[13][2]` `T.gemm(A_shared, B_shared, C_local)` builds a contract via `Exec.contractFor` under
     `Ops.supportConservative`.

3. **Symbolic execution of the contiguous verbatim post-GEMM suffix (`k19RawPostGemmSuffix` =
   `k19RawBody.drop 16`)**:
   Drives the 4 top-level verbatim post-GEMM statements (whose `[19]` branch holds 7 statements plus
   the nested `T.st`) directly from `References.program` through
   `Nested.programWithUint32GuardAndStore` from the hand-built parametric frame `k19SuffixNames`
   (standing in for `[0..11]`, fixing divisible `M_per_rank = tiledMSize * blockM` and
   `M = numLocalRank * M_per_rank < 2^31`), for arbitrary rank `r`, CTA `ctaIdx`, warp/thread
   `(g, t)`, `pidM < numLocalRank * tiledMSize`, `1 ≤ numPidN * tiledMSize < 2^31`, `old < 2^31`,
   and arbitrary `σ` / `lib` — proving exact Step-1/Step-2 S4 event equality with
   `Proofs.prodAddEmit` / `Proofs.prodSignalEmit`, `iff` last-arriver firing for `tid = 0`,
   zero-event termination for `tid ≥ 1`, transfer of `Proofs.upstream_release_only_atom_add_no_sync`,
   and closed `FootprintSound`.

4. **Concrete `Nested.threadLaunchAtWithUint32GuardAndStore` witnesses & fail-closed negative
   controls**:
   - **4A** — Contiguous verbatim post-GEMM suffix `k19BoundBody.drop 16` (`[16..19]`, 4 top-level
     statements with 7 branch statements plus the nested `T.st`; zero synthetic prefix statements in
     the body, with `pid_m = 0`, `tid = tx`, `num_pid_n = 2` hand-supplied as launch consts and a
     hand-built `val` tensor at `.nat` via `k19SuffixArgs`): last-arriver, non-last-arriver,
     inactive-thread (`tid = 1`), and closed `FootprintSound`.
   - **4B** — Non-contiguous maximal executable verbatim slice `[0..7] ++ [9..11] ++ [16..19]`
     (omitting refused `[8]` `swizzle_2d` and `[12..15]` GEMM compute including
     `T.copy(C_shared, C[...])`; `val = T.alloc_local((1,), T.uint32)` allocates at runtime with no
     hand-built `val` tensor, while `pid_m_` is hand-supplied via `k19NonGemmArgs` and not derived
     from `swizzle_2d`; makes no claim about C-data visibility and does not prove that dropping
     `[12..15]` leaves the sync tail unchanged): rank-0 (`segment = 1`), rank-1 (`segment = 0`),
     non-last-arriver, inactive-thread (`tx = 1`), and closed `FootprintSound`.
   - Five fail-closed negative controls on missing bindings, out-of-range segments, upper-half
     `uint32` values, rank-count mismatch, and non-`uint32` result cell dtypes.

This file does NOT claim full-kernel execution of `gemm_kernel.main`; `[8]` (`swizzle_2d`) is the
first blocker on the full body, and `[12..15]` (per-thread fragment clear and shared/global copies)
are refused in isolated probes above. -/

namespace VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleK19GemmRS VeriTile.Bench.TileScaleK19GemmRS.Proofs
open VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink
open VeriTile.Triton (MemCell TileDType)

/-! ## Section 1: Exact Verbatim AST Inventory & Decomposition of `References.program` -/

/-- Concrete factory parameter bindings for K19 (`M = 512, N = 256, K = 128, num_local_rank = 2,
block_M = 128, block_N = 128, block_K = 32, threads = 128`, retaining default `persistent = False`,
`dtype = T.float16`, `accum_dtype = T.float32`, yielding `M_per_rank = 256`, `num_pid_m = 4`,
`num_pid_n = 2`, `tiled_m_size = 2`, and `K = num_pid_n * tiled_m_size = 4`). -/
def k19Bindings : Bindings :=
  [(`M, .integer 512),
   (`N, .integer 256),
   (`K, .integer 128),
   (`num_local_rank, .integer 2),
   (`block_M, .integer 128),
   (`block_N, .integer 128),
   (`block_K, .integer 32),
   (`threads, .integer 128)]

/-- Bound K19 `Program` produced by `References.program.bind k19Bindings`. -/
def k19BoundProg : Program :=
  match program.bind k19Bindings with
  | .ok p => p
  | .error _ => program

/-- Verbatim 20-statement kernel body extracted directly from unbound `References.program`. -/
def k19RawBody : List Statement :=
  (extractMainKernelBody program).getD []

/-- Verbatim 20-statement kernel body extracted directly from `k19BoundProg`. -/
def k19BoundBody : List Statement :=
  (extractMainKernelBody k19BoundProg).getD []

/-- Verbatim allocations extracted directly from `k19BoundProg.allocations`. -/
def k19BoundAllocs : List Allocation :=
  match k19BoundProg.allocations with
  | .ok als => als
  | .error _ => []

/-- Indices `[0..7]` of `k19BoundBody`: `local_rank = T.get_rank()`, all 5 `T.alloc_*` statements
(including `val = T.alloc_local((1,), T.uint32)`), `num_pid_m`, and `num_pid_n`. -/
def k19PreSwizzle : List Statement := k19BoundBody.take 8

/-- Index `[8]` of `k19BoundBody`: `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`. -/
def k19SwizzleStmt : Statement :=
  .assign (.unpack [`pid_m_, `pid_n])
    (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])

/-- Indices `[9..11]` of `k19BoundBody`: `pid_m_offset`, `pid_m`, and `tid = T.get_thread_binding(0)`. -/
def k19PostSwizzleCoords : List Statement := (k19BoundBody.drop 9).take 3

/-- Indices `[12..15]` of `k19BoundBody`: `T.clear(C_local)`, `for k in T.Pipelined(...)`,
`T.copy(C_local, C_shared)`, and `T.copy(C_shared, C[...])`. -/
def k19GemmCompute : List Statement := (k19BoundBody.drop 12).take 4

/-- Indices `[16..19]` of `k19BoundBody`: contiguous verbatim post-GEMM barrier suffix
(`segment_start`, `segment_end`, `segment`, `if segment <= segment_end: { ... }`). -/
def k19PostGemmSuffix : List Statement := k19BoundBody.drop 16

/-- Indices `[16..19]` of unbound `k19RawBody`: contiguous verbatim post-GEMM barrier suffix
retaining symbolic identifiers `M`, `block_M`, `M_per_rank`, `pid_m`, `tid`, `num_pid_n`. -/
def k19RawPostGemmSuffix : List Statement := k19RawBody.drop 16

/-- First 5 statements inside `if segment <= segment_end:` in `k19BoundProg`
(`m_start`, `m_end`, `tiled_m_start`, `tiled_m_end`, `tiled_m_size`), immediately preceding
`GeneratedSyncLink.k19SyncSeq`. -/
def k19SegmentTilingPrefix : List Statement :=
  ((extractSegmentBranchBody k19BoundProg).getD []).take 5

/-- Maximal executable verbatim statement slice of `k19BoundBody`: all 15 executable verbatim
statements (`[0..7] ++ [9..11] ++ [16..19]`), omitting only the refused `[8]` `swizzle_2d` call
and `[12..15]` per-thread GEMM compute block. -/
def k19ExecutableVerbatimSlice : List Statement :=
  k19PreSwizzle ++ k19PostSwizzleCoords ++ k19PostGemmSuffix

/-- Statement `[12]` (`T.clear(C_local)`) from `k19BoundBody`. -/
def k19ClearStmt : Statement := (k19BoundBody.drop 12).headD .breakLoop

/-- Statement `[13]` (`for k in T.Pipelined(...)`) from `k19BoundBody`. -/
def k19PipelinedStmt : Statement := (k19BoundBody.drop 13).headD .breakLoop

/-- Inner statement `[13][1]` (`T.copy(B[k * 32, pid_n * 128], B_shared)`) of `k19PipelinedStmt`. -/
def k19CopyBStmt : Statement :=
  match k19PipelinedStmt with
  | .loop _ _ _ [_, b, _] => b
  | _ => .breakLoop

/-- Inner statement `[13][2]` (`T.gemm(A_shared, B_shared, C_local)`) of `k19PipelinedStmt`. -/
def k19GemmStmt : Statement :=
  match k19PipelinedStmt with
  | .loop _ _ _ [_, _, g] => g
  | _ => .breakLoop

/-- Statement `[14]` (`T.copy(C_local, C_shared)`) from `k19BoundBody`. -/
def k19CopyCLocalStmt : Statement := (k19BoundBody.drop 14).headD .breakLoop

/-- Statement `[15]` (`T.copy(C_shared, C[pid_m * 128, pid_n * 128])`) from `k19BoundBody`. -/
def k19CopyCGlobalStmt : Statement := (k19BoundBody.drop 15).headD .breakLoop

/-- Exact verbatim AST inventory & decomposition theorem for `References.program` and
`k19BoundProg`, proved purely by definitional equality. -/
theorem k19_program_bind_and_inventory :
    program.bind k19Bindings = .ok k19BoundProg ∧
    k19RawBody.length = 20 ∧
    k19BoundBody.length = 20 ∧
    k19BoundBody =
      k19PreSwizzle ++ [k19SwizzleStmt] ++ k19PostSwizzleCoords ++
        k19GemmCompute ++ k19PostGemmSuffix ∧
    k19PreSwizzle.length = 8 ∧
    k19PostSwizzleCoords.length = 3 ∧
    k19GemmCompute.length = 4 ∧
    k19PostGemmSuffix.length = 4 ∧
    k19RawPostGemmSuffix.length = 4 ∧
    extractSegmentBranchBody k19BoundProg = some (k19SegmentTilingPrefix ++ k19SyncSeq) ∧
    k19SegmentTilingPrefix.length = 5 ∧
    k19BoundProg.allocations = .ok k19BoundAllocs ∧
    k19BoundAllocs.map Allocation.name = [`A_shared, `B_shared, `C_shared, `C_local, `val] ∧
    (k19BoundProg.kernelContext.map fun kc => (kc.binders, kc.threads)) =
      .ok ([`bid], [.integer 128, .integer 1, .integer 1]) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## Section 2: Exact Program-Level, Full-Body, and Per-Construct Refusals -/

/-- Helper stripping `@T.macro` declarations from a factory `Program` to isolate downstream
refusals after macro removal. -/
def stripMacros (p : Program) : Program :=
  match p.definition with
  | .factory f _ prim ret => { p with definition := .factory f [] prim ret }
  | _ => p

/-- 2-rank initial `DistState` matching `num_local_rank = 2` in `k19Bindings`. -/
def k19State2 : DistState := { DistState.single default with numRanks := 2 }

/-- Hand-written `ScaleArgs` for rank `rank` (`< 2`), CTA `ctaIdx`, thread `tx` (`< 128`), because
front-end `ScaleArgs.ofSpecializedKernel` refuses `"unsupported dtype uint32"`. `grid`, `threads`,
`binders`, `cta`, and the five global K19 tensors (`A`, `B`, `scatter_signal_buf`,
`counter_signal_buf`, `C`) are hand-built, with `scatter_signal_buf` and `counter_signal_buf`
(declared `T.uint32`) hand-typed as `.nat` regions (matching `GeneratedSyncLink`'s hand-built `.nat`
buffers; `.int` fails), plus `k19BoundAllocs` from `k19BoundProg.allocations`. Optional
`includeValTensor` adds a hand-built `.nat` `val` tensor when running a suffix starting after
statement `[5]` (`val = T.alloc_local((1,), T.uint32)`). -/
def mkK19Args (rank ctaIdx tx : Nat) (extraConsts : List (Name × Expr.Scalar) := [])
    (includeValTensor : Bool := Bool.false) : ScaleArgs where
  rank := rank
  numRanks := 2
  cta := prodCta rank ctaIdx
  grid := [8]
  binders := [`bid]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors :=
    [(`A, .region ⟨⟨.global rank, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 64], .fp16, Bool.false⟩),
     (`B, .region ⟨⟨.global rank, ⟨"B"⟩, 0⟩, Expr.denseAxes [64, 256], .fp16, Bool.false⟩),
     (`scatter_signal_buf, .region ⟨scatterAddr rank 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`counter_signal_buf, .region ⟨counterAddr rank 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`C, .region ⟨⟨.global rank, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩)] ++
    (if includeValTensor then
      [(`val, .region ⟨k19ValAddr rank ctaIdx tx, Expr.denseAxes [1], .nat, Bool.false⟩)]
     else [])
  allocs := k19BoundAllocs
  signalRegion := k19Layout
  support := Ops.supportConservative
  consts := extraConsts

/-- Program-level admission, macro-expansion, preparation, and `ScaleArgs` extraction refusals on
verbatim `References.program` and `k19BoundProg`. Even if `@T.macro swizzle_2d` is stripped,
`ScaleArgs.ofSpecializedKernel` still fails closed on `T.uint32` tensor parameters because
`ScaleArgs.scaleRegion` delegates to `Params.dtypeNamed` (which lacks `uint32`). -/
theorem k19_program_pipeline_refusals :
    program.accepted = Bool.false ∧
    k19BoundProg.accepted = Bool.false ∧
    k19BoundProg.expand = .error "program outside the admitted TileLang syntax" ∧
    Exec.prepare k19BoundProg 0 = .error "program outside the admitted syntax" ∧
    ScaleArgs.ofProgram k19BoundProg 0 2 [0] [0, 0, 0] (fun _ => Bool.false)
      (support := Ops.supportConservative) =
      .error "program outside the admitted TileScale syntax" ∧
    ScaleArgs.ofSpecializedKernel k19BoundProg 0 2 [0] [0, 0, 0] (fun _ => Bool.false)
      (support := Ops.supportConservative) =
      .error "expand macros first" ∧
    ScaleArgs.ofSpecializedKernel (stripMacros k19BoundProg) 0 2 [0] [0, 0, 0] (fun _ => Bool.false)
      (support := Ops.supportConservative) =
      .error "unsupported dtype uint32" := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Exact first refusal on the full 20-statement verbatim `k19BoundBody`:
1. The first 8 verbatim statements (`k19PreSwizzle` = `[0..7]`) execute cleanly through
   `Nested.walkWithUint32GuardAndStore` under `Ops.threadLibraryAt`, binding `local_rank = 0`,
   `num_pid_m = 4`, `num_pid_n = 2`, and allocating thread-private `val` at `k19ValAddr 0 0 0`
   with dtype `.nat`.
2. Running the full 20-statement verbatim `k19BoundBody` hits statement `[8]`
   (`pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`) and fails closed with
   `.error "unsupported scalar expression"`.
3. In `Nested.threadLaunchAtWithUint32GuardAndStore`, the full verbatim body's segment is blocked
   (`none`) and `next` returns `.finish`. -/
theorem k19_full_verbatim_body_first_refusal (env : Dist.Launch Unit) :
    let a := mkK19Args 0 0 0
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ConcretePlan
    let threads : Agent → Option ScaleArgs :=
      fun ag => if ag = a.threadAgent then some a else none
    let L := Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
      threads k19BoundBody k19Signals
    ((do
      let c0 ← Nested.generatedStart a k19State2 k19PreSwizzle k19Signals none
      let (f, rest) ← (Nested.walkWithUint32GuardAndStore a.worker k19Layout c0 lib).run
        (c0.frame k19State2)
      return (f.names.lookup `local_rank, f.names.lookup `num_pid_m, f.names.lookup `num_pid_n,
        f.names.lookup `val |>.map (fun
          | Expr.Scalar.region r => some (r.base, r.dtype)
          | _ => none),
        rest.length)) =
      .ok (some (.integer 0), some (.integer 4), some (.integer 2),
        some (some (k19ValAddr 0 0 0, TileDType.nat)), 0)) ∧
    ((do
      let c0 ← Nested.generatedStart a k19State2 k19BoundBody k19Signals none
      (Nested.walkWithUint32GuardAndStore a.worker k19Layout c0 lib).run (c0.frame k19State2)) =
      .error "unsupported scalar expression") ∧
    ((L.start a.threadAgent).map fun pc0 =>
      (((L.program a.threadAgent).segment pc0).run k19State2,
       match (L.program a.threadAgent).next pc0 k19State2 with
       | .finish => Bool.true
       | _ => Bool.false)) =
      some (none, Bool.true) := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl'

/-- Local names of `swizzle_2d` in `k19BoundProg` that collide with names referenced by `main`
(checked by `Program.expand`). -/
def k19SwizzleCollidingLocals : List Name :=
  match k19BoundProg.definition with
  | .factory _ [swz] prim _ =>
    let primNames := [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C] ++
      Macro.stmtsRefs prim.body
    (Macro.rebindsList swz.body).filter primNames.contains
  | _ => []

/-- Direct `Macro.inlineBody` expansion of `swizzle_2d` into `k19BoundBody` (27 statements),
bypassing `Program.expand`'s mode and local-collision checks. -/
def k19InlinedSwizzleBody : List Statement :=
  match k19BoundProg.definition with
  | .factory _ [swz] prim _ =>
    let caller : Macro.Caller :=
      ⟨[`A, `B, `scatter_signal_buf, `counter_signal_buf, `C], prim.body, []⟩
    match Macro.inlineBody [swz] caller k19BoundBody with
    | .ok ss => ss
    | .error _ => []
  | _ => []

/-- Even bypassing `Program.expand`'s `.tileLang` mode check and local-name collision check
(where `swizzle_2d` rebinds ``[`pid_m, `pid_n]`` used in `main`), direct `Macro.inlineBody`
expansion produces `coords = (pid_m, pid_n); pid_m_, pid_n = coords` at indices 14–15, which still
fails closed at `coords = (pid_m, pid_n)` with `.error "unsupported scalar expression"`. -/
theorem k19_inlined_swizzle_still_refused :
    let a := mkK19Args 0 0 0
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ConcretePlan
    k19SwizzleCollidingLocals = [`pid_m, `pid_n] ∧
    k19InlinedSwizzleBody.length = 27 ∧
    (k19InlinedSwizzleBody.drop 14).take 2 =
      [.assign (.variable `coords) (.tuple [.ident `pid_m, .ident `pid_n]),
       .assign (.unpack [`pid_m_, `pid_n]) (.ident `coords)] ∧
    ((do
      let c0 ← Nested.generatedStart a k19State2 k19InlinedSwizzleBody k19Signals none
      (Nested.walkWithUint32GuardAndStore a.worker k19Layout c0 lib).run (c0.frame k19State2)) =
      .error "unsupported scalar expression") := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  rfl'

/-- Isolated out-of-order per-construct refusal probes under `Ops.threadLibraryAt` for GEMM prefix
statements `[12..15]` of `k19BoundBody`: each probe runs `k19PreSwizzle ++ [stmt]` with `[8..11]`
skipped and hand-supplied `pid_m`/`pid_n`/`k` consts (`aCoords`/`aCoordsK`). The full 20-statement
body's real first blocker is `[8]` (`swizzle_2d`, proved in `k19_full_verbatim_body_first_refusal`):
- `[12]` `T.clear(C_local)` → `.error Ops.fillPartitionFragmentRefusal`
- `[13]` `for k in T.Pipelined(...)` (hitting `T.copy(A[...], A_shared)`) → `.error Ops.threadCopyRefusal`
- `[13][1]` `T.copy(B[k * 32, pid_n * 128], B_shared)` → `.error Ops.threadCopyRefusal`
- `[14]` `T.copy(C_local, C_shared)` → `.error Ops.threadCopyRefusal`
- `[15]` `T.copy(C_shared, C[pid_m * 128, pid_n * 128])` → `.error Ops.threadCopyRefusal` -/
theorem k19_gemm_prefix_per_construct_refusals :
    let a0 := mkK19Args 0 0 0
    let aCoords := mkK19Args 0 0 0 [(`pid_m, .integer 0), (`pid_n, .integer 0)]
    let aCoordsK := mkK19Args 0 0 0 [(`pid_m, .integer 0), (`pid_n, .integer 0), (`k, .integer 0)]
    let lib0 := Ops.threadLibraryAt a0.worker.mode a0.worker.support a0.worker.rounding k19ConcretePlan
    let libC := Ops.threadLibraryAt aCoords.worker.mode aCoords.worker.support aCoords.worker.rounding
      k19ConcretePlan
    let libK := Ops.threadLibraryAt aCoordsK.worker.mode aCoordsK.worker.support aCoordsK.worker.rounding
      k19ConcretePlan
    ((do
      let c0 ← Nested.generatedStart a0 k19State2 (k19PreSwizzle ++ [k19ClearStmt]) k19Signals none
      (Nested.walkWithUint32GuardAndStore a0.worker k19Layout c0 lib0).run (c0.frame k19State2)) =
      .error Ops.fillPartitionFragmentRefusal) ∧
    ((do
      let c0 ← Nested.generatedStart aCoords k19State2 (k19PreSwizzle ++ [k19PipelinedStmt])
        k19Signals none
      let c := c0.bindConsts aCoords.boundConsts
      (Nested.walkWithUint32GuardAndStore aCoords.worker k19Layout c libC).run (c.frame k19State2)) =
      .error Ops.threadCopyRefusal) ∧
    ((do
      let c0 ← Nested.generatedStart aCoordsK k19State2 (k19PreSwizzle ++ [k19CopyBStmt])
        k19Signals none
      let c := c0.bindConsts aCoordsK.boundConsts
      (Nested.walkWithUint32GuardAndStore aCoordsK.worker k19Layout c libK).run (c.frame k19State2)) =
      .error Ops.threadCopyRefusal) ∧
    ((do
      let c0 ← Nested.generatedStart a0 k19State2 (k19PreSwizzle ++ [k19CopyCLocalStmt])
        k19Signals none
      (Nested.walkWithUint32GuardAndStore a0.worker k19Layout c0 lib0).run (c0.frame k19State2)) =
      .error Ops.threadCopyRefusal) ∧
    ((do
      let c0 ← Nested.generatedStart aCoords k19State2 (k19PreSwizzle ++ [k19CopyCGlobalStmt])
        k19Signals none
      let c := c0.bindConsts aCoords.boundConsts
      (Nested.walkWithUint32GuardAndStore aCoords.worker k19Layout c libC).run (c.frame k19State2)) =
      .error Ops.threadCopyRefusal) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Complementary isolation check: inner statement `[13][2]` (`T.gemm(A_shared, B_shared, C_local)`)
builds an `.ok` contract via `Exec.contractFor` under `Ops.threadLibraryAt` and
`Ops.supportConservative`; the per-thread GEMM blockers are strictly fragment `T.clear` (`[12]`)
and the four shared/global `T.copy` calls (`[13][0]`, `[13][1]`, `[14]`, `[15]`). -/
theorem k19_gemm_inner_contract_builds :
    let a := mkK19Args 0 0 0
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ConcretePlan
    (do
      let c0 ← Nested.generatedStart a k19State2 k19PreSwizzle k19Signals none
      let (f, _) ← (Nested.walkWithUint32GuardAndStore a.worker k19Layout c0 lib).run
        (c0.frame k19State2)
      let k ← Exec.contractFor a.worker.toContext f k19GemmStmt a.worker.agent lib
      return k.agent) = .ok a.worker.agent := by
  rfl'

/-! ## Section 3: Symbolic Execution of Verbatim Post-GEMM Suffix (`k19RawPostGemmSuffix`) -/

set_option maxRecDepth 8192

/-- Hand-built parametric initial frame entering the contiguous verbatim post-GEMM barrier suffix
`k19RawPostGemmSuffix` (`k19RawBody.drop 16` from `References.program`). Hand-builds `M`,
`M_per_rank`, `block_M`, `num_pid_n`, `pid_m`, `tid`, the two signal buffers (`counter_signal_buf`,
`scatter_signal_buf`) at `.nat`, and `val` at `.nat` (standing in parametrically for what `[0..11]`
would compute), fixing divisible shapes `M_per_rank = tiledMSize * blockM` and
`M = numLocalRank * M_per_rank` for arbitrary rank `r`, CTA `ctaIdx`, thread `t`, `numLocalRank`,
`tiledMSize`, `blockM`, `numPidN`, `pidM`, and `tid`. -/
def k19SuffixNames (r : Rank) (ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid : Nat) :
    List (Name × Expr.Scalar) :=
  [(`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [numLocalRank], .nat, Bool.false⟩),
   (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [numLocalRank], .nat, Bool.false⟩),
   (`val, .region ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩),
   (`M, .integer (numLocalRank * (tiledMSize * blockM))),
   (`M_per_rank, .integer (tiledMSize * blockM)),
   (`block_M, .integer blockM),
   (`num_pid_n, .integer numPidN),
   (`pid_m, .integer pidM),
   (`tid, .integer tid)]

/-- Fixed buffer names in the parametric post-GEMM suffix frame. -/
def k19SuffixFixed : List Name :=
  [`counter_signal_buf, `scatter_signal_buf, `val]

/-- Initial cursor executing the contiguous verbatim 4-statement post-GEMM suffix
`k19RawPostGemmSuffix` extracted directly from `References.program`. -/
def k19SuffixCursor (r : Rank) (ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid : Nat) :
    Cursor :=
  Cursor.start
    ⟨.single default,
      k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
      k19SuffixFixed, none⟩
    k19RawPostGemmSuffix k19Signals

/-- Lexical bindings after verbatim execution of `[16..18]` and `[19][0..4]` (inside
`if segment <= segment_end:`) when `tid = 0` and `seg = pidM / tiledMSize`. -/
def k19PostPrefixNames (r : Rank) (ctaIdx t numLocalRank tiledMSize blockM numPidN pidM : Nat) :
    List (Name × Expr.Scalar) :=
  let seg := pidM / tiledMSize
  let mPerRank := tiledMSize * blockM
  [(`tiled_m_size, .integer tiledMSize),
   (`tiled_m_end, .integer (((seg + 1) * tiledMSize - 1 : Nat) : Int)),
   (`tiled_m_start, .integer ((seg * tiledMSize : Nat) : Int)),
   (`m_end, .integer ((mPerRank * (seg + 1) - 1 : Nat) : Int)),
   (`m_start, .integer ((mPerRank * seg : Nat) : Int)),
   (`segment, .integer seg),
   (`segment_end, .integer seg),
   (`segment_start, .integer seg)] ++
  k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0

/-- Post-`atom_add` cursor after executing verbatim `[16..18]`, entering `if segment <= segment_end:`,
executing verbatim `[19][0..4]`, and emitting verbatim `T.atom_add` with returned `old`. -/
def k19SuffixPostAtomCursor
    (r : Rank) (ctaIdx t numLocalRank tiledMSize blockM numPidN pidM old : Nat) : Cursor :=
  { Cursor.start
      ⟨.single default,
        k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM,
        k19SuffixFixed, none⟩
      [k19GuardBranch] k19Signals with
    pending := some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 old⟩ }

/-- Terminal cursor after `T.st` following verbatim `k19RawPostGemmSuffix`. -/
def k19SuffixDoneCursor
    (r : Rank) (ctaIdx t numLocalRank tiledMSize blockM numPidN pidM : Nat) : Cursor :=
  Cursor.start
    ⟨.single default,
      k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM,
      k19SuffixFixed, none⟩
    [] k19Signals

private theorem int_fdiv_ofNat (a b : Nat) (hb : 0 < b) :
    (if (b : Int) > 0 then (a : Int) / (b : Int) else (-(a : Int)) / (-(b : Int))) =
      ((a / b : Nat) : Int) := by
  have hpos : (b : Int) > 0 := by omega
  rw [if_pos hpos]
  rfl

private theorem eval_ident_of_lookup {f : Expr.Frame} {n : Name} {v : Expr.Scalar}
    (h : f.names.lookup n = some v) : Expr.eval f (.ident n) = .ok v := by
  rw [Expr.eval]; simp [h, pure, Except.pure]

private theorem eval_nat_lit {f : Expr.Frame} {n : Nat} (hn : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [Expr.eval]
  rw [if_pos hn]
  rfl

private theorem eval_add_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a + b) (hhi : a + b < 2 ^ 31) :
    Expr.eval f (.binary .add x y) = .ok (.integer (a + b)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    change (if -(2 ^ 31 : Int) ≤ a + b && a + b < 2 ^ 31 then Except.ok (Expr.Scalar.integer (a + b))
      else Except.error "signed int32 overflow") = _
    rw [if_pos (by simp only [hlo, hhi, decide_true, Bool.and_self])]
  all_goals intro h; cases h

private theorem eval_sub_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a - b) (hhi : a - b < 2 ^ 31) :
    Expr.eval f (.binary .sub x y) = .ok (.integer (a - b)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    change (if -(2 ^ 31 : Int) ≤ a - b && a - b < 2 ^ 31 then Except.ok (Expr.Scalar.integer (a - b))
      else Except.error "signed int32 overflow") = _
    rw [if_pos (by simp only [hlo, hhi, decide_true, Bool.and_self])]
  all_goals intro h; cases h

private theorem eval_mul_int_ok {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a * b) (hhi : a * b < 2 ^ 31) :
    Expr.eval f (.binary .mul x y) = .ok (.integer (a * b)) := by
  rw [Expr.eval]
  · rw [hx, hy]
    change (if -(2 ^ 31 : Int) ≤ a * b && a * b < 2 ^ 31 then Except.ok (Expr.Scalar.integer (a * b))
      else Except.error "signed int32 overflow") = _
    rw [if_pos (by simp only [hlo, hhi, decide_true, Bool.and_self])]
  all_goals intro h; cases h

private theorem eval_floorDiv_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hb : 0 < b) (hhi : a / b < 2 ^ 31) :
    Expr.eval f (.binary .floorDiv x y) = .ok (.integer ((a / b : Nat) : Int)) := by
  have hbne : ((b : Int) == 0) = Bool.false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hfdiv := int_fdiv_ofNat a b hb
  have hnn : (0 : Int) ≤ ((a / b : Nat) : Int) := Int.natCast_nonneg _
  have hlo : -(2 ^ 31 : Int) ≤ ((a / b : Nat) : Int) := by omega
  have hhi' : ((a / b : Nat) : Int) < 2 ^ 31 := Int.ofNat_lt.mpr hhi
  rw [Expr.eval]
  · rw [hx, hy]
    change (if ((b : Int) == 0) then Except.error "integer division by zero"
      else if -(2 ^ 31 : Int) ≤ (if (b : Int) > 0 then (a : Int) / (b : Int) else (-(a : Int)) / (-(b : Int))) &&
          (if (b : Int) > 0 then (a : Int) / (b : Int) else (-(a : Int)) / (-(b : Int))) < 2 ^ 31
        then Except.ok (Expr.Scalar.integer (if (b : Int) > 0 then (a : Int) / (b : Int) else (-(a : Int)) / (-(b : Int))))
        else Except.error "signed int32 overflow") = _
    rw [if_neg (by rw [hbne]; decide), hfdiv,
      if_pos (by simp only [hlo, hhi', decide_true, Bool.and_self])]
  all_goals intro h; cases h

private theorem eval_min_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hhi : min a b < 2 ^ 31) :
    Expr.eval f (.call `T.min [.pos x, .pos y]) = .ok (.integer ((min a b : Nat) : Int)) := by
  have hmin : min (a : Int) (b : Int) = ((min a b : Nat) : Int) := (Nat.cast_min a b).symm
  have hnn : (0 : Int) ≤ ((min a b : Nat) : Int) := Int.natCast_nonneg _
  have hlo : -(2 ^ 31 : Int) ≤ ((min a b : Nat) : Int) := by omega
  have hhi' : ((min a b : Nat) : Int) < 2 ^ 31 := Int.ofNat_lt.mpr hhi
  rw [Expr.eval]
  rw [hx, hy]
  change (if -(2 ^ 31 : Int) ≤ min (a : Int) (b : Int) && min (a : Int) (b : Int) < 2 ^ 31
    then Except.ok (Expr.Scalar.integer (min (a : Int) (b : Int)))
    else Except.error "signed int32 overflow") = _
  rw [hmin, if_pos (by simp only [hlo, hhi', decide_true, Bool.and_self])]

private theorem eval_le_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .le x y) = .ok (.boolean (decide (a ≤ b))) := by
  rw [Expr.eval]
  · rw [hx, hy]
    change Except.ok (Expr.Scalar.boolean (decide ((a : Int) ≤ (b : Int)))) = _
    congr 2
    exact decide_eq_decide.mpr Int.ofNat_le
  all_goals intro h; cases h

private theorem stmtFx_assign_var_fresh {ctx : Worker} {f : Expr.Frame} {n : Name} {v : Value}
    {k : Int} {lib : Ops.Library}
    (halloc : ctx.allocs = [])
    (hfix : n ∉ f.fixed) (hnone : f.names.lookup n = none)
    (heval : Expr.eval f v = .ok (.integer k)) :
    (stmtFx ctx (.assign (.variable n) v) lib).run f =
      .ok { f with names := (n, .integer k) :: f.names } := by
  have hstmt : (stmtFx ctx (.assign (.variable n) v) lib).run f =
      Expr.step f (.assign (.variable n) v) := by
    cases v <;> simp [stmtFx, halloc, stepFx]
  rw [hstmt]
  simp only [Expr.step, heval, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp [hfix, hnone, pure, Except.pure]
  rfl

private theorem select_dense1_s (base : Addr) (extent : Nat) (dt : TileDType) (i64 : Bool)
    (idx : Nat) (hidx : idx < extent) :
    Expr.Region.select ⟨base, Expr.denseAxes [extent], dt, i64⟩ [.point (idx : Int)] =
      .ok ⟨{ base with offset := base.offset + idx }, [], dt, i64⟩ := by
  have h0 : (0 : Int) ≤ (idx : Int) := Int.natCast_nonneg idx
  have h1 : (idx : Int) < (extent : Int) := Int.ofNat_lt.mpr hidx
  simp [Expr.Region.select, Expr.denseAxes, h0, h1, bind, Except.bind, pure, Except.pure]

private theorem k19_suffix_arith_facts {numLocalRank tiledMSize blockM pidM : Nat}
    (hT : 0 < tiledMSize) (hB : 0 < blockM)
    (hpid : pidM < numLocalRank * tiledMSize) :
    let seg := pidM / tiledMSize
    let mPerRank := tiledMSize * blockM
    seg < numLocalRank ∧
    pidM * blockM / mPerRank = seg ∧
    min ((pidM + 1) * blockM) (numLocalRank * mPerRank) = (pidM + 1) * blockM ∧
    ((pidM + 1) * blockM - 1) / mPerRank = seg ∧
    (mPerRank * seg) / blockM = seg * tiledMSize ∧
    (mPerRank * (seg + 1) - 1) / blockM = (seg + 1) * tiledMSize - 1 ∧
    (seg + 1) * tiledMSize - 1 - seg * tiledMSize + 1 = tiledMSize := by
  intro seg mPerRank
  have hsegLt : seg < numLocalRank := (Nat.div_lt_iff_lt_mul hT).mpr hpid
  have hBpos : 0 < blockM := hB
  have hMPRpos : 0 < mPerRank := Nat.mul_pos hT hB
  have h1 : pidM * blockM / mPerRank = seg := by
    dsimp only [mPerRank, seg]
    rw [Nat.mul_div_mul_right _ _ hB]
  have h2 : min ((pidM + 1) * blockM) (numLocalRank * mPerRank) = (pidM + 1) * blockM := by
    apply min_eq_left
    have hle : pidM + 1 ≤ numLocalRank * tiledMSize := hpid
    have hmul : (pidM + 1) * blockM ≤ (numLocalRank * tiledMSize) * blockM :=
      Nat.mul_le_mul_right blockM hle
    simpa [mPerRank, Nat.mul_assoc] using hmul
  have h3 : ((pidM + 1) * blockM - 1) / mPerRank = seg := by
    have hlo : seg * mPerRank ≤ (pidM + 1) * blockM - 1 := by
      have hdm : seg * tiledMSize ≤ pidM := by
        simpa [seg, Nat.mul_comm] using Nat.mul_div_le pidM tiledMSize
      have hmul : seg * tiledMSize * blockM ≤ pidM * blockM := Nat.mul_le_mul_right blockM hdm
      have hstep : pidM * blockM + blockM = (pidM + 1) * blockM := by
        rw [Nat.add_mul, Nat.one_mul]
      have hmul' : seg * mPerRank = seg * tiledMSize * blockM := by
        simp [mPerRank, Nat.mul_assoc]
      omega
    have hhi : (pidM + 1) * blockM - 1 < (seg + 1) * mPerRank := by
      have hdiv : pidM < (seg + 1) * tiledMSize := by
        have hdm := Nat.div_add_mod pidM tiledMSize
        have hmod := Nat.mod_lt pidM hT
        have hcomm : tiledMSize * seg = seg * tiledMSize := Nat.mul_comm _ _
        have hexp : (seg + 1) * tiledMSize = seg * tiledMSize + tiledMSize := by
          rw [Nat.add_mul, Nat.one_mul]
        have hdm' : seg * tiledMSize + pidM % tiledMSize = pidM := by
          simpa [seg, hcomm] using hdm
        omega
      have hle : pidM + 1 ≤ (seg + 1) * tiledMSize := hdiv
      have hmul : (pidM + 1) * blockM ≤ (seg + 1) * tiledMSize * blockM :=
        Nat.mul_le_mul_right blockM hle
      have hpos : 0 < (pidM + 1) * blockM := Nat.mul_pos (Nat.succ_pos _) hB
      have hmul' : (seg + 1) * mPerRank = (seg + 1) * tiledMSize * blockM := by
        simp [mPerRank, Nat.mul_assoc]
      omega
    have hlt1 : ((pidM + 1) * blockM - 1) / mPerRank < seg + 1 :=
      (Nat.div_lt_iff_lt_mul hMPRpos).mpr hhi
    have hle1 : seg ≤ ((pidM + 1) * blockM - 1) / mPerRank :=
      (Nat.le_div_iff_mul_le hMPRpos).mpr hlo
    omega
  have h4 : (mPerRank * seg) / blockM = seg * tiledMSize := by
    have heq : mPerRank * seg = (seg * tiledMSize) * blockM := by
      dsimp only [mPerRank]
      calc tiledMSize * blockM * seg = tiledMSize * (blockM * seg) := Nat.mul_assoc _ _ _
        _ = tiledMSize * (seg * blockM) := by rw [Nat.mul_comm blockM seg]
        _ = tiledMSize * seg * blockM := (Nat.mul_assoc _ _ _).symm
        _ = seg * tiledMSize * blockM := by rw [Nat.mul_comm tiledMSize seg]
    rw [heq, Nat.mul_div_cancel _ hB]
  have h5 : (mPerRank * (seg + 1) - 1) / blockM = (seg + 1) * tiledMSize - 1 := by
    have hprod : mPerRank * (seg + 1) = ((seg + 1) * tiledMSize) * blockM := by
      dsimp only [mPerRank]
      calc tiledMSize * blockM * (seg + 1) = tiledMSize * (blockM * (seg + 1)) := Nat.mul_assoc _ _ _
        _ = tiledMSize * ((seg + 1) * blockM) := by rw [Nat.mul_comm blockM (seg + 1)]
        _ = tiledMSize * (seg + 1) * blockM := (Nat.mul_assoc _ _ _).symm
        _ = (seg + 1) * tiledMSize * blockM := by rw [Nat.mul_comm tiledMSize (seg + 1)]
    have hkpos : 0 < (seg + 1) * tiledMSize := Nat.mul_pos (Nat.succ_pos _) hT
    set K := (seg + 1) * tiledMSize
    have hlo : (K - 1) * blockM ≤ K * blockM - 1 := by
      have hsub : (K - 1) * blockM = K * blockM - blockM := by
        rw [Nat.sub_mul, Nat.one_mul]
      have hkb : blockM ≤ K * blockM := by
        simpa [Nat.one_mul] using Nat.mul_le_mul_right blockM hkpos
      omega
    have hhi : K * blockM - 1 < K * blockM := by
      have hpos : 0 < K * blockM := Nat.mul_pos hkpos hB
      omega
    rw [hprod]
    have hlt1 : (K * blockM - 1) / blockM < K :=
      (Nat.div_lt_iff_lt_mul hB).mpr hhi
    have hle1 : K - 1 ≤ (K * blockM - 1) / blockM :=
      (Nat.le_div_iff_mul_le hB).mpr hlo
    omega
  have h6 : (seg + 1) * tiledMSize - 1 - seg * tiledMSize + 1 = tiledMSize := by
    have hexp : (seg + 1) * tiledMSize = seg * tiledMSize + tiledMSize := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  exact ⟨hsegLt, h1, h2, h3, h4, h5, h6⟩

/-- Explicit AST of the 3 post-GEMM segment-bound statements (`[16..18]` of `References.program`). -/
private def k19RawHeaderStmts : List Statement :=
  [.assign (.variable `segment_start)
     (.binary .floorDiv (.binary .mul (.ident `pid_m) (.ident `block_M)) (.ident `M_per_rank)),
   .assign (.variable `segment_end)
     (.binary .floorDiv
       (.binary .sub
         (.call `T.min
           [.pos (.binary .mul (.binary .add (.ident `pid_m) (.integer 1)) (.ident `block_M)),
            .pos (.ident `M)])
         (.integer 1))
       (.ident `M_per_rank)),
   .assign (.variable `segment) (.binary .add (.ident `segment_start) (.ident `tid))]

/-- Explicit AST of the 5 tiling statements inside `if segment <= segment_end:` (`[19][0..4]` of
`References.program`). -/
private def k19RawInnerTilingStmts : List Statement :=
  [.assign (.variable `m_start) (.binary .mul (.ident `M_per_rank) (.ident `segment)),
   .assign (.variable `m_end)
     (.binary .sub
       (.binary .mul (.ident `M_per_rank) (.binary .add (.ident `segment) (.integer 1)))
       (.integer 1)),
   .assign (.variable `tiled_m_start) (.binary .floorDiv (.ident `m_start) (.ident `block_M)),
   .assign (.variable `tiled_m_end) (.binary .floorDiv (.ident `m_end) (.ident `block_M)),
   .assign (.variable `tiled_m_size)
     (.binary .add (.binary .sub (.ident `tiled_m_end) (.ident `tiled_m_start)) (.integer 1))]

private theorem k19RawPostGemmSuffix_eq :
    k19RawPostGemmSuffix =
      k19RawHeaderStmts ++
        [.branch (.binary .le (.ident `segment) (.ident `segment_end))
          (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []] := rfl

private theorem k19RawHeader_eq : k19RawPostGemmSuffix.take 3 = k19RawHeaderStmts := rfl

private theorem k19RawInnerTiling_eq :
    ((extractSegmentBranchBody program).getD []).take 5 = k19RawInnerTilingStmts := rfl

private theorem k19SuffixCursor_eq_ast
    (r : Rank) (ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid : Nat) :
    k19SuffixCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid =
      Cursor.start
        ⟨.single default,
          k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
          k19SuffixFixed, none⟩
        (k19RawHeaderStmts ++
          [.branch (.binary .le (.ident `segment) (.ident `segment_end))
            (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []])
        k19Signals := by
  simp only [k19SuffixCursor, k19RawPostGemmSuffix_eq]

private theorem stmtsFx_run_3 {w : Worker} {lib : Ops.Library} {s0 s1 s2 : Statement}
    {f0 f1 f2 f3 : Expr.Frame}
    (h0 : (stmtFx w s0 lib).run f0 = .ok f1)
    (h1 : (stmtFx w s1 lib).run f1 = .ok f2)
    (h2 : (stmtFx w s2 lib).run f2 = .ok f3) :
    (stmtsFx w [s0, s1, s2] lib).run f0 = .ok f3 := by
  simp only [stmtsFx, Fx.seq, Fx.ok, bind, Except.bind, h0, h1, h2]

private theorem stmtsFx_run_5 {w : Worker} {lib : Ops.Library} {s0 s1 s2 s3 s4 : Statement}
    {f0 f1 f2 f3 f4 f5 : Expr.Frame}
    (h0 : (stmtFx w s0 lib).run f0 = .ok f1)
    (h1 : (stmtFx w s1 lib).run f1 = .ok f2)
    (h2 : (stmtFx w s2 lib).run f2 = .ok f3)
    (h3 : (stmtFx w s3 lib).run f3 = .ok f4)
    (h4 : (stmtFx w s4 lib).run f4 = .ok f5) :
    (stmtsFx w [s0, s1, s2, s3, s4] lib).run f0 = .ok f5 := by
  simp only [stmtsFx, Fx.seq, Fx.ok, bind, Except.bind, h0, h1, h2, h3, h4]

private theorem stmtsFx_eq_seq3 (w : Worker) (s0 s1 s2 : Statement) (lib : Ops.Library) :
    Fx.seq (stmtFx w s0 lib) (Fx.seq (stmtFx w s1 lib) (Fx.seq (stmtFx w s2 lib) Fx.ok)) =
      stmtsFx w [s0, s1, s2] lib := rfl

private theorem stmtsFx_eq_seq5 (w : Worker) (s0 s1 s2 s3 s4 : Statement) (lib : Ops.Library) :
    Fx.seq (stmtFx w s0 lib)
      (Fx.seq (stmtFx w s1 lib)
        (Fx.seq (stmtFx w s2 lib)
          (Fx.seq (stmtFx w s3 lib)
            (Fx.seq (stmtFx w s4 lib) Fx.ok)))) =
      stmtsFx w [s0, s1, s2, s3, s4] lib := rfl

private theorem k19_suffix_step_header
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid : Nat)
    (hT : 0 < tiledMSize) (hB : 0 < blockM)
    (hM : numLocalRank * (tiledMSize * blockM) < 2 ^ 31)
    (hpid : pidM < numLocalRank * tiledMSize)
    (htid : pidM / tiledMSize + tid < 2 ^ 31)
    (σ : DistState) (lib : Ops.Library) :
    let w := k19Worker r ctaIdx g t
    let f0 : Expr.Frame :=
      ⟨σ, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
        k19SuffixFixed, none⟩
    let seg := pidM / tiledMSize
    let f3 : Expr.Frame :=
      ⟨σ,
        (`segment, .integer ((seg + tid : Nat) : Int)) ::
        (`segment_end, .integer seg) ::
        (`segment_start, .integer seg) ::
        k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
        k19SuffixFixed, none⟩
    (stmtsFx w k19RawHeaderStmts lib).run f0 = .ok f3 := by
  intro w f0 seg f3
  have ha := k19_suffix_arith_facts hT hB hpid
  have hsegLt : seg < numLocalRank := ha.1
  have h1 : pidM * blockM / (tiledMSize * blockM) = seg := ha.2.1
  have h2 : min ((pidM + 1) * blockM) (numLocalRank * (tiledMSize * blockM)) = (pidM + 1) * blockM :=
    ha.2.2.1
  have h3 : ((pidM + 1) * blockM - 1) / (tiledMSize * blockM) = seg := ha.2.2.2.1
  have hMPRpos : 0 < tiledMSize * blockM := Nat.mul_pos hT hB
  have hmul1Lt : pidM * blockM < 2 ^ 31 := by
    have hle : pidM * blockM ≤ numLocalRank * tiledMSize * blockM :=
      Nat.mul_le_mul_right blockM (Nat.le_of_lt hpid)
    have hass : numLocalRank * tiledMSize * blockM = numLocalRank * (tiledMSize * blockM) :=
      Nat.mul_assoc _ _ _
    omega
  have hpid1Lt : pidM + 1 < 2 ^ 31 := by
    have hle : pidM + 1 ≤ numLocalRank * tiledMSize := hpid
    have hle2 : numLocalRank * tiledMSize ≤ numLocalRank * (tiledMSize * blockM) := by
      rw [← Nat.mul_assoc]
      exact Nat.le_mul_of_pos_right _ hB
    omega
  have hmul2Lt : (pidM + 1) * blockM < 2 ^ 31 := by
    have hle : (pidM + 1) * blockM ≤ (numLocalRank * tiledMSize) * blockM :=
      Nat.mul_le_mul_right blockM hpid
    have hass : numLocalRank * tiledMSize * blockM = numLocalRank * (tiledMSize * blockM) :=
      Nat.mul_assoc _ _ _
    omega
  have hsegLt31 : seg < 2 ^ 31 := by
    have hle : numLocalRank ≤ numLocalRank * (tiledMSize * blockM) :=
      Nat.le_mul_of_pos_right _ hMPRpos
    omega
  have hpos2 : 0 < (pidM + 1) * blockM := Nat.mul_pos (Nat.succ_pos _) hB
  let f1 : Expr.Frame := { f0 with names := (`segment_start, .integer seg) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`segment_end, .integer seg) :: f1.names }
  have hs0 : (stmtFx w k19RawHeaderStmts[0]! lib).run f0 = .ok f1 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f0, k19SuffixFixed]; decide) rfl ?_
    have hpm : Expr.eval f0 (.ident `pid_m) = .ok (.integer pidM) := eval_ident_of_lookup rfl
    have hbM : Expr.eval f0 (.ident `block_M) = .ok (.integer blockM) := eval_ident_of_lookup rfl
    have hmpr : Expr.eval f0 (.ident `M_per_rank) = .ok (.integer (tiledMSize * blockM)) :=
      eval_ident_of_lookup rfl
    have hmul : Expr.eval f0 (.binary .mul (.ident `pid_m) (.ident `block_M)) =
        .ok (.integer ((pidM * blockM : Nat) : Int)) := by
      rw [Nat.cast_mul]
      exact eval_mul_int_ok hpm hbM (by omega) (by rw [← Nat.cast_mul]; exact Int.ofNat_lt.mpr hmul1Lt)
    have hdiv := eval_floorDiv_nat hmul hmpr hMPRpos (by rw [h1]; exact hsegLt31)
    rw [h1] at hdiv
    exact hdiv
  have hs1 : (stmtFx w k19RawHeaderStmts[1]! lib).run f1 = .ok f2 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f1, f0, k19SuffixFixed]; decide) rfl ?_
    have hpm : Expr.eval f1 (.ident `pid_m) = .ok (.integer pidM) := eval_ident_of_lookup rfl
    have h1lit : Expr.eval f1 (.integer 1) = .ok (.integer 1) := eval_nat_lit (by decide)
    have hadd : Expr.eval f1 (.binary .add (.ident `pid_m) (.integer 1)) =
        .ok (.integer (((pidM + 1 : Nat) : Int))) := by
      rw [Nat.cast_add, Nat.cast_one]
      exact eval_add_int hpm h1lit (by omega) (by omega)
    have hbM : Expr.eval f1 (.ident `block_M) = .ok (.integer blockM) := eval_ident_of_lookup rfl
    have hmul : Expr.eval f1 (.binary .mul (.binary .add (.ident `pid_m) (.integer 1)) (.ident `block_M)) =
        .ok (.integer ((((pidM + 1) * blockM : Nat) : Int))) := by
      rw [Nat.cast_mul]
      exact eval_mul_int_ok hadd hbM (by omega)
        (by rw [← Nat.cast_mul]; exact Int.ofNat_lt.mpr hmul2Lt)
    have hMe : Expr.eval f1 (.ident `M) = .ok (.integer (numLocalRank * (tiledMSize * blockM))) :=
      eval_ident_of_lookup rfl
    have hmin : Expr.eval f1
        (.call `T.min [.pos (.binary .mul (.binary .add (.ident `pid_m) (.integer 1)) (.ident `block_M)),
          .pos (.ident `M)]) = .ok (.integer (((pidM + 1) * blockM : Nat) : Int)) := by
      have hm := eval_min_nat hmul hMe (by rw [h2]; exact hmul2Lt)
      rw [h2] at hm
      exact hm
    have hsub : Expr.eval f1
        (.binary .sub
          (.call `T.min [.pos (.binary .mul (.binary .add (.ident `pid_m) (.integer 1)) (.ident `block_M)),
            .pos (.ident `M)])
          (.integer 1)) = .ok (.integer ((((pidM + 1) * blockM - 1 : Nat) : Int))) := by
      have hcast : (((pidM + 1) * blockM - 1 : Nat) : Int) = (((pidM + 1) * blockM : Nat) : Int) - 1 := by
        omega
      rw [hcast]
      exact eval_sub_int hmin h1lit (by omega) (by omega)
    have hmpr : Expr.eval f1 (.ident `M_per_rank) = .ok (.integer (tiledMSize * blockM)) :=
      eval_ident_of_lookup rfl
    have hdiv := eval_floorDiv_nat hsub hmpr hMPRpos (by rw [h3]; exact hsegLt31)
    rw [h3] at hdiv
    exact hdiv
  have hs2 : (stmtFx w k19RawHeaderStmts[2]! lib).run f2 = .ok f3 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f2, f1, f0, k19SuffixFixed]; decide) rfl ?_
    have hss : Expr.eval f2 (.ident `segment_start) = .ok (.integer seg) := eval_ident_of_lookup rfl
    have htd : Expr.eval f2 (.ident `tid) = .ok (.integer tid) := eval_ident_of_lookup rfl
    have hnn1 : (0 : Int) ≤ (seg : Int) := Int.natCast_nonneg _
    have hnn2 : (0 : Int) ≤ (tid : Int) := Int.natCast_nonneg _
    have hadd := eval_add_int hss htd (by omega) (by
      have hlt : ((seg + tid : Nat) : Int) < 2 ^ 31 := Int.ofNat_lt.mpr htid
      simpa [Nat.cast_add] using hlt)
    simpa [Nat.cast_add] using hadd
  exact stmtsFx_run_3 hs0 hs1 hs2

private theorem k19_suffix_step_inner_tiling
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM : Nat)
    (hT : 0 < tiledMSize) (hB : 0 < blockM)
    (hM : numLocalRank * (tiledMSize * blockM) < 2 ^ 31)
    (hpid : pidM < numLocalRank * tiledMSize)
    (σ : DistState) (lib : Ops.Library) :
    let w := k19Worker r ctaIdx g t
    let seg := pidM / tiledMSize
    let f3 : Expr.Frame :=
      ⟨σ,
        (`segment, .integer seg) ::
        (`segment_end, .integer seg) ::
        (`segment_start, .integer seg) ::
        k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0,
        k19SuffixFixed, none⟩
    let fPost : Expr.Frame :=
      ⟨σ, k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM,
        k19SuffixFixed, none⟩
    (stmtsFx w k19RawInnerTilingStmts lib).run f3 = .ok fPost := by
  intro w seg f3 fPost
  have ha := k19_suffix_arith_facts hT hB hpid
  have hsegLt : seg < numLocalRank := ha.1
  have h4 : (tiledMSize * blockM * seg) / blockM = seg * tiledMSize := ha.2.2.2.2.1
  have h5 : (tiledMSize * blockM * (seg + 1) - 1) / blockM = (seg + 1) * tiledMSize - 1 :=
    ha.2.2.2.2.2.1
  have h6 : (seg + 1) * tiledMSize - 1 - seg * tiledMSize + 1 = tiledMSize := ha.2.2.2.2.2.2
  set mPerRank := tiledMSize * blockM
  have hMPRpos : 0 < mPerRank := Nat.mul_pos hT hB
  have hseg1Le : seg + 1 ≤ numLocalRank := hsegLt
  have hmEndMulLe : mPerRank * (seg + 1) ≤ numLocalRank * mPerRank := by
    rw [Nat.mul_comm]
    exact Nat.mul_le_mul_right mPerRank hseg1Le
  have hmStartLt : mPerRank * seg < 2 ^ 31 := by
    have hle : mPerRank * seg ≤ mPerRank * (seg + 1) := Nat.mul_le_mul_left _ (Nat.le_succ _)
    omega
  have hmEndMulLt : mPerRank * (seg + 1) < 2 ^ 31 := by omega
  have hmEndMulPos : 0 < mPerRank * (seg + 1) := Nat.mul_pos hMPRpos (Nat.succ_pos _)
  have hseg1Lt31 : seg + 1 < 2 ^ 31 := by
    have hle : numLocalRank ≤ numLocalRank * mPerRank := Nat.le_mul_of_pos_right _ hMPRpos
    omega
  have htStartLt : seg * tiledMSize < 2 ^ 31 := by
    have hle : seg * tiledMSize ≤ mPerRank * seg := by
      dsimp only [mPerRank]
      calc seg * tiledMSize = tiledMSize * seg := Nat.mul_comm _ _
        _ ≤ tiledMSize * seg * blockM := Nat.le_mul_of_pos_right _ hB
        _ = tiledMSize * (seg * blockM) := Nat.mul_assoc _ _ _
        _ = tiledMSize * (blockM * seg) := by rw [Nat.mul_comm seg blockM]
        _ = tiledMSize * blockM * seg := (Nat.mul_assoc _ _ _).symm
    omega
  have htEndLt : (seg + 1) * tiledMSize - 1 < 2 ^ 31 := by
    have hle : (seg + 1) * tiledMSize ≤ mPerRank * (seg + 1) := by
      dsimp only [mPerRank]
      calc (seg + 1) * tiledMSize = tiledMSize * (seg + 1) := Nat.mul_comm _ _
        _ ≤ tiledMSize * (seg + 1) * blockM := Nat.le_mul_of_pos_right _ hB
        _ = tiledMSize * ((seg + 1) * blockM) := Nat.mul_assoc _ _ _
        _ = tiledMSize * (blockM * (seg + 1)) := by rw [Nat.mul_comm (seg + 1) blockM]
        _ = tiledMSize * blockM * (seg + 1) := (Nat.mul_assoc _ _ _).symm
    omega
  have hTlt : tiledMSize < 2 ^ 31 := by
    have hR : 0 < numLocalRank := Nat.lt_of_le_of_lt (Nat.zero_le _) hsegLt
    have hle : tiledMSize ≤ numLocalRank * (tiledMSize * blockM) := by
      have h1 : tiledMSize ≤ tiledMSize * blockM := Nat.le_mul_of_pos_right _ hB
      have h2 : tiledMSize * blockM ≤ numLocalRank * (tiledMSize * blockM) :=
        Nat.le_mul_of_pos_left _ hR
      exact Nat.le_trans h1 h2
    exact Nat.lt_of_le_of_lt hle hM
  let f4 : Expr.Frame := { f3 with names := (`m_start, .integer ((mPerRank * seg : Nat) : Int)) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`m_end, .integer ((mPerRank * (seg + 1) - 1 : Nat) : Int)) :: f4.names }
  let f6 : Expr.Frame := { f5 with names := (`tiled_m_start, .integer ((seg * tiledMSize : Nat) : Int)) :: f5.names }
  let f7 : Expr.Frame :=
    { f6 with names := (`tiled_m_end, .integer (((seg + 1) * tiledMSize - 1 : Nat) : Int)) :: f6.names }
  have hi0 : (stmtFx w k19RawInnerTilingStmts[0]! lib).run f3 = .ok f4 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f3, k19SuffixFixed]; decide) rfl ?_
    have hmpr : Expr.eval f3 (.ident `M_per_rank) = .ok (.integer mPerRank) := eval_ident_of_lookup rfl
    have hsg : Expr.eval f3 (.ident `segment) = .ok (.integer seg) := eval_ident_of_lookup rfl
    have hnn : (0 : Int) ≤ ((mPerRank * seg : Nat) : Int) := Int.natCast_nonneg _
    have hmul := eval_mul_int_ok hmpr hsg (by rw [← Nat.cast_mul]; omega)
      (by rw [← Nat.cast_mul]; exact Int.ofNat_lt.mpr hmStartLt)
    simpa [Nat.cast_mul] using hmul
  have hi1 : (stmtFx w k19RawInnerTilingStmts[1]! lib).run f4 = .ok f5 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f4, f3, k19SuffixFixed]; decide) rfl ?_
    have hmpr : Expr.eval f4 (.ident `M_per_rank) = .ok (.integer mPerRank) := eval_ident_of_lookup rfl
    have hsg : Expr.eval f4 (.ident `segment) = .ok (.integer seg) := eval_ident_of_lookup rfl
    have h1lit : Expr.eval f4 (.integer 1) = .ok (.integer 1) := eval_nat_lit (by decide)
    have hadd : Expr.eval f4 (.binary .add (.ident `segment) (.integer 1)) =
        .ok (.integer (((seg + 1 : Nat) : Int))) := by
      rw [Nat.cast_add, Nat.cast_one]
      have hnn : (0 : Int) ≤ (seg : Int) := Int.natCast_nonneg _
      have hlt : ((seg + 1 : Nat) : Int) < 2 ^ 31 := Int.ofNat_lt.mpr hseg1Lt31
      exact eval_add_int hsg h1lit (by omega) (by simpa [Nat.cast_add, Nat.cast_one] using hlt)
    have hmul : Expr.eval f4 (.binary .mul (.ident `M_per_rank) (.binary .add (.ident `segment) (.integer 1))) =
        .ok (.integer (((mPerRank * (seg + 1) : Nat) : Int))) := by
      rw [Nat.cast_mul]
      have hnn : (0 : Int) ≤ ((mPerRank * (seg + 1) : Nat) : Int) := Int.natCast_nonneg _
      exact eval_mul_int_ok hmpr hadd (by rw [← Nat.cast_mul]; omega)
        (by rw [← Nat.cast_mul]; exact Int.ofNat_lt.mpr hmEndMulLt)
    have hsub := eval_sub_int hmul h1lit (by
      have hnn : (0 : Int) ≤ ((mPerRank * (seg + 1) : Nat) : Int) := Int.natCast_nonneg _
      omega) (by
      have hlt : ((mPerRank * (seg + 1) : Nat) : Int) < 2 ^ 31 := Int.ofNat_lt.mpr hmEndMulLt
      omega)
    have hcast : ((mPerRank * (seg + 1) - 1 : Nat) : Int) = ((mPerRank * (seg + 1) : Nat) : Int) - 1 := by
      omega
    rw [← hcast] at hsub
    exact hsub
  have hi2 : (stmtFx w k19RawInnerTilingStmts[2]! lib).run f5 = .ok f6 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f5, f4, f3, k19SuffixFixed]; decide) rfl ?_
    have hms : Expr.eval f5 (.ident `m_start) = .ok (.integer ((mPerRank * seg : Nat) : Int)) :=
      eval_ident_of_lookup rfl
    have hbM : Expr.eval f5 (.ident `block_M) = .ok (.integer blockM) := eval_ident_of_lookup rfl
    have hdiv := eval_floorDiv_nat hms hbM hB (by rw [h4]; exact htStartLt)
    rw [h4] at hdiv
    exact hdiv
  have hi3 : (stmtFx w k19RawInnerTilingStmts[3]! lib).run f6 = .ok f7 := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f6, f5, f4, f3, k19SuffixFixed]; decide) rfl ?_
    have hme : Expr.eval f6 (.ident `m_end) = .ok (.integer ((mPerRank * (seg + 1) - 1 : Nat) : Int)) :=
      eval_ident_of_lookup rfl
    have hbM : Expr.eval f6 (.ident `block_M) = .ok (.integer blockM) := eval_ident_of_lookup rfl
    have hdiv := eval_floorDiv_nat hme hbM hB (by rw [h5]; exact htEndLt)
    rw [h5] at hdiv
    exact hdiv
  have hi4 : (stmtFx w k19RawInnerTilingStmts[4]! lib).run f7 = .ok fPost := by
    refine stmtFx_assign_var_fresh rfl
      (by simp only [f7, f6, f5, f4, f3, k19SuffixFixed]; decide) rfl ?_
    have hte : Expr.eval f7 (.ident `tiled_m_end) = .ok (.integer (((seg + 1) * tiledMSize - 1 : Nat) : Int)) :=
      eval_ident_of_lookup rfl
    have hts : Expr.eval f7 (.ident `tiled_m_start) = .ok (.integer ((seg * tiledMSize : Nat) : Int)) :=
      eval_ident_of_lookup rfl
    have h1lit : Expr.eval f7 (.integer 1) = .ok (.integer 1) := eval_nat_lit (by decide)
    have hsubLe : seg * tiledMSize ≤ (seg + 1) * tiledMSize - 1 := by
      have hexp : (seg + 1) * tiledMSize = seg * tiledMSize + tiledMSize := by
        rw [Nat.add_mul, Nat.one_mul]
      omega
    have hsub : Expr.eval f7 (.binary .sub (.ident `tiled_m_end) (.ident `tiled_m_start)) =
        .ok (.integer ((((seg + 1) * tiledMSize - 1 - seg * tiledMSize : Nat) : Int))) := by
      have hcast : (((seg + 1) * tiledMSize - 1 - seg * tiledMSize : Nat) : Int) =
          (((seg + 1) * tiledMSize - 1 : Nat) : Int) - ((seg * tiledMSize : Nat) : Int) := by
        omega
      rw [hcast]
      exact eval_sub_int hte hts (by omega) (by omega)
    have hadd := eval_add_int hsub h1lit (by omega) (by omega)
    have hcast2 : ((((seg + 1) * tiledMSize - 1 - seg * tiledMSize : Nat) : Int) + 1) =
        (tiledMSize : Int) := by omega
    rw [hcast2] at hadd
    exact hadd
  exact stmtsFx_run_5 hi0 hi1 hi2 hi3 hi4

private theorem k19_suffix_resolveAtom_symbolic
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM : Nat)
    (hseg : pidM / tiledMSize < numLocalRank) :
    let seg := pidM / tiledMSize
    let q := Cursor.start
      ⟨.single default,
        k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM,
        k19SuffixFixed, none⟩
      [k19GuardBranch] k19Signals
    ∃ k1,
      q.resolveCutWithUint32GuardAndStore k19AtomStmt (k19Worker r ctaIdx g t).agent k19Layout =
        .ok (.emitGroup
          ⟨(k19Worker r ctaIdx g t).agent,
            .access .update (counterAddr r seg) (.atomic .gpu .release),
            .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
          [] k1) ∧
      ∀ old : Nat, old < 2 ^ 32 →
        k1 [some (.of .nat old)] =
          .ok (k19SuffixPostAtomCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM old) := by
  intro seg q
  let wordStep : Except String Expr.Region := do
    let reg ← Expr.Region.select
      ⟨counterAddr r 0, Expr.denseAxes [numLocalRank], .nat, Bool.false⟩ [.point (seg : Int)]
    unless reg.axes.isEmpty && (reg.dtype == .int || reg.dtype == .nat) do
      throw "expected one integer signal cell"
    return reg
  have hStep : q.resolveCutWithUint32GuardAndStore k19AtomStmt (k19Worker r ctaIdx g t).agent
        k19Layout =
      (do
        let reg ← wordStep
        if reg.int64 then throw "expected a 32-bit atom_add target"
        if reg.dtype == .nat then
          unless (k19Layout reg.base).isNone do
            throw "uint32 conflicts with a signed signal layout"
        else
          unless k19Layout reg.base = some .int32 do
            throw "signal layout mismatch"
        let slot : Expr.Region := ⟨k19ValAddr r ctaIdx t, [], .nat, Bool.false⟩
        unless slot.axes.isEmpty && slot.dtype == .nat &&
            slot.base.space == .local (prodCta r ctaIdx) t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd (k19Worker r ctaIdx g t).agent reg.base
            "gpu" "release" (BitVec.ofInt 32 1) (fun old =>
              .ok { q with pending := some ⟨slot.base, old⟩ })
          | throw "unsupported atom_add order or scope"
        return cut) := by
    with_unfolding_all rfl
  have hsel := select_dense1_s (counterAddr r 0) numLocalRank .nat Bool.false seg hseg
  have hwordOk : wordStep = .ok ⟨counterAddr r seg, [], .nat, Bool.false⟩ := by
    dsimp only [wordStep]
    rw [hsel]
    dsimp only [bind, Except.bind]
    simp [counterAddr, pure, Except.pure]
  rw [hStep, hwordOk]
  dsimp only [bind, Except.bind]
  have hsp : ((k19ValAddr r ctaIdx t).space == .local (prodCta r ctaIdx) t) = Bool.true := by
    simp [k19ValAddr]
  have hatom : CursorEvent.atomAdd (k19Worker r ctaIdx g t).agent (counterAddr r seg)
      "gpu" "release" (BitVec.ofInt 32 1)
      (fun old => .ok { q with pending := some ⟨k19ValAddr r ctaIdx t, old⟩ }) =
      some (.emitGroup
        ⟨(k19Worker r ctaIdx g t).agent,
          .access .update (counterAddr r seg) (.atomic .gpu .release),
          .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
        []
        (fun
          | [some cell] => do
            let some n := cell.readAs .nat | throw "expected a uint32 atom_add result"
            unless n < 2 ^ 32 do throw "atom_add result outside uint32"
            .ok { q with pending := some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 n⟩ }
          | _ => .error "expected a single event result")) := by
    with_unfolding_all rfl
  simp only [k19Layout, Option.isNone_none, hsp, ↓reduceIte, pure, Except.pure]
  rw [hatom]
  refine ⟨_, rfl, fun old hold => ?_⟩
  have hread : (MemCell.of .nat old).readAs .nat = some old := rfl
  dsimp only
  rw [hread]
  dsimp only
  rw [if_pos hold]
  rfl

private theorem k19_suffix_resolveSt_symbolic
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM : Nat)
    (hseg : pidM / tiledMSize < numLocalRank) :
    let seg := pidM / tiledMSize
    let qDone := k19SuffixDoneCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM
    qDone.resolveCutWithUint32GuardAndStore k19StStmt (k19Worker r ctaIdx g t).agent k19Layout =
      .ok (.emitGroup
        ⟨(k19Worker r ctaIdx g t).agent,
          .access .store (scatterAddr r seg) (.atomic .gpu .release),
          .store (.of .nat 1)⟩
        []
        (fun _ => .ok qDone)) := by
  intro seg qDone
  have hsig : qDone.signals.contains `scatter_signal_buf = Bool.true := rfl
  have hlu : qDone.names.lookup `scatter_signal_buf =
      some (.region ⟨scatterAddr r 0, Expr.denseAxes [numLocalRank], .nat, Bool.false⟩) := rfl
  have hcell : qDone.uint32SignalCell (.index `scatter_signal_buf [.atIndex (.ident `segment)]) =
      .ok ⟨scatterAddr r seg, [], .nat, Bool.false⟩ := by
    have hsub : Expr.subscripts (qDone.frame (.single default)) [.atIndex (.ident `segment)] =
        .ok [.point (seg : Int)] := by
      with_unfolding_all rfl
    have hcs : (!([Index.atIndex (.ident `segment)]).isEmpty &&
        (Params.indicesNames [Index.atIndex (.ident `segment)]).isEmpty) = Bool.true := rfl
    unfold Cursor.uint32SignalCell
    dsimp only
    rw [if_pos hsig, if_pos hcs]
    dsimp only [bind, Except.bind, pure, Except.pure]
    rw [hlu, hsub]
    dsimp only [bind, Except.bind]
    rw [select_dense1_s (scatterAddr r 0) numLocalRank .nat Bool.false seg hseg]
    simp [scatterAddr]
  have hpeer : MemCut.peer (k19Worker r ctaIdx g t).agent qDone.names (scatterAddr r seg) none =
      .ok (scatterAddr r seg) := by
    simp [MemCut.peer, scatterAddr, Worker.agent, k19Worker, Agent.rankOf, prodCta]
  have hval : Uint32StoreCut.uint32StoreCell (.integer 1) = .ok (.of .nat 1) :=
    Uint32StoreCut.uint32StoreCell_ok_nat (n := 1) (by decide)
  have hlower : Mem.lower (MemCut.sourceOf qDone.names) .st "gpu" "release"
      (MemCut.args (k19Worker r ctaIdx g t).agent (scatterAddr r seg)) =
      some (.lanes [[.access .store (scatterAddr r seg) (.atomic .gpu .release)]]) := by
    have hsrc : MemCut.sourceOf qDone.names = .tileScale71e7145 := rfl
    rw [hsrc]; rfl
  have hStep : qDone.resolveCutWithUint32GuardAndStore k19StStmt (k19Worker r ctaIdx g t).agent
        k19Layout =
      (do
        let reg ← qDone.uint32SignalCell (.index `scatter_signal_buf [.atIndex (.ident `segment)])
        let p ← MemCut.peer (k19Worker r ctaIdx g t).agent qDone.names reg.base none
        unless (k19Layout p).isNone do throw "uint32 conflicts with a signed signal layout"
        let cell ← Uint32StoreCut.uint32StoreCell (.integer 1)
        let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf qDone.names) .st "gpu" "release"
            (MemCut.args (k19Worker r ctaIdx g t).agent p)
          | throw "unsupported st order or scope"
        return .emitGroup ⟨(k19Worker r ctaIdx g t).agent, e, .store cell⟩ [] fun _ => .ok qDone) := by
    with_unfolding_all rfl
  rw [hStep, hcell]
  dsimp only [bind, Except.bind]
  rw [hpeer]
  dsimp only [bind, Except.bind, k19Layout, Option.isNone_none, ↓reduceIte, pure, Except.pure]
  rw [hval]
  dsimp only [bind, Except.bind]
  rw [hlower]
  rfl

private theorem walkL_assign_cons (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (p : Place) (v : Value) (ss after : List Statement) (K : Walk) (lib : Ops.Library)
    (hs : Cursor.site signals (.assign p v) = Bool.false) :
    Nested.walkLWithUint32Guard ctx signals chk (.assign p v :: ss) after K lib =
      .seq (stmtFx ctx (.assign p v) lib) (Nested.walkLWithUint32Guard ctx signals chk ss after K lib) := by
  have hnest : Macro.anyNested (Cursor.site signals) (.assign p v) = Bool.false := by
    simp [Macro.anyNested, hs]
  rw [Nested.walkLWithUint32Guard, Nested.walkSWithUint32Guard, Nested.plain]
  rw [if_neg (by rw [hs]; decide), if_neg (by rw [hnest]; decide)]

private theorem walkL_branch_plain_cond (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (c : Value) (yes : List Statement) (K : Walk) (lib : Ops.Library)
    (hs : Cursor.site signals (.branch c yes []) = Bool.false)
    (hg : Uint32GuardCut.uint32CastGuard? c = none)
    (hn : (Macro.anyNestedList (Cursor.site signals) yes ||
      Macro.anyNestedList (Cursor.site signals) [] ||
      Uint32GuardCut.hasUint32GuardList yes ||
      Uint32GuardCut.hasUint32GuardList []) = Bool.true) :
    Nested.walkLWithUint32Guard ctx signals chk [.branch c yes []] [] K lib =
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => Nested.walkLWithUint32Guard ctx signals chk yes [] K lib
        | .boolean Bool.false => K
        | _ => .fail "expected a boolean condition" := by
  rw [Nested.walkLWithUint32Guard, Nested.walkSWithUint32Guard]
  rw [if_neg (by rw [hs]; decide), hg]
  dsimp only
  rw [if_pos hn]
  rfl

private theorem walkL_site_head (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (dst : Place) (args : List Argument) (ss : List Statement) (K : Walk) (lib : Ops.Library) :
    Nested.walkLWithUint32Guard ctx signals chk
        (.assign dst (.call `T.atom_add args) :: ss) [] K lib =
      .leaf (chk (.assign dst (.call `T.atom_add args) :: ss))
        (.assign dst (.call `T.atom_add args) :: ss) := by
  rw [Nested.walkLWithUint32Guard, Nested.walkSWithUint32Guard, Nested.plain]
  simp [Cursor.site]

private theorem walk_seq3_run (A B C : Fx) (W : Walk) (f : Expr.Frame) :
    (Walk.seq A (Walk.seq B (Walk.seq C W))).run f =
      ((Fx.seq A (Fx.seq B (Fx.seq C Fx.ok))).run f >>= W.run) := by
  dsimp only [Walk.seq, Fx.seq, Fx.ok, bind, Except.bind]
  cases A.run f with
  | error _ => rfl
  | ok f1 =>
    dsimp only
    cases B.run f1 with
    | error _ => rfl
    | ok f2 =>
      dsimp only
      cases C.run f2 with
      | error _ => rfl
      | ok f3 => rfl

private theorem walk_seq5_run (A B C D E : Fx) (W : Walk) (f : Expr.Frame) :
    (Walk.seq A (Walk.seq B (Walk.seq C (Walk.seq D (Walk.seq E W))))).run f =
      ((Fx.seq A (Fx.seq B (Fx.seq C (Fx.seq D (Fx.seq E Fx.ok))))).run f >>= W.run) := by
  dsimp only [Walk.seq, Fx.seq, Fx.ok, bind, Except.bind]
  cases A.run f with
  | error _ => rfl
  | ok f1 =>
    dsimp only
    cases B.run f1 with
    | error _ => rfl
    | ok f2 =>
      dsimp only
      cases C.run f2 with
      | error _ => rfl
      | ok f3 =>
        dsimp only
        cases D.run f3 with
        | error _ => rfl
        | ok f4 =>
          dsimp only
          cases E.run f4 with
          | error _ => rfl
          | ok f5 => rfl

private theorem walk_seq_writeback_none (w : Worker) (W : Walk) (f : Expr.Frame) :
    (Walk.seq (LocalWord.writeback w none) W).run f = W.run f := rfl

private theorem k19RawHeaderStmts_eq_list :
    k19RawHeaderStmts =
      [k19RawHeaderStmts[0]!, k19RawHeaderStmts[1]!, k19RawHeaderStmts[2]!] := rfl

private theorem k19RawInnerTilingStmts_eq_list :
    k19RawInnerTilingStmts =
      [k19RawInnerTilingStmts[0]!, k19RawInnerTilingStmts[1]!, k19RawInnerTilingStmts[2]!,
       k19RawInnerTilingStmts[3]!, k19RawInnerTilingStmts[4]!] := rfl

private theorem except_bind_ok {α β : Type} (a : α) (f : α → Except String β) :
    (Except.ok a >>= f) = f a := rfl

private theorem except_map_ok {α β : Type} (f : α → β) (a : α) :
    (f <$> (Except.ok a : Except String α)) = Except.ok (f a) := rfl

private theorem walk_cond_run (ev : Expr.Frame → Except String Expr.Scalar)
    (rd : Expr.Frame → Set Addr) (br : Expr.Scalar → Walk) (f : Expr.Frame) :
    (Walk.cond ev rd br).run f = (ev f >>= fun v => (br v).run f) := rfl

private theorem walk_leaf_run (chk : Expr.Frame → Except String Unit) (ss : List Statement)
    (f : Expr.Frame) :
    (Walk.leaf chk ss).run f = ((fun _ => (f, ss)) <$> chk f) := rfl

private theorem programWithUint32GuardAndStore_segment_ok
    (w : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    (p : Cursor) (σ : DistState) :
    ((Nested.programWithUint32GuardAndStore w layout lib).segment (.ok p)).run σ =
      (Prod.fst <$> (Nested.walkWithUint32GuardAndStore w layout p lib).run
        (p.frame σ)).toOption.map (·.memory) := rfl

private theorem programWithUint32GuardAndStore_next_ok
    (w : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    (p : Cursor) (σ : DistState) :
    (Nested.programWithUint32GuardAndStore w layout lib).next (.ok p) σ =
      ((Nested.walkWithUint32GuardAndStore w layout p lib).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore
          w layout fr.1).toOption.getD .finish := rfl

private theorem k19_suffix_walk_shape
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid : Nat)
    (σ : DistState) (lib : Ops.Library) :
    let w := k19Worker r ctaIdx g t
    let p0 := k19SuffixCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid
    let f0 : Expr.Frame :=
      ⟨σ, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
        k19SuffixFixed, none⟩
    (Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run f0 =
      ((stmtsFx w k19RawHeaderStmts lib).run f0 >>= fun f3 =>
        Expr.eval f3 (.binary .le (.ident `segment) (.ident `segment_end)) >>= fun
          | .boolean Bool.true =>
            (stmtsFx w k19RawInnerTilingStmts lib).run f3 >>= fun fPost =>
              (fun _ => (fPost, [k19AtomStmt, k19GuardBranch])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p0
                  [k19AtomStmt, k19GuardBranch] fPost
          | .boolean Bool.false =>
            (fun _ => (f3, [])) <$>
              Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p0 [] f3
          | _ => .error "expected a boolean condition") := by
  intro w p0 f0
  have hp0 : p0 = Cursor.start
      ⟨.single default, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
        k19SuffixFixed, none⟩
      (k19RawHeaderStmts ++
        [.branch (.binary .le (.ident `segment) (.ident `segment_end))
          (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []])
      k19Signals := k19SuffixCursor_eq_ast r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid
  have hbranch : (Macro.anyNestedList (Cursor.site p0.signals) p0.code ||
      Uint32GuardCut.hasUint32GuardList p0.code) = Bool.true := by
    rw [hp0]
    simp only [Cursor.code, Cursor.start, k19Signals]
    decide
  unfold Nested.walkWithUint32GuardAndStore
  rw [if_pos hbranch]
  have hp0pend : p0.pending = none := by rw [hp0]; rfl
  have hp0sig : p0.signals = k19Signals := by rw [hp0]; rfl
  have hp0todo : p0.todo = k19RawHeaderStmts ++
      [.branch (.binary .le (.ident `segment) (.ident `segment_end))
        (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []] := by
    rw [hp0]; rfl
  rw [hp0pend, hp0todo, hp0sig]
  set chk := Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p0
  set K0 := Walk.leaf (chk []) []
  have hbr : Nested.walkLWithUint32Guard w k19Signals chk
      [.branch (.binary .le (.ident `segment) (.ident `segment_end))
        (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []] [] K0 lib =
      .cond (Expr.eval · (.binary .le (.ident `segment) (.ident `segment_end)))
        (Expr.evalReads · (.binary .le (.ident `segment) (.ident `segment_end))) fun
        | .boolean Bool.true =>
            Nested.walkLWithUint32Guard w k19Signals chk
              (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) [] K0 lib
        | .boolean Bool.false => K0
        | _ => .fail "expected a boolean condition" :=
    walkL_branch_plain_cond w k19Signals chk _ _ K0 lib rfl rfl (by decide)
  have hinnerW : Nested.walkLWithUint32Guard w k19Signals chk
      (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) [] K0 lib =
      .seq (stmtFx w k19RawInnerTilingStmts[0]! lib)
        (.seq (stmtFx w k19RawInnerTilingStmts[1]! lib)
          (.seq (stmtFx w k19RawInnerTilingStmts[2]! lib)
            (.seq (stmtFx w k19RawInnerTilingStmts[3]! lib)
              (.seq (stmtFx w k19RawInnerTilingStmts[4]! lib)
                (.leaf (chk [k19AtomStmt, k19GuardBranch]) [k19AtomStmt, k19GuardBranch]))))) := by
    simp only [k19RawInnerTilingStmts, List.cons_append, List.nil_append]
    rw [walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl,
        walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl,
        walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl,
        walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl,
        walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl]
    have hsite : Nested.walkLWithUint32Guard w k19Signals chk
        [k19AtomStmt, k19GuardBranch] [] K0 lib =
        .leaf (chk [k19AtomStmt, k19GuardBranch]) [k19AtomStmt, k19GuardBranch] :=
      walkL_site_head w k19Signals chk _ _ [k19GuardBranch] K0 lib
    rw [hsite]
    rfl
  have hhdrW : Nested.walkLWithUint32Guard w k19Signals chk
      (k19RawHeaderStmts ++
        [.branch (.binary .le (.ident `segment) (.ident `segment_end))
          (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []]) [] K0 lib =
      .seq (stmtFx w k19RawHeaderStmts[0]! lib)
        (.seq (stmtFx w k19RawHeaderStmts[1]! lib)
          (.seq (stmtFx w k19RawHeaderStmts[2]! lib)
            (Nested.walkLWithUint32Guard w k19Signals chk
              [.branch (.binary .le (.ident `segment) (.ident `segment_end))
                (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []] [] K0 lib))) := by
    simp only [k19RawHeaderStmts, List.cons_append, List.nil_append]
    rw [walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl,
        walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl,
        walkL_assign_cons _ _ _ _ _ _ _ _ _ rfl]
    rfl
  rw [hhdrW, hbr, walk_seq_writeback_none, walk_seq3_run, stmtsFx_eq_seq3,
    ← k19RawHeaderStmts_eq_list]
  congr 1
  funext f3
  rw [walk_cond_run]
  congr 1
  funext v
  cases v with
  | boolean b =>
    cases b with
    | «false» => exact walk_leaf_run _ _ f3
    | «true» =>
      rw [hinnerW, walk_seq5_run, stmtsFx_eq_seq5, ← k19RawInnerTilingStmts_eq_list]
      rfl
  | _ => rfl

private theorem k19_suffix_walk_postAtom_eq
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM old : Nat)
    (σ : DistState) (lib : Ops.Library) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19SuffixPostAtomCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM old
    let g0 : Uint32GuardCut.Uint32CastGuard :=
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩
    (Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run (p1.frame σ) =
      ((LocalWord.writeback w p1.pending).run (p1.frame σ) >>= fun f1 =>
        Uint32GuardCut.evalLocalUint32CastCond w f1 g0 >>= fun
          | Bool.true =>
            (fun _ => (f1, [k19StStmt])) <$>
              Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 [k19StStmt]
                f1
          | Bool.false =>
            (fun _ => (f1, [])) <$>
              Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 [] f1) := by
  intro w p1 g0
  have hbranch : (Macro.anyNestedList (Cursor.site p1.signals) p1.code ||
      Uint32GuardCut.hasUint32GuardList p1.code) = Bool.true := rfl
  have hsiteB : Cursor.site p1.signals (.branch expectedThresholdCond [k19StStmt] []) =
      Bool.false := rfl
  have hsiteSt : Cursor.site p1.signals
      (.invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]) = Bool.true := rfl
  have hguard : Uint32GuardCut.uint32CastGuard? expectedThresholdCond = some g0 := rfl
  unfold Nested.walkWithUint32GuardAndStore
  rw [if_pos hbranch]
  dsimp only [Walk.seq]
  congr 1
  funext f1
  show (Nested.walkSWithUint32Guard w p1.signals
      (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1)
      k19GuardBranch []
      (.leaf (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 []) [])
      lib).run f1 = _
  unfold Nested.walkSWithUint32Guard
  rw [show k19GuardBranch = .branch expectedThresholdCond [k19StStmt] [] from rfl]
  dsimp only
  rw [if_neg (by rw [hsiteB]; decide), hguard]
  dsimp only [Walk.cond]
  congr 1
  funext b
  cases b
  · rfl
  · show (Nested.walkSWithUint32Guard w p1.signals
        (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1)
        k19StStmt [] _ lib).run f1 = _
    unfold Nested.walkSWithUint32Guard
    rw [show k19StStmt = .invoke `T.st
      [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release")] from rfl]
    dsimp only
    unfold Nested.plain
    rw [if_pos hsiteSt]
    rfl

private theorem evalLocalUint32CastCond_gen
    {ctx : Worker} {f : Expr.Frame} {g : Uint32GuardCut.Uint32CastGuard} {reg : Expr.Region}
    {grp t old : Nat} {k : Int}
    (hth : ctx.thread = some (grp, t))
    (hres : Uint32GuardCut.resolveUint32Cell f g.buf g.coords = .ok reg)
    (hsp : reg.base.space = .local ctx.cta t)
    (hcell : f.memory.cell reg.base = .of .nat old)
    (hold : old < 2 ^ 31)
    (hrhs : Expr.eval f g.rhs = .ok (.integer k)) :
    Uint32GuardCut.evalLocalUint32CastCond ctx f g = .ok (g.op.eval (old : Int) k) := by
  have hread : Uint32GuardCut.readUint32AsInt32 (.of .nat old) = .ok (old : Int) := by
    have hr : (MemCell.of .nat old).readAs .nat = some old := rfl
    unfold Uint32GuardCut.readUint32AsInt32
    rw [hr]; dsimp only; rw [if_pos hold]; rfl
  unfold Uint32GuardCut.evalLocalUint32CastCond
  rw [hth]; dsimp only
  rw [hres]; dsimp only [bind, Except.bind]
  rw [if_pos hsp, hcell, hread]; dsimp only [bind, Except.bind]
  unfold Uint32GuardCut.evalSignedRhs
  rw [hrhs]; rfl

private theorem k19_suffix_evalLocalCond_ok
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM old : Nat)
    (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19SuffixPostAtomCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM old
    let σ1 := σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old)
    Uint32GuardCut.evalLocalUint32CastCond w (p1.frame σ1)
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
      .ok (decide (old = numPidN * tiledMSize - 1)) := by
  intro w p1 σ1
  have hlu : Uint32GuardCut.lookupRegion (p1.frame σ1) `val =
      .ok ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩ := rfl
  have hsub : Expr.subscripts (p1.frame σ1) [.atIndex (.integer 0)] =
      .ok [.point ((0 : Nat) : Int)] := by
    have h0 : Expr.eval (p1.frame σ1) (.integer 0) = .ok (.integer 0) := eval_nat_lit (by decide)
    rw [Expr.subscripts, h0]
    with_unfolding_all rfl
  have hres : Uint32GuardCut.resolveUint32Cell (p1.frame σ1) `val [.atIndex (.integer 0)] =
      .ok ⟨k19ValAddr r ctaIdx t, [], .nat, Bool.false⟩ := by
    unfold Uint32GuardCut.resolveUint32Cell
    rw [hlu]; dsimp only [bind, Except.bind]
    rw [hsub]; dsimp only [bind, Except.bind]
    rw [select_dense1_s (k19ValAddr r ctaIdx t) 1 .nat Bool.false 0 (by omega)]
    simp [k19ValAddr, pure, Except.pure]
  have hcell : (p1.frame σ1).memory.cell (k19ValAddr r ctaIdx t) = .of .nat old := by
    simp [Cursor.frame, σ1]
  have hn : Expr.eval (p1.frame σ1) (.ident `num_pid_n) = .ok (.integer numPidN) :=
    eval_ident_of_lookup rfl
  have ht : Expr.eval (p1.frame σ1) (.ident `tiled_m_size) = .ok (.integer tiledMSize) :=
    eval_ident_of_lookup rfl
  have h1lit : Expr.eval (p1.frame σ1) (.integer 1) = .ok (.integer 1) := eval_nat_lit (by decide)
  have hmul : Expr.eval (p1.frame σ1) (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) =
      .ok (.integer ((numPidN : Int) * tiledMSize)) := by
    have hprod : ((numPidN * tiledMSize : Nat) : Int) = (numPidN : Int) * tiledMSize :=
      Nat.cast_mul numPidN tiledMSize
    exact eval_mul_int_ok hn ht (by omega) (by omega)
  have hrhs : Expr.eval (p1.frame σ1)
      (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
      .ok (.integer ((numPidN : Int) * tiledMSize - 1)) := by
    have hprod : ((numPidN * tiledMSize : Nat) : Int) = (numPidN : Int) * tiledMSize :=
      Nat.cast_mul numPidN tiledMSize
    exact eval_sub_int hmul h1lit (by omega) (by omega)
  rw [evalLocalUint32CastCond_gen (ctx := w) (reg := ⟨k19ValAddr r ctaIdx t, [], .nat, Bool.false⟩)
    rfl hres rfl hcell hold hrhs]
  dsimp only [Uint32GuardCut.CmpOp.eval]
  congr 1
  have hprod : ((numPidN * tiledMSize : Nat) : Int) = (numPidN : Int) * tiledMSize :=
    Nat.cast_mul numPidN tiledMSize
  exact decide_eq_decide.mpr (by omega)

/-- Symbolic execution of the contiguous verbatim post-GEMM barrier suffix
`k19RawPostGemmSuffix` (`k19RawBody.drop 16` from `References.program`: 4 top-level statements,
where `[19]`'s branch holds 7 statements plus the nested `T.st`) starting from the hand-built
parametric frame `k19SuffixNames` (which supplies `M`, `M_per_rank`, `block_M`, `num_pid_n`,
`pid_m`, `tid`, the two signal buffers at `.nat`, and `val` at `.nat` standing in for `[0..11]`,
fixing divisible shapes `M_per_rank = tiledMSize * blockM` and `M = numLocalRank * M_per_rank`) for
active thread `tid = 0`, arbitrary rank `r`, CTA `ctaIdx`, warp/thread `(g, t)`, `numLocalRank`,
`tiledMSize`, `blockM`, `numPidN`, `pidM < numLocalRank * tiledMSize`, `old < 2^31`, arbitrary `σ`,
and arbitrary `lib`:
- Step 1 runs verbatim `[16..18]`, evaluates `segment <= segment_end` to `true`, runs verbatim
  `[19][0..4]` (computing `m_start`, `m_end`, `tiled_m_start`, `tiled_m_end`,
  `tiled_m_size = tiledMSize`), preserves `σ`, emits exact
  `(prodAddEmit r (pidM / tiledMSize) ctaIdx .release).event` with `.update (CursorEvent.addWord 1)`
  (agreeing pointwise with `Proofs.addOneCell` and transferring
  `Proofs.upstream_release_only_atom_add_no_sync`), and returns `k19SuffixPostAtomCursor`.
- Step 2 writes back `val[0] := .of .nat old`, evaluates verbatim
  `T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1`, and emits exact
  `(prodSignalEmit r (pidM / tiledMSize) ctaIdx (.atomic .gpu .release))` if and only if
  `old = numPidN * tiledMSize - 1`, terminating cleanly with `.finish` otherwise. -/
theorem k19_verbatim_post_gemm_suffix_active_symbolic
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM old : Nat)
    (hT : 0 < tiledMSize) (hB : 0 < blockM)
    (hM : numLocalRank * (tiledMSize * blockM) < 2 ^ 31)
    (hpid : pidM < numLocalRank * tiledMSize)
    (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let seg := pidM / tiledMSize
    let p0 := k19SuffixCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0
    let p1 := k19SuffixPostAtomCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM old
    let prog := Nested.programWithUint32GuardAndStore w k19Layout lib
    let σ1 := σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old)
    (prog.segment (.ok p0)).run σ = some σ ∧
    (∃ m1 k1,
      prog.next (.ok p0) σ = .emitGroup m1 [] k1 ∧
      m1.actor = w.agent ∧
      m1.event = (prodAddEmit r seg ctaIdx .release).event ∧
      m1.data = .update (CursorEvent.addWord (BitVec.ofInt 32 1)) ∧
      (∀ p : Addr, ¬ SyncEdge .global p (prodAgent r 0, m1.event) (prodAgent r 1, m1.event)) ∧
      k1 [some (.of .nat old)] = .ok p1) ∧
    (prog.segment (.ok p1)).run σ = some σ1 ∧
    ((∃ m2 k2,
        prog.next (.ok p1) σ = .emitGroup m2 [] k2 ∧
        m2.actor = w.agent ∧
        m2.event = (prodSignalEmit r seg ctaIdx (.atomic .gpu .release)).event ∧
        m2.data = (prodSignalEmit r seg ctaIdx (.atomic .gpu .release)).data ∧
        ∀ τ, prog.next (k2 []) τ = .finish) ↔
      oldNatOf [some (.of .nat old)] = numPidN * tiledMSize - 1) ∧
    (prog.next (.ok p1) σ = .finish ↔
      oldNatOf [some (.of .nat old)] ≠ numPidN * tiledMSize - 1) := by
  intro w seg p0 p1 prog σ1
  have ha := k19_suffix_arith_facts hT hB hpid
  have hsegLt : seg < numLocalRank := ha.1
  have hMPRpos : 0 < tiledMSize * blockM := Nat.mul_pos hT hB
  have hsegLt31 : seg < 2 ^ 31 := by
    have hle : numLocalRank ≤ numLocalRank * (tiledMSize * blockM) :=
      Nat.le_mul_of_pos_right _ hMPRpos
    omega
  obtain ⟨k1, hcut1, hk1⟩ :=
    k19_suffix_resolveAtom_symbolic r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM hsegLt
  have hhdr := k19_suffix_step_header r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM 0
    hT hB hM hpid (by omega) σ lib
  have hinner := k19_suffix_step_inner_tiling r ctaIdx g t numLocalRank tiledMSize blockM numPidN
    pidM hT hB hM hpid σ lib
  let fPost : Expr.Frame :=
    ⟨σ, k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM,
      k19SuffixFixed, none⟩
  have hp0 : p0 = Cursor.start
      ⟨.single default, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0,
        k19SuffixFixed, none⟩
      (k19RawHeaderStmts ++
        [.branch (.binary .le (.ident `segment) (.ident `segment_end))
          (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []])
      k19Signals := k19SuffixCursor_eq_ast r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0
  have hcutPost : (Nested.resume p0 [k19AtomStmt, k19GuardBranch]).cutAfterWith
      Cursor.resolveCutWithUint32GuardAndStore w k19Layout fPost =
      (Cursor.start
        ⟨.single default,
          k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM,
          k19SuffixFixed, none⟩
        [k19GuardBranch] k19Signals).resolveCutWithUint32GuardAndStore
        k19AtomStmt w.agent k19Layout := by
    have hterm : (Nested.resume p0 [k19AtomStmt, k19GuardBranch]).terminal = none := by
      rw [hp0]; rfl
    have hrest : (Nested.resume p0 [k19AtomStmt, k19GuardBranch]).rest =
        [k19AtomStmt, k19GuardBranch] := by
      rw [hp0]; rfl
    unfold Cursor.cutAfterWith
    rw [hterm, hrest]
    dsimp only
    rw [hp0]; rfl
  have hchk1 : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p0
      [k19AtomStmt, k19GuardBranch] fPost = .ok () := by
    unfold Nested.checkWith
    rw [hcutPost, hcut1]; rfl
  let f3 : Expr.Frame :=
    ⟨σ,
      (`segment, .integer ((seg + 0 : Nat) : Int)) ::
      (`segment_end, .integer seg) ::
      (`segment_start, .integer seg) ::
      k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0,
      k19SuffixFixed, none⟩
  have hf0eq : p0.frame σ =
      ⟨σ, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM 0,
        k19SuffixFixed, none⟩ := by rw [hp0]; rfl
  have hwalk1 : (Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run (p0.frame σ) =
      .ok (fPost, [k19AtomStmt, k19GuardBranch]) := by
    have hcond : Expr.eval f3
        (.binary .le (.ident `segment) (.ident `segment_end)) = .ok (.boolean Bool.true) := by
      have hs1 : Expr.eval f3 (.ident `segment) = .ok (.integer seg) := by
        simpa [Nat.add_zero] using (eval_ident_of_lookup (f := f3) (n := `segment) rfl)
      have hs2 : Expr.eval f3 (.ident `segment_end) = .ok (.integer seg) :=
        eval_ident_of_lookup (f := f3) rfl
      have hle := eval_le_nat hs1 hs2
      simpa using hle
    have hinner' : (stmtsFx w k19RawInnerTilingStmts lib).run f3 = .ok fPost := by
      simpa [f3, Nat.add_zero] using hinner
    rw [hf0eq, k19_suffix_walk_shape r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM 0 σ lib,
      hhdr, except_bind_ok, hcond, except_bind_ok, hinner', except_bind_ok, hchk1, except_map_ok]
  -- Step 2 walk on p1
  have hold32 : old < 2 ^ 32 := Nat.lt_trans hold (Nat.pow_lt_pow_right (by decide) (by decide))
  have hwb : (LocalWord.writeback w p1.pending).run (p1.frame σ) = .ok (p1.frame σ1) := by
    have hMod : (BitVec.ofNat 32 old).toNat = old := by
      rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt hold32
    have h0 : (LocalWord.writeback w p1.pending).run (p1.frame σ) =
        .ok (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat (BitVec.ofNat 32 old).toNat))) := by
      simp only [LocalWord.writeback, w, k19Worker, p1, k19SuffixPostAtomCursor, k19ValAddr,
        ↓reduceIte]
      with_unfolding_all rfl
    rw [hMod] at h0
    exact h0
  have hcond2 := k19_suffix_evalLocalCond_ok r ctaIdx g t numLocalRank tiledMSize blockM numPidN
    pidM old hK1 hK2 hold σ
  have hst := k19_suffix_resolveSt_symbolic r ctaIdx g t numLocalRank tiledMSize blockM numPidN
    pidM hsegLt
  have hchkSt : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 [k19StStmt]
      (p1.frame σ1) = .ok () := by
    unfold Nested.checkWith
    have hcut : (Nested.resume p1 [k19StStmt]).cutAfterWith
        Cursor.resolveCutWithUint32GuardAndStore w k19Layout (p1.frame σ1) =
        (k19SuffixDoneCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN
          pidM).resolveCutWithUint32GuardAndStore k19StStmt w.agent k19Layout := by
      with_unfolding_all rfl
    rw [hcut, hst]; rfl
  have hchkNil : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 []
      (p1.frame σ1) = .ok () := by
    with_unfolding_all rfl
  have hwalk2 : (Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run (p1.frame σ) =
      .ok (p1.frame σ1, if old = numPidN * tiledMSize - 1 then [k19StStmt] else []) := by
    rw [k19_suffix_walk_postAtom_eq r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM old σ lib,
      hwb, except_bind_ok, hcond2, except_bind_ok]
    by_cases heq : old = numPidN * tiledMSize - 1
    · rw [if_pos heq, decide_eq_true heq]; dsimp only; rw [hchkSt, except_map_ok]
    · rw [if_neg heq, decide_eq_false heq]; dsimp only; rw [hchkNil, except_map_ok]
  have hnext2Eq : old = numPidN * tiledMSize - 1 →
      prog.next (.ok p1) σ =
        .emitGroup
          ⟨w.agent,
            .access .store (scatterAddr r seg) (.atomic .gpu .release),
            .store (.of .nat 1)⟩
          []
          (fun _ => .ok (k19SuffixDoneCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM)) ∧
      ∀ τ, prog.next (.ok (k19SuffixDoneCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM))
        τ = .finish := by
    intro heq
    refine ⟨?_, fun τ => by rw [programWithUint32GuardAndStore_next_ok]; with_unfolding_all rfl⟩
    rw [programWithUint32GuardAndStore_next_ok, hwalk2, if_pos heq, except_bind_ok]
    have hcut : (Nested.resume p1 [k19StStmt]).cutAfterWith
        Cursor.resolveCutWithUint32GuardAndStore w k19Layout (p1.frame σ1) =
        (k19SuffixDoneCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN
          pidM).resolveCutWithUint32GuardAndStore k19StStmt w.agent k19Layout := by
      with_unfolding_all rfl
    rw [hcut, hst]; rfl
  have hnext2Ne : old ≠ numPidN * tiledMSize - 1 → prog.next (.ok p1) σ = .finish := by
    intro hne
    rw [programWithUint32GuardAndStore_next_ok, hwalk2, if_neg hne, except_bind_ok]
    with_unfolding_all rfl
  have holdNat : oldNatOf [some (.of .nat old)] = old := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [programWithUint32GuardAndStore_segment_ok, hwalk1]; rfl
  · refine ⟨⟨w.agent, .access .update (counterAddr r seg) (.atomic .gpu .release),
        .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩, k1, ?_, rfl, rfl, rfl,
      fun p => (upstream_release_only_atom_add_no_sync r seg p).2, hk1 old hold32⟩
    rw [programWithUint32GuardAndStore_next_ok, hwalk1, except_bind_ok, hcutPost, hcut1]; rfl
  · rw [programWithUint32GuardAndStore_segment_ok, hwalk2]; rfl
  · rw [holdNat]
    refine ⟨?_, ?_⟩
    · rintro ⟨m2, k2, hnext, -⟩
      by_contra hne
      rw [hnext2Ne hne] at hnext
      cases hnext
    · intro heq
      obtain ⟨h1', h2'⟩ := hnext2Eq heq
      exact ⟨_, _, h1', rfl, rfl, rfl, h2'⟩
  · rw [holdNat]
    refine ⟨?_, hnext2Ne⟩
    intro hfin heq
    rw [(hnext2Eq heq).1] at hfin
    cases hfin

/-- Symbolic execution of the contiguous verbatim post-GEMM barrier suffix `k19RawPostGemmSuffix`
for any inactive thread `tid ≥ 1` (`pidM / tiledMSize + tid < 2^31`): `segment <= segment_end`
evaluates to `false`, the segment preserves `σ`, and `next` returns `.finish` with zero distributed
events emitted. -/
theorem k19_verbatim_post_gemm_suffix_inactive_symbolic
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid : Nat)
    (hT : 0 < tiledMSize) (hB : 0 < blockM)
    (hM : numLocalRank * (tiledMSize * blockM) < 2 ^ 31)
    (hpid : pidM < numLocalRank * tiledMSize)
    (htidPos : 1 ≤ tid) (htid : pidM / tiledMSize + tid < 2 ^ 31)
    (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let p0 := k19SuffixCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid
    let prog := Nested.programWithUint32GuardAndStore w k19Layout lib
    (prog.segment (.ok p0)).run σ = some σ ∧
    prog.next (.ok p0) σ = .finish := by
  intro w p0 prog
  set seg := pidM / tiledMSize
  have hhdr := k19_suffix_step_header r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid
    hT hB hM hpid htid σ lib
  let f3 : Expr.Frame :=
    ⟨σ,
      (`segment, .integer ((seg + tid : Nat) : Int)) ::
      (`segment_end, .integer seg) ::
      (`segment_start, .integer seg) ::
      k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
      k19SuffixFixed, none⟩
  have hp0 : p0 = Cursor.start
      ⟨.single default, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
        k19SuffixFixed, none⟩
      (k19RawHeaderStmts ++
        [.branch (.binary .le (.ident `segment) (.ident `segment_end))
          (k19RawInnerTilingStmts ++ [k19AtomStmt, k19GuardBranch]) []])
      k19Signals := k19SuffixCursor_eq_ast r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid
  have hf0eq : p0.frame σ =
      ⟨σ, k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid,
        k19SuffixFixed, none⟩ := by rw [hp0]; rfl
  have hcond : Expr.eval f3
      (.binary .le (.ident `segment) (.ident `segment_end)) = .ok (.boolean Bool.false) := by
    have hs1 : Expr.eval f3 (.ident `segment) = .ok (.integer ((seg + tid : Nat) : Int)) :=
      eval_ident_of_lookup (f := f3) rfl
    have hs2 : Expr.eval f3 (.ident `segment_end) = .ok (.integer seg) :=
      eval_ident_of_lookup (f := f3) rfl
    have hle := eval_le_nat hs1 hs2
    have hnot : ¬ (seg + tid ≤ seg) := by omega
    rw [decide_eq_false hnot] at hle
    exact hle
  have hcutNil : (Nested.resume p0 []).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore
      w k19Layout f3 = .ok .finish := by
    have hterm : (Nested.resume p0 []).terminal = none := by rw [hp0]; rfl
    have hrest : (Nested.resume p0 []).rest = [] := by rw [hp0]; rfl
    unfold Cursor.cutAfterWith
    rw [hterm, hrest]
  have hchkNil : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p0 [] f3 =
      .ok () := by
    unfold Nested.checkWith
    rw [hcutNil]; rfl
  have hwalk : (Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run (p0.frame σ) =
      .ok (f3, []) := by
    rw [hf0eq, k19_suffix_walk_shape r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid σ lib,
      hhdr, except_bind_ok, hcond, except_bind_ok, hchkNil, except_map_ok]
  refine ⟨?_, ?_⟩
  · rw [programWithUint32GuardAndStore_segment_ok, hwalk]; rfl
  · rw [programWithUint32GuardAndStore_next_ok, hwalk, except_bind_ok, hcutNil]; rfl

private theorem k19SuffixNames_scoped
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid : Nat) :
    Expr.Scoped (k19Worker r ctaIdx g t).agent
      (k19SuffixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid) := by
  intro n reg hmem
  simp only [k19SuffixNames, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ |
    ⟨-, h⟩ | ⟨-, h⟩
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, Worker.agent, k19Worker, counterAddr]
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, Worker.agent, k19Worker, scatterAddr]
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, Worker.agent, k19Worker, k19ValAddr]
  all_goals cases h

private theorem k19PostPrefixNames_scoped
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM : Nat) :
    Expr.Scoped (k19Worker r ctaIdx g t).agent
      (k19PostPrefixNames r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM) := by
  intro n reg hmem
  simp only [k19PostPrefixNames, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    Prod.mk.injEq] at hmem
  rcases hmem with (⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩) | htail
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · cases h
  · exact k19SuffixNames_scoped r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM 0 n reg htail

/-- Closed `FootprintSound` (zero open `Expr.Scoped` premise) for both Step 1 (`k19SuffixCursor`)
and Step 2 (`k19SuffixPostAtomCursor`) of `Nested.programWithUint32GuardAndStore` on verbatim
`k19RawPostGemmSuffix`. -/
theorem k19_verbatim_post_gemm_suffix_footprintSound
    (r : Rank) (ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid old : Nat) :
    let w := k19Worker r ctaIdx g t
    ((Nested.programWithUint32GuardAndStore w k19Layout).segment
      (.ok (k19SuffixCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM tid))).FootprintSound ∧
    ((Nested.programWithUint32GuardAndStore w k19Layout).segment
      (.ok (k19SuffixPostAtomCursor r ctaIdx t numLocalRank tiledMSize blockM numPidN pidM old))).FootprintSound := by
  refine ⟨?_, ?_⟩
  · refine Nested.programWithUint32GuardAndStore_sound (thread_allocsScoped _ _ _) k19Layout _ ?_
    intro p hp; cases hp
    exact k19SuffixNames_scoped r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM tid
  · refine Nested.programWithUint32GuardAndStore_sound (thread_allocsScoped _ _ _) k19Layout _ ?_
    intro p hp; cases hp
    exact k19PostPrefixNames_scoped r ctaIdx g t numLocalRank tiledMSize blockM numPidN pidM

/-! ## Section 4: Concrete Verbatim `Nested.threadLaunchAtWithUint32GuardAndStore` Witnesses -/

private noncomputable def stepProgAt (prog : AgentProgram (Except String Cursor))
    (pc : Except String Cursor) (σ : DistState) (res : List (Option MemCell)) :
    Option (Event × AccessValue × Except String Cursor) :=
  match prog.next pc σ with
  | .finish => none
  | .emitGroup m [] k => some (m.event, m.data, k res)
  | .emitGroup _ (_ :: _) _ => none

private noncomputable def runTwoStepAt (prog : AgentProgram (Except String Cursor))
    (pc0 : Except String Cursor) (σ0 : DistState) (cellAddr : Addr) (oldVal : Nat) :
    Option (Event × MemCell × Option (Event × AccessValue) × Bool) :=
  match stepProgAt prog pc0 σ0 [some (.of .nat oldVal)] with
  | none => none
  | some (e1, _, pc1) =>
    match (prog.segment pc1).run σ0 with
    | none => none
    | some τ1 =>
      match prog.next pc1 σ0 with
      | .finish => some (e1, τ1.cell cellAddr, none, Bool.true)
      | .emitGroup m [] k =>
        let pc2 := k []
        let doneAfter := match prog.next pc2 τ1 with | .finish => Bool.true | _ => Bool.false
        some (e1, τ1.cell cellAddr, some (m.event, m.data), doneAfter)
      | .emitGroup _ (_ :: _) _ => none

/-! ### 4A. Contiguous verbatim post-GEMM suffix (`k19PostGemmSuffix` = `k19BoundBody.drop 16`) -/

/-- Hand-written `ScaleArgs` for running the contiguous verbatim post-GEMM barrier suffix
`k19PostGemmSuffix` (`k19BoundBody.drop 16`, 4 top-level statements with 7 branch statements plus
the nested `T.st`; zero synthetic prefix statements in the body) on rank 0, CTA 0, thread `tx`,
hand-supplying `pid_m = 0`, `tid = tx`, `num_pid_n = 2` as launch consts plus a hand-built `.nat`
`val` tensor (`includeValTensor := true`), moving `#3139`'s 3-statement synthetic prefix into launch
consts. -/
def k19SuffixArgs (tx : Nat) : ScaleArgs :=
  mkK19Args 0 0 tx [(`pid_m, .integer 0), (`tid, .integer tx), (`num_pid_n, .integer 2)] Bool.true

/-- Single-thread map for the contiguous verbatim post-GEMM suffix launch. -/
def k19SuffixThreads (tx : Nat) : Agent → Option ScaleArgs :=
  fun a => if a = (k19SuffixArgs tx).threadAgent then some (k19SuffixArgs tx) else none

/-- Concrete last-arriver witness (`tid = 0`, `old = 3 = 2 * 2 - 1`) driving the contiguous
verbatim post-GEMM suffix `k19PostGemmSuffix` (`k19BoundBody.drop 16`, zero synthetic statements)
through `bindLaunch` + `Nested.threadLaunchAtWithUint32GuardAndStore`. -/
theorem k19_verbatim_suffix_last_arriver_witness (env : Dist.Launch Unit) :
    let a := k19SuffixArgs 0
    let L := bindLaunch (k19SuffixThreads 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19SuffixThreads 0) k19PostGemmSuffix k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      runTwoStepAt (L.program a.threadAgent) pc0 k19State2 (k19ValAddr 0 0 0) 3) =
      some ((prodAddEmit 0 0 0 .release).event,
        .of .nat 3,
        some ((prodSignalEmit 0 0 0 (.atomic .gpu .release)).event,
          (prodSignalEmit 0 0 0 (.atomic .gpu .release)).data),
        Bool.true) := by
  rfl'

/-- Concrete non-last-arriver witness (`tid = 0`, `old = 2 ≠ 3`) driving the contiguous verbatim
post-GEMM suffix `k19PostGemmSuffix` (`k19BoundBody.drop 16`, zero synthetic statements) through
`bindLaunch` + `Nested.threadLaunchAtWithUint32GuardAndStore`. -/
theorem k19_verbatim_suffix_non_last_arriver_witness (env : Dist.Launch Unit) :
    let a := k19SuffixArgs 0
    let L := bindLaunch (k19SuffixThreads 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19SuffixThreads 0) k19PostGemmSuffix k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      runTwoStepAt (L.program a.threadAgent) pc0 k19State2 (k19ValAddr 0 0 0) 2) =
      some ((prodAddEmit 0 0 0 .release).event,
        .of .nat 2,
        none,
        Bool.true) := by
  rfl'

/-- Concrete inactive-thread witness (`tid = 1`, `segment = 1 > segment_end = 0`) driving the
contiguous verbatim post-GEMM suffix `k19PostGemmSuffix`: the segment succeeds preserving
`k19State2` and `next` returns `.finish` with zero distributed events. -/
theorem k19_verbatim_suffix_inactive_thread_witness (env : Dist.Launch Unit) :
    let a := k19SuffixArgs 1
    let L := bindLaunch (k19SuffixThreads 1)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19SuffixThreads 1) k19PostGemmSuffix k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      (((L.program a.threadAgent).segment pc0).run k19State2).map fun _ =>
        match (L.program a.threadAgent).next pc0 k19State2 with
        | .finish => Bool.true
        | _ => Bool.false) =
      some Bool.true := by
  rfl'

/-- Closed `FootprintSound` (zero open `Expr.Scoped` premise) at the start cursor of the contiguous
verbatim post-GEMM suffix launch (`k19PostGemmSuffix`). -/
theorem k19_verbatim_suffix_launch_footprintSound (env : Dist.Launch Unit) :
    let a := k19SuffixArgs 0
    let L := bindLaunch (k19SuffixThreads 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19SuffixThreads 0) k19PostGemmSuffix k19Signals)
    ∃ pc0, L.start a.threadAgent = some pc0 ∧
      ((L.program a.threadAgent).segment pc0).FootprintSound := by
  intro a L
  have hstart : L.start a.threadAgent =
      some ((Nested.generatedStart a k19State2 k19PostGemmSuffix k19Signals none).map
        (Cursor.bindConsts a.boundConsts)) := by
    rfl'
  refine ⟨_, hstart, ?_⟩
  rw [bindLaunch_program]
  refine Nested.threadLaunchAtWithUint32GuardAndStore_footprints a.threadAgent _ ?_
  intro a' p hth hp
  have ha : a' = a := by
    simp only [k19SuffixThreads, a, ↓reduceIte, Option.some.injEq] at hth
    exact hth.symm
  subst ha
  have hregs : ((Nested.generatedStart a k19State2 k19PostGemmSuffix k19Signals none).map
      (Cursor.bindConsts a.boundConsts)).map
      (fun c => c.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      .ok [⟨⟨.global 0, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 64], .fp16, Bool.false⟩,
           ⟨⟨.global 0, ⟨"B"⟩, 0⟩, Expr.denseAxes [64, 256], .fp16, Bool.false⟩,
           ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
           ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
           ⟨⟨.global 0, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩,
           ⟨k19ValAddr 0 0 0, Expr.denseAxes [1], .nat, Bool.false⟩] := by
    rfl'
  rw [hp] at hregs
  have hlist : (p.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      [⟨⟨.global 0, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 64], .fp16, Bool.false⟩,
       ⟨⟨.global 0, ⟨"B"⟩, 0⟩, Expr.denseAxes [64, 256], .fp16, Bool.false⟩,
       ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
       ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
       ⟨⟨.global 0, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩,
       ⟨k19ValAddr 0 0 0, Expr.denseAxes [1], .nat, Bool.false⟩] :=
    Except.ok.inj hregs
  intro n reg hmem
  have hrmem : reg ∈ p.names.filterMap fun | (_, .region r) => some r | _ => none :=
    List.mem_filterMap.mpr ⟨(n, .region reg), hmem, rfl⟩
  rw [hlist] at hrmem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hrmem
  rcases hrmem with rfl | rfl | rfl | rfl | rfl | rfl
  · rw [ViewName.visible_iff_accessible]; simp [Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, scatterAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, counterAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, ScaleArgs.threadAgent, a, k19SuffixArgs, mkK19Args, k19ValAddr]; rfl

/-! ### 4B. Maximal executable verbatim slice (`[0..7] ++ [9..11] ++ [16..19]`, runtime `val` allocation) -/

/-- Hand-written `ScaleArgs` for running the non-contiguous 15-statement slice
`k19ExecutableVerbatimSlice` (`[0..7] ++ [9..11] ++ [16..19]`, omitting refused `[8]` `swizzle_2d`
and `[12..15]` GEMM compute including `T.copy(C_shared, C[...])`). No hand-built `val` tensor is
supplied: statement `[5]` (`val = T.alloc_local((1,), T.uint32)`) allocates `val` verbatim at
runtime from `k19BoundProg.allocations`. `pid_m_` (standing in for refused `[8]`) is hand-supplied
via `bindLaunch` and not derived from `swizzle_2d` (without it the slice fails with
`unbound name pid_m_`); dropping `[12..15]` omits the C-tile write, so 4B makes no claim about
C-data visibility and does not prove that dropping `[12..15]` leaves the sync tail unchanged. -/
def k19NonGemmArgs (rank ctaIdx tx pidM_ : Nat) : ScaleArgs :=
  mkK19Args rank ctaIdx tx [(`pid_m_, .integer pidM_)] Bool.false

/-- Single-thread map for the maximal executable verbatim slice launch. -/
def k19NonGemmThreads (rank ctaIdx tx pidM_ : Nat) : Agent → Option ScaleArgs :=
  fun a =>
    if a = (k19NonGemmArgs rank ctaIdx tx pidM_).threadAgent
    then some (k19NonGemmArgs rank ctaIdx tx pidM_)
    else none

/-- Rank 0 (`local_rank = 0` via verbatim `T.get_rank()`), `pid_m_ = 0` → verbatim
`pid_m_offset = (0 + 1) * 256 // 128 = 2` → `pid_m = 2` → `segment = 1`, with verbatim runtime
allocation of `val = T.alloc_local((1,), T.uint32)` and verbatim `tid = T.get_thread_binding(0) = 0`:
last-arriver (`old = 3 = 2 * 2 - 1`) emits `counterAddr 0 1` update and `scatterAddr 0 1` store. -/
theorem k19_verbatim_non_gemm_rank0_seg1_last_arriver (env : Dist.Launch Unit) :
    let a := k19NonGemmArgs 0 0 0 0
    let L := bindLaunch (k19NonGemmThreads 0 0 0 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19NonGemmThreads 0 0 0 0) k19ExecutableVerbatimSlice k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      runTwoStepAt (L.program a.threadAgent) pc0 k19State2 (k19ValAddr 0 0 0) 3) =
      some ((prodAddEmit 0 1 0 .release).event,
        .of .nat 3,
        some ((prodSignalEmit 0 1 0 (.atomic .gpu .release)).event,
          (prodSignalEmit 0 1 0 (.atomic .gpu .release)).data),
        Bool.true) := by
  rfl'

/-- Rank 0 non-last-arriver witness (`old = 2 ≠ 3`) on `k19ExecutableVerbatimSlice`: emits
`counterAddr 0 1` update, writes back `val[0] = .of .nat 2`, and finishes with no `T.st`. -/
theorem k19_verbatim_non_gemm_rank0_seg1_non_last_arriver (env : Dist.Launch Unit) :
    let a := k19NonGemmArgs 0 0 0 0
    let L := bindLaunch (k19NonGemmThreads 0 0 0 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19NonGemmThreads 0 0 0 0) k19ExecutableVerbatimSlice k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      runTwoStepAt (L.program a.threadAgent) pc0 k19State2 (k19ValAddr 0 0 0) 2) =
      some ((prodAddEmit 0 1 0 .release).event,
        .of .nat 2,
        none,
        Bool.true) := by
  rfl'

/-- Rank 1 (`local_rank = 1` via verbatim `T.get_rank()`), `pid_m_ = 0` → verbatim cyclic wrap
`pid_m_offset = (1 + 1) * 256 // 128 = 4` → `pid_m = (0 + 4) % 4 = 0` → `segment = 0`:
last-arriver (`old = 3`) emits `counterAddr 1 0` update and `scatterAddr 1 0` store. -/
theorem k19_verbatim_non_gemm_rank1_seg0_last_arriver (env : Dist.Launch Unit) :
    let a := k19NonGemmArgs 1 0 0 0
    let L := bindLaunch (k19NonGemmThreads 1 0 0 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19NonGemmThreads 1 0 0 0) k19ExecutableVerbatimSlice k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      runTwoStepAt (L.program a.threadAgent) pc0 k19State2 (k19ValAddr 1 0 0) 3) =
      some ((prodAddEmit 1 0 0 .release).event,
        .of .nat 3,
        some ((prodSignalEmit 1 0 0 (.atomic .gpu .release)).event,
          (prodSignalEmit 1 0 0 (.atomic .gpu .release)).data),
        Bool.true) := by
  rfl'

/-- Inactive thread (`tx = 1` → verbatim `tid = T.get_thread_binding(0) = 1` → `segment = 2 > 1`)
on `k19ExecutableVerbatimSlice`: completes its segment and finishes with zero distributed events. -/
theorem k19_verbatim_non_gemm_inactive_thread (env : Dist.Launch Unit) :
    let a := k19NonGemmArgs 0 0 1 0
    let L := bindLaunch (k19NonGemmThreads 0 0 1 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19NonGemmThreads 0 0 1 0) k19ExecutableVerbatimSlice k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      (((L.program a.threadAgent).segment pc0).run k19State2).map fun _ =>
        match (L.program a.threadAgent).next pc0 k19State2 with
        | .finish => Bool.true
        | _ => Bool.false) =
      some Bool.true := by
  rfl'

/-- Closed `FootprintSound` (zero open `Expr.Scoped` premise) at the start cursor of the maximal
executable verbatim slice launch (`k19ExecutableVerbatimSlice`). -/
theorem k19_verbatim_non_gemm_launch_footprintSound (env : Dist.Launch Unit) :
    let a := k19NonGemmArgs 0 0 0 0
    let L := bindLaunch (k19NonGemmThreads 0 0 0 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19NonGemmThreads 0 0 0 0) k19ExecutableVerbatimSlice k19Signals)
    ∃ pc0, L.start a.threadAgent = some pc0 ∧
      ((L.program a.threadAgent).segment pc0).FootprintSound := by
  intro a L
  have hstart : L.start a.threadAgent =
      some ((Nested.generatedStart a k19State2 k19ExecutableVerbatimSlice k19Signals none).map
        (Cursor.bindConsts a.boundConsts)) := by
    rfl'
  refine ⟨_, hstart, ?_⟩
  rw [bindLaunch_program]
  refine Nested.threadLaunchAtWithUint32GuardAndStore_footprints a.threadAgent _ ?_
  intro a' p hth hp
  have ha : a' = a := by
    simp only [k19NonGemmThreads, a, ↓reduceIte, Option.some.injEq] at hth
    exact hth.symm
  subst ha
  have hregs : ((Nested.generatedStart a k19State2 k19ExecutableVerbatimSlice k19Signals none).map
      (Cursor.bindConsts a.boundConsts)).map
      (fun c => c.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      .ok [⟨⟨.global 0, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 64], .fp16, Bool.false⟩,
           ⟨⟨.global 0, ⟨"B"⟩, 0⟩, Expr.denseAxes [64, 256], .fp16, Bool.false⟩,
           ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
           ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
           ⟨⟨.global 0, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩] := by
    rfl'
  rw [hp] at hregs
  have hlist : (p.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      [⟨⟨.global 0, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 64], .fp16, Bool.false⟩,
       ⟨⟨.global 0, ⟨"B"⟩, 0⟩, Expr.denseAxes [64, 256], .fp16, Bool.false⟩,
       ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
       ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
       ⟨⟨.global 0, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩] :=
    Except.ok.inj hregs
  intro n reg hmem
  have hrmem : reg ∈ p.names.filterMap fun | (_, .region r) => some r | _ => none :=
    List.mem_filterMap.mpr ⟨(n, .region reg), hmem, rfl⟩
  rw [hlist] at hrmem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hrmem
  rcases hrmem with rfl | rfl | rfl | rfl | rfl
  · rw [ViewName.visible_iff_accessible]; simp [Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, scatterAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, counterAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible]

/-! ## Section 5: Fail-Closed Negative Controls on Verbatim Prefix & Suffix -/

/-- Negative control 1: running verbatim `k19PostGemmSuffix` without binding `pid_m` fails closed
with `.error "unbound name pid_m"` and blocks the segment (`none`). -/
theorem neg_k19_suffix_missing_pid_m :
    let a := mkK19Args 0 0 0 [(`tid, .integer 0), (`num_pid_n, .integer 2)] Bool.true
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ConcretePlan
    ((do
      let c0 ← Nested.generatedStart a k19State2 k19PostGemmSuffix k19Signals none
      let c := c0.bindConsts a.boundConsts
      (Nested.walkWithUint32GuardAndStore a.worker k19Layout c lib).run (c.frame k19State2)) =
      .error s!"unbound name {`pid_m}") ∧
    ((do
      let c0 ← Nested.generatedStart a k19State2 k19PostGemmSuffix k19Signals none
      let c := c0.bindConsts a.boundConsts
      return ((Nested.programWithUint32GuardAndStore a.worker k19Layout lib).segment (.ok c)).run
        k19State2) = .ok none) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 2: with `pid_m = 2` (`segment = 1`, inside `segment <= segment_end`) on a
1-segment `counter_signal_buf` (`extent = 1`), verbatim `k19PostGemmSuffix` fails closed at
`counter_signal_buf[segment]` with `.error "element index outside region"`. -/
theorem neg_k19_suffix_out_of_range_segment :
    let aBase := mkK19Args 0 0 0 [(`pid_m, .integer 2), (`tid, .integer 0), (`num_pid_n, .integer 2)]
      Bool.true
    let aSmall : ScaleArgs :=
      { aBase with
        tensors := aBase.tensors.map fun (n, v) =>
          if n == `counter_signal_buf then
            (`counter_signal_buf, .region ⟨counterAddr 0 0, Expr.denseAxes [1], .nat, Bool.false⟩)
          else (n, v) }
    let lib := Ops.threadLibraryAt aSmall.worker.mode aSmall.worker.support aSmall.worker.rounding
      k19ConcretePlan
    ((do
      let c0 ← Nested.generatedStart aSmall k19State2 k19PostGemmSuffix k19Signals none
      let c := c0.bindConsts aSmall.boundConsts
      (Nested.walkWithUint32GuardAndStore aSmall.worker k19Layout c lib).run (c.frame k19State2)) =
      .error "element index outside region") := by
  rfl'

/-- Negative control 3: feeding upper-half `uint32` value `old = 2^31` (`2147483648`) after Step 1
of verbatim `k19PostGemmSuffix` fails closed at the verbatim guard with
`.error "uint32 value outside signed int32 range"` and blocks Step 2 (`none`). -/
theorem neg_k19_suffix_upper_half_uint32 (env : Dist.Launch Unit) :
    let a := k19SuffixArgs 0
    let L := bindLaunch (k19SuffixThreads 0)
      (Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env k19State2
        (k19SuffixThreads 0) k19PostGemmSuffix k19Signals)
    ((L.start a.threadAgent).bind fun pc0 =>
      match stepProgAt (L.program a.threadAgent) pc0 k19State2 [some (.of .nat 2147483648)] with
      | some (_, _, .ok p1) =>
        let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ConcretePlan
        some ((Nested.walkWithUint32GuardAndStore a.worker k19Layout p1 lib).run (p1.frame k19State2),
              ((L.program a.threadAgent).segment (.ok p1)).run k19State2)
      | _ => none) =
      some (.error "uint32 value outside signed int32 range", none) := by
  rfl'

/-- Negative control 4: starting `k19ExecutableVerbatimSlice` with 2-rank `ScaleArgs` on a 1-rank
`DistState` fails closed at launch start with
`.error "ScaleArgs.numRanks differs from DistState.numRanks"`. -/
theorem neg_k19_non_gemm_wrong_numRanks :
    let a := k19NonGemmArgs 0 0 0 0
    Nested.generatedStart a (.single default) k19ExecutableVerbatimSlice k19Signals none =
      .error "ScaleArgs.numRanks differs from DistState.numRanks" := by
  rfl'

/-- Negative control 5: binding `val` with `.int` (`T.int32`) instead of `.nat` (`T.uint32`) fails
closed at verbatim `val[0] = T.atom_add(...)` inside `k19PostGemmSuffix` with
`.error "expected a thread-private uint32 result cell"`. -/
theorem neg_k19_suffix_non_nat_val :
    let aBase := k19SuffixArgs 0
    let aBad : ScaleArgs :=
      { aBase with
        tensors := aBase.tensors.map fun (n, v) =>
          if n == `val then
            (`val, .region ⟨k19ValAddr 0 0 0, Expr.denseAxes [1], .int, Bool.false⟩)
          else (n, v) }
    let lib := Ops.threadLibraryAt aBad.worker.mode aBad.worker.support aBad.worker.rounding
      k19ConcretePlan
    ((do
      let c0 ← Nested.generatedStart aBad k19State2 k19PostGemmSuffix k19Signals none
      let c := c0.bindConsts aBad.boundConsts
      (Nested.walkWithUint32GuardAndStore aBad.worker k19Layout c lib).run (c.frame k19State2)) =
      .error "expected a thread-private uint32 result cell") := by
  rfl'

/-! ## Section 6: Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_program_bind_and_inventory
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_program_pipeline_refusals
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_full_verbatim_body_first_refusal
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_inlined_swizzle_still_refused
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_gemm_prefix_per_construct_refusals
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_gemm_inner_contract_builds
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_active_symbolic
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_inactive_symbolic
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_footprintSound
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_suffix_last_arriver_witness
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_suffix_non_last_arriver_witness
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_suffix_inactive_thread_witness
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_suffix_launch_footprintSound
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_rank0_seg1_last_arriver
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_rank0_seg1_non_last_arriver
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_rank1_seg0_last_arriver
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_inactive_thread
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_launch_footprintSound
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.neg_k19_suffix_missing_pid_m
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.neg_k19_suffix_out_of_range_segment
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.neg_k19_suffix_upper_half_uint32
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.neg_k19_non_gemm_wrong_numRanks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.neg_k19_suffix_non_nat_val

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_program_bind_and_inventory:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_program_bind_and_inventory
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_full_verbatim_body_first_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_full_verbatim_body_first_refusal
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_gemm_prefix_per_construct_refusals:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_gemm_prefix_per_construct_refusals
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_active_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_active_symbolic
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_inactive_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_post_gemm_suffix_inactive_symbolic
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_suffix_last_arriver_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_suffix_last_arriver_witness
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_rank0_seg1_last_arriver:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_rank0_seg1_last_arriver
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_launch_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink.k19_verbatim_non_gemm_launch_footprintSound

end VeriTile.Bench.TileScaleK19GemmRS.VerbatimPrefixLink
