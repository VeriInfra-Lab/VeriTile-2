import bench.tilelang.k19_gemm_rs.GemmComputeLink
import bench.tilelang.k19_gemm_rs.SwizzlePrefixLink
import VeriTile.TileLang.Scale.Swizzle2dCut
import VeriTile.TileLang.Scale.TileOriginCopy
import VeriTile.TileLang.Scale.LocalNormalCopy
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2596 (K19 verbatim 20-statement `[0..19]` body composition): contiguous verbatim `[0..15]`
CTA composition (`Swizzle2dCut` + `TileOriginCopy`), exact single-granularity blockers on full
verbatim `[0..19]` at both `.thread` and `.cta` granularities, and staged two-granularity
composition of the exact verbatim split `[0..19] = [0..15] ++ [16..19]` on
`bench/tilelang/k19_gemm_rs/References.lean` (`gemm_kernel.main`, `gemm_rs_producer.py:29-65`).

## Explicit inventory of verbatim vs. hand-written parts

- **Verbatim ASTs extracted directly from `References.program.bind`:**
  - `k19FullBody` (`GemmComputeLink.k19BoundBody`): the exact 20-statement kernel body `[0..19]`
    specialized at `M = 512, N = 256, K = 128, num_local_rank = 2, block_M = 128, block_N = 128,
    block_K = 32, threads = 128`, partitioned with zero omissions as
    `k19FullBody = k19CtaPhase ++ k19ThreadTail` (`[0..15] ++ [16..19]`), where
    `k19CtaPhase = k19FullBody.take 12 ++ GemmComputeLink.k19GemmCompute`.
  - `k19SmallFullBody` (`GemmComputeLink.k19SmallBoundBody`): the exact 20-statement kernel body
    `[0..19]` specialized at `M = 4, N = 4, K = 8, num_local_rank = 2, block_M = 2, block_N = 2,
    block_K = 2, threads = 128`, partitioned as `k19SmallCtaPhase ++ k19SmallThreadTail`.
  - `k19BoundAllocs` / `k19SmallBoundAllocs`: the exact 5 allocations extracted by
    `Program.allocations` (`A_shared`, `B_shared`, `C_shared`, `C_local`, `val`).
- **Hand-written parts (explicitly disclosed):**
  - **Factory bindings:** concrete parameter bindings `GemmComputeLink.k19Bindings` (`512 x 256 x 128`)
    and `GemmComputeLink.k19SmallBindings` (`4 x 4 x 8`), retaining default `persistent = False`,
    `dtype = T.float16`, and `accum_dtype = T.float32`.
  - **Launch arguments (`mkK19Args`, `mkK19SmallArgs`):** hand-built `ScaleArgs` binding the 5
    global tensor parameters (`A`, `B`, `C` at `.fp16`; `scatter_signal_buf`, `counter_signal_buf`
    at `.nat` `T.uint32`, because `ScaleArgs.ofSpecializedKernel` refuses `uint32` as proved in
    `VerbatimPrefixLink.k19_program_pipeline_refusals`), `grid`, `binders = [bid]`,
    `threads = [128, 1, 1]`, `threadCoord = [tx, 0, 0]`, and `allocs := k19BoundAllocs` (or
    `k19SmallBoundAllocs`). None of `pid_m_`, `pid_m`, `pid_n`, `pid_m_offset`, `A_shared`,
    `B_shared`, `C_shared`, `C_local`, or `val` is hand-supplied — every one is derived verbatim
    by executing `[0..11]`.
  - **Strict CTA `AllocsScoped` boundary on `[0..15]`:** verbatim statement `[5]`
    (`val = T.alloc_local((1,), T.uint32)`) allocates in `.local (prodCta r bid) 0`, which is not
    `Accessible` to `.cta (prodCta r bid)` (`Access.lean:25`). Consequently `AllocsScoped` does NOT
    hold on `mkK19CtaWorker` when `val` is in `allocs` (proved in Section 2). Statement `[5]`
    touches zero memory cells and `[0..15]` never reads or writes `val`; the post-`[0..15]` frame
    `f1` satisfies `Expr.Scoped a.threadAgent f1.names` for thread `tx = 0`, and `FootprintSound`
    is proved for both the `[12..15]` CTA GEMM segment (`GemmComputeLink`) and the Phase-2
    `[16..19]` thread sync segment (Sections 4 and 5).
  - **Staged two-granularity handoff at `[15] -> [16]` (Sections 4 and 5):** explicitly disclosed
    as a staged CTA-to-thread transition across the `[15] -> [16]` seam (Phase 1 executes
    contiguous verbatim `[0..15]` on a `.cta` worker; Phase 2 executes contiguous verbatim
    `[16..19]` on `.thread` `tx = 0` from the exact unchanged post-`[0..15]` frame `f1`), NOT a
    single unified CTA-or-thread `stmtsFx` run of `[0..19]`. Upstream K19 also omits
    `T.sync_threads()` between `[15]` and `[16]` (`Proofs.program_extracts_k19_ast`), so this
    staged sequential handoff models the arithmetic/event transition after `[15]` completes rather
    than implying intra-CTA memory-order synchronization in upstream K19.

## Summary of proved results

1. **Verbatim 20-statement partition (`k19_full_body_partition`):** exact split
   `[0..19] = [0..15] ++ [16..19]` and `[0..15] = [0..11] ++ [12..15]` on both full-scale
   `k19FullBody` and small-tile `k19SmallFullBody`.
2. **Exact single-granularity blockers on full verbatim `[0..19]`:**
   - **Per-thread (`k19_full_body_thread_first_blocker`):** with `Swizzle2dCut` +
     `Uint32GuardCut` + `Uint32StoreCut`, `[0..11]` succeeds and `[0..19]` fails closed at
     **`[12]` `T.clear(C_local)`** with `.error Ops.fillPartitionFragmentRefusal` (F10, DL-131)
     under both `Ops.threadLibraryAt` and `LocalNormalCopy.threadLibraryWithLocalNormalCopy`, while
     `TileOriginCopy.ctaLibraryWithTileOriginCopy` refuses `.thread` agents at `[13][0]` with
     `.error TileOriginCopy.ctaOnlyTileOriginRefusal`.
   - **Strict CTA scoping & query blockers (`k19_full_body_cta_strict_scope_and_query_blockers`):**
     `¬ AllocsScoped` on `.cta` when `val` (`.local`) is included; restricting to CTA-scoped
     allocations (`AllocsScoped` holds) fails closed at **`[5]` `val = T.alloc_local((1,), T.uint32)`**
     with `.error "unsupported scalar expression"`; leaving `T.get_thread_binding(0)` unlowered
     fails closed at **`[11]` `tid = T.get_thread_binding(0)`** with
     `.error "unsupported scalar expression"`.
   - **Operational CTA full-body walk (`k19_full_body_cta_operational_first_blocker`):** on
     `Nested.generatedStart`-lowered `[0..19]` (`tx = 0`) with `Swizzle2dCut` +
     `TileOriginCopy.ctaLibraryWithTileOriginCopy`, statements `[0..15]`, `[16..18]`, and
     `[19][0..4]` all succeed, and the exact first operational failure is **`[19][5]`
     `val[0] = T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")`** with
     `.error "atomic result needs a thread"` (`Cursor.lean:292`), followed by
     `LocalWord.writeback` (`.error "atomic result needs a thread"`) and `[19][6]`
     `Uint32GuardCut.evalLocalUint32CastCond` (`.error "uint32 local guard needs a thread"`,
     `Uint32GuardCut.lean:228`).
3. **Contiguous verbatim `[0..15]` CTA composition (`k19_contiguous_0_15_cta_all_ctas_both_ranks`):**
   for every rank `r ∈ {0, 1}`, every CTA `bid ∈ {0..7}`, arbitrary `RoundingModel R`, and
   arbitrary `DistState σ`, verbatim `[0..15]` executes contiguously with zero hand-supplied
   `pid_m`/`pid_n`, derives exact `Proofs.k19TileCoords 8 4 2 ((r + 1) * 2) bid`, writes the exact
   two-stage rounded GEMM tile `GemmComputeLink.k19FinalCell` into `C`, preserves every cell
   outside `GemmComputeLink.k19GemmFootprint`, and yields an `Expr.Scoped` frame for thread `0`.
4. **Staged two-granularity `[0..15] -> [16..19]` composition across all 8 CTAs and both ranks
   (`k19_staged_full_body_all_ctas_both_ranks`, `k19_staged_inactive_thread_silent`):**
   hands the exact post-`[0..15]` frame `f1` straight into Phase 2 (`k19ThreadTail` on thread `0`)
   for arbitrary `R`, `σ`, and `old < 2^31`, proving closed `FootprintSound`, preservation of all
   Phase-1 `C` tile entries through both sync steps, exact S4 event agreement with
   `Proofs.prodAddEmit` and `Proofs.prodSignalEmit` on the exact segment `seg = pid_m / 2` of the
   written `C` tile, exact last-arriver `iff` (`old = 3`), and zero-event termination on inactive
   thread `tx = 1`.
5. **Concrete zero-binder numeric witness (`k19_small_staged_full_body_concrete_witness`):**
   executes verbatim `k19SmallFullBody` (`4 x 4 x 8`, `r = 0, bid = 1`) on
   `GemmComputeLink.k19SmallInitMem`, deriving `pid_m = 0, pid_n = 0` verbatim via `swizzle_2d`
   plus cyclic rank offset, producing `C[0..1, 0..1] = [[29, 42], [73, 90]]`, and completing
   Phase 2 (`old = 1` last arriver and `old = 0` non-last arriver) with all four numeric `C`
   entries and sentinels preserved. -/

namespace VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.TileOriginCopy
open VeriTile.Bench.TileScaleK19GemmRS VeriTile.Bench.TileScaleK19GemmRS.Proofs
open VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink
open VeriTile.Bench.TileScaleK19GemmRS.GemmComputeLink
open VeriTile.Triton (MemCell TileDType RoundingModel)

set_option maxRecDepth 8192
set_option maxHeartbeats 4000000

/-! ## Section 1: Verbatim 20-Statement Partition, Launch Args, and Frame Transfer -/

/-- Full-scale verbatim 20-statement K19 kernel body (`512 x 256 x 128`, `block_M = 128`,
`block_N = 128`, `block_K = 32`, `num_local_rank = 2`, `threads = 128`). -/
abbrev k19FullBody : List Statement := GemmComputeLink.k19BoundBody

/-- Contiguous verbatim `[0..15]` CTA phase of `k19FullBody`. -/
def k19CtaPhase : List Statement := k19FullBody.take 16

/-- Contiguous verbatim `[16..19]` post-GEMM sync tail of `k19FullBody`. -/
def k19ThreadTail : List Statement := k19FullBody.drop 16

/-- Small-tile verbatim 20-statement K19 kernel body (`4 x 4 x 8`, `block_M = 2`,
`block_N = 2`, `block_K = 2`, `num_local_rank = 2`, `threads = 128`). -/
abbrev k19SmallFullBody : List Statement := GemmComputeLink.k19SmallBoundBody

/-- Contiguous verbatim `[0..15]` CTA phase of `k19SmallFullBody`. -/
def k19SmallCtaPhase : List Statement := k19SmallFullBody.take 16

/-- Contiguous verbatim `[16..19]` post-GEMM sync tail of `k19SmallFullBody`. -/
def k19SmallThreadTail : List Statement := k19SmallFullBody.drop 16

/-- Verbatim 5 allocations extracted from `GemmComputeLink.k19BoundProg.allocations`. -/
def k19BoundAllocs : List Allocation :=
  match GemmComputeLink.k19BoundProg.allocations with
  | .ok xs => xs
  | .error _ => []

/-- Verbatim 5 allocations extracted from `GemmComputeLink.k19SmallBoundProg.allocations`. -/
def k19SmallBoundAllocs : List Allocation :=
  match GemmComputeLink.k19SmallBoundProg.allocations with
  | .ok xs => xs
  | .error _ => []

/-- CTA-only subset of `k19BoundAllocs` (the 4 allocations with `.cta` lifetime, excluding
thread-private `val = T.alloc_local((1,), T.uint32)`). -/
def k19CtaOnlyAllocs : List Allocation :=
  k19BoundAllocs.filter fun al => match al.form.lifetime with
    | .cta => Bool.true
    | .thread | .kernel => Bool.false

/-- 2-rank initial `DistState` matching `num_local_rank = 2`. -/
def k19InitState2 : DistState :=
  { DistState.single default with numRanks := 2 }

/-- Exact verbatim 20-statement partition theorem on both full-scale `k19FullBody` and
small-tile `k19SmallFullBody`. -/
theorem k19_full_body_partition :
    k19FullBody.length = 20 ∧
    k19FullBody = k19CtaPhase ++ k19ThreadTail ∧
    k19CtaPhase = k19FullBody.take 12 ++ GemmComputeLink.k19GemmCompute ∧
    k19CtaPhase.length = 16 ∧
    k19ThreadTail.length = 4 ∧
    k19SmallFullBody.length = 20 ∧
    k19SmallFullBody = k19SmallCtaPhase ++ k19SmallThreadTail ∧
    k19SmallCtaPhase = k19SmallFullBody.take 12 ++ GemmComputeLink.k19SmallGemmCompute ∧
    k19BoundAllocs.map Allocation.name = [`A_shared, `B_shared, `C_shared, `C_local, `val] ∧
    k19CtaOnlyAllocs.map Allocation.name = [`A_shared, `B_shared, `C_shared, `C_local] ∧
    k19SmallBoundAllocs.map Allocation.name = [`A_shared, `B_shared, `C_shared, `C_local, `val] := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Hand-written `ScaleArgs` for full-scale K19 (`512 x 256 x 128`, `num_local_rank = 2`,
`grid = [8]`, `threads = [128, 1, 1]`), binding only the 5 global tensor parameters (`A`, `B`, `C`,
and `.nat` `scatter_signal_buf`, `counter_signal_buf`) and `allocs := k19BoundAllocs`. No tile
coordinates (`pid_m_`, `pid_m`, `pid_n`) or shared/fragment/local buffers are hand-supplied. -/
def mkK19Args (r : Rank) (bid tx : Nat) (R : RoundingModel := .triv) : ScaleArgs where
  rank := r
  numRanks := 2
  cta := prodCta r bid
  grid := [8]
  binders := [`bid]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors :=
    [(`A, .region (regA r 512 64)),
     (`B, .region (regB r 64 256)),
     (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`C, .region (regC r 512 256))]
  allocs := k19BoundAllocs
  signalRegion := k19Layout
  rounding := R
  support := Ops.supportConservative

/-- CTA-level worker built from `mkK19Args r bid 0 R` (`thread := none`). -/
def mkK19CtaWorker (r : Rank) (bid : Nat) (R : RoundingModel := .triv) : Worker :=
  ⟨(mkK19Args r bid 0 R).execContext, none⟩

/-- Strict CTA-level worker carrying only `k19CtaOnlyAllocs` (excluding thread-private `val`). -/
def mkK19StrictCtaWorker (r : Rank) (bid : Nat) (R : RoundingModel := .triv) : Worker :=
  ⟨{ (mkK19Args r bid 0 R).execContext with allocs := k19CtaOnlyAllocs }, none⟩

/-- Hand-written `ScaleArgs` for small-tile K19 (`4 x 4 x 8`, `num_local_rank = 2`, `grid = [4]`,
`threads = [128, 1, 1]`), binding only the 5 global tensor parameters and `k19SmallBoundAllocs`. -/
def mkK19SmallArgs (r : Rank) (bid tx : Nat) (R : RoundingModel := .triv) : ScaleArgs where
  rank := r
  numRanks := 2
  cta := prodCta r bid
  grid := [4]
  binders := [`bid]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors :=
    [(`A, .region (regA r 4 4)),
     (`B, .region (regB r 4 4)),
     (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`C, .region (regC r 4 4))]
  allocs := k19SmallBoundAllocs
  signalRegion := k19Layout
  rounding := R
  support := Ops.supportConservative

/-- CTA-level worker built from `mkK19SmallArgs r bid 0 R` (`thread := none`). -/
def mkK19SmallCtaWorker (r : Rank) (bid : Nat) (R : RoundingModel := .triv) : Worker :=
  ⟨(mkK19SmallArgs r bid 0 R).execContext, none⟩

/-! ### Reusable `stmtsFxWithSwizzle2d` append & GEMM frame-transfer lemmas -/

private theorem stmtsFxWithSwizzle2d_append (ctx : Worker) (a b : List Statement)
    (lib : Ops.Library) (f : Expr.Frame) :
    (Swizzle2dCut.stmtsFxWithSwizzle2d ctx (a ++ b) lib).run f =
      (Swizzle2dCut.stmtsFxWithSwizzle2d ctx a lib).run f >>=
        (Swizzle2dCut.stmtsFxWithSwizzle2d ctx b lib).run := by
  induction a generalizing f with
  | nil =>
    rw [List.nil_append]
    have hnil : Swizzle2dCut.stmtsFxWithSwizzle2d ctx [] lib = Fx.ok := by
      rw [Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def]
    rw [hnil]
    rfl
  | cons s ss ih =>
    rw [List.cons_append, Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def,
      Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def]
    dsimp only [Fx.seq, bind, Except.bind]
    cases h : (Swizzle2dCut.stmtFxWithSwizzle2d ctx s lib).run f with
    | error e => rfl
    | ok f1 => exact ih f1

private theorem evalIndexInt_mul_const_local {names : List (Name × Expr.Scalar)} {v : Name}
    {val c : Nat} (hv : names.lookup v = some (.integer val)) :
    Ops.evalIndexInt names (.binary .mul (.ident v) (.integer c)) = .ok ((val : Int) * (c : Int)) := by
  simp [Ops.evalIndexInt, hv, bind, Except.bind]

private theorem contractFor_clear_eq {w1 w2 : Worker} {f1 f2 : Expr.Frame} {R : RoundingModel}
    (hm : w1.mode = .tileScale) (hm2 : w2.mode = .tileScale)
    (ha : w1.agent = w2.agent)
    (hlu : f1.names.lookup `C_local = f2.names.lookup `C_local) :
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    contractFor w1.toContext f1 (.invoke `T.clear [.pos (.ident `C_local)]) w1.agent cLib =
      contractFor w2.toContext f2 (.invoke `T.clear [.pos (.ident `C_local)]) w2.agent cLib := by
  intro cLib
  have hmk : ∀ (w : Worker) (f : Expr.Frame),
      w.mode = .tileScale →
      contractFor w.toContext f (.invoke `T.clear [.pos (.ident `C_local)]) w.agent cLib =
        Ops.clearBuilder w.agent f.names ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩ := by
    intro w f hmw
    have htop : (Statement.invoke `T.clear [.pos (.ident `C_local)]).tileOpAt .tileScale =
        .ok ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩ := rfl
    unfold contractFor
    rw [hmw, htop]
    with_unfolding_all rfl
  have hcb : ∀ (a : Agent) (ns : List (Name × Expr.Scalar)),
      Ops.clearBuilder a ns ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩ =
        (match ns.lookup `C_local with
          | some (.region r) => Except.ok (Ops.clearContract a r)
          | _ => Except.error "C_local is not a buffer in scope") := fun _ _ => by
    with_unfolding_all rfl
  rw [hmk w1 f1 hm, hmk w2 f2 hm2, ha, hcb, hcb, hlu]

private theorem contractFor_gemm_eq {w1 w2 : Worker} {f1 f2 : Expr.Frame}
    {r : Rank} {ctaIdx blockM blockN blockK : Nat} {R : RoundingModel}
    (hm1 : w1.mode = .tileScale) (hm2 : w2.mode = .tileScale)
    (ha1 : w1.agent = .cta (prodCta r ctaIdx)) (ha2 : w2.agent = .cta (prodCta r ctaIdx))
    (hA1 : f1.names.lookup `A_shared = some (.region (regAShared r ctaIdx blockM blockK)))
    (hB1 : f1.names.lookup `B_shared = some (.region (regBShared r ctaIdx blockK blockN)))
    (hC1 : f1.names.lookup `C_local = some (.region (regCLocal r ctaIdx blockM blockN)))
    (hA2 : f2.names.lookup `A_shared = some (.region (regAShared r ctaIdx blockM blockK)))
    (hB2 : f2.names.lookup `B_shared = some (.region (regBShared r ctaIdx blockK blockN)))
    (hC2 : f2.names.lookup `C_local = some (.region (regCLocal r ctaIdx blockM blockN))) :
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    contractFor w1.toContext f1
        (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)])
        w1.agent cLib =
      contractFor w2.toContext f2
        (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)])
        w2.agent cLib := by
  intro cLib
  have hmk : ∀ (w : Worker) (f : Expr.Frame),
      w.mode = .tileScale → w.agent = .cta (prodCta r ctaIdx) →
      f.names.lookup `A_shared = some (.region (regAShared r ctaIdx blockM blockK)) →
      f.names.lookup `B_shared = some (.region (regBShared r ctaIdx blockK blockN)) →
      f.names.lookup `C_local = some (.region (regCLocal r ctaIdx blockM blockN)) →
      contractFor w.toContext f
        (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)])
        w.agent cLib =
        .ok (Ops.gemmContract Ops.supportConservative (.cta (prodCta r ctaIdx))
          (regAShared r ctaIdx blockM blockK)
          (regBShared r ctaIdx blockK blockN)
          (regCLocal r ctaIdx blockM blockN)
          [blockM, blockK] [blockK, blockN] [blockM, blockN] Bool.false Bool.false Bool.false) := by
    intro w f hm ha hA hB hC
    have htopG : (Statement.invoke `T.gemm
        [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]).tileOpAt .tileScale =
        .ok ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
                       (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
                       (`policy, none), (`clear_accum, none)]⟩ := rfl
    have hAop : Ops.gemmOperand f.names (some (.ident `A_shared)) =
        .ok (regAShared r ctaIdx blockM blockK, [blockM, blockK]) := by
      simpa [regAShared, Expr.Region.extents, Expr.denseAxes] using
        (Ops.gemmOperand_ident (names := f.names) (n := `A_shared)
          (buf := regAShared r ctaIdx blockM blockK) hA)
    have hBop : Ops.gemmOperand f.names (some (.ident `B_shared)) =
        .ok (regBShared r ctaIdx blockK blockN, [blockK, blockN]) := by
      simpa [regBShared, Expr.Region.extents, Expr.denseAxes] using
        (Ops.gemmOperand_ident (names := f.names) (n := `B_shared)
          (buf := regBShared r ctaIdx blockK blockN) hB)
    have hCop : Ops.gemmOperand f.names (some (.ident `C_local)) =
        .ok (regCLocal r ctaIdx blockM blockN, [blockM, blockN]) := by
      simpa [regCLocal, Expr.Region.extents, Expr.denseAxes] using
        (Ops.gemmOperand_ident (names := f.names) (n := `C_local)
          (buf := regCLocal r ctaIdx blockM blockN) hC)
    simp only [contractFor, hm, ha, htopG, cLib, ctaLibraryWithTileOriginCopy, Ops.libraryAt,
      Ops.gemmLibrary, bind, Except.bind]
    change (do
      Ops.checkScaleGemm f.names _
      Ops.gemmBuilder Ops.supportConservative (.cta (prodCta r ctaIdx)) f.names _) = _
    have hchk : Ops.checkScaleGemm f.names
        ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
                   (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
                   (`policy, none), (`clear_accum, none)]⟩ = .ok () := by
      let gc : TileOpCall :=
        ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
                   (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
                   (`policy, none), (`clear_accum, none)]⟩
      have hoA : gc.operand? `A = some (.ident `A_shared) := rfl
      have hoB : gc.operand? `B = some (.ident `B_shared) := rfl
      have hbClear : Ops.gemmBoolOperand f.names Bool.false none = .ok Bool.false := rfl
      unfold Ops.checkScaleGemm
      change (do
        let clear ← Ops.gemmBoolOperand f.names Bool.false none
        for key in [`A, `B] do
          let (r, _) ← Ops.gemmOperand f.names (gc.operand? key)
          if clear && Ops.fragmentSpace r.base.space then
            throw "T.gemm: TileScale fragment input with clear_accum=True"
        pure ()) = .ok ()
      rw [hbClear]
      simp only [List.forIn_cons, List.forIn_nil, hoA, hoB, hAop, hBop,
        bind, Except.bind, pure, Except.pure, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [hchk]
    exact Ops.gemmBuilder_ok hAop hBop hCop rfl rfl rfl rfl
  rw [hmk w1 f1 hm1 ha1 hA1 hB1 hC1, hmk w2 f2 hm2 ha2 hA2 hB2 hC2]

private theorem stmtFx_invoke_transfer {w1 w2 : Worker} {f1 f2 : Expr.Frame} {n : Name}
    {args : List Argument} {lib : Ops.Library} {m' : DistState}
    (hmem : f1.memory = f2.memory)
    (hcf : contractFor w1.toContext f1 (.invoke n args) w1.agent lib =
      contractFor w2.toContext f2 (.invoke n args) w2.agent lib)
    (hrun : (stmtFx w2 (.invoke n args) lib).run f2 = .ok { f2 with memory := m' }) :
    (stmtFx w1 (.invoke n args) lib).run f1 = .ok { f1 with memory := m' } := by
  change (invokeFx w2 (.invoke n args) lib).run f2 = _ at hrun
  change (invokeFx w1 (.invoke n args) lib).run f1 = _
  dsimp only [invokeFx] at hrun ⊢
  rw [hcf]
  cases hk : contractFor w2.toContext f2 (.invoke n args) w2.agent lib with
  | error e => rw [hk] at hrun; cases hrun
  | ok k =>
    rw [hk] at hrun
    simp only [applyContract, bind, Except.bind] at hrun ⊢
    rw [hmem]
    cases hr : k.run f2.memory with
    | none => rw [hr] at hrun; cases hrun
    | some m =>
      rw [hr] at hrun
      have hmEq : m = m' := congrArg Expr.Frame.memory (Except.ok.inj hrun)
      rw [hmEq]
      rfl

private theorem invokeFx_preserves_meta {w : Worker} {f g : Expr.Frame} {n : Name}
    {args : List Argument} {lib : Ops.Library}
    (h : (stmtFx w (.invoke n args) lib).run f = .ok g) :
    g = { f with memory := g.memory } := by
  change (invokeFx w (.invoke n args) lib).run f = .ok g at h
  dsimp only [invokeFx] at h
  obtain ⟨k, -, h⟩ := Expr.bind_ok h
  dsimp only [applyContract] at h
  cases hr : k.run f.memory with
  | none => rw [hr] at h; cases h
  | some m => rw [hr] at h; cases h; rfl

/-- Transfer `GemmComputeLink.k19_cta_gemm_compute_symbolic` to ANY CTA worker `w` and frame `f`
whose lexical lookups on `{A, B, C, A_shared, B_shared, C_shared, C_local, pid_m, pid_n}` match
`GemmComputeLink.k19GemmFrame` and whose `fixed` list does not contain `k`. -/
private theorem stmtsFx_k19GemmCompute_transfer
    (R : RoundingModel) (r : Rank) (ctaIdx M N K numLocalRank blockM blockN blockK kTiles pidM pidN : Nat)
    (hR0 : 0 < numLocalRank) (hBM0 : 0 < blockM) (hBN0 : 0 < blockN) (hBK0 : 0 < blockK)
    (hKdiv : K / numLocalRank = kTiles * blockK)
    (hK31 : K < 2^31) (hR31 : numLocalRank < 2^31)
    (hM : (pidM + 1) * blockM ≤ M) (hN : (pidN + 1) * blockN ≤ N)
    (hB31 : kTiles * blockK + blockK < 2^31)
    (w : Worker) (hm : w.mode = .tileScale) (ha : w.agent = .cta (prodCta r ctaIdx))
    (f : Expr.Frame) (hfk : f.fixed.contains `k = Bool.false)
    (hA : f.names.lookup `A = some (.region (regA r M (kTiles * blockK))))
    (hB : f.names.lookup `B = some (.region (regB r (kTiles * blockK) N)))
    (hC : f.names.lookup `C = some (.region (regC r M N)))
    (hAS : f.names.lookup `A_shared = some (.region (regAShared r ctaIdx blockM blockK)))
    (hBS : f.names.lookup `B_shared = some (.region (regBShared r ctaIdx blockK blockN)))
    (hCS : f.names.lookup `C_shared = some (.region (regCShared r ctaIdx blockM blockN)))
    (hCL : f.names.lookup `C_local = some (.region (regCLocal r ctaIdx blockM blockN)))
    (hpm : f.names.lookup `pid_m = some (.integer pidM))
    (hpn : f.names.lookup `pid_n = some (.integer pidN)) :
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    let stmts := k19GemmComputeShape K numLocalRank blockM blockN blockK
    ∃ σ',
      (stmtsFx w stmts cLib).run f = .ok { f with memory := σ' } ∧
      σ'.numRanks = f.memory.numRanks ∧
      (∀ m < blockM, ∀ n < blockN,
        σ'.cell ⟨.global r, ⟨"C"⟩, (pidM * blockM + m) * N + (pidN * blockN + n)⟩ =
          k19FinalCell R f.memory r N (kTiles * blockK) blockM blockN blockK pidM pidN kTiles m n) ∧
      (∀ p, p ∉ k19GemmFootprint r ctaIdx N blockM blockN blockK pidM pidN →
        σ'.cell p = f.memory.cell p) := by
  intro cLib stmts
  let wRef := k19CtaWorker r ctaIdx R
  let fRef := k19GemmFrame R f.memory r ctaIdx M N (kTiles * blockK) numLocalRank blockM blockN blockK pidM pidN
  have hSym := k19_cta_gemm_compute_symbolic R r ctaIdx M N K numLocalRank blockM blockN blockK kTiles
    pidM pidN hK31 hR0 hR31 hBK0 (by omega) hKdiv (by omega) hM hN f.memory
  dsimp only at hSym
  rw [hKdiv] at hSym
  obtain ⟨σ', hRunRef, hCurRef, hCells, hFrame, hFpRef⟩ := hSym
  have hNumEq : σ'.numRanks = f.memory.numRanks := by
    have hrest : (Cursor.start fRef stmts k19Signals).rest = [] := by
      simp [Cursor.rest, Cursor.start, stmts, k19GemmComputeShape, Cursor.site,
        Elab.isSyncCall, k19Signals, List.dropWhile]
    have hCut : (Cursor.start fRef stmts k19Signals).cutAfter wRef k19Layout { fRef with memory := σ' } =
        .ok .finish := by
      simp [Cursor.cutAfter, hrest, Cursor.start]
    have hCurRef' : (Cursor.start fRef stmts k19Signals).after wRef f.memory cLib =
        .ok { fRef with memory := σ' } := hCurRef
    have hSegRun : ((Cursor.program wRef k19Layout cLib).segment
        (.ok (Cursor.start fRef stmts k19Signals))).run f.memory = some σ' := by
      change (((Cursor.start fRef stmts k19Signals).after wRef f.memory cLib >>= fun f' =>
        (Cursor.start fRef stmts k19Signals).cutAfter wRef k19Layout f' >>= fun _ =>
        pure f').toOption.map (·.memory)) = some σ'
      rw [hCurRef']
      dsimp only [bind, Except.bind]
      rw [hCut]
      rfl
    obtain ⟨⟨b, hb⟩, -⟩ := hFpRef.confined f.memory σ' hSegRun
    rw [hb]
    rfl
  refine ⟨σ', ?_, hNumEq, hCells, hFrame⟩
  -- Unpack the 4 sequential statements of hRunRef
  change (stmtsFx wRef stmts cLib).run fRef = .ok { fRef with memory := σ' } at hRunRef
  dsimp only [stmts, k19GemmComputeShape, stmtsFx, Fx.seq, Fx.ok, bind, Except.bind] at hRunRef ⊢
  -- [12] T.clear(C_local)
  cases h12Ref : (stmtFx wRef (.invoke `T.clear [.pos (.ident `C_local)]) cLib).run fRef with
  | error e => rw [h12Ref] at hRunRef; cases hRunRef
  | ok fRef1 =>
    rw [h12Ref] at hRunRef
    dsimp only at hRunRef
    have hfRef1 : fRef1 = { fRef with memory := fRef1.memory } := invokeFx_preserves_meta h12Ref
    have h12 : (stmtFx w (.invoke `T.clear [.pos (.ident `C_local)]) cLib).run f =
        .ok { f with memory := fRef1.memory } := by
      refine stmtFx_invoke_transfer (w1 := w) (w2 := wRef) (f1 := f) (f2 := fRef)
        rfl ?_ (by rw [← hfRef1]; exact h12Ref)
      exact contractFor_clear_eq hm rfl ha (by rw [hCL]; rfl)
    rw [h12]
    dsimp only
    -- [13] T.Pipelined loop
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
    let pipeStmt : Statement :=
      .loop [`k] `T.Pipelined
        [.pos (.call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                                 .pos (.integer blockK)]),
         .keyword `num_stages (.integer 3)]
        loopBody
    cases h13Ref : (stmtFx wRef pipeStmt cLib).run fRef1 with
    | error e => rw [h13Ref] at hRunRef; cases hRunRef
    | ok fRef2 =>
      rw [h13Ref] at hRunRef
      dsimp only at hRunRef
      have hceil : (K / numLocalRank + blockK - 1) / blockK = kTiles := by
        rw [hKdiv]
        have h1 : kTiles * blockK + blockK - 1 = (kTiles * blockK) + (blockK - 1) := by omega
        rw [h1, Nat.add_comm, Nat.add_mul_div_right _ _ hBK0,
          Nat.div_eq_of_lt (by omega), Nat.zero_add]
      have hmapEq :
          (List.map (fun (k : Int) => [(`k, Expr.Scalar.integer k)])
            (do let a ← List.range kTiles; pure (a : Int))) =
          ((List.range kTiles).map fun (k : Nat) => [(`k, Expr.Scalar.integer (k : Int))]) := by
        induction (List.range kTiles) with
        | nil => rfl
        | cons x xs ih => simpa using ih
      have hlp_f : Exec.loopPlan { f with memory := fRef1.memory }
          ⟨.pipelined (.integer 3),
           [⟨`k, .integer 0,
             .call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                               .pos (.integer blockK)],
             .integer 1⟩], loopBody⟩ =
          .ok ((List.range kTiles).map fun (k : Nat) => [(`k, Expr.Scalar.integer (k : Int))]) := by
        have h := loopPlan_pipelined_ceildiv_div { f with memory := fRef1.memory } `k loopBody
          (K := K) (numLocalRank := numLocalRank) (blockK := blockK) (stages := 3)
          hfk hK31 hR0 hR31 hBK0 (by omega) (by omega) (by decide)
        rw [hceil, hmapEq] at h
        exact h
      have hlp_ref : Exec.loopPlan fRef1
          ⟨.pipelined (.integer 3),
           [⟨`k, .integer 0,
             .call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                               .pos (.integer blockK)],
             .integer 1⟩], loopBody⟩ =
          .ok ((List.range kTiles).map fun (k : Nat) => [(`k, Expr.Scalar.integer (k : Int))]) := by
        have h := loopPlan_pipelined_ceildiv_div fRef1 `k loopBody
          (K := K) (numLocalRank := numLocalRank) (blockK := blockK) (stages := 3)
          (by rw [hfRef1]; rfl) hK31 hR0 hR31 hBK0 (by omega) (by omega) (by decide)
        rw [hceil, hmapEq] at h
        exact h
      have hIterTransfer : ∀ (ks : List Nat) (mIn : DistState) (gRef : Expr.Frame),
          (Fx.iter (fun b => Fx.scope b (stmtsFx wRef loopBody cLib))
            (ks.map fun (k : Nat) => [(`k, Expr.Scalar.integer (k : Int))])).run
              { fRef with memory := mIn } = .ok gRef →
          (∀ k ∈ ks, k < kTiles) →
          gRef = { fRef with memory := gRef.memory } ∧
          (Fx.iter (fun b => Fx.scope b (stmtsFx w loopBody cLib))
            (ks.map fun (k : Nat) => [(`k, Expr.Scalar.integer (k : Int))])).run
              { f with memory := mIn } = .ok { f with memory := gRef.memory } := by
        intro ks
        induction ks with
        | nil =>
          intro mIn gRef hrun _
          simp only [List.map_nil, Fx.iter, Fx.ok] at hrun ⊢
          cases hrun
          exact ⟨rfl, rfl⟩
        | cons k rest ih =>
          intro mIn gRef hrun hks
          have hkLt : k < kTiles := hks k (by simp)
          have hrestLt : ∀ j ∈ rest, j < kTiles := fun j hj => hks j (by simp [hj])
          simp only [List.map_cons, Fx.iter, Fx.seq, bind, Except.bind] at hrun ⊢
          let bs : List (Name × Expr.Scalar) := [(`k, .integer (k : Int))]
          let fi : Expr.Frame :=
            { f with memory := mIn, names := bs ++ f.names, fixed := `k :: f.fixed }
          let fiRef : Expr.Frame :=
            { fRef with memory := mIn, names := bs ++ fRef.names, fixed := `k :: fRef.fixed }
          cases hstepRef : (Fx.scope bs (stmtsFx wRef loopBody cLib)).run { fRef with memory := mIn } with
          | error e => rw [hstepRef] at hrun; cases hrun
          | ok gMidRef =>
            rw [hstepRef] at hrun
            -- Transfer one iteration of loopBody
            simp only [Fx.scope, Exec.iteration, bs, List.map_cons, List.map_nil,
              List.singleton_append, bind, Except.bind] at hstepRef
            cases hbodyRef : (stmtsFx wRef loopBody cLib).run fiRef with
            | error e => rw [hbodyRef] at hstepRef; cases hstepRef
            | ok fbRef =>
              rw [hbodyRef] at hstepRef
              have hgMidEq : gMidRef = { fRef with memory := fbRef.memory } := by
                cases hstepRef; rfl
              -- Build contract equality for copyA, copyB, gemm
              have hluA : fi.names.lookup `A = some (.region (regA r M (kTiles * blockK))) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hA
              have hluB : fi.names.lookup `B = some (.region (regB r (kTiles * blockK) N)) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hB
              have hluAS : fi.names.lookup `A_shared = some (.region (regAShared r ctaIdx blockM blockK)) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hAS
              have hluBS : fi.names.lookup `B_shared = some (.region (regBShared r ctaIdx blockK blockN)) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hBS
              have hluCL : fi.names.lookup `C_local = some (.region (regCLocal r ctaIdx blockM blockN)) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hCL
              have hluPM : fi.names.lookup `pid_m = some (.integer pidM) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hpm
              have hluPN : fi.names.lookup `pid_n = some (.integer pidN) := by
                simp only [fi, bs, List.singleton_append, List.lookup]; exact hpn
              have hluK : fi.names.lookup `k = some (.integer k) := rfl
              have hSelA : (regA r M (kTiles * blockK)).select
                  [.range (some ((pidM * blockM : Nat) : Int)) (some (((pidM * blockM : Nat) : Int) + blockM)),
                   .range (some ((k * blockK : Nat) : Int)) (some (((k * blockK : Nat) : Int) + blockK))] =
                  .ok (k19SliceA r (kTiles * blockK) blockM blockK pidM k) := by
                have h := select_range2_dense ⟨.global r, ⟨"A"⟩, 0⟩ M (kTiles * blockK)
                  (pidM * blockM) blockM (k * blockK) blockK .fp16 Bool.false
                  (by nlinarith) (by nlinarith)
                simpa [regA, k19SliceA, Nat.zero_add] using h
              have hSelB : (regB r (kTiles * blockK) N).select
                  [.range (some ((k * blockK : Nat) : Int)) (some (((k * blockK : Nat) : Int) + blockK)),
                   .range (some ((pidN * blockN : Nat) : Int)) (some (((pidN * blockN : Nat) : Int) + blockN))] =
                  .ok (k19SliceB r N blockK blockN k pidN) := by
                have h := select_range2_dense ⟨.global r, ⟨"B"⟩, 0⟩ (kTiles * blockK) N
                  (k * blockK) blockK (pidN * blockN) blockN .fp16 Bool.false
                  (by nlinarith) (by nlinarith)
                simpa [regB, k19SliceB, Nat.zero_add] using h
              have hcfA : contractFor w.toContext fi
                  (.invoke `T.copy
                    [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                      .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
                     .pos (.ident `A_shared)]) w.agent cLib =
                  contractFor wRef.toContext fiRef
                  (.invoke `T.copy
                    [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                      .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
                     .pos (.ident `A_shared)]) wRef.agent cLib := by
                have hmkA : ∀ (ww : Worker) (ff : Expr.Frame),
                    ww.mode = .tileScale → ww.agent = .cta (prodCta r ctaIdx) →
                    ff.names.lookup `A = some (.region (regA r M (kTiles * blockK))) →
                    ff.names.lookup `A_shared = some (.region (regAShared r ctaIdx blockM blockK)) →
                    ff.names.lookup `pid_m = some (.integer pidM) →
                    ff.names.lookup `k = some (.integer k) →
                    contractFor ww.toContext ff
                      (.invoke `T.copy
                        [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                          .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
                         .pos (.ident `A_shared)]) ww.agent cLib =
                      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
                        (k19SliceA r (kTiles * blockK) blockM blockK pidM k)
                        (regAShared r ctaIdx blockM blockK)) := by
                  intro ww ff hmm haa hA' hAS' hpm' hk'
                  have hSrc := copySide_origin2_ok (bufName := `A) (tileName := `A_shared)
                    (buf := regA r M (kTiles * blockK)) (tile := regAShared r ctaIdx blockM blockK)
                    (i0 := ((pidM * blockM : Nat) : Int)) (i1 := ((k * blockK : Nat) : Int))
                    (t0 := blockM) (t1 := blockK) hA' hAS'
                    (by simp [regAShared, Expr.Region.extents, Expr.denseAxes])
                    (by simpa [Nat.cast_mul] using evalIndexInt_mul_const_local (c := blockM) hpm')
                    (by simpa [Nat.cast_mul] using evalIndexInt_mul_const_local (c := blockK) hk')
                    hSelA
                  have hDst := copySide_ident_ok .tileLang hAS' _
                  have htop : (Statement.invoke `T.copy
                      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                        .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
                       .pos (.ident `A_shared)]).tileOpAt .tileScale =
                      .ok ⟨`T.copy,
                        [(`src, some (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                                 .atIndex (.binary .mul (.ident `k) (.integer blockK))])),
                         (`dst, some (.ident `A_shared)),
                         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
                         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
                  have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) ff.names
                    rfl rfl hSrc hDst (by simp [k19SliceA])
                  simp only [contractFor, hmm, haa, htop, cLib, ctaLibraryWithTileOriginCopy,
                    bind, Except.bind]
                  exact hb
                rw [hmkA w fi hm ha hluA hluAS hluPM hluK,
                    hmkA wRef fiRef rfl rfl rfl rfl rfl rfl]
              have hcfB : ∀ m1, contractFor w.toContext { fi with memory := m1 }
                  (.invoke `T.copy
                    [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                      .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
                     .pos (.ident `B_shared)]) w.agent cLib =
                  contractFor wRef.toContext { fiRef with memory := m1 }
                  (.invoke `T.copy
                    [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                      .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
                     .pos (.ident `B_shared)]) wRef.agent cLib := by
                intro m1
                have hmkB : ∀ (ww : Worker) (ff : Expr.Frame),
                    ww.mode = .tileScale → ww.agent = .cta (prodCta r ctaIdx) →
                    ff.names.lookup `B = some (.region (regB r (kTiles * blockK) N)) →
                    ff.names.lookup `B_shared = some (.region (regBShared r ctaIdx blockK blockN)) →
                    ff.names.lookup `pid_n = some (.integer pidN) →
                    ff.names.lookup `k = some (.integer k) →
                    contractFor ww.toContext ff
                      (.invoke `T.copy
                        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                          .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
                         .pos (.ident `B_shared)]) ww.agent cLib =
                      .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
                        (k19SliceB r N blockK blockN k pidN)
                        (regBShared r ctaIdx blockK blockN)) := by
                  intro ww ff hmm haa hB' hBS' hpn' hk'
                  have hSrc := copySide_origin2_ok (bufName := `B) (tileName := `B_shared)
                    (buf := regB r (kTiles * blockK) N) (tile := regBShared r ctaIdx blockK blockN)
                    (i0 := ((k * blockK : Nat) : Int)) (i1 := ((pidN * blockN : Nat) : Int))
                    (t0 := blockK) (t1 := blockN) hB' hBS'
                    (by simp [regBShared, Expr.Region.extents, Expr.denseAxes])
                    (by simpa [Nat.cast_mul] using evalIndexInt_mul_const_local (c := blockK) hk')
                    (by simpa [Nat.cast_mul] using evalIndexInt_mul_const_local (c := blockN) hpn')
                    hSelB
                  have hDst := copySide_ident_ok .tileLang hBS' _
                  have htop : (Statement.invoke `T.copy
                      [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                        .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
                       .pos (.ident `B_shared)]).tileOpAt .tileScale =
                      .ok ⟨`T.copy,
                        [(`src, some (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                                 .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])),
                         (`dst, some (.ident `B_shared)),
                         (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
                         (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
                  have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) ff.names
                    rfl rfl hSrc hDst (by simp [k19SliceB])
                  simp only [contractFor, hmm, haa, htop, cLib, ctaLibraryWithTileOriginCopy,
                    bind, Except.bind]
                  exact hb
                rw [hmkB w { fi with memory := m1 } hm ha hluB hluBS hluPN hluK,
                    hmkB wRef { fiRef with memory := m1 } rfl rfl rfl rfl rfl rfl]
              -- Step through the 3 statements of loopBody
              dsimp only [loopBody, stmtsFx, Fx.seq, Fx.ok, bind, Except.bind] at hbodyRef
              cases hARef : (stmtFx wRef _ cLib).run fiRef with
              | error e => rw [hARef] at hbodyRef; cases hbodyRef
              | ok fiRef1 =>
                rw [hARef] at hbodyRef
                have hfiRef1 : fiRef1 = { fiRef with memory := fiRef1.memory } :=
                  invokeFx_preserves_meta hARef
                have hA1 : (stmtFx w
                    (.invoke `T.copy
                      [.pos (.index `A [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                        .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
                       .pos (.ident `A_shared)]) cLib).run fi =
                    .ok { fi with memory := fiRef1.memory } :=
                  stmtFx_invoke_transfer rfl hcfA (by rw [← hfiRef1]; exact hARef)
                cases hBRef : (stmtFx wRef _ cLib).run fiRef1 with
                | error e => rw [hBRef] at hbodyRef; cases hbodyRef
                | ok fiRef2 =>
                  rw [hBRef] at hbodyRef
                  have hfiRef2 : fiRef2 = { fiRef with memory := fiRef2.memory } := by
                    have h := invokeFx_preserves_meta hBRef; rw [hfiRef1] at h; exact h
                  have hB1 : (stmtFx w
                      (.invoke `T.copy
                        [.pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                          .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))]),
                         .pos (.ident `B_shared)]) cLib).run { fi with memory := fiRef1.memory } =
                      .ok { fi with memory := fiRef2.memory } :=
                    stmtFx_invoke_transfer rfl (hcfB fiRef1.memory)
                      (by rw [← hfiRef2, ← hfiRef1]; exact hBRef)
                  cases hGRef : (stmtFx wRef _ cLib).run fiRef2 with
                  | error e => rw [hGRef] at hbodyRef; cases hbodyRef
                  | ok fiRef3 =>
                    rw [hGRef] at hbodyRef
                    have hfbEq : fiRef3 = fbRef := Except.ok.inj hbodyRef
                    have hfiRef3 : fiRef3 = { fiRef with memory := fiRef3.memory } := by
                      have h := invokeFx_preserves_meta hGRef; rw [hfiRef2] at h; exact h
                    have hG1 : (stmtFx w
                        (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)])
                        cLib).run { fi with memory := fiRef2.memory } =
                        .ok { fi with memory := fbRef.memory } :=
                      stmtFx_invoke_transfer rfl
                        (contractFor_gemm_eq (w1 := w) (w2 := wRef) hm rfl ha rfl
                          hluAS hluBS hluCL rfl rfl rfl)
                        (by rw [← hfbEq, ← hfiRef3, ← hfiRef2]; exact hGRef)
                    have hStepF : (Fx.scope bs (stmtsFx w loopBody cLib)).run { f with memory := mIn } =
                        .ok { f with memory := fbRef.memory } := by
                      simp only [Fx.scope, Exec.iteration, List.map_cons, List.map_nil,
                        List.singleton_append, bind, Except.bind]
                      change (do
                        let fA ← (stmtFx w _ cLib).run fi
                        let fB ← (stmtFx w _ cLib).run fA
                        let fG ← (stmtFx w _ cLib).run fB
                        pure { f with memory := fG.memory }) = _
                      rw [hA1]; dsimp only
                      rw [hB1]; dsimp only
                      rw [hG1]; rfl
                    rw [hStepF]
                    dsimp only
                    rw [hgMidEq] at hrun
                    exact ih fbRef.memory gRef hrun hrestLt
      -- Apply hIterTransfer to [13]
      have hlf : pipeStmt.loopForm = .ok ⟨.pipelined (.integer 3),
          [⟨`k, .integer 0,
            .call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                              .pos (.integer blockK)],
            .integer 1⟩], loopBody⟩ := rfl
      have h13Ref' : (Fx.iter (fun b => Fx.scope b (stmtsFx wRef loopBody cLib))
          ((List.range kTiles).map fun (k : Nat) => [(`k, Expr.Scalar.integer (k : Int))])).run
            { fRef with memory := fRef1.memory } = .ok fRef2 := by
        simp only [stmtFx, pipeStmt, hlf, Fx.cond, hlp_ref, bind, Except.bind] at h13Ref
        rw [← hfRef1]
        exact h13Ref
      obtain ⟨hfRef2, hIterF⟩ := hIterTransfer (List.range kTiles) fRef1.memory fRef2 h13Ref'
        (fun k hk => List.mem_range.mp hk)
      have h13 : (stmtFx w pipeStmt cLib).run { f with memory := fRef1.memory } =
          .ok { f with memory := fRef2.memory } := by
        simp only [stmtFx, pipeStmt, hlf, Fx.cond, hlp_f, bind, Except.bind]
        exact hIterF
      rw [h13]
      dsimp only
      -- [14] T.copy(C_local, C_shared)
      cases h14Ref : (stmtFx wRef (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)])
          cLib).run fRef2 with
      | error e => rw [h14Ref] at hRunRef; cases hRunRef
      | ok fRef3 =>
        rw [h14Ref] at hRunRef
        dsimp only at hRunRef
        have hfRef3 : fRef3 = { fRef with memory := fRef3.memory } := by
          have h := invokeFx_preserves_meta h14Ref; rw [hfRef2] at h; exact h
        have hcf14 : contractFor w.toContext { f with memory := fRef2.memory }
            (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) w.agent cLib =
            contractFor wRef.toContext fRef2
            (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) wRef.agent cLib := by
          have hmk14 : ∀ (ww : Worker) (ff : Expr.Frame),
              ww.mode = .tileScale → ww.agent = .cta (prodCta r ctaIdx) →
              ff.names.lookup `C_local = some (.region (regCLocal r ctaIdx blockM blockN)) →
              ff.names.lookup `C_shared = some (.region (regCShared r ctaIdx blockM blockN)) →
              contractFor ww.toContext ff
                (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) ww.agent cLib =
                .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
                  (regCLocal r ctaIdx blockM blockN) (regCShared r ctaIdx blockM blockN)) := by
            intro ww ff hmm haa hCL' hCS'
            let call14 : TileOpCall :=
              ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared)),
                (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
                (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
            have htop : (Statement.invoke `T.copy
                [.pos (.ident `C_local), .pos (.ident `C_shared)]).tileOpAt .tileScale =
                .ok call14 := rfl
            have hb := ctaTileOriginCopyBuilder_ok (c := call14) .tileScale R (prodCta r ctaIdx) ff.names
              rfl rfl (copySide_ident_ok .tileLang hCL' (some (.ident `C_shared)))
              (copySide_ident_ok .tileLang hCS' (some (.ident `C_local)))
              (by intro _ h; dsimp [regCLocal, Expr.denseAxes] at h; cases h)
            simp only [contractFor, hmm, haa, htop, cLib, ctaLibraryWithTileOriginCopy,
              bind, Except.bind]
            exact hb
          rw [hmk14 w { f with memory := fRef2.memory } hm ha hCL hCS,
              hmk14 wRef fRef2 rfl rfl (by rw [hfRef2]; rfl) (by rw [hfRef2]; rfl)]
        have h14 : (stmtFx w (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) cLib).run
            { f with memory := fRef2.memory } = .ok { f with memory := fRef3.memory } :=
          stmtFx_invoke_transfer (w2 := wRef) (f2 := fRef2) rfl hcf14 (by rw [← hfRef3, ← hfRef2]; exact h14Ref)
        rw [h14]
        dsimp only
        -- [15] T.copy(C_shared, C[pid_m * blockM, pid_n * blockN])
        have hSelC : (regC r M N).select
            [.range (some ((pidM * blockM : Nat) : Int)) (some (((pidM * blockM : Nat) : Int) + blockM)),
             .range (some ((pidN * blockN : Nat) : Int)) (some (((pidN * blockN : Nat) : Int) + blockN))] =
            .ok (k19SliceC r N blockM blockN pidM pidN) := by
          have h := select_range2_dense ⟨.global r, ⟨"C"⟩, 0⟩ M N
            (pidM * blockM) blockM (pidN * blockN) blockN .fp16 Bool.false
            (by nlinarith) (by nlinarith)
          simpa [regC, k19SliceC, Nat.zero_add] using h
        have hcf15 : contractFor w.toContext { f with memory := fRef3.memory }
            (.invoke `T.copy
              [.pos (.ident `C_shared),
               .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])])
            w.agent cLib =
            contractFor wRef.toContext fRef3
            (.invoke `T.copy
              [.pos (.ident `C_shared),
               .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])])
            wRef.agent cLib := by
          have hmk15 : ∀ (ww : Worker) (ff : Expr.Frame),
              ww.mode = .tileScale → ww.agent = .cta (prodCta r ctaIdx) →
              ff.names.lookup `C_shared = some (.region (regCShared r ctaIdx blockM blockN)) →
              ff.names.lookup `C = some (.region (regC r M N)) →
              ff.names.lookup `pid_m = some (.integer pidM) →
              ff.names.lookup `pid_n = some (.integer pidN) →
              contractFor ww.toContext ff
                (.invoke `T.copy
                  [.pos (.ident `C_shared),
                   .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                    .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])])
                ww.agent cLib =
                .ok (Ops.copyContract R (.cta (prodCta r ctaIdx))
                  (regCShared r ctaIdx blockM blockN)
                  (k19SliceC r N blockM blockN pidM pidN)) := by
            intro ww ff hmm haa hCS' hC' hpm' hpn'
            have hDst := copySide_origin2_ok (bufName := `C) (tileName := `C_shared)
              (buf := regC r M N) (tile := regCShared r ctaIdx blockM blockN)
              (i0 := ((pidM * blockM : Nat) : Int)) (i1 := ((pidN * blockN : Nat) : Int))
              (t0 := blockM) (t1 := blockN) hC' hCS'
              (by simp [regCShared, Expr.Region.extents, Expr.denseAxes])
              (by simpa [Nat.cast_mul] using evalIndexInt_mul_const_local (c := blockM) hpm')
              (by simpa [Nat.cast_mul] using evalIndexInt_mul_const_local (c := blockN) hpn')
              hSelC
            have htop : (Statement.invoke `T.copy
                [.pos (.ident `C_shared),
                 .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                  .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])]).tileOpAt .tileScale =
                .ok ⟨`T.copy,
                  [(`src, some (.ident `C_shared)),
                   (`dst, some (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                                           .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])),
                   (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
                   (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩ := rfl
            have hb := ctaTileOriginCopyBuilder_ok .tileScale R (prodCta r ctaIdx) ff.names
              rfl rfl (copySide_ident_ok .tileLang hCS' _) hDst
              (by simp [regCShared, Expr.denseAxes])
            simp only [contractFor, hmm, haa, htop, cLib, ctaLibraryWithTileOriginCopy,
              bind, Except.bind]
            exact hb
          rw [hmk15 w { f with memory := fRef3.memory } hm ha hCS hC hpm hpn,
              hmk15 wRef fRef3 rfl rfl (by rw [hfRef3]; rfl) (by rw [hfRef3]; rfl)
                (by rw [hfRef3]; rfl) (by rw [hfRef3]; rfl)]
        cases h15Ref : (stmtFx wRef (.invoke `T.copy
            [.pos (.ident `C_shared),
             .pos (.index `C [.atIndex (.binary .mul (.ident `pid_m) (.integer blockM)),
                              .atIndex (.binary .mul (.ident `pid_n) (.integer blockN))])])
            cLib).run fRef3 with
        | error e => rw [h15Ref] at hRunRef; cases hRunRef
        | ok fRef4 =>
          rw [h15Ref] at hRunRef
          have hmem4 : fRef4.memory = σ' := congrArg Expr.Frame.memory (Except.ok.inj hRunRef)
          have hfRef4 : fRef4 = { fRef with memory := σ' } := by
            have h := invokeFx_preserves_meta h15Ref; rw [hfRef3, hmem4] at h; exact h
          rw [stmtFx_invoke_transfer (w2 := wRef) (f2 := fRef3) rfl hcf15
            (by rw [← hfRef4, ← hfRef3]; exact h15Ref)]
          rfl

/-! ## Section 2: Exact Single-Granularity Blockers on Full Verbatim `[0..19]` -/

/-- Default fill plan for per-thread refusal checks (`128` threads, vector width `1`). -/
def k19ThreadPlan : Ops.FillPlan := fun _ => (0, 128, 1)

/-- Per-thread exact first blocker on full verbatim 20-statement `k19FullBody` (`r = 0, bid = 0,
tx = 0`): with `Swizzle2dCut` + `Uint32GuardCut` + `Uint32StoreCut`, `[0..11]` succeeds and full
`[0..19]` fails closed at **`[12]` `T.clear(C_local)`** with `.error Ops.fillPartitionFragmentRefusal`
(F10, DL-131) under both `Ops.threadLibraryAt` and `LocalNormalCopy.threadLibraryWithLocalNormalCopy`,
while `TileOriginCopy.ctaLibraryWithTileOriginCopy` refuses `.thread` agents at `[13][0]` with
`.error TileOriginCopy.ctaOnlyTileOriginRefusal`. -/
theorem k19_full_body_thread_first_blocker :
    let a := mkK19Args 0 0 0 .triv
    let tLib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ThreadPlan
    let lnLib := LocalNormalCopy.threadLibraryWithLocalNormalCopy a.worker.mode a.worker.support
      a.worker.rounding k19ThreadPlan
    let cLib := ctaLibraryWithTileOriginCopy a.worker.mode a.worker.support a.worker.rounding
    ((do
      let c0 ← Nested.generatedStart a k19InitState2 (k19FullBody.take 12) k19Signals none
      let (_, rest) ← (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout c0 tLib).run
        (c0.frame k19InitState2)
      return rest.length) = .ok 0) ∧
    ((do
      let c0 ← Nested.generatedStart a k19InitState2 k19FullBody k19Signals none
      (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout c0 tLib).run
        (c0.frame k19InitState2)) = .error Ops.fillPartitionFragmentRefusal) ∧
    ((do
      let c0 ← Nested.generatedStart a k19InitState2 k19FullBody k19Signals none
      (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout c0 lnLib).run
        (c0.frame k19InitState2)) = .error Ops.fillPartitionFragmentRefusal) ∧
    ((do
      let c0 ← Nested.generatedStart a k19InitState2 k19FullBody k19Signals none
      (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout c0 cLib).run
        (c0.frame k19InitState2)) = .error ctaOnlyTileOriginRefusal) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Strict CTA allocation-scoping and query-specialization blockers on verbatim `k19FullBody`:
1. `AllocsScoped` is FALSE for `mkK19CtaWorker r bid R` (carrying all 5 `k19BoundAllocs`) because
   `[5]` `val = T.alloc_local((1,), T.uint32)` lives in `.local (prodCta r bid) 0` where
   `¬ Accessible (.cta (prodCta r bid)) (.local (prodCta r bid) 0)`.
2. `AllocsScoped` IS TRUE for `mkK19StrictCtaWorker r bid R` (carrying the 4 CTA-scoped allocations
   `[A_shared, B_shared, C_shared, C_local]`), and under that strict CTA worker, lowered
   `k19FullBody` fails closed at **`[5]` `val = T.alloc_local((1,), T.uint32)`** with
   `.error "unsupported scalar expression"`.
3. Leaving `[11]` `tid = T.get_thread_binding(0)` unlowered (replacing only CTA-uniform
   `[0]` `local_rank = T.get_rank()` with `local_rank = 0`) fails closed at **`[11]`** with
   `.error "unsupported scalar expression"`. -/
theorem k19_full_body_cta_strict_scope_and_query_blockers
    (r : Rank) (bid : Nat) (R : RoundingModel) :
    ¬ AllocsScoped (mkK19CtaWorker r bid R) ∧
    AllocsScoped (mkK19StrictCtaWorker r bid R) ∧
    (let a := mkK19Args 0 0 0 .triv
     let wStrict := mkK19StrictCtaWorker 0 0 .triv
     let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative .triv
     (do
       let c0 ← Nested.generatedStart a k19InitState2 k19FullBody k19Signals none
       (Nested.walkWithSwizzle2dAndUint32GuardAndStore wStrict k19Layout c0 cLib).run
         (c0.frame k19InitState2)) = .error "unsupported scalar expression") ∧
    (let a := mkK19Args 0 0 0 .triv
     let wCta := mkK19CtaWorker 0 0 .triv
     let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative .triv
     let rankOnlyBody : List Statement :=
       .assign (.variable `local_rank) (.integer 0) :: k19FullBody.drop 1
     (do
       let f0 ← a.toExecFrame k19InitState2 none
       let c0 := Cursor.start f0 rankOnlyBody k19Signals
       (Nested.walkWithSwizzle2dAndUint32GuardAndStore wCta k19Layout c0 cLib).run f0) =
       .error "unsupported scalar expression") := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hsc
    have hlist : k19BoundAllocs =
        [⟨`A_shared, .shared (.tuple [.integer 128, .integer 32]) (.ident `T.float16)⟩,
         ⟨`B_shared, .shared (.tuple [.integer 32, .integer 128]) (.ident `T.float16)⟩,
         ⟨`C_shared, .shared (.tuple [.integer 128, .integer 128]) (.ident `T.float16)⟩,
         ⟨`C_local, .fragment (.tuple [.integer 128, .integer 128]) (.ident `T.float32)⟩,
         ⟨`val, .local (.tuple [.integer 1]) (.ident `T.uint32)⟩] := by
      rfl'
    have hvalMem : ⟨`val, .local (.tuple [.integer 1]) (.ident `T.uint32)⟩ ∈
        (mkK19CtaWorker r bid R).allocs := by
      change ⟨`val, .local (.tuple [.integer 1]) (.ident `T.uint32)⟩ ∈ k19BoundAllocs
      rw [hlist]; simp
    have hvis := hsc _ hvalMem
    rw [ViewName.visible_iff_accessible] at hvis
    simp [mkK19CtaWorker, Allocation.addr, AllocForm.space, Worker.agent, Worker.tid,
      Accessible] at hvis
  · intro al hal
    have hcases : al ∈ k19CtaOnlyAllocs := hal
    have hlist : k19CtaOnlyAllocs =
        [⟨`A_shared, .shared (.tuple [.integer 128, .integer 32]) (.ident `T.float16)⟩,
         ⟨`B_shared, .shared (.tuple [.integer 32, .integer 128]) (.ident `T.float16)⟩,
         ⟨`C_shared, .shared (.tuple [.integer 128, .integer 128]) (.ident `T.float16)⟩,
         ⟨`C_local, .fragment (.tuple [.integer 128, .integer 128]) (.ident `T.float32)⟩] := by
      rfl'
    rw [hlist] at hcases
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hcases
    rcases hcases with rfl | rfl | rfl | rfl <;>
    · rw [ViewName.visible_iff_accessible]
      simp [mkK19StrictCtaWorker, Allocation.addr, AllocForm.space, Worker.agent,
        Accessible, Agent.within, Agent.cta?]
  · rfl'
  · rfl'

/-! ## Section 3: Contiguous Verbatim `[0..15]` CTA Composition (All 8 CTAs & Both Ranks) -/

/-- Expected post-`[0..11]` lexical environment derived verbatim from `mkK19Args r bid 0 R`
(zero hand-supplied `pid_m_`, `pid_m`, `pid_n`, `A_shared`, `B_shared`, `C_shared`, `C_local`,
or `val`). -/
def k19PostPrefixNames (r bid : Nat) : List (Name × Expr.Scalar) :=
  let sw := Proofs.swizzle2d 8 4 2 bid
  let off := (r + 1) * 2
  let pidM := (sw.1 + off) % 4
  [(`tid, .integer 0),
   (`pid_m, .integer pidM),
   (`pid_m_offset, .integer off),
   (`pid_n, .integer sw.2),
   (`pid_m_, .integer sw.1),
   (`num_pid_n, .integer 2),
   (`num_pid_m, .integer 4),
   (`val, .region ⟨k19ValAddr r bid 0, Expr.denseAxes [1], .nat, Bool.false⟩),
   (`C_local, .region (regCLocal r bid 128 128)),
   (`C_shared, .region (regCShared r bid 128 128)),
   (`B_shared, .region (regBShared r bid 32 128)),
   (`A_shared, .region (regAShared r bid 128 32)),
   (`local_rank, .integer r),
   (`bid, .integer bid),
   (`A, .region (regA r 512 64)),
   (`B, .region (regB r 64 256)),
   (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
   (`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
   (`C, .region (regC r 512 256))]

/-- Expected post-`[0..11]` fixed names list. -/
def k19PostPrefixFixed : List Name :=
  [`val, `C_local, `C_shared, `B_shared, `A_shared,
   `A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid]

/-- Every buffer bound in `k19PostPrefixNames r bid` is visible to thread `0` of `prodCta r bid`. -/
theorem k19PostPrefixNames_scoped_thread0 (r bid : Nat) :
    Expr.Scoped (.thread (prodCta r bid) 0 0) (k19PostPrefixNames r bid) := by
  intro n reg hm
  dsimp only [k19PostPrefixNames] at hm
  simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq, reduceCtorEq, and_false, false_or, or_false] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
    ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  all_goals
    rw [ViewName.visible_iff_accessible]
    simp [k19ValAddr, regCLocal, regCShared, regBShared, regAShared, regA, regB, regC,
      scatterAddr, counterAddr, Accessible, Agent.within, Agent.cta?]

/-- Exact lowered `[0..11]` prefix of `k19FullBody` for rank `r` and thread `0`. -/
private def k19LoweredPrefix0_11 (r : Nat) : List Statement :=
  .assign (.variable `local_rank) (.integer r) ::
    ((k19FullBody.drop 1).take 10 ++ [.assign (.variable `tid) (.integer 0)])

private theorem k19_generatedStart_ctaPhase (r : Fin 2) (bid : Fin 8) (R : RoundingModel)
    (σ : DistState) (hnum : σ.numRanks = 2) :
    Nested.generatedStart (mkK19Args r.val bid.val 0 R) σ k19CtaPhase k19Signals (some (.real R)) =
      .ok (Cursor.start
        ⟨σ,
         [(`bid, .integer bid.val),
          (`A, .region (regA r.val 512 64)),
          (`B, .region (regB r.val 64 256)),
          (`scatter_signal_buf, .region ⟨scatterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
          (`counter_signal_buf, .region ⟨counterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
          (`C, .region (regC r.val 512 256))],
         [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
         some (.real R)⟩
        (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute) k19Signals) := by
  have hbn : (2 != σ.numRanks) = Bool.false := by simp [hnum]
  have hpre : Nested.preLowerBody (mkK19Args r.val bid.val 0 R) k19CtaPhase = .ok k19CtaPhase :=
    Nested.preLowerBody_id_of_no_bool (by rfl') (by rfl') (by rfl') (by rfl')
  rw [Nested.generatedStart_none hpre (by rfl') (by rfl') (by rfl')]
  fin_cases r <;> fin_cases bid <;>
  · unfold ScaleArgs.initialCursor ScaleArgs.toExecFrame
    simp only [mkK19Args, hbn]
    with_unfolding_all rfl

private theorem k19_prefix_0_11_eval (r : Fin 2) (bid : Fin 8) (R : RoundingModel)
    (σ : DistState) (lib : Ops.Library) :
    let wCta := mkK19CtaWorker r.val bid.val R
    let f0 : Expr.Frame :=
      ⟨σ,
       [(`bid, .integer bid.val),
        (`A, .region (regA r.val 512 64)),
        (`B, .region (regB r.val 64 256)),
        (`scatter_signal_buf, .region ⟨scatterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
        (`counter_signal_buf, .region ⟨counterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
        (`C, .region (regC r.val 512 256))],
       [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
       some (.real R)⟩
    (Swizzle2dCut.stmtsFxWithSwizzle2d wCta (k19LoweredPrefix0_11 r.val) lib).run f0 =
      .ok ⟨σ, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ := by
  fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)

private theorem site_false_of_anyNested_false {signals : List Name} {s : Statement}
    (h : Macro.anyNested (Cursor.site signals) s = Bool.false) :
    Cursor.site signals s = Bool.false := by
  cases s <;> simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  all_goals first | exact h | exact h.1.1 | exact h.1

private def isNotBranch : Statement → Bool
  | .branch .. => Bool.false
  | _ => Bool.true

private theorem walkS_nonBranch_noSite (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (s : Statement) (after : List Statement) (K : Walk)
    (hsite : Macro.anyNested (Cursor.site signals) s = Bool.false)
    (hnb : isNotBranch s = Bool.true) :
    Nested.walkSWithSwizzle2dAndUint32Guard ctx signals chk s after K lib =
      Walk.seq (Swizzle2dCut.stmtFxWithSwizzle2d ctx s lib) K := by
  have hsSite : Cursor.site signals s = Bool.false := site_false_of_anyNested_false hsite
  cases s <;> (try simp [isNotBranch] at hnb) <;>
    simp only [Nested.walkSWithSwizzle2dAndUint32Guard, Nested.plainWithSwizzle2d,
      hsSite, hsite, Bool.false_eq_true, ↓reduceIte]

private theorem walkL_no_site_eq_stmtsFxWithSwizzle2d (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (ss : List Statement)
    (hsite : Macro.anyNestedList (Cursor.site signals) ss = Bool.false)
    (hguard : Uint32GuardCut.hasUint32GuardList ss = Bool.false)
    (hnoBranch : ss.all isNotBranch = Bool.true)
    (K : Walk) (f : Expr.Frame) :
    (Nested.walkLWithSwizzle2dAndUint32Guard ctx signals chk ss [] K lib).run f =
      ((Swizzle2dCut.stmtsFxWithSwizzle2d ctx ss lib).run f >>= K.run) := by
  induction ss generalizing f with
  | nil =>
    have hnil : Swizzle2dCut.stmtsFxWithSwizzle2d ctx [] lib = Fx.ok := by
      rw [Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def]
    rw [hnil]
    rfl
  | cons s rest ih =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hsite
    simp only [Uint32GuardCut.hasUint32GuardList, Bool.or_eq_false_iff] at hguard
    simp only [List.all_cons, Bool.and_eq_true] at hnoBranch
    rw [Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def]
    dsimp only [Fx.seq, bind, Except.bind]
    show (Nested.walkSWithSwizzle2dAndUint32Guard ctx signals chk s (rest ++ [])
        (Nested.walkLWithSwizzle2dAndUint32Guard ctx signals chk rest [] K lib) lib).run f = _
    rw [walkS_nonBranch_noSite ctx signals chk lib s (rest ++ []) _ hsite.1 hnoBranch.1]
    dsimp only [Walk.seq, bind, Except.bind]
    cases (Swizzle2dCut.stmtFxWithSwizzle2d ctx s lib).run f with
    | error e => rfl
    | ok f1 => exact ih hsite.2 hguard.2 hnoBranch.2 f1

private theorem takeWhile_append_of_all {α : Type*} (p : α → Bool) (a b : List α)
    (ha : a.all p = Bool.true) :
    (a ++ b).takeWhile p = a ++ b.takeWhile p := by
  induction a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.all_cons, Bool.and_eq_true] at ha
    simp only [List.cons_append, List.takeWhile_cons, ha.1, ↓reduceIte, ih ha.2]

private theorem hasSwizzle2dL_append (a b : List Statement) :
    Swizzle2dCut.hasSwizzle2dL (a ++ b) =
      (Swizzle2dCut.hasSwizzle2dL a || Swizzle2dCut.hasSwizzle2dL b) := by
  induction a with
  | nil => simp [Swizzle2dCut.hasSwizzle2dL]
  | cons s rest ih =>
    simp [Swizzle2dCut.hasSwizzle2dL, ih, Bool.or_assoc]

private theorem anyNestedList_append (p : Statement → Bool) (a b : List Statement) :
    Macro.anyNestedList p (a ++ b) = (Macro.anyNestedList p a || Macro.anyNestedList p b) := by
  induction a with
  | nil => simp [Macro.anyNestedList]
  | cons s rest ih =>
    simp [Macro.anyNestedList, ih, Bool.or_assoc]

private theorem hasUint32GuardList_append (a b : List Statement) :
    Uint32GuardCut.hasUint32GuardList (a ++ b) =
      (Uint32GuardCut.hasUint32GuardList a || Uint32GuardCut.hasUint32GuardList b) := by
  induction a with
  | nil => simp [Uint32GuardCut.hasUint32GuardList]
  | cons s rest ih =>
    simp [Uint32GuardCut.hasUint32GuardList, ih, Bool.or_assoc]

private theorem k19LoweredPrefix0_11_props (r : Fin 2) :
    Swizzle2dCut.hasSwizzle2dL (k19LoweredPrefix0_11 r.val) = Bool.true ∧
    Macro.anyNestedList (Cursor.site k19Signals) (k19LoweredPrefix0_11 r.val) = Bool.false ∧
    Uint32GuardCut.hasUint32GuardList (k19LoweredPrefix0_11 r.val) = Bool.false ∧
    (k19LoweredPrefix0_11 r.val).all isNotBranch = Bool.true ∧
    (k19LoweredPrefix0_11 r.val).all (fun s => !Cursor.site k19Signals s) = Bool.true := by
  fin_cases r <;> refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

private theorem k19GemmCompute_props :
    Swizzle2dCut.hasSwizzle2dL GemmComputeLink.k19GemmCompute = Bool.false ∧
    Macro.anyNestedList (Cursor.site k19Signals) GemmComputeLink.k19GemmCompute = Bool.false ∧
    Uint32GuardCut.hasUint32GuardList GemmComputeLink.k19GemmCompute = Bool.false ∧
    GemmComputeLink.k19GemmCompute.all isNotBranch = Bool.true := by
  rw [k19_gemm_compute_extracted.2.2.1]
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Contiguous verbatim `[0..15]` CTA composition across ALL 8 CTAs `bid ∈ {0..7}` and BOTH ranks
`r ∈ {0, 1}`, for arbitrary `RoundingModel R` and arbitrary 2-rank `DistState σ` (`σ.numRanks = 2`):
1. `Nested.generatedStart` succeeds on verbatim `k19CtaPhase` (`k19FullBody.take 16`).
2. Both `Swizzle2dCut.stmtsFxWithSwizzle2d` and `Nested.walkWithSwizzle2dAndUint32GuardAndStore`
   with `TileOriginCopy.ctaLibraryWithTileOriginCopy` complete `[0..15]` with zero hand-supplied
   `pid_m_`, `pid_m`, `pid_n`, `A_shared`, `B_shared`, `C_shared`, `C_local`, or `val`.
3. The derived `(pid_m, pid_n)` agrees identically with `Proofs.k19TileCoords 8 4 2 ((r + 1) * 2) bid`.
4. Every cell `(m, n)` of `C[pid_m * 128 + m, pid_n * 128 + n]` equals exact
   `GemmComputeLink.k19FinalCell R σ r 256 64 128 128 32 pid_m pid_n 2 m n`.
5. Every cell outside `GemmComputeLink.k19GemmFootprint` (including all other `C` tiles, `A`, `B`,
   `counter_signal_buf`, and `scatter_signal_buf`) is preserved identically.
6. The post-`[0..15]` frame `f1` satisfies `Expr.Scoped (mkK19Args r bid 0 R).threadAgent f1.names`. -/
theorem k19_contiguous_0_15_cta_all_ctas_both_ranks
    (r : Fin 2) (bid : Fin 8) (R : RoundingModel) (σ : DistState) (hnum : σ.numRanks = 2) :
    let a := mkK19Args r.val bid.val 0 R
    let wCta := mkK19CtaWorker r.val bid.val R
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    let coords := Proofs.k19TileCoords 8 4 2 ((r.val + 1) * 2) bid.val
    ∃ c0 f1,
      Nested.generatedStart a σ k19CtaPhase k19Signals (some (.real R)) = .ok c0 ∧
      (Swizzle2dCut.stmtsFxWithSwizzle2d wCta c0.todo cLib).run (c0.frame σ) = .ok f1 ∧
      (Nested.walkWithSwizzle2dAndUint32GuardAndStore wCta k19Layout c0 cLib).run (c0.frame σ) =
        .ok (f1, []) ∧
      f1.names = k19PostPrefixNames r.val bid.val ∧
      f1.fixed = k19PostPrefixFixed ∧
      f1.floats = some (.real R) ∧
      f1.names.lookup `pid_m = some (.integer coords.1) ∧
      f1.names.lookup `pid_n = some (.integer coords.2) ∧
      f1.names.lookup `num_pid_n = some (.integer 2) ∧
      f1.names.lookup `tid = some (.integer 0) ∧
      f1.memory.numRanks = 2 ∧
      (∀ m < 128, ∀ n < 128,
        f1.memory.cell ⟨.global r.val, ⟨"C"⟩, (coords.1 * 128 + m) * 256 + (coords.2 * 128 + n)⟩ =
          k19FinalCell R σ r.val 256 64 128 128 32 coords.1 coords.2 2 m n) ∧
      (∀ p, p ∉ k19GemmFootprint r.val bid.val 256 128 128 32 coords.1 coords.2 →
        f1.memory.cell p = σ.cell p) ∧
      Expr.Scoped a.threadAgent f1.names := by
  intro a wCta cLib coords
  have hStart := k19_generatedStart_ctaPhase r bid R σ hnum
  set c0 : Cursor := Cursor.start
    ⟨σ,
     [(`bid, .integer bid.val),
      (`A, .region (regA r.val 512 64)),
      (`B, .region (regB r.val 64 256)),
      (`scatter_signal_buf, .region ⟨scatterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`counter_signal_buf, .region ⟨counterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`C, .region (regC r.val 512 256))],
     [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
     some (.real R)⟩
    (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute) k19Signals
  have hPref := k19_prefix_0_11_eval r bid R σ cLib
  let fMid : Expr.Frame := ⟨σ, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩
  have hCoordsBounds : coords.1 < 4 ∧ coords.2 < 2 := by
    fin_cases r <;> fin_cases bid <;> decide
  have hNoSwGemm : Swizzle2dCut.hasSwizzle2dL GemmComputeLink.k19GemmCompute = Bool.false := by rfl'
  have hGemmTrans := stmtsFx_k19GemmCompute_transfer R r.val bid.val 512 256 128 2 128 128 32 2
    coords.1 coords.2 (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by omega) (by omega) (by decide)
    wCta rfl rfl fMid rfl
    rfl rfl rfl rfl rfl rfl rfl rfl rfl
  rw [← k19_gemm_compute_extracted.2.2.1] at hGemmTrans
  obtain ⟨σ1, hGemmRun, hNum1, hCells, hFrame⟩ := hGemmTrans
  let f1 : Expr.Frame := { fMid with memory := σ1 }
  have hStmts : (Swizzle2dCut.stmtsFxWithSwizzle2d wCta c0.todo cLib).run (c0.frame σ) = .ok f1 := by
    dsimp only [c0, Cursor.frame, Cursor.start]
    rw [stmtsFxWithSwizzle2d_append, hPref]
    dsimp only [bind, Except.bind]
    rw [Swizzle2dCut.stmtsFxWithSwizzle2d_of_not_hasSwizzle2d wCta _ cLib hNoSwGemm]
    exact hGemmRun
  have hWalk : (Nested.walkWithSwizzle2dAndUint32GuardAndStore wCta k19Layout c0 cLib).run (c0.frame σ) =
      .ok (f1, []) := by
    obtain ⟨hSwP, hSiteP, hGuardP, hBrP, hNotSiteP⟩ := k19LoweredPrefix0_11_props r
    obtain ⟨-, hSiteG, hGuardG, hBrG⟩ := k19GemmCompute_props
    have hHasSw : Swizzle2dCut.hasSwizzle2dL c0.code = Bool.true := by
      dsimp only [c0, Cursor.code, Cursor.start]
      rw [takeWhile_append_of_all _ _ _ hNotSiteP, hasSwizzle2dL_append, hSwP, Bool.true_or]
    have hNoSite : Macro.anyNestedList (Cursor.site c0.signals) c0.todo = Bool.false := by
      dsimp only [c0, Cursor.start]
      rw [anyNestedList_append, hSiteP, hSiteG]; rfl
    have hNoGuard : Uint32GuardCut.hasUint32GuardList c0.todo = Bool.false := by
      dsimp only [c0, Cursor.start]
      rw [hasUint32GuardList_append, hGuardP, hGuardG]; rfl
    have hNoBr : c0.todo.all isNotBranch = Bool.true := by
      dsimp only [c0, Cursor.start]
      rw [List.all_append, hBrP, hBrG]; rfl
    unfold Nested.walkWithSwizzle2dAndUint32GuardAndStore
    rw [if_pos hHasSw]
    dsimp only [Walk.seq, bind, Except.bind]
    have hpend : c0.pending = none := rfl
    rw [hpend]
    have hwb0 : (LocalWord.writeback wCta none).run (c0.frame σ) = .ok (c0.frame σ) := rfl
    rw [hwb0]
    dsimp only [bind, Except.bind]
    rw [walkL_no_site_eq_stmtsFxWithSwizzle2d wCta c0.signals _ cLib c0.todo hNoSite hNoGuard hNoBr]
    rw [hStmts]
    rfl
  refine ⟨c0, f1, hStart, hStmts, hWalk, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hNum1.trans hnum, hCells, hFrame, ?_⟩
  exact k19PostPrefixNames_scoped_thread0 r.val bid.val

/-! ### Exact operational CTA first blocker on full verbatim `[0..19]` (`[19][5]` `T.atom_add`) -/

private theorem k19_generatedStart_fullBody (r : Fin 2) (bid : Fin 8) (R : RoundingModel)
    (σ : DistState) (hnum : σ.numRanks = 2) :
    Nested.generatedStart (mkK19Args r.val bid.val 0 R) σ k19FullBody k19Signals (some (.real R)) =
      .ok (Cursor.start
        ⟨σ,
         [(`bid, .integer bid.val),
          (`A, .region (regA r.val 512 64)),
          (`B, .region (regB r.val 64 256)),
          (`scatter_signal_buf, .region ⟨scatterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
          (`counter_signal_buf, .region ⟨counterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
          (`C, .region (regC r.val 512 256))],
         [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
         some (.real R)⟩
        (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute ++ k19ThreadTail) k19Signals) := by
  have hbn : (2 != σ.numRanks) = Bool.false := by simp [hnum]
  have hpre : Nested.preLowerBody (mkK19Args r.val bid.val 0 R) k19FullBody = .ok k19FullBody :=
    Nested.preLowerBody_id_of_no_bool (by rfl') (by rfl') (by rfl') (by rfl')
  rw [Nested.generatedStart_none hpre (by rfl') (by rfl') (by rfl')]
  fin_cases r <;> fin_cases bid <;>
  · unfold ScaleArgs.initialCursor ScaleArgs.toExecFrame
    simp only [mkK19Args, hbn]
    with_unfolding_all rfl

private theorem walkL_append_no_site (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (a b : List Statement)
    (hsite : Macro.anyNestedList (Cursor.site signals) a = Bool.false)
    (hguard : Uint32GuardCut.hasUint32GuardList a = Bool.false)
    (hnoBranch : a.all isNotBranch = Bool.true)
    (K : Walk) (f : Expr.Frame) :
    (Nested.walkLWithSwizzle2dAndUint32Guard ctx signals chk (a ++ b) [] K lib).run f =
      ((Swizzle2dCut.stmtsFxWithSwizzle2d ctx a lib).run f >>=
        (Nested.walkLWithSwizzle2dAndUint32Guard ctx signals chk b [] K lib).run) := by
  induction a generalizing f with
  | nil =>
    rw [List.nil_append]
    have hnil : Swizzle2dCut.stmtsFxWithSwizzle2d ctx [] lib = Fx.ok := by
      rw [Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def]
    rw [hnil]
    rfl
  | cons s rest ih =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hsite
    simp only [Uint32GuardCut.hasUint32GuardList, Bool.or_eq_false_iff] at hguard
    simp only [List.all_cons, Bool.and_eq_true] at hnoBranch
    rw [List.cons_append, Swizzle2dCut.stmtsFxWithSwizzle2d.eq_def]
    dsimp only [Fx.seq, bind, Except.bind]
    show (Nested.walkSWithSwizzle2dAndUint32Guard ctx signals chk s ((rest ++ b) ++ [])
        (Nested.walkLWithSwizzle2dAndUint32Guard ctx signals chk (rest ++ b) [] K lib) lib).run f = _
    rw [walkS_nonBranch_noSite ctx signals chk lib s ((rest ++ b) ++ []) _ hsite.1 hnoBranch.1]
    dsimp only [Walk.seq, bind, Except.bind]
    cases (Swizzle2dCut.stmtFxWithSwizzle2d ctx s lib).run f with
    | error e => rfl
    | ok f1 => exact ih hsite.2 hguard.2 hnoBranch.2 f1

/-- Exact post-`[19][4]` lexical environment reached on CTA `(r, bid)` after `[0..15]`, `[16..18]`,
and `[19][0..4]` (`m_start`, `m_end`, `tiled_m_start`, `tiled_m_end`, `tiled_m_size`). -/
def k19PostTailPrefixNames (r bid : Nat) : List (Name × Expr.Scalar) :=
  let coords := Proofs.k19TileCoords 8 4 2 ((r + 1) * 2) bid
  let seg := coords.1 / 2
  [(`tiled_m_size, .integer 2),
   (`tiled_m_end, .integer (((seg + 1) * 2 - 1 : Nat) : Int)),
   (`tiled_m_start, .integer ((seg * 2 : Nat) : Int)),
   (`m_end, .integer ((256 * (seg + 1) - 1 : Nat) : Int)),
   (`m_start, .integer ((256 * seg : Nat) : Int)),
   (`segment, .integer seg),
   (`segment_end, .integer seg),
   (`segment_start, .integer seg)] ++
  k19PostPrefixNames r bid

/-- First 3 statements `[16..18]` of `k19ThreadTail` (`segment_start`, `segment_end`, `segment`). -/
private def k19BoundTailHeader : List Statement := k19ThreadTail.take 3

/-- First 5 statements `[19][0..4]` inside `if segment <= segment_end:` in `k19ThreadTail`. -/
private def k19BoundTailInner : List Statement :=
  match k19ThreadTail.drop 3 with
  | [.branch _ yes []] => yes.take 5
  | _ => []

private theorem k19ThreadTail_eq_decomp :
    k19ThreadTail = k19BoundTailHeader ++
      [.branch (.binary .le (.ident `segment) (.ident `segment_end))
        (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) []] := by
  rfl'

private theorem k19_threadTail_walk_shape (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (K0 : Walk) (f : Expr.Frame) :
    (Nested.walkLWithSwizzle2dAndUint32Guard ctx k19Signals chk k19ThreadTail [] K0 lib).run f =
      ((Swizzle2dCut.stmtsFxWithSwizzle2d ctx k19BoundTailHeader lib).run f >>= fun f3 =>
        Expr.eval f3 (.binary .le (.ident `segment) (.ident `segment_end)) >>= fun
          | .boolean Bool.true =>
            (Swizzle2dCut.stmtsFxWithSwizzle2d ctx k19BoundTailInner lib).run f3 >>= fun fPost =>
              (fun _ => (fPost, [k19AtomStmt, k19GuardBranch])) <$>
                chk [k19AtomStmt, k19GuardBranch] fPost
          | .boolean Bool.false => K0.run f3
          | _ => .error "expected a boolean condition") := by
  rw [k19ThreadTail_eq_decomp]
  rw [walkL_append_no_site ctx k19Signals chk lib k19BoundTailHeader _ (by rfl') (by rfl') (by rfl')]
  congr 1
  funext f3
  have hbr : Nested.walkLWithSwizzle2dAndUint32Guard ctx k19Signals chk
      [.branch (.binary .le (.ident `segment) (.ident `segment_end))
        (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) []] [] K0 lib =
      .cond (Expr.eval · (.binary .le (.ident `segment) (.ident `segment_end)))
        (Expr.evalReads · (.binary .le (.ident `segment) (.ident `segment_end))) fun
        | .boolean Bool.true =>
          Nested.walkLWithSwizzle2dAndUint32Guard ctx k19Signals chk
            (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) [] K0 lib
        | .boolean Bool.false => K0
        | _ => .fail "expected a boolean condition" := by
    rw [Nested.walkLWithSwizzle2dAndUint32Guard, Nested.walkSWithSwizzle2dAndUint32Guard]
    have hsiteB : Cursor.site k19Signals
        (.branch (.binary .le (.ident `segment) (.ident `segment_end))
          (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) []) = Bool.false := by rfl'
    have hguardB : Uint32GuardCut.uint32CastGuard? (.binary .le (.ident `segment) (.ident `segment_end)) =
        none := rfl
    have hnestB : (Macro.anyNestedList (Cursor.site k19Signals)
          (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) ||
        Macro.anyNestedList (Cursor.site k19Signals) [] ||
        Uint32GuardCut.hasUint32GuardList (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) ||
        Uint32GuardCut.hasUint32GuardList [] ||
        Swizzle2dCut.hasSwizzle2dL (k19BoundTailInner ++ [k19AtomStmt, k19GuardBranch]) ||
        Swizzle2dCut.hasSwizzle2dL []) = Bool.true := by rfl'
    rw [if_neg (by rw [hsiteB]; decide), hguardB]
    dsimp only
    rw [if_pos hnestB]
    rfl
  rw [hbr]
  dsimp only [Walk.cond]
  congr 1
  funext v
  cases v with
  | boolean b =>
    cases b with
    | «false» => rfl
    | «true» =>
      rw [walkL_append_no_site ctx k19Signals chk lib k19BoundTailInner [k19AtomStmt, k19GuardBranch]
        (by rfl') (by rfl') (by rfl')]
      congr 1
  | _ => rfl

private theorem k19_tail_cta_walk_fails_at_19_5 (r : Fin 2) (bid : Fin 8) (R : RoundingModel)
    (σ1 : DistState) (cFull : Cursor) (hcSig : cFull.signals = k19Signals)
    (hcTerm : cFull.terminal = none) (lib : Ops.Library) :
    let wCta := mkK19CtaWorker r.val bid.val R
    let f1 : Expr.Frame := ⟨σ1, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩
    (Nested.walkLWithSwizzle2dAndUint32Guard wCta k19Signals
      (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore wCta k19Layout cFull)
      k19ThreadTail []
      (.leaf (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore wCta k19Layout cFull []) [])
      lib).run f1 = .error "atomic result needs a thread" := by
  intro wCta f1
  rw [k19_threadTail_walk_shape]
  have hhdr : ∃ f3,
      (Swizzle2dCut.stmtsFxWithSwizzle2d wCta k19BoundTailHeader lib).run f1 = .ok f3 ∧
      Expr.eval f3 (.binary .le (.ident `segment) (.ident `segment_end)) = .ok (.boolean Bool.true) ∧
      (Swizzle2dCut.stmtsFxWithSwizzle2d wCta k19BoundTailInner lib).run f3 =
        .ok ⟨σ1, k19PostTailPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ := by
    fin_cases r <;> fin_cases bid <;>
    · refine ⟨_, by with_unfolding_all rfl, by with_unfolding_all rfl, by with_unfolding_all rfl⟩
  obtain ⟨f3, h1, h2, h3⟩ := hhdr
  rw [h1]; dsimp only [bind, Except.bind]
  rw [h2]; dsimp only [bind, Except.bind]
  rw [h3]; dsimp only [bind, Except.bind]
  cases cFull with
  | mk cn cf cfl ctd csig cpend cterm =>
    simp only at hcSig hcTerm
    subst hcSig; subst hcTerm
    fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)

/-- Operational CTA full-body first blocker across ALL 8 CTAs `bid ∈ {0..7}` and BOTH ranks
`r ∈ {0, 1}`, for arbitrary `RoundingModel R` and arbitrary 2-rank `DistState σ`:
1. On the full 20-statement verbatim `k19FullBody` (`[0..19]`, lowered at `tx = 0`), a single
   CTA `Nested.walkWithSwizzle2dAndUint32GuardAndStore` pass with
   `TileOriginCopy.ctaLibraryWithTileOriginCopy` succeeds on `[0..15]`, `[16..18]`, and `[19][0..4]`
   and fails closed at **`[19][5]` `val[0] = T.atom_add(...)`** with exact
   `.error "atomic result needs a thread"` (`Cursor.lean:292`).
2. `LocalWord.writeback` on `mkK19CtaWorker` likewise fails closed with
   `.error "atomic result needs a thread"`.
3. `[19][6]` `Uint32GuardCut.evalLocalUint32CastCond` on `mkK19CtaWorker` fails closed with
   `.error "uint32 local guard needs a thread"` (`Uint32GuardCut.lean:228`). -/
theorem k19_full_body_cta_operational_first_blocker
    (r : Fin 2) (bid : Fin 8) (R : RoundingModel) (σ : DistState) (hnum : σ.numRanks = 2) :
    let a := mkK19Args r.val bid.val 0 R
    let wCta := mkK19CtaWorker r.val bid.val R
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    let g0 : Uint32GuardCut.Uint32CastGuard :=
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩
    ((do
      let cFull ← Nested.generatedStart a σ k19FullBody k19Signals (some (.real R))
      (Nested.walkWithSwizzle2dAndUint32GuardAndStore wCta k19Layout cFull cLib).run
        (cFull.frame σ)) = .error "atomic result needs a thread") ∧
    ((LocalWord.writeback wCta (some ⟨k19ValAddr r.val bid.val 0, BitVec.ofNat 32 0⟩)).run
        ⟨σ, k19PostTailPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ =
      .error "atomic result needs a thread") ∧
    (Uint32GuardCut.evalLocalUint32CastCond wCta
        ⟨σ, k19PostTailPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ g0 =
      .error "uint32 local guard needs a thread") := by
  intro a wCta cLib g0
  refine ⟨?_, rfl, rfl⟩
  rw [k19_generatedStart_fullBody r bid R σ hnum]
  dsimp only [bind, Except.bind]
  set cFull : Cursor := Cursor.start
    ⟨σ,
     [(`bid, .integer bid.val),
      (`A, .region (regA r.val 512 64)),
      (`B, .region (regB r.val 64 256)),
      (`scatter_signal_buf, .region ⟨scatterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`counter_signal_buf, .region ⟨counterAddr r.val 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`C, .region (regC r.val 512 256))],
     [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
     some (.real R)⟩
    (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute ++ k19ThreadTail) k19Signals
  obtain ⟨hSwP, hSiteP, hGuardP, hBrP, hNotSiteP⟩ := k19LoweredPrefix0_11_props r
  obtain ⟨-, hSiteG, hGuardG, hBrG⟩ := k19GemmCompute_props
  have hHasSw : Swizzle2dCut.hasSwizzle2dL cFull.code = Bool.true := by
    dsimp only [cFull, Cursor.code, Cursor.start]
    rw [List.append_assoc, takeWhile_append_of_all _ _ _ hNotSiteP, hasSwizzle2dL_append, hSwP, Bool.true_or]
  have hNoSite : Macro.anyNestedList (Cursor.site k19Signals)
      (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute) = Bool.false := by
    rw [anyNestedList_append, hSiteP, hSiteG]; rfl
  have hNoGuard : Uint32GuardCut.hasUint32GuardList
      (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute) = Bool.false := by
    rw [hasUint32GuardList_append, hGuardP, hGuardG]; rfl
  have hNoBr : (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute).all
      isNotBranch = Bool.true := by
    rw [List.all_append, hBrP, hBrG]; rfl
  unfold Nested.walkWithSwizzle2dAndUint32GuardAndStore
  rw [if_pos hHasSw]
  dsimp only [Walk.seq, bind, Except.bind]
  have hpend : cFull.pending = none := rfl
  have hsig : cFull.signals = k19Signals := rfl
  have htodo : cFull.todo =
      (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute) ++ k19ThreadTail := rfl
  rw [hpend, hsig, htodo]
  have hwb0 : (LocalWord.writeback wCta none).run (cFull.frame σ) = .ok (cFull.frame σ) := rfl
  rw [hwb0]
  dsimp only [bind, Except.bind]
  rw [walkL_append_no_site wCta k19Signals _ cLib _ k19ThreadTail hNoSite hNoGuard hNoBr]
  obtain ⟨c0, f1, hStart0, hStmts0, -, hNames1, hFixed1, hFl1, -, -, -, -, -, -, -, -⟩ :=
    k19_contiguous_0_15_cta_all_ctas_both_ranks r bid R σ hnum
  rw [k19_generatedStart_ctaPhase r bid R σ hnum] at hStart0
  cases hStart0
  have hRun015 : (Swizzle2dCut.stmtsFxWithSwizzle2d wCta
      (k19LoweredPrefix0_11 r.val ++ GemmComputeLink.k19GemmCompute) cLib).run (cFull.frame σ) =
      .ok ⟨f1.memory, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ := by
    have hf1eq : f1 = ⟨f1.memory, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ := by
      cases f1; simp_all
    rw [← hf1eq]
    dsimp only [cFull, Cursor.frame, Cursor.start]
    dsimp only [Cursor.frame, Cursor.start] at hStmts0
    exact hStmts0
  rw [hRun015]
  dsimp only [bind, Except.bind]
  exact k19_tail_cta_walk_fails_at_19_5 r bid R f1.memory cFull rfl rfl cLib

/-! ## Section 4: Staged Two-Granularity Composition of Full Verbatim `[0..19]` (All 8 CTAs × Both Ranks) -/

/-- Post-`atom_add` cursor in Phase 2 (`[16..19]`) on rank `r`, CTA `bid`, thread `0`. -/
noncomputable def k19Phase2PostAtomCursor (r bid old : Nat) (R : RoundingModel) : Cursor :=
  { Cursor.start
      ⟨.single default, k19PostTailPrefixNames r bid, k19PostPrefixFixed, some (.real R)⟩
      [k19GuardBranch] k19Signals with
    pending := some ⟨k19ValAddr r bid 0, BitVec.ofNat 32 old⟩ }

/-- Terminal cursor in Phase 2 (`[16..19]`) after `T.st` on rank `r`, CTA `bid`, thread `0`. -/
noncomputable def k19Phase2DoneCursor (r bid : Nat) (R : RoundingModel) : Cursor :=
  Cursor.start
    ⟨.single default, k19PostTailPrefixNames r bid, k19PostPrefixFixed, some (.real R)⟩
    [] k19Signals

private theorem k19_phase2_step1_eval (r : Fin 2) (bid : Fin 8) (R : RoundingModel)
    (σ1 : DistState) (lib : Ops.Library) :
    let a := mkK19Args r.val bid.val 0 R
    let coords := Proofs.k19TileCoords 8 4 2 ((r.val + 1) * 2) bid.val
    let seg := coords.1 / 2
    let f1 : Expr.Frame := ⟨σ1, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩
    let cur2 := Cursor.start f1 k19ThreadTail k19Signals
    let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout lib
    (prog2.segment (.ok cur2)).run σ1 = some σ1 ∧
    ∃ k1,
      prog2.next (.ok cur2) σ1 =
        .emitGroup
          ⟨a.threadAgent,
            (Proofs.prodAddEmit r.val seg bid.val .release).event,
            .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
          [] k1 ∧
      ∀ old : Nat, old < 2 ^ 32 →
        k1 [some (.of .nat old)] = .ok (k19Phase2PostAtomCursor r.val bid.val old R) := by
  intro a coords seg f1 cur2 prog2
  have hNoSw : Swizzle2dCut.hasSwizzle2dL cur2.code = Bool.false := by rfl'
  have hEq := Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
    a.worker k19Layout lib hNoSw
  rw [hEq.1, hEq.2 σ1]
  let k1Explicit : List (Option MemCell) → Except String Cursor := fun
    | [some cell] => do
      let some n := cell.readAs .nat | throw "expected a uint32 atom_add result"
      unless n < 2 ^ 32 do throw "atom_add result outside uint32"
      .ok (k19Phase2PostAtomCursor r.val bid.val n R)
    | _ => .error "expected a single event result"
  refine ⟨?_, k1Explicit, ?_, fun old hold => ?_⟩
  · fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
  · fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
  · have hread : (MemCell.of .nat old).readAs .nat = some old := rfl
    dsimp only [k1Explicit]
    rw [hread]
    dsimp only
    rw [if_pos hold]
    rfl

private theorem k19_phase2_step2_eval (r : Fin 2) (bid : Fin 8) (R : RoundingModel)
    (σ1 : DistState) (old : Nat) (hold : old < 2 ^ 31) (lib : Ops.Library) :
    let a := mkK19Args r.val bid.val 0 R
    let coords := Proofs.k19TileCoords 8 4 2 ((r.val + 1) * 2) bid.val
    let seg := coords.1 / 2
    let p2 := k19Phase2PostAtomCursor r.val bid.val old R
    let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout lib
    let σ2 := σ1.putCell (k19ValAddr r.val bid.val 0) (.of .nat old)
    (prog2.segment (.ok p2)).run σ1 = some σ2 ∧
    (old = 3 →
      prog2.next (.ok p2) σ1 =
        .emitGroup
          ⟨a.threadAgent,
            (Proofs.prodSignalEmit r.val seg bid.val (.atomic .gpu .release)).event,
            (Proofs.prodSignalEmit r.val seg bid.val (.atomic .gpu .release)).data⟩
          [] (fun _ => .ok (k19Phase2DoneCursor r.val bid.val R)) ∧
      ∀ τ, prog2.next (.ok (k19Phase2DoneCursor r.val bid.val R)) τ = .finish) ∧
    (old ≠ 3 → prog2.next (.ok p2) σ1 = .finish) := by
  intro a coords seg p2 prog2 σ2
  have hMod : (BitVec.ofNat 32 old).toNat = old := by
    rw [BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (Nat.lt_trans hold (by decide))
  have hNoSw : Swizzle2dCut.hasSwizzle2dL p2.code = Bool.false := by rfl'
  have hEq := Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
    a.worker k19Layout lib hNoSw
  rw [hEq.1, hEq.2 σ1]
  have hReadCell : (σ1.putCell (k19ValAddr r.val bid.val 0) (.of .nat old)).cell
      (k19ValAddr r.val bid.val 0) = .of .nat old := by simp
  have hDone : ∀ τ, prog2.next (.ok (k19Phase2DoneCursor r.val bid.val R)) τ = .finish := by
    intro τ
    have hNoSwD : Swizzle2dCut.hasSwizzle2dL (k19Phase2DoneCursor r.val bid.val R).code = Bool.false := rfl
    rw [(Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
      a.worker k19Layout lib hNoSwD).2 τ]
    fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
  -- Reduce walkWithUint32GuardAndStore at p2 by cases on old = 3
  have hWalk2 : (Nested.walkWithUint32GuardAndStore a.worker k19Layout p2 lib).run (p2.frame σ1) =
      .ok (p2.frame σ2, if old = 3 then [k19StStmt] else []) := by
    have hcond : Uint32GuardCut.evalLocalUint32CastCond a.worker (p2.frame σ2)
        ⟨.eq, `val, [.atIndex (.integer 0)],
          .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
        .ok (decide (old = 3)) := by
      have hres : Uint32GuardCut.resolveUint32Cell (p2.frame σ2) `val [.atIndex (.integer 0)] =
          .ok ⟨k19ValAddr r.val bid.val 0, [], .nat, Bool.false⟩ := by
        fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
      have hrhs : Uint32GuardCut.evalSignedRhs (p2.frame σ2)
          (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
          .ok 3 := by
        fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
      have hread : Uint32GuardCut.readUint32AsInt32 ((p2.frame σ2).memory.cell (k19ValAddr r.val bid.val 0)) =
          .ok (old : Int) := by
        change Uint32GuardCut.readUint32AsInt32 (σ2.cell (k19ValAddr r.val bid.val 0)) = _
        rw [hReadCell]
        unfold Uint32GuardCut.readUint32AsInt32
        change (if old < 2^31 then Except.ok (old : Int) else _) = _
        rw [if_pos hold]
      unfold Uint32GuardCut.evalLocalUint32CastCond
      change (do
        let r' ← Uint32GuardCut.resolveUint32Cell (p2.frame σ2) `val [.atIndex (.integer 0)]
        unless r'.base.space = Space.local (prodCta r.val bid.val) 0 do
          throw "uint32 local guard requires a thread-private uint32 cell"
        let lhsVal ← Uint32GuardCut.readUint32AsInt32 ((p2.frame σ2).memory.cell r'.base)
        let rhsVal ← Uint32GuardCut.evalSignedRhs (p2.frame σ2)
          (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1))
        return Uint32GuardCut.CmpOp.eq.eval lhsVal rhsVal) = _
      rw [hres]
      dsimp only [bind, Except.bind]
      have hsp : (k19ValAddr r.val bid.val 0).space = Space.local (prodCta r.val bid.val) 0 := rfl
      rw [if_pos hsp, hread]
      dsimp only [bind, Except.bind]
      rw [hrhs]
      dsimp only [bind, Except.bind, pure, Except.pure, Uint32GuardCut.CmpOp.eval]
      congr 1
      exact decide_eq_decide.mpr (by omega)
    have hshape : (Nested.walkWithUint32GuardAndStore a.worker k19Layout p2 lib).run (p2.frame σ1) =
        ((LocalWord.writeback a.worker p2.pending).run (p2.frame σ1) >>= fun f1 =>
          Uint32GuardCut.evalLocalUint32CastCond a.worker f1
            ⟨.eq, `val, [.atIndex (.integer 0)],
              .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ >>= fun
            | Bool.true =>
              (fun _ => (f1, [k19StStmt])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2
                  [k19StStmt] f1
            | Bool.false =>
              (fun _ => (f1, [])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2
                  [] f1) := by
      have hbr : (Macro.anyNestedList (Cursor.site p2.signals) p2.code ||
          Uint32GuardCut.hasUint32GuardList p2.code) = Bool.true := rfl
      have hsiteB : Cursor.site p2.signals (.branch expectedThresholdCond [k19StStmt] []) =
          Bool.false := rfl
      have hsiteSt : Cursor.site p2.signals (.invoke `T.st
          [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
           .pos (.integer 1),
           .keyword `scope (.string "gpu"),
           .keyword `sem (.string "release")]) = Bool.true := rfl
      have hguard : Uint32GuardCut.uint32CastGuard? expectedThresholdCond =
          some ⟨.eq, `val, [.atIndex (.integer 0)],
            .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ := rfl
      unfold Nested.walkWithUint32GuardAndStore
      rw [if_pos hbr]
      dsimp only [Walk.seq]
      congr 1
      funext f1
      show (Nested.walkSWithUint32Guard a.worker p2.signals
          (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2)
          k19GuardBranch []
          (.leaf (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2 []) [])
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
      · show (Nested.walkSWithUint32Guard a.worker p2.signals
            (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2)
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
    have hwb : (LocalWord.writeback a.worker p2.pending).run (p2.frame σ1) = .ok (p2.frame σ2) := by
      have hwb0 : (LocalWord.writeback a.worker p2.pending).run (p2.frame σ1) =
          .ok (p2.frame (σ1.putCell (k19ValAddr r.val bid.val 0) (.of .nat (BitVec.ofNat 32 old).toNat))) := by
        fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
      rw [hMod] at hwb0
      exact hwb0
    have hchkSt : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2
        [k19StStmt] (p2.frame σ2) = .ok () := by
      fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
    have hchkNil : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout p2
        [] (p2.frame σ2) = .ok () := by
      fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
    rw [hshape, hwb]
    dsimp only [bind, Except.bind]
    rw [hcond]
    dsimp only [bind, Except.bind]
    by_cases h3 : old = 3
    · rw [if_pos h3, decide_eq_true h3]; dsimp only; rw [hchkSt]; rfl
    · rw [if_neg h3, decide_eq_false h3]; dsimp only; rw [hchkNil]; rfl
  refine ⟨?_, ?_, ?_⟩
  · show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore a.worker k19Layout p2 lib).run
        (p2.frame σ1)).toOption.map (·.memory) = some σ2
    rw [hWalk2]; rfl
  · intro h3
    refine ⟨?_, hDone⟩
    show ((Nested.walkWithUint32GuardAndStore a.worker k19Layout p2 lib).run (p2.frame σ1) >>= fun fr =>
        (Nested.resume p2 fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore
          a.worker k19Layout fr.1).toOption.getD .finish = _
    rw [hWalk2, if_pos h3]
    dsimp only [bind, Except.bind]
    fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)
  · intro hne
    show ((Nested.walkWithUint32GuardAndStore a.worker k19Layout p2 lib).run (p2.frame σ1) >>= fun fr =>
        (Nested.resume p2 fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore
          a.worker k19Layout fr.1).toOption.getD .finish = _
    rw [hWalk2, if_neg hne]
    dsimp only [bind, Except.bind]
    fin_cases r <;> fin_cases bid <;> (with_unfolding_all rfl)

/-- Staged two-granularity composition of the exact verbatim 20-statement K19 body
`k19FullBody = k19CtaPhase ++ k19ThreadTail` (`[0..15] ++ [16..19]`) across ALL 8 CTAs
`bid ∈ {0..7}` and BOTH ranks `r ∈ {0, 1}`, for arbitrary `RoundingModel R`, arbitrary 2-rank
`DistState σ`, and arbitrary returned atomic counter value `old < 2^31`:
- **Phase 1 (CTA `[0..15]`):** runs contiguous verbatim `k19CtaPhase` via `Swizzle2dCut` +
  `TileOriginCopy.ctaLibraryWithTileOriginCopy`, deriving exact `(pid_m, pid_n)` directly from
  `bid` and `r`, writing the exact two-stage rounded GEMM tile into `C`, and preserving all cells
  outside `GemmComputeLink.k19GemmFootprint`.
- **Staged handoff `[15] -> [16]`:** passes the exact unchanged post-`[0..15]` frame `f1` into
  `cur2 := Cursor.start f1 k19ThreadTail k19Signals` on thread `0` (`a.worker`, `Ops.threadLibraryAt`)
  under `Nested.programWithSwizzle2dAndUint32GuardAndStore`.
- **Phase 2 (Per-thread `[16..19]`):**
  - Closed `FootprintSound` at `cur2` (zero open `Expr.Scoped` premises).
  - Step 1 preserves `σ1` identically (including every `C` cell written by Phase 1) and emits exact
    `(Proofs.prodAddEmit r seg bid .release).event` on the exact segment `seg = pid_m / 2` of the
    written `C` tile.
  - Step 2 writes back `val[0] := .of .nat old` into `.local (prodCta r bid) 0` (preserving every
    global address `p`, including every `C` cell written by Phase 1), emits exact
    `Proofs.prodSignalEmit r seg bid (.atomic .gpu .release)` if and only if `old = 3`, and
    finishes cleanly. -/
theorem k19_staged_full_body_all_ctas_both_ranks
    (r : Fin 2) (bid : Fin 8) (R : RoundingModel) (σ : DistState) (hnum : σ.numRanks = 2)
    (old : Nat) (hold : old < 2 ^ 31) :
    let a := mkK19Args r.val bid.val 0 R
    let wCta := mkK19CtaWorker r.val bid.val R
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    let tLib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ThreadPlan
    let coords := Proofs.k19TileCoords 8 4 2 ((r.val + 1) * 2) bid.val
    let seg := coords.1 / 2
    ∃ c0 f1 k1,
      -- Phase 1: contiguous verbatim [0..15] on CTA worker
      Nested.generatedStart a σ k19CtaPhase k19Signals (some (.real R)) = .ok c0 ∧
      (Swizzle2dCut.stmtsFxWithSwizzle2d wCta c0.todo cLib).run (c0.frame σ) = .ok f1 ∧
      (∀ m < 128, ∀ n < 128,
        f1.memory.cell ⟨.global r.val, ⟨"C"⟩, (coords.1 * 128 + m) * 256 + (coords.2 * 128 + n)⟩ =
          k19FinalCell R σ r.val 256 64 128 128 32 coords.1 coords.2 2 m n) ∧
      (∀ p, p ∉ k19GemmFootprint r.val bid.val 256 128 128 32 coords.1 coords.2 →
        f1.memory.cell p = σ.cell p) ∧
      -- Phase 2: verbatim [16..19] on thread 0 from exact unchanged post-[0..15] frame f1
      (let cur2 := Cursor.start f1 k19ThreadTail k19Signals
       let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout tLib
       let pc2 := k1 [some (.of .nat old)]
       let σ2 := f1.memory.putCell (k19ValAddr r.val bid.val 0) (.of .nat old)
       (prog2.segment (.ok cur2)).FootprintSound ∧
       (prog2.segment (.ok cur2)).run f1.memory = some f1.memory ∧
       prog2.next (.ok cur2) f1.memory =
         .emitGroup
           ⟨a.threadAgent,
             (Proofs.prodAddEmit r.val seg bid.val .release).event,
             .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
           [] k1 ∧
       (prog2.segment pc2).run f1.memory = some σ2 ∧
       (∀ r' reg off, σ2.cell ⟨.global r', reg, off⟩ = f1.memory.cell ⟨.global r', reg, off⟩) ∧
       (old = 3 →
         prog2.next pc2 f1.memory =
           .emitGroup
             ⟨a.threadAgent,
               (Proofs.prodSignalEmit r.val seg bid.val (.atomic .gpu .release)).event,
               (Proofs.prodSignalEmit r.val seg bid.val (.atomic .gpu .release)).data⟩
             [] (fun _ => .ok (k19Phase2DoneCursor r.val bid.val R)) ∧
         ∀ τ, prog2.next (.ok (k19Phase2DoneCursor r.val bid.val R)) τ = .finish) ∧
       (old ≠ 3 → prog2.next pc2 f1.memory = .finish)) := by
  intro a wCta cLib tLib coords seg
  obtain ⟨c0, f1, hStart, hStmts, -, hNames, hFixed, hFl, -, -, -, -, -, hCells, hFrame, hScoped⟩ :=
    k19_contiguous_0_15_cta_all_ctas_both_ranks r bid R σ hnum
  have hf1eq : f1 = ⟨f1.memory, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩ := by
    cases f1; simp_all
  obtain ⟨hSeg1, k1, hNext1, hk1⟩ := k19_phase2_step1_eval r bid R f1.memory tLib
  obtain ⟨hSeg2, hLast, hNonLast⟩ := k19_phase2_step2_eval r bid R f1.memory old hold tLib
  have hcurEq : Cursor.start f1 k19ThreadTail k19Signals =
      Cursor.start ⟨f1.memory, k19PostPrefixNames r.val bid.val, k19PostPrefixFixed, some (.real R)⟩
        k19ThreadTail k19Signals := by
    rw [← hf1eq]
  have hpc2 : k1 [some (.of .nat old)] = .ok (k19Phase2PostAtomCursor r.val bid.val old R) :=
    hk1 old (Nat.lt_trans hold (by decide))
  refine ⟨c0, f1, k1, hStart, hStmts, hCells, hFrame, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine Nested.programWithSwizzle2dAndUint32GuardAndStore_sound_lib
      (contractsSoundAt_threadLibraryAt a.worker k19ThreadPlan)
      (thread_allocsScoped _ _ _) k19Layout (.ok (Cursor.start f1 k19ThreadTail k19Signals)) ?_
    intro p hp
    cases hp
    exact hScoped
  · rw [hcurEq]; exact hSeg1
  · rw [hcurEq]; exact hNext1
  · rw [hpc2]; exact hSeg2
  · intro r' reg off
    exact DistState.cell_putCell_ne f1.memory (by simp [k19ValAddr]) _
  · rw [hpc2]; exact hLast
  · rw [hpc2]; exact hNonLast

/-- Inactive thread (`tx = 1`, `r = 0, bid = 0`) witness in Phase 2 starting from Phase 1's
post-GEMM state `σ1` (with thread 1's own `tid = 1` and `.local (prodCta 0 0) 1` `val` derived
verbatim from `[0..11]`): takes the false arm of `if segment <= segment_end:`, preserves `σ1`
identically (including all Phase-1 `C` entries), emits zero distributed events (`next = .finish`),
and satisfies closed `FootprintSound`. -/
theorem k19_staged_inactive_thread_silent
    (R : RoundingModel) (σ : DistState) (hnum : σ.numRanks = 2) :
    let a0 := mkK19Args 0 0 0 R
    let a1 := mkK19Args 0 0 1 R
    let wCta := mkK19CtaWorker 0 0 R
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative R
    let tLib1 := Ops.threadLibraryAt a1.worker.mode a1.worker.support a1.worker.rounding k19ThreadPlan
    ∃ c0 f1 c1 f1t,
      Nested.generatedStart a0 σ k19CtaPhase k19Signals (some (.real R)) = .ok c0 ∧
      (Swizzle2dCut.stmtsFxWithSwizzle2d wCta c0.todo cLib).run (c0.frame σ) = .ok f1 ∧
      Nested.generatedStart a1 f1.memory (k19FullBody.take 12) k19Signals (some (.real R)) = .ok c1 ∧
      (Swizzle2dCut.stmtsFxWithSwizzle2d a1.worker c1.todo tLib1).run (c1.frame f1.memory) = .ok f1t ∧
      (let cur2 := Cursor.start f1t k19ThreadTail k19Signals
       let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a1.worker k19Layout tLib1
       (prog2.segment (.ok cur2)).FootprintSound ∧
       (prog2.segment (.ok cur2)).run f1.memory = some f1.memory ∧
       prog2.next (.ok cur2) f1.memory = .finish) := by
  intro a0 a1 wCta cLib tLib1
  obtain ⟨c0, f1, hStart0, hStmts0, -, -, -, -, -, -, -, -, hNum1, -, -, -⟩ :=
    k19_contiguous_0_15_cta_all_ctas_both_ranks ⟨0, by decide⟩ ⟨0, by decide⟩ R σ hnum
  have hbn1 : (2 != f1.memory.numRanks) = Bool.false := by simp [hNum1]
  let loweredTx1 : List Statement :=
    .assign (.variable `local_rank) (.integer 0) ::
      ((k19FullBody.drop 1).take 10 ++ [.assign (.variable `tid) (.integer 1)])
  set c1 : Cursor := Cursor.start
    ⟨f1.memory,
     [(`bid, .integer 0),
      (`A, .region (regA 0 512 64)),
      (`B, .region (regB 0 64 256)),
      (`scatter_signal_buf, .region ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`counter_signal_buf, .region ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`C, .region (regC 0 512 256))],
     [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
     some (.real R)⟩
    loweredTx1 k19Signals
  have hStart1 : Nested.generatedStart a1 f1.memory (k19FullBody.take 12) k19Signals (some (.real R)) =
      .ok c1 := by
    have hpre1 : Nested.preLowerBody a1 (k19FullBody.take 12) = .ok (k19FullBody.take 12) :=
      Nested.preLowerBody_id_of_no_bool (by rfl') (by rfl') (by rfl') (by rfl')
    rw [Nested.generatedStart_none hpre1 (by rfl') (by rfl') (by rfl')]
    unfold ScaleArgs.initialCursor ScaleArgs.toExecFrame
    simp only [a1, mkK19Args, hbn1]
    with_unfolding_all rfl
  let f1tNames : List (Name × Expr.Scalar) :=
    [(`tid, .integer 1),
     (`pid_m, .integer 2),
     (`pid_m_offset, .integer 2),
     (`pid_n, .integer 0),
     (`pid_m_, .integer 0),
     (`num_pid_n, .integer 2),
     (`num_pid_m, .integer 4),
     (`val, .region ⟨k19ValAddr 0 0 1, Expr.denseAxes [1], .nat, Bool.false⟩),
     (`C_local, .region (regCLocal 0 0 128 128)),
     (`C_shared, .region (regCShared 0 0 128 128)),
     (`B_shared, .region (regBShared 0 0 32 128)),
     (`A_shared, .region (regAShared 0 0 128 32)),
     (`local_rank, .integer 0),
     (`bid, .integer 0),
     (`A, .region (regA 0 512 64)),
     (`B, .region (regB 0 64 256)),
     (`scatter_signal_buf, .region ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`counter_signal_buf, .region ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`C, .region (regC 0 512 256))]
  let f1t : Expr.Frame := ⟨f1.memory, f1tNames, k19PostPrefixFixed, some (.real R)⟩
  have hPref1 : (Swizzle2dCut.stmtsFxWithSwizzle2d a1.worker c1.todo tLib1).run (c1.frame f1.memory) =
      .ok f1t := by
    with_unfolding_all rfl
  have hScoped1 : Expr.Scoped a1.threadAgent f1t.names := by
    intro n reg hm
    simp only [f1t, f1tNames, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
      Expr.Scalar.region.injEq, reduceCtorEq, and_false, false_or, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
      ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
    all_goals
      rw [ViewName.visible_iff_accessible]
      simp [a1, mkK19Args, ScaleArgs.threadAgent, ScaleArgs.linearThreadIdx,
        k19ValAddr, regCLocal, regCShared, regBShared, regAShared, regA, regB, regC,
        scatterAddr, counterAddr, Accessible, Agent.within, Agent.cta?]
  let cur2 := Cursor.start f1t k19ThreadTail k19Signals
  let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a1.worker k19Layout tLib1
  have hNoSw2 : Swizzle2dCut.hasSwizzle2dL cur2.code = Bool.false := by rfl'
  have hEq2 := Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
    a1.worker k19Layout tLib1 hNoSw2
  refine ⟨c0, f1, c1, f1t, hStart0, hStmts0, hStart1, hPref1, ?_, ?_, ?_⟩
  · refine Nested.programWithSwizzle2dAndUint32GuardAndStore_sound_lib
      (contractsSoundAt_threadLibraryAt a1.worker k19ThreadPlan)
      (thread_allocsScoped _ _ _) k19Layout (.ok cur2) ?_
    intro p hp; cases hp; exact hScoped1
  · rw [hEq2.1]; with_unfolding_all rfl
  · rw [hEq2.2 f1.memory]; with_unfolding_all rfl

/-! ## Section 5: Concrete Zero-Binder Numeric Witness (`4 x 4 x 8`) -/

/-- Expected post-`[0..11]` lexical environment on `k19SmallFullBody` (`4 x 4 x 8`, `r = 0, bid = 1`,
`tx = 0`), where `[8]` `swizzle_2d(1, 2, 2) = (1, 0)` and `[9..10]` cyclic rank offset
`(1 + 1) % 2 = 0` derives `pid_m = 0, pid_n = 0` with zero hand-supplied tile coordinates. -/
def k19SmallPostPrefixNames_r0_bid1 : List (Name × Expr.Scalar) :=
  [(`tid, .integer 0),
   (`pid_m, .integer 0),
   (`pid_m_offset, .integer 1),
   (`pid_n, .integer 0),
   (`pid_m_, .integer 1),
   (`num_pid_n, .integer 2),
   (`num_pid_m, .integer 2),
   (`val, .region ⟨k19ValAddr 0 1 0, Expr.denseAxes [1], .nat, Bool.false⟩),
   (`C_local, .region (regCLocal 0 1 2 2)),
   (`C_shared, .region (regCShared 0 1 2 2)),
   (`B_shared, .region (regBShared 0 1 2 2)),
   (`A_shared, .region (regAShared 0 1 2 2)),
   (`local_rank, .integer 0),
   (`bid, .integer 1),
   (`A, .region (regA 0 4 4)),
   (`B, .region (regB 0 4 4)),
   (`scatter_signal_buf, .region ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
   (`counter_signal_buf, .region ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
   (`C, .region (regC 0 4 4))]

/-- Concrete post-`[19][4]` lexical environment on `k19SmallFullBody` (`r = 0, bid = 1, tx = 0`,
`segment = 0, tiled_m_size = 1`). -/
def k19SmallPostTailNames_r0_bid1 : List (Name × Expr.Scalar) :=
  [(`tiled_m_size, .integer 1),
   (`tiled_m_end, .integer 0),
   (`tiled_m_start, .integer 0),
   (`m_end, .integer 1),
   (`m_start, .integer 0),
   (`segment, .integer 0),
   (`segment_end, .integer 0),
   (`segment_start, .integer 0)] ++
  k19SmallPostPrefixNames_r0_bid1

/-- Post-`atom_add` cursor for the small-tile concrete witness (`r = 0, bid = 1, tx = 0`). -/
noncomputable def k19SmallPostAtomCursor (old : Nat) : Cursor :=
  { Cursor.start
      ⟨.single default, k19SmallPostTailNames_r0_bid1, k19PostPrefixFixed, some (.real .triv)⟩
      [k19GuardBranch] k19Signals with
    pending := some ⟨k19ValAddr 0 1 0, BitVec.ofNat 32 old⟩ }

/-- Terminal cursor for the small-tile concrete witness (`r = 0, bid = 1, tx = 0`). -/
noncomputable def k19SmallDoneCursor : Cursor :=
  Cursor.start
    ⟨.single default, k19SmallPostTailNames_r0_bid1, k19PostPrefixFixed, some (.real .triv)⟩
    [] k19Signals

/-- Concrete zero-binder numeric witness on verbatim `k19SmallFullBody` (`4 x 4 x 8`,
`num_local_rank = 2`, `block_M = 2`, `block_N = 2`, `block_K = 2`, rank `0`, CTA `bid = 1`,
initial state `GemmComputeLink.k19SmallInitMem`):
- **Phase 1 (CTA `[0..15]`):** derives `pid_m_ = 1, pid_n = 0, pid_m_offset = 1, pid_m = 0`
  verbatim from `bid = 1` (zero hand-supplied `pid_m`/`pid_n`), computes the 2-stage `T.Pipelined`
  GEMM into `C[0..1, 0..1] = [[29, 42], [73, 90]]`, and preserves sentinels `C[2, 2] = 99` and
  `counter_signal_buf[0] = 7`.
- **Phase 2 (Per-thread `[16..19]` on `tx = 0` from exact unchanged `f1`):**
  - Closed `FootprintSound` at `cur2`.
  - Step 1 preserves all 4 numeric `C` outputs and sentinels and emits exact
    `(Proofs.prodAddEmit 0 0 1 .release).event` on `counterAddr 0 0`.
  - Step 2 (last arriver `old = 1 = 2 * 1 - 1`): writes back `val[0] = .of .nat 1`, preserves all
    4 numeric `C` outputs `[[29, 42], [73, 90]]` and `C[2, 2] = 99`, emits exact
    `Proofs.prodSignalEmit 0 0 1 (.atomic .gpu .release)` on `scatterAddr 0 0`, and finishes.
  - Step 2 (non-last arriver `old = 0`): writes back `val[0] = .of .nat 0`, preserves all 4
    numeric `C` outputs, emits no `T.st`, and finishes. -/
theorem k19_small_staged_full_body_concrete_witness :
    let a := mkK19SmallArgs 0 1 0 .triv
    let wCta := mkK19SmallCtaWorker 0 1 .triv
    let cLib := ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative .triv
    let tLib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19ThreadPlan
    ∃ c0 f1 k1,
      Nested.generatedStart a k19SmallInitMem k19SmallCtaPhase k19Signals (some (.real .triv)) = .ok c0 ∧
      (Swizzle2dCut.stmtsFxWithSwizzle2d wCta c0.todo cLib).run (c0.frame k19SmallInitMem) = .ok f1 ∧
      f1.names.lookup `pid_m_ = some (.integer 1) ∧
      f1.names.lookup `pid_m = some (.integer 0) ∧
      f1.names.lookup `pid_n = some (.integer 0) ∧
      f1.memory.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = Ops.floatCell .fp16 (some 29) ∧
      f1.memory.cell ⟨.global 0, ⟨"C"⟩, 1⟩ = Ops.floatCell .fp16 (some 42) ∧
      f1.memory.cell ⟨.global 0, ⟨"C"⟩, 4⟩ = Ops.floatCell .fp16 (some 73) ∧
      f1.memory.cell ⟨.global 0, ⟨"C"⟩, 5⟩ = Ops.floatCell .fp16 (some 90) ∧
      f1.memory.cell ⟨.global 0, ⟨"C"⟩, 10⟩ = Ops.floatCell .fp16 (some 99) ∧
      f1.memory.cell (counterAddr 0 0) = .of .nat 7 ∧
      (let cur2 := Cursor.start f1 k19SmallThreadTail k19Signals
       let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout tLib
       let pcLast := k1 [some (.of .nat 1)]
       let pcNonLast := k1 [some (.of .nat 0)]
       let σLast := f1.memory.putCell (k19ValAddr 0 1 0) (.of .nat 1)
       let σNonLast := f1.memory.putCell (k19ValAddr 0 1 0) (.of .nat 0)
       (prog2.segment (.ok cur2)).FootprintSound ∧
       (prog2.segment (.ok cur2)).run f1.memory = some f1.memory ∧
       prog2.next (.ok cur2) f1.memory =
         .emitGroup
           ⟨a.threadAgent,
             (Proofs.prodAddEmit 0 0 1 .release).event,
             .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
           [] k1 ∧
       (prog2.segment pcLast).run f1.memory = some σLast ∧
       σLast.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = Ops.floatCell .fp16 (some 29) ∧
       σLast.cell ⟨.global 0, ⟨"C"⟩, 1⟩ = Ops.floatCell .fp16 (some 42) ∧
       σLast.cell ⟨.global 0, ⟨"C"⟩, 4⟩ = Ops.floatCell .fp16 (some 73) ∧
       σLast.cell ⟨.global 0, ⟨"C"⟩, 5⟩ = Ops.floatCell .fp16 (some 90) ∧
       σLast.cell ⟨.global 0, ⟨"C"⟩, 10⟩ = Ops.floatCell .fp16 (some 99) ∧
       prog2.next pcLast f1.memory =
         .emitGroup
           ⟨a.threadAgent,
             (Proofs.prodSignalEmit 0 0 1 (.atomic .gpu .release)).event,
             (Proofs.prodSignalEmit 0 0 1 (.atomic .gpu .release)).data⟩
           [] (fun _ => .ok k19SmallDoneCursor) ∧
       prog2.next (.ok k19SmallDoneCursor) σLast = .finish ∧
       (prog2.segment pcNonLast).run f1.memory = some σNonLast ∧
       prog2.next pcNonLast f1.memory = .finish) := by
  intro a wCta cLib tLib
  let loweredSmall0_11 : List Statement :=
    .assign (.variable `local_rank) (.integer 0) ::
      ((k19SmallFullBody.drop 1).take 10 ++ [.assign (.variable `tid) (.integer 0)])
  set c0 : Cursor := Cursor.start
    ⟨k19SmallInitMem,
     [(`bid, .integer 1),
      (`A, .region (regA 0 4 4)),
      (`B, .region (regB 0 4 4)),
      (`scatter_signal_buf, .region ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`counter_signal_buf, .region ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩),
      (`C, .region (regC 0 4 4))],
     [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C, `bid],
     some (.real .triv)⟩
    (loweredSmall0_11 ++ GemmComputeLink.k19SmallGemmCompute) k19Signals
  have hStart : Nested.generatedStart a k19SmallInitMem k19SmallCtaPhase k19Signals (some (.real .triv)) =
      .ok c0 := by
    have hnum : k19SmallInitMem.numRanks = 2 := rfl
    have hbn : (2 != k19SmallInitMem.numRanks) = Bool.false := by simp [hnum]
    have hpre : Nested.preLowerBody a k19SmallCtaPhase = .ok k19SmallCtaPhase :=
      Nested.preLowerBody_id_of_no_bool (by rfl') (by rfl') (by rfl') (by rfl')
    rw [Nested.generatedStart_none hpre (by rfl') (by rfl') (by rfl')]
    unfold ScaleArgs.initialCursor ScaleArgs.toExecFrame
    simp only [a, mkK19SmallArgs, hbn]
    with_unfolding_all rfl
  have hPref : (Swizzle2dCut.stmtsFxWithSwizzle2d wCta loweredSmall0_11 cLib).run (c0.frame k19SmallInitMem) =
      .ok ⟨k19SmallInitMem, k19SmallPostPrefixNames_r0_bid1, k19PostPrefixFixed, some (.real .triv)⟩ := by
    with_unfolding_all rfl
  let fMid : Expr.Frame :=
    ⟨k19SmallInitMem, k19SmallPostPrefixNames_r0_bid1, k19PostPrefixFixed, some (.real .triv)⟩
  have hNoSwGemm : Swizzle2dCut.hasSwizzle2dL GemmComputeLink.k19SmallGemmCompute = Bool.false := by rfl'
  have hGemmTrans := stmtsFx_k19GemmCompute_transfer .triv 0 1 4 4 8 2 2 2 2 2 0 0
    (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide)
    wCta rfl rfl fMid rfl
    rfl rfl rfl rfl rfl rfl rfl rfl rfl
  rw [← k19_gemm_compute_extracted.2.2.2.1] at hGemmTrans
  obtain ⟨σ1, hGemmRun, -, hCells, hFrame⟩ := hGemmTrans
  let f1 : Expr.Frame := { fMid with memory := σ1 }
  have hStmts : (Swizzle2dCut.stmtsFxWithSwizzle2d wCta c0.todo cLib).run (c0.frame k19SmallInitMem) =
      .ok f1 := by
    change (Swizzle2dCut.stmtsFxWithSwizzle2d wCta
      (loweredSmall0_11 ++ GemmComputeLink.k19SmallGemmCompute) cLib).run (c0.frame k19SmallInitMem) = .ok f1
    rw [stmtsFxWithSwizzle2d_append, hPref]
    dsimp only [bind, Except.bind]
    rw [Swizzle2dCut.stmtsFxWithSwizzle2d_of_not_hasSwizzle2d wCta _ cLib hNoSwGemm]
    exact hGemmRun
  -- Extract exact numeric C entries and sentinels by comparing with GemmComputeLink.k19_small_concrete_gemm_witness
  obtain ⟨σW, hRunW, hW0, hW1, hW4, hW5, hW10, hWSig⟩ := GemmComputeLink.k19_small_concrete_gemm_witness
  -- Note: k19FinalCell does not depend on ctaIdx, so σ1 agrees with σW on C[0..1, 0..1]
  have hC0 : σ1.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = Ops.floatCell .fp16 (some 29) := by
    have h0 := hCells 0 (by decide) 0 (by decide)
    have hSymW := GemmComputeLink.k19_cta_gemm_compute_symbolic .triv 0 0 4 4 8 2 2 2 2 2 0 0
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) k19SmallInitMem
    rw [← k19_gemm_compute_extracted.2.2.2.1] at hSymW
    obtain ⟨σW', hRunW', -, hCellsW, -, -⟩ := hSymW
    have hEqW : σW' = σW := congrArg Expr.Frame.memory (Except.ok.inj (hRunW'.symm.trans hRunW))
    rw [h0, ← hCellsW 0 (by decide) 0 (by decide), hEqW, hW0]
  have hC1 : σ1.cell ⟨.global 0, ⟨"C"⟩, 1⟩ = Ops.floatCell .fp16 (some 42) := by
    have h1 := hCells 0 (by decide) 1 (by decide)
    have hSymW := GemmComputeLink.k19_cta_gemm_compute_symbolic .triv 0 0 4 4 8 2 2 2 2 2 0 0
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) k19SmallInitMem
    rw [← k19_gemm_compute_extracted.2.2.2.1] at hSymW
    obtain ⟨σW', hRunW', -, hCellsW, -, -⟩ := hSymW
    have hEqW : σW' = σW := congrArg Expr.Frame.memory (Except.ok.inj (hRunW'.symm.trans hRunW))
    rw [h1, ← hCellsW 0 (by decide) 1 (by decide), hEqW, hW1]
  have hC4 : σ1.cell ⟨.global 0, ⟨"C"⟩, 4⟩ = Ops.floatCell .fp16 (some 73) := by
    have h4 := hCells 1 (by decide) 0 (by decide)
    have hSymW := GemmComputeLink.k19_cta_gemm_compute_symbolic .triv 0 0 4 4 8 2 2 2 2 2 0 0
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) k19SmallInitMem
    rw [← k19_gemm_compute_extracted.2.2.2.1] at hSymW
    obtain ⟨σW', hRunW', -, hCellsW, -, -⟩ := hSymW
    have hEqW : σW' = σW := congrArg Expr.Frame.memory (Except.ok.inj (hRunW'.symm.trans hRunW))
    rw [h4, ← hCellsW 1 (by decide) 0 (by decide), hEqW, hW4]
  have hC5 : σ1.cell ⟨.global 0, ⟨"C"⟩, 5⟩ = Ops.floatCell .fp16 (some 90) := by
    have h5 := hCells 1 (by decide) 1 (by decide)
    have hSymW := GemmComputeLink.k19_cta_gemm_compute_symbolic .triv 0 0 4 4 8 2 2 2 2 2 0 0
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) k19SmallInitMem
    rw [← k19_gemm_compute_extracted.2.2.2.1] at hSymW
    obtain ⟨σW', hRunW', -, hCellsW, -, -⟩ := hSymW
    have hEqW : σW' = σW := congrArg Expr.Frame.memory (Except.ok.inj (hRunW'.symm.trans hRunW))
    rw [h5, ← hCellsW 1 (by decide) 1 (by decide), hEqW, hW5]
  have hnotC10 : (⟨.global 0, ⟨"C"⟩, 10⟩ : Addr) ∉ k19GemmFootprint 0 1 4 2 2 2 0 0 := by
    simp only [k19GemmFootprint, Set.mem_union, not_or]
    refine ⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regAShared] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regBShared] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCLocal] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCShared] at this
    · intro hm; rw [Expr.mem_cells] at hm; revert hm; decide
  have hnotSig : counterAddr 0 0 ∉ k19GemmFootprint 0 1 4 2 2 2 0 0 := by
    simp only [k19GemmFootprint, Set.mem_union, not_or]
    refine ⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regAShared, counterAddr] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regBShared, counterAddr] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCLocal, counterAddr] at this
    · intro hm; have := Expr.Region.space_of_mem_cells hm; simp [regCShared, counterAddr] at this
    · intro hm; rw [Expr.mem_cells] at hm; revert hm; decide
  have hC10 : σ1.cell ⟨.global 0, ⟨"C"⟩, 10⟩ = Ops.floatCell .fp16 (some 99) := by
    rw [hFrame _ hnotC10]
    have hne : (⟨.global 0, ⟨"C"⟩, 10⟩ : Addr) ≠ counterAddr 0 0 := by simp [counterAddr]
    dsimp only [fMid]
    unfold k19SmallInitMem
    dsimp only
    rw [DistState.cell_putCell_ne _ hne, DistState.cell_putCell]
  have hSig0 : σ1.cell (counterAddr 0 0) = .of .nat 7 := by
    rw [hFrame _ hnotSig]
    dsimp only [fMid]
    unfold k19SmallInitMem
    dsimp only
    exact DistState.cell_putCell _ _ _
  -- Phase 2 on exact unchanged f1
  let cur2 := Cursor.start f1 k19SmallThreadTail k19Signals
  let prog2 := Nested.programWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout tLib
  have hNoSw2 : Swizzle2dCut.hasSwizzle2dL cur2.code = Bool.false := by rfl'
  have hEq2 := Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
    a.worker k19Layout tLib hNoSw2
  have hStep1Seg : (prog2.segment (.ok cur2)).run σ1 = some σ1 := by
    rw [hEq2.1]; with_unfolding_all rfl
  have hStep1Next : ∃ k1,
      prog2.next (.ok cur2) σ1 =
        .emitGroup
          ⟨a.threadAgent,
            (Proofs.prodAddEmit 0 0 1 .release).event,
            .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
          [] k1 ∧
      k1 [some (.of .nat 1)] = .ok (k19SmallPostAtomCursor 1) ∧
      k1 [some (.of .nat 0)] = .ok (k19SmallPostAtomCursor 0) := by
    rw [hEq2.2 σ1]
    refine ⟨_, by with_unfolding_all rfl, by with_unfolding_all rfl, by with_unfolding_all rfl⟩
  obtain ⟨k1, hNext1, hkLast, hkNonLast⟩ := hStep1Next
  have hScopedSmall : Expr.Scoped a.threadAgent f1.names := by
    intro n reg hm
    simp only [f1, fMid, k19SmallPostPrefixNames_r0_bid1, List.mem_cons, List.not_mem_nil, or_false,
      Prod.mk.injEq, Expr.Scalar.region.injEq, reduceCtorEq, and_false, false_or, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
      ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
    all_goals
      rw [ViewName.visible_iff_accessible]
      simp [a, mkK19SmallArgs, ScaleArgs.threadAgent, ScaleArgs.linearThreadIdx,
        k19ValAddr, regCLocal, regCShared, regBShared, regAShared, regA, regB, regC,
        scatterAddr, counterAddr, Accessible, Agent.within, Agent.cta?]
  have hFp2 : (prog2.segment (.ok cur2)).FootprintSound := by
    refine Nested.programWithSwizzle2dAndUint32GuardAndStore_sound_lib
      (contractsSoundAt_threadLibraryAt a.worker k19ThreadPlan)
      (thread_allocsScoped _ _ _) k19Layout (.ok cur2) ?_
    intro p hp; cases hp; exact hScopedSmall
  have hLastRun : (prog2.segment (.ok (k19SmallPostAtomCursor 1))).run σ1 =
      some (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)) := by
    have hns : Swizzle2dCut.hasSwizzle2dL (k19SmallPostAtomCursor 1).code = Bool.false := by rfl'
    rw [(Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
      a.worker k19Layout tLib hns).1]
    have hCell1 : (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)).cell (k19ValAddr 0 1 0) = .of .nat 1 := by simp
    show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore a.worker k19Layout
      (k19SmallPostAtomCursor 1) tLib).run ((k19SmallPostAtomCursor 1).frame σ1)).toOption.map (·.memory) = _
    have hwalk : (Nested.walkWithUint32GuardAndStore a.worker k19Layout
        (k19SmallPostAtomCursor 1) tLib).run ((k19SmallPostAtomCursor 1).frame σ1) =
        .ok ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)), [k19StStmt]) := by
      have hwb : (LocalWord.writeback a.worker (k19SmallPostAtomCursor 1).pending).run
          ((k19SmallPostAtomCursor 1).frame σ1) =
          .ok ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1))) := by
        with_unfolding_all rfl
      have hstep : (Nested.walkWithUint32GuardAndStore a.worker k19Layout
          (k19SmallPostAtomCursor 1) tLib).run ((k19SmallPostAtomCursor 1).frame σ1) =
          ((LocalWord.writeback a.worker (k19SmallPostAtomCursor 1).pending).run
            ((k19SmallPostAtomCursor 1).frame σ1) >>= fun fx =>
            Uint32GuardCut.evalLocalUint32CastCond a.worker fx
              ⟨.eq, `val, [.atIndex (.integer 0)],
                .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ >>= fun
              | Bool.true =>
                (fun _ => (fx, [k19StStmt])) <$>
                  Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout
                    (k19SmallPostAtomCursor 1) [k19StStmt] fx
              | Bool.false =>
                (fun _ => (fx, [])) <$>
                  Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout
                    (k19SmallPostAtomCursor 1) [] fx) := by
        with_unfolding_all rfl
      rw [hstep, hwb]
      dsimp only [bind, Except.bind]
      have hcond : Uint32GuardCut.evalLocalUint32CastCond a.worker
          ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)))
          ⟨.eq, `val, [.atIndex (.integer 0)],
            .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
          .ok Bool.true := by
        unfold Uint32GuardCut.evalLocalUint32CastCond
        have hres : Uint32GuardCut.resolveUint32Cell
            ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)))
            `val [.atIndex (.integer 0)] =
            .ok ⟨k19ValAddr 0 1 0, [], .nat, Bool.false⟩ := by with_unfolding_all rfl
        have hrhs : Uint32GuardCut.evalSignedRhs
            ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)))
            (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
            .ok 1 := by with_unfolding_all rfl
        change (do
          let r' ← Uint32GuardCut.resolveUint32Cell _ `val [.atIndex (.integer 0)]
          unless r'.base.space = Space.local (prodCta 0 1) 0 do
            throw "uint32 local guard requires a thread-private uint32 cell"
          let lhsVal ← Uint32GuardCut.readUint32AsInt32
            ((σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)).cell r'.base)
          let rhsVal ← Uint32GuardCut.evalSignedRhs _ _
          return Uint32GuardCut.CmpOp.eq.eval lhsVal rhsVal) = _
        rw [hres]; dsimp only [bind, Except.bind]
        have hsp : (k19ValAddr 0 1 0).space = Space.local (prodCta 0 1) 0 := rfl
        rw [if_pos hsp]
        dsimp only [pure, Except.pure, bind, Except.bind]
        rw [hCell1]
        have hru : Uint32GuardCut.readUint32AsInt32 (.of .nat 1) = .ok 1 := by decide
        rw [hru]; dsimp only [bind, Except.bind]
        rw [hrhs]; rfl
      rw [hcond]; dsimp only [bind, Except.bind]
      with_unfolding_all rfl
    rw [hwalk]; rfl
  have hLastNext : prog2.next (.ok (k19SmallPostAtomCursor 1)) σ1 =
      .emitGroup
        ⟨a.threadAgent,
          (Proofs.prodSignalEmit 0 0 1 (.atomic .gpu .release)).event,
          (Proofs.prodSignalEmit 0 0 1 (.atomic .gpu .release)).data⟩
        [] (fun _ => .ok k19SmallDoneCursor) := by
    have hns : Swizzle2dCut.hasSwizzle2dL (k19SmallPostAtomCursor 1).code = Bool.false := by rfl'
    rw [(Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
      a.worker k19Layout tLib hns).2 σ1]
    have hCell1 : (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)).cell (k19ValAddr 0 1 0) = .of .nat 1 := by simp
    show ((Nested.walkWithUint32GuardAndStore a.worker k19Layout (k19SmallPostAtomCursor 1) tLib).run
      ((k19SmallPostAtomCursor 1).frame σ1) >>= fun fr =>
        (Nested.resume (k19SmallPostAtomCursor 1) fr.2).cutAfterWith
          Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout fr.1).toOption.getD .finish = _
    have hwalk : (Nested.walkWithUint32GuardAndStore a.worker k19Layout
        (k19SmallPostAtomCursor 1) tLib).run ((k19SmallPostAtomCursor 1).frame σ1) =
        .ok ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)), [k19StStmt]) := by
      have hwb : (LocalWord.writeback a.worker (k19SmallPostAtomCursor 1).pending).run
          ((k19SmallPostAtomCursor 1).frame σ1) =
          .ok ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1))) := by
        with_unfolding_all rfl
      have hstep : (Nested.walkWithUint32GuardAndStore a.worker k19Layout
          (k19SmallPostAtomCursor 1) tLib).run ((k19SmallPostAtomCursor 1).frame σ1) =
          ((LocalWord.writeback a.worker (k19SmallPostAtomCursor 1).pending).run
            ((k19SmallPostAtomCursor 1).frame σ1) >>= fun fx =>
            Uint32GuardCut.evalLocalUint32CastCond a.worker fx
              ⟨.eq, `val, [.atIndex (.integer 0)],
                .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ >>= fun
              | Bool.true =>
                (fun _ => (fx, [k19StStmt])) <$>
                  Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout
                    (k19SmallPostAtomCursor 1) [k19StStmt] fx
              | Bool.false =>
                (fun _ => (fx, [])) <$>
                  Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout
                    (k19SmallPostAtomCursor 1) [] fx) := by
        with_unfolding_all rfl
      rw [hstep, hwb]; dsimp only [bind, Except.bind]
      have hcond : Uint32GuardCut.evalLocalUint32CastCond a.worker
          ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)))
          ⟨.eq, `val, [.atIndex (.integer 0)],
            .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
          .ok Bool.true := by
        unfold Uint32GuardCut.evalLocalUint32CastCond
        have hres : Uint32GuardCut.resolveUint32Cell
            ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)))
            `val [.atIndex (.integer 0)] =
            .ok ⟨k19ValAddr 0 1 0, [], .nat, Bool.false⟩ := by with_unfolding_all rfl
        have hrhs : Uint32GuardCut.evalSignedRhs
            ((k19SmallPostAtomCursor 1).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)))
            (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
            .ok 1 := by with_unfolding_all rfl
        change (do
          let r' ← Uint32GuardCut.resolveUint32Cell _ `val [.atIndex (.integer 0)]
          unless r'.base.space = Space.local (prodCta 0 1) 0 do
            throw "uint32 local guard requires a thread-private uint32 cell"
          let lhsVal ← Uint32GuardCut.readUint32AsInt32
            ((σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)).cell r'.base)
          let rhsVal ← Uint32GuardCut.evalSignedRhs _ _
          return Uint32GuardCut.CmpOp.eq.eval lhsVal rhsVal) = _
        rw [hres]; dsimp only [bind, Except.bind]
        have hsp : (k19ValAddr 0 1 0).space = Space.local (prodCta 0 1) 0 := rfl
        rw [if_pos hsp]
        dsimp only [pure, Except.pure, bind, Except.bind]
        rw [hCell1]
        have hru : Uint32GuardCut.readUint32AsInt32 (.of .nat 1) = .ok 1 := by decide
        rw [hru]; dsimp only [bind, Except.bind]
        rw [hrhs]; rfl
      rw [hcond]; dsimp only [bind, Except.bind]
      with_unfolding_all rfl
    rw [hwalk]; dsimp only [bind, Except.bind]
    with_unfolding_all rfl
  have hNonLastWalk : (Nested.walkWithUint32GuardAndStore a.worker k19Layout
      (k19SmallPostAtomCursor 0) tLib).run ((k19SmallPostAtomCursor 0).frame σ1) =
      .ok ((k19SmallPostAtomCursor 0).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)), []) := by
    have hCell0 : (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)).cell (k19ValAddr 0 1 0) = .of .nat 0 := by simp
    have hwb : (LocalWord.writeback a.worker (k19SmallPostAtomCursor 0).pending).run
        ((k19SmallPostAtomCursor 0).frame σ1) =
        .ok ((k19SmallPostAtomCursor 0).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0))) := by
      with_unfolding_all rfl
    have hstep : (Nested.walkWithUint32GuardAndStore a.worker k19Layout
        (k19SmallPostAtomCursor 0) tLib).run ((k19SmallPostAtomCursor 0).frame σ1) =
        ((LocalWord.writeback a.worker (k19SmallPostAtomCursor 0).pending).run
          ((k19SmallPostAtomCursor 0).frame σ1) >>= fun fx =>
          Uint32GuardCut.evalLocalUint32CastCond a.worker fx
            ⟨.eq, `val, [.atIndex (.integer 0)],
              .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ >>= fun
            | Bool.true =>
              (fun _ => (fx, [k19StStmt])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout
                  (k19SmallPostAtomCursor 0) [k19StStmt] fx
            | Bool.false =>
              (fun _ => (fx, [])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout
                  (k19SmallPostAtomCursor 0) [] fx) := by
      with_unfolding_all rfl
    rw [hstep, hwb]; dsimp only [bind, Except.bind]
    have hcond : Uint32GuardCut.evalLocalUint32CastCond a.worker
        ((k19SmallPostAtomCursor 0).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)))
        ⟨.eq, `val, [.atIndex (.integer 0)],
          .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
        .ok Bool.false := by
      unfold Uint32GuardCut.evalLocalUint32CastCond
      have hres : Uint32GuardCut.resolveUint32Cell
          ((k19SmallPostAtomCursor 0).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)))
          `val [.atIndex (.integer 0)] =
          .ok ⟨k19ValAddr 0 1 0, [], .nat, Bool.false⟩ := by with_unfolding_all rfl
      have hrhs : Uint32GuardCut.evalSignedRhs
          ((k19SmallPostAtomCursor 0).frame (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)))
          (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
          .ok 1 := by with_unfolding_all rfl
      change (do
        let r' ← Uint32GuardCut.resolveUint32Cell _ `val [.atIndex (.integer 0)]
        unless r'.base.space = Space.local (prodCta 0 1) 0 do
          throw "uint32 local guard requires a thread-private uint32 cell"
        let lhsVal ← Uint32GuardCut.readUint32AsInt32
          ((σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)).cell r'.base)
        let rhsVal ← Uint32GuardCut.evalSignedRhs _ _
        return Uint32GuardCut.CmpOp.eq.eval lhsVal rhsVal) = _
      rw [hres]; dsimp only [bind, Except.bind]
      have hsp : (k19ValAddr 0 1 0).space = Space.local (prodCta 0 1) 0 := rfl
      rw [if_pos hsp]
      dsimp only [pure, Except.pure, bind, Except.bind]
      rw [hCell0]
      have hru : Uint32GuardCut.readUint32AsInt32 (.of .nat 0) = .ok 0 := by decide
      rw [hru]; dsimp only [bind, Except.bind]
      rw [hrhs]; rfl
    rw [hcond]; dsimp only [bind, Except.bind]
    with_unfolding_all rfl
  have hNonLastRun : (prog2.segment (.ok (k19SmallPostAtomCursor 0))).run σ1 =
      some (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 0)) := by
    have hns : Swizzle2dCut.hasSwizzle2dL (k19SmallPostAtomCursor 0).code = Bool.false := by rfl'
    rw [(Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
      a.worker k19Layout tLib hns).1]
    show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore a.worker k19Layout
      (k19SmallPostAtomCursor 0) tLib).run ((k19SmallPostAtomCursor 0).frame σ1)).toOption.map (·.memory) = _
    rw [hNonLastWalk]; rfl
  have hNonLastNext : prog2.next (.ok (k19SmallPostAtomCursor 0)) σ1 = .finish := by
    have hns : Swizzle2dCut.hasSwizzle2dL (k19SmallPostAtomCursor 0).code = Bool.false := by rfl'
    rw [(Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
      a.worker k19Layout tLib hns).2 σ1]
    show ((Nested.walkWithUint32GuardAndStore a.worker k19Layout (k19SmallPostAtomCursor 0) tLib).run
      ((k19SmallPostAtomCursor 0).frame σ1) >>= fun fr =>
        (Nested.resume (k19SmallPostAtomCursor 0) fr.2).cutAfterWith
          Cursor.resolveCutWithUint32GuardAndStore a.worker k19Layout fr.1).toOption.getD .finish = _
    rw [hNonLastWalk]; dsimp only [bind, Except.bind]
    with_unfolding_all rfl
  have hDoneNext : prog2.next (.ok k19SmallDoneCursor)
      (σ1.putCell (k19ValAddr 0 1 0) (.of .nat 1)) = .finish := by
    have hns : Swizzle2dCut.hasSwizzle2dL k19SmallDoneCursor.code = Bool.false := rfl
    rw [(Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
      a.worker k19Layout tLib hns).2 _]
    with_unfolding_all rfl
  refine ⟨c0, f1, k1, hStart, hStmts, rfl, rfl, rfl, hC0, hC1, hC4, hC5, hC10, hSig0,
    hFp2, hStep1Seg, hNext1, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hDoneNext, ?_, ?_⟩
  · rw [hkLast]; exact hLastRun
  · rw [DistState.cell_putCell_ne _ (by simp [k19ValAddr]), hC0]
  · rw [DistState.cell_putCell_ne _ (by simp [k19ValAddr]), hC1]
  · rw [DistState.cell_putCell_ne _ (by simp [k19ValAddr]), hC4]
  · rw [DistState.cell_putCell_ne _ (by simp [k19ValAddr]), hC5]
  · rw [DistState.cell_putCell_ne _ (by simp [k19ValAddr]), hC10]
  · rw [hkLast]; exact hLastNext
  · rw [hkNonLast]; exact hNonLastRun
  · rw [hkNonLast]; exact hNonLastNext

/-! ## Section 6: Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_partition
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_thread_first_blocker
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_cta_strict_scope_and_query_blockers
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_contiguous_0_15_cta_all_ctas_both_ranks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_cta_operational_first_blocker
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_staged_full_body_all_ctas_both_ranks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_staged_inactive_thread_silent
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_small_staged_full_body_concrete_witness

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_partition:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_partition
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_thread_first_blocker:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_thread_first_blocker
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_cta_strict_scope_and_query_blockers:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_cta_strict_scope_and_query_blockers
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_contiguous_0_15_cta_all_ctas_both_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_contiguous_0_15_cta_all_ctas_both_ranks
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_cta_operational_first_blocker:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_full_body_cta_operational_first_blocker
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_staged_full_body_all_ctas_both_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_staged_full_body_all_ctas_both_ranks
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_small_staged_full_body_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition.k19_small_staged_full_body_concrete_witness

end VeriTile.Bench.TileScaleK19GemmRS.FullBodyComposition
