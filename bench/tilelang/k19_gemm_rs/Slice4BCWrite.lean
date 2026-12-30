import bench.tilelang.k19_gemm_rs.References
import bench.tilelang.k19_gemm_rs.Proofs
import bench.tilelang.k19_gemm_rs.SwizzlePrefixLink
import VeriTile.TileLang.Scale.Swizzle2dCut
import VeriTile.TileLang.Scale.LocalNormalCopy
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! TileScale (#2596): K19 4B slice with the real `C` tile write (`[0..11] ++ [15] ++ [16..19]`),
stacked on `SwizzlePrefixLink` (`#3164`, `VeriTile.TileLang.Scale.Swizzle2dCut`).

`VerbatimPrefixLink`'s Section 4B slice (`[0..7] ++ [9..11] ++ [16..19]`) hand-supplied `pid_m_`
and dropped statement `[15]` (`T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])`, the `C`
write that the release synchronization in `[19]` is meant to publish). This module constructs the
verbatim 17-statement slice `[0..11] ++ [15] ++ [16..19]` from
`References.program.bind k19Bindings` (pinned to
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74`,
`gemm_rs_producer.py:51`), derives `pid_m_`, `pid_n`, and `pid_m` from `#3164`'s verbatim `[8]`
`swizzle_2d` execution with zero hand-supplied `pid_m_` or `val`, and proves the exact fail-closed
refusal string at statement `[15]` across all existing TileScale copy libraries.

## Explicit disclosure of hand-written vs. verbatim parts
- **Verbatim from `References.program.bind k19Bindings`**:
  - `k19CopyCStmt`: verbatim statement `[15]`
    `T.copy(C_shared, C[pid_m * 128, pid_n * 128])` extracted from `k19BoundBody`.
  - `k19PrefixPlusCopyC := k19BoundBody.take 12 ++ [k19CopyCStmt]`: 13 verbatim statements
    (`[0..11] ++ [15]`) isolating `[15]` immediately after the `[0..11]` prefix.
  - `k19Slice4BWithCWrite := k19BoundBody.take 12 ++ k19BoundBody.drop 15`: 17 verbatim statements
    (`[0..11] ++ [15] ++ [16..19]`), with zero synthetic assignments and zero hand-supplied
    `pid_m_`, `pid_n`, `pid_m`, or `val`.
- **Hand-written parts (explicitly disclosed)**:
  - `SwizzlePrefixLink.k19Bindings`: concrete specialization parameters (`M = 512, N = 256,
    K = 256, num_local_rank = 2, block_M = 128, block_N = 128, block_K = 64, threads = 128`).
  - `SwizzlePrefixLink.k19InitState`: 2-rank initial `DistState` (`numRanks := 2`).
  - `SwizzlePrefixLink.mkK19Args`: hand-built `ScaleArgs` binding the 5 global tensor parameters
    (`A`, `B`, `C`, and `.nat` `T.uint32` `counter_signal_buf` / `scatter_signal_buf`), with
    `allocs := k19BoundAllocs`, `consts := []`, and `k19Plan`.
  - `Swizzle2dCut`: name-based interpretation of `swizzle_2d` (proved equal to stepping the
    6-statement macro body in `Swizzle2dCut.evalSwizzle2d_eq_macro_steps`).
  - Omitted `[12..14]` in `k19Slice4BWithCWrite`: statements `[12]` `T.clear(C_local)`, `[13]`
    `for k in T.Pipelined(...)`, and `[14]` `T.copy(C_local, C_shared)` are omitted so the slice
    reaches verbatim `[15]` (`T.copy(C_shared, C[...])`) directly after `[0..11]`.

## Summary of proved results
1. **Verbatim slice shape (`k19_slice4b_c_write_shape`)**: `k19Slice4BWithCWrite` has 17
   statements (`[0..11] ++ [15] ++ [16..19]`), index `8` is verbatim
   `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`, index `12` is verbatim
   `T.copy(C_shared, C[pid_m * 128, pid_n * 128])`, and
   `Proofs.hasSyncThreadsAfterCopyToC References.program = Bool.false`.
2. **Verbatim `[0..11]` prefix with zero hand-supplied `pid_m_`
   (`k19_prefix_uses_no_hand_supplied_consts`, `k19_prefix_derives_c_copy_operands_all_ctas_both_ranks`)**:
   - `mkK19Args r bid tx` has `consts = []` and binds only the 5 global tensor parameters (`A`,
    `B`, `scatter_signal_buf`, `counter_signal_buf`, `C`) for every `r, bid, tx`.
   - Across all 8 CTAs `bid ∈ {0..7}` and both ranks `r ∈ {0, 1}` (plus non-zero `tx = 7`),
     `[0..11]` executes verbatim under `Swizzle2dCut`, deriving `pid_m_`, `pid_n`, `pid_m`,
     `C_shared` (`.shared`, `[128, 128]`, `.fp16`), `C` (`.global r`, `[512, 256]`, `.fp16`), and
     `val` (`.local`, `[1]`, `.nat`) agreeing with `Proofs.swizzle2d` and `Proofs.k19TileCoords`.
   - Without `Swizzle2dCut`, frozen `Nested.walkWithUint32GuardAndStore` stops earlier at `[8]`
     with `.error "unsupported scalar expression"` (`neg_k19_slice4b_c_write_without_swizzle2d`).
3. **Exact fail-closed refusal at verbatim `[15]` across all existing libraries**:
   - Per-thread `Ops.threadLibraryAt` (`k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks`):
     for all `r ∈ {0, 1}`, all `bid ∈ {0..7}`, and `tx = 1`, both `k19Slice4BWithCWrite` and
     `k19PrefixPlusCopyC` fail closed at `[15]` with exact `.error Ops.threadCopyRefusal`
     (DL-131: shared-to-global tile copy lowering depends on target and operands).
   - Per-thread S4 launch `Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore`
     (`k19_slice4b_c_write_thread_launch_blocked`): segment returns `none`, `next` returns
     `.finish` (neither `T.atom_add` nor `T.st` is emitted), and `FootprintSound` still holds.
   - Per-thread `LocalNormalCopy.threadLibraryWithLocalNormalCopy`
     (`k19_slice4b_c_write_local_normal_thread_refusal`): both `k19Slice4BWithCWrite` and
     `k19PrefixPlusCopyC` fail closed at `[15]` with exact `.error Ops.threadCopyRefusal`.
   - A5 `Ops.libraryAt .tileScale` (`k19_slice4b_c_write_a5_tilescale_refusal_all_ctas_both_ranks`):
     both `k19Slice4BWithCWrite` and `k19PrefixPlusCopyC` fail closed at `[15]` with exact
     `.error "tile contract precondition failed"` because `Ops.copySide` gates point-origin tile
     expansion behind `mode == .tileLang`, resolving `C[pid_m * 128, pid_n * 128]` to 0-D extents
     `[]` against `C_shared`'s `[128, 128]`.
   - CTA `LocalNormalCopy.libraryWithLocalNormalCopy`
     (`k19_slice4b_c_write_cta_local_normal_refusal`): both `k19Slice4BWithCWrite` and
     `k19PrefixPlusCopyC` fail closed at `[15]` with exact
     `.error LocalNormalCopy.ctaLocalNormalCopyRefusal`.
4. **Release publication obstructions (`k19_slice4b_c_write_publication_obstructions`)**:
   summarizes why `[19]`'s release cannot yet be proved to publish `[15]` on the pinned program:
   (a) `[15]` is refused fail-closed before `[16..19]` by all four libraries above;
   (b) `References.program` contains no `T.sync_threads()` after `[15]`
   (`Proofs.hasSyncThreadsAfterCopyToC References.program = Bool.false`); and
   (c) `[19]`'s `T.atom_add` uses `sem="release"` (`¬ SyncEdge` between distinct CTAs,
   `Proofs.upstream_release_only_atom_add_no_sync`). -/

namespace VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite

set_option maxRecDepth 8192

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleK19GemmRS VeriTile.Bench.TileScaleK19GemmRS.Proofs
open VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink
open VeriTile.Triton (MemCell TileDType)

/-! ## Section 1: Exact Verbatim 4B-with-C-Write Slice Extraction -/

/-- Verbatim statement `[15]` (`T.copy(C_shared, C[pid_m * 128, pid_n * 128])`) from
`SwizzlePrefixLink.k19BoundBody` (`References.program.bind k19Bindings`). -/
def k19CopyCStmt : Statement :=
  (k19BoundBody.drop 15).headD .breakLoop

/-- Verbatim 13-statement slice `[0..11] ++ [15]` isolating statement `[15]` immediately after
the verbatim `[0..11]` prefix (`k19PrefixBody`). -/
def k19PrefixPlusCopyC : List Statement :=
  k19PrefixBody ++ [k19CopyCStmt]

/-- Verbatim 17-statement 4B slice with the real `C` write (`[0..11] ++ [15] ++ [16..19]`),
omitting only `[12..14]` (`T.clear(C_local)`, `for k in T.Pipelined(...)`, and
`T.copy(C_local, C_shared)`), with zero hand-supplied `pid_m_`, `pid_n`, `pid_m`, or `val`. -/
def k19Slice4BWithCWrite : List Statement :=
  k19BoundBody.take 12 ++ k19BoundBody.drop 15

/-- Exact verbatim AST shape of `k19Slice4BWithCWrite` and `k19PrefixPlusCopyC`:
17 statements (`[0..11] ++ [15] ++ [16..19]`), verbatim `[8]` `swizzle_2d`, verbatim `[15]`
`T.copy(C_shared, C[pid_m * 128, pid_n * 128])` at slice index `12`, and no `T.sync_threads()`
after `[15]` in `References.program`. -/
theorem k19_slice4b_c_write_shape :
    k19Slice4BWithCWrite.length = 17 ∧
    k19PrefixPlusCopyC.length = 13 ∧
    k19Slice4BWithCWrite = k19PrefixBody ++ [k19CopyCStmt] ++ k19BoundBody.drop 16 ∧
    k19Slice4BWithCWrite[8]? = some (.assign (.unpack [`pid_m_, `pid_n])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])) ∧
    k19CopyCStmt = .invoke `T.copy
      [.pos (.ident `C_shared),
       .pos (.index `C
         [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
          .atIndex (.binary .mul (.ident `pid_n) (.integer 128))])] ∧
    k19Slice4BWithCWrite[12]? = some k19CopyCStmt ∧
    hasSyncThreadsAfterCopyToC program = Bool.false := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-! ## Section 2: Verbatim `[0..11]` Prefix Derivation Without Hand-Supplied `pid_m_` -/

private def scalarInt? : Option Expr.Scalar → Option Int
  | some (.integer i) => some i
  | _ => none

/-- Execute a statement list from `Nested.generatedStart` through
`Nested.walkWithSwizzle2dAndUint32GuardAndStore` under a chosen `Ops.Library`. -/
private noncomputable def runWalkWithLib (a : ScaleArgs) (body : List Statement)
    (lib : Ops.Library) : Except String (Expr.Frame × List Statement) := do
  let p ← Nested.generatedStart a k19InitState body k19Signals none
  (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout p lib).run
    (p.frame k19InitState)

/-- Per-thread standard library (`Ops.threadLibraryAt`). -/
private noncomputable def threadLib (a : ScaleArgs) : Ops.Library :=
  Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19Plan

/-- Per-thread `LocalNormalCopy` library (`LocalNormalCopy.threadLibraryWithLocalNormalCopy`). -/
private noncomputable def threadLocalNormalLib (a : ScaleArgs) : Ops.Library :=
  LocalNormalCopy.threadLibraryWithLocalNormalCopy a.worker.mode a.worker.support
    a.worker.rounding k19Plan

/-- A5 library (`Ops.libraryAt .tileScale`). -/
private noncomputable def a5ScaleLib (a : ScaleArgs) : Ops.Library :=
  Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding

/-- CTA `LocalNormalCopy` library (`LocalNormalCopy.libraryWithLocalNormalCopy`). -/
private noncomputable def ctaLocalNormalLib (a : ScaleArgs) : Ops.Library :=
  LocalNormalCopy.libraryWithLocalNormalCopy a.worker.mode a.worker.support a.worker.rounding

/-- Zero hand-supplied launch constants (`pid_m_`, `pid_n`, `pid_m`, `tid`, `num_pid_n`) and
no hand-bound `val` tensor in `SwizzlePrefixLink.mkK19Args`: every coordinate and local buffer
entering `[15]` is derived verbatim by `[0..11]`. -/
theorem k19_prefix_uses_no_hand_supplied_consts (r : Rank) (bid tx : Nat) :
    (mkK19Args r bid tx).consts = [] ∧
    (mkK19Args r bid tx).tensors.map Prod.fst =
      [`A, `B, `scatter_signal_buf, `counter_signal_buf, `C] := by
  exact ⟨rfl, rfl⟩

/-- Check that verbatim `[0..11]` finishes (`rest = []`) and produces the exact coordinates
and buffer regions consumed by `[15]` `T.copy(C_shared, C[pid_m * 128, pid_n * 128])`
(`pid_m_`, `pid_n` from `swizzle_2d`, `pid_m`, `C_shared` in `.shared` with `[128, 128]`,
`C` in `.global r` with `[512, 256]`, and `val` in `.local` with `[1]` `.nat`). -/
private noncomputable def checkPrefixCopyOperandsAt (r : Rank) (bid tx : Nat) : Bool :=
  let a := mkK19Args r bid tx
  match runWalkWithLib a k19PrefixBody (threadLib a) with
  | .error _ => Bool.false
  | .ok (f, rest) =>
    let sw := Proofs.swizzle2d 8 4 2 bid
    let off := (r + 1) * 2
    let coords := Proofs.k19TileCoords 8 4 2 off bid
    let cSharedOk := match f.names.lookup `C_shared with
      | some (.region reg) =>
        decide (reg.base = ⟨.shared (prodCta r bid), ⟨"C_shared"⟩, 0⟩) &&
        (reg.extents == [128, 128]) && (reg.dtype == .fp16) && !reg.int64
      | _ => Bool.false
    let cGlobalOk := match f.names.lookup `C with
      | some (.region reg) =>
        decide (reg.base = ⟨.global r, ⟨"C"⟩, 0⟩) &&
        (reg.extents == [512, 256]) && (reg.dtype == .fp16) && !reg.int64
      | _ => Bool.false
    let valOk := match f.names.lookup `val with
      | some (.region reg) =>
        decide (reg.base = ⟨.local (prodCta r bid) tx, ⟨"val"⟩, 0⟩) &&
        (reg.extents == [1]) && (reg.dtype == .nat) && !reg.int64
      | _ => Bool.false
    let cIdxInBounds :=
      decide (coords.1 * 128 + 128 ≤ 512) && decide (coords.2 * 128 + 128 ≤ 256)
    rest.isEmpty &&
    (scalarInt? (f.names.lookup `pid_m_) == some (sw.1 : Int)) &&
    (scalarInt? (f.names.lookup `pid_n) == some (sw.2 : Int)) &&
    (scalarInt? (f.names.lookup `pid_m) == some (coords.1 : Int)) &&
    (scalarInt? (f.names.lookup `tid) == some (tx : Int)) &&
    cSharedOk && cGlobalOk && valOk && cIdxInBounds

/-- Across all 8 CTAs `bid ∈ {0..7}` on both ranks `r ∈ {0, 1}` (plus non-zero `tx = 7`),
verbatim `[0..11]` executes cleanly with zero hand-supplied `pid_m_`, deriving exact `swizzle_2d`
coordinates (`pid_m_`, `pid_n`), `pid_m`, in-bounds `C[pid_m * 128, pid_n * 128]` tile origins,
`C_shared`, `C`, and `val`. -/
theorem k19_prefix_derives_c_copy_operands_all_ctas_both_ranks :
    ([0, 1].all fun r => (List.range 8).all fun bid => checkPrefixCopyOperandsAt r bid 0) =
      Bool.true ∧
    checkPrefixCopyOperandsAt 1 5 7 = Bool.true := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control without `#3164` (`Swizzle2dCut`): frozen `Nested.walkWithUint32GuardAndStore`
fails on `k19Slice4BWithCWrite` earlier at statement `[8]` (`swizzle_2d`) with
`.error "unsupported scalar expression"`, never reaching statement `[15]`. -/
theorem neg_k19_slice4b_c_write_without_swizzle2d :
    let a := mkK19Args 0 0 0
    (do
      let p ← Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals none
      (Nested.walkWithUint32GuardAndStore a.worker k19Layout p (threadLib a)).run
        (p.frame k19InitState)) =
      .error "unsupported scalar expression" := by
  rfl'

/-! ## Section 3: Exact Fail-Closed Refusals at Verbatim `[15]` Across All Copy Libraries -/

private def isExactError (expected : String) : Except String α → Bool
  | .error msg => msg == expected
  | .ok _ => Bool.false

private theorem eq_error_of_isExactError {expected : String} {x : Except String α}
    (h : isExactError expected x = Bool.true) : x = .error expected := by
  cases x with
  | ok _ => simp [isExactError] at h
  | error msg =>
    simp only [isExactError, beq_iff_eq] at h
    rw [h]

private theorem all_r0_bid0 {p : Rank → Nat → Bool}
    (h : ([0, 1].all fun r => (List.range 8).all fun bid => p r bid) = Bool.true) :
    p 0 0 = Bool.true := by
  simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, List.range_succ_eq_map,
    List.range_zero, List.map_nil, List.map_cons] at h
  exact h.1.1

/-- Exact literal string check for `Ops.threadCopyRefusal` (DL-131). -/
theorem threadCopyRefusal_literal :
    Ops.threadCopyRefusal =
      "per-thread T.copy into shared or global memory: the pinned lowering chooses a bulk, " ++
        "matrix or SIMT copy by target and operands, and the model does not state which thread " ++
        "writes which cell (F10, DL-131)" :=
  rfl

/-- Per-thread standard library (`Ops.threadLibraryAt`): on EVERY CTA `bid ∈ {0..7}` and BOTH
ranks `r ∈ {0, 1}` (as well as non-zero thread `tx = 1`), executing verbatim
`k19Slice4BWithCWrite` (`[0..11] ++ [15] ++ [16..19]`, zero hand-supplied `pid_m_`) runs
`[0..11]` verbatim and refuses `[15]` `T.copy(C_shared, C[pid_m * 128, pid_n * 128])` fail-closed
with exact `.error Ops.threadCopyRefusal`. Running `k19PrefixPlusCopyC` (`[0..11] ++ [15]`) alone
produces the exact same refusal, pinning `[15]` as the first unmodelled construct. -/
theorem k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks :
    ([0, 1].all fun r => (List.range 8).all fun bid =>
      let a := mkK19Args r bid 0
      isExactError Ops.threadCopyRefusal (runWalkWithLib a k19Slice4BWithCWrite (threadLib a)) &&
      isExactError Ops.threadCopyRefusal (runWalkWithLib a k19PrefixPlusCopyC (threadLib a))) =
      Bool.true ∧
    runWalkWithLib (mkK19Args 0 0 1) k19Slice4BWithCWrite (threadLib (mkK19Args 0 0 1)) =
      .error Ops.threadCopyRefusal ∧
    runWalkWithLib (mkK19Args 0 0 1) k19PrefixPlusCopyC (threadLib (mkK19Args 0 0 1)) =
      .error Ops.threadCopyRefusal := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl'

/-- Per-thread S4 launch (`Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore`) on
verbatim `k19Slice4BWithCWrite` (`r = 0, bid = 0, tx = 0`, zero hand-supplied `pid_m_`):
- start cursor builds cleanly (`some (.ok c0)`);
- the segment fails closed (`none`) at `[15]` before reaching `[16..19]`;
- `next` is `.finish` (zero `T.atom_add` / `T.st` emissions);
- `FootprintSound` still holds at `pc0`. -/
theorem k19_slice4b_c_write_thread_launch_blocked (env : Dist.Launch Unit) :
    let a := mkK19Args 0 0 0
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    let L := Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore k19Plan env k19InitState
      threads k19Slice4BWithCWrite k19Signals
    ∃ pc0, L.start a.threadAgent = some pc0 ∧
      pc0.toOption.isSome = Bool.true ∧
      ((L.program a.threadAgent).segment pc0).run k19InitState = none ∧
      (L.program a.threadAgent).next pc0 k19InitState = .finish ∧
      ((L.program a.threadAgent).segment pc0).FootprintSound := by
  intro a threads L
  have hstart : L.start a.threadAgent =
      some (Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals none) := by
    rfl'
  have hprog : L.program a.threadAgent =
      Nested.programWithSwizzle2dAndUint32GuardAndStore a.worker a.signalRegion (threadLib a) :=
    Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore_program (by simp [threads])
  have hgenOk : (Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals
      none).toOption.isSome = Bool.true := by
    rfl'
  have hwalkErr : runWalkWithLib a k19Slice4BWithCWrite (threadLib a) =
      .error Ops.threadCopyRefusal := by
    have h0 := all_r0_bid0 k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks.1
    simp only [Bool.and_eq_true] at h0
    exact eq_error_of_isExactError h0.1
  have hsegNone : ((L.program a.threadAgent).segment
      (Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals none)).run
      k19InitState = none := by
    rw [hprog]
    cases hg : Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals none with
    | error e => rfl
    | ok c0 =>
      simp only [runWalkWithLib, hg, bind, Except.bind] at hwalkErr
      change ((Prod.fst <$> (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout c0
        (threadLib a)).run (c0.frame k19InitState)).toOption.map (·.memory)) = none
      rw [hwalkErr]; rfl
  have hnextFin : (L.program a.threadAgent).next
      (Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals none)
      k19InitState = .finish := by
    rw [hprog]
    cases hg : Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals none with
    | error e => rfl
    | ok c0 =>
      simp only [runWalkWithLib, hg, bind, Except.bind] at hwalkErr
      change (((Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout c0
        (threadLib a)).run (c0.frame k19InitState)) >>= fun fr =>
        (Nested.resume c0 fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore a.worker
          k19Layout fr.1).toOption.getD .finish = .finish
      rw [hwalkErr]; rfl
  refine ⟨_, hstart, hgenOk, hsegNone, hnextFin, ?_⟩
  refine Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore_footprints a.threadAgent _ ?_
  intro a' p hth hp
  have ha : a' = a := by
    simp only [threads, ↓reduceIte, Option.some.injEq] at hth
    exact hth.symm
  subst ha
  have hregs : (Nested.generatedStart a k19InitState k19Slice4BWithCWrite k19Signals
      none).map (fun c => c.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      .ok [⟨⟨.global 0, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 128], .fp16, Bool.false⟩,
           ⟨⟨.global 0, ⟨"B"⟩, 0⟩, Expr.denseAxes [128, 256], .fp16, Bool.false⟩,
           ⟨scatterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
           ⟨counterAddr 0 0, Expr.denseAxes [2], .nat, Bool.false⟩,
           ⟨⟨.global 0, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩] := by
    rfl'
  rw [hp] at hregs
  have hlist : (p.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      [⟨⟨.global 0, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 128], .fp16, Bool.false⟩,
       ⟨⟨.global 0, ⟨"B"⟩, 0⟩, Expr.denseAxes [128, 256], .fp16, Bool.false⟩,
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

/-- Per-thread `LocalNormalCopy.threadLibraryWithLocalNormalCopy`: on EVERY CTA `bid ∈ {0..7}`
and BOTH ranks `r ∈ {0, 1}`, both `k19Slice4BWithCWrite` and `k19PrefixPlusCopyC` fail closed at
`[15]` (`shared -> global`) with exact `.error Ops.threadCopyRefusal` (DL-131). -/
theorem k19_slice4b_c_write_local_normal_thread_refusal :
    ([0, 1].all fun r => (List.range 8).all fun bid =>
      let a := mkK19Args r bid 0
      isExactError Ops.threadCopyRefusal
        (runWalkWithLib a k19Slice4BWithCWrite (threadLocalNormalLib a)) &&
      isExactError Ops.threadCopyRefusal
        (runWalkWithLib a k19PrefixPlusCopyC (threadLocalNormalLib a))) =
      Bool.true := by
  rfl'

/-- A5 `Ops.libraryAt .tileScale`: on EVERY CTA `bid ∈ {0..7}` and BOTH ranks `r ∈ {0, 1}`,
both `k19Slice4BWithCWrite` and `k19PrefixPlusCopyC` fail closed at `[15]` with exact
`.error "tile contract precondition failed"`. Moreover, on the exact post-`[0..11]` frame at
`r = 0, bid = 0`, `Ops.copySide .tileScale` resolves `C_shared` to extents `[128, 128]` and
`C[pid_m * 128, pid_n * 128]` to 0-D extents `[]` (whereas `Ops.copySide .tileLang` expands the
same point-origin operand to `[128, 128]`), causing `Ops.copyAdmits = Bool.false`. -/
theorem k19_slice4b_c_write_a5_tilescale_refusal_all_ctas_both_ranks :
    ([0, 1].all fun r => (List.range 8).all fun bid =>
      let a := mkK19Args r bid 0
      isExactError "tile contract precondition failed"
        (runWalkWithLib a k19Slice4BWithCWrite (a5ScaleLib a)) &&
      isExactError "tile contract precondition failed"
        (runWalkWithLib a k19PrefixPlusCopyC (a5ScaleLib a))) =
      Bool.true ∧
    (let a := mkK19Args 0 0 0
     let srcArg : Option Value := some (.ident `C_shared)
     let dstArg : Option Value := some (.index `C
       [.atIndex (.binary .mul (.ident `pid_m) (.integer 128)),
        .atIndex (.binary .mul (.ident `pid_n) (.integer 128))])
     (do
       let (f, _) ← runWalkWithLib a k19PrefixBody (a5ScaleLib a)
       let src ← Ops.copySide .tileScale f.names srcArg dstArg
       let dstScale ← Ops.copySide .tileScale f.names dstArg srcArg
       let dstLang ← Ops.copySide .tileLang f.names dstArg srcArg
       return (src.extents, dstScale.extents, dstLang.extents,
         Ops.copyAdmits a.worker.agent src dstScale)) =
       .ok ([128, 128], [], [128, 128], Bool.false)) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- CTA `LocalNormalCopy.libraryWithLocalNormalCopy`: on EVERY CTA `bid ∈ {0..7}` and BOTH ranks
`r ∈ {0, 1}`, both `k19Slice4BWithCWrite` and `k19PrefixPlusCopyC` fail closed at `[15]` with
exact `.error LocalNormalCopy.ctaLocalNormalCopyRefusal`
(`"CTA LowerNormal T.copy refuses cross-space or non-partitionable copy (may select TMA, cp.async, or matrix copy; narrower than A5)"`). -/
theorem k19_slice4b_c_write_cta_local_normal_refusal :
    LocalNormalCopy.ctaLocalNormalCopyRefusal =
      "CTA LowerNormal T.copy refuses cross-space or non-partitionable copy " ++
        "(may select TMA, cp.async, or matrix copy; narrower than A5)" ∧
    ([0, 1].all fun r => (List.range 8).all fun bid =>
      let a := mkK19Args r bid 0
      isExactError LocalNormalCopy.ctaLocalNormalCopyRefusal
        (runWalkWithLib a k19Slice4BWithCWrite (ctaLocalNormalLib a)) &&
      isExactError LocalNormalCopy.ctaLocalNormalCopyRefusal
        (runWalkWithLib a k19PrefixPlusCopyC (ctaLocalNormalLib a))) =
      Bool.true := by
  refine ⟨rfl, ?_⟩
  rfl'

/-! ## Section 4: Release-Publication Obstructions Summary -/

/-- Summary of the three distinct obstructions preventing a release-publication proof from
verbatim `[15]` `T.copy(C_shared, C[pid_m * 128, pid_n * 128])` to `[19]`'s release on
`References.program` (pinned `tile-ai/tilescale@71e71457`):
1. Every existing TileScale copy library refuses `[15]` fail-closed on `k19Slice4BWithCWrite`
   before `[16..19]` executes (`Ops.threadCopyRefusal` on `Ops.threadLibraryAt` and
   `LocalNormalCopy.threadLibraryWithLocalNormalCopy`, `"tile contract precondition failed"` on
   `Ops.libraryAt .tileScale`, and `LocalNormalCopy.ctaLocalNormalCopyRefusal` on
   `LocalNormalCopy.libraryWithLocalNormalCopy`).
2. `References.program` has no `T.sync_threads()` after `[15]`
   (`Proofs.hasSyncThreadsAfterCopyToC program = Bool.false`; in the abstract 2-thread model,
   `Proofs.missing_cta_barrier_refutes_implementsAll_and_drf` refutes `ImplementsAll` and `DRF`).
3. `[19]`'s `T.atom_add` uses `sem="release"` (`Proofs.extractedAtomAddSem = some "release"`),
   giving `¬ SyncEdge` between distinct CTAs (`Proofs.upstream_release_only_atom_add_no_sync`;
   `Proofs.release_only_atom_add_refutes_drf` refutes `DRF` for earlier CTAs' tiles, in contrast
   to `Proofs.k19_hb_all_tiles` on the repaired `.acqRel` CTA-agent model). -/
theorem k19_slice4b_c_write_publication_obstructions (p : Addr) :
    let a := mkK19Args 0 0 0
    runWalkWithLib a k19Slice4BWithCWrite (threadLib a) = .error Ops.threadCopyRefusal ∧
    runWalkWithLib a k19Slice4BWithCWrite (threadLocalNormalLib a) = .error Ops.threadCopyRefusal ∧
    runWalkWithLib a k19Slice4BWithCWrite (a5ScaleLib a) =
      .error "tile contract precondition failed" ∧
    runWalkWithLib a k19Slice4BWithCWrite (ctaLocalNormalLib a) =
      .error LocalNormalCopy.ctaLocalNormalCopyRefusal ∧
    hasSyncThreadsAfterCopyToC program = Bool.false ∧
    extractedAtomAddSem = some "release" ∧
    ¬ SyncEdge .global p
        (prodAgent 0 0, Event.access .update (counterAddr 0 1) (.atomic .gpu .release))
        (prodAgent 0 1, Event.access .update (counterAddr 0 1) (.atomic .gpu .release)) := by
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl,
    (upstream_release_only_atom_add_no_sync 0 1 p).2⟩
  · have h0 := all_r0_bid0 k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks.1
    simp only [Bool.and_eq_true] at h0
    exact eq_error_of_isExactError h0.1
  · have h0 := all_r0_bid0 k19_slice4b_c_write_local_normal_thread_refusal
    simp only [Bool.and_eq_true] at h0
    exact eq_error_of_isExactError h0.1
  · have h0 := all_r0_bid0 k19_slice4b_c_write_a5_tilescale_refusal_all_ctas_both_ranks.1
    simp only [Bool.and_eq_true] at h0
    exact eq_error_of_isExactError h0.1
  · have h0 := all_r0_bid0 k19_slice4b_c_write_cta_local_normal_refusal.2
    simp only [Bool.and_eq_true] at h0
    exact eq_error_of_isExactError h0.1

/-! ## Section 5: Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_shape
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_prefix_uses_no_hand_supplied_consts
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_prefix_derives_c_copy_operands_all_ctas_both_ranks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.neg_k19_slice4b_c_write_without_swizzle2d
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.threadCopyRefusal_literal
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_thread_launch_blocked
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_local_normal_thread_refusal
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_a5_tilescale_refusal_all_ctas_both_ranks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_cta_local_normal_refusal
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_publication_obstructions

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_shape:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_shape
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_prefix_derives_c_copy_operands_all_ctas_both_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_prefix_derives_c_copy_operands_all_ctas_both_ranks
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_thread_refusal_all_ctas_both_ranks
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_thread_launch_blocked:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_thread_launch_blocked
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_a5_tilescale_refusal_all_ctas_both_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_a5_tilescale_refusal_all_ctas_both_ranks
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_publication_obstructions:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite.k19_slice4b_c_write_publication_obstructions

end VeriTile.Bench.TileScaleK19GemmRS.Slice4BCWrite
