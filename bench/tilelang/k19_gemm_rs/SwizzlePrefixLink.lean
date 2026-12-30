import bench.tilelang.k19_gemm_rs.References
import bench.tilelang.k19_gemm_rs.Proofs
import VeriTile.TileLang.Scale.Swizzle2dCut
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! TileScale (#2596): Verbatim `[0..11]` prefix execution and `[0..11] ++ [16..19]` launch link
for TileScale K19 (`gemm_kernel.main`, `bench/tilelang/k19_gemm_rs/References.lean`), using the
additive `VeriTile.TileLang.Scale.Swizzle2dCut` module so statement `[8]`
(`pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`) executes verbatim with zero
hand-supplied `pid_m_`.

## Explicit disclosure of hand-written vs. verbatim parts
- **Verbatim from `References.program.bind k19Bindings`**:
  - `k19BoundBody`: the exact 20-statement kernel body of `main` specialized at
    `M = 512, N = 256, K = 256, num_local_rank = 2, block_M = 128, block_N = 128, block_K = 64,
    threads = 128` (`num_pid_m = 4, num_pid_n = 2, M_per_rank = 256, grid = [8]`).
  - `k19BoundAllocs`: the exact 5 allocations extracted by `Program.allocations`
    (`A_shared`, `B_shared`, `C_shared`, `C_local`, and `val = T.alloc_local((1,), T.uint32)`).
  - `k19PrefixBody := k19BoundBody.take 12`: all 12 contiguous verbatim prefix statements
    `[0..11]` (including `[5]` `val = T.alloc_local((1,), T.uint32)` and `[8]`
    `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`).
  - `k19PrefixPlusSyncBody := k19BoundBody.take 12 ++ k19BoundBody.drop 16`: 16 verbatim
    statements (`[0..11]` plus `[16..19]`), with zero synthetic assignments and zero hand-bound
    `pid_m_` or `val`.
- **Hand-written parts (explicitly disclosed)**:
  - `k19Bindings`: concrete specialization parameters (`512 × 256 × 256`, 2 local ranks, 8 CTAs).
  - `k19InitState`: 2-rank initial `DistState` (`numRanks := 2`).
  - `mkK19Args`: hand-built `ScaleArgs` binding the 5 global tensor parameters (`A`, `B`, `C`,
    and `.nat` `T.uint32` `counter_signal_buf` / `scatter_signal_buf` at `Proofs.counterAddr r 0`
    and `Proofs.scatterAddr r 0`), with `allocs := k19BoundAllocs` and `k19Plan`.
  - Omitted `[12..15]` in `k19PrefixPlusSyncBody`: statements `[12]` `T.clear(C_local)`,
    `[13]` `for k in T.Pipelined(...) { T.copy; T.copy; T.gemm }`, `[14]` `T.copy(C_local, C_shared)`,
    and `[15]` `T.copy(C_shared, C[...])` (GEMM compute and `C` tile write) are omitted in the
    `[0..11] ++ [16..19]` sync slice; Section 3 proves that on the full 20-statement verbatim
    `k19BoundBody`, `[12]` `T.clear(C_local)` is now the exact first blocker
    (`Ops.fillPartitionFragmentRefusal`), advancing past `[8]`.
  - Name-based `swizzle_2d` interpretation: `Swizzle2dCut` interprets any `swizzle_2d` call by its
    built-in formula by callee name alone, whatever macro the program defines. For K19,
    `k19_swizzle_macro_body_eq` (tying all 8 statements of `k19MacroBodies` from
    `References.program.bind k19Bindings` to `swizzle2dMacroStmts 8` followed by
    `coords = (pid_m, pid_n); return coords`) plus `Swizzle2dCut.evalSwizzle2d_eq_macro_steps`
    connects the two, with the final two statements matched by the 2-tuple unpack; macro agreement
    holds for K19 through those theorems, not in general.

## Summary of proved results
1. **Verbatim extraction (`k19_bound_body_shape`)**: `k19BoundBody` has 20 statements, `[8]` is
   verbatim `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`, `[12]` is verbatim
   `T.clear(C_local)`, and `k19BoundAllocs` has 5 allocations.
2. **All 12 verbatim prefix statements `[0..11]` across all 8 CTAs `bid ∈ {0..7}` and both ranks
   `r ∈ {0, 1}` (`k19_prefix_0_11_all_ctas_both_ranks`, `k19_prefix_0_11_nonzero_tid`)**:
   - Every CTA `bid ∈ {0..7}` on both ranks `r ∈ {0, 1}` executes `k19PrefixBody` verbatim through
     `Nested.walkWithSwizzle2dAndUint32GuardAndStore`, deriving exact `local_rank`, `num_pid_m`,
     `num_pid_n`, `pid_m_`, `pid_n`, `pid_m_offset`, `pid_m`, `tid`, and `.local` `.nat` `val`
     agreeing identically with `Proofs.swizzle2d` and `Proofs.k19TileCoords`.
   - Frozen `Nested.walkWithUint32GuardAndStore` (without `Swizzle2dCut`) refuses the same
     verbatim `[0..11]` prefix at `[8]` with `"unsupported scalar expression"`.
3. **First blocker on full 20-statement `k19BoundBody` advances from `[8]` to `[12]`
   (`k19_full_body_first_blocker_advances_to_12`)**:
   - With `Swizzle2dCut`, full `k19BoundBody` reaches `[12]` (`T.clear(C_local)`) and fails with
     exact `.error Ops.fillPartitionFragmentRefusal`.
   - Without `Swizzle2dCut`, full `k19BoundBody` fails earlier at `[8]` with
     `.error "unsupported scalar expression"`.
4. **Contiguous verbatim `[0..11] ++ [16..19]` launch witnesses & `FootprintSound`
   (`k19_prefix_plus_sync_r0_bid0_last_arriver`, `k19_prefix_plus_sync_r0_bid0_non_last`,
   `k19_prefix_plus_sync_r1_bid5_last_arriver`, `k19_prefix_plus_sync_r0_bid0_tid1_silent`,
   `k19_prefix_plus_sync_footprintSound`)**:
   - Drives verbatim `k19PrefixPlusSyncBody` (zero hand-supplied `pid_m_` or `val`) through
     `Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore`, emitting exact
     `Proofs.prodAddEmit` and `Proofs.prodSignalEmit` on last arriver (`old = 3`), omitting `T.st`
     on non-last arriver (`old = 2`), and emitting zero events on `tid = 1` (`segment > segment_end`). -/

namespace VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleK19GemmRS VeriTile.Bench.TileScaleK19GemmRS.Proofs
open VeriTile.Triton (MemCell TileDType)

/-! ## Section 1: Concrete Specialization & Verbatim AST Extraction -/

/-- Hand-written concrete factory bindings for `References.program`:
`M = 512, N = 256, K = 256, num_local_rank = 2, block_M = 128, block_N = 128, block_K = 64,
threads = 128` (yielding `num_pid_m = 4, num_pid_n = 2, M_per_rank = 256, grid = [8]`, 2 segments
with `K = 4` tiles per segment). -/
def k19Bindings : Bindings :=
  [(`M, .integer 512),
   (`N, .integer 256),
   (`K, .integer 256),
   (`num_local_rank, .integer 2),
   (`block_M, .integer 128),
   (`block_N, .integer 128),
   (`block_K, .integer 64),
   (`threads, .integer 128)]

/-- Hand-written 2-rank initial `DistState` matching `num_local_rank = 2`. -/
def k19InitState : DistState :=
  { DistState.single default with numRanks := 2 }

/-- Bound `References.program` under `k19Bindings`. -/
def k19BoundProg : Except String Program :=
  program.bind k19Bindings

/-- Macro `(name, body)` pairs extracted from `References.program.bind k19Bindings`. -/
def k19MacroBodies : List (Lean.Name × List Statement) := match k19BoundProg with
  | .ok p => match p.definition with
    | .factory _ ms _ _ => ms.map (fun (m : Procedure) => (m.name, m.body))
    | _ => []
  | .error _ => []

/-- Ties all 8 statements of K19's pinned `swizzle_2d` macro body directly to
`Swizzle2dCut.swizzle2dMacroStmts 8` followed by `coords = (pid_m, pid_n); return coords`
(which are matched by the 2-tuple unpack), pinning prefix, tail, and length (`8`). -/
theorem k19_swizzle_macro_body_eq :
    k19MacroBodies =
      [(`swizzle_2d,
        Swizzle2dCut.swizzle2dMacroStmts 8 ++
          [.assign (.variable `coords) (.tuple [.ident `pid_m, .ident `pid_n]),
           .ret (.ident `coords)])] := by
  rfl'

#axiomsClean k19_swizzle_macro_body_eq

/-- Verbatim 20-statement kernel body extracted from `References.program.bind k19Bindings`. -/
def k19BoundBody : List Statement :=
  match k19BoundProg with
  | .ok p => (extractMainKernelBody p).getD []
  | .error _ => []

/-- Verbatim 5 kernel allocations extracted from `k19BoundProg.allocations`. -/
def k19BoundAllocs : List Allocation :=
  match k19BoundProg.bind Program.allocations with
  | .ok xs => xs
  | .error _ => []

/-- Contiguous verbatim `[0..11]` prefix (`k19BoundBody.take 12`). -/
def k19PrefixBody : List Statement :=
  k19BoundBody.take 12

/-- Contiguous verbatim `[0..11] ++ [16..19]` body (omitting `[12..15]` GEMM
compute and `C` tile write; zero hand-supplied `pid_m_` or `val`). -/
def k19PrefixPlusSyncBody : List Statement :=
  k19BoundBody.take 12 ++ k19BoundBody.drop 16

/-- Declared `T.uint32` (`.nat`) signal buffer names. -/
def k19Signals : List Name :=
  [`counter_signal_buf, `scatter_signal_buf]

/-- Signal layout (`none`, matching declared `.nat` `T.uint32` buffers). -/
def k19Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

/-- Trivial fill plan for `Ops.threadLibraryAt`. -/
def k19Plan : Ops.FillPlan := fun _ => (0, 1, 1)

/-- Hand-written `ScaleArgs` for rank `r`, CTA `bid`, thread `tx` in K19
(`512 × 256 × 256`, 2 local ranks, `grid = [8]`, `threads = [128, 1, 1]`). Binds the 5 global
kernel tensor parameters (`A`, `B`, `C`, and `.nat` `counter_signal_buf` / `scatter_signal_buf`
at `Proofs.counterAddr r 0` / `Proofs.scatterAddr r 0`); `val` is NOT hand-bound in `tensors`
and is allocated verbatim by statement `[5]` via `allocs := k19BoundAllocs`. -/
def mkK19Args (r : Rank) (bid tx : Nat) : ScaleArgs where
  rank := r
  numRanks := 2
  cta := prodCta r bid
  grid := [8]
  binders := [`bid]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors :=
    [(`A, .region ⟨⟨.global r, ⟨"A"⟩, 0⟩, Expr.denseAxes [512, 128], .fp16, Bool.false⟩),
     (`B, .region ⟨⟨.global r, ⟨"B"⟩, 0⟩, Expr.denseAxes [128, 256], .fp16, Bool.false⟩),
     (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [2], .nat, Bool.false⟩),
     (`C, .region ⟨⟨.global r, ⟨"C"⟩, 0⟩, Expr.denseAxes [512, 256], .fp16, Bool.false⟩)]
  allocs := k19BoundAllocs
  signalRegion := k19Layout
  support := Ops.supportConservative

/-- Verbatim AST shape theorem: `k19BoundBody` has 20 statements, `[8]` is
verbatim `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`, `[12]` is verbatim
`T.clear(C_local)`, `[0..11]` has 12 statements, `[0..11] ++ [16..19]` has 16 statements, and
`k19BoundAllocs` has 5 allocations. -/
theorem k19_bound_body_shape :
    k19BoundBody.length = 20 ∧
    k19BoundBody[8]? = some (.assign (.unpack [`pid_m_, `pid_n])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])) ∧
    k19BoundBody[12]? = some (.invoke `T.clear [.pos (.ident `C_local)]) ∧
    k19PrefixBody.length = 12 ∧
    k19PrefixPlusSyncBody.length = 16 ∧
    k19BoundAllocs.map Allocation.name = [`A_shared, `B_shared, `C_shared, `C_local, `val] := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-! ## Section 2: Verbatim `[0..11]` Prefix Execution Across All 8 CTAs & Both Ranks -/

private def scalarInt? : Option Expr.Scalar → Option Int
  | some (.integer i) => some i
  | _ => none

/-- Execute a body from `Nested.generatedStart` through
`Nested.walkWithSwizzle2dAndUint32GuardAndStore` with `Ops.threadLibraryAt`. -/
private noncomputable def runWalkSwizzle (a : ScaleArgs) (body : List Statement) :
    Except String (Expr.Frame × List Statement) := do
  let p ← Nested.generatedStart a k19InitState body k19Signals none
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19Plan
  (Nested.walkWithSwizzle2dAndUint32GuardAndStore a.worker k19Layout p lib).run
    (p.frame k19InitState)

/-- Execute a body from `Nested.generatedStart` through frozen
`Nested.walkWithUint32GuardAndStore` (without `Swizzle2dCut`). -/
private noncomputable def runWalkNoSwizzle (a : ScaleArgs) (body : List Statement) :
    Except String (Expr.Frame × List Statement) := do
  let p ← Nested.generatedStart a k19InitState body k19Signals none
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k19Plan
  (Nested.walkWithUint32GuardAndStore a.worker k19Layout p lib).run
    (p.frame k19InitState)

/-- Check that verbatim `[0..11]` finishes (`rest = []`) and derives exact
`local_rank`, `num_pid_m = 4`, `num_pid_n = 2`, `pid_m_`, `pid_n`, `pid_m_offset`, `pid_m`,
`tid`, and `.local` `.nat` `val` matching `Proofs.swizzle2d` and `Proofs.k19TileCoords`. -/
private noncomputable def checkPrefixAt (r : Rank) (bid tx : Nat) : Bool :=
  let a := mkK19Args r bid tx
  match runWalkSwizzle a k19PrefixBody with
  | .error _ => Bool.false
  | .ok (f, rest) =>
    let sw := Proofs.swizzle2d 8 4 2 bid
    let off := (r + 1) * 2
    let coords := Proofs.k19TileCoords 8 4 2 off bid
    let valOk := match f.names.lookup `val with
      | some (.region reg) =>
        decide (reg.base = ⟨.local (prodCta r bid) tx, ⟨"val"⟩, 0⟩) &&
        (reg.dtype == .nat) && !reg.int64
      | _ => Bool.false
    rest.isEmpty &&
    (scalarInt? (f.names.lookup `local_rank) == some (r : Int)) &&
    (scalarInt? (f.names.lookup `num_pid_m) == some 4) &&
    (scalarInt? (f.names.lookup `num_pid_n) == some 2) &&
    (scalarInt? (f.names.lookup `pid_m_) == some (sw.1 : Int)) &&
    (scalarInt? (f.names.lookup `pid_n) == some (sw.2 : Int)) &&
    (scalarInt? (f.names.lookup `pid_m_offset) == some (off : Int)) &&
    (scalarInt? (f.names.lookup `pid_m) == some (coords.1 : Int)) &&
    (scalarInt? (f.names.lookup `tid) == some (tx : Int)) &&
    valOk

/-- Every CTA `bid ∈ {0..7}` on both ranks `r ∈ {0, 1}` executes all 12
contiguous verbatim prefix statements `[0..11]` cleanly with zero hand-supplied `pid_m_`,
deriving exact coordinates agreeing with `Proofs.swizzle2d` and `Proofs.k19TileCoords`. -/
theorem k19_prefix_0_11_all_ctas_both_ranks :
    ([0, 1].all fun r => (List.range 8).all fun bid => checkPrefixAt r bid 0) = Bool.true := by
  rfl'

/-- Non-zero thread witness (`r = 1, bid = 5, tx = 7`) on verbatim `[0..11]`:
verifies exact `tid = 7` and thread-private `.local (prodCta 1 5) 7` `val` allocation. -/
theorem k19_prefix_0_11_nonzero_tid :
    checkPrefixAt 1 5 7 = Bool.true := by
  rfl'

/-- Negative control on verbatim `[0..11]`: without `Swizzle2dCut`,
`Nested.walkWithUint32GuardAndStore` fails on verbatim `[0..11]` at statement `[8]` with
`.error "unsupported scalar expression"`. -/
theorem neg_k19_prefix_0_11_without_swizzle2d :
    (runWalkNoSwizzle (mkK19Args 0 0 0) k19PrefixBody).toOption.isNone = Bool.true ∧
    (match runWalkNoSwizzle (mkK19Args 0 0 0) k19PrefixBody with
      | .error msg => msg
      | .ok _ => "") = "unsupported scalar expression" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## Section 3: Exact First Blocker on Full 20-Statement `k19BoundBody` Advances `[8] → [12]` -/

/-- On the full 20-statement verbatim `k19BoundBody`, adding `Swizzle2dCut`
advances the exact first blocker from `[8]` (`"unsupported scalar expression"`) to `[12]`
(`T.clear(C_local)`, exact `.error Ops.fillPartitionFragmentRefusal`). -/
theorem k19_full_body_first_blocker_advances_to_12 :
    (match runWalkNoSwizzle (mkK19Args 0 0 0) k19BoundBody with
      | .error msg => msg
      | .ok _ => "") = "unsupported scalar expression" ∧
    (match runWalkSwizzle (mkK19Args 0 0 0) k19BoundBody with
      | .error msg => msg
      | .ok _ => "") = Ops.fillPartitionFragmentRefusal := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## Section 4: Contiguous Verbatim `[0..11] ++ [16..19]` Launch Witnesses & `FootprintSound` -/

/-- Single-step helper advancing one emitted event with result `res`. -/
private noncomputable def stepProg (prog : AgentProgram (Except String Cursor))
    (pc : Except String Cursor) (σ : DistState) (res : List (Option MemCell)) :
    Option (Event × AccessValue × Except String Cursor) :=
  match prog.next pc σ with
  | .finish => none
  | .emitGroup m [] k => some (m.event, m.data, k res)
  | .emitGroup _ (_ :: _) _ => none

/-- Two-step runner for the `[0..11] ++ [16..19]` slice: runs `[0..11]` +
`[16..19]` up to `T.atom_add`, supplies `oldVal`, runs Step 2 writeback + verbatim
`T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1` guard + conditional `T.st`, and checks
termination. -/
private noncomputable def runPrefixPlusSync (a : ScaleArgs) (env : Dist.Launch Unit) (oldVal : Nat) :
    Option (Event × MemCell × Option (Event × AccessValue) × Bool) :=
  let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
  let L := Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore k19Plan env k19InitState
    threads k19PrefixPlusSyncBody k19Signals
  let valAddr : Addr := ⟨.local a.cta a.linearThreadIdx, ⟨"val"⟩, 0⟩
  match L.start a.threadAgent with
  | none => none
  | some pc0 =>
    let prog := L.program a.threadAgent
    match stepProg prog pc0 k19InitState [some (.of .nat oldVal)] with
    | none => none
    | some (e1, _, pc1) =>
      match (prog.segment pc1).run k19InitState with
      | none => none
      | some τ1 =>
        match prog.next pc1 k19InitState with
        | .finish => some (e1, τ1.cell valAddr, none, Bool.true)
        | .emitGroup m [] k =>
          let pc2 := k []
          let doneAfter := match prog.next pc2 τ1 with | .finish => Bool.true | _ => Bool.false
          some (e1, τ1.cell valAddr, some (m.event, m.data), doneAfter)
        | .emitGroup _ (_ :: _) _ => none

/-- Concrete launch witness (rank `0`, CTA `bid = 0`, thread `0`, last arriver
`old = 3 = 2 * 2 - 1`) driving verbatim `k19PrefixPlusSyncBody` (`[0..11] ++ [16..19]`, zero
hand-supplied `pid_m_` or `val`, omitting `[12..15]` GEMM compute/C-write, with hand-written
`mkK19Args` and `.nat` signal buffers):
- `[0..11]` derives `pid_m_ = 0, pid_n = 0, pid_m_offset = 2, pid_m = 2, tid = 0`;
- `[16..19]` derives `segment = 1, tiled_m_size = 2`;
- emits exact `(Proofs.prodAddEmit 0 1 0 .release).event`, writes back `val[0] = .of .nat 3`,
  emits exact `Proofs.prodSignalEmit 0 1 0 (.atomic .gpu .release)`, and terminates. -/
theorem k19_prefix_plus_sync_r0_bid0_last_arriver (env : Dist.Launch Unit) :
    runPrefixPlusSync (mkK19Args 0 0 0) env 3 =
      some ((prodAddEmit 0 1 0 .release).event,
        .of .nat 3,
        some ((prodSignalEmit 0 1 0 (.atomic .gpu .release)).event,
          (prodSignalEmit 0 1 0 (.atomic .gpu .release)).data),
        Bool.true) := by
  rfl'

/-- Concrete launch witness (rank `0`, CTA `bid = 0`, thread `0`, non-last
arriver `old = 2 ≠ 3`) driving verbatim `k19PrefixPlusSyncBody` (`[0..11] ++ [16..19]`): emits
exact `(Proofs.prodAddEmit 0 1 0 .release).event`, writes back `val[0] = .of .nat 2`, and
terminates with no `T.st`. -/
theorem k19_prefix_plus_sync_r0_bid0_non_last (env : Dist.Launch Unit) :
    runPrefixPlusSync (mkK19Args 0 0 0) env 2 =
      some ((prodAddEmit 0 1 0 .release).event,
        .of .nat 2,
        none,
        Bool.true) := by
  rfl'

/-- Concrete launch witness (rank `1`, CTA `bid = 5`, thread `0`, last arriver
`old = 3`) driving verbatim `k19PrefixPlusSyncBody` (`[0..11] ++ [16..19]`):
- `[0..11]` derives `pid_m_ = 1, pid_n = 1, pid_m_offset = 4, pid_m = 1, tid = 0`;
- `[16..19]` derives `segment = 0, tiled_m_size = 2`;
- emits exact `(Proofs.prodAddEmit 1 0 5 .release).event`, writes back `val[0] = .of .nat 3`,
  emits exact `Proofs.prodSignalEmit 1 0 5 (.atomic .gpu .release)`, and terminates. -/
theorem k19_prefix_plus_sync_r1_bid5_last_arriver (env : Dist.Launch Unit) :
    runPrefixPlusSync (mkK19Args 1 5 0) env 3 =
      some ((prodAddEmit 1 0 5 .release).event,
        .of .nat 3,
        some ((prodSignalEmit 1 0 5 (.atomic .gpu .release)).event,
          (prodSignalEmit 1 0 5 (.atomic .gpu .release)).data),
        Bool.true) := by
  rfl'

/-- Non-zero thread witness (`r = 0, bid = 0, tx = 1`) on verbatim
`k19PrefixPlusSyncBody` (`[0..11] ++ [16..19]`): `segment_start = 1, segment_end = 1, segment = 2`,
so `if segment <= segment_end:` takes the false branch, the segment succeeds with unchanged memory,
and `next` is `.finish` (zero distributed events emitted). -/
theorem k19_prefix_plus_sync_r0_bid0_tid1_silent (env : Dist.Launch Unit) :
    let a := mkK19Args 0 0 1
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    let L := Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore k19Plan env k19InitState
      threads k19PrefixPlusSyncBody k19Signals
    ((L.start a.threadAgent).bind fun pc0 =>
      ((L.program a.threadAgent).segment pc0).run k19InitState |>.map fun _ =>
        match (L.program a.threadAgent).next pc0 k19InitState with
        | .finish => Bool.true
        | _ => Bool.false) = some Bool.true := by
  rfl'

/-- Closed `FootprintSound` (zero open `Expr.Scoped` premise) at the start cursor
of `Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore` on verbatim `k19PrefixPlusSyncBody`
(`r = 0, bid = 0, tx = 0`, hand-written `mkK19Args`). -/
theorem k19_prefix_plus_sync_footprintSound (env : Dist.Launch Unit) :
    let a := mkK19Args 0 0 0
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    let L := Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore k19Plan env k19InitState
      threads k19PrefixPlusSyncBody k19Signals
    ∃ pc0, L.start a.threadAgent = some pc0 ∧
      ((L.program a.threadAgent).segment pc0).FootprintSound := by
  intro a threads L
  have hstart : L.start a.threadAgent =
      some (Nested.generatedStart a k19InitState k19PrefixPlusSyncBody k19Signals none) := by
    rfl'
  refine ⟨_, hstart, ?_⟩
  refine Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore_footprints a.threadAgent _ ?_
  intro a' p hth hp
  have ha : a' = a := by
    simp only [threads, ↓reduceIte, Option.some.injEq] at hth
    exact hth.symm
  subst ha
  have hregs : (Nested.generatedStart a k19InitState k19PrefixPlusSyncBody k19Signals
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

/-! ## Section 5: Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_bound_body_shape
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_0_11_all_ctas_both_ranks
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_0_11_nonzero_tid
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.neg_k19_prefix_0_11_without_swizzle2d
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_full_body_first_blocker_advances_to_12
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_r0_bid0_last_arriver
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_r0_bid0_non_last
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_r1_bid5_last_arriver
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_r0_bid0_tid1_silent
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_footprintSound

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_bound_body_shape:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_bound_body_shape
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_0_11_all_ctas_both_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_0_11_all_ctas_both_ranks
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_full_body_first_blocker_advances_to_12:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_full_body_first_blocker_advances_to_12
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_r0_bid0_last_arriver:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_r0_bid0_last_arriver
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink.k19_prefix_plus_sync_footprintSound

end VeriTile.Bench.TileScaleK19GemmRS.SwizzlePrefixLink
