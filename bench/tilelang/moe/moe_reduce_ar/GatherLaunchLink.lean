import VeriTile.TileLang.Scale.CastRewrite
import VeriTile.TileLang.Scale.WalkFacts
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.moe.moe_reduce_rs.References.D4Gather
import bench.tilelang.moe.moe_reduce_ar.References.D5Gather
import bench.tilelang.moe.moe_reduce_ar.GeneratedGatherCast
import bench.tilelang.moe.moe_reduce_ar.QuotationLink
import bench.tilelang.moe.moe_reduce_rs_proof.QuotationLink
import bench.tilelang.moe.moe_reduce_rs.Contract

/-! D4 (`moe_reduce_rs`) / D5 (`moe_reduce_ar`) verbatim full-program refusal analysis and
per-event agreement with the D4/D5 S4 producer emits (follow-up to `#3138`
`GeneratedGatherCast.lean`, `#2596`).

This module studies the verbatim `#2582` `D4Gather.program` and `D5Gather.program` quotations and
their `if tx == 0:` synchronization tails under `CastRewrite.rewrittenLaunchAtWithCast` (and
`Nested.rewrittenLaunchAt`), and proves per-event and payload agreement between one thread's three
emitted producer events (plus the `QuotationLink.lowerBlockBarrierCall` barrier lowering) and the
corresponding emits in `MoeReduceAR.Proof.tsLaunch`, `MoeReduceRS.Proof.tsLaunch`, and
`MoeReduceRS.Contract.twoProdLaunch`. No simulation or refinement between the generated launch and
`tsLaunch` / `twoProdLaunch` is proved.

### Explicit inventory of hand-written parts and scope limits

The positive traces and per-event agreement theorems run on a reassembled body (`d4IndexAndSyncTail`
/ `d5IndexAndSyncTail`, verbatim statements `0..6` and `16..18`) with the following hand-written
parts:
- the `SyncCut.declareThreads 128` launch-fact prelude (a harness requirement of `SyncCut`, not a
  launch boundary);
- `qualifyAtomAddDeepL`, qualifying projected `atom_add` as `T.atom_add`;
- `syncTailArgs ... true`, the `int32` counting-view retype of `gemm_counter` (verbatim `"uint32"`
  retyped to `.int` and added to `signalRegion`), on which `d4d5_syncTail_tx0_last_arriver_trace`
  and all three Section 4 per-event agreement theorems depend (every one of them fails on verbatim
  `"uint32"`);
- hand-supplied atomic return values via `stepCont [some old]` (not from an interleaved multi-actor
  run);
- Section 1's original statement-12 refusals are instantiated at actor `(0, 0, 0)` in state
  `σ2WithExpertIdx`, and Section 1b generalizes them across all `2 * 2 * 128 = 512` stated-grid
  actors `(r, pid, tx)` (`r, pid : Fin 2`, `tx : Fin 128`), all non-grid actors `actor : Agent`,
  and all states `σ, τ : DistState`.

`SyncCut` notes that kernel memory-order theorems built on it must declare A5 (a); A5 (a) is not
needed here because these theorems state only the emitted events and make no memory-order claim
(all `#print_trust_assumptions` print `none`).

## Summary of proved results

1. **Exact diagnosis & fail-closed refusals on full verbatim `D4Gather.program` and
   `D5Gather.program` (`M = 128, N = 64, K = 32, E = 2, N_CHUNKS = 1`, yielding
   `num_block_m = 2, num_block_n = 1, group_size_n = 1, total_blocks = 2, tiles_per_group = 2`):**
   - `Program.bind concreteBindings >>= Program.threadBody` succeeds on both `D4Gather.program` and
     `D5Gather.program`, producing all 4 allocations (`A_shared`, `B_shared`, `C_local`, `C_shared`)
     and all 19 specialized kernel statements (`d4_d5_bind_threadBody_ok`).
   - `Nested.launchBody []`, `ThreadReturn.uniformCheck`, and `CastRewrite.rewrittenLaunchAtWithCast`
     start (`L.start`) succeed on the full 19-statement `CastRewrite.rewriteCastL` bodies for actor
     `(0, 0, 0)` (`d4_d5_full_launch_start_ok`).
   - Statements `0..11` (all 7 verbatim group/tile index-arithmetic statements including
     `T.ceildiv` and `T.min`, all 4 buffer allocations, and `expert_id = expert_index[pid_m]`)
     execute cleanly under `Ops.threadLibraryAt` (`d4_d5_full_prefix12_executes`).
   - **Exact first refusal of full verbatim `D4Gather.program` and `D5Gather.program` under
     `CastRewrite.rewrittenLaunchAtWithCast` (and `Nested.rewrittenLaunchAt`):**
     - Section 1 proves the single-actor `(0, 0, 0)` instance in state `σ2WithExpertIdx`: statement
       12 (`T.clear(C_local)`) fails closed on the first segment (`run σ2WithExpertIdx = none`)
       with exact error `Ops.fillPartitionFragmentRefusal` (`d4_full_rewrittenLaunchAtWithCast_refusal`,
       `d5_full_rewrittenLaunchAtWithCast_refusal`, `d4_d5_full_raw_rewrittenLaunchAt_refusal`).
     - Section 1b generalizes these refusals to the full stated-grid participant map
       `fullGatherThreads` (`r : Fin 2`, `pid : Fin 2`, `tx : Fin 128`, all 512 grid threads) and
       to every `actor : Agent` and every `σ, τ : DistState`:
       - Every stated-grid actor `(r, pid, tx)` starts cleanly when `σ.numRanks = 2`
         (`d4_d5_full_launch_start_ok_all_grid`), executes statements `0..11` when
         `expert_index[pid]` on rank `r` holds an `int32` cell
         (`d4_d5_full_prefix12_executes_all_grid`), and then hits exact
         `Ops.fillPartitionFragmentRefusal` at statement 12 (`T.clear(C_local)`) with
         `segment.run τ = none` under both `CastRewrite.rewrittenLaunchAtWithCast` and
         `Nested.rewrittenLaunchAt` (`d4_full_rewrittenLaunchAtWithCast_refusal_all_grid`,
         `d5_full_rewrittenLaunchAtWithCast_refusal_all_grid`,
         `d4_d5_full_raw_rewrittenLaunchAt_refusal_all_grid`).
       - For arbitrary `actor : Agent` and arbitrary `σ, τ : DistState` (no assumptions on `σ` or
         `τ`), every actor is refused: non-grid actors have `L.start actor = none` and
         `segment.run τ = none` for every `pc`, while every grid actor fails closed either at
         startup (`σ.numRanks ≠ 2`, `"ScaleArgs.numRanks differs from DistState.numRanks"`), at
         statement 11 (`"buffer cell is not an integer"`), or at statement 12
         (`Ops.fillPartitionFragmentRefusal`) (`d4_d5_full_rewrittenLaunchAtWithCast_refusal_all_actors_all_states`,
         `d4_d5_full_raw_rewrittenLaunchAt_refusal_all_actors_all_states`), and consequently no
         `Dist.step` is enabled from `L.initial σ` for any `c : Choice`
         (`d4_d5_full_no_step_all_actors_all_states`).
   - **Subsequent compute-pipeline refusals (on reassembled prefixes):** inside statement 13
     (`for ko in T.Pipelined(...)`), global-to-shared `T.copy(B[...], B_shared)` fails closed with
     `Ops.threadCopyRefusal` (`d4_d5_pipelined_copyB_refusal`, generalized across all 512 grid
     actors and in-bounds `expert_index[pid] ∈ {0, 1}` in
     `d4_d5_pipelined_copyB_refusal_all_grid`); statement 14 fragment-to-shared
     `T.copy(C_local, C_shared)` likewise fails closed with `Ops.threadCopyRefusal`
     (`d4_d5_epilogue_copyC_refusal`, generalized across all 512 grid actors and any `int32`
     `expert_index[pid]` in `d4_d5_epilogue_copyC_refusal_all_grid`).
   - **`SyncCut` launch-fact prelude requirement:** statement 16 (`T.sync_threads()`) requires the
     block thread count prelude `SyncCut.declareThreads 128` that every launch in this model
     prepends (`d4_d5_sync_threads_needs_declareThreads`); this is a `SyncCut` harness prelude, not
     a point where the launch cannot run. Unqualified `atom_add` and `.nat` (`"uint32"`)
     counter-reset `T.st` refusals remain proved in
     `GeneratedGatherCast.neg_raw_unqualified_atom_add_boundary` and
     `GeneratedGatherCast.d4_counter_reset_nat_boundary`.

2. **Section 2 restatement of `#3138`'s D5 launch theorems for `d4LaunchBody` via
   `d4LaunchBody = d5LaunchBody` (`rfl`):**
   - Restates `#3138`'s D5 `CastRewrite.rewrittenLaunchAtWithCast` theorems for
     `GeneratedGatherCast.d4LaunchBody` (`d4_d5_launchBody_eq`,
     `d4_last_arriver_rewrittenLaunchAtWithCast`, `d4_non_last_arriver_rewrittenLaunchAtWithCast`,
     `d4_full_three_step_int32_counter_launch`, `d4_rewrittenLaunchAtWithCast_footprintSound`,
     `d4_rewrittenLaunchAtWithCast_frame`).

3. **Per-actor traces from `σ2` on the reassembled verbatim index-math (`0..6`) + sync tail
   (`16..18`) under `CastRewrite.rewrittenLaunchAtWithCast`:**
   - Extracts statements `0..6` (verbatim group/tile index math deriving `group_id = 0` and
     `tiles_per_group = 2` directly from `D4Gather.program.bind` / `D5Gather.program.bind`) and
     statements `16..18` (`T.sync_threads()`, `tx = T.get_thread_binding(0)`, `if tx == 0: ...`),
     omitting compute-pipeline statements `7..15` proved refused above and applying the hand-written
     parts listed above (`SyncCut.declareThreads 128`, `qualifyAtomAddDeepL`, and for the
     last-arriver trace `syncTailArgs ... true` with hand-supplied `stepCont [some old]`).
   - Traces individual actors from `σ2` across `r : Fin 2`, `s : Fin 2` (`grid = [2]`), and only
     `tx ∈ {0, 1}` (even though `gatherThreads` maps all 128 threads):
     - `tx = 0`, last arriver (`old = 1 = tiles_per_group - 1`, hand-supplied `stepCont [some 1]`,
       counting-view `int32` counter via `syncTailArgs ... true` — fails on verbatim `"uint32"`):
       6-step per-actor trace (`T.sync_threads` arrive, `T.sync_threads` return, `T.atom_add`,
       `T.st(gemm_done_flag, 1)`, `T.st(gemm_counter, 0)`, `.finish`).
     - `tx = 0`, first arriver (`old = 0`, hand-supplied `stepCont [some 0]`, verbatim `"uint32"`
       counter): 4-step per-actor trace ending at `.finish` with no flag/reset store emitted.
     - `tx = 1`, non-leader thread (verbatim `"uint32"` counter): 3-step per-actor trace
       (`T.sync_threads` arrive, `T.sync_threads` return, `.finish`) skipping `if tx == 0:`.
     - Concrete `FootprintSound` across all actors (`d4d5_syncTail_footprintSound`).

4. **Per-event and payload agreement of one thread's three producer events, plus barrier-lowering
   agreement, with `tsLaunch` / `twoProdLaunch` (no simulation or refinement proved):**
   - All three theorems run the generated launch on `syncTailArgs ... true` (the `int32`
     counting-view retype of `gemm_counter`, failing on verbatim `"uint32"`) at hand-supplied
     `old = 1`, and restate the landed `quotedLaunch?_eq_tsLaunch` in conjunct 1:
     - `d5_castLaunch_matches_tsLaunch_and_quotedLaunch`: for every `r s : Fin 2`, per-event and
       payload agreement of one thread's three producer events (`T.atom_add`, flag store, reset
       store) at `old = 1` with `D5.tsLaunch`'s `prodRmwEmit` / `prodFlagEmit` / `prodResetEmit`,
       plus agreement of `D5.QuotationLink.lowerBlockBarrierCall` with the two `SyncCut.half`
       events (conjunct 1 restates landed `quotedLaunch?_eq_tsLaunch`; the `old = 0` conjunct is a
       fact about `D5.prodAfterRmw` alone, while the generated `old = 0` trace lives separately in
       `d4d5_syncTail_tx0_first_arriver_trace`).
     - `d4_castLaunch_matches_tsLaunch_and_quotedLaunch`: parallel per-event, payload, and barrier
       lowering agreement with `D4.tsLaunch` / `D4.QuotationLink` (same `syncTailArgs ... true`,
       `old = 1`, and `quotedLaunch?_eq_tsLaunch` scope).
     - `d4_castLaunch_matches_twoProdLaunch`: rank-0 per-event and payload agreement at `old = 1`
       with `MoeReduceRS.Contract.twoProdLaunch`'s `.pStore` and `.pLastPublish` emits.
   - Granularity disclosure: `CastRewrite.rewrittenLaunchAtWithCast` executes per-thread agents
     `.thread ⟨r.val, [s.val]⟩ 0 tx`, whereas D4/D5 `tsLaunch` and `twoProdLaunch` model
     CTA-collapsed actors `.cta ⟨r.val, [0, s.val]⟩` (and `.cta ⟨0, [10 + s.val]⟩`), abstracting
     intra-CTA `T.sync_threads()` and compute-pipeline segments `7..15` (A14 / DL-31).

Complete proofs audited with `#axiomsClean` and `#print_trust_assumptions` = `none`. -/

namespace VeriTile.Bench.TileScale.MoeReduceAR.GatherLaunchLink

open Lean VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale
open VeriTile.Bench.References
open VeriTile.Bench.TileScale.MoeReduceAR.GeneratedGatherCast

/-! ## 1. Verbatim Full-Program Specialization, Pipeline Diagnosis, and Exact Refusals -/

/-- Concrete geometry specialization for `D4Gather.program` and `D5Gather.program`
matching the 2-producer-CTA-per-rank (`tiles_per_group = 2`) D4/D5 S4 proofs
(`M = 128, N = 64, K = 32, E = 2, N_CHUNKS = 1`, with default `BLOCK_M = 64, BLOCK_N = 64,
BLOCK_K = 32, dtype = "bfloat16", accum_dtype = "float32", threads = 128`). -/
def concreteBindings : Bindings :=
  [(`M, .integer 128), (`N, .integer 64), (`K, .integer 32), (`E, .integer 2),
   (`N_CHUNKS, .integer 1)]

/-- Specialized `ThreadBody` of verbatim `D4Gather.program` at `concreteBindings`. -/
def d4BoundThreadBody : Except String Scale.ThreadBody :=
  D4Gather.program.bind concreteBindings >>= Program.threadBody

/-- Specialized `ThreadBody` of verbatim `D5Gather.program` at `concreteBindings`. -/
def d5BoundThreadBody : Except String Scale.ThreadBody :=
  D5Gather.program.bind concreteBindings >>= Program.threadBody

/-- Full 19-statement kernel body of bound `D4Gather.program`. -/
def d4FullCode : List Statement :=
  match d4BoundThreadBody with
  | .ok b => b.code
  | .error _ => []

/-- Full 19-statement kernel body of bound `D5Gather.program`. -/
def d5FullCode : List Statement :=
  match d5BoundThreadBody with
  | .ok b => b.code
  | .error _ => []

/-- Allocations extracted by `Program.threadBody` from bound `D4Gather.program`. -/
def d4FullAllocs : List Allocation :=
  match d4BoundThreadBody with
  | .ok b => b.allocs
  | .error _ => []

/-- Allocations extracted by `Program.threadBody` from bound `D5Gather.program`. -/
def d5FullAllocs : List Allocation :=
  match d5BoundThreadBody with
  | .ok b => b.allocs
  | .error _ => []

/-- Expected 4 concrete allocations of bound `D4Gather.program` / `D5Gather.program`. -/
def expectedGatherAllocs : List Allocation :=
  [{ name := `A_shared,
     form := .shared (.tuple [.integer 64, .integer 32]) (.string "bfloat16") },
   { name := `B_shared,
     form := .shared (.tuple [.integer 32, .integer 64]) (.string "bfloat16") },
   { name := `C_local,
     form := .fragment (.tuple [.integer 64, .integer 64]) (.string "float32") },
   { name := `C_shared,
     form := .shared (.tuple [.integer 64, .integer 64]) (.string "bfloat16") }]

/-- Both verbatim `D4Gather.program` and `D5Gather.program` specialize cleanly
through `Program.bind concreteBindings >>= Program.threadBody`, yielding the exact 4 allocations
and 19 kernel statements, with statement 12 = `T.clear(C_local)` and statement 14 =
`T.copy(C_local, C_shared)`. -/
theorem d4_d5_bind_threadBody_ok :
    d4BoundThreadBody.isOk = Bool.true ∧
    d5BoundThreadBody.isOk = Bool.true ∧
    d4FullAllocs = expectedGatherAllocs ∧
    d5FullAllocs = expectedGatherAllocs ∧
    d4FullCode.length = 19 ∧
    d5FullCode.length = 19 ∧
    d4FullCode[12]? = some (.invoke `T.clear [.pos (.ident `C_local)]) ∧
    d5FullCode[12]? = some (.invoke `T.clear [.pos (.ident `C_local)]) ∧
    d4FullCode[14]? = some (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) ∧
    d5FullCode[14]? = some (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

private def mkGlobalBuf (r : Nat) (name : String) (shape : List Nat) (dt : TileDType) :
    Expr.Scalar :=
  .region { base := ⟨.global r, ⟨name⟩, 0⟩, axes := Expr.denseAxes shape, dtype := dt,
            int64 := Bool.false }

/-- Full-kernel `ScaleArgs` matching all 7 tensor parameters and all 4 allocations of bound
`D4Gather.program` / `D5Gather.program` (`grid = [2]`, `threads = [128, 1, 1]`). -/
def fullGatherArgs (r pid tx : Nat) : ScaleArgs :=
  { rank := r
    numRanks := 2
    cta := ⟨r, [pid]⟩
    grid := [2]
    binders := [`pid]
    threads := [128, 1, 1]
    threadCoord := [tx, 0, 0]
    signalRegion := fun p =>
      if p = ⟨.global r, ⟨"gemm_done_flag"⟩, 0⟩ then some .int32 else none
    tensors := [
      (`A, mkGlobalBuf r "A" [128, 32] .bf16),
      (`B, mkGlobalBuf r "B" [2, 32, 64] .bf16),
      (`C, mkGlobalBuf r "C" [128, 64] .bf16),
      (`gather_index, mkGlobalBuf r "gather_index" [128] .int),
      (`expert_index, mkGlobalBuf r "expert_index" [2] .int),
      (`gemm_counter, mkGlobalBuf r "gemm_counter" [1] .nat),
      (`gemm_done_flag, mkGlobalBuf r "gemm_done_flag" [1] .int)
    ]
    allocs := expectedGatherAllocs
    support := Ops.supportConservative }

#guard (fullGatherArgs 0 0 0).valid
#guard (fullGatherArgs 0 1 0).valid

/-- 2-rank baseline `DistState` with `expert_index[0..1]` initialized to signed `int32` zeros. -/
def σ2 : DistState :=
  { DistState.single default with numRanks := 2 }

def σ2WithExpertIdx : DistState :=
  (σ2.putCell ⟨.global 0, ⟨"expert_index"⟩, 0⟩ (.of .int 0)).putCell
    ⟨.global 0, ⟨"expert_index"⟩, 1⟩ (.of .int 1)

def gatherSignals : List Name := [`gemm_counter, `gemm_done_flag]

private def singleThread (a : ScaleArgs) : Agent → Option ScaleArgs :=
  fun actor => if actor = a.threadAgent then some a else none

private theorem d4Full_launchBody :
    Nested.launchBody [] (CastRewrite.rewriteCastL d4FullCode) =
      .ok (none, CastRewrite.rewriteCastL d4FullCode) := by
  rfl'

private theorem d5Full_launchBody :
    Nested.launchBody [] (CastRewrite.rewriteCastL d5FullCode) =
      .ok (none, CastRewrite.rewriteCastL d5FullCode) := by
  rfl'

private theorem d4Full_uniform :
    ThreadReturn.uniformCheck (CastRewrite.rewriteCastL d4FullCode) = .ok () := by
  decide +kernel

private theorem d5Full_uniform :
    ThreadReturn.uniformCheck (CastRewrite.rewriteCastL d5FullCode) = .ok () := by
  decide +kernel

/-- Both full 19-statement `CastRewrite`-rewritten bodies of `D4Gather.program`
and `D5Gather.program` pass `Nested.launchBody []` and `ThreadReturn.uniformCheck`, and start
cleanly (`L.start = some (.ok p0)`) under `CastRewrite.rewrittenLaunchAtWithCast` with 19
remaining statements and a 16-statement local prefix before `T.sync_threads()`. -/
theorem d4_d5_full_launch_start_ok (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := fullGatherArgs 0 0 0
    let L4 := CastRewrite.rewrittenLaunchAtWithCast plan env σ2WithExpertIdx
      (singleThread a) [] d4FullCode gatherSignals
    let L5 := CastRewrite.rewrittenLaunchAtWithCast plan env σ2WithExpertIdx
      (singleThread a) [] d5FullCode gatherSignals
    (match L4.start a.threadAgent with
     | some (.ok p) => some (p.todo.length, p.code.length)
     | _ => none) = some (19, 16) ∧
    (match L5.start a.threadAgent with
     | some (.ok p) => some (p.todo.length, p.code.length)
     | _ => none) = some (19, 16) := by
  have hs4 := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    d4Full_launchBody (by simp [singleThread]) d4Full_uniform
  have hs5 := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    d5Full_launchBody (by simp [singleThread]) d5Full_uniform
  refine ⟨?_, ?_⟩
  · dsimp only; rw [hs4]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hs5]; dsimp only [Nested.entry]; rfl'

/-- Statements `0..11` of full verbatim bound `D4Gather.program` and
`D5Gather.program` — all 7 group/tile index-arithmetic statements (`T.ceildiv`, `T.min`), all 4
buffer allocations (`A_shared`, `B_shared`, `C_local`, `C_shared`), and `expert_id =
expert_index[pid_m]` — execute cleanly under `Ops.threadLibraryAt`, producing `group_id = 0`,
`tiles_per_group = 2`, `pid_m = 0`, `pid_n = 0`, `expert_id = 0`. -/
theorem d4_d5_full_prefix12_executes (plan : Ops.FillPlan) :
    let a := fullGatherArgs 0 0 0
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let run12 (code : List Statement) :=
      match a.initialCursor σ2WithExpertIdx (code.take 12) gatherSignals with
      | .ok p =>
        match (p.effect a.worker lib).run (p.frame σ2WithExpertIdx) with
        | .ok f =>
          some (f.names.lookup `group_id, f.names.lookup `tiles_per_group,
            f.names.lookup `pid_m, f.names.lookup `pid_n, f.names.lookup `expert_id)
        | .error _ => none
      | .error _ => none
    run12 d4FullCode =
      some (some (.integer 0), some (.integer 2), some (.integer 0),
        some (.integer 0), some (.integer 0)) ∧
    run12 d5FullCode =
      some (some (.integer 0), some (.integer 2), some (.integer 0),
        some (.integer 0), some (.integer 0)) := by
  refine ⟨by rfl', by rfl'⟩

/-- **Exact refusal #1 on full verbatim `D4Gather.program` through
`CastRewrite.rewrittenLaunchAtWithCast`** (proved for actor `(0, 0, 0)`: rank 0, CTA `pid = 0`,
`tx = 0`, single-thread map, in state `σ2WithExpertIdx`): after statements `0..11` succeed,
statement 12 (`T.clear(C_local)`) hits `Ops.fillPartitionFragmentRefusal` in `Ops.threadLibraryAt`,
so the launch's first segment fails closed (`run σ2WithExpertIdx = none`). -/
theorem d4_full_rewrittenLaunchAtWithCast_refusal (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := fullGatherArgs 0 0 0
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2WithExpertIdx
      (singleThread a) [] d4FullCode gatherSignals
    let pc0 := Nested.generatedStart a σ2WithExpertIdx (CastRewrite.rewriteCastL d4FullCode)
      gatherSignals
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    L.start a.threadAgent = some pc0 ∧
    (match pc0 with
     | .ok p => (p.effect a.worker lib).run (p.frame σ2WithExpertIdx)
     | .error e => .error e) = .error Ops.fillPartitionFragmentRefusal ∧
    ((L.program a.threadAgent).segment pc0).run σ2WithExpertIdx = none := by
  have hs := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    d4Full_launchBody (by simp [singleThread]) d4Full_uniform
  have hp := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    d4Full_launchBody (by simp [singleThread])
  refine ⟨hs, by rfl', ?_⟩
  dsimp only
  rw [hp]
  dsimp only [Nested.entry]
  rfl'

/-- **Exact refusal #1 on full verbatim `D5Gather.program` through
`CastRewrite.rewrittenLaunchAtWithCast`** (proved for actor `(0, 0, 0)`: rank 0, CTA `pid = 0`,
`tx = 0`, single-thread map, in state `σ2WithExpertIdx`): after statements `0..11` succeed,
statement 12 (`T.clear(C_local)`) hits `Ops.fillPartitionFragmentRefusal` in `Ops.threadLibraryAt`,
so the launch's first segment fails closed (`run σ2WithExpertIdx = none`). -/
theorem d5_full_rewrittenLaunchAtWithCast_refusal (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := fullGatherArgs 0 0 0
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2WithExpertIdx
      (singleThread a) [] d5FullCode gatherSignals
    let pc0 := Nested.generatedStart a σ2WithExpertIdx (CastRewrite.rewriteCastL d5FullCode)
      gatherSignals
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    L.start a.threadAgent = some pc0 ∧
    (match pc0 with
     | .ok p => (p.effect a.worker lib).run (p.frame σ2WithExpertIdx)
     | .error e => .error e) = .error Ops.fillPartitionFragmentRefusal ∧
    ((L.program a.threadAgent).segment pc0).run σ2WithExpertIdx = none := by
  have hs := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    d5Full_launchBody (by simp [singleThread]) d5Full_uniform
  have hp := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    d5Full_launchBody (by simp [singleThread])
  refine ⟨hs, by rfl', ?_⟩
  dsimp only
  rw [hp]
  dsimp only [Nested.entry]
  rfl'

/-- Same first refusal (`Ops.fillPartitionFragmentRefusal` at statement 12 `T.clear(C_local)`) under
raw `Nested.rewrittenLaunchAt` for actor `(0, 0, 0)` (rank 0, CTA `pid = 0`, `tx = 0`, single-thread
map, in state `σ2WithExpertIdx`), before reaching the statement-18 `T.cast` guard. -/
theorem d4_d5_full_raw_rewrittenLaunchAt_refusal (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := fullGatherArgs 0 0 0
    let L4 := Nested.rewrittenLaunchAt plan env σ2WithExpertIdx
      (singleThread a) [] d4FullCode gatherSignals
    let L5 := Nested.rewrittenLaunchAt plan env σ2WithExpertIdx
      (singleThread a) [] d5FullCode gatherSignals
    let pc4 := Nested.generatedStart a σ2WithExpertIdx d4FullCode gatherSignals
    let pc5 := Nested.generatedStart a σ2WithExpertIdx d5FullCode gatherSignals
    ((L4.program a.threadAgent).segment pc4).run σ2WithExpertIdx = none ∧
    ((L5.program a.threadAgent).segment pc5).run σ2WithExpertIdx = none := by
  have hb4 : Nested.launchBody [] d4FullCode = .ok (none, d4FullCode) := by rfl'
  have hb5 : Nested.launchBody [] d5FullCode = .ok (none, d5FullCode) := by rfl'
  have hp4 := Nested.rewrittenLaunchAt_program (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    hb4 (by simp [singleThread])
  have hp5 := Nested.rewrittenLaunchAt_program (plan := plan) (env := env) (σ := σ2WithExpertIdx)
    (threads := singleThread (fullGatherArgs 0 0 0)) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs 0 0 0)
    hb5 (by simp [singleThread])
  refine ⟨?_, ?_⟩
  · dsimp only; rw [hp4]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hp5]; dsimp only [Nested.entry]; rfl'

private def pipelinedCopyBStmt (code : List Statement) : Option Statement :=
  match code[13]? with
  | some (Statement.loop _ _ _ body) => body[1]?
  | _ => none

/-- **Exact refusal #2 (statement 13 `T.Pipelined` global-to-shared `T.copy`):**
even after statements `0..11` succeed and `ko = 0`, the verbatim `T.copy(B[expert_id, ...],
B_shared)` inside `D4Gather.program` and `D5Gather.program`'s `T.Pipelined` loop fails closed in
`Ops.threadLibraryAt` with `Ops.threadCopyRefusal`. -/
theorem d4_d5_pipelined_copyB_refusal (plan : Ops.FillPlan) :
    let a := fullGatherArgs 0 0 0
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let runCopyB (code : List Statement) : Except String Expr.Frame :=
      match pipelinedCopyBStmt code with
      | none => Except.error "missing copyB"
      | some sCopy =>
        match a.initialCursor σ2WithExpertIdx
          (code.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy]) gatherSignals with
        | .ok p => (p.effect a.worker lib).run (p.frame σ2WithExpertIdx)
        | .error e => Except.error e
    (match runCopyB d4FullCode with | .error e => some e | .ok _ => none) =
      some Ops.threadCopyRefusal ∧
    (match runCopyB d5FullCode with | .error e => some e | .ok _ => none) =
      some Ops.threadCopyRefusal := by
  refine ⟨by rfl', by rfl'⟩

/-- **Exact refusal #3 (statement 14 fragment-to-shared `T.copy(C_local,
C_shared)`):** even if statements `12..13` were skipped, verbatim statement 14 of `D4Gather.program`
and `D5Gather.program` fails closed in `Ops.threadLibraryAt` with `Ops.threadCopyRefusal`. -/
theorem d4_d5_epilogue_copyC_refusal (plan : Ops.FillPlan) :
    let a := fullGatherArgs 0 0 0
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let runCopyC (code : List Statement) : Except String Expr.Frame :=
      match code[14]? with
      | none => Except.error "missing copyC"
      | some sCopy =>
        match a.initialCursor σ2WithExpertIdx (code.take 12 ++ [sCopy]) gatherSignals with
        | .ok p => (p.effect a.worker lib).run (p.frame σ2WithExpertIdx)
        | .error e => Except.error e
    (match runCopyC d4FullCode with | .error e => some e | .ok _ => none) =
      some Ops.threadCopyRefusal ∧
    (match runCopyC d5FullCode with | .error e => some e | .ok _ => none) =
      some Ops.threadCopyRefusal := by
  refine ⟨by rfl', by rfl'⟩

/-- **`SyncCut` launch-fact prelude requirement (statement 16 `T.sync_threads()` without
`SyncCut.declareThreads`):** running the reassembled verbatim index-math prefix (`0..6`) followed
directly by verbatim `T.sync_threads()` (`16..18`) without prepending `SyncCut.declareThreads`
returns `"sync_threads needs the block thread count"` in frozen `Cursor.cutAfter`. This records the
`SyncCut` launch-fact prelude that every launch in this model prepends, not a point where the launch
cannot run. -/
theorem d4_d5_sync_threads_needs_declareThreads :
    let a := fullGatherArgs 0 0 0
    let check (code : List Statement) :=
      match a.initialCursor σ2 (code.take 7 ++ code.drop 16) gatherSignals with
      | .ok p =>
        match p.after a.worker σ2 with
        | .ok f =>
          match p.cutAfter a.worker a.signalRegion f with
          | .error e => some e
          | .ok _ => none
        | .error e => some ("after:" ++ e)
      | .error e => some ("init:" ++ e)
    check d4FullCode = some "sync_threads needs the block thread count" ∧
    check d5FullCode = some "sync_threads needs the block thread count" := by
  refine ⟨by rfl', by rfl'⟩

/-! ## 1b. Full-Grid and Universal-Actor Generalization of Full-Program Refusals -/

/-- Multi-rank (`r : Fin 2`), multi-CTA (`pid : Fin 2`, `grid = [2]`), multi-thread
(`tx < 128`, `threads = [128, 1, 1]`) participant map covering all `2 * 2 * 128 = 512` threads
in the stated grid of full verbatim `D4Gather.program` and `D5Gather.program` at
`concreteBindings`. -/
def fullGatherThreads : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ w t =>
    if r < 2 then
      if pid < 2 then
        if t < 128 then
          if w == t / 32 then some (fullGatherArgs r pid t) else none
        else none
      else none
    else none
  | _ => none

/-- Every actor `(r, pid, tx)` in the stated grid (`r, pid : Fin 2`, `tx : Fin 128`) has valid
`fullGatherArgs`. -/
theorem fullGatherArgs_valid (r pid : Fin 2) (tx : Fin 128) :
    (fullGatherArgs r.val pid.val tx.val).valid = Bool.true := by
  have hr : r.val < 2 := r.isLt
  have hp : pid.val < 2 := pid.isLt
  have ht : tx.val < 128 := tx.isLt
  have hnodup : ([`A, `B, `C, `gather_index, `expert_index, `gemm_counter, `gemm_done_flag, `pid] :
      List Name).Nodup := by decide
  have halloc : expectedGatherAllocs.all (fun al => isStorageIdentName al.name) = Bool.true := by
    decide
  simp [ScaleArgs.valid, fullGatherArgs, Expr.inBounds, ScaleArgs.isRegionEntry,
    isLoweringName, int32Limit, mkGlobalBuf, hr, hp, ht, hnodup, halloc]

/-- Every stated-grid actor `(r, pid, tx)` resolves to `fullGatherArgs r.val pid.val tx.val` in
`fullGatherThreads`. -/
theorem fullGatherThreads_lookup (r pid : Fin 2) (tx : Fin 128) :
    fullGatherThreads (fullGatherArgs r.val pid.val tx.val).threadAgent =
      some (fullGatherArgs r.val pid.val tx.val) := by
  have hlin : (fullGatherArgs r.val pid.val tx.val).linearThreadIdx = tx.val := by
    simp [ScaleArgs.linearThreadIdx, fullGatherArgs]
  have hw : (fullGatherArgs r.val pid.val tx.val).warpIdx = tx.val / 32 := by
    simp [ScaleArgs.warpIdx, hlin, warpSize]
  change fullGatherThreads (.thread ⟨r.val, [pid.val]⟩
      (fullGatherArgs r.val pid.val tx.val).warpIdx
      (fullGatherArgs r.val pid.val tx.val).linearThreadIdx) = _
  rw [hlin, hw]
  simp [fullGatherThreads, r.isLt, pid.isLt, tx.isLt]

/-- Exact characterization of participants in `fullGatherThreads`: every `some a` entry is one of
the `2 * 2 * 128 = 512` stated-grid threads `(r, pid, tx)` with matching `threadAgent`. -/
theorem fullGatherThreads_eq_some {actor : Agent} {a : ScaleArgs}
    (h : fullGatherThreads actor = some a) :
    ∃ (r pid : Fin 2) (tx : Fin 128),
      actor = (fullGatherArgs r.val pid.val tx.val).threadAgent ∧
      a = fullGatherArgs r.val pid.val tx.val := by
  cases actor with
  | cta _ | group _ _ | rank _ => simp [fullGatherThreads] at h
  | thread c w t =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [fullGatherThreads] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [fullGatherThreads] at h
      | nil =>
        simp only [fullGatherThreads] at h
        split at h
        · split at h
          · split at h
            · split at h
              · rename_i hr hp ht hw
                simp only [beq_iff_eq] at hw
                cases h
                refine ⟨⟨r, hr⟩, ⟨pid, hp⟩, ⟨t, ht⟩, ?_, rfl⟩
                simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
                  fullGatherArgs, warpSize, hw]
              · cases h
            · cases h
          · cases h
        · cases h

private theorem d4Full_raw_launchBody :
    Nested.launchBody [] d4FullCode = .ok (none, d4FullCode) := by
  rfl'

private theorem d5Full_raw_launchBody :
    Nested.launchBody [] d5FullCode = .ok (none, d5FullCode) := by
  rfl'

private theorem d4Full_raw_uniform :
    ThreadReturn.uniformCheck d4FullCode = .ok () := by
  decide +kernel

private theorem d5Full_raw_uniform :
    ThreadReturn.uniformCheck d5FullCode = .ok () := by
  decide +kernel

private theorem fullGatherArgs_boolTensorNames (r pid tx : Nat) :
    (fullGatherArgs r pid tx).boolTensorNames = [] := by
  rfl

private theorem d4Full_cast_generatedStart_eq (r pid : Fin 2) (tx : Fin 128) (σ : DistState) :
    Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ
      (CastRewrite.rewriteCastL d4FullCode) gatherSignals =
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ
      (CastRewrite.rewriteCastL d4FullCode) gatherSignals := by
  apply Nested.generatedStart_none
  · exact Nested.preLowerBody_id_of_no_bool (by decide +kernel)
      (fullGatherArgs_boolTensorNames _ _ _) (by decide +kernel) (by decide +kernel)
  · decide +kernel
  · decide +kernel
  · decide +kernel

private theorem d5Full_cast_generatedStart_eq (r pid : Fin 2) (tx : Fin 128) (σ : DistState) :
    Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ
      (CastRewrite.rewriteCastL d5FullCode) gatherSignals =
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ
      (CastRewrite.rewriteCastL d5FullCode) gatherSignals := by
  apply Nested.generatedStart_none
  · exact Nested.preLowerBody_id_of_no_bool (by decide +kernel)
      (fullGatherArgs_boolTensorNames _ _ _) (by decide +kernel) (by decide +kernel)
  · decide +kernel
  · decide +kernel
  · decide +kernel

private theorem d4Full_raw_generatedStart_eq (r pid : Fin 2) (tx : Fin 128) (σ : DistState) :
    Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ d4FullCode gatherSignals =
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ d4FullCode gatherSignals := by
  apply Nested.generatedStart_none
  · exact Nested.preLowerBody_id_of_no_bool (by decide +kernel)
      (fullGatherArgs_boolTensorNames _ _ _) (by decide +kernel) (by decide +kernel)
  · decide +kernel
  · decide +kernel
  · decide +kernel

private theorem d5Full_raw_generatedStart_eq (r pid : Fin 2) (tx : Fin 128) (σ : DistState) :
    Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ d5FullCode gatherSignals =
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ d5FullCode gatherSignals := by
  apply Nested.generatedStart_none
  · exact Nested.preLowerBody_id_of_no_bool (by decide +kernel)
      (fullGatherArgs_boolTensorNames _ _ _) (by decide +kernel) (by decide +kernel)
  · decide +kernel
  · decide +kernel
  · decide +kernel

private def fullGatherInitNames (r pid : Nat) : List (Name × Expr.Scalar) :=
  (`pid, .integer (Int.ofNat pid)) :: (fullGatherArgs r pid 0).tensors

private def fullGatherInitFixed : List Name :=
  [`A, `B, `C, `gather_index, `expert_index, `gemm_counter, `gemm_done_flag, `pid]

private def fullGatherInitFrame (r pid : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, fullGatherInitNames r pid, fullGatherInitFixed, none⟩

private theorem fullGatherArgs_toExecFrame_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).toExecFrame σ none =
      .ok (fullGatherInitFrame r.val pid.val σ) := by
  have hv := fullGatherArgs_valid r pid tx
  simp only [ScaleArgs.toExecFrame, hv, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hnr : ((fullGatherArgs r.val pid.val tx.val).numRanks != σ.numRanks) = Bool.false := by
    simp [fullGatherArgs, hσ]
  rw [hnr]
  rfl

private theorem fullGatherArgs_toExecFrame_err (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks ≠ 2) :
    (fullGatherArgs r.val pid.val tx.val).toExecFrame σ none =
      .error "ScaleArgs.numRanks differs from DistState.numRanks" := by
  have hv := fullGatherArgs_valid r pid tx
  simp only [ScaleArgs.toExecFrame, hv, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hnr : ((fullGatherArgs r.val pid.val tx.val).numRanks != σ.numRanks) = Bool.true := by
    simp [fullGatherArgs, hσ.symm]
  rw [hnr]
  rfl

private def loweredFullBody (code : List Statement) (tx : Nat) : List Statement :=
  code.take 17 ++ [.assign (.variable `tx) (.integer tx)] ++ code.drop 18

open private checkedNat from VeriTile.TileLang.Scale.Args in
private theorem evalQueryNat_getThreadBinding0 (r pid : Fin 2) (tx : Fin 128) :
    evalQueryNat (fullGatherArgs r.val pid.val tx.val) `T.get_thread_binding (some 0) =
      .ok tx.val := by
  have ht : tx.val < 128 := tx.isLt
  have hlim : tx.val < int32Limit := by unfold int32Limit; omega
  simp [evalQueryNat, fullGatherArgs, checkedNat, ht, hlim]

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_append (a : ScaleArgs) (xs ys : List Statement) :
    lowerBody a (xs ++ ys) = (do return (← lowerBody a xs) ++ (← lowerBody a ys)) := by
  induction xs with
  | nil =>
    change lowerBody a ys = (do let r ← lowerBody a ys; pure r)
    cases lowerBody a ys <;> rfl
  | cons s ss ih =>
    simp only [List.cons_append, lowerBody, ih, bind, Except.bind, pure, Except.pure]
    cases lowerStmt a s with
    | error e => rfl
    | ok s' =>
      cases lowerBody a ss with
      | error e => rfl
      | ok ss' =>
        cases lowerBody a ys with
        | error e => rfl
        | ok ys' => rfl

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_full_eq (r pid : Fin 2) (tx : Fin 128) (code : List Statement)
    (h17 : lowerBody (fullGatherArgs r.val pid.val tx.val) (code.take 17) = .ok (code.take 17))
    (hs17 : code[17]? = some (.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])))
    (h18 : lowerBody (fullGatherArgs r.val pid.val tx.val) (code.drop 18) = .ok (code.drop 18)) :
    lowerBody (fullGatherArgs r.val pid.val tx.val) code = .ok (loweredFullBody code tx.val) := by
  have hsplit : code = code.take 17 ++
      [.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])] ++
      code.drop 18 := by
    have hlt : 17 < code.length := by
      cases hget : code[17]? with
      | none => rw [hget] at hs17; cases hs17
      | some _ =>
        by_contra hge
        have hnone : code[17]? = none := List.getElem?_eq_none (by omega)
        rw [hnone] at hget; cases hget
    have heq : code[17] = .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]) := by
      rw [List.getElem?_eq_getElem hlt] at hs17
      exact Option.some.inj hs17
    calc
      code = code.take 17 ++ code.drop 17 := (List.take_append_drop 17 code).symm
      _ = code.take 17 ++ (code[17] :: code.drop 18) := by
            rw [List.drop_eq_getElem_cons hlt]
      _ = code.take 17 ++ [code[17]] ++ code.drop 18 := by simp
      _ = _ := by rw [heq]
  have hmid : lowerStmt (fullGatherArgs r.val pid.val tx.val)
      (.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])) =
      .ok (.assign (.variable `tx) (.integer tx.val)) := by
    have hq : lowerScaleQueries (fullGatherArgs r.val pid.val tx.val) queryFrame
        (.call `T.get_thread_binding [.pos (.integer 0)]) = .ok (.integer tx.val) := by
      have his : isScaleScalarQuery `T.get_thread_binding = Bool.true := by decide
      have h0 : lowerScaleQueries (fullGatherArgs r.val pid.val tx.val) queryFrame (.integer 0) =
          .ok (.integer 0) := by
        rw [lowerScaleQueries]
        all_goals intros; contradiction
      have hev : VeriTile.TileLang.Expr.eval queryFrame (.integer 0) = .ok (.integer 0) := by
        rw [VeriTile.TileLang.Expr.eval]
        rfl'
      rw [lowerScaleQueries]
      · simp only [his, ↓reduceIte, h0, hev, bind, Except.bind]
        change Except.bind
            (evalQueryNat (fullGatherArgs r.val pid.val tx.val) `T.get_thread_binding (some 0))
            (fun n => .ok (Value.integer n)) = .ok (Value.integer tx.val)
        rw [evalQueryNat_getThreadBinding0 r pid tx]
        rfl
      all_goals decide
    simp only [lowerStmt, lowerPlace, hq, bind, Except.bind, pure, Except.pure]
  conv_lhs => rw [hsplit]
  rw [lowerBody_append, lowerBody_append, h17, h18]
  simp only [lowerBody, hmid, bind, Except.bind, pure, Except.pure, loweredFullBody]

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d4Cast (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val) (CastRewrite.rewriteCastL d4FullCode) =
      .ok (loweredFullBody (CastRewrite.rewriteCastL d4FullCode) tx.val) :=
  lowerBody_full_eq r pid tx (CastRewrite.rewriteCastL d4FullCode)
    (by rfl') (by rfl') (by rfl')

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d5Cast (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val) (CastRewrite.rewriteCastL d5FullCode) =
      .ok (loweredFullBody (CastRewrite.rewriteCastL d5FullCode) tx.val) :=
  lowerBody_full_eq r pid tx (CastRewrite.rewriteCastL d5FullCode)
    (by rfl') (by rfl') (by rfl')

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d4Raw (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val) d4FullCode =
      .ok (loweredFullBody d4FullCode tx.val) :=
  lowerBody_full_eq r pid tx d4FullCode (by rfl') (by rfl') (by rfl')

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d5Raw (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val) d5FullCode =
      .ok (loweredFullBody d5FullCode tx.val) :=
  lowerBody_full_eq r pid tx d5FullCode (by rfl') (by rfl') (by rfl')

private def fullStartCursor (code : List Statement) (r pid tx : Nat) : Cursor :=
  Cursor.start (fullGatherInitFrame r pid (.single default)) (loweredFullBody code tx) gatherSignals

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d4Prefix12 (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val) (d4FullCode.take 12) =
      .ok (d4FullCode.take 12) := by
  rfl'

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d4CopyB (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val)
      (d4FullCode.take 12 ++
        [Statement.assign (.variable `ko) (.integer 0),
         (pipelinedCopyBStmt d4FullCode).getD .breakLoop]) =
      .ok (d4FullCode.take 12 ++
        [Statement.assign (.variable `ko) (.integer 0),
         (pipelinedCopyBStmt d4FullCode).getD .breakLoop]) := by
  rfl'

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_d4CopyC (r pid : Fin 2) (tx : Fin 128) :
    lowerBody (fullGatherArgs r.val pid.val tx.val)
      (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]]) =
      .ok (d4FullCode.take 12 ++
        [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]]) := by
  rfl'

private theorem d4Prefix12_initialCursor_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ (d4FullCode.take 12) gatherSignals =
      .ok (Cursor.start (fullGatherInitFrame r.val pid.val σ) (d4FullCode.take 12) gatherSignals) := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
    bind, Except.bind, pure, Except.pure]
  rw [lowerBody_d4Prefix12 r pid tx]

private theorem d4CopyC_initialCursor_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ
      (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
      gatherSignals =
      .ok (Cursor.start (fullGatherInitFrame r.val pid.val σ)
        (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
        gatherSignals) := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
    bind, Except.bind, pure, Except.pure]
  rw [lowerBody_d4CopyC r pid tx]

private theorem d4Cast_initialCursor_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ
      (CastRewrite.rewriteCastL d4FullCode) gatherSignals =
    .ok (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val) := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
    lowerBody_d4Cast r pid tx, bind, Except.bind, pure, Except.pure]
  rfl

private theorem d5Cast_initialCursor_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ
      (CastRewrite.rewriteCastL d5FullCode) gatherSignals =
    .ok (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val) := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
    lowerBody_d5Cast r pid tx, bind, Except.bind, pure, Except.pure]
  rfl

private theorem d4Raw_initialCursor_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ d4FullCode gatherSignals =
    .ok (fullStartCursor d4FullCode r.val pid.val tx.val) := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
    lowerBody_d4Raw r pid tx, bind, Except.bind, pure, Except.pure]
  rfl

private theorem d5Raw_initialCursor_ok (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks = 2) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ d5FullCode gatherSignals =
    .ok (fullStartCursor d5FullCode r.val pid.val tx.val) := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
    lowerBody_d5Raw r pid tx, bind, Except.bind, pure, Except.pure]
  rfl

private theorem initialCursor_full_err (r pid : Fin 2) (tx : Fin 128) {σ : DistState}
    (hσ : σ.numRanks ≠ 2) (code : List Statement) :
    (fullGatherArgs r.val pid.val tx.val).initialCursor σ code gatherSignals =
      .error "ScaleArgs.numRanks differs from DistState.numRanks" := by
  simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_err r pid tx hσ, bind, Except.bind]

private theorem fullStartCursor_d4Cast_code (r pid tx : Nat) :
    (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r pid tx).code = d4FullCode.take 16 := by
  rfl'

private theorem fullStartCursor_d5Cast_code (r pid tx : Nat) :
    (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r pid tx).code = d5FullCode.take 16 := by
  rfl'

private theorem fullStartCursor_d4Raw_code (r pid tx : Nat) :
    (fullStartCursor d4FullCode r pid tx).code = d4FullCode.take 16 := by
  rfl'

private theorem fullStartCursor_d5Raw_code (r pid tx : Nat) :
    (fullStartCursor d5FullCode r pid tx).code = d5FullCode.take 16 := by
  rfl'

private theorem fullStartCursor_d4Cast_lengths (r pid tx : Nat) :
    ((fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r pid tx).todo.length,
     (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r pid tx).code.length) = (19, 16) := by
  rfl'

private theorem fullStartCursor_d5Cast_lengths (r pid tx : Nat) :
    ((fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r pid tx).todo.length,
     (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r pid tx).code.length) = (19, 16) := by
  rfl'

private theorem d4_code16_no_nested_site :
    Macro.anyNestedList (Cursor.site gatherSignals) (d4FullCode.take 16) = Bool.false := by
  decide +kernel

private theorem d5_code16_no_nested_site :
    Macro.anyNestedList (Cursor.site gatherSignals) (d5FullCode.take 16) = Bool.false := by
  decide +kernel

private theorem d4_d5_take15_eq : d4FullCode.take 15 = d5FullCode.take 15 := by
  rfl'

private theorem stmtsFx_append_run (ctx : Worker) (xs ys : List Statement) (lib : Ops.Library)
    (f : Expr.Frame) :
    (stmtsFx ctx (xs ++ ys) lib).run f =
      (stmtsFx ctx xs lib).run f >>= (stmtsFx ctx ys lib).run := by
  induction xs generalizing f with
  | nil => rfl
  | cons s ss ih =>
    change ((stmtFx ctx s lib).run f >>= (stmtsFx ctx (ss ++ ys) lib).run) =
      ((stmtFx ctx s lib).run f >>= (stmtsFx ctx ss lib).run) >>= (stmtsFx ctx ys lib).run
    cases h : (stmtFx ctx s lib).run f with
    | error e => rfl
    | ok g => exact ih g

private def fullGatherAfter11Names (r pid : Nat) : List (Name × Expr.Scalar) :=
  let cta : Cta := ⟨r, [pid]⟩
  [(`C_shared, .region { base := ⟨.shared cta, ⟨"C_shared"⟩, 0⟩,
                         axes := Expr.denseAxes [64, 64], dtype := .bf16, int64 := Bool.false }),
   (`C_local, .region { base := ⟨.fragment cta, ⟨"C_local"⟩, 0⟩,
                        axes := Expr.denseAxes [64, 64], dtype := .fp32, int64 := Bool.false }),
   (`B_shared, .region { base := ⟨.shared cta, ⟨"B_shared"⟩, 0⟩,
                         axes := Expr.denseAxes [32, 64], dtype := .bf16, int64 := Bool.false }),
   (`A_shared, .region { base := ⟨.shared cta, ⟨"A_shared"⟩, 0⟩,
                         axes := Expr.denseAxes [64, 32], dtype := .bf16, int64 := Bool.false }),
   (`tiles_per_group, .integer 2),
   (`tiles_n_this_group, .integer 1),
   (`pid_n, .integer 0),
   (`pid_m, .integer (Int.ofNat pid)),
   (`remainder, .integer (Int.ofNat pid)),
   (`group_id, .integer 0),
   (`nblocks_per_group, .integer 2)] ++ fullGatherInitNames r pid

private def fullGatherAfter11Fixed : List Name :=
  [`C_shared, `C_local, `B_shared, `A_shared] ++ fullGatherInitFixed

private def fullGatherAfter11Frame (r pid : Nat) (τ : DistState) : Expr.Frame :=
  ⟨τ, fullGatherAfter11Names r pid, fullGatherAfter11Fixed, none⟩

private theorem fullGather_prefix11_run (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    (τ : DistState) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtsFx a.worker (d4FullCode.take 11) lib).run (fullGatherInitFrame r.val pid.val τ) =
      .ok (fullGatherAfter11Frame r.val pid.val τ) := by
  fin_cases r <;> fin_cases pid <;> rfl'

private def fullGatherAfter12Frame (r pid : Nat) (τ : DistState) (eid : Int) : Expr.Frame :=
  ⟨τ, (`expert_id, .integer eid) :: fullGatherAfter11Names r pid, fullGatherAfter11Fixed, none⟩

private theorem d4_stmt11_eq :
    d4FullCode.take 12 =
      d4FullCode.take 11 ++ [.assign (.variable `expert_id) (.index `expert_index [.atIndex (.ident `pid_m)])] := by
  rfl'

private theorem d4_stmt12_eq :
    d4FullCode.take 13 =
      d4FullCode.take 12 ++ [.invoke `T.clear [.pos (.ident `C_local)]] := by
  rfl'

private theorem stmtsFx_singleton_run (ctx : Worker) (s : Statement) (lib : Ops.Library)
    (f : Expr.Frame) :
    (stmtsFx ctx [s] lib).run f = (stmtFx ctx s lib).run f := by
  change (stmtFx ctx s lib).run f >>= Except.ok = (stmtFx ctx s lib).run f
  cases (stmtFx ctx s lib).run f <;> rfl

private theorem fullGather_stmt11_subscripts (r pid : Fin 2) (τ : DistState) :
    VeriTile.TileLang.Expr.subscripts (fullGatherAfter11Frame r.val pid.val τ)
      [.atIndex (.ident `pid_m)] = .ok [.point (Int.ofNat pid.val)] := by
  rw [VeriTile.TileLang.Expr.subscripts, VeriTile.TileLang.Expr.eval,
    VeriTile.TileLang.Expr.subscripts]
  fin_cases r <;> fin_cases pid <;> rfl'

private theorem fullGather_stmt11_evalReads (r pid : Fin 2) (τ : DistState) :
    VeriTile.TileLang.Expr.evalReads (fullGatherAfter11Frame r.val pid.val τ)
      (.index `expert_index [.atIndex (.ident `pid_m)]) =
      {⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩} := by
  have hpid : VeriTile.TileLang.Expr.evalReads (fullGatherAfter11Frame r.val pid.val τ)
      (.ident `pid_m) = ∅ := by
    rw [VeriTile.TileLang.Expr.evalReads]
    all_goals intros; contradiction
  rw [VeriTile.TileLang.Expr.evalReads, VeriTile.TileLang.Expr.indexReads, hpid,
    VeriTile.TileLang.Expr.indexReads, VeriTile.TileLang.Expr.indexCell]
  simp only [fullGather_stmt11_subscripts r pid τ, Set.empty_union, bind, Except.bind]
  fin_cases r <;> fin_cases pid <;> rfl'

private theorem fullGather_stmt11_eval_const (r pid : Fin 2) (τ : DistState)
    (dt : TileDType) (val : TileCarrier dt) :
    VeriTile.TileLang.Expr.eval
      (fullGatherAfter11Frame r.val pid.val { τ with cell := fun _ => ⟨dt, val⟩ })
      (.index `expert_index [.atIndex (.ident `pid_m)]) =
    match MemCell.readAs ⟨dt, val⟩ .int with
    | some i => .ok (.integer (Int32.ofInt i).toInt)
    | none => .error "buffer cell is not an integer" := by
  rw [VeriTile.TileLang.Expr.eval]
  simp only [fullGather_stmt11_subscripts r pid _, bind, Except.bind]
  fin_cases r <;> fin_cases pid <;> cases dt <;> rfl'

private theorem fullGather_stmt11_eval (r pid : Fin 2) (τ : DistState) :
    VeriTile.TileLang.Expr.eval (fullGatherAfter11Frame r.val pid.val τ)
      (.index `expert_index [.atIndex (.ident `pid_m)]) =
    match (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int with
    | some i => .ok (.integer (Int32.ofInt i).toInt)
    | none => .error "buffer cell is not an integer" := by
  have hag : DistState.AgreesOn
      (VeriTile.TileLang.Expr.evalReads (fullGatherAfter11Frame r.val pid.val τ)
        (.index `expert_index [.atIndex (.ident `pid_m)]))
      τ { τ with cell := fun _ => τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩ } := by
    rw [fullGather_stmt11_evalReads r pid τ]
    intro p hp
    cases hp
    rfl
  rw [← (VeriTile.TileLang.Expr.eval_congr (fullGatherAfter11Frame r.val pid.val τ)
      { τ with cell := fun _ => τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩ } _ hag).1]
  cases τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩ with
  | mk dt val => exact fullGather_stmt11_eval_const r pid τ dt val

private theorem fullGather_stmt11_run_ok (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    {τ : DistState} {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtFx a.worker (.assign (.variable `expert_id) (.index `expert_index [.atIndex (.ident `pid_m)])) lib).run
      (fullGatherAfter11Frame r.val pid.val τ) =
      .ok (fullGatherAfter12Frame r.val pid.val τ (Int32.ofInt e).toInt) := by
  change VeriTile.TileLang.Expr.step (fullGatherAfter11Frame r.val pid.val τ)
      (.assign (.variable `expert_id) (.index `expert_index [.atIndex (.ident `pid_m)])) = _
  rw [VeriTile.TileLang.Expr.step, fullGather_stmt11_eval r pid τ, he]
  fin_cases r <;> fin_cases pid <;> rfl'

private theorem fullGather_stmt11_run_err (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    {τ : DistState}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = none) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtFx a.worker (.assign (.variable `expert_id) (.index `expert_index [.atIndex (.ident `pid_m)])) lib).run
      (fullGatherAfter11Frame r.val pid.val τ) =
      .error "buffer cell is not an integer" := by
  change VeriTile.TileLang.Expr.step (fullGatherAfter11Frame r.val pid.val τ)
      (.assign (.variable `expert_id) (.index `expert_index [.atIndex (.ident `pid_m)])) = _
  rw [VeriTile.TileLang.Expr.step, fullGather_stmt11_eval r pid τ, he]
  rfl

private theorem fullGather_stmt12_run_err (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    (τ : DistState) (eid : Int) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtFx a.worker (.invoke `T.clear [.pos (.ident `C_local)]) lib).run
      (fullGatherAfter12Frame r.val pid.val τ eid) =
      .error Ops.fillPartitionFragmentRefusal := by
  fin_cases r <;> fin_cases pid <;> rfl'

private theorem fullGather_prefix12_run_ok (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    {τ : DistState} {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtsFx a.worker (d4FullCode.take 12) lib).run (fullGatherInitFrame r.val pid.val τ) =
      .ok (fullGatherAfter12Frame r.val pid.val τ (Int32.ofInt e).toInt) := by
  dsimp only
  rw [d4_stmt11_eq, stmtsFx_append_run, fullGather_prefix11_run plan r pid tx τ]
  simp only [bind, Except.bind, stmtsFx_singleton_run]
  exact fullGather_stmt11_run_ok plan r pid tx he

private theorem fullGather_prefix12_run_err (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    {τ : DistState}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = none) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtsFx a.worker (d4FullCode.take 12) lib).run (fullGatherInitFrame r.val pid.val τ) =
      .error "buffer cell is not an integer" := by
  dsimp only
  rw [d4_stmt11_eq, stmtsFx_append_run, fullGather_prefix11_run plan r pid tx τ]
  simp only [bind, Except.bind, stmtsFx_singleton_run]
  exact fullGather_stmt11_run_err plan r pid tx he

private theorem fullGather_prefix13_run_ok_cell (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    {τ : DistState} {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtsFx a.worker (d4FullCode.take 13) lib).run (fullGatherInitFrame r.val pid.val τ) =
      .error Ops.fillPartitionFragmentRefusal := by
  dsimp only
  rw [d4_stmt12_eq, stmtsFx_append_run, fullGather_prefix12_run_ok plan r pid tx he]
  simp only [bind, Except.bind, stmtsFx_singleton_run]
  exact fullGather_stmt12_run_err plan r pid tx τ (Int32.ofInt e).toInt

private theorem fullGather_prefix13_run_err_cell (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    {τ : DistState}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = none) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtsFx a.worker (d4FullCode.take 13) lib).run (fullGatherInitFrame r.val pid.val τ) =
      .error "buffer cell is not an integer" := by
  dsimp only
  rw [d4_stmt12_eq, stmtsFx_append_run, fullGather_prefix12_run_err plan r pid tx he]
  rfl

private theorem fx_seq_ok_run (A : Fx) (f : Expr.Frame) :
    (Fx.seq Fx.ok A).run f = A.run f := rfl

private theorem cursor_start_localPrefix_eq (f : Expr.Frame) (code : List Statement)
    (signals : List Name)
    (h1 : code.takeWhile (fun s => !Cursor.site signals s) = code)
    (h2 : Macro.anyNestedList (Cursor.site signals) code = Bool.false) :
    (Cursor.start f code signals).localPrefix = .ok code := by
  unfold Cursor.localPrefix Cursor.code Cursor.start
  dsimp only
  rw [h1, h2]
  rfl

private theorem d4_d5_take12_eq : d5FullCode.take 12 = d4FullCode.take 12 := by
  have h := congrArg (List.take 12) d4_d5_take15_eq.symm
  simpa [List.take_take] using h

private theorem d4_d5_copyB_eq : pipelinedCopyBStmt d5FullCode = pipelinedCopyBStmt d4FullCode := by
  rfl'

private theorem fullGatherAfter12Frame_lookups (r pid : Nat) (τ : DistState) (eid : Int) :
    ((fullGatherAfter12Frame r pid τ eid).names.lookup `group_id,
     (fullGatherAfter12Frame r pid τ eid).names.lookup `tiles_per_group,
     (fullGatherAfter12Frame r pid τ eid).names.lookup `pid_m,
     (fullGatherAfter12Frame r pid τ eid).names.lookup `pid_n,
     (fullGatherAfter12Frame r pid τ eid).names.lookup `expert_id) =
    (some (.integer 0), some (.integer 2), some (.integer (Int.ofNat pid)),
     some (.integer 0), some (.integer eid)) := by
  rfl

private theorem fullGather_copyC_tail_err (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    (τ : DistState) (eid : Int) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (stmtsFx a.worker
      [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]] lib).run
      (fullGatherAfter12Frame r.val pid.val τ eid) =
      .error Ops.threadCopyRefusal := by
  fin_cases r <;> fin_cases pid <;> rfl'

private theorem d4_prefix12_localPrefix (f : Expr.Frame) :
    (Cursor.start f (d4FullCode.take 12) gatherSignals).localPrefix = .ok (d4FullCode.take 12) :=
  cursor_start_localPrefix_eq f (d4FullCode.take 12) gatherSignals
    (by rfl') (by decide +kernel)

private theorem d4_copyB_localPrefix (f : Expr.Frame) :
    (Cursor.start f
      (d4FullCode.take 12 ++
        [Statement.assign (.variable `ko) (.integer 0),
         (pipelinedCopyBStmt d4FullCode).getD .breakLoop])
      gatherSignals).localPrefix =
      .ok (d4FullCode.take 12 ++
        [Statement.assign (.variable `ko) (.integer 0),
         (pipelinedCopyBStmt d4FullCode).getD .breakLoop]) :=
  cursor_start_localPrefix_eq f _ gatherSignals (by rfl') (by decide +kernel)

private theorem d4_copyC_localPrefix (f : Expr.Frame) :
    (Cursor.start f
      (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
      gatherSignals).localPrefix =
      .ok (d4FullCode.take 12 ++
        [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]]) :=
  cursor_start_localPrefix_eq f _ gatherSignals (by rfl') (by decide +kernel)

private theorem cursor_start_effect_run (ctx : Worker) (lib : Ops.Library)
    (r pid : Nat) (σ τ : DistState) (code : List Statement)
    (hlp : (Cursor.start (fullGatherInitFrame r pid σ) code gatherSignals).localPrefix = .ok code) :
    ((Cursor.start (fullGatherInitFrame r pid σ) code gatherSignals).effect ctx lib).run
      ((Cursor.start (fullGatherInitFrame r pid σ) code gatherSignals).frame τ) =
      (stmtsFx ctx code lib).run (fullGatherInitFrame r pid τ) := by
  rw [Cursor.effect, hlp]
  change (Fx.seq Fx.ok (stmtsFx ctx code lib)).run (fullGatherInitFrame r pid τ) = _
  exact fx_seq_ok_run _ _

private theorem fullGather_code16_effect_eq (plan : Ops.FillPlan) (r pid : Fin 2) (tx : Fin 128)
    (τ : DistState) (p : Cursor) (rest : List Statement)
    (hpend : p.pending = none)
    (hnames : p.names = fullGatherInitNames r.val pid.val)
    (hfixed : p.fixed = fullGatherInitFixed)
    (hfloats : p.floats = none)
    (hcode : p.code = d4FullCode.take 13 ++ rest)
    (hno : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    (p.effect a.worker lib).run (p.frame τ) =
      (stmtsFx a.worker (d4FullCode.take 13) lib).run (fullGatherInitFrame r.val pid.val τ) >>=
        (stmtsFx a.worker rest lib).run := by
  dsimp only
  have hlp : p.localPrefix = .ok (d4FullCode.take 13 ++ rest) := by
    unfold Cursor.localPrefix
    rw [hno]
    simpa using congrArg (Except.ok (ε := String)) hcode
  have hfr : p.frame τ = fullGatherInitFrame r.val pid.val τ := by
    simp [Cursor.frame, fullGatherInitFrame, hnames, hfixed, hfloats]
  rw [Cursor.effect, hlp, hpend, LocalWord.writeback, fx_seq_ok_run, hfr]
  exact stmtsFx_append_run _ (d4FullCode.take 13) rest _ _

private theorem unroll_program_segment_run_none_of_effect_err
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    (p : Cursor) (τ : DistState) (err : String)
    (hno : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false)
    (herr : (p.effect ctx lib).run (p.frame τ) = .error err) :
    ((Unroll.program ctx layout lib).segment (.ok p)).run τ = none := by
  have hwalk : Unroll.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    unfold Unroll.walk
    simp [hno]
  change (((Unroll.walk ctx layout p lib).fx).run (p.frame τ)).toOption.map (·.memory) = none
  rw [hwalk]
  have hchk : (p.checkedEffect ctx layout lib).run (p.frame τ) = .error err := by
    change ((p.effect ctx lib).run (p.frame τ) >>= _) = .error err
    rw [herr]
    rfl
  simp only [Walk.fx, Nested.flat, hchk, Functor.map, Except.map, Except.toOption, Option.map]

private theorem d4_code16_split :
    d4FullCode.take 16 = d4FullCode.take 13 ++ (d4FullCode.take 16).drop 13 := by
  rfl'

private theorem d5_code16_split :
    d5FullCode.take 16 = d4FullCode.take 13 ++ (d5FullCode.take 16).drop 13 := by
  rfl'

/-- **Full-grid launch start (`all 512 stated-grid actors + all non-grid actors`):**
for every `plan : Ops.FillPlan`, `env : Launch Unit`, and `σ : DistState` with `σ.numRanks = 2`,
both full 19-statement `CastRewrite`-rewritten launches (`D4Gather.program` and `D5Gather.program`)
under `fullGatherThreads` start cleanly (`L.start = some (.ok p0)` with 19 remaining statements
and a 16-statement local prefix before `T.sync_threads()`) for every rank `r : Fin 2`, producer
CTA `pid : Fin 2`, and thread `tx : Fin 128`, and return `L.start actor = none` for every non-grid
actor `actor : Agent` (`fullGatherThreads actor = none`). -/
theorem d4_d5_full_launch_start_ok_all_grid (plan : Ops.FillPlan) (env : Launch Unit)
    {σ : DistState} (hσ : σ.numRanks = 2) :
    let L4 := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d4FullCode gatherSignals
    let L5 := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d5FullCode gatherSignals
    (∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      (match L4.start a.threadAgent with
       | some (.ok p) => some (p.todo.length, p.code.length)
       | _ => none) = some (19, 16) ∧
      (match L5.start a.threadAgent with
       | some (.ok p) => some (p.todo.length, p.code.length)
       | _ => none) = some (19, 16)) ∧
    (∀ (actor : Agent), fullGatherThreads actor = none →
      L4.start actor = none ∧ L5.start actor = none) := by
  refine ⟨fun r pid tx => ?_, fun actor hnone => ?_⟩
  · have hs4 := CastRewrite.rewrittenLaunchAtWithCast_start_pre
      (plan := plan) (env := env) (σ := σ)
      (threads := fullGatherThreads) (outer := []) (body := d4FullCode)
      (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
      d4Full_launchBody (fullGatherThreads_lookup r pid tx) d4Full_uniform
    have hs5 := CastRewrite.rewrittenLaunchAtWithCast_start_pre
      (plan := plan) (env := env) (σ := σ)
      (threads := fullGatherThreads) (outer := []) (body := d5FullCode)
      (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
      d5Full_launchBody (fullGatherThreads_lookup r pid tx) d5Full_uniform
    refine ⟨?_, ?_⟩
    · dsimp only
      rw [hs4]; dsimp only [Nested.entry]
      rw [d4Full_cast_generatedStart_eq r pid tx σ, d4Cast_initialCursor_ok r pid tx hσ]
      exact congrArg some (fullStartCursor_d4Cast_lengths r.val pid.val tx.val)
    · dsimp only
      rw [hs5]; dsimp only [Nested.entry]
      rw [d5Full_cast_generatedStart_eq r pid tx σ, d5Cast_initialCursor_ok r pid tx hσ]
      exact congrArg some (fullStartCursor_d5Cast_lengths r.val pid.val tx.val)
  · simp [CastRewrite.rewrittenLaunchAtWithCast, Nested.rewrittenLaunchAt,
      d4Full_launchBody, d5Full_launchBody, Nested.withAllocs, Nested.threadLaunchAt,
      d4Full_uniform, d5Full_uniform, hnone]

/-- **Full-grid prefix `0..11` execution (`all 512 stated-grid actors`):**
for every `plan : Ops.FillPlan`, every `σ τ : DistState` with `σ.numRanks = 2`, every
`r pid : Fin 2`, every `tx : Fin 128`, and every `e : Int` such that
`(τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e`, statements `0..11` of
full verbatim `D4Gather.program` and `D5Gather.program` execute cleanly under `Ops.threadLibraryAt`,
producing `group_id = 0`, `tiles_per_group = 2`, `pid_m = pid.val`, `pid_n = 0`, and
`expert_id = (Int32.ofInt e).toInt`. -/
theorem d4_d5_full_prefix12_executes_all_grid (plan : Ops.FillPlan)
    {σ τ : DistState} (hσ : σ.numRanks = 2)
    (r pid : Fin 2) (tx : Fin 128) {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let run12 (code : List Statement) :=
      match a.initialCursor σ (code.take 12) gatherSignals with
      | .ok p =>
        match (p.effect a.worker lib).run (p.frame τ) with
        | .ok f =>
          some (f.names.lookup `group_id, f.names.lookup `tiles_per_group,
            f.names.lookup `pid_m, f.names.lookup `pid_n, f.names.lookup `expert_id)
        | .error _ => none
      | .error _ => none
    run12 d4FullCode =
      some (some (.integer 0), some (.integer 2), some (.integer (Int.ofNat pid.val)),
        some (.integer 0), some (.integer (Int32.ofInt e).toInt)) ∧
    run12 d5FullCode =
      some (some (.integer 0), some (.integer 2), some (.integer (Int.ofNat pid.val)),
        some (.integer 0), some (.integer (Int32.ofInt e).toInt)) := by
  have hpre := fullGather_prefix12_run_ok plan r pid tx he
  generalize (Int32.ofInt e).toInt = eid at hpre ⊢
  have hlow12 := d4Prefix12_initialCursor_ok r pid tx hσ
  have hcur := d4_prefix12_localPrefix (fullGatherInitFrame r.val pid.val σ)
  have hrun : ((Cursor.start (fullGatherInitFrame r.val pid.val σ) (d4FullCode.take 12)
      gatherSignals).effect (fullGatherArgs r.val pid.val tx.val).worker
      (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
        (fullGatherArgs r.val pid.val tx.val).worker.support
        (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
      ((Cursor.start (fullGatherInitFrame r.val pid.val σ) (d4FullCode.take 12)
        gatherSignals).frame τ) =
      .ok (fullGatherAfter12Frame r.val pid.val τ eid) := by
    rw [cursor_start_effect_run _ _ r.val pid.val σ τ (d4FullCode.take 12) hcur]
    exact hpre
  have hlookup := fullGatherAfter12Frame_lookups r.val pid.val τ eid
  have hd4 :
      (match (fullGatherArgs r.val pid.val tx.val).initialCursor σ (d4FullCode.take 12)
          gatherSignals with
       | .ok p =>
         match (p.effect (fullGatherArgs r.val pid.val tx.val).worker
             (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
               (fullGatherArgs r.val pid.val tx.val).worker.support
               (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run (p.frame τ) with
         | .ok f =>
           some (f.names.lookup `group_id, f.names.lookup `tiles_per_group,
             f.names.lookup `pid_m, f.names.lookup `pid_n, f.names.lookup `expert_id)
         | .error _ => none
       | .error _ => none) =
      some (some (.integer 0), some (.integer 2), some (.integer (Int.ofNat pid.val)),
        some (.integer 0), some (.integer eid)) := by
    cases h1 : (fullGatherArgs r.val pid.val tx.val).initialCursor σ (d4FullCode.take 12)
        gatherSignals with
    | error _ => rw [h1] at hlow12; cases hlow12
    | ok p =>
      dsimp only
      rw [h1] at hlow12
      have hp : p = Cursor.start (fullGatherInitFrame r.val pid.val σ) (d4FullCode.take 12)
          gatherSignals := Except.ok.inj hlow12
      have hrun' : (p.effect (fullGatherArgs r.val pid.val tx.val).worker
          (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
            (fullGatherArgs r.val pid.val tx.val).worker.support
            (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run (p.frame τ) =
          .ok (fullGatherAfter12Frame r.val pid.val τ eid) := by
        rw [hp]; exact hrun
      cases h2 : (p.effect (fullGatherArgs r.val pid.val tx.val).worker
          (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
            (fullGatherArgs r.val pid.val tx.val).worker.support
            (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run (p.frame τ) with
      | error _ => rw [h2] at hrun'; cases hrun'
      | ok f =>
        dsimp only
        rw [h2] at hrun'
        have hf : f = fullGatherAfter12Frame r.val pid.val τ eid := Except.ok.inj hrun'
        rw [hf, hlookup]
  refine ⟨hd4, ?_⟩
  dsimp only
  rw [d4_d5_take12_eq]
  exact hd4

/-- **Full-grid exact refusal #1 on full verbatim `D4Gather.program` through
`CastRewrite.rewrittenLaunchAtWithCast` (`all 512 stated-grid actors`):**
for every `plan : Ops.FillPlan`, `env : Launch Unit`, `σ τ : DistState` with `σ.numRanks = 2`,
every rank `r : Fin 2`, producer CTA `pid : Fin 2`, thread `tx : Fin 128`, and every `e : Int`
such that `(τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e`, the actor
starts cleanly at `pc0`, statements `0..11` execute cleanly, statement 12 (`T.clear(C_local)`)
returns exact `Ops.fillPartitionFragmentRefusal`, and the first segment fails closed
(`run τ = none`). -/
theorem d4_full_rewrittenLaunchAtWithCast_refusal_all_grid
    (plan : Ops.FillPlan) (env : Launch Unit) {σ τ : DistState} (hσ : σ.numRanks = 2)
    (r pid : Fin 2) (tx : Fin 128) {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d4FullCode gatherSignals
    let pc0 := Nested.generatedStart a σ (CastRewrite.rewriteCastL d4FullCode) gatherSignals
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    L.start a.threadAgent = some pc0 ∧
    (match pc0 with
     | .ok p => (p.effect a.worker lib).run (p.frame τ)
     | .error err => .error err) = .error Ops.fillPartitionFragmentRefusal ∧
    ((L.program a.threadAgent).segment pc0).run τ = none := by
  have hs := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d4Full_launchBody (fullGatherThreads_lookup r pid tx) d4Full_uniform
  have hp := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d4Full_launchBody (fullGatherThreads_lookup r pid tx)
  have hpc : Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ
      (CastRewrite.rewriteCastL d4FullCode) gatherSignals =
      .ok (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val) := by
    rw [d4Full_cast_generatedStart_eq r pid tx σ, d4Cast_initialCursor_ok r pid tx hσ]
  have hno : Macro.anyNestedList
      (Cursor.site (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val).signals)
      (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val).code =
      Bool.false := by
    rw [fullStartCursor_d4Cast_code]
    exact d4_code16_no_nested_site
  have herr : ((fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val).effect
      (fullGatherArgs r.val pid.val tx.val).worker
      (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
        (fullGatherArgs r.val pid.val tx.val).worker.support
        (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
      ((fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val).frame τ) =
      .error Ops.fillPartitionFragmentRefusal := by
    rw [fullGather_code16_effect_eq plan r pid tx τ
      (fullStartCursor (CastRewrite.rewriteCastL d4FullCode) r.val pid.val tx.val)
      ((d4FullCode.take 16).drop 13) rfl rfl rfl rfl
      (by rw [fullStartCursor_d4Cast_code]; exact d4_code16_split) hno]
    rw [fullGather_prefix13_run_ok_cell plan r pid tx he]
    rfl
  refine ⟨hs, ?_, ?_⟩
  · dsimp only; rw [hpc]; exact herr
  · dsimp only; rw [hp, hpc]; dsimp only [Nested.entry]
    exact unroll_program_segment_run_none_of_effect_err _ _ _ _ τ _ hno herr

/-- **Full-grid exact refusal #1 on full verbatim `D5Gather.program` through
`CastRewrite.rewrittenLaunchAtWithCast` (`all 512 stated-grid actors`):**
for every `plan : Ops.FillPlan`, `env : Launch Unit`, `σ τ : DistState` with `σ.numRanks = 2`,
every rank `r : Fin 2`, producer CTA `pid : Fin 2`, thread `tx : Fin 128`, and every `e : Int`
such that `(τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e`, the actor
starts cleanly at `pc0`, statements `0..11` execute cleanly, statement 12 (`T.clear(C_local)`)
returns exact `Ops.fillPartitionFragmentRefusal`, and the first segment fails closed
(`run τ = none`). -/
theorem d5_full_rewrittenLaunchAtWithCast_refusal_all_grid
    (plan : Ops.FillPlan) (env : Launch Unit) {σ τ : DistState} (hσ : σ.numRanks = 2)
    (r pid : Fin 2) (tx : Fin 128) {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d5FullCode gatherSignals
    let pc0 := Nested.generatedStart a σ (CastRewrite.rewriteCastL d5FullCode) gatherSignals
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    L.start a.threadAgent = some pc0 ∧
    (match pc0 with
     | .ok p => (p.effect a.worker lib).run (p.frame τ)
     | .error err => .error err) = .error Ops.fillPartitionFragmentRefusal ∧
    ((L.program a.threadAgent).segment pc0).run τ = none := by
  have hs := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d5Full_launchBody (fullGatherThreads_lookup r pid tx) d5Full_uniform
  have hp := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d5Full_launchBody (fullGatherThreads_lookup r pid tx)
  have hpc : Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ
      (CastRewrite.rewriteCastL d5FullCode) gatherSignals =
      .ok (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val) := by
    rw [d5Full_cast_generatedStart_eq r pid tx σ, d5Cast_initialCursor_ok r pid tx hσ]
  have hno : Macro.anyNestedList
      (Cursor.site (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val).signals)
      (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val).code =
      Bool.false := by
    rw [fullStartCursor_d5Cast_code]
    exact d5_code16_no_nested_site
  have herr : ((fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val).effect
      (fullGatherArgs r.val pid.val tx.val).worker
      (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
        (fullGatherArgs r.val pid.val tx.val).worker.support
        (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
      ((fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val).frame τ) =
      .error Ops.fillPartitionFragmentRefusal := by
    rw [fullGather_code16_effect_eq plan r pid tx τ
      (fullStartCursor (CastRewrite.rewriteCastL d5FullCode) r.val pid.val tx.val)
      ((d5FullCode.take 16).drop 13) rfl rfl rfl rfl
      (by rw [fullStartCursor_d5Cast_code]; exact d5_code16_split) hno]
    rw [fullGather_prefix13_run_ok_cell plan r pid tx he]
    rfl
  refine ⟨hs, ?_, ?_⟩
  · dsimp only; rw [hpc]; exact herr
  · dsimp only; rw [hp, hpc]; dsimp only [Nested.entry]
    exact unroll_program_segment_run_none_of_effect_err _ _ _ _ τ _ hno herr

/-- **Full-grid exact refusal #1 under raw `Nested.rewrittenLaunchAt` (`all 512 stated-grid
actors`):** for every `plan : Ops.FillPlan`, `env : Launch Unit`, `σ τ : DistState` with
`σ.numRanks = 2`, every rank `r : Fin 2`, producer CTA `pid : Fin 2`, thread `tx : Fin 128`, and
every `e : Int` such that `(τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e`,
both full verbatim `D4Gather.program` and `D5Gather.program` hit exact
`Ops.fillPartitionFragmentRefusal` at statement 12 (`T.clear(C_local)`) with `run τ = none`, before
reaching the statement-18 `T.cast` guard. -/
theorem d4_d5_full_raw_rewrittenLaunchAt_refusal_all_grid
    (plan : Ops.FillPlan) (env : Launch Unit) {σ τ : DistState} (hσ : σ.numRanks = 2)
    (r pid : Fin 2) (tx : Fin 128) {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let L4 := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d4FullCode gatherSignals
    let L5 := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d5FullCode gatherSignals
    let pc4 := Nested.generatedStart a σ d4FullCode gatherSignals
    let pc5 := Nested.generatedStart a σ d5FullCode gatherSignals
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    L4.start a.threadAgent = some pc4 ∧
    (match pc4 with
     | .ok p => (p.effect a.worker lib).run (p.frame τ)
     | .error err => .error err) = .error Ops.fillPartitionFragmentRefusal ∧
    ((L4.program a.threadAgent).segment pc4).run τ = none ∧
    L5.start a.threadAgent = some pc5 ∧
    (match pc5 with
     | .ok p => (p.effect a.worker lib).run (p.frame τ)
     | .error err => .error err) = .error Ops.fillPartitionFragmentRefusal ∧
    ((L5.program a.threadAgent).segment pc5).run τ = none := by
  have hs4 := Nested.rewrittenLaunchAt_start_pre
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d4Full_raw_launchBody (fullGatherThreads_lookup r pid tx) d4Full_raw_uniform
  have hp4 := Nested.rewrittenLaunchAt_program
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d4FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d4Full_raw_launchBody (fullGatherThreads_lookup r pid tx)
  have hs5 := Nested.rewrittenLaunchAt_start_pre
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d5Full_raw_launchBody (fullGatherThreads_lookup r pid tx) d5Full_raw_uniform
  have hp5 := Nested.rewrittenLaunchAt_program
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := d5FullCode)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    d5Full_raw_launchBody (fullGatherThreads_lookup r pid tx)
  have hpc4 : Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ
      d4FullCode gatherSignals =
      .ok (fullStartCursor d4FullCode r.val pid.val tx.val) := by
    rw [d4Full_raw_generatedStart_eq r pid tx σ, d4Raw_initialCursor_ok r pid tx hσ]
  have hpc5 : Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ
      d5FullCode gatherSignals =
      .ok (fullStartCursor d5FullCode r.val pid.val tx.val) := by
    rw [d5Full_raw_generatedStart_eq r pid tx σ, d5Raw_initialCursor_ok r pid tx hσ]
  have hno4 : Macro.anyNestedList
      (Cursor.site (fullStartCursor d4FullCode r.val pid.val tx.val).signals)
      (fullStartCursor d4FullCode r.val pid.val tx.val).code = Bool.false := by
    rw [fullStartCursor_d4Raw_code]; exact d4_code16_no_nested_site
  have hno5 : Macro.anyNestedList
      (Cursor.site (fullStartCursor d5FullCode r.val pid.val tx.val).signals)
      (fullStartCursor d5FullCode r.val pid.val tx.val).code = Bool.false := by
    rw [fullStartCursor_d5Raw_code]; exact d5_code16_no_nested_site
  have herr4 : ((fullStartCursor d4FullCode r.val pid.val tx.val).effect
      (fullGatherArgs r.val pid.val tx.val).worker
      (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
        (fullGatherArgs r.val pid.val tx.val).worker.support
        (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
      ((fullStartCursor d4FullCode r.val pid.val tx.val).frame τ) =
      .error Ops.fillPartitionFragmentRefusal := by
    rw [fullGather_code16_effect_eq plan r pid tx τ
      (fullStartCursor d4FullCode r.val pid.val tx.val) ((d4FullCode.take 16).drop 13)
      rfl rfl rfl rfl (by rw [fullStartCursor_d4Raw_code]; exact d4_code16_split) hno4]
    rw [fullGather_prefix13_run_ok_cell plan r pid tx he]; rfl
  have herr5 : ((fullStartCursor d5FullCode r.val pid.val tx.val).effect
      (fullGatherArgs r.val pid.val tx.val).worker
      (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
        (fullGatherArgs r.val pid.val tx.val).worker.support
        (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
      ((fullStartCursor d5FullCode r.val pid.val tx.val).frame τ) =
      .error Ops.fillPartitionFragmentRefusal := by
    rw [fullGather_code16_effect_eq plan r pid tx τ
      (fullStartCursor d5FullCode r.val pid.val tx.val) ((d5FullCode.take 16).drop 13)
      rfl rfl rfl rfl (by rw [fullStartCursor_d5Raw_code]; exact d5_code16_split) hno5]
    rw [fullGather_prefix13_run_ok_cell plan r pid tx he]; rfl
  refine ⟨hs4, ?_, ?_, hs5, ?_, ?_⟩
  · dsimp only; rw [hpc4]; exact herr4
  · dsimp only; rw [hp4, hpc4]; dsimp only [Nested.entry]
    exact unroll_program_segment_run_none_of_effect_err _ _ _ _ τ _ hno4 herr4
  · dsimp only; rw [hpc5]; exact herr5
  · dsimp only; rw [hp5, hpc5]; dsimp only [Nested.entry]
    exact unroll_program_segment_run_none_of_effect_err _ _ _ _ τ _ hno5 herr5

private theorem rewrittenLaunchAt_nonparticipant_start_and_segment
    (plan : Ops.FillPlan) (env : Launch Unit) (σ τ : DistState)
    (body : List Statement)
    (hlb : Nested.launchBody [] body = .ok (none, body))
    (hu : ThreadReturn.uniformCheck body = .ok ())
    {actor : Agent} (hnone : fullGatherThreads actor = none) :
    let L := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] body gatherSignals
    L.start actor = none ∧
    ∀ pc, ((L.program actor).segment pc).run τ = none := by
  refine ⟨?_, fun pc => ?_⟩
  · simp [Nested.rewrittenLaunchAt, hlb, Nested.withAllocs, Nested.threadLaunchAt, hu, hnone]
  · simp [Nested.rewrittenLaunchAt, hlb, Nested.withAllocs, Nested.threadLaunchAt,
      Unroll.threadLaunchLib, hnone]
    rfl

private theorem grid_actor_segment_run_none_any_state
    (plan : Ops.FillPlan) (env : Launch Unit) (σ τ : DistState)
    (body : List Statement)
    (hlb : Nested.launchBody [] body = .ok (none, body))
    (hu : ThreadReturn.uniformCheck body = .ok ())
    (r pid : Fin 2) (tx : Fin 128)
    (hgen : Nested.generatedStart (fullGatherArgs r.val pid.val tx.val) σ body gatherSignals =
      (fullGatherArgs r.val pid.val tx.val).initialCursor σ body gatherSignals)
    (hok : σ.numRanks = 2 →
      (fullGatherArgs r.val pid.val tx.val).initialCursor σ body gatherSignals =
        .ok (fullStartCursor body r.val pid.val tx.val))
    (hcode : ∃ rest, (fullStartCursor body r.val pid.val tx.val).code = d4FullCode.take 13 ++ rest)
    (hno : Macro.anyNestedList
      (Cursor.site (fullStartCursor body r.val pid.val tx.val).signals)
      (fullStartCursor body r.val pid.val tx.val).code = Bool.false) :
    let a := fullGatherArgs r.val pid.val tx.val
    let L := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] body gatherSignals
    let pc0 := Nested.generatedStart a σ body gatherSignals
    L.start a.threadAgent = some pc0 ∧
    ((L.program a.threadAgent).segment pc0).run τ = none ∧
    (if σ.numRanks ≠ 2 then
       pc0 = .error "ScaleArgs.numRanks differs from DistState.numRanks"
     else
       let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
       match (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int with
       | none =>
         (match pc0 with | .ok p => (p.effect a.worker lib).run (p.frame τ) | .error e => .error e) =
           .error "buffer cell is not an integer"
       | some _ =>
         (match pc0 with | .ok p => (p.effect a.worker lib).run (p.frame τ) | .error e => .error e) =
           .error Ops.fillPartitionFragmentRefusal) := by
  have hs := Nested.rewrittenLaunchAt_start_pre
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := body)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    hlb (fullGatherThreads_lookup r pid tx) hu
  have hp := Nested.rewrittenLaunchAt_program
    (plan := plan) (env := env) (σ := σ)
    (threads := fullGatherThreads) (outer := []) (body := body)
    (signals := gatherSignals) (floats := none) (a := fullGatherArgs r.val pid.val tx.val)
    hlb (fullGatherThreads_lookup r pid tx)
  refine ⟨hs, ?_, ?_⟩
  · dsimp only
    rw [hp, hgen]
    dsimp only [Nested.entry]
    by_cases hnr : σ.numRanks = 2
    · rw [hok hnr]
      rcases hcode with ⟨rest, hcode⟩
      cases hcell : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int with
      | none =>
        have herr : ((fullStartCursor body r.val pid.val tx.val).effect
            (fullGatherArgs r.val pid.val tx.val).worker
            (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
              (fullGatherArgs r.val pid.val tx.val).worker.support
              (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
            ((fullStartCursor body r.val pid.val tx.val).frame τ) =
            .error "buffer cell is not an integer" := by
          rw [fullGather_code16_effect_eq plan r pid tx τ
            (fullStartCursor body r.val pid.val tx.val) rest rfl rfl rfl rfl hcode hno]
          rw [fullGather_prefix13_run_err_cell plan r pid tx hcell]; rfl
        exact unroll_program_segment_run_none_of_effect_err _ _ _ _ τ _ hno herr
      | some e =>
        have herr : ((fullStartCursor body r.val pid.val tx.val).effect
            (fullGatherArgs r.val pid.val tx.val).worker
            (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
              (fullGatherArgs r.val pid.val tx.val).worker.support
              (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
            ((fullStartCursor body r.val pid.val tx.val).frame τ) =
            .error Ops.fillPartitionFragmentRefusal := by
          rw [fullGather_code16_effect_eq plan r pid tx τ
            (fullStartCursor body r.val pid.val tx.val) rest rfl rfl rfl rfl hcode hno]
          rw [fullGather_prefix13_run_ok_cell plan r pid tx hcell]; rfl
        exact unroll_program_segment_run_none_of_effect_err _ _ _ _ τ _ hno herr
    · rw [initialCursor_full_err r pid tx hnr body]
      rfl
  · dsimp only
    by_cases hnr : σ.numRanks = 2
    · simp only [hnr, ne_eq, not_true_eq_false, ↓reduceIte]
      rw [hgen, hok hnr]
      rcases hcode with ⟨rest, hcode⟩
      cases hcell : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int with
      | none =>
        dsimp only
        rw [fullGather_code16_effect_eq plan r pid tx τ
          (fullStartCursor body r.val pid.val tx.val) rest rfl rfl rfl rfl hcode hno]
        rw [fullGather_prefix13_run_err_cell plan r pid tx hcell]; rfl
      | some e =>
        dsimp only
        rw [fullGather_code16_effect_eq plan r pid tx τ
          (fullStartCursor body r.val pid.val tx.val) rest rfl rfl rfl rfl hcode hno]
        rw [fullGather_prefix13_run_ok_cell plan r pid tx hcell]; rfl
    · simp only [hnr, ne_eq, not_false_eq_true, ↓reduceIte]
      rw [hgen, initialCursor_full_err r pid tx hnr body]

/-- **Universal arbitrary-actor, arbitrary-state fail-closed refusal under
`CastRewrite.rewrittenLaunchAtWithCast`:**
with NO assumptions on `actor : Agent` or `σ τ : DistState`, on both full verbatim
`D4Gather.program` and `D5Gather.program` under `fullGatherThreads`:
1. Every non-grid actor (`fullGatherThreads actor = none`) is not a launch participant
   (`L.start actor = none`) and has `((L.program actor).segment pc).run τ = none` for every `pc`.
2. Every stated-grid actor `(r, pid, tx)` (`r, pid : Fin 2`, `tx : Fin 128`) has
   `L.start a.threadAgent = some pc0` and `((L.program a.threadAgent).segment pc0).run τ = none`,
   failing closed at exactly one of three points:
   - `σ.numRanks ≠ 2` → startup error `"ScaleArgs.numRanks differs from DistState.numRanks"`,
   - `σ.numRanks = 2` and `expert_index[pid]` on rank `r` is not an `int32` cell → statement 11
     error `"buffer cell is not an integer"`,
   - `σ.numRanks = 2` and `expert_index[pid]` on rank `r` holds an `int32` cell → statement 12
     error `Ops.fillPartitionFragmentRefusal`.
3. Consequently, for EVERY `actor : Agent` and EVERY `pc` with `L.start actor = some pc`,
   `((L.program actor).segment pc).run τ = none`. -/
theorem d4_d5_full_rewrittenLaunchAtWithCast_refusal_all_actors_all_states
    (plan : Ops.FillPlan) (env : Launch Unit) (σ τ : DistState) :
    let L4 := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d4FullCode gatherSignals
    let L5 := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d5FullCode gatherSignals
    (∀ actor, fullGatherThreads actor = none →
      L4.start actor = none ∧ (∀ pc, ((L4.program actor).segment pc).run τ = none) ∧
      L5.start actor = none ∧ (∀ pc, ((L5.program actor).segment pc).run τ = none)) ∧
    (∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      let pc4 := Nested.generatedStart a σ (CastRewrite.rewriteCastL d4FullCode) gatherSignals
      let pc5 := Nested.generatedStart a σ (CastRewrite.rewriteCastL d5FullCode) gatherSignals
      L4.start a.threadAgent = some pc4 ∧
      ((L4.program a.threadAgent).segment pc4).run τ = none ∧
      L5.start a.threadAgent = some pc5 ∧
      ((L5.program a.threadAgent).segment pc5).run τ = none) ∧
    (∀ actor pc, L4.start actor = some pc → ((L4.program actor).segment pc).run τ = none) ∧
    (∀ actor pc, L5.start actor = some pc → ((L5.program actor).segment pc).run τ = none) := by
  have hnon4 : ∀ actor, fullGatherThreads actor = none →
      (CastRewrite.rewrittenLaunchAtWithCast plan env σ fullGatherThreads [] d4FullCode
        gatherSignals).start actor = none ∧
      ∀ pc, (((CastRewrite.rewrittenLaunchAtWithCast plan env σ fullGatherThreads [] d4FullCode
        gatherSignals).program actor).segment pc).run τ = none :=
    fun actor hnone => rewrittenLaunchAt_nonparticipant_start_and_segment plan env σ τ
      (CastRewrite.rewriteCastL d4FullCode) d4Full_launchBody d4Full_uniform hnone
  have hnon5 : ∀ actor, fullGatherThreads actor = none →
      (CastRewrite.rewrittenLaunchAtWithCast plan env σ fullGatherThreads [] d5FullCode
        gatherSignals).start actor = none ∧
      ∀ pc, (((CastRewrite.rewrittenLaunchAtWithCast plan env σ fullGatherThreads [] d5FullCode
        gatherSignals).program actor).segment pc).run τ = none :=
    fun actor hnone => rewrittenLaunchAt_nonparticipant_start_and_segment plan env σ τ
      (CastRewrite.rewriteCastL d5FullCode) d5Full_launchBody d5Full_uniform hnone
  have hgrid4 : ∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      let L4 := CastRewrite.rewrittenLaunchAtWithCast plan env σ
        fullGatherThreads [] d4FullCode gatherSignals
      let pc4 := Nested.generatedStart a σ (CastRewrite.rewriteCastL d4FullCode) gatherSignals
      L4.start a.threadAgent = some pc4 ∧
      ((L4.program a.threadAgent).segment pc4).run τ = none := by
    intro r pid tx
    have h := grid_actor_segment_run_none_any_state plan env σ τ
      (CastRewrite.rewriteCastL d4FullCode) d4Full_launchBody d4Full_uniform r pid tx
      (d4Full_cast_generatedStart_eq r pid tx σ)
      (fun hσ => d4Cast_initialCursor_ok r pid tx hσ)
      ⟨(d4FullCode.take 16).drop 13, by rw [fullStartCursor_d4Cast_code]; exact d4_code16_split⟩
      (by rw [fullStartCursor_d4Cast_code]; exact d4_code16_no_nested_site)
    exact ⟨h.1, h.2.1⟩
  have hgrid5 : ∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      let L5 := CastRewrite.rewrittenLaunchAtWithCast plan env σ
        fullGatherThreads [] d5FullCode gatherSignals
      let pc5 := Nested.generatedStart a σ (CastRewrite.rewriteCastL d5FullCode) gatherSignals
      L5.start a.threadAgent = some pc5 ∧
      ((L5.program a.threadAgent).segment pc5).run τ = none := by
    intro r pid tx
    have h := grid_actor_segment_run_none_any_state plan env σ τ
      (CastRewrite.rewriteCastL d5FullCode) d5Full_launchBody d5Full_uniform r pid tx
      (d5Full_cast_generatedStart_eq r pid tx σ)
      (fun hσ => d5Cast_initialCursor_ok r pid tx hσ)
      ⟨(d5FullCode.take 16).drop 13, by rw [fullStartCursor_d5Cast_code]; exact d5_code16_split⟩
      (by rw [fullStartCursor_d5Cast_code]; exact d5_code16_no_nested_site)
    exact ⟨h.1, h.2.1⟩
  refine ⟨fun actor hnone => ⟨(hnon4 actor hnone).1, (hnon4 actor hnone).2,
      (hnon5 actor hnone).1, (hnon5 actor hnone).2⟩,
    fun r pid tx => ⟨(hgrid4 r pid tx).1, (hgrid4 r pid tx).2,
      (hgrid5 r pid tx).1, (hgrid5 r pid tx).2⟩,
    ?_, ?_⟩
  · intro actor pc hstart
    cases hft : fullGatherThreads actor with
    | none =>
      rw [(hnon4 actor hft).1] at hstart
      cases hstart
    | some a =>
      obtain ⟨r, pid, tx, rfl, rfl⟩ := fullGatherThreads_eq_some hft
      have h := hgrid4 r pid tx
      rw [h.1] at hstart
      cases hstart
      exact h.2
  · intro actor pc hstart
    cases hft : fullGatherThreads actor with
    | none =>
      rw [(hnon5 actor hft).1] at hstart
      cases hstart
    | some a =>
      obtain ⟨r, pid, tx, rfl, rfl⟩ := fullGatherThreads_eq_some hft
      have h := hgrid5 r pid tx
      rw [h.1] at hstart
      cases hstart
      exact h.2

/-- **Universal arbitrary-actor, arbitrary-state fail-closed refusal under raw
`Nested.rewrittenLaunchAt`:**
with NO assumptions on `actor : Agent` or `σ τ : DistState`, on both full verbatim
`D4Gather.program` and `D5Gather.program` under `fullGatherThreads`:
1. Every non-grid actor has `L.start actor = none` and `((L.program actor).segment pc).run τ = none`
   for every `pc`.
2. Every stated-grid actor `(r, pid, tx)` (`r, pid : Fin 2`, `tx : Fin 128`) has
   `L.start a.threadAgent = some pc0` and `((L.program a.threadAgent).segment pc0).run τ = none`.
3. For EVERY `actor : Agent` and EVERY `pc` with `L.start actor = some pc`,
   `((L.program actor).segment pc).run τ = none`. -/
theorem d4_d5_full_raw_rewrittenLaunchAt_refusal_all_actors_all_states
    (plan : Ops.FillPlan) (env : Launch Unit) (σ τ : DistState) :
    let L4 := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d4FullCode gatherSignals
    let L5 := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d5FullCode gatherSignals
    (∀ actor, fullGatherThreads actor = none →
      L4.start actor = none ∧ (∀ pc, ((L4.program actor).segment pc).run τ = none) ∧
      L5.start actor = none ∧ (∀ pc, ((L5.program actor).segment pc).run τ = none)) ∧
    (∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      let pc4 := Nested.generatedStart a σ d4FullCode gatherSignals
      let pc5 := Nested.generatedStart a σ d5FullCode gatherSignals
      L4.start a.threadAgent = some pc4 ∧
      ((L4.program a.threadAgent).segment pc4).run τ = none ∧
      L5.start a.threadAgent = some pc5 ∧
      ((L5.program a.threadAgent).segment pc5).run τ = none) ∧
    (∀ actor pc, L4.start actor = some pc → ((L4.program actor).segment pc).run τ = none) ∧
    (∀ actor pc, L5.start actor = some pc → ((L5.program actor).segment pc).run τ = none) := by
  have hnon4 : ∀ actor, fullGatherThreads actor = none →
      (Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d4FullCode
        gatherSignals).start actor = none ∧
      ∀ pc, (((Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d4FullCode
        gatherSignals).program actor).segment pc).run τ = none :=
    fun actor hnone => rewrittenLaunchAt_nonparticipant_start_and_segment plan env σ τ
      d4FullCode d4Full_raw_launchBody d4Full_raw_uniform hnone
  have hnon5 : ∀ actor, fullGatherThreads actor = none →
      (Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d5FullCode
        gatherSignals).start actor = none ∧
      ∀ pc, (((Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d5FullCode
        gatherSignals).program actor).segment pc).run τ = none :=
    fun actor hnone => rewrittenLaunchAt_nonparticipant_start_and_segment plan env σ τ
      d5FullCode d5Full_raw_launchBody d5Full_raw_uniform hnone
  have hgrid4 : ∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      let L4 := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d4FullCode gatherSignals
      let pc4 := Nested.generatedStart a σ d4FullCode gatherSignals
      L4.start a.threadAgent = some pc4 ∧
      ((L4.program a.threadAgent).segment pc4).run τ = none := by
    intro r pid tx
    have h := grid_actor_segment_run_none_any_state plan env σ τ
      d4FullCode d4Full_raw_launchBody d4Full_raw_uniform r pid tx
      (d4Full_raw_generatedStart_eq r pid tx σ)
      (fun hσ => d4Raw_initialCursor_ok r pid tx hσ)
      ⟨(d4FullCode.take 16).drop 13, by rw [fullStartCursor_d4Raw_code]; exact d4_code16_split⟩
      (by rw [fullStartCursor_d4Raw_code]; exact d4_code16_no_nested_site)
    exact ⟨h.1, h.2.1⟩
  have hgrid5 : ∀ (r pid : Fin 2) (tx : Fin 128),
      let a := fullGatherArgs r.val pid.val tx.val
      let L5 := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d5FullCode gatherSignals
      let pc5 := Nested.generatedStart a σ d5FullCode gatherSignals
      L5.start a.threadAgent = some pc5 ∧
      ((L5.program a.threadAgent).segment pc5).run τ = none := by
    intro r pid tx
    have h := grid_actor_segment_run_none_any_state plan env σ τ
      d5FullCode d5Full_raw_launchBody d5Full_raw_uniform r pid tx
      (d5Full_raw_generatedStart_eq r pid tx σ)
      (fun hσ => d5Raw_initialCursor_ok r pid tx hσ)
      ⟨(d5FullCode.take 16).drop 13, by rw [fullStartCursor_d5Raw_code]; exact d5_code16_split⟩
      (by rw [fullStartCursor_d5Raw_code]; exact d5_code16_no_nested_site)
    exact ⟨h.1, h.2.1⟩
  refine ⟨fun actor hnone => ⟨(hnon4 actor hnone).1, (hnon4 actor hnone).2,
      (hnon5 actor hnone).1, (hnon5 actor hnone).2⟩,
    fun r pid tx => ⟨(hgrid4 r pid tx).1, (hgrid4 r pid tx).2,
      (hgrid5 r pid tx).1, (hgrid5 r pid tx).2⟩,
    ?_, ?_⟩
  · intro actor pc hstart
    cases hft : fullGatherThreads actor with
    | none =>
      rw [(hnon4 actor hft).1] at hstart
      cases hstart
    | some a =>
      obtain ⟨r, pid, tx, rfl, rfl⟩ := fullGatherThreads_eq_some hft
      have h := hgrid4 r pid tx
      rw [h.1] at hstart
      cases hstart
      exact h.2
  · intro actor pc hstart
    cases hft : fullGatherThreads actor with
    | none =>
      rw [(hnon5 actor hft).1] at hstart
      cases hstart
    | some a =>
      obtain ⟨r, pid, tx, rfl, rfl⟩ := fullGatherThreads_eq_some hft
      have h := hgrid5 r pid tx
      rw [h.1] at hstart
      cases hstart
      exact h.2

private theorem no_step_from_initial_of_all_start_none {P : Type} (L : Launch P) (σ : DistState)
    (hnone : ∀ actor pc, L.start actor = some pc → ((L.program actor).segment pc).run σ = none) :
    ∀ c s', ¬ Dist.step L (L.initial σ) c s' := by
  intro c s' hstep
  cases hstep with
  | segment atPC code _ _ success =>
    simp only [Launch.initial, Option.map_eq_some_iff] at atPC
    obtain ⟨pc0, hstart, hpc0⟩ := atPC
    cases hpc0
    rw [code] at success
    dsimp only [Launch.initial] at success
    rw [hnone _ _ hstart] at success
    cases success
  | fire atPC _ _ =>
    simp only [Launch.initial, Option.map_eq_some_iff] at atPC
    obtain ⟨_, _, hpc0⟩ := atPC
    cases hpc0
  | deliver outstanding _ _ _ _ _ _ =>
    simp [Launch.initial] at outstanding

/-- **Unconditional non-progress from `L.initial σ` across every actor, every scheduler choice, and
every `σ : DistState`:**
under `fullGatherThreads`, neither `CastRewrite.rewrittenLaunchAtWithCast` nor raw
`Nested.rewrittenLaunchAt` on full verbatim `D4Gather.program` or `D5Gather.program` admits any
`Dist.step` from `L.initial σ`. -/
theorem d4_d5_full_no_step_all_actors_all_states
    (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState) :
    let L4c := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d4FullCode gatherSignals
    let L5c := CastRewrite.rewrittenLaunchAtWithCast plan env σ
      fullGatherThreads [] d5FullCode gatherSignals
    let L4r := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d4FullCode gatherSignals
    let L5r := Nested.rewrittenLaunchAt plan env σ fullGatherThreads [] d5FullCode gatherSignals
    (∀ c s', ¬ Dist.step L4c (L4c.initial σ) c s') ∧
    (∀ c s', ¬ Dist.step L5c (L5c.initial σ) c s') ∧
    (∀ c s', ¬ Dist.step L4r (L4r.initial σ) c s') ∧
    (∀ c s', ¬ Dist.step L5r (L5r.initial σ) c s') := by
  have hc := d4_d5_full_rewrittenLaunchAtWithCast_refusal_all_actors_all_states plan env σ σ
  have hr := d4_d5_full_raw_rewrittenLaunchAt_refusal_all_actors_all_states plan env σ σ
  exact ⟨no_step_from_initial_of_all_start_none _ σ hc.2.2.1,
    no_step_from_initial_of_all_start_none _ σ hc.2.2.2,
    no_step_from_initial_of_all_start_none _ σ hr.2.2.1,
    no_step_from_initial_of_all_start_none _ σ hr.2.2.2⟩

/-- **Full-grid exact refusal #2 (statement 13 `T.Pipelined` global-to-shared `T.copy`):**
for every `plan : Ops.FillPlan`, every `σ τ : DistState` with `σ.numRanks = 2`, every stated-grid
actor `(r, pid, tx)` (`r, pid : Fin 2`, `tx : Fin 128`), and every in-bounds expert index
`e : Fin 2` (`(τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some (Int.ofNat e.val)`),
after statements `0..11` succeed and `ko = 0`, the verbatim `T.copy(B[expert_id, ...], B_shared)`
of both `D4Gather.program` and `D5Gather.program` fails closed in `Ops.threadLibraryAt` with
`Ops.threadCopyRefusal`. -/
theorem d4_d5_pipelined_copyB_refusal_all_grid (plan : Ops.FillPlan)
    {σ τ : DistState} (hσ : σ.numRanks = 2)
    (r pid : Fin 2) (tx : Fin 128) (e : Fin 2)
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int =
      some (Int.ofNat e.val)) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let runCopyB (code : List Statement) : Except String Expr.Frame :=
      match pipelinedCopyBStmt code with
      | none => Except.error "missing copyB"
      | some sCopy =>
        match a.initialCursor σ
          (code.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy]) gatherSignals with
        | .ok p => (p.effect a.worker lib).run (p.frame τ)
        | .error err => Except.error err
    (match runCopyB d4FullCode with | .error err => some err | .ok _ => none) =
      some Ops.threadCopyRefusal ∧
    (match runCopyB d5FullCode with | .error err => some err | .ok _ => none) =
      some Ops.threadCopyRefusal := by
  have h12eq : d5FullCode.take 12 = d4FullCode.take 12 := d4_d5_take12_eq
  have hcopyEq : pipelinedCopyBStmt d5FullCode = pipelinedCopyBStmt d4FullCode := d4_d5_copyB_eq
  cases hsCopy : pipelinedCopyBStmt d4FullCode with
  | none =>
    have : pipelinedCopyBStmt d4FullCode ≠ none := by decide
    exact absurd hsCopy this
  | some sCopy =>
    have hsCopyVal : sCopy = (pipelinedCopyBStmt d4FullCode).getD .breakLoop := by
      rw [hsCopy]; rfl
    have hlow : (fullGatherArgs r.val pid.val tx.val).initialCursor σ
        (d4FullCode.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy])
        gatherSignals =
        .ok (Cursor.start (fullGatherInitFrame r.val pid.val σ)
          (d4FullCode.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy])
          gatherSignals) := by
      simp only [ScaleArgs.initialCursor, fullGatherArgs_toExecFrame_ok r pid tx hσ,
        bind, Except.bind, pure, Except.pure]
      rw [hsCopyVal, lowerBody_d4CopyB r pid tx]
    have hlp : (Cursor.start (fullGatherInitFrame r.val pid.val σ)
        (d4FullCode.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy])
        gatherSignals).localPrefix =
        .ok (d4FullCode.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy]) := by
      rw [hsCopyVal]
      exact d4_copyB_localPrefix (fullGatherInitFrame r.val pid.val σ)
    have hnarrow : (Int32.ofInt (Int.ofNat e.val)).toInt = Int.ofNat e.val := by
      fin_cases e <;> rfl
    have htail : (stmtsFx (fullGatherArgs r.val pid.val tx.val).worker
        [Statement.assign (.variable `ko) (.integer 0), sCopy]
        (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
          (fullGatherArgs r.val pid.val tx.val).worker.support
          (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
        (fullGatherAfter12Frame r.val pid.val τ (Int.ofNat e.val)) =
        .error Ops.threadCopyRefusal := by
      rw [hsCopyVal]
      fin_cases r <;> fin_cases pid <;> fin_cases e <;> rfl'
    have hrun : ((Cursor.start (fullGatherInitFrame r.val pid.val σ)
        (d4FullCode.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy])
        gatherSignals).effect (fullGatherArgs r.val pid.val tx.val).worker
        (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
          (fullGatherArgs r.val pid.val tx.val).worker.support
          (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
        ((Cursor.start (fullGatherInitFrame r.val pid.val σ)
          (d4FullCode.take 12 ++ [Statement.assign (.variable `ko) (.integer 0), sCopy])
          gatherSignals).frame τ) =
        .error Ops.threadCopyRefusal := by
      rw [cursor_start_effect_run _ _ r.val pid.val σ τ _ hlp, stmtsFx_append_run,
        fullGather_prefix12_run_ok plan r pid tx he, hnarrow]
      simp only [bind, Except.bind]
      exact htail
    dsimp only
    rw [hcopyEq, h12eq, hsCopy]
    dsimp only
    rw [hlow]
    dsimp only
    rw [hrun]
    exact ⟨rfl, rfl⟩

/-- **Full-grid exact refusal #3 (statement 14 fragment-to-shared `T.copy(C_local, C_shared)`):**
for every `plan : Ops.FillPlan`, every `σ τ : DistState` with `σ.numRanks = 2`, every stated-grid
actor `(r, pid, tx)` (`r, pid : Fin 2`, `tx : Fin 128`), and every `e : Int` such that
`(τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e`, statement 14 of both
`D4Gather.program` and `D5Gather.program` fails closed in `Ops.threadLibraryAt` with
`Ops.threadCopyRefusal`. -/
theorem d4_d5_epilogue_copyC_refusal_all_grid (plan : Ops.FillPlan)
    {σ τ : DistState} (hσ : σ.numRanks = 2)
    (r pid : Fin 2) (tx : Fin 128) {e : Int}
    (he : (τ.cell ⟨.global r.val, ⟨"expert_index"⟩, pid.val⟩).readAs .int = some e) :
    let a := fullGatherArgs r.val pid.val tx.val
    let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let runCopyC (code : List Statement) : Except String Expr.Frame :=
      match code[14]? with
      | none => Except.error "missing copyC"
      | some sCopy =>
        match a.initialCursor σ (code.take 12 ++ [sCopy]) gatherSignals with
        | .ok p => (p.effect a.worker lib).run (p.frame τ)
        | .error err => Except.error err
    (match runCopyC d4FullCode with | .error err => some err | .ok _ => none) =
      some Ops.threadCopyRefusal ∧
    (match runCopyC d5FullCode with | .error err => some err | .ok _ => none) =
      some Ops.threadCopyRefusal := by
  have hpre := fullGather_prefix12_run_ok plan r pid tx he
  generalize (Int32.ofInt e).toInt = eid at hpre
  have h14d4 : d4FullCode[14]? = some (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) :=
    d4_d5_bind_threadBody_ok.2.2.2.2.2.2.2.2.1
  have h14d5 : d5FullCode[14]? = some (.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]) :=
    d4_d5_bind_threadBody_ok.2.2.2.2.2.2.2.2.2
  have hlow := d4CopyC_initialCursor_ok r pid tx hσ
  have hlp := d4_copyC_localPrefix (fullGatherInitFrame r.val pid.val σ)
  have htail := fullGather_copyC_tail_err plan r pid tx τ eid
  have hrun : ((Cursor.start (fullGatherInitFrame r.val pid.val σ)
      (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
      gatherSignals).effect (fullGatherArgs r.val pid.val tx.val).worker
      (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
        (fullGatherArgs r.val pid.val tx.val).worker.support
        (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run
      ((Cursor.start (fullGatherInitFrame r.val pid.val σ)
        (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
        gatherSignals).frame τ) =
      .error Ops.threadCopyRefusal := by
    rw [cursor_start_effect_run _ _ r.val pid.val σ τ _ hlp, stmtsFx_append_run, hpre]
    simp only [bind, Except.bind]
    exact htail
  have hd4 :
      (match
        (match (fullGatherArgs r.val pid.val tx.val).initialCursor σ
            (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
            gatherSignals with
         | .ok p =>
           (p.effect (fullGatherArgs r.val pid.val tx.val).worker
             (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
               (fullGatherArgs r.val pid.val tx.val).worker.support
               (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run (p.frame τ)
         | .error err => Except.error err) with
       | .error err => some err
       | .ok _ => none) =
      some Ops.threadCopyRefusal := by
    cases h1 : (fullGatherArgs r.val pid.val tx.val).initialCursor σ
        (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
        gatherSignals with
    | error _ => rw [h1] at hlow; cases hlow
    | ok p =>
      dsimp only
      rw [h1] at hlow
      have hp : p = Cursor.start (fullGatherInitFrame r.val pid.val σ)
          (d4FullCode.take 12 ++ [.invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]])
          gatherSignals := Except.ok.inj hlow
      have hrun' : (p.effect (fullGatherArgs r.val pid.val tx.val).worker
          (Ops.threadLibraryAt (fullGatherArgs r.val pid.val tx.val).worker.mode
            (fullGatherArgs r.val pid.val tx.val).worker.support
            (fullGatherArgs r.val pid.val tx.val).worker.rounding plan)).run (p.frame τ) =
          .error Ops.threadCopyRefusal := by
        rw [hp]; exact hrun
      rw [hrun']
  refine ⟨?_, ?_⟩
  · dsimp only; rw [h14d4]; exact hd4
  · dsimp only; rw [h14d5, d4_d5_take12_eq]; exact hd4

/-! ## 2. Restatement of `#3138`'s D5 Launch Theorems for `d4LaunchBody` (`d4LaunchBody = d5LaunchBody`) -/

/-- `GeneratedGatherCast.d4LaunchBody` and `GeneratedGatherCast.d5LaunchBody` are syntactically
identical (`rfl`). Section 2 restates `#3138`'s D5 `CastRewrite.rewrittenLaunchAtWithCast` theorems
for `d4LaunchBody` using this equality. -/
theorem d4_d5_launchBody_eq : d4LaunchBody = d5LaunchBody :=
  rfl

private def cta0 : Cta := ⟨0, [0]⟩
private def counterAddr0 : Addr := ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
private def flagAddr0 : Addr := ⟨.global 0, ⟨"gemm_done_flag"⟩, 0⟩

private def d4FragArgs : ScaleArgs :=
  { rank := 0
    numRanks := 1
    cta := cta0
    grid := [1]
    binders := [`pid]
    threads := [128, 1, 1]
    threadCoord := [0, 0, 0]
    signalRegion := fun p => if p = flagAddr0 then some .int32 else none
    tensors := [
      (`gemm_counter, mkGlobalBuf 0 "gemm_counter" [1] .nat),
      (`gemm_done_flag, mkGlobalBuf 0 "gemm_done_flag" [1] .int)
    ]
    support := Ops.supportConservative }

private def d4FragArgsIntCounter : ScaleArgs :=
  { d4FragArgs with
    signalRegion := fun p => if p = flagAddr0 || p = counterAddr0 then some .int32 else none
    tensors := [
      (`gemm_counter, mkGlobalBuf 0 "gemm_counter" [1] .int),
      (`gemm_done_flag, mkGlobalBuf 0 "gemm_done_flag" [1] .int)
    ] }

private def σ1 : DistState := DistState.single default

private def d4FragRewrittenExpected : List Statement :=
  [.assign (.variable `group_id) (.integer 0),
   .assign (.variable `tiles_per_group) (.integer 4),
   qualifiedAtomAddStmt,
   .branch (.binary .eq (CastRewrite.castInt32Expr (.ident `old_cnt))
              (.binary .sub (.ident `tiles_per_group) (.integer 1)))
     [verbatimDoneFlagSt, verbatimCounterResetSt] []]

private theorem d4Frag_rewriteCastL :
    CastRewrite.rewriteCastL d4LaunchBody = d4FragRewrittenExpected := by
  have hbody : d4LaunchBody =
      [.assign (.variable `group_id) (.integer 0),
       .assign (.variable `tiles_per_group) (.integer 4)] ++ d4ExecBody := by
    rfl'
  rw [hbody]
  simp [d4_castRewrite_eq, d4FragRewrittenExpected,
    CastRewrite.rewriteCastL, CastRewrite.rewriteCastS, CastRewrite.rewriteCastPlace,
    CastRewrite.rewriteCastV]

private theorem d4Frag_launchBody :
    Nested.launchBody [] (CastRewrite.rewriteCastL d4LaunchBody) =
      .ok (none, d4FragRewrittenExpected) := by
  rw [d4Frag_rewriteCastL]
  rfl

private theorem d4Frag_uniform :
    ThreadReturn.uniformCheck d4FragRewrittenExpected = .ok () := by
  decide +kernel

private theorem d4Frag_preLower_id (a : ScaleArgs) :
    Nested.preLowerBody a d4FragRewrittenExpected = .ok d4FragRewrittenExpected := by
  apply Nested.preLowerBodyWith_id_of_shadowed [] a (by decide +kernel)
  · have hempty : Nested.arithIdxNamesStmts d4FragRewrittenExpected = [] := by decide +kernel
    rw [hempty]
    rfl
  · decide +kernel

private def d4FragStart : Except String Cursor :=
  d4FragArgs.initialCursor σ1 d4FragRewrittenExpected gatherSignals

private def d4FragStartInt : Except String Cursor :=
  d4FragArgsIntCounter.initialCursor σ1 d4FragRewrittenExpected gatherSignals

private theorem d4FragLaunch_start (plan : Ops.FillPlan) (env : Launch Unit) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σ1
      (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).start d4FragArgs.threadAgent =
      some d4FragStart := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ1)
    (threads := singleThread d4FragArgs) (outer := []) (body := d4LaunchBody)
    (signals := gatherSignals) (floats := none) (a := d4FragArgs)
    d4Frag_launchBody (by simp [singleThread]) d4Frag_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (d4Frag_preLower_id d4FragArgs)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

private theorem d4FragLaunchInt_start (plan : Ops.FillPlan) (env : Launch Unit) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σ1
      (singleThread d4FragArgsIntCounter) [] d4LaunchBody gatherSignals).start
      d4FragArgsIntCounter.threadAgent = some d4FragStartInt := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ1)
    (threads := singleThread d4FragArgsIntCounter) (outer := []) (body := d4LaunchBody)
    (signals := gatherSignals) (floats := none) (a := d4FragArgsIntCounter)
    d4Frag_launchBody (by simp [singleThread]) d4Frag_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (d4Frag_preLower_id d4FragArgsIntCounter)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

private def atomAddEventInfo (old : MemCell) (n : Next (Except String Cursor)) :
    Option (Agent × Event × MemCell) :=
  match n with
  | .emitGroup ⟨a, e, .update f⟩ [] _ => some (a, e, f old)
  | _ => none

private def storeStepInfo (n : Next (Except String Cursor)) :
    Option (Agent × Event × MemCell × Option (List Statement)) :=
  match n with
  | .emitGroup ⟨a, e, .store c⟩ [] k => some (a, e, c, (k []).toOption.map (·.todo))
  | _ => none

private def stepCont (res : List (Option MemCell)) (n : Next (Except String Cursor)) :
    Except String Cursor :=
  match n with
  | .emitGroup _ [] k => k res
  | _ => .error "expected single-event emitGroup"

private def isFinish : Next (Except String Cursor) → Bool
  | .finish => Bool.true
  | _ => Bool.false

private def cursorLookup (n : Name) : Except String Cursor → Option Expr.Scalar
  | .ok c => c.names.lookup n
  | .error _ => none

/-- Extracted `D4Gather` sync sub-body (`d4LaunchBody`), last-arriver arm
(`old = 3`), driven directly through `CastRewrite.rewrittenLaunchAtWithCast` (closing `#3138`'s D4
launch-constructor gap). -/
theorem d4_last_arriver_rewrittenLaunchAtWithCast (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ1
      (singleThread d4FragArgs) [] d4LaunchBody gatherSignals
    let prog := L.program d4FragArgs.threadAgent
    let next1 := prog.next d4FragStart σ1
    let pc1 := stepCont [some (MemCell.of .nat 3)] next1
    L.start d4FragArgs.threadAgent = some d4FragStart ∧
    (prog.segment d4FragStart).run σ1 = some σ1 ∧
    atomAddEventInfo (MemCell.of .nat 3) next1 =
      some (d4FragArgs.threadAgent, .access .update counterAddr0 (.atomic .gpu .acqRel),
        MemCell.of .nat 4) ∧
    cursorLookup `old_cnt pc1 = some (.integer 3) ∧
    (prog.segment pc1).run σ1 = some σ1 ∧
    storeStepInfo (prog.next pc1 σ1) =
      some (d4FragArgs.threadAgent, .access .store flagAddr0 (.atomic .gpu .release),
        MemCell.of .nat 1, some [verbatimCounterResetSt]) := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ1)
    (threads := singleThread d4FragArgs) (outer := []) (body := d4LaunchBody)
    (signals := gatherSignals) (floats := none) (a := d4FragArgs)
    d4Frag_launchBody (by simp [singleThread])
  refine ⟨d4FragLaunch_start plan env, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

/-- Extracted `D4Gather` sync sub-body (`d4LaunchBody`), non-last-arriver arm
(`old = 2`), driven directly through `CastRewrite.rewrittenLaunchAtWithCast`. -/
theorem d4_non_last_arriver_rewrittenLaunchAtWithCast (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ1
      (singleThread d4FragArgs) [] d4LaunchBody gatherSignals
    let prog := L.program d4FragArgs.threadAgent
    let next1 := prog.next d4FragStart σ1
    let pc1 := stepCont [some (MemCell.of .nat 2)] next1
    L.start d4FragArgs.threadAgent = some d4FragStart ∧
    (prog.segment d4FragStart).run σ1 = some σ1 ∧
    cursorLookup `old_cnt pc1 = some (.integer 2) ∧
    (prog.segment pc1).run σ1 = some σ1 ∧
    isFinish (prog.next pc1 σ1) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ1)
    (threads := singleThread d4FragArgs) (outer := []) (body := d4LaunchBody)
    (signals := gatherSignals) (floats := none) (a := d4FragArgs)
    d4Frag_launchBody (by simp [singleThread])
  refine ⟨d4FragLaunch_start plan env, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

/-- Full 3-step `int32`-counter trace to `.finish` of extracted `D4Gather` sync
sub-body (`d4LaunchBody`) through `CastRewrite.rewrittenLaunchAtWithCast`. -/
theorem d4_full_three_step_int32_counter_launch (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ1
      (singleThread d4FragArgsIntCounter) [] d4LaunchBody gatherSignals
    let prog := L.program d4FragArgsIntCounter.threadAgent
    let pc1 := stepCont [some (MemCell.of .nat 3)] (prog.next d4FragStartInt σ1)
    let pc2 := stepCont [] (prog.next pc1 σ1)
    let pc3 := stepCont [] (prog.next pc2 σ1)
    L.start d4FragArgsIntCounter.threadAgent = some d4FragStartInt ∧
    (prog.segment d4FragStartInt).run σ1 = some σ1 ∧
    (prog.segment pc1).run σ1 = some σ1 ∧
    storeStepInfo (prog.next pc1 σ1) =
      some (d4FragArgsIntCounter.threadAgent, .access .store flagAddr0 (.atomic .gpu .release),
        MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc2).run σ1 = some σ1 ∧
    storeStepInfo (prog.next pc2 σ1) =
      some (d4FragArgsIntCounter.threadAgent, .access .store counterAddr0 (.atomic .gpu .relaxed),
        MemCell.of .nat 0, some []) ∧
    (prog.segment pc3).run σ1 = some σ1 ∧
    isFinish (prog.next pc3 σ1) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ1)
    (threads := singleThread d4FragArgsIntCounter) (outer := []) (body := d4LaunchBody)
    (signals := gatherSignals) (floats := none) (a := d4FragArgsIntCounter)
    d4Frag_launchBody (by simp [singleThread])
  refine ⟨d4FragLaunchInt_start plan env, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

/-- Concrete `FootprintSound` witness for `D4Gather` sync sub-body on
`CastRewrite.rewrittenLaunchAtWithCast`. -/
theorem d4_rewrittenLaunchAtWithCast_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread d4FragArgs actor = some a → pc = .ok p →
      Expr.Scoped a.threadAgent p.names) :
    (((CastRewrite.rewrittenLaunchAtWithCast plan env σ1
      (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).program actor).segment
      pc).FootprintSound :=
  d5_rewrittenLaunchAtWithCast_footprintSound plan env actor pc hs

/-- Concrete `program_frame` witness for `D4Gather` sync sub-body on
`CastRewrite.rewrittenLaunchAtWithCast`. -/
theorem d4_rewrittenLaunchAtWithCast_frame (plan : Ops.FillPlan) (env : Launch Unit)
    {p : Cursor} (hs : Expr.Scoped d4FragArgs.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((CastRewrite.rewrittenLaunchAtWithCast plan env σ1
        (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).program
        d4FragArgs.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((CastRewrite.rewrittenLaunchAtWithCast plan env σ1
          (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).program
          d4FragArgs.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal d4FragArgs.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((CastRewrite.rewrittenLaunchAtWithCast plan env σ1
        (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).program
        d4FragArgs.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    ((CastRewrite.rewrittenLaunchAtWithCast plan env σ1
        (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).program
        d4FragArgs.threadAgent).next (.ok p) τ =
      ((CastRewrite.rewrittenLaunchAtWithCast plan env σ1
          (singleThread d4FragArgs) [] d4LaunchBody gatherSignals).program
          d4FragArgs.threadAgent).next (.ok p) σ₁ :=
  d5_rewrittenLaunchAtWithCast_frame plan env hs hrun hag hl

/-! ## 3. Per-Actor Traces from `σ2` on Reassembled Verbatim Index-Math + Sync Tail Through
`CastRewrite.rewrittenLaunchAtWithCast` (`r, s : Fin 2`, `tx ∈ {0, 1}` only, hand-supplied `stepCont [some old]`) -/

mutual
/-- Qualify only the `#2582` projected `atom_add` alias to `T.atom_add` inside
branches (leaving `T.sync_threads`, `T.get_thread_binding`, `if tx == 0:`, `T.cast`, and both
`T.st` stores syntactically untouched). Structural recursion so kernel reduction closes by `rfl'`. -/
def qualifyAtomAddDeepS : Statement → Statement
  | .assign dst (.call `atom_add args) => .assign dst (.call `T.atom_add args)
  | .branch c y n => .branch c (qualifyAtomAddDeepL y) (qualifyAtomAddDeepL n)
  | s => s

/-- Statement-list lifting of `qualifyAtomAddDeepS`. -/
def qualifyAtomAddDeepL : List Statement → List Statement
  | [] => []
  | s :: ss => qualifyAtomAddDeepS s :: qualifyAtomAddDeepL ss
end

/-- Verbatim `D4Gather` index-arithmetic prefix (`0..6`) + synchronization tail
(`16..18`, i.e., `T.sync_threads()`, `tx = T.get_thread_binding(0)`, and `if tx == 0: ...`),
extracted directly from `D4Gather.program.bind concreteBindings` with `SyncCut.declareThreads 128`
and `qualifyAtomAddDeepL` only (omitting only compute-pipeline statements `7..15` whose exact
per-thread refusals are proved in Section 1). -/
def d4IndexAndSyncTail : List Statement :=
  SyncCut.declareThreads 128 :: qualifyAtomAddDeepL (d4FullCode.take 7 ++ d4FullCode.drop 16)

/-- Verbatim `D5Gather` index-arithmetic prefix (`0..6`) + synchronization tail
(`16..18`), extracted directly from `D5Gather.program.bind concreteBindings`. -/
def d5IndexAndSyncTail : List Statement :=
  SyncCut.declareThreads 128 :: qualifyAtomAddDeepL (d5FullCode.take 7 ++ d5FullCode.drop 16)

private def ceil128_64 : Value := .call `T.ceildiv [.pos (.integer 128), .pos (.integer 64)]
private def ceil64_64 : Value := .call `T.ceildiv [.pos (.integer 64), .pos (.integer 64)]
private def grpSizeN : Value := .call `T.ceildiv [.pos ceil64_64, .pos (.integer 1)]

private def literalIndexPrefix : List Statement :=
  [.assign (.variable `nblocks_per_group) (.binary .mul grpSizeN ceil128_64),
   .assign (.variable `group_id) (.binary .floorDiv (.ident `pid) (.ident `nblocks_per_group)),
   .assign (.variable `remainder)
     (.binary .sub (.ident `pid) (.binary .mul (.ident `group_id) (.ident `nblocks_per_group))),
   .assign (.variable `pid_m) (.binary .floorDiv (.ident `remainder) grpSizeN),
   .assign (.variable `pid_n)
     (.binary .add (.binary .mod (.ident `remainder) grpSizeN)
       (.binary .mul (.ident `group_id) grpSizeN)),
   .assign (.variable `tiles_n_this_group)
     (.call `T.min
       [.pos grpSizeN,
        .pos (.binary .sub ceil64_64 (.binary .mul (.ident `group_id) grpSizeN))]),
   .assign (.variable `tiles_per_group) (.binary .mul ceil128_64 (.ident `tiles_n_this_group))]

private def literalSyncTail : List Statement :=
  [.invoke `T.sync_threads [],
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
   .branch (.binary .eq (.ident `tx) (.integer 0))
     [qualifiedAtomAddStmt, verbatimCastBranchStmt] []]

private def literalIndexAndSyncTail : List Statement :=
  SyncCut.declareThreads 128 :: (literalIndexPrefix ++ literalSyncTail)

private def literalSyncTailRewritten : List Statement :=
  SyncCut.declareThreads 128 :: (literalIndexPrefix ++
    [.invoke `T.sync_threads [],
     .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
     .branch (.binary .eq (.ident `tx) (.integer 0))
       [qualifiedAtomAddStmt,
        .branch (.binary .eq (CastRewrite.castInt32Expr (.ident `old_cnt))
                  (.binary .sub (.ident `tiles_per_group) (.integer 1)))
          [verbatimDoneFlagSt, verbatimCounterResetSt] []] []])

/-- Exact syntactic equality between `d4IndexAndSyncTail`, `d5IndexAndSyncTail`,
and their normalized form `literalIndexAndSyncTail` (zero hand-copied prefix arithmetic). -/
theorem d4_d5_indexAndSyncTail_eq :
    d4IndexAndSyncTail = literalIndexAndSyncTail ∧
    d5IndexAndSyncTail = literalIndexAndSyncTail ∧
    d4IndexAndSyncTail = d5IndexAndSyncTail := by
  refine ⟨by rfl', by rfl', by rfl'⟩

private theorem literalIndexAndSyncTail_rewriteCastL :
    CastRewrite.rewriteCastL literalIndexAndSyncTail = literalSyncTailRewritten := by
  simp [literalIndexAndSyncTail, literalIndexPrefix, literalSyncTail, literalSyncTailRewritten,
    SyncCut.declareThreads, ceil128_64, ceil64_64, grpSizeN,
    qualifiedAtomAddStmt, qualifyAtomAddS, verbatimAtomAddStmt, verbatimCastBranchStmt,
    verbatimCastGuard, verbatimCastExpr, verbatimDoneFlagSt, verbatimCounterResetSt,
    CastRewrite.rewriteCastL, CastRewrite.rewriteCastS, CastRewrite.rewriteCastPlace,
    CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.rewriteCastIdx,
    CastRewrite.isComparisonOp, CastRewrite.rewriteDirectInt32, CastRewrite.extractCast?,
    CastRewrite.targetDType?, CastRewrite.targetDTypeOfString]

private theorem d4IndexAndSyncTail_rewriteCastL :
    CastRewrite.rewriteCastL d4IndexAndSyncTail = literalSyncTailRewritten := by
  rw [d4_d5_indexAndSyncTail_eq.1, literalIndexAndSyncTail_rewriteCastL]

private theorem d5IndexAndSyncTail_rewriteCastL :
    CastRewrite.rewriteCastL d5IndexAndSyncTail = literalSyncTailRewritten := by
  rw [d4_d5_indexAndSyncTail_eq.2.1, literalIndexAndSyncTail_rewriteCastL]

private theorem literalSyncTailRewritten_launchBody :
    Nested.launchBody [] literalSyncTailRewritten = .ok (none, literalSyncTailRewritten) :=
  rfl

private theorem literalSyncTailRewritten_uniform :
    ThreadReturn.uniformCheck literalSyncTailRewritten = .ok () := by
  decide +kernel

private theorem literalSyncTailRewritten_preLower_id (a : ScaleArgs) :
    Nested.preLowerBody a literalSyncTailRewritten = .ok literalSyncTailRewritten := by
  apply Nested.preLowerBodyWith_id_of_shadowed [] a (by decide +kernel)
  · have hempty : Nested.arithIdxNamesStmts literalSyncTailRewritten = [] := by decide +kernel
    rw [hempty]
    rfl
  · decide +kernel

/-- Multi-rank (`r : Fin 2`), multi-CTA (`s : Fin 2`, `grid = [2]`), multi-thread
(`tx < 128`, `threads = [128, 1, 1]`) `ScaleArgs` for the D4/D5 verbatim index-math + sync-tail
launch. `intCounter = false` uses verbatim `"uint32"` (`.nat`) `gemm_counter`; `intCounter = true`
uses the counting-view `int32` representation allowing step 5 counter reset. -/
def syncTailArgs (r s : Fin 2) (tx : Nat) (intCounter : Bool) : ScaleArgs :=
  { rank := r.val
    numRanks := 2
    cta := ⟨r.val, [s.val]⟩
    grid := [2]
    binders := [`pid]
    threads := [128, 1, 1]
    threadCoord := [tx, 0, 0]
    signalRegion := fun p =>
      if p = ⟨.global r.val, ⟨"gemm_done_flag"⟩, 0⟩ ||
         (intCounter && p = ⟨.global r.val, ⟨"gemm_counter"⟩, 0⟩) then some .int32 else none
    tensors := [
      (`gemm_counter, mkGlobalBuf r.val "gemm_counter" [1] (if intCounter then .int else .nat)),
      (`gemm_done_flag, mkGlobalBuf r.val "gemm_done_flag" [1] .int)
    ]
    support := Ops.supportConservative }

/-- Multi-rank, multi-CTA, multi-thread participant map covering both ranks `r ∈ {0, 1}`,
both producer CTAs `s ∈ {0, 1}`, and all 128 threads `tx < 128` (`warp = tx / 32`, `lane = tx`). -/
def gatherThreads (intCounter : Bool) : Agent → Option ScaleArgs
  | .thread ⟨r, [s]⟩ w t =>
    if hr : r < 2 then
      if hs : s < 2 then
        if _ht : t < 128 then
          if w == t / 32 then some (syncTailArgs ⟨r, hr⟩ ⟨s, hs⟩ t intCounter) else none
        else none
      else none
    else none
  | _ => none

private theorem gatherThreads_lookup (r s : Fin 2) {tx : Nat} (htx : tx < 128) (intCounter : Bool) :
    gatherThreads intCounter (syncTailArgs r s tx intCounter).threadAgent =
      some (syncTailArgs r s tx intCounter) := by
  have hlin : (syncTailArgs r s tx intCounter).linearThreadIdx = tx := by
    simp [ScaleArgs.linearThreadIdx, syncTailArgs]
  have hw : (syncTailArgs r s tx intCounter).warpIdx = tx / 32 := by
    simp [ScaleArgs.warpIdx, hlin, warpSize]
  change gatherThreads intCounter (.thread ⟨r.val, [s.val]⟩
      (syncTailArgs r s tx intCounter).warpIdx
      (syncTailArgs r s tx intCounter).linearThreadIdx) = _
  rw [hlin, hw]
  simp [gatherThreads, r.isLt, s.isLt, htx]

/-- Initial cursor of thread `(r, s, tx)` in the multi-rank `CastRewrite.rewrittenLaunchAtWithCast`
launch on `d4IndexAndSyncTail` / `d5IndexAndSyncTail`. -/
def syncTailStart (r s : Fin 2) (tx : Nat) (intCounter : Bool) : Except String Cursor :=
  (syncTailArgs r s tx intCounter).initialCursor σ2 literalSyncTailRewritten gatherSignals

private theorem syncTailLaunch_start (plan : Ops.FillPlan) (env : Launch Unit)
    (r s : Fin 2) {tx : Nat} (htx : tx < 128) (intCounter : Bool) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads intCounter) [] d5IndexAndSyncTail gatherSignals).start
      (syncTailArgs r s tx intCounter).threadAgent =
      some (syncTailStart r s tx intCounter) := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads intCounter) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs r s tx intCounter)
    hlb (gatherThreads_lookup r s htx intCounter) literalSyncTailRewritten_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (literalSyncTailRewritten_preLower_id _)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

private def nextEvent? : Next (Except String Cursor) → Option (Agent × Event)
  | .emitGroup ⟨a, e, _⟩ [] _ => some (a, e)
  | _ => none

private theorem d4d5_syncTail_tx0_last_arriver_00 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 0 0 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 0 0 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3 σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let pc5 := stepCont [] n5
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent, .access .update ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 2) ∧
    cursorLookup `old_cnt pc3 = some (.integer 1) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    storeStepInfo n4 =
      some (a.threadAgent, .access .store ⟨.global 0, ⟨"gemm_done_flag"⟩, 0⟩
        (.atomic .gpu .release), MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc4).run σ2 = some σ2 ∧
    storeStepInfo n5 =
      some (a.threadAgent, .access .store ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .relaxed), MemCell.of .nat 0, some []) ∧
    (prog.segment pc5).run σ2 = some σ2 ∧
    isFinish (prog.next pc5 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.true) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 0 0 0 Bool.true)
    hlb (gatherThreads_lookup 0 0 (by omega) Bool.true)
  refine ⟨syncTailLaunch_start plan env 0 0 (by omega) Bool.true,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

private theorem d4d5_syncTail_tx0_last_arriver_01 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 0 1 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 0 1 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3 σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let pc5 := stepCont [] n5
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent, .access .update ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 2) ∧
    cursorLookup `old_cnt pc3 = some (.integer 1) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    storeStepInfo n4 =
      some (a.threadAgent, .access .store ⟨.global 0, ⟨"gemm_done_flag"⟩, 0⟩
        (.atomic .gpu .release), MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc4).run σ2 = some σ2 ∧
    storeStepInfo n5 =
      some (a.threadAgent, .access .store ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .relaxed), MemCell.of .nat 0, some []) ∧
    (prog.segment pc5).run σ2 = some σ2 ∧
    isFinish (prog.next pc5 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.true) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 0 1 0 Bool.true)
    hlb (gatherThreads_lookup 0 1 (by omega) Bool.true)
  refine ⟨syncTailLaunch_start plan env 0 1 (by omega) Bool.true,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

private theorem d4d5_syncTail_tx0_last_arriver_10 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 1 0 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 1 0 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3 σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let pc5 := stepCont [] n5
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent, .access .update ⟨.global 1, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 2) ∧
    cursorLookup `old_cnt pc3 = some (.integer 1) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    storeStepInfo n4 =
      some (a.threadAgent, .access .store ⟨.global 1, ⟨"gemm_done_flag"⟩, 0⟩
        (.atomic .gpu .release), MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc4).run σ2 = some σ2 ∧
    storeStepInfo n5 =
      some (a.threadAgent, .access .store ⟨.global 1, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .relaxed), MemCell.of .nat 0, some []) ∧
    (prog.segment pc5).run σ2 = some σ2 ∧
    isFinish (prog.next pc5 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.true) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 1 0 0 Bool.true)
    hlb (gatherThreads_lookup 1 0 (by omega) Bool.true)
  refine ⟨syncTailLaunch_start plan env 1 0 (by omega) Bool.true,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

private theorem d4d5_syncTail_tx0_last_arriver_11 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 1 1 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 1 1 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3 σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let pc5 := stepCont [] n5
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent, .access .update ⟨.global 1, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 2) ∧
    cursorLookup `old_cnt pc3 = some (.integer 1) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    storeStepInfo n4 =
      some (a.threadAgent, .access .store ⟨.global 1, ⟨"gemm_done_flag"⟩, 0⟩
        (.atomic .gpu .release), MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc4).run σ2 = some σ2 ∧
    storeStepInfo n5 =
      some (a.threadAgent, .access .store ⟨.global 1, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .relaxed), MemCell.of .nat 0, some []) ∧
    (prog.segment pc5).run σ2 = some σ2 ∧
    isFinish (prog.next pc5 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.true) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 1 1 0 Bool.true)
    hlb (gatherThreads_lookup 1 1 (by omega) Bool.true)
  refine ⟨syncTailLaunch_start plan env 1 1 (by omega) Bool.true,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

/-- **Per-actor 6-step last-arriver trace from `σ2` (`tx = 0`, hand-supplied `stepCont [some 1]`,
`int32` counting-view counter via `syncTailArgs ... true`)** for every rank `r : Fin 2` and
producer CTA `s : Fin 2` on `CastRewrite.rewrittenLaunchAtWithCast` running the reassembled body
`d4IndexAndSyncTail` (`= d5IndexAndSyncTail`, with `SyncCut.declareThreads 128` and
`qualifyAtomAddDeepL`). This trace runs on `syncTailArgs ... true` (retyping verbatim `"uint32"`
`gemm_counter` to `.int` in `signalRegion`), not on verbatim `"uint32"` (on which step 5 fails);
only `tx ∈ {0, 1}` is traced even though `gatherThreads` maps 128 threads, and A5 (a) is not needed
because only the emitted events are stated (no memory-order claim):
1. Runs all 7 verbatim index-math statements (deriving `group_id = 0` and `tiles_per_group = 2`)
   and emits `T.sync_threads()` arrival (`SyncCut.half a.cta 128 0`).
2. Emits `T.sync_threads()` return (`SyncCut.half a.cta 128 1`).
3. Runs `tx = T.get_thread_binding(0)` (`= 0`), enters `if tx == 0:`, emits `T.atom_add`
   (`.atomic .gpu .acqRel`, `addWord 1`: `1 → 2`) on `gemm_counter[0]` of rank `r`, and binds
   `old_cnt := .integer 1` from hand-supplied `stepCont [some 1]`.
4. Evaluates `CastRewrite`-lowered `T.cast(old_cnt, "int32") == tiles_per_group - 1` (`1 == 1`)
   to `true` and emits `.atomic .gpu .release` `T.st` storing `MemCell.of .nat 1` to
   `gemm_done_flag[0]` of rank `r`.
5. Emits `.atomic .gpu .relaxed` `T.st` storing `MemCell.of .nat 0` to `gemm_counter[0]` of rank
   `r`.
6. Reaches `.finish`. -/
theorem d4d5_syncTail_tx0_last_arriver_trace (plan : Ops.FillPlan) (env : Launch Unit)
    (r s : Fin 2) :
    let a := syncTailArgs r s 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart r s 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3 σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let pc5 := stepCont [] n5
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent, .access .update ⟨.global r.val, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 2) ∧
    cursorLookup `old_cnt pc3 = some (.integer 1) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    storeStepInfo n4 =
      some (a.threadAgent, .access .store ⟨.global r.val, ⟨"gemm_done_flag"⟩, 0⟩
        (.atomic .gpu .release), MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc4).run σ2 = some σ2 ∧
    storeStepInfo n5 =
      some (a.threadAgent, .access .store ⟨.global r.val, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .relaxed), MemCell.of .nat 0, some []) ∧
    (prog.segment pc5).run σ2 = some σ2 ∧
    isFinish (prog.next pc5 σ2) = Bool.true := by
  fin_cases r <;> fin_cases s
  · exact d4d5_syncTail_tx0_last_arriver_00 plan env
  · exact d4d5_syncTail_tx0_last_arriver_01 plan env
  · exact d4d5_syncTail_tx0_last_arriver_10 plan env
  · exact d4d5_syncTail_tx0_last_arriver_11 plan env

private theorem d4d5_syncTail_tx0_first_arriver_00 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 0 0 0 Bool.false
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.false) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 0 0 0 Bool.false
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 0)] n3
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 0) n3 =
      some (a.threadAgent, .access .update ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 1) ∧
    cursorLookup `old_cnt pc3 = some (.integer 0) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    isFinish (prog.next pc3 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.false) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 0 0 0 Bool.false)
    hlb (gatherThreads_lookup 0 0 (by omega) Bool.false)
  refine ⟨syncTailLaunch_start plan env 0 0 (by omega) Bool.false,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

private theorem d4d5_syncTail_tx0_first_arriver_01 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 0 1 0 Bool.false
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.false) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 0 1 0 Bool.false
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 0)] n3
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 0) n3 =
      some (a.threadAgent, .access .update ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 1) ∧
    cursorLookup `old_cnt pc3 = some (.integer 0) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    isFinish (prog.next pc3 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.false) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 0 1 0 Bool.false)
    hlb (gatherThreads_lookup 0 1 (by omega) Bool.false)
  refine ⟨syncTailLaunch_start plan env 0 1 (by omega) Bool.false,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

private theorem d4d5_syncTail_tx0_first_arriver_10 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 1 0 0 Bool.false
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.false) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 1 0 0 Bool.false
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 0)] n3
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 0) n3 =
      some (a.threadAgent, .access .update ⟨.global 1, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 1) ∧
    cursorLookup `old_cnt pc3 = some (.integer 0) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    isFinish (prog.next pc3 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.false) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 1 0 0 Bool.false)
    hlb (gatherThreads_lookup 1 0 (by omega) Bool.false)
  refine ⟨syncTailLaunch_start plan env 1 0 (by omega) Bool.false,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

private theorem d4d5_syncTail_tx0_first_arriver_11 (plan : Ops.FillPlan) (env : Launch Unit) :
    let a := syncTailArgs 1 1 0 Bool.false
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.false) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 1 1 0 Bool.false
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 0)] n3
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 0) n3 =
      some (a.threadAgent, .access .update ⟨.global 1, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 1) ∧
    cursorLookup `old_cnt pc3 = some (.integer 0) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    isFinish (prog.next pc3 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.false) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs 1 1 0 Bool.false)
    hlb (gatherThreads_lookup 1 1 (by omega) Bool.false)
  refine ⟨syncTailLaunch_start plan env 1 1 (by omega) Bool.false,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl')

/-- **Per-actor first-arriver trace from `σ2` (`tx = 0`, hand-supplied `stepCont [some 0]`, verbatim
`"uint32"`/`.nat` `gemm_counter`)** for every rank `r : Fin 2` and producer CTA `s : Fin 2` on
`CastRewrite.rewrittenLaunchAtWithCast` (only `tx ∈ {0, 1}` is traced even though `gatherThreads`
maps 128 threads): after `T.sync_threads()` (2 halves) and `T.atom_add` (`0 → 1`), the
`CastRewrite`-lowered guard evaluates `0 == 1` to `false` and reaches `.finish` with no flag/reset
store emitted. -/
theorem d4d5_syncTail_tx0_first_arriver_trace (plan : Ops.FillPlan) (env : Launch Unit)
    (r s : Fin 2) :
    let a := syncTailArgs r s 0 Bool.false
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.false) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart r s 0 Bool.false
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3 := stepCont [some (MemCell.of .nat 0)] n3
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    atomAddEventInfo (MemCell.of .nat 0) n3 =
      some (a.threadAgent, .access .update ⟨.global r.val, ⟨"gemm_counter"⟩, 0⟩
        (.atomic .gpu .acqRel), MemCell.of .nat 1) ∧
    cursorLookup `old_cnt pc3 = some (.integer 0) ∧
    (prog.segment pc3).run σ2 = some σ2 ∧
    isFinish (prog.next pc3 σ2) = Bool.true := by
  fin_cases r <;> fin_cases s
  · exact d4d5_syncTail_tx0_first_arriver_00 plan env
  · exact d4d5_syncTail_tx0_first_arriver_01 plan env
  · exact d4d5_syncTail_tx0_first_arriver_10 plan env
  · exact d4d5_syncTail_tx0_first_arriver_11 plan env

/-- **Per-actor non-leader thread trace from `σ2` (`tx = 1`, verbatim `"uint32"`/`.nat` counter)** for
every rank `r : Fin 2` and producer CTA `s : Fin 2` on `CastRewrite.rewrittenLaunchAtWithCast`
(only `tx ∈ {0, 1}` is traced even though `gatherThreads` maps 128 threads): runs verbatim index
arithmetic and both `T.sync_threads()` halves, evaluates `tx = T.get_thread_binding(0)` to `1`,
takes the false arm of `if tx == 0:`, and reaches `.finish` with zero `T.atom_add` or `T.st`
emissions. -/
theorem d4d5_syncTail_tx1_nonleader_trace (plan : Ops.FillPlan) (env : Launch Unit)
    (r s : Fin 2) :
    let a := syncTailArgs r s 1 Bool.false
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.false) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart r s 1 Bool.false
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    L.start a.threadAgent = some pc0 ∧
    (prog.segment pc0).run σ2 = some σ2 ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    (prog.segment pc1).run σ2 = some σ2 ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    (prog.segment pc2).run σ2 = some σ2 ∧
    isFinish (prog.next pc2 σ2) = Bool.true := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ2)
    (threads := gatherThreads Bool.false) (outer := []) (body := d5IndexAndSyncTail)
    (signals := gatherSignals) (floats := none) (a := syncTailArgs r s 1 Bool.false)
    hlb (gatherThreads_lookup r s (by omega) Bool.false)
  refine ⟨syncTailLaunch_start plan env r s (by omega) Bool.false,
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (dsimp only; rw [hprog]; dsimp only [Nested.entry]; fin_cases r <;> fin_cases s <;> rfl')

/-- Concrete `FootprintSound` witness across all actors of the multi-rank,
multi-CTA, multi-thread `CastRewrite.rewrittenLaunchAtWithCast` on `d4IndexAndSyncTail`
(`= d5IndexAndSyncTail`). -/
theorem d4d5_syncTail_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (intCounter : Bool) (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, gatherThreads intCounter actor = some a → pc = .ok p →
      Expr.Scoped a.threadAgent p.names) :
    (((CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads intCounter) [] d5IndexAndSyncTail gatherSignals).program actor).segment
      pc).FootprintSound := by
  have hlb : Nested.launchBody [] (CastRewrite.rewriteCastL d5IndexAndSyncTail) =
      .ok (none, literalSyncTailRewritten) := by
    rw [d5IndexAndSyncTail_rewriteCastL]
    exact literalSyncTailRewritten_launchBody
  exact CastRewrite.rewrittenLaunchAtWithCast_footprints hlb actor pc hs

/-! ## 4. Per-Event, Payload, and Barrier-Lowering Agreement with D4/D5 `tsLaunch` / `twoProdLaunch` -/

/-- **Per-event and payload agreement of one thread's three producer events, plus barrier-lowering
agreement, with `D5.tsLaunch` (`MoeReduceAR.Proof.tsLaunch`)** for every rank `r : Fin 2` and
producer slot `s : Fin 2`. No simulation or refinement between `CastRewrite.rewrittenLaunchAtWithCast`
and `D5.tsLaunch` is proved; A5 (a) is not needed because only the emitted events are stated:
1. Restates the landed `D5.QuotationLink.quotedLaunch?_eq_tsLaunch`:
   `D5.QuotationLink.quotedLaunch? D5Gather.program D5Reduce.program w vals = some (D5.tsLaunch ...)`.
2. Running the reassembled `d5IndexAndSyncTail` (`tx = 0`, from `σ2`, hand-supplied
   `stepCont [some 1]`, on `syncTailArgs ... true` — the `int32` counting-view retype of
   `gemm_counter`, not verbatim `"uint32"`, on which this theorem fails), the 3 emitted producer
   events (`T.atom_add`, `T.st(gemm_done_flag, 1)`, `T.st(gemm_counter, 0)`) and their payloads
   equal `(prodRmwEmit Bool.true r s).event`, `(prodFlagEmit r s).event`, and `(prodResetEmit r s).event`
   of `D5.tsLaunch`, and `addOne` agrees with `addWord 1` on `old ∈ {0, 1}`. The generated launch is
   evaluated here only at `old = 1`; the `old = 0` conjunct is a fact about `D5.prodAfterRmw` alone
   (the generated `old = 0` first-arriver trace lives separately in
   `d4d5_syncTail_tx0_first_arriver_trace` under `intCounter = false`).
3. The 2 `T.sync_threads()` barrier halves (`SyncCut.half a.cta 128 0` and `SyncCut.half a.cta 128 1`)
   equal the `bump` and `wait` events of `D5.QuotationLink.lowerBlockBarrierCall` on
   `D5Gather.program` at `epoch = 1, threads = 128, warps = 4`.

Granularity boundary (explicitly preserved): `CastRewrite.rewrittenLaunchAtWithCast` emits on
thread agent `.thread ⟨r.val, [s.val]⟩ 0 0` (rank `r.val`), while `D5.tsLaunch` models CTA-collapsed
actor `D5.tsProd r s = .cta ⟨r.val, [0, s.val]⟩` (rank `r.val`, A14 / DL-31). -/
theorem d5_castLaunch_matches_tsLaunch_and_quotedLaunch
    (plan : Ops.FillPlan) (env : Launch Unit) (w : CellWrites)
    (vals : VeriTile.Bench.TileScale.MoeReduceAR.Proof.Inputs) (r s : Fin 2) :
    let a := syncTailArgs r s 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d5IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart r s 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3Last := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3Last σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let barArgs : VeriTile.Dist.Primitive.TileLangSync.Args := SyncCut.args a.threadAgent 128 0
    VeriTile.Bench.TileScale.MoeReduceAR.Proof.QuotationLink.quotedLaunch?
        D5Gather.program D5Reduce.program w vals =
      some (VeriTile.Bench.TileScale.MoeReduceAR.Proof.tsLaunch .sys Bool.true .global w vals) ∧
    a.threadAgent.rankOf = (VeriTile.Bench.TileScale.MoeReduceAR.Proof.tsProd r s).rankOf ∧
    -- Barrier link: Steps 1 & 2 match QuotationLink's lowered D5Gather T.sync_threads() barrier
    (VeriTile.Bench.TileScale.MoeReduceAR.Proof.QuotationLink.extractBarrierCalls
        D5Gather.program).map
      (fun c => VeriTile.Bench.TileScale.MoeReduceAR.Proof.QuotationLink.lowerBlockBarrierCall c
        barArgs) =
      [some (VeriTile.Dist.Primitive.Instance.barrier
        (SyncCut.half a.cta 128 0) (SyncCut.half a.cta 128 1) Bool.false)] ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    -- Step 3 (T.atom_add): exact Event + addOne agreement on old = 1 + prodAfterRmw branch match
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent,
        (VeriTile.Bench.TileScale.MoeReduceAR.Proof.prodRmwEmit Bool.true r s).event,
        VeriTile.Bench.TileScale.MoeReduceAR.Proof.addOne (MemCell.of .nat 1)) ∧
    VeriTile.Bench.TileScale.MoeReduceAR.Proof.prodAfterRmw [some (MemCell.of .nat 0)] =
      .prodFinish ∧
    VeriTile.Bench.TileScale.MoeReduceAR.Proof.prodAfterRmw [some (MemCell.of .nat 1)] =
      .prodFlag ∧
    -- Step 4 (T.st gemm_done_flag): exact Event + payload match
    storeStepInfo n4 =
      some (a.threadAgent,
        (VeriTile.Bench.TileScale.MoeReduceAR.Proof.prodFlagEmit r s).event,
        MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    -- Step 5 (T.st gemm_counter): exact Event + payload match
    storeStepInfo n5 =
      some (a.threadAgent,
        (VeriTile.Bench.TileScale.MoeReduceAR.Proof.prodResetEmit r s).event,
        MemCell.of .nat 0, some []) := by
  have hT := d4d5_syncTail_tx0_last_arriver_trace plan env r s
  have hQ := VeriTile.Bench.TileScale.MoeReduceAR.Proof.QuotationLink.quotedLaunch?_eq_tsLaunch w vals
  have hBar := (VeriTile.Bench.TileScale.MoeReduceAR.Proof.QuotationLink.d5_barriers_lower_via_tilelangSync
    (SyncCut.args (syncTailArgs r s 0 Bool.true).threadAgent 128 0)
    rfl (by simp [SyncCut.args]) (by simp [SyncCut.args]) rfl).1
  refine ⟨hQ, rfl, ?_, hT.2.2.1, hT.2.2.2.2.1, ?_, by decide, by decide, ?_, ?_⟩
  · simpa [SyncCut.half, SyncCut.phaseObject, SyncCut.args] using hBar
  · exact hT.2.2.2.2.2.2.1
  · exact hT.2.2.2.2.2.2.2.2.2.1
  · exact hT.2.2.2.2.2.2.2.2.2.2.2.1

/-- **Per-event and payload agreement of one thread's three producer events, plus barrier-lowering
agreement, with `D4.tsLaunch` (`MoeReduceRS.Proof.tsLaunch`)** for every rank `r : Fin 2` and
producer slot `s : Fin 2`. No simulation or refinement between `CastRewrite.rewrittenLaunchAtWithCast`
and `D4.tsLaunch` is proved; A5 (a) is not needed because only the emitted events are stated.
Conjunct 1 restates the landed `D4.QuotationLink.quotedLaunch?_eq_tsLaunch`. The generated launch
runs the reassembled `d4IndexAndSyncTail` (`tx = 0`, from `σ2`, hand-supplied `stepCont [some 1]`,
on `syncTailArgs ... true` — the `int32` counting-view retype of `gemm_counter`, not verbatim
`"uint32"`, on which this theorem fails) at `old = 1` only; the `old = 0` conjunct is a fact about
`D4.prodAfterRmw` alone (the generated `old = 0` trace lives separately in
`d4d5_syncTail_tx0_first_arriver_trace` under `intCounter = false`). -/
theorem d4_castLaunch_matches_tsLaunch_and_quotedLaunch
    (plan : Ops.FillPlan) (env : Launch Unit) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (r s : Fin 2) :
    let a := syncTailArgs r s 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d4IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart r s 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3Last := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3Last σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let barArgs : VeriTile.Dist.Primitive.TileLangSync.Args := SyncCut.args a.threadAgent 128 0
    VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink.quotedLaunch?
        D4Gather.program D4Reduce.program w vals =
      some (VeriTile.Bench.TileScale.MoeReduceRS.Proof.tsLaunch .sys Bool.true .global w vals) ∧
    a.threadAgent.rankOf = (VeriTile.Bench.TileScale.MoeReduceRS.Proof.tsProd r s).rankOf ∧
    (VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink.extractBarrierCalls
        D4Gather.program).map
      (fun c => VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink.lowerBlockBarrierCall c
        barArgs) =
      [some (VeriTile.Dist.Primitive.Instance.barrier
        (SyncCut.half a.cta 128 0) (SyncCut.half a.cta 128 1) Bool.false)] ∧
    nextEvent? n1 = some (a.threadAgent, SyncCut.half a.cta 128 0) ∧
    nextEvent? n2 = some (a.threadAgent, SyncCut.half a.cta 128 1) ∧
    atomAddEventInfo (MemCell.of .nat 1) n3 =
      some (a.threadAgent,
        (VeriTile.Bench.TileScale.MoeReduceRS.Proof.prodRmwEmit Bool.true r s).event,
        VeriTile.Bench.TileScale.MoeReduceRS.Proof.addOne (MemCell.of .nat 1)) ∧
    VeriTile.Bench.TileScale.MoeReduceRS.Proof.prodAfterRmw [some (MemCell.of .nat 0)] =
      .prodFinish ∧
    VeriTile.Bench.TileScale.MoeReduceRS.Proof.prodAfterRmw [some (MemCell.of .nat 1)] =
      .prodFlag ∧
    storeStepInfo n4 =
      some (a.threadAgent,
        (VeriTile.Bench.TileScale.MoeReduceRS.Proof.prodFlagEmit r s).event,
        MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    storeStepInfo n5 =
      some (a.threadAgent,
        (VeriTile.Bench.TileScale.MoeReduceRS.Proof.prodResetEmit r s).event,
        MemCell.of .nat 0, some []) := by
  rw [d4_d5_indexAndSyncTail_eq.2.2]
  have hT := d4d5_syncTail_tx0_last_arriver_trace plan env r s
  have hQ := VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink.quotedLaunch?_eq_tsLaunch w vals
  have hBar := (VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink.d4_barriers_lower_via_tilelangSync
    (SyncCut.args (syncTailArgs r s 0 Bool.true).threadAgent 128 0)
    rfl (by simp [SyncCut.args]) (by simp [SyncCut.args]) rfl).1
  refine ⟨hQ, rfl, ?_, hT.2.2.1, hT.2.2.2.2.1, ?_, by decide, by decide, ?_, ?_⟩
  · simpa [SyncCut.half, SyncCut.phaseObject, SyncCut.args] using hBar
  · exact hT.2.2.2.2.2.2.1
  · exact hT.2.2.2.2.2.2.2.2.2.1
  · exact hT.2.2.2.2.2.2.2.2.2.2.2.1

/-- **Per-event and payload agreement of one thread's three producer events with
`MoeReduceRS.Contract.twoProdLaunch`** (rank 0, producer slots `s : Fin 2`). No simulation or
refinement between `CastRewrite.rewrittenLaunchAtWithCast` and `twoProdLaunch` is proved; A5 (a) is
not needed because only the emitted events are stated. Runs the reassembled `d4IndexAndSyncTail`
(`r = 0`, `tx = 0`, from `σ2`, hand-supplied `stepCont [some 1]`, on `syncTailArgs ... true` — the
`int32` counting-view retype of `gemm_counter`, not verbatim `"uint32"`, on which this theorem
fails) and proves equality of its 3 producer events and payloads with `twoProdLaunch`'s `.pStore s`
(`T.atom_add` + `incCounter` + `old == 1` threshold) and `.pLastPublish s` (`T.st(flagAddr 0, 1)` +
`T.st(cntAddr 0, 0)`). -/
theorem d4_castLaunch_matches_twoProdLaunch
    (plan : Ops.FillPlan) (env : Launch Unit) (s : Fin 2) :
    let a := syncTailArgs 0 s 0 Bool.true
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ2
      (gatherThreads Bool.true) [] d4IndexAndSyncTail gatherSignals
    let prog := L.program a.threadAgent
    let pc0 := syncTailStart 0 s 0 Bool.true
    let n1 := prog.next pc0 σ2
    let pc1 := stepCont [] n1
    let n2 := prog.next pc1 σ2
    let pc2 := stepCont [] n2
    let n3 := prog.next pc2 σ2
    let pc3Last := stepCont [some (MemCell.of .nat 1)] n3
    let n4 := prog.next pc3Last σ2
    let pc4 := stepCont [] n4
    let n5 := prog.next pc4 σ2
    let tp := VeriTile.Bench.TileScale.MoeReduceRS.Contract.twoProdLaunch.program
      (VeriTile.Bench.TileScale.MoeReduceRS.Contract.slotProd s)
    (match tp.next (.pStore s) σ2 with
     | .emitGroup ⟨_, ev, .update f⟩ [] k =>
       atomAddEventInfo (MemCell.of .nat 1) n3 =
         some (a.threadAgent, ev, f (MemCell.of .nat 1)) ∧
       k [some (MemCell.of .nat 0)] = .stop ∧
       k [some (MemCell.of .nat 1)] = .pLastPublish s
     | _ => False) ∧
    (match tp.next (.pLastPublish s) σ2 with
     | .emitGroup ⟨_, evFlag, .store cFlag⟩ [⟨_, evReset, .store cReset⟩] _ =>
       storeStepInfo n4 = some (a.threadAgent, evFlag, cFlag, some [verbatimCounterResetSt]) ∧
       storeStepInfo n5 = some (a.threadAgent, evReset, cReset, some [])
     | _ => False) := by
  rw [d4_d5_indexAndSyncTail_eq.2.2]
  have hT := d4d5_syncTail_tx0_last_arriver_trace plan env 0 s
  refine ⟨?_, ?_⟩
  · fin_cases s <;>
    · simp only [VeriTile.Bench.TileScale.MoeReduceRS.Contract.twoProdLaunch,
        VeriTile.Bench.TileScale.MoeReduceRS.Contract.slotProd,
        VeriTile.Bench.TileScale.MoeReduceRS.Contract.slotProdCta, beq_self_eq_true, ↓reduceIte]
      refine ⟨?_, by decide, by decide⟩
      exact hT.2.2.2.2.2.2.1
  · fin_cases s <;>
    · simp only [VeriTile.Bench.TileScale.MoeReduceRS.Contract.twoProdLaunch,
        VeriTile.Bench.TileScale.MoeReduceRS.Contract.slotProd,
        VeriTile.Bench.TileScale.MoeReduceRS.Contract.slotProdCta, beq_self_eq_true, ↓reduceIte]
      exact ⟨hT.2.2.2.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2.2.2.2.2.1⟩

/-! ## 5. Axiom & Trust-Assumption Audits -/

#axiomsClean d4_d5_bind_threadBody_ok
#axiomsClean d4_d5_full_launch_start_ok
#axiomsClean d4_d5_full_prefix12_executes
#axiomsClean d4_full_rewrittenLaunchAtWithCast_refusal
#axiomsClean d5_full_rewrittenLaunchAtWithCast_refusal
#axiomsClean d4_d5_full_raw_rewrittenLaunchAt_refusal
#axiomsClean d4_d5_pipelined_copyB_refusal
#axiomsClean d4_d5_epilogue_copyC_refusal
#axiomsClean d4_d5_sync_threads_needs_declareThreads
#axiomsClean fullGatherArgs_valid
#axiomsClean fullGatherThreads_lookup
#axiomsClean fullGatherThreads_eq_some
#axiomsClean d4_d5_full_launch_start_ok_all_grid
#axiomsClean d4_d5_full_prefix12_executes_all_grid
#axiomsClean d4_full_rewrittenLaunchAtWithCast_refusal_all_grid
#axiomsClean d5_full_rewrittenLaunchAtWithCast_refusal_all_grid
#axiomsClean d4_d5_full_raw_rewrittenLaunchAt_refusal_all_grid
#axiomsClean d4_d5_full_rewrittenLaunchAtWithCast_refusal_all_actors_all_states
#axiomsClean d4_d5_full_raw_rewrittenLaunchAt_refusal_all_actors_all_states
#axiomsClean d4_d5_full_no_step_all_actors_all_states
#axiomsClean d4_d5_pipelined_copyB_refusal_all_grid
#axiomsClean d4_d5_epilogue_copyC_refusal_all_grid
#axiomsClean d4_d5_launchBody_eq
#axiomsClean d4_last_arriver_rewrittenLaunchAtWithCast
#axiomsClean d4_non_last_arriver_rewrittenLaunchAtWithCast
#axiomsClean d4_full_three_step_int32_counter_launch
#axiomsClean d4_rewrittenLaunchAtWithCast_footprintSound
#axiomsClean d4_rewrittenLaunchAtWithCast_frame
#axiomsClean d4_d5_indexAndSyncTail_eq
#axiomsClean d4d5_syncTail_tx0_last_arriver_trace
#axiomsClean d4d5_syncTail_tx0_first_arriver_trace
#axiomsClean d4d5_syncTail_tx1_nonleader_trace
#axiomsClean d4d5_syncTail_footprintSound
#axiomsClean d5_castLaunch_matches_tsLaunch_and_quotedLaunch
#axiomsClean d4_castLaunch_matches_tsLaunch_and_quotedLaunch
#axiomsClean d4_castLaunch_matches_twoProdLaunch

/--
info: Trust assumptions used by d4_full_rewrittenLaunchAtWithCast_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions d4_full_rewrittenLaunchAtWithCast_refusal

/--
info: Trust assumptions used by d5_full_rewrittenLaunchAtWithCast_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions d5_full_rewrittenLaunchAtWithCast_refusal

/--
info: Trust assumptions used by d4_d5_pipelined_copyB_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_pipelined_copyB_refusal

/--
info: Trust assumptions used by d4_d5_epilogue_copyC_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_epilogue_copyC_refusal

/--
info: Trust assumptions used by d4_last_arriver_rewrittenLaunchAtWithCast:
  none
-/
#guard_msgs in #print_trust_assumptions d4_last_arriver_rewrittenLaunchAtWithCast

/--
info: Trust assumptions used by d4d5_syncTail_tx0_last_arriver_trace:
  none
-/
#guard_msgs in #print_trust_assumptions d4d5_syncTail_tx0_last_arriver_trace

/--
info: Trust assumptions used by d4d5_syncTail_tx1_nonleader_trace:
  none
-/
#guard_msgs in #print_trust_assumptions d4d5_syncTail_tx1_nonleader_trace

/--
info: Trust assumptions used by d4d5_syncTail_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions d4d5_syncTail_footprintSound

/--
info: Trust assumptions used by d5_castLaunch_matches_tsLaunch_and_quotedLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions d5_castLaunch_matches_tsLaunch_and_quotedLaunch

/--
info: Trust assumptions used by d4_castLaunch_matches_tsLaunch_and_quotedLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions d4_castLaunch_matches_tsLaunch_and_quotedLaunch

/--
info: Trust assumptions used by d4_castLaunch_matches_twoProdLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions d4_castLaunch_matches_twoProdLaunch

/--
info: Trust assumptions used by d4_full_rewrittenLaunchAtWithCast_refusal_all_grid:
  none
-/
#guard_msgs in #print_trust_assumptions d4_full_rewrittenLaunchAtWithCast_refusal_all_grid

/--
info: Trust assumptions used by d5_full_rewrittenLaunchAtWithCast_refusal_all_grid:
  none
-/
#guard_msgs in #print_trust_assumptions d5_full_rewrittenLaunchAtWithCast_refusal_all_grid

/--
info: Trust assumptions used by d4_d5_full_raw_rewrittenLaunchAt_refusal_all_grid:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_full_raw_rewrittenLaunchAt_refusal_all_grid

/--
info: Trust assumptions used by d4_d5_full_rewrittenLaunchAtWithCast_refusal_all_actors_all_states:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_full_rewrittenLaunchAtWithCast_refusal_all_actors_all_states

/--
info: Trust assumptions used by d4_d5_full_raw_rewrittenLaunchAt_refusal_all_actors_all_states:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_full_raw_rewrittenLaunchAt_refusal_all_actors_all_states

/--
info: Trust assumptions used by d4_d5_full_no_step_all_actors_all_states:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_full_no_step_all_actors_all_states

/--
info: Trust assumptions used by d4_d5_pipelined_copyB_refusal_all_grid:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_pipelined_copyB_refusal_all_grid

/--
info: Trust assumptions used by d4_d5_epilogue_copyC_refusal_all_grid:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_epilogue_copyC_refusal_all_grid

end VeriTile.Bench.TileScale.MoeReduceAR.GatherLaunchLink
