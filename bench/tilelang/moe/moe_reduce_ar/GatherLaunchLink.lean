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
- full-program statement-12 refusals proved only for the single actor `(0, 0, 0)` (rank 0, CTA
  `pid = 0`, `tx = 0`, single-thread map) in state `σ2WithExpertIdx`.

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
     `CastRewrite.rewrittenLaunchAtWithCast` (and `Nested.rewrittenLaunchAt`):** for actor `(0, 0, 0)`
     (rank 0, CTA 0, `tx = 0`, single-thread map) in state `σ2WithExpertIdx`, statement 12
     (`T.clear(C_local)`) fails closed on the first segment (`run σ2WithExpertIdx = none`) with
     exact error `Ops.fillPartitionFragmentRefusal` (`d4_full_rewrittenLaunchAtWithCast_refusal`,
     `d5_full_rewrittenLaunchAtWithCast_refusal`, `d4_d5_full_raw_rewrittenLaunchAt_refusal`).
   - **Subsequent compute-pipeline refusals (on reassembled prefixes):** inside statement 13
     (`for ko in T.Pipelined(...)`), global-to-shared `T.copy(B[...], B_shared)` fails closed with
     `Ops.threadCopyRefusal` (`d4_d5_pipelined_copyB_refusal`); statement 14 fragment-to-shared
     `T.copy(C_local, C_shared)` likewise fails closed with `Ops.threadCopyRefusal`
     (`d4_d5_epilogue_copyC_refusal`).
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

end VeriTile.Bench.TileScale.MoeReduceAR.GatherLaunchLink
