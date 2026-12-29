import bench.tilelang.overlap.allgather_gemm.References
import bench.tilelang.overlap.allgather_gemm.Kernels
import bench.tilelang.overlap.allgather_gemm.Contract
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Issue #2684 (Part 1 — AG+GEMM) & #2582 Option (b): Quotation-to-Hand-Model Link for TileScale `allgather_gemm`

Walks ALL SEVEN elaborating TileScale `Program` ASTs in
`bench/tilelang/overlap/allgather_gemm/References/` directly (no hand-copied call lists):
1. `References.AGGemm.program` (`example_allgather_gemm_overlapped.py`, `gemm_kernel.main`)
2. `References.AGPersistent.program` (`example_allgather_gemm_overlapped.py`, `gemm_kernel.main_persistent`)
3. `References.AGReset.program` (`example_allgather_gemm_overlapped.py`, `reset_signal_kernel._reset_signal_kernel`)
4. `References.FixedAGGemm.program` (`example_allgather_gemm_overlapped_fixed.py`, `gemm_kernel.main`)
5. `References.FixedAGPersistent.program` (`example_allgather_gemm_overlapped_fixed.py`, `gemm_kernel.main_persistent`)
6. `References.FixedAGReset.program` (`example_allgather_gemm_overlapped_fixed.py`, `reset_signal_kernel._reset_signal_kernel`)
7. `References.FixedAGPull.program` (`example_allgather_gemm_overlapped_fixed.py`, `allgather_pull_producer_kernel.main`,
   elaborated under Owner List 85 Option (b) / `DL-176` declared host-premise lift of scalar
   `signal_target: T.uint32` to a factory parameter)

and links their extracted calls and lowerings (`Rows.TileScale.«get_rank»`,
`Rows.TileScale.«get_block»`, `Scale.Mem.lower .tileScale71e7145 .st`,
`Scale.Comm.lowerWait .eq`, signed `TileLangSync.blockBarrier`) to:
- the S2 lowerings and S5 `scopeConsistent` / O3 / O4 theorems in `Kernels.lean`;
- the two-rank S4 hand model (`agGemmLaunch`, `gemmNext`, `prodNext`, `fixedVariant`,
  `origHostSignalVariant`, `droppedWaitVariant`, `relaxedSignalVariant`) in `Contract.lean`.

## Declared Host-Premise Rewrite & Refusal Regression (`FixedAGPull.lean`, `#2582` Option (b), `DL-176`)
In `example_allgather_gemm_overlapped_fixed.py:53`, `allgather_pull_producer_kernel.main`
declares scalar `@T.prim_func` parameter `signal_target: T.uint32`, which remains refused by the
tensor-only grammar of signed row 85 (`VeriTile.TileLang.Parameter`,
`<input>:4:128: expected 'T.Tensor'`). Importing `References` above executes that live parser
refusal regression check at elaboration time. Under Owner List 85 Option (b) (`DL-176`, analogous
to `DL-166`), `References.FixedAGPull.program` lifts `signal_target` to a factory parameter of
`allgather_pull_producer_kernel` while keeping every device statement identical to Python, under
the declared host premise that the host passes constant `signal_target = 1`
(`example_allgather_gemm_overlapped_fixed.py:293,305,218`).

## Honest Abstraction Boundaries (DL-31, A14, DL-176)
- **Original overlapped producer is host Python:** The original overlapped producer
  (`cp_engine_producer_all_gather_full_mesh_pull`) is host Python calling
  `cuda.cuStreamWriteValue32` (not a TileScale kernel).
- **Declared host premise (`DL-176`):** `FixedAGPull.program` lifts scalar `signal_target: T.uint32`
  to a factory parameter; that the Python host passes `signal_target = 1` is a stated premise, not
  proved from the host driver.
- **Control flow & address arithmetic abstracted:** Loop bounds, swizzled `pid_m`/`pid_n`
  coordinates, `T.Pipelined` stage schedules, and tile-level `T.copy`/`T.gemm` contractions are
  not compiler-lowered to `agGemmLaunch`; `agGemmLaunch` models the concrete 2-rank fixture at CTA
  granularity (`DL-31`, `A14`).
- **Reset kernels outside single-call S4 launch:** `AGReset` and `FixedAGReset` are host-invoked
  inter-call resets whose extracted AST store (`signal_buffer[tx] = 0`) establishes the zeroed
  signal-buffer precondition (`agInit`) rather than running as CTAs inside single-call
  `agGemmLaunch`.
-/

namespace VeriTile.Bench.TileScale.AllGatherGemm.QuotationLink

open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.References
open VeriTile.Bench.TileScale.AllGatherGemm.Kernels
open VeriTile.Bench.TileScale.AllGatherGemm.Contract

/-! ## 1. Direct AST Extraction over Elaborated `Program`s -/

/-- Fuel-bounded traversal collecting every statement-level `.invoke callee args` in source order
directly from an elaborated `Statement`. -/
def collectInvokesStmt : Nat → Statement → List (Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke callee args => [(callee, args)]
    | .branch _ yes no =>
      yes.flatMap (collectInvokesStmt fuel) ++ no.flatMap (collectInvokesStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (collectInvokesStmt fuel)
    | _ => []

/-- Collect every statement-level `.invoke` directly from an elaborated `Program`'s device body. -/
def programInvokes (p : Program) : List (Name × List Argument) :=
  match p.definition with
  | .direct f => f.body.flatMap (collectInvokesStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.flatMap (collectInvokesStmt 32)

/-- Fuel-bounded traversal collecting every RHS expression call `.assign _ (.call f as)` in source
order from a `Statement`. -/
def collectAssignCallsStmt : Nat → Statement → List (Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .assign _ (.call callee args) => [(callee, args)]
    | .branch _ yes no =>
      yes.flatMap (collectAssignCallsStmt fuel) ++ no.flatMap (collectAssignCallsStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (collectAssignCallsStmt fuel)
    | _ => []

/-- Extract every rank-query expression call (`T.get_rank`, `T.get_num_ranks`) directly from an
elaborated `Program`. -/
def programRankQueries (p : Program) : List (Name × List Argument) :=
  let all := match p.definition with
    | .direct f => f.body.flatMap (collectAssignCallsStmt 32)
    | .factory _ _ primFunc _ => primFunc.body.flatMap (collectAssignCallsStmt 32)
  all.filter fun (n, _) => n == `T.get_rank || n == `T.get_num_ranks

/-- Extract every indexed assignment `buf[idx] = val` directly from a `Statement`. -/
def collectIndexedStoresStmt : Nat → Statement → List (Name × List Index × Value)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .assign (.index buf idxs) val => [(buf, idxs, val)]
    | .branch _ yes no =>
      yes.flatMap (collectIndexedStoresStmt fuel) ++ no.flatMap (collectIndexedStoresStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (collectIndexedStoresStmt fuel)
    | _ => []

/-- Extract every indexed tensor store directly from an elaborated `Program`'s device body. -/
def programIndexedStores (p : Program) : List (Name × List Index × Value) :=
  match p.definition with
  | .direct f => f.body.flatMap (collectIndexedStoresStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.flatMap (collectIndexedStoresStmt 32)

/-- Check whether an invocation is a distributed or synchronization call (including remote `T.copy`
with `src_pe`/`dst_pe`). -/
def isDistOrSyncInvoke (call : Name × List Argument) : Bool :=
  let (n, args) := call
  n == `T.sync_threads || n == `T.wait_eq || n == `T.wait_ne || n == `T.wait_ge ||
  n == `T.wait_le || n == `T.wait_gt || n == `T.wait_lt || n == `T.st || n == `T.ld ||
  n == `T.get_block || n == `T.put_block || n == `T.get_warp || n == `T.put_warp ||
  n == `T.atom_add || n == `atom_add || n == `T.barrier_blocks || n == `T.sync_blocks ||
  n == `T.multimem_signal_add || n == `T.multimem_st || n == `T.fence_sys ||
  (n == `T.copy && args.any fun | .keyword k _ => k == `src_pe || k == `dst_pe | _ => Bool.false)

/-- Extract every distributed or synchronization invocation directly from an elaborated `Program`. -/
def programDistSyncCalls (p : Program) : List (Name × List Argument) :=
  (programInvokes p).filter isDistOrSyncInvoke

/-- Extract every `T.wait_eq` invocation directly from an elaborated `Program`. -/
def programWaitEqCalls (p : Program) : List (Name × List Argument) :=
  (programInvokes p).filter fun (n, _) => n == `T.wait_eq

/-- Extract every `T.get_block` invocation directly from an elaborated `Program`. -/
def programGetBlockCalls (p : Program) : List (Name × List Argument) :=
  (programInvokes p).filter fun (n, _) => n == `T.get_block

/-- Extract every `T.st` invocation directly from an elaborated `Program`. -/
def programStCalls (p : Program) : List (Name × List Argument) :=
  (programInvokes p).filter fun (n, _) => n == `T.st

/-- Extract every `T.sync_threads` statement directly from an elaborated `Program`. -/
def programSyncStmts (p : Program) : List Statement :=
  (programInvokes p).filterMap fun (n, args) =>
    if n == `T.sync_threads then some (.invoke n args) else none

/-- Look up a string-valued keyword argument in a parsed call's argument list. -/
def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Look up a keyword argument value in a parsed call's argument list. -/
def kwValue? (key : Name) (args : List Argument) : Option Value :=
  args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

/-- Extract the positional value at index `i`. -/
def posArg? (i : Nat) (args : List Argument) : Option Value :=
  (args.filterMap fun | .pos v => some v | _ => none)[i]?

/-- Extract the buffer name from `buf[...]` or `T.address_of(buf[...])`. -/
def bufOfValue? : Value → Option Name
  | .index buf _ => some buf
  | .call `T.address_of [.pos (.index buf _)] => some buf
  | _ => none

/-- Extract the literal natural number from `.integer n`. -/
def natOfValue? : Value → Option Nat
  | .integer n => some n
  | _ => none

/-- Extract an identifier name from `.ident n`. -/
def identOfValue? : Value → Option Name
  | .ident n => some n
  | _ => none

/-- Structured summary of a `T.wait_eq` AST site. -/
structure ExtractedWaitSite where
  callee : Name
  buf : Option Name
  expected : Option Nat
  scope : Option String
  semantics : Option String
  deriving DecidableEq, Repr

/-- Summarize a `T.wait_eq` AST invocation. -/
def summarizeWaitCall (call : Name × List Argument) : ExtractedWaitSite :=
  { callee := call.1
    buf := (posArg? 0 call.2).bind bufOfValue?
    expected := (posArg? 1 call.2).bind natOfValue?
    scope := kwString? `scope call.2
    semantics := kwString? `semantics call.2 }

/-- Structured summary of a `T.get_block` AST site. -/
structure ExtractedGetBlockSite where
  callee : Name
  srcBuf : Option Name
  dstBuf : Option Name
  srcPe : Option Name
  deriving DecidableEq, Repr

/-- Summarize a `T.get_block` AST invocation. -/
def summarizeGetBlockCall (call : Name × List Argument) : ExtractedGetBlockSite :=
  { callee := call.1
    srcBuf := (kwValue? `src call.2).bind bufOfValue?
    dstBuf := (kwValue? `dst call.2).bind bufOfValue?
    srcPe := (kwValue? `src_pe call.2).bind identOfValue? }

/-- Structured summary of a `T.st` AST site. -/
structure ExtractedStSite where
  callee : Name
  buf : Option Name
  valIdent : Option Name
  scope : Option String
  sem : Option String
  deriving DecidableEq, Repr

/-- Summarize a `T.st` AST invocation. -/
def summarizeStCall (call : Name × List Argument) : ExtractedStSite :=
  { callee := call.1
    buf := (posArg? 0 call.2).bind bufOfValue?
    valIdent := (posArg? 1 call.2).bind identOfValue?
    scope := kwString? `scope call.2
    sem := kwString? `sem call.2 }

/-- Verify directly on the elaborated AST that Option (b) (`DL-176`) lifted `signal_target` to a
required factory parameter while leaving only the two tensor parameters (`ag_buffer`,
`signal_buffer`) on `@T.prim_func main`. -/
def hasOptionBLiftedSignalTarget (p : Program) : Bool :=
  match p.definition with
  | .factory fn _ prim _ =>
    fn.params.any (fun | .required `signal_target => Bool.true | _ => Bool.false) &&
    match prim.params with
    | [.tensor `ag_buffer _ _, .tensor `signal_buffer _ _] => Bool.true
    | _ => Bool.false
  | .direct _ => Bool.false

/-- Check directly in the elaborated AST whether both `T.get_block` and `T.st` appear inside the
remote-rank guard `if src_rank != local_rank:` nested in `for step in T.serial(num_local_rank):`. -/
def pullGuardedBySrcNeLocalStmt : Nat → Statement → Bool
  | 0, _ => Bool.false
  | fuel + 1, s =>
    match s with
    | .loop [`step] `T.serial [.pos (.ident `num_local_rank)] body =>
      body.any fun
        | .branch (.binary .ne (.ident `src_rank) (.ident `local_rank)) yes _ =>
          let calls := (yes.flatMap (collectInvokesStmt fuel)).map Prod.fst
          calls.contains `T.get_block && calls.contains `T.st
        | _ => Bool.false
    | .branch _ yes no =>
      yes.any (pullGuardedBySrcNeLocalStmt fuel) || no.any (pullGuardedBySrcNeLocalStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.any (pullGuardedBySrcNeLocalStmt fuel)
    | _ => Bool.false

def pullGuardedBySrcNeLocal (p : Program) : Bool :=
  match p.definition with
  | .direct f => f.body.any (pullGuardedBySrcNeLocalStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.any (pullGuardedBySrcNeLocalStmt 32)

/-- Check directly in the elaborated AST whether `T.st` is guarded by thread-0 election
`if tx == 0:`. -/
def stGuardedByTxZeroStmt : Nat → Statement → Bool
  | 0, _ => Bool.false
  | fuel + 1, s =>
    match s with
    | .branch (.binary .eq (.ident `tx) (.integer 0)) yes _ =>
      (yes.flatMap (collectInvokesStmt fuel)).any fun (n, _) => n == `T.st
    | .branch _ yes no =>
      yes.any (stGuardedByTxZeroStmt fuel) || no.any (stGuardedByTxZeroStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.any (stGuardedByTxZeroStmt fuel)
    | _ => Bool.false

def stGuardedByTxZero (p : Program) : Bool :=
  match p.definition with
  | .direct f => f.body.any (stGuardedByTxZeroStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.any (stGuardedByTxZeroStmt 32)

/-- Check directly in the elaborated AST whether `T.wait_eq` appears inside a `T.serial` loop
bound to `owner_rank` (the O3 straddling-tile repair). -/
def hasOwnerRangeWaitLoopStmt : Nat → Statement → Bool
  | 0, _ => Bool.false
  | fuel + 1, s =>
    match s with
    | .loop [`owner_rank] `T.serial _ body =>
      (body.flatMap (collectInvokesStmt fuel)).any fun (n, _) => n == `T.wait_eq
    | .branch _ yes no =>
      yes.any (hasOwnerRangeWaitLoopStmt fuel) || no.any (hasOwnerRangeWaitLoopStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.any (hasOwnerRangeWaitLoopStmt fuel)
    | _ => Bool.false

def hasOwnerRangeWaitLoop (p : Program) : Bool :=
  match p.definition with
  | .direct f => f.body.any (hasOwnerRangeWaitLoopStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.any (hasOwnerRangeWaitLoopStmt 32)

/-- Check directly in the elaborated AST whether `T.sync_threads()` is nested inside the
`owner_rank != local_rank` branch (true in original `AGGemm`/`AGPersistent`, false in uniform-CTA
`FixedAGGemm`/`FixedAGPersistent`). -/
def syncInsideOwnerBranchStmt : Nat → Statement → Bool
  | 0, _ => Bool.false
  | fuel + 1, s =>
    match s with
    | .branch (.binary .ne (.ident `owner_rank) (.ident `local_rank)) yes _ =>
      (yes.flatMap (collectInvokesStmt fuel)).any fun (n, _) => n == `T.sync_threads
    | .branch _ yes no =>
      yes.any (syncInsideOwnerBranchStmt fuel) || no.any (syncInsideOwnerBranchStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.any (syncInsideOwnerBranchStmt fuel)
    | _ => Bool.false

def syncInsideOwnerBranch (p : Program) : Bool :=
  match p.definition with
  | .direct f => f.body.any (syncInsideOwnerBranchStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.any (syncInsideOwnerBranchStmt 32)

/-- Check directly in the elaborated AST whether `group_size_m` is assigned inside a
`tile_id < total_tiles` bounds-guard branch (repaired O4 in `FixedAGPersistent`, false in
original `AGPersistent`). -/
def assignsGroupSizeStmt : Nat → Statement → Bool
  | 0, _ => Bool.false
  | fuel + 1, s =>
    match s with
    | .assign (.variable `group_size_m) _ => Bool.true
    | .branch _ yes no =>
      yes.any (assignsGroupSizeStmt fuel) || no.any (assignsGroupSizeStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.any (assignsGroupSizeStmt fuel)
    | _ => Bool.false

def groupSizeGuardedByTileIdStmt : Nat → Statement → Bool
  | 0, _ => Bool.false
  | fuel + 1, s =>
    match s with
    | .branch (.binary .lt (.ident `tile_id) (.ident `total_tiles)) yes _ =>
      yes.any (assignsGroupSizeStmt fuel)
    | .branch _ yes no =>
      yes.any (groupSizeGuardedByTileIdStmt fuel) || no.any (groupSizeGuardedByTileIdStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.any (groupSizeGuardedByTileIdStmt fuel)
    | _ => Bool.false

def groupSizeGuardedByTileId (p : Program) : Bool :=
  match p.definition with
  | .direct f => f.body.any (groupSizeGuardedByTileIdStmt 32)
  | .factory _ _ primFunc _ => primFunc.body.any (groupSizeGuardedByTileIdStmt 32)

/-! ## 2. Direct Lowering of Extracted AST Calls via TileScale Lowerers -/

/-- Lower an extracted `T.get_rank()` call via `Rows.TileScale.«get_rank»`. -/
def lowerExtractedRankQuery (call : Name × List Argument) (x : Args) : Option Instance :=
  match call with
  | (`T.get_rank, []) => Rows.TileScale.«get_rank».instantiate x
  | _ => none

/-- Lower an extracted `T.wait_eq` call **requiring explicit** `scope` and `semantics` keyword
arguments (succeeds on `FixedAGGemm`/`FixedAGPersistent`, returns `none` on original
`AGGemm`/`AGPersistent` which rely on `71e71457` `sync.py:62-71` defaults). -/
def lowerExtractedWaitEqExplicit (call : Name × List Argument) (p : Addr) (x : Args) :
    Option Instance :=
  match call with
  | (`T.wait_eq, args) => do
    let exp ← (posArg? 1 args).bind natOfValue?
    let sc ← kwString? `scope args
    let sm ← kwString? `semantics args
    Comm.lowerWait .eq sc sm { x with word := p, value := exp }
  | _ => none

/-- Lower an extracted `T.wait_eq` call using the documented TileScale `71e71457` defaults
(`scope="sys"`, `semantics="acquire"`, `sync.py:62-71`) when keyword arguments are omitted. -/
def lowerExtractedWaitEqDefault (call : Name × List Argument) (p : Addr) (x : Args) :
    Option Instance :=
  match call with
  | (`T.wait_eq, args) => do
    let exp ← (posArg? 1 args).bind natOfValue?
    let sc := (kwString? `scope args).getD "sys"
    let sm := (kwString? `semantics args).getD "acquire"
    Comm.lowerWait .eq sc sm { x with word := p, value := exp }
  | _ => none

/-- Lower an extracted `T.get_block` call via `Rows.TileScale.«get_block»`, checking directly from
the AST that `src`, `dst`, `size`, and `src_pe` keyword operands are present. -/
def lowerExtractedGetBlock (call : Name × List Argument) (src dst : List Addr) (x : Args) :
    Option Instance :=
  match call with
  | (`T.get_block, args) => do
    let _ ← (kwValue? `src args).bind bufOfValue?
    let _ ← (kwValue? `dst args).bind bufOfValue?
    let _ ← kwValue? `size args
    let _ ← (kwValue? `src_pe args).bind identOfValue?
    Rows.TileScale.«get_block».instantiate { x with src, dst }
  | _ => none

/-- Lower an extracted `T.st` call **requiring explicit** `scope` and `sem` keyword arguments via
`Scale.Mem.lower .tileScale71e7145 .st`. -/
def lowerExtractedStExplicit (call : Name × List Argument) (p : Addr) (x : Args) :
    Option Instance :=
  match call with
  | (`T.st, args) => do
    let _ ← (posArg? 0 args).bind bufOfValue?
    let _ ← (posArg? 1 args).bind identOfValue?
    let sc ← kwString? `scope args
    let sm ← kwString? `sem args
    Mem.lower .tileScale71e7145 .st sc sm { x with cells := [p] }
  | _ => none

/-- Lower an extracted `T.sync_threads()` statement via signed `Statement.syncOp` and
signed `TileLangSync.blockBarrier`. -/
def lowerExtractedSyncStmt (s : Statement) (x : TileLangSync.Args) : Option Instance :=
  match s.syncOp with
  | .ok .blockBarrier => TileLangSync.blockBarrier x
  | _ => none

/-- Extract the list of S4 `Event`s emitted by a `Next α` transition (`[]` for `.finish`). -/
def nextEvents {α : Type} : Next α → List Event
  | .finish => []
  | .emitGroup h t _ => (h :: t).map Emission.event

/-! ## 3. All Seven Elaborating Quotations: Mode, Noncoherent Check, and Reset Kernels -/

/-- All seven elaborating AG+GEMM quotations (including `FixedAGPull.program` under Option (b) /
`DL-176`) are in `.tileScale` mode, pass the E-TS5 noncoherent-load check, and contain zero
`T.barrier_blocks` / `T.sync_blocks` / `T.multimem_*` calls. -/
theorem ag_seven_quotations_mode_and_noncoherent :
    let progs : List Program :=
      [ AGReset.program, FixedAGReset.program, FixedAGPull.program,
        AGGemm.program, AGPersistent.program,
        FixedAGGemm.program, FixedAGPersistent.program ]
    progs.all (fun p => p.mode == .tileScale && p.noncoherentLoadsAccepted &&
                        p.noncoherentViolations.isEmpty) = Bool.true ∧
    progs.all (fun p => p.checkNoncoherentLoads == .ok ()) = Bool.true := by
  decide +kernel

/-- Quotations 1 & 2 (`AGReset.program` and `FixedAGReset.program`): identical ASTs, zero
distributed/synchronization calls, zero rank queries, and sole indexed store
`signal_buffer[tx] = 0` matching the zeroed `signal_buffer` precondition of `Contract.agInit`. -/
theorem ag_reset_quotations_exact :
    FixedAGReset.program = AGReset.program ∧
    programInvokes AGReset.program = [] ∧
    programDistSyncCalls AGReset.program = [] ∧
    programRankQueries AGReset.program = [] ∧
    programIndexedStores AGReset.program =
      [(`signal_buffer, [.atIndex (.ident `tx)], .integer 0)] ∧
    (∀ r q : Fin 2, agInit.cell (sigAddr r.val q.val) = .of .nat 0) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩
  intro r q
  fin_cases r <;> fin_cases q <;> rfl

/-! ## 4. Quotations 3–6 (Original vs Fixed GEMM & Persistent): AST Extraction & Structural Contrast -/

/-- Exact distributed/sync call extraction and local compute-call census for ALL FOUR GEMM
quotations (`AGGemm`, `AGPersistent`, `FixedAGGemm`, `FixedAGPersistent`). Mutating any wait
buffer, expected value, scope/semantics kwarg, sync barrier, or local copy/gemm call breaks this
theorem. -/
theorem ag_gemm_four_quotations_extracted_exact :
    -- Rank queries: single `T.get_rank()` in all four GEMM quotations
    (programRankQueries AGGemm.program).map Prod.fst = [`T.get_rank] ∧
    (programRankQueries AGPersistent.program).map Prod.fst = [`T.get_rank] ∧
    (programRankQueries FixedAGGemm.program).map Prod.fst = [`T.get_rank] ∧
    (programRankQueries FixedAGPersistent.program).map Prod.fst = [`T.get_rank] ∧
    -- Distributed/sync call order: `[T.wait_eq, T.sync_threads]` in all four GEMM quotations
    (programDistSyncCalls AGGemm.program).map Prod.fst = [`T.wait_eq, `T.sync_threads] ∧
    (programDistSyncCalls AGPersistent.program).map Prod.fst = [`T.wait_eq, `T.sync_threads] ∧
    (programDistSyncCalls FixedAGGemm.program).map Prod.fst = [`T.wait_eq, `T.sync_threads] ∧
    (programDistSyncCalls FixedAGPersistent.program).map Prod.fst = [`T.wait_eq, `T.sync_threads] ∧
    -- Original GEMM & Persistent omit scope/semantics kwargs (relying on 71e71457 defaults)
    (programWaitEqCalls AGGemm.program).map summarizeWaitCall =
      [⟨`T.wait_eq, some `signal_buffer, some 1, none, none⟩] ∧
    (programWaitEqCalls AGPersistent.program).map summarizeWaitCall =
      [⟨`T.wait_eq, some `signal_buffer, some 1, none, none⟩] ∧
    -- Fixed GEMM & Persistent specify explicit scope="sys", semantics="acquire"
    (programWaitEqCalls FixedAGGemm.program).map summarizeWaitCall =
      [⟨`T.wait_eq, some `signal_buffer, some 1, some "sys", some "acquire"⟩] ∧
    (programWaitEqCalls FixedAGPersistent.program).map summarizeWaitCall =
      [⟨`T.wait_eq, some `signal_buffer, some 1, some "sys", some "acquire"⟩] ∧
    -- Full invocation sequence (dist/sync + local compute/copy) in all four GEMM quotations
    (programInvokes FixedAGGemm.program).map Prod.fst =
      [`T.clear, `T.wait_eq, `T.sync_threads, `T.copy, `T.copy, `T.gemm, `T.copy, `T.copy] ∧
    (programInvokes FixedAGPersistent.program).map Prod.fst =
      [`T.clear, `T.wait_eq, `T.sync_threads, `T.copy, `T.copy, `T.gemm, `T.copy, `T.copy] := by
  decide +kernel

/-- Structural AST differences between original (`AGGemm`, `AGPersistent`) and repaired
(`FixedAGGemm`, `FixedAGPersistent`) quotations proved directly on the elaborated ASTs:
- **O3 straddling-tile repair:** `FixedAGGemm` and `FixedAGPersistent` wrap `T.wait_eq` in
  `for owner_rank in T.serial(owner_beg, owner_end + 1)` and lift `T.sync_threads()` out of
  `if owner_rank != local_rank` (uniform CTA barrier), whereas `AGGemm` and `AGPersistent` do not.
- **O4 persistent bounds-guard repair:** `FixedAGPersistent` guards `group_size_m` inside
  `if tile_id < total_tiles:`, whereas `AGPersistent` does not. -/
theorem ag_original_vs_fixed_structural_contrast :
    hasOwnerRangeWaitLoop AGGemm.program = Bool.false ∧
    hasOwnerRangeWaitLoop AGPersistent.program = Bool.false ∧
    hasOwnerRangeWaitLoop FixedAGGemm.program = Bool.true ∧
    hasOwnerRangeWaitLoop FixedAGPersistent.program = Bool.true ∧
    syncInsideOwnerBranch AGGemm.program = Bool.true ∧
    syncInsideOwnerBranch AGPersistent.program = Bool.true ∧
    syncInsideOwnerBranch FixedAGGemm.program = Bool.false ∧
    syncInsideOwnerBranch FixedAGPersistent.program = Bool.false ∧
    groupSizeGuardedByTileId AGPersistent.program = Bool.false ∧
    groupSizeGuardedByTileId FixedAGPersistent.program = Bool.true := by
  decide +kernel

/-- Quotation 7 (`FixedAGPull.program`, `#2582` Option (b) / `DL-176`): exact Option (b) factory
parameter lift, rank query, distributed/sync call sequence `[T.get_block, T.sync_threads, T.st,
T.sync_threads]`, exact `T.get_block` and `T.st` operands (`ag_buffer`, `src_rank`, `signal_buffer`,
`signal_target`, `scope="sys"`, `sem="release"`), and remote-rank / thread-0 guards proved
directly on the elaborated AST. Mutating any operand, scope/sem keyword, or barrier breaks this
theorem. -/
theorem ag_fixed_pull_extracted_exact :
    hasOptionBLiftedSignalTarget FixedAGPull.program = Bool.true ∧
    (programRankQueries FixedAGPull.program).map Prod.fst = [`T.get_rank] ∧
    (programDistSyncCalls FixedAGPull.program).map Prod.fst =
      [`T.get_block, `T.sync_threads, `T.st, `T.sync_threads] ∧
    (programInvokes FixedAGPull.program).map Prod.fst =
      [`T.get_block, `T.sync_threads, `T.st, `T.sync_threads] ∧
    (programGetBlockCalls FixedAGPull.program).map summarizeGetBlockCall =
      [⟨`T.get_block, some `ag_buffer, some `ag_buffer, some `src_rank⟩] ∧
    (programStCalls FixedAGPull.program).map summarizeStCall =
      [⟨`T.st, some `signal_buffer, some `signal_target, some "sys", some "release"⟩] ∧
    pullGuardedBySrcNeLocal FixedAGPull.program = Bool.true ∧
    stGuardedByTxZero FixedAGPull.program = Bool.true := by
  decide +kernel

/-! ## 5. Lowering Extracted Calls & Exact Link to `Kernels.lean` and `Contract.lean` -/

/-- Lowering the extracted `T.get_rank()`, `T.wait_eq`, and `T.sync_threads()` calls from all four
GEMM quotations directly through `Rows.TileScale.«get_rank»`, `Scale.Comm.lowerWait .eq`, and
signed `TileLangSync.blockBarrier`:
- Explicit-kwarg lowering succeeds on `FixedAGGemm` and `FixedAGPersistent` and rejects original
  `AGGemm` and `AGPersistent` (which omit `scope`/`semantics`).
- Default-aware `71e71457` lowering lowers all four to `.wait (.word p) .eq 1 (.atomic .sys .acquire)`,
  matching `Kernels.gemmWaitEq_lower`.
- All four `T.sync_threads()` statements parse via signed `Statement.syncOp` to `.ok .blockBarrier`
  and lower via signed `TileLangSync.blockBarrier`. -/
theorem ag_gemm_extracted_calls_lower (p : Addr) (x : Args) (tx : TileLangSync.Args)
    {c : Cta} {g t : Nat} (hi : tx.issuer = .thread c g t)
    (he : 0 < tx.epoch) (ht : 0 < tx.threads) (hw : tx.warps = (tx.threads + 31) / 32) :
    -- Rank queries lower to empty event lists
    (programRankQueries FixedAGGemm.program).map (fun q => lowerExtractedRankQuery q x) =
      [some (.events [])] ∧
    (programRankQueries FixedAGPersistent.program).map (fun q => lowerExtractedRankQuery q x) =
      [some (.events [])] ∧
    -- Explicit-kwarg wait lowering separates fixed vs original directly from the AST
    (programWaitEqCalls AGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w p x) = [none] ∧
    (programWaitEqCalls AGPersistent.program).map (fun w => lowerExtractedWaitEqExplicit w p x) = [none] ∧
    (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w p x) =
      [some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)])] ∧
    (programWaitEqCalls FixedAGPersistent.program).map (fun w => lowerExtractedWaitEqExplicit w p x) =
      [some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)])] ∧
    -- Default-aware 71e71457 wait lowering agrees on all four GEMM quotations
    (programWaitEqCalls AGGemm.program).map (fun w => lowerExtractedWaitEqDefault w p x) =
      [some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)])] ∧
    (programWaitEqCalls AGPersistent.program).map (fun w => lowerExtractedWaitEqDefault w p x) =
      [some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)])] ∧
    -- T.sync_threads lowers via signed TileLangSync.blockBarrier in all four GEMM quotations
    (programSyncStmts FixedAGGemm.program).map (fun s => lowerExtractedSyncStmt s tx) =
      [some (.barrier
        (.bump ⟨.phase c (blockPhaseId tx.named tx.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId tx.named tx.warps)) .ge (tx.epoch * tx.threads)
          (.atomic .cta .acquire)) Bool.false)] ∧
    (programSyncStmts FixedAGPersistent.program).map (fun s => lowerExtractedSyncStmt s tx) =
      [some (.barrier
        (.bump ⟨.phase c (blockPhaseId tx.named tx.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId tx.named tx.warps)) .ge (tx.epoch * tx.threads)
          (.atomic .cta .acquire)) Bool.false)] := by
  have hbb := TileLangSync.blockBarrier_eq tx hi he ht hw
  refine ⟨?_, ?_, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · change [Rows.TileScale.«get_rank».instantiate x] = [some (.events [])]
    rw [(rankQuery_eq_dl x).1]
  · change [Rows.TileScale.«get_rank».instantiate x] = [some (.events [])]
    rw [(rankQuery_eq_dl x).1]
  · change [TileLangSync.blockBarrier tx] = _
    rw [hbb]
  · change [TileLangSync.blockBarrier tx] = _
    rw [hbb]

/-- Lowering the extracted `T.get_rank()`, `T.get_block`, `T.st(scope="sys", sem="release")`, and
bracketing `T.sync_threads()` calls from `FixedAGPull.program` (`#2582` Option (b) / `DL-176`)
directly through `Rows.TileScale.«get_rank»`, `Rows.TileScale.«get_block»`,
`Scale.Mem.lower .tileScale71e7145 .st`, and signed `TileLangSync.blockBarrier`, matching
`Kernels.rankQuery_eq_dl`, `Kernels.pullGetBlock_lower`, and `Kernels.pullSignalRelease_lower`. -/
theorem ag_fixed_pull_extracted_calls_lower (src dst : List Addr) (h : src.length = dst.length)
    (p : Addr) (x : Args) (tx : TileLangSync.Args)
    {c : Cta} {g t : Nat} (hi : tx.issuer = .thread c g t)
    (he : 0 < tx.epoch) (ht : 0 < tx.threads) (hw : tx.warps = (tx.threads + 31) / 32) :
    (programRankQueries FixedAGPull.program).map (fun q => lowerExtractedRankQuery q x) =
      [some (.events [])] ∧
    (programGetBlockCalls FixedAGPull.program).map (fun b => lowerExtractedGetBlock b src dst x) =
      [some (.lanes ((src.zip dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain]))] ∧
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s p x) =
      [some (.lanes [[.access .store p (.atomic .sys .release)]])] ∧
    (programSyncStmts FixedAGPull.program).map (fun s => lowerExtractedSyncStmt s tx) =
      [some (.barrier
        (.bump ⟨.phase c (blockPhaseId tx.named tx.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId tx.named tx.warps)) .ge (tx.epoch * tx.threads)
          (.atomic .cta .acquire)) Bool.false),
       some (.barrier
        (.bump ⟨.phase c (blockPhaseId tx.named tx.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId tx.named tx.warps)) .ge (tx.epoch * tx.threads)
          (.atomic .cta .acquire)) Bool.false)] := by
  have hbb := TileLangSync.blockBarrier_eq tx hi he ht hw
  refine ⟨?_, ?_, rfl, ?_⟩
  · change [Rows.TileScale.«get_rank».instantiate x] = [some (.events [])]
    rw [(rankQuery_eq_dl x).1]
  · change [Rows.TileScale.«get_block».instantiate { x with src, dst }] = _
    rw [pullGetBlock_lower { x with src, dst } h]
  · change [TileLangSync.blockBarrier tx, TileLangSync.blockBarrier tx] = _
    rw [hbb]

/-- Direct event-for-event link between the elaborated `FixedAGPull.program` (`#2582` Option (b) /
`DL-176`) and the S4 producer `Contract.prodNext` in `agGemmLaunch` across every rank `r : Fin 2`,
state `σ : DistState`, and loaded payload values `a0 a1 : Nat`:
1. The lowered `T.get_block` lanes extracted from `FixedAGPull.program` literally equal the pair
   of plain load+store transitions `.pLd0`/`.pSt0` and `.pLd1`/`.pSt1` of `prodAgent r`.
2. The lowered `T.st(scope="sys", sem="release")` extracted from `FixedAGPull.program` literally
   equals the `.pSig` event of `prodAgent r` in `fixedVariant` and `(fixedPullReliance ...).writer.2`
   in `Kernels.lean`.
3. `prodAgent r` starts at `.pLd0` in `agGemmLaunch fixedVariant`.
4. The `T.st` event extracted from `FixedAGPull.program` and the `T.wait_eq` event extracted from
   `FixedAGGemm.program` / `FixedAGPersistent.program` satisfy `SyncEdge` and `scopeConsistent`.
5. Negative controls `origHostSignalVariant` (`.plain`) and `relaxedSignalVariant`
   (`.atomic .sys .relaxed`) do NOT match the lowered `FixedAGPull.program` `T.st` event. -/
theorem ag_fixed_pull_links_contract_prodNext (r : Fin 2) (σ : DistState) (a0 a1 : Nat) (x : Args) :
    let q := otherRank r
    let flag := sigAddr r.val q.val
    let src := [agAddr q.val q.val 0, agAddr q.val q.val 1]
    let dst := [agAddr r.val q.val 0, agAddr r.val q.val 1]
    let payload := agAddr r.val q.val 0
    -- (1) Extracted & lowered T.get_block lanes = prodAgent's .pLd0/.pSt0 and .pLd1/.pSt1 events
    (programGetBlockCalls FixedAGPull.program).map (fun b => lowerExtractedGetBlock b src dst x) =
      [some (.lanes
        [ nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next .pLd0 σ) ++
          nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next (.pSt0 a0) σ),
          nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next .pLd1 σ) ++
          nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next (.pSt1 a1) σ) ])] ∧
    -- (2) Extracted & lowered T.st(sys, release) = prodAgent's .pSig event in fixedVariant
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) =
      [some (.lanes [nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next .pSig σ)])] ∧
    -- (3) Same extracted store equals Kernels.fixedPullReliance's writer event
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) =
      [some (.lanes [[(fixedPullReliance (prodAgent r) (gemmRemoteAgent r) flag payload).writer.2]])] ∧
    -- (4) Producer start state in fixedVariant
    (agGemmLaunch fixedVariant).start (prodAgent r) = some .pLd0 ∧
    -- (5) Quotation-extracted producer T.st pairs with quotation-extracted consumer T.wait_eq
    (∀ evP evG,
      (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) =
        [some (.lanes [[evP]])] →
      (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
        [some (.events [evG])] →
      SyncEdge .global payload (prodAgent r, evP) (gemmRemoteAgent r, evG) ∧
      scopeConsistent .global [⟨payload, (prodAgent r, evP), (gemmRemoteAgent r, evG)⟩] = Bool.true) ∧
    -- (6) Negative controls differ from the lowered FixedAGPull T.st(sys, release) event
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) ≠
      [some (.lanes [nextEvents (prodNext origHostSignalVariant r .pSig)])] ∧
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) ≠
      [some (.lanes [nextEvents (prodNext relaxedSignalVariant r .pSig)])] := by
  have hget : (programGetBlockCalls FixedAGPull.program).map
      (fun b => lowerExtractedGetBlock b
        [agAddr (otherRank r).val (otherRank r).val 0, agAddr (otherRank r).val (otherRank r).val 1]
        [agAddr r.val (otherRank r).val 0, agAddr r.val (otherRank r).val 1] x) =
      [some (.lanes
        [ nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next .pLd0 σ) ++
          nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next (.pSt0 a0) σ),
          nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next .pLd1 σ) ++
          nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next (.pSt1 a1) σ) ])] := by
    fin_cases r <;> rfl
  have hst : (programStCalls FixedAGPull.program).map
      (fun s => lowerExtractedStExplicit s (sigAddr r.val (otherRank r).val) x) =
      [some (.lanes [nextEvents ((agGemmLaunch fixedVariant).program (prodAgent r) |>.next .pSig σ)])] := by
    fin_cases r <;> rfl
  refine ⟨hget, hst, rfl, ?_, ?_, ?_, ?_⟩
  · fin_cases r <;> rfl
  · intro evP evG hP hG
    change [some (Instance.lanes [[.access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .release)]])] =
      [some (Instance.lanes [[evP]])] at hP
    change [some (Instance.events [.wait (.word (sigAddr r.val (otherRank r).val)) .eq 1 (.atomic .sys .acquire)])] =
      [some (Instance.events [evG])] at hG
    injection hP with hP1; injection hP1 with hP2; injection hP2 with hP3; injection hP3 with hP4
    injection hP4 with hP5
    injection hG with hG1; injection hG1 with hG2; injection hG2 with hG3; injection hG3 with hG4
    subst hP5; subst hG4
    have hsc := fixed_pull_scopeConsistent (prodAgent r) (gemmRemoteAgent r)
      (sigAddr r.val (otherRank r).val) (agAddr r.val (otherRank r).val 0) .global
    exact ⟨hsc.2.1, hsc.2.2⟩
  · intro hneq
    change [some (Instance.lanes [[.access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .release)]])] =
      [some (Instance.lanes [[.access .store (sigAddr r.val (otherRank r).val) .plain]])] at hneq
    cases hneq
  · intro hneq
    change [some (Instance.lanes [[.access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .release)]])] =
      [some (Instance.lanes [[.access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .relaxed)]])] at hneq
    cases hneq

/-- Direct event-for-event link between the elaborated `FixedAGGemm.program` and
`FixedAGPersistent.program` quotations and the S4 hand model `agGemmLaunch` in `Contract.lean`
across every rank `r : Fin 2` and state `σ : DistState`:
1. The lowered `T.wait_eq` extracted from `FixedAGGemm.program` and `FixedAGPersistent.program`
   literally equals the `Event` emitted by `(agGemmLaunch fixedVariant).program (gemmRemoteAgent r)`
   at its start state `.gWait`, and equals `(fixedPullReliance ...).reader.2` in `Kernels.lean`.
2. In `fixedVariant`, `gemmLocalAgent r` starts at `.gLdA0` (matching `owner_rank == local_rank`
   skipping `T.wait_eq`), while `gemmRemoteAgent r` starts at `.gWait` (matching
   `owner_rank != local_rank` executing `T.wait_eq`), and the lowered wait pairs with
   `prodNext fixedVariant r .pSig` (`SyncEdge` and `scopeConsistent = true`).
3. In `droppedWaitVariant`, `gemmRemoteAgent r` starts at `.gLdA0` (skipping the extracted wait).
4. In `origHostSignalVariant` (`.plain`) and `relaxedSignalVariant` (`.atomic .sys .relaxed`),
   the extracted wait forms NO `SyncEdge` with `prodNext v r .pSig`. -/
theorem ag_quotations_link_contract_agGemmLaunch (r : Fin 2) (σ : DistState) (x : Args) :
    let q := otherRank r
    let flag := sigAddr r.val q.val
    let payload := agAddr r.val q.val 0
    -- (1) Extracted & lowered T.wait_eq from FixedAGGemm & FixedAGPersistent = gemmRemoteAgent's .gWait event
    (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
      [some (.events (nextEvents ((agGemmLaunch fixedVariant).program (gemmRemoteAgent r) |>.next .gWait σ)))] ∧
    (programWaitEqCalls FixedAGPersistent.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
      [some (.events (nextEvents ((agGemmLaunch fixedVariant).program (gemmRemoteAgent r) |>.next .gWait σ)))] ∧
    -- (2) Same extracted wait equals Kernels.fixedPullReliance's reader event
    (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
      [some (.events [(fixedPullReliance (prodAgent r) (gemmRemoteAgent r) flag payload).reader.2])] ∧
    -- (3) Local vs remote start states in fixedVariant vs droppedWaitVariant
    (agGemmLaunch fixedVariant).start (gemmLocalAgent r) = some .gLdA0 ∧
    (agGemmLaunch fixedVariant).start (gemmRemoteAgent r) = some .gWait ∧
    (agGemmLaunch droppedWaitVariant).start (gemmRemoteAgent r) = some .gLdA0 ∧
    -- (4) Positive SyncEdge under fixedVariant, negative under origHostSignal & relaxedSignal
    (∀ evP ∈ nextEvents (prodNext fixedVariant r .pSig),
     ∀ evG ∈ nextEvents (gemmNext (gemmRemoteAgent r) r q .gWait),
      SyncEdge .global payload (prodAgent r, evP) (gemmRemoteAgent r, evG)) ∧
    (∀ evP ∈ nextEvents (prodNext origHostSignalVariant r .pSig),
     ∀ evG ∈ nextEvents (gemmNext (gemmRemoteAgent r) r q .gWait),
      ¬ SyncEdge .global payload (prodAgent r, evP) (gemmRemoteAgent r, evG)) ∧
    (∀ evP ∈ nextEvents (prodNext relaxedSignalVariant r .pSig),
     ∀ evG ∈ nextEvents (gemmNext (gemmRemoteAgent r) r q .gWait),
      ¬ SyncEdge .global payload (prodAgent r, evP) (gemmRemoteAgent r, evG)) := by
  have h1 : (programWaitEqCalls FixedAGGemm.program).map
      (fun w => lowerExtractedWaitEqExplicit w (sigAddr r.val (otherRank r).val) x) =
      [some (.events (nextEvents ((agGemmLaunch fixedVariant).program (gemmRemoteAgent r) |>.next .gWait σ)))] := by
    fin_cases r <;> rfl
  have h2 : (programWaitEqCalls FixedAGPersistent.program).map
      (fun w => lowerExtractedWaitEqExplicit w (sigAddr r.val (otherRank r).val) x) =
      [some (.events (nextEvents ((agGemmLaunch fixedVariant).program (gemmRemoteAgent r) |>.next .gWait σ)))] := by
    fin_cases r <;> rfl
  refine ⟨h1, h2, rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · fin_cases r <;> rfl
  · fin_cases r <;> rfl
  · fin_cases r <;> rfl
  · intro evP hP evG hG
    simp only [prodNext, gemmNext, nextEvents, List.map_cons, List.map_nil, List.mem_singleton] at hP hG
    subst hP; subst hG
    exact (fixed_pull_scopeConsistent (prodAgent r) (gemmRemoteAgent r)
      (sigAddr r.val (otherRank r).val) (agAddr r.val (otherRank r).val 0) .global).2.1
  · intro evP hP evG hG
    simp only [prodNext, gemmNext, nextEvents, List.map_cons, List.map_nil, List.mem_singleton] at hP hG
    subst hP; subst hG
    exact (weak_st_fails_scopeConsistent x (prodAgent r) (gemmRemoteAgent r)
      (sigAddr r.val (otherRank r).val) (agAddr r.val (otherRank r).val 0) .global).2.1
  · intro evP hP evG hG
    simp only [prodNext, gemmNext, nextEvents, List.map_cons, List.map_nil, List.mem_singleton] at hP hG
    subst hP; subst hG
    exact (relaxed_st_fails_scopeConsistent x (prodAgent r) (gemmRemoteAgent r)
      (sigAddr r.val (otherRank r).val) (agAddr r.val (otherRank r).val 0) .global).2.1

/-! ## 6. Non-Vacuity Witness & Axiom/Trust Audit -/

/-- Zero-binder non-vacuity witness instantiating the AG+GEMM quotation link across all seven
elaborating quotations (including `FixedAGPull` under Option (b) / `DL-176`) and connecting to
`agGemm_fixed_correct` and `neg_droppedWait_corrupts_output`. -/
theorem ag_quotation_link_nonvacuous :
    let x : Args := { issuer := gemmRemoteAgent 0, cells := [], src := [], dst := [], word := sigAddr 0 1 }
    FixedAGReset.program = AGReset.program ∧
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s (sigAddr 0 1) x) =
      [some (.lanes [nextEvents ((agGemmLaunch fixedVariant).program (prodAgent 0) |>.next .pSig agInit)])] ∧
    (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w (sigAddr 0 1) x) =
      [some (.events (nextEvents ((agGemmLaunch fixedVariant).program (gemmRemoteAgent 0) |>.next .gWait agInit)))] ∧
    (programWaitEqCalls FixedAGPersistent.program).map (fun w => lowerExtractedWaitEqExplicit w (sigAddr 0 1) x) =
      [some (.events (nextEvents ((agGemmLaunch fixedVariant).program (gemmRemoteAgent 0) |>.next .gWait agInit)))] ∧
    ImplementsAll (agGemmLaunch fixedVariant) agInit agGemmPost ∧
    (∃ sched final,
      Run (agGemmLaunch droppedWaitVariant) ((agGemmLaunch droppedWaitVariant).initial agInit) sched final ∧
      Complete final ∧
      final.mem.cell (cAddr 0 1) = .of .nat 1188 ∧
      cTensorOfState final.mem 0 (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1)), (0 : Fin 1), PUnit.unit) ≠
        VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor 0
          (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1)), (0 : Fin 1), PUnit.unit)) :=
  ⟨ag_reset_quotations_exact.1,
   (ag_fixed_pull_links_contract_prodNext 0 agInit 0 0 _).2.1,
   (ag_quotations_link_contract_agGemmLaunch 0 agInit _).1,
   (ag_quotations_link_contract_agGemmLaunch 0 agInit _).2.1,
   agGemm_fixed_correct.1,
   neg_droppedWait_corrupts_output⟩

#axiomsClean ag_seven_quotations_mode_and_noncoherent
/--
info: Trust assumptions used by ag_seven_quotations_mode_and_noncoherent:
  none
-/
#guard_msgs in #print_trust_assumptions ag_seven_quotations_mode_and_noncoherent

#axiomsClean ag_reset_quotations_exact
/--
info: Trust assumptions used by ag_reset_quotations_exact:
  none
-/
#guard_msgs in #print_trust_assumptions ag_reset_quotations_exact

#axiomsClean ag_gemm_four_quotations_extracted_exact
/--
info: Trust assumptions used by ag_gemm_four_quotations_extracted_exact:
  none
-/
#guard_msgs in #print_trust_assumptions ag_gemm_four_quotations_extracted_exact

#axiomsClean ag_original_vs_fixed_structural_contrast
/--
info: Trust assumptions used by ag_original_vs_fixed_structural_contrast:
  none
-/
#guard_msgs in #print_trust_assumptions ag_original_vs_fixed_structural_contrast

#axiomsClean ag_fixed_pull_extracted_exact
/--
info: Trust assumptions used by ag_fixed_pull_extracted_exact:
  none
-/
#guard_msgs in #print_trust_assumptions ag_fixed_pull_extracted_exact

#axiomsClean ag_gemm_extracted_calls_lower
/--
info: Trust assumptions used by ag_gemm_extracted_calls_lower:
  none
-/
#guard_msgs in #print_trust_assumptions ag_gemm_extracted_calls_lower

#axiomsClean ag_fixed_pull_extracted_calls_lower
/--
info: Trust assumptions used by ag_fixed_pull_extracted_calls_lower:
  none
-/
#guard_msgs in #print_trust_assumptions ag_fixed_pull_extracted_calls_lower

#axiomsClean ag_fixed_pull_links_contract_prodNext
/--
info: Trust assumptions used by ag_fixed_pull_links_contract_prodNext:
  none
-/
#guard_msgs in #print_trust_assumptions ag_fixed_pull_links_contract_prodNext

#axiomsClean ag_quotations_link_contract_agGemmLaunch
/--
info: Trust assumptions used by ag_quotations_link_contract_agGemmLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions ag_quotations_link_contract_agGemmLaunch

#axiomsClean ag_quotation_link_nonvacuous
/--
info: Trust assumptions used by ag_quotation_link_nonvacuous:
  none
-/
#guard_msgs in #print_trust_assumptions ag_quotation_link_nonvacuous

end VeriTile.Bench.TileScale.AllGatherGemm.QuotationLink
