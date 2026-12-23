import VeriTile.TileLang
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.moe.moe_reduce_rs.References
import bench.tilelang.moe.moe_reduce_rs.Kernels
import bench.tilelang.moe.moe_reduce_rs_proof.Contract
import bench.tilelang.moe.moe_reduce_rs_proof.Proofs
import bench.tilelang.moe.moe_reduce_rs_proof.Negative
import bench.tilelang.moe.moe_reduce_rs_proof.Check

/-!
# D4 (`moe_reduce_rs`) TileScale Quotation-to-Hand-Model Link (`QuotationLink.lean`)

Machine-checked link between the `#2582` elaborated `tilescale { ... }` quotations
`VeriTile.Bench.References.D4Gather.program` and `VeriTile.Bench.References.D4Reduce.program`
(AST-checked against `bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py` by
`scripts/check_frontend_references.py`) and the 6-actor S4 hand model `tsLaunch` in
`bench/tilelang/moe/moe_reduce_rs_proof/Contract.lean` (`#196`).

## What is proved directly from the elaborated ASTs (no hand-copied call lists)
1. **E-TS5 noncoherent-load acceptance:** both `D4Gather.program` and `D4Reduce.program`
   satisfy `noncoherentLoadsAccepted = true`, `noncoherentViolations = []`, and
   `checkNoncoherentLoads = .ok ()`.
2. **Direct AST extraction and TileScale primitive lowering:** `extractProgramCalls` traverses
   both elaborated `Program` ASTs (handling both statement invocations `Statement.invoke` and
   value-returning assignments `Statement.assign _ (.call ...)` such as `old_cnt = atom_add(...)`,
   `rank = T.get_rank()`, and `num_ranks = T.get_num_ranks()`). Every extracted call lowers
   through the landed TileScale / TileLang primitive lowerers without hardcoded scope, ordering,
   or wait-value strings:
   - `atom_add` (the `#2582` projected spelling of `T.atom_add`) and `T.st` via
     `VeriTile.TileLang.Scale.Mem.lower .tileScale71e7145`,
   - `T.wait_eq` via `VeriTile.TileLang.Scale.Comm.lowerWait .eq`,
   - `T.put_block` via `VeriTile.Dist.Primitive.Rows.TileScale.«put_block»` (plain per-cell
     load + store lanes matching `consScatterWriteAddrs` in `"symm_reduced_topk"`),
   - `T.get_rank` / `T.get_num_ranks` via `Rows.TileScale.«get_rank»` / `«get_num_ranks»` (`[]`),
   - every `T.sync_threads()` via `Statement.syncOp` (`.blockBarrier`) and signed
     `VeriTile.Dist.Primitive.TileLangSync.blockBarrier`.
3. **Exact ordered event, buffer-region, and launch-level correspondence:**
   - `quotedLaunch?` constructs a `Launch PC` (`reach := .global`) directly from the AST-extracted
     and lowered events of `(D4Gather.program, D4Reduce.program)` — verifying that `T.put_block`
     occurs strictly between `T.wait_eq(gemm_done_flag, 1)` and `T.st(symm_ready, 1)`, and that
     every extracted AST buffer name matches the hand model's `Addr.region`.
   - `quotedLaunch?_eq_tsLaunch` proves
     `quotedLaunch? D4Gather.program D4Reduce.program w vals = some (tsLaunch .sys Bool.true .global w vals)`.
   - `tsLaunch_every_emission_from_quotation` proves that for every actor `a`, `pc : PC`, and
     state `σ`, every `.emitGroup` transition of `tsLaunch .sys Bool.true` emits the exact
     AST-lowered event of `D4Gather.program` or `D4Reduce.program`.
   - `quotedReliances?_eq_tsReliances` builds the static S5 `ScopeReliance` list directly from
     the AST-lowered events and proves `scopeConsistent reach rels = true`.
   - `quoted_d4_moe_reduce_rs` and `quoted_d4_nonvacuity_witness` transport the full S4 + S7
     correctness theorem and concrete `[[13, 19], [17, 21]]` readback witness to the
     quotation-derived launch.
   - `quoted_d4_scope_downgrade_refutation` proves that rewriting `"sys"` to `"gpu"` in the
     elaborated `D4Reduce.program` AST lowers via `quotedLaunch?` to `tsLaunch .gpu Bool.true`,
     failing both S5 `scopeConsistent` and dynamic S4 `DRF` / `Safe` / `ImplementsAll`.

## Honest boundaries (unlinked abstractions)
- **Address arithmetic & fixed geometry:** index expressions (`pid`, `group_id`, `peer`,
  `src_rank`, `col_base`, `m_tile`, `n_tile`) are abstracted to the 2-rank model addresses
  (`cntAddr`, `flagAddr`, `symmReadyAddr`, `gemmAddr`, `symmAddr`, `outAddr`, with
  `WORLD_SIZE = 2`, `ntokens = 2`, `TOPK = 2`, `N = 2`, `N_CHUNKS = 1`). Buffer region names
  are AST-checked against `Addr.region`, while index arithmetic stays model-level.
- **Control flow & CTA collapse (A14, DL-31):** loops (`for ko`, `for n_chunk`, `for peer`,
  `for m_tile`, `for n_tile`, `for k`, `for src_rank`), `if tx == 0:` / `if peer != rank:` /
  last-tile guards, and intra-CTA `T.sync_threads()` barriers are abstracted to the 6-actor
  CTA-level `tsLaunch` PC machine and `prodAfterRmw` continuation.
- **Compute payloads & A1(a)/(b):** local GEMM / top-k / final-reduction tile compute bodies
  are represented by `prodStoreSeg`, `consScatterSeg`, and `consFinalReduceSeg` rather than
  lowered from the `T.gemm` / `T.Parallel` / `T.copy` AST bodies. The returned old value of
  `atom_add` retains the A1(a)/(b) source-reading boundary documented in `REPORT.md`.

Status: UNSIGNED. Zero `sorry`, zero `axiom`, zero `native_decide`, zero `open private`,
`#print_trust_assumptions` = `none`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.References
open VeriTile.Bench.TileScale.MoeReduceRS.Proof

/-! ## 1. Direct AST Extraction from `VeriTile.TileLang.Program` -/

/-- Structured distributed, synchronization, copy, rank-query, or barrier call site
extracted directly from an elaborated `VeriTile.TileLang.Program` AST. -/
structure ExtractedCall where
  callee : Name
  targetBuf : Option Name
  dstBuf : Option Name
  val : Option Nat
  scope : Option String
  sem : Option String
  rawStmt : Statement
  deriving Repr, BEq

/-- Callee names tracked during AST extraction of TileScale distributed/sync/barrier calls. -/
def isTrackedCallee (n : Name) : Bool :=
  [ `T.st, `T.ld, `T.atom_add, `atom_add,
    `T.wait_eq, `T.wait_ne, `T.wait_ge, `T.wait_le, `T.wait_gt, `T.wait_lt,
    `T.put_block, `T.get_block, `T.put_warp, `T.get_warp,
    `T.sync_threads, `T.get_rank, `T.get_num_ranks,
    `T.barrier_blocks, `T.sync_blocks,
    `T.multimem_st, `T.multimem_ld_reduce ].contains n

/-- Look up a string-valued keyword argument in a parsed call's argument list. -/
def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Positional arguments of a parsed call, in source order. -/
def posArgs (args : List Argument) : List Value :=
  args.filterMap fun
    | .pos v => some v
    | .keyword _ _ => none

/-- Buffer identifier referenced by an indexed operand `buf[...]` or `T.address_of(buf[...])`. -/
def bufOfValue? : Value → Option Name
  | .index buf _ => some buf
  | .call `T.address_of [.pos (.index buf _)] => some buf
  | _ => none

/-- Natural literal value of an operand, if statically an integer literal. -/
def natOfValue? : Value → Option Nat
  | .integer n => some n
  | _ => none

/-- Build an `ExtractedCall` from a callee name, argument list, and enclosing statement. -/
def mkExtractedCall (callee : Name) (args : List Argument) (rawStmt : Statement) : ExtractedCall :=
  let ps := posArgs args
  { callee
    targetBuf := ps[0]?.bind bufOfValue?
    dstBuf := ps[1]?.bind bufOfValue?
    val := ps[1]?.bind natOfValue?
    scope := kwString? `scope args
    sem := (kwString? `sem args).orElse (fun _ => kwString? `semantics args)
    rawStmt }

/-- Fuel-bounded structural AST traversal extracting every tracked distributed, sync, copy,
rank-query, and barrier call from a `Statement` in exact program order (covering both
`Statement.invoke` and value-returning `Statement.assign _ (.call ...)`). -/
def extractStmtCalls : Nat → Statement → List ExtractedCall
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke callee args =>
      if isTrackedCallee callee then [mkExtractedCall callee args s] else []
    | .assign _ (.call callee args) =>
      if isTrackedCallee callee then [mkExtractedCall callee args s] else []
    | .branch _ yes no =>
      yes.flatMap (extractStmtCalls fuel) ++ no.flatMap (extractStmtCalls fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (extractStmtCalls fuel)
    | _ => []

/-- Extract all tracked distributed, sync, copy, rank-query, and barrier calls directly from
an elaborated `VeriTile.TileLang.Program` in program order. -/
def extractProgramCalls (p : Program) : List ExtractedCall :=
  match p.definition with
  | .direct proc => proc.body.flatMap (extractStmtCalls 32)
  | .factory _ _ primFunc _ => primFunc.body.flatMap (extractStmtCalls 32)

/-- Filter extracted calls to atomic/sync memory-ordering operations (`atom_add`, `T.st`, `T.wait_eq`). -/
def extractSyncCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c =>
    c.callee == `atom_add || c.callee == `T.atom_add || c.callee == `T.st || c.callee == `T.wait_eq

/-- Filter extracted calls to ordering-sensitive distributed operations (atomic/sync plus
peer block copies `T.put_block` / `T.get_block`), preserving relative order. -/
def extractOrderedDistCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c =>
    c.callee == `atom_add || c.callee == `T.atom_add || c.callee == `T.st ||
    c.callee == `T.wait_eq || c.callee == `T.put_block || c.callee == `T.get_block

/-- Filter extracted calls to CTA block barriers (`T.sync_threads`). -/
def extractBarrierCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c => c.callee == `T.sync_threads

/-- Filter extracted calls to rank-query calls (`T.get_rank`, `T.get_num_ranks`). -/
def extractRankQueryCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c => c.callee == `T.get_rank || c.callee == `T.get_num_ranks

/-! ## 2. AST-Driven Lowering via Landed TileScale / TileLang Primitive Lowerers -/

/-- Lower an extracted atomic/sync call directly from its AST fields (`callee`, `scope`,
`sem`/`semantics`, literal `val`) through `Scale.Mem.lower .tileScale71e7145` or
`Scale.Comm.lowerWait .eq`, checking that the AST buffer identifier matches `p.region`. -/
def lowerSyncInstance (c : ExtractedCall) (p : Addr) (issuer : Agent) : Option Primitive.Instance :=
  match c.targetBuf, c.scope, c.sem, c.val with
  | some buf, some sc, some sm, some v =>
    if buf == Name.str Name.anonymous p.region.name then
      match c.callee with
      | `atom_add | `T.atom_add =>
        Scale.Mem.lower .tileScale71e7145 .atomAdd sc sm
          { issuer, cells := [p], src := [], dst := [], word := p, value := v }
      | `T.st =>
        Scale.Mem.lower .tileScale71e7145 .st sc sm
          { issuer, cells := [p], src := [], dst := [], word := p, value := v }
      | `T.wait_eq =>
        Scale.Comm.lowerWait .eq sc sm
          { issuer, cells := [], src := [], dst := [], word := p, value := v }
      | _ => none
    else none
  | _, _, _, _ => none

/-- Unwrap the single S2/S4 `Event` emitted by `lowerSyncInstance`. -/
def lowerSyncEvent (c : ExtractedCall) (p : Addr) (issuer : Agent) : Option Event :=
  match lowerSyncInstance c p issuer with
  | some (.lanes [[ev]]) => some ev
  | some (.events [ev]) => some ev
  | _ => none

/-- Lower an extracted rank-query call via `Rows.TileScale.«get_rank»` / `«get_num_ranks»`. -/
def lowerRankQueryCall (c : ExtractedCall) (x : Primitive.Args) : Option Primitive.Instance :=
  match c.callee with
  | `T.get_rank => Rows.TileScale.«get_rank».instantiate x
  | `T.get_num_ranks => Rows.TileScale.«get_num_ranks».instantiate x
  | _ => none

/-- Lower an extracted peer block-copy call via `Rows.TileScale.«put_block»` / `«get_block»`. -/
def lowerBlockCopyCall (c : ExtractedCall) (x : Primitive.Args) : Option Primitive.Instance :=
  match c.callee with
  | `T.put_block => Rows.TileScale.«put_block».instantiate x
  | `T.get_block => Rows.TileScale.«get_block».instantiate x
  | _ => none

/-- Lower a raw barrier statement through `Statement.syncOp` and signed
`TileLangSync.blockBarrier`. -/
def lowerBlockBarrierStmt (s : Statement) (x : TileLangSync.Args) : Option Primitive.Instance :=
  match s.syncOp with
  | .ok .blockBarrier => TileLangSync.blockBarrier x
  | _ => none

/-- Lower an extracted `T.sync_threads()` call through `Statement.syncOp` and signed
`TileLangSync.blockBarrier`. -/
def lowerBlockBarrierCall (c : ExtractedCall) (x : TileLangSync.Args) : Option Primitive.Instance :=
  lowerBlockBarrierStmt c.rawStmt x

/-! ## 3. E-TS5 Noncoherent-Load Acceptance and Exact AST Extraction for D4 -/

/-- Both elaborated D4 quotations pass the E-TS5 noncoherent-load check. -/
theorem d4_noncoherent_accepted :
    D4Gather.program.noncoherentLoadsAccepted = Bool.true ∧
    D4Gather.program.noncoherentViolations = [] ∧
    D4Gather.program.checkNoncoherentLoads = .ok () ∧
    D4Reduce.program.noncoherentLoadsAccepted = Bool.true ∧
    D4Reduce.program.noncoherentViolations = [] ∧
    D4Reduce.program.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-- Exact extracted call summary `(callee, targetBuf, dstBuf, val, scope, sem)` of
`D4Gather.program` in program order. -/
theorem d4Gather_extracted_calls :
    (extractProgramCalls D4Gather.program).map
      (fun c => (c.callee, c.targetBuf, c.dstBuf, c.val, c.scope, c.sem)) =
    [ (`T.sync_threads, none,                 none, none,   none,       none),
      (`atom_add,       some `gemm_counter,   none, some 1, some "gpu", some "acq_rel"),
      (`T.st,           some `gemm_done_flag, none, some 1, some "gpu", some "release"),
      (`T.st,           some `gemm_counter,   none, some 0, some "gpu", some "relaxed") ] :=
  rfl

/-- Exact extracted call summary `(callee, targetBuf, dstBuf, val, scope, sem)` of
`D4Reduce.program` in program order: `T.put_block` (`local_stage` -> `symm_reduced_topk`)
sits strictly between `T.wait_eq(gemm_done_flag, 1)` and `T.st(symm_ready, 1)`. -/
theorem d4Reduce_extracted_calls :
    (extractProgramCalls D4Reduce.program).map
      (fun c => (c.callee, c.targetBuf, c.dstBuf, c.val, c.scope, c.sem)) =
    [ (`T.get_rank,      none,                 none,                   none,   none,       none),
      (`T.get_num_ranks, none,                 none,                   none,   none,       none),
      (`T.wait_eq,       some `gemm_done_flag, none,                   some 1, some "gpu", some "acquire"),
      (`T.sync_threads,  none,                 none,                   none,   none,       none),
      (`T.sync_threads,  none,                 none,                   none,   none,       none),
      (`T.put_block,     some `local_stage,    some `symm_reduced_topk, none,  none,       none),
      (`T.sync_threads,  none,                 none,                   none,   none,       none),
      (`T.sync_threads,  none,                 none,                   none,   none,       none),
      (`T.st,            some `symm_ready,     none,                   some 1, some "sys", some "release"),
      (`T.wait_eq,       some `symm_ready,     none,                   some 1, some "sys", some "acquire"),
      (`T.sync_threads,  none,                 none,                   none,   none,       none) ] :=
  rfl

/-! ## 4. AST-Lowered Events Match D4's Hand Model in Order, Kind, Region, Scope, and Order -/

/-- Every rank-query call extracted from `D4Reduce.program` (`T.get_rank`, `T.get_num_ranks`)
lowers via `Rows.TileScale` to `some (.events [])`. -/
theorem d4Reduce_rankQueries_lower_empty (x : Primitive.Args) :
    (extractRankQueryCalls D4Reduce.program).map (fun c => lowerRankQueryCall c x) =
      [some (.events []), some (.events [])] :=
  rfl

private theorem d4_barrier_rawStmts :
    (extractBarrierCalls D4Gather.program).map ExtractedCall.rawStmt =
      [.invoke `T.sync_threads []] ∧
    (extractBarrierCalls D4Reduce.program).map ExtractedCall.rawStmt =
      [.invoke `T.sync_threads [], .invoke `T.sync_threads [], .invoke `T.sync_threads [],
       .invoke `T.sync_threads [], .invoke `T.sync_threads []] :=
  ⟨rfl, rfl⟩

private theorem syncThreads_syncOp :
    (Statement.invoke `T.sync_threads []).syncOp = .ok .blockBarrier :=
  rfl

/-- Every `T.sync_threads()` extracted from `D4Gather.program` (1 site) and `D4Reduce.program`
(5 sites) parses via `Statement.syncOp` to `.blockBarrier` and lowers via signed
`TileLangSync.blockBarrier` to a CTA-scope release/acquire phase barrier. -/
theorem d4_barriers_lower_via_tilelangSync
    (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarrierCalls D4Gather.program).map (fun call => lowerBlockBarrierCall call x) =
      [expected] ∧
    (extractBarrierCalls D4Reduce.program).map (fun call => lowerBlockBarrierCall call x) =
      [expected, expected, expected, expected, expected] := by
  have hb : lowerBlockBarrierStmt (.invoke `T.sync_threads []) x =
      some (Primitive.Instance.barrier
        (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
          (.atomic .cta .acquire)) Bool.false) := by
    simp only [lowerBlockBarrierStmt, syncThreads_syncOp]
    exact TileLangSync.blockBarrier_eq x hi he ht hw
  have h1 : (extractBarrierCalls D4Gather.program).map (fun call => lowerBlockBarrierCall call x) =
      ((extractBarrierCalls D4Gather.program).map ExtractedCall.rawStmt).map
        (fun s => lowerBlockBarrierStmt s x) := by
    simp [List.map_map, lowerBlockBarrierCall, Function.comp_def]
  have h2 : (extractBarrierCalls D4Reduce.program).map (fun call => lowerBlockBarrierCall call x) =
      ((extractBarrierCalls D4Reduce.program).map ExtractedCall.rawStmt).map
        (fun s => lowerBlockBarrierStmt s x) := by
    simp [List.map_map, lowerBlockBarrierCall, Function.comp_def]
  rw [h1, h2, d4_barrier_rawStmts.1, d4_barrier_rawStmts.2]
  simp only [List.map_cons, List.map_nil, hb, and_self]

/-- The `T.put_block` call extracted from `D4Reduce.program` targets `"symm_reduced_topk"`
(matching every address in `consScatterWriteAddrs r`) and lowers via
`Rows.TileScale.«put_block»` to plain per-cell load + store lanes (W1). -/
theorem d4Reduce_putBlock_lowers_to_plain_scatter
    (r : Fin 2) (src : List Addr) (hlen : src.length = (consScatterWriteAddrs r).length) :
    let putCalls := (extractProgramCalls D4Reduce.program).filter (·.callee == `T.put_block)
    let x : Primitive.Args :=
      { issuer := tsCons r, cells := [], src, dst := consScatterWriteAddrs r,
        word := symmAddr 0 r 0, value := 0 }
    putCalls.map (fun c => (c.targetBuf, c.dstBuf)) = [(some `local_stage, some `symm_reduced_topk)] ∧
    (∀ p ∈ consScatterWriteAddrs r, p.region = "symm_reduced_topk") ∧
    putCalls.map (fun c => lowerBlockCopyCall c x) =
      [some (.lanes ((src.zip (consScatterWriteAddrs r)).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain]))] := by
  refine ⟨rfl, ?_, ?_⟩
  · intro p hp
    simp only [consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;> rfl
  · have hput := Kernels.consPutBlock_lower
      { issuer := tsCons r, cells := [], src, dst := consScatterWriteAddrs r,
        word := symmAddr 0 r 0, value := 0 } hlen
    change [Rows.TileScale.«put_block».instantiate _] = _
    rw [hput]

/-- Producer AST-to-hand-model ordered event link: lowering the 3 sync calls extracted from
`D4Gather.program` on `[cntAddr r, flagAddr r, cntAddr r]` yields the exact ordered events
emitted by `tsLaunch .sys Bool.true` for producer `tsProd r s` along `[.prodStore, .prodFlag, .prodReset]`. -/
theorem d4Gather_lowered_events_match_hand_model (r s : Fin 2) :
    ((extractSyncCalls D4Gather.program).zip [cntAddr r, flagAddr r, cntAddr r]).map
      (fun (c, p) => lowerSyncEvent c p (tsProd r s)) =
    [ some (prodRmwEmit Bool.true r s).event,
      some (prodFlagEmit r s).event,
      some (prodResetEmit r s).event ] :=
  rfl

/-- Consumer AST-to-hand-model ordered event link: lowering the 3 sync calls extracted from
`D4Reduce.program` on `[flagAddr r, symmReadyAddr (otherRank r) r, symmReadyAddr r (otherRank r)]`
yields the exact ordered events emitted by `tsLaunch .sys Bool.true` for consumer `tsCons r`
along `[.consWaitFlag, .consScatter, .consWaitPeer]`. -/
theorem d4Reduce_lowered_events_match_hand_model (r : Fin 2) :
    ((extractSyncCalls D4Reduce.program).zip
        [flagAddr r, symmReadyAddr (otherRank r) r, symmReadyAddr r (otherRank r)]).map
      (fun (c, p) => lowerSyncEvent c p (tsCons r)) =
    [ some (consWaitFlagEmit r).event,
      some (consPubReadyEmit .sys r).event,
      some (consWaitPeerEmit .sys r).event ] :=
  rfl

/-! ## 5. AST-Derived `quotedLaunch?` and `quotedReliances?` (Launch-Level & S5 Link) -/

/-- Validate the ordered producer call sequence extracted from `gatherProg` and extract its
3 sync sites `[cAtom, cFlag, cReset]` plus preceding `T.sync_threads()` block barrier. -/
def parseGatherSyncSites (gatherProg : Program) :
    Option (ExtractedCall × ExtractedCall × ExtractedCall) :=
  if gatherProg.noncoherentLoadsAccepted then
    match extractProgramCalls gatherProg with
    | [cBar, cAtom, cFlag, cReset] =>
      match cBar.rawStmt.syncOp with
      | .ok .blockBarrier =>
        if cAtom.val == some 1 && cFlag.val == some 1 && cReset.val == some 0 then
          some (cAtom, cFlag, cReset)
        else none
      | _ => none
    | _ => none
  else none

/-- Validate the ordered consumer call sequence extracted from `reduceProg` (including rank
queries, block barriers, and `T.put_block` strictly between `T.wait_eq(gemm_done_flag)` and
`T.st(symm_ready)`) and extract its 3 sync sites `[cWaitFlag, cPubReady, cWaitPeer]`. -/
def parseReduceSyncSites (reduceProg : Program) :
    Option (ExtractedCall × ExtractedCall × ExtractedCall) :=
  if reduceProg.noncoherentLoadsAccepted then
    let qCalls := extractRankQueryCalls reduceProg
    let bCalls := extractBarrierCalls reduceProg
    if qCalls.map ExtractedCall.callee == [`T.get_rank, `T.get_num_ranks] &&
       bCalls.length == 5 &&
       (bCalls.all fun c => match c.rawStmt.syncOp with | .ok .blockBarrier => Bool.true | _ => Bool.false) then
      match extractOrderedDistCalls reduceProg with
      | [cWaitFlag, cPut, cPubReady, cWaitPeer] =>
        if cWaitFlag.val == some 1 && cPubReady.val == some 1 && cWaitPeer.val == some 1 &&
           cPut.callee == `T.put_block &&
           cPut.targetBuf == some `local_stage &&
           cPut.dstBuf == some `symm_reduced_topk then
          some (cWaitFlag, cPubReady, cWaitPeer)
        else none
      | _ => none
    else none
  else none

noncomputable section

/-- Build a 6-actor S4 `Launch PC` (`reach := .global`) directly from the AST-extracted and
TileScale-lowered events of `(gatherProg, reduceProg)`. Returns `none` if any call site is
missing, reordered, targets the wrong buffer region, violates E-TS5 noncoherent-load checks,
or fails `Scale.Mem.lower` / `Scale.Comm.lowerWait`. No scope or ordering is hardcoded. -/
def quotedLaunch? (gatherProg reduceProg : Program) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) : Option (Launch PC) :=
  match parseGatherSyncSites gatherProg, parseReduceSyncSites reduceProg with
  | some (cAtom, cFlag, cReset), some (cWaitFlag, cPubReady, cWaitPeer) =>
    match lowerSyncEvent cAtom (cntAddr 0) (tsProd 0 0),
          lowerSyncEvent cAtom (cntAddr 0) (tsProd 0 1),
          lowerSyncEvent cAtom (cntAddr 1) (tsProd 1 0),
          lowerSyncEvent cAtom (cntAddr 1) (tsProd 1 1),
          lowerSyncEvent cFlag (flagAddr 0) (tsProd 0 0),
          lowerSyncEvent cFlag (flagAddr 0) (tsProd 0 1),
          lowerSyncEvent cFlag (flagAddr 1) (tsProd 1 0),
          lowerSyncEvent cFlag (flagAddr 1) (tsProd 1 1),
          lowerSyncEvent cReset (cntAddr 0) (tsProd 0 0),
          lowerSyncEvent cReset (cntAddr 0) (tsProd 0 1),
          lowerSyncEvent cReset (cntAddr 1) (tsProd 1 0),
          lowerSyncEvent cReset (cntAddr 1) (tsProd 1 1),
          lowerSyncEvent cWaitFlag (flagAddr 0) (tsCons 0),
          lowerSyncEvent cWaitFlag (flagAddr 1) (tsCons 1),
          lowerSyncEvent cPubReady (symmReadyAddr (otherRank 0) 0) (tsCons 0),
          lowerSyncEvent cPubReady (symmReadyAddr (otherRank 1) 1) (tsCons 1),
          lowerSyncEvent cWaitPeer (symmReadyAddr 0 (otherRank 0)) (tsCons 0),
          lowerSyncEvent cWaitPeer (symmReadyAddr 1 (otherRank 1)) (tsCons 1) with
    | some eAtom00, some eAtom01, some eAtom10, some eAtom11,
      some eFlag00, some eFlag01, some eFlag10, some eFlag11,
      some eReset00, some eReset01, some eReset10, some eReset11,
      some eWaitF0, some eWaitF1, some ePub0, some ePub1, some eWaitP0, some eWaitP1 =>
      let atomEv : Fin 2 → Fin 2 → Event
        | ⟨0, _⟩, ⟨0, _⟩ => eAtom00
        | ⟨0, _⟩, ⟨1, _⟩ => eAtom01
        | ⟨1, _⟩, ⟨0, _⟩ => eAtom10
        | ⟨1, _⟩, ⟨1, _⟩ => eAtom11
      let flagEv : Fin 2 → Fin 2 → Event
        | ⟨0, _⟩, ⟨0, _⟩ => eFlag00
        | ⟨0, _⟩, ⟨1, _⟩ => eFlag01
        | ⟨1, _⟩, ⟨0, _⟩ => eFlag10
        | ⟨1, _⟩, ⟨1, _⟩ => eFlag11
      let resetEv : Fin 2 → Fin 2 → Event
        | ⟨0, _⟩, ⟨0, _⟩ => eReset00
        | ⟨0, _⟩, ⟨1, _⟩ => eReset01
        | ⟨1, _⟩, ⟨0, _⟩ => eReset10
        | ⟨1, _⟩, ⟨1, _⟩ => eReset11
      let waitFEv : Fin 2 → Event
        | ⟨0, _⟩ => eWaitF0
        | ⟨1, _⟩ => eWaitF1
      let pubEv : Fin 2 → Event
        | ⟨0, _⟩ => ePub0
        | ⟨1, _⟩ => ePub1
      let waitPEv : Fin 2 → Event
        | ⟨0, _⟩ => eWaitP0
        | ⟨1, _⟩ => eWaitP1
      let qProd (r s : Fin 2) : AgentProgram PC :=
        { segment := fun
            | .prodStore => prodStoreSeg r s vals
            | _ => idleSeg (tsProd r s)
          next := fun
            | .prodStore, _ => .emitGroup ⟨tsProd r s, atomEv r s, .update addOne⟩ [] prodAfterRmw
            | .prodFlag, _ => .emitGroup ⟨tsProd r s, flagEv r s, .store (.of .nat 1)⟩ [] (fun _ => .prodReset)
            | .prodReset, _ => .emitGroup ⟨tsProd r s, resetEv r s, .store (.of .nat 0)⟩ [] (fun _ => .prodFinish)
            | _, _ => .finish }
      let qCons (r : Fin 2) : AgentProgram PC :=
        { segment := fun
            | .consScatter => consScatterSeg r
            | .consFinalReduce => consFinalReduceSeg r
            | _ => idleSeg (tsCons r)
          next := fun
            | .consWaitFlag, _ => .emitGroup ⟨tsCons r, waitFEv r, .noValue⟩ [] (fun _ => .consScatter)
            | .consScatter, _ => .emitGroup ⟨tsCons r, pubEv r, .store (.of .nat 1)⟩ [] (fun _ => .consWaitPeer)
            | .consWaitPeer, _ => .emitGroup ⟨tsCons r, waitPEv r, .noValue⟩ [] (fun _ => .consFinalReduce)
            | _, _ => .finish }
      some {
        program := fun a =>
          match prodLookup a with
          | some (r, s) => qProd r s
          | none =>
            match consLookup a with
            | some r => qCons r
            | none => otherProg a
        start := fun a =>
          match prodLookup a with
          | some _ => some .prodStore
          | none =>
            match consLookup a with
            | some _ => some .consWaitFlag
            | none => none
        symm := isSymm
        reach := .global
        gridRank := fun _ => 2
        abstractInitial := fun _ => 0
        roster := fun _ => none
        cells := w
      }
    | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none
  | _, _ => none

/-- Build the static S5 `ScopeReliance` list directly from the AST-lowered events of
`(gatherProg, reduceProg)`. -/
def quotedReliances? (gatherProg reduceProg : Program) : Option (List ScopeReliance) :=
  match parseGatherSyncSites gatherProg, parseReduceSyncSites reduceProg with
  | some (cAtom, cFlag, _), some (cWaitFlag, cPubReady, cWaitPeer) =>
    match lowerSyncEvent cAtom (cntAddr 0) (tsProd 0 0),
          lowerSyncEvent cAtom (cntAddr 0) (tsProd 0 1),
          lowerSyncEvent cAtom (cntAddr 1) (tsProd 1 0),
          lowerSyncEvent cAtom (cntAddr 1) (tsProd 1 1),
          lowerSyncEvent cFlag (flagAddr 0) (tsProd 0 0),
          lowerSyncEvent cFlag (flagAddr 0) (tsProd 0 1),
          lowerSyncEvent cFlag (flagAddr 1) (tsProd 1 0),
          lowerSyncEvent cFlag (flagAddr 1) (tsProd 1 1),
          lowerSyncEvent cWaitFlag (flagAddr 0) (tsCons 0),
          lowerSyncEvent cWaitFlag (flagAddr 1) (tsCons 1),
          lowerSyncEvent cPubReady (symmReadyAddr (otherRank 0) 0) (tsCons 0),
          lowerSyncEvent cPubReady (symmReadyAddr (otherRank 1) 1) (tsCons 1),
          lowerSyncEvent cWaitPeer (symmReadyAddr 0 (otherRank 0)) (tsCons 0),
          lowerSyncEvent cWaitPeer (symmReadyAddr 1 (otherRank 1)) (tsCons 1) with
    | some eAtom00, some eAtom01, some eAtom10, some eAtom11,
      some eFlag00, some eFlag01, some eFlag10, some eFlag11,
      some eWaitF0, some eWaitF1, some ePub0, some ePub1, some eWaitP0, some eWaitP1 =>
      some [
        ⟨gemmAddr 0 0 0 0, (tsProd 0 0, eAtom00), (tsProd 0 1, eAtom01)⟩,
        ⟨gemmAddr 0 0 1 0, (tsProd 0 1, eAtom01), (tsProd 0 0, eAtom00)⟩,
        ⟨gemmAddr 1 0 0 0, (tsProd 1 0, eAtom10), (tsProd 1 1, eAtom11)⟩,
        ⟨gemmAddr 1 0 1 0, (tsProd 1 1, eAtom11), (tsProd 1 0, eAtom10)⟩,
        ⟨gemmAddr 0 0 0 0, (tsProd 0 0, eFlag00), (tsCons 0, eWaitF0)⟩,
        ⟨gemmAddr 0 0 1 0, (tsProd 0 1, eFlag01), (tsCons 0, eWaitF0)⟩,
        ⟨gemmAddr 1 0 0 0, (tsProd 1 0, eFlag10), (tsCons 1, eWaitF1)⟩,
        ⟨gemmAddr 1 0 1 0, (tsProd 1 1, eFlag11), (tsCons 1, eWaitF1)⟩,
        ⟨symmAddr 1 0 0, (tsCons 0, ePub0), (tsCons 1, eWaitP1)⟩,
        ⟨symmAddr 1 0 1, (tsCons 0, ePub0), (tsCons 1, eWaitP1)⟩,
        ⟨symmAddr 0 1 0, (tsCons 1, ePub1), (tsCons 0, eWaitP0)⟩,
        ⟨symmAddr 0 1 1, (tsCons 1, ePub1), (tsCons 0, eWaitP0)⟩
      ]
    | _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none
  | _, _ => none

private theorem parseGatherSyncSites_d4 :
    ∃ a f r, parseGatherSyncSites D4Gather.program = some (a, f, r) ∧
      (∀ rk sl : Fin 2,
        lowerSyncEvent a (cntAddr rk) (tsProd rk sl) = some (prodRmwEmit Bool.true rk sl).event ∧
        lowerSyncEvent f (flagAddr rk) (tsProd rk sl) = some (prodFlagEmit rk sl).event ∧
        lowerSyncEvent r (cntAddr rk) (tsProd rk sl) = some (prodResetEmit rk sl).event) := by
  have hnc := d4_noncoherent_accepted.1
  refine ⟨(extractSyncCalls D4Gather.program)[0]'(by decide),
          (extractSyncCalls D4Gather.program)[1]'(by decide),
          (extractSyncCalls D4Gather.program)[2]'(by decide), ?_, fun rk sl => ?_⟩
  · unfold parseGatherSyncSites; rw [hnc]; rfl
  · fin_cases rk <;> fin_cases sl <;> exact ⟨rfl, rfl, rfl⟩

private theorem parseReduceSyncSites_d4 :
    ∃ wf pub wp, parseReduceSyncSites D4Reduce.program = some (wf, pub, wp) ∧
      (∀ rk : Fin 2,
        lowerSyncEvent wf (flagAddr rk) (tsCons rk) = some (consWaitFlagEmit rk).event ∧
        lowerSyncEvent pub (symmReadyAddr (otherRank rk) rk) (tsCons rk) =
          some (consPubReadyEmit .sys rk).event ∧
        lowerSyncEvent wp (symmReadyAddr rk (otherRank rk)) (tsCons rk) =
          some (consWaitPeerEmit .sys rk).event) := by
  have hnc := d4_noncoherent_accepted.2.2.2.1
  refine ⟨(extractSyncCalls D4Reduce.program)[0]'(by decide),
          (extractSyncCalls D4Reduce.program)[1]'(by decide),
          (extractSyncCalls D4Reduce.program)[2]'(by decide), ?_, fun rk => ?_⟩
  · unfold parseReduceSyncSites; rw [hnc]; rfl
  · fin_cases rk <;> exact ⟨rfl, rfl, rfl⟩

/-- Exact launch-level equality: constructing the S4 `Launch PC` directly from the elaborated
`D4Gather.program` and `D4Reduce.program` ASTs via `quotedLaunch?` yields the exact hand model
`tsLaunch .sys Bool.true .global w vals`. -/
theorem quotedLaunch?_eq_tsLaunch (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) :
    quotedLaunch? D4Gather.program D4Reduce.program w vals =
      some (tsLaunch .sys Bool.true .global w vals) := by
  obtain ⟨a, f, r, hG, hGL⟩ := parseGatherSyncSites_d4
  obtain ⟨wf, pub, wp, hR, hRL⟩ := parseReduceSyncSites_d4
  unfold quotedLaunch?
  rw [hG, hR]
  dsimp only
  rw [(hGL 0 0).1, (hGL 0 1).1, (hGL 1 0).1, (hGL 1 1).1,
      (hGL 0 0).2.1, (hGL 0 1).2.1, (hGL 1 0).2.1, (hGL 1 1).2.1,
      (hGL 0 0).2.2, (hGL 0 1).2.2, (hGL 1 0).2.2, (hGL 1 1).2.2,
      (hRL 0).1, (hRL 1).1, (hRL 0).2.1, (hRL 1).2.1, (hRL 0).2.2, (hRL 1).2.2]
  dsimp only
  congr 1
  unfold tsLaunch
  congr 1
  funext ag
  cases prodLookup ag with
  | some u =>
    rcases u with ⟨rk, sl⟩
    dsimp only
    unfold prodProg
    congr 1
    funext pc σ
    cases pc <;> try rfl
    · fin_cases rk <;> fin_cases sl <;> rfl
    · fin_cases rk <;> fin_cases sl <;> rfl
    · fin_cases rk <;> fin_cases sl <;> rfl
  | none =>
    cases consLookup ag with
    | some rk =>
      dsimp only
      unfold consProg
      congr 1
      funext pc σ
      cases pc <;> try rfl
      · fin_cases rk <;> rfl
      · fin_cases rk <;> rfl
      · fin_cases rk <;> rfl
    | none => rfl

/-- Exact S5 reliance link: the AST-derived `quotedReliances?` equals `tsReliances .sys .sys`
and passes signed `scopeConsistent` under every `ShmemReach`. -/
theorem quotedReliances?_eq_tsReliances (reach : ShmemReach) :
    quotedReliances? D4Gather.program D4Reduce.program = some (tsReliances .sys .sys) ∧
    scopeConsistent reach (tsReliances .sys .sys) = Bool.true := by
  refine ⟨?_, tsScopeConsistent_sys reach⟩
  obtain ⟨a, f, r, hG, hGL⟩ := parseGatherSyncSites_d4
  obtain ⟨wf, pub, wp, hR, hRL⟩ := parseReduceSyncSites_d4
  unfold quotedReliances?
  rw [hG, hR]
  dsimp only
  rw [(hGL 0 0).1, (hGL 0 1).1, (hGL 1 0).1, (hGL 1 1).1,
      (hGL 0 0).2.1, (hGL 0 1).2.1, (hGL 1 0).2.1, (hGL 1 1).2.1,
      (hRL 0).1, (hRL 1).1, (hRL 0).2.1, (hRL 1).2.1, (hRL 0).2.2, (hRL 1).2.2]
  rfl

/-- Exhaustive emission coverage across every actor, `PC`, and state: every `.emitGroup`
transition of `tsLaunch .sys Bool.true` is a singleton whose `Event` is the exact AST-lowered
event of an extracted call site in `D4Gather.program` or `D4Reduce.program`. -/
theorem tsLaunch_every_emission_from_quotation
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ)
    (a : Agent) (pc : PC) (σ : DistState)
    (e : Emission) (es : List Emission) (k : List (Option MemCell) → PC)
    (hnext : ((tsLaunch .sys Bool.true reach w vals).program a).next pc σ = .emitGroup e es k) :
    es = [] ∧
    ((∃ (r s : Fin 2) (c : ExtractedCall) (p : Addr),
        a = tsProd r s ∧ c ∈ extractSyncCalls D4Gather.program ∧
        lowerSyncEvent c p a = some e.event) ∨
     (∃ (r : Fin 2) (c : ExtractedCall) (p : Addr),
        a = tsCons r ∧ c ∈ extractSyncCalls D4Reduce.program ∧
        lowerSyncEvent c p a = some e.event)) := by
  simp only [tsLaunch] at hnext
  cases hp : prodLookup a with
  | some u =>
    rcases u with ⟨r, s⟩
    have ha := prodLookup_eq_some hp; subst ha
    rw [hp] at hnext
    cases pc <;> simp only [prodProg, Next.emitGroup.injEq, reduceCtorEq] at hnext
    · obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨rfl, Or.inl ⟨r, s, (extractSyncCalls D4Gather.program)[0]'(by decide), cntAddr r,
        rfl, List.getElem_mem _, ?_⟩⟩
      fin_cases r <;> fin_cases s <;> rfl
    · obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨rfl, Or.inl ⟨r, s, (extractSyncCalls D4Gather.program)[1]'(by decide), flagAddr r,
        rfl, List.getElem_mem _, ?_⟩⟩
      fin_cases r <;> fin_cases s <;> rfl
    · obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨rfl, Or.inl ⟨r, s, (extractSyncCalls D4Gather.program)[2]'(by decide), cntAddr r,
        rfl, List.getElem_mem _, ?_⟩⟩
      fin_cases r <;> fin_cases s <;> rfl
  | none =>
    rw [hp] at hnext
    cases hc : consLookup a with
    | some r =>
      have ha := consLookup_eq_some hc; subst ha
      rw [hc] at hnext
      cases pc <;> simp only [consProg, Next.emitGroup.injEq, reduceCtorEq] at hnext
      · obtain ⟨rfl, rfl, _⟩ := hnext
        refine ⟨rfl, Or.inr ⟨r, (extractSyncCalls D4Reduce.program)[0]'(by decide), flagAddr r,
          rfl, List.getElem_mem _, ?_⟩⟩
        fin_cases r <;> rfl
      · obtain ⟨rfl, rfl, _⟩ := hnext
        refine ⟨rfl, Or.inr ⟨r, (extractSyncCalls D4Reduce.program)[1]'(by decide),
          symmReadyAddr (otherRank r) r, rfl, List.getElem_mem _, ?_⟩⟩
        fin_cases r <;> rfl
      · obtain ⟨rfl, rfl, _⟩ := hnext
        refine ⟨rfl, Or.inr ⟨r, (extractSyncCalls D4Reduce.program)[2]'(by decide),
          symmReadyAddr r (otherRank r), rfl, List.getElem_mem _, ?_⟩⟩
        fin_cases r <;> rfl
    | none =>
      rw [hc] at hnext
      simp [otherProg] at hnext

/-! ## 6. Composed End-to-End Quotation-Linked Theorem & Zero-Binder Non-Vacuity Witness -/

/-- Headline composed quotation-linked theorem for TileScale D4 (`moe_reduce_rs`):
the elaborated `#2582` quotations `D4Gather.program` and `D4Reduce.program` lower through
`quotedLaunch?` and `quotedReliances?` to the exact verified 6-actor S4 launch, inheriting
`SoundLaunch`, universal `ImplementsAll` against `TSPost` (signed S7 `reduceScatter` + explicit
`tsRankOrder`/`tsSlotOrder` + counter reset + tight frame), `Completes`,
`CanCompleteFromEveryPrefix`, static S5 `scopeConsistent`, and step bound `≤ 42`. -/
theorem quoted_d4_moe_reduce_rs (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ∃ l rels,
      quotedLaunch? D4Gather.program D4Reduce.program w vals = some l ∧
      quotedReliances? D4Gather.program D4Reduce.program = some rels ∧
      l = tsLaunch .sys Bool.true .global w vals ∧
      SoundLaunch l ∧
      ImplementsAll l s₀ (TSPost vals s₀) ∧
      Completes l s₀ ∧
      CanCompleteFromEveryPrefix l s₀ ∧
      scopeConsistent .global rels = Bool.true ∧
      (∀ sched f, Run l (l.initial s₀) sched f → sched.length ≤ 42) := by
  have hMain := ts_moe_reduce_rs .global w vals s₀ hClr
  exact ⟨tsLaunch .sys Bool.true .global w vals, tsReliances .sys .sys,
    quotedLaunch?_eq_tsLaunch w vals,
    (quotedReliances?_eq_tsReliances .global).1,
    rfl,
    ts_sound_launch .sys Bool.true .global w vals,
    hMain.1, hMain.2.1, hMain.2.2.1, hMain.2.2.2.1, hMain.2.2.2.2⟩

/-- Zero-binder non-vacuity witness on `#195`'s concrete two-rank fixture:
the launch built directly from `D4Gather.program` and `D4Reduce.program` admits a complete,
race-free execution outputting `[[13, 19], [17, 21]]`, resetting both producer counters to `0`,
and preserving the exterior sentinel `42`. -/
theorem quoted_d4_nonvacuity_witness :
    ∃ l rels sched f,
      quotedLaunch? D4Gather.program D4Reduce.program Check.physWrites Check.fixtureVals = some l ∧
      quotedReliances? D4Gather.program D4Reduce.program = some rels ∧
      scopeConsistent .global rels = Bool.true ∧
      Run l (l.initial Check.cleanInit) sched f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      f.mem.cell (outAddr 0 0) = .of .bf16 (some 13) ∧
      f.mem.cell (outAddr 0 1) = .of .bf16 (some 19) ∧
      f.mem.cell (outAddr 1 0) = .of .bf16 (some 17) ∧
      f.mem.cell (outAddr 1 1) = .of .bf16 (some 21) ∧
      f.mem.cell (cntAddr 0) = .of .nat 0 ∧
      f.mem.cell (cntAddr 1) = .of .nat 0 ∧
      f.mem.cell Check.neighborAddr = .of .nat 42 := by
  obtain ⟨sched, f, hRun, hDone, h00, h01, h10, h11, hc0, hc1, hnb⟩ :=
    Check.check_ts_fixture_readback
  have hDRF := ts_drf .global Check.physWrites Check.fixtureVals Check.cleanInit
    Check.cleanInit_cleared sched f hRun
  exact ⟨tsLaunch .sys Bool.true .global Check.physWrites Check.fixtureVals,
    tsReliances .sys .sys, sched, f,
    quotedLaunch?_eq_tsLaunch Check.physWrites Check.fixtureVals,
    (quotedReliances?_eq_tsReliances .global).1,
    tsScopeConsistent_sys .global,
    hRun, hDone, hDRF, h00, h01, h10, h11, hc0, hc1, hnb⟩

/-! ## 7. In-File AST Scope-Downgrade Sensitivity Control (`"sys"` -> `"gpu"`) -/

/-- Rewrite `scope="sys"` keyword arguments to `scope="gpu"` inside a `Statement` AST. -/
private def downgradeScopeArgs (args : List Argument) : List Argument :=
  args.map fun
    | .keyword `scope (.string "sys") => .keyword `scope (.string "gpu")
    | a => a

private def downgradeScopeStmt : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .invoke callee args => .invoke callee (downgradeScopeArgs args)
    | .branch cond yes no =>
      .branch cond (yes.map (downgradeScopeStmt fuel)) (no.map (downgradeScopeStmt fuel))
    | .loop bs it args body => .loop bs it args (body.map (downgradeScopeStmt fuel))
    | .kernel g bs body => .kernel g bs (body.map (downgradeScopeStmt fuel))
    | .role r body => .role r (body.map (downgradeScopeStmt fuel))
    | .whileLoop cond body => .whileLoop cond (body.map (downgradeScopeStmt fuel))
    | other => other

/-- Mutated copy of `D4Reduce.program` obtained by replacing `scope="sys"` with `scope="gpu"`
in the elaborated AST. -/
def d4ReduceDowngradedProgram : Program :=
  match D4Reduce.program with
  | ⟨m, ls, j, .factory fn ms pf ret⟩ =>
    ⟨m, ls, j, .factory fn ms { pf with body := pf.body.map (downgradeScopeStmt 32) } ret⟩
  | other => other

private theorem d4ReduceDowngraded_noncoherent :
    d4ReduceDowngradedProgram.noncoherentLoadsAccepted = Bool.true := by
  decide +kernel

private theorem parseReduceSyncSites_d4_downgraded :
    ∃ wf pub wp, parseReduceSyncSites d4ReduceDowngradedProgram = some (wf, pub, wp) ∧
      (∀ rk : Fin 2,
        lowerSyncEvent wf (flagAddr rk) (tsCons rk) = some (consWaitFlagEmit rk).event ∧
        lowerSyncEvent pub (symmReadyAddr (otherRank rk) rk) (tsCons rk) =
          some (consPubReadyEmit .gpu rk).event ∧
        lowerSyncEvent wp (symmReadyAddr rk (otherRank rk)) (tsCons rk) =
          some (consWaitPeerEmit .gpu rk).event) := by
  have hnc := d4ReduceDowngraded_noncoherent
  refine ⟨(extractSyncCalls d4ReduceDowngradedProgram)[0]'(by decide),
          (extractSyncCalls d4ReduceDowngradedProgram)[1]'(by decide),
          (extractSyncCalls d4ReduceDowngradedProgram)[2]'(by decide), ?_, fun rk => ?_⟩
  · unfold parseReduceSyncSites; rw [hnc]; rfl
  · fin_cases rk <;> exact ⟨rfl, rfl, rfl⟩

/-- Sensitivity control: downgrading `scope="sys"` to `scope="gpu"` in the `D4Reduce.program`
AST lowers directly via `quotedLaunch?` and `quotedReliances?` to `tsLaunch .gpu Bool.true` and
`tsReliances .gpu .gpu`, which fail BOTH static S5 `scopeConsistent` and dynamic S4
`DRF` / `Safe` / `ImplementsAll`. -/
theorem quoted_d4_scope_downgrade_refutation (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ∃ l rels,
      quotedLaunch? D4Gather.program d4ReduceDowngradedProgram w vals = some l ∧
      quotedReliances? D4Gather.program d4ReduceDowngradedProgram = some rels ∧
      l = tsLaunch .gpu Bool.true .global w vals ∧
      scopeConsistent .global rels = Bool.false ∧
      ¬ DRF l s₀ ∧
      ¬ Safe l s₀ ∧
      ¬ ImplementsAll l s₀ (TSPost vals s₀) := by
  obtain ⟨a, f, r, hG, hGL⟩ := parseGatherSyncSites_d4
  obtain ⟨wf, pub, wp, hR, hRL⟩ := parseReduceSyncSites_d4_downgraded
  have hLaunch :
      quotedLaunch? D4Gather.program d4ReduceDowngradedProgram w vals =
        some (tsLaunch .gpu Bool.true .global w vals) := by
    unfold quotedLaunch?
    rw [hG, hR]
    dsimp only
    rw [(hGL 0 0).1, (hGL 0 1).1, (hGL 1 0).1, (hGL 1 1).1,
        (hGL 0 0).2.1, (hGL 0 1).2.1, (hGL 1 0).2.1, (hGL 1 1).2.1,
        (hGL 0 0).2.2, (hGL 0 1).2.2, (hGL 1 0).2.2, (hGL 1 1).2.2,
        (hRL 0).1, (hRL 1).1, (hRL 0).2.1, (hRL 1).2.1, (hRL 0).2.2, (hRL 1).2.2]
    dsimp only
    congr 1
    unfold tsLaunch
    congr 1
    funext ag
    cases prodLookup ag with
    | some u =>
      rcases u with ⟨rk, sl⟩
      dsimp only
      unfold prodProg
      congr 1
      funext pc σ
      cases pc <;> try rfl
      · fin_cases rk <;> fin_cases sl <;> rfl
      · fin_cases rk <;> fin_cases sl <;> rfl
      · fin_cases rk <;> fin_cases sl <;> rfl
    | none =>
      cases consLookup ag with
      | some rk =>
        dsimp only
        unfold consProg
        congr 1
        funext pc σ
        cases pc <;> try rfl
        · fin_cases rk <;> rfl
        · fin_cases rk <;> rfl
        · fin_cases rk <;> rfl
      | none => rfl
  have hRel :
      quotedReliances? D4Gather.program d4ReduceDowngradedProgram = some (tsReliances .gpu .gpu) := by
    unfold quotedReliances?
    rw [hG, hR]
    dsimp only
    rw [(hGL 0 0).1, (hGL 0 1).1, (hGL 1 0).1, (hGL 1 1).1,
        (hGL 0 0).2.1, (hGL 0 1).2.1, (hGL 1 0).2.1, (hGL 1 1).2.1,
        (hRL 0).1, (hRL 1).1, (hRL 0).2.1, (hRL 1).2.1, (hRL 0).2.2, (hRL 1).2.2]
    rfl
  exact ⟨tsLaunch .gpu Bool.true .global w vals, tsReliances .gpu .gpu,
    hLaunch, hRel, rfl,
    (tsScopeConsistent_gpu_fails .global).1,
    ts_scope_downgrade_not_drf .global w vals s₀ hClr,
    ts_scope_downgrade_not_safe .global w vals s₀ hClr,
    ts_scope_downgrade_not_implementsAll .global w vals s₀ hClr _⟩

/-! ## 8. Axiom and Trust-Assumption Audits -/

#axiomsClean d4_noncoherent_accepted
#axiomsClean d4Gather_extracted_calls
#axiomsClean d4Reduce_extracted_calls
#axiomsClean d4Reduce_rankQueries_lower_empty
#axiomsClean d4_barriers_lower_via_tilelangSync
#axiomsClean d4Reduce_putBlock_lowers_to_plain_scatter
#axiomsClean d4Gather_lowered_events_match_hand_model
#axiomsClean d4Reduce_lowered_events_match_hand_model
#axiomsClean quotedLaunch?_eq_tsLaunch
#axiomsClean quotedReliances?_eq_tsReliances
#axiomsClean tsLaunch_every_emission_from_quotation
#axiomsClean quoted_d4_moe_reduce_rs
#axiomsClean quoted_d4_nonvacuity_witness
#axiomsClean quoted_d4_scope_downgrade_refutation

/--
info: Trust assumptions used by d4_barriers_lower_via_tilelangSync:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_barriers_lower_via_tilelangSync

/--
info: Trust assumptions used by d4Reduce_putBlock_lowers_to_plain_scatter:
  none
-/
#guard_msgs in
#print_trust_assumptions d4Reduce_putBlock_lowers_to_plain_scatter

/--
info: Trust assumptions used by quotedLaunch?_eq_tsLaunch:
  none
-/
#guard_msgs in
#print_trust_assumptions quotedLaunch?_eq_tsLaunch

/--
info: Trust assumptions used by quotedReliances?_eq_tsReliances:
  none
-/
#guard_msgs in
#print_trust_assumptions quotedReliances?_eq_tsReliances

/--
info: Trust assumptions used by tsLaunch_every_emission_from_quotation:
  none
-/
#guard_msgs in
#print_trust_assumptions tsLaunch_every_emission_from_quotation

/--
info: Trust assumptions used by quoted_d4_moe_reduce_rs:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_d4_moe_reduce_rs

/--
info: Trust assumptions used by quoted_d4_nonvacuity_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_d4_nonvacuity_witness

/--
info: Trust assumptions used by quoted_d4_scope_downgrade_refutation:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_d4_scope_downgrade_refutation

end
end VeriTile.Bench.TileScale.MoeReduceRS.Proof.QuotationLink
