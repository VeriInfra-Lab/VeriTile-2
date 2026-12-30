import VeriTile.TileLang
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.ScopeCheck
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.moe.allgather_group_gemm.Kernels
import bench.tilelang.moe.allgather_group_gemm_proof.Parametric

/-!
# D6 (`allgather_group_gemm`) TileScale Quotation-to-Parametric-Model Link (`QuotationLink.lean`)

Part of `#2601` / `#976` A-4 (Q5): machine-checked link between the elaborated `tilescale { ... }`
quotation `VeriTile.Bench.TileScale.GroupGemm.groupGemm` in
`bench/tilelang/moe/allgather_group_gemm/Kernels.lean` (AST-checked against
`bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py` by `check_sources.py`) and the
symbolic multi-rank S4 model `Parametric.parametricLaunch` in
`bench/tilelang/moe/allgather_group_gemm_proof/Parametric.lean`.

## What is proved directly from the elaborated `groupGemm` AST (no hand-copied call lists)
1. **Mode and E-TS5 noncoherent-load acceptance (`groupGemm_mode_and_noncoherent`):**
   `groupGemm.mode = .tileScale`, `groupGemm.noncoherentLoadsAccepted = true`,
   `groupGemm.noncoherentViolations = []`, and `groupGemm.checkNoncoherentLoads = .ok ()`.
2. **Direct AST extraction and TileScale / TileLang primitive lowering:**
   - `extractProgramCalls` walks `groupGemm` in source order and extracts `T.get_rank`,
     both `T.put_block` calls (`X → G`, local `dst_pe = -1` and remote `dst_pe = 1 - rank`),
     both `T.sync_threads()` barriers, `T.st(Ready[rank], 1, scope="sys", sem="release", dst_pe=1 - rank)`,
     and `T.wait_eq(Ready[1 - rank], 1, scope="sys", semantics="acquire")`.
   - `extractParallelLoops` and `parseRoutingLoop?` extract the `for expert in T.Parallel(2)`
     routing and grouped-GEMM loop body directly from `groupGemm`, reading the routing assignment
     `token = 1 - expert` (`RoutingRule.flip 2`, evaluating to `fun t => 1 - t`), output buffer `Y`,
     gathered buffer `G`, weight buffer `W`, and 2-term dot product
     `G[token, 0] * W[expert, 0] + G[token, 1] * W[expert, 1]`.
   - Every extracted primitive lowers through the shared TileScale / TileLang lowerers without
     hardcoded scope, ordering, or wait-value strings:
     - `T.get_rank` via `Rows.TileScale.«get_rank»` (`[]`),
     - `T.put_block` via `Rows.TileScale.«put_block»` (plain per-cell load + store lanes matching
       `Parametric.nextOf p cfg a (.putLoad r d idx)` and `.putStore r d idx val`),
     - `T.sync_threads()` via `Statement.syncOp` (`.blockBarrier`) and signed
       `TileLangSync.blockBarrier`,
     - `T.st` via `Scale.Mem.lower .tileScale71e7145 .st`,
     - `T.wait_eq` via `Scale.Comm.lowerWait .eq`.
3. **Direct TileLang AST execution (`Exec.execStmt`) of the extracted `T.Parallel(2)` routing body:**
   - `groupGemm_routingLoop_exec_int32`: for arbitrary symbolic rank `r` and arbitrary symbolic
     no-overflow `int32` cells in `"G"` and `"W"`, executing the literal extracted `T.Parallel(2)`
     statement from `groupGemm` via `VeriTile.TileLang.Exec.execStmt` on the exact `"int32"`
     tensor regions declared in `groupGemm` computes `Y[0] = G[0,0]*W[1,0] + G[0,1]*W[1,1]` and
     `Y[1] = G[1,0]*W[0,0] + G[1,1]*W[0,1]`, preserves every other cell, and agrees under exact
     `Int → ℝ` casting with `Parametric.dotVal fixture2Params`.
   - `groupGemm_routingLoop_exec_eq_multiplySeg`: under the documented exact-real `.fp16` carrier
     (`RoundingModel.triv`), executing the exact same extracted `T.Parallel(2)` statement from
     `groupGemm` via `Exec.execStmt` on arbitrary symbolic real-valued `σ : DistState` produces
     memory cell-for-cell identical at every address `q : Addr` to
     `Parametric.multiplySeg fixture2Params r`.
4. **General `W`-rank and 2-rank symbolic launch links (`quotedParametricLaunch?` & `quotedGroupGemmLaunch?`):**
   - For **all** symbolic `p : Params` (arbitrary `W > 0`, `rows`, `K`, `N`, `E`, `topk`, `expertOf`)
     and **all** `w : CellWrites`: `quotedParametricLaunch?` reads only the mode/noncoherent flags,
     call presence and order, buffer names, and `T.st`/`T.wait_eq` scope and ordering strings from
     `Kernels.groupGemm` (it does not read `ast.routingLoop`, tensor shapes, or `dst_pe` arguments);
     the routing (`p.expertOf`), compute (`multiplySeg p`), addresses, and schedule come from `p`
     and `Parametric`. Under this construction, `quotedParametricLaunch?_eq_parametricLaunch` proves
     `quotedParametricLaunch? groupGemm p w = some (parametricLaunch p repairedCfg w)`,
     `parametricLaunch_every_emission_from_quotation` proves every `.emitGroup` transition emits a
     communication or synchronization event lowered from `groupGemm`, and
     `quoted_parametric_d6_correct` transports `SoundLaunch`, `ImplementsAll`, `Completes`,
     `CanCompleteFromEveryPrefix`, and static S5 `scopeConsistent` for arbitrary symbolic
     `init : DistState` with `FreshFlags p.W init`.
   - For the exact 2-rank geometry extracted directly from `groupGemm`'s tensor shapes and
     routing loop (`quotedGroupGemmParams? groupGemm = some fixture2Params`),
     `quoted_groupGemm_symbolic_correct` proves the full S4 + S5 judgment together with the
     `Exec.execStmt`-to-`multiplySeg` link for every symbolic `w : CellWrites` and every symbolic
     `init : DistState` with `FreshFlags 2 init`.
5. **Non-vacuity witnesses and 4 AST-level negative controls:**
   - `quoted_d6_witness_2rank` (2-rank `[7, 10, 12, 19]`, including `Exec.execStmt` readback) and
     `quoted_d6_witness_3rank` (3-rank multi-column `[8, 14, 28, 50, 39, 53]`).
   - `neg_ast_swappedRouting`: mutating `token = 1 - expert` to `token = expert` in `groupGemm`
     changes the extracted `Params` to `fixture2SwappedParams`, changes `Exec.execStmt` output
     from `7` to `4`, and yields a completed run with `Y[0, 0] = 4 ≠ 7`.
   - `neg_ast_droppedWait`: dropping `T.wait_eq` from `groupGemm` lowers to `dropWait := true`,
     failing `DRF` and `Safe` for all `2 ≤ p.W` and yielding stale `Y[0, 1] = 0 ≠ 10`.
   - `neg_ast_relaxedSignal`: rewriting `sem="release"` to `sem="relaxed"` in `groupGemm` lowers
     to `signalOrder := .relaxed`, failing S5 `scopeConsistent`, `DRF`, and `Safe` for all `2 ≤ p.W`.
   - `neg_ast_gpuScope`: rewriting `scope="sys"` to `scope="gpu"` in `groupGemm` lowers to
     `flagScope := .gpu`, failing S5 `scopeConsistent` and cross-rank `SyncEdge` for all `2 ≤ p.W`.

## Honest boundaries (unlinked abstractions)
- **2-rank quotation vs general `W`-rank template:** `Kernels.groupGemm` hard-codes two ranks
  (`dst_pe = 1 - rank`, `Ready[1 - rank]`, `T.Parallel(2)`, `(2, 2)` shapes). At `W = 2`,
  both the parameters (`quotedGroupGemmParams?`) and the `T.Parallel(2)` routing/dot-product loop
  body (`groupGemm_routingLoop_exec_int32`, `groupGemm_routingLoop_exec_eq_multiplySeg`) are
  linked directly to `Kernels.groupGemm` for all symbolic data. For general `p : Params`,
  `quotedParametricLaunch?` takes only call presence/order, buffer names, and `T.st`/`T.wait_eq`
  scope and ordering attributes from the quotation while taking routing (`p.expertOf`), compute
  (`multiplySeg p`), addresses, and schedule from `p` and `Parametric` without reading
  `ast.routingLoop`, tensor shapes, or `dst_pe` arguments. Consequently, for `p ≠ fixture2Params`,
  the result holds for any `expertOf`, including one that contradicts the quoted
  `token = 1 - expert`; the quoted routing body is linked only at the quoted 2-rank shape, for all
  symbolic data.
- **CTA-level abstraction (A5(a), A14):** one CTA agent per rank (`actor r`); intra-CTA
  `T.sync_threads()` barriers are lowered individually to signed `TileLangSync.blockBarrier`
  and collapsed into CTA-level program order in `parametricLaunch`.
- **Carrier change (`int32` → exact real in `.fp16` cells):** `groupGemm` declares `"int32"`
  tensors; `groupGemm_routingLoop_exec_int32` executes the exact `"int32"` loop under explicit
  no-overflow bounds and relates its cast outputs to `dotVal`, whereas
  `groupGemm_routingLoop_exec_eq_multiplySeg` executes the same AST under `RoundingModel.triv`
  on `.fp16` exact-real cells to match `multiplySeg` cell-for-cell.

Status: UNSIGNED. Zero `sorry`, zero `axiom`, zero `native_decide`, zero `open private`,
`#print_trust_assumptions` = `none`.
-/

namespace VeriTile.Bench.TileScale.GroupGemm.Parametric.QuotationLink

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.TileScale.GroupGemm
open VeriTile.Bench.TileScale.GroupGemm.Parametric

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
  dstPe : Option Value
  rawStmt : Statement
  deriving Repr, BEq

/-- Callee names tracked during AST extraction of TileScale D6 calls. -/
def isTrackedCallee (n : Name) : Bool :=
  [ `T.st, `T.ld, `T.atom_add, `atom_add,
    `T.wait_eq, `T.wait_ne, `T.wait_ge, `T.wait_le, `T.wait_gt, `T.wait_lt,
    `T.put_block, `T.get_block, `T.put_warp, `T.get_warp,
    `T.sync_threads, `T.get_rank, `T.get_num_ranks ].contains n

/-- Look up a string-valued keyword argument in a parsed call's argument list. -/
def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Look up any keyword argument value in a parsed call's argument list. -/
def kwValue? (key : Name) (args : List Argument) : Option Value :=
  args.findSome? fun
    | .keyword k v => if k == key then some v else none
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
  let valOpt :=
    if callee == `T.put_block || callee == `T.get_block then
      ps[2]?.bind natOfValue?
    else
      ps[1]?.bind natOfValue?
  { callee
    targetBuf := ps[0]?.bind bufOfValue?
    dstBuf := ps[1]?.bind bufOfValue?
    val := valOpt
    scope := kwString? `scope args
    sem := (kwString? `sem args).orElse (fun _ => kwString? `semantics args)
    dstPe := kwValue? `dst_pe args
    rawStmt }

/-- Fuel-bounded structural AST traversal extracting every tracked call from a `Statement`
in exact program order. -/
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

/-- Filter extracted calls to ordering-sensitive distributed operations (`T.put_block`, `T.st`,
`T.wait_eq`), preserving exact program order. -/
def extractOrderedDistCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c =>
    c.callee == `T.put_block || c.callee == `T.get_block ||
    c.callee == `T.st || c.callee == `T.wait_eq

/-- Filter extracted calls to atomic/sync memory-ordering operations (`T.st`, `T.wait_eq`). -/
def extractSyncCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c =>
    c.callee == `T.st || c.callee == `T.wait_eq

/-- Filter extracted calls to `T.put_block` calls. -/
def extractPutBlockCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c => c.callee == `T.put_block

/-- Filter extracted calls to CTA block barriers (`T.sync_threads`). -/
def extractBarrierCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c => c.callee == `T.sync_threads

/-- Filter extracted calls to rank-query calls (`T.get_rank`, `T.get_num_ranks`). -/
def extractRankQueryCalls (p : Program) : List ExtractedCall :=
  (extractProgramCalls p).filter fun c => c.callee == `T.get_rank || c.callee == `T.get_num_ranks

/-- Fuel-bounded traversal extracting every `T.Parallel` loop statement from a `Statement`. -/
def extractStmtParallelLoops : Nat → Statement → List Statement
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .loop _ iter _ body =>
      let here := if iter == `T.Parallel then [s] else []
      here ++ body.flatMap (extractStmtParallelLoops fuel)
    | .branch _ yes no =>
      yes.flatMap (extractStmtParallelLoops fuel) ++ no.flatMap (extractStmtParallelLoops fuel)
    | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (extractStmtParallelLoops fuel)
    | _ => []

/-- Extract all `T.Parallel` loops directly from an elaborated `VeriTile.TileLang.Program`. -/
def extractParallelLoops (p : Program) : List Statement :=
  match p.definition with
  | .direct proc => proc.body.flatMap (extractStmtParallelLoops 32)
  | .factory _ _ primFunc _ => primFunc.body.flatMap (extractStmtParallelLoops 32)

/-- Extract the primary procedure's `T.Tensor` parameter declarations `(name, shape, dtype)`. -/
def extractTensorParams (p : Program) : List (Name × Value × Value) :=
  let params := match p.definition with
    | .direct proc => proc.params
    | .factory _ _ primFunc _ => primFunc.params
  params.filterMap fun
    | .tensor n sh ty => some (n, sh, ty)
    | _ => none

/-- Routing expression recognized directly from the `token = ...` statement inside the
quoted `T.Parallel` loop. -/
inductive RoutingRule where
  /-- Reverse pairing `token = (bound - 1) - expert` (so `expert = (bound - 1) - token`). -/
  | flip (bound : Nat)
  /-- Identity pairing `token = expert` (so `expert = token`). -/
  | identity
  deriving DecidableEq, Repr

/-- Token-to-expert map represented by a `RoutingRule`. -/
def RoutingRule.eval : RoutingRule → Nat → Nat
  | .flip bound, t => (bound - 1) - t
  | .identity, t => t

/-- Structured summary of the quoted `for expert in T.Parallel(E):` routing and grouped-GEMM
loop body extracted directly from a `Statement`. -/
structure ExtractedRoutingLoop where
  extent : Nat
  expertVar : Name
  tokenVar : Name
  rule : RoutingRule
  outBuf : Name
  gatherBuf : Name
  weightBuf : Name
  kTerms : Nat
  rawStmt : Statement
  deriving Repr, BEq

/-- Parse the RHS of `token = ...` in terms of `expertVar`. -/
def parseRoutingRule? (expertVar : Name) : Value → Option RoutingRule
  | .binary .sub (.integer n) (.ident v) =>
    if v == expertVar then some (.flip (n + 1)) else none
  | .ident v =>
    if v == expertVar then some .identity else none
  | _ => none

/-- Parse one dot-product term `G[token, k] * W[expert, k]`. -/
def parseDotTerm? (tokenVar expertVar : Name) : Value → Option (Name × Name × Nat)
  | .binary .mul
      (.index gBuf [.atIndex (.ident t), .atIndex (.integer k1)])
      (.index wBuf [.atIndex (.ident e), .atIndex (.integer k2)]) =>
    if t == tokenVar && e == expertVar && k1 == k2 then some (gBuf, wBuf, k1) else none
  | _ => none

/-- Parse a left-associated sum of dot-product terms `G[token, 0]*W[expert, 0] + ...`. -/
def parseDotSum? (tokenVar expertVar : Name) : Value → Option (Name × Name × List Nat)
  | .binary .add lhs rhs =>
    match parseDotSum? tokenVar expertVar lhs, parseDotTerm? tokenVar expertVar rhs with
    | some (g1, w1, ks), some (g2, w2, k) =>
      if g1 == g2 && w1 == w2 then some (g1, w1, ks ++ [k]) else none
    | _, _ => none
  | v =>
    match parseDotTerm? tokenVar expertVar v with
    | some (g, w, k) => some (g, w, [k])
    | none => none

/-- Parse the quoted `for expert in T.Parallel(E): { token = ...; Y[token] = G[token,0]*W[expert,0] + ... }`
statement directly from the elaborated AST. -/
def parseRoutingLoop? : Statement → Option ExtractedRoutingLoop
  | s@(.loop [expertVar] `T.Parallel [.pos (.integer extent)]
      [ .assign (.variable tokenVar) ruleRhs,
        .assign (.index outBuf [.atIndex (.ident tOut)]) dotRhs ]) =>
    if tOut == tokenVar then
      match parseRoutingRule? expertVar ruleRhs, parseDotSum? tokenVar expertVar dotRhs with
      | some rule, some (gatherBuf, weightBuf, ks) =>
        if ks == List.range ks.length && 0 < ks.length then
          some { extent, expertVar, tokenVar, rule, outBuf, gatherBuf, weightBuf,
                 kTerms := ks.length, rawStmt := s }
        else none
      | _, _ => none
    else none
  | _ => none

/-! ## 2. AST-Driven Lowering via Shared TileScale / TileLang Primitive Lowerers -/

/-- Lower an extracted `T.st` or `T.wait_eq` call directly from its AST fields (`callee`,
`targetBuf`, `scope`, `sem`/`semantics`, literal `val`) through `Scale.Mem.lower .tileScale71e7145`
or `Scale.Comm.lowerWait .eq`, checking that the AST buffer identifier matches `p.region`. -/
def lowerSyncInstance (c : ExtractedCall) (p : Addr) (issuer : Agent) : Option Primitive.Instance :=
  match c.targetBuf, c.scope, c.sem, c.val with
  | some buf, some sc, some sm, some v =>
    if buf == Name.str Name.anonymous p.region.name then
      match c.callee with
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

/-- Lower an extracted `T.put_block` call through signed `Rows.TileScale.«put_block»`, checking
that the AST source and destination buffer names match every `src` and `dst` address region. -/
def lowerPutBlockCall (c : ExtractedCall) (x : Primitive.Args) : Option Primitive.Instance :=
  if c.callee == `T.put_block then
    match c.targetBuf, c.dstBuf with
    | some sBuf, some dBuf =>
      if x.src.all (fun a => sBuf == Name.str Name.anonymous a.region.name) &&
         x.dst.all (fun a => dBuf == Name.str Name.anonymous a.region.name) then
        Rows.TileScale.«put_block».instantiate x
      else none
    | _, _ => none
  else none

/-- Lower an extracted rank-query call via `Rows.TileScale.«get_rank»` / `«get_num_ranks»`. -/
def lowerRankQueryCall (c : ExtractedCall) (x : Primitive.Args) : Option Primitive.Instance :=
  match c.callee with
  | `T.get_rank => Rows.TileScale.«get_rank».instantiate x
  | `T.get_num_ranks => Rows.TileScale.«get_num_ranks».instantiate x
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

/-! ## 3. Machine-Checked AST Extraction & Primitive Lowering on `Kernels.groupGemm` -/

/-- `Kernels.groupGemm` is a TileScale quotation passing the E-TS5 noncoherent-load check. -/
theorem groupGemm_mode_and_noncoherent :
    groupGemm.mode = .tileScale ∧
    groupGemm.noncoherentLoadsAccepted = Bool.true ∧
    groupGemm.noncoherentViolations = [] ∧
    groupGemm.checkNoncoherentLoads = .ok () :=
  ⟨rfl, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- Exact ordered call summary `(callee, targetBuf, dstBuf, val, scope, sem)` extracted directly
from `Kernels.groupGemm` in source order: `T.get_rank`, local and peer `T.put_block(X → G, 2)`,
barrier 1, `T.st(Ready, 1, "sys", "release")`, `T.wait_eq(Ready, 1, "sys", "acquire")`, barrier 2. -/
theorem groupGemm_extracted_calls :
    (extractProgramCalls groupGemm).map
      (fun c => (c.callee, c.targetBuf, c.dstBuf, c.val, c.scope, c.sem)) =
    [ (`T.get_rank,     none,        none,    none,   none,       none),
      (`T.put_block,    some `X,     some `G, some 2, none,       none),
      (`T.put_block,    some `X,     some `G, some 2, none,       none),
      (`T.sync_threads, none,        none,    none,   none,       none),
      (`T.st,           some `Ready, none,    some 1, some "sys", some "release"),
      (`T.wait_eq,      some `Ready, none,    some 1, some "sys", some "acquire"),
      (`T.sync_threads, none,        none,    none,   none,       none) ] :=
  rfl

/-- Exact `dst_pe` AST expressions of the two `T.put_block` calls and the `T.st` call in
`Kernels.groupGemm`: local put uses `-1`, peer put and peer release store use `1 - rank`. -/
theorem groupGemm_extracted_dstPe :
    (extractOrderedDistCalls groupGemm).map (fun c => (c.callee, c.dstPe)) =
    [ (`T.put_block, some (.neg (.integer 1))),
      (`T.put_block, some (.binary .sub (.integer 1) (.ident `rank))),
      (`T.st,        some (.binary .sub (.integer 1) (.ident `rank))),
      (`T.wait_eq,   none) ] :=
  rfl

/-- The unique `T.Parallel(2)` routing and grouped-GEMM loop statement extracted directly from
`Kernels.groupGemm`. -/
def groupGemmRoutingLoop : Statement :=
  (extractParallelLoops groupGemm)[0]!

/-- `extractParallelLoops groupGemm` yields exactly `[groupGemmRoutingLoop]`, and
`parseRoutingLoop?` parses its extent (`2`), routing rule (`token = 1 - expert`), output buffer
(`Y`), gathered buffer (`G`), weight buffer (`W`), and 2-term dot product directly from the AST. -/
theorem groupGemm_extracted_routing_loop :
    extractParallelLoops groupGemm = [groupGemmRoutingLoop] ∧
    (parseRoutingLoop? groupGemmRoutingLoop).map
      (fun rl => (rl.extent, rl.expertVar, rl.tokenVar, rl.rule, rl.outBuf, rl.gatherBuf, rl.weightBuf, rl.kTerms)) =
      some (2, `expert, `token, .flip 2, `Y, `G, `W, 2) :=
  ⟨rfl, rfl⟩

/-- The `T.get_rank()` call extracted from `Kernels.groupGemm` lowers via `Rows.TileScale.«get_rank»`
to `some (.events [])`. -/
theorem groupGemm_rankQuery_lowers_empty (x : Primitive.Args) :
    (extractRankQueryCalls groupGemm).map (fun c => lowerRankQueryCall c x) =
      [some (.events [])] :=
  rfl

private theorem groupGemm_barrier_rawStmts :
    (extractBarrierCalls groupGemm).map ExtractedCall.rawStmt =
      [.invoke `T.sync_threads [], .invoke `T.sync_threads []] :=
  rfl

private theorem syncThreads_syncOp :
    (Statement.invoke `T.sync_threads []).syncOp = .ok .blockBarrier :=
  rfl

/-- Both `T.sync_threads()` calls extracted from `Kernels.groupGemm` parse via `Statement.syncOp`
to `.blockBarrier` and lower via signed `TileLangSync.blockBarrier` to CTA-scope release/acquire
phase barriers. -/
theorem groupGemm_barriers_lower_via_tilelangSync
    (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarrierCalls groupGemm).map (fun call => lowerBlockBarrierCall call x) =
      [expected, expected] := by
  have hb : lowerBlockBarrierStmt (.invoke `T.sync_threads []) x =
      some (Primitive.Instance.barrier
        (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
          (.atomic .cta .acquire)) Bool.false) := by
    simp only [lowerBlockBarrierStmt, syncThreads_syncOp]
    exact TileLangSync.blockBarrier_eq x hi he ht hw
  have h1 : (extractBarrierCalls groupGemm).map (fun call => lowerBlockBarrierCall call x) =
      ((extractBarrierCalls groupGemm).map ExtractedCall.rawStmt).map
        (fun s => lowerBlockBarrierStmt s x) := by
    simp [List.map_map, lowerBlockBarrierCall, Function.comp_def]
  rw [h1, groupGemm_barrier_rawStmts]
  simp only [List.map_cons, List.map_nil, hb]

/-- Extract the list of `Event`s from a `Next PC` transition (helper for stating exact event links). -/
def nextEvents : Next PC → List Event
  | .finish => []
  | .emitGroup h t _ => (h :: t).map Emission.event

/-- Both `T.put_block` calls extracted from `Kernels.groupGemm` (`X → G`) lower via
`Rows.TileScale.«put_block»` to the exact plain load + store lane emitted by
`Parametric.nextOf p cfg (actor r) (.putLoad r d idx)` and `.putStore r d idx val`, for arbitrary
symbolic `p : Params`, `cfg`, `r`, `d`, `idx`, and `val`. -/
theorem groupGemm_putBlocks_match_parametricNext
    (p : Params) (cfg : LaunchCfg) (r d idx : Nat) (val : MemCell) :
    let x : Primitive.Args :=
      { issuer := actor r, cells := [],
        src := [xAddr r idx], dst := [gAddr d (r * p.shardLen + idx)],
        word := xAddr r idx, value := 0 }
    let lane := nextEvents (nextOf p cfg (actor r) (.putLoad r d idx)) ++
                nextEvents (nextOf p cfg (actor r) (.putStore r d idx val))
    (extractPutBlockCalls groupGemm).map (fun c => lowerPutBlockCall c x) =
      [some (.lanes [lane]), some (.lanes [lane])] :=
  rfl

/-- Ordered sync-event link across arbitrary `p : Params` and arbitrary ranks `r, q`:
lowering the extracted `[T.st, T.wait_eq]` calls from `Kernels.groupGemm` on
`[readyAddr q r, readyAddr r q]` yields the exact S4 `Event`s emitted by
`Parametric.nextOf p repairedCfg (actor r)` at `.releasePeer r q` and `.waitPeer r q`. -/
theorem groupGemm_syncCalls_match_parametricNext (p : Params) (r q : Nat) :
    ((extractSyncCalls groupGemm).zip [readyAddr q r, readyAddr r q]).map
      (fun (c, addr) => lowerSyncEvent c addr (actor r)) =
    [ (nextEvents (nextOf p repairedCfg (actor r) (.releasePeer r q)))[0]?,
      (nextEvents (nextOf p repairedCfg (actor r) (.waitPeer r q)))[0]? ] :=
  rfl

/-! ## 4. Direct TileLang AST Execution (`Exec.execStmt`) of the Extracted Routing/GEMM Loop -/

/-- Check that an `Int` lies inside the signed 32-bit range `[-2^31, 2^31)`. -/
def InInt32 (i : Int) : Prop := -2^31 ≤ i ∧ i < 2^31

private theorem int32_bounds_decide {i : Int} (h : InInt32 i) :
    ((-2 ^ 31 ≤ i && i < 2 ^ 31) : Bool) = Bool.true := by
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  exact h

private theorem narrow_of_inInt32 {i : Int} (h : InInt32 i) :
    (Int32.ofInt i).toInt = i := by
  have h1 : -2147483648 ≤ i := h.1
  have h2 : i < 2147483648 := h.2
  rw [Int32.toInt_ofInt]
  have hpow : ((2 : Nat) ^ 32 : Nat) = 4294967296 := by decide
  have hbm : Int.bmod i (2 ^ 32) = i := by
    rw [hpow, Int.bmod_def]
    change (if i % (4294967296 : Int) < ((4294967296 : Int) + 1) / 2 then i % (4294967296 : Int)
      else i % (4294967296 : Int) - (4294967296 : Int)) = i
    have hm : i % (4294967296 : Int) = if i < 0 then i + 4294967296 else i := by
      split
      · rename_i hneg
        have hlt : i + 4294967296 < 4294967296 := by omega
        have hge : 0 ≤ i + 4294967296 := by omega
        have hmod1 : (i + 4294967296) % (4294967296 : Int) = i + 4294967296 :=
          Int.emod_eq_of_lt hge hlt
        simpa [Int.add_emod_right] using hmod1
      · rename_i hnonneg
        exact Int.emod_eq_of_lt (by omega) (by omega)
    rw [hm]
    split <;> omega
  simpa using hbm

/-- Local `Exec.Context` for rank `r` executing the extracted `T.Parallel(2)` routing body
from `Kernels.groupGemm`. -/
def routingExecCtx (r : Nat) : Exec.Context where
  mode := .tileScale
  rounding := RoundingModel.triv
  support := Ops.supportConservative
  allocs := []
  cta := ⟨r, [0]⟩

/-- Simple region name extractor matching `Exec.prepare`'s storage naming for simple tensor names. -/
def storageName : Name → String
  | .str .anonymous s => s
  | n => n.toString

/-- Construct the `int32` tensor regions `(X, G, Ready, W, Y)` directly from `Kernels.groupGemm`'s
`T.Tensor` parameter declarations via `Exec.region`. -/
def groupGemmInt32Regions (r : Nat) : Except String (List (Name × Expr.Scalar)) :=
  (extractTensorParams groupGemm).mapM fun (n, sh, ty) => do
    return (n, .region (← Exec.region ⟨.global r, ⟨storageName n⟩, 0⟩ sh ty))

/-- Exact `Exec.region` elaboration of `Kernels.groupGemm`'s five `int32` tensor parameters
`X (2,)`, `G (2,2)`, `Ready (2,)`, `W (2,2)`, `Y (2,)` on rank `r`. -/
theorem groupGemmInt32Regions_eq (r : Nat) :
    groupGemmInt32Regions r = .ok
      [ (`X,     .region ⟨xAddr r 0,     [⟨2, 1⟩],        .int, Bool.false⟩),
        (`G,     .region ⟨gAddr r 0,     [⟨2, 2⟩, ⟨2, 1⟩], .int, Bool.false⟩),
        (`Ready, .region ⟨readyAddr r 0, [⟨2, 1⟩],        .int, Bool.false⟩),
        (`W,     .region ⟨wAddr r 0,     [⟨2, 2⟩, ⟨2, 1⟩], .int, Bool.false⟩),
        (`Y,     .region ⟨yAddr r 0,     [⟨2, 1⟩],        .int, Bool.false⟩) ] :=
  rfl

/-- Initial `Expr.Frame` for executing `groupGemmRoutingLoop` at the exact source `"int32"` dtype. -/
def int32RoutingFrame (r : Nat) (σ : DistState) : Expr.Frame where
  memory := σ
  names :=
    [ (`X,     .region ⟨xAddr r 0,     [⟨2, 1⟩],        .int, Bool.false⟩),
      (`G,     .region ⟨gAddr r 0,     [⟨2, 2⟩, ⟨2, 1⟩], .int, Bool.false⟩),
      (`Ready, .region ⟨readyAddr r 0, [⟨2, 1⟩],        .int, Bool.false⟩),
      (`W,     .region ⟨wAddr r 0,     [⟨2, 2⟩, ⟨2, 1⟩], .int, Bool.false⟩),
      (`Y,     .region ⟨yAddr r 0,     [⟨2, 1⟩],        .int, Bool.false⟩) ]
  fixed := [`X, `G, `Ready, `W, `Y]
  floats := none

/-- Initial `Expr.Frame` for executing `groupGemmRoutingLoop` at the exact-real `.fp16` carrier
(`RoundingModel.triv`), matching `Parametric.lean`'s `MemCell.of .fp16 (some x)` representation. -/
noncomputable def realRoutingFrame (r : Nat) (σ : DistState) : Expr.Frame where
  memory := σ
  names :=
    [ (`X,     .region ⟨xAddr r 0,     [⟨2, 1⟩],        .fp16, Bool.false⟩),
      (`G,     .region ⟨gAddr r 0,     [⟨2, 2⟩, ⟨2, 1⟩], .fp16, Bool.false⟩),
      (`Ready, .region ⟨readyAddr r 0, [⟨2, 1⟩],        .fp16, Bool.false⟩),
      (`W,     .region ⟨wAddr r 0,     [⟨2, 2⟩, ⟨2, 1⟩], .fp16, Bool.false⟩),
      (`Y,     .region ⟨yAddr r 0,     [⟨2, 1⟩],        .fp16, Bool.false⟩) ]
  fixed := [`X, `G, `Ready, `W, `Y]
  floats := some (Expr.Floats.real RoundingModel.triv)

private theorem addr_ne_of_region_ne {a b : Addr} (h : a.region ≠ b.region) : a ≠ b :=
  fun heq => h (congrArg Addr.region heq)

private theorem putCell_y1_preserves_G (σ : DistState) (r off : Nat) (v : MemCell) :
    (σ.putCell (yAddr r 1) v).cell (gAddr r off) = σ.cell (gAddr r off) :=
  DistState.cell_putCell_ne σ (addr_ne_of_region_ne (by simp [gAddr, yAddr])) v

private theorem putCell_y1_preserves_W (σ : DistState) (r off : Nat) (v : MemCell) :
    (σ.putCell (yAddr r 1) v).cell (wAddr r off) = σ.cell (wAddr r off) :=
  DistState.cell_putCell_ne σ (addr_ne_of_region_ne (by simp [wAddr, yAddr])) v

private theorem groupGemmRoutingLoop_loopForm :
    groupGemmRoutingLoop.loopForm =
      .ok ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩],
        [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]⟩ :=
  rfl

private theorem runLoop_parallel2 (body : Expr.Frame → Except String Expr.Frame)
    (f : Expr.Frame) (hfix : f.fixed = [`X, `G, `Ready, `W, `Y]) (code : List Statement) :
    Exec.runLoop body f ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩], code⟩ =
      (do
        let f1 ← Exec.iteration body f [(`expert, .integer 0)]
        Exec.iteration body f1 [(`expert, .integer 1)]) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfix; subst hfix
  have hstep :
      Exec.runLoop body ⟨mem, names, [`X, `G, `Ready, `W, `Y], fl⟩
        ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩], code⟩ =
      ((Exec.iteration body ⟨mem, names, [`X, `G, `Ready, `W, `Y], fl⟩ [(`expert, .integer 0)]).bind
        fun f1 => (Exec.iteration body f1 [(`expert, .integer 1)]).bind Except.ok) := by
    with_unfolding_all rfl
  rw [hstep]
  cases Exec.iteration body ⟨mem, names, [`X, `G, `Ready, `W, `Y], fl⟩ [(`expert, .integer 0)] with
  | error e => rfl
  | ok f1 =>
    dsimp only [Except.bind, Bind.bind]
    cases Exec.iteration body f1 [(`expert, .integer 1)] <;> rfl

private theorem eval_ident_eq (f : Expr.Frame) (n : Name) (s : Expr.Scalar)
    (h : f.names.lookup n = some s) : Expr.eval f (.ident n) = .ok s := by
  rw [Expr.eval]
  simp only [h, Pure.pure, Except.pure]

private theorem eval_lit_nat (f : Expr.Frame) (k : Nat) (hk : k < 2 ^ 31) :
    Expr.eval f (.integer k) = .ok (.integer k) := by
  rw [Expr.eval]
  simp only [hk, ↓reduceIte, Pure.pure, Except.pure, Bind.bind, Except.bind]

private theorem eval_subscripts1 (f : Expr.Frame) (v1 : Value) (i1 : Int)
    (h1 : Expr.eval f v1 = .ok (.integer i1)) :
    Expr.subscripts f [.atIndex v1] = .ok [.point i1] := by
  rw [Expr.subscripts, h1]
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [Expr.subscripts]
  with_unfolding_all rfl

private theorem eval_subscripts2 (f : Expr.Frame) (v1 v2 : Value) (i1 i2 : Int)
    (h1 : Expr.eval f v1 = .ok (.integer i1)) (h2 : Expr.eval f v2 = .ok (.integer i2)) :
    Expr.subscripts f [.atIndex v1, .atIndex v2] = .ok [.point i1, .point i2] := by
  rw [Expr.subscripts, h1]
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [Expr.subscripts, h2]
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [Expr.subscripts]
  with_unfolding_all rfl

private theorem eval_int32_mul (f : Expr.Frame) (e₁ e₂ : Value) (a b : Int)
    (h₁ : Expr.eval f e₁ = .ok (.integer a)) (h₂ : Expr.eval f e₂ = .ok (.integer b))
    (hab : InInt32 (a * b)) :
    Expr.eval f (.binary .mul e₁ e₂) = .ok (.integer (a * b)) := by
  rw [Expr.eval, h₁, h₂]
  · have hstep :
        (Bind.bind (Except.ok (Expr.Scalar.integer a)) fun x =>
          Bind.bind (Except.ok (Expr.Scalar.integer b)) fun y =>
            if ((-2 ^ 31 ≤ a * b && a * b < 2 ^ 31) : Bool) then Except.ok (Expr.Scalar.integer (a * b))
            else Except.error "signed int32 overflow") =
        Except.ok (Expr.Scalar.integer (a * b)) := by
      simp only [Bind.bind, Except.bind, int32_bounds_decide hab]; rfl
    have hdef :
        (Bind.bind (Except.ok (Expr.Scalar.integer a)) fun _ =>
          Bind.bind (Except.ok (Expr.Scalar.integer b)) fun _ =>
            if ((-2 ^ 31 ≤ a * b && a * b < 2 ^ 31) : Bool) then Except.ok (Expr.Scalar.integer (a * b))
            else Except.error "signed int32 overflow") = _ := hstep
    clear hstep hdef
    have hred :
        (if ((-2 ^ 31 ≤ a * b && a * b < 2 ^ 31) : Bool) then Except.ok (Expr.Scalar.integer (a * b))
         else Except.error "signed int32 overflow") = Except.ok (Expr.Scalar.integer (a * b)) := by
      rw [int32_bounds_decide hab]; rfl
    exact Eq.trans (by with_unfolding_all rfl) hred
  all_goals intro hc; cases hc

private theorem eval_int32_add (f : Expr.Frame) (e₁ e₂ : Value) (a b : Int)
    (h₁ : Expr.eval f e₁ = .ok (.integer a)) (h₂ : Expr.eval f e₂ = .ok (.integer b))
    (hab : InInt32 (a + b)) :
    Expr.eval f (.binary .add e₁ e₂) = .ok (.integer (a + b)) := by
  rw [Expr.eval, h₁, h₂]
  · have hred :
        (if ((-2 ^ 31 ≤ a + b && a + b < 2 ^ 31) : Bool) then Except.ok (Expr.Scalar.integer (a + b))
         else Except.error "signed int32 overflow") = Except.ok (Expr.Scalar.integer (a + b)) := by
      rw [int32_bounds_decide hab]; rfl
    exact Eq.trans (by with_unfolding_all rfl) hred
  all_goals intro hc; cases hc

private theorem eval_fp16_mul (f : Expr.Frame) (hfl : f.floats = some (Expr.Floats.real RoundingModel.triv))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp16 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp16 (some b))) :
    Expr.eval f (.binary .mul e₁ e₂) = .ok (.float .fp16 (some (a * b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro hc; cases hc

private theorem eval_fp16_add (f : Expr.Frame) (hfl : f.floats = some (Expr.Floats.real RoundingModel.triv))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp16 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp16 (some b))) :
    Expr.eval f (.binary .add e₁ e₂) = .ok (.float .fp16 (some (a + b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro hc; cases hc

private theorem eval_G_int32_red (r : Nat) (σ : DistState) (e t k : Nat)
    (he : e < 2) (ht : t < 2) (hk : k < 2) :
    Expr.eval
      { int32RoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed }
      (.index `G [.atIndex (.ident `token), .atIndex (.integer k)]) =
    (do
      let some i := (σ.cell (gAddr r (t * 2 + k))).readAs .int
        | throw "buffer cell is not an integer"
      return Expr.Scalar.integer (Int32.ofInt i).toInt) := by
  interval_cases e <;> interval_cases t <;> interval_cases k
  all_goals
    rw [Expr.eval, eval_subscripts2 _ _ _ _ _ (eval_ident_eq _ `token _ rfl) (eval_lit_nat _ _ (by decide))]
    with_unfolding_all rfl

private theorem eval_W_int32_red (r : Nat) (σ : DistState) (e t k : Nat)
    (he : e < 2) (ht : t < 2) (hk : k < 2) :
    Expr.eval
      { int32RoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed }
      (.index `W [.atIndex (.ident `expert), .atIndex (.integer k)]) =
    (do
      let some i := (σ.cell (wAddr r (e * 2 + k))).readAs .int
        | throw "buffer cell is not an integer"
      return Expr.Scalar.integer (Int32.ofInt i).toInt) := by
  interval_cases e <;> interval_cases t <;> interval_cases k
  all_goals
    rw [Expr.eval, eval_subscripts2 _ _ _ _ _ (eval_ident_eq _ `expert _ rfl) (eval_lit_nat _ _ (by decide))]
    with_unfolding_all rfl

private theorem step_Y_int32_red (r : Nat) (σ : DistState) (e t : Nat) (he : e < 2) (ht : t < 2)
    (rhs : Value) (v : Int)
    (hrhs : Expr.eval
      { int32RoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed } rhs = .ok (.integer v)) :
    Expr.step
      { int32RoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed }
      (.assign (.index `Y [.atIndex (.ident `token)]) rhs) =
    .ok { int32RoutingFrame r σ with
      memory := σ.putCell (yAddr r t) (MemCell.of .int (Int32.ofInt v).toInt)
      names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
      fixed := `expert :: (int32RoutingFrame r σ).fixed } := by
  rw [Expr.step, hrhs]
  interval_cases e <;> interval_cases t
  all_goals with_unfolding_all rfl

private theorem exec_int32_iter (r : Nat) (σ : DistState) (e t : Nat) (he : e < 2) (ht : t < 2)
    (g0 g1 w0 w1 : Int)
    (hg0 : σ.cell (gAddr r (t * 2 + 0)) = MemCell.of .int g0)
    (hg1 : σ.cell (gAddr r (t * 2 + 1)) = MemCell.of .int g1)
    (hw0 : σ.cell (wAddr r (e * 2 + 0)) = MemCell.of .int w0)
    (hw1 : σ.cell (wAddr r (e * 2 + 1)) = MemCell.of .int w1)
    (bg0 : InInt32 g0) (bg1 : InInt32 g1) (bw0 : InInt32 w0) (bw1 : InInt32 w1)
    (bp0 : InInt32 (g0 * w0)) (bp1 : InInt32 (g1 * w1)) (bs : InInt32 (g0 * w0 + g1 * w1)) :
    Exec.execStmt (routingExecCtx r)
      { int32RoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed }
      (.assign (.index `Y [.atIndex (.ident `token)])
        (.binary .add
          (.binary .mul
            (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
            (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
          (.binary .mul
            (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
            (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)])))) =
      .ok { int32RoutingFrame r σ with
        memory := σ.putCell (yAddr r t) (MemCell.of .int (g0 * w0 + g1 * w1))
        names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed } := by
  let f0 : Expr.Frame :=
    { int32RoutingFrame r σ with
      names := (`token, .integer t) :: (`expert, .integer e) :: (int32RoutingFrame r σ).names
      fixed := `expert :: (int32RoutingFrame r σ).fixed }
  have hG0 : Expr.eval f0 (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)]) = .ok (.integer g0) := by
    rw [eval_G_int32_red r σ e t 0 he ht (by decide), hg0]
    change Except.ok (Expr.Scalar.integer (Int32.ofInt g0).toInt) = _
    rw [narrow_of_inInt32 bg0]
  have hG1 : Expr.eval f0 (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)]) = .ok (.integer g1) := by
    rw [eval_G_int32_red r σ e t 1 he ht (by decide), hg1]
    change Except.ok (Expr.Scalar.integer (Int32.ofInt g1).toInt) = _
    rw [narrow_of_inInt32 bg1]
  have hW0 : Expr.eval f0 (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]) = .ok (.integer w0) := by
    rw [eval_W_int32_red r σ e t 0 he ht (by decide), hw0]
    change Except.ok (Expr.Scalar.integer (Int32.ofInt w0).toInt) = _
    rw [narrow_of_inInt32 bw0]
  have hW1 : Expr.eval f0 (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]) = .ok (.integer w1) := by
    rw [eval_W_int32_red r σ e t 1 he ht (by decide), hw1]
    change Except.ok (Expr.Scalar.integer (Int32.ofInt w1).toInt) = _
    rw [narrow_of_inInt32 bw1]
  have hRhs := eval_int32_add f0 _ _ (g0 * w0) (g1 * w1)
    (eval_int32_mul f0 _ _ g0 w0 hG0 hW0 bp0)
    (eval_int32_mul f0 _ _ g1 w1 hG1 hW1 bp1) bs
  rw [Exec.execStmt_assign]
  dsimp only
  rw [step_Y_int32_red r σ e t he ht _ (g0 * w0 + g1 * w1) hRhs, narrow_of_inInt32 bs]

private def readFpRHS (d : FloatDType) (c : MemCell) : Except String Expr.Scalar := do
  let some v := c.readAs d.toTileDType | throw "buffer cell does not hold the buffer dtype"
  return Expr.Scalar.float d (d.toWithBot v)

private theorem eval_G_fp16_red (r : Nat) (σ : DistState) (e t k : Nat)
    (he : e < 2) (ht : t < 2) (hk : k < 2) :
    Expr.eval
      { realRoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed }
      (.index `G [.atIndex (.ident `token), .atIndex (.integer k)]) =
    readFpRHS .fp16 (σ.cell (gAddr r (t * 2 + k))) := by
  interval_cases e <;> interval_cases t <;> interval_cases k
  all_goals
    rw [Expr.eval, eval_subscripts2 _ _ _ _ _ (eval_ident_eq _ `token _ rfl) (eval_lit_nat _ _ (by decide))]
    with_unfolding_all rfl

private theorem eval_W_fp16_red (r : Nat) (σ : DistState) (e t k : Nat)
    (he : e < 2) (ht : t < 2) (hk : k < 2) :
    Expr.eval
      { realRoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed }
      (.index `W [.atIndex (.ident `expert), .atIndex (.integer k)]) =
    readFpRHS .fp16 (σ.cell (wAddr r (e * 2 + k))) := by
  interval_cases e <;> interval_cases t <;> interval_cases k
  all_goals
    rw [Expr.eval, eval_subscripts2 _ _ _ _ _ (eval_ident_eq _ `expert _ rfl) (eval_lit_nat _ _ (by decide))]
    with_unfolding_all rfl

private theorem step_Y_fp16_red (r : Nat) (σ : DistState) (e t : Nat) (he : e < 2) (ht : t < 2)
    (rhs : Value) (v : ℝ)
    (hrhs : Expr.eval
      { realRoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed } rhs = .ok (.float .fp16 (some v))) :
    Expr.step
      { realRoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed }
      (.assign (.index `Y [.atIndex (.ident `token)]) rhs) =
    .ok { realRoutingFrame r σ with
      memory := σ.putCell (yAddr r t) (MemCell.of .fp16 (some v))
      names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
      fixed := `expert :: (realRoutingFrame r σ).fixed } := by
  rw [Expr.step, hrhs]
  interval_cases e <;> interval_cases t
  all_goals with_unfolding_all rfl

private theorem exec_fp16_iter (r : Nat) (σ : DistState) (e t : Nat) (he : e < 2) (ht : t < 2)
    (g0 g1 w0 w1 : ℝ)
    (hg0 : σ.cell (gAddr r (t * 2 + 0)) = MemCell.of .fp16 (some g0))
    (hg1 : σ.cell (gAddr r (t * 2 + 1)) = MemCell.of .fp16 (some g1))
    (hw0 : σ.cell (wAddr r (e * 2 + 0)) = MemCell.of .fp16 (some w0))
    (hw1 : σ.cell (wAddr r (e * 2 + 1)) = MemCell.of .fp16 (some w1)) :
    Exec.execStmt (routingExecCtx r)
      { realRoutingFrame r σ with
        names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed }
      (.assign (.index `Y [.atIndex (.ident `token)])
        (.binary .add
          (.binary .mul
            (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
            (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
          (.binary .mul
            (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
            (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)])))) =
      .ok { realRoutingFrame r σ with
        memory := σ.putCell (yAddr r t) (MemCell.of .fp16 (some (g0 * w0 + g1 * w1)))
        names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed } := by
  let f0 : Expr.Frame :=
    { realRoutingFrame r σ with
      names := (`token, .integer t) :: (`expert, .integer e) :: (realRoutingFrame r σ).names
      fixed := `expert :: (realRoutingFrame r σ).fixed }
  have hG0 : Expr.eval f0 (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)]) = .ok (.float .fp16 (some g0)) := by
    rw [eval_G_fp16_red r σ e t 0 he ht (by decide), hg0]; rfl
  have hG1 : Expr.eval f0 (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)]) = .ok (.float .fp16 (some g1)) := by
    rw [eval_G_fp16_red r σ e t 1 he ht (by decide), hg1]; rfl
  have hW0 : Expr.eval f0 (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]) = .ok (.float .fp16 (some w0)) := by
    rw [eval_W_fp16_red r σ e t 0 he ht (by decide), hw0]; rfl
  have hW1 : Expr.eval f0 (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]) = .ok (.float .fp16 (some w1)) := by
    rw [eval_W_fp16_red r σ e t 1 he ht (by decide), hw1]; rfl
  have hRhs := eval_fp16_add f0 rfl _ _ (g0 * w0) (g1 * w1)
    (eval_fp16_mul f0 rfl _ _ g0 w0 hG0 hW0)
    (eval_fp16_mul f0 rfl _ _ g1 w1 hG1 hW1)
  rw [Exec.execStmt_assign]
  dsimp only
  rw [step_Y_fp16_red r σ e t he ht _ (g0 * w0 + g1 * w1) hRhs]

/-- Direct TileLang AST execution of `groupGemmRoutingLoop` at the exact source `"int32"` dtype
(using the regions elaborated directly from `Kernels.groupGemm`'s `T.Tensor` declarations):
for arbitrary symbolic rank `r` and arbitrary symbolic no-overflow `int32` cells in `"G"` and
`"W"`, `Exec.execStmt` succeeds, stores `G[0,0]*W[1,0] + G[0,1]*W[1,1]` into `Y[0]` and
`G[1,0]*W[0,0] + G[1,1]*W[0,1]` into `Y[1]` (enforcing `token = 1 - expert`), preserves every
other cell, and agrees under exact `Int → ℝ` casting with `Parametric.dotVal fixture2Params`. -/
theorem groupGemm_routingLoop_exec_int32
    (r : Nat) (σ σ_real : DistState)
    (g00 g01 g10 g11 w00 w01 w10 w11 : Int)
    (hg00 : σ.cell (gAddr r 0) = MemCell.of .int g00)
    (hg01 : σ.cell (gAddr r 1) = MemCell.of .int g01)
    (hg10 : σ.cell (gAddr r 2) = MemCell.of .int g10)
    (hg11 : σ.cell (gAddr r 3) = MemCell.of .int g11)
    (hw00 : σ.cell (wAddr r 0) = MemCell.of .int w00)
    (hw01 : σ.cell (wAddr r 1) = MemCell.of .int w01)
    (hw10 : σ.cell (wAddr r 2) = MemCell.of .int w10)
    (hw11 : σ.cell (wAddr r 3) = MemCell.of .int w11)
    (bi_g00 : InInt32 g00) (bi_g01 : InInt32 g01)
    (bi_g10 : InInt32 g10) (bi_g11 : InInt32 g11)
    (bi_w00 : InInt32 w00) (bi_w01 : InInt32 w01)
    (bi_w10 : InInt32 w10) (bi_w11 : InInt32 w11)
    (bp00 : InInt32 (g00 * w10)) (bp01 : InInt32 (g01 * w11))
    (bs0 : InInt32 (g00 * w10 + g01 * w11))
    (bp10 : InInt32 (g10 * w00)) (bp11 : InInt32 (g11 * w01))
    (bs1 : InInt32 (g10 * w00 + g11 * w01))
    (hr_g00 : σ_real.cell (gAddr r 0) = MemCell.of .fp16 (some (g00 : ℝ)))
    (hr_g01 : σ_real.cell (gAddr r 1) = MemCell.of .fp16 (some (g01 : ℝ)))
    (hr_g10 : σ_real.cell (gAddr r 2) = MemCell.of .fp16 (some (g10 : ℝ)))
    (hr_g11 : σ_real.cell (gAddr r 3) = MemCell.of .fp16 (some (g11 : ℝ)))
    (hr_w00 : σ_real.cell (wAddr r 0) = MemCell.of .fp16 (some (w00 : ℝ)))
    (hr_w01 : σ_real.cell (wAddr r 1) = MemCell.of .fp16 (some (w01 : ℝ)))
    (hr_w10 : σ_real.cell (wAddr r 2) = MemCell.of .fp16 (some (w10 : ℝ)))
    (hr_w11 : σ_real.cell (wAddr r 3) = MemCell.of .fp16 (some (w11 : ℝ))) :
    ∃ f',
      Exec.execStmt (routingExecCtx r) (int32RoutingFrame r σ) groupGemmRoutingLoop = .ok f' ∧
      f'.memory.cell (yAddr r 0) = MemCell.of .int (g00 * w10 + g01 * w11) ∧
      f'.memory.cell (yAddr r 1) = MemCell.of .int (g10 * w00 + g11 * w01) ∧
      (∀ q : Addr, q ≠ yAddr r 0 → q ≠ yAddr r 1 → f'.memory.cell q = σ.cell q) ∧
      (((g00 * w10 + g01 * w11 : Int) : ℝ) = dotVal fixture2Params σ_real r 0 0) ∧
      (((g10 * w00 + g11 * w01 : Int) : ℝ) = dotVal fixture2Params σ_real r 1 0) := by
  let σ1 := σ.putCell (yAddr r 1) (MemCell.of .int (g10 * w00 + g11 * w01))
  let σ2 := σ1.putCell (yAddr r 0) (MemCell.of .int (g00 * w10 + g01 * w11))
  have hToken0 :
      Exec.execStmt (routingExecCtx r)
        { int32RoutingFrame r σ with
          names := (`expert, .integer 0) :: (int32RoutingFrame r σ).names
          fixed := `expert :: (int32RoutingFrame r σ).fixed }
        (.assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert))) =
      .ok { int32RoutingFrame r σ with
        names := (`token, .integer 1) :: (`expert, .integer 0) :: (int32RoutingFrame r σ).names
        fixed := `expert :: (int32RoutingFrame r σ).fixed } := by
    rw [Exec.execStmt_assign]; with_unfolding_all rfl
  have hToken1 :
      Exec.execStmt (routingExecCtx r)
        { int32RoutingFrame r σ1 with
          names := (`expert, .integer 1) :: (int32RoutingFrame r σ1).names
          fixed := `expert :: (int32RoutingFrame r σ1).fixed }
        (.assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert))) =
      .ok { int32RoutingFrame r σ1 with
        names := (`token, .integer 0) :: (`expert, .integer 1) :: (int32RoutingFrame r σ1).names
        fixed := `expert :: (int32RoutingFrame r σ1).fixed } := by
    rw [Exec.execStmt_assign]; with_unfolding_all rfl
  have hBody0 := exec_int32_iter r σ 0 1 (by decide) (by decide) g10 g11 w00 w01
    hg10 hg11 hw00 hw01 bi_g10 bi_g11 bi_w00 bi_w01 bp10 bp11 bs1
  have hBody1 := exec_int32_iter r σ1 1 0 (by decide) (by decide) g00 g01 w10 w11
    (by simpa [σ1, putCell_y1_preserves_G] using hg00)
    (by simpa [σ1, putCell_y1_preserves_G] using hg01)
    (by simpa [σ1, putCell_y1_preserves_W] using hw10)
    (by simpa [σ1, putCell_y1_preserves_W] using hw11)
    bi_g00 bi_g01 bi_w10 bi_w11 bp00 bp01 bs0
  simp only [Nat.cast_zero, Nat.cast_one] at hBody0 hBody1
  have hExec :
      Exec.execStmt (routingExecCtx r) (int32RoutingFrame r σ) groupGemmRoutingLoop =
        .ok { int32RoutingFrame r σ with memory := σ2 } := by
    rw [show groupGemmRoutingLoop =
      .loop [`expert] `T.Parallel [.pos (.integer 2)]
        [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ] from rfl]
    rw [Exec.execStmt_loopForm]
    have hlf : (Statement.loop [`expert] `T.Parallel [.pos (.integer 2)]
        [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]).loopForm =
        .ok ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩],
          [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
            .assign (.index `Y [.atIndex (.ident `token)])
              (.binary .add
                (.binary .mul
                  (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                  (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
                (.binary .mul
                  (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                  (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]⟩ :=
      groupGemmRoutingLoop_loopForm
    rw [hlf]
    simp only [Bind.bind, Except.bind]
    rw [runLoop_parallel2 _ (int32RoutingFrame r σ) rfl]
    simp only [Exec.iteration, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      Exec.execStmts_cons, Exec.execStmts_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hToken0]
    dsimp only
    rw [hBody0]
    dsimp only
    have hFrame1 :
        { memory := σ.putCell (yAddr r 1) (MemCell.of TileDType.int (g10 * w00 + g11 * w01)),
          names := (`expert, Expr.Scalar.integer 1) :: (int32RoutingFrame r σ).names,
          fixed := `expert :: (int32RoutingFrame r σ).fixed,
          floats := (int32RoutingFrame r σ).floats } =
        { int32RoutingFrame r σ1 with
          names := (`expert, Expr.Scalar.integer 1) :: (int32RoutingFrame r σ1).names,
          fixed := `expert :: (int32RoutingFrame r σ1).fixed } := rfl
    rw [hFrame1, hToken1]
    dsimp only
    rw [hBody1]
  refine ⟨_, hExec, ?_, ?_, ?_, ?_, ?_⟩
  · exact DistState.cell_putCell _ _ _
  · rw [DistState.cell_putCell_ne _ (by simp [yAddr]) _, DistState.cell_putCell]
  · intro q hq0 hq1
    rw [DistState.cell_putCell_ne _ hq0 _, DistState.cell_putCell_ne _ hq1 _]
  · unfold dotVal
    rw [show Finset.range fixture2Params.K = {0, 1} by decide,
      Finset.sum_pair (by decide : (0 : Nat) ≠ 1)]
    simp only [fixture2Params, hr_g00, hr_g01, hr_w10, hr_w11, cellReal_of_fp16]
    push_cast; ring
  · unfold dotVal
    rw [show Finset.range fixture2Params.K = {0, 1} by decide,
      Finset.sum_pair (by decide : (0 : Nat) ≠ 1)]
    simp only [fixture2Params, hr_g10, hr_g11, hr_w00, hr_w01, cellReal_of_fp16]
    push_cast; ring

private theorem plain_home_Y' (r : Nat) :
    ViewName.ofSpace (actor r) (.global r) "Y" = "Y" :=
  ViewName.plain_home (actor r) "Y" (by decide)

private theorem address_Y' (r o : Nat) :
    ViewName.address (actor r) "Y" o = yAddr r o := by
  have hv := ViewName.visible_global (actor r) r "Y" o
  have h := ViewName.address_name (actor r) (yAddr r o) hv
  simpa [ViewName.name, yAddr, plain_home_Y'] using h

private theorem name_eq_Y_iff' (r : Nat) (q : Addr) (hv : ViewName.Visible (actor r) q) :
    ViewName.name (actor r) q hv = "Y" ↔ q.space = .global r ∧ q.region = "Y" := by
  constructor
  · intro h
    have ha := ViewName.address_name (actor r) q hv
    rw [h, address_Y'] at ha
    rw [← ha]
    exact ⟨rfl, rfl⟩
  · rintro ⟨hsp, hrg⟩
    rcases q with ⟨sp, rg, o⟩
    simp only at hsp hrg
    subst hsp hrg
    exact plain_home_Y' r

private theorem cell_multiplySeg_Y (r : Nat) (σ : DistState) {off : Nat} (hoff : off < 2) :
    (σ.setBlock r [0] (multiplyBlock fixture2Params r σ)).cell (yAddr r off) =
      MemCell.of .fp16 (some (dotVal fixture2Params σ r off 0)) := by
  have hv := ViewName.visible_global (actor r) r "Y" off
  rw [DistState.cell_setBlock_of_visible σ ⟨r, [0]⟩ (multiplyBlock fixture2Params r σ) (yAddr r off) hv]
  have hn : ViewName.name (actor r) (yAddr r off) hv = "Y" :=
    (name_eq_Y_iff' r (yAddr r off) hv).mpr ⟨rfl, rfl⟩
  change (multiplyBlock fixture2Params r σ).mem (ViewName.name (actor r) (yAddr r off) hv) off = _
  rw [hn]
  simp only [multiplyBlock, fixture2Params, Params.M, hoff, and_self, ↓reduceIte,
    Nat.div_one, Nat.mod_one]

private theorem cell_multiplySeg_other (r : Nat) (σ : DistState) {q : Addr}
    (hq0 : q ≠ yAddr r 0) (hq1 : q ≠ yAddr r 1) :
    (σ.setBlock r [0] (multiplyBlock fixture2Params r σ)).cell q = σ.cell q := by
  by_cases hv : ViewName.Visible (actor r) q
  · rw [DistState.cell_setBlock_of_visible σ ⟨r, [0]⟩ (multiplyBlock fixture2Params r σ) q hv]
    have hnot : ¬ (ViewName.name (actor r) q hv = "Y" ∧ q.offset < fixture2Params.M * fixture2Params.N) := by
      rintro ⟨hn, hoff⟩
      obtain ⟨hsp, hrg⟩ := (name_eq_Y_iff' r q hv).mp hn
      rcases q with ⟨sp, rg, o⟩
      simp only [fixture2Params, Params.M] at hsp hrg hoff
      subst hsp hrg
      have : o = 0 ∨ o = 1 := by omega
      rcases this with rfl | rfl
      · exact hq0 rfl
      · exact hq1 rfl
    change (multiplyBlock fixture2Params r σ).mem (ViewName.name (actor r) q hv) q.offset = σ.cell q
    unfold multiplyBlock
    dsimp only
    rw [if_neg hnot]
    exact DistState.subView_mem_visible σ (c := ⟨r, [0]⟩) rfl q hv
  · exact DistState.cell_setSubView_of_not_visible σ (actor r) (multiplyBlock fixture2Params r σ) q hv

/-- Direct TileLang AST-to-`multiplySeg` semantic equivalence on the exact-real `.fp16` carrier
(`RoundingModel.triv`): for arbitrary symbolic rank `r` and arbitrary symbolic `σ : DistState`
holding finite `.fp16` reals in `"G"` and `"W"`, executing the literal extracted `T.Parallel(2)`
loop `groupGemmRoutingLoop` from `Kernels.groupGemm` via `Exec.execStmt` produces memory
cell-for-cell identical at every `q : Addr` to `(Parametric.multiplySeg fixture2Params r).run σ`. -/
theorem groupGemm_routingLoop_exec_eq_multiplySeg
    (r : Nat) (σ : DistState)
    (g00 g01 g10 g11 w00 w01 w10 w11 : ℝ)
    (hg00 : σ.cell (gAddr r 0) = MemCell.of .fp16 (some g00))
    (hg01 : σ.cell (gAddr r 1) = MemCell.of .fp16 (some g01))
    (hg10 : σ.cell (gAddr r 2) = MemCell.of .fp16 (some g10))
    (hg11 : σ.cell (gAddr r 3) = MemCell.of .fp16 (some g11))
    (hw00 : σ.cell (wAddr r 0) = MemCell.of .fp16 (some w00))
    (hw01 : σ.cell (wAddr r 1) = MemCell.of .fp16 (some w01))
    (hw10 : σ.cell (wAddr r 2) = MemCell.of .fp16 (some w10))
    (hw11 : σ.cell (wAddr r 3) = MemCell.of .fp16 (some w11)) :
    ∃ f' σ_seg,
      Exec.execStmt (routingExecCtx r) (realRoutingFrame r σ) groupGemmRoutingLoop = .ok f' ∧
      (multiplySeg fixture2Params r).run σ = some σ_seg ∧
      ∀ q : Addr, f'.memory.cell q = σ_seg.cell q := by
  let σ1 := σ.putCell (yAddr r 1) (MemCell.of .fp16 (some (g10 * w00 + g11 * w01)))
  let σ2 := σ1.putCell (yAddr r 0) (MemCell.of .fp16 (some (g00 * w10 + g01 * w11)))
  have hToken0 :
      Exec.execStmt (routingExecCtx r)
        { realRoutingFrame r σ with
          names := (`expert, .integer 0) :: (realRoutingFrame r σ).names
          fixed := `expert :: (realRoutingFrame r σ).fixed }
        (.assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert))) =
      .ok { realRoutingFrame r σ with
        names := (`token, .integer 1) :: (`expert, .integer 0) :: (realRoutingFrame r σ).names
        fixed := `expert :: (realRoutingFrame r σ).fixed } := by
    rw [Exec.execStmt_assign]; with_unfolding_all rfl
  have hToken1 :
      Exec.execStmt (routingExecCtx r)
        { realRoutingFrame r σ1 with
          names := (`expert, .integer 1) :: (realRoutingFrame r σ1).names
          fixed := `expert :: (realRoutingFrame r σ1).fixed }
        (.assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert))) =
      .ok { realRoutingFrame r σ1 with
        names := (`token, .integer 0) :: (`expert, .integer 1) :: (realRoutingFrame r σ1).names
        fixed := `expert :: (realRoutingFrame r σ1).fixed } := by
    rw [Exec.execStmt_assign]; with_unfolding_all rfl
  have hBody0 := exec_fp16_iter r σ 0 1 (by decide) (by decide) g10 g11 w00 w01
    hg10 hg11 hw00 hw01
  have hBody1 := exec_fp16_iter r σ1 1 0 (by decide) (by decide) g00 g01 w10 w11
    (by simpa [σ1, putCell_y1_preserves_G] using hg00)
    (by simpa [σ1, putCell_y1_preserves_G] using hg01)
    (by simpa [σ1, putCell_y1_preserves_W] using hw10)
    (by simpa [σ1, putCell_y1_preserves_W] using hw11)
  simp only [Nat.cast_zero, Nat.cast_one] at hBody0 hBody1
  have hExec :
      Exec.execStmt (routingExecCtx r) (realRoutingFrame r σ) groupGemmRoutingLoop =
        .ok { realRoutingFrame r σ with memory := σ2 } := by
    rw [show groupGemmRoutingLoop =
      .loop [`expert] `T.Parallel [.pos (.integer 2)]
        [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ] from rfl]
    rw [Exec.execStmt_loopForm]
    have hlf : (Statement.loop [`expert] `T.Parallel [.pos (.integer 2)]
        [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]).loopForm =
        .ok ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩],
          [ .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)),
            .assign (.index `Y [.atIndex (.ident `token)])
              (.binary .add
                (.binary .mul
                  (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                  (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
                (.binary .mul
                  (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                  (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]⟩ :=
      groupGemmRoutingLoop_loopForm
    rw [hlf]
    simp only [Bind.bind, Except.bind]
    rw [runLoop_parallel2 _ (realRoutingFrame r σ) rfl]
    simp only [Exec.iteration, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      Exec.execStmts_cons, Exec.execStmts_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hToken0]
    dsimp only
    rw [hBody0]
    dsimp only
    have hFrame1 :
        { memory := σ.putCell (yAddr r 1) (MemCell.of TileDType.fp16 (some (g10 * w00 + g11 * w01))),
          names := (`expert, Expr.Scalar.integer 1) :: (realRoutingFrame r σ).names,
          fixed := `expert :: (realRoutingFrame r σ).fixed,
          floats := (realRoutingFrame r σ).floats } =
        { realRoutingFrame r σ1 with
          names := (`expert, Expr.Scalar.integer 1) :: (realRoutingFrame r σ1).names,
          fixed := `expert :: (realRoutingFrame r σ1).fixed } := rfl
    rw [hFrame1, hToken1]
    dsimp only
    rw [hBody1]
  refine ⟨_, σ.setBlock r [0] (multiplyBlock fixture2Params r σ), hExec, rfl, fun q => ?_⟩
  by_cases hq0 : q = yAddr r 0
  · subst hq0
    rw [DistState.cell_putCell, cell_multiplySeg_Y r σ (by decide)]
    congr 1; congr 1
    unfold dotVal
    rw [show Finset.range fixture2Params.K = {0, 1} by decide,
      Finset.sum_pair (by decide : (0 : Nat) ≠ 1)]
    simp only [fixture2Params, hg00, hg01, hw10, hw11, cellReal_of_fp16]
  · by_cases hq1 : q = yAddr r 1
    · subst hq1
      rw [DistState.cell_putCell_ne _ hq0 _, DistState.cell_putCell,
        cell_multiplySeg_Y r σ (by decide)]
      congr 1; congr 1
      unfold dotVal
      rw [show Finset.range fixture2Params.K = {0, 1} by decide,
        Finset.sum_pair (by decide : (0 : Nat) ≠ 1)]
      simp only [fixture2Params, hg10, hg11, hw00, hw01, cellReal_of_fp16]
    · rw [DistState.cell_putCell_ne _ hq0 _, DistState.cell_putCell_ne _ hq1 _,
        cell_multiplySeg_other r σ hq0 hq1]

/-! ## 5. AST-Derived `quotedParametricLaunch?`, `quotedGroupGemmLaunch?`, and `quotedReliances?` -/

/-- Validated AST call and routing-loop bundle extracted directly from a D6 TileScale `Program`.
Supports both the normal sequence `[put_self, put_peer, st, wait_eq]` (`waitCall = some _`)
and the wait-omitted mutation `[put_self, put_peer, st]` (`waitCall = none`). -/
structure ParsedGroupGemmAST where
  putSelf : ExtractedCall
  putPeer : ExtractedCall
  stCall : ExtractedCall
  waitCall : Option ExtractedCall
  routingLoop : ExtractedRoutingLoop
  deriving Repr, BEq

/-- Parse and validate a D6 TileScale `Program` AST: mode `.tileScale`, E-TS5 noncoherent-load
acceptance, `T.get_rank`, 2 `T.sync_threads()` block barriers, ordered `T.put_block` (`X → G`) +
`T.st(Ready, 1)` + optional `T.wait_eq(Ready, 1)`, and the `T.Parallel` routing/GEMM loop on
`Y`, `G`, `W`. No scope or ordering string is hardcoded. -/
def parseGroupGemmAST? (prog : Program) : Option ParsedGroupGemmAST :=
  if prog.mode == .tileScale && prog.noncoherentLoadsAccepted then
    let qCalls := extractRankQueryCalls prog
    let bCalls := extractBarrierCalls prog
    let pLoops := extractParallelLoops prog
    if qCalls.map ExtractedCall.callee == [`T.get_rank] &&
       bCalls.length == 2 &&
       (bCalls.all fun c => match c.rawStmt.syncOp with | .ok .blockBarrier => Bool.true | _ => Bool.false) then
      match pLoops with
      | [loopStmt] =>
        match parseRoutingLoop? loopStmt with
        | some rl =>
          if rl.outBuf == `Y && rl.gatherBuf == `G && rl.weightBuf == `W then
            match extractOrderedDistCalls prog with
            | [cPutSelf, cPutPeer, cSt, cWait] =>
              if cPutSelf.callee == `T.put_block && cPutSelf.targetBuf == some `X && cPutSelf.dstBuf == some `G &&
                 cPutPeer.callee == `T.put_block && cPutPeer.targetBuf == some `X && cPutPeer.dstBuf == some `G &&
                 cSt.callee == `T.st && cSt.targetBuf == some `Ready && cSt.val == some 1 &&
                 cWait.callee == `T.wait_eq && cWait.targetBuf == some `Ready && cWait.val == some 1 then
                some { putSelf := cPutSelf, putPeer := cPutPeer, stCall := cSt,
                       waitCall := some cWait, routingLoop := rl }
              else none
            | [cPutSelf, cPutPeer, cSt] =>
              if cPutSelf.callee == `T.put_block && cPutSelf.targetBuf == some `X && cPutSelf.dstBuf == some `G &&
                 cPutPeer.callee == `T.put_block && cPutPeer.targetBuf == some `X && cPutPeer.dstBuf == some `G &&
                 cSt.callee == `T.st && cSt.targetBuf == some `Ready && cSt.val == some 1 then
                some { putSelf := cPutSelf, putPeer := cPutPeer, stCall := cSt,
                       waitCall := none, routingLoop := rl }
              else none
            | _ => none
          else none
        | none => none
      | _ => none
    else none
  else none

/-- Extract static natural dimensions from a `T.Tensor` shape AST value. -/
def shapeDims? : Value → Option (List Nat)
  | .tuple xs | .list xs => xs.mapM natOfValue?
  | _ => none

/-- Extract the 2-rank `Parametric.Params` geometry and routing map (`expertOf`) directly from
a D6 TileScale `Program`'s tensor declarations (`X (2,)`, `G (2, 2)`, `W (2, 2)`, `Y (2,)`) and
parsed `T.Parallel(2)` routing rule (`token = 1 - expert` → `fun t => 1 - t`; `token = expert` →
`fun t => t`). -/
def quotedGroupGemmParams? (prog : Program) : Option Params :=
  match parseGroupGemmAST? prog with
  | some ast =>
    let tensors := extractTensorParams prog
    let shapesOk :=
      tensors.map (fun (n, sh, _) => (n, shapeDims? sh)) ==
        [ (`X,     some [2]),
          (`G,     some [2, 2]),
          (`Ready, some [2]),
          (`W,     some [2, 2]),
          (`Y,     some [2]) ]
    if shapesOk && ast.routingLoop.extent == 2 && ast.routingLoop.kTerms == 2 then
      match ast.routingLoop.rule with
      | .flip 2 =>
        some {
          W := 2, rows := 1, K := 2, N := 1, E := 2, topk := 1,
          posW := by decide, posRows := by decide, posK := by decide,
          posN := by decide, posE := by decide, posTopk := by decide,
          expertOf := RoutingRule.eval (.flip 2),
          expertOf_lt := fun t ht => by simp only [RoutingRule.eval]; omega
        }
      | .identity =>
        some {
          W := 2, rows := 1, K := 2, N := 1, E := 2, topk := 1,
          posW := by decide, posRows := by decide, posK := by decide,
          posN := by decide, posE := by decide, posTopk := by decide,
          expertOf := RoutingRule.eval .identity,
          expertOf_lt := fun t ht => by simp only [RoutingRule.eval]; omega
        }
      | _ => none
    else none
  | none => none

noncomputable section

/-- Build a symbolic `W`-rank S4 `Launch PC` for arbitrary `p : Params` and `w : CellWrites`,
taking only communication and synchronization event attributes from `prog` (mode/noncoherent flags,
call presence and order, buffer names, and `T.st`/`T.wait_eq` scope and ordering strings lowered
via `Rows.TileScale.«put_block»`, `Scale.Mem.lower .tileScale71e7145 .st`, and
`Scale.Comm.lowerWait .eq`), while taking routing (`p.expertOf`), compute (`multiplySeg p`),
addresses, and schedule from `p` and `Parametric`. The quoted routing body (`ast.routingLoop`),
tensor shapes, and `dst_pe` arguments are not read. When `ast.waitCall = none`, `dropWait` is
`true` and `releasePeer` transitions directly to `.multiply r`, so the fallback `.waitPeer`
`none` branch below is unreachable. -/
def quotedParametricLaunch? (prog : Program) (p : Params) (w : CellWrites) : Option (Launch PC) :=
  match parseGroupGemmAST? prog with
  | some ast =>
    let probePutArgs : Primitive.Args :=
      { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
        word := xAddr 0 0, value := 0 }
    let putOk :=
      (lowerPutBlockCall ast.putSelf probePutArgs).isSome &&
      (lowerPutBlockCall ast.putPeer probePutArgs).isSome
    let stOk := (lowerSyncEvent ast.stCall (readyAddr 1 0) (actor 0)).isSome
    let waitOk := match ast.waitCall with
      | some cWait => (lowerSyncEvent cWait (readyAddr 0 1) (actor 0)).isSome
      | none => Bool.true
    if putOk && stOk && waitOk then
      let dropWait := ast.waitCall.isNone
      let nextAst (a : Agent) : PC → Next PC
        | .putLoad r d idx =>
          let cPut := if d == r then ast.putSelf else ast.putPeer
          let x : Primitive.Args :=
            { issuer := a, cells := [], src := [xAddr r idx],
              dst := [gAddr d (r * p.shardLen + idx)], word := xAddr r idx, value := 0 }
          match lowerPutBlockCall cPut x with
          | some (.lanes [[ldEv, _]]) =>
            .emitGroup ⟨a, ldEv, .noValue⟩ [] fun vs =>
              match vs with
              | [some v] => .putStore r d idx v
              | _ => .multiply r
          | _ => .finish
        | .putStore r d idx val =>
          let cPut := if d == r then ast.putSelf else ast.putPeer
          let x : Primitive.Args :=
            { issuer := a, cells := [], src := [xAddr r idx],
              dst := [gAddr d (r * p.shardLen + idx)], word := xAddr r idx, value := 0 }
          match lowerPutBlockCall cPut x with
          | some (.lanes [[_, stEv]]) =>
            .emitGroup ⟨a, stEv, .store val⟩ [] fun _ => nextAfterPut p r d idx
          | _ => .finish
        | .releasePeer r q =>
          match lowerSyncEvent ast.stCall (readyAddr q r) a with
          | some stEv =>
            .emitGroup ⟨a, stEv, .store (.of .nat 1)⟩ [] fun _ =>
              if nextPeer r (q + 1) < p.W then .releasePeer r (nextPeer r (q + 1))
              else if dropWait then .multiply r
              else if nextPeer r 0 < p.W then .waitPeer r (nextPeer r 0)
              else .multiply r
          | none => .finish
        | .waitPeer r q =>
          match ast.waitCall with
          | some cWait =>
            match lowerSyncEvent cWait (readyAddr r q) a with
            | some waitEv =>
              .emitGroup ⟨a, waitEv, .noValue⟩ [] fun _ => nextAfterWait p r q
            | none => .finish
          | none =>
            .emitGroup ⟨a, .wait (.word (readyAddr r q)) .eq 1 (.atomic .sys .acquire),
              .noValue⟩ [] fun _ => nextAfterWait p r q
        | .multiply _ => .finish
      some {
        program := fun a => ⟨segOf p a, fun pc _ => nextAst a pc⟩
        start := startPC p
        symm := isSymm Bool.true
        reach := .global
        gridRank := fun _ => 1
        abstractInitial := fun _ => 0
        roster := fun _ => none
        cells := w
      }
    else none
  | none => none

/-- Build the 2-rank S4 `Launch PC` directly from `prog`, extracting BOTH `Params` (shapes and
routing function `expertOf`) AND all communication/synchronization events from `prog`. -/
def quotedGroupGemmLaunch? (prog : Program) (w : CellWrites) : Option (Launch PC) := do
  let p ← quotedGroupGemmParams? prog
  quotedParametricLaunch? prog p w

/-- Build the static S5 `ScopeReliance` list across all distinct peer pairs `(s, d : Fin p.W)`
directly from the AST-lowered `T.st` and `T.wait_eq` events of `prog`. Returns `none` if
`T.wait_eq` is omitted or either sync call fails TileScale lowering. -/
def quotedReliances? (prog : Program) (p : Params) : Option (List ScopeReliance) :=
  match parseGroupGemmAST? prog with
  | some ast =>
    match ast.waitCall with
    | some cWait =>
      let pairs : List (Fin p.W × Fin p.W) :=
        ((List.finRange p.W).flatMap fun s =>
          (List.finRange p.W).map fun d => (s, d)).filter fun (s, d) => s != d
      pairs.mapM fun (s, d) => do
        let evSt ← lowerSyncEvent ast.stCall (readyAddr d.val s.val) (actor s.val)
        let evWait ← lowerSyncEvent cWait (readyAddr d.val s.val) (actor d.val)
        return ⟨gAddr d.val (s.val * p.shardLen), (actor s.val, evSt), (actor d.val, evWait)⟩
    | none => none
  | none => none

private theorem parseGroupGemmAST_groupGemm :
    ∃ putS putP cSt cW rl,
      parseGroupGemmAST? groupGemm =
        some { putSelf := putS, putPeer := putP, stCall := cSt, waitCall := some cW, routingLoop := rl } ∧
      rl.rule = .flip 2 ∧
      (∀ (a : Agent) (r d idx shard : Nat),
        let x : Primitive.Args :=
          { issuer := a, cells := [], src := [xAddr r idx], dst := [gAddr d (r * shard + idx)],
            word := xAddr r idx, value := 0 }
        lowerPutBlockCall putS x =
          some (.lanes [[.access .load (xAddr r idx) .plain,
                         .access .store (gAddr d (r * shard + idx)) .plain]]) ∧
        lowerPutBlockCall putP x =
          some (.lanes [[.access .load (xAddr r idx) .plain,
                         .access .store (gAddr d (r * shard + idx)) .plain]])) ∧
      (∀ (a : Agent) (r q : Nat),
        lowerSyncEvent cSt (readyAddr q r) a =
          some (.access .store (readyAddr q r) (.atomic .sys .release)) ∧
        lowerSyncEvent cW (readyAddr r q) a =
          some (.wait (.word (readyAddr r q)) .eq 1 (.atomic .sys .acquire))) := by
  have hnc := groupGemm_mode_and_noncoherent.2.1
  refine ⟨(extractPutBlockCalls groupGemm)[0]'(by decide),
          (extractPutBlockCalls groupGemm)[1]'(by decide),
          (extractSyncCalls groupGemm)[0]'(by decide),
          (extractSyncCalls groupGemm)[1]'(by decide),
          (parseRoutingLoop? groupGemmRoutingLoop).get (by decide),
          ?_, rfl, fun _ _ _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ => ⟨rfl, rfl⟩⟩
  unfold parseGroupGemmAST?
  rw [hnc]
  rfl

private theorem list_mapM_option_eq_some_map {α β : Type} (f : α → Option β) (g : α → β)
    (h : ∀ x, f x = some (g x)) : ∀ xs : List α, xs.mapM f = some (xs.map g)
  | [] => rfl
  | x :: xs => by
    simp only [List.mapM_cons, List.map_cons, h x, list_mapM_option_eq_some_map f g h xs,
      Bind.bind, Option.bind_some, Pure.pure]

private theorem mk_params_eq_fixture2 (f : Nat → Nat) (hf : ∀ t, f t = 1 - t)
    (hlt : ∀ t < 2 * 1 * 1, f t < 2) :
    (Params.mk 2 1 2 1 2 1 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) f hlt) =
      fixture2Params := by
  have hfn : f = fun t => 1 - t := funext hf
  subst hfn
  rfl

private theorem mk_params_eq_fixture2Swapped (f : Nat → Nat) (hf : ∀ t, f t = t)
    (hlt : ∀ t < 2 * 1 * 1, f t < 2) :
    (Params.mk 2 1 2 1 2 1 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) f hlt) =
      fixture2SwappedParams := by
  have hfn : f = fun t => t := funext hf
  subst hfn
  rfl

/-- Exact 2-rank parameter and routing-rule extraction: `quotedGroupGemmParams? groupGemm`
equals `some fixture2Params` (extracting `W=2, rows=1, K=2, N=1, E=2, topk=1` and
`expertOf = fun t => 1 - t` directly from `Kernels.groupGemm`). -/
theorem quotedGroupGemmParams?_eq_fixture2Params :
    quotedGroupGemmParams? groupGemm = some fixture2Params := by
  obtain ⟨putS, putP, cSt, cW, rl, hAST, hRule, _, _⟩ := parseGroupGemmAST_groupGemm
  have hShapes :
      (extractTensorParams groupGemm).map (fun (n, sh, _) => (n, shapeDims? sh)) =
        [ (`X,     some [2]),
          (`G,     some [2, 2]),
          (`Ready, some [2]),
          (`W,     some [2, 2]),
          (`Y,     some [2]) ] := rfl
  have hExt : rl.extent = 2 ∧ rl.kTerms = 2 := by
    have hnc := groupGemm_mode_and_noncoherent.2.1
    unfold parseGroupGemmAST? at hAST
    rw [hnc] at hAST
    cases hAST
    exact ⟨rfl, rfl⟩
  unfold quotedGroupGemmParams?
  rw [hAST]
  dsimp only
  rw [hShapes, hExt.1, hExt.2, hRule]
  simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte]
  exact congrArg some (mk_params_eq_fixture2 _ (fun _ => rfl) _)

/-- General `W`-rank launch-level equality: for **every** symbolic `p : Params` (arbitrary `W > 0`,
`rows`, `K`, `N`, `E`, `topk`, `expertOf`) and **every** `w : CellWrites`,
`quotedParametricLaunch? groupGemm p w = some (parametricLaunch p repairedCfg w)`.
For general `p`, only the communication and synchronization event attributes (call presence/order,
buffer names, and `T.st`/`T.wait_eq` scope and ordering strings) come from `Kernels.groupGemm`;
the routing (`p.expertOf`), compute (`multiplySeg p`), addresses, and schedule come from `p` and
`Parametric`, and the quoted routing body is not read. -/
theorem quotedParametricLaunch?_eq_parametricLaunch (p : Params) (w : CellWrites) :
    quotedParametricLaunch? groupGemm p w = some (parametricLaunch p repairedCfg w) := by
  obtain ⟨putS, putP, cSt, cW, rl, hAST, _, hPut, hSync⟩ := parseGroupGemmAST_groupGemm
  unfold quotedParametricLaunch?
  rw [hAST]
  dsimp only
  have hp0 := hPut (actor 0) 0 0 0 p.shardLen
  have hs0 := (hSync (actor 0) 0 1).1
  have hw0 := (hSync (actor 0) 0 1).2
  have hprobeS : lowerPutBlockCall putS
      { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
        word := xAddr 0 0, value := 0 } =
      some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
    simpa using hp0.1
  have hprobeP : lowerPutBlockCall putP
      { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
        word := xAddr 0 0, value := 0 } =
      some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
    simpa using hp0.2
  simp only [hprobeS, hprobeP, hs0, hw0, Option.isSome_some, Bool.and_self, ↓reduceIte]
  congr 1
  unfold parametricLaunch
  congr 1
  funext a
  congr 1
  funext pc σ
  cases pc with
  | putLoad r d idx =>
    dsimp only [nextOf]
    by_cases hdr : d = r
    · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p.shardLen).1]; rfl
    · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p.shardLen).2]; rfl
  | putStore r d idx val =>
    dsimp only [nextOf]
    by_cases hdr : d = r
    · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p.shardLen).1]
    · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p.shardLen).2]
  | releasePeer r q =>
    dsimp only [nextOf, nextAfterRelease, repairedCfg]
    rw [(hSync a r q).1]
    rfl
  | waitPeer r q =>
    dsimp only [nextOf, repairedCfg]
    rw [(hSync a r q).2]
  | multiply r =>
    rfl

/-- Pure 2-rank AST-to-launch equality: extracting BOTH `Params` (including routing `1 - expert`)
AND all comm/sync events directly from `Kernels.groupGemm` via `quotedGroupGemmLaunch?` yields
`some (parametricLaunch fixture2Params repairedCfg w)` for every `w : CellWrites`. -/
theorem quotedGroupGemmLaunch?_eq_fixture2Launch (w : CellWrites) :
    quotedGroupGemmLaunch? groupGemm w = some (parametricLaunch fixture2Params repairedCfg w) := by
  unfold quotedGroupGemmLaunch?
  rw [quotedGroupGemmParams?_eq_fixture2Params]
  exact quotedParametricLaunch?_eq_parametricLaunch fixture2Params w

/-- Static S5 reliance link for **all** `p : Params`: `quotedReliances? groupGemm p` succeeds and
passes signed `scopeConsistent .global` (every cross-rank pair forms a valid `SyncEdge`). -/
theorem quotedReliances?_groupGemm_consistent (p : Params) :
    ∃ rels,
      quotedReliances? groupGemm p = some rels ∧
      scopeConsistent .global rels = Bool.true ∧
      (∀ r ∈ rels, SyncEdge .global r.cell r.writer r.reader) := by
  obtain ⟨putS, putP, cSt, cW, rl, hAST, _, _, hSync⟩ := parseGroupGemmAST_groupGemm
  set pairs : List (Fin p.W × Fin p.W) :=
    ((List.finRange p.W).flatMap fun s =>
      (List.finRange p.W).map fun d => (s, d)).filter fun (s, d) => s != d
  set rels : List ScopeReliance :=
    pairs.map fun (s, d) =>
      ⟨gAddr d.val (s.val * p.shardLen),
        (actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release)),
        (actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .sys .acquire))⟩
  have hRel : quotedReliances? groupGemm p = some rels := by
    unfold quotedReliances?
    rw [hAST]
    exact list_mapM_option_eq_some_map _ _ (fun ⟨s, d⟩ => by
      simp only [Bind.bind, (hSync (actor s.val) s.val d.val).1,
        (hSync (actor d.val) d.val s.val).2, Option.bind_some, Pure.pure]) pairs
  have hSC : scopeConsistent .global rels = Bool.true := by
    unfold scopeConsistent
    rw [List.all_eq_true]
    intro r hr
    obtain ⟨⟨s, d⟩, _, rfl⟩ := List.mem_map.mp hr
    simp [Event.releaseOf?, Event.acquireOf?, Mode.Pairs, MemOrder.releases, MemOrder.acquires,
      Scope.covers, AccessKind.writes]
  exact ⟨rels, hRel, hSC, scopeConsistent_sound .global rels hSC⟩

/-- Exhaustive emission coverage across **every** symbolic `p : Params`, `w : CellWrites`,
actor `a`, `pc : PC`, and state `σ`: every `.emitGroup` transition of
`parametricLaunch p repairedCfg w` is a singleton whose `Event` is obtained directly by lowering
an extracted call from `Kernels.groupGemm` (`T.put_block` load/store lane, `T.st` `sys`/`release`,
or `T.wait_eq` `sys`/`acquire`). -/
theorem parametricLaunch_every_emission_from_quotation
    (p : Params) (w : CellWrites) (a : Agent) (pc : PC) (σ : DistState)
    (e : Emission) (es : List Emission) (k : List (Option MemCell) → PC)
    (hnext : ((parametricLaunch p repairedCfg w).program a).next pc σ = .emitGroup e es k) :
    es = [] ∧
    ((∃ (c : ExtractedCall) (x : Primitive.Args) (other : Event),
        c ∈ extractPutBlockCalls groupGemm ∧
        (lowerPutBlockCall c x = some (.lanes [[e.event, other]]) ∨
         lowerPutBlockCall c x = some (.lanes [[other, e.event]]))) ∨
     (∃ (c : ExtractedCall) (addr : Addr),
        c ∈ extractSyncCalls groupGemm ∧
        lowerSyncEvent c addr a = some e.event)) := by
  simp only [parametricLaunch] at hnext
  cases pc with
  | putLoad r d idx =>
    simp only [nextOf, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, rfl, _⟩ := hnext
    refine ⟨rfl, Or.inl ⟨(extractPutBlockCalls groupGemm)[0]'(by decide),
      { issuer := a, cells := [], src := [xAddr r idx],
        dst := [gAddr d (r * p.shardLen + idx)], word := xAddr r idx, value := 0 },
      .access .store (gAddr d (r * p.shardLen + idx)) .plain,
      List.getElem_mem _, Or.inl rfl⟩⟩
  | putStore r d idx val =>
    simp only [nextOf, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, rfl, _⟩ := hnext
    refine ⟨rfl, Or.inl ⟨(extractPutBlockCalls groupGemm)[0]'(by decide),
      { issuer := a, cells := [], src := [xAddr r idx],
        dst := [gAddr d (r * p.shardLen + idx)], word := xAddr r idx, value := 0 },
      .access .load (xAddr r idx) .plain,
      List.getElem_mem _, Or.inr rfl⟩⟩
  | releasePeer r q =>
    simp only [nextOf, repairedCfg, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, rfl, _⟩ := hnext
    exact ⟨rfl, Or.inr ⟨(extractSyncCalls groupGemm)[0]'(by decide), readyAddr q r,
      List.getElem_mem _, rfl⟩⟩
  | waitPeer r q =>
    simp only [nextOf, repairedCfg, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, rfl, _⟩ := hnext
    exact ⟨rfl, Or.inr ⟨(extractSyncCalls groupGemm)[1]'(by decide), readyAddr r q,
      List.getElem_mem _, rfl⟩⟩
  | multiply r =>
    simp [nextOf] at hnext

/-! ## 6. Headline Composed Theorems & Non-Vacuity Witnesses -/

/-- General `W`-rank theorem for TileScale D6 (`allgather_group_gemm`):
for **every** symbolic `p : Params` (arbitrary `W > 0`, `rows`, `K`, `N`, `E`, `topk`, `expertOf`),
**every** `w : CellWrites`, **every** symbolic `init : DistState` satisfying `FreshFlags p.W init`,
and every `bk > 0`, `quotedParametricLaunch? groupGemm p w` and `quotedReliances? groupGemm p`
equal `parametricLaunch p repairedCfg w` and satisfy `SoundLaunch`, `ImplementsAll` against signed
`MoeAGGroupGemm.expected` (`OutputPost`), `Completes`, `CanCompleteFromEveryPrefix`, and
`scopeConsistent .global`. For general `p`, only the communication and synchronization event
attributes come from `Kernels.groupGemm`; the routing (`p.expertOf`), compute (`multiplySeg p`),
addresses, and schedule come from `p` and `Parametric`, and the quoted routing body is not read
(the quoted routing body is linked only at the quoted 2-rank shape `fixture2Params`, for all
symbolic data, in `quoted_groupGemm_symbolic_correct`). -/
theorem quoted_parametric_d6_correct (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) (bk : Nat) (posBk : 0 < bk) :
    ∃ l rels,
      quotedParametricLaunch? groupGemm p w = some l ∧
      quotedReliances? groupGemm p = some rels ∧
      l = parametricLaunch p repairedCfg w ∧
      SoundLaunch l ∧
      ImplementsAll l init (OutputPost p init bk posBk) ∧
      Completes l init ∧
      CanCompleteFromEveryPrefix l init ∧
      scopeConsistent .global rels = Bool.true := by
  obtain ⟨rels, hRel, hSC, _⟩ := quotedReliances?_groupGemm_consistent p
  exact ⟨parametricLaunch p repairedCfg w, rels,
    quotedParametricLaunch?_eq_parametricLaunch p w, hRel, rfl,
    parametricLaunch_soundLaunch p repairedCfg w,
    parametricLaunch_implementsAll p w init hFresh bk posBk,
    parametricLaunch_completes p w init hFresh,
    parametricLaunch_canCompleteFromEveryPrefix p w init hFresh,
    hSC⟩

/-- Headline 2-rank fully AST-derived symbolic theorem for `Kernels.groupGemm`:
with ZERO external `Params` passed in, extracting BOTH `fixture2Params` (shapes and routing rule
`token = 1 - expert`) AND all comm/sync events directly from `Kernels.groupGemm` yields a launch
satisfying `SoundLaunch`, `ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`, and
`scopeConsistent .global` for **every** symbolic `w : CellWrites` and **every** symbolic
`init : DistState` with `FreshFlags 2 init`, AND its `multiplySeg` agrees cell-for-cell with
executing the literal extracted `T.Parallel(2)` AST from `Kernels.groupGemm` via `Exec.execStmt`. -/
theorem quoted_groupGemm_symbolic_correct (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags 2 init) (bk : Nat) (posBk : 0 < bk) :
    ∃ l rels,
      quotedGroupGemmParams? groupGemm = some fixture2Params ∧
      quotedGroupGemmLaunch? groupGemm w = some l ∧
      quotedReliances? groupGemm fixture2Params = some rels ∧
      l = parametricLaunch fixture2Params repairedCfg w ∧
      SoundLaunch l ∧
      ImplementsAll l init (OutputPost fixture2Params init bk posBk) ∧
      Completes l init ∧
      CanCompleteFromEveryPrefix l init ∧
      scopeConsistent .global rels = Bool.true ∧
      (∀ (r : Nat) (σ : DistState) (g00 g01 g10 g11 w00 w01 w10 w11 : ℝ),
        σ.cell (gAddr r 0) = MemCell.of .fp16 (some g00) →
        σ.cell (gAddr r 1) = MemCell.of .fp16 (some g01) →
        σ.cell (gAddr r 2) = MemCell.of .fp16 (some g10) →
        σ.cell (gAddr r 3) = MemCell.of .fp16 (some g11) →
        σ.cell (wAddr r 0) = MemCell.of .fp16 (some w00) →
        σ.cell (wAddr r 1) = MemCell.of .fp16 (some w01) →
        σ.cell (wAddr r 2) = MemCell.of .fp16 (some w10) →
        σ.cell (wAddr r 3) = MemCell.of .fp16 (some w11) →
        ∃ f' σ_seg,
          Exec.execStmt (routingExecCtx r) (realRoutingFrame r σ) groupGemmRoutingLoop = .ok f' ∧
          (multiplySeg fixture2Params r).run σ = some σ_seg ∧
          ∀ q : Addr, f'.memory.cell q = σ_seg.cell q) := by
  obtain ⟨l, rels, _, hRel, hl, hS, hI, hC, hCC, hSC⟩ :=
    quoted_parametric_d6_correct fixture2Params w init hFresh bk posBk
  exact ⟨l, rels, quotedGroupGemmParams?_eq_fixture2Params,
    hl ▸ quotedGroupGemmLaunch?_eq_fixture2Launch w,
    hRel, hl, hS, hI, hC, hCC, hSC,
    fun r σ g00 g01 g10 g11 w00 w01 w10 w11 hg00 hg01 hg10 hg11 hw00 hw01 hw10 hw11 =>
      groupGemm_routingLoop_exec_eq_multiplySeg r σ g00 g01 g10 g11 w00 w01 w10 w11
        hg00 hg01 hg10 hg11 hw00 hw01 hw10 hw11⟩

/-- Concrete gathered `int32` state on rank 0 for the `#288`/`#289` 2-rank fixture:
`G = [[1, 2], [3, 4]]`, `W = [[2, 1], [3, 2]]`. -/
def fixture2GatheredInt32 : DistState where
  numRanks := 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell p :=
    if p.space == .global 0 && p.region == "G" then
      MemCell.of .int ([1, 2, 3, 4].getD p.offset 0)
    else if p.space == .global 0 && p.region == "W" then
      MemCell.of .int ([2, 1, 3, 2].getD p.offset 0)
    else MemCell.of .int 0

/-- Concrete gathered exact-real state on rank 0 for the `#288`/`#289` 2-rank fixture. -/
noncomputable def fixture2GatheredReal : DistState where
  numRanks := 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell p :=
    if p.space == .global 0 && p.region == "G" then
      MemCell.of .fp16 (some (([1, 2, 3, 4] : List ℝ).getD p.offset 0))
    else if p.space == .global 0 && p.region == "W" then
      MemCell.of .fp16 (some (([2, 1, 3, 2] : List ℝ).getD p.offset 0))
    else MemCell.of .fp16 (some 0)

/-- Zero-binder non-vacuity witness 1 (`W = 2`, recovering `#288`/`#289`):
the launch extracted directly from `Kernels.groupGemm` admits a complete, race-free run producing
`[7, 10, 12, 19]` on `"Y"` and `1` on `"Ready"`, AND directly executing `groupGemmRoutingLoop`
through `Exec.execStmt` on `fixture2GatheredInt32` produces `Y[0] = 7, Y[1] = 10`. -/
theorem quoted_d6_witness_2rank :
    ∃ l rels cs f f_ast,
      quotedGroupGemmLaunch? groupGemm stdCells = some l ∧
      quotedReliances? groupGemm fixture2Params = some rels ∧
      scopeConsistent .global rels = Bool.true ∧
      Run l (l.initial fixture2Init) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      f.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 10) ∧
      f.mem.cell (yAddr 1 0) = MemCell.of .fp16 (some 12) ∧
      f.mem.cell (yAddr 1 1) = MemCell.of .fp16 (some 19) ∧
      Exec.execStmt (routingExecCtx 0) (int32RoutingFrame 0 fixture2GatheredInt32) groupGemmRoutingLoop =
        .ok f_ast ∧
      f_ast.memory.cell (yAddr 0 0) = MemCell.of .int 7 ∧
      f_ast.memory.cell (yAddr 0 1) = MemCell.of .int 10 := by
  obtain ⟨rels, hRel, hSC, _⟩ := quotedReliances?_groupGemm_consistent fixture2Params
  obtain ⟨cs, f, hrun, hdone, hdrf⟩ :=
    parametricLaunch_completes fixture2Params stdCells fixture2Init fixture2Init_fresh
  have ⟨hy00, hy01, hy10, hy11⟩ := witness_2rank_fixture.2.2.2 cs f hrun hdone
  obtain ⟨f_ast, hExec, ha0, ha1, _, _, _⟩ :=
    groupGemm_routingLoop_exec_int32 0 fixture2GatheredInt32 fixture2GatheredReal
      1 2 3 4 2 1 3 2
      (by simp [fixture2GatheredInt32, gAddr]) (by simp [fixture2GatheredInt32, gAddr])
      (by simp [fixture2GatheredInt32, gAddr]) (by simp [fixture2GatheredInt32, gAddr])
      (by simp [fixture2GatheredInt32, wAddr]) (by simp [fixture2GatheredInt32, wAddr])
      (by simp [fixture2GatheredInt32, wAddr]) (by simp [fixture2GatheredInt32, wAddr])
      ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
      ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
      ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
      ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
      (by simp [fixture2GatheredReal, gAddr]) (by simp [fixture2GatheredReal, gAddr])
      (by simp [fixture2GatheredReal, gAddr]) (by simp [fixture2GatheredReal, gAddr])
      (by simp [fixture2GatheredReal, wAddr]) (by simp [fixture2GatheredReal, wAddr])
      (by simp [fixture2GatheredReal, wAddr]) (by simp [fixture2GatheredReal, wAddr])
  exact ⟨parametricLaunch fixture2Params repairedCfg stdCells, rels, cs, f, f_ast,
    quotedGroupGemmLaunch?_eq_fixture2Launch stdCells, hRel, hSC, hrun, hdone, hdrf,
    hy00, hy01, hy10, hy11, hExec, ha0, ha1⟩

/-- Zero-binder non-vacuity witness 2 (`W = 3, rows = 1, K = 2, N = 2, E = 3`):
instantiates the hand-model 3-rank launch `parametricLaunch fixture3Params repairedCfg stdCells`
with communication and synchronization attributes taken from the quotation
(`quotedParametricLaunch? groupGemm fixture3Params stdCells`), recovering all 6 checked multi-rank
outputs `[8, 14, 28, 50, 39, 53]`. Because `Kernels.groupGemm` is hard-coded to 2 ranks
(`dst_pe = 1 - rank`), this is not the quoted kernel run at 3 ranks. -/
theorem quoted_d6_witness_3rank :
    ∃ l rels cs f,
      quotedParametricLaunch? groupGemm fixture3Params stdCells = some l ∧
      quotedReliances? groupGemm fixture3Params = some rels ∧
      scopeConsistent .global rels = Bool.true ∧
      Run l (l.initial fixture3Init) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      f.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 8) ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 14) ∧
      f.mem.cell (yAddr 1 4) = MemCell.of .fp16 (some 28) ∧
      f.mem.cell (yAddr 1 5) = MemCell.of .fp16 (some 50) ∧
      f.mem.cell (yAddr 2 2) = MemCell.of .fp16 (some 39) ∧
      f.mem.cell (yAddr 2 3) = MemCell.of .fp16 (some 53) := by
  obtain ⟨rels, hRel, hSC, _⟩ := quotedReliances?_groupGemm_consistent fixture3Params
  obtain ⟨cs, f, hrun, hdone, hdrf⟩ :=
    parametricLaunch_completes fixture3Params stdCells fixture3Init fixture3Init_fresh
  have ⟨h00, h01, h14, h15, h22, h23⟩ := witness_3rank_multiCol.2.2.2 cs f hrun hdone
  exact ⟨parametricLaunch fixture3Params repairedCfg stdCells, rels, cs, f,
    quotedParametricLaunch?_eq_parametricLaunch fixture3Params stdCells, hRel, hSC,
    hrun, hdone, hdrf, h00, h01, h14, h15, h22, h23⟩

/-! ## 7. AST-Level Negative Controls (4 Single-Change Mutations on `Kernels.groupGemm`) -/

/-- Map a statement transformer over the body of a `Program`'s primary procedure. -/
private def mapProgramBody (f : List Statement → List Statement) (prog : Program) : Program :=
  match prog with
  | ⟨m, ls, j, .factory fn ms pf ret⟩ => ⟨m, ls, j, .factory fn ms { pf with body := f pf.body } ret⟩
  | ⟨m, ls, j, .direct proc⟩ => ⟨m, ls, j, .direct { proc with body := f proc.body }⟩

private def swapRoutingStmt : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .assign (.variable `token) (.binary .sub (.integer 1) (.ident `expert)) =>
      .assign (.variable `token) (.ident `expert)
    | .branch cond yes no =>
      .branch cond (yes.map (swapRoutingStmt fuel)) (no.map (swapRoutingStmt fuel))
    | .loop bs it args body => .loop bs it args (body.map (swapRoutingStmt fuel))
    | .kernel g bs body => .kernel g bs (body.map (swapRoutingStmt fuel))
    | .role r body => .role r (body.map (swapRoutingStmt fuel))
    | .whileLoop cond body => .whileLoop cond (body.map (swapRoutingStmt fuel))
    | other => other

/-- Mutated `Kernels.groupGemm` AST with `token = 1 - expert` replaced by `token = expert`. -/
def groupGemmSwappedRouting : Program :=
  mapProgramBody (List.map (swapRoutingStmt 32)) groupGemm

/-- The `T.Parallel(2)` loop extracted from `groupGemmSwappedRouting`. -/
def groupGemmSwappedLoop : Statement :=
  (extractParallelLoops groupGemmSwappedRouting)[0]!

private theorem groupGemmSwappedRouting_noncoherent :
    groupGemmSwappedRouting.noncoherentLoadsAccepted = Bool.true := by
  decide +kernel

private theorem groupGemmSwappedLoop_loopForm :
    groupGemmSwappedLoop.loopForm =
      .ok ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩],
        [ .assign (.variable `token) (.ident `expert),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]⟩ :=
  rfl

/-- Negative control 1 (AST routing mutation `1 - expert → expert`):
mutating the quoted routing assignment inside `Kernels.groupGemm`'s AST changes
`quotedGroupGemmParams?` from `fixture2Params` to `fixture2SwappedParams`, changes
`quotedGroupGemmLaunch?` to `parametricLaunch fixture2SwappedParams repairedCfg stdCells`,
changes completed S4 output `Y[0, 0]` from `7` to `4`, AND changes direct `Exec.execStmt`
evaluation of the extracted `T.Parallel(2)` AST from `7` to `4`. -/
theorem neg_ast_swappedRouting :
    quotedGroupGemmParams? groupGemmSwappedRouting = some fixture2SwappedParams ∧
    (∃ l1 l2 cs1 f1 cs2 f2 f_ast,
      quotedGroupGemmLaunch? groupGemm stdCells = some l1 ∧
      quotedGroupGemmLaunch? groupGemmSwappedRouting stdCells = some l2 ∧
      Run l1 (l1.initial fixture2Init) cs1 f1 ∧ Complete f1 ∧
      Run l2 (l2.initial fixture2Init) cs2 f2 ∧ Complete f2 ∧
      f1.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
      f2.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 4) ∧
      f1.mem.cell (yAddr 0 0) ≠ f2.mem.cell (yAddr 0 0) ∧
      Exec.execStmt (routingExecCtx 0) (int32RoutingFrame 0 fixture2GatheredInt32) groupGemmSwappedLoop =
        .ok f_ast ∧
      f_ast.memory.cell (yAddr 0 0) = MemCell.of .int 4 ∧
      f_ast.memory.cell (yAddr 0 0) ≠ MemCell.of .int 7) := by
  have hnc := groupGemmSwappedRouting_noncoherent
  have hAST :
      ∃ putS putP cSt cW rl,
        parseGroupGemmAST? groupGemmSwappedRouting =
          some { putSelf := putS, putPeer := putP, stCall := cSt, waitCall := some cW, routingLoop := rl } ∧
        rl.extent = 2 ∧ rl.kTerms = 2 ∧ rl.rule = .identity ∧
        (∀ (a : Agent) (r d idx shard : Nat),
          let x : Primitive.Args :=
            { issuer := a, cells := [], src := [xAddr r idx], dst := [gAddr d (r * shard + idx)],
              word := xAddr r idx, value := 0 }
          lowerPutBlockCall putS x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]]) ∧
          lowerPutBlockCall putP x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]])) ∧
        (∀ (a : Agent) (r q : Nat),
          lowerSyncEvent cSt (readyAddr q r) a =
            some (.access .store (readyAddr q r) (.atomic .sys .release)) ∧
          lowerSyncEvent cW (readyAddr r q) a =
            some (.wait (.word (readyAddr r q)) .eq 1 (.atomic .sys .acquire))) := by
    refine ⟨(extractPutBlockCalls groupGemmSwappedRouting)[0]'(by decide),
            (extractPutBlockCalls groupGemmSwappedRouting)[1]'(by decide),
            (extractSyncCalls groupGemmSwappedRouting)[0]'(by decide),
            (extractSyncCalls groupGemmSwappedRouting)[1]'(by decide),
            (parseRoutingLoop? groupGemmSwappedLoop).get (by decide),
            ?_, rfl, rfl, rfl, fun _ _ _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ => ⟨rfl, rfl⟩⟩
    unfold parseGroupGemmAST?
    rw [hnc]
    rfl
  obtain ⟨putS, putP, cSt, cW, rl, hA, hExt, hKT, hRule, hPut, hSync⟩ := hAST
  have hParams : quotedGroupGemmParams? groupGemmSwappedRouting = some fixture2SwappedParams := by
    have hShapes :
        (extractTensorParams groupGemmSwappedRouting).map (fun (n, sh, _) => (n, shapeDims? sh)) =
          [ (`X,     some [2]),
            (`G,     some [2, 2]),
            (`Ready, some [2]),
            (`W,     some [2, 2]),
            (`Y,     some [2]) ] := rfl
    unfold quotedGroupGemmParams?
    rw [hA]
    dsimp only
    rw [hShapes, hExt, hKT, hRule]
    simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte]
    exact congrArg some (mk_params_eq_fixture2Swapped _ (fun _ => rfl) _)
  have hLaunch2 :
      quotedGroupGemmLaunch? groupGemmSwappedRouting stdCells =
        some (parametricLaunch fixture2SwappedParams repairedCfg stdCells) := by
    unfold quotedGroupGemmLaunch?
    rw [hParams]
    simp only [Bind.bind, Option.bind_some]
    unfold quotedParametricLaunch?
    rw [hA]
    dsimp only
    have hp0 := hPut (actor 0) 0 0 0 fixture2SwappedParams.shardLen
    have hs0 := (hSync (actor 0) 0 1).1
    have hw0 := (hSync (actor 0) 0 1).2
    have hprobeS : lowerPutBlockCall putS
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.1
    have hprobeP : lowerPutBlockCall putP
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.2
    simp only [hprobeS, hprobeP, hs0, hw0, Option.isSome_some, Bool.and_self, ↓reduceIte]
    congr 1
    unfold parametricLaunch
    congr 1
    funext a
    congr 1
    funext pc σ
    cases pc with
    | putLoad r d idx =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx fixture2SwappedParams.shardLen).1]; rfl
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx fixture2SwappedParams.shardLen).2]; rfl
    | putStore r d idx val =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx fixture2SwappedParams.shardLen).1]
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx fixture2SwappedParams.shardLen).2]
    | releasePeer r q =>
      dsimp only [nextOf, nextAfterRelease, repairedCfg]
      rw [(hSync a r q).1]; rfl
    | waitPeer r q =>
      dsimp only [nextOf, repairedCfg]
      rw [(hSync a r q).2]
    | multiply r => rfl
  obtain ⟨cs1, f1, cs2, f2, hr1, hc1, hr2, hc2, hy1, hy2, hne⟩ := neg_wrongExpert_mismatch
  have hPutY0G : ∀ (off : Nat) (v : MemCell),
      (fixture2GatheredInt32.putCell (yAddr 0 0) v).cell (gAddr 0 off) =
        fixture2GatheredInt32.cell (gAddr 0 off) :=
    fun off v => DistState.cell_putCell_ne _ (addr_ne_of_region_ne (by simp [gAddr, yAddr])) v
  have hPutY0W : ∀ (off : Nat) (v : MemCell),
      (fixture2GatheredInt32.putCell (yAddr 0 0) v).cell (wAddr 0 off) =
        fixture2GatheredInt32.cell (wAddr 0 off) :=
    fun off v => DistState.cell_putCell_ne _ (addr_ne_of_region_ne (by simp [wAddr, yAddr])) v
  let σs1 := fixture2GatheredInt32.putCell (yAddr 0 0) (MemCell.of .int 4)
  let σs2 := σs1.putCell (yAddr 0 1) (MemCell.of .int 17)
  have hTokS0 :
      Exec.execStmt (routingExecCtx 0)
        { int32RoutingFrame 0 fixture2GatheredInt32 with
          names := (`expert, .integer 0) :: (int32RoutingFrame 0 fixture2GatheredInt32).names
          fixed := `expert :: (int32RoutingFrame 0 fixture2GatheredInt32).fixed }
        (.assign (.variable `token) (.ident `expert)) =
      .ok { int32RoutingFrame 0 fixture2GatheredInt32 with
        names := (`token, .integer 0) :: (`expert, .integer 0) :: (int32RoutingFrame 0 fixture2GatheredInt32).names
        fixed := `expert :: (int32RoutingFrame 0 fixture2GatheredInt32).fixed } := by
    rw [Exec.execStmt_assign]; with_unfolding_all rfl
  have hTokS1 :
      Exec.execStmt (routingExecCtx 0)
        { int32RoutingFrame 0 σs1 with
          names := (`expert, .integer 1) :: (int32RoutingFrame 0 σs1).names
          fixed := `expert :: (int32RoutingFrame 0 σs1).fixed }
        (.assign (.variable `token) (.ident `expert)) =
      .ok { int32RoutingFrame 0 σs1 with
        names := (`token, .integer 1) :: (`expert, .integer 1) :: (int32RoutingFrame 0 σs1).names
        fixed := `expert :: (int32RoutingFrame 0 σs1).fixed } := by
    rw [Exec.execStmt_assign]; with_unfolding_all rfl
  have hBodyS0 := exec_int32_iter 0 fixture2GatheredInt32 0 0 (by decide) (by decide) 1 2 2 1
    (by simp [fixture2GatheredInt32, gAddr]) (by simp [fixture2GatheredInt32, gAddr])
    (by simp [fixture2GatheredInt32, wAddr]) (by simp [fixture2GatheredInt32, wAddr])
    ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
    ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
  have hBodyS1 := exec_int32_iter 0 σs1 1 1 (by decide) (by decide) 3 4 3 2
    (by dsimp only [σs1]; rw [hPutY0G]; simp [fixture2GatheredInt32, gAddr])
    (by dsimp only [σs1]; rw [hPutY0G]; simp [fixture2GatheredInt32, gAddr])
    (by dsimp only [σs1]; rw [hPutY0W]; simp [fixture2GatheredInt32, wAddr])
    (by dsimp only [σs1]; rw [hPutY0W]; simp [fixture2GatheredInt32, wAddr])
    ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
    ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
  simp only [Nat.cast_zero, Nat.cast_one] at hBodyS0 hBodyS1
  have hExecSwapped :
      Exec.execStmt (routingExecCtx 0) (int32RoutingFrame 0 fixture2GatheredInt32) groupGemmSwappedLoop =
        .ok { int32RoutingFrame 0 fixture2GatheredInt32 with memory := σs2 } := by
    rw [show groupGemmSwappedLoop =
      .loop [`expert] `T.Parallel [.pos (.integer 2)]
        [ .assign (.variable `token) (.ident `expert),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ] from rfl]
    rw [Exec.execStmt_loopForm]
    have hlf : (Statement.loop [`expert] `T.Parallel [.pos (.integer 2)]
        [ .assign (.variable `token) (.ident `expert),
          .assign (.index `Y [.atIndex (.ident `token)])
            (.binary .add
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
              (.binary .mul
                (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]).loopForm =
        .ok ⟨.parallel, [⟨`expert, .integer 0, .integer 2, .integer 1⟩],
          [ .assign (.variable `token) (.ident `expert),
            .assign (.index `Y [.atIndex (.ident `token)])
              (.binary .add
                (.binary .mul
                  (.index `G [.atIndex (.ident `token), .atIndex (.integer 0)])
                  (.index `W [.atIndex (.ident `expert), .atIndex (.integer 0)]))
                (.binary .mul
                  (.index `G [.atIndex (.ident `token), .atIndex (.integer 1)])
                  (.index `W [.atIndex (.ident `expert), .atIndex (.integer 1)]))) ]⟩ :=
      groupGemmSwappedLoop_loopForm
    rw [hlf]
    simp only [Bind.bind, Except.bind]
    rw [runLoop_parallel2 _ (int32RoutingFrame 0 fixture2GatheredInt32) rfl]
    simp only [Exec.iteration, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      Exec.execStmts_cons, Exec.execStmts_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hTokS0]
    dsimp only
    rw [hBodyS0]
    dsimp only
    have hFrame1 :
        { memory := fixture2GatheredInt32.putCell (yAddr 0 0) (MemCell.of TileDType.int (1 * 2 + 2 * 1)),
          names := (`expert, Expr.Scalar.integer 1) :: (int32RoutingFrame 0 fixture2GatheredInt32).names,
          fixed := `expert :: (int32RoutingFrame 0 fixture2GatheredInt32).fixed,
          floats := (int32RoutingFrame 0 fixture2GatheredInt32).floats } =
        { int32RoutingFrame 0 σs1 with
          names := (`expert, Expr.Scalar.integer 1) :: (int32RoutingFrame 0 σs1).names,
          fixed := `expert :: (int32RoutingFrame 0 σs1).fixed } := rfl
    rw [hFrame1, hTokS1]
    dsimp only
    rw [hBodyS1]
    rfl
  refine ⟨hParams, parametricLaunch fixture2Params repairedCfg stdCells,
    parametricLaunch fixture2SwappedParams repairedCfg stdCells,
    cs1, f1, cs2, f2, _,
    quotedGroupGemmLaunch?_eq_fixture2Launch stdCells, hLaunch2,
    hr1, hc1, hr2, hc2, hy1, hy2, hne, hExecSwapped, ?_, ?_⟩
  · rw [DistState.cell_putCell_ne _ (by simp [yAddr]) _, DistState.cell_putCell]
  · rw [DistState.cell_putCell_ne _ (by simp [yAddr]) _, DistState.cell_putCell]
    intro h; cases h

private def dropWaitStmt : Nat → Statement → List Statement
  | 0, s => [s]
  | fuel + 1, s =>
    match s with
    | .invoke `T.wait_eq _ => []
    | .branch cond yes no =>
      [.branch cond (yes.flatMap (dropWaitStmt fuel)) (no.flatMap (dropWaitStmt fuel))]
    | .loop bs it args body => [.loop bs it args (body.flatMap (dropWaitStmt fuel))]
    | .kernel g bs body => [.kernel g bs (body.flatMap (dropWaitStmt fuel))]
    | .role r body => [.role r (body.flatMap (dropWaitStmt fuel))]
    | .whileLoop cond body => [.whileLoop cond (body.flatMap (dropWaitStmt fuel))]
    | other => [other]

/-- Mutated `Kernels.groupGemm` AST with `T.wait_eq(...)` removed. -/
def groupGemmDroppedWait : Program :=
  mapProgramBody (List.flatMap (dropWaitStmt 32)) groupGemm

private theorem groupGemmDroppedWait_noncoherent :
    groupGemmDroppedWait.noncoherentLoadsAccepted = Bool.true := by
  decide +kernel

/-- Negative control 2 (AST wait omission): dropping `T.wait_eq` from `Kernels.groupGemm` causes
`quotedReliances?` to reject (`none`), lowers via `quotedParametricLaunch?` directly to
`parametricLaunch p { repairedCfg with dropWait := true } w` for ALL `p : Params`, fails `DRF`
and `Safe` for all `2 ≤ p.W`, `w`, `init`, AND admits a completed stale-output run (`Y[0, 1] = 0 ≠ 10`)
on `fixture2Init`. -/
theorem neg_ast_droppedWait (p : Params) (hW : 2 ≤ p.W) (w : CellWrites) (init : DistState) :
    quotedReliances? groupGemmDroppedWait p = none ∧
    (∃ l,
      quotedParametricLaunch? groupGemmDroppedWait p w = some l ∧
      l = parametricLaunch p { repairedCfg with dropWait := Bool.true } w ∧
      ¬ DRF l init ∧
      ¬ Safe l init) ∧
    (∃ l2 cs f,
      quotedGroupGemmLaunch? groupGemmDroppedWait stdCells = some l2 ∧
      Run l2 (l2.initial fixture2Init) cs f ∧
      Complete f ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 0) ∧
      f.mem.cell (yAddr 0 1) ≠ MemCell.of .fp16 (some 10)) := by
  have hnc := groupGemmDroppedWait_noncoherent
  have hAST :
      ∃ putS putP cSt rl,
        parseGroupGemmAST? groupGemmDroppedWait =
          some { putSelf := putS, putPeer := putP, stCall := cSt, waitCall := none, routingLoop := rl } ∧
        rl.extent = 2 ∧ rl.kTerms = 2 ∧ rl.rule = .flip 2 ∧
        (∀ (a : Agent) (r d idx shard : Nat),
          let x : Primitive.Args :=
            { issuer := a, cells := [], src := [xAddr r idx], dst := [gAddr d (r * shard + idx)],
              word := xAddr r idx, value := 0 }
          lowerPutBlockCall putS x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]]) ∧
          lowerPutBlockCall putP x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]])) ∧
        (∀ (a : Agent) (r q : Nat),
          lowerSyncEvent cSt (readyAddr q r) a =
            some (.access .store (readyAddr q r) (.atomic .sys .release))) := by
    refine ⟨(extractPutBlockCalls groupGemmDroppedWait)[0]'(by decide),
            (extractPutBlockCalls groupGemmDroppedWait)[1]'(by decide),
            (extractSyncCalls groupGemmDroppedWait)[0]'(by decide),
            (parseRoutingLoop? ((extractParallelLoops groupGemmDroppedWait)[0]!)).get (by decide),
            ?_, rfl, rfl, rfl, fun _ _ _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ => rfl⟩
    unfold parseGroupGemmAST?
    rw [hnc]
    rfl
  obtain ⟨putS, putP, cSt, rl, hA, hExt, hKT, hRule, hPut, hSync⟩ := hAST
  have hLaunch : ∀ (p' : Params) (w' : CellWrites),
      quotedParametricLaunch? groupGemmDroppedWait p' w' =
        some (parametricLaunch p' { repairedCfg with dropWait := Bool.true } w') := by
    intro p' w'
    unfold quotedParametricLaunch?
    rw [hA]
    dsimp only
    have hp0 := hPut (actor 0) 0 0 0 p'.shardLen
    have hs0 := hSync (actor 0) 0 1
    have hprobeS : lowerPutBlockCall putS
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.1
    have hprobeP : lowerPutBlockCall putP
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.2
    simp only [hprobeS, hprobeP, hs0, Option.isSome_some, Bool.and_self, ↓reduceIte]
    congr 1
    unfold parametricLaunch
    congr 1
    funext a
    congr 1
    funext pc σ
    cases pc with
    | putLoad r d idx =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p'.shardLen).1]; rfl
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p'.shardLen).2]; rfl
    | putStore r d idx val =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p'.shardLen).1]
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p'.shardLen).2]
    | releasePeer r q =>
      dsimp only [nextOf, nextAfterRelease, repairedCfg]
      rw [hSync a r q]; rfl
    | waitPeer r q =>
      rfl
    | multiply r =>
      rfl
  have hRelNone : quotedReliances? groupGemmDroppedWait p = none := by
    unfold quotedReliances?; rw [hA]
  have hNotDRF := neg_droppedWait_not_drf p hW w init
  have hParams2 : quotedGroupGemmParams? groupGemmDroppedWait = some fixture2Params := by
    have hShapes :
        (extractTensorParams groupGemmDroppedWait).map (fun (n, sh, _) => (n, shapeDims? sh)) =
          [ (`X,     some [2]),
            (`G,     some [2, 2]),
            (`Ready, some [2]),
            (`W,     some [2, 2]),
            (`Y,     some [2]) ] := rfl
    unfold quotedGroupGemmParams?
    rw [hA]
    dsimp only
    rw [hShapes, hExt, hKT, hRule]
    simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte]
    exact congrArg some (mk_params_eq_fixture2 _ (fun _ => rfl) _)
  obtain ⟨cs, f, hr, hc, hy0, hyne⟩ := neg_droppedWait_stale_output
  refine ⟨hRelNone,
    ⟨parametricLaunch p { repairedCfg with dropWait := Bool.true } w, hLaunch p w, rfl,
      hNotDRF, fun hSafe => hNotDRF hSafe.2.1⟩,
    ⟨parametricLaunch fixture2Params { repairedCfg with dropWait := Bool.true } stdCells, cs, f,
      ?_, hr, hc, hy0, hyne⟩⟩
  unfold quotedGroupGemmLaunch?
  rw [hParams2]
  exact hLaunch fixture2Params stdCells

private def rewriteKwStrArgs (key old new : String) (args : List Argument) : List Argument :=
  args.map fun
    | .keyword k (.string s) =>
      if k == Name.str Name.anonymous key && s == old then .keyword k (.string new)
      else .keyword k (.string s)
    | a => a

private def rewriteKwStrStmt (key old new : String) : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .invoke callee args => .invoke callee (rewriteKwStrArgs key old new args)
    | .branch cond yes no =>
      .branch cond (yes.map (rewriteKwStrStmt key old new fuel))
        (no.map (rewriteKwStrStmt key old new fuel))
    | .loop bs it args body => .loop bs it args (body.map (rewriteKwStrStmt key old new fuel))
    | .kernel g bs body => .kernel g bs (body.map (rewriteKwStrStmt key old new fuel))
    | .role r body => .role r (body.map (rewriteKwStrStmt key old new fuel))
    | .whileLoop cond body => .whileLoop cond (body.map (rewriteKwStrStmt key old new fuel))
    | other => other

/-- Mutated `Kernels.groupGemm` AST with `sem="release"` relaxed to `sem="relaxed"`. -/
def groupGemmRelaxedSignal : Program :=
  mapProgramBody (List.map (rewriteKwStrStmt "sem" "release" "relaxed" 32)) groupGemm

private theorem groupGemmRelaxedSignal_noncoherent :
    groupGemmRelaxedSignal.noncoherentLoadsAccepted = Bool.true := by
  decide +kernel

private theorem pair_01_mem_distinct_pairs (p : Params) (hW : 2 ≤ p.W) :
    (⟨0, by omega⟩, ⟨1, by omega⟩) ∈
      (((List.finRange p.W).flatMap fun s =>
        (List.finRange p.W).map fun d => (s, d)).filter fun (s, d) => s != d) := by
  rw [List.mem_filter]
  refine ⟨?_, by simp [bne]⟩
  rw [List.mem_flatMap]
  refine ⟨⟨0, by omega⟩, List.mem_finRange _, ?_⟩
  rw [List.mem_map]
  exact ⟨⟨1, by omega⟩, List.mem_finRange _, rfl⟩

/-- Negative control 3 (AST relaxed signal mutation `sem="release" → sem="relaxed"`):
relaxing `T.st` inside `Kernels.groupGemm`'s AST lowers directly via `quotedParametricLaunch?`
to `parametricLaunch p { repairedCfg with signalOrder := .relaxed } w`, fails static S5
`scopeConsistent .global rels = false`, and fails dynamic S4 `DRF` and `Safe` for all
`2 ≤ p.W`, `w`, and `init`. -/
theorem neg_ast_relaxedSignal (p : Params) (hW : 2 ≤ p.W) (w : CellWrites) (init : DistState) :
    ∃ l rels,
      quotedParametricLaunch? groupGemmRelaxedSignal p w = some l ∧
      quotedReliances? groupGemmRelaxedSignal p = some rels ∧
      l = parametricLaunch p { repairedCfg with signalOrder := .relaxed } w ∧
      scopeConsistent .global rels = Bool.false ∧
      ¬ DRF l init ∧
      ¬ Safe l init := by
  have hnc := groupGemmRelaxedSignal_noncoherent
  have hAST :
      ∃ putS putP cSt cW rl,
        parseGroupGemmAST? groupGemmRelaxedSignal =
          some { putSelf := putS, putPeer := putP, stCall := cSt, waitCall := some cW, routingLoop := rl } ∧
        (∀ (a : Agent) (r d idx shard : Nat),
          let x : Primitive.Args :=
            { issuer := a, cells := [], src := [xAddr r idx], dst := [gAddr d (r * shard + idx)],
              word := xAddr r idx, value := 0 }
          lowerPutBlockCall putS x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]]) ∧
          lowerPutBlockCall putP x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]])) ∧
        (∀ (a : Agent) (r q : Nat),
          lowerSyncEvent cSt (readyAddr q r) a =
            some (.access .store (readyAddr q r) (.atomic .sys .relaxed)) ∧
          lowerSyncEvent cW (readyAddr r q) a =
            some (.wait (.word (readyAddr r q)) .eq 1 (.atomic .sys .acquire))) := by
    refine ⟨(extractPutBlockCalls groupGemmRelaxedSignal)[0]'(by decide),
            (extractPutBlockCalls groupGemmRelaxedSignal)[1]'(by decide),
            (extractSyncCalls groupGemmRelaxedSignal)[0]'(by decide),
            (extractSyncCalls groupGemmRelaxedSignal)[1]'(by decide),
            (parseRoutingLoop? ((extractParallelLoops groupGemmRelaxedSignal)[0]!)).get (by decide),
            ?_, fun _ _ _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ => ⟨rfl, rfl⟩⟩
    unfold parseGroupGemmAST?
    rw [hnc]
    rfl
  obtain ⟨putS, putP, cSt, cW, rl, hA, hPut, hSync⟩ := hAST
  have hLaunch :
      quotedParametricLaunch? groupGemmRelaxedSignal p w =
        some (parametricLaunch p { repairedCfg with signalOrder := .relaxed } w) := by
    unfold quotedParametricLaunch?
    rw [hA]
    dsimp only
    have hp0 := hPut (actor 0) 0 0 0 p.shardLen
    have hs0 := (hSync (actor 0) 0 1).1
    have hw0 := (hSync (actor 0) 0 1).2
    have hprobeS : lowerPutBlockCall putS
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.1
    have hprobeP : lowerPutBlockCall putP
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.2
    simp only [hprobeS, hprobeP, hs0, hw0, Option.isSome_some, Bool.and_self, ↓reduceIte]
    congr 1
    unfold parametricLaunch
    congr 1
    funext a
    congr 1
    funext pc σ
    cases pc with
    | putLoad r d idx =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p.shardLen).1]; rfl
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p.shardLen).2]; rfl
    | putStore r d idx val =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p.shardLen).1]
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p.shardLen).2]
    | releasePeer r q =>
      dsimp only [nextOf, nextAfterRelease, repairedCfg]
      rw [(hSync a r q).1]; rfl
    | waitPeer r q =>
      dsimp only [nextOf, repairedCfg]
      rw [(hSync a r q).2]
    | multiply r => rfl
  set pairs : List (Fin p.W × Fin p.W) :=
    ((List.finRange p.W).flatMap fun s =>
      (List.finRange p.W).map fun d => (s, d)).filter fun (s, d) => s != d
  set rels : List ScopeReliance :=
    pairs.map fun (s, d) =>
      ⟨gAddr d.val (s.val * p.shardLen),
        (actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .relaxed)),
        (actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .sys .acquire))⟩
  have hRel : quotedReliances? groupGemmRelaxedSignal p = some rels := by
    unfold quotedReliances?
    rw [hA]
    exact list_mapM_option_eq_some_map _ _ (fun ⟨s, d⟩ => by
      simp only [Bind.bind, (hSync (actor s.val) s.val d.val).1,
        (hSync (actor d.val) d.val s.val).2, Option.bind_some, Pure.pure]) pairs
  have hSCFalse : scopeConsistent .global rels = Bool.false := by
    by_contra hne
    have htrue : scopeConsistent .global rels = Bool.true := by
      cases h : scopeConsistent .global rels <;> simp_all
    have hMem01 :
        ⟨gAddr 1 (0 * p.shardLen),
          (actor 0, .access .store (readyAddr 1 0) (.atomic .sys .relaxed)),
          (actor 1, .wait (.word (readyAddr 1 0)) .eq 1 (.atomic .sys .acquire))⟩ ∈ rels :=
      List.mem_map.mpr ⟨(⟨0, by omega⟩, ⟨1, by omega⟩), pair_01_mem_distinct_pairs p hW, rfl⟩
    have hSyncEdge := scopeConsistent_sound .global rels htrue _ hMem01
    rcases hSyncEdge with ⟨_, _, m', hrel, _, hPairs⟩
    simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq,
      Prod.mk.injEq] at hrel
    obtain ⟨_, rfl⟩ := hrel
    cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hPairs
  have hNotDRF := neg_relaxedSignal_not_drf p hW w init
  exact ⟨parametricLaunch p { repairedCfg with signalOrder := .relaxed } w, rels,
    hLaunch, hRel, rfl, hSCFalse, hNotDRF, fun hSafe => hNotDRF hSafe.2.1⟩

/-- Mutated `Kernels.groupGemm` AST with `scope="sys"` downgraded to `scope="gpu"`. -/
def groupGemmGpuScope : Program :=
  mapProgramBody (List.map (rewriteKwStrStmt "scope" "sys" "gpu" 32)) groupGemm

private theorem groupGemmGpuScope_noncoherent :
    groupGemmGpuScope.noncoherentLoadsAccepted = Bool.true := by
  decide +kernel

/-- Negative control 4 (AST scope downgrade `scope="sys" → scope="gpu"`):
downgrading `scope="sys"` to `scope="gpu"` inside `Kernels.groupGemm`'s AST lowers directly via
`quotedParametricLaunch?` to `parametricLaunch p { repairedCfg with flagScope := .gpu } w`,
fails static S5 `scopeConsistent .global rels = false` for all `2 ≤ p.W`, and admits no cross-rank
`SyncEdge` between any distinct ranks `s ≠ d`. -/
theorem neg_ast_gpuScope (p : Params) (hW : 2 ≤ p.W) (w : CellWrites) :
    ∃ l rels,
      quotedParametricLaunch? groupGemmGpuScope p w = some l ∧
      quotedReliances? groupGemmGpuScope p = some rels ∧
      l = parametricLaunch p { repairedCfg with flagScope := .gpu } w ∧
      scopeConsistent .global rels = Bool.false ∧
      (∀ (s d : Fin p.W), s ≠ d →
        ¬ SyncEdge .global (gAddr d.val (s.val * p.shardLen))
          (actor s.val, .access .store (readyAddr d.val s.val) (.atomic .gpu .release))
          (actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .gpu .acquire))) := by
  have hnc := groupGemmGpuScope_noncoherent
  have hAST :
      ∃ putS putP cSt cW rl,
        parseGroupGemmAST? groupGemmGpuScope =
          some { putSelf := putS, putPeer := putP, stCall := cSt, waitCall := some cW, routingLoop := rl } ∧
        (∀ (a : Agent) (r d idx shard : Nat),
          let x : Primitive.Args :=
            { issuer := a, cells := [], src := [xAddr r idx], dst := [gAddr d (r * shard + idx)],
              word := xAddr r idx, value := 0 }
          lowerPutBlockCall putS x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]]) ∧
          lowerPutBlockCall putP x =
            some (.lanes [[.access .load (xAddr r idx) .plain,
                           .access .store (gAddr d (r * shard + idx)) .plain]])) ∧
        (∀ (a : Agent) (r q : Nat),
          lowerSyncEvent cSt (readyAddr q r) a =
            some (.access .store (readyAddr q r) (.atomic .gpu .release)) ∧
          lowerSyncEvent cW (readyAddr r q) a =
            some (.wait (.word (readyAddr r q)) .eq 1 (.atomic .gpu .acquire))) := by
    refine ⟨(extractPutBlockCalls groupGemmGpuScope)[0]'(by decide),
            (extractPutBlockCalls groupGemmGpuScope)[1]'(by decide),
            (extractSyncCalls groupGemmGpuScope)[0]'(by decide),
            (extractSyncCalls groupGemmGpuScope)[1]'(by decide),
            (parseRoutingLoop? ((extractParallelLoops groupGemmGpuScope)[0]!)).get (by decide),
            ?_, fun _ _ _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ => ⟨rfl, rfl⟩⟩
    unfold parseGroupGemmAST?
    rw [hnc]
    rfl
  obtain ⟨putS, putP, cSt, cW, rl, hA, hPut, hSync⟩ := hAST
  have hLaunch :
      quotedParametricLaunch? groupGemmGpuScope p w =
        some (parametricLaunch p { repairedCfg with flagScope := .gpu } w) := by
    unfold quotedParametricLaunch?
    rw [hA]
    dsimp only
    have hp0 := hPut (actor 0) 0 0 0 p.shardLen
    have hs0 := (hSync (actor 0) 0 1).1
    have hw0 := (hSync (actor 0) 0 1).2
    have hprobeS : lowerPutBlockCall putS
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.1
    have hprobeP : lowerPutBlockCall putP
        { issuer := actor 0, cells := [], src := [xAddr 0 0], dst := [gAddr 0 0],
          word := xAddr 0 0, value := 0 } =
        some (.lanes [[.access .load (xAddr 0 0) .plain, .access .store (gAddr 0 0) .plain]]) := by
      simpa using hp0.2
    simp only [hprobeS, hprobeP, hs0, hw0, Option.isSome_some, Bool.and_self, ↓reduceIte]
    congr 1
    unfold parametricLaunch
    congr 1
    funext a
    congr 1
    funext pc σ
    cases pc with
    | putLoad r d idx =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p.shardLen).1]; rfl
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p.shardLen).2]; rfl
    | putStore r d idx val =>
      dsimp only [nextOf]
      by_cases hdr : d = r
      · simp only [hdr, beq_self_eq_true, ↓reduceIte, (hPut a r r idx p.shardLen).1]
      · simp only [beq_iff_eq, hdr, ↓reduceIte, (hPut a r d idx p.shardLen).2]
    | releasePeer r q =>
      dsimp only [nextOf, nextAfterRelease, repairedCfg]
      rw [(hSync a r q).1]; rfl
    | waitPeer r q =>
      dsimp only [nextOf, repairedCfg]
      rw [(hSync a r q).2]
    | multiply r => rfl
  set pairs : List (Fin p.W × Fin p.W) :=
    ((List.finRange p.W).flatMap fun s =>
      (List.finRange p.W).map fun d => (s, d)).filter fun (s, d) => s != d
  set rels : List ScopeReliance :=
    pairs.map fun (s, d) =>
      ⟨gAddr d.val (s.val * p.shardLen),
        (actor s.val, .access .store (readyAddr d.val s.val) (.atomic .gpu .release)),
        (actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .gpu .acquire))⟩
  have hRel : quotedReliances? groupGemmGpuScope p = some rels := by
    unfold quotedReliances?
    rw [hA]
    exact list_mapM_option_eq_some_map _ _ (fun ⟨s, d⟩ => by
      simp only [Bind.bind, (hSync (actor s.val) s.val d.val).1,
        (hSync (actor d.val) d.val s.val).2, Option.bind_some, Pure.pure]) pairs
  have hNoSync : ∀ (s d : Fin p.W), s ≠ d →
      ¬ SyncEdge .global (gAddr d.val (s.val * p.shardLen))
        (actor s.val, .access .store (readyAddr d.val s.val) (.atomic .gpu .release))
        (actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .gpu .acquire)) := by
    intro s d hne ⟨_, _, _, hrel, hacq, hPairs⟩
    simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq,
      Prod.mk.injEq] at hrel
    simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at hacq
    obtain ⟨_, rfl⟩ := hrel
    obtain ⟨_, rfl⟩ := hacq
    simp only [Mode.Pairs, Scope.covers, actor, Agent.rankOf] at hPairs
    exact hne (Fin.ext hPairs.2.2.1)
  have hSCFalse : scopeConsistent .global rels = Bool.false := by
    by_contra hne
    have htrue : scopeConsistent .global rels = Bool.true := by
      cases h : scopeConsistent .global rels <;> simp_all
    have hMem01 :
        ⟨gAddr 1 (0 * p.shardLen),
          (actor 0, .access .store (readyAddr 1 0) (.atomic .gpu .release)),
          (actor 1, .wait (.word (readyAddr 1 0)) .eq 1 (.atomic .gpu .acquire))⟩ ∈ rels :=
      List.mem_map.mpr ⟨(⟨0, by omega⟩, ⟨1, by omega⟩), pair_01_mem_distinct_pairs p hW, rfl⟩
    exact hNoSync ⟨0, by omega⟩ ⟨1, by omega⟩ (by intro h; simp at h)
      (scopeConsistent_sound .global rels htrue _ hMem01)
  exact ⟨parametricLaunch p { repairedCfg with flagScope := .gpu } w, rels,
    hLaunch, hRel, rfl, hSCFalse, hNoSync⟩

/-! ## 8. Axiom and Trust-Assumption Audits -/

#axiomsClean groupGemm_mode_and_noncoherent
#axiomsClean groupGemm_extracted_calls
#axiomsClean groupGemm_extracted_dstPe
#axiomsClean groupGemm_extracted_routing_loop
#axiomsClean groupGemm_rankQuery_lowers_empty
#axiomsClean groupGemm_barriers_lower_via_tilelangSync
#axiomsClean groupGemm_putBlocks_match_parametricNext
#axiomsClean groupGemm_syncCalls_match_parametricNext
#axiomsClean groupGemmInt32Regions_eq
#axiomsClean groupGemm_routingLoop_exec_int32
#axiomsClean groupGemm_routingLoop_exec_eq_multiplySeg
#axiomsClean quotedGroupGemmParams?_eq_fixture2Params
#axiomsClean quotedParametricLaunch?_eq_parametricLaunch
#axiomsClean quotedGroupGemmLaunch?_eq_fixture2Launch
#axiomsClean quotedReliances?_groupGemm_consistent
#axiomsClean parametricLaunch_every_emission_from_quotation
#axiomsClean quoted_parametric_d6_correct
#axiomsClean quoted_groupGemm_symbolic_correct
#axiomsClean quoted_d6_witness_2rank
#axiomsClean quoted_d6_witness_3rank
#axiomsClean neg_ast_swappedRouting
#axiomsClean neg_ast_droppedWait
#axiomsClean neg_ast_relaxedSignal
#axiomsClean neg_ast_gpuScope

/--
info: Trust assumptions used by groupGemm_barriers_lower_via_tilelangSync:
  none
-/
#guard_msgs in
#print_trust_assumptions groupGemm_barriers_lower_via_tilelangSync

/--
info: Trust assumptions used by groupGemm_routingLoop_exec_int32:
  none
-/
#guard_msgs in
#print_trust_assumptions groupGemm_routingLoop_exec_int32

/--
info: Trust assumptions used by groupGemm_routingLoop_exec_eq_multiplySeg:
  none
-/
#guard_msgs in
#print_trust_assumptions groupGemm_routingLoop_exec_eq_multiplySeg

/--
info: Trust assumptions used by quotedParametricLaunch?_eq_parametricLaunch:
  none
-/
#guard_msgs in
#print_trust_assumptions quotedParametricLaunch?_eq_parametricLaunch

/--
info: Trust assumptions used by quotedGroupGemmLaunch?_eq_fixture2Launch:
  none
-/
#guard_msgs in
#print_trust_assumptions quotedGroupGemmLaunch?_eq_fixture2Launch

/--
info: Trust assumptions used by parametricLaunch_every_emission_from_quotation:
  none
-/
#guard_msgs in
#print_trust_assumptions parametricLaunch_every_emission_from_quotation

/--
info: Trust assumptions used by quoted_parametric_d6_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_parametric_d6_correct

/--
info: Trust assumptions used by quoted_groupGemm_symbolic_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_groupGemm_symbolic_correct

/--
info: Trust assumptions used by quoted_d6_witness_2rank:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_d6_witness_2rank

/--
info: Trust assumptions used by quoted_d6_witness_3rank:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_d6_witness_3rank

/--
info: Trust assumptions used by neg_ast_swappedRouting:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_ast_swappedRouting

/--
info: Trust assumptions used by neg_ast_droppedWait:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_ast_droppedWait

/--
info: Trust assumptions used by neg_ast_relaxedSignal:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_ast_relaxedSignal

/--
info: Trust assumptions used by neg_ast_gpuScope:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_ast_gpuScope

end
end VeriTile.Bench.TileScale.GroupGemm.Parametric.QuotationLink
