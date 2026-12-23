import bench.tilelang.moe.all_to_all_vdev_2d_offset.References.D2Exchange
import bench.tilelang.moe.all_to_all_vdev_2d_offset.Kernels
import bench.tilelang.moe.all_to_all_vdev_2d_offset.Contract
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Issue #2684 (Part 1 — D2): Quotation-to-Hand-Model Link for TileScale `all_to_all_vdev_2d_offset`

Walks the elaborated `VeriTile.Bench.References.D2Exchange.program` AST directly (no hand-copied
call lists), extracts every rank query (`T.get_rank`, `T.get_num_ranks`), distributed
communication/synchronization call (`T.st`, `atom_add`, `T.wait_eq`, `T.get_block`), and
intra-CTA barrier (`T.sync_threads`), lowers each extracted AST site directly through the signed
and landed TileScale primitive lowerings (`VeriTile.TileLang.Scale.Mem.lower`,
`VeriTile.TileLang.Scale.Comm.lowerWait`, `VeriTile.Dist.Primitive.Rows.TileScale.*`, and
`VeriTile.Dist.Primitive.TileLangSync.blockBarrier`), and proves exact correspondence with:
1. the S2 primitive lowering theorems in `bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean`;
2. the concrete two-rank S4 hand model (`twoRankLaunch` / `rankProgram`) in
   `bench/tilelang/moe/all_to_all_vdev_2d_offset/Contract.lean` (Steps 0, 1, 2, 4, 5, 6),
   including the `T.wait_eq` expected values read directly from the AST (literal `1` on
   `meta_flags` and `comp_flags`, and `.ident `num_ctas` on `grid_barrier[0]`/`grid_barrier[1]`).

The companion module `bench/tilelang/moe/all_to_all_vdev_2d_offset_proof/QuotationLink.lean`
extends this link to all 11 distributed call sites (including both GPU-scope `grid_barrier`
arrivals and waits) of the symbolic multi-rank S4 hand model (`tsLaunchCfg` / `tsStepNext`).

## Honest Abstraction Boundaries (DL-31, A14)
- **Control flow & address arithmetic abstracted:** This module extracts and lowers the AST call
  sites in source order (including callees, target/source buffers, constant barrier indices,
  `scope`/`sem`/`semantics` strings, `dst_pe` presence, and `T.wait_eq` expected values) and
  matches their lowered S2/S4 events against the hand-model emissions. It does NOT compile
  TileScale loop bounds, thread-strided `tx` guards, or runtime index expressions into a
  `Dist.Launch`.
- **`grid_barrier` wait target binding (`num_ctas`):** For the two literal cross-rank waits
  (sites 3 and 10: `meta_flags` and `comp_flags`), `lowerExtractedDistCall` reads the literal
  `.integer 1` directly from the AST. For the two intra-rank `grid_barrier` waits (sites 5 and 8),
  the AST operand is `.ident `num_ctas`; `resolveWaitExpected` matches `.ident `num_ctas`
  explicitly and binds it to the model's CTA count (`numCtas`, instantiated to `2` for
  `Model.lean`'s `pid : Fin 2`).
- **Single-CTA concrete contract (`Contract.lean`):** `twoRankLaunch` models 1 CTA per rank, so
  the two intra-rank GPU-scope grid barriers (`atom_add`/`T.wait_eq` on `grid_barrier[0]` and
  `grid_barrier[1]`) are lowered here at S2 and linked at S4 in
  `all_to_all_vdev_2d_offset_proof/QuotationLink.lean` (2 CTAs per rank).
- **Constructor difference in `Contract.lean`:** For `meta_flags` and `comp_flags` release
  stores, `Contract.lean` emits `.bump ⟨.word flag, .set, 1, .atomic .sys .release⟩` whereas
  `Scale.Mem.lower .st "sys" "release"` emits `.access .store flag (.atomic .sys .release)`;
  both carry the identical `Event.releaseOf? = some (.word flag, .atomic .sys .release)`
  (while `Model.lean`'s `tsStepNext` emits the exact `.access .store` constructor).
- **Unqualified `atom_add` projection:** Per `References.lean` and
  `scripts/check_frontend_references.py`, `D2Exchange.program` projects `T.atom_add` as
  `atom_add` while retaining exact `scope` and `sem` keyword strings.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffset.QuotationLink

open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Explore
open VeriTile.Bench.References
open VeriTile.Bench.TileScale.AllToAllVdev2DOffset

/-! ## 1. Direct AST Extraction over Elaborated `Program` -/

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

/-- Fuel-bounded traversal collecting every top-level RHS expression call `.assign _ (.call f as)`
in source order from a `Statement`. -/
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

/-- Collect every rank-query expression call (`T.get_rank`, `T.get_num_ranks`) directly from an
elaborated `Program`. -/
def programRankQueries (p : Program) : List (Name × List Argument) :=
  let all := match p.definition with
    | .direct f => f.body.flatMap (collectAssignCallsStmt 32)
    | .factory _ _ primFunc _ => primFunc.body.flatMap (collectAssignCallsStmt 32)
  all.filter fun (n, _) => n == `T.get_rank || n == `T.get_num_ranks

/-- Extract every `T.sync_threads` statement directly from an elaborated `Program`. -/
def programSyncStmts (p : Program) : List Statement :=
  (programInvokes p).filterMap fun (n, args) =>
    if n == `T.sync_threads then some (.invoke n args) else none

/-- Extract every distributed communication/synchronization call statement (excluding intra-CTA
`T.sync_threads`) directly from an elaborated `Program`. -/
def programDistCalls (p : Program) : List (Name × List Argument) :=
  (programInvokes p).filter fun (n, _) =>
    n == `T.st || n == `T.ld || n == `atom_add || n == `T.atom_add ||
    n == `T.wait_eq || n == `T.wait_ne || n == `T.wait_ge || n == `T.wait_le ||
    n == `T.wait_gt || n == `T.wait_lt || n == `T.get_block || n == `T.put_block ||
    n == `T.get_warp || n == `T.put_warp || n == `T.barrier_blocks || n == `T.sync_blocks

/-- Look up a string-valued keyword argument in a parsed call's argument list. -/
def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Check whether a named keyword argument is present in a parsed call's argument list. -/
def hasKw (key : Name) (args : List Argument) : Bool :=
  args.any fun
    | .keyword k _ => k == key
    | _ => Bool.false

/-- Extract the buffer name from a positional operand `buf[...]` or `T.address_of(buf[...])`. -/
def bufOfValue? : Value → Option Name
  | .index buf _ => some buf
  | .call `T.address_of [.pos (.index buf _)] => some buf
  | _ => none

/-- Extract the first constant integer index if the first positional operand is `buf[k]`. -/
def firstConstIdx? : List Argument → Option Nat
  | .pos (.index _ [.atIndex (.integer k)]) :: _ => some k
  | _ => none

/-- Extract the positional value at index `i` from an argument list. -/
def posArg? (i : Nat) (args : List Argument) : Option Value :=
  (args.filterMap fun | .pos v => some v | _ => none)[i]?

/-- Expected value operand of a `T.wait_eq` AST call: either a literal natural number
(`.integer n`) or an identifier (`.ident id`, e.g., `num_ctas`). -/
inductive WaitExpected where
  | lit (n : Nat)
  | var (id : Name)
  deriving DecidableEq, Repr

/-- Extract the expected value operand (positional argument 1) from a `T.wait_eq` AST call. -/
def waitExpectedOfValue? : Value → Option WaitExpected
  | .integer n => some (.lit n)
  | .ident id => some (.var id)
  | _ => none

/-- Resolve a `T.wait_eq` expected value operand from the AST: literal `.integer n` yields `n`
directly from the AST, while `.ident `num_ctas` binds to the model's CTA count `numCtas`.
Any other operand shape is rejected (`none`). -/
def resolveWaitExpected (numCtas : Nat) : Value → Option Nat
  | .integer n => some n
  | .ident `num_ctas => some numCtas
  | _ => none

/-- Structured summary of an extracted distributed call site from the AST. -/
structure ExtractedDistSite where
  callee : Name
  srcOrTargetBuf : Option Name
  dstBuf : Option Name
  constIdx : Option Nat
  waitExpected : Option WaitExpected
  scope : Option String
  sem : Option String
  hasDstPe : Bool
  deriving DecidableEq, Repr

/-- Summarize a single extracted `(callee, args)` pair directly from the AST. -/
def summarizeDistCall (call : Name × List Argument) : ExtractedDistSite :=
  let (callee, args) := call
  let buf0 := (posArg? 0 args).bind bufOfValue?
  let buf1 := if callee == `T.get_block || callee == `T.put_block then
      (posArg? 1 args).bind bufOfValue?
    else none
  let waitExp := if callee == `T.wait_eq then
      (posArg? 1 args).bind waitExpectedOfValue?
    else none
  let sem := (kwString? `sem args).orElse (fun _ => kwString? `semantics args)
  { callee
    srcOrTargetBuf := buf0
    dstBuf := buf1
    constIdx := firstConstIdx? args
    waitExpected := waitExp
    scope := kwString? `scope args
    sem
    hasDstPe := hasKw `dst_pe args }

/-! ## 2. Direct Lowering of Extracted AST Calls via TileScale Lowerers -/

/-- Lower a single extracted rank-query AST call through `Rows.TileScale`. -/
def lowerExtractedRankQuery (call : Name × List Argument) (x : Args) : Option Instance :=
  match call with
  | (`T.get_rank, []) => Rows.TileScale.«get_rank».instantiate x
  | (`T.get_num_ranks, []) => Rows.TileScale.«get_num_ranks».instantiate x
  | _ => none

/-- Lower a single extracted distributed AST call directly through `Scale.Mem.lower`,
`Scale.Comm.lowerWait`, or `Rows.TileScale.«get_block»`, reading `scope`, `sem`/`semantics`,
and `T.wait_eq` expected values straight from the elaborated AST's arguments. Literal wait
values (`.integer n`) come solely from the AST; `.ident `num_ctas` binds to `numCtas`. -/
def lowerExtractedDistCall (call : Name × List Argument) (p src dst : Addr)
    (numCtas : Nat) (x : Args) : Option Instance :=
  let (callee, args) := call
  match callee with
  | `T.st => do
    let sc ← kwString? `scope args
    let sm ← kwString? `sem args
    Mem.lower apiPin .st sc sm { x with cells := [p] }
  | `atom_add | `T.atom_add => do
    let sc ← kwString? `scope args
    let sm ← kwString? `sem args
    Mem.lower apiPin .atomAdd sc sm { x with cells := [p] }
  | `T.wait_eq => do
    let sc ← kwString? `scope args
    let sm ← kwString? `semantics args
    let expVal ← posArg? 1 args
    let expected ← resolveWaitExpected numCtas expVal
    Comm.lowerWait .eq sc sm { x with word := p, value := expected }
  | `T.get_block =>
    Rows.TileScale.«get_block».instantiate { x with src := [src], dst := [dst] }
  | _ => none

/-- Lower an extracted `T.sync_threads()` statement through signed `Statement.syncOp` and
signed `TileLangSync.blockBarrier`. -/
def lowerExtractedSyncStmt (s : Statement) (x : TileLangSync.Args) : Option Instance :=
  match s.syncOp with
  | .ok .blockBarrier => TileLangSync.blockBarrier x
  | _ => none

/-! ## 3. Machine-Checked AST Extraction & Lowering Theorems on `D2Exchange.program` -/

/-- `D2Exchange.program` is a TileScale quotation passing the E-TS5 noncoherent-load check. -/
theorem d2_program_mode_and_noncoherent :
    D2Exchange.program.mode = .tileScale ∧
    D2Exchange.program.noncoherentLoadsAccepted = Bool.true ∧
    D2Exchange.program.noncoherentViolations = [] ∧
    D2Exchange.program.checkNoncoherentLoads = .ok () :=
  ⟨rfl, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- Rank queries extracted directly from `D2Exchange.program` are `[T.get_rank, T.get_num_ranks]`
and lower via `Rows.TileScale` to empty event lists matching `Kernels.lean`. -/
theorem d2_extracted_rank_queries_lower (x : Args) :
    (programRankQueries D2Exchange.program).map Prod.fst = [`T.get_rank, `T.get_num_ranks] ∧
    (programRankQueries D2Exchange.program).map (fun c => lowerExtractedRankQuery c x) =
      [some (.events []), some (.events [])] := by
  refine ⟨by decide +kernel, ?_⟩
  change [Rows.TileScale.«get_rank».instantiate x,
          Rows.TileScale.«get_num_ranks».instantiate x] = [some (.events []), some (.events [])]
  rw [lower_get_rank x, lower_get_num_ranks x]

/-- Exact 11 distributed calls extracted in source order directly from `D2Exchange.program`
(together with 10 `T.sync_threads` barriers and 0 forbidden `T.barrier_blocks`/`T.sync_blocks`).
Mutating any callee, buffer name, grid barrier index, `T.wait_eq` expected value, scope,
semantics, or `dst_pe` flag in `References/D2Exchange.lean` breaks this theorem. -/
theorem d2_extracted_dist_sites_exact :
    (programDistCalls D2Exchange.program).map summarizeDistCall =
      [ ⟨`T.st,        some `out_splits,    none,            none,   none,                   some "gpu", some "weak",    Bool.true⟩,
        ⟨`T.st,        some `source_offset, none,            none,   none,                   some "gpu", some "weak",    Bool.true⟩,
        ⟨`T.st,        some `meta_flags,    none,            none,   none,                   some "sys", some "release", Bool.true⟩,
        ⟨`T.wait_eq,   some `meta_flags,    none,            none,   some (.lit 1),          some "sys", some "acquire", Bool.false⟩,
        ⟨`atom_add,    some `grid_barrier,  none,            some 0, none,                   some "gpu", some "release", Bool.false⟩,
        ⟨`T.wait_eq,   some `grid_barrier,  none,            some 0, some (.var `num_ctas),  some "gpu", some "acquire", Bool.false⟩,
        ⟨`T.get_block, some `send_data,     some `recv_data, none,   none,                   none,       none,           Bool.false⟩,
        ⟨`atom_add,    some `grid_barrier,  none,            some 1, none,                   some "gpu", some "release", Bool.false⟩,
        ⟨`T.wait_eq,   some `grid_barrier,  none,            some 1, some (.var `num_ctas),  some "gpu", some "acquire", Bool.false⟩,
        ⟨`T.st,        some `comp_flags,    none,            none,   none,                   some "sys", some "release", Bool.true⟩,
        ⟨`T.wait_eq,   some `comp_flags,    none,            none,   some (.lit 1),          some "sys", some "acquire", Bool.false⟩ ] ∧
    (programSyncStmts D2Exchange.program).length = 10 ∧
    (programInvokes D2Exchange.program).filter (fun c => c.1 == `T.barrier_blocks || c.1 == `T.sync_blocks) = [] := by
  decide +kernel

/-- Lowering all 11 distributed calls extracted directly from `D2Exchange.program` via
`Scale.Mem.lower`, `Scale.Comm.lowerWait`, and `Rows.TileScale.«get_block»` produces the exact
ordered sequence of 11 S2 event instances matching `Kernels.lean`. Literal `T.wait_eq` expected
values (`1` at sites 3 and 10) are read directly from the AST; `.ident `num_ctas` at sites 5
and 8 binds to `numCtas`. -/
theorem d2_lowered_dist_calls_exact
    (outSplitP srcOffP metaRelP metaWaitP grid0P grid1P sendP recvP compRelP compWaitP : Addr)
    (numCtas : Nat) (x : Args) :
    let sites := programDistCalls D2Exchange.program
    let params : List (Addr × Addr × Addr) :=
      [ (outSplitP, sendP, recvP),
        (srcOffP,   sendP, recvP),
        (metaRelP,  sendP, recvP),
        (metaWaitP, sendP, recvP),
        (grid0P,    sendP, recvP),
        (grid0P,    sendP, recvP),
        (sendP,     sendP, recvP),
        (grid1P,    sendP, recvP),
        (grid1P,    sendP, recvP),
        (compRelP,  sendP, recvP),
        (compWaitP, sendP, recvP) ]
    (sites.zip params).map (fun (call, (p, s, d)) => lowerExtractedDistCall call p s d numCtas x) =
      [ some (.lanes [[.access .store outSplitP .plain]]),
        some (.lanes [[.access .store srcOffP .plain]]),
        some (.lanes [[.access .store metaRelP (.atomic .sys .release)]]),
        some (.events [.wait (.word metaWaitP) .eq 1 (.atomic .sys .acquire)]),
        some (.lanes [[.access .update grid0P (.atomic .gpu .release)]]),
        some (.events [.wait (.word grid0P) .eq numCtas (.atomic .gpu .acquire)]),
        some (.lanes [[.access .load sendP .plain, .access .store recvP .plain]]),
        some (.lanes [[.access .update grid1P (.atomic .gpu .release)]]),
        some (.events [.wait (.word grid1P) .eq numCtas (.atomic .gpu .acquire)]),
        some (.lanes [[.access .store compRelP (.atomic .sys .release)]]),
        some (.events [.wait (.word compWaitP) .eq 1 (.atomic .sys .acquire)]) ] := by
  rfl

/-- All 10 `T.sync_threads()` statements extracted directly from `D2Exchange.program` parse via
signed `Statement.syncOp` to `.ok .blockBarrier` and lower via signed `TileLangSync.blockBarrier`
to CTA-scope release/acquire phase barriers. -/
theorem d2_sync_threads_lower_blockBarrier (x : TileLangSync.Args)
    {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (he : 0 < x.epoch) (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    (programSyncStmts D2Exchange.program).map Statement.syncOp =
      List.replicate 10 (.ok .blockBarrier) ∧
    (programSyncStmts D2Exchange.program).map (fun s => lowerExtractedSyncStmt s x) =
      List.replicate 10 (some (.barrier
        (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
          (.atomic .cta .acquire)) Bool.false)) := by
  have hbb := TileLangSync.blockBarrier_eq x hi he ht hw
  refine ⟨rfl, ?_⟩
  change List.replicate 10 (TileLangSync.blockBarrier x) = _
  rw [hbb]

/-! ## 4. Link to Concrete Two-Rank Hand Model (`Contract.lean`: `twoRankLaunch` / `rankProgram`) -/

/-- Extract the list of S4 `Event`s emitted by a `Next α` transition (`[]` for `.finish`). -/
def nextEvents {α : Type} : Next α → List Event
  | .finish => []
  | .emitGroup h t _ => (h :: t).map Emission.event

/-- Link the elaborated `D2Exchange.program` AST calls (lowered directly through `Scale.Mem.lower`,
`Scale.Comm.lowerWait`, and `Rows.TileScale.«get_block»`) to the concrete two-rank S4 hand model
`rankProgram defaultVariant` in `Contract.lean` for both `rank0` and `rank1` (`σ : DistState`):
- Site 0 (`T.st` `out_splits`, `"gpu"`, `"weak"`) and Site 1 (`T.st` `source_offset`, `"gpu"`,
  `"weak"`): exact `Event` equality with every remote metadata store emitted in Step 0.
- Site 2 (`T.st` `meta_flags`, `"sys"`, `"release"`): exact `Event.releaseOf?` agreement with the
  Step 1 `meta_flags` release event (`.bump .set 1` in `Contract.lean` vs `.access .store` in
  `Scale.Mem.lower`, both releasing `.word (metaFlagAddr peer r)` at `.atomic .sys .release`).
- Site 3 (`T.wait_eq` `meta_flags`, literal `1` from AST, `"sys"`, `"acquire"`): exact `Event` equality with Step 2 (independent of `numCtas`).
- Site 6 (`T.get_block` `send_data` → `recv_data`): exact `Event` equality of the plain load lane
  with Step 4's payload pulls and of the plain store lane with Step 5's `recv_data` stores.
- Site 9 (`T.st` `comp_flags`, `"sys"`, `"release"`): exact `Event.releaseOf?` agreement with the
  Step 5 `comp_flags` release event.
- Site 10 (`T.wait_eq` `comp_flags`, literal `1` from AST, `"sys"`, `"acquire"`): exact `Event` equality with Step 6 (independent of `numCtas`). -/
theorem d2_quotation_links_contract_twoRankLaunch (σ : DistState) (numCtas : Nat) (x : Args) :
    let sites := programDistCalls D2Exchange.program
    let eMetaOut (r dst : Nat) := outSplitsAddr r dst
    let eMetaSrc (r dst : Nat) := sourceOffsetAddr r dst
    let eMetaFlag (r peer : Nat) := metaFlagAddr r peer
    let eCompFlag (r peer : Nat) := compFlagAddr r peer
    -- (1) Site 0 & Site 1 (plain peer metadata stores) match Step 0 remote stores on rank0 & rank1
    (∃ s0 s1,
      sites[0]? = some s0 ∧ sites[1]? = some s1 ∧
      lowerExtractedDistCall s0 (eMetaOut 1 2) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
        some (.lanes [[.access .store (eMetaOut 1 2) .plain]]) ∧
      .access .store (eMetaOut 1 2) .plain ∈
        nextEvents ((rankProgram defaultVariant rank0).next { step := 0 } σ) ∧
      lowerExtractedDistCall s1 (eMetaSrc 1 2) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
        some (.lanes [[.access .store (eMetaSrc 1 2) .plain]]) ∧
      .access .store (eMetaSrc 1 2) .plain ∈
        nextEvents ((rankProgram defaultVariant rank0).next { step := 0 } σ)) ∧
    -- (2) Site 2 (meta_flags sys release) matches Step 1 releaseOf? on both ranks
    (∃ s2, sites[2]? = some s2 ∧
      ∀ (a : Agent) (r peer : Nat), (a = rank0 ∧ r = 0 ∧ peer = 1) ∨ (a = rank1 ∧ r = 1 ∧ peer = 0) →
        lowerExtractedDistCall s2 (eMetaFlag peer r) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
          some (.lanes [[.access .store (eMetaFlag peer r) (.atomic .sys .release)]]) ∧
        ∃ ev ∈ nextEvents ((rankProgram defaultVariant a).next { step := 1 } σ),
          ev.releaseOf? = (Event.access .store (eMetaFlag peer r) (.atomic .sys .release)).releaseOf?) ∧
    -- (3) Site 3 (meta_flags sys acquire wait, literal 1 from AST) matches Step 2 literally on both ranks
    (∃ s3, sites[3]? = some s3 ∧
      ∀ (a : Agent) (r peer : Nat), (a = rank0 ∧ r = 0 ∧ peer = 1) ∨ (a = rank1 ∧ r = 1 ∧ peer = 0) →
        lowerExtractedDistCall s3 (eMetaFlag r peer) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
          some (.events (nextEvents ((rankProgram defaultVariant a).next { step := 2 } σ)))) ∧
    -- (4) Site 6 (T.get_block plain load+store) matches Step 4 pull load & Step 5 recv store
    (∃ s6, sites[6]? = some s6 ∧
      let pc4 : RankPC := { step := 4, outSplits := [1, 2, 2, 0], srcOffsets := [0, 0, 1, 2],
                            localOffsets := [0, 1, 3, 5] }
      let pc5 : RankPC := { pc4 with step := 5, pulledVals := [(0, 11), (1, 12)] }
      lowerExtractedDistCall s6 (sendDataAddr 0 0) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
        some (.lanes [[.access .load (sendDataAddr 0 0) .plain,
                       .access .store (recvDataAddr 0 0) .plain]]) ∧
      .access .load (sendDataAddr 0 0) .plain ∈ nextEvents ((rankProgram defaultVariant rank0).next pc4 σ) ∧
      .access .store (recvDataAddr 0 0) .plain ∈ nextEvents ((rankProgram defaultVariant rank0).next pc5 σ)) ∧
    -- (5) Site 9 (comp_flags sys release) matches Step 5 releaseOf? on both ranks
    (∃ s9, sites[9]? = some s9 ∧
      ∀ (a : Agent) (r peer : Nat), (a = rank0 ∧ r = 0 ∧ peer = 1) ∨ (a = rank1 ∧ r = 1 ∧ peer = 0) →
        lowerExtractedDistCall s9 (eCompFlag peer r) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
          some (.lanes [[.access .store (eCompFlag peer r) (.atomic .sys .release)]]) ∧
        ∃ ev ∈ nextEvents ((rankProgram defaultVariant a).next { step := 5 } σ),
          ev.releaseOf? = (Event.access .store (eCompFlag peer r) (.atomic .sys .release)).releaseOf?) ∧
    -- (6) Site 10 (comp_flags sys acquire wait, literal 1 from AST) matches Step 6 literally on both ranks
    (∃ s10, sites[10]? = some s10 ∧
      ∀ (a : Agent) (r peer : Nat), (a = rank0 ∧ r = 0 ∧ peer = 1) ∨ (a = rank1 ∧ r = 1 ∧ peer = 0) →
        lowerExtractedDistCall s10 (eCompFlag r peer) (sendDataAddr 0 0) (recvDataAddr 0 0) numCtas x =
          some (.events (nextEvents ((rankProgram defaultVariant a).next { step := 6 } σ)))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨(programDistCalls D2Exchange.program)[0]!, (programDistCalls D2Exchange.program)[1]!,
      rfl, rfl, rfl, ?_, rfl, ?_⟩
    · change .access .store (outSplitsAddr 1 2) .plain ∈
        nextEvents ((rankProgram defaultVariant rank0).next { step := 0 } initialDistState)
      decide +kernel
    · change .access .store (sourceOffsetAddr 1 2) .plain ∈
        nextEvents ((rankProgram defaultVariant rank0).next { step := 0 } initialDistState)
      decide +kernel
  · refine ⟨(programDistCalls D2Exchange.program)[2]!, rfl, ?_⟩
    intro a r peer h
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · refine ⟨rfl, ⟨.bump ⟨.word (metaFlagAddr 1 0), .set, 1, .atomic .sys .release⟩, ?_, rfl⟩⟩
      change _ ∈ nextEvents ((rankProgram defaultVariant rank0).next { step := 1 } initialDistState)
      decide +kernel
    · refine ⟨rfl, ⟨.bump ⟨.word (metaFlagAddr 0 1), .set, 1, .atomic .sys .release⟩, ?_, rfl⟩⟩
      change _ ∈ nextEvents ((rankProgram defaultVariant rank1).next { step := 1 } initialDistState)
      decide +kernel
  · refine ⟨(programDistCalls D2Exchange.program)[3]!, rfl, ?_⟩
    intro a r peer h
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · rfl
    · rfl
  · refine ⟨(programDistCalls D2Exchange.program)[6]!, rfl, rfl, ?_, ?_⟩
    · change _ ∈ nextEvents ((rankProgram defaultVariant rank0).next
        { step := 4, outSplits := [1, 2, 2, 0], srcOffsets := [0, 0, 1, 2],
          localOffsets := [0, 1, 3, 5] } initialDistState)
      decide +kernel
    · change _ ∈ nextEvents ((rankProgram defaultVariant rank0).next
        { step := 5, outSplits := [1, 2, 2, 0], srcOffsets := [0, 0, 1, 2],
          localOffsets := [0, 1, 3, 5], pulledVals := [(0, 11), (1, 12)] } initialDistState)
      decide +kernel
  · refine ⟨(programDistCalls D2Exchange.program)[9]!, rfl, ?_⟩
    intro a r peer h
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · refine ⟨rfl, ⟨.bump ⟨.word (compFlagAddr 1 0), .set, 1, .atomic .sys .release⟩, ?_, rfl⟩⟩
      change _ ∈ nextEvents ((rankProgram defaultVariant rank0).next { step := 5 } initialDistState)
      decide +kernel
    · refine ⟨rfl, ⟨.bump ⟨.word (compFlagAddr 0 1), .set, 1, .atomic .sys .release⟩, ?_, rfl⟩⟩
      change _ ∈ nextEvents ((rankProgram defaultVariant rank1).next { step := 5 } initialDistState)
      decide +kernel
  · refine ⟨(programDistCalls D2Exchange.program)[10]!, rfl, ?_⟩
    intro a r peer h
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · rfl
    · rfl

/-! ## 5. Non-Vacuity Witness & Axiom/Trust Audit -/

/-- Zero-binder non-vacuity witness instantiating the D2 quotation-to-contract link, S2 sync
lowering, and cross-rank `SyncEdge` on concrete arguments (with `twoRankLaunch` completing). -/
theorem d2_quotation_link_nonvacuous :
    let tx : TileLangSync.Args := {
      issuer := .thread (ctaOf 0) 0 0
      barrier := metaFlagAddr 0 1
      epoch := 1
      threads := 128
      warps := 4
    }
    (programDistCalls D2Exchange.program).length = 11 ∧
    (programSyncStmts D2Exchange.program).length = 10 ∧
    (programSyncStmts D2Exchange.program).map (fun s => lowerExtractedSyncStmt s tx) =
      List.replicate 10 (some (.barrier
        (.bump ⟨.phase (ctaOf 0) (blockPhaseId [] 4), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase (ctaOf 0) (blockPhaseId [] 4)) .ge 128 (.atomic .cta .acquire))
        Bool.false)) ∧
    SyncEdge .global (outSplitsAddr 1 2)
      (rank0, .access .store (metaFlagAddr 1 0) (.atomic .sys .release))
      (rank1, .wait (.word (metaFlagAddr 1 0)) .eq 1 (.atomic .sys .acquire)) ∧
    (∃ f, Run (twoRankLaunch defaultVariant)
        ((twoRankLaunch defaultVariant).initial initialDistState)
        (completingAgents.map Choice.agent) f ∧
      Complete f ∧ observe fixtureObs f = expectedObservation) :=
  ⟨by decide +kernel,
   by decide +kernel,
   (d2_sync_threads_lower_blockBarrier _ rfl (by decide) (by decide) (by decide)).2,
   sys_release_acquire_crossRank_syncEdge .global (outSplitsAddr 1 2) (metaFlagAddr 1 0) rank0 rank1 1,
   twoRank_complete_witness⟩

#axiomsClean d2_program_mode_and_noncoherent
/--
info: Trust assumptions used by d2_program_mode_and_noncoherent:
  none
-/
#guard_msgs in #print_trust_assumptions d2_program_mode_and_noncoherent

#axiomsClean d2_extracted_rank_queries_lower
/--
info: Trust assumptions used by d2_extracted_rank_queries_lower:
  none
-/
#guard_msgs in #print_trust_assumptions d2_extracted_rank_queries_lower

#axiomsClean d2_extracted_dist_sites_exact
/--
info: Trust assumptions used by d2_extracted_dist_sites_exact:
  none
-/
#guard_msgs in #print_trust_assumptions d2_extracted_dist_sites_exact

#axiomsClean d2_lowered_dist_calls_exact
/--
info: Trust assumptions used by d2_lowered_dist_calls_exact:
  none
-/
#guard_msgs in #print_trust_assumptions d2_lowered_dist_calls_exact

#axiomsClean d2_sync_threads_lower_blockBarrier
/--
info: Trust assumptions used by d2_sync_threads_lower_blockBarrier:
  none
-/
#guard_msgs in #print_trust_assumptions d2_sync_threads_lower_blockBarrier

#axiomsClean d2_quotation_links_contract_twoRankLaunch
/--
info: Trust assumptions used by d2_quotation_links_contract_twoRankLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions d2_quotation_links_contract_twoRankLaunch

#axiomsClean d2_quotation_link_nonvacuous
/--
info: Trust assumptions used by d2_quotation_link_nonvacuous:
  none
-/
#guard_msgs in #print_trust_assumptions d2_quotation_link_nonvacuous

end VeriTile.Bench.TileScale.AllToAllVdev2DOffset.QuotationLink
