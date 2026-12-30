import bench.tilelang.p2p.References
import bench.tilelang.p2p.Correct
import VeriTile.TileLang.Scale.GetBlockCut
import VeriTile.TileLang.Scale.GetBlockCutMeta
import VeriTile.TileLang.Scale.BlockTransferProgram
import VeriTile.TileLang.Scale.FenceSysCut
import VeriTile.TileLang.Scale.BoundRanks
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Part C item C2: bench-local per-thread launch link for the pinned TileScale
P2P reference kernel `_kernel_get_block` (`bench/tilelang/p2p/References/P2PGetBlock.lean`,
from `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
`testing/python/distributed/primitives/comm/test_put_get.py:35-49`), composing `GetBlockCut`
(`#3109`), `BlockTransferProgram` (`#3116`), and `FenceSysCut` (`#3130`) strictly additively
without modifying `VeriTile/` or any existing file in `bench/tilelang/p2p/`.

### Honest inventory of pinned `bench/tilelang/p2p/References/`
The sole pinned TileScale kernel AST in `bench/tilelang/p2p/References/` is
`References.P2PGetBlock.program` (`_kernel_get_block`), whose `with T.Kernel(...) as (bx):`
body consists of exactly four statements:
1. `rank = T.alloc_local([1], "uint64")`
2. `rank[0] = T.get_rank()`
3. `T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]), size=block_M, src_pe=rank[0] ^ 1)`
4. `T.fence_sys()`
(There are no `T.put_block`, `T.st`, or `T.wait_eq` statements in `References/P2PGetBlock.lean`.)

### Honest scope, raw-body boundaries, and bench-local launch construction
- **Verbatim extraction & raw-body refusal**: `verbatimBody` is verbatim from
  `References.P2PGetBlock.program` by `rfl` (`verbatimBody_eq`). On the untouched
  `VeriTile/TileLang/Scale` stack, the verbatim launch itself is refused at two raw boundaries,
  both proved explicitly below:
  1. `raw_alloc_uint64_refused`: `Exec.region` refuses `"uint64"` with `"unsupported tensor dtype"`.
  2. `raw_peArg_indexed_rank_refused`: `Cursor.peArg` evaluates `src_pe` in a memory-erased frame
     and refuses indexed `rank[0] ^ 1` with `"expected a scalar peer operand"` because
     `Params.valueNames` contains `` `rank ``.
- **Bench-local rewrite & launch**: The theorems below run a per-thread launch (`p2pGenLaunch`)
  of the extracted body after the bench-local rewrite `promoteLocalRank` (`promotedBody`) and a
  hand-written `#threads` prefix (`launchBody`), with hand-supplied launch arguments
  (`numRanks = 2`, exact 1D grid `[numBlocks]`, `threads`) via bench-local `boundLaunchWithP2P`
  (not the front end's `UnifiedLaunch` / `rewrittenLaunchAt`). Observable-event equivalence
  between `promotedBody` and `verbatimBody` (relative to the bench-local `uint64` cell model) is
  proved separately in `bench.tilelang.p2p.PromoteLocalRankEquiv`
  (`p2pVerbatimLaunch_bisim_p2pGenLaunch`).
- **Exact-divisibility grid restriction (`M mod block_M = 0`)**: `p2pScaleArgs` sets the 1D tensor
  extent to `M = numBlocks * block_M` with exact grid `[numBlocks]`, restricting attention to
  `M mod block_M = 0`. The pin's `T.ceildiv(M, block_M)` grid also admits a partial last block,
  which is not modeled here.
- **Fence model fidelity (W6)**: W6 `T.fence_sys()` modeled as `.fence .plain` is weaker than the
  pin's `acq_rel` system-scope fence.

### What this module proves
1. **Syntactic correspondence & raw boundaries** (`verbatimBody_eq`,
   `verbatimBody_eq_control_snoc_fence`, `raw_alloc_uint64_refused`,
   `raw_peArg_indexed_rank_refused`, `promotedBody_from_verbatim`).
2. **Bench-local combined additive P2P resolver & launch** (`siteWithP2P`, `resolveCutWithP2P`,
   `programWithP2P`, `threadLaunchWithP2P`, `boundLaunchWithP2P`), proving `FootprintSound`
   across every actor and PC (`programWithP2P_sound_lib`, `boundLaunchWithP2P_footprints`),
   `programWithP2P_run`, W1/W6 no-`SyncEdge` (`resolveCutWithP2P_getBlock_no_syncEdge`,
   `resolveCutWithP2P_fenceSys_no_syncEdge`), and exact agreement with
   `Cursor.programWithBlockTransfer` whenever no fence occurs (`programWithP2P_eq_blockTransfer_of_noFence`).
3. **Symbolic bench-local launch stepping & link to `Correct.lean`** (`p2pScaleArgs_valid`,
   `p2pGenLaunch_footprints`, `postPrefix_getBlockPlan`, `p2pGenLaunch_start_prefix`,
   `p2pGenLaunch_getBlock_pair_step`, `p2pGenLaunch_fence_and_finish`,
   `genLaunch_event_matches_correct_and_program`, `genLaunch_partition_matches_correct_post`):
   every `p2pGenLaunch` load, store, and fence event matches both
   `References.P2PGetBlock.lowerParsedCall` and `TileScaleP2P.stepNext`, and for exact grids
   `M = numBlocks * block_M` (`M mod block_M = 0`), the union of per-thread 16-byte chunk
   partitions across `Fin 2 × Fin numBlocks × Fin threads` agrees bijectively with
   `TileScaleP2P.IsTouched` and `TileScaleP2P.Post M init`.
4. **Concrete multi-thread positive witnesses**:
   - Multi-CTA, multi-thread chunk-ownership trace on `numBlocks = 2, block_M = 8, threads = 2`
     across both ranks (`0` and `1`), both CTAs (`0` and `1`), and both threads (`0` and `1`).
   - Concrete S4 `Dist.Run` + `Complete` witness on `p2pGenLaunch 1 8 2` (2 ranks × 1 CTA ×
     2 threads) reaching `Complete final` and satisfying `TileScaleP2P.Post 8 init final`.
   - `GetBlockCut.dropEmpty` witness for `block_M = 4, threads = 2` where thread 1 owns no chunk.
5. **Fail-closed negative controls**:
   - W6 `.fence .plain` alone grants no `SyncEdge` -> on the hand-written `fenceOnlyRaceLaunch`
     (whose `.fence .plain` event is checked against `resolveCutWithP2P`), a concurrent cross-rank
     read of `dst[0]` after `.fence .plain` produces a real S4 `DataRace` and `¬ Dist.DRF`
     (`neg_fence_sys_alone_not_drf`).
   - Non-zero positional and keyword arguments to `T.fence_sys` refused fail-closed
     (`neg_fence_sys_args_refused`).
   - Unaligned `T.get_block` start offset (`bx = 1, block_M = 2`, `2 % 4 ≠ 0`) refused
     fail-closed (`neg_unaligned_get_block_refused`).
   - Empty thread without `dropEmpty` (`neg_empty_thread_refused`) and CTA agent on `T.get_block`
     (`neg_cta_agent_get_block_refused`) refused fail-closed. -/

namespace VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)
open VeriTile.Bench.TileScaleP2P
open VeriTile.Bench.TileScaleP2P.References.P2PGetBlock

/-! ## 1. Verbatim AST extraction, raw-body boundaries, and structural local-rank promotion -/

/-- Extract the statements inside the sole `with T.Kernel(...) as ...:` block of a factory
`Program`. Returns `[]` on any other shape. -/
def extractKernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ prim _ =>
    match prim.body with
    | [.kernel _ _ body] => body
    | _ => []
  | .direct _ => []

/-- Exact verbatim kernel body extracted from `References.P2PGetBlock.program` (proved by `rfl`
in `verbatimBody_eq`). -/
def verbatimBody : List Statement :=
  extractKernelBody References.P2PGetBlock.program

/-- Exact control kernel body extracted directly from `References.P2PGetBlock.controlProgram`. -/
def controlBody : List Statement :=
  extractKernelBody References.P2PGetBlock.controlProgram

/-- Syntactic correspondence: `verbatimBody` is the exact 4-statement body of `_kernel_get_block`
(`T.alloc_local`, `rank[0] = T.get_rank()`, `T.get_block(...)`, `T.fence_sys()`). -/
theorem verbatimBody_eq :
    verbatimBody =
      [.assign (.variable `rank)
          (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
       .assign (.index `rank [.atIndex (.integer 0)]) (.call `T.get_rank []),
       .invoke `T.get_block
          [.keyword `src (.call `T.address_of
              [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
           .keyword `dst (.call `T.address_of
              [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
           .keyword `size (.ident `block_M),
           .keyword `src_pe (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))],
       .invoke `T.fence_sys []] :=
  rfl

/-- Syntactic correspondence: `verbatimBody` is `controlBody` followed by the trailing
`T.fence_sys()`. -/
theorem verbatimBody_eq_control_snoc_fence :
    verbatimBody = controlBody ++ [.invoke `T.fence_sys []] :=
  rfl

/-- Honest raw-body boundary 1: `Exec.region` does not admit `"uint64"`, so
`rank = T.alloc_local([1], "uint64")` fails closed with `"unsupported tensor dtype"`. -/
theorem raw_alloc_uint64_refused (base : Addr) (consts : List (Name × TileLang.Expr.Scalar)) :
    Exec.region base (.list [.integer 1]) (.string "uint64") consts =
      .error "unsupported tensor dtype" :=
  rfl

/-- Honest raw-body boundary 2: `Cursor.peArg` evaluates peer operands in a memory-erased frame
and rejects any indexed buffer read (`Params.valueNames ≠ []`); on `_kernel_get_block`'s raw
`src_pe = rank[0] ^ 1`, `Cursor.peArg` fails closed with `"expected a scalar peer operand"`. -/
theorem raw_peArg_indexed_rank_refused (q : Cursor) :
    q.peArg (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) =
      .error "expected a scalar peer operand" := by
  simp [Cursor.peArg, Params.valueNames, Params.indicesNames, bind, Except.bind]

mutual
/-- Replace indexed reads `nm[0]` with scalar identifier `nm` inside a `Value`. -/
def substZeroIndexVal (nm : Name) : Value → Value
  | .index b [.atIndex (.integer 0)] => if b == nm then .ident nm else .index b [.atIndex (.integer 0)]
  | .index b cs => .index b (substZeroIndexIdxs nm cs)
  | .neg x => .neg (substZeroIndexVal nm x)
  | .not x => .not (substZeroIndexVal nm x)
  | .binary op x y => .binary op (substZeroIndexVal nm x) (substZeroIndexVal nm y)
  | .conditional a b c =>
    .conditional (substZeroIndexVal nm a) (substZeroIndexVal nm b) (substZeroIndexVal nm c)
  | .tuple xs => .tuple (substZeroIndexVals nm xs)
  | .list xs => .list (substZeroIndexVals nm xs)
  | .call f args => .call f (substZeroIndexArgs nm args)
  | .layout s cs m => .layout (substZeroIndexVal nm s) cs (substZeroIndexVal nm m)
  | .layoutMap b l => .layoutMap b (substZeroIndexVal nm l)
  | v => v
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def substZeroIndexVals (nm : Name) : List Value → List Value
  | [] => []
  | v :: vs => substZeroIndexVal nm v :: substZeroIndexVals nm vs
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

def substZeroIndexArgs (nm : Name) : List Argument → List Argument
  | [] => []
  | .pos v :: rest => .pos (substZeroIndexVal nm v) :: substZeroIndexArgs nm rest
  | .keyword k v :: rest => .keyword k (substZeroIndexVal nm v) :: substZeroIndexArgs nm rest
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

def substZeroIndexOpt (nm : Name) : Option Value → Option Value
  | none => none
  | some v => some (substZeroIndexVal nm v)
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic

def substZeroIndexIdxs (nm : Name) : List Index → List Index
  | [] => []
  | .atIndex v :: rest => .atIndex (substZeroIndexVal nm v) :: substZeroIndexIdxs nm rest
  | .slice lo hi :: rest =>
    .slice (substZeroIndexOpt nm lo) (substZeroIndexOpt nm hi) :: substZeroIndexIdxs nm rest
termination_by idxs => sizeOf idxs
decreasing_by all_goals decreasing_tactic
end

/-- Replace `nm[0]` with `nm` inside a flat `Statement` list. -/
def substZeroIndexStmt (nm : Name) : Statement → Statement
  | .assign p v => .assign p (substZeroIndexVal nm v)
  | .annotate n s d => .annotate n (substZeroIndexVal nm s) (substZeroIndexVal nm d)
  | .update p op v => .update p op (substZeroIndexVal nm v)
  | .invoke f args => .invoke f (substZeroIndexArgs nm args)
  | .ret v => .ret (substZeroIndexVal nm v)
  | s => s

/-- Bench-local AST rewrite promoting the 1-element thread-local rank pattern
`nm = T.alloc_local([1], _); nm[0] = T.get_rank(); rest` to
`nm = T.get_rank(); rest[nm[0] := nm]`. Observable-event equivalence between the promoted body
and the verbatim body (relative to the bench-local `uint64` cell model) is proved separately in
`bench.tilelang.p2p.PromoteLocalRankEquiv` (`p2pVerbatimLaunch_bisim_p2pGenLaunch`). -/
def promoteLocalRank : List Statement → List Statement
  | .assign (.variable nm) (.call `T.alloc_local [.pos (.list [.integer 1]), _]) ::
    .assign (.index nm' [.atIndex (.integer 0)]) (.call `T.get_rank []) :: rest =>
      if nm == nm' then
        .assign (.variable nm) (.call `T.get_rank []) :: rest.map (substZeroIndexStmt nm)
      else
        .assign (.variable nm) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]) ::
        .assign (.index nm' [.atIndex (.integer 0)]) (.call `T.get_rank []) :: rest
  | ss => ss

/-- Bench-local rewritten body produced by `promoteLocalRank verbatimBody`. -/
def promotedBody : List Statement :=
  promoteLocalRank verbatimBody

/-- Bench-local rewritten body for `controlBody` (no trailing `T.fence_sys()`). -/
def promotedControlBody : List Statement :=
  promoteLocalRank controlBody

/-- Launch body prepending a hand-written `#threads` binding from the closure constant `threads`
ahead of `promotedBody`. -/
def launchBody : List Statement :=
  .assign (.variable SyncCut.threadsName) (.ident `threads) :: promotedBody

/-- Syntactic correspondence: `promotedBody` is derived structurally from
`References.P2PGetBlock.program`, keeping the verbatim `T.get_block` `src`, `dst`, and `size`
operands and the verbatim trailing `T.fence_sys()`, while promoting `rank[0] = T.get_rank()`
and `src_pe = rank[0] ^ 1` to scalar `rank = T.get_rank()` and `src_pe = rank ^ 1`. -/
theorem promotedBody_from_verbatim :
    promotedBody =
      [.assign (.variable `rank) (.call `T.get_rank []),
       .invoke `T.get_block
          [.keyword `src (.call `T.address_of
              [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
           .keyword `dst (.call `T.address_of
              [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
           .keyword `size (.ident `block_M),
           .keyword `src_pe (.binary .xor (.ident `rank) (.integer 1))],
       .invoke `T.fence_sys []] ∧
    promotedBody = promotedControlBody ++ [.invoke `T.fence_sys []] := by
  exact ⟨by rfl', by rfl'⟩

/-! ## 2. Bench-local combined additive P2P resolver & per-thread launch (`GetBlockCut` + `BlockTransferProgram` + `FenceSysCut`) -/

/-- Additive site classifier composing `Cursor.siteWithBlockTransfer` (`T.put_block`,
`T.get_block`, plus frozen `Cursor.site`) with `FenceSysCut` (`T.fence_sys`, `T.fence_gpu`).
Defined locally here so `VeriTile/` remains 100% untouched. -/
def siteWithP2P (signals : List Name) : Statement → Bool
  | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _ => Bool.true
  | s => Cursor.siteWithBlockTransfer signals s

theorem siteWithP2P_getBlock (signals : List Name) (args : List Argument) :
    siteWithP2P signals (.invoke `T.get_block args) = Bool.true := rfl

theorem siteWithP2P_putBlock (signals : List Name) (args : List Argument) :
    siteWithP2P signals (.invoke `T.put_block args) = Bool.true := rfl

theorem siteWithP2P_fenceSys (signals : List Name) (args : List Argument) :
    siteWithP2P signals (.invoke `T.fence_sys args) = Bool.true := rfl

theorem siteWithP2P_fenceGpu (signals : List Name) (args : List Argument) :
    siteWithP2P signals (.invoke `T.fence_gpu args) = Bool.true := rfl

theorem siteWithP2P_eq_blockTransfer (signals : List Name) {s : Statement}
    (h : FenceSysCut.noFenceStmt s) :
    siteWithP2P signals s = Cursor.siteWithBlockTransfer signals s := by
  cases s with
  | invoke fn args =>
    by_cases hs : fn = `T.fence_sys
    · exact absurd hs h.1
    · by_cases hg : fn = `T.fence_gpu
      · exact absurd hg h.2
      · simp [siteWithP2P, hs, hg]
  | _ => rfl

/-- Local prefix before the first `siteWithP2P` communication site. -/
def codeWithP2P (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithP2P p.signals s

/-- Remainder starting at the first `siteWithP2P` communication site. -/
def restWithP2P (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithP2P p.signals s

/-- A local prefix cannot hide a `siteWithP2P` site inside local control flow. -/
def localPrefixWithP2P (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithP2P p.signals) (codeWithP2P p) then
    .error "nested communication site inside local control flow"
  else .ok (codeWithP2P p)

/-- Local segment effect using `localPrefixWithP2P`. -/
noncomputable def effectWithP2P (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match localPrefixWithP2P p with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

/-- Post-segment frame using `effectWithP2P`. -/
noncomputable def afterWithP2P (ctx : Worker) (p : Cursor) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String TileLang.Expr.Frame :=
  (effectWithP2P ctx p lib).run (p.frame σ)

/-- Combined additive cut resolver composing `Cursor.resolveFenceSys` (`#3130`) with
`Cursor.resolveCutWithBlockTransfer` (`#3109`/`#3116`, dispatching `T.put_block`, `T.get_block`,
and delegating all other sites to frozen `Cursor.resolveCut`). -/
noncomputable def resolveCutWithP2P (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.fence_sys args => q.resolveFenceSys `T.fence_sys a args
  | .invoke `T.fence_gpu args => q.resolveFenceSys `T.fence_gpu a args
  | _ => q.resolveCutWithBlockTransfer s a layout

theorem resolveCutWithP2P_getBlock (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    resolveCutWithP2P q (.invoke `T.get_block args) a layout =
      q.resolveGetBlock (.invoke `T.get_block args) a args := rfl

theorem resolveCutWithP2P_putBlock (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    resolveCutWithP2P q (.invoke `T.put_block args) a layout =
      q.resolvePutBlock (.invoke `T.put_block args) a args := rfl

theorem resolveCutWithP2P_fenceSys (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    resolveCutWithP2P q (.invoke `T.fence_sys args) a layout =
      q.resolveFenceSys `T.fence_sys a args := rfl

theorem resolveCutWithP2P_eq_blockTransfer (q : Cursor) {s : Statement} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : FenceSysCut.noFenceStmt s) :
    resolveCutWithP2P q s a layout = q.resolveCutWithBlockTransfer s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hs : fn = `T.fence_sys
    · exact absurd hs h.1
    · by_cases hg : fn = `T.fence_gpu
      · exact absurd hg h.2
      · simp [resolveCutWithP2P, hs, hg]
  | _ => rfl

/-- `Cursor.cutAfter` using `restWithP2P` and `resolveCutWithP2P`. -/
noncomputable def cutAfterWithP2P (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : TileLang.Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, restWithP2P p with
  | none, [] => .ok .finish
  | none, s :: ss => resolveCutWithP2P (Cursor.start f ss p.signals) s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return Cursor.emitActions ctx.agent ops

/-- Resolving a P2P cut reads no memory. -/
theorem cutAfterWithP2P_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : TileLang.Expr.Frame) (σ : DistState) :
    cutAfterWithP2P ctx p layout { f with memory := σ } = cutAfterWithP2P ctx p layout f := rfl

/-- Checked local effect using `effectWithP2P` and `cutAfterWithP2P`. -/
noncomputable def checkedEffectWithP2P (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (effectWithP2P ctx p lib)
    (Fx.cond (cutAfterWithP2P ctx p layout) (fun _ => ∅) (fun _ => Fx.ok))

/-- Combined P2P `AgentProgram` supporting `T.get_block`, `T.put_block`, `T.fence_sys`,
`T.fence_gpu`, and every frozen `Cursor.resolveCut` site. -/
noncomputable def programWithP2P (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (checkedEffectWithP2P ctx p layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (effectWithP2P ctx p lib).run (p.frame σ) >>=
      cutAfterWithP2P ctx p layout).toOption.getD .finish

/-- Blocked agent program for non-participating or mismatched actors. -/
def blockedP2P (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Per-thread `Dist.Launch` using `programWithP2P`. -/
noncomputable def threadLaunchWithP2P (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option TileLang.Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithP2P a.worker a.signalRegion (lib a)
        else blockedP2P actor
      | none => blockedP2P actor }

/-- Bound per-thread `Dist.Launch` using `bindLaunchR` (`BoundRanks.lean`) so every participant's
start cursor binds both factory integer captures (`block_M`) and world size (`#num_ranks`). -/
noncomputable def boundLaunchWithP2P (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option TileLang.Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  bindLaunchR threads (threadLaunchWithP2P env σ threads body signals floats lib)

/-! ### Local P2P resolver metatheorems (`FootprintSound`, `Run`, W1/W6 no-`SyncEdge`, control agreement) -/

theorem effectWithP2P_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor) :
    (effectWithP2P ctx p lib).Sound ctx := by
  unfold effectWithP2P
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

theorem checkedEffectWithP2P_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (checkedEffectWithP2P ctx p layout lib).Sound ctx :=
  Fx.seq_sound (effectWithP2P_sound_lib hk ha p)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- **`FootprintSound` for `programWithP2P` (arbitrary library).** -/
theorem programWithP2P_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → TileLang.Expr.Scoped ctx.agent p.names) :
    ((programWithP2P ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithP2P]
  | ok p => exact (checkedEffectWithP2P_sound_lib hk ha p layout).segment _ (hs p rfl)

/-- **`FootprintSound` for `programWithP2P` (default `libraryAt`).** -/
theorem programWithP2P_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → TileLang.Expr.Scoped ctx.agent p.names) :
    ((programWithP2P ctx layout).segment pc).FootprintSound :=
  programWithP2P_sound_lib (contractsSoundAt_libraryAt ctx) ha layout pc hs

/-- **`FootprintSound` for every actor and PC of `boundLaunchWithP2P`.** -/
theorem boundLaunchWithP2P_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option TileLang.Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (ha : ∀ a, threads actor = some a → AllocsScoped a.worker)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → TileLang.Expr.Scoped a.threadAgent p.names) :
    (((boundLaunchWithP2P env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  change (((threadLaunchWithP2P env σ threads body signals floats).program actor).segment
      pc).FootprintSound
  unfold threadLaunchWithP2P
  dsimp only
  cases h : threads actor with
  | none => constructor <;> simp [blockedP2P]
  | some a =>
    by_cases heq : actor = a.threadAgent
    · simp only [heq, ↓reduceIte]
      exact programWithP2P_sound (ha a h) a.signalRegion pc (fun p hp => hs a p h hp)
    · simp only [heq, ↓reduceIte]
      constructor <;> simp [blockedP2P]

/-- **Run characterization for `programWithP2P`.** -/
theorem programWithP2P_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithP2P ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (effectWithP2P ctx p lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      cutAfterWithP2P ctx p layout f = .ok ((programWithP2P ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((checkedEffectWithP2P ctx p layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hc : (checkedEffectWithP2P ctx p layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := TileLang.Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := TileLang.Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show cutAfterWithP2P ctx p layout x = Except.ok
        (((effectWithP2P ctx p lib).run (p.frame σ) >>= cutAfterWithP2P ctx p layout).toOption.getD .finish)
      rw [hx]
      show cutAfterWithP2P ctx p layout x = Except.ok ((cutAfterWithP2P ctx p layout x).toOption.getD .finish)
      rw [he]; rfl

/-- **W1 No-`SyncEdge` on `T.get_block` through `resolveCutWithP2P`.** -/
theorem resolveCutWithP2P_getBlock_no_syncEdge {q : Cursor} {a a' : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : resolveCutWithP2P q (.invoke `T.get_block args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧ ¬ SyncEdge reach p x (a', e) :=
  Cursor.resolveGetBlock_no_syncEdge h

/-- **W6 No-`SyncEdge` & `Dist.CASGroup` on `T.fence_sys` through `resolveCutWithP2P`.** -/
theorem resolveCutWithP2P_fenceSys_no_syncEdge {q : Cursor} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {hd : Emission} {tail : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : resolveCutWithP2P q (.invoke `T.fence_sys args) a layout =
      .ok (.emitGroup hd tail cont)) :
    tail = [] ∧ Dist.CASGroup hd tail ∧ hd = ⟨a, .fence .plain, .noValue⟩ ∧
      ∀ reach p other,
        ¬ SyncEdge reach p (hd.actor, hd.event) other ∧
        ¬ SyncEdge reach p other (hd.actor, hd.event) :=
  Cursor.resolveFenceSys_no_syncEdge h

private theorem takeWhile_congr_p2p {p q : Statement → Bool} :
    ∀ {ss : List Statement}, (∀ s ∈ ss, p s = q s) → ss.takeWhile p = ss.takeWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := h s (List.mem_cons_self ..)
    have hss : ∀ x ∈ ss, p x = q x := fun x hx => h x (List.mem_cons_of_mem _ hx)
    simp only [List.takeWhile, hs]
    cases q s
    · rfl
    · exact congrArg (s :: ·) (takeWhile_congr_p2p hss)

private theorem dropWhile_congr_p2p {p q : Statement → Bool} :
    ∀ {ss : List Statement}, (∀ s ∈ ss, p s = q s) → ss.dropWhile p = ss.dropWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := h s (List.mem_cons_self ..)
    have hss : ∀ x ∈ ss, p x = q x := fun x hx => h x (List.mem_cons_of_mem _ hx)
    simp only [List.dropWhile, hs]
    cases q s
    · rfl
    · exact dropWhile_congr_p2p hss

/-- **Exact agreement with `Cursor.programWithBlockTransfer`** on any cursor whose `todo`
contains no `T.fence_sys` / `T.fence_gpu` (including `promotedControlBody`!). -/
theorem programWithP2P_eq_blockTransfer_of_noFence (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    (programWithP2P ctx layout lib).segment (.ok p) =
      (Cursor.programWithBlockTransfer ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithP2P ctx layout lib).next (.ok p) σ =
      (Cursor.programWithBlockTransfer ctx layout lib).next (.ok p) σ := by
  have hcode : codeWithP2P p = p.codeWithBlockTransfer :=
    takeWhile_congr_p2p fun s hm => by
      rw [siteWithP2P_eq_blockTransfer p.signals (FenceSysCut.noFenceStmt_of_mem h hm)]
  have hrest : restWithP2P p = p.restWithBlockTransfer :=
    dropWhile_congr_p2p fun s hm => by
      rw [siteWithP2P_eq_blockTransfer p.signals (FenceSysCut.noFenceStmt_of_mem h hm)]
  have hpref : localPrefixWithP2P p = p.prefixWithBlockTransfer := by
    unfold localPrefixWithP2P Cursor.prefixWithBlockTransfer
    rw [hcode]
    have hc : FenceSysCut.noFenceList p.codeWithBlockTransfer := FenceSysCut.noFenceList_takeWhile h
    rw [Cursor.anyNestedList_congr_fs (fun s hs => siteWithP2P_eq_blockTransfer p.signals hs) hc]
  have heff : effectWithP2P ctx p lib = p.effectWithBlockTransfer ctx lib := by
    unfold effectWithP2P Cursor.effectWithBlockTransfer
    rw [hpref]; rfl
  have hcut : ∀ f, cutAfterWithP2P ctx p layout f = p.cutAfterWithBlockTransfer ctx layout f := by
    intro f
    unfold cutAfterWithP2P Cursor.cutAfterWithBlockTransfer
    rw [hrest]
    cases p.terminal with
    | some _ => cases p.restWithBlockTransfer <;> rfl
    | none =>
      cases hr : p.restWithBlockTransfer with
      | nil => rfl
      | cons s ss =>
        have hrf : FenceSysCut.noFenceList (s :: ss) := by
          rw [← hr]; exact FenceSysCut.noFenceList_dropWhile h
        exact resolveCutWithP2P_eq_blockTransfer (Cursor.start f ss p.signals) ctx.agent layout hrf.1
  have hchk : checkedEffectWithP2P ctx p layout lib = p.checkedEffectWithBlockTransfer ctx layout lib := by
    unfold checkedEffectWithP2P Cursor.checkedEffectWithBlockTransfer
    rw [heff]
    congr 1; congr 1; funext f; exact hcut f
  refine ⟨?_, fun σ => ?_⟩
  · simp only [programWithP2P, Cursor.programWithBlockTransfer, hchk]
  · simp only [programWithP2P, Cursor.programWithBlockTransfer, heff, bind, Except.bind]
    cases (p.effectWithBlockTransfer ctx lib).run (p.frame σ) with
    | error _ => rfl
    | ok f => dsimp only; rw [hcut f]

/-! ## 3. Symbolic bench-local launch for promoted `_kernel_get_block` and link to `Correct.lean` -/

/-- S4 environment for TileScale `_kernel_get_block` (`reach := .global`, symmetric `"src"`/`"dst"`,
1D CTA grid, zero barriers). -/
def p2pEnv (w : CellWrites) : Dist.Launch Unit where
  program a := ⟨fun _ => Dist.Protocol.idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm := TileScaleP2P.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Hand-supplied per-thread `ScaleArgs` for rank `pe : Fin 2`, CTA `bx : Fin numBlocks`,
thread `t : Fin threads`, and chunk size `block_M` (`numRanks = 2`, exact grid `[numBlocks]`,
float32 symmetric tensors `dst` and `src` of length `M = numBlocks * block_M`, i.e.,
`M mod block_M = 0`; the pin's `T.ceildiv(M, block_M)` partial last block is not modeled). -/
def p2pScaleArgs (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) : ScaleArgs where
  rank := pe.val
  numRanks := 2
  cta := ⟨pe.val, [bx.val]⟩
  grid := [numBlocks]
  binders := [`bx]
  threads := [threads, 1, 1]
  threadCoord := [t.val, 0, 0]
  symmetric := TileScaleP2P.isSymm
  signalRegion _ := none
  tensors :=
    [(`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩)]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative
  consts := [(`block_M, .integer block_M), (`threads, .integer threads)]

/-- Exact thread agent for `(pe, bx, t)` matching `p2pScaleArgs.threadAgent`. -/
def p2pThreadAgent (pe : Fin 2) (bx t : Nat) : Agent :=
  .thread ⟨pe.val, [bx]⟩ (t / 32) t

theorem p2pScaleArgs_threadAgent (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) :
    (p2pScaleArgs numBlocks block_M threads pe bx t).threadAgent =
      p2pThreadAgent pe bx.val t.val := by
  simp [p2pScaleArgs, p2pThreadAgent, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
    ScaleArgs.linearThreadIdx, Scale.warpSize]

/-- Participating thread map for `p2pGenLaunch`. -/
def p2pThreads (numBlocks block_M threads : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [bx]⟩ g t =>
    if hr : r < 2 then
      if hbx : bx < numBlocks then
        if ht : t < threads then
          if g = t / 32 then
            some (p2pScaleArgs numBlocks block_M threads ⟨r, hr⟩ ⟨bx, hbx⟩ ⟨t, ht⟩)
          else none
        else none
      else none
    else none
  | _ => none

theorem p2pThreads_at (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) :
    p2pThreads numBlocks block_M threads (p2pThreadAgent pe bx.val t.val) =
      some (p2pScaleArgs numBlocks block_M threads pe bx t) := by
  simp [p2pThreads, p2pThreadAgent, pe.isLt, bx.isLt, t.isLt]

/-- Bench-local per-thread S4 `Dist.Launch` built via `boundLaunchWithP2P` (not the front end's
`UnifiedLaunch`/`rewrittenLaunchAt`) on `launchBody` (the bench-local `promoteLocalRank` rewrite
of `verbatimBody` plus a hand-written `#threads` prefix), with hand-supplied launch arguments
(`numRanks = 2`, exact grid `[numBlocks]`, `threads`, requiring `M mod block_M = 0`; partial last
blocks from `T.ceildiv(M, block_M)` are not modeled). Observable-event equivalence between
`promotedBody` and `verbatimBody` (relative to the bench-local `uint64` cell model) is proved
separately in `bench.tilelang.p2p.PromoteLocalRankEquiv` (`p2pVerbatimLaunch_bisim_p2pGenLaunch`). -/
noncomputable def p2pGenLaunch (numBlocks block_M threads : Nat) (w : CellWrites) (σ : DistState) :
    Dist.Launch (Except String Cursor) :=
  boundLaunchWithP2P (p2pEnv w) σ (p2pThreads numBlocks block_M threads) launchBody []

/-- Every `p2pScaleArgs` is `ScaleArgs.Valid` whenever `numBlocks` and `threads` are positive
int32 extents. -/
theorem p2pScaleArgs_valid (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) (hnb : numBlocks < Scale.int32Limit)
    (hth : threads < Scale.int32Limit) :
    (p2pScaleArgs numBlocks block_M threads pe bx t).valid = Bool.true := by
  rw [ScaleArgs.valid_iff]
  have hnb0 : 0 < numBlocks := Nat.lt_of_le_of_lt (Nat.zero_le _) bx.isLt
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  refine
    { rank_lt := pe.isLt
      numRanks_lt := by simp [p2pScaleArgs, Scale.int32Limit]
      cta_rank := rfl
      grid_len_lo := by simp [p2pScaleArgs]
      grid_len_hi := by simp [p2pScaleArgs]
      pid_len := rfl
      binders_len := rfl
      grid_bounds := fun n hn => by simp [p2pScaleArgs] at hn; subst hn; exact ⟨hnb0, hnb⟩
      pid_inBounds := by simp [p2pScaleArgs, TileLang.Expr.inBounds, bx.isLt]
      threads_len := rfl
      threadCoord_len := rfl
      threads_bounds := fun n hn => by
        simp [p2pScaleArgs] at hn
        rcases hn with rfl | rfl
        · exact ⟨hth0, hth⟩
        · exact ⟨by decide, by decide⟩
      threads_prod_lt := by simpa [p2pScaleArgs] using hth
      threadCoord_inBounds := by simp [p2pScaleArgs, TileLang.Expr.inBounds, t.isLt]
      names_nodup := by simp [p2pScaleArgs]
      tensors_regions := fun e he => by
        simp [p2pScaleArgs] at he
        rcases he with rfl | rfl <;> rfl
      binders_unreserved := fun b hb => by
        simp [p2pScaleArgs] at hb; subst hb; decide
      allocs_storageIdent := fun al hal => by simp [p2pScaleArgs] at hal }

/-- **`FootprintSound` for every actor and PC of `p2pGenLaunch`.** -/
theorem p2pGenLaunch_footprints (numBlocks block_M threads : Nat) (w : CellWrites) (σ : DistState)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, p2pThreads numBlocks block_M threads actor = some a → pc = .ok p →
      TileLang.Expr.Scoped a.threadAgent p.names) :
    (((p2pGenLaunch numBlocks block_M threads w σ).program actor).segment pc).FootprintSound := by
  apply boundLaunchWithP2P_footprints actor pc
  · intro a ha
    cases actor with
    | thread c g t =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => simp [p2pThreads] at ha
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [p2pThreads] at ha
        | nil =>
          simp only [p2pThreads] at ha
          split at ha; swap; · cases ha
          split at ha; swap; · cases ha
          split at ha; swap; · cases ha
          split at ha; swap; · cases ha
          cases ha
          intro al hal
          simp [p2pScaleArgs, ScaleArgs.worker, ScaleArgs.execContext] at hal
    | _ => simp [p2pThreads] at ha
  · exact hs

/-- Exact `T.get_block` argument list from `promotedBody` (structurally derived from
`References.P2PGetBlock.program`). -/
def promotedGetBlockArgs : List Argument :=
  [.keyword `src (.call `T.address_of
      [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
   .keyword `dst (.call `T.address_of
      [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
   .keyword `size (.ident `block_M),
   .keyword `src_pe (.binary .xor (.ident `rank) (.integer 1))]

/-- Exact `T.get_block` statement in `promotedBody`. -/
def promotedGetBlockStmt : Statement :=
  .invoke `T.get_block promotedGetBlockArgs

/-- Exact `T.fence_sys()` statement in `promotedBody` and `verbatimBody`. -/
def promotedFenceSysStmt : Statement :=
  .invoke `T.fence_sys []

/-- Concrete post-prefix cursor right at the `T.get_block` cut for thread `(pe, bx)` with
block thread count `threads`: binds `rank = pe`, `#threads = threads`, `bx`, `dst`, `src`,
`block_M`, `#num_ranks`, with `todo = [promotedGetBlockStmt, promotedFenceSysStmt]`. -/
def postPrefixCursor (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks) : Cursor where
  names :=
    [(`rank, .integer pe.val),
     (SyncCut.threadsName, .integer threads),
     (`bx, .integer bx.val),
     (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`block_M, .integer block_M),
     (`threads, .integer threads),
     (MemCut.ranksName, .integer 2)]
  fixed := [`dst, `src, `bx, `block_M, `threads, MemCut.ranksName]
  floats := none
  todo := [promotedGetBlockStmt, promotedFenceSysStmt]
  signals := []
  pending := none
  terminal := none

private theorem postPrefix_clear_eq (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) :
    PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names =
      (postPrefixCursor numBlocks block_M threads pe bx).names :=
  rfl

private theorem eval_mul_int_ok (f : TileLang.Expr.Frame) (e1 e2 : Value) (i j : Int)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer i))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer j))
    (hlo : -(2 ^ 31 : Int) ≤ i * j) (hhi : i * j < 2 ^ 31) :
    TileLang.Expr.eval f (.binary .mul e1 e2) = .ok (.integer (i * j)) := by
  have hstep : TileLang.Expr.eval f (.binary .mul e1 e2) =
      if -(2 ^ 31 : Int) ≤ i * j && i * j < 2 ^ 31 then .ok (.integer (i * j))
      else .error "signed int32 overflow" := by
    rw [TileLang.Expr.eval]
    · rw [h1, h2]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hstep]
  simp only [hlo, hhi, decide_true, Bool.and_self, ↓reduceIte]

private theorem eval_mul_nat_ok (f : TileLang.Expr.Frame) (e1 e2 : Value) (a b : Nat)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer (Int.ofNat a)))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer (Int.ofNat b)))
    (hab : a * b < 2^31) :
    TileLang.Expr.eval f (.binary .mul e1 e2) = .ok (.integer (Int.ofNat (a * b))) := by
  have hnat : Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := by
    simp only [Int.ofNat_eq_natCast, Int.natCast_mul]
  rw [hnat]
  apply eval_mul_int_ok f e1 e2 (Int.ofNat a) (Int.ofNat b) h1 h2
  · rw [← hnat]; simp only [Int.ofNat_eq_natCast]; omega
  · rw [← hnat]; simp only [Int.ofNat_eq_natCast]; omega

private theorem eval_xor_int_ok (f : TileLang.Expr.Frame) (e1 e2 : Value) (i j : Int)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer i))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer j)) :
    TileLang.Expr.eval f (.binary .xor e1 e2) =
      .ok (.integer ((Int32.ofInt i ^^^ Int32.ofInt j).toInt)) := by
  rw [TileLang.Expr.eval]
  · rw [h1, h2]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem range_addrOf_1d (f : TileLang.Expr.Frame) (buf : Name) (idxExpr : Value)
    (sp : Space) (reg : VeriTile.Triton.RegionName) (total idx len : Nat)
    (hnames : (Params.indicesNames [.atIndex idxExpr]).isEmpty = Bool.true)
    (hlk : f.names.lookup buf =
      some (.region ⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [total], .fp32, Bool.false⟩))
    (hsub : TileLang.Expr.subscripts f [.atIndex idxExpr] = .ok [.point (Int.ofNat idx)])
    (hle : idx + len ≤ total) :
    PutCut.range f (.call `T.address_of [.pos (.index buf [.atIndex idxExpr])]) len =
      .ok ⟨⟨sp, reg, idx⟩, [{ extent := len, stride := 1 }], .fp32, Bool.false⟩ := by
  unfold PutCut.range
  simp only [hnames, bind, Except.bind, hlk]
  rw [hsub]
  simp only [List.isEmpty, Bool.not_false, Bool.and_true, ↓reduceIte, pure, Except.pure,
    List.getLast?, List.getLast_singleton, List.dropLast, List.nil_append]
  have hsel : (⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [total], .fp32, Bool.false⟩ : TileLang.Expr.Region).select
      [.range (some (Int.ofNat idx)) (some (Int.ofNat idx + ↑len))] =
      .ok ⟨⟨sp, reg, idx⟩, [{ extent := len, stride := 1 }], .fp32, Bool.false⟩ := by
    have hle' : (idx : Int) + (len : Int) ≤ (total : Int) := by omega
    unfold TileLang.Expr.Region.select
    simp [TileLang.Expr.denseAxes, hle']; rfl
  rw [hsel]
  simp

private theorem eval_ident_ok (f : TileLang.Expr.Frame) (n : Name) (v : TileLang.Expr.Scalar)
    (h : f.names.lookup n = some v) :
    TileLang.Expr.eval f (.ident n) = .ok v := by
  rw [TileLang.Expr.eval]
  simp [h]; rfl

private theorem eval_nat_lit_ok (f : TileLang.Expr.Frame) (n : Nat) (h : n < 2 ^ 31) :
    TileLang.Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [TileLang.Expr.eval]
  simp only [h, ↓reduceIte]
  rfl

private theorem subscripts_singleton_ok (f : TileLang.Expr.Frame) (e : Value) (i : Int)
    (h : TileLang.Expr.eval f e = .ok (.integer i)) :
    TileLang.Expr.subscripts f [.atIndex e] = .ok [.point i] := by
  have hnil : TileLang.Expr.subscripts f [] = .ok [] := by
    rw [TileLang.Expr.subscripts]; rfl
  rw [TileLang.Expr.subscripts]
  simp only [h, hnil, bind, Except.bind, pure, Except.pure]
  rfl

private theorem int32_ofInt_toInt_nat (n : Nat) (hn : n < 2 ^ 31) :
    (Int32.ofInt (n : Int)).toInt = (n : Int) := by
  rw [Int32.toInt_ofInt, Int.bmod_def]
  have hsz : (Int32.size : Int) = 2 ^ 32 := rfl
  rw [hsz]
  have hmod : (n : Int) % (2 ^ 32 : Int) = (n : Int) :=
    Int.emod_eq_of_lt (by omega) (by omega)
  rw [hmod]
  split_ifs <;> omega

private theorem int32_xor_zero_one : (Int32.ofInt 0 ^^^ Int32.ofInt 1).toInt = 1 := by
  have h0 : Int32.ofInt 0 = (0 : Int32) := by
    apply Int32.toInt_inj.mp; rw [Int32.toInt_zero]; exact int32_ofInt_toInt_nat 0 (by omega)
  have h1 : Int32.ofInt 1 = (1 : Int32) := by
    apply Int32.toInt_inj.mp; rw [Int32.toInt_one]; exact int32_ofInt_toInt_nat 1 (by omega)
  rw [h0, h1, Int32.zero_xor, Int32.toInt_one]

private theorem int32_xor_one_one : (Int32.ofInt 1 ^^^ Int32.ofInt 1).toInt = 0 := by
  have h1 : Int32.ofInt 1 = (1 : Int32) := by
    apply Int32.toInt_inj.mp; rw [Int32.toInt_one]; exact int32_ofInt_toInt_nat 1 (by omega)
  rw [h1, Int32.xor_self, Int32.toInt_zero]

private theorem postPrefix_peArg_ok (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) :
    (postPrefixCursor numBlocks block_M threads pe bx).putDone.peArg
        (some (.binary .xor (.ident `rank) (.integer 1))) =
      .ok (some (Int.ofNat (peer pe).val)) := by
  let q := postPrefixCursor numBlocks block_M threads pe bx
  unfold Cursor.peArg
  have hvn : (Params.valueNames (.binary .xor (.ident `rank) (.integer 1))).isEmpty = Bool.true := by
    decide
  have hrank_ev : TileLang.Expr.eval (q.putDone.frame (.single default)) (.ident `rank) =
      .ok (.integer (Int.ofNat pe.val)) :=
    eval_ident_ok _ `rank _ rfl
  have hone_ev : TileLang.Expr.eval (q.putDone.frame (.single default)) (.integer 1) =
      .ok (.integer 1) :=
    eval_nat_lit_ok _ 1 (by omega)
  have hxor_ev := eval_xor_int_ok (q.putDone.frame (.single default)) (.ident `rank) (.integer 1)
    (Int.ofNat pe.val) 1 hrank_ev hone_ev
  simp only [q, hvn, ↓reduceIte, bind, Except.bind, pure, Except.pure, hxor_ev]
  rcases pe with ⟨r, hr⟩
  have hr01 : r = 0 ∨ r = 1 := by omega
  rcases hr01 with rfl | rfl
  · change Except.ok (some (Int32.ofInt 0 ^^^ Int32.ofInt 1).toInt) = Except.ok (some 1)
    rw [int32_xor_zero_one]
  · change Except.ok (some (Int32.ofInt 1 ^^^ Int32.ofInt 1).toInt) = Except.ok (some 0)
    rw [int32_xor_one_one]

private theorem getBlockPlan_promoted_eq (q : Cursor) (a : Agent) :
    q.getBlockPlan a promotedGetBlockArgs =
      (do
        let n ← q.getBlockSize (some (.ident `block_M))
        unless 0 < n do throw "get_block size must be positive"
        let s ← PutCut.range (q.frame (.single default))
          (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n
        let d ← PutCut.range (q.frame (.single default))
          (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n
        unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
          throw "get_block source and destination dtypes differ"
        let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported get_block dtype"
        let pe' ← q.peArg (some (.binary .xor (.ident `rank) (.integer 1)))
        if pe' == some (-1) && !Bool.false then throw "non-literal peer -1"
        let s0 ← MemCut.peer a q.names s.base pe'
        let d0 ← MemCut.peer a q.names d.base none
        unless s0.offset % c = 0 && d0.offset % c = 0 do throw "get_block range is not 16-byte aligned"
        unless PutCut.disjoint s0 d0 n do throw "get_block ranges are not disjoint"
        return (({ src := s0, dst := d0, size := n } : PutCut.Plan), c)) := by
  unfold Cursor.getBlockPlan
  with_unfolding_all rfl

private theorem indicesNames_bx_mul_blockM :
    (Params.indicesNames [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))]).isEmpty = Bool.true := by
  rw [Params.indicesNames, Params.indicesNames, Params.valueNames, Params.valueNames, Params.valueNames]
  rfl

private theorem getBlockPlan_promoted_of (q : Cursor) (a : Agent)
    (n : Nat) (s d : TileLang.Expr.Region) (pe' : Option Int) (s0 d0 : Addr)
    (hsz : q.getBlockSize (some (.ident `block_M)) = .ok n)
    (hn : 0 < n)
    (hs : PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .ok s)
    (hd : PutCut.range (q.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .ok d)
    (hdt : s.dtype = .fp32) (hdt' : d.dtype = .fp32)
    (hi64 : s.int64 = Bool.false) (hi64' : d.int64 = Bool.false)
    (hpe : q.peArg (some (.binary .xor (.ident `rank) (.integer 1))) = .ok pe')
    (hneNeg1 : (pe' == some (-1 : Int)) = Bool.false)
    (hs0 : MemCut.peer a q.names s.base pe' = .ok s0)
    (hd0 : MemCut.peer a q.names d.base none = .ok d0)
    (hmodS : s0.offset % 4 = 0) (hmodD : d0.offset % 4 = 0)
    (hdisj : PutCut.disjoint s0 d0 n = Bool.true) :
    q.getBlockPlan a promotedGetBlockArgs = .ok (⟨s0, d0, n⟩, 4) := by
  rw [getBlockPlan_promoted_eq]
  simp only [hsz, hn, ↓reduceIte, bind, Except.bind, pure, Except.pure, hs, hd,
    hdt, hdt', hi64, hi64', PutVec.chunk, hpe, hneNeg1, Bool.false_and, Bool.false_eq_true,
    hs0, hd0, hmodS, hmodD, hdisj, beq_self_eq_true, decide_true, Bool.and_self]

/-- **Symbolic `T.get_block` plan resolution**: on `postPrefixCursor`, `Cursor.getBlockPlan`
evaluates `promotedGetBlockArgs` to the exact remote-to-local transfer plan:
- `src = srcAddr (peer pe) (blockIndex block_M bx.val 0)` (remote rank `pe ^ 1`),
- `dst = dstAddr pe (blockIndex block_M bx.val 0)` (local rank `pe`),
- `size = block_M`,
- 16-byte float32 chunk size `c = 4`. -/
theorem postPrefix_getBlockPlan (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads)
    (hb : 0 < block_M) (halign : block_M % 4 = 0)
    (hlim : numBlocks * block_M < 2^31) :
    let q := postPrefixCursor numBlocks block_M threads pe bx
    let a := p2pThreadAgent pe bx.val t.val
    let P : PutCut.Plan :=
      { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
        dst := dstAddr pe (blockIndex block_M bx.val 0)
        size := block_M }
    q.putDone.getBlockPlan a promotedGetBlockArgs = .ok (P, 4) := by
  intro q a P
  have hbx_mul_lt : bx.val * block_M < 2^31 := by
    have h1 : bx.val * block_M ≤ numBlocks * block_M :=
      Nat.mul_le_mul_right block_M (Nat.le_of_lt bx.isLt)
    omega
  have hbx_add_le : bx.val * block_M + block_M ≤ numBlocks * block_M := by
    have h1 : (bx.val + 1) * block_M ≤ numBlocks * block_M :=
      Nat.mul_le_mul_right block_M bx.isLt
    simpa [Nat.add_mul, Nat.one_mul] using h1
  have hmod : (bx.val * block_M) % 4 = 0 := by
    rw [Nat.mul_mod, halign, Nat.mul_zero, Nat.zero_mod]
  have hpeer_ne : (peer pe).val ≠ pe.val := by
    fin_cases pe <;> decide
  have hsub : TileLang.Expr.subscripts (q.putDone.frame (.single default))
      [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))] =
      .ok [.point (Int.ofNat (bx.val * block_M))] :=
    subscripts_singleton_ok _ _ _
      (eval_mul_nat_ok _ _ _ bx.val block_M
        (eval_ident_ok _ `bx _ rfl)
        (eval_ident_ok _ `block_M _ rfl)
        hbx_mul_lt)
  have hrangeSrc : PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M =
      .ok ⟨srcAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩ :=
    range_addrOf_1d _ `src _ (.global pe.val) ⟨"src"⟩ (numBlocks * block_M) (bx.val * block_M) block_M
      indicesNames_bx_mul_blockM rfl hsub hbx_add_le
  have hrangeDst : PutCut.range (q.putDone.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M =
      .ok ⟨dstAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩ :=
    range_addrOf_1d _ `dst _ (.global pe.val) ⟨"dst"⟩ (numBlocks * block_M) (bx.val * block_M) block_M
      indicesNames_bx_mul_blockM rfl hsub hbx_add_le
  have hpeArg : q.putDone.peArg (some (.binary .xor (.ident `rank) (.integer 1))) =
      .ok (some (Int.ofNat (peer pe).val)) :=
    postPrefix_peArg_ok numBlocks block_M threads pe bx
  have hsz : q.putDone.getBlockSize (some (.ident `block_M)) = .ok block_M := by
    unfold Cursor.getBlockSize
    have hmem : `block_M ∈ q.putDone.fixed := by simp [q, Cursor.putDone, postPrefixCursor]
    have hlk : q.putDone.names.lookup `block_M = some (.integer (Int.ofNat block_M)) := rfl
    simp [hmem, hlk]
  have hpeerSrc : MemCut.peer a q.putDone.names (srcAddr pe (bx.val * block_M))
      (some (Int.ofNat (peer pe).val)) = .ok (srcAddr (peer pe) (bx.val * block_M)) := by
    have hlkR : q.putDone.names.lookup MemCut.ranksName = some (.integer 2) := rfl
    rcases pe with ⟨r, hr⟩
    have hr01 : r = 0 ∨ r = 1 := by omega
    rcases hr01 with rfl | rfl <;>
      simp [MemCut.peer, MemCut.ranksOf, hlkR, srcAddr, peer, a, p2pThreadAgent, Agent.rankOf,
        bind, Except.bind, pure, Except.pure]
  have hpeerDst : MemCut.peer a q.putDone.names (dstAddr pe (bx.val * block_M)) none =
      .ok (dstAddr pe (bx.val * block_M)) := by
    simp [MemCut.peer, dstAddr, a, p2pThreadAgent, Agent.rankOf]
  have hdisj : PutCut.disjoint (srcAddr (peer pe) (bx.val * block_M))
      (dstAddr pe (bx.val * block_M)) block_M = Bool.true := by
    simp [PutCut.disjoint, srcAddr, dstAddr, hpeer_ne]
  have hneNeg1 : (some (Int.ofNat (peer pe).val) == some (-1 : Int)) = Bool.false := by
    fin_cases pe <;> decide
  have hres := getBlockPlan_promoted_of q.putDone a block_M
    ⟨srcAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩
    ⟨dstAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩
    (some (Int.ofNat (peer pe).val))
    (srcAddr (peer pe) (bx.val * block_M))
    (dstAddr pe (bx.val * block_M))
    hsz hb hrangeSrc hrangeDst rfl rfl rfl rfl hpeArg hneNeg1 hpeerSrc hpeerDst
    hmod hmod hdisj
  simpa [P, blockIndex, Nat.add_zero] using hres

/-- Exact start cursor of `p2pGenLaunch` for thread `(pe, bx, t)` before the local prefix runs. -/
def startCursor (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks) : Cursor where
  names :=
    [(`bx, .integer bx.val),
     (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`block_M, .integer block_M),
     (`threads, .integer threads),
     (MemCut.ranksName, .integer 2)]
  fixed := [`dst, `src, `bx, `block_M, `threads, MemCut.ranksName]
  floats := none
  todo :=
    [.assign (.variable SyncCut.threadsName) (.ident `threads),
     .assign (.variable `rank) (.integer pe.val),
     promotedGetBlockStmt,
     promotedFenceSysStmt]
  signals := []
  pending := none
  terminal := none

/-- **Symbolic prefix execution**: starting from `p2pGenLaunch`'s start cursor on any state `σ`
with `σ.numRanks = 2`, the start cursor is `startCursor` and the first local segment runs
`#threads = threads` and `rank = pe.val` with zero memory reads/writes, producing
`postPrefixCursor`. -/
theorem p2pGenLaunch_start_prefix (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (w : CellWrites) (σ : DistState)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2) :
    let a := p2pScaleArgs numBlocks block_M threads pe bx t
    let L := p2pGenLaunch numBlocks block_M threads w σ
    let p0 := startCursor numBlocks block_M threads pe bx
    L.start a.threadAgent = some (.ok p0) ∧
    (∀ τ, (effectWithP2P a.worker p0).run (p0.frame τ) =
      .ok ((postPrefixCursor numBlocks block_M threads pe bx).frame τ)) ∧
    (∀ τ, (effectWithP2P a.worker p0).reads (p0.frame τ) = ∅ ∧
      (effectWithP2P a.worker p0).writes (p0.frame τ) = ∅) ∧
    restWithP2P p0 = (postPrefixCursor numBlocks block_M threads pe bx).todo := by
  intro a L p0
  have hvalid := p2pScaleArgs_valid numBlocks block_M threads pe bx t hnb hth
  have hpe_lt : pe.val < 2^31 := by have := pe.isLt; omega
  have hstart : L.start a.threadAgent = some (.ok p0) := by
    have hvalid' : a.valid = Bool.true := hvalid
    have htf : a.toExecFrame σ none = .ok
        { memory := σ
          names :=
            [(`bx, .integer bx.val),
             (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
             (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩)]
          fixed := [`dst, `src, `bx]
          floats := none } := by
      unfold ScaleArgs.toExecFrame
      rw [hvalid']
      simp [a, p2pScaleArgs, hranks]
    have hinit : a.initialCursor σ launchBody [] none = .ok
        { names :=
            [(`bx, .integer bx.val),
             (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
             (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩)]
          fixed := [`dst, `src, `bx]
          floats := none
          todo :=
            [.assign (.variable SyncCut.threadsName) (.ident `threads),
             .assign (.variable `rank) (.integer pe.val),
             promotedGetBlockStmt,
             promotedFenceSysStmt]
          signals := []
          pending := none
          terminal := none } := by
      unfold ScaleArgs.initialCursor
      rw [htf, launchBody, promotedBody_from_verbatim.1]
      rcases pe with ⟨r, hr⟩
      have hr01 : r = 0 ∨ r = 1 := by omega
      rcases hr01 with rfl | rfl <;> rfl'
    have hat : p2pThreads numBlocks block_M threads a.threadAgent = some a := by
      rw [p2pScaleArgs_threadAgent]; exact p2pThreads_at numBlocks block_M threads pe bx t
    simp only [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P,
      threadLaunch, hat, Option.map_some, ↓reduceIte, hinit]
    rfl
  have hpref0 : localPrefixWithP2P p0 =
      .ok [.assign (.variable SyncCut.threadsName) (.ident `threads),
           .assign (.variable `rank) (.integer pe.val)] := rfl
  have hstep1 : ∀ τ,
      (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).run (p0.frame τ) =
        .ok { (p0.frame τ) with names := (SyncCut.threadsName, .integer threads) :: p0.names } ∧
      (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).reads (p0.frame τ) = ∅ ∧
      (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).writes (p0.frame τ) = ∅ := by
    intro τ
    have hev : TileLang.Expr.eval (p0.frame τ) (.ident `threads) = .ok (.integer threads) := by
      rw [TileLang.Expr.eval]; rfl
    refine ⟨?_, ?_, ?_⟩
    · simp only [stmtFx, stepFx, TileLang.Expr.step, hev]; rfl
    · simp [stmtFx, stepFx, TileLang.Expr.stepReads, TileLang.Expr.evalReads]
    · simp [stmtFx, stepFx, TileLang.Expr.stepWrites]
  have hstep2 : ∀ τ,
      let f1 := { (p0.frame τ) with names := (SyncCut.threadsName, .integer threads) :: p0.names }
      (stmtFx a.worker (.assign (.variable `rank) (.integer pe.val))).run f1 =
        .ok ((postPrefixCursor numBlocks block_M threads pe bx).frame τ) ∧
      (stmtFx a.worker (.assign (.variable `rank) (.integer pe.val))).reads f1 = ∅ ∧
      (stmtFx a.worker (.assign (.variable `rank) (.integer pe.val))).writes f1 = ∅ := by
    intro τ f1
    have hev : TileLang.Expr.eval f1 (.integer pe.val) = .ok (.integer pe.val) := by
      rw [TileLang.Expr.eval]; simp only [hpe_lt, ↓reduceIte]; rfl
    refine ⟨?_, ?_, ?_⟩
    · simp only [stmtFx, stepFx, TileLang.Expr.step, hev]; rfl
    · simp [stmtFx, stepFx, TileLang.Expr.stepReads, TileLang.Expr.evalReads]
    · simp [stmtFx, stepFx, TileLang.Expr.stepWrites]
  have hpend0 : p0.pending = none := rfl
  have heff : ∀ τ, (effectWithP2P a.worker p0).run (p0.frame τ) =
      .ok ((postPrefixCursor numBlocks block_M threads pe bx).frame τ) := by
    intro τ
    have h1 := (hstep1 τ).1
    have h2 := (hstep2 τ).1
    unfold effectWithP2P
    rw [hpref0]
    simp only [hpend0, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
    rw [h1]
    simp only [h2]
  have hrw : ∀ τ, (effectWithP2P a.worker p0).reads (p0.frame τ) = ∅ ∧
      (effectWithP2P a.worker p0).writes (p0.frame τ) = ∅ := by
    intro τ
    have h1 := hstep1 τ
    have h2 := hstep2 τ
    unfold effectWithP2P
    rw [hpref0]
    refine ⟨?_, ?_⟩
    · simp only [hpend0, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, h1.1, h1.2.1, h2.1, h2.2.1,
        Set.empty_union]
    · simp only [hpend0, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, h1.1, h1.2.2, h2.1, h2.2.2,
        Set.empty_union]
  exact ⟨hstart, heff, hrw, rfl⟩

/-- **Symbolic multi-step `T.get_block` load-then-store pair** on `postPrefixCursor`:
for any thread `t < threads` and any owned index `off = (GetBlockCut.elems threads 4 block_M t)[j]`,
`cutAfterWithP2P` emits the exact plain load from `srcAddr (peer pe) (blockIndex block_M bx off)`
and then (for every `PutCut.toScalar`-supported `cell`) the exact plain store of `cell` to
`dstAddr pe (blockIndex block_M bx off)`, either advancing to step `2 * j + 2` or finishing
`T.get_block` at `[promotedFenceSysStmt]` with `PutCut.reserved` bindings cleared. -/
theorem p2pGenLaunch_getBlock_pair_step (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (j off : Nat)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2^31)
    (hoff : (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off) :
    let a := p2pScaleArgs numBlocks block_M threads pe bx t
    let q0 := postPrefixCursor numBlocks block_M threads pe bx
    let q := { q0 with names := PutCut.bind (2 * j) none (PutCut.clear q0.names) }
    ∃ k1, cutAfterWithP2P a.worker q a.signalRegion (q.frame (.single default)) =
      .ok (.emitGroup
        ⟨a.threadAgent, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
          .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v →
        ∃ p1, k1 [some cell] = .ok p1 ∧
          codeWithP2P p1 = [] ∧
          p1.pending = none ∧
          (∀ σ, afterWithP2P a.worker p1 σ = .ok (p1.frame σ)) ∧
          ∀ σ, ∃ k2, cutAfterWithP2P a.worker p1 a.signalRegion (p1.frame σ) =
            .ok (.emitGroup
              ⟨a.threadAgent, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
                .store cell⟩ [] k2) ∧
            ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
              (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
                p2 = { q0 with names := PutCut.bind (2 * j + 2) none (PutCut.clear q0.names) }
              else
                p2 = { q0 with names := PutCut.clear q0.names, todo := [promotedFenceSysStmt] }) := by
  intro a q0 q
  have hplan := postPrefix_getBlockPlan numBlocks block_M threads pe bx t hb halign hlim
  have hag : a.worker.agent = p2pThreadAgent pe bx.val t.val := by
    rw [ScaleArgs.worker_agent, p2pScaleArgs_threadAgent]
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hB : SyncCut.threadsOf q.names = .ok threads := by
    have hlk : q.names.lookup SyncCut.threadsName = some (.integer threads) := rfl
    simp [SyncCut.threadsOf, hlk, hth0]
  have hstep : PutCut.stepOf q.names = .ok (2 * j) := rfl
  have hclear_q : PutCut.clear q.names = PutCut.clear q0.names := rfl
  have hqDone_plan : (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone.getBlockPlan
      a.worker.agent promotedGetBlockArgs =
      .ok ({ src := srcAddr (peer pe) (blockIndex block_M bx.val 0),
             dst := dstAddr pe (blockIndex block_M bx.val 0),
             size := block_M }, 4) := by
    rw [hag]
    have hcongr := Cursor.getBlockPlan_congr
      (q := (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone)
      (q' := q0.putDone) (p2pThreadAgent pe bx.val t.val) promotedGetBlockArgs
      (by simp [Cursor.putDone, Cursor.start, Cursor.frame, hclear_q]) rfl rfl
    rw [hcongr]
    exact hplan
  have hshiftSrc : PutCut.shift (srcAddr (peer pe) (blockIndex block_M bx.val 0)) off =
      srcAddr (peer pe) (blockIndex block_M bx.val off) := by
    simp [PutCut.shift, srcAddr, blockIndex]
  have hshiftDst : PutCut.shift (dstAddr pe (blockIndex block_M bx.val 0)) off =
      dstAddr pe (blockIndex block_M bx.val off) := by
    simp [PutCut.shift, dstAddr, blockIndex]
  have hcut1 : cutAfterWithP2P a.worker q a.signalRegion (q.frame (.single default)) =
      .ok (.emitGroup
        ⟨a.threadAgent, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
          .noValue⟩ []
        (PutCut.loadResult ((Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt (2 * j + 1)))) := by
    change resolveCutWithP2P (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a.worker.agent a.signalRegion = _
    rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock]
    unfold Cursor.resolveGetBlock
    rw [hag] at hqDone_plan ⊢
    simp only [p2pThreadAgent, bind, Except.bind, Cursor.start, Cursor.frame, hB, t.isLt, ↓reduceIte,
      hstep]
    change (do
      let (P, c) ← (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone.getBlockPlan
        (p2pThreadAgent pe bx.val t.val) promotedGetBlockArgs
      GetBlockCut.step (p2pThreadAgent pe bx.val t.val) P
        (GetBlockCut.elems threads c P.size t.val) (2 * j) (q.names.lookup PutCut.valueName)
        ((Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt)
        (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone) = _
    rw [hqDone_plan]
    simp only [bind, Except.bind]
    have hsl := GetBlockCut.step_load
      (a := p2pThreadAgent pe bx.val t.val)
      (P := { src := srcAddr (peer pe) (blockIndex block_M bx.val 0),
              dst := dstAddr pe (blockIndex block_M bx.val 0),
              size := block_M })
      (es := GetBlockCut.elems threads 4 block_M t.val)
      (j := j) (i := off)
      (value := q.names.lookup PutCut.valueName)
      (again := (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt)
      (done := (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putDone)
      hoff
    rw [hsl, hshiftSrc, p2pScaleArgs_threadAgent]; rfl
  refine ⟨_, hcut1, fun cell v hv => ?_⟩
  let p1 := (Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putNext
    promotedGetBlockStmt (2 * j + 1) (some v)
  have hk1 : PutCut.loadResult
      ((Cursor.start (q.frame (.single default)) [promotedFenceSysStmt] []).putNext
        promotedGetBlockStmt (2 * j + 1)) [some cell] = .ok p1 := by
    simp [PutCut.loadResult, hv, p1]
  have hcode1 : codeWithP2P p1 = [] := rfl
  have hpend1 : p1.pending = none := rfl
  have hafter1 : ∀ σ, afterWithP2P a.worker p1 σ = .ok (p1.frame σ) := fun σ => by
    simp [afterWithP2P, effectWithP2P, localPrefixWithP2P, hcode1, Macro.anyNestedList, hpend1,
      LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  refine ⟨p1, hk1, hcode1, hpend1, hafter1, fun σ => ?_⟩
  have hB1 : SyncCut.threadsOf p1.names = .ok threads := by
    have hlk : p1.names.lookup SyncCut.threadsName = some (.integer threads) := rfl
    simp [SyncCut.threadsOf, hlk, hth0]
  have hstep1 : PutCut.stepOf p1.names = .ok (2 * j + 1) := rfl
  have hval1 : p1.names.lookup PutCut.valueName = some v := rfl
  have hclear1 : PutCut.clear p1.names = PutCut.clear q0.names := rfl
  have hp1Done_plan : (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putDone.getBlockPlan
      a.worker.agent promotedGetBlockArgs =
      .ok ({ src := srcAddr (peer pe) (blockIndex block_M bx.val 0),
             dst := dstAddr pe (blockIndex block_M bx.val 0),
             size := block_M }, 4) := by
    rw [hag]
    have hcongr := Cursor.getBlockPlan_congr
      (q := (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putDone)
      (q' := q0.putDone) (p2pThreadAgent pe bx.val t.val) promotedGetBlockArgs
      (by simp [Cursor.putDone, Cursor.start, Cursor.frame, hclear1]) rfl rfl
    rw [hcongr]
    exact hplan
  have hcut2 : cutAfterWithP2P a.worker p1 a.signalRegion (p1.frame σ) =
      .ok (.emitGroup
        ⟨a.threadAgent, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
          .store cell⟩ []
        fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
          (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt (2 * j + 2) none
        else
          (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putDone)) := by
    change resolveCutWithP2P (Cursor.start (p1.frame σ) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a.worker.agent a.signalRegion = _
    rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock]
    unfold Cursor.resolveGetBlock
    rw [hag] at hp1Done_plan ⊢
    simp only [p2pThreadAgent, bind, Except.bind, Cursor.start, Cursor.frame, hB1, t.isLt, ↓reduceIte,
      hstep1, hval1]
    change (do
      let (P, c) ← (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putDone.getBlockPlan
        (p2pThreadAgent pe bx.val t.val) promotedGetBlockArgs
      GetBlockCut.step (p2pThreadAgent pe bx.val t.val) P
        (GetBlockCut.elems threads c P.size t.val) (2 * j + 1) (some v)
        ((Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt)
        (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putDone) = _
    rw [hp1Done_plan]
    simp only [bind, Except.bind]
    have hss := GetBlockCut.step_store
      (a := p2pThreadAgent pe bx.val t.val)
      (P := { src := srcAddr (peer pe) (blockIndex block_M bx.val 0),
              dst := dstAddr pe (blockIndex block_M bx.val 0),
              size := block_M })
      (es := GetBlockCut.elems threads 4 block_M t.val)
      (j := j) (i := off)
      (v := v) (x := cell)
      (again := (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt)
      (done := (Cursor.start (p1.frame σ) [promotedFenceSysStmt] []).putDone)
      hoff (PutCut.ofScalar_toScalar hv)
    rw [hss, hshiftDst, p2pScaleArgs_threadAgent]; rfl
  refine ⟨_, hcut2, fun _ => ⟨_, rfl, ?_⟩⟩
  split <;> rfl

/-- **Symbolic trailing `T.fence_sys()` and clean `.finish`**: after `T.get_block` finishes at
`todo = [promotedFenceSysStmt]`, `cutAfterWithP2P` emits `.fence .plain` (W6) and resumes at
`todo = []`, where the next `cutAfterWithP2P` returns `.ok .finish`. Under W6, `T.fence_sys()`
modeled as `.fence .plain` is weaker than the pin's `acq_rel` system-scope fence. -/
theorem p2pGenLaunch_fence_and_finish (a : ScaleArgs) (names : List (Name × TileLang.Expr.Scalar))
    (fixed : List Name) (σ : DistState) :
    let qF : Cursor := ⟨names, fixed, none, [promotedFenceSysStmt], [], none, none⟩
    codeWithP2P qF = [] ∧
    afterWithP2P a.worker qF σ = .ok (qF.frame σ) ∧
    ∃ kF, cutAfterWithP2P a.worker qF a.signalRegion (qF.frame σ) =
      .ok (.emitGroup ⟨a.threadAgent, .fence .plain, .noValue⟩ [] kF) ∧
      ∀ ws, ∃ qDone, kF ws = .ok qDone ∧
        qDone.todo = [] ∧
        codeWithP2P qDone = [] ∧
        afterWithP2P a.worker qDone σ = .ok (qDone.frame σ) ∧
        cutAfterWithP2P a.worker qDone a.signalRegion (qDone.frame σ) = .ok .finish := by
  intro qF
  refine ⟨rfl, ?_, fun _ => .ok ⟨names, fixed, none, [], [], none, none⟩, rfl, fun _ => ⟨_, rfl, rfl, rfl, ?_, rfl⟩⟩
  · simp [afterWithP2P, effectWithP2P, localPrefixWithP2P, codeWithP2P, qF, promotedFenceSysStmt,
      siteWithP2P, Macro.anyNestedList, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  · simp [afterWithP2P, effectWithP2P, localPrefixWithP2P, codeWithP2P, Macro.anyNestedList,
      LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

/-- **Symbolic event-for-event agreement between `p2pGenLaunch`, `References.P2PGetBlock.program`,
and `bench/tilelang/p2p/Correct.lean`**: for every rank `pe : Fin 2`, CTA `bx : Fin numBlocks`,
thread `t : Fin threads`, and owned element `off = (GetBlockCut.elems threads 4 block_M t)[j]`,
the load, store, and fence events emitted by `p2pGenLaunch` match BOTH:
1. the direct §5.5 lowering of `References.P2PGetBlock.program` (`lowerParsedCall`), AND
2. the hand-written S4 model `TileScaleP2P.stepNext` in `bench/tilelang/p2p/Correct.lean`. -/
theorem genLaunch_event_matches_correct_and_program (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (j off : Nat)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2^31)
    (hoff : (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off)
    (cell : MemCell) (v : TileLang.Expr.Scalar) (hv : PutCut.toScalar cell = some v) (σ : DistState) :
    let a := p2pScaleArgs numBlocks block_M threads pe bx t
    let ctaA := ctaAgent pe bx.val
    let q0 := postPrefixCursor numBlocks block_M threads pe bx
    let q := { q0 with names := PutCut.bind (2 * j) none (PutCut.clear q0.names) }
    let qF : Cursor := ⟨PutCut.clear q0.names, q0.fixed, none, [promotedFenceSysStmt], [], none, none⟩
    ∃ lanes loadEv storeEv fenceEv k1 p1 k2 kF kL kS kCF,
      (programInvokes References.P2PGetBlock.program).map
        (fun c => lowerParsedCall c pe.val bx.val block_M ctaA) =
        [some (.lanes lanes), some (.events [fenceEv])] ∧
      lanes[off]? = some [loadEv, storeEv] ∧
      cutAfterWithP2P a.worker q a.signalRegion (q.frame (.single default)) =
        .ok (.emitGroup ⟨a.threadAgent, loadEv, .noValue⟩ [] k1) ∧
      k1 [some cell] = .ok p1 ∧
      cutAfterWithP2P a.worker p1 a.signalRegion (p1.frame σ) =
        .ok (.emitGroup ⟨a.threadAgent, storeEv, .store cell⟩ [] k2) ∧
      cutAfterWithP2P a.worker qF a.signalRegion (qF.frame σ) =
        .ok (.emitGroup ⟨a.threadAgent, fenceEv, .noValue⟩ [] kF) ∧
      TileScaleP2P.stepNext block_M ctaA (.load pe bx.val off) =
        .emitGroup ⟨ctaA, loadEv, .noValue⟩ [] kL ∧
      TileScaleP2P.stepNext block_M ctaA (.store pe bx.val off cell) =
        .emitGroup ⟨ctaA, storeEv, .store cell⟩ [] kS ∧
      TileScaleP2P.stepNext block_M ctaA (.fence pe bx.val) =
        .emitGroup ⟨ctaA, fenceEv, .noValue⟩ [] kCF := by
  intro a ctaA q0 q qF
  have hoff_mem : off ∈ GetBlockCut.elems threads 4 block_M t.val := List.mem_of_getElem? hoff
  have hoff_lt : off < block_M := GetBlockCut.elems_lt hoff_mem
  obtain ⟨lanes, loadEv, storeEv, fenceEv, hlow, _, hlane, ⟨kL, hSL⟩, ⟨kS, hSS⟩, ⟨kCF, hSF⟩⟩ :=
    TileScaleP2P.stepNext_matches_program_lowering pe bx.val block_M off hoff_lt cell
  obtain ⟨k1, hcut1, hcont1⟩ :=
    p2pGenLaunch_getBlock_pair_step numBlocks block_M threads pe bx t j off hb halign hlim hoff
  obtain ⟨p1, hk1, _, _, _, hcont2⟩ := hcont1 cell v hv
  obtain ⟨k2, hcut2, _⟩ := hcont2 σ
  obtain ⟨_, _, kF, hcutF, _⟩ := p2pGenLaunch_fence_and_finish a (PutCut.clear q0.names) q0.fixed σ
  have hloadEq : loadEv = .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain := by
    simp only [TileScaleP2P.stepNext, hoff_lt, ↓reduceIte] at hSL
    cases hSL; rfl
  have hstoreEq : storeEv = .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain := by
    simp only [TileScaleP2P.stepNext] at hSS
    cases hSS; rfl
  have hfenceEq : fenceEv = .fence .plain := by
    simp only [TileScaleP2P.stepNext] at hSF
    cases hSF; rfl
  rw [← hloadEq] at hcut1
  rw [← hstoreEq] at hcut2
  rw [← hfenceEq] at hcutF
  exact ⟨lanes, loadEv, storeEv, fenceEv, k1, p1, k2, kF, kL, kS, kCF,
    hlow, hlane, hcut1, hk1, hcut2, hcutF, hSL, hSS, hSF⟩

/-- **Symbolic partition & ownership agreement with `Correct.lean`**: across all
`pe : Fin 2`, `bx : Fin numBlocks`, and `t : Fin threads` (`0 < threads`, `0 < block_M`,
exact grid `M = numBlocks * block_M` with `M mod block_M = 0`),
the per-thread 16-byte chunk destination sets of `p2pGenLaunch` are pairwise disjoint and cover
exactly `TileScaleP2P.IsTouched numBlocks block_M` (`dst[0 .. numBlocks * block_M)` on both ranks). -/
theorem genLaunch_partition_matches_correct_post (numBlocks block_M threads : Nat)
    (hb : 0 < block_M) (hth : 0 < threads) :
    (∀ addr,
      (∃ pe : Fin 2, ∃ bx : Fin numBlocks, ∃ t : Fin threads,
        ∃ off ∈ GetBlockCut.elems threads 4 block_M t.val,
          addr = dstAddr pe (blockIndex block_M bx.val off)) ↔
      TileScaleP2P.IsTouched numBlocks block_M addr) ∧
    (∀ (pe₁ pe₂ : Fin 2) (bx₁ bx₂ : Fin numBlocks) (t₁ t₂ : Fin threads) (off₁ off₂ : Nat),
      off₁ ∈ GetBlockCut.elems threads 4 block_M t₁.val →
      off₂ ∈ GetBlockCut.elems threads 4 block_M t₂.val →
      dstAddr pe₁ (blockIndex block_M bx₁.val off₁) =
        dstAddr pe₂ (blockIndex block_M bx₂.val off₂) →
      pe₁ = pe₂ ∧ bx₁ = bx₂ ∧ t₁ = t₂ ∧ off₁ = off₂) ∧
    (∀ (i : Nat), i < numBlocks * block_M →
      ∃! p : Fin numBlocks × Fin threads × Nat,
        p.2.2 ∈ GetBlockCut.elems threads 4 block_M p.2.1.val ∧
        blockIndex block_M p.1.val p.2.2 = i) := by
  refine ⟨fun addr => ?_, ?_, ?_⟩
  · constructor
    · rintro ⟨pe, bx, t, off, hoff, rfl⟩
      exact ⟨pe, bx.val, bx.isLt, off, GetBlockCut.elems_lt hoff, rfl⟩
    · rintro ⟨pe, bx, hbx, off, hoff, rfl⟩
      obtain ⟨t, ⟨ht, hmem⟩, _⟩ := GetBlockCut.elems_complete (c := 4) hth hoff
      exact ⟨pe, ⟨bx, hbx⟩, ⟨t, ht⟩, off, hmem, rfl⟩
  · intro pe₁ pe₂ bx₁ bx₂ t₁ t₂ off₁ off₂ h1 h2 heq
    obtain ⟨hpe, hidx⟩ := dstAddr_inj heq
    obtain ⟨hbx, hoff⟩ := blockIndex_inj (GetBlockCut.elems_lt h1) (GetBlockCut.elems_lt h2) hidx
    subst hpe
    have hbxFin : bx₁ = bx₂ := Fin.ext hbx
    subst hbxFin
    subst hoff
    have ht : t₁ = t₂ := by
      by_contra hne
      exact GetBlockCut.elems_disjoint (fun hv => hne (Fin.ext hv)) h1 h2
    exact ⟨rfl, rfl, ht, rfl⟩
  · intro i hi
    let bx : Fin numBlocks := ⟨i / block_M, (Nat.div_lt_iff_lt_mul hb).mpr hi⟩
    let off : Nat := i % block_M
    have hoff : off < block_M := Nat.mod_lt i hb
    obtain ⟨t, ⟨ht, hmem⟩, htuniq⟩ := GetBlockCut.elems_complete (c := 4) hth hoff
    have hidx : blockIndex block_M bx.val off = i := by
      dsimp only [blockIndex, bx, off]
      rw [Nat.mul_comm (i / block_M) block_M]
      exact Nat.div_add_mod i block_M
    refine ⟨(bx, ⟨t, ht⟩, off), ⟨hmem, hidx⟩, ?_⟩
    rintro ⟨bx', t', off'⟩ ⟨hmem', hidx'⟩
    have heq : blockIndex block_M bx'.val off' = blockIndex block_M bx.val off :=
      hidx'.trans hidx.symm
    obtain ⟨hbx', hoff'⟩ := blockIndex_inj (GetBlockCut.elems_lt hmem') hoff heq
    have hbxEq : bx' = bx := Fin.ext hbx'
    subst hbxEq
    subst hoff'
    have ht' : t'.val = t := htuniq t'.val ⟨t'.isLt, hmem'⟩
    have htEq : t' = ⟨t, ht⟩ := Fin.ext ht'
    subst htEq
    rfl

/-! ## 4. Concrete multi-thread positive witnesses & S4 `Dist.Run` + `Complete` witness -/

/-- Drive a worker through `programWithP2P` for a list of fire return values, collecting the
emitted `(Event, AccessValue)` sequence and whether the cursor reached `.finish`. -/
noncomputable def traceP2P (w : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (σ : DistState) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Bool
  | [], p =>
    match (effectWithP2P w p).run (p.frame σ) >>= cutAfterWithP2P w p layout with
    | .ok .finish => ([], Bool.true)
    | _ => ([], Bool.false)
  | vs :: rest, p =>
    match (effectWithP2P w p).run (p.frame σ) >>= cutAfterWithP2P w p layout with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) =>
      match k vs with
      | .ok p' => let r := traceP2P w layout σ rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], Bool.false)
    | _ => ([], Bool.false)

/-- Concrete initial two-rank `DistState` with distinct `int`-tagged cells (all supported by
`PutCut.toScalar`) in rank 0 `"src"` (`100 + off`), rank 1 `"src"` (`200 + off`), and `0` in `"dst"`. -/
def genWitnessInit : DistState where
  numRanks := 2
  cell addr :=
    if addr.region = "src" then
      match addr.space with
      | .global 0 => .of .int (100 + Int.ofNat addr.offset)
      | .global 1 => .of .int (200 + Int.ofNat addr.offset)
      | _ => .of .int 0
    else .of .int 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

private def iCell (k : Int) : Option MemCell := some (.of .int k)

/-- **Positive witness 1 (multi-CTA, multi-thread chunk ownership, both ranks & peers)**:
for `numBlocks = 2, block_M = 8, threads = 2` (`M = 16`, 4 float32 elements per 16-byte chunk):
- Thread 0 owns `[0, 1, 2, 3]` and Thread 1 owns `[4, 5, 6, 7]`.
- On rank 0 CTA 0, thread 0 pulls `src[0..3]` from peer rank 1 to `dst[0..3]` on rank 0,
  emits `.fence .plain`, and terminates cleanly (`.finish`); thread 1 pulls `src[4..7]` from
  peer rank 1 to `dst[4..7]` on rank 0, emits `.fence .plain`, and terminates cleanly.
- On rank 1 CTA 1, thread 0 pulls `src[8..11]` from peer rank 0 to `dst[8..11]` on rank 1,
  emits `.fence .plain`, and terminates cleanly; thread 1 pulls `src[12..15]` from peer rank 0
  to `dst[12..15]` on rank 1, emits `.fence .plain`, and terminates cleanly. -/
theorem witness_multithread_multicta_traces :
    let L := p2pGenLaunch 2 8 2 Examples.writes genWitnessInit
    let a00 := p2pScaleArgs 2 8 2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    let a01 := p2pScaleArgs 2 8 2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
    let a10 := p2pScaleArgs 2 8 2 ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩
    let a11 := p2pScaleArgs 2 8 2 ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩
    GetBlockCut.elems 2 4 8 0 = [0, 1, 2, 3] ∧
    GetBlockCut.elems 2 4 8 1 = [4, 5, 6, 7] ∧
    (∃ p00, L.start a00.threadAgent = some (.ok p00) ∧
      traceP2P a00.worker a00.signalRegion genWitnessInit
        [[iCell 200], [], [iCell 201], [], [iCell 202], [], [iCell 203], [], []] p00 =
        ([(.access .load ⟨.global 1, ⟨"src"⟩, 0⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 0⟩ .plain, .store (.of .int 200)),
          (.access .load ⟨.global 1, ⟨"src"⟩, 1⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 1⟩ .plain, .store (.of .int 201)),
          (.access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 2⟩ .plain, .store (.of .int 202)),
          (.access .load ⟨.global 1, ⟨"src"⟩, 3⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 3⟩ .plain, .store (.of .int 203)),
          (.fence .plain, .noValue)], Bool.true)) ∧
    (∃ p01, L.start a01.threadAgent = some (.ok p01) ∧
      traceP2P a01.worker a01.signalRegion genWitnessInit
        [[iCell 204], [], [iCell 205], [], [iCell 206], [], [iCell 207], [], []] p01 =
        ([(.access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 4⟩ .plain, .store (.of .int 204)),
          (.access .load ⟨.global 1, ⟨"src"⟩, 5⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 5⟩ .plain, .store (.of .int 205)),
          (.access .load ⟨.global 1, ⟨"src"⟩, 6⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 6⟩ .plain, .store (.of .int 206)),
          (.access .load ⟨.global 1, ⟨"src"⟩, 7⟩ .plain, .noValue),
          (.access .store ⟨.global 0, ⟨"dst"⟩, 7⟩ .plain, .store (.of .int 207)),
          (.fence .plain, .noValue)], Bool.true)) ∧
    (∃ p10, L.start a10.threadAgent = some (.ok p10) ∧
      traceP2P a10.worker a10.signalRegion genWitnessInit
        [[iCell 108], [], [iCell 109], [], [iCell 110], [], [iCell 111], [], []] p10 =
        ([(.access .load ⟨.global 0, ⟨"src"⟩, 8⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 8⟩ .plain, .store (.of .int 108)),
          (.access .load ⟨.global 0, ⟨"src"⟩, 9⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 9⟩ .plain, .store (.of .int 109)),
          (.access .load ⟨.global 0, ⟨"src"⟩, 10⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 10⟩ .plain, .store (.of .int 110)),
          (.access .load ⟨.global 0, ⟨"src"⟩, 11⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 11⟩ .plain, .store (.of .int 111)),
          (.fence .plain, .noValue)], Bool.true)) ∧
    (∃ p11, L.start a11.threadAgent = some (.ok p11) ∧
      traceP2P a11.worker a11.signalRegion genWitnessInit
        [[iCell 112], [], [iCell 113], [], [iCell 114], [], [iCell 115], [], []] p11 =
        ([(.access .load ⟨.global 0, ⟨"src"⟩, 12⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 12⟩ .plain, .store (.of .int 112)),
          (.access .load ⟨.global 0, ⟨"src"⟩, 13⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 13⟩ .plain, .store (.of .int 113)),
          (.access .load ⟨.global 0, ⟨"src"⟩, 14⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 14⟩ .plain, .store (.of .int 114)),
          (.access .load ⟨.global 0, ⟨"src"⟩, 15⟩ .plain, .noValue),
          (.access .store ⟨.global 1, ⟨"dst"⟩, 15⟩ .plain, .store (.of .int 115)),
          (.fence .plain, .noValue)], Bool.true)) := by
  refine ⟨by decide, by decide, ?_, ?_, ?_, ?_⟩
  · refine ⟨_, by rfl', by rfl'⟩
  · refine ⟨_, by rfl', by rfl'⟩
  · refine ⟨_, by rfl', by rfl'⟩
  · refine ⟨_, by rfl', by rfl'⟩

/-- **Positive witness 2 (`GetBlockCut.dropEmpty` for empty threads)**:
at `block_M = 4, threads = 2`, thread 0 owns `[0, 1, 2, 3]` while thread 1 owns `[]`.
`GetBlockCut.dropEmpty` keeps `T.get_block` on thread 0 and drops it on thread 1, allowing
thread 1 to execute `rank = T.get_rank()`, emit `T.fence_sys()` (`.fence .plain`), and finish. -/
theorem witness_dropEmpty_thread1 :
    let a1 := p2pScaleArgs 1 4 2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
    let f0 := (postPrefixCursor 1 4 2 ⟨0, by decide⟩ ⟨0, by decide⟩).frame genWitnessInit
    let f1 := (postPrefixCursor 1 4 2 ⟨0, by decide⟩ ⟨0, by decide⟩).frame genWitnessInit
    GetBlockCut.elems 2 4 4 0 = [0, 1, 2, 3] ∧
    GetBlockCut.elems 2 4 4 1 = [] ∧
    GetBlockCut.dropEmpty 2 0 f0 promotedBody = promotedBody ∧
    GetBlockCut.dropEmpty 2 1 f1 promotedBody =
      [.assign (.variable `rank) (.call `T.get_rank []), promotedFenceSysStmt] ∧
    traceP2P a1.worker a1.signalRegion genWitnessInit [[]]
      { postPrefixCursor 1 4 2 ⟨0, by decide⟩ ⟨0, by decide⟩ with
        todo := [promotedFenceSysStmt] } =
      ([(.fence .plain, .noValue)], Bool.true) := by
  refine ⟨by decide, by decide, by rfl', by rfl', by rfl'⟩

/-! ### Concrete S4 `Dist.Run` + `Complete` execution witness on `p2pGenLaunch 1 8 2` -/

private theorem no_inFlight_of_no_init {h : History}
    (hno : ∀ occ ∈ h, ∀ a tr, occ.event? ≠ some (a, .initiate tr)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨tr, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    rcases x with ⟨a, ev⟩
    simp only at heq
    subst heq
    exact hno occ hocc a tr hev
  simp only [Transfer.pending, hzero, Nat.zero_sub] at hpos
  omega

private theorem run_trans {P : Type} {l : Dist.Launch P} {s t u : Config P}
    {cs1 cs2 : Schedule} (r1 : Run l s cs1 t) (r2 : Run l t cs2 u) :
    Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => exact r2
  | cons mv _ ih => exact .cons mv (ih r2)

/-- Helper: execute one empty-prefix segment step of `programWithP2P` when `effectWithP2P`
is identity on `mem` with empty reads/writes and `cutAfterWithP2P` succeeds with `nx`. -/
private theorem seg_step_p2p {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {mem : DistState} {f : TileLang.Expr.Frame} {nx : Next (Except String Cursor)}
    (heff : (effectWithP2P ctx p).run (p.frame mem) = .ok f)
    (hfmem : f.memory = mem)
    (hreads : (effectWithP2P ctx p).reads (p.frame mem) = ∅)
    (hwrites : (effectWithP2P ctx p).writes (p.frame mem) = ∅)
    (hcut : cutAfterWithP2P ctx p layout f = .ok nx) :
    ((programWithP2P ctx layout).segment (.ok p)).agent = ctx.agent ∧
    ((programWithP2P ctx layout).segment (.ok p)).run mem = some mem ∧
    ((programWithP2P ctx layout).segment (.ok p)).reads mem = ∅ ∧
    ((programWithP2P ctx layout).segment (.ok p)).writes mem = ∅ ∧
    (programWithP2P ctx layout).next (.ok p) mem = nx := by
  have hfr : { p.frame (.single default) with memory := mem } = p.frame mem := rfl
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · change ((checkedEffectWithP2P ctx p layout).run (p.frame mem)).toOption.map (·.memory) = some mem
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heff, hcut, hfmem,
      Option.map, Except.toOption]
  · change (checkedEffectWithP2P ctx p layout).reads (p.frame mem) = ∅
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, hreads, heff, hcut, Set.union_empty,
      Set.empty_union]
  · change (checkedEffectWithP2P ctx p layout).writes (p.frame mem) = ∅
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, hwrites, heff, hcut, Set.union_empty,
      Set.empty_union]
  · show (((effectWithP2P ctx p).run (p.frame mem) >>= cutAfterWithP2P ctx p layout).toOption.getD .finish) = nx
    rw [heff]
    show ((cutAfterWithP2P ctx p layout f).toOption.getD .finish) = nx
    rw [hcut]; rfl

private theorem empty_effect_p2p {ctx : Worker} {p : Cursor}
    (hcode : codeWithP2P p = []) (hpend : p.pending = none) (σ : DistState) :
    (effectWithP2P ctx p).run (p.frame σ) = .ok (p.frame σ) ∧
    (effectWithP2P ctx p).reads (p.frame σ) = ∅ ∧
    (effectWithP2P ctx p).writes (p.frame σ) = ∅ := by
  have hpref : localPrefixWithP2P p = .ok [] := by
    simp [localPrefixWithP2P, hcode, Macro.anyNestedList]
  refine ⟨?_, ?_, ?_⟩
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]

/-- Helper: execute one full element pair (plain load + plain store) for thread `a` in `Dist.Run`. -/
private theorem run_one_pair {numBlocks block_M threads : Nat} {w : CellWrites} {σ0 : DistState}
    {pe : Fin 2} {bx : Fin numBlocks} {t : Fin threads} {j off : Nat}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2^31)
    (hoff : (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off)
    {c : Config (Except String Cursor)}
    (hpend : c.pending = [])
    (hnoinit : ∀ occ ∈ c.history, ∀ ag tr, occ.event? ≠ some (ag, .initiate tr))
    (hsrc_cell : ∃ v, PutCut.toScalar (c.mem.cell (srcAddr (peer pe) (blockIndex block_M bx.val off))) = some v)
    (hpc : c.pc (p2pThreadAgent pe bx.val t.val) =
      some (.ready (.ok
        { postPrefixCursor numBlocks block_M threads pe bx with
          names := PutCut.bind (2 * j) none
            (PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names) }))) :
    let L := p2pGenLaunch numBlocks block_M threads w σ0
    let ag := p2pThreadAgent pe bx.val t.val
    let q0 := postPrefixCursor numBlocks block_M threads pe bx
    let srcA := srcAddr (peer pe) (blockIndex block_M bx.val off)
    let dstA := dstAddr pe (blockIndex block_M bx.val off)
    let nextCur : Cursor :=
      if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
        { q0 with names := PutCut.bind (2 * j + 2) none (PutCut.clear q0.names) }
      else
        { q0 with names := PutCut.clear q0.names, todo := [promotedFenceSysStmt] }
    ∃ cs u, Run L c cs u ∧
      u.pending = [] ∧
      (∀ occ ∈ u.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr)) ∧
      u.mem = w.put c.mem dstA (c.mem.cell srcA) ∧
      u.pc = Function.update c.pc ag (some (.ready (.ok nextCur))) := by
  intro L ag q0 srcA dstA nextCur
  let a := p2pScaleArgs numBlocks block_M threads pe bx t
  let q := { q0 with names := PutCut.bind (2 * j) none (PutCut.clear q0.names) }
  have hag : a.threadAgent = ag := p2pScaleArgs_threadAgent numBlocks block_M threads pe bx t
  have hprog : L.program ag = programWithP2P a.worker a.signalRegion := by
    have hat : p2pThreads numBlocks block_M threads ag = some a :=
      p2pThreads_at numBlocks block_M threads pe bx t
    change (threadLaunchWithP2P (p2pEnv w) σ0 (p2pThreads numBlocks block_M threads) launchBody []).program ag = _
    simp only [threadLaunchWithP2P, hat, hag, ↓reduceIte]
  obtain ⟨k1, hcut1, hcont1⟩ :=
    p2pGenLaunch_getBlock_pair_step numBlocks block_M threads pe bx t j off hb halign hlim hoff
  obtain ⟨v, hv⟩ := hsrc_cell
  obtain ⟨p1, hk1, hcode1, hpend1, _, hcont2⟩ := hcont1 (c.mem.cell srcA) v hv
  obtain ⟨k2, hcut2, hcont3⟩ := hcont2 c.mem
  obtain ⟨p2, hk2, hp2_eq⟩ := hcont3 [none]
  -- Step 1: segment before load
  have heff0 := empty_effect_p2p (ctx := a.worker) (p := q) rfl rfl c.mem
  have hcut1_mem : cutAfterWithP2P a.worker q a.signalRegion (q.frame c.mem) =
      .ok (.emitGroup ⟨ag, .access .load srcA .plain, .noValue⟩ [] k1) := by
    rw [← hag]
    exact (cutAfterWithP2P_memory a.worker q a.signalRegion (q.frame (.single default)) c.mem).trans hcut1
  obtain ⟨hseg0_ag, hseg0_run, hseg0_r, hseg0_w, hnext0⟩ :=
    seg_step_p2p heff0.1 rfl heff0.2.1 heff0.2.2 hcut1_mem
  rw [ScaleArgs.worker_agent, hag] at hseg0_ag
  let c1 : Config (Except String Cursor) :=
    { c with
      history := c.history ++ [.segment ag ∅ ∅]
      pc := Function.update c.pc ag (some (.waiting ⟨ag, .access .load srcA .plain, .noValue⟩ [] k1)) }
  have mv1 : step L c (.agent ag) c1 := by
    have hseg := step.segment (l := L) (s := c) (a := ag) (pc := .ok q)
      (seg := (L.program ag).segment (.ok q)) (mem := c.mem)
      hpc rfl (by rw [hprog]; exact hseg0_ag)
      (fun p hp => by rw [hprog, hseg0_r, hseg0_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg0_run)
    simpa [c1, hprog, hseg0_r, hseg0_w, hnext0, Next.cursor] using hseg
  -- Step 2: fire plain load of srcA
  let c2 : Config (Except String Cursor) :=
    { c1 with
      history := c1.history ++ [.issued ag ⟨ag, .access .load srcA .plain, .noValue⟩]
      pc := Function.update c1.pc ag (some (.ready (.ok p1))) }
  have hnoinit1 : ∀ occ ∈ c1.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c1, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit occ h ag' tr
    · simp [Occurrence.event?]
  have mv2 : step L c1 (.agent ag) c2 := by
    have hfg : FireGroup L ag c1.toMachine [⟨ag, .access .load srcA .plain, .noValue⟩] c2.toMachine
        [some (c.mem.cell srcA)] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.load (s := c1.toMachine) (a := ag) (p := srcA) (m := .plain))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [srcA, srcAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, L, p2pGenLaunch,
          boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P, threadLaunch, p2pEnv,
          TileScaleP2P.isSymm]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init hnoinit1 srcA
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c1, hpend] at ho
    have hfire := step.fire (l := L) (s := c1) (a := ag)
      (h := ⟨ag, .access .load srcA .plain, .noValue⟩) (t := []) (k := k1)
      (final := c2.toMachine) (values := [some (c.mem.cell srcA)])
      (by simp [c1])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c2, hk1] using hfire
  -- Step 3: segment before store (empty)
  have heff1 := empty_effect_p2p (ctx := a.worker) (p := p1) hcode1 hpend1 c2.mem
  rw [hag] at hcut2
  obtain ⟨hseg1_ag, hseg1_run, hseg1_r, hseg1_w, hnext1⟩ :=
    seg_step_p2p heff1.1 rfl heff1.2.1 heff1.2.2 hcut2
  rw [ScaleArgs.worker_agent, hag] at hseg1_ag
  let c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment ag ∅ ∅]
      pc := Function.update c2.pc ag
        (some (.waiting ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩ [] k2)) }
  have mv3 : step L c2 (.agent ag) c3 := by
    have hseg := step.segment (l := L) (s := c2) (a := ag) (pc := .ok p1)
      (seg := (L.program ag).segment (.ok p1)) (mem := c2.mem)
      (by simp [c2]) rfl (by rw [hprog]; exact hseg1_ag)
      (fun p hp => by rw [hprog, hseg1_r, hseg1_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg1_run)
    rw [hprog, hseg1_r, hseg1_w, hnext1] at hseg
    exact hseg
  -- Step 4: fire plain store to dstA
  have hp2_next : p2 = nextCur := by
    split at hp2_eq
    · rename_i hlt; simp only [nextCur, hlt, ↓reduceIte]; exact hp2_eq
    · rename_i hlt; simp only [nextCur, hlt, ↓reduceIte]; exact hp2_eq
  let c4 : Config (Except String Cursor) :=
    { c3 with
      mem := w.put c.mem dstA (c.mem.cell srcA)
      history := c3.history ++ [.issued ag ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩]
      pc := Function.update c3.pc ag (some (.ready (.ok nextCur))) }
  have hnoinit3 : ∀ occ ∈ c3.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c3, c2, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with (h | rfl) | rfl
    · exact hnoinit1 occ h ag' tr
    · simp [Occurrence.event?]
    · simp [Occurrence.event?]
  have mv4 : step L c3 (.agent ag) c4 := by
    have hfg : FireGroup L ag c3.toMachine
        [⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩] c4.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_
        (Fire.store (s := c3.toMachine) (a := ag) (p := dstA) (m := .plain) (v := c.mem.cell srcA))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [dstA, dstAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, Agent.rankOf]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init hnoinit3 dstA
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c3, c2, c1, hpend] at ho
    have hfire := step.fire (l := L) (s := c3) (a := ag)
      (h := ⟨ag, .access .store dstA .plain, .store (c.mem.cell srcA)⟩) (t := []) (k := k2)
      (final := c4.toMachine) (values := [none])
      (by simp [c3])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c4, hk2, hp2_next] using hfire
  have hpc_eq : c4.pc = Function.update c.pc ag (some (.ready (.ok nextCur))) := by
    funext x
    by_cases hx : x = ag
    · subst hx; simp [c4]
    · simp [c4, c3, c2, c1, hx]
  have hnoinit4 : ∀ occ ∈ c4.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c4, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit3 occ h ag' tr
    · simp [Occurrence.event?]
  exact ⟨[.agent ag, .agent ag, .agent ag, .agent ag], c4,
    .cons mv1 (.cons mv2 (.cons mv3 (.cons mv4 (.nil _)))),
    hpend, hnoinit4, rfl, hpc_eq⟩

/-- Helper: execute a single thread's trailing `T.fence_sys()` and `.finish` inside `Dist.Run`. -/
private theorem run_fence_finish {numBlocks block_M threads : Nat} {w : CellWrites} {σ0 : DistState}
    {pe : Fin 2} {bx : Fin numBlocks} {t : Fin threads}
    {c : Config (Except String Cursor)}
    (hpend : c.pending = [])
    (hnoinit : ∀ occ ∈ c.history, ∀ ag tr, occ.event? ≠ some (ag, .initiate tr))
    (hpc : c.pc (p2pThreadAgent pe bx.val t.val) =
      some (.ready (.ok
        { postPrefixCursor numBlocks block_M threads pe bx with
          names := PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names
          todo := [promotedFenceSysStmt] }))) :
    let L := p2pGenLaunch numBlocks block_M threads w σ0
    let ag := p2pThreadAgent pe bx.val t.val
    ∃ cs u, Run L c cs u ∧
      u.pending = [] ∧
      (∀ occ ∈ u.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr)) ∧
      u.mem = c.mem ∧
      u.pc = Function.update c.pc ag none := by
  intro L ag
  let a := p2pScaleArgs numBlocks block_M threads pe bx t
  let q0 := postPrefixCursor numBlocks block_M threads pe bx
  let qF : Cursor := { q0 with names := PutCut.clear q0.names, todo := [promotedFenceSysStmt] }
  let qDone : Cursor := { q0 with names := PutCut.clear q0.names, todo := [] }
  have hag : a.threadAgent = ag := p2pScaleArgs_threadAgent numBlocks block_M threads pe bx t
  have hprog : L.program ag = programWithP2P a.worker a.signalRegion := by
    have hat : p2pThreads numBlocks block_M threads ag = some a :=
      p2pThreads_at numBlocks block_M threads pe bx t
    change (threadLaunchWithP2P (p2pEnv w) σ0 (p2pThreads numBlocks block_M threads) launchBody []).program ag = _
    simp only [threadLaunchWithP2P, hat, hag, ↓reduceIte]
  -- Step 1: segment before fence
  have heffF := empty_effect_p2p (ctx := a.worker) (p := qF) rfl rfl c.mem
  have hcutF : cutAfterWithP2P a.worker qF a.signalRegion (qF.frame c.mem) =
      .ok (.emitGroup ⟨ag, .fence .plain, .noValue⟩ [] (fun _ => .ok qDone)) := by
    rw [← hag]; rfl
  obtain ⟨hsegF_ag, hsegF_run, hsegF_r, hsegF_w, hnextF⟩ :=
    seg_step_p2p heffF.1 rfl heffF.2.1 heffF.2.2 hcutF
  rw [ScaleArgs.worker_agent, hag] at hsegF_ag
  let c1 : Config (Except String Cursor) :=
    { c with
      history := c.history ++ [.segment ag ∅ ∅]
      pc := Function.update c.pc ag
        (some (.waiting ⟨ag, .fence .plain, .noValue⟩ [] (fun _ => .ok qDone))) }
  have mv1 : step L c (.agent ag) c1 := by
    have hseg := step.segment (l := L) (s := c) (a := ag) (pc := .ok qF)
      (seg := (L.program ag).segment (.ok qF)) (mem := c.mem)
      hpc rfl (by rw [hprog]; exact hsegF_ag)
      (fun p hp => by rw [hprog, hsegF_r, hsegF_w] at hp; simp at hp)
      (by rw [hprog]; exact hsegF_run)
    simpa [c1, hprog, hsegF_r, hsegF_w, hnextF, Next.cursor] using hseg
  -- Step 2: fire `.fence .plain`
  let c2 : Config (Except String Cursor) :=
    { c1 with
      history := c1.history ++ [.issued ag ⟨ag, .fence .plain, .noValue⟩]
      pc := Function.update c1.pc ag (some (.ready (.ok qDone))) }
  have mv2 : step L c1 (.agent ag) c2 := by
    have hfg : FireGroup L ag c1.toMachine [⟨ag, .fence .plain, .noValue⟩] c2.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.fence _ _) (FireGroup.nil _)
      · intro k p m hacc; simp [Event.accesses] at hacc
      · intro k p m hacc; simp [Event.accesses] at hacc
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c1, hpend] at ho
    exact step.fire (l := L) (s := c1) (a := ag)
      (h := ⟨ag, .fence .plain, .noValue⟩) (t := []) (k := fun _ => .ok qDone)
      (final := c2.toMachine) (values := [none])
      (by simp [c1])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
  -- Step 3: final segment -> `.finish` (`pc = none`)
  have heffD := empty_effect_p2p (ctx := a.worker) (p := qDone) rfl rfl c2.mem
  have hcutD : cutAfterWithP2P a.worker qDone a.signalRegion (qDone.frame c2.mem) = .ok .finish := rfl
  obtain ⟨hsegD_ag, hsegD_run, hsegD_r, hsegD_w, hnextD⟩ :=
    seg_step_p2p heffD.1 rfl heffD.2.1 heffD.2.2 hcutD
  rw [ScaleArgs.worker_agent, hag] at hsegD_ag
  let c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment ag ∅ ∅]
      pc := Function.update c2.pc ag none }
  have mv3 : step L c2 (.agent ag) c3 := by
    have hseg := step.segment (l := L) (s := c2) (a := ag) (pc := .ok qDone)
      (seg := (L.program ag).segment (.ok qDone)) (mem := c2.mem)
      (by simp [c2]) rfl (by rw [hprog]; exact hsegD_ag)
      (fun p hp => by rw [hprog, hsegD_r, hsegD_w] at hp; simp at hp)
      (by rw [hprog]; exact hsegD_run)
    simpa [c3, hprog, hsegD_r, hsegD_w, hnextD, Next.cursor] using hseg
  have hpc_eq : c3.pc = Function.update c.pc ag none := by
    funext x
    by_cases hx : x = ag
    · subst hx; simp [c3]
    · simp [c3, c2, c1, hx]
  have hnoinit3 : ∀ occ ∈ c3.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c3, c2, c1, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with ((h | rfl) | rfl) | rfl
    · exact hnoinit occ h ag' tr
    · simp [Occurrence.event?]
    · simp [Occurrence.event?]
    · simp [Occurrence.event?]
  exact ⟨[.agent ag, .agent ag, .agent ag], c3, .cons mv1 (.cons mv2 (.cons mv3 (.nil _))),
    hpend, hnoinit3, rfl, hpc_eq⟩

/-- Helper: execute a thread's initial prefix segment + all 4 element pairs (`j = 0,1,2,3`) +
`T.fence_sys()` + `.finish` for `numBlocks = 1, block_M = 8, threads = 2`. -/
private theorem run_one_thread_1_8_2 (pe : Fin 2) (t : Fin 2)
    {c : Config (Except String Cursor)}
    (hpend : c.pending = [])
    (hnoinit : ∀ occ ∈ c.history, ∀ ag tr, occ.event? ≠ some (ag, .initiate tr))
    (hsrc : ∀ off < 8, c.mem.cell (srcAddr (peer pe) off) = genWitnessInit.cell (srcAddr (peer pe) off))
    (hstart : c.pc (p2pThreadAgent pe 0 t.val) =
      Option.map Cursor.ready ((p2pGenLaunch 1 8 2 Examples.writes genWitnessInit).start (p2pThreadAgent pe 0 t.val))) :
    let L := p2pGenLaunch 1 8 2 Examples.writes genWitnessInit
    let ag := p2pThreadAgent pe 0 t.val
    let b := 4 * t.val
    ∃ cs u, Run L c cs u ∧
      u.pending = [] ∧
      (∀ occ ∈ u.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr)) ∧
      (∀ off < 4, u.mem.cell (dstAddr pe (b + off)) = genWitnessInit.cell (srcAddr (peer pe) (b + off))) ∧
      (∀ addr, (∀ off < 4, addr ≠ dstAddr pe (b + off)) → u.mem.cell addr = c.mem.cell addr) ∧
      u.pc = Function.update c.pc ag none := by
  intro L ag b
  let bx0 : Fin 1 := ⟨0, by decide⟩
  let a := p2pScaleArgs 1 8 2 pe bx0 t
  let p0 := startCursor 1 8 2 pe bx0
  let q0 := postPrefixCursor 1 8 2 pe bx0
  have hag : a.threadAgent = ag := p2pScaleArgs_threadAgent 1 8 2 pe bx0 t
  have hprog : L.program ag = programWithP2P a.worker a.signalRegion := by
    have hat : p2pThreads 1 8 2 ag = some a := p2pThreads_at 1 8 2 pe bx0 t
    change (threadLaunchWithP2P (p2pEnv Examples.writes) genWitnessInit (p2pThreads 1 8 2) launchBody []).program ag = _
    simp only [threadLaunchWithP2P, hat, hag, ↓reduceIte]
  obtain ⟨hp0_start, hp0_eff, hp0_rw, hp0_rest⟩ :=
    p2pGenLaunch_start_prefix 1 8 2 pe bx0 t Examples.writes genWitnessInit
      (by decide) (by decide) rfl
  have hpc0 : c.pc ag = some (.ready (.ok p0)) := by
    have hp0' := hp0_start
    rw [p2pScaleArgs_threadAgent] at hp0'
    rw [hstart, hp0']; rfl
  have he0 : (GetBlockCut.elems 2 4 8 t.val)[0]? = some b := by fin_cases t <;> decide
  have he1 : (GetBlockCut.elems 2 4 8 t.val)[1]? = some (b + 1) := by fin_cases t <;> decide
  have he2 : (GetBlockCut.elems 2 4 8 t.val)[2]? = some (b + 2) := by fin_cases t <;> decide
  have he3 : (GetBlockCut.elems 2 4 8 t.val)[3]? = some (b + 3) := by fin_cases t <;> decide
  obtain ⟨k1, hcut1_q, hcont1⟩ := p2pGenLaunch_getBlock_pair_step 1 8 2 pe bx0 t 0 b
    (by decide) (by decide) (by decide) he0
  have hsrc0 : ∃ v, PutCut.toScalar (c.mem.cell (srcAddr (peer pe) (blockIndex 8 0 b))) = some v := by
    have hlt : b < 8 := by fin_cases t <;> decide
    have hbi : blockIndex 8 0 b = b := by simp [blockIndex]
    rw [hbi, hsrc b hlt]
    fin_cases pe <;> exact ⟨_, rfl⟩
  obtain ⟨v0, hv0⟩ := hsrc0
  obtain ⟨p1, hk1, hcode1, hpend1, _, hcont2⟩ :=
    hcont1 (c.mem.cell (srcAddr (peer pe) (blockIndex 8 0 b))) v0 hv0
  obtain ⟨k2, hcut2, hcont3⟩ := hcont2 c.mem
  obtain ⟨p2, hk2, hp2_eq⟩ := hcont3 [none]
  -- `cutAfterWithP2P` on `p0` at `q0.frame c.mem` equals `hcut1_q`
  have hcut0_eq : cutAfterWithP2P a.worker p0 a.signalRegion (q0.frame c.mem) =
      .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex 8 0 b)) .plain,
        .noValue⟩ [] k1) := by
    rw [← hag]
    have h0 : cutAfterWithP2P a.worker p0 a.signalRegion (q0.frame c.mem) =
        cutAfterWithP2P a.worker q0 a.signalRegion (q0.frame (.single default)) := rfl
    have hq0_eq_q : cutAfterWithP2P a.worker q0 a.signalRegion (q0.frame (.single default)) =
        cutAfterWithP2P a.worker { q0 with names := PutCut.bind 0 none (PutCut.clear q0.names) }
          a.signalRegion ({ q0 with names := PutCut.bind 0 none (PutCut.clear q0.names) }.frame (.single default)) := by
      change resolveCutWithP2P (Cursor.start (q0.frame (.single default)) [promotedFenceSysStmt] [])
          promotedGetBlockStmt a.worker.agent a.signalRegion =
        resolveCutWithP2P (Cursor.start ({ q0 with names := PutCut.bind 0 none (PutCut.clear q0.names) }.frame (.single default))
          [promotedFenceSysStmt] []) promotedGetBlockStmt a.worker.agent a.signalRegion
      rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock, resolveCutWithP2P_getBlock]
      unfold Cursor.resolveGetBlock
      have hB_l : SyncCut.threadsOf q0.names = .ok 2 := rfl
      have hB_r : SyncCut.threadsOf (PutCut.bind 0 none (PutCut.clear q0.names)) = .ok 2 := rfl
      have hst_l : PutCut.stepOf q0.names = .ok 0 := rfl
      have hst_r : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear q0.names)) = .ok 0 := rfl
      have hval_l : q0.names.lookup PutCut.valueName = none := rfl
      have hval_r : (PutCut.bind 0 none (PutCut.clear q0.names)).lookup PutCut.valueName = none := rfl
      have hputDone_eq :
          ({ names := q0.names, fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putDone =
          ({ names := PutCut.bind 0 none (PutCut.clear q0.names), fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putDone := rfl
      have hputNext_eq :
          ({ names := q0.names, fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putNext (.invoke `T.get_block promotedGetBlockArgs) =
          ({ names := PutCut.bind 0 none (PutCut.clear q0.names), fixed := q0.fixed, floats := q0.floats,
             todo := [promotedFenceSysStmt] } : Cursor).putNext (.invoke `T.get_block promotedGetBlockArgs) := rfl
      rw [ScaleArgs.worker_agent, hag]
      simp only [ag, p2pThreadAgent, Cursor.start, Cursor.frame, hB_l, hB_r, hst_l, hst_r,
        hval_l, hval_r]
      rw [hputDone_eq, hputNext_eq]
    exact h0.trans (hq0_eq_q.trans hcut1_q)
  let src0 := srcAddr (peer pe) (blockIndex 8 0 b)
  let dst0 := dstAddr pe (blockIndex 8 0 b)
  obtain ⟨hseg0_ag, hseg0_run, hseg0_r, hseg0_w, hnext0⟩ :=
    seg_step_p2p (hp0_eff c.mem) rfl (hp0_rw c.mem).1 (hp0_rw c.mem).2 hcut0_eq
  rw [ScaleArgs.worker_agent, hag] at hseg0_ag
  let c1 : Config (Except String Cursor) :=
    { c with
      history := c.history ++ [.segment ag ∅ ∅]
      pc := Function.update c.pc ag (some (.waiting ⟨ag, .access .load src0 .plain, .noValue⟩ [] k1)) }
  have mv1 : step L c (.agent ag) c1 := by
    have hseg := step.segment (l := L) (s := c) (a := ag) (pc := .ok p0)
      (seg := (L.program ag).segment (.ok p0)) (mem := c.mem)
      hpc0 rfl (by rw [hprog]; exact hseg0_ag)
      (fun p hp => by rw [hprog, hseg0_r, hseg0_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg0_run)
    rw [hprog, hseg0_r, hseg0_w, hnext0] at hseg
    exact hseg
  let c2 : Config (Except String Cursor) :=
    { c1 with
      history := c1.history ++ [.issued ag ⟨ag, .access .load src0 .plain, .noValue⟩]
      pc := Function.update c1.pc ag (some (.ready (.ok p1))) }
  have hnoinit1 : ∀ occ ∈ c1.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c1, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit occ h ag' tr
    · simp [Occurrence.event?]
  have mv2 : step L c1 (.agent ag) c2 := by
    have hfg : FireGroup L ag c1.toMachine [⟨ag, .access .load src0 .plain, .noValue⟩] c2.toMachine
        [some (c.mem.cell src0)] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.load (s := c1.toMachine) (a := ag) (p := src0) (m := .plain))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [src0, srcAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, L, p2pGenLaunch,
          boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P, threadLaunch, p2pEnv,
          TileScaleP2P.isSymm]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init hnoinit1 src0
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c1, hpend] at ho
    have hfire := step.fire (l := L) (s := c1) (a := ag)
      (h := ⟨ag, .access .load src0 .plain, .noValue⟩) (t := []) (k := k1)
      (final := c2.toMachine) (values := [some (c.mem.cell src0)])
      (by simp [c1])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c2, src0, hk1] using hfire
  have heff1 := empty_effect_p2p (ctx := a.worker) (p := p1) hcode1 hpend1 c2.mem
  rw [hag] at hcut2
  obtain ⟨hseg1_ag, hseg1_run, hseg1_r, hseg1_w, hnext1⟩ :=
    seg_step_p2p heff1.1 rfl heff1.2.1 heff1.2.2 hcut2
  rw [ScaleArgs.worker_agent, hag] at hseg1_ag
  let c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment ag ∅ ∅]
      pc := Function.update c2.pc ag
        (some (.waiting ⟨ag, .access .store dst0 .plain, .store (c.mem.cell src0)⟩ [] k2)) }
  have mv3 : step L c2 (.agent ag) c3 := by
    have hseg := step.segment (l := L) (s := c2) (a := ag) (pc := .ok p1)
      (seg := (L.program ag).segment (.ok p1)) (mem := c2.mem)
      (by simp [c2]) rfl (by rw [hprog]; exact hseg1_ag)
      (fun p hp => by rw [hprog, hseg1_r, hseg1_w] at hp; simp at hp)
      (by rw [hprog]; exact hseg1_run)
    rw [hprog, hseg1_r, hseg1_w, hnext1] at hseg
    exact hseg
  have hlen4 : (GetBlockCut.elems 2 4 8 t.val).length = 4 := by fin_cases t <;> decide
  simp only [hlen4, show (0 + 1 < 4) by decide, ↓reduceIte] at hp2_eq
  let c4 : Config (Except String Cursor) :=
    { c3 with
      mem := Examples.writes.put c.mem dst0 (c.mem.cell src0)
      history := c3.history ++ [.issued ag ⟨ag, .access .store dst0 .plain, .store (c.mem.cell src0)⟩]
      pc := Function.update c3.pc ag
        (some (.ready (.ok { q0 with names := PutCut.bind 2 none (PutCut.clear q0.names) }))) }
  have hnoinit3 : ∀ occ ∈ c3.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c3, c2, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with (h | rfl) | rfl
    · exact hnoinit1 occ h ag' tr
    · simp [Occurrence.event?]
    · simp [Occurrence.event?]
  have mv4 : step L c3 (.agent ag) c4 := by
    have hfg : FireGroup L ag c3.toMachine
        [⟨ag, .access .store dst0 .plain, .store (c.mem.cell src0)⟩] c4.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_
        (Fire.store (s := c3.toMachine) (a := ag) (p := dst0) (m := .plain) (v := c.mem.cell src0))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [dst0, dstAddr, ag, p2pThreadAgent, AccessibleAt, Accessible, Agent.rankOf]
      · intro k p m hacc
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init hnoinit3 dst0
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [c3, c2, c1, hpend] at ho
    have hfire := step.fire (l := L) (s := c3) (a := ag)
      (h := ⟨ag, .access .store dst0 .plain, .store (c.mem.cell src0)⟩) (t := []) (k := k2)
      (final := c4.toMachine) (values := [none])
      (by simp [c3])
      (fun y hy => by simp at hy; subst hy; simp [ag, p2pThreadAgent, Agent.within])
      hfg
    simpa [c4, hk2, hp2_eq] using hfire
  have hnoinit4 : ∀ occ ∈ c4.history, ∀ ag' tr, occ.event? ≠ some (ag', .initiate tr) := by
    intro occ hocc ag' tr
    simp only [c4, List.mem_append, List.mem_singleton] at hocc
    rcases hocc with h | rfl
    · exact hnoinit3 occ h ag' tr
    · simp [Occurrence.event?]
  have hsrc_c4 : ∀ off < 8, c4.mem.cell (srcAddr (peer pe) off) = genWitnessInit.cell (srcAddr (peer pe) off) := by
    intro off hoff
    have hne : srcAddr (peer pe) off ≠ dst0 := srcAddr_ne_dstAddr _ _ _ _
    simp only [c4, Examples.writes.read_other _ _ _ _ hne]
    exact hsrc off hoff
  -- Pair 1 (j = 1)
  obtain ⟨cs1, u1, r1, hpend1', hni1, hmem1, hpc1⟩ :=
    run_one_pair (numBlocks := 1) (block_M := 8) (threads := 2) (w := Examples.writes)
      (σ0 := genWitnessInit) (pe := pe) (bx := bx0) (t := t) (j := 1) (off := b + 1) (c := c4)
      (by decide) (by decide) (by decide) he1 hpend hnoinit4
      (by
        have hlt : b + 1 < 8 := by fin_cases t <;> decide
        have hbi : blockIndex 8 bx0.val (b + 1) = b + 1 := by simp [blockIndex, bx0]
        rw [hbi, hsrc_c4 (b + 1) hlt]
        fin_cases pe <;> exact ⟨_, rfl⟩)
      (by simp only [c4, ag, q0, bx0, Function.update_self])
  simp only [hlen4, show (1 + 1 < 4) by decide, ↓reduceIte] at hpc1
  have hsrc_u1 : ∀ off < 8, u1.mem.cell (srcAddr (peer pe) off) = genWitnessInit.cell (srcAddr (peer pe) off) := by
    intro off hoff
    rw [hmem1, Examples.writes.read_other _ _ _ _ (srcAddr_ne_dstAddr _ _ _ _)]
    exact hsrc_c4 off hoff
  -- Pair 2 (j = 2)
  obtain ⟨cs2, u2, r2, hpend2, hni2, hmem2, hpc2⟩ :=
    run_one_pair (numBlocks := 1) (block_M := 8) (threads := 2) (w := Examples.writes)
      (σ0 := genWitnessInit) (pe := pe) (bx := bx0) (t := t) (j := 2) (off := b + 2) (c := u1)
      (by decide) (by decide) (by decide) he2 hpend1' hni1
      (by
        have hlt : b + 2 < 8 := by fin_cases t <;> decide
        have hbi : blockIndex 8 bx0.val (b + 2) = b + 2 := by simp [blockIndex, bx0]
        rw [hbi, hsrc_u1 (b + 2) hlt]
        fin_cases pe <;> exact ⟨_, rfl⟩)
      (by simp only [hpc1, Function.update_self])
  simp only [hlen4, show (2 + 1 < 4) by decide, ↓reduceIte] at hpc2
  have hsrc_u2 : ∀ off < 8, u2.mem.cell (srcAddr (peer pe) off) = genWitnessInit.cell (srcAddr (peer pe) off) := by
    intro off hoff
    rw [hmem2, Examples.writes.read_other _ _ _ _ (srcAddr_ne_dstAddr _ _ _ _)]
    exact hsrc_u1 off hoff
  -- Pair 3 (j = 3)
  obtain ⟨cs3, u3, r3, hpend3, hni3, hmem3, hpc3⟩ :=
    run_one_pair (numBlocks := 1) (block_M := 8) (threads := 2) (w := Examples.writes)
      (σ0 := genWitnessInit) (pe := pe) (bx := bx0) (t := t) (j := 3) (off := b + 3) (c := u2)
      (by decide) (by decide) (by decide) he3 hpend2 hni2
      (by
        have hlt : b + 3 < 8 := by fin_cases t <;> decide
        have hbi : blockIndex 8 bx0.val (b + 3) = b + 3 := by simp [blockIndex, bx0]
        rw [hbi, hsrc_u2 (b + 3) hlt]
        fin_cases pe <;> exact ⟨_, rfl⟩)
      (by simp only [hpc2, Function.update_self])
  simp only [hlen4, show ¬ (3 + 1 < 4) by decide, ↓reduceIte] at hpc3
  -- Fence + finish
  obtain ⟨cs4, u4, r4, hpend4, hni4, hmem4, hpc4⟩ :=
    run_fence_finish (numBlocks := 1) (block_M := 8) (threads := 2) (w := Examples.writes)
      (σ0 := genWitnessInit) (pe := pe) (bx := bx0) (t := t) (c := u3) hpend3 hni3
      (by simp only [hpc3, Function.update_self])
  have r0 : Run L c [.agent ag, .agent ag, .agent ag, .agent ag] c4 :=
    .cons mv1 (.cons mv2 (.cons mv3 (.cons mv4 (.nil _))))
  have rAll : Run L c ([.agent ag, .agent ag, .agent ag, .agent ag] ++ cs1 ++ cs2 ++ cs3 ++ cs4) u4 :=
    run_trans (run_trans (run_trans (run_trans r0 r1) r2) r3) r4
  have hpc_final : u4.pc = Function.update c.pc ag none := by
    funext x
    by_cases hx : x = ag
    · subst hx; simp [hpc4, ag, bx0]
    · simp [hpc4, hpc3, hpc2, hpc1, c4, c3, c2, c1, hx, ag, bx0]
  have hmem_final : u4.mem =
      Examples.writes.put
        (Examples.writes.put
          (Examples.writes.put
            (Examples.writes.put c.mem (dstAddr pe (b + 0)) (genWitnessInit.cell (srcAddr (peer pe) (b + 0))))
            (dstAddr pe (b + 1)) (genWitnessInit.cell (srcAddr (peer pe) (b + 1))))
          (dstAddr pe (b + 2)) (genWitnessInit.cell (srcAddr (peer pe) (b + 2))))
        (dstAddr pe (b + 3)) (genWitnessInit.cell (srcAddr (peer pe) (b + 3))) := by
    have h0 : c.mem.cell src0 = genWitnessInit.cell (srcAddr (peer pe) (b + 0)) := by
      have hlt : b + 0 < 8 := by fin_cases t <;> decide
      simpa [src0, blockIndex] using hsrc (b + 0) hlt
    have h1 : c4.mem.cell (srcAddr (peer pe) (blockIndex 8 bx0.val (b + 1))) =
        genWitnessInit.cell (srcAddr (peer pe) (b + 1)) := by
      have hlt : b + 1 < 8 := by fin_cases t <;> decide
      simpa [blockIndex, bx0] using hsrc_c4 (b + 1) hlt
    have h2 : u1.mem.cell (srcAddr (peer pe) (blockIndex 8 bx0.val (b + 2))) =
        genWitnessInit.cell (srcAddr (peer pe) (b + 2)) := by
      have hlt : b + 2 < 8 := by fin_cases t <;> decide
      simpa [blockIndex, bx0] using hsrc_u1 (b + 2) hlt
    have h3 : u2.mem.cell (srcAddr (peer pe) (blockIndex 8 bx0.val (b + 3))) =
        genWitnessInit.cell (srcAddr (peer pe) (b + 3)) := by
      have hlt : b + 3 < 8 := by fin_cases t <;> decide
      simpa [blockIndex, bx0] using hsrc_u2 (b + 3) hlt
    rw [hmem4, hmem3, h3, hmem2, h2, hmem1, h1]
    simp only [c4, h0, dst0, blockIndex, bx0, Nat.zero_mul, Nat.zero_add, Nat.add_zero]
  refine ⟨_, u4, rAll, hpend4, hni4, ?_, ?_, hpc_final⟩
  · intro off hoff
    rw [hmem_final]
    have hne : ∀ x y : Nat, x ≠ y → dstAddr pe (b + x) ≠ dstAddr pe (b + y) := by
      intro x y hxy heq
      obtain ⟨_, hi⟩ := dstAddr_inj heq; omega
    match off with
    | 0 =>
      rw [Examples.writes.read_other _ _ _ _ (hne 0 3 (by decide)),
          Examples.writes.read_other _ _ _ _ (hne 0 2 (by decide)),
          Examples.writes.read_other _ _ _ _ (hne 0 1 (by decide)),
          Examples.writes.read_same]
    | 1 =>
      rw [Examples.writes.read_other _ _ _ _ (hne 1 3 (by decide)),
          Examples.writes.read_other _ _ _ _ (hne 1 2 (by decide)),
          Examples.writes.read_same]
    | 2 =>
      rw [Examples.writes.read_other _ _ _ _ (hne 2 3 (by decide)),
          Examples.writes.read_same]
    | 3 => rw [Examples.writes.read_same]
    | _ + 4 => omega
  · intro addr hnot
    rw [hmem_final,
        Examples.writes.read_other _ _ _ _ (hnot 3 (by decide)),
        Examples.writes.read_other _ _ _ _ (hnot 2 (by decide)),
        Examples.writes.read_other _ _ _ _ (hnot 1 (by decide)),
        Examples.writes.read_other _ _ _ _ (hnot 0 (by decide))]

/-- **Positive witness 3 (concrete S4 `Dist.Run` + `Complete` on bench-local `p2pGenLaunch 1 8 2`
+ physical memory agreement with `Correct.lean`'s `TileScaleP2P.launch 1 8`)**: executing all 4
threads (2 ranks × 1 CTA × 2 threads) of `p2pGenLaunch 1 8 2 Examples.writes genWitnessInit`
(exact grid `numBlocks = 1`, `block_M = 8`, `M = 8` with `M mod block_M = 0`) through
`Dist.Run` reaches `Complete final` where every `dst[0..7]` on rank `pe` equals `src[0..7]` on
`peer pe`, every untouched cell keeps its initial value, AND `final.mem.cell` equals
`handFinal.mem.cell` for EVERY completed run of `Correct.lean`'s `TileScaleP2P.launch 1 8`. -/
theorem witness_full_s4_run_satisfies_correct_post :
    let L := p2pGenLaunch 1 8 2 Examples.writes genWitnessInit
    let Lhand := TileScaleP2P.launch 1 8 Examples.writes
    ∃ sched final,
      Run L (L.initial genWitnessInit) sched final ∧
      Complete final ∧
      (∀ pe : Fin 2, ∀ i < 8,
        final.mem.cell (dstAddr pe i) = genWitnessInit.cell (srcAddr (peer pe) i)) ∧
      (∀ addr, (∀ pe : Fin 2, ∀ i < 8, addr ≠ dstAddr pe i) →
        final.mem.cell addr = genWitnessInit.cell addr) ∧
      (∀ schedH handFinal, Run Lhand (Lhand.initial genWitnessInit) schedH handFinal →
        Complete handFinal → final.mem.cell = handFinal.mem.cell) ∧
      final.mem.cell (dstAddr ⟨0, by decide⟩ 0) = .of .int 200 ∧
      final.mem.cell (dstAddr ⟨0, by decide⟩ 7) = .of .int 207 ∧
      final.mem.cell (dstAddr ⟨1, by decide⟩ 0) = .of .int 100 ∧
      final.mem.cell (dstAddr ⟨1, by decide⟩ 7) = .of .int 107 ∧
      final.mem.cell (dstAddr ⟨0, by decide⟩ 8) = .of .int 0 := by
  intro L Lhand
  let r0 : Fin 2 := ⟨0, by decide⟩
  let r1 : Fin 2 := ⟨1, by decide⟩
  let t0 : Fin 2 := ⟨0, by decide⟩
  let t1 : Fin 2 := ⟨1, by decide⟩
  let c0 := L.initial genWitnessInit
  -- Thread (rank 0, thread 0): copies dst[0..3] on rank 0
  obtain ⟨cs1, u1, run1, hp1, hni1, hd1, hf1, hpc1⟩ :=
    run_one_thread_1_8_2 (c := c0) r0 t0 rfl (by simp [c0, Launch.initial]) (fun _ _ => rfl) rfl
  -- Thread (rank 0, thread 1): copies dst[4..7] on rank 0
  have hne_01 : p2pThreadAgent r0 0 t1.val ≠ p2pThreadAgent r0 0 t0.val := by decide
  obtain ⟨cs2, u2, run2, hp2, hni2, hd2, hf2, hpc2⟩ :=
    run_one_thread_1_8_2 r0 t1 hp1 hni1
      (fun off _ => hf1 _ (fun _ _ => srcAddr_ne_dstAddr _ _ _ _))
      (by simp [hpc1, hne_01, c0, Launch.initial]; rfl)
  -- Thread (rank 1, thread 0): copies dst[0..3] on rank 1
  have hne_10_00 : p2pThreadAgent r1 0 t0.val ≠ p2pThreadAgent r0 0 t0.val := by decide
  have hne_10_01 : p2pThreadAgent r1 0 t0.val ≠ p2pThreadAgent r0 0 t1.val := by decide
  obtain ⟨cs3, u3, run3, hp3, hni3, hd3, hf3, hpc3⟩ :=
    run_one_thread_1_8_2 r1 t0 hp2 hni2
      (fun off _ => (hf2 _ (fun _ _ => srcAddr_ne_dstAddr _ _ _ _)).trans
        (hf1 _ (fun _ _ => srcAddr_ne_dstAddr _ _ _ _)))
      (by simp [hpc2, hpc1, hne_10_00, hne_10_01, c0, Launch.initial]; rfl)
  -- Thread (rank 1, thread 1): copies dst[4..7] on rank 1
  have hne_11_00 : p2pThreadAgent r1 0 t1.val ≠ p2pThreadAgent r0 0 t0.val := by decide
  have hne_11_01 : p2pThreadAgent r1 0 t1.val ≠ p2pThreadAgent r0 0 t1.val := by decide
  have hne_11_10 : p2pThreadAgent r1 0 t1.val ≠ p2pThreadAgent r1 0 t0.val := by decide
  obtain ⟨cs4, u4, run4, hp4, hni4, hd4, hf4, hpc4⟩ :=
    run_one_thread_1_8_2 r1 t1 hp3 hni3
      (fun off _ => (hf3 _ (fun _ _ => srcAddr_ne_dstAddr _ _ _ _)).trans
        ((hf2 _ (fun _ _ => srcAddr_ne_dstAddr _ _ _ _)).trans
          (hf1 _ (fun _ _ => srcAddr_ne_dstAddr _ _ _ _))))
      (by simp [hpc3, hpc2, hpc1, hne_11_00, hne_11_01, hne_11_10, c0, Launch.initial]; rfl)
  have hrun : Run L c0 (cs1 ++ cs2 ++ cs3 ++ cs4) u4 :=
    run_trans (run_trans (run_trans run1 run2) run3) run4
  have hcomp : Complete u4 := by
    refine ⟨fun ag => ?_, fun o ho => by simp [hp4] at ho⟩
    by_cases h4 : ag = p2pThreadAgent r1 0 t1.val
    · subst h4; simp [hpc4]
    · by_cases h3 : ag = p2pThreadAgent r1 0 t0.val
      · subst h3; simp [hpc4, hpc3, h4]
      · by_cases h2 : ag = p2pThreadAgent r0 0 t1.val
        · subst h2; simp [hpc4, hpc3, hpc2, h4, h3]
        · by_cases h1 : ag = p2pThreadAgent r0 0 t0.val
          · subst h1; simp [hpc4, hpc3, hpc2, hpc1, h4, h3, h2]
          · simp only [hpc4, hpc3, hpc2, hpc1, Function.update_of_ne h4,
              Function.update_of_ne h3, Function.update_of_ne h2, Function.update_of_ne h1,
              c0, Launch.initial]
            cases ag with
            | thread c g t =>
              rcases c with ⟨r, pids⟩
              cases pids with
              | nil => simp [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                  threadLaunchWithP2P, threadLaunch, p2pThreads]
              | cons bx xs =>
                cases xs with
                | cons _ _ => simp [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                    threadLaunchWithP2P, threadLaunch, p2pThreads]
                | nil =>
                  by_cases hr : r < 2
                  · by_cases hbx : bx < 1
                    · by_cases ht : t < 2
                      · by_cases hg : g = t / 32
                        · have hbx0 : bx = 0 := by omega
                          subst hbx0 hg
                          have hr01 : r = 0 ∨ r = 1 := by
                            cases r with
                            | zero => exact .inl rfl
                            | succ r' =>
                              cases r' with
                              | zero => exact .inr rfl
                              | succ _ => exact absurd hr (Nat.not_lt_of_ge (Nat.le_add_left 2 _))
                          have ht01 : t = 0 ∨ t = 1 := by omega
                          rcases hr01 with rfl | rfl <;> rcases ht01 with rfl | rfl
                          · exact (h1 rfl).elim
                          · exact (h2 rfl).elim
                          · exact (h3 rfl).elim
                          · exact (h4 rfl).elim
                        · simp only [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                            threadLaunchWithP2P, threadLaunch, p2pThreads, hr, hbx, ht, hg,
                            ↓reduceDIte, ↓reduceIte, Option.map_none]
                      · simp only [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                          threadLaunchWithP2P, threadLaunch, p2pThreads, hr, hbx, ht,
                          ↓reduceDIte, Option.map_none]
                    · simp only [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                        threadLaunchWithP2P, threadLaunch, p2pThreads, hr, hbx,
                        ↓reduceDIte, Option.map_none]
                  · simp only [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                      threadLaunchWithP2P, threadLaunch, p2pThreads, hr,
                      ↓reduceDIte, Option.map_none]
            | _ =>
              simp [L, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR,
                threadLaunchWithP2P, threadLaunch, p2pThreads]
  have hpostCopy : ∀ pe : Fin 2, ∀ i < 8,
      u4.mem.cell (dstAddr pe i) = genWitnessInit.cell (srcAddr (peer pe) i) := by
    intro pe i hi
    fin_cases pe
    · by_cases h4 : i < 4
      · have hnot4 : ∀ off < 4, dstAddr r0 i ≠ dstAddr r1 (4 + off) := fun off _ heq => by
          have := (dstAddr_inj heq).1; simp [r0, r1] at this
        have hnot3 : ∀ off < 4, dstAddr r0 i ≠ dstAddr r1 (0 + off) := fun off _ heq => by
          have := (dstAddr_inj heq).1; simp [r0, r1] at this
        have hnot2 : ∀ off < 4, dstAddr r0 i ≠ dstAddr r0 (4 + off) := fun off _ heq => by
          have := (dstAddr_inj heq).2; omega
        rw [hf4 _ hnot4, hf3 _ hnot3, hf2 _ hnot2]
        simpa [r0, t0] using hd1 i h4
      · have hnot4 : ∀ off < 4, dstAddr r0 i ≠ dstAddr r1 (4 + off) := fun off _ heq => by
          have := (dstAddr_inj heq).1; simp [r0, r1] at this
        have hnot3 : ∀ off < 4, dstAddr r0 i ≠ dstAddr r1 (0 + off) := fun off _ heq => by
          have := (dstAddr_inj heq).1; simp [r0, r1] at this
        rw [hf4 _ hnot4, hf3 _ hnot3]
        have heq : 4 + (i - 4) = i := by omega
        simpa [r0, t1, heq] using hd2 (i - 4) (by omega)
    · by_cases h4 : i < 4
      · have hnot4 : ∀ off < 4, dstAddr r1 i ≠ dstAddr r1 (4 + off) := fun off _ heq => by
          have := (dstAddr_inj heq).2; omega
        rw [hf4 _ hnot4]
        simpa [r1, t0] using hd3 i h4
      · have heq : 4 + (i - 4) = i := by omega
        simpa [r1, t1, heq] using hd4 (i - 4) (by omega)
  have hpostFrame : ∀ addr, (∀ pe : Fin 2, ∀ i < 8, addr ≠ dstAddr pe i) →
      u4.mem.cell addr = genWitnessInit.cell addr := by
    intro addr hnot
    have h4' : ∀ off < 4, addr ≠ dstAddr r1 (4 * t1.val + off) := fun off hoff => hnot r1 (4 + off) (by omega)
    have h3' : ∀ off < 4, addr ≠ dstAddr r1 (4 * t0.val + off) := fun off hoff => hnot r1 (0 + off) (by omega)
    have h2' : ∀ off < 4, addr ≠ dstAddr r0 (4 * t1.val + off) := fun off hoff => hnot r0 (4 + off) (by omega)
    have h1' : ∀ off < 4, addr ≠ dstAddr r0 (4 * t0.val + off) := fun off hoff => hnot r0 (0 + off) (by omega)
    rw [hf4 addr h4', hf3 addr h3', hf2 addr h2', hf1 addr h1']; rfl
  have hhandAgree : ∀ schedH handFinal, Run Lhand (Lhand.initial genWitnessInit) schedH handFinal →
      Complete handFinal → u4.mem.cell = handFinal.mem.cell := by
    intro schedH handFinal hrunH hdoneH
    have hImplH := (tilescale_p2p_get_block_correct 8 1 8 (by decide) rfl
      Examples.writes genWitnessInit).2.2.2.2.2.2.2.2.1
    obtain ⟨hCopyH, hFrameH⟩ := hImplH.2 schedH handFinal hrunH hdoneH
    funext addr
    by_cases h : ∃ pe : Fin 2, ∃ i < 8, addr = dstAddr pe i
    · rcases h with ⟨pe, i, hi, rfl⟩
      rw [hpostCopy pe i hi, hCopyH pe i hi]
    · push Not at h
      rw [hpostFrame addr h, hFrameH addr h]
  refine ⟨cs1 ++ cs2 ++ cs3 ++ cs4, u4, hrun, hcomp, hpostCopy, hpostFrame, hhandAgree,
    ?_, ?_, ?_, ?_, ?_⟩
  · simpa [genWitnessInit, srcAddr, peer] using hpostCopy r0 0 (by decide)
  · simpa [genWitnessInit, srcAddr, peer] using hpostCopy r0 7 (by decide)
  · simpa [genWitnessInit, srcAddr, peer] using hpostCopy r1 0 (by decide)
  · simpa [genWitnessInit, srcAddr, peer] using hpostCopy r1 7 (by decide)
  · have hf := hpostFrame (dstAddr r0 8) (fun pe i hi heq => by
      have := (dstAddr_inj heq).2; omega)
    simpa [genWitnessInit, dstAddr] using hf

/-! ## 5. Fail-closed negative controls -/

/-- **Negative control 1 (W6 `.fence .plain` alone grants no `SyncEdge` -> unsynchronized
concurrent cross-rank read races and fails `Dist.DRF`)**:
Hand-written two-agent race model (`fenceOnlyRaceLaunch` / `raceNext`) on distinct ranks
(`a0` on rank 0, `a1` on rank 1):
- `a0` stores plainly to `dstAddr 0 0`, emits `.fence .plain` (checked separately against
  `resolveCutWithP2P` on `promotedFenceSysStmt`), and finishes.
- `a1` concurrently reads `dstAddr 0 0` plainly with no release/acquire handshake.
Because `.fence .plain` grants zero `SyncEdge`, the store and load are unordered by `Dist.HB`,
yielding a concrete `DataRace` and `¬ Dist.DRF`. -/
inductive RacePC
  | store | fence | load | done

private def raceAgent0 : Agent := p2pThreadAgent ⟨0, by decide⟩ 0 0
private def raceAgent1 : Agent := p2pThreadAgent ⟨1, by decide⟩ 0 0
private def raceCell : Addr := dstAddr ⟨0, by decide⟩ 0

private def raceNext (a : Agent) : RacePC → Next RacePC
  | .store => .emitGroup ⟨a, .access .store raceCell .plain, .store (.of .int 42)⟩ [] fun _ => .fence
  | .fence => .emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .done
  | .load => .emitGroup ⟨a, .access .load raceCell .plain, .noValue⟩ [] fun _ => .done
  | .done => .finish

/-- Hand-written two-rank S4 launch (`raceNext`) where rank 0 writes `dst[0]` and emits
`.fence .plain` while rank 1 concurrently reads `dst[0]` plainly without release/acquire
synchronization. -/
def fenceOnlyRaceLaunch (w : CellWrites) : Dist.Launch RacePC where
  program a := ⟨fun _ => Dist.Protocol.idleSegment a, fun pc _ => raceNext a pc⟩
  start a :=
    if a = raceAgent0 then some .store
    else if a = raceAgent1 then some .load
    else none
  symm := TileScaleP2P.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- On any history whose occurrences contain only segments, plain accesses, and `.fence .plain`
events, `DirectHB` is strictly intra-agent (program order), so no `HB` chain can cross from
one agent to a distinct agent. -/
private theorem hb_same_program_of_plain_and_fence {P : Type} {l : Dist.Launch P} {h : History}
    {p : Addr}
    (honly : ∀ x ∈ h, (∃ a r w, x = .segment a r w) ∨
      (∃ a ag q k d, x = .issued a ⟨ag, .access k q .plain, d⟩) ∨
      (∃ a ag d, x = .issued a ⟨ag, .fence .plain, d⟩))
    {i j : Nat} (hb : HB l h p i j) :
    ∀ x y, h[i]? = some x → h[j]? = some y → x.program? = y.program? := by
  have hdirect : ∀ {u v : Nat}, DirectHB l h p u v →
      ∀ x y, h[u]? = some x → h[v]? = some y → x.program? = y.program? := by
    intro u v ⟨x', y', hx', hy', _, hcase⟩ x y hx hy
    have hxeq : x' = x := Option.some.inj (hx'.symm.trans hx)
    have hyeq : y' = y := Option.some.inj (hy'.symm.trans hy)
    subst hxeq hyeq
    have hxmem : x' ∈ h := List.mem_of_getElem? hx'
    rcases hcase with
      ⟨a, hpx, hpy⟩ | hround | ⟨a, tr, hinit, _⟩ |
      ⟨a, b, c, m, hex, hey, hrel, _, hsync⟩ | hcount | hbar | hquiet
    · rw [hpx, hpy]
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
      rw [hx'] at hsrc; simp only [Bind.bind, Option.bind] at hsrc
      rcases honly x' hxmem with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
        simp [Occurrence.event?] at hsrc
    · rcases honly x' hxmem with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
        simp [Occurrence.event?] at hinit
    · rcases honly x' hxmem with ⟨_, _, _, rfl⟩ | ⟨_, _, _, k, _, rfl⟩ | ⟨_, _, _, rfl⟩
      · simp [Occurrence.event?] at hex
      · simp only [Occurrence.event?, Option.some.injEq] at hex
        subst hex
        cases k with
        | load => simp [Event.releaseOf?, AccessKind.writes] at hrel
        | store => exact (not_syncEdge_of_plain (c := .word _) (.inl rfl) hsync).elim
        | update => exact (not_syncEdge_of_plain (c := .word _) (.inl rfl) hsync).elim
      · simp only [Occurrence.event?, Option.some.injEq] at hex
        subst hex
        exact (FenceSysCut.plainFence_no_syncEdge l.reach p _ b).1 hsync |>.elim
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcount
      rw [hx'] at hsrc; simp only [Bind.bind, Option.bind] at hsrc
      rcases honly x' hxmem with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, rfl⟩
      · simp [Occurrence.event?] at hsrc
      · simp only [Occurrence.event?, Option.some.injEq] at hsrc
        rcases Prod.mk.inj hsrc with ⟨_, hEv⟩; rw [← hEv] at hbump
        simp [Event.bump?] at hbump
      · simp only [Occurrence.event?, Option.some.injEq] at hsrc
        rcases Prod.mk.inj hsrc with ⟨_, hEv⟩; rw [← hEv] at hbump
        simp [Event.bump?] at hbump
    · obtain ⟨_, _, _, hdel⟩ := BarrierCompletionEdge.delivered hbar
      rw [hx'] at hdel; cases hdel
      rcases honly _ hxmem with ⟨_, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, h⟩ <;> cases h
    · obtain ⟨_, _, _, hdel⟩ := QuietCompletionEdge.delivered hquiet
      rw [hx'] at hdel; cases hdel
      rcases honly _ hxmem with ⟨_, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, h⟩ <;> cases h
  induction hb with
  | single e => exact hdirect e
  | tail _ hstep ih =>
    intro x z hx hz
    have ⟨y, _, hy, _⟩ := hstep
    exact (ih x y hx hy).trans (hdirect hstep y z hy hz)

/-- **Negative control 1 (`¬ Dist.DRF`)**: its race launch `fenceOnlyRaceLaunch` is hand-written
(`raceNext`), and only its fence event (`.fence .plain`) is checked against `resolveCutWithP2P`
on `promotedFenceSysStmt`. Because `.fence .plain` alone does not synchronize rank 0's plain
store with rank 1's concurrent plain load, `fenceOnlyRaceLaunch` exhibits a concrete S4
`DataRace` and fails `Dist.DRF`. -/
theorem neg_fence_sys_alone_not_drf (w : CellWrites) (init : DistState) (q : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (∃ k, resolveCutWithP2P q promotedFenceSysStmt raceAgent0 layout =
      .ok (.emitGroup ⟨raceAgent0, .fence .plain, .noValue⟩ [] k)) ∧
    ¬ DRF (fenceOnlyRaceLaunch w) init := by
  refine ⟨⟨fun _ => .ok q, rfl⟩, fun hdrf => ?_⟩
  let l := fenceOnlyRaceLaunch w
  let s0 := l.initial init
  let eSt : Emission := ⟨raceAgent0, .access .store raceCell .plain, .store (.of .int 42)⟩
  let eFn : Emission := ⟨raceAgent0, .fence .plain, .noValue⟩
  let eLd : Emission := ⟨raceAgent1, .access .load raceCell .plain, .noValue⟩
  have hne01 : raceAgent1 ≠ raceAgent0 := by decide
  -- Step 1: agent 0 segment -> waiting on store
  let s1 : Config RacePC :=
    { s0 with
      history := [.segment raceAgent0 ∅ ∅]
      pc := Function.update s0.pc raceAgent0 (some (.waiting eSt [] (fun _ => .fence))) }
  have mv1 : step l s0 (.agent raceAgent0) s1 := by
    have hseg := step.segment (l := l) (s := s0) (a := raceAgent0) (pc := .store)
      (seg := Dist.Protocol.idleSegment raceAgent0) (mem := s0.mem)
      (by simp [s0, l, Launch.initial, fenceOnlyRaceLaunch]) rfl rfl
      (by intro p hp; simp [Dist.Protocol.idleSegment] at hp) rfl
    simpa [s1, s0, l, fenceOnlyRaceLaunch, raceNext, Next.cursor, eSt] using hseg
  -- Step 2: agent 0 fires plain store to raceCell
  let s2 : Config RacePC :=
    { s1 with
      mem := w.put init raceCell (.of .int 42)
      history := s1.history ++ [.issued raceAgent0 eSt]
      pc := Function.update s1.pc raceAgent0 (some (.ready .fence)) }
  have mv2 : step l s1 (.agent raceAgent0) s2 := by
    have hfg : FireGroup l raceAgent0 s1.toMachine [eSt] s2.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_
        (Fire.store (s := s1.toMachine) (a := raceAgent0) (p := raceCell) (m := .plain) (v := .of .int 42))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [eSt, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [eSt, raceCell, dstAddr, raceAgent0, p2pThreadAgent, AccessibleAt, Accessible, Agent.rankOf]
      · intro k p m hacc
        simp only [eSt, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact no_inFlight_of_no_init (by intro occ ho ag tr; simp [s1] at ho; subst ho; simp [Occurrence.event?]) _
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s1, s0, Launch.initial] at ho
    exact step.fire (l := l) (s := s1) (a := raceAgent0) (h := eSt) (t := []) (k := fun _ => .fence)
      (final := s2.toMachine) (values := [none]) (by simp [s1])
      (fun y hy => by simp at hy; subst hy; simp [eSt, raceAgent0, p2pThreadAgent, Agent.within])
      hfg
  -- Step 3: agent 0 segment -> waiting on `.fence .plain`
  let s3 : Config RacePC :=
    { s2 with
      history := s2.history ++ [.segment raceAgent0 ∅ ∅]
      pc := Function.update s2.pc raceAgent0 (some (.waiting eFn [] (fun _ => .done))) }
  have mv3 : step l s2 (.agent raceAgent0) s3 := by
    have hseg := step.segment (l := l) (s := s2) (a := raceAgent0) (pc := .fence)
      (seg := Dist.Protocol.idleSegment raceAgent0) (mem := s2.mem)
      (by simp [s2]) rfl rfl (by intro p hp; simp [Dist.Protocol.idleSegment] at hp) rfl
    simpa [s3, l, fenceOnlyRaceLaunch, raceNext, Next.cursor, eFn] using hseg
  -- Step 4: agent 0 fires `.fence .plain` (`T.fence_sys()`)
  let s4 : Config RacePC :=
    { s3 with
      history := s3.history ++ [.issued raceAgent0 eFn]
      pc := Function.update s3.pc raceAgent0 (some (.ready .done)) }
  have mv4 : step l s3 (.agent raceAgent0) s4 := by
    have hfg : FireGroup l raceAgent0 s3.toMachine [eFn] s4.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.fence _ _) (FireGroup.nil _)
      · intro k p m hacc; simp [eFn, Event.accesses] at hacc
      · intro k p m hacc; simp [eFn, Event.accesses] at hacc
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s3, s2, s1, s0, Launch.initial] at ho
    exact step.fire (l := l) (s := s3) (a := raceAgent0) (h := eFn) (t := []) (k := fun _ => .done)
      (final := s4.toMachine) (values := [none]) (by simp [s3])
      (fun y hy => by simp at hy; subst hy; simp [eFn, raceAgent0, p2pThreadAgent, Agent.within])
      hfg
  -- Step 5: agent 1 segment -> waiting on plain load of raceCell
  let s5 : Config RacePC :=
    { s4 with
      history := s4.history ++ [.segment raceAgent1 ∅ ∅]
      pc := Function.update s4.pc raceAgent1 (some (.waiting eLd [] (fun _ => .done))) }
  have mv5 : step l s4 (.agent raceAgent1) s5 := by
    have hseg := step.segment (l := l) (s := s4) (a := raceAgent1) (pc := .load)
      (seg := Dist.Protocol.idleSegment raceAgent1) (mem := s4.mem)
      (by simp [s4, s3, s2, s1, s0, l, Launch.initial, fenceOnlyRaceLaunch, hne01]) rfl rfl
      (by intro p hp; simp [Dist.Protocol.idleSegment] at hp) rfl
    simpa [s5, l, fenceOnlyRaceLaunch, raceNext, Next.cursor, eLd] using hseg
  -- Step 6: agent 1 fires plain load of raceCell (cross-rank symmetric read)
  let s6 : Config RacePC :=
    { s5 with
      history := s5.history ++ [.issued raceAgent1 eLd]
      pc := Function.update s5.pc raceAgent1 (some (.ready .done)) }
  have mv6 : step l s5 (.agent raceAgent1) s6 := by
    have hfg : FireGroup l raceAgent1 s5.toMachine [eLd] s6.toMachine [some (s5.mem.cell raceCell)] := by
      refine FireGroup.cons ?_ ?_ ?_
        (Fire.load (s := s5.toMachine) (a := raceAgent1) (p := raceCell) (m := .plain))
        (FireGroup.nil _)
      · intro k p m hacc
        simp only [eLd, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        simp [raceCell, dstAddr, raceAgent1, p2pThreadAgent, AccessibleAt, Accessible, l,
          fenceOnlyRaceLaunch, TileScaleP2P.isSymm]
      · intro k p m hacc
        simp only [eLd, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        apply no_inFlight_of_no_init
        intro occ ho ag tr
        simp only [s5, s4, s3, s2, s1, List.mem_append, List.mem_singleton] at ho
        rcases ho with ((((rfl | rfl) | rfl) | rfl) | rfl) <;>
          simp [Occurrence.event?, eSt, eFn]
      · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s5, s4, s3, s2, s1, s0, Launch.initial] at ho
    exact step.fire (l := l) (s := s5) (a := raceAgent1) (h := eLd) (t := []) (k := fun _ => .done)
      (final := s6.toMachine) (values := [some (s5.mem.cell raceCell)]) (by simp [s5])
      (fun y hy => by simp at hy; subst hy; simp [eLd, raceAgent1, p2pThreadAgent, Agent.within])
      hfg
  have hrun : Run l s0
      [.agent raceAgent0, .agent raceAgent0, .agent raceAgent0,
       .agent raceAgent0, .agent raceAgent1, .agent raceAgent1] s6 :=
    .cons mv1 (.cons mv2 (.cons mv3 (.cons mv4 (.cons mv5 (.cons mv6 (.nil _))))))
  have hhist : s6.history =
      [.segment raceAgent0 ∅ ∅, .issued raceAgent0 eSt, .segment raceAgent0 ∅ ∅,
       .issued raceAgent0 eFn, .segment raceAgent1 ∅ ∅, .issued raceAgent1 eLd] := by
    simp [s6, s5, s4, s3, s2, s1]
  have honly : ∀ x ∈ s6.history, (∃ a r w, x = .segment a r w) ∨
      (∃ a ag q k d, x = .issued a ⟨ag, .access k q .plain, d⟩) ∨
      (∃ a ag d, x = .issued a ⟨ag, .fence .plain, d⟩) := by
    intro x hx
    rw [hhist] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl
    · exact .inl ⟨raceAgent0, ∅, ∅, rfl⟩
    · exact .inr (.inl ⟨raceAgent0, raceAgent0, raceCell, .store, .store (.of .int 42), rfl⟩)
    · exact .inl ⟨raceAgent0, ∅, ∅, rfl⟩
    · exact .inr (.inr ⟨raceAgent0, raceAgent0, .noValue, rfl⟩)
    · exact .inl ⟨raceAgent1, ∅, ∅, rfl⟩
    · exact .inr (.inl ⟨raceAgent1, raceAgent1, raceCell, .load, .noValue, rfl⟩)
  have hnoHB : ¬ HB l s6.history raceCell 1 5 := by
    intro hb
    have hpeq := hb_same_program_of_plain_and_fence honly hb (.issued raceAgent0 eSt)
      (.issued raceAgent1 eLd) (by rw [hhist]; rfl) (by rw [hhist]; rfl)
    simp only [Occurrence.program?, Option.some.injEq] at hpeq
    exact hne01 hpeq.symm
  have hrace : DataRace l s6.history := by
    refine ⟨1, 5, .issued raceAgent0 eSt, .issued raceAgent1 eLd, raceCell, .store, .load,
      .plain, .plain, by decide, by rw [hhist]; rfl, by rw [hhist]; rfl,
      by simp [Occurrence.access, eSt, Event.accesses],
      by simp [Occurrence.access, eLd, Event.accesses],
      Or.inl rfl, by simp [Mode.AtomicFor], hnoHB⟩
  exact hdrf _ s6 hrun hrace

/-- **Negative control 2**: non-zero positional and keyword arguments to `T.fence_sys` are
refused fail-closed through `resolveCutWithP2P`. -/
theorem neg_fence_sys_args_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    resolveCutWithP2P q (.invoke `T.fence_sys [.pos (.integer 1)]) a layout =
      .error "fence_sys takes no arguments" ∧
    resolveCutWithP2P q (.invoke `T.fence_sys [.keyword `scope (.string "sys")]) a layout =
      .error "fence_sys takes no arguments" :=
  ⟨rfl, rfl⟩

/-- **Negative control 3 (16-byte alignment refusal)**: on `promotedBody`'s exact `T.get_block`
call with `block_M = 2` and `bx = 1` (so `bx * block_M = 2`, not a multiple of the 4-element
float32 16-byte chunk size), `resolveCutWithP2P` fails closed with
`"get_block range is not 16-byte aligned"`. -/
theorem neg_unaligned_get_block_refused :
    let q := postPrefixCursor 2 2 2 ⟨0, by decide⟩ ⟨1, by decide⟩
    let a := p2pThreadAgent ⟨0, by decide⟩ 1 0
    resolveCutWithP2P q promotedGetBlockStmt a (fun _ => none) =
      .error "get_block range is not 16-byte aligned" := by
  rfl'

/-- **Negative control 4 (empty thread without `dropEmpty`)**: with `block_M = 4, threads = 2`,
thread 1 owns `GetBlockCut.elems 2 4 4 1 = []`, so `resolveCutWithP2P` fails closed with
`"get_block thread has no element"`. -/
theorem neg_empty_thread_refused :
    let q := postPrefixCursor 1 4 2 ⟨0, by decide⟩ ⟨0, by decide⟩
    let a := p2pThreadAgent ⟨0, by decide⟩ 0 1
    resolveCutWithP2P q promotedGetBlockStmt a (fun _ => none) =
      .error "get_block thread has no element" := by
  rfl'

/-- **Negative control 5 (non-thread agent on `T.get_block`)**: a CTA agent is refused fail-closed
by `resolveCutWithP2P` on `T.get_block` (`"get_block needs a thread agent"`), whereas
`T.fence_sys()` succeeds for a CTA agent. -/
theorem neg_cta_agent_get_block_refused (q : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    resolveCutWithP2P q promotedGetBlockStmt (ctaAgent ⟨0, by decide⟩ 0) layout =
      .error "get_block needs a thread agent" ∧
    resolveCutWithP2P q promotedFenceSysStmt (ctaAgent ⟨0, by decide⟩ 0) layout =
      .ok (.emitGroup ⟨ctaAgent ⟨0, by decide⟩ 0, .fence .plain, .noValue⟩ [] fun _ => .ok q) :=
  ⟨rfl, rfl⟩

/-! ## 6. Axiom and trust-assumption audits -/

#axiomsClean verbatimBody_eq
#axiomsClean verbatimBody_eq_control_snoc_fence
#axiomsClean raw_alloc_uint64_refused
#axiomsClean raw_peArg_indexed_rank_refused
#axiomsClean promotedBody_from_verbatim
#axiomsClean siteWithP2P_getBlock
#axiomsClean siteWithP2P_putBlock
#axiomsClean siteWithP2P_fenceSys
#axiomsClean siteWithP2P_fenceGpu
#axiomsClean siteWithP2P_eq_blockTransfer
#axiomsClean resolveCutWithP2P_getBlock
#axiomsClean resolveCutWithP2P_putBlock
#axiomsClean resolveCutWithP2P_fenceSys
#axiomsClean resolveCutWithP2P_eq_blockTransfer
#axiomsClean cutAfterWithP2P_memory
#axiomsClean effectWithP2P_sound_lib
#axiomsClean checkedEffectWithP2P_sound_lib
#axiomsClean programWithP2P_sound_lib
#axiomsClean programWithP2P_sound
#axiomsClean boundLaunchWithP2P_footprints
#axiomsClean programWithP2P_run
#axiomsClean resolveCutWithP2P_getBlock_no_syncEdge
#axiomsClean resolveCutWithP2P_fenceSys_no_syncEdge
#axiomsClean programWithP2P_eq_blockTransfer_of_noFence
#axiomsClean p2pScaleArgs_threadAgent
#axiomsClean p2pThreads_at
#axiomsClean p2pScaleArgs_valid
#axiomsClean p2pGenLaunch_footprints
#axiomsClean postPrefix_getBlockPlan
#axiomsClean p2pGenLaunch_start_prefix
#axiomsClean p2pGenLaunch_getBlock_pair_step
#axiomsClean p2pGenLaunch_fence_and_finish
#axiomsClean genLaunch_event_matches_correct_and_program
#axiomsClean genLaunch_partition_matches_correct_post
#axiomsClean witness_multithread_multicta_traces
#axiomsClean witness_dropEmpty_thread1
#axiomsClean witness_full_s4_run_satisfies_correct_post
#axiomsClean neg_fence_sys_alone_not_drf
#axiomsClean neg_fence_sys_args_refused
#axiomsClean neg_unaligned_get_block_refused
#axiomsClean neg_empty_thread_refused
#axiomsClean neg_cta_agent_get_block_refused

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.genLaunch_event_matches_correct_and_program:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.genLaunch_event_matches_correct_and_program

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.genLaunch_partition_matches_correct_post:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.genLaunch_partition_matches_correct_post

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.boundLaunchWithP2P_footprints:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.boundLaunchWithP2P_footprints

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.witness_full_s4_run_satisfies_correct_post:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.witness_full_s4_run_satisfies_correct_post

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.neg_fence_sys_alone_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink.neg_fence_sys_alone_not_drf

end VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink
