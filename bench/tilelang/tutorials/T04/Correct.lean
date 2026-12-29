import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Scale.Scoped
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.UnrollScopedReach
import bench.tilelang.tutorials.T04.References.K6AllToAll
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 04 (K6) — DeepSeek-Style BF16 All-to-All S4 Proof (#2774 Phase 2 PR 5)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) and completion (`Completes`)
for **both** Dispatch (`MODE = 0`) and Combine (`MODE = 1`), plus **end-to-end Dispatch → Combine
Round-Trip token restoration**, on the verbatim `tilescale { ... }` quotation
`References.K6AllToAll.program` (a project-authored port targeting TileScale `71e71457`; the
pinned upstream TileScale tree has no such tutorial), lowered directly through the shared
per-agent TileScale front end (`Program.bind` + local `foldStaticParamConds` +
`ScaleArgs.ofProgram` + `Program.threadBody` + `Unroll.threadLaunchWithPutBlock` /
`Unroll.programWithPutBlock` + `PutBlockCut.resolvePutBlock`, with zero
`bench/tilelang/tutorials/Common.lean` dependency).

## Scope disclosure (BF16 Dispatch & Combine only, reduced fixed routing instance)
- **Project-authored port & shared per-agent TileScale front end:** `References.K6AllToAll.program`
  is specialized via `Program.bind` and local `foldStaticParamConds` (folding only constant
  integer-equality conditionals in bound parameter shapes; all kernel body statements remain
  untouched). Its body is extracted via `Program.threadBody` with launch-fact declarations
  `MemCut.declareRanks 2` and `SyncCut.declareThreads 1`, its per-thread arguments are constructed
  via `ScaleArgs.ofProgram`, and its S4 launches are constructed directly via
  `Unroll.threadLaunchWithPutBlock` (`k6DispatchRawLaunch` / `k6CombineRawLaunch`, state-independent
  of `init`) and wrapped by `ReachWrap.wrapLaunch` (`k6DispatchLaunch` / `k6CombineLaunch`) for
  `SoundLaunch` / `ImplementsAll` (step-for-step forward/reverse bisimilar to the raw launches).
- **BF16-only scope:** Covers the complete repaired BF16 Dispatch (`MODE = 0`) and Combine
  (`MODE = 1`) protocol of `References.K6AllToAll.program`. The optional inline
  `--online_quant_fp8` pointer-reinterpretation branch of `04-deepseek-infer-all2all-fixed.py`
  is outside TileScale `71e71457` `T.Tensor` typing (disclosed in `T04/REPORT.md`).
- **Reduced 16-byte-aligned geometry & one fixed asymmetric routing instance:** Proved for one
  reduced 2-rank instance (`WORLD_SIZE = 2`, `HIDDEN = 8` [1 full 16-byte `bfloat16` chunk],
  `MAX_M = 2`, `NUM_TOT_EXPERTS = 6`, `EXPERTS_PER_RANK = 3` [`EXPERTS_PER_RANK + 1 = 4` `int32`s
  = 1 full 16-byte chunk, `SPLITS_STRIDE = 8` = 2 chunks], `CALL_COUNT = 2`, `ACT_POS = 0`,
  `THREADS = 1`, `dtype = "bfloat16"`, `reach := .global`) under explicit initial-state
  preconditions (`K6DispatchMeta init`, `K6DispatchInputs init`, `K6FreshSignals init` for
  Dispatch; `K6CombineMeta init`, `K6CombineInputs init`, `K6FreshSignals init` for Combine)
  fixing one concrete 1/1/2/0 asymmetric routing instance (1-row local route, 1-row remote route,
  2-row remote route, and 0-row empty route), not arbitrary dynamic split tables.
- **AST negative controls directly on `K6AllToAll.program` via `Unroll.threadLaunchWithPutBlock`
  (one kind of change, applied to every matching site):**
  1. `k6_neg_scope_gpu` (and `k6Raw_neg_scope_gpu`): mutating every `scope="sys"` → `scope="gpu"`
     directly in `k6DispatchSpec` yields a reachable S4 `DataRace` (`¬ DRF`) on `signal`.
  2. `k6_neg_volatile_wait` (and `k6Raw_neg_volatile_wait`): mutating every
     `semantics="acquire"` → `semantics="volatile"` directly in `k6DispatchSpec` yields a
     reachable S4 `DataRace` (`¬ DRF`) on `signal`.

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T04.Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.DeepEP.UnrollScopedReach
open VeriTile.Bench.TileScaleTutorials.T04.References
open private assign lookupView from VeriTile.TileLang.DSL.Expr
open private resolveGuard from VeriTile.TileLang.Scale.Cursor
open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch
open private single extents span from VeriTile.TileLang.DSL.Loops
open private result from VeriTile.TileLang.Scale.CursorEvent
open private int32Lit int64Lit from VeriTile.TileLang.Scale.CursorLoop

/-! ## 1. Addresses, Symmetric Heap, AST Specialization, and Shared Front-End Launches -/

/-- Region name produced by `ScaleArgs.ofProgram` for buffer identifier `n`. -/
abbrev bufReg (n : Name) : RegionName := ⟨n.toString⟩

def sendAddr (r off : Nat) : Addr := ⟨.global r, bufReg `send_tensor, off⟩
def dataSrcAddr (r off : Nat) : Addr := ⟨.global r, bufReg `data_src, off⟩
def dataDstAddr (r off : Nat) : Addr := ⟨.global r, bufReg `data_dst, off⟩
def splitsSrcAddr (r off : Nat) : Addr := ⟨.global r, bufReg `splits_src, off⟩
def splitsDstAddr (r off : Nat) : Addr := ⟨.global r, bufReg `splits_dst, off⟩
def sigAddr (r off : Nat) : Addr := ⟨.global r, bufReg `signal, off⟩
def cumsumAddr (r off : Nat) : Addr := ⟨.global r, bufReg `send_splits_cumsum, off⟩
def recvOffAddr (r off : Nat) : Addr := ⟨.global r, bufReg `recv_offset, off⟩

/-- Standard `CellWrites` backed by `DistState.putCell` (used for the concrete witness). -/
def k6StdCells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by unfold DistState.SameLocal DistState.view; cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Symmetric heap for K6: `data_src`, `data_dst`, `splits_src`, `splits_dst`, and `signal`
are symmetric; `send_tensor`, `send_splits_cumsum`, and `recv_offset` are local. -/
def k6Symm (reg : RegionName) : Bool :=
  decide (reg = bufReg `data_src) || decide (reg = bufReg `data_dst) ||
  decide (reg = bufReg `splits_src) || decide (reg = bufReg `splits_dst) ||
  decide (reg = bufReg `signal)

/-- Typed `int32` signal-word reading for `signal` (used by `Cursor.resolveWait`/`resolveSt`). -/
def k6SignalRegion (_ : Addr) : Option Frontend.SignalRegion.Reading := some .int32

private def foldConstCondFuel : Nat → Value → Value
  | 0, v => v
  | fuel + 1, v =>
    match v with
    | .conditional yes (.binary .eq (.integer a) (.integer b)) no =>
      if a == b then foldConstCondFuel fuel yes else foldConstCondFuel fuel no
    | .conditional yes cond no =>
      .conditional (foldConstCondFuel fuel yes) (foldConstCondFuel fuel cond) (foldConstCondFuel fuel no)
    | .binary op x y => .binary op (foldConstCondFuel fuel x) (foldConstCondFuel fuel y)
    | .neg x => .neg (foldConstCondFuel fuel x)
    | .not x => .not (foldConstCondFuel fuel x)
    | .tuple xs => .tuple (xs.map (foldConstCondFuel fuel))
    | .list xs => .list (xs.map (foldConstCondFuel fuel))
    | .index b cs =>
      .index b (cs.map fun
        | .atIndex x => .atIndex (foldConstCondFuel fuel x)
        | .slice lo hi => .slice (lo.map (foldConstCondFuel fuel)) (hi.map (foldConstCondFuel fuel)))
    | .call c args =>
      .call c (args.map fun
        | .pos x => .pos (foldConstCondFuel fuel x)
        | .keyword k x => .keyword k (foldConstCondFuel fuel x))
    | other => other

private def foldParamConds : Parameter → Parameter
  | .tensor n sh ty => .tensor n (foldConstCondFuel 16 sh) ty
  | p => p

/-- Local shape-conditional folder (`#2774` Q5): folds only constant integer-equality conditionals
in bound tensor parameter shapes, leaving all kernel body statements untouched. -/
def foldStaticParamConds (p : Program) : Program :=
  match p.definition with
  | .factory f macros prim ret =>
    { p with definition := .factory f macros { prim with params := prim.params.map foldParamConds } ret }
  | .direct proc =>
    { p with definition := .direct { proc with params := proc.params.map foldParamConds } }

/-- Reduced 16-byte-aligned specialization of verbatim `K6AllToAll.program`:
`WORLD_SIZE = 2`, `HIDDEN = 8` (1 full 16-byte `bfloat16` chunk), `MAX_M = 2`,
`NUM_TOT_EXPERTS = 6` (`EXPERTS_PER_RANK = 3`, `EXPERTS_PER_RANK + 1 = 4` = 1 full 16-byte
`int32` chunk, `SPLITS_STRIDE = 8`), `MODE ∈ {0, 1}`, `CALL_COUNT = 2`, `ACT_POS = 0`,
`THREADS = 1`, `dtype = "bfloat16"`. -/
def k6Spec? (mode : Nat) : Except String Program := do
  let p ← K6AllToAll.program.bind
    [(`WORLD_SIZE, .integer 2), (`HIDDEN, .integer 8), (`MAX_M, .integer 2),
     (`NUM_TOT_EXPERTS, .integer 6), (`MODE, .integer mode),
     (`CALL_COUNT, .integer 2), (`ACT_POS, .integer 0), (`THREADS, .integer 1)]
  pure (foldStaticParamConds p)

def k6DispatchSpec : Program := (k6Spec? 0).toOption.getD K6AllToAll.program
def k6CombineSpec : Program := (k6Spec? 1).toOption.getD K6AllToAll.program

theorem k6Spec_valid :
    k6Spec? 0 = .ok k6DispatchSpec ∧
    k6DispatchSpec.accepted = Bool.true ∧
    k6DispatchSpec.noncoherentLoadsAccepted = Bool.true ∧
    k6Spec? 1 = .ok k6CombineSpec ∧
    k6CombineSpec.accepted = Bool.true ∧
    k6CombineSpec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

private def mutateKwArg (key : Name) (oldVal newVal : String) : Argument → Argument
  | .keyword k (.string s) =>
    if k == key && s == oldVal then .keyword k (.string newVal) else .keyword k (.string s)
  | a => a

private def mutateStmtKwFuel : Nat → Name → String → String → Statement → Statement
  | 0, _, _, _, s => s
  | fuel + 1, key, oldVal, newVal, s =>
    match s with
    | .invoke callee args => .invoke callee (args.map (mutateKwArg key oldVal newVal))
    | .branch c yes no =>
      .branch c (yes.map (mutateStmtKwFuel fuel key oldVal newVal))
        (no.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .loop bs it args body =>
      .loop bs it args (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .kernel grid bs body =>
      .kernel grid bs (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .role n body =>
      .role n (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .whileLoop c body =>
      .whileLoop c (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | other => other

/-- Rewrite every string keyword argument `key = oldVal` to `key = newVal` directly inside an
elaborated `Program` AST (one kind of change, applied to every matching site). -/
def mutateKwString (key : Name) (oldVal newVal : String) (p : Program) : Program :=
  match p.definition with
  | .factory f macros prim ret =>
    let prim' := { prim with body := prim.body.map (mutateStmtKwFuel 32 key oldVal newVal) }
    { p with definition := .factory f macros prim' ret }
  | .direct proc =>
    let proc' := { proc with body := proc.body.map (mutateStmtKwFuel 32 key oldVal newVal) }
    { p with definition := .direct proc' }

/-- Mutated K6 Dispatch AST with every `scope="sys"` downgraded to `scope="gpu"`. -/
def k6DispatchSpecGpu : Program := mutateKwString `scope "sys" "gpu" k6DispatchSpec

/-- Mutated K6 Dispatch AST with every `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k6DispatchSpecVolatile : Program := mutateKwString `semantics "acquire" "volatile" k6DispatchSpec

theorem k6DispatchSpecGpu_valid :
    k6DispatchSpecGpu.accepted = Bool.true ∧ k6DispatchSpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

theorem k6DispatchSpecVolatile_valid :
    k6DispatchSpecVolatile.accepted = Bool.true ∧ k6DispatchSpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

/-- Thread body extracted directly from `p` via `Program.threadBody`, prefixed with launch facts
`MemCut.declareRanks 2` and `SyncCut.declareThreads 1`. -/
def k6BodyOf (p : Program) : List Statement :=
  MemCut.declareRanks 2 :: SyncCut.declareThreads 1 ::
    (p.threadBody.toOption.map (·.code)).getD []

def k6Cta (r pid : Nat) : Cta := ⟨r, [pid]⟩
def k6Thread (r pid : Nat) : Agent := .thread (k6Cta r pid) 0 0

/-- Per-thread `ScaleArgs` built directly from `p` via `ScaleArgs.ofProgram`. -/
def k6ArgsOf (p : Program) (r pid : Nat) : Except String ScaleArgs :=
  ScaleArgs.ofProgram p r 2 [pid] [0, 0, 0] k6Symm k6SignalRegion .triv Ops.supportConservative

/-- Active 4-thread participant map: 2 ranks × 2 CTAs (`pid ∈ {0, 1}`) × 1 thread (`t = 0`). -/
def k6ThreadsOf (p : Program) : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 0 =>
    if r < 2 ∧ pid < 2 then (k6ArgsOf p r pid).toOption else none
  | _ => none

/-- Block-barrier phase object for CTA `c` (`THREADS = 1`, 1 warp). -/
def k6PhaseObj (c : Cta) : Counter := SyncCut.phaseObject c 1

/-- Roster for each CTA's 1-thread block barrier phase object. -/
def k6Roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ id =>
    if r < 2 ∧ pid < 2 ∧ id = Primitive.blockPhaseId [] 1 then
      some [k6Thread r pid]
    else none
  | _ => none

/-- S4 launch environment for K6 (`reach := .global`, symmetric K6 heap, 1-D grid, 1-thread CTA
barrier rosters). -/
def k6Env (w : CellWrites) : Dist.Launch Unit where
  program _ := ⟨fun _ => ⟨.rank 0, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k6Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k6Roster
  cells := w

/-- Minimal 2-rank layout state passed to `Unroll.threadLaunchWithPutBlock` (`ScaleArgs.toExecFrame`
reads only `numRanks`, never any cell value). -/
def k6Layout : DistState := { DistState.single default with numRanks := 2 }

/-- Raw shared-TileScale-front-end launch built directly via `Unroll.threadLaunchWithPutBlock`
(`Unroll.programWithPutBlock` + `PutBlockCut.resolvePutBlock`) from `Program.threadBody` and
`ScaleArgs.ofProgram`. State-independent of the run's initial `DistState`. -/
noncomputable def k6RawLaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (Except String Scale.Cursor) :=
  Unroll.threadLaunchWithPutBlock (k6Env w) k6Layout (k6ThreadsOf p) (k6BodyOf p) [`signal]

/-- Reachable-state wrapper launch (`ReachWrap.wrapLaunch`) carrying full `SoundLaunch` and
step-for-step forward/reverse simulation with `k6RawLaunchOf p w`. -/
noncomputable def k6LaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (RPC (k6RawLaunchOf p w)) :=
  wrapLaunch (k6RawLaunchOf p w)

noncomputable abbrev k6DispatchRawLaunch (w : CellWrites) := k6RawLaunchOf k6DispatchSpec w
noncomputable abbrev k6CombineRawLaunch (w : CellWrites) := k6RawLaunchOf k6CombineSpec w
noncomputable abbrev k6DispatchGpuRawLaunch (w : CellWrites) := k6RawLaunchOf k6DispatchSpecGpu w
noncomputable abbrev k6DispatchVolRawLaunch (w : CellWrites) := k6RawLaunchOf k6DispatchSpecVolatile w

noncomputable abbrev k6DispatchLaunch (w : CellWrites) := k6LaunchOf k6DispatchSpec w
noncomputable abbrev k6CombineLaunch (w : CellWrites) := k6LaunchOf k6CombineSpec w
noncomputable abbrev k6DispatchGpuLaunch (w : CellWrites) := k6LaunchOf k6DispatchSpecGpu w
noncomputable abbrev k6DispatchVolLaunch (w : CellWrites) := k6LaunchOf k6DispatchSpecVolatile w

/-- Explicit `ScaleArgs` record for K6 Dispatch (`MODE = 0`). -/
def k6DispArgsVal (r pid : Nat) : ScaleArgs where
  rank := r
  numRanks := 2
  cta := ⟨r, [pid]⟩
  grid := [2]
  binders := [`pid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  symmetric := k6Symm
  signalRegion := k6SignalRegion
  tensors := [
    (`send_tensor, .region ⟨⟨.global r, bufReg `send_tensor, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩),
    (`data_src, .region ⟨⟨.global r, bufReg `data_src, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩),
    (`data_dst, .region ⟨⟨.global r, bufReg `data_dst, 0⟩, Expr.denseAxes [8, 8], .bf16, Bool.false⟩),
    (`splits_src, .region ⟨⟨.global r, bufReg `splits_src, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩),
    (`splits_dst, .region ⟨⟨.global r, bufReg `splits_dst, 0⟩, Expr.denseAxes [16], .int, Bool.false⟩),
    (`signal, .region ⟨⟨.global r, bufReg `signal, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩),
    (`send_splits_cumsum, .region ⟨⟨.global r, bufReg `send_splits_cumsum, 0⟩, Expr.denseAxes [7], .int, Bool.false⟩),
    (`recv_offset, .region ⟨⟨.global r, bufReg `recv_offset, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩)
  ]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative
  consts := []

/-- Explicit `ScaleArgs` record for K6 Combine (`MODE = 1`). -/
def k6CombArgsVal (r pid : Nat) : ScaleArgs where
  rank := r
  numRanks := 2
  cta := ⟨r, [pid]⟩
  grid := [2]
  binders := [`pid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  symmetric := k6Symm
  signalRegion := k6SignalRegion
  tensors := [
    (`send_tensor, .region ⟨⟨.global r, bufReg `send_tensor, 0⟩, Expr.denseAxes [4, 8], .bf16, Bool.false⟩),
    (`data_src, .region ⟨⟨.global r, bufReg `data_src, 0⟩, Expr.denseAxes [8, 8], .bf16, Bool.false⟩),
    (`data_dst, .region ⟨⟨.global r, bufReg `data_dst, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩),
    (`splits_src, .region ⟨⟨.global r, bufReg `splits_src, 0⟩, Expr.denseAxes [16], .int, Bool.false⟩),
    (`splits_dst, .region ⟨⟨.global r, bufReg `splits_dst, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩),
    (`signal, .region ⟨⟨.global r, bufReg `signal, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩),
    (`send_splits_cumsum, .region ⟨⟨.global r, bufReg `send_splits_cumsum, 0⟩, Expr.denseAxes [7], .int, Bool.false⟩),
    (`recv_offset, .region ⟨⟨.global r, bufReg `recv_offset, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩)
  ]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative
  consts := []

private theorem k6ArgsOf_disp_eq (r pid : Fin 2) :
    k6ArgsOf k6DispatchSpec r.val pid.val = .ok (k6DispArgsVal r.val pid.val) := by
  unfold k6ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k6DispatchSpec.mode = .tileScale from rfl, k6Spec_valid.2.1]
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6ArgsOf_comb_eq (r pid : Fin 2) :
    k6ArgsOf k6CombineSpec r.val pid.val = .ok (k6CombArgsVal r.val pid.val) := by
  unfold k6ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k6CombineSpec.mode = .tileScale from rfl, k6Spec_valid.2.2.2.2.1]
  fin_cases r <;> fin_cases pid <;> rfl

set_option maxHeartbeats 800000 in
private theorem k6ArgsOf_gpu_eq (r pid : Fin 2) :
    k6ArgsOf k6DispatchSpecGpu r.val pid.val = .ok (k6DispArgsVal r.val pid.val) := by
  unfold k6ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k6DispatchSpecGpu.mode = .tileScale from rfl, k6DispatchSpecGpu_valid.1]
  fin_cases r <;> fin_cases pid <;> rfl

set_option maxHeartbeats 800000 in
private theorem k6ArgsOf_vol_eq (r pid : Fin 2) :
    k6ArgsOf k6DispatchSpecVolatile r.val pid.val = .ok (k6DispArgsVal r.val pid.val) := by
  unfold k6ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  rw [show k6DispatchSpecVolatile.mode = .tileScale from rfl, k6DispatchSpecVolatile_valid.1]
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6DispArgsVal_agent (r pid : Nat) :
    (k6DispArgsVal r pid).threadAgent = k6Thread r pid := by
  simp [k6DispArgsVal, k6Thread, k6Cta, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
    ScaleArgs.linearThreadIdx, warpSize]

private theorem k6CombArgsVal_agent (r pid : Nat) :
    (k6CombArgsVal r pid).threadAgent = k6Thread r pid := by
  simp [k6CombArgsVal, k6Thread, k6Cta, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
    ScaleArgs.linearThreadIdx, warpSize]

theorem k6Body_uniform_disp : Nested.uniformCheck (k6BodyOf k6DispatchSpec) = .ok () := by
  decide +kernel

theorem k6Body_uniform_comb : Nested.uniformCheck (k6BodyOf k6CombineSpec) = .ok () := by
  decide +kernel

theorem k6Body_uniform_gpu : Nested.uniformCheck (k6BodyOf k6DispatchSpecGpu) = .ok () := by
  decide +kernel

theorem k6Body_uniform_vol : Nested.uniformCheck (k6BodyOf k6DispatchSpecVolatile) = .ok () := by
  decide +kernel

/-! ## 2. `SoundLaunch` via `ReachWrap.wrap_soundLaunch_ownActor` & Barrier-Phase Invariant -/

private theorem sameLocal_symm {a : Agent} {σ τ : DistState}
    (h : DistState.SameLocal a σ τ) : DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at h ⊢
  have h1 := congrArg BlockState.regs h
  have h2 := congrArg BlockState.pids h
  have h3 := congrArg BlockState.undef h
  have h4 := congrArg BlockState.numPids h
  cases hσ : σ.view a; cases hτ : τ.view a
  rw [hσ, hτ] at h1 h2 h3 h4
  simp only at h1 h2 h3 h4
  simp only [h1, h2, h3, h4]

private theorem unroll_programWithPutBlock_nextLocal (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hk : ContractsSoundAt ctx (Ops.libraryAt ctx.mode ctx.support ctx.rounding))
    (ha : AllocsScoped ctx) :
    (Unroll.programWithPutBlock ctx layout).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | error _ => rfl
  | ok p =>
    change DistState.AgreesOn ((Unroll.walkWithPutBlock ctx layout p).reads (p.frame σ)) σ τ at hag
    change DistState.SameLocal ctx.agent σ τ at hl
    cases hw : (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) with
    | ok fr =>
      exact (Unroll.nextWithPutBlock_determine_lib hk ha hag hl hw).symm
    | error e =>
      have hs := Unroll.walkWith_sound_lib Cursor.resolveCutWithPutBlock hk ha layout p
      cases hτ : (Unroll.walkWithPutBlock ctx layout p).run (p.frame τ) with
      | error _ =>
        change ((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= _).toOption.getD Next.finish =
          ((Unroll.walkWithPutBlock ctx layout p).run (p.frame τ) >>= _).toOption.getD Next.finish
        rw [hw, hτ]; rfl
      | ok fr' =>
        have hag' : DistState.AgreesOn ((Unroll.walkWithPutBlock ctx layout p).reads (p.frame τ)) τ σ := by
          intro q hq
          have hreq := (hs.fx.determine (p.frame σ) τ hag hl).1
          have hq' : q ∈ (Unroll.walkWithPutBlock ctx layout p).reads (p.frame σ) := by
            show q ∈ (Unroll.walkWithPutBlock ctx layout p).fx.reads (p.frame σ)
            rw [← hreq]; exact hq
          exact (hag q hq').symm
        obtain ⟨g', hg'⟩ := hs.rest (p.frame τ) σ hag' (sameLocal_symm hl) fr'.1 fr'.2 hτ
        change (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) = .ok (g', fr'.2) at hg'
        rw [hw] at hg'; cases hg'

private theorem k6Raw_nextLocal (p : Program) (w : CellWrites) :
    ∀ a, ((k6RawLaunchOf p w).program a).NextLocal := by
  intro a
  unfold k6RawLaunchOf Unroll.threadLaunchWithPutBlock Unroll.threadLaunchWith
  dsimp only
  cases h : k6ThreadsOf p a with
  | none => intro pc σ τ _ _; rfl
  | some args =>
    dsimp only
    split
    · exact unroll_programWithPutBlock_nextLocal args.worker args.signalRegion
        (contractsSoundAt_libraryAt args.worker) (thread_allocsScoped _ _ _)
    · intro pc σ τ _ _; rfl

private theorem k6Raw_pidLength (p : Program) (w : CellWrites) :
    ∀ a c, ((k6RawLaunchOf p w).start a).isSome → a.cta? = some c →
      c.pid.length = (k6RawLaunchOf p w).gridRank c.rank := by
  intro a c hs hcta
  cases a with
  | thread ct g t =>
    cases ct with | mk r ps =>
      cases ps with
      | nil =>
        simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
          Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, k6ThreadsOf] at hs
        cases hu : Nested.uniformCheck (k6BodyOf p) <;> simp [hu] at hs
      | cons pid rs =>
        cases rs with
        | nil =>
          simp only [Agent.cta?, Option.some.injEq] at hcta
          subst hcta; rfl
        | cons _ _ =>
          simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
            Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, k6ThreadsOf] at hs
          cases hu : Nested.uniformCheck (k6BodyOf p) <;> simp [hu] at hs
  | _ =>
    simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
      Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, k6ThreadsOf] at hs
    cases hu : Nested.uniformCheck (k6BodyOf p) <;> simp [hu] at hs

private theorem k6DispArgs_scoped (r pid : Fin 2) :
    Expr.Scoped (k6Thread r.val pid.val)
      (match (k6DispArgsVal r.val pid.val).toExecFrame k6Layout none with
       | .ok fr => fr.names | .error _ => []) := by
  fin_cases r <;> fin_cases pid
  all_goals
    intro m reg hm
    dsimp only [Fin.val_zero, Fin.val_one] at hm ⊢
    change (m, Expr.Scalar.region reg) ∈ _ at hm
    simp only [k6DispArgsVal, ScaleArgs.toExecFrame, ScaleArgs.valid, k6Layout,
      List.zip, List.map, List.cons_append, List.nil_append] at hm
    rcases List.mem_cons.mp hm with h | hm
    · injection h with _ hv; cases hv
    · rcases List.mem_cons.mp hm with h | hm
      · injection h with _ hv; cases hv; rfl
      · rcases List.mem_cons.mp hm with h | hm
        · injection h with _ hv; cases hv; rfl
        · rcases List.mem_cons.mp hm with h | hm
          · injection h with _ hv; cases hv; rfl
          · rcases List.mem_cons.mp hm with h | hm
            · injection h with _ hv; cases hv; rfl
            · rcases List.mem_cons.mp hm with h | hm
              · injection h with _ hv; cases hv; rfl
              · rcases List.mem_cons.mp hm with h | hm
                · injection h with _ hv; cases hv; rfl
                · rcases List.mem_cons.mp hm with h | hm
                  · injection h with _ hv; cases hv; rfl
                  · rcases List.mem_cons.mp hm with h | hm
                    · injection h with _ hv; cases hv; rfl
                    · exact absurd hm (List.not_mem_nil)

private theorem k6CombArgs_scoped (r pid : Fin 2) :
    Expr.Scoped (k6Thread r.val pid.val)
      (match (k6CombArgsVal r.val pid.val).toExecFrame k6Layout none with
       | .ok fr => fr.names | .error _ => []) := by
  fin_cases r <;> fin_cases pid
  all_goals
    intro m reg hm
    dsimp only [Fin.val_zero, Fin.val_one] at hm ⊢
    change (m, Expr.Scalar.region reg) ∈ _ at hm
    simp only [k6CombArgsVal, ScaleArgs.toExecFrame, ScaleArgs.valid, k6Layout,
      List.zip, List.map, List.cons_append, List.nil_append] at hm
    rcases List.mem_cons.mp hm with h | hm
    · injection h with _ hv; cases hv
    · rcases List.mem_cons.mp hm with h | hm
      · injection h with _ hv; cases hv; rfl
      · rcases List.mem_cons.mp hm with h | hm
        · injection h with _ hv; cases hv; rfl
        · rcases List.mem_cons.mp hm with h | hm
          · injection h with _ hv; cases hv; rfl
          · rcases List.mem_cons.mp hm with h | hm
            · injection h with _ hv; cases hv; rfl
            · rcases List.mem_cons.mp hm with h | hm
              · injection h with _ hv; cases hv; rfl
              · rcases List.mem_cons.mp hm with h | hm
                · injection h with _ hv; cases hv; rfl
                · rcases List.mem_cons.mp hm with h | hm
                  · injection h with _ hv; cases hv; rfl
                  · rcases List.mem_cons.mp hm with h | hm
                    · injection h with _ hv; cases hv; rfl
                    · exact absurd hm (List.not_mem_nil)

private theorem k6Raw_unrollStarts_param (p : Program) (w : CellWrites)
    (argsVal : Nat → Nat → ScaleArgs)
    (hargs : ∀ r pid : Fin 2, k6ArgsOf p r.val pid.val = .ok (argsVal r.val pid.val))
    (hagent : ∀ r pid : Nat, (argsVal r pid).threadAgent = k6Thread r pid)
    (huni : Nested.uniformCheck (k6BodyOf p) = .ok ())
    (hscoped : ∀ r pid : Fin 2,
      Expr.Scoped (k6Thread r.val pid.val)
        (match (argsVal r.val pid.val).toExecFrame k6Layout none with
         | .ok fr => fr.names | .error _ => [])) :
    UnrollStartsWith Cursor.resolveCutWithPutBlock (k6RawLaunchOf p w) := by
  intro a pc hst
  cases a with
  | thread c g t =>
    cases c with | mk r ps =>
      cases ps with
      | nil =>
        simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
          Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni, k6ThreadsOf] at hst
        cases hst
      | cons pid rs =>
        cases rs with
        | nil =>
          cases g with
          | succ _ =>
            simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
              Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni, k6ThreadsOf] at hst
            cases hst
          | zero =>
            cases t with
            | succ _ =>
              simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
                Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni, k6ThreadsOf] at hst
              cases hst
            | zero =>
              by_cases hlt : r < 2 ∧ pid < 2
              · have hth : k6ThreadsOf p (k6Thread r pid) = some (argsVal r pid) := by
                  simp only [k6ThreadsOf, k6Thread, k6Cta, hlt.1, hlt.2, and_self, ↓reduceIte,
                    hargs ⟨r, hlt.1⟩ ⟨pid, hlt.2⟩, Except.toOption]
                have hst' : pc = Unroll.unrollStart <$>
                    (argsVal r pid).initialCursor k6Layout (k6BodyOf p) [`signal] none := by
                  change ((Nested.threadLaunch (k6Env w) k6Layout (k6ThreadsOf p) (k6BodyOf p) [`signal] none).start
                    (k6Thread r pid)).map (Unroll.unrollStart <$> ·) = some pc at hst
                  rw [Nested.threadLaunch_start huni] at hst
                  simp only [Scale.threadLaunch, hth, if_pos (hagent r pid).symm, Option.map_some,
                    Option.some.injEq] at hst
                  exact hst.symm
                refine ⟨fun q hq => ?_,
                  (argsVal r pid).worker, (argsVal r pid).signalRegion,
                  Ops.libraryAt (argsVal r pid).worker.mode (argsVal r pid).worker.support
                    (argsVal r pid).worker.rounding, ?_, ?_,
                  contractsSoundAt_libraryAt _, thread_allocsScoped _ _ _⟩
                · rw [hst'] at hq
                  unfold ScaleArgs.initialCursor at hq
                  cases hf : (argsVal r pid).toExecFrame k6Layout none with
                  | error _ => simp [hf, bind, Except.bind] at hq
                  | ok fr =>
                    simp only [hf, bind, Except.bind, Functor.map, Except.map] at hq
                    cases hlb : lowerBody (argsVal r pid) (k6BodyOf p) with
                    | error _ => rw [hlb] at hq; cases hq
                    | ok bd =>
                      rw [hlb] at hq
                      simp only [Pure.pure, Except.pure, Except.ok.injEq] at hq
                      subst hq
                      have hsc := hscoped ⟨r, hlt.1⟩ ⟨pid, hlt.2⟩
                      rw [hf] at hsc; exact hsc
                · dsimp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
                    Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch]
                  have hag' : Agent.thread ⟨r, [pid]⟩ 0 0 = (argsVal r pid).threadAgent := (hagent r pid).symm
                  simp only [k6Thread, k6Cta] at hth
                  rw [hth]; dsimp only; rw [if_pos hag']
                · exact hagent r pid
              · simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
                  Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni, k6ThreadsOf,
                  if_neg hlt] at hst
                cases hst
        | cons _ _ =>
          simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
            Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni, k6ThreadsOf] at hst
          cases hst
  | _ =>
    simp only [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
      Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni, k6ThreadsOf] at hst
    cases hst

/-! ### Generic Barrier-Phase Invariant for `RosterDiscipline` (Arbitrary Initial `DistState`) -/

private def noAtomCall : Value → Bool
  | .call fn _ => fn != `T.atom_add && fn != `atom_add
  | _ => Bool.true

private def isIntOne : Value → Bool
  | .integer 1 => Bool.true
  | _ => Bool.false

mutual
private def k6SafeStmt : Statement → Bool
  | .assign (.variable n) v =>
    n != SyncCut.phaseName &&
    (n != SyncCut.threadsName || isIntOne v) &&
    noAtomCall v
  | .assign (.index _ _) v => noAtomCall v
  | .assign (.unpack _) _ => Bool.false
  | .update _ _ _ => Bool.false
  | .annotate _ _ _ => Bool.false
  | .invoke fn args =>
    (fn == `T.put_block) || (fn == `T.sync_threads && args.isEmpty) ||
    (fn == `T.st) || (fn == `T.wait_eq)
  | .branch _ yes no => k6SafeList yes && k6SafeList no
  | .loop bs _ _ body =>
    !bs.contains SyncCut.phaseName && !bs.contains SyncCut.threadsName && k6SafeList body
  | _ => Bool.false
private def k6SafeList : List Statement → Bool
  | [] => Bool.true
  | s :: ss => k6SafeStmt s && k6SafeList ss
end

/-- `g.names` extends `f.names` only by bindings that never rebind `SyncCut.phaseName` and bind
`SyncCut.threadsName` (if at all) only to `.integer 1`. -/
private def SuffixSafe (base cur : List (Name × Expr.Scalar)) : Prop :=
  ∃ add, cur = add ++ base ∧
    ∀ kv ∈ add, kv.1 ≠ SyncCut.phaseName ∧ (kv.1 = SyncCut.threadsName → kv.2 = .integer 1)

private theorem suffixSafe_refl (ns : List (Name × Expr.Scalar)) : SuffixSafe ns ns :=
  ⟨[], rfl, fun _ h => by cases h⟩

private theorem suffixSafe_trans {a b c : List (Name × Expr.Scalar)}
    (h1 : SuffixSafe a b) (h2 : SuffixSafe b c) : SuffixSafe a c := by
  obtain ⟨d1, rfl, hd1⟩ := h1
  obtain ⟨d2, rfl, hd2⟩ := h2
  refine ⟨d2 ++ d1, (List.append_assoc ..).symm, fun kv hkv => ?_⟩
  rcases List.mem_append.mp hkv with h | h
  · exact hd2 kv h
  · exact hd1 kv h

private theorem noAtomCall_int32Lit (z : Int) : noAtomCall (int32Lit z) = Bool.true := by
  unfold int32Lit; split <;> rfl

private theorem noAtomCall_int64Lit (w : Name) (z : Int) : noAtomCall (int64Lit w z) = Bool.true := by
  unfold int64Lit; split <;> rfl

private theorem mapM_opt_cons {α β : Type} (f : α → Option β) (x : α) (xs : List α) {ys : List β}
    (h : (x :: xs).mapM f = some ys) :
    ∃ y rest, f x = some y ∧ xs.mapM f = some rest ∧ ys = y :: rest := by
  simp only [List.mapM_cons, Bind.bind, Option.bind, Pure.pure] at h
  cases hx : f x with
  | none => rw [hx] at h; cases h
  | some y =>
    rw [hx] at h
    cases hxs : xs.mapM f with
    | none => rw [hxs] at h; cases h
    | some rest => rw [hxs] at h; cases h; exact ⟨y, rest, rfl, rfl, rfl⟩

private theorem k6SafeStmt_invoke_false {fn : Name} {args : List Argument}
    (h1 : fn ≠ `T.put_block) (h2 : fn ≠ `T.sync_threads) (h3 : fn ≠ `T.st) (h4 : fn ≠ `T.wait_eq) :
    k6SafeStmt (.invoke fn args) = Bool.false := by
  simp [k6SafeStmt, h1, h2, h3, h4]

private theorem k6SafeList_replayMapM (w64? : Option Name) :
    ∀ (Y : List (Name × Expr.Scalar)) {Rb : List Statement},
      (∀ kv ∈ Y, kv.1 ≠ SyncCut.phaseName ∧ (kv.1 = SyncCut.threadsName → kv.2 = .integer 1)) →
      Y.mapM (fun
        | (n, .integer z) => some (.assign (.variable n) (int32Lit z))
        | (n, .int64 z) => w64?.map fun w => .assign (.variable n) (int64Lit w z)
        | (n, .boolean b) => some (.assign (.variable n) (.boolean b))
        | (n, .region _) => some (.assign (.variable n) (.call `T.alloc_var []))
        | _ => none) = some Rb →
      k6SafeList Rb = Bool.true := by
  intro Y
  induction Y with
  | nil => intro Rb _ hrep; cases hrep; rfl
  | cons kv tl ih =>
    intro Rb hrev hrep
    obtain ⟨hd, rest, hhd, hrest, rfl⟩ := mapM_opt_cons _ kv tl hrep
    have hkv := hrev kv (List.mem_cons_self ..)
    have htl := fun x hx => hrev x (List.mem_cons_of_mem _ hx)
    have hrestSafe := ih htl hrest
    rcases kv with ⟨n, v⟩
    cases v with
    | integer z =>
      cases hhd
      simp only [k6SafeList, k6SafeStmt, noAtomCall_int32Lit, Bool.and_true, Bool.and_eq_true,
        Bool.or_eq_true, bne_iff_ne]
      refine ⟨⟨hkv.1, ?_⟩, hrestSafe⟩
      by_cases hnt : n = SyncCut.threadsName
      · right
        have hz := hkv.2 hnt
        injection hz with hz'; subst hz'
        rfl
      · exact Or.inl hnt
    | int64 z =>
      cases w64? with
      | none => cases hhd
      | some w =>
        cases hhd
        have hnt : n ≠ SyncCut.threadsName := fun h => by have := hkv.2 h; cases this
        simp only [k6SafeList, k6SafeStmt, noAtomCall_int64Lit, Bool.and_true, Bool.and_eq_true,
          Bool.or_eq_true, bne_iff_ne]
        exact ⟨⟨hkv.1, Or.inl hnt⟩, hrestSafe⟩
    | boolean b =>
      cases hhd
      have hnt : n ≠ SyncCut.threadsName := fun h => by have := hkv.2 h; cases this
      simp only [k6SafeList, k6SafeStmt, noAtomCall, Bool.and_true, Bool.and_eq_true,
        Bool.or_eq_true, bne_iff_ne]
      exact ⟨⟨hkv.1, Or.inl hnt⟩, hrestSafe⟩
    | region _ =>
      cases hhd
      have hnt : n ≠ SyncCut.threadsName := fun h => by have := hkv.2 h; cases this
      simp only [k6SafeList, k6SafeStmt, noAtomCall, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne]
      exact ⟨⟨⟨hkv.1, Or.inl hnt⟩, by decide, by decide⟩, hrestSafe⟩
    | «float» _ _ => cases hhd

private theorem k6SafeList_replayWith {base X : List (Name × Expr.Scalar)} {skip : Name}
    {Rb : List Statement}
    (hX : ∀ kv ∈ X, kv.1 ≠ SyncCut.phaseName ∧ (kv.1 = SyncCut.threadsName → kv.2 = .integer 1))
    (hrep : Unroll.replayWith? base skip X = some Rb) :
    k6SafeList Rb = Bool.true :=
  k6SafeList_replayMapM _ X.reverse (fun kv hkv => hX kv (List.mem_reverse.mp hkv)) hrep

private theorem k6SafeList_disp : k6SafeList (k6BodyOf k6DispatchSpec) = Bool.true := by
  decide +kernel

private theorem k6SafeList_comb : k6SafeList (k6BodyOf k6CombineSpec) = Bool.true := by
  decide +kernel

private def ThreadsOk (names : List (Name × Expr.Scalar)) : Prop :=
  names.lookup SyncCut.threadsName = none ∨ names.lookup SyncCut.threadsName = some (.integer 1)

private theorem threadsOk_eq_one {names : List (Name × Expr.Scalar)} {B : Nat}
    (ht : ThreadsOk names) (hB : SyncCut.threadsOf names = .ok B) : B = 1 := by
  unfold SyncCut.threadsOf at hB
  rcases ht with h | h <;> rw [h] at hB
  · cases hB
  · simp only [Int.reduceLT, ↓reduceIte, Except.ok.injEq] at hB
    omega

private theorem lookup_cons_ne {n m : Name} {v : Expr.Scalar} {names : List (Name × Expr.Scalar)}
    (hne : n ≠ m) : ((m, v) :: names).lookup n = names.lookup n := by
  simp [List.lookup, beq_false_of_ne hne]

private theorem phaseOf_cons_ne {m : Name} {v : Expr.Scalar} {names : List (Name × Expr.Scalar)}
    (hne : m ≠ SyncCut.phaseName) :
    SyncCut.phaseOf ((m, v) :: names) = SyncCut.phaseOf names := by
  simp [SyncCut.phaseOf, lookup_cons_ne hne.symm]

private theorem threadsOk_cons_ne {m : Name} {v : Expr.Scalar} {names : List (Name × Expr.Scalar)}
    (hne : m ≠ SyncCut.threadsName) (ht : ThreadsOk names) :
    ThreadsOk ((m, v) :: names) := by
  unfold ThreadsOk at ht ⊢
  rw [lookup_cons_ne hne.symm]; exact ht

private theorem phaseOf_clear (names : List (Name × Expr.Scalar)) :
    SyncCut.phaseOf (PutCut.clear names) = SyncCut.phaseOf names := by
  suffices h : (PutCut.clear names).lookup SyncCut.phaseName = names.lookup SyncCut.phaseName by
    simp [SyncCut.phaseOf, h]
  induction names with
  | nil => rfl
  | cons kv tl ih =>
    rcases kv with ⟨k, v⟩
    by_cases hr : PutCut.reserved k = Bool.true
    · have hne : SyncCut.phaseName ≠ k := by
        intro heq; subst heq; revert hr; decide
      simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        List.lookup, beq_false_of_ne hne]
      exact ih
    · have hrf : PutCut.reserved k = Bool.false := by cases h : PutCut.reserved k <;> simp_all
      simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.lookup]
      cases (SyncCut.phaseName == k)
      · exact ih
      · rfl

private theorem threadsOk_clear {names : List (Name × Expr.Scalar)} (ht : ThreadsOk names) :
    ThreadsOk (PutCut.clear names) := by
  suffices h : (PutCut.clear names).lookup SyncCut.threadsName = names.lookup SyncCut.threadsName by
    unfold ThreadsOk at ht ⊢; rw [h]; exact ht
  clear ht
  induction names with
  | nil => rfl
  | cons kv tl ih =>
    rcases kv with ⟨k, v⟩
    by_cases hr : PutCut.reserved k = Bool.true
    · have hne : SyncCut.threadsName ≠ k := by
        intro heq; subst heq; revert hr; decide
      simp only [PutCut.clear, List.filter_cons, hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        List.lookup, beq_false_of_ne hne]
      exact ih
    · have hrf : PutCut.reserved k = Bool.false := by cases h : PutCut.reserved k <;> simp_all
      simp only [PutCut.clear, List.filter_cons, hrf, Bool.not_false, ↓reduceIte, List.lookup]
      cases (SyncCut.threadsName == k)
      · exact ih
      · rfl

private theorem lookup_lowering_append {n : Name} (hlow : isLoweringName n = Bool.true)
    (l1 l2 : List (Name × Expr.Scalar)) :
    (Unroll.loweringNames l1 ++ Unroll.userNames l2).lookup n = l1.lookup n := by
  induction l1 with
  | nil =>
    simp only [Unroll.loweringNames, List.filter_nil, List.nil_append, List.lookup]
    induction l2 with
    | nil => rfl
    | cons kv tl ih =>
      rcases kv with ⟨k, v⟩
      by_cases hk : isLoweringName k = Bool.true
      · simp only [Unroll.userNames, List.filter_cons, hk, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        exact ih
      · have hkf : isLoweringName k = Bool.false := by cases h : isLoweringName k <;> simp_all
        have hne : n ≠ k := by intro heq; subst heq; rw [hlow] at hkf; cases hkf
        simp only [Unroll.userNames, List.filter_cons, hkf, Bool.not_false, ↓reduceIte,
          List.lookup, beq_false_of_ne hne]
        exact ih
  | cons kv tl ih =>
    rcases kv with ⟨k, v⟩
    by_cases hk : isLoweringName k = Bool.true
    · simp only [Unroll.loweringNames, List.filter_cons, hk, ↓reduceIte, List.cons_append, List.lookup]
      cases (n == k)
      · exact ih
      · rfl
    · have hkf : isLoweringName k = Bool.false := by cases h : isLoweringName k <;> simp_all
      have hne : n ≠ k := by intro heq; subst heq; rw [hlow] at hkf; cases hkf
      simp only [Unroll.loweringNames, List.filter_cons, hkf, Bool.false_eq_true, ↓reduceIte,
        List.lookup, beq_false_of_ne hne]
      exact ih

private theorem phaseOf_exitAt {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c q : Scale.Cursor} {ph : Nat}
    (hph : SyncCut.phaseOf c.names = .ok ph) (ht : ThreadsOk c.names)
    (hphf : SyncCut.phaseOf f.names = .ok ph) (htf : ThreadsOk f.names)
    (he : Unroll.exitAt f g i v Rb ss c = .ok q) :
    SyncCut.phaseOf q.names = .ok ph ∧ ThreadsOk q.names := by
  unfold Unroll.exitAt at he
  split at he
  · split at he
    · cases he; exact ⟨hphf, htf⟩
    · cases he
      refine ⟨?_, ?_⟩
      · unfold SyncCut.phaseOf at hph ⊢
        rw [lookup_lowering_append (by decide)]; exact hph
      · unfold ThreadsOk at ht ⊢
        rw [lookup_lowering_append (by decide)]; exact ht
  · cases he

private theorem k6SafeList_append {a b : List Statement}
    (ha : k6SafeList a = Bool.true) (hb : k6SafeList b = Bool.true) :
    k6SafeList (a ++ b) = Bool.true := by
  induction a with
  | nil => exact hb
  | cons s ss ih =>
    simp only [k6SafeList, Bool.and_eq_true] at ha
    simp only [List.cons_append, k6SafeList, ha.1, ih ha.2, Bool.and_self]

private theorem k6SafeList_dropWhile (p : Statement → Bool) {l : List Statement}
    (hl : k6SafeList l = Bool.true) : k6SafeList (l.dropWhile p) = Bool.true := by
  induction l with
  | nil => rfl
  | cons s ss ih =>
    simp only [k6SafeList, Bool.and_eq_true] at hl
    simp only [List.dropWhile]
    split
    · exact ih hl.2
    · simp only [k6SafeList, hl.1, hl.2, Bool.and_self]

private theorem k6SafeList_takeWhile (p : Statement → Bool) {l : List Statement}
    (hl : k6SafeList l = Bool.true) : k6SafeList (l.takeWhile p) = Bool.true := by
  induction l with
  | nil => rfl
  | cons s ss ih =>
    simp only [k6SafeList, Bool.and_eq_true] at hl
    simp only [List.takeWhile]
    split
    · simp only [k6SafeList, hl.1, ih hl.2, Bool.and_self]
    · rfl

private theorem k6SafeStmt_unit {i : Name} {v : Nat} {body : List Statement}
    (hi1 : i ≠ SyncCut.phaseName) (hi2 : i ≠ SyncCut.threadsName)
    (hb : k6SafeList body = Bool.true) :
    k6SafeStmt (Unroll.unit i v body) = Bool.true := by
  unfold Unroll.unit
  simp only [k6SafeStmt, List.contains_cons, List.contains_nil, Bool.or_false,
    beq_false_of_ne hi1.symm, beq_false_of_ne hi2.symm, Bool.not_false, Bool.true_and]
  exact hb

private theorem loopForm_serial_binder {bs : List Name} {it : Name} {args : List Argument}
    {body : List Statement} {r : LoopRange} {bdy : List Statement}
    (hs : Statement.loopForm (.loop bs it args body) = .ok ⟨.serial, [r], bdy⟩) :
    r.binder ∈ bs ∧ bdy = body := by
  have hsingle : ∀ sched v, single bs sched body v = .ok ⟨.serial, [r], bdy⟩ →
      sched = .serial → r.binder ∈ bs ∧ bdy = body := by
    intro sched v h _
    unfold single at h
    cases bs with
    | nil => cases h
    | cons b bs' =>
      cases bs' with
      | cons _ _ => cases h
      | nil =>
        simp only [Pure.pure, Except.pure, Except.ok.injEq, LoopForm.mk.injEq,
          List.cons.injEq, and_true] at h
        rcases h with ⟨_, hr, rfl⟩
        cases hr; exact ⟨List.mem_cons_self .., rfl⟩
  have hsingleNe : ∀ sched v, sched ≠ .serial → single bs sched body v = .ok ⟨.serial, [r], bdy⟩ → False := by
    intro sched v hne h
    unfold single at h
    cases bs with
    | nil => cases h
    | cons b bs' =>
      cases bs' with
      | cons _ _ => cases h
      | nil =>
        simp only [Pure.pure, Except.pure, Except.ok.injEq, LoopForm.mk.injEq] at h
        exact hne h.1
  have hextNe : ∀ sched stops, sched ≠ .serial → extents bs sched body stops = .ok ⟨.serial, [r], bdy⟩ → False := by
    intro sched stops hne h
    unfold extents at h
    by_cases hc : (bs.length == stops.length && !stops.isEmpty) = Bool.true
    · simp only [hc, ↓reduceIte, Bind.bind, Except.bind,
        Pure.pure, Except.pure, Except.ok.injEq, LoopForm.mk.injEq] at h
      exact hne h.1
    · simp [hc, Bind.bind, Except.bind] at h
  unfold Statement.loopForm at hs
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at hs
  split at hs
  · split at hs
    · cases hs
    · split at hs
      · cases hs
      · exact hsingle _ _ hs rfl
  · split at hs
    · cases hs
    · split at hs
      · cases hs
      · exact hsingle _ _ hs rfl
  · split at hs
    · cases hs
    · split at hs
      · cases hs
      · exact hsingle _ _ hs rfl
  · split at hs
    · cases hs
    · split at hs
      · cases hs
      · exact absurd hs (hsingleNe _ _ (fun h => by cases h))
  · split at hs
    · cases hs
    · split at hs
      · cases hs
      · exact absurd hs (hsingleNe _ _ (fun h => by cases h))
  · split at hs
    · cases hs
    · split at hs
      · cases hs
      · exact absurd hs (hsingleNe _ _ (fun h => by cases h))
  · split at hs
    · cases hs
    · exact absurd hs (hextNe _ _ (fun h => by cases h))
  · split at hs
    · cases hs
    · split at hs
      · exact absurd hs (hextNe _ _ (fun h => by cases h))
      · exact absurd hs (hextNe _ _ (fun h => by cases h))
      · cases hs
  · cases hs

private theorem k6SafeList_unrollL (signals : List Name) :
    ∀ l, k6SafeList l = Bool.true → k6SafeList (Unroll.unrollL signals l) = Bool.true := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    intro hl
    cases l with
    | nil => rfl
    | cons s ss =>
      simp only [k6SafeList, Bool.and_eq_true] at hl
      have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl hl.2
      simp only [Unroll.unrollL]
      cases s with
      | branch c yes no =>
        simp only [k6SafeStmt, Bool.and_eq_true] at hl
        have hy := ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl hl.1.1
        have hno := ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl hl.1.2
        simp only [Unroll.unrollS, List.cons_append, List.nil_append, k6SafeList,
          k6SafeStmt, hy, hno, Bool.and_self, hss]
      | loop bs it args body =>
        simp only [k6SafeStmt, Bool.and_eq_true] at hl
        simp only [Unroll.unrollS]
        cases hpl : Unroll.plan? signals (.loop bs it args body) with
        | none =>
          simp only [List.cons_append, List.nil_append, k6SafeList,
            k6SafeStmt, hl.1.1, hl.1.2, Bool.and_self, hss]
        | some x =>
          obtain ⟨i, vs, t⟩ := x
          have hmem : i ∈ bs ∧ body = [t] := by
            unfold Unroll.plan? at hpl
            cases body with
            | nil => cases hpl
            | cons t' rest =>
              cases rest with
              | cons _ _ => cases hpl
              | nil =>
                dsimp only at hpl
                split at hpl
                · rename_i i' a b c B hlf
                  split at hpl
                  · cases hpl
                    exact ⟨(loopForm_serial_binder hlf).1, rfl⟩
                  · cases hpl
                · cases hpl
          have hns : bs.contains SyncCut.phaseName = Bool.false ∧ bs.contains SyncCut.threadsName = Bool.false := by
            simp only [Bool.not_eq_true'] at hl
            exact ⟨hl.1.1.1, hl.1.1.2⟩
          have hi1 : i ≠ SyncCut.phaseName := fun heq => by
            have hm : SyncCut.phaseName ∈ bs := heq ▸ hmem.1
            have hc : bs.contains SyncCut.phaseName = Bool.true := List.contains_iff_mem.mpr hm
            rw [hns.1] at hc; cases hc
          have hi2 : i ≠ SyncCut.threadsName := fun heq => by
            have hm : SyncCut.threadsName ∈ bs := heq ▸ hmem.1
            have hc : bs.contains SyncCut.threadsName = Bool.true := List.contains_iff_mem.mpr hm
            rw [hns.2] at hc; cases hc
          have htSafe : k6SafeList [t] = Bool.true := hmem.2 ▸ hl.1.2
          have hunits : ∀ (ws : List Nat), k6SafeList (ws.map fun v => Unroll.unit i v [t]) = Bool.true := by
            intro ws; induction ws with
            | nil => rfl
            | cons w ws' ihw =>
              simp only [List.map_cons, k6SafeList, k6SafeStmt_unit hi1 hi2 htSafe, ihw, Bool.and_self]
          exact k6SafeList_append (hunits vs) hss
      | _ =>
        simp only [Unroll.unrollS, Unroll.plan?, List.cons_append, List.nil_append, k6SafeList,
          hl.1, hss, Bool.and_self]

/-- Non-barrier event predicate: does not bump any barrier counter, wait on any barrier counter,
or initiate any async transfer. -/
private def NonBarrierEvent (e : Event) : Prop :=
  (∀ b, e.bump? = some b → ¬ b.counter.IsBarrier) ∧
  (∀ ctr cmp n m, e = .wait ctr cmp n m → ¬ ctr.IsBarrier) ∧
  (∀ tr, e ≠ .initiate tr)

/-- One step of `Unroll.programWithPutBlock` for a K6 thread `a = .thread c 0 0` either finishes,
emits a non-barrier event keeping `phaseOf = .ok ph`, or emits `SyncCut.half c 1 ph` advancing
`phaseOf` to `.ok (ph + 1)` — always preserving `ThreadsOk` and `k6SafeList`. -/
private def PhaseNextGood (c : Cta) (a : Agent) (ph : Nat) (n : Next (Except String Scale.Cursor)) : Prop :=
  match n with
  | .finish => True
  | .emitGroup em t k =>
    t = [] ∧ em.actor = a ∧
    ((NonBarrierEvent em.event ∧
      ∀ vs q, k vs = .ok q →
        SyncCut.phaseOf q.names = .ok ph ∧ ThreadsOk q.names ∧
        k6SafeList q.todo = Bool.true ∧ q.pending = none ∧ q.terminal = none) ∨
     (em.event = SyncCut.half c 1 ph ∧
      ∀ vs q, k vs = .ok q →
        SyncCut.phaseOf q.names = .ok (ph + 1) ∧ ThreadsOk q.names ∧
        k6SafeList q.todo = Bool.true ∧ q.pending = none ∧ q.terminal = none))

private def normFloat : Expr.Scalar → Expr.Scalar
  | .float .real y => .float .fp32 y
  | u => u

private theorem assign_variable_eq {f g : Expr.Frame} {n : Name} {sv : Expr.Scalar}
    (h : assign f (.variable n) sv = .ok g) :
    g = { f with names := (n, normFloat sv) :: f.names } := by
  unfold assign at h
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h
  · cases h
  · cases sv with
    | region _ => cases h
    | integer _ | boolean _ | int64 _ =>
      dsimp only at h
      cases h2 : f.names.lookup n with
      | none => rw [h2] at h; cases h; rfl
      | some prev =>
        rw [h2] at h; dsimp only at h
        cases prev <;> (cases h; try rfl)
    | «float» d _ =>
      cases d <;> (
        dsimp only at h
        cases h2 : f.names.lookup n with
        | none => rw [h2] at h; cases h; rfl
        | some prev =>
          rw [h2] at h; dsimp only at h
          cases prev <;> (repeat' (first | (cases h; done) | (cases h; rfl) | split at h)))

private theorem assign_index_names {f g : Expr.Frame} {b : Name} {cs : List Index} {sv : Expr.Scalar}
    (h : assign f (.index b cs) sv = .ok g) : g.names = f.names := by
  unfold assign at h
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  cases h1 : lookupView f b with
  | error _ => rw [h1] at h; cases h
  | ok view =>
    rw [h1] at h; dsimp only at h
    cases h2 : Expr.subscripts f cs with
    | error _ => rw [h2] at h; cases h
    | ok idx =>
      rw [h2] at h; dsimp only at h
      cases h3 : view.select idx with
      | error _ => rw [h3] at h; cases h
      | ok dst =>
        rw [h3] at h; dsimp only at h
        cases hax : dst.axes.isEmpty with
        | «false» => simp [hax] at h
        | «true» =>
          simp only [hax, ↓reduceIte] at h
          cases dst.dtype <;> cases sv <;>
            (repeat' (first | (cases h; done) | (cases h; rfl) | split at h))

private theorem exprStep_preserves_phase {f g : Expr.Frame} {s : Statement} {ph : Nat}
    (hs : k6SafeStmt s = Bool.true)
    (hph : SyncCut.phaseOf f.names = .ok ph) (ht : ThreadsOk f.names)
    (hstep : Expr.step f s = .ok g) :
    SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ SuffixSafe f.names g.names := by
  cases s with
  | assign pl v =>
    cases pl with
    | «variable» n =>
      simp only [k6SafeStmt, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne] at hs
      simp only [Expr.step, Bind.bind, Except.bind] at hstep
      cases hev : Expr.eval f v with
      | error _ => rw [hev] at hstep; cases hstep
      | ok sv =>
        rw [hev] at hstep
        have hg := assign_variable_eq hstep
        subst hg
        have hth : n = SyncCut.threadsName → normFloat sv = .integer 1 := by
          intro hnt
          have hv1 : isIntOne v = Bool.true := hs.1.2.resolve_left (fun h => h hnt)
          cases v with
          | integer k =>
            simp only [isIntOne] at hv1
            cases k with
            | zero => simp at hv1
            | succ m' =>
              cases m' with
              | zero => simp [Expr.eval] at hev; cases hev; rfl
              | succ _ => simp at hv1
          | _ => simp [isIntOne] at hv1
        refine ⟨by rw [phaseOf_cons_ne hs.1.1]; exact hph, ?_,
          ⟨[(n, _)], rfl, fun kv hkv => by
            simp only [List.mem_singleton] at hkv; subst hkv
            exact ⟨hs.1.1, hth⟩⟩⟩
        by_cases hnt : n = SyncCut.threadsName
        · subst hnt; rw [hth rfl]; exact Or.inr (by simp [List.lookup])
        · exact threadsOk_cons_ne hnt ht
    | index b cs =>
      simp only [Expr.step, Bind.bind, Except.bind] at hstep
      cases hev : Expr.eval f v with
      | error _ => rw [hev] at hstep; cases hstep
      | ok sv =>
        rw [hev] at hstep
        have hgn := assign_index_names hstep
        rw [hgn]; exact ⟨hph, ht, suffixSafe_refl _⟩
    | unpack _ => simp [k6SafeStmt] at hs
  | update _ _ _ => simp [k6SafeStmt] at hs
  | _ => simp only [Expr.step] at hstep; cases hstep

private theorem stmtFx_preserves_phase {ctx : Worker} (halloc : ctx.allocs = []) :
    ∀ s, k6SafeStmt s = Bool.true → ∀ {f g : Expr.Frame} {ph : Nat},
      SyncCut.phaseOf f.names = .ok ph → ThreadsOk f.names →
      (stmtFx ctx s).run f = .ok g →
      SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ SuffixSafe f.names g.names := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    intro hs f g ph hph ht hrun
    have hstmts : ∀ l, sizeOf l < n → k6SafeList l = Bool.true →
        ∀ {f' g' : Expr.Frame}, SyncCut.phaseOf f'.names = .ok ph → ThreadsOk f'.names →
        (stmtsFx ctx l).run f' = .ok g' →
        SyncCut.phaseOf g'.names = .ok ph ∧ ThreadsOk g'.names ∧ SuffixSafe f'.names g'.names := by
      intro l hlt hl
      induction l with
      | nil => intro f' g' hph' ht' hr; cases hr; exact ⟨hph', ht', suffixSafe_refl _⟩
      | cons hd tl ihtl =>
        intro f' g' hph' ht' hr
        simp only [k6SafeList, Bool.and_eq_true] at hl
        simp only [stmtsFx, Fx.seq, Bind.bind, Except.bind] at hr
        cases h1 : (stmtFx ctx hd).run f' with
        | error _ => rw [h1] at hr; cases hr
        | ok mid =>
          rw [h1] at hr
          have hhd := ih (sizeOf hd) (by simp only [List.cons.sizeOf_spec] at hlt; omega) hd rfl hl.1 hph' ht' h1
          have htl := ihtl (by simp only [List.cons.sizeOf_spec] at hlt; omega) hl.2 hhd.1 hhd.2.1 hr
          exact ⟨htl.1, htl.2.1, suffixSafe_trans hhd.2.2 htl.2.2⟩
    cases s with
    | assign pl v =>
      cases pl with
      | «variable» x =>
        cases v with
        | call fn args =>
          simp only [stmtFx, halloc, List.find?_nil] at hrun
          exact exprStep_preserves_phase hs hph ht hrun
        | _ =>
          simp only [stmtFx] at hrun
          exact exprStep_preserves_phase hs hph ht hrun
      | index b cs =>
        simp only [stmtFx] at hrun
        exact exprStep_preserves_phase hs hph ht hrun
      | unpack _ => simp [k6SafeStmt] at hs
    | branch c yes no =>
      simp only [k6SafeStmt, Bool.and_eq_true] at hs
      unfold stmtFx at hrun
      simp only [Fx.cond, Bind.bind, Except.bind] at hrun
      cases hev : Expr.eval f c with
      | error _ => rw [hev] at hrun; cases hrun
      | ok cv =>
        rw [hev] at hrun
        cases cv with
        | boolean b =>
          cases b
          · exact hstmts no (by subst hn; simp only [Statement.branch.sizeOf_spec]; omega) hs.2 hph ht hrun
          · exact hstmts yes (by subst hn; simp only [Statement.branch.sizeOf_spec]; omega) hs.1 hph ht hrun
        | _ => cases hrun
    | loop bs it args body =>
      unfold stmtFx at hrun
      cases hf : Statement.loopForm (.loop bs it args body) with
      | error _ => simp [hf, Fx.fail] at hrun
      | ok lf =>
        simp only [hf, Fx.cond, Bind.bind, Except.bind] at hrun
        cases hpl : loopPlan f lf with
        | error _ => rw [hpl] at hrun; cases hrun
        | ok plan =>
          rw [hpl] at hrun
          have hiter : ∀ (is : List (List (Name × Expr.Scalar))) (f' g' : Expr.Frame),
              SyncCut.phaseOf f'.names = .ok ph → ThreadsOk f'.names →
              (Fx.iter (fun b => Fx.scope b (stmtsFx ctx body)) is).run f' = .ok g' →
              SyncCut.phaseOf g'.names = .ok ph ∧ ThreadsOk g'.names ∧ SuffixSafe f'.names g'.names := by
            intro is
            induction is with
            | nil => intro f' g' hph' ht' hr; cases hr; exact ⟨hph', ht', suffixSafe_refl _⟩
            | cons b rest ihr =>
              intro f' g' hph' ht' hr
              simp only [Fx.iter, Fx.seq, Fx.scope, iteration, Bind.bind, Except.bind] at hr
              cases h1 : (stmtsFx ctx body).run { f' with names := b ++ f'.names, fixed := b.map Prod.fst ++ f'.fixed } with
              | error _ => rw [h1] at hr; cases hr
              | ok mid =>
                rw [h1] at hr
                exact ihr { f' with memory := mid.memory } g' hph' ht' hr
          exact hiter plan f g hph ht hrun
    | invoke fn args =>
      simp only [stmtFx, invokeFx, applyContract, Bind.bind, Except.bind] at hrun
      cases hc : contractFor ctx.toContext f (.invoke fn args) ctx.agent (Ops.libraryAt ctx.mode ctx.support ctx.rounding) with
      | error _ => rw [hc] at hrun; cases hrun
      | ok k =>
        rw [hc] at hrun
        dsimp only at hrun
        cases hok : k.run f.memory with
        | none => rw [hok] at hrun; cases hrun
        | some mem => rw [hok] at hrun; cases hrun; exact ⟨hph, ht, suffixSafe_refl _⟩
    | _ => simp [k6SafeStmt] at hs

private theorem stmtsFx_preserves_phase {ctx : Worker} (halloc : ctx.allocs = []) :
    ∀ l, k6SafeList l = Bool.true → ∀ {f g : Expr.Frame} {ph : Nat},
      SyncCut.phaseOf f.names = .ok ph → ThreadsOk f.names →
      (stmtsFx ctx l).run f = .ok g →
      SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ SuffixSafe f.names g.names := by
  intro l
  induction l with
  | nil => intro _ f g ph hph ht hr; cases hr; exact ⟨hph, ht, suffixSafe_refl _⟩
  | cons s ss ih =>
    intro hl f g ph hph ht hr
    simp only [k6SafeList, Bool.and_eq_true] at hl
    simp only [stmtsFx, Fx.seq, Bind.bind, Except.bind] at hr
    cases h1 : (stmtFx ctx s).run f with
    | error _ => rw [h1] at hr; cases hr
    | ok mid =>
      rw [h1] at hr
      have hhd := stmtFx_preserves_phase halloc s hl.1 hph ht h1
      have htl := ih hl.2 hhd.1 hhd.2.1 hr
      exact ⟨htl.1, htl.2.1, suffixSafe_trans hhd.2.2 htl.2.2⟩

private theorem comm_lowerWait_nonBarrier {rel : Comm.Relation} {scope sem : String} {args : Primitive.Args} {e : Event}
    (h : Comm.lowerWait rel scope sem args = some (.events [e])) : NonBarrierEvent e := by
  unfold Comm.lowerWait at h
  simp only [Bind.bind, Option.bind] at h
  cases hwm : Comm.waitMode scope sem with
  | none => rw [hwm] at h; cases h
  | some wm =>
    have heq := Comm.lowerWait_eq hwm rel args
    unfold Comm.lowerWait at heq
    simp only [Bind.bind, Option.bind, hwm] at h heq
    rw [heq] at h
    injection h with h1; injection h1 with h2; injection h2 with h3
    subst h3
    exact ⟨fun _ h => (by cases h), fun ctr _ _ _ h hc => (by cases h; exact hc), fun _ h => (by cases h)⟩

private theorem mem_lower_st_nonBarrier {src : Mem.Source} {scope sem : String} {a : Agent} {p : Addr} {e : Event}
    (h : Mem.lower src .st scope sem (MemCut.args a p) = some (.lanes [[e]])) : NonBarrierEvent e := by
  obtain ⟨m, rfl⟩ := Scale.Cursor.lower_st h
  exact ⟨fun _ h => (by cases h), fun _ _ _ _ h => (by cases h), fun _ h => (by cases h)⟩

private theorem resolveCutWithPutBlock_phase {q : Scale.Cursor} {s : Statement} {c : Cta}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {ph : Nat} {n : Next (Except String Scale.Cursor)}
    (hs : k6SafeStmt s = Bool.true) (hq : k6SafeList q.todo = Bool.true)
    (hp : q.pending = none) (hterm : q.terminal = none)
    (hph : SyncCut.phaseOf q.names = .ok ph) (ht : ThreadsOk q.names)
    (hr : q.resolveCutWithPutBlock s (.thread c 0 0) layout = .ok n) :
    PhaseNextGood c (.thread c 0 0) ph n := by
  cases s with
  | invoke fn args =>
    by_cases hput : fn = `T.put_block
    · subst hput
      unfold Scale.Cursor.resolveCutWithPutBlock Scale.Cursor.resolvePutBlock at hr
      simp only [Bind.bind, Except.bind] at hr
      cases hB : SyncCut.threadsOf q.names with
      | error _ => rw [hB] at hr; cases hr
      | ok B =>
        rw [hB] at hr
        by_cases hlt0 : 0 < B
        · simp only [hlt0, ↓reduceIte] at hr
          cases hP : q.putDone.putBlockPlan (.thread c 0 0) args with
          | error _ => rw [hP] at hr; cases hr
          | ok Pc =>
            rw [hP] at hr
            cases hk : PutCut.stepOf q.names with
            | error _ => rw [hk] at hr; cases hr
            | ok k =>
              rw [hk] at hr
              unfold PutBlockCut.step at hr
              simp only [Pure.pure, Except.pure] at hr
              cases hown : (PutBlockCut.elems B Pc.2 Pc.1.size 0)[k / 2]? with
              | none => simp [hown] at hr
              | some idx =>
                simp only [hown, PutBlockCut.row_args] at hr
                by_cases hev : k % 2 = 0
                · simp only [hev, ↓reduceIte, Except.ok.injEq] at hr
                  subst hr
                  refine ⟨rfl, rfl, Or.inl ⟨⟨fun _ h => (by cases h), fun _ _ _ _ h => (by cases h), fun _ h => (by cases h)⟩, fun vs q' hq' => ?_⟩⟩
                  cases vs with
                  | nil => simp [PutCut.loadResult] at hq'
                  | cons v vs' =>
                    cases vs' with
                    | cons _ _ => simp [PutCut.loadResult] at hq'
                    | nil =>
                      cases v with
                      | none => simp [PutCut.loadResult] at hq'
                      | some cell =>
                        simp only [PutCut.loadResult] at hq'
                        cases hsc : PutCut.toScalar cell with
                        | none => simp [hsc] at hq'
                        | some sc =>
                          simp only [hsc, Except.ok.injEq] at hq'
                          subst hq'
                          simp only [Scale.Cursor.putNext, PutCut.bind]
                          refine ⟨?_, ?_, ?_, hp, hterm⟩
                          · rw [phaseOf_cons_ne (by decide), phaseOf_cons_ne (by decide), phaseOf_clear]; exact hph
                          · exact threadsOk_cons_ne (by decide) (threadsOk_cons_ne (by decide) (threadsOk_clear ht))
                          · simp only [k6SafeList, hs, hq, Bool.and_self]
                · simp only [hev, ↓reduceIte] at hr
                  cases hval : q.names.lookup PutCut.valueName with
                  | none => simp [hval] at hr
                  | some v =>
                    simp only [hval] at hr
                    cases hcell : PutCut.ofScalar v with
                    | none => simp [hcell] at hr
                    | some cell =>
                      simp only [hcell, Except.ok.injEq] at hr
                      subst hr
                      refine ⟨rfl, rfl, Or.inl ⟨⟨fun _ h => (by cases h), fun _ _ _ _ h => (by cases h), fun _ h => (by cases h)⟩, fun vs q' hq' => ?_⟩⟩
                      simp only [Except.ok.injEq] at hq'; subst hq'
                      split
                      · simp only [Scale.Cursor.putNext, PutCut.bind]
                        refine ⟨?_, ?_, ?_, hp, hterm⟩
                        · rw [phaseOf_cons_ne (by decide), phaseOf_clear]; exact hph
                        · exact threadsOk_cons_ne (by decide) (threadsOk_clear ht)
                        · simp only [k6SafeList, hs, hq, Bool.and_self]
                      · simp only [Scale.Cursor.putDone]
                        exact ⟨by rw [phaseOf_clear]; exact hph, threadsOk_clear ht, hq, hp, hterm⟩
        · simp [hlt0] at hr
    · rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by cases h; exact hput rfl)] at hr
      by_cases hsync : fn = `T.sync_threads
      · subst hsync
        cases args with
        | nil =>
          change q.resolveCut Scale.Cursor.syncThreads (.thread c 0 0) layout = .ok n at hr
          rw [Scale.Cursor.resolveCut_syncThreads] at hr
          obtain ⟨c', g', t', B, k', heq, _, hB, hk', rfl⟩ := Scale.Cursor.resolveBlockBarrier_spec hr
          injection heq with hc' _ _; subst hc'
          have hB1 : B = 1 := threadsOk_eq_one ht hB
          have hkEq : k' = ph := by rw [hph] at hk'; exact (Except.ok.inj hk').symm
          subst hB1; subst k'
          refine ⟨rfl, rfl, Or.inr ⟨rfl, fun vs q' hq' => ?_⟩⟩
          injection hq' with hq'; subst hq'
          refine ⟨Scale.Cursor.phaseOf_cons q.names ph,
            threadsOk_cons_ne (by decide) ht, ?_, hp, hterm⟩
          simp only [Scale.Cursor.barrierNext]
          split
          · simp only [k6SafeList, Scale.Cursor.syncThreads, hs, hq, Bool.and_self]
          · exact hq
        | cons _ _ =>
          rw [Scale.Cursor.resolveCut_namedSync] at hr; cases hr
      · by_cases hst : fn = `T.st
        · subst hst
          have hrc : q.resolveCut (.invoke `T.st args) (.thread c 0 0) layout = q.resolveSt (.thread c 0 0) args := rfl
          rw [hrc] at hr
          unfold Scale.Cursor.resolveSt at hr
          simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr
          repeat' (first | (cases hr; done) | split at hr)
          rename_i e _ _ _ hlow
          cases hr
          refine ⟨rfl, rfl, Or.inl ⟨mem_lower_st_nonBarrier hlow, fun vs q' hq' => ?_⟩⟩
          cases hq'; exact ⟨hph, ht, hq, hp, hterm⟩
        · by_cases hwt : fn = `T.wait_eq
          · subst hwt
            have hrc : q.resolveCut (.invoke `T.wait_eq args) (.thread c 0 0) layout =
                q.resolveWait (.thread c 0 0) .eq args layout := rfl
            rw [hrc] at hr
            unfold Scale.Cursor.resolveWait at hr
            simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr
            have hfinWait : ∀ {r' sc sm p' n'},
                ((match Comm.lowerWait r' sc sm { MemCut.args (.thread c 0 0) p' with value := n' } with
                  | some (.events [e]) => Except.ok (.emitGroup ⟨.thread c 0 0, e, .noValue⟩ [] fun _ => .ok q)
                  | _ => Except.error "unsupported wait scope or semantics") : Except String (Next (Except String Scale.Cursor))) = .ok n →
                PhaseNextGood c (.thread c 0 0) ph n := by
              intro r' sc sm p' n' hw
              cases hlow : Comm.lowerWait r' sc sm { MemCut.args (.thread c 0 0) p' with value := n' } with
              | none => rw [hlow] at hw; cases hw
              | some inst =>
                rw [hlow] at hw
                cases inst with
                | events es =>
                  cases es with
                  | nil => cases hw
                  | cons e es' =>
                    cases es' with
                    | cons _ _ => cases hw
                    | nil =>
                      injection hw with hn; subst hn
                      exact ⟨rfl, rfl, Or.inl ⟨comm_lowerWait_nonBarrier hlow, fun _ _ hq' => by
                        injection hq' with hq'; subst hq'; exact ⟨hph, ht, hq, hp, hterm⟩⟩⟩
                | _ => cases hw
            repeat' (first | cases hr | exact hfinWait hr | split at hr)
          · rw [k6SafeStmt_invoke_false hput hsync hst hwt] at hs; cases hs
  | assign pl v =>
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by cases h)] at hr
    unfold Scale.Cursor.resolveCut at hr
    cases v with
    | call fn args =>
      cases pl with
      | «variable» _ =>
        simp only [k6SafeStmt, noAtomCall, Bool.and_eq_true, bne_iff_ne] at hs
        have h1 : fn ≠ `T.atom_add := hs.2.1
        have h2 : fn ≠ `atom_add := hs.2.2
        simp [h1, h2] at hr
      | index _ _ =>
        simp only [k6SafeStmt, noAtomCall, Bool.and_eq_true, bne_iff_ne] at hs
        have h1 : fn ≠ `T.atom_add := hs.1
        have h2 : fn ≠ `atom_add := hs.2
        simp [h1, h2] at hr
      | unpack _ => simp [k6SafeStmt] at hs
    | _ => simp at hr
  | branch cond yes no =>
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by cases h)] at hr
    unfold Scale.Cursor.resolveCut at hr
    simp only [k6SafeStmt, Bool.and_eq_true] at hs
    unfold resolveGuard at hr
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr
    have hfinGuard : ∀ {p' rd},
        q.guardCut (.branch cond yes no) (.thread c 0 0) p' rd .plain = .ok n →
        PhaseNextGood c (.thread c 0 0) ph n := by
      intro p' rd hg
      unfold Scale.Cursor.guardCut at hg
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, CursorEvent.signalGuard] at hg
      cases hst : Cursor.site q.signals (.branch cond yes no) with
      | «false» => simp [hst] at hg
      | «true» =>
        simp only [hst, ↓reduceIte, Except.ok.injEq] at hg
        subst hg
        refine ⟨rfl, rfl, Or.inl ⟨⟨fun _ h => (by cases h), fun _ _ _ _ h => (by cases h), fun _ h => (by cases h)⟩, fun vs q' hq' => ?_⟩⟩
        cases vs with
        | nil => simp [result] at hq'
        | cons v vs' =>
          cases vs' with
          | cons _ _ => simp [result] at hq'
          | nil =>
            cases v with
            | none => simp [result] at hq'
            | some cell =>
              simp only [result] at hq'
              cases hgv : q.guardValue p' rd cond cell with
              | error _ => rw [hgv] at hq'; cases hq'
              | ok b =>
                rw [hgv] at hq'
                simp only [Except.ok.injEq] at hq'
                subst hq'
                cases b <;> exact ⟨hph, ht, k6SafeList_append (by first | exact hs.1 | exact hs.2) hq, hp, hterm⟩
    repeat' (first | cases hr | exact hfinGuard hr | split at hr)
  | whileLoop _ _ => simp [k6SafeStmt] at hs
  | _ =>
    rw [Scale.Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by cases h)] at hr
    unfold Scale.Cursor.resolveCut at hr
    dsimp only at hr
    cases hr

private theorem cutAfterWithPutBlock_phase {ctx : Worker} {c : Cta} {p : Scale.Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ph : Nat}
    {n : Next (Except String Scale.Cursor)}
    (hag : ctx.agent = .thread c 0 0)
    (hp : k6SafeList p.todo = Bool.true) (hterm : p.terminal = none)
    (hph : SyncCut.phaseOf f.names = .ok ph) (ht : ThreadsOk f.names)
    (hr : p.cutAfterWithPutBlock ctx layout f = .ok n) :
    PhaseNextGood c (.thread c 0 0) ph n := by
  unfold Scale.Cursor.cutAfterWithPutBlock Scale.Cursor.cutAfterWith at hr
  rw [hterm] at hr
  cases hrest : p.rest with
  | nil => rw [hrest] at hr; cases hr; trivial
  | cons s ss =>
    rw [hrest] at hr
    have hrl : k6SafeList (s :: ss) = Bool.true := by
      rw [← hrest]; exact k6SafeList_dropWhile _ hp
    simp only [k6SafeList, Bool.and_eq_true] at hrl
    rw [hag] at hr
    exact resolveCutWithPutBlock_phase hrl.1 hrl.2 rfl rfl hph ht hr

private theorem cutInWithPutBlock_phase {ctx : Worker} {c : Cta} (halloc : ctx.allocs = [])
    (hag : ctx.agent = .thread c 0 0)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Scale.Cursor} {f : Expr.Frame} {ph : Nat}
    (hp : k6SafeList p.todo = Bool.true) (hterm : p.terminal = none)
    (hph : SyncCut.phaseOf f.names = .ok ph) (ht : ThreadsOk f.names)
    {n : Next (Except String Scale.Cursor)}
    (hr : Unroll.cutInWithPutBlock ctx layout p f = .ok n) :
    PhaseNextGood c (.thread c 0 0) ph n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f ph n with
  | _ sz ih =>
    unfold Unroll.cutInWithPutBlock at hr
    rw [Unroll.cutInWith] at hr
    rw [hterm] at hr
    cases htodo : p.todo with
    | nil =>
      rw [htodo] at hr
      exact cutAfterWithPutBlock_phase hag hp hterm hph ht hr
    | cons s ss =>
      rw [htodo] at hr
      dsimp only at hr
      cases hu : Unroll.unitHead? p.signals s with
      | none =>
        rw [hu] at hr
        exact cutAfterWithPutBlock_phase hag hp hterm hph ht hr
      | some x =>
        rw [hu] at hr
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := Unroll.unitHead_spec hu
        have hpl : k6SafeList (s :: ss) = Bool.true := htodo ▸ hp
        simp only [k6SafeList, Bool.and_eq_true] at hpl
        have hsUnit := hspec.1
        rw [hsUnit] at hpl
        unfold Unroll.unit at hpl
        simp only [k6SafeStmt, List.contains_cons, List.contains_nil, Bool.or_false,
          Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hpl
        have hi1 : i ≠ SyncCut.phaseName := hpl.1.1.1.symm
        have hi2 : i ≠ SyncCut.threadsName := hpl.1.1.2.symm
        have hRbTS : k6SafeList (Rb ++ t :: S) = Bool.true := hpl.1.2
        have hRbSplit : k6SafeList Rb = Bool.true ∧ k6SafeStmt t = Bool.true ∧ k6SafeList S = Bool.true := by
          clear hsUnit hspec hpl hr ih hsz htodo hu hi1 hi2
          induction Rb with
          | nil =>
            simp only [List.nil_append, k6SafeList, Bool.and_eq_true] at hRbTS
            exact ⟨rfl, hRbTS.1, hRbTS.2⟩
          | cons hd tl ihtl =>
            simp only [List.cons_append, k6SafeList, Bool.and_eq_true] at hRbTS
            obtain ⟨h1, h2, h3⟩ := ihtl hRbTS.2
            exact ⟨by simp only [k6SafeList, hRbTS.1, h1, Bool.and_self], h2, h3⟩
        dsimp only at hr
        split at hr
        · cases hr
        · cases hrb : (stmtsFx ctx Rb).run (Unroll.enter f i v) with
          | error _ => rw [hrb] at hr; cases hr
          | ok g =>
            rw [hrb] at hr
            have hgf := stmtsFx_preserves_phase halloc Rb hRbSplit.1
              (by dsimp only [Unroll.enter]; rw [phaseOf_cons_ne hi1]; exact hph)
              (threadsOk_cons_ne hi2 ht) hrb
            dsimp only at hr
            split at hr
            · rename_i htU
              have hlt : sizeOf (Scale.Cursor.start g (t :: S) p.signals).todo < sz := by
                have hle : sizeOf (t :: S) ≤ sizeOf (Rb ++ t :: S) := by
                  have hgo : ∀ (a b : List Statement), sizeOf b ≤ sizeOf (a ++ b) := by
                    intro a b; induction a with
                    | nil => exact Nat.le_refl _
                    | cons x xs ihx => simp only [List.cons_append, List.cons.sizeOf_spec]; omega
                  exact hgo Rb (t :: S)
                show sizeOf (t :: S) < sz
                rw [← hsz, htodo, hsUnit]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
                  unfold Unroll.unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
                    sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              cases hrec : Unroll.cutInWith Cursor.resolveCutWithPutBlock ctx layout
                  (Scale.Cursor.start g (t :: S) p.signals) g with
              | error _ => rw [hrec] at hr; cases hr
              | ok m =>
                rw [hrec] at hr; cases hr
                have hm := ih _ hlt (p := Scale.Cursor.start g (t :: S) p.signals) (f := g) (ph := ph)
                  (by simp only [Scale.Cursor.start, k6SafeList, hRbSplit.2.1, hRbSplit.2.2, Bool.and_self])
                  rfl hgf.1 hgf.2.1 hrec rfl
                cases m with
                | finish => trivial
                | emitGroup em tl k =>
                  obtain ⟨rfl, hact, hor⟩ := hm
                  refine ⟨rfl, hact, ?_⟩
                  rcases hor with ⟨hnb, hk⟩ | ⟨hbh, hk⟩
                  · refine Or.inl ⟨hnb, fun vs q hq => ?_⟩
                    change k vs >>= _ = _ at hq
                    cases hkv : k vs with
                    | error _ => rw [hkv] at hq; cases hq
                    | ok cq =>
                      rw [hkv] at hq
                      simp only [Bind.bind, Except.bind] at hq
                      obtain ⟨hcph, hct, hcsafe, hcpend, hcterm⟩ := hk vs cq hkv
                      obtain ⟨hqph, hqt⟩ := phaseOf_exitAt hcph hct hph ht hq
                      have hqtodo : q.todo = Unroll.unit i v (Rb ++ cq.todo) :: ss ∧ q.pending = none ∧ q.terminal = none := by
                        unfold Unroll.exitAt at hq
                        split at hq
                        · cases hq; exact ⟨rfl, hcpend, hcterm⟩
                        · cases hq
                      refine ⟨hqph, hqt, ?_, hqtodo.2.1, hqtodo.2.2⟩
                      rw [hqtodo.1]
                      simp only [k6SafeList, k6SafeStmt_unit hi1 hi2 (k6SafeList_append hRbSplit.1 hcsafe),
                        hpl.2, Bool.and_self]
                  · refine Or.inr ⟨hbh, fun vs q hq => ?_⟩
                    change k vs >>= _ = _ at hq
                    cases hkv : k vs with
                    | error _ => rw [hkv] at hq; cases hq
                    | ok cq =>
                      rw [hkv] at hq
                      simp only [Bind.bind, Except.bind] at hq
                      obtain ⟨hcph, hct, hcsafe, hcpend, hcterm⟩ := hk vs cq hkv
                      have hne : cq.names ≠ g.names := by
                        intro heq; rw [heq, hgf.1] at hcph; cases hcph
                      have hex : Unroll.exitAt f g i v Rb ss cq = .ok q := hq
                      unfold Unroll.exitAt at hex
                      split at hex
                      · cases hex
                        refine ⟨?_, ?_, ?_, hcpend, hcterm⟩
                        · dsimp only [Unroll.exitTo]
                          unfold SyncCut.phaseOf at hcph ⊢
                          rw [lookup_lowering_append (by decide)]; exact hcph
                        · dsimp only [Unroll.exitTo]
                          unfold ThreadsOk at hct ⊢
                          rw [lookup_lowering_append (by decide)]; exact hct
                        · simp only [k6SafeList, k6SafeStmt_unit hi1 hi2 (k6SafeList_append hRbSplit.1 hcsafe),
                            hpl.2, Bool.and_self]
                      · cases hex
            · cases hres : (Scale.Cursor.start g S p.signals).resolveCutWithPutBlock t ctx.agent layout with
              | error _ => rw [hres] at hr; cases hr
              | ok m =>
                rw [hres] at hr; cases hr
                rw [hag] at hres
                have hm := resolveCutWithPutBlock_phase hRbSplit.2.1 hRbSplit.2.2 rfl rfl hgf.1 hgf.2.1 hres
                cases m with
                | finish => trivial
                | emitGroup em tl k =>
                  obtain ⟨rfl, hact, hor⟩ := hm
                  refine ⟨rfl, hact, ?_⟩
                  rcases hor with ⟨hnb, hk⟩ | ⟨hbh, hk⟩
                  · refine Or.inl ⟨hnb, fun vs q hq => ?_⟩
                    change k vs >>= _ = _ at hq
                    cases hkv : k vs with
                    | error _ => rw [hkv] at hq; cases hq
                    | ok cq =>
                      rw [hkv] at hq
                      simp only [Bind.bind, Except.bind] at hq
                      obtain ⟨hcph, hct, hcsafe, hcpend, hcterm⟩ := hk vs cq hkv
                      obtain ⟨hqph, hqt⟩ := phaseOf_exitAt hcph hct hph ht hq
                      have hqtodo : q.todo = Unroll.unit i v (Rb ++ cq.todo) :: ss ∧ q.pending = none ∧ q.terminal = none := by
                        unfold Unroll.exitAt at hq
                        split at hq
                        · cases hq; exact ⟨rfl, hcpend, hcterm⟩
                        · cases hq
                      refine ⟨hqph, hqt, ?_, hqtodo.2.1, hqtodo.2.2⟩
                      rw [hqtodo.1]
                      simp only [k6SafeList, k6SafeStmt_unit hi1 hi2 (k6SafeList_append hRbSplit.1 hcsafe),
                        hpl.2, Bool.and_self]
                  · refine Or.inr ⟨hbh, fun vs q hq => ?_⟩
                    change k vs >>= _ = _ at hq
                    cases hkv : k vs with
                    | error _ => rw [hkv] at hq; cases hq
                    | ok cq =>
                      rw [hkv] at hq
                      simp only [Bind.bind, Except.bind] at hq
                      obtain ⟨hcph, hct, hcsafe, hcpend, hcterm⟩ := hk vs cq hkv
                      have hne : cq.names ≠ g.names := by
                        intro heq; rw [heq, hgf.1] at hcph; cases hcph
                      have hex : Unroll.exitAt f g i v Rb ss cq = .ok q := hq
                      unfold Unroll.exitAt at hex
                      split at hex
                      · cases hex
                        refine ⟨?_, ?_, ?_, hcpend, hcterm⟩
                        · dsimp only [Unroll.exitTo]
                          unfold SyncCut.phaseOf at hcph ⊢
                          rw [lookup_lowering_append (by decide)]; exact hcph
                        · dsimp only [Unroll.exitTo]
                          unfold ThreadsOk at hct ⊢
                          rw [lookup_lowering_append (by decide)]; exact hct
                        · simp only [k6SafeList, k6SafeStmt_unit hi1 hi2 (k6SafeList_append hRbSplit.1 hcsafe),
                            hpl.2, Bool.and_self]
                      · cases hex

private theorem walkL_preserves_phase {ctx : Worker} (halloc : ctx.allocs = [])
    (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit) :
    ∀ l after K, k6SafeList l = Bool.true → k6SafeList after = Bool.true →
      (∀ f g r ph, SyncCut.phaseOf f.names = .ok ph → ThreadsOk f.names →
        K.run f = .ok (g, r) →
        SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ k6SafeList r = Bool.true ∧ SuffixSafe f.names g.names) →
      ∀ f g r ph, SyncCut.phaseOf f.names = .ok ph → ThreadsOk f.names →
        (Unroll.walkL ctx signals chk l after K).run f = .ok (g, r) →
        SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ k6SafeList r = Bool.true ∧ SuffixSafe f.names g.names := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    intro after K hl hafter hK f g r ph hph ht hrun
    cases l with
    | nil => exact hK f g r ph hph ht hrun
    | cons s ss =>
      simp only [k6SafeList, Bool.and_eq_true] at hl
      have hK' : ∀ f' g' r' ph', SyncCut.phaseOf f'.names = .ok ph' → ThreadsOk f'.names →
          (Unroll.walkL ctx signals chk ss after K).run f' = .ok (g', r') →
          SyncCut.phaseOf g'.names = .ok ph' ∧ ThreadsOk g'.names ∧ k6SafeList r' = Bool.true ∧ SuffixSafe f'.names g'.names :=
        ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 hafter hK
      change (Unroll.walkS ctx signals chk s (ss ++ after) (Unroll.walkL ctx signals chk ss after K)).run f = .ok (g, r) at hrun
      cases s with
      | branch cond yes no =>
        rw [Unroll.walkS.eq_def] at hrun
        simp only [k6SafeStmt, Bool.and_eq_true] at hl
        dsimp only at hrun
        split at hrun
        · simp only [Walk.leaf, Functor.map, Except.map] at hrun
          cases hc : chk (.branch cond yes no :: (ss ++ after)) f with
          | error _ => rw [hc] at hrun; cases hrun
          | ok _ =>
            rw [hc] at hrun; cases hrun
            exact ⟨hph, ht, by simp only [k6SafeList, k6SafeStmt, hl.1.1, hl.1.2,
              Bool.and_self, k6SafeList_append hl.2 hafter], suffixSafe_refl _⟩
        · split at hrun
          · simp only [Walk.cond, Bind.bind, Except.bind] at hrun
            cases hev : Expr.eval f cond with
            | error _ => rw [hev] at hrun; cases hrun
            | ok cv =>
              rw [hev] at hrun
              cases cv with
              | boolean b =>
                cases b
                · exact ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                    no rfl (ss ++ after) _ hl.1.2 (k6SafeList_append hl.2 hafter) hK' f g r ph hph ht hrun
                · exact ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                    yes rfl (ss ++ after) _ hl.1.1 (k6SafeList_append hl.2 hafter) hK' f g r ph hph ht hrun
              | _ => cases hrun
          · simp only [Walk.seq, Bind.bind, Except.bind] at hrun
            cases h1 : (stmtFx ctx (.branch cond yes no)).run f with
            | error _ => rw [h1] at hrun; cases hrun
            | ok f1 =>
              rw [h1] at hrun
              have hf1 := stmtFx_preserves_phase halloc (.branch cond yes no)
                (by simp only [k6SafeStmt, hl.1.1, hl.1.2, Bool.and_self]) hph ht h1
              have hk := hK' f1 g r ph hf1.1 hf1.2.1 hrun
              exact ⟨hk.1, hk.2.1, hk.2.2.1, suffixSafe_trans hf1.2.2 hk.2.2.2⟩
      | loop bs it args body =>
        rw [Unroll.walkS.eq_def] at hrun
        simp only [k6SafeStmt, Bool.and_eq_true] at hl
        have hplain : ∀ Wb,
            (∀ f' g' r' ph', SyncCut.phaseOf f'.names = .ok ph' → ThreadsOk f'.names →
              Wb.run f' = .ok (g', r') →
              SyncCut.phaseOf g'.names = .ok ph' ∧ ThreadsOk g'.names ∧ k6SafeList r' = Bool.true ∧ SuffixSafe f'.names g'.names) →
            (Unroll.plain ctx signals chk (.loop bs it args body) (ss ++ after)
              (Unroll.walkL ctx signals chk ss after K) (Ops.libraryAt ctx.mode ctx.support ctx.rounding) Wb).run f = .ok (g, r) →
            SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ k6SafeList r = Bool.true ∧ SuffixSafe f.names g.names := by
          intro Wb hWb hp
          unfold Unroll.plain at hp
          split at hp
          · simp only [Walk.leaf, Functor.map, Except.map] at hp
            cases hc : chk (.loop bs it args body :: (ss ++ after)) f with
            | error _ => rw [hc] at hp; cases hp
            | ok _ =>
              rw [hc] at hp; cases hp
              exact ⟨hph, ht, by simp only [k6SafeList, k6SafeStmt, hl.1.1, hl.1.2,
                Bool.and_self, k6SafeList_append hl.2 hafter], suffixSafe_refl _⟩
          · split at hp
            · rename_i lf bi bdy hx
              have hbi : bi ∈ bs ∧ bdy = body := by
                dsimp only [Unroll.dynamicCells?] at hx
                cases hlf : (Statement.loop bs it args body).loopForm with
                | error _ => rw [hlf] at hx; cases hx
                | ok lf' =>
                  rw [hlf] at hx
                  rcases lf' with ⟨sc, rgs, bdy'⟩
                  cases sc <;> try cases hx
                  cases rgs with
                  | nil => cases hx
                  | cons r' rs =>
                    cases rs with
                    | cons _ _ => cases hx
                    | nil =>
                      dsimp only at hx
                      split at hx
                      · cases hx
                        exact ⟨(loopForm_serial_binder hlf).1, rfl⟩
                      · cases hx
              have hns : bs.contains SyncCut.phaseName = Bool.false ∧ bs.contains SyncCut.threadsName = Bool.false := by
                simp only [Bool.not_eq_true'] at hl
                exact ⟨hl.1.1.1, hl.1.1.2⟩
              have hi1 : bi ≠ SyncCut.phaseName := fun heq => by
                have hm : SyncCut.phaseName ∈ bs := heq ▸ hbi.1
                have hc : bs.contains SyncCut.phaseName = Bool.true := List.contains_iff_mem.mpr hm
                rw [hns.1] at hc; cases hc
              have hi2 : bi ≠ SyncCut.threadsName := fun heq => by
                have hm : SyncCut.threadsName ∈ bs := heq ▸ hbi.1
                have hc : bs.contains SyncCut.threadsName = Bool.true := List.contains_iff_mem.mpr hm
                rw [hns.2] at hc; cases hc
              simp only [Walk.cond, Bind.bind, Except.bind] at hp
              cases hdp : Unroll.dynPlan lf bi f with
              | error _ => rw [hdp] at hp; cases hp
              | ok vs =>
                rw [hdp] at hp
                have hdyn : ∀ vs' (f' g' : Expr.Frame) r',
                    SyncCut.phaseOf f'.names = .ok ph → ThreadsOk f'.names →
                    (Unroll.dynK ctx signals chk bi bdy Wb (ss ++ after) (Unroll.walkL ctx signals chk ss after K) vs').run f' = .ok (g', r') →
                    SyncCut.phaseOf g'.names = .ok ph ∧ ThreadsOk g'.names ∧ k6SafeList r' = Bool.true ∧ SuffixSafe f'.names g'.names := by
                  intro vs'
                  induction vs' with
                  | nil => exact fun f' g' r' hph' ht' hr => hK' f' g' r' ph hph' ht' hr
                  | cons v rest ihr =>
                    intro f' g' r' hph' ht' hr
                    unfold Unroll.dynK Unroll.scopeW at hr
                    simp only [Bind.bind, Except.bind] at hr
                    cases h1 : Wb.run (Unroll.enter f' bi v) with
                    | error _ => rw [h1] at hr; cases hr
                    | ok gr1 =>
                      rcases gr1 with ⟨g1, r1⟩
                      rw [h1] at hr
                      dsimp only at hr
                      have hg1 := hWb _ _ _ _
                        (by dsimp only [Unroll.enter]; rw [phaseOf_cons_ne hi1]; exact hph')
                        (threadsOk_cons_ne hi2 ht') h1
                      cases r1 with
                      | nil => exact ihr { f' with memory := g1.memory } g' r' hph' ht' hr
                      | cons t1 S1 =>
                        simp only [Unroll.iterCont, Walk.cond, Walk.leaf, Walk.fail,
                          Bind.bind, Except.bind, Functor.map, Except.map] at hr
                        split at hr
                        · dsimp only at hr
                          cases hsc : Unroll.scopeStop ctx bi v { f' with memory := g1.memory } g1 (t1 :: S1) with
                          | error _ => rw [hsc] at hr; cases hr
                          | ok B =>
                            rw [hsc] at hr
                            dsimp only [Bind.bind, Except.bind] at hr
                            cases hc : chk (Unroll.unit bi v B :: (Unroll.units bi bdy rest ++ (ss ++ after)))
                                { f' with memory := g1.memory } with
                            | error _ => rw [hc] at hr; cases hr
                            | ok _ =>
                              rw [hc] at hr; cases hr
                              have hBSafe : k6SafeList B = Bool.true := by
                                unfold Unroll.scopeStop at hsc
                                dsimp only at hsc
                                obtain ⟨add, haddEq, haddSafe⟩ := hg1.2.2.2
                                have htake : g1.names.take (g1.names.length - (f'.names.length + 1)) = add := by
                                  have hlen : g1.names.length - (f'.names.length + 1) = add.length := by
                                    rw [haddEq]; simp [Unroll.enter]
                                  rw [hlen, haddEq, List.take_left]
                                rw [htake] at hsc
                                cases hrep : Unroll.replayWith? f'.names bi add with
                                | none => rw [hrep] at hsc; cases hsc
                                | some Rb =>
                                  rw [hrep] at hsc; dsimp only at hsc
                                  split at hsc
                                  · split at hsc
                                    · split at hsc
                                      · cases hsc
                                        exact k6SafeList_append (k6SafeList_replayWith haddSafe hrep) hg1.2.2.1
                                      · cases hsc
                                    · cases hsc
                                  · cases hsc
                              have hunits : ∀ ws, k6SafeList (Unroll.units bi bdy ws) = Bool.true := by
                                intro ws; induction ws with
                                | nil => rfl
                                | cons w ws' ihw =>
                                  simp only [Unroll.units] at ihw ⊢
                                  simp only [List.map_cons, k6SafeList,
                                    k6SafeStmt_unit hi1 hi2 (hbi.2 ▸ hl.1.2), ihw, Bool.and_self]
                              exact ⟨hph', ht', by
                                simp only [k6SafeList, k6SafeStmt_unit hi1 hi2 hBSafe,
                                  k6SafeList_append (hunits rest) (k6SafeList_append hl.2 hafter), Bool.and_self],
                                suffixSafe_refl _⟩
                        · cases hr
                exact hdyn vs f g r hph ht hp
            · split at hp
              · cases hp
              · simp only [Walk.seq, Bind.bind, Except.bind] at hp
                cases h1 : (stmtFx ctx (.loop bs it args body)).run f with
                | error _ => rw [h1] at hp; cases hp
                | ok f1 =>
                  rw [h1] at hp
                  have hf1 := stmtFx_preserves_phase halloc (.loop bs it args body)
                    (by simp only [k6SafeStmt, hl.1.1, hl.1.2, Bool.and_self]) hph ht h1
                  have hk := hK' f1 g r ph hf1.1 hf1.2.1 hp
                  exact ⟨hk.1, hk.2.1, hk.2.2.1, suffixSafe_trans hf1.2.2 hk.2.2.2⟩
        exact hplain _ (ih (sizeOf body) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
          body rfl [] _ hl.1.2 rfl (fun f' g' r' ph' hph' ht' hr => by
            simp only [Walk.leaf, Functor.map, Except.map] at hr
            cases hc : chk [] f' with
            | error _ => rw [hc] at hr; cases hr
            | ok _ => rw [hc] at hr; cases hr; exact ⟨hph', ht', rfl, suffixSafe_refl _⟩)) hrun
      | assign _ _ | invoke _ _ =>
        rw [Unroll.walkS.eq_def] at hrun
        dsimp only at hrun
        unfold Unroll.plain at hrun
        split at hrun
        · simp only [Walk.leaf, Functor.map, Except.map] at hrun
          cases hc : chk (_ :: (ss ++ after)) f with
          | error _ => rw [hc] at hrun; cases hrun
          | ok _ =>
            rw [hc] at hrun; cases hrun
            exact ⟨hph, ht, by simp only [k6SafeList, hl.1, k6SafeList_append hl.2 hafter, Bool.and_self], suffixSafe_refl _⟩
        · split at hrun
          · rename_i x hx; unfold Unroll.dynamicCells? at hx; cases hx
          · split at hrun
            · cases hrun
            · simp only [Walk.seq, Bind.bind, Except.bind] at hrun
              cases h1 : (stmtFx ctx _).run f with
              | error _ => rw [h1] at hrun; cases hrun
              | ok f1 =>
                rw [h1] at hrun
                have hf1 := stmtFx_preserves_phase halloc _ hl.1 hph ht h1
                have hk := hK' f1 g r ph hf1.1 hf1.2.1 hrun
                exact ⟨hk.1, hk.2.1, hk.2.2.1, suffixSafe_trans hf1.2.2 hk.2.2.2⟩
      | _ => simp [k6SafeStmt] at hl

private theorem walkWithPutBlock_preserves_phase {ctx : Worker} (halloc : ctx.allocs = [])
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Scale.Cursor}
    {f g : Expr.Frame} {r : List Statement} {ph : Nat}
    (hp : k6SafeList p.todo = Bool.true) (hpend : p.pending = none)
    (hph : SyncCut.phaseOf f.names = .ok ph) (ht : ThreadsOk f.names)
    (hrun : (Unroll.walkWithPutBlock ctx layout p).run f = .ok (g, r)) :
    SyncCut.phaseOf g.names = .ok ph ∧ ThreadsOk g.names ∧ k6SafeList r = Bool.true := by
  unfold Unroll.walkWithPutBlock Unroll.walkWith at hrun
  split at hrun
  · simp only [Walk.seq, hpend, LocalWord.writeback, Fx.ok, Bind.bind, Except.bind] at hrun
    have hw := walkL_preserves_phase halloc p.signals _ p.todo [] _ hp rfl
      (fun f' g' r' ph' hph' ht' hr => by
        simp only [Walk.leaf, Functor.map, Except.map] at hr
        cases hc : Unroll.checkWith Cursor.resolveCutWithPutBlock ctx layout p [] f' with
        | error _ => rw [hc] at hr; cases hr
        | ok _ => rw [hc] at hr; cases hr; exact ⟨hph', ht', rfl, suffixSafe_refl _⟩)
      f g r ph hph ht hrun
    exact ⟨hw.1, hw.2.1, hw.2.2.1⟩
  · simp only [Nested.flatWith, Scale.Cursor.checkedEffectWith, Fx.seq, Scale.Cursor.effect,
      hpend, LocalWord.writeback, Fx.ok, Fx.cond, Bind.bind, Except.bind, Functor.map, Except.map] at hrun
    cases hloc : p.localPrefix with
    | error _ => rw [hloc] at hrun; cases hrun
    | ok pref =>
      rw [hloc] at hrun
      have hprefEq : pref = p.code := by
        unfold Scale.Cursor.localPrefix at hloc
        split at hloc
        · cases hloc
        · exact (Except.ok.inj hloc).symm
      subst hprefEq
      cases hst : (stmtsFx ctx p.code).run f with
      | error _ => rw [hst] at hrun; cases hrun
      | ok mid =>
        rw [hst] at hrun
        dsimp only at hrun
        cases hc : p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout mid with
        | error _ => rw [hc] at hrun; cases hrun
        | ok _ =>
          rw [hc] at hrun; cases hrun
          have hmid := stmtsFx_preserves_phase halloc p.code (k6SafeList_takeWhile _ hp) hph ht hst
          exact ⟨hmid.1, hmid.2.1, k6SafeList_dropWhile _ hp⟩

private theorem nextWithPutBlock_phase {ctx : Worker} {c : Cta} (halloc : ctx.allocs = [])
    (hag : ctx.agent = .thread c 0 0)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Scale.Cursor} {σ : DistState} {ph : Nat}
    (hp : k6SafeList p.todo = Bool.true) (hpend : p.pending = none) (hterm : p.terminal = none)
    (hph : SyncCut.phaseOf p.names = .ok ph) (ht : ThreadsOk p.names) :
    PhaseNextGood c (.thread c 0 0) ph ((Unroll.programWithPutBlock ctx layout).next (.ok p) σ) := by
  change PhaseNextGood c (.thread c 0 0) ph
    (((Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) >>= fun fr =>
      Unroll.cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hw : (Unroll.walkWithPutBlock ctx layout p).run (p.frame σ) with
  | error _ => trivial
  | ok fr =>
    obtain ⟨g, r⟩ := fr
    obtain ⟨hgph, hgt, hrsafe⟩ := walkWithPutBlock_preserves_phase halloc hp hpend hph ht hw
    change PhaseNextGood c (.thread c 0 0) ph
      ((Unroll.cutInWithPutBlock ctx layout (Nested.resume p r) g).toOption.getD .finish)
    cases hcut : Unroll.cutInWithPutBlock ctx layout (Nested.resume p r) g with
    | error _ => trivial
    | ok n =>
      exact cutInWithPutBlock_phase (p := Nested.resume p r) halloc hag hrsafe hterm hgph hgt hcut

private theorem arrivals_append (tr1 tr2 : Trace) (who : Agent) (c : Counter) :
    Trace.arrivals (tr1 ++ tr2) who c = Trace.arrivals tr1 who c + Trace.arrivals tr2 who c := by
  simp [Trace.arrivals, List.countP_append]

private theorem arrivals_singleton_nonBarrier (x : Agent × Event) (who : Agent) (c : Counter)
    (hnb : NonBarrierEvent x.2) (hb : c.IsBarrier) :
    Trace.arrivals [x] who c = 0 := by
  simp only [Trace.arrivals, List.countP_cons, List.countP_nil]
  split
  · rename_i h
    simp only [decide_eq_true_eq] at h
    cases hb' : x.2.bump? with
    | none => simp [hb'] at h
    | some b =>
      simp only [hb', Option.map_some, Option.some.injEq] at h
      exact absurd (h.2 ▸ hb) (hnb.1 b hb')
  · rfl

private theorem rosterDisc_append_nonBarrier {P : Type} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hdisc : RosterDiscipline l tr) (hnb : NonBarrierEvent x.2) :
    RosterDiscipline l (tr ++ [x]) :=
  RosterDiscipline.append_quiet hdisc fun y hy => by
    simp only [List.mem_singleton] at hy; subst hy
    exact ⟨hnb.1, hnb.2.1⟩

private theorem rosterDisc_append_half {P : Type} {l : Launch P} {tr : Trace} {c : Cta}
    {a : Agent} {ph : Nat}
    (hros : l.roster (k6PhaseObj c) = some [a])
    (hinit : l.initialCount (k6PhaseObj c) = 0)
    (hdisc : RosterDiscipline l tr)
    (harr : Trace.arrivals tr a (k6PhaseObj c) = (ph + 1) / 2)
    (hwait : ∀ m, ph = 2 * m → 0 < m →
      (a, .wait (k6PhaseObj c) .ge m (.atomic .cta .acquire)) ∈ tr) :
    RosterDiscipline l (tr ++ [(a, SyncCut.half c 1 ph)]) := by
  intro pre y post heq ctr hbar
  have hlen : pre.length < (tr ++ [(a, SyncCut.half c 1 ph)]).length := by
    rw [heq]; simp
  by_cases hlt : pre.length < tr.length
  · have htr : ∃ post', tr = pre ++ y :: post' := by
      have hpref := congrArg (List.take tr.length) heq
      rw [List.take_left] at hpref
      have htake : List.take tr.length (pre ++ y :: post) = pre ++ y :: List.take (tr.length - pre.length - 1) post := by
        rw [List.take_append, List.take_of_length_le (Nat.le_of_lt hlt)]
        congr 1
        have hpos : tr.length - pre.length = (tr.length - pre.length - 1) + 1 := by omega
        rw [hpos, List.take_succ_cons]
        congr 1
      rw [htake] at hpref
      exact ⟨_, hpref⟩
    obtain ⟨post', htr⟩ := htr
    exact hdisc pre y post' htr ctr hbar
  · have hpreEq : pre = tr ∧ y = (a, SyncCut.half c 1 ph) := by
      have hl : pre.length = tr.length := by simp at hlen; omega
      have h1 := congrArg (List.take tr.length) heq
      rw [List.take_left, List.take_append_of_le_length (Nat.le_of_eq hl.symm),
        List.take_of_length_le (Nat.le_of_eq hl)] at h1
      subst h1
      have h2 := List.append_cancel_left heq
      injection h2 with hy _
      exact ⟨rfl, hy.symm⟩
    rcases hpreEq with ⟨rfl, rfl⟩
    unfold k6PhaseObj at hros hinit harr hwait
    by_cases heven : ph % 2 = 0
    · obtain ⟨m, rfl⟩ : ∃ m, ph = 2 * m := ⟨ph / 2, by omega⟩
      rw [Scale.Cursor.half_even]
      refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw => (by cases hw)⟩
      simp only [Event.bump?, Option.some.injEq] at hb
      subst hb; subst hc
      refine ⟨[a], .atomic .cta .release, hros, by simp, hinit, List.mem_cons_self .., rfl, ?_⟩
      have ha : Trace.arrivals pre a (SyncCut.phaseObject c 1) = m := by rw [harr]; omega
      rw [ha]
      by_cases hm : m = 0
      · exact Or.inl hm
      · right
        exact ⟨.atomic .cta .acquire, by simpa using hwait m rfl (by omega)⟩
    · obtain ⟨m, rfl⟩ : ∃ m, ph = 2 * m + 1 := ⟨ph / 2, by omega⟩
      rw [Scale.Cursor.half_odd]
      refine ⟨fun _ hb => (by cases hb), fun cmp n m' members hw hrm => ?_⟩
      injection hw with hceq hcmpeq hneq _
      subst hceq; subst hcmpeq; subst hneq
      rw [hros] at hrm; injection hrm with hmeq; subst hmeq
      have ha : Trace.arrivals pre a (SyncCut.phaseObject c 1) = m + 1 := by rw [harr]; omega
      exact ⟨List.mem_cons_self .., rfl, by rw [ha]; omega, by simp [ha]⟩

/-- Per-thread barrier-phase invariant for `k6RawLaunchOf p w` on an arbitrary `DistState`. -/
private def K6PhaseCurInv (c : Cta) (a : Agent) (tr : Trace) :
    Option (VeriTile.Dist.Cursor (Except String Scale.Cursor)) → Prop
  | none => True
  | some (.ready (.error _)) => True
  | some (.ready (.ok q)) =>
    ∃ ph : Nat,
      SyncCut.phaseOf q.names = .ok ph ∧ ThreadsOk q.names ∧
      k6SafeList q.todo = Bool.true ∧ q.pending = none ∧ q.terminal = none ∧
      Trace.arrivals tr a (k6PhaseObj c) = (ph + 1) / 2 ∧
      (∀ m, ph = 2 * m → 0 < m → (a, .wait (k6PhaseObj c) .ge m (.atomic .cta .acquire)) ∈ tr)
  | some (.waiting em t k) =>
    ∃ ph : Nat,
      t = [] ∧ em.actor = a ∧
      Trace.arrivals tr a (k6PhaseObj c) = (ph + 1) / 2 ∧
      (∀ m, ph = 2 * m → 0 < m → (a, .wait (k6PhaseObj c) .ge m (.atomic .cta .acquire)) ∈ tr) ∧
      ((NonBarrierEvent em.event ∧
        ∀ vs q, k vs = .ok q →
          SyncCut.phaseOf q.names = .ok ph ∧ ThreadsOk q.names ∧
          k6SafeList q.todo = Bool.true ∧ q.pending = none ∧ q.terminal = none) ∨
       (em.event = SyncCut.half c 1 ph ∧
        ∀ vs q, k vs = .ok q →
          SyncCut.phaseOf q.names = .ok (ph + 1) ∧ ThreadsOk q.names ∧
          k6SafeList q.todo = Bool.true ∧ q.pending = none ∧ q.terminal = none))

private def K6RosterInv (p : Program) (w : CellWrites) (cfg : Config (Except String Scale.Cursor)) : Prop :=
  cfg.pending = [] ∧
  RosterDiscipline (k6RawLaunchOf p w) cfg.trace ∧
  (∀ a, (∀ r pid : Fin 2, a ≠ k6Thread r.val pid.val) → cfg.pc a = none) ∧
  (∀ r pid : Fin 2, K6PhaseCurInv (k6Cta r.val pid.val) (k6Thread r.val pid.val) cfg.trace
    (cfg.pc (k6Thread r.val pid.val)))

private theorem k6PhaseCurInv_append_other {c : Cta} {a : Agent} {tr : Trace} {x : Agent × Event}
    {cur : Option (VeriTile.Dist.Cursor (Except String Scale.Cursor))}
    (hne : x.1 ≠ a) (hinv : K6PhaseCurInv c a tr cur) :
    K6PhaseCurInv c a (tr ++ [x]) cur := by
  have harr : Trace.arrivals (tr ++ [x]) a (k6PhaseObj c) = Trace.arrivals tr a (k6PhaseObj c) := by
    rw [arrivals_append]
    have h0 : Trace.arrivals [x] a (k6PhaseObj c) = 0 := by
      simp [Trace.arrivals, hne]
    omega
  cases cur with
  | none => trivial
  | some cur =>
    cases cur with
    | ready pc =>
      cases pc with
      | error _ => trivial
      | ok q =>
        obtain ⟨ph, h1, h2, h3, h4, h5, h6, h7⟩ := hinv
        exact ⟨ph, h1, h2, h3, h4, h5, by rw [harr]; exact h6,
          fun m hm hp => List.mem_append_left _ (h7 m hm hp)⟩
    | waiting em t k =>
      obtain ⟨ph, h1, h2, h3, h4, h5⟩ := hinv
      exact ⟨ph, h1, h2, by rw [harr]; exact h3,
        fun m hm hp => List.mem_append_left _ (h4 m hm hp), h5⟩

private theorem k6Raw_rosters_param (p : Program) (w : CellWrites)
    (argsVal : Nat → Nat → ScaleArgs)
    (hargs : ∀ r pid : Fin 2, k6ArgsOf p r.val pid.val = .ok (argsVal r.val pid.val))
    (hagent : ∀ r pid : Nat, (argsVal r pid).threadAgent = k6Thread r pid)
    (halloc : ∀ r pid : Nat, (argsVal r pid).allocs = [])
    (huni : Nested.uniformCheck (k6BodyOf p) = .ok ())
    (hinitSafe : ∀ r pid : Fin 2, ∀ q,
      (Unroll.unrollStart <$> (argsVal r.val pid.val).initialCursor k6Layout (k6BodyOf p) [`signal] none) = .ok q →
      SyncCut.phaseOf q.names = .ok 0 ∧ ThreadsOk q.names ∧ k6SafeList q.todo = Bool.true ∧
      q.pending = none ∧ q.terminal = none) :
    ∀ s sched f, Run (k6RawLaunchOf p w) ((k6RawLaunchOf p w).initial s) sched f →
      RosterDiscipline (k6RawLaunchOf p w) f.trace := by
  intro s sched f run
  have hinit : K6RosterInv p w ((k6RawLaunchOf p w).initial s) := by
    refine ⟨rfl, RosterDiscipline.of_quiet (by simp [Launch.initial, Machine.trace]), ?_, ?_⟩
    · intro a hne
      simp only [Launch.initial, k6RawLaunchOf, Unroll.threadLaunchWithPutBlock,
        Unroll.threadLaunchWith, Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, huni]
      cases a with
      | thread ct g t =>
        cases ct with | mk r ps =>
          cases ps with
          | nil => rfl
          | cons pid rs =>
            cases rs with
            | nil =>
              cases g with
              | zero =>
                cases t with
                | zero =>
                  by_cases hlt : r < 2 ∧ pid < 2
                  · exact absurd rfl (hne ⟨r, hlt.1⟩ ⟨pid, hlt.2⟩)
                  · simp only [k6ThreadsOf, if_neg hlt]; rfl
                | succ _ => rfl
              | succ _ => rfl
            | cons _ _ => rfl
      | _ => rfl
    · intro r pid
      have hth : k6ThreadsOf p (k6Thread r.val pid.val) = some (argsVal r.val pid.val) := by
        simp only [k6ThreadsOf, k6Thread, k6Cta, r.isLt, pid.isLt, and_self, ↓reduceIte,
          hargs r pid, Except.toOption]
      have hpc : ((k6RawLaunchOf p w).initial s).pc (k6Thread r.val pid.val) =
          some (.ready (Unroll.unrollStart <$>
            (argsVal r.val pid.val).initialCursor k6Layout (k6BodyOf p) [`signal] none)) := by
        simp only [Launch.initial, k6RawLaunchOf, Unroll.threadLaunchWithPutBlock,
          Unroll.threadLaunchWith, Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch,
          huni, hth, if_pos (hagent r.val pid.val).symm, Option.map_some]
      rw [hpc]
      cases hq : Unroll.unrollStart <$>
          (argsVal r.val pid.val).initialCursor k6Layout (k6BodyOf p) [`signal] none with
      | error _ => trivial
      | ok q =>
        obtain ⟨hph, ht, hsafe, hpend, hterm⟩ := hinitSafe r pid q hq
        exact ⟨0, hph, ht, hsafe, hpend, hterm, by simp [Launch.initial, Machine.trace, Trace.arrivals],
          fun m hm hp => by omega⟩
  have hstep : ∀ {c1 c2 ch}, K6RosterInv p w c1 → step (k6RawLaunchOf p w) c1 ch c2 → K6RosterInv p w c2 := by
    intro c1 c2 ch ⟨hp1, hd1, hnone1, hcur1⟩ st
    cases st with
    | segment atPC code owner access success =>
      rename_i a pc seg mem
      have htr : ({ c1.toMachine with mem := mem, history := c1.history ++ [.segment a (seg.reads c1.mem) (seg.writes c1.mem)] } : Machine).trace = c1.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨hp1, by rw [htr]; exact hd1, ?_, ?_⟩
      · intro b hb
        by_cases hba : b = a
        · subst hba; rw [hnone1 b hb] at atPC; cases atPC
        · simp only [Function.update_of_ne hba]; exact hnone1 b hb
      · intro r pid
        rw [htr]
        by_cases hba : k6Thread r.val pid.val = a
        · subst hba
          simp only [Function.update_self]
          have hcur := hcur1 r pid
          rw [atPC] at hcur
          cases pc with
          | error _ =>
            have hth : k6ThreadsOf p (k6Thread r.val pid.val) = some (argsVal r.val pid.val) := by
              simp only [k6ThreadsOf, k6Thread, k6Cta, r.isLt, pid.isLt, and_self, ↓reduceIte,
                hargs r pid, Except.toOption]
            have hprog : (k6RawLaunchOf p w).program (k6Thread r.val pid.val) =
                Unroll.programWithPutBlock (argsVal r.val pid.val).worker (argsVal r.val pid.val).signalRegion := by
              change (match k6ThreadsOf p (k6Thread r.val pid.val) with | some x => _ | none => _) = _
              rw [hth]; dsimp only; rw [if_pos (hagent r.val pid.val).symm]
            rw [hprog]; trivial
          | ok q =>
            obtain ⟨ph, hph, ht, hsafe, hpend, hterm, harr, hwait⟩ := hcur
            have hth : k6ThreadsOf p (k6Thread r.val pid.val) = some (argsVal r.val pid.val) := by
              simp only [k6ThreadsOf, k6Thread, k6Cta, r.isLt, pid.isLt, and_self, ↓reduceIte,
                hargs r pid, Except.toOption]
            have hprog : (k6RawLaunchOf p w).program (k6Thread r.val pid.val) =
                Unroll.programWithPutBlock (argsVal r.val pid.val).worker (argsVal r.val pid.val).signalRegion := by
              change (match k6ThreadsOf p (k6Thread r.val pid.val) with | some x => _ | none => _) = _
              rw [hth]; dsimp only; rw [if_pos (hagent r.val pid.val).symm]
            rw [hprog]
            have hng := nextWithPutBlock_phase (c := k6Cta r.val pid.val) (ctx := (argsVal r.val pid.val).worker)
              (halloc r.val pid.val) (hagent r.val pid.val) (layout := (argsVal r.val pid.val).signalRegion)
              (σ := c1.mem) hsafe hpend hterm hph ht
            cases hn : (Unroll.programWithPutBlock (argsVal r.val pid.val).worker
                (argsVal r.val pid.val).signalRegion).next (.ok q) c1.mem with
            | finish => simp [Next.cursor]; trivial
            | emitGroup em tl k =>
              rw [hn] at hng
              obtain ⟨htl, hact, hor⟩ := hng
              exact ⟨ph, htl, hact, harr, hwait, hor⟩
        · simp only [Function.update_of_ne hba]; exact hcur1 r pid
    | @fire a h t k final values atPC owned events =>
      have haEx : ∃ r pid : Fin 2, a = k6Thread r.val pid.val := by
        by_contra hno
        have hnone := hnone1 a (fun r pid heq => hno ⟨r, pid, heq⟩)
        rw [hnone] at atPC; cases atPC
      obtain ⟨ra, pa, rfl⟩ := haEx
      have hcurA := hcur1 ra pa
      rw [atPC] at hcurA
      obtain ⟨ph, rfl, hact, harr, hwait, hor⟩ := hcurA
      cases events with
      | @cons _ _ mem' pend' v' _ _ _ _ _ _ fire tail =>
        cases tail with
        | nil =>
          have hfinPend : pend' = [] := by
            rcases hor with ⟨hnb, _⟩ | ⟨hbh, _⟩
            · cases fire with
              | initiate _ tr _ => exact absurd rfl (hnb.2.2 tr)
              | _ => exact hp1
            · cases fire with
              | initiate _ tr _ =>
                unfold SyncCut.half at hbh; split at hbh <;> cases hbh
              | _ => exact hp1
          have hfinTr : ({ mem := mem', history := c1.history ++ [.issued (k6Thread ra.val pa.val) h], pending := pend' } : Machine).trace =
              c1.trace ++ [(k6Thread ra.val pa.val, h.event)] := by
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
              List.filterMap_nil, Occurrence.event?, hact]
          refine ⟨hfinPend, ?_, ?_, ?_⟩
          · change RosterDiscipline (k6RawLaunchOf p w)
              ({ mem := mem', history := c1.history ++ [.issued (k6Thread ra.val pa.val) h], pending := pend' } : Machine).trace
            rw [hfinTr]
            rcases hor with ⟨hnb, _⟩ | ⟨hbh, _⟩
            · exact rosterDisc_append_nonBarrier hd1 hnb
            · rw [hbh]
              exact rosterDisc_append_half (c := k6Cta ra.val pa.val)
                (by simp [k6RawLaunchOf, Unroll.threadLaunchWithPutBlock, Unroll.threadLaunchWith,
                  Unroll.threadLaunch, Nested.threadLaunch, Scale.threadLaunch, k6Env, k6Roster,
                  k6PhaseObj, SyncCut.phaseObject, k6Cta, ra.isLt, pa.isLt])
                rfl hd1 harr hwait
          · intro b hb
            have hba : b ≠ k6Thread ra.val pa.val := hb ra pa
            simp only [Function.update_of_ne hba]; exact hnone1 b hb
          · intro r pid
            change K6PhaseCurInv (k6Cta r.val pid.val) (k6Thread r.val pid.val)
              ({ mem := mem', history := c1.history ++ [.issued (k6Thread ra.val pa.val) h], pending := pend' } : Machine).trace _
            rw [hfinTr]
            by_cases hsame : k6Thread r.val pid.val = k6Thread ra.val pa.val
            · have hrp : r = ra ∧ pid = pa := by
                simp only [k6Thread, k6Cta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq] at hsame
                exact ⟨Fin.ext hsame.1.1, Fin.ext hsame.1.2.1⟩
              obtain ⟨rfl, rfl⟩ := hrp
              simp only [Function.update_self]
              cases hkv : k [v'] with
              | error _ => trivial
              | ok q =>
                simp only [K6PhaseCurInv]
                rcases hor with ⟨hnb, hk⟩ | ⟨hbh, hk⟩
                · obtain ⟨hqph, hqt, hqsafe, hqpend, hqterm⟩ := hk _ q hkv
                  have hbar : (k6PhaseObj (k6Cta r.val pid.val)).IsBarrier := trivial
                  refine ⟨ph, hqph, hqt, hqsafe, hqpend, hqterm, ?_,
                    fun m hm hp => List.mem_append_left _ (hwait m hm hp)⟩
                  rw [arrivals_append, arrivals_singleton_nonBarrier _ _ _ hnb hbar, Nat.add_zero]
                  exact harr
                · obtain ⟨hqph, hqt, hqsafe, hqpend, hqterm⟩ := hk _ q hkv
                  refine ⟨ph + 1, hqph, hqt, hqsafe, hqpend, hqterm, ?_, ?_⟩
                  · rw [arrivals_append, hbh]
                    by_cases heven : ph % 2 = 0
                    · obtain ⟨m, rfl⟩ : ∃ m, ph = 2 * m := ⟨ph / 2, by omega⟩
                      rw [Scale.Cursor.half_even]
                      have h1 : Trace.arrivals [(k6Thread r.val pid.val,
                          Event.bump ⟨SyncCut.phaseObject (k6Cta r.val pid.val) 1, .add, 1, .atomic .cta .release⟩)]
                          (k6Thread r.val pid.val) (k6PhaseObj (k6Cta r.val pid.val)) = 1 := by
                        simp [Trace.arrivals, Event.bump?, k6PhaseObj]
                      rw [h1, harr]; omega
                    · obtain ⟨m, rfl⟩ : ∃ m, ph = 2 * m + 1 := ⟨ph / 2, by omega⟩
                      rw [Scale.Cursor.half_odd]
                      have h0 : Trace.arrivals [(k6Thread r.val pid.val,
                          Event.wait (SyncCut.phaseObject (k6Cta r.val pid.val) 1) .ge ((m + 1) * 1) (.atomic .cta .acquire))]
                          (k6Thread r.val pid.val) (k6PhaseObj (k6Cta r.val pid.val)) = 0 := by
                        simp [Trace.arrivals, Event.bump?, k6PhaseObj]
                      rw [h0, harr]; omega
                  · intro m hm hp
                    obtain ⟨m', rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
                    have hphEq : ph = 2 * m' + 1 := by omega
                    rw [hbh, hphEq, Scale.Cursor.half_odd, Nat.mul_one]
                    exact List.mem_append_right _ (List.mem_cons_self ..)
            · simp only [Function.update_of_ne hsame]
              exact k6PhaseCurInv_append_other (Ne.symm hsame) (hcur1 r pid)
    | deliver outstanding _ _ _ _ _ _ =>
      rw [hp1] at outstanding
      exact absurd (congrArg List.length outstanding) (by simp)
  have go : ∀ {c1 c2 cs}, Run (k6RawLaunchOf p w) c1 cs c2 → K6RosterInv p w c1 → K6RosterInv p w c2 := by
    intro c1 c2 cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (hstep inv st)
  exact (go run hinit).2.1

private theorem k6_initSafe_aux (args : ScaleArgs) (body : List Statement)
    (names0 : List (Name × Expr.Scalar)) (fixed0 : List Name)
    (hfr0 : args.toExecFrame k6Layout none = .ok ⟨k6Layout, names0, fixed0, none⟩)
    (hph0 : SyncCut.phaseOf names0 = .ok 0)
    (ht0 : ThreadsOk names0)
    (hbdSafe : k6SafeList ((lowerBody args body).toOption.getD []) = Bool.true) :
    ∀ q, (Unroll.unrollStart <$> args.initialCursor k6Layout body [`signal] none) = .ok q →
      SyncCut.phaseOf q.names = .ok 0 ∧ ThreadsOk q.names ∧ k6SafeList q.todo = Bool.true ∧
      q.pending = none ∧ q.terminal = none := by
  intro q hq
  unfold ScaleArgs.initialCursor at hq
  rw [hfr0] at hq
  simp only [Bind.bind, Except.bind, Functor.map, Except.map] at hq
  cases hlb : lowerBody args body with
  | error _ => rw [hlb] at hq; cases hq
  | ok bd =>
    rw [hlb] at hq; simp only [Pure.pure, Except.pure, Except.ok.injEq] at hq; subst hq
    rw [hlb] at hbdSafe
    exact ⟨hph0, ht0, k6SafeList_unrollL [`signal] bd hbdSafe, rfl, rfl⟩

private theorem k6_initSafe_disp (r pid : Fin 2) :
    ∀ q, (Unroll.unrollStart <$> (k6DispArgsVal r.val pid.val).initialCursor k6Layout (k6BodyOf k6DispatchSpec) [`signal] none) = .ok q →
      SyncCut.phaseOf q.names = .ok 0 ∧ ThreadsOk q.names ∧ k6SafeList q.todo = Bool.true ∧
      q.pending = none ∧ q.terminal = none := by
  fin_cases r <;> fin_cases pid
  · exact k6_initSafe_aux (k6DispArgsVal 0 0) (k6BodyOf k6DispatchSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)
  · exact k6_initSafe_aux (k6DispArgsVal 0 1) (k6BodyOf k6DispatchSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)
  · exact k6_initSafe_aux (k6DispArgsVal 1 0) (k6BodyOf k6DispatchSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)
  · exact k6_initSafe_aux (k6DispArgsVal 1 1) (k6BodyOf k6DispatchSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)

private theorem k6_initSafe_comb (r pid : Fin 2) :
    ∀ q, (Unroll.unrollStart <$> (k6CombArgsVal r.val pid.val).initialCursor k6Layout (k6BodyOf k6CombineSpec) [`signal] none) = .ok q →
      SyncCut.phaseOf q.names = .ok 0 ∧ ThreadsOk q.names ∧ k6SafeList q.todo = Bool.true ∧
      q.pending = none ∧ q.terminal = none := by
  fin_cases r <;> fin_cases pid
  · exact k6_initSafe_aux (k6CombArgsVal 0 0) (k6BodyOf k6CombineSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)
  · exact k6_initSafe_aux (k6CombArgsVal 0 1) (k6BodyOf k6CombineSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)
  · exact k6_initSafe_aux (k6CombArgsVal 1 0) (k6BodyOf k6CombineSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)
  · exact k6_initSafe_aux (k6CombArgsVal 1 1) (k6BodyOf k6CombineSpec) _ _ rfl rfl (Or.inl rfl) (by decide +kernel)

/-- `SoundLaunch` for the wrapped K6 BF16 Dispatch (`MODE = 0`) launch built via `ReachWrap.wrapLaunch`
over `Unroll.threadLaunchWithPutBlock`. -/
theorem k6_dispatch_soundLaunch (w : CellWrites) : SoundLaunch (k6DispatchLaunch w) := by
  have hst := k6Raw_unrollStarts_param k6DispatchSpec w k6DispArgsVal k6ArgsOf_disp_eq
    k6DispArgsVal_agent k6Body_uniform_disp k6DispArgs_scoped
  exact wrap_soundLaunch_ownActor
    (k6Raw_nextLocal k6DispatchSpec w)
    (unrollWithPutBlock_footprints hst)
    (k6Raw_pidLength k6DispatchSpec w)
    (fun a h t k hr => (unrollWithPutBlock_groups hst a h t k hr).1)
    (unrollWithPutBlock_ownActor hst)
    (k6Raw_rosters_param k6DispatchSpec w k6DispArgsVal k6ArgsOf_disp_eq
      k6DispArgsVal_agent (fun _ _ => rfl) k6Body_uniform_disp k6_initSafe_disp)

/-- `SoundLaunch` for the wrapped K6 BF16 Combine (`MODE = 1`) launch built via `ReachWrap.wrapLaunch`
over `Unroll.threadLaunchWithPutBlock`. -/
theorem k6_combine_soundLaunch (w : CellWrites) : SoundLaunch (k6CombineLaunch w) := by
  have hst := k6Raw_unrollStarts_param k6CombineSpec w k6CombArgsVal k6ArgsOf_comb_eq
    k6CombArgsVal_agent k6Body_uniform_comb k6CombArgs_scoped
  exact wrap_soundLaunch_ownActor
    (k6Raw_nextLocal k6CombineSpec w)
    (unrollWithPutBlock_footprints hst)
    (k6Raw_pidLength k6CombineSpec w)
    (fun a h t k hr => (unrollWithPutBlock_groups hst a h t k hr).1)
    (unrollWithPutBlock_ownActor hst)
    (k6Raw_rosters_param k6CombineSpec w k6CombArgsVal k6ArgsOf_comb_eq
      k6CombArgsVal_agent (fun _ _ => rfl) k6Body_uniform_comb k6_initSafe_comb)

#axiomsClean k6Spec_valid
#axiomsClean k6_dispatch_soundLaunch
#axiomsClean k6_combine_soundLaunch

end VeriTile.Bench.TileScaleTutorials.T04.Correct

